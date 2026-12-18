"""Neutral shell of a line explosion. Shock kinematics from cylindrical similarity,
frozen jump with temperature-dependent heat capacity and reacting Lagrangian release."""
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.interpolate import PchipInterpolator
import cantera as ct

BASE={'N2':.8838983499999084,'CO2':.10,'H2O':.0161,'CH4':1.65e-6,'O2':9.16e-14}
T0=292.95
P0=100000.

@lru_cache(maxsize=2)
def gas_model(reduced=True):
    full=ct.Solution('gri30.yaml')
    if not reduced:return full
    # CH3O has thermodynamic data only to 3000 K. Remove it and only the reactions requiring it.
    selected=[s for s in full.species() if s.thermo.max_temp>=3500.]
    names={s.name for s in selected}
    reactions=[r for r in full.reactions() if (r.reactants.keys()|r.products.keys())<=names]
    return ct.Solution(thermo='ideal-gas',kinetics='gas',species=selected,reactions=reactions)

@lru_cache(maxsize=10)
def similarity(gamma=1.4):
    # eta=r/R, density/rho0=G, velocity/D=U, pressure/rho0/D^2=P.
    # E'=2 pi rho0 D^2 R^2 * integral [0.5 G U^2+P/(gamma-1)] eta d eta.
    def ode(z,y):
        logg,u,p,q=y
        g=np.exp(logg)
        a=u-z
        du=(2*p-gamma*p*u/z-g*a*u)/(gamma*p-g*a*a)
        dp=g*(u-a*du)
        return [-(du+u/z)/a,du,dp,-z*(g*u*u/2.+p/(gamma-1))]
    edge=[np.log((gamma+1)/(gamma-1)),2/(gamma+1),2/(gamma+1),0.]
    low=.025
    sol=solve_ivp(ode,(1.,low),edge,method='DOP853',rtol=1e-11,atol=2e-13,dense_output=True)
    if not sol.success:raise ArithmeticError(sol.message)
    last=sol.y[:,-1]
    integral=last[-1]+last[2]*low**2/(2*(gamma-1))
    beta=(2/(np.pi*integral))**.25
    # Follow a parcel from just inside the jump. d eta/d log(t/t_s)=(U-eta)/2.
    def drift(u,x):return (sol.sol(x[0])[1]-x[0])/2.
    grid=np.linspace(0,5.8,1401)
    parcel=solve_ivp(drift,(0,grid[-1]),[1.],method='DOP853',rtol=1e-11,atol=1e-13,t_eval=grid)
    assert parcel.y.min()>low
    ratio=sol.sol(parcel.y[0])[2]/edge[2]
    return beta,PchipInterpolator(grid,ratio)

def jump(gas,D,T=T0,P=P0,X=BASE):
    gas.TPX=T,P,X
    rho=gas.density
    h0=gas.enthalpy_mass
    c=gas.sound_speed
    if D<=c:raise ValueError('no shock at or below sonic speed')
    R=ct.gas_constant/gas.mean_molecular_weight
    def temp(r):return (P+rho*D**2*(1.-1/r))/(R*rho*r)
    def residual(r):
        gas.TP=temp(r),P
        return gas.enthalpy_mass-h0-.5*D**2*(1.-1./r**2)
    r=brentq(residual,1.0001,20.,xtol=1e-13)
    p=P+rho*D**2*(1.-1/r)
    gas.TPX=temp(r),p,X
    return dict(rho0=rho,compression=r,Mach=D/c,p_Pa=p,T_K=gas.T,energy_jump_residual_J_kg=float(gas.enthalpy_mass-h0-.5*D**2*(1.-1./r**2)))

def path(gas,line_J_m,radius_m,T=T0,P=P0,X=BASE,gamma=1.4):
    if line_J_m<=0 or radius_m<=0:raise ValueError('positive heat per length and radius required')
    gas.TPX=T,P,X
    rho=gas.density
    beta,shape=similarity(gamma)
    D=beta**2*np.sqrt(line_J_m/rho)/(2*radius_m)
    ts=radius_m/(2*D)
    j=jump(gas,D,T,P,X)
    if j['T_K']>gas.max_temp:raise ValueError(f"jump {j['T_K']:.0f} K exceeds {gas.max_temp:.0f} K chemistry limit")
    m2=j['Mach']**2
    duration=ts*(m2-1)
    pscale=(j['p_Pa']-P)/(1-1/m2)
    der=shape.derivative()
    # Strong-blast pressure shape with a finite-Mach correction. Tail joins ambient continuously.
    def pressure(t):
        if t>=duration:return P,0.
        t=max(t,0.)
        a=np.log1p(t/ts)
        u=ts/(t+ts)
        f=float(shape(a))
        return P+pscale*(u-1/m2)*f,pscale*((u-1/m2)*float(der(a))-u*f)/(ts+t)
    meta=dict(**j,speed_m_s=D,line_J_m=line_J_m,radius_m=radius_m,beta=beta,arrival_s=ts,duration_s=duration)
    return meta,pressure

def evolve(line_J_m,radius_m,*,X=BASE,T=T0,P=P0,gamma=1.4,reduced=True,
           rtol=2e-8,atol=2.e-21,reactive=True,tail_s=0.,method='BDF',sun=0.,ambient=False,pulse_s=0.,analytic=False,max_calls=80000,samples=241,angle=60.,albedo=.2):
    gas=gas_model(reduced)
    if pulse_s:
        from .pulse import ramp
        meta,pressure=ramp(gas,line_J_m,radius_m,T,P,X,gamma,pulse_s)
    else:
        meta,pressure=path(gas,line_J_m,radius_m,T,P,X,gamma)
    duration=meta['duration_s']
    if ambient:
        gas.TPX=T,P,X
        pressure=lambda t:(P,0.)
    if sun:
        from .photochemistry import Light
        light=Light(gas,sun,angle,albedo)
    W=gas.molecular_weights
    def elemental():
        return np.array([gas.elemental_mass_fraction(e) for e in gas.element_names])
    elements=elemental()
    initial=gas.enthalpy_mass
    n=gas.n_species
    state=np.r_[gas.T,gas.Y,0.]
    # h(T,Y)' = p'/rho. Last state integrates work separately to check the first law.
    calls=0
    def fun(t,z):
        nonlocal calls
        calls+=1
        if calls>max_calls:raise RuntimeError(f'evaluation budget at {t*1e6:.5g} us and {z[0]:.7g} K')
        p,dp=pressure(t)
        gas.set_unnormalized_mass_fractions(z[1:-1])
        gas.TP=z[0],p
        rate=gas.net_production_rates if reactive else np.zeros(n)
        work=dp/gas.density
        if sun:
            photo,radiated=light(gas)
            rate=rate+photo
            work+=radiated/gas.density
        heat=np.dot(gas.partial_molar_enthalpies,rate)/gas.density
        result=np.empty_like(z)
        result[0]=(work-heat)/gas.cp_mass
        result[1:-1]=rate*W/gas.density
        result[-1]=work
        return result
    def jac(t,z):
        from .jacobian import derivative
        p,dp=pressure(t)
        gas.set_unnormalized_mass_fractions(z[1:-1])
        gas.TP=z[0],p
        return derivative(gas,dp)
    if analytic and (sun or not reactive):raise ValueError('analytic Jacobian only for thermal rates')
    tol=np.r_[1e-7,np.full(n,atol),1e-6]
    times=tscale(meta,samples)
    rows=[]; evaluations=0
    if tail_s and tail_s<1.e-8:raise ValueError("choose tail of at least 10 ns")
    sections=[(0.,duration,times)]
    knot=pulse_s-meta['arrival_s']
    if 0<knot<duration:
        sections=[(0.,knot,np.r_[times[times<knot],knot]),(knot,duration,times[times>knot])]
    if tail_s:sections.append((duration,duration+tail_s,duration+np.geomspace(1e-9,tail_s,80)))
    for start,stop,logtimes in sections:
        if stop<=start:continue
        logtimes=np.r_[logtimes[logtimes<stop],stop] if logtimes[-1]<stop*.99999999999 else logtimes.copy()
        logtimes[-1]=stop
        sol=solve_ivp(fun,(start,stop),state,t_eval=logtimes,method=method,atol=tol,rtol=rtol,jac=jac if analytic else None)
        if not sol.success:raise RuntimeError(sol.message)
        evaluations+=sol.nfev
        state=sol.y[:,-1]
        for t,z in zip(sol.t,sol.y.T):
            p=pressure(t)[0]
            gas.set_unnormalized_mass_fractions(z[1:-1])
            gas.TP=z[0],p
            rows.append(dict(time_s=t,T_K=z[0],bar=p/1e5,density_kg_m3=gas.density,
                    energy_error_J_kg=gas.enthalpy_mass-initial-z[-1],
                    element_error=max(abs(elements-elemental())),min_mass_fraction=min(z[1:-1]),
                    **dict(zip(gas.species_names,gas.X))))
    meta.update(ambient=ambient,sun=sun,n_species=n,n_reactions=gas.n_reactions,nfev=evaluations,
            max_energy_error_J_kg=max(abs(r['energy_error_J_kg']) for r in rows),
            max_element_error=max(r['element_error'] for r in rows),
            min_Y=min(r['min_mass_fraction'] for r in rows))
    return meta,rows

def tscale(meta,samples=241):
    ts=meta['arrival_s']
    return ts*np.expm1(np.linspace(0.,np.log1p(meta['duration_s']/ts),samples))
