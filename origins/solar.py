"""Plane-parallel direct beam plus two diffuse streams. All rates are primary events,
not downstream molecular inventories. Columns indexed from the ground upward."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.constants import h,c
import h5py
from .column import GASES,load,epoch0
from .common import distribution

INPUT=Path(__file__).resolve().parents[1]/'inputs'
MD=1/np.sqrt(3.)

def exprel(lam,t):
    return np.divide(-np.expm1(-lam*t),lam,out=t.copy(),where=lam!=0.)

def layer(absorb,ray,mu):
    """Exact uniform-layer R,T and distributed direct-to-diffuse source.
    Symmetric scattering closes the lowest two moments of Rayleigh scattering.
    Use decaying exponentials throughout, including optically thick layers.
    """
    tau=absorb+ray
    omega=np.divide(ray,tau,out=np.zeros_like(tau),where=tau>0)
    k=np.sqrt(np.maximum(0,1.-omega))/MD
    a=(1.-omega/2)/MD
    b=omega/(2*MD);q=1./mu
    z=np.exp(-k*tau)
    J=exprel(2*k,tau)
    scale=2./(1.+z*z+2.*a*J)
    R=scale*b*J
    T=scale*z
    d=np.exp(-q*tau)
    F=exprel(k+q,tau)
    G=np.exp(-np.minimum(k,q)*tau)*exprel(np.abs(k-q),tau)
    # Direct source integrated against both outgoing boundary Green functions.
    sd=G+z*F+np.divide(G-z*F,k*MD,out=np.zeros_like(tau),where=k>0)
    su=F+z*G+np.divide(F-z*G,k*MD,out=np.zeros_like(tau),where=k>0)
    sd*=omega*q*scale/4
    su*=omega*q*scale/4
    # Series limit in a conservative slab. Thin layers also avoid cancellation.
    mask=(k*tau<1e-7)
    x=tau[mask]
    f=-np.expm1(-q*x)/q
    m=(f-x*d[mask])/q
    m=np.where(q*x<1.e-4,x*x*(.5-q*x/3+(q*x)**2/8),m)
    fac=omega[mask]*q*T[mask]*.5
    sd[mask]=fac*(f+m/MD)
    su[mask]=fac*(f+(x*f-m)/MD)
    return R,T,d,sd,su

def transport(absorb,ray,mu,albedo,cache=None):
    """Adding method with Lambertian ground. Unit incident horizontal flux."""
    if not 0<=albedo<=1 or not 0<mu<=1:raise ValueError('bad albedo or zenith')
    R,T,d,f,b=layer(absorb,ray,mu) if cache is None else cache
    count,nb=R.shape
    shape=(count+1,nb)
    r=np.empty(shape);s=np.empty(shape);r[0]=albedo;s[0]=albedo
    m=np.empty_like(R);n=np.empty_like(R)
    for j in range(count):
        den=1-R[j]*r[j]
        m[j]=T[j]/den
        n[j]=(f[j]+R[j]*s[j]*d[j])/den
        r[j+1]=R[j]+T[j]*r[j]*m[j]
        s[j+1]=b[j]+T[j]*(r[j]*n[j]+s[j]*d[j])
    direct=np.empty(shape);down=np.empty(shape)
    direct[-1]=1.;down[-1]=0.
    for j in range(count-1,-1,-1):
        direct[j]=d[j]*direct[j+1]
        down[j]=m[j]*down[j+1]+n[j]*direct[j+1]
    up=r*down+s*direct
    # Layer absorption from input minus output with a thin-absorption limit.
    lost=np.diff(direct+down-up,axis=0)
    lost[absorb==0]=0.
    thin=(absorb>0)&(absorb+ray<1e-6)
    act=direct/mu+(down+up)/MD
    lost[thin]=(absorb*.5*(act[1:]+act[:-1]))[thin]
    if np.min(lost)<-1.e-10:raise ValueError('negative absorption')
    lost=np.maximum(lost,0)
    return dict(direct=direct,down=down,up=up,lost=lost)

@lru_cache(None)
def spectral(bin_nm=.1,profile="archive",include_optics=False):
    d=load()
    a=epoch0(d)
    if profile not in ("archive","no_ozone","no_oxygen"):raise ValueError("unknown profile")
    if profile!="archive":
        x=a['x']
        x[:,6]=0.
        if profile=="no_oxygen":x[:,5]=0.
        x[:,0]=1.-x[:,1:].sum(1)
    lo=d['low_nm'];hi=d['high_nm'];nm=(lo+hi)*.5
    if bin_nm!=.1:
        if bin_nm not in (.025,.05,.2):raise ValueError('supported spectral intervals are 0.2, 0.1, 0.05, and 0.025 nm')
        from scipy.integrate import cumulative_trapezoid
        w,p=np.load(INPUT/'sky'/'solar_detail.npz')['solar'].T
        edge=np.linspace(100.,500.,round(400/bin_nm)+1)
        integral=cumulative_trapezoid(p,w,initial=0)
        indices=np.clip(np.searchsorted(w,edge)-1,0,len(w)-2)
        val=integral[indices]+.5*(edge-w[indices])*(p[indices]+np.interp(edge,w,p))
        lo=edge[:-1];hi=edge[1:];new=.5*(lo+hi)
        for prop in ['ray_cm2','abs_cm2']:
            d[prop]=np.stack([np.interp(new,nm,v) for v in d[prop]])
        nm=new
        d['sun_W_m2_nm']=np.diff(val)*1.e-3/bin_nm
    sig=d['abs_cm2'].copy()
    branches={}
    errors={}
    for i,species in enumerate(GASES):
        file=INPUT/'photo'/(species+'.h5')
        if not file.exists():continue
        with h5py.File(file) as f:
            w=f['wavelengths'][:].astype(float)
            y=f['photodissociation-qy']
            ys={name:np.interp(nm,y['wavelengths'][:],y[name][:]) for name in y.keys() if name!='wavelengths'}
            xs=np.interp(nm,w,f['photoabsorption'][:],left=0,right=0)
            diss=np.interp(nm,w,f['photodissociation'][:],left=0,right=0)
            errors[species]=dict(capped_bins=int((diss>xs).sum()),max_correction_cm2=float(np.max(np.abs(np.maximum(diss-xs,0)))))
            sig[i]=xs
            norm=sum(ys.values())
            for name,p in ys.items():
                branches[name]=(i,np.minimum(xs,diss)*p/norm)
    col=a['density'][:,None]*1e5*a['x']
    absorb=col@sig
    ray=col@d['ray_cm2']
    photons=d['sun_W_m2_nm']*(hi-lo)*nm*1e-9/(h*c)
    result=a,nm,absorb,ray,photons,col,branches,errors
    if include_optics:
        return (*result,sig,d['ray_cm2'])
    return result

def calculate(angle=60.,albedo=.2,scale=1.,streams=True,bin_nm=.1,profile="archive",directions=0):
    if not 0<=angle<=85. or scale<0:raise ValueError('out of range')
    air,wave,absorb,ray,photons,col,branches,err=spectral(bin_nm,profile)
    mu=np.cos(np.deg2rad(angle))
    beam=photons*scale*mu
    if streams:
        if directions:
            from .ordinates import solve_column
            s=solve_column(absorb,ray,mu,albedo,directions)
        else:s=transport(absorb,ray,mu,albedo)
        lost=s['lost']
        closure=lost.sum(0)+(1-albedo)*(s['direct'][0]+s['down'][0])+s['up'][-1]-1
    else:
        tau=(absorb+ray)/mu
        D=np.exp(-np.vstack([np.cumsum(tau[::-1],axis=0)[::-1],np.zeros_like(tau[0])]))
        s=dict(direct=D,down=np.zeros_like(D),up=np.zeros_like(D))
        lost=np.divide(absorb,absorb+ray,out=np.zeros_like(absorb),where=(absorb+ray)>0)*(-np.expm1(-tau))*D[1:]
        closure=lost.sum(0)+D[0]+(D[1:]*(1-np.exp(-tau))-lost).sum(0)-1
    # Multiply the actinic field by the absorbing column and channel-specific cross sections.
    A=np.divide(lost*beam,absorb,out=np.zeros_like(absorb),where=absorb>0)
    rates={}
    for name,(i,sigma) in branches.items():
        rates[name]=col[:,i]*(A@sigma)
    def count(product):
        return sum(name.split(' => ')[1].split(' + ').count(product)*v for name,v in rates.items())
    primary=count('O')
    excited=count('O1D')
    # Competition after excited oxygen production. cm^3 molecule^-1 s^-1.
    x=air['x'];T=air['T']
    loss=np.stack([1.8e-11*np.exp(110/T)*x[:,0],7.4e-11*np.exp(120/T)*x[:,1],
          2.2e-10*x[:,2],1.5e-10*x[:,3],3.2e-11*np.exp(70/T)*x[:,5]])*air['density']
    lifetime=1./(loss.sum(0)+1./110.)
    to_water=excited*loss[2]*lifetime
    quench=excited*(loss[0]+loss[1]+loss[4])*lifetime
    thermal=primary+quench
    # Conditional on thermalization and a nitrogen partner. This does not predict the
    # number of collisions during the atom's lifetime.
    if thermal.sum()>0:dist=distribution(thermal*x[:,0],T,air['z'])
    else:dist=None
    band=(wave>=200)&(wave<300)
    report=dict(angle_deg=angle,albedo=albedo,scale=scale,diffuse=streams,
        incoming_200_300=float(beam[band].sum()),ground_direct_200_300=float((s['direct'][0]*beam)[band].sum()),
        ground_diffuse_200_300=float((s['down'][0]*beam)[band].sum()),
        max_photon_residual=float(abs(closure).max()),max_photon_weighted_residual=float(np.abs(closure*beam).sum()/max(beam.sum(),1)),
        primary_ground_O=primary.sum(),excited_O1D=excited.sum(),quench_to_O=quench.sum(),
        OH_from_water_O1D=2*to_water.sum(),primary_OH=count('OH').sum(),
        primary_H=count('H').sum(),peak_source_km=air['z'][np.argmax(thermal)] if dist else None,
        dissociations_m2_s={k:float(v.sum()) for k,v in rates.items()},cross_section_clips=err)
    layers=[dict(km_mid=z,T_K=T[j],bar=air['p'][j],new_thermal_O=thermal[j],O1D=excited[j],
            O1D_water_events=to_water[j],primary_O=primary[j],lifetime_O1D_s=lifetime[j],
            primary_OH=count('OH')[j],**{k:v[j] for k,v in rates.items()}) for j,z in enumerate(air['z'])]
    spectrum=np.column_stack((wave,beam,s['direct'][0]*beam,s['down'][0]*beam,s['up'][-1]*beam,lost.sum(0)*beam))
    return report,dist,layers,spectrum
