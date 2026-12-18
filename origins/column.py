"""Clear-sky direct photon transport through prescribed layers. No diffuse light or photochemical yields."""
from pathlib import Path
import numpy as np
from scipy.constants import Boltzmann as k, h,c, R

DATA=Path(__file__).resolve().parents[1]/'inputs'/'sky'/'epoch0.npz'
GASES='N2 CO2 H2O CH4 SO2 O2 O3 H2S'.split()
M=np.array([28.014,44.009,18.015,16.043,64.058,31.998,47.997,34.076])/1000

def load():
    with np.load(DATA,allow_pickle=False) as x:
        if list(x['species'])!=GASES:raise ValueError('column order')
        return {k:x[k] for k in x.files}

def saturation(T):
    """Murphy and Koop 2005, eq. 7 ice and eq. 10 liquid, Pa."""
    T=np.asarray(T)
    if np.any((T<111)|(T>332)):raise ValueError('outside supported saturation temperature range')
    ln=np.log(T)
    ice=9.550426-5723.265/T+3.53068*ln-.00728332*T
    liq=54.842763-6763.22/T-4.210*ln+.000367*T+np.tanh(.0415*(T-218.8))*(53.878-1331.22/T-9.44523*ln+.014025*T)
    return np.exp(np.where(T<273.16,ice,liq))

def co2_mmol_kg(T,pbar):
    """Dilute pure water diagnostic. NIST Chemistry WebBook, k0 .034 and B 2400."""
    if T<273.15 or T>303.15:return None
    return float(34.*np.exp(2400.*(1./T-1./298.15))*pbar)

def epoch0(d,n=100,balance=True):
    air=d['air_cgs'];mix=d['mix_cgs']
    z,T,density,p=air[1:n+1].T
    x=np.column_stack([np.interp(z,mix[:,0],q) for q in mix[:,1:].T])
    if balance:x[:,0]=1-x[:,1:].sum(1)
    return dict(z=z/1e5,T=T,p=p,density=density,x=x,T0=air[0,1],p0=air[0,3],x0=x[0].copy())

def hydrostatic(cfg):
    """One km layers, constant gravity, prescribed temperature and humidity and a cold trap."""
    n=cfg['layers'];z=np.arange(n)+.5
    T0=cfg['surface_K'];p0=cfg['surface_bar'];lapse=cfg['lapse_K_km']
    g=cfg['gravity_m_s2'];rh=cfg['relative_humidity'];floor=cfg['temperature_floor_K']
    if not (0<=rh<=1 and g>0 and p0>0 and lapse>=0 and floor<=T0):raise ValueError('nonphysical user profile')
    dry=cfg['dry_mole_fractions']
    if set(dry)-set(GASES[1:]) or 'H2O' in dry:raise ValueError('N2 is residual and water is set by humidity')
    mix=np.array([dry.get(key,0.) for key in GASES],float)
    mix[0]=1-mix.sum()
    if min(mix)<0 or not np.all(np.isfinite(mix)):raise ValueError('bad dry fractions')
    T=np.maximum(floor,T0-lapse*z)
    partial=saturation(T)*rh
    x=np.zeros((n,8)); p=np.zeros(n)
    prev=p0*1.e5
    cap=float(saturation(T0))*rh/prev
    if cap>=1:raise ValueError('boiling or incompatible humidity')
    x0=mix*(1-cap);x0[2]=cap
    for j in range(n):
        # Iterate the hydrostatic half-step and local water concentration consistently.
        pm=prev
        for _ in range(10):
            water=min(partial[j]/pm,cap)
            x[j]=mix*(1.-water);x[j,2]=water
            pm=prev*np.exp(-g*(x[j]@M)*500/(R*T[j]))
        cap=water;p[j]=pm
        prev=(pm/prev)*pm
    return dict(z=z,T=T,p=p/1.e5,density=p/(k*T)*1.e-6,x=x,T0=T0,p0=p0,x0=x0)

def profile(d,cfg):
    if not isinstance(cfg['layers'],int) or not 1<=cfg['layers']<=100:raise ValueError('choose 1 to 100 layers')
    if cfg['profile']=='epoch0':
        extra=set(cfg)-set(['profile','name','layers','zenith_deg','stellar_scale','orbit_au','spectrum_file'])
        if extra:raise ValueError('prescribed profile cannot use overrides '+str(extra))
        return epoch0(d,cfg['layers'])
    if cfg['profile']=='hydrostatic':return hydrostatic(cfg)
    raise ValueError('unknown profile')

def radiation(d,cfg,atm,spectrum=None):
    angle=cfg['zenith_deg']
    if not 0<=angle<=85 or not cfg['orbit_au']>0 or cfg['stellar_scale']<0:raise ValueError('bad illumination')
    mu=np.cos(np.deg2rad(angle))
    wave=.5*(d['low_nm']+d['high_nm']);width=d['high_nm']-d['low_nm']
    power=d['sun_W_m2_nm'] if spectrum is None else np.asarray(spectrum)
    if power.shape!=wave.shape or not np.isfinite(power).all() or min(power)<0:raise ValueError('invalid stellar input')
    power=power*cfg['stellar_scale']/cfg['orbit_au']**2
    # Horizontal plane. Incoming photons per 0.1 nm bin, m^-2 s^-1.
    incoming=mu*power*width*(wave*1e-9)/(h*c)
    species_column=atm['density'][:,None]*1.e5*atm['x'] # molecules per cm^2
    a=species_column@d['abs_cm2']/mu;b=species_column@d['ray_cm2']/mu
    opt=a+b
    # Input is ordered bottom to top. Propagate the direct beam downward.
    above=np.cumsum(opt[::-1],axis=0)[::-1]
    edges=incoming*np.exp(-np.vstack((above,np.zeros_like(above[:1]))))
    lost=edges[1:]*(-np.expm1(-opt))
    weighted=np.divide(lost,opt,out=np.zeros_like(lost),where=opt>0)
    # Partition primary absorptions by molecule, conserving the direct-beam photon budget.
    photo=species_column*(weighted@d['abs_cm2'].T)/mu
    scatter=weighted*b
    closure=edges[0]+(weighted*a+scatter).sum(0)-incoming
    return dict(mu=mu,wave=wave,width=width,power=power,column=species_column,
          top=incoming,transmission=np.exp(-above[0]),edges=edges,absorption=photo,scattered=scatter,
          closure=closure)

def direct_sum(column_cm2,extinction,mu,incident):
    return np.exp(-((column_cm2@extinction)/mu[:,None]))@incident

def benchmark_reference(d):
    lo,hi,center,to,direct=d['ref_bins'].T
    a=epoch0(d,64,balance=False)
    col=a['density']*1.e5@a['x']
    chk=np.exp(-2*col@(d['ref_abs']+d['ref_ray']))
    expected=direct/to
    mask=(center>=200)&(center<=500)
    ae=abs(chk[mask]-expected[mask])
    integrated=np.sum(d['sun_W_m2_nm']*(d['high_nm']-d['low_nm']))
    ref=np.sum(d['ref_sun'][:,2]*1.e-3)
    return dict(comparison='shared inputs, original N2, 64 km, 60 deg, 200 to 500 nm direct transmission',
            bins=int(mask.sum()),max_abs=float(ae.max()),mean_abs=float(ae.mean()),solar_integral_W_m2=float(integrated),
            solar_ref_W_m2=float(ref),relative_solar_difference=float(abs(integrated/ref-1)))
