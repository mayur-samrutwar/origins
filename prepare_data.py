"""Rebuild compact offline inputs from the pinned Ranjan & Sasselov archive."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid
COMMIT='cbe45907d7aeb4ae1de1380be9b3b57df7a46ede'
URL='https://raw.githubusercontent.com/sukritranjan/ranjansasselov2016b/'+COMMIT+'/'
HERE=Path(__file__).resolve().parent/'inputs'/'sky'
GASES='N2 CO2 H2O CH4 SO2 O2 O3 H2S'.split()

def check(root,download):
    root.mkdir(parents=True,exist_ok=True)
    checks={}
    for f in json.loads((HERE/'files.json').read_text()):
        p=root/Path(f['path']).name
        if download and not p.exists():
            with urllib.request.urlopen(URL+f['path'],timeout=60) as response:blob=response.read()
        else:blob=p.read_bytes()
        if hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()!=f['sha']:
            raise ValueError('Input checksum failure '+str(p))
        if not p.exists():p.write_bytes(blob)
        checks[f['path']]=hashlib.sha256(blob).hexdigest()
    (HERE/'sha256.json').write_text(json.dumps(checks,indent=2))
def means(data,lo,hi):
    """Exact integral of the piecewise linear interpolant in each bin."""
    x,y=data.T
    unique,counts=np.unique(x,return_counts=True)
    if len(x)!=len(unique) or np.any(np.diff(x)<0):
        y=np.bincount(np.searchsorted(unique,x),weights=y)/counts
        x=unique
    if min(lo)<x[0] or max(hi)>x[-1] or np.any(hi<=lo):raise ValueError('out of domain')
    acc=cumulative_trapezoid(y,x,initial=0)
    def integral(edges):
        j=np.clip(np.searchsorted(x,edges)-1,0,len(x)-2)
        return acc[j]+(edges-x[j])*.5*(y[j]+np.interp(edges,x,y))
    return np.maximum(0.,(integral(hi)-integral(lo))/(hi-lo))
def make(root):
    air=np.loadtxt(next(root.glob('*atmosphereprofile.dat')),skiprows=2)
    mix=np.loadtxt(next(root.glob('*mixingratios_v2.dat')),skiprows=2)
    ref=np.loadtxt(root/'rugheimer_earth_epoch0.dat',skiprows=1)
    sol=np.loadtxt(root/'claire_youngsun_highres.dat',skiprows=1)
    np.savez_compressed(HERE/'solar_detail.npz',solar=sol[sol[:,0]<=501.])
    gen=np.loadtxt(root/'general_spectral_input.dat',skiprows=1)
    gases=[np.loadtxt(root/('composite_xc_extended_'+g.lower()),skiprows=1) for g in GASES]
    def cross(lo,hi,k):
        return np.stack([means(v[:,[0,k]],lo,hi) for v in gases])
    # Use 0.1 nm bins to reduce artefacts near steep UV absorption edges. Average before attenuation.
    lo=np.arange(1000,5000)/10;hi=lo+.1
    rlo,rhi=ref[:,:2].T
    pack=dict(air_cgs=air,mix_cgs=mix,species=np.array(GASES),low_nm=lo,high_nm=hi,
        sun_W_m2_nm=means(sol,lo,hi)*1.e-3,abs_cm2=cross(lo,hi,2),ray_cm2=cross(lo,hi,3),
        ref_bins=ref[:,[0,1,2,3,8]],ref_abs=cross(rlo,rhi,2),ref_ray=cross(rlo,rhi,3),
        ref_sun=gen[:,[0,1,3]])
    if not all(np.isfinite(x).all() for k,x in pack.items() if k!='species'):raise ValueError('nonfinite')
    np.savez_compressed(HERE/'epoch0.npz',**pack)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--fetch',action='store_true')
    a=p.parse_args();check(a.directory,a.fetch);make(a.directory)
