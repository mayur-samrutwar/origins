"""ctypes bridge to five isolated Fortran potential surfaces. Use processes, never simultaneous threads."""
from functools import lru_cache
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
ROOT=Path(__file__).resolve().parent.parent
SURFACES=['NO2_2Ap','NO2_4Ap','NO2_6Ap','N2O_3Ap','N2O_3App']
ptr=ct.c_void_p
def ptrs(*arr):
    return [v.ctypes.data_as(ptr) for v in arr]
@lru_cache(None)
def library(key):
    if key not in ['NO2_2Ap_fixed','NO2_2Ap_fixed_nn']+[a+'_fast' for a in SURFACES[:3]]+SURFACES+[a+'_nn' for a in SURFACES[:3]]+[a+'_sparse' for a in SURFACES[3:]]: raise ValueError('unknown potential')
    lib=ct.CDLL(str(ROOT/'build'/(key+'_ZV.so')))
    lib.pes_.argtypes=[ptr]*5
    lib.pes_.restype=None
    if key.endswith('_nn'):
        data=str(ROOT/'inputs'/'alternative').encode()
        if len(data)>=1024:raise ValueError('data path too long')
        lib.pes_init_.argtypes=[ct.c_char_p,ct.c_size_t]
        lib.pes_init_.restype=None
        lib.pes_init_(data.ljust(1024,b' '),1024)
    return lib
def evaluate(key,x):
    """eV and eV per angstrom derivative in OON or ONN order."""
    coords=np.asfortranarray(x,dtype='float64')
    if coords.shape!=(3,3):raise ValueError('require three atoms')
    v=np.empty(1);g=np.empty_like(coords,order='F');d=np.empty_like(g);one=np.array([1],dtype=np.int32)
    library(key).pes_(*ptrs(coords,one,v,g,d))
    return float(v[0]),np.ascontiguousarray(g)

@lru_cache(None)
def minimum(key):
    def energy(r):
        x=np.array([[-.5*r,0.,0.],[.5*r,0.,0.],[100.,0.,0.]])
        if key.startswith('N2O'):x=x[[2,0,1]]
        return evaluate(key,x)[0]
    res=minimize_scalar(energy,bounds=(.98,1.45),method='bounded',options={'xatol':1e-11})
    k=(energy(res.x+.0001)-2*res.fun+energy(res.x-.0001))/1e-8
    return res.x,k,res.fun
def check(key):
    x=np.array([[.02,.23,-.13],[1.31,-.1,.32],[1.45,1.24,.0]])
    h=1e-5
    e,g=evaluate(key,x)
    fd=np.array([(evaluate(key,x+h*v)[0]-evaluate(key,x-h*v)[0])/(2*h) for v in np.eye(9).reshape(9,3,3)]).reshape(3,3)
    swap=[1,0,2] if key.startswith('NO2') else [0,2,1]
    e1,g1=evaluate(key,x[swap])
    return dict(r0_A=minimum(key)[0],curvature_eV_A2=minimum(key)[1],E_asymptote_eV=minimum(key)[2],fd_error=float(np.abs(fd-g).max()),
      force_sum=float(abs(g.sum(0)).max()),swap_E=float(abs(e1-e)),swap_grad=float(abs(g1[swap]-g).max()))
if __name__=='__main__':
    for key in SURFACES:print(key,check(key))
