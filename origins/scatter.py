"""Reproducible flux sampling, dynamics and post-run connectivity. No reaction rules in propagation."""
from functools import lru_cache
import ctypes as ct
import os
import numpy as np
from scipy.constants import Boltzmann as KB, elementary_charge as EV, atomic_mass
from .pes import minimum,evaluate,library,ptrs,ptr,SURFACES
CONV=EV/atomic_mass*1.e-10
kB=KB/EV
GROUPS={'shock_N_O2':(62001,4096),'shock_O_N2':(62002,1024),'solar_O_N2':(62003,1024)}
def mass(key):
    return np.array([15.999,15.999,14.007]) if key.startswith('NO2') else np.array([15.999,14.007,14.007])
def ids(key):
    return (2,0,1) if key.startswith('NO2') else (0,1,2)
def direction(rng):
    u=rng.normal(size=3)
    return u/np.linalg.norm(u)
def draw(label,index,distribution):
    rng=np.random.default_rng(np.random.SeedSequence([GROUPS[label][0],index]))
    j=int(np.searchsorted(distribution['cdf'],rng.random()))
    T=distribution['T'][j]
    if label.endswith('_O2'):
        key=SURFACES[int(rng.choice(3,p=[1/6,2/6,3/6]))]
    else:key=SURFACES[3+int(rng.integers(2))]
    if key.startswith("NO2") and os.environ.get("ORIGINS_RUN_FIXED")=="1":key+="_fast"
    s,a,b=ids(key)
    m=mass(key)
    mu=m[s]*(m[a]+m[b])/m.sum()
    md=m[a]/2
    sigma=np.sqrt(kB*T*CONV/mu)
    dv=np.array([-rng.rayleigh(),*rng.normal(size=2)])*sigma
    # Independent canonical harmonic mode and two unconstrained thermal rotations.
    r0,k,_=minimum(key)
    axis=direction(rng)
    r=r0+rng.normal()*np.sqrt(kB*T/k)
    internal=rng.normal(size=3)*np.sqrt(kB*T*CONV/md)
    x=np.zeros((3,3));v=np.zeros_like(x)
    x[s,0]=6.;x[a]=.5*r*axis;x[b]=-x[a]
    v[s]=dv;v[a]=.5*internal;v[b]=-v[a]
    x-=np.average(x,axis=0,weights=m);v-=np.average(v,axis=0,weights=m)
    info=dict(group=label,number=int(index),surface=key,T_K=float(T),source_position=float(distribution['location'][j]),
        offset_A=float(6*np.linalg.norm(dv[1:])/np.linalg.norm(dv)),incoming_eV=float(.5*mu*dv@dv/CONV))
    return info,x,v

def integrate(key,x,v,dt=.1,limit=1200.,early=True):
    steps=int(round(limit/dt))
    if steps<1 or steps>400000 or dt<=0:raise ValueError('invalid integration step or limit')
    lib=library(key)
    solver=lib.integrate
    solver.argtypes=[ptr]*3+[ct.c_double,ct.c_double,ct.c_int,ct.c_int]+[ptr]*4
    solver.restype=None
    m=mass(key);x=np.asfortranarray(x,dtype='f8');v=np.asfortranarray(v,dtype='f8')
    if x.shape!=(3,3) or v.shape!=(3,3):raise ValueError('three atoms required')
    xyz=np.empty((steps+1,3,3))
    vel=np.empty_like(xyz)
    energies=np.empty((steps+1,2));used=np.zeros(1,dtype=np.int32)
    solver(*ptrs(x,v,m),CONV,dt,steps,int(early),*ptrs(xyz,vel,energies,used))
    k=used[0]+1
    return xyz[:k].transpose(0,2,1),vel[:k].transpose(0,2,1),energies[:k]
def reference(key,x,v,dt,limit):
    """Independent Python implementation of velocity Verlet for parity and timing."""
    steps=round(limit/dt);m=mass(key)[:,None]
    x=x.copy();v=v.copy()
    xyz=[];vel=[];ener=[]
    for i in range(steps+1):
        if i:
            v+=a*dt*.5
            x+=v*dt
        e,g=evaluate(key,x)
        a=-CONV*g/m
        if i:v+=a*dt*.5
        xyz.append(x.copy());vel.append(v.copy());ener.append([e,.5*np.sum(v*v*m)/CONV])
    return np.array(xyz),np.array(vel),np.array(ener)
def span(r,cutoff,dt):
    if np.min(r)>cutoff:return 0.,None
    good=r<=cutoff
    edges=np.flatnonzero(np.diff(good.astype('i1'),prepend=0,append=0)).reshape(-1,2)
    durations=edges[:,1]-edges[:,0]-1
    j=np.argmax(durations)
    return float(durations[j]*dt),float(edges[j,0]*dt)
@lru_cache(None)
def separated_atoms(key):
    return evaluate(key,np.array([[-100.,0.,0.],[0.,0.,0.],[100.,0.,0.]]))[0]
def inspect(meta,data,dt=.1):
    key=meta['surface']
    xyz,v,e=data
    m=mass(key);s,a,b=ids(key)
    if not np.isfinite(e).all() or np.abs(e).max()>100:raise ArithmeticError('nonphysical integration')
    drift=float(np.max(np.abs(e.sum(1)-e[0].sum())))
    p=np.einsum('tij,i->tj',v,m)
    dp=float(abs(p-p[0]).max())
    old=np.linalg.norm(xyz[-1,a]-xyz[-1,b])
    # Check both equivalent partners. A transient alignment alone cannot count as an exchange.
    choices=[]
    for i,j in ((a,b),(b,a)):
        r=np.linalg.norm(xyz[:,s]-xyz[:,i],axis=-1)
        dur,start=span(r,1.55,dt)
        vec=xyz[-1,j]-(m[s]*xyz[-1,s]+m[i]*xyz[-1,i])/(m[s]+m[i])
        dv=v[-1,j]-(m[s]*v[-1,s]+m[i]*v[-1,i])/(m[s]+m[i])
        far=float(np.linalg.norm(vec))
        product=(r[-1]<2.5 and old>2.5 and far>=6 and vec@dv>0)
        binding=None
        if product:
            q=xyz[-1].copy();q[j]=np.array([100.,100.,0.])
            vr=v[-1,s]-v[-1,i];mr=m[s]*m[i]/(m[s]+m[i])
            binding=float(evaluate(key,q)[0]-separated_atoms(key)+.5*mr*vr@vr/CONV)
        bound=bool(product and binding<0)
        choices.append(dict(cross_min_A=float(r.min()),partner=int(i),duration_fs=dur,contact_start_fs=start,
                    strict_fs=span(r,1.45,dt)[0],loose_fs=span(r,1.65,dt)[0],final_NO_A=float(r[-1]),
                    spectator_A=far,internal_eV=binding,asymptotic_NO=bound,exchange=bool(bound and dur>=20-1e-9)))
    best=max(choices,key=lambda q:(q['exchange'],q['asymptotic_NO'],q['duration_fs'],-q['cross_min_A']))
    vec=xyz[-1,s]-.5*(xyz[-1,a]+xyz[-1,b])
    dv=v[-1,s]-.5*(v[-1,a]+v[-1,b])
    departed=(old<=2.5 and vec@dv>0 and np.linalg.norm(vec)>=6)
    return dict(**meta,dt_fs=dt,elapsed_fs=(len(e)-1)*dt,steps=len(e)-1,
            drift_eV=drift,momentum_error=dp,quality=bool(drift<=.003 and dp<1.e-8),
            old_final_A=float(old),resolved=bool(departed or best['asymptotic_NO']),
            contact20=any(c['duration_fs']>=20.-1e-9 for c in choices),**best)
