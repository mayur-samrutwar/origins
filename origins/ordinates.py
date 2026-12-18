"""Plane-parallel scalar Rayleigh transfer in flux variables, no polarization.
A thin slab uses a [3/3] Pade approximant, thick slabs use adding and doubling.
Inputs are (layers from bottom up, wavelength); incident horizontal flux is one.
"""
import numpy as np
from numpy.linalg import solve

def directions(n):
    if n==1:return np.array([1/np.sqrt(3.)]),np.ones(1)
    roots,w=np.polynomial.legendre.leggauss(n)
    return (1+roots)*.5,w*.5

def slab(absorb,ray,beam,n,hmax=.10):
    z,w=directions(n)
    tau=absorb+ray
    om=np.divide(ray,tau,out=np.zeros_like(ray),where=tau>0)
    split=np.maximum(0,np.ceil(np.log2(np.maximum(1.,tau/(min(beam,z[0])*hmax))))).astype(int)
    depth=np.ldexp(tau,-split)
    p2=lambda x:(3*x*x-1)*.5
    phase=1+.5*p2(z[:,None])*p2(z)
    gain=(om[:,None,None]*.5*w[:,None])*phase/z
    s=(om[:,None,None]*.5*w[:,None])*(1+.5*p2(z[:,None])*p2(beam))/beam
    # State [diffuse down, diffuse up, direct]. Angular weights are in each flux.
    A=np.zeros((len(tau),2*n+1,2*n+1))
    A[:,:n,:n]=gain-np.diag(1/z)
    A[:,:n,n:2*n]=gain
    A[:,:n,-1:]=s
    A[:,n:2*n,:n]=-gain
    A[:,n:2*n,n:2*n]=-A[:,:n,:n]
    A[:,n:2*n,-1:]=-s
    A[:,-1,-1]=-1./beam
    A*=depth[:,None,None]
    I=np.eye(2*n+1)
    A2=A@A
    v=I+.1*A2
    u=A@(.5*I+A2/120)
    L=solve(v-u,v+u)
    # Solve once for reflection, transmission and direct-to-up source.
    I=np.eye(n)
    block=solve(L[:,n:2*n,n:2*n],np.concatenate((-L[:,n:2*n,:n],np.broadcast_to(I,gain.shape),-L[:,n:2*n,-1:]),axis=2))
    R,T,b=block[:,:,:n].copy(),block[:,:,n:2*n].copy(),block[:,:,-1:].copy()
    f=L[:,:n,-1:]+L[:,:n,n:2*n]@b
    d=np.exp(-depth[:,None,None]/beam)
    for power in range(int(split.max())):
        ii=np.flatnonzero(split>power)
        r,t,down,up,dd=R[ii],T[ii],f[ii],b[ii],d[ii]
        G=solve(I-r@r,np.concatenate((t,down+r@(up*dd)),axis=2))
        G0,m=G[:,:,:n],G[:,:,n:]
        R[ii]=r+t@(r@G0)
        T[ii]=t@G0
        b[ii]=up+t@(r@m+up*dd)
        f[ii]=t@m+down*dd
        d[ii]=dd*dd
    return R,T,d,f,b

def block(absorb,ray,beam,albedo,n,hmax):
    count,nw=absorb.shape
    z,w=directions(n)
    u=w*z/(w@z)
    r=np.broadcast_to(albedo*u[:,None],(nw,n,n))
    s=r[:,:,:1]
    I=np.eye(n)
    # Batch layer exponentials across wavelengths; accumulate the reflecting stack.
    rt=[q.reshape(count,nw,*q.shape[1:]) for q in slab(absorb.ravel(),ray.ravel(),beam,n,hmax)]
    coeff=[]
    for j in range(count):
        R,T,d,f,b=[q[j] for q in rt]
        G=solve(I-R@r,np.concatenate((T,f+R@(s*d)),axis=2))
        M,v=G[:,:,:n],G[:,:,n:]
        coeff.append((M,v,r,s,d))
        s=b+T@(r@v+s*d)
        r=R+T@(r@M)
    direct=np.ones((count+1,nw))
    down=np.zeros_like(direct)
    up=np.zeros_like(direct)
    up[-1]=s.sum(axis=1)[:,0]
    D=np.zeros_like(s)
    B=np.ones((nw,1,1))
    for j in range(count-1,-1,-1):
        M,v,r,s,d=coeff[j]
        D=M@D+v*B
        B=B*d
        U=r@D+s*B
        direct[j]=B[:,0,0]
        down[j]=D.sum(axis=1)[:,0]
        up[j]=U.sum(axis=1)[:,0]
    lost=np.diff(direct+down-up,axis=0)
    lost[absorb==0]=0.
    if lost.min() < -1.e-9:raise ArithmeticError('nonconservative solution')
    return direct,down,up,np.maximum(lost,0.)

def solve_column(absorb,ray,beam,albedo,n=4,hmax=.10):
    if not 1<=n<=12 or not 0<beam<=1 or not 0<=albedo<=1:raise ValueError('invalid transfer settings')
    batch=min(192,max(8,1600//n**2))
    out=[block(absorb[:,i:i+batch],ray[:,i:i+batch],beam,albedo,n,hmax) for i in range(0,absorb.shape[1],batch)]
    return dict(zip(['direct','down','up','lost'],[np.hstack(seq) for seq in zip(*out)]))
