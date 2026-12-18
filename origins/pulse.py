"""Sensitivity to finite deposition. Quasi-similarity interpolation, not a plasma model."""
import numpy as np
from .shock import jump,similarity

def ramp(gas,E,r,T,P,X,gamma,width):
    if width<=0 or E<=0 or r<=0:raise ValueError('positive energy, radius and width required')
    gas.TPX=T,P,X
    beta,shape=similarity(gamma)
    C=beta**2*np.sqrt(E/gas.density)
    ts=r*r/C
    def invert(u):
        if u>=2*width/3:return u+width/3
        return (1.5*u*np.sqrt(width))**(2./3)
    ta=invert(ts)
    fraction=min(ta/width,1.)
    speed=C/(2*r)*np.sqrt(fraction)
    K=C/(4*gas.sound_speed**2)
    tstop=K+width/3 if K>=2*width/3 else (1.5*K)**2/width
    j=jump(gas,speed,T,P,X)
    if j['T_K']>gas.max_temp:raise ValueError('outside thermodynamic fit')
    duration=tstop-ta
    der=shape.derivative()
    coef=(j['p_Pa']-P)/(j['Mach']**2-1.)
    def pressure(t):
        if t>=duration:return P,0.
        u=ta+max(0.,t)
        if u<width:
            f=u/width
            A=2*u*np.sqrt(f)/3.
            dlog=1.5/u
            m2=K*f/A
            dm=-m2/(2*u)
        else:
            A=u-width/3
            dlog=1./A
            m2=K/A
            dm=-m2/A
        z=np.log(A/ts)
        if z>5.8:raise ValueError('parcel outside similarity range')
        return P+coef*(m2-1)*float(shape(z)),coef*(float(der(z))*dlog*(m2-1)+float(shape(z))*dm)
    return dict(**j,speed_m_s=speed,line_J_m=E,radius_m=r,beta=beta,arrival_s=ta,duration_s=duration,
        pulse_width_s=width,deposited_at_arrival=fraction),pressure
