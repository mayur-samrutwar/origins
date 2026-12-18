"""Fixed-temperature N + O2 rate benchmarks. All inputs are drawn before product classification."""
from replicate import *
from scipy.constants import Boltzmann, atomic_mass
def flux(T):
    mu=14.007*31.998/(14.007+31.998)*atomic_mass
    return np.pi*(6e-10)**2*np.sqrt(8*Boltzmann*T/(np.pi*mu))*1e6  # cm^3 per molecule per s
def baulch94(T):return 1.5e-14*T*np.exp(-3270/T)
def baulch05(T):return 9.7e-15*T**1.01*np.exp(-3120/T)
def experiment(T):
    if T==1200:return 2.0e-18*T**2.15*np.exp(-2557/T)
    if T==2880:return 2.6e-11
    raise ValueError('outside the chosen comparisons')
def one(job):
    T,i,dt=job
    d=dict(T=[T],cdf=[1.],location=[0.])
    meta,x,v=draw('shock_N_O2',i,d)
    meta['surface']=meta['surface'].removesuffix('_fast')+'_fast'
    meta['group']='isothermal_N_O2'
    data=integrate(meta['surface'],x,v,dt,5000.)
    return inspect(meta,data,dt)
def check(pool,T,first,n):
    directory=Path('evidence/benchmarks')
    directory.mkdir(parents=True,exist_ok=True)
    rows=[]
    for j,r in enumerate(pool.map(one,[(T,i,.05) for i in range(first,first+n)],chunksize=8),1):
        rows.append(r)
        if j%4096==0:print(T,j,flush=True)
    table(directory/f'{T}.csv',rows)
    flag=[r['number'] for r in rows if r['contact20'] or r['asymptotic_NO'] or not (r['quality'] and r['resolved'])]
    finer=list(pool.map(one,[(T,i,.025) for i in flag],chunksize=2))
    table(directory/f'{T}_check.csv',finer)
    sec={q['number']:q for q in finer}
    same=[r['number'] for r in rows if r['exchange'] and r['quality'] and sec[r['number']]['exchange']
           and sec[r['number']]['quality'] and sec[r['number']]['partner']==r['partner']]
    p=len(same)/n
    scale=flux(T)
    out=dict(temperature=T,attempts=n,nominal=sum(q['exchange'] for q in rows),confirmed=len(same),
             nominal_flags=sum(not q['quality'] for q in rows),retry_flags=sum(not q['quality'] for q in finer),
             censored=sum(not q['resolved'] for q in rows),repeat_censored=sum(not q['resolved'] for q in finer),
             rate_cm3_molecule_s=scale*p,Wilson_95=[r*scale for r in wilson(len(same),n)],
             Baulch_1994=baulch94(T),Baulch_2005=baulch05(T),experimental_comparator=experiment(T),matched_indices=same)
    save(directory/f'{T}.json',out)
    print({a:b for a,b in out.items() if a!='matched_indices'},flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        check(pool,1200,50000,32768)
        check(pool,2880,90000,16384)
