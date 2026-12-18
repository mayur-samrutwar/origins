"""Independent confirmation plus two deliberately separate model diagnostics."""
from batch import *
from scipy.constants import hbar
ROOT=Path('evidence/replication')
def simulate(arg):
    i,dt,mode=arg
    name='shock_N_O2'
    meta,x,v=draw(name,i,dist(name));key=meta['surface']
    if mode=='quantized':
        rng=np.random.default_rng(np.random.SeedSequence([919191,i]))
        r0,k,_=minimum(key)
        m=mass(key)[0]*.5
        spacing=hbar*np.sqrt(k*EV*1.e20/(m*atomic_mass))/EV
        level=rng.geometric(-np.expm1(-spacing/(kB*meta['T_K'])))-1
        E=spacing*(level+.5)
        n=x[0]-x[1];r=np.linalg.norm(n);n/=r
        phase=rng.uniform(0,2*np.pi)
        dr=r0+np.sqrt(2*E/k)*np.cos(phase)-r
        dv=np.sqrt(2*E*CONV/m)*np.sin(phase)-(v[0]-v[1])@n
        x[0]+=.5*dr*n;x[1]-=.5*dr*n
        v[0]+=.5*dv*n;v[1]-=.5*dv*n
        meta.update(initial_vibrational_state=int(level),quantized_harmonic_eV=E)
    data=integrate(key,x,v,dt,1200.,mode!='long')
    result=inspect(meta,data,dt)
    if mode=='long':
        result['late_max_NO_A']=float(np.max(np.linalg.norm(data[0][-4000:,2]-data[0][-4000:,result['partner']],axis=1)))
    return result
def wilson(k,n):
    z=1.95996398454;p=k/n;b=1+z*z/n
    center=(p+z*z/(2*n))/b
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/b
    return [center-half,center+half]
def sample(pool,mode,inds,dt):
    start=time.perf_counter()
    rows=[]
    for n,row in enumerate(pool.map(simulate,[(i,dt,mode) for i in inds],chunksize=16),1):
        rows.append(row)
        if n%4096==0:print(mode,n,round(time.perf_counter()-start,3),flush=True)
    table(ROOT/(mode+'.csv'),rows)
    keep=[r['number'] for r in rows if r['asymptotic_NO'] or r['contact20'] or not r['quality']]
    extra=list(pool.map(simulate,[(i,dt*.5,mode) for i in keep],chunksize=3))
    if extra:table(ROOT/(mode+'_half.csv'),extra)
    repeat={r['number']:r for r in extra}
    ok=[r['number'] for r in rows if r['exchange'] and r['quality'] and repeat[r['number']]['quality']
        and repeat[r['number']]['exchange'] and repeat[r['number']]['partner']==r['partner']]
    result=dict(attempts=len(rows),nominal=sum(r['exchange'] for r in rows),confirmed=len(ok),
        nominal_flags=sum(not r['quality'] for r in rows),retry_flags=sum(not r['quality'] for r in extra),
        censored=sum(not r['resolved'] for r in rows),confirmed_fraction=len(ok)/len(rows),
        Wilson_95=wilson(len(ok),len(rows)),matched_indices=ok,steps=sum(r['steps'] for r in rows),wall_s=time.perf_counter()-start)
    save(ROOT/(mode+'.json'),result)
    print(mode,result['confirmed'],result['Wilson_95'],flush=True)
def main():
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        orig=json.loads(Path('evidence/refine/comparison.json').read_text())['all_four']
        continued=list(pool.map(simulate,[(i,.025,'long') for i in orig]))
        table(ROOT/'continued.csv',continued)
        print('long',len(continued),sum(r['exchange'] and r['quality'] for r in continued),flush=True)
        sample(pool,'quantized',range(4096),.1)
        sample(pool,'heldout',range(4096,36864),.05)
if __name__=='__main__':main()
