"""Test whether the conditional results transfer to alternative environment assumptions."""
from batch import *
from flash import evolve,crossing
from origins.solar import calculate
from replicate import wilson
from functools import lru_cache
directory=Path('evidence/transfer')
@lru_cache
def law(name):
    return json.loads((directory/(name+'_input.json')).read_text())
def one(arg):
    name,i=arg
    gas=name=='pulse2'
    group='shock_N_O2' if gas else 'solar_O_N2'
    meta,x,v=draw(group,i,law(name))
    meta['surface']=meta['surface'].removesuffix('_fast')+('_fast' if gas else '_sparse')
    window=1200. if gas else 10000.
    return [inspect(meta,integrate(meta['surface'],x,v,dt,window),dt) for dt in [.1,.05]]
def main():
    directory.mkdir(parents=True,exist_ok=True)
    _,rows=evolve(1000.,.0055,pulse_s=2.e-6,method='Radau',analytic=True,rtol=2.e-9,atol=1.e-22,samples=961)
    law2=crossing(rows,'N','O2')
    save(directory/'pulse2_input.json',law2)
    table(directory/'pulse2_trace.csv',rows)
    out=[]
    with ProcessPoolExecutor(4) as p:
        for name,n in [('pulse2',4096),('archive',1024),('no_ozone',1024),('no_oxygen',1024)]:
            if name!='pulse2':
                r,d,_,_=calculate(profile=name,directions=6 if name=='archive' else 4)
                save(directory/(name+'_input.json'),d)
            start=time.perf_counter()
            paired=list(p.map(one,[(name,i) for i in range(n)],chunksize=5))
            table(directory/(name+'.csv'),[r for pair in paired for r in pair])
            ok=[a['number'] for a,b in paired if a['exchange'] and b['exchange'] and a['quality'] and b['quality'] and a['partner']==b['partner']]
            q=law(name)
            result=dict(case=name,attempts=n,check_window_fs=1200 if name=='pulse2' else 10000,
                        matched=len(ok),nominal=sum(a['exchange'] for a,b in paired),flags=sum(not(a['quality'] and b['quality']) for a,b in paired),
                        censored=sum(not(a['resolved'] and b['resolved']) for a,b in paired),crossings_per_kg=q['total'] if name=='pulse2' else None,
                        mean_T_K=np.dot(np.diff([0.]+q['cdf']),q['T']),wall_s=time.perf_counter()-start)
            out.append(result)
            table(directory/'results.csv',out)
            print(result,flush=True)
if __name__=='__main__':main()
