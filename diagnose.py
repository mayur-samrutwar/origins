"""Paired doublet calculation after observing the discrepancy with the 1200 K rate."""
from benchmark import *
from summary import rows,matched,by,B
def job(args):
    i,dt=args
    meta,x,v=draw('shock_N_O2',i,dict(T=[1200.],cdf=[1.],location=[0.]))
    assert meta['surface'].startswith('NO2_2Ap')
    meta.update(surface='NO2_2Ap_fixed_nn',group='isothermal_N_O2')
    return inspect(meta,integrate(meta['surface'],x,v,dt,5000.),dt)
def main():
    root=Path('evidence/benchmarks')
    extra=[]
    for dt in [.05,.025]:
        m,x,v=draw('shock_N_O2',25609,dist('shock_N_O2'))
        m['surface']=m['surface'].removesuffix('_fast')+'_fast'
        extra.append(inspect(m,integrate(m['surface'],x,v,dt,10000.),dt))
    table(B/'replication/longest.csv',extra)
    r=by(root/'1200.csv')
    ids=[i for i,a in r.items() if a['surface'].startswith('NO2_2Ap')]
    assert len(r)==32768
    checks=[]
    with ProcessPoolExecutor(4) as pool:
        for dt in [.05,.025]:
            rec=[]
            for j,q in enumerate(pool.map(job,[(i,dt) for i in ids],chunksize=8),1):
                rec.append(q)
                if j%1000==0:print(dt,j,len(ids),flush=True)
            table(root/f'paired_{dt}.csv',rec)
            good={q['number']:q['partner'] for q in rec if q['quality'] and q['exchange']}
            checks.append(good)
            if dt==.05:
                n=len(rec)
                flags=sum(not q['quality'] for q in rec)
                unresolved=sum(not q['resolved'] for q in rec)
                ids=[q['number'] for q in rec if q['contact20'] or q['asymptotic_NO'] or not(q['quality'] and q['resolved'])]
    keep=matched(*checks)
    primary=json.loads((root/'1200.json').read_text())['matched_indices']
    common=[i for i in keep if i in primary and int(r[i]['partner'])==checks[0][i]]
    result=dict(initial_doublets=n,denominator_all_spins=len(r),primary_matched=len(primary),alt_matched=len(keep),
      alt_early_censored=unresolved,alt_flags=flags,alt_retry_flags=sum(not q['quality'] for q in rec),
      common_partners=common,alternative_doublet_contribution=flux(1200.)*len(keep)/len(r),
      Wilson_95=[r*flux(1200.) for r in wilson(len(keep),len(r))])
    print(result,flush=True);save(root/'pairing.json',result)
if __name__=='__main__':main()
