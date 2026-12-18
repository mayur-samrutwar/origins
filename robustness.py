"""All alternative trajectories start at identical positions and velocities."""
from batch import *
import csv
def one(task):
    label,i,kind,dt,window=task
    meta,x,v=draw(label,i,dist(label))
    if kind=='nn':
        k=meta['surface']
        meta['surface']='NO2_2Ap_fixed_nn' if k=='NO2_2Ap_fast' else k.removesuffix('_fast')+'_nn' 
    data=integrate(meta['surface'],x,v,dt,window)
    row=inspect(meta,data,dt)
    return row
def raw(label):
    with open('evidence/batches/'+label+'.csv') as f:return list(csv.DictReader(f))
def main():
    root=Path('evidence/robustness');root.mkdir(exist_ok=True)
    start=time.perf_counter()
    with ProcessPoolExecutor(5) as p:
        label='shock_N_O2'
        ref=json.loads(Path('evidence/refine/comparison.json').read_text())['all_four']
        jobs=[(label,i,'nn',.1,1200.) for i in range(GROUPS[label][1])]
        records=list(p.map(one,jobs,chunksize=8))
        table(root/'NN_all.csv',records)
        ids=[r['number'] for r in records if r['number'] in ref or r['contact20'] or r['asymptotic_NO'] or not r['quality']]
        retry=list(p.map(one,[(label,i,'nn',.05,1200.) for i in ids]))
        table(root/'NN_check.csv',retry)
        primary=raw(label)
        nn=[r['number'] for r in retry if r['quality'] and r['exchange'] and records[r['number']]['quality'] and records[r['number']]['exchange'] and records[r['number']]['partner']==r['partner']]
        both=[i for i in nn if i in ref and records[i]['partner']==int(primary[i]['partner'])]
        summary=dict(nn_candidates=sum(r['exchange'] for r in records),nn_censored=sum(not r['resolved'] for r in records),
            flags=sum(not r['quality'] for r in records),half_count=len(ids),nn_two_steps=nn,same_partner_both_fits=both,elapsed_s=time.perf_counter()-start)
        save(root/'alternative.json',summary);print(summary,flush=True)
        if os.environ.get('ORIGINS_RUN_FIXED')=='1':return
        for label in ('shock_O_N2','solar_O_N2'):
            ids=[int(r['number']) for r in raw(label) if r['resolved']=='False']
            results=list(p.map(one,[(label,i,'primary',.1,10000.) for i in ids],chunksize=2))
            if results:table(root/(label+'_extended.csv'),results)
            report=dict(extended=len(ids),unresolved=[q['number'] for q in results if not q['resolved']],
               flags=sum(not r['quality'] for r in results),exchanges=sum(q['exchange'] for q in results),contacts=sum(q['contact20'] for q in results))
            save(root/(label+'_extended.json'),report);print(report,flush=True)
if __name__=='__main__':main()
