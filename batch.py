import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time,argparse,sys,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from origins.scatter import *
from origins.common import save,table,digest
@lru_cache
def dist(group):return json.loads(Path('evidence/inputs/'+group+'.json').read_text())
def run(case):
    label,i,dt=case
    meta,x,v=draw(label,i,dist(label))
    data=integrate(meta['surface'],x,v,dt)
    r=inspect(meta,data,dt)
    if i<3 or r['contact20'] or r['asymptotic_NO'] or not r['quality']:
        file=Path('evidence/examples')/(label+'_'+str(i)+'_'+str(dt)+'.npz')
        file.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(file,xyz_A=data[0],initial_v=v,final_v=data[1][-1],energies_eV=data[2],meta=json.dumps(r))
    return r
def safe(case):
    try:return run(case)
    except Exception:
        return dict(failure=traceback.format_exc(),case=case)
def campaign(label,workers=4):
    n=GROUPS[label][1]
    root=Path('evidence/batches')
    root.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    with ProcessPoolExecutor(workers) as p:
        cases=[(label,i,.1) for i in range(n)]
        results=[]
        for j,r in enumerate(p.map(safe,cases,chunksize=8)):
            results.append(r)
            if (j+1)%256==0:print(label,j+1,round(time.perf_counter()-start,2),'s',flush=True)
        fails=[r for r in results if 'failure' in r]
        rows=[r for r in results if 'failure' not in r]
        table(root/(label+'.csv'),rows)
        reruns=[(label,r['number'],.05) for r in rows if r['asymptotic_NO'] or r['contact20'] or not r['quality'] or r['number']<8]
        extra=list(p.map(safe,reruns))
        fails.extend(q for q in extra if 'failure' in q)
        retry={r['number']:r for r in extra if 'failure' not in r}
        if retry:table(root/(label+'_half.csv'),list(retry.values()))
    summary=dict(label=label,attempts=n,successes=len(rows),failures=fails,
             input_sha=digest('evidence/inputs/'+label+'.json'),steps=sum(r['steps'] for r in rows),
             quality_flags=sum(not r['quality'] for r in rows),censored=sum(not r['resolved'] for r in rows),
             contacts=sum(r['contact20'] for r in rows),asymptotic_NO=sum(r['asymptotic_NO'] for r in rows),
             primary_exchanges=[r['number'] for r in rows if r['exchange']],
             confirmed=[r['number'] for r in rows if r['quality'] and r['exchange'] and r['number'] in retry and retry[r['number']]['quality'] and retry[r['number']]['exchange'] and retry[r['number']]['partner']==r['partner']],
             half_runs=len(retry),workers=workers,wall_s=time.perf_counter()-start)
    save(root/(label+'.json'),summary)
    print(summary,flush=True)
    if fails:raise RuntimeError('see failures')
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Run frozen collision ensembles with deterministic seeds')
    p.add_argument('group',nargs='+',choices=GROUPS)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    for label in a.group:campaign(label,a.workers)
