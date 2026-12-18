"""Step-size and finite-window checks. Preserve all original runs and every disagreement."""
from batch import *
import csv
def recompute(task):
    i,dt,t=task
    label='shock_N_O2'
    meta,x,v=draw(label,i,dist(label))
    return inspect(meta,integrate(meta['surface'],x,v,dt,t),dt)
def main():
    root=Path('evidence/refine');root.mkdir(exist_ok=True)
    start=time.perf_counter()
    with open('evidence/batches/shock_N_O2.csv') as f: orig=list(csv.DictReader(f))
    def label(r):return int(r['partner']) if str(r['exchange'])=='True' else -1
    def select(r):
        return str(r['resolved'])=='False' or str(r['quality'])=='False' or str(r['contact20'])=='True' or str(r['asymptotic_NO'])=='True'
    with ProcessPoolExecutor(4) as p:
        def trials(ids,step,t=1200.):
            rows=list(p.map(recompute,[(i,step,t) for i in ids],chunksize=4))
            if rows:table(root/f'grid_{step}_{int(t)}.csv',rows)
            print(step,t,len(rows),'exchanges',sum(q['exchange'] for q in rows),'flags',sum(not q['quality'] for q in rows),round(time.perf_counter()-start,2),flush=True)
            return {q['number']:q for q in rows}
        coarse={int(r['number']):r for r in orig}
        half=trials(range(len(orig)),.05)
        selected=sorted(i for i in half if select(half[i]) or select(coarse[i]))
        if os.environ.get('ORIGINS_RUN_FIXED')=='1':
            with Path('../evidence/refine/matched.csv').open() as f:
                selected=sorted(set(selected)|{int(r['trial']) for r in csv.DictReader(f)})
        finer=trials(selected,.025)
        finest=trials(selected,.0125)
        late=trials([i for i in selected if not finest[i]['resolved']],.025,5000.)
    rows=[]
    for i in selected:
        group=[coarse[i],half[i],finer[i],finest[i]]
        labels=[label(q) for q in group]
        passed=all(str(q['quality'])=='True' for q in group)
        rows.append(dict(trial=i,p0=labels[0],p1=labels[1],p2=labels[2],p3=labels[3],
            same_product=passed and min(labels)>=0 and len(set(labels))==1,
            converged_pair=labels[2]==labels[3] and labels[2]>=0 and finer[i]['quality'] and finest[i]['quality'],
            all_quality=passed,original_resolved=coarse[i]['resolved'],finest_resolved=finest[i]['resolved'],
            late_result=label(late[i]) if i in late else None))
    table(root/'matched.csv',rows)
    report=dict(full_half_step=len(half),checked_on_four_steps=len(rows),all_four=[q['trial'] for q in rows if q['same_product']],
           last_two=[q['trial'] for q in rows if q['converged_pair']],differing=[q['trial'] for q in rows if len({q[k] for k in ['p0','p1','p2','p3']})>1],
           any_quality_failure=[q['trial'] for q in rows if not q['all_quality']],extended=len(late),extended_incomplete=sum(not q['resolved'] for q in late.values()))
    save(root/'comparison.json',report);print(report)
if __name__=='__main__':main()
