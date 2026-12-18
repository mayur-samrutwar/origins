"""Verify ordered batch exports, connection to the released worker and paired comparisons."""
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from build_site import worker

ROOT=Path('browser_evidence')


def read_json(name):
    return json.loads((ROOT/name).read_text())


def check_row(row):
    """Reconstruct the combined verdict without reading it from the CSV."""
    outcomes=[]
    for grid,step in [('coarse',.05),('fine',.025)]:
        def value(field):
            return float(row[grid+'_'+field])
        drift,dp=value('drift_eV'),value('momentum_error')
        assert 0<=drift<100 and 0<=dp<100
        tag=row[grid+'_outcome']
        assert tag in ('drift','exchange','departed','unresolved')
        assert (tag=='drift')==(drift>.003 or dp>=1.e-8)
        if tag=='exchange':
            assert value('binding_eV')<0 and value('contact_fs')>=20
        assert value('partner') in (0,1)
        assert 0<=value('contact_fs')<=value('fs')
        assert abs(value('fs')/step-round(value('fs')/step))<1.e-8
        outcomes.append(tag)
    if 'drift' in outcomes:return 'drift'
    if outcomes[0]!=outcomes[1]:return 'conflict'
    if outcomes[0]=='exchange' and row['coarse_partner']!=row['fine_partner']:return 'conflict'
    return outcomes[0]


def check_export(name,seed,count,horizon,expected,solver=None):
    rows=[]
    with gzip.open(ROOT/name,'rt',newline='') as f:
        for i,r in enumerate(csv.DictReader(f)):
            assert int(r['index'])==i and int(r['seed'])==(seed+i)%2**32
            if solver is not None:
                assert r['solver']==solver and int(r['requested'])==int(r['finished'])==count
                assert int(r['pulse_us'])==2 and r['quantized_initial']=='1' and int(r['horizon_fs'])==horizon
                assert float(r['coarse_step_fs'])==.05 and float(r['fine_step_fs'])==.025
            assert r['result']==check_row(r)
            assert 0<float(r['coarse_fs'])<=horizon and 0<float(r['fine_fs'])<=horizon
            rows.append((r['result'],r['fine_partner']))
    assert count==len(rows)
    assert Counter(a for a,_ in rows)==Counter(expected)
    return rows


def verify():
    if not __debug__:raise RuntimeError('Run with Python assertions enabled.')
    speed=read_json('speed.json')
    solver=worker().split('const SOLVER_ID=')[-1].split(';')[0].strip('"')
    assert speed['solver']==solver
    assert speed['median_s']=={k:median(a) for k,a in speed['times_s'].items()}
    paired=read_json('paired.json')
    assert paired['solver']==solver
    experiments=[]
    for run in paired['runs']:
        rows=check_export(run['key']+'.csv.gz',paired['seed'],paired['count'],run['horizon'],run['outcomes'])
        experiments.append(rows)
    for a,b in zip(experiments,experiments[1:]):
        print('Changed labels',sum(x[0]!=y[0] for x,y in zip(a,b)),
              'both exchange',sum(x[0]==y[0]=='exchange' for x,y in zip(a,b)),
              'same partner',sum(x==y and x[0]=='exchange' for x,y in zip(a,b)))
    large=read_json('large.json')
    cfg=large['config']
    assert solver==large['solver'] and large['done']==cfg['count'] and large['status']=='complete'
    rows=check_export('large.csv.gz',cfg['seed'],cfg['count'],cfg['horizon'],large['counts'],solver)
    with (ROOT/'native.csv').open() as f:
        native=list(csv.DictReader(f))
    with gzip.open(ROOT/'large.csv.gz','rt') as f:
        checked=[r for r in csv.DictReader(f) if r['result']!='departed' or int(r['index'])%1024==0 or
                 max(float(r['coarse_contact_fs']),float(r['fine_contact_fs']))>=20]
    assert [r['seed'] for r in native]==[r['seed'] for r in checked]
    same=0
    changed=[]
    for r,browser in zip(native,checked):
        label,partner=rows[int(r['seed'])-cfg['seed']]
        assert (label,partner)==(r['browser'],r['browser_partner'])
        assert browser['fine_outcome']==r['0.025_outcome']
        if label=='exchange':
            assert r['0.025_partner']==partner
            if r['0.0125_outcome']=='exchange' and r['0.0125_partner']==partner:
                same+=1
            else:changed.append(r['seed'])
    print('Native checks',len(native),'three-grid exchanges',same,'excluded at finest step',changed)
    assert cfg['seed']>=paired['seed']+paired['count']
    n=large['done']
    p=large['counts']['exchange']/n
    z=1.95996398454
    bound=math.sqrt(p*(1-p)/n+z*z/(4*n*n))*z
    limits=[(p+z*z/(2*n)+sign*bound)/(1+z*z/n) for sign in (-1,1)]
    assert all(abs(a-b)<1e-13 for a,b in zip(limits,large['CI95']))
    print('Verified',n+len(experiments)*paired['count'],'rows for worker',solver)


if __name__=='__main__':verify()
