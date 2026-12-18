"""Pack original time samples into a standalone, network-free HTML viewer."""
import json,csv
from pathlib import Path
import numpy as np
def obj(f):return json.loads(Path(f).read_text())
def rows(f):
    with open(f) as h:return list(csv.DictReader(h))
def compact(arr):return np.array(arr).round(5).tolist()
def numeric(row):
    def cast(x):
        try:return float(x)
        except ValueError:return x
    return {k:cast(v) for k,v in row.items()}
def frame(file):
    with np.load(file) as data:
        meta=json.loads(str(data['meta']))
        n=len(data['xyz_A'])
        stride=max(1,int(round(.5/meta['dt_fs'])))
        onset=round((meta["contact_start_fs"] or 0.)/meta["dt_fs"])
        ids=np.unique(np.r_[np.arange(0,n,stride),onset,n-1])
        xyz=data['xyz_A'][ids]
        s,a,b=(2,0,1) if meta['group'].endswith('O2') else (0,1,2)
        r=np.stack([np.linalg.norm(xyz[:,u]-xyz[:,v],axis=1) for u,v in [(s,meta['partner']),(a,b)]],axis=1)
        return dict(m=meta,x=compact(xyz),time=compact(ids*meta['dt_fs']),r=compact(r))
def template(page):
    html=Path(f'web/{page}.html').read_text()
    for slot in ('brand','stage','chart'):
        html=html.replace('<!--'+slot+'-->',Path(f'web/{slot}.html').read_text().strip())
    return html

def main():
    rev=Path('revised/evidence');old=Path('evidence')
    products=[numeric(q) for q in rows(rev/'products.csv')]
    ids=[int(p['trial']) for p in products]
    cases={}
    for i in ids+[1074,1461,0,1,2]:
        for dt in [.05,.1]:
            cases[f'{i}_{dt}']=frame(rev/f'examples/shock_N_O2_{i}_{dt}.npz')
    for group in ['shock_O_N2','solar_O_N2']:
        for dt in [.05,.1]:
            cases[f'{group}_{dt}']=frame(old/f'examples/{group}_0_{dt}.npz')
    grid=[numeric(q) for q in rows(old/'pulses/grid.csv')]
    trace={}
    for k in [0,1,2,5,10,20,50]:
        data=rows(old/f'pulses/trace_{float(k)}.csv')
        trace[k]=[[float(q['time_s'])*1.e6,float(q['T_K']),float(q['bar']),float(q['NO'])] for q in data]
    spectra={}
    for key,prefix in [('2',''),('12','ordinates_')]:
        raw=np.loadtxt(old/f'sun/{prefix}photons.csv',delimiter=',',skiprows=1)
        # Sum each ten 0.1 nm bins into one 1 nm band. No fitted smoothing.
        s=raw.reshape(-1,10,6)
        spectra[key]=np.column_stack((s[:,:,0].mean(1),s[:,:,1:4].sum(1))).tolist()
    sky=[numeric(r) for r in rows(old/'sun/angular.csv')]
    data=dict(cases=cases,products=products,grid=grid,trace=trace,spectra=spectra,sky=sky,
        primary=obj(rev/'summary.json'),base=obj(old/'flash/primary.json'),
        a2=obj(old/'sun/sun.json'),a12=obj(old/'sun/archive_6.json'),alt=obj(rev/'robustness/alternative.json'),
        controls=[numeric(r) for r in rows(old/'flash/reactant_controls.csv')],
        lab=[obj(old/f'benchmarks/{T}.json') for T in (1200,2880)],
        delayed=obj(rev/'replication/delayed.json'),force=obj(old/'derivative_test.json'))
    script=Path('web/player.js').read_text()+Path('web/view.js').read_text()
    view=template('index').replace('/*STYLE*/',Path('web/style.css').read_text()).replace('/*CODE*/',script).replace('/*DATA*/',json.dumps(data,separators=(',',':'),allow_nan=False))
    Path('Origins.html').write_text(view)
    print(len(cases),'traces,',len(view),'characters')
if __name__=='__main__':main()
