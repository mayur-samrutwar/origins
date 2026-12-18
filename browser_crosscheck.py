"""Independent Fortran time-step checks for the saved browser-worker validation set."""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from subprocess import check_output
import numpy as np
from build_site import worker
from origins.scatter import integrate,inspect

ROOT=Path('browser_evidence')


def check(task):
    row,state=task
    surface=f"NO2_{state['spin']}Ap_fast"
    x,v=(np.reshape(state[k],(3,3)) for k in ['x','v'])
    if abs(state['energy']-float(row['energy_eV']))>1e-12 or state['spin']!=int(row['spin']):
        raise ValueError('Sampling mismatch')
    out=dict(seed=row['seed'],browser=row['result'],browser_partner=row['fine_partner'])
    for step in [.025,.0125]:
        prefix=str(step)+'_'
        native=integrate(surface,x,v,step,float(row['horizon_fs']))
        m=inspect(dict(surface=surface),native,step)
        tag=('drift' if not m['quality'] else 'exchange' if m['exchange'] else
             'departed' if m['resolved'] and not m['asymptotic_NO'] else 'unresolved')
        out.update({prefix+'outcome':tag,prefix+'partner':m['partner'],prefix+'drift_eV':m['drift_eV'],
                    prefix+'elapsed_fs':m['elapsed_fs'],prefix+'binding_eV':m['internal_eV']})
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    with gzip.open(ROOT/'large.csv.gz','rt') as f:
        rows=[r for r in csv.DictReader(f) if r['result']!='departed' or int(r['index'])%1024==0 or
              max(float(r['coarse_contact_fs']),float(r['fine_contact_fs']))>=20]
    code='const self={};\n'+worker()+'\nconst seeds='+json.dumps([int(r['seed']) for r in rows])+';\n'
    code+='console.log(JSON.stringify(seeds.map(i=>sample(INPUTS,i,2,true))));'
    states=json.loads(check_output(['node','-'],input=code,text=True))
    with ProcessPoolExecutor(3) as pool:
        out=list(pool.map(check,zip(rows,states),chunksize=2))
    with args.destination.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    hits=[r for r in out if r['browser']=='exchange']
    print(len(rows),'checks,',len(hits),'browser exchanges')
    for dt in ['0.025','0.0125']:
        repeated=[r for r in hits if r[dt+'_outcome']=='exchange' and r[dt+'_partner']==int(r['browser_partner'])]
        print(dt,'fs',len(repeated),'same partner, other seeds',[r['seed'] for r in hits if r not in repeated])


if __name__=='__main__':main()
