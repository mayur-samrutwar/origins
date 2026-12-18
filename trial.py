"""Run a new scenario in a fresh folder. No archived result is modified."""
import argparse,os,json,sys
from pathlib import Path
from flash import crossing
from origins.shock import evolve
from origins.solar import calculate
from origins.common import save,table
from origins.scatter import draw,integrate,inspect
from replicate import wilson
import numpy as np

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',choices=['shock','solar','both','control'])
    p.add_argument('directory',type=Path)
    p.add_argument('--channel',choices=['N_O2','O_N2'])
    p.add_argument('--count',type=int,default=0,help='sample conditional collisions, zero for fields only')
    p.add_argument('--first',type=int,default=0,help='first deterministic draw index')
    p.add_argument('--step',type=float,choices=[.1,.05,.025],default=.05,help='time step in fs, half-step repeats are automatic')
    p.add_argument('--limit',type=float,default=1200.,help='duration per collision in fs, up to 5000')
    p.add_argument('--energy',type=float,default=1000.,help='effective mechanical J per meter')
    p.add_argument('--radius',type=float,default=5.5,help='mm from the channel')
    p.add_argument('--width',type=float,default=0.,help='deposition duration in microseconds, 0 for impulsive')
    p.add_argument('--gamma',type=float,default=1.4)
    p.add_argument('--zenith',type=float,default=60.)
    p.add_argument('--albedo',type=float,default=.2)
    p.add_argument('--sun',type=float,default=1.,help='incident spectrum multiplier')
    p.add_argument('--streams',type=int,default=2,choices=[2,4,8,12],help='diffuse streams for solar-only runs')
    p.add_argument('--profile',default='archive',choices=['archive','no_ozone','no_oxygen'])
    p.add_argument('--reference',action='store_true',help='use unoptimized, derivative-corrected forces')
    return p

def xyzfile(file,key,xyz,dt):
    atoms='OON' if key.startswith('NO2') else 'ONN'
    stride=max(1,round(.5/dt))
    with file.open('w') as f:
        for k in sorted({*range(0,len(xyz),stride),len(xyz)-1}):
            print(3,file=f);print(f't={k*dt:.5f} fs | {key} | angstrom',file=f)
            for label,r in zip(atoms,xyz[k]):print(label,*(f'{v:.10f}' for v in r),file=f)

def scenario(a):
    folder=a.directory
    group=('solar_' if a.source=='solar' else 'shock_')+a.channel
    if a.source=='solar':
        meta,dist,layers,photons=calculate(angle=a.zenith,albedo=a.albedo,scale=a.sun,profile=a.profile,
                                         directions=a.streams//2 if a.streams>2 else 0)
        table(folder/'layers.csv',layers)
        np.savetxt(folder/'photons.csv',photons,delimiter=',',header='nm,top,direct_ground,diffuse_ground,escaped,absorbed',comments='')
        print('Column OH source per square meter per second',meta['primary_OH'])
    else:
        light=a.sun if a.source=='both' else 0.
        meta,rows=evolve(a.energy,a.radius*.001,gamma=a.gamma,pulse_s=a.width*1e-6,ambient=a.source=='control',
            method='Radau',analytic=not light,rtol=2e-9,atol=1e-22,samples=961,sun=light,angle=a.zenith,albedo=a.albedo)
        table(folder/'parcel.csv',rows)
        meta['parcel_initial_K']=rows[0]['T_K']
        meta['final_NO']=rows[-1]['NO']
        print('Final NO mole fraction',meta['final_NO'] if meta['final_NO']>=1.e-18 else 'below reporting floor')
        dist=None
        if a.count:
            p,q=a.channel.split('_')
            # Avoid generating trials from an unresolved, effectively absent reactant.
            if any(max(r[s] for r in rows)<1.e-18 for s in (p,q)):
                print('A required reactant falls below the numerical reporting floor.')
            else:dist=crossing(rows,p,q)
    save(folder/'field.json',meta)
    if dist:save(folder/'sampling.json',dist)
    if not a.count:return
    if dist is None:
        save(folder/'summary.json',dict(attempts=0,reason='no resolved source in the selected model'))
        return
    results=[];agree=0
    for i in range(a.first,a.first+a.count):
        m,x,v=draw(group,i,dist)
        key=m['surface'].removesuffix('_fast')
        if key.startswith('NO2'):
            if a.reference:key+=('_fixed' if key=='NO2_2Ap' else '')
            else:key+='_fast'
        elif not a.reference:key+='_sparse'
        m['surface']=key
        cases=[]
        for dt in (a.step,.5*a.step):
            data=integrate(key,x,v,dt,a.limit)
            row=inspect(m,data,dt)
            if i==a.first or row['asymptotic_NO'] or not row['quality']:
                np.savez_compressed(folder/f'trial_{i}_{dt}.npz',xyz_A=data[0],initial_v=v,final_v=data[1][-1],energies_eV=data[2],meta=json.dumps(row))
                if dt<a.step:xyzfile(folder/f'trial_{i}.xyz',key,data[0],dt)
            cases.append(row)
        ok=all(r['exchange'] and r['quality'] for r in cases) and cases[0]['partner']==cases[1]['partner']
        agree+=int(ok)
        for q in cases:q['repeated_partner']=ok
        results.extend(cases)
    table(folder/'encounters.csv',results)
    r=dict(attempts=a.count,repeated=agree,fraction=agree/a.count,Wilson_95=wilson(agree,a.count),
        unresolved_on_either_grid=sum(not (x['resolved'] and y['resolved']) for x,y in zip(results[::2],results[1::2])),
        failed_quality_on_either_grid=sum(not (x['quality'] and y['quality']) for x,y in zip(results[::2],results[1::2])))
    save(folder/'summary.json',r)
    print('Conditional sample only',r)
def main():
    p=parser();a=p.parse_args()
    if a.channel is None:a.channel='O_N2' if a.source=='solar' else 'N_O2'
    if a.first<0 or a.count<0 or not 0<a.limit<=5000 or not 0<=a.zenith<=85 or not 0<=a.albedo<=1 or not 0<=a.sun:
        p.error('invalid sample size, time or radiation settings')
    if not (0<=a.width and 1.2<=a.gamma<=1.5 and a.energy>0 and a.radius>0):p.error('invalid shock settings')
    if a.source=='solar' and a.channel!='O_N2':p.error('the given UV model supplies no N atom distribution')
    if a.source!='solar' and (a.profile!='archive' or a.streams!=2):p.error('alternate sky settings are solar-only')
    if a.source=='control' and a.count:p.error('unilluminated ambient control is fields only')
    if a.directory.exists():p.error('choose a new directory')
    if a.count and not (Path(__file__).resolve().parent/'build'/'NO2_2Ap_fast_ZV.so').is_file():p.error('build the force libraries first')
    a.directory.mkdir(parents=True)
    save(a.directory/'settings.json',{**vars(a),'directory':str(a.directory)})
    try:scenario(a)
    except (ValueError,RuntimeError,ArithmeticError) as e:
        save(a.directory/'failure.json',dict(reason=str(e)));p.error(str(e))
if __name__=='__main__':main()
