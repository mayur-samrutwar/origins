"""Post-run control calculations use the same initial conditions except for specified omissions."""
from summary import *
from flash import evolve,crossing,gas_model
from origins.shock import BASE
from origins.scatter import draw,inspect,integrate
from concurrent.futures import ProcessPoolExecutor
def late(arg):
    i,dt=arg
    m,x,v=draw('shock_N_O2',i,dist('shock_N_O2'))
    m['surface']=m['surface'].removesuffix('_fast')+'_fast'
    return inspect(m,integrate(m['surface'],x,v,dt,5000),dt)
def extend():
    unfinished=[i for i,q in by(B/'replication/heldout.csv').items() if q['resolved']=='False']
    with ProcessPoolExecutor(3) as p:
        ids=unfinished
        checks=[]
        artifact=[]
        for dt in [.05,.025,.0125]:
            rec=list(p.map(late,[(i,dt) for i in ids],chunksize=2))
            if not rec:break
            table(B/f'replication/late_{dt}.csv',rec)
            checks.append({q['number']:q['partner'] for q in rec if q['exchange'] and q['quality']})
            artifact.append(dict(step_fs=dt,continued=len(rec),unresolved=sum(not q['resolved'] for q in rec),
                flags=sum(not q['quality'] for q in rec),candidates=len(checks[-1])))
            if dt==.025:ids=sorted(set(checks[0])|set(checks[1]))
    report=dict(after_primary_window=matched(*checks),diagnostics=artifact)
    save(B/'replication/delayed.json',report)
    print(report,flush=True)
def gases():
    control=[]
    for remove in [[],['O2'],['O2','CH4'],['O2','CH4','H2O','CO2']]:
        mix=dict(BASE)
        for k in remove:mix['N2']+=mix.pop(k)
        name='without_'+'_'.join(remove) if remove else 'base'
        meta,tr=evolve(1000.,.0055,X=mix,method='Radau',analytic=True,rtol=2.e-9,atol=1.e-21,samples=961)
        if len(mix)>1:counts=crossing(tr,'N','O2')['total']
        else:counts=0.
        control.append(dict(case=name,mix=json.dumps(mix),T_shock=meta['T_K'],peak_N=max(r['N'] for r in tr),peak_O2=max(r['O2'] for r in tr),
          final_NO=tr[-1]['NO'],crossings_N_O2_per_kg=counts,energy_error=meta['max_energy_error_J_kg'],element_error=meta['max_element_error']))
        table(A/'flash/reactant_controls.csv',control)
        print(name,control[-1]['final_NO'],counts,flush=True)
if __name__=='__main__':extend();gases()
