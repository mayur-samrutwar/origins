"""Matched UV/flash controls, shell uncertainty and reaction-flux audit."""
from flash import *
from pathlib import Path
from scipy.constants import Avogadro
from origins.photochemistry import channel_rates
import json,math
from concurrent.futures import ProcessPoolExecutor
def audit(rows):
    g=gas_model()
    no=g.species_index('NO')
    S=g.product_stoich_coeffs-g.reactant_stoich_coeffs
    times=[];terms=[];forward=[];reverse=[]
    reaction=g.reaction_equations().index('N + O2 <=> NO + O')
    for q in rows:
        g.TPX=q['T_K'],q['bar']*1.e5,{s:max(q[s],0.) for s in g.species_names}
        unit=Avogadro*1.e3/g.density
        times.append(q['time_s'])
        terms.append(S[no]*g.net_rates_of_progress*unit)
        forward.append(g.forward_rates_of_progress[reaction]*unit)
        reverse.append(g.reverse_rates_of_progress[reaction]*unit)
    net=np.trapezoid(terms,x=times,axis=0)
    denominator=crossing(rows,'N','O2')['total']
    out=sorted([dict(id=k,equation=r,net_NO_per_kg=net[k]) for k,r in enumerate(g.reaction_equations()) if S[no,k]!=0],
               key=lambda r:-abs(r['net_NO_per_kg']))
    amount=q['NO']*q['bar']*1e5/(Boltzmann*q['T_K']*q['density_kg_m3'])
    return out,dict(gross_forward_per_kg=np.trapezoid(forward,x=times),gross_backward_per_kg=np.trapezoid(reverse,x=times),
        net_by_quadrature_per_kg=net.sum(),endpoint_per_kg=amount,geom_crossings_per_kg=denominator,
        forward_per_crossing=np.trapezoid(forward,x=times)/denominator)
def case(spec):
    name,energy,rad,params=spec
    common=dict(rtol=2e-9,atol=1e-23)
    try:
        meta,seq=evolve(energy,rad,**{**common,**params})
        if name in ['dark','sun','shock','both','radau','radau_sun','inert','extended']:
            table('evidence/flash/'+name+'.csv',seq)
        return dict(case=name,energy_J_m=energy,radius_mm=rad*1.e3,light=params.get('sun',0),
             gamma=params.get('gamma',1.4),peak_K=seq[0]['T_K'],pressure_bar=seq[0]['bar'],
             elapsed_us=seq[-1]['time_s']*1e6,final_K=seq[-1]['T_K'],nrx=meta['n_reactions'],
             peak_N=max(q['N'] for q in seq),peak_O=max(q['O'] for q in seq),peak_NO=max(q['NO'] for q in seq),
             energy_error_J_kg=meta['max_energy_error_J_kg'],elem_error=meta['max_element_error'],min_Y=meta['min_Y'],
             **{k:seq[-1][k] for k in ['NO','O2','NO2','H','H2','CO','O','N','OH','N2O','H2O2']})
    except Exception as exc:
        return dict(case=name,energy_J_m=energy,radius_mm=rad*1000,reason=repr(exc))
def main():
    root=Path('evidence/flash')
    m,rows=evolve(1000,.0055,rtol=2e-10,atol=1e-24)
    out,comparison=audit(rows)
    table(root/'NO_budget.csv',out)
    save(root/'NO_budget.json',comparison)
    save(root/'surface_photolysis.json',channel_rates())
    specs=[(name,1000.,.0055,param) for name,param in [
       ('dark',dict(ambient=True)),('sun',dict(ambient=True,sun=1.)),
       ('shock',dict(rtol=2.e-10,atol=1.e-24)),('both',dict(sun=1.,rtol=2e-10,atol=1e-24)),
       ('inert',dict(reactive=False)),('radau',dict(method='Radau')),('radau_sun',dict(method='Radau',sun=1.)),
       ('extended',dict(tail_s=.001)),('gamma130',dict(gamma=1.30)),('gamma135',dict(gamma=1.35)),
       ('gamma145',dict(gamma=1.45))]]
    for j in range(3):
        E=[1000.,3000.,10000.][j]
        for r in [5.,5.25,5.5,6.,6.5,7.,8.,9.,10.,12.,15.,17.,18.,20.,22.,24.,28.,32.]:
            if r*1e-3/np.sqrt(E/1000)<.0049:continue
            specs.append((f'shell_{int(E)}_{r}',E,r*.001,{}))
    for rad in [5.75,6.,7.,8.]:
        for full in [True,False]:
            specs.append((('full' if full else 'reduced')+str(rad),1000.,rad*.001,dict(reduced=not full)))
    with ProcessPoolExecutor(4) as pool:results=list(pool.map(case,specs))
    good=[r for r in results if 'reason' not in r]
    fail=[r for r in results if 'reason' in r]
    table(root/'sensitivity.csv',good);save(root/'excluded.json',fail)
    print('inside range',len(good),'excluded',fail)
    print('controls',[(r['case'],r['NO']) for r in good[:11]])
    print(comparison)
if __name__=='__main__':main()
