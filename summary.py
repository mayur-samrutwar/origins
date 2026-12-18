"""Recompute verdicts from CSV rows and collect cross-model comparisons."""
import csv,json
from pathlib import Path
import numpy as np
from origins.common import save,table
from benchmark import baulch94,baulch05,flux,wilson
from batch import dist
A=Path('evidence')
B=Path('revised/evidence')
def obj(file):
    return json.loads(file.read_text())
def rows(file):
    with file.open() as f:return list(csv.DictReader(f))
def by(file,key='number'):return {int(r[key]):r for r in rows(file)}
def ok(r):return r['exchange']=='True' and r['quality']=='True'
def replay(table):
    return {i:r['partner'] for i,r in table.items() if ok(r)}
def matched(*tables):
    return sorted(i for i,a in tables[0].items() if all(t.get(i)==a for t in tables[1:]))
def main():
    ref=[B/'batches/shock_N_O2.csv']+[B/f'refine/grid_{dt}_1200.csv' for dt in ['0.05','0.025','0.0125']]
    data=[by(f) for f in ref]
    main=matched(*map(replay,data))
    assert main==obj(B/'refine/comparison.json')['all_four']
    other=matched(*map(replay,data),*[replay(by(B/f'robustness/NN_{name}.csv')) for name in ['all','check']])
    assert other==obj(B/'robustness/alternative.json')['same_partner_both_fits']
    long=by(B/'replication/continued.csv')
    continued=matched(replay(data[0]),replay(long))
    late=[by(B/f'refine/grid_{dt}_5000.csv') for dt in ['0.05','0.025','0.0125']]
    after=matched(*map(replay,late))
    tests=[]
    for cutoff,field in [(1.45,'strict_fs'),(1.55,'duration_fs'),(1.65,'loose_fs')]:
        for lifetime in [10.,20.,40.]:
            cards=[{i:r['partner'] for i,r in ds.items() if r['quality']=='True' and r['asymptotic_NO']=='True'
                         and float(r[field])>=lifetime-1.e-10} for ds in data]
            tests.append(dict(cutoff_A=cutoff,minimum_fs=lifetime,original_grid=len(cards[0]),two_grids=len(matched(*cards[:2])),all_four=len(matched(*cards))))
    table(B/'thresholds.csv',tests)
    fragments={}
    for name in ['quantum','triple_zeta']:
        f={int(q['case']):float(q['internal_eV']) for q in rows(B/name/'fragments.csv') if q['case'].isnumeric()}
        assert set(main)==set(f)
        fragments[name]=f
    products=[dict(trial=i,partner=data[1][i]['partner'],surface=data[1][i]['surface'],signed_double_eV=fragments['quantum'][i],
              signed_triple_eV=fragments['triple_zeta'][i],alternate_match=i in other,survives_1p2_ps=i in continued,
              drift_eV=float(data[1][i]['drift_eV']),contact_fs=float(data[1][i]['duration_fs'])) for i in main]
    table(B/'products.csv',products)
    rep=obj(B/'replication/heldout.json')
    hh=[replay(by(B/f'replication/{f}.csv')) for f in ('heldout','heldout_half')]
    assert matched(*hh)==rep['matched_indices'] and len(hh[0])<=rep['nominal']
    d=dist('shock_N_O2')
    t=np.array(d['T']);w=np.diff([0.]+d['cdf'])
    controls=rows(A/'flash/sensitivity.csv')
    no={r['case']:float(r['NO']) for r in controls}
    y=dict(primary=len(main),alternate_match=len(other),same_after_continuation=len(continued),late=after,
           min_abs_binding_TZ_eV=-max(fragments['triple_zeta'].values()),heldout=rep['confirmed'],fraction=rep['confirmed_fraction'],
           sampling_interval=rep['Wilson_95'],forward_proxy_GRI=float(rows(A/'refine/quadrature.csv')[-1]['forward_per_crossing']),
           forward_proxy_Baulch_1994=w@(baulch94(t)/flux(t)),forward_proxy_Baulch_2005=w@(baulch05(t)/flux(t)),
           paired_light_minus_shock_BDF=no['both']-no['shock'],paired_light_minus_shock_Radau=no['radau_sun']-no['radau'],
           solver_gap_dark=no['radau']-no['shock'],rate_comparison_units='dimensionless, per conditional geometric crossing')
    save(B/'summary.json',y)
    print(y)
if __name__=='__main__':main()
