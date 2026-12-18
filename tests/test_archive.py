"""Regenerate all key counts from the archived full-precision data."""
import json,csv,unittest,hashlib
from pathlib import Path
import numpy as np
from summary import rows,by,obj,replay,matched,A,B
from origins.common import digest
from origins.scatter import inspect,integrate,draw
from batch import dist
from build_view import frame
from benchmark import flux

@unittest.skipUnless((B/'products.csv').exists(),'requires the study archive')
class Archive(unittest.TestCase):
    def test_download_hashes(self):
        hashes={digest(p) for p in Path('inputs').rglob('*') if p.is_file()}
        for entry in obj(Path('inputs/catalog.json')):self.assertIn(entry['sha256'],hashes,entry['path'])
    def test_primary(self):
        a=by(B/'batches/shock_N_O2.csv')
        self.assertEqual(len(a),4096)
        self.assertEqual(sum(q['contact20']=='True' for q in a.values()),27)
        self.assertEqual(len(replay(a)),24)
        check=[by(B/f'refine/grid_{dt}_1200.csv') for dt in [.05,.025,.0125]]
        self.assertEqual(len(check[0]),4096)
        matches=matched(*map(replay,[a,*check]))
        self.assertEqual(len(matches),23)
        self.assertNotIn(1074,matches)
        self.assertNotIn(1461,matches)
        alt=[by(B/f'robustness/NN_{f}.csv') for f in ('all','check')]
        self.assertEqual(len(matched(*map(replay,[a,*check,*alt]))),21)
        self.assertEqual(matched(*map(replay,[a,*check,by(B/'replication/continued.csv')])),matches)
        for c in rows(B/'thresholds.csv'):self.assertEqual(int(c['all_four']),len(matches))
    def test_reproduction_inputs(self):
        for path in (A,B):
            r=obj(path/'batches/shock_N_O2.json')
            self.assertEqual(digest(path/'inputs/shock_N_O2.json'),r['input_sha'])
            self.assertEqual(r['successes'],4096)
        self.assertEqual(digest(A/'inputs/shock_N_O2.json'),digest(B/'inputs/shock_N_O2.json'))
    def test_archived_binding(self):
        for q in rows(B/'products.csv'):
            i=int(q['trial'])
            self.assertLess(float(q['signed_triple_eV']),-3.)
            self.assertLess(float(q['signed_double_eV']),0.)
            with np.load(B/f'examples/shock_N_O2_{i}_0.05.npz') as f:
                meta=json.loads(str(f['meta']))
                t=f['xyz_A'];e=f['energies_eV'].sum(axis=1)
                self.assertLess(np.max(np.abs(e-e[0])),.003)
                self.assertTrue(meta['exchange'] and meta['quality'])
                self.assertEqual(int(q['partner']),meta['partner'])
                self.assertGreater(np.linalg.norm(t[-1,0]-t[-1,1]),2.5)
                self.assertLess(np.linalg.norm(t[-1,2]-t[-1,meta['partner']]),1.55)
                self.assertGreaterEqual(meta['spectator_A'],6.)
    def test_independent(self):
        a,b=[by(B/f'replication/{name}.csv') for name in ['heldout','heldout_half']]
        self.assertEqual(set(a),set(range(4096,36864)))
        matches=matched(replay(a),replay(b))
        self.assertEqual(len(matches),179)
        self.assertTrue(all(q['quality']=='True' for q in a.values()))
        self.assertEqual(matches,obj(B/'replication/heldout.json')['matched_indices'])
    def test_comparators(self):
        for T in [1200,2880]:
            a=by(A/f'benchmarks/{T}.csv')
            b=by(A/f'benchmarks/{T}_check.csv')
            m=matched(replay(a),replay(b))
            info=obj(A/f'benchmarks/{T}.json')
            self.assertEqual(m,info['matched_indices'])
            self.assertAlmostEqual(info['rate_cm3_molecule_s']/(len(m)*flux(T)/len(a)),1.,places=10)
        self.assertGreater(obj(A/'benchmarks/1200.json')['Wilson_95'][0],obj(A/'benchmarks/1200.json')['experimental_comparator'])
    def test_controls(self):
        for label in ['solar_O_N2','shock_O_N2']:
            self.assertEqual(len(by(A/f'batches/{label}.csv')),1024)
            self.assertFalse(replay(by(A/f'batches/{label}.csv')))
            extended=obj(A/f'robustness/{label}_extended.json')
            self.assertEqual(extended['unresolved'],[])
            self.assertEqual(extended['exchanges'],0)
        gas=rows(A/'flash/reactant_controls.csv')
        self.assertEqual(float(gas[-1]['final_NO']),0)
        self.assertAlmostEqual(float(gas[1]['final_NO'])/float(gas[0]['final_NO']),1.,places=6)
        grid=rows(A/'pulses/grid.csv')
        self.assertEqual(len(grid),49)
        self.assertFalse(obj(A/'pulses/excluded.json'))
        self.assertGreater(float(grid[0]['NO'])/float(grid[2]['NO']),60)
        self.assertLess(max(float(q['element_error']) for q in grid),1.e-9)
    def test_energy_identity(self):
        for record in obj(A/'derivative_test.json').values():
            self.assertEqual(record['energy_delta_eV'],0.)
            self.assertLess(record['corrected'],1e-5)
        for bench in ('fused','sparse'):
            for record in obj(A/f'{bench}.json').values():
                self.assertEqual(max(record['max_abs_E_and_G_errors']),0.)
                self.assertEqual(np.max(record['trajectory_errors']),0.)
    def test_display(self):
        html=Path('Origins.html').read_text()
        values=json.loads(html.split('const DATA=',1)[1].split(';</script>',1)[0])
        self.assertEqual(len(values['cases']),60)
        for name,trace in values['cases'].items():
            q=trace['m'];p=B if q['group']=='shock_N_O2' else A
            record=frame(p/'examples'/f"{q['group']}_{q['number']}_{q['dt_fs']}.npz")
            self.assertEqual(trace,record)
        self.assertEqual(len(values['grid']),49)
        self.assertEqual(values['primary']['heldout'],179)
    def test_transfer(self):
        rt=rows(A/'transfer/results.csv')
        self.assertEqual(len(rt),4)
        for q in rt:
            r=rows(A/('transfer/'+q['case']+'.csv'))
            self.assertEqual(len(r),2*int(q['attempts']))
            a,b=[{int(e['number']):e for e in r[k::2]} for k in range(2)]
            self.assertEqual(len(matched(replay(a),replay(b))),int(q['matched']))
    def test_approach_points(self):
        root=A/'approach'
        for basis in ['cc-pvdz','cc-pvdz_nevpt2','cc-pvtz_nevpt2']:
            f=root/basis
            grid=rows(f/'relative.csv')
            self.assertEqual(len(grid),10)
            for point in grid:
                identity=point['draw']+'_'+point['point']+'.json'
                q=obj(f/identity);g=obj(root/identity)
                self.assertEqual(q['tag']+'.json',identity)
                self.assertTrue(q['converged'])
                self.assertAlmostEqual(q['spin2'],.75,places=6)
                self.assertAlmostEqual(sum(q['natural']),11.,places=5)
                r=np.array(g['xyz_A'])
                self.assertAlmostEqual(float(point['nearest']),np.min(np.linalg.norm(r[:2]-r[2],axis=1)),places=9)
                if basis.endswith('nevpt2'):
                    self.assertLess(q['NEVPT2_Eh'],0.)
                    if point['point']=='0':self.assertEqual(float(point['nevpt2_delta_eV']),0.)
