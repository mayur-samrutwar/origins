"""Parity checks for the actual browser worker. Requires Node.js, no npm packages."""
import json
import shutil
import subprocess
import unittest

import numpy as np

from build_site import worker
from origins.pes import evaluate, minimum
from origins.scatter import CONV, inspect, integrate


def node(script):
    src='const self={};\n'+worker()+'\n'+script
    return json.loads(subprocess.check_output(['node','-'],input=src,text=True))


@unittest.skipUnless(shutil.which('node'),'requires Node.js for browser parity')
class Browser(unittest.TestCase):
    def test_trajectories(self):
        data=node("""
          const runs=[];
          self.postMessage=({state,coarse,m,x,time,result})=>{
            if(m.contact_start_fs!==null && !time.includes(m.contact_start_fs))throw Error('onset missing');
            runs.push({state,coarse,m,last:x.at(-1),result});
          };
          const inputs=[{trial:248},{trial:0},{trial:1074},{trial:248,energy:1.2,b:3,spin:2},
                        {trial:'random',seed:3987},{trial:'random',seed:3987}];
          for(const data of inputs)self.onmessage({data});
          console.log(JSON.stringify(runs));
        """)
        self.assertEqual(data[0]['result'],'exchange')
        self.assertEqual(data[1]['result'],'departed')
        self.assertEqual(data[2]['result'],'departed')
        self.assertEqual(data[-1],data[-2])
        for i,run in enumerate(data[:-1]):
            state=run['state']
            key=f"NO2_{state['spin']}Ap_fast"
            x=np.reshape(state['x'],(3,3))
            v=np.reshape(state['v'],(3,3))
            mass=np.array([15.999,15.999,14.007])
            self.assertLess(np.max(abs(mass@v)),1.e-12)
            dv=v[2]-(v[0]+v[1])/2
            self.assertAlmostEqual(state['energy'],.5*mass[2]*mass[:2].sum()/mass.sum()*dv@dv/CONV)
            self.assertAlmostEqual(state['b'],6*np.linalg.norm(dv[1:])/np.linalg.norm(dv))
            for tag,h in [('coarse',.05),('m',.025)]:
                with self.subTest(trial=i,dt=h):
                    native=integrate(key,x,v,h)
                    ref=inspect(dict(surface=key),native,h)
                    got=run[tag]
                    for field in ('elapsed_fs','duration_fs','partner','exchange','quality','contact_start_fs'):
                        self.assertEqual(got[field],ref[field],field)
                    for field in ('old_final_A','final_NO_A','drift_eV','internal_eV'):
                        if ref[field] is None:self.assertIsNone(got[field])
                        else:self.assertAlmostEqual(got[field],ref[field],delta=2.e-6,msg=field)
                    if tag=='m':
                        np.testing.assert_allclose(run['last'],native[0][-1],rtol=0,atol=2.e-6)

    def test_energy_and_gradient(self):
        # Include the localized angular correction as well as distorted and separated geometries.
        points=[[1.25,0,0,-.39,1.16,0,0,0,0],[.02,.23,-.13,1.31,-.1,.32,1.45,1.24,0],
                [-.6,0,0,.6,0,0,4,3,0]]
        data=node('const xyz='+json.dumps(points)+';\n'+"""
            const g=new Float64Array(9);
            console.log(JSON.stringify([2,4,6].map(spin=>
              xyz.map(x=>[engine.evaluate(spin,x,g),...g]))));
        """)
        for spin,rows in zip([2,4,6],data):
            key=f'NO2_{spin}Ap_fast'
            np.testing.assert_allclose(minimum(key)[:2],[1.2076080353912113,74.4582930423121],rtol=2.e-6)
            for row,x in zip(rows,points):
                energy,gradient=evaluate(key,np.reshape(x,(3,3)))
                np.testing.assert_allclose(row,[energy,*gradient.ravel()],rtol=0,atol=1.e-8)

    def test_sampler(self):
        # Test the generated gas sample without conditioning on the reaction outcome.
        stats=node("""
          const bins=[0,0,0];let offset=0,energy=0;
          const count=10000;
          for(let seed=0;seed<count;seed++){
            const state=sample(INPUTS,seed);
            bins[state.spin/2-1]++;
            offset+=(state.b/6)**2;
            energy+=state.energy/(8.617333262145179e-5*state.T);
          }
          console.log(JSON.stringify([...bins,offset,energy].map(x=>x/count)));
        """)
        np.testing.assert_allclose(stats,[1/6,2/6,3/6,.5,2],atol=.035,rtol=0)
