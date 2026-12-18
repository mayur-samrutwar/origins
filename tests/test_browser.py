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

    def test_compiled_kernel_exact(self):
        data=node("""
          const ref=collisionEngine(MODEL);
          const a=new Float64Array(9),b=new Float64Array(9);
          let n=0,delta=0;
          for(const spin of [2,4,6]){
            for(let k=1;k<241;k++){
              const x=[-.61,.1,0,.61,-.1,0,Math.sin(k),.7+k/70,Math.sin(k/25)];
              delta=Math.max(delta,Math.abs(ref.evaluate(spin,x,a)-engine.evaluate(spin,x,b)));
              for(let j=0;j<9;j++)delta=Math.max(delta,Math.abs(a[j]-b[j]));
              n++;
            }
          }
          for(const state of Object.values(INPUTS.states)){
            if(JSON.stringify(ref.run(state))!==JSON.stringify(engine.run(state)))throw Error('Trace differs');
          }
          console.log(JSON.stringify([n,delta]));
        """)
        self.assertEqual(data,[720,0])

    def test_initial_vibration_and_heating(self):
        from scipy.constants import hbar,atomic_mass,elementary_charge
        spacing=hbar*np.sqrt(74.4582930423121*elementary_charge*1.e20/(15.999*.5*atomic_mass))/elementary_charge
        data=node("""
          const pairs=[];let total=0,expected=0;
          for(let seed=0;seed<12000;seed++){
            const q=sample(INPUTS,seed,2,true);
            if(seed<32)pairs.push([sample(INPUTS,seed,2),q]);
            total+=q.level;expected+=1/Math.expm1(.19725205284213781/(8.617333262145179e-5*q.T));
          }
          console.log(JSON.stringify([pairs,total/12000,expected/12000]));
        """)
        self.assertAlmostEqual(data[1],data[2],delta=.035)
        with open('evidence/transfer/pulse2_input.json') as f:gas=json.load(f)
        for first,q in data[0]:
            for name in ('energy','b','spin','T','bar','time_s'):
                self.assertEqual(first[name],q[name])
            self.assertEqual(gas['T'][gas['location'].index(q['time_s'])],q['T'])
            x,v=np.reshape(q['x'],(3,3)),np.reshape(q['v'],(3,3))
            dr=x[0]-x[1]
            r=np.linalg.norm(dr)
            speed=(v[0]-v[1])@(dr/r)
            E=.5*74.4582930423121*(r-1.2076080353912113)**2+.5*15.999*.5*speed**2/CONV
            self.assertAlmostEqual(E,spacing*(q['level']+.5),places=11)
            self.assertLess(np.max(abs(np.array([15.999,15.999,14.007])@v)),1e-12)

    def test_batch_matches_replay_and_native(self):
        data=node("""
          const cfg={pulse:2,levels:true,horizon:5000,seed:20261585};
          let run,block;
          self.postMessage=x=>block=x;
          self.onmessage({data:{mode:'batch',config:cfg,start:0,count:2}});
          self.postMessage=x=>run=x;
          self.onmessage({data:{trial:'random',...cfg}});
          console.log(JSON.stringify([block.rows,run.m,run.state,run.result]));
        """)
        rows,m,state,result=data
        self.assertEqual(rows[0]['result'],result)
        self.assertEqual(rows[0]['fine_binding_eV'],m['internal_eV'])
        self.assertEqual(rows[0]['fine_fs'],m['elapsed_fs'])
        self.assertEqual(rows[1]['seed'],20261586)
        key=f"NO2_{state['spin']}Ap_fast"
        for tag,h in [('coarse',.05),('fine',.025)]:
            native=integrate(key,np.reshape(state['x'],(3,3)),np.reshape(state['v'],(3,3)),h,5000.)
            ref=inspect(dict(surface=key),native,h)
            self.assertEqual(rows[0][tag+'_fs'],ref['elapsed_fs'])
            self.assertTrue(ref['quality'] and ref['exchange'])
            self.assertEqual(rows[0][tag+'_partner'],ref['partner'])
            self.assertAlmostEqual(rows[0][tag+'_binding_eV'],ref['internal_eV'],delta=2.e-6)

    def test_batch_order_cancel_and_summary(self):
        data=node("""
          const {ensemble,csvReport,interval}=require('./web/ensemble.js');
          const cfg={count:12,workers:3,horizon:1200,seed:4294967293,pulse:0,levels:false};
          function run(stop,wrong){
            const queue=[];
            let closed=0;
            const job=ensemble(cfg,()=>({
              terminate(){closed++},
              postMessage(data){queue.push(()=>{
                self.postMessage=r=>{if(wrong)r.rows[0].index++;this.onmessage({data:r})};
                self.onmessage({data});
              })}
            }),()=>{});
            queue.pop()();
            if(stop)job.stop();
            while(queue.length)queue.pop()();
            return [job.run.state,closed,job.run.done,csvReport(job.run).trim().split('\\r\\n').length,
                    job.run.rows.filter(Boolean).map(r=>r.seed)];
          }
          console.log(JSON.stringify([run(false,false),run(true,false),run(false,true),interval(0,64),interval(64,64)]));
        """)
        self.assertEqual(data[0],['complete',3,12,13,[(4294967293+i)%2**32 for i in range(12)]])
        self.assertEqual(data[1][:4],['stopped',3,1,2])
        self.assertEqual(data[2][:4],['failed',3,0,1])
        self.assertEqual(data[3][0],0)
        self.assertAlmostEqual(data[3][1],.05662405979,places=7)
        self.assertEqual(data[4][1],1)
