import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest,json
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from origins import solar,shock,pulse,ordinates,photochemistry
from origins.common import distribution
from origins.scatter import draw,integrate,inspect,reference,span,kB,GROUPS
from origins.pes import evaluate,check,SURFACES
from batch import dist

class Solar(unittest.TestCase):
    def test_exact_slab(self):
        mu=.56;q=1/mu
        for tau in [.002,.12,1.,3.]:
            for w in [0.,.02,.55,.999999,1.]:
                a=(1-w/2)/solar.MD;b=w/(2*solar.MD)
                L=expm(tau*np.array([[-a,b,w*q/2],[-b,a,-w*q/2],[0,0,-q]]))
                expected=[-L[1,0]/L[1,1],1/L[1,1],L[2,2],L[0,2]-L[0,1]*L[1,2]/L[1,1],-L[1,2]/L[1,1]]
                actual=solar.layer(np.array([(1-w)*tau]),np.array([w*tau]),mu)
                np.testing.assert_allclose(np.ravel(actual),expected,atol=5e-12,rtol=5e-10)
    def test_adding_doubling(self):
        r=np.random.default_rng(155)
        a=r.exponential(.4,(9,13))
        b=r.exponential(.2,(9,13))
        for mu in [.17,.5,.9]:
            fast=solar.transport(a,b,mu,.32)
            matrix=ordinates.solve_column(a,b,mu,.32,n=1)
            for field in fast:np.testing.assert_allclose(fast[field],matrix[field],atol=1e-10)
    def test_vacuum_absorption_scattering(self):
        a=np.array([[0.,1.,0.,0.],[0.,.5,0.,0.]])
        b=np.array([[0.,0.,.7,1.],[0.,0.,1.4,30.]])
        for fn in [solar.transport,ordinates.solve_column]:
            d=fn(a,b,.5,.7)
            np.testing.assert_allclose(d['direct'][0,:2],[1,np.exp(-3.)],atol=1e-11)
            np.testing.assert_allclose(.3*(d['direct'][0]+d['down'][0])+d['lost'].sum(0)+d['up'][-1],1.,atol=3e-10,rtol=0)
            self.assertEqual(d['lost'][:,2:].sum(),0.)
    def test_source(self):
        d,dist0,_,_=solar.calculate(scale=0)
        self.assertIsNone(dist0)
        self.assertEqual(sum(d['dissociations_m2_s'].values()),0)
        r,dist1,l,s=solar.calculate()
        self.assertLess(r['max_photon_residual'],2e-10)
        self.assertEqual(len(l),100)
        self.assertEqual(s.shape,(4000,6))
        self.assertAlmostEqual(dist1['cdf'][-1],1.)
        self.assertAlmostEqual(r['primary_OH']/4.293812340048623e15,1.,places=7)
        with self.assertRaises(ValueError):solar.calculate(angle=90)
        with self.assertRaises(ValueError):solar.calculate(albedo=1.1)
    def test_multistream_limits(self):
        r=np.random.default_rng(17)
        a=r.exponential(.15,(6,5));b=r.exponential(.4,(6,5))
        for n in (2,4,6):
            x=ordinates.solve_column(a,b,.36,.8,n)
            y=ordinates.solve_column(a,b,.36,.8,n,hmax=.05)
            for key in x:np.testing.assert_allclose(x[key],y[key],atol=4e-10)
            z=ordinates.solve_column(np.repeat(a/2,2,axis=0),np.repeat(b/2,2,axis=0),.36,.8,n)
            np.testing.assert_allclose(z['down'][::2],x['down'],atol=4e-10)
class Shell(unittest.TestCase):
    def test_jump_and_release(self):
        gas=shock.gas_model()
        j,p=shock.path(gas,1000.,.0055)
        self.assertLess(abs(j['energy_jump_residual_J_kg']),1.e-5)
        self.assertAlmostEqual(j['rho0']*j['speed_m_s']**2*(1-1/j['compression'])+shock.P0,j['p_Pa'],places=6)
        self.assertAlmostEqual(p(0.)[0],j['p_Pa'],places=5)
        self.assertEqual(p(j['duration_s']),(shock.P0,0.))
        self.assertAlmostEqual(j['T_K'],3019.80964,places=4)
        with self.assertRaises(ValueError):shock.path(gas,1000.,.005)
        with self.assertRaises(ValueError):shock.path(gas,1000.,.1)
    def test_pulse(self):
        gas=shock.gas_model()
        p0,f=shock.path(gas,1000.,.0055)
        for width in [1e-8,2e-6,5e-6,50e-6]:
            j,g=pulse.ramp(gas,1000.,.0055,shock.T0,shock.P0,shock.BASE,1.4,width)
            if width<1e-7:self.assertAlmostEqual(p0['T_K'],j['T_K'],places=6)
            self.assertAlmostEqual(j['p_Pa'],g(0)[0],places=5)
            for t in (.1*j['duration_s'],.84*j['duration_s']):
                h=t*1e-5
                slope=(g(t+h)[0]-g(t-h)[0])/(2*h)
                self.assertAlmostEqual(g(t)[1]/slope,1,places=5)
            edge=width-j['arrival_s']
            if 0<edge<j['duration_s']:self.assertAlmostEqual(g(edge-1e-15)[0]/g(edge+1e-15)[0],1.,places=7)
    def test_light_stoichiometry(self):
        g=shock.gas_model()
        g.TPX=1421,3e5,dict(N2=.8,CO2=.1,H2O=.025,NO=.01,O2=.02,CH4=.005,H2=.01,NO2=.01,CO=.02)
        photo,power=photochemistry.Light(g)(g)
        self.assertGreater(power,0)
        for e in g.element_names:
            v=np.array([g.n_atoms(k,e) for k in range(g.n_species)])
            self.assertLess(abs(v@photo),np.max(abs(photo))*1.e-12)
    def test_solvers(self):
        m,b=shock.evolve(1000.,.0055,rtol=2e-9,atol=1e-22)
        q,r=shock.evolve(1000.,.0055,method='Radau',analytic=True,rtol=2e-8,atol=1e-19)
        for info in (m,q):
            self.assertLess(info['max_energy_error_J_kg'],.02)
            self.assertLess(info['max_element_error'],1e-10)
        self.assertAlmostEqual(b[-1]['NO']/r[-1]['NO'],1,places=5)
        self.assertLess(abs(b[-1]['T_K']-r[-1]['T_K']),.01)
    def test_inert(self):
        m,r=shock.evolve(1000.,.0055,reactive=False)
        self.assertEqual(max(abs(q['NO']) for q in r),0.)
        self.assertLess(m['max_element_error'],1e-12)
class Collisions(unittest.TestCase):
    def test_gradient_and_exchange_symmetry(self):
        for key in SURFACES+['NO2_2Ap_fixed','NO2_2Ap_fixed_nn','NO2_4Ap_nn','NO2_6Ap_nn']:
            info=check(key)
            self.assertLess(info['fd_error'],1e-5,key)
            self.assertLess(info['swap_E'],1.e-9,key)
            self.assertLess(info['swap_grad'],1.e-8,key)
            self.assertLess(info['force_sum'],1.e-10,key)
    def test_patch_regression(self):
        q=np.deg2rad(105.)
        x=np.array([[1.25,0.,0.],[1.25*np.cos(q),1.25*np.sin(q),0.],[0.,0.,0.]])
        axis=np.zeros_like(x);axis[0,0]=1.
        for k,fix in [('NO2_2Ap','NO2_2Ap_fast'),('NO2_2Ap_nn','NO2_2Ap_fixed_nn')]:
            h=1.e-4
            fd=(evaluate(k,x+h*axis)[0]-evaluate(k,x-h*axis)[0])/(2*h)
            e,g=evaluate(k,x);e2,g2=evaluate(fix,x)
            self.assertEqual(e,e2)
            self.assertGreater(abs(fd-g[0,0]),.02)
            self.assertLess(abs(fd-g2[0,0]),1e-5)
    def test_python_native_and_optimized_parity(self):
        for i,key in enumerate(SURFACES):
            fast=key+('_fast' if i<3 else '_sparse')
            if i==0:key+='_fixed'
            sample='shock_N_O2' if i<3 else 'shock_O_N2'
            _,x,v=draw(sample,i,dist(sample))
            ref=reference(key,x,v,.05,4.)
            cand=integrate(fast,x,v,.05,4.,False)
            for a,b in zip(ref,cand):np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-11)
    def test_statistics(self):
        with self.assertRaises(ValueError):distribution([0],[1],[2])
        d=distribution([1],[1900.],[0.])
        draws=[draw('shock_N_O2',i,d)[0] for i in range(5000)]
        self.assertLess(abs(np.mean([q['incoming_eV'] for q in draws])/(kB*1900)-2),.07)
        self.assertLess(abs(np.mean([(q['offset_A']/6)**2 for q in draws])-.5),.02)
        self.assertTrue(all(0<=q['offset_A']<6 for q in draws))
    def test_contact_duration(self):
        self.assertEqual(span(np.array([2.,1.,1.,1.,2.,1.,1.]),1.55,10.),(20.,10.))
        self.assertEqual(span(np.array([1.6,1.9]),1.55,5.),(0.,None))
    def test_determinism_and_replay(self):
        for i,expected in [(0,False),(248,True),(1074,False),(1461,False)]:
            m,x,v=draw('shock_N_O2',i,dist('shock_N_O2'))
            m['surface']=m['surface'].removesuffix('_fast')+'_fast'
            data=integrate(m['surface'],x,v,.05)
            r=inspect(m,data,.05)
            self.assertTrue(r['quality'])
            self.assertEqual(r['exchange'],expected)
            if expected:
                self.assertEqual(r['partner'],1)
                self.assertLess(r['internal_eV'],0)
                self.assertGreater(r['old_final_A'],2.5)
                self.assertGreaterEqual(r['spectator_A'],6)
if __name__=='__main__':unittest.main()
