"""Repeat one outlying unrestricted calculation with an orbital guess transferred from equilibrium."""
import electronic
from electronic import *
from pyscf import gto,scf,cc
def retry(basis):
    saved='quantum' if basis=='cc-pvdz' else 'triple_zeta'
    prior=json.loads(Path('evidence',saved,'2500.json').read_text())
    atoms=[json.loads(Path('evidence',saved,'atom'+s+'.json').read_text()) for s in 'NO']
    def mol(r):
        return gto.M(atom=[('N',[0.,0.,0.]),('O',[r,0.,0.])],symmetry='C2v',unit='Angstrom',spin=1,basis=basis,verbose=0,max_memory=1150)
    def mf(m):
        sc=scf.UHF(m)
        sc.chkfile=None;sc.conv_tol=2e-10;sc.max_cycle=150
        return sc
    start=mf(mol(1.15077));start.kernel()
    assert start.converged
    new=mf(mol(prior['dist_A']))
    dm0=np.array([scf.addons.project_dm_nr2nr(start.mol,d,new.mol) for d in start.make_rdm1()])
    new.kernel(dm0=dm0)
    if not new.converged:
        new=mf(new.mol).newton()
        new.kernel(dm0=dm0)
    assert new.converged
    state=cc.UCCSD(new,frozen=2)
    state.conv_tol=2e-8;state.max_cycle=100
    state.kernel()
    assert state.converged
    Et=state.e_tot+state.ccsd_t()
    with np.load('evidence/examples/shock_N_O2_2500_0.05.npz') as f:
        v=f['final_v'];i=json.loads(str(f['meta']))['partner']
        ke=.5*15.999*14.007/(15.999+14.007)*atomic_mass*1e10/elementary_charge*np.sum((v[2]-v[i])**2)
    return dict(basis=basis,case=2500,old_UHF_Eh=prior['hf_Eh'],new_UHF_Eh=new.e_tot,old_spin=prior['HF_spin2_expectation'],
          new_spin=new.spin_square()[0],old_correlated_Eh=prior['total_Eh'],new_correlated_Eh=Et,
          new_relative_energy_eV=(Et-sum(q['total_Eh'] for q in atoms))*pc['Hartree energy in eV'][0]+ke)
if __name__=='__main__':
    res=[retry(b) for b in ('cc-pvdz','cc-pvtz')]
    print(res);save('evidence/spin_check.json',res)
