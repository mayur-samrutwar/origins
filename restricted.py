"""Spin-pure ROHF reference sensitivity for the single high-spin-contamination outlier."""
import electronic
from electronic import *
from pyscf import gto,scf,cc
def point(symbols,r,S,basis):
    mol=gto.M(atom=[(a,[i*r,0.,0.]) for i,a in enumerate(symbols)],unit='Angstrom',spin=S,basis=basis,verbose=0,max_memory=1100)
    ref=scf.ROHF(mol)
    ref.conv_tol=1e-10
    ref.max_cycle=100
    ref.kernel()
    if not ref.converged:
        ref=ref.newton()
        ref.kernel()
    assert ref.converged
    single=ref.to_uhf()
    state=cc.UCCSD(single,frozen=len(symbols));state.max_cycle=100;state.conv_tol=2.e-8;state.kernel()
    assert state.converged
    return dict(spin_squared=single.spin_square()[0],rohf_Eh=ref.e_tot,total_Eh=state.e_tot+state.ccsd_t())
def main():
    p=Path('evidence/quantum/2500.json');row=json.loads(p.read_text())
    with np.load('evidence/examples/shock_N_O2_2500_0.05.npz') as f:
        v=f['final_v'];i=json.loads(str(f['meta']))['partner']
        ke=.5*15.999*14.007/(15.999+14.007)*atomic_mass*1e10/elementary_charge*np.sum((v[2]-v[i])**2)
    result={}
    for basis in ['cc-pvdz','cc-pvtz']:
        x={s:point(s,row['dist_A'],sz,basis) for s,sz in [('NO',1),('N',3),('O',2)]}
        x['internal_eV']=(x['NO']['total_Eh']-x['N']['total_Eh']-x['O']['total_Eh'])*pc['Hartree energy in eV'][0]+ke
        result[basis]=x
        save('evidence/restricted.json',result)
        print(basis,x['NO']['spin_squared'],x['internal_eV'],flush=True)
if __name__=='__main__':main()
