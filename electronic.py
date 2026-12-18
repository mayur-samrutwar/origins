"""Independent frozen-product test, not propagation. Frozen-core UCCSD(T) and unrestricted HF index."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys,time
import numpy as np
from scipy.constants import physical_constants as pc,atomic_mass,elementary_charge
from origins.common import save,table
BASIS=os.getenv('ORIGINS_BASIS','cc-pvdz')
assert BASIS in ('cc-pvdz','cc-pvtz')

def solve(case):
    from pyscf import gto,scf,cc
    sym,r,sz,name=case
    mol=gto.M(atom=[(a,[i*r,0.,0.]) for i,a in enumerate(sym)],unit='Angstrom',spin=sz,basis=BASIS,verbose=0,max_memory=1150)
    ref=scf.UHF(mol)
    ref.chkfile=None;ref.conv_tol=2e-10
    ref.kernel()
    solver='DIIS'
    if not ref.converged:
        solver='DIIS then Newton'
        ref=ref.newton()
        ref.max_cycle=100
        ref.kernel()
    if not ref.converged:raise RuntimeError(f'UHF failure on {name}')
    d=ref.make_rdm1()@ref.get_ovlp()
    index=None
    if len(sym)==2:
        n=mol.aoslice_by_atom()[0,3]
        index=float(2*np.sum(d[:,:n,n:]*d[:,n:,:n].transpose(0,2,1)))
    state=cc.UCCSD(ref,frozen=len(sym))
    state.conv_tol=2e-8;state.max_cycle=100
    state.kernel()
    if not state.converged:raise RuntimeError(f'CCSD failure on {name}')
    triples=state.ccsd_t()
    return dict(case=name,basis=BASIS,solver=solver,atoms=sym,spin2=sz,dist_A=r,hf_Eh=ref.e_tot,HF_spin2_expectation=ref.spin_square()[0],
           HF_Mayer_index=index,ccsd_Eh=state.e_tot,triples_Eh=triples,total_Eh=state.e_tot+triples)
def main():
    root=Path('evidence/quantum' if BASIS=='cc-pvdz' else 'evidence/triple_zeta');root.mkdir(exist_ok=True)
    ref=[('N',0.,3,'atomN'),('O',0.,2,'atomO'),('OO',1.20761,2,'inputO2'),('NO',1.15077,1,'minimumNO')]
    cases=list(ref)
    d=json.loads(Path('evidence/batches/shock_N_O2.json').read_text())
    Econv=pc['Hartree energy in eV'][0]
    for idx in d['confirmed']:
        with np.load(f'evidence/examples/shock_N_O2_{idx}_0.05.npz') as f:
            meta=json.loads(str(f['meta']))
            cases.append(('NO',meta['final_NO_A'],1,str(idx)))
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures={case[3]:pool.submit(solve,case) for case in cases if not (root/(case[3]+'.json')).exists()}
        for name,f in futures.items():
            try:
                obj=f.result();save(root/(name+'.json'),obj)
                print(name,obj['total_Eh'],round(time.perf_counter()-start,2),flush=True)
            except Exception as exc:
                save(root/(name+'.failure.json'),dict(reason=repr(exc)))
                print(name,'failed',repr(exc),flush=True)
    vals={j:json.loads((root/(j+'.json')).read_text()) for _,_,_,j in cases if (root/(j+'.json')).exists()}
    N,O=[vals['atom'+a]['total_Eh'] for a in 'NO']
    records=[]
    for _,_,_,j in cases[2:]:
        if j not in vals:continue
        v=vals[j];v.setdefault('basis',BASIS);v.setdefault('solver','DIIS');ke=0.
        if j.isnumeric():
            with np.load(f'evidence/examples/shock_N_O2_{j}_0.05.npz') as f:
                meta=json.loads(str(f['meta']));vel=f['final_v'];i=meta['partner']
                ke=.5*15.999*14.007/(15.999+14.007)*atomic_mass*1e10/elementary_charge*np.sum((vel[2]-vel[i])**2)
        isolated=O+(O if v['atoms']=='OO' else N)
        records.append(dict(**v,relative_kinetic_eV=ke,internal_eV=(v['total_Eh']-isolated)*Econv+ke))
    table(root/'fragments.csv',records)
    delta=(vals['minimumNO']['total_Eh']+O-vals['inputO2']['total_Eh']-N)*Econv
    print('Reference exchange energy, eV',delta)
    save(root/'check.json',dict(reference_exchange_eV=delta,attempted=len(cases)-4,finished=len(records)-2,
         bound=sum(u['internal_eV']<0 for u in records[2:]),failures=sorted(set(c[3] for c in cases)-set(vals))))
if __name__=='__main__':main()
