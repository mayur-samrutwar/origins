"""High-spin ROHF seed, atomic valence active space, doublet CASSCF spot checks."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.constants import physical_constants
from origins.common import save,table
root=Path('evidence/approach')
def calc(job):
    tag,basis,correlate=job
    from pyscf import gto,scf,mcscf,fci
    from pyscf.mcscf import avas
    row=json.loads((root/(tag+'.json')).read_text())
    atoms=list(zip('OON',row['xyz_A']))
    mol=gto.M(atom=atoms,unit='Angstrom',basis=basis,spin=5,verbose=0,max_memory=900)
    ref=scf.ROHF(mol)
    ref.conv_tol=1.e-10;ref.max_cycle=100;ref.chkfile=None
    ref.kernel()
    if not ref.converged:ref=ref.newton().run()
    if not ref.converged:raise RuntimeError('ROHF convergence')
    norb,nel,mo=avas.avas(ref,['N 2p','O 2p'],threshold=.50)
    if (norb,nel)!=(9,11):raise RuntimeError(f'AVAS yielded {norb} orbitals {nel} electrons')
    m=mol.copy()
    m.spin=1
    lo=scf.ROHF(m)
    lo.mo_coeff=mo
    lo.mo_occ=np.zeros(mo.shape[1]);lo.mo_occ[:11]=2;lo.mo_occ[11]=1
    lo.chkfile=None
    cas=mcscf.CASSCF(lo,9,(6,5))
    cas.fix_spin_(shift=.6,ss=.75)
    cas.fcisolver.max_cycle=120
    cas.max_cycle_macro=70
    cas.conv_tol=1.e-8;cas.conv_tol_grad=1.e-4
    cas.kernel(mo)
    spin,deg=fci.spin_op.spin_square0(cas.ci,9,(6,5))
    occ=np.linalg.eigvalsh(cas.fcisolver.make_rdm1(cas.ci,9,(6,5)))
    corr=0.
    if correlate:
        from pyscf import mrpt
        if not cas.converged or abs(spin-.75)>1.e-4:raise ArithmeticError("unreliable reference")
        corr=float(mrpt.NEVPT(cas).kernel())
    return dict(NEVPT2_Eh=corr if correlate else None,tag=tag,basis=basis,norb=int(norb),nel=int(nel),converged=bool(cas.converged),
               energy_Eh=cas.e_tot,ROHF6_Eh=ref.e_tot,spin2=spin,natural=occ.tolist())
def main(basis='cc-pvdz',method='cas',*keys):
    if method not in ('cas','nevpt2'):raise ValueError('unknown method')
    correlate=method=='nevpt2'

    folder=root/(basis+('_nevpt2' if correlate else ''));folder.mkdir(exist_ok=True)
    geom=sorted(root.glob('[0-9]*_?.json'))
    if keys:
        selected=set(keys)|{t.split('_')[0]+'_0' for t in keys}
        geom=[p for p in geom if p.stem in selected]
    start=time.time()
    with ProcessPoolExecutor(2 if correlate else 3) as p:
        runs={a.stem:p.submit(calc,(a.stem,basis,correlate)) for a in geom if not (folder/a.name).exists()}
        for tag,job in runs.items():
            try:
                v=job.result()
                print(tag,v['energy_Eh'],v['spin2'],v['converged'],round(time.time()-start,2),flush=True)
                save(folder/(tag+'.json'),v)
            except Exception as e:
                print(tag,repr(e),flush=True)
                save(folder/(tag+'.failure.json'),dict(reason=repr(e)))
    rows=[]
    for f in geom:
        if not (folder/f.name).exists():continue
        g=json.loads(f.read_text());v=json.loads((folder/f.name).read_text())
        if g['point']==0:s,t=g,v
        if not (v['converged'] and abs(v['spin2']-.75)<1.e-4):continue
        if not (folder/f"{g['index']}_0.json").exists() or g['index']!=s['index'] or not t['converged']:continue
        rows.append(dict(draw=g['index'],point=g['point'],time_fs=g['time_fs'],nearest=g['nearest_NO_A'],OO=g['OO_A'],
           poly_delta_eV=g['poly_eV']-s['poly_eV'],nn_delta_eV=g['nn_eV']-s['nn_eV'],
           casscf_delta_eV=(v['energy_Eh']-t['energy_Eh'])*physical_constants['Hartree energy in eV'][0],spin2=v['spin2']))
        if correlate:
            rows[-1]['nevpt2_delta_eV']=rows[-1]['casscf_delta_eV']+(v['NEVPT2_Eh']-t['NEVPT2_Eh'])*physical_constants['Hartree energy in eV'][0]
    if rows:table(folder/('selected.csv' if keys else 'relative.csv'),rows)
    if len(rows)!=len(geom):raise RuntimeError('Incomplete or unconverged electronic checks. See result JSON files.')
if __name__=='__main__':main(*sys.argv[1:])
