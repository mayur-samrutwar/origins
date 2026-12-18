"""Run an isolated reproduction in a new folder. Build libraries in the source tree first."""
from pathlib import Path
import argparse,sys,os,shutil,subprocess
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory',type=Path)
    p.add_argument('--all',action='store_true',help='run all ensembles, electronic checks and dashboard')
    p.add_argument('--quantum-python',type=Path,help='optional separate PySCF Python executable')
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    qpython=str(a.quantum_python.absolute()) if a.quantum_python else sys.executable
    folder=a.run_directory.absolute()
    if folder.exists():p.error('choose a new directory to protect existing results')
    if not (root/'build/NO2_2Ap_fast_ZV.so').exists():p.error('compile with build.py, build_nn.py, specialize.py and correct.py first')
    folder.mkdir(parents=True)
    env=os.environ.copy()
    env.pop('ORIGINS_RUN_FIXED',None)
    env.pop('ORIGINS_BASIS',None)
    def run(cmd,cwd=folder,exe=sys.executable,**opts):
        script,*args=cmd.split()
        print(f'Running {cmd} in {cwd.name}',flush=True)
        subprocess.run([exe,str(root/script),*args],cwd=cwd,env={**env,**opts},check=True)
    for cmd in ['sunlight.py','flash.py','force_audit.py','perf.py','parity.py','grid.py','angular.py','comparison.py','pulses.py']:
        run(cmd)
    if not a.all:return
    run('batch.py shock_N_O2 shock_O_N2 solar_O_N2 --workers 5')
    for cmd in ['refine.py','resolution.py','robustness.py','replicate.py','rerun.py','controls.py','transfer.py','benchmark.py','diagnose.py']:
        run(cmd)
    for cwd in [folder,folder/'revised']:
        for basis in ['cc-pvdz','cc-pvtz']:
            run('electronic.py',cwd,qpython,ORIGINS_BASIS=basis)
        if (cwd/'evidence/triple_zeta/2500.json').exists():
            run('spin_check.py',cwd,qpython)
            run('restricted.py',cwd,qpython)
    run('approach.py')
    for job in ['cc-pvdz cas','cc-pvdz nevpt2','cc-pvtz nevpt2']:
        run('multireference.py '+job,folder,qpython)
    shutil.copytree(root/'web',folder/'web')
    run('summary.py')
    run('build_view.py')
if __name__=='__main__':main()
