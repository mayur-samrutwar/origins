"""Repeat the entire N+O2 study in a separate tree after the derivative correction."""
import os,shutil,subprocess,sys,json
from pathlib import Path
def run():
    base=Path('revised')
    if base.exists():raise FileExistsError('Use a fresh study directory. No saved runs have been changed.')
    if not Path('evidence/derivative_test.json').exists() or not Path('evidence/fused.json').exists():
        raise ValueError('Run force_audit.py first')
    shutil.copytree('evidence/inputs',base/'evidence/inputs')
    env=dict(os.environ,ORIGINS_RUN_FIXED='1')
    main=Path(__file__).resolve().parent
    for cmd in ['batch.py shock_N_O2 --workers 5','refine.py','robustness.py','replicate.py','resolution.py']:
        script,*args=cmd.split()
        subprocess.run([sys.executable,str(main/script),*args],env=env,cwd=base,check=True)
if __name__=='__main__':run()
