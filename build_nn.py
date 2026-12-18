"""Create separate alternative-surface libraries. Work files keep the original upstream source intact."""
import sys,subprocess
from pathlib import Path
from build import ROOT

def main(fix=None):
    folder=ROOT/'build'
    folder.mkdir(exist_ok=True)
    for f in sorted((ROOT/'inputs'/'alternative'/'NO2').glob('*.f90')):
        key=f.stem.replace('_PIPNN','_nn')
        if fix and not key.startswith('NO2_2Ap'):continue
        if fix:key=key.replace('_nn','_fixed_nn')
        src=folder/(key+'.f90')
        txt=fix(f.read_text()) if fix else f.read_text()
        src.write_text(txt.replace('subroutine pes(x,igrad,path,p,g,d)','subroutine original(x,igrad,path,p,g,d)'))
        flags=['gfortran','-shared','-O3','-ffp-contract=off','-fPIC','-ffree-line-length-none']
        if sys.platform=='darwin':
            sdk=subprocess.check_output(['xcrun','--show-sdk-path'],text=True).strip()
            flags+=['-isysroot',sdk,'-L'+sdk+'/usr/lib']
        cmd=flags+[str(src),str(ROOT/'origins'/'nn_adapter.f90'),str(ROOT/'origins'/'verlet.f90'),'-o',key+'_ZV.so']
        subprocess.run(cmd,cwd=folder,check=True)
if __name__=='__main__':main()
