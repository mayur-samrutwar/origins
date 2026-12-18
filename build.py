"""Compile each independent surface into its own shared object. No fast math."""
import subprocess, pathlib,sys,os,json,hashlib
from concurrent.futures import ThreadPoolExecutor
ROOT=pathlib.Path(__file__).resolve().parent
def compile_one(f):
    build=ROOT/'build'
    dest=build/(f.stem+'.so')
    flags=['gfortran','-shared','-O3','-ffp-contract=off','-fPIC','-ffree-line-length-none']
    if sys.platform=='darwin':
        sdk=subprocess.check_output(['xcrun','--show-sdk-path'],text=True).strip()
        flags+=['-isysroot',sdk,'-L'+sdk+'/usr/lib']
    files=[f]
    if (ROOT/'origins'/'verlet.f90').exists():files.append(ROOT/'origins'/'verlet.f90')
    cmd=flags+[str(p) for p in files]+['-o',str(dest)]
    subprocess.run(cmd,check=True,cwd=build)
    return [f.name,hashlib.sha256(f.read_bytes()).hexdigest(),dest.name]
if __name__=='__main__':
    (ROOT/'build').mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as p:
        for item in p.map(compile_one,sorted((ROOT/'inputs'/'pes').glob('*.f90'))):print(item)
