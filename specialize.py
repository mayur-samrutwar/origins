"""Eliminate unused basis entries from the published 4-body template used for N2O.
Do not modify the source files, coefficients, retained expressions or summation order.
Compile both libraries to allow parity checks on any system."""
from pathlib import Path
import re
from build import compile_one, ROOT

def mapped(source):
    s=re.sub(r'\s+', '',source.lower())
    # b1[i] = p[i-1]. Recover the published mapping b -> b2 -> b1 -> p.
    b2={int(a):int(b)-1 for a,b in re.findall(r'(?<!d)b2\((\d+)\)=b1\((\d+)\)',s)}
    for i,j,n in re.findall(r'doi=(\d+),(\d+)b2\(i\)=b1\(i\+(\d+)\)',s):
        for k in range(int(i),int(j)+1):b2[k]=k+int(n)-1
    b={int(i):b2[int(j)] for i,j in re.findall(r'(?<!d)b\((\d+)\)=b2\((\d+)\)',s)}
    assert len(b2)==2153 and len(b) in (254,256) and set(b)==set(range(1,len(b)+1))
    return b

def shrink(src):
    b=mapped(src)
    # Preserve every operation contributing to the reported energy or analytic gradient.
    statements=re.sub(r'&\s*\n\s*&?',' ',src)
    def expressions(name):
        rx=r'^\s*'+name+r'(\d+)\)\s*=([^\n]*)'
        eq={int(i):rhs.strip() for i,rhs in re.findall(rx,statements,re.M|re.I)}
        if len(eq)!=2254:raise ValueError((name,len(eq)))
        return eq
    p=expressions(r'p\(')
    d=expressions(r'dpdr\(i,')
    used=set(b.values())
    while True:
        needed={int(q) for i in used for q in re.findall(r'(?:p\(|dpdr\(i,)(\d+)\)',p[i]+' '+d[i],re.I)}
        if needed<=used:break
        used|=needed
    assert len(used)<2254
    def replace(name,body):
        nonlocal src
        regex=r'(?im)(^ *subroutine +'+name+r' *\n *use [^\n]+\n)[\s\S]*?(^ *end subroutine +'+name+r'\b)'
        src,n=re.subn(regex,lambda g:g[1]+'\n'.join('      '+line for line in body)+'\n'+g[2],src)
        if n!=1:raise ValueError(name)
    replace('evpoly',[f'p({i}) = {p[i]}' for i in sorted(used)])
    replace('evdpdr',['integer i','do i=1,6',*[f'dpdr(i,{i}) = {d[i]}' for i in sorted(used)],'enddo'])
    replace('evbas',[f'b({i})=p({b[i]})' for i in sorted(b)])
    replace('evdbdr',['integer j','do j=1,6',*[f'dbdr(j,{i})=dpdr(j,{b[i]})' for i in sorted(b)],'enddo'])
    src=re.sub(r'(?im)^ *call ev(?:d)?b(?:as|dr)2 *$',r'! redundant gather removed',src)
    return '! Origins modification: dependency-pruned basis and direct gathers. See specialize.py.\n'+src,len(used)

if __name__=='__main__':
    for f in sorted((ROOT/'inputs'/'pes').glob('N2O*.f90')):
        s,n=shrink(f.read_text())
        out=ROOT/'build'/f.name.replace('_ZV','_sparse_ZV')
        out.write_text(s); print(n,compile_one(out))
