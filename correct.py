"""Build local derivative corrections and an optional fused pair-energy/gradient evaluation.
The published coefficients and on-disk files are immutable. No fast-math flags.
"""
import re
from build import ROOT,compile_one
from build_nn import main as build_nn

def derivative(s):
    for i,j in ((2,3),(3,2)):
        old=f'(1/R({j})-tmp2)'
        new=f'(1/R({j})-tmp2/R({i}))'
        if s.count(old)!=1:raise ValueError('unrecognized patch source')
        s=s.replace(old,new)
    return '! Origins derivative fix: chain rule of the cosine for NO1 and NO2. See correct.py.\n'+s

def fuse(s):
    s=re.sub(r'(?im)^ *end module ',r'      double precision :: origin_pair_grad(3)\n      end module ',s,count=1)
    for i,j in [(1,4),(2,3),(3,3)]:
        first=f'call ev2gm2(dist,v2{i},dv2dr,{j},0)'
        second=f'call ev2gm2(dist,v2{i},dv2dr{i},{j},1)'
        if s.count(first)!=1 or s.count(second)!=1:raise ValueError('unexpected pair routine')
        s=s.replace(first,f'call ev2gm2(dist,v2{i},origin_pair_grad({i}),{j},1)')
        s=s.replace(second,f'dv2dr{i}=origin_pair_grad({i})')
    return '! Origins optimization: reuse same-geometry pair derivatives. See correct.py.\n'+s
def main():
    folder=ROOT/'build'
    folder.mkdir(exist_ok=True)
    for f in sorted((ROOT/'inputs'/'pes').glob('NO2*.f90')):
        s=f.read_text()
        if '2Ap_' in f.name:
            s=derivative(s)
            fixed=folder/f.name.replace('_ZV','_fixed_ZV')
            fixed.write_text(s)
            print(compile_one(fixed))
        fast=folder/f.name.replace('_ZV','_fast_ZV')
        fast.write_text(fuse(s))
        print(compile_one(fast))
    build_nn(derivative)
if __name__=='__main__':main()
