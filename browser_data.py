"""Export only the data needed for browser N + O2 dynamics from the pinned sources."""
from pathlib import Path
import re,json,csv
import numpy as np

def model_inputs():
    out={}
    for spin in (2,4,6):
        name=f'NO2_{spin}Ap'
        text=Path(f'inputs/pes/{name}_ZV.f90').read_text().lower()
        code=re.sub(r'\s+','',re.sub(r'!.*','',text).replace('&',''))
        def fp(v):return float(v.replace('d','e'))
        def array(tag,n):
            raw=code.split(f'::{tag}({n})=(/')[1].split('/)')[0]
            data=list(map(fp,raw.split(',')))
            if len(data)!=n:raise ValueError(tag)
            return data
        coeff=array('c',227)
        poly=re.findall(r'^\s*p\((\d+)\)\s*=\s*(.*)$',text,re.M)
        if len(poly)!=252:raise ValueError('inconsistent polynomial order')
        terms=[]
        for k,(i,eq) in enumerate(poly[4:],4):
            expr=eq.replace(' ','')
            if int(i)!=k or not re.fullmatch(r'p\(\d+\)\*p\(\d+\)(-p\(\d+\))*',expr):
                raise ValueError(eq)
            terms.append([int(v) for v in re.findall(r'\d+',expr)])
        basis=code.split('subroutineevbas')[1]
        indices=[i+int(offset)-1 for lo,hi,offset in re.findall(r'doi=(\d+),(\d+)b\(i\)=b1\(i\+(\d+)\)',basis)
                 for i in range(int(lo),int(hi)+1)]
        if len(indices)!=227 or len(set(indices))!=227:raise ValueError('basis')
        gm=code.split('subroutineev2gm2')[1]
        no=gm.split('elseif(imol.eq.3)then')[1]
        no_coeff=[fp(x) for x in re.findall(r'c\(\d+\)=([\d.\-+]+d[\d+\-]+)',no)]
        oo=[fp(x) for x in re.findall(r'as\(\d+\)=([\d.\-+]+d[\d+\-]+)',gm)]
        if len(no_coeff)!=12 or len(oo)!=8:raise ValueError('pair expansion')
        shared=dict(terms=terms,indices=indices,oo=oo)
        if spin==2:out.update(shared)
        elif any(out[k]!=v for k,v in shared.items()):raise ValueError('surface mismatch')
        out[spin]=dict(a=array('a',3),ab=array('ab',3),re=array('re',3),weights=coeff,
                       no=no_coeff,de=fp(no.split('de=')[1].split('c(')[0]))
    return out

def lab_inputs():
    states={}
    for i in [248,0,1074]:
        with np.load(f'revised/evidence/examples/shock_N_O2_{i}_0.05.npz') as a:
            m=json.loads(str(a['meta']))
            states[i]=dict(x=a['xyz_A'][0].ravel().tolist(),v=a['initial_v'].ravel().tolist(),
                spin=int(m['surface'][4]),energy=m['incoming_eV'],b=m['offset_A'],T=m['T_K'])
    def gas(source,trace):
        d=json.loads(Path('evidence',source).read_text())
        with Path('evidence',trace).open() as f:
            rows=list(csv.DictReader(f))
        if ([float(q['T_K']) for q in rows]!=d['T'] or
                [float(q['time_s']) for q in rows]!=d['location']):
            raise ValueError('Gas history and incident distribution are not aligned')
        return dict(T=d['T'],cdf=d['cdf'],time=d['location'],
                    bar=[float(q['bar']) for q in rows],crossings_kg=d['total'])
    return dict(states=states,**gas('inputs/shock_N_O2.json','flash/primary.csv'),
                pulse2=gas('transfer/pulse2_input.json','transfer/pulse2_trace.csv'))
