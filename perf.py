from origins.scatter import *
from origins.pes import check
from pathlib import Path
import time,json
def micro():
    dist=dict(T=[2800.],cdf=[1.],location=[0.])
    cases={}
    for label in list(GROUPS)[:2]:
        for i in range(30):
            z=draw(label,i,dist)
            cases.setdefault(z[0]['surface'],z)
    assert len(cases)==5
    out={}
    for key,(meta,x,v) in sorted(cases.items()):
        r=check(key)
        assert r['fd_error']<1e-5 and r['swap_grad']<1.e-9
        vals={};times=[[],[]]
        for k in range(3):
            for i in [k%2,1-k%2]:
                t=time.perf_counter()
                vals[i]=integrate(key,x,v,.1,20.,False) if i else reference(key,x,v,.1,20.)
                times[i].append(time.perf_counter()-t)
        err=[float(abs(a-b).max()) for a,b in zip(vals[0],vals[1])]
        assert max(err)<1e-8
        out[key]=dict(**r,elapsed_s=times,max_abs_errors=err,speedup=np.median(times[0])/np.median(times[1]))
        print(key,round(out[key]['speedup'],3),times[1],err,flush=True)
    Path('evidence/forces.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':micro()
