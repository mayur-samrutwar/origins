"""Numerical derivatives across the localized angular correction, plus performance parity."""
from batch import *

def audit():
    records=[]
    for src,fix in [('NO2_2Ap','NO2_2Ap_fixed'),('NO2_2Ap_nn','NO2_2Ap_fixed_nn')]:
        for a,b in [(1.25,1.25),(1.19,1.27),(1.28,1.32)]:
            for deg in range(98,117):
                q=np.deg2rad(deg)
                x=np.array([[a,0.,0.],[b*np.cos(q),b*np.sin(q),0.],[0.,0.,0.]])
                E,G=evaluate(src,x)
                E2,G2=evaluate(fix,x)
                for h in [1e-3,1e-4,1e-5]:
                    # Fourth order symmetric derivative of the original energy.
                    def fd(axis):
                        y=[evaluate(src,x+c*h*axis)[0] for c in [-2,-1,1,2]]
                        return (y[0]-8*y[1]+8*y[2]-y[3])/(12*h)
                    F=np.array([fd(i) for i in np.eye(9).reshape(9,3,3)]).reshape(3,3)
                    records.append(dict(surface=src,NO_a=a,NO_b=b,angle_deg=deg,h_A=h,energy_delta_eV=E2-E,
                         before=np.max(abs(G-F)),corrected=np.max(abs(G2-F)),original_x=G[0,0],corrected_x=G2[0,0],finite_difference_x=F[0,0]))
    table('evidence/derivative_scan.csv',records)
    results={}
    for key in ['NO2_2Ap','NO2_2Ap_nn']:
        take=[r for r in records if r['h_A']==1e-3 and r['surface']==key]
        results[key]={k:max(abs(r[k]) for r in take) for k in ['energy_delta_eV','before','corrected']}
        print(key,results[key],flush=True)
    save('evidence/derivative_test.json',results)
    assert max(q['corrected'] for q in results.values())<1e-4 and max(q['energy_delta_eV'] for q in results.values())==0
def bench():
    out={}
    rng=np.random.default_rng(248514)
    for mode in SURFACES[:3]:
        src=mode+('_fixed' if mode==SURFACES[0] else '')
        fast=mode+'_fast'
        errors=[]
        for i in range(512):
            x=rng.normal(size=(3,3))
            x[:,0]+=np.array([-1.6,0.,1.6])
            if np.linalg.norm(x[0]-x[1])<.6 or np.linalg.norm(x[1]-x[2])<.6 or np.linalg.norm(x[0]-x[2])<.6:x+=np.eye(3)
            e,g=evaluate(src,x);v,d=evaluate(fast,x)
            errors.append([abs(e-v),np.max(abs(g-d))])
        times=[[],[]];delta=[]
        for i in [248,1074,1461,10,30,115,5,2,44,3,4,99]:
            meta,x,v=draw('shock_N_O2',i,dist('shock_N_O2'))
            runs={}
            for j in [len(delta)%2,1-len(delta)%2]:
                start=time.perf_counter()
                runs[j]=integrate([src,fast][j],x,v,.05,250.,False)
                times[j].append(time.perf_counter()-start)
            delta.append([float(np.max(abs(a-b))) for a,b in zip(runs[0],runs[1])])
        out[mode]=dict(speedup=np.median(times[0])/np.median(times[1]),max_abs_E_and_G_errors=np.max(errors,axis=0).tolist(),
           states=len(errors),trajectory_errors=delta,time_s=times)
        print(mode,out[mode]['speedup'],np.max(errors),np.max(delta),flush=True)
        assert np.max(errors)==0 and np.max(delta)==0
    save('evidence/fused.json',out)
if __name__=='__main__':audit();bench()
