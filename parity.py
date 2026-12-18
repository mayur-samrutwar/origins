from batch import *
from origins.pes import check
from origins.solar import spectral,transport
def speed():
    out={}
    for key in SURFACES[3:]:
        test=check(key+'_sparse')
        if test['fd_error']>1e-5:raise ValueError(test)
        rng=np.random.default_rng(971)
        errors=[]
        for i in range(512):
            x=np.array([[rng.uniform(.1,6),rng.uniform(1,4),.1],[-.55,0.,0.],[rng.uniform(.38,3),0.,0.]])
            a,b=evaluate(key,x);u,v=evaluate(key+'_sparse',x)
            errors.append([abs(a-u),np.max(abs(b-v))])
        assert np.max(errors)<1e-12
        times=[[],[]];error=[]
        for i in range(6):
            m,x,v=draw('shock_O_N2',i,dist('shock_O_N2'))
            vals={}
            for mode in [i%2,1-i%2]:
                t=time.perf_counter()
                vals[mode]=integrate(key+('_sparse' if mode else ''),x,v,.1,100.,False)
                times[mode].append(time.perf_counter()-t)
            error.append([float(np.max(abs(r-s))) for r,s in zip(*vals.values())])
        assert max(map(max,error))<1e-12
        out[key]=dict(test=test,states=len(errors),max_abs_E_and_G_errors=np.max(errors,axis=0).tolist(),time_s=times,
                     speedup=np.median(times[0])/np.median(times[1]),trajectory_errors=error)
        print(key,out[key]['speedup'],out[key]['max_abs_E_and_G_errors'],flush=True)
    save('evidence/sparse.json',out)
def albedo_sweep():
    air,wave,absorb,ray,photons,col,branches,err=spectral()
    # Unit albedo feedback is linear in the flux leaving the ground. Evaluate
    # the perfectly absorbing and reflecting boundaries, then solve a scalar
    # geometric series per wavelength for intermediate albedos.
    mu=.5;albedos=np.linspace(.02,.90,13)
    sigma=np.stack([sigma for _,sigma in branches.values()]).T
    def one(albedo):
        r=transport(absorb,ray,mu,albedo)
        A=np.divide(r['lost']*photons*mu,absorb,out=np.zeros_like(absorb),where=absorb>0)
        direct=r['direct'][0]+r['down'][0]
        response=np.stack([A.T@col[:,index]*sigma[:,j] for j,(index,_) in enumerate(branches.values())])
        return direct,response
    def loops():return np.array([np.r_[a,b.sum(1)] for a,b in map(one,albedos)])
    def optimized():
        b,rb=one(0.)
        w,rw=one(1.)
        ratio=np.divide(b,w,out=np.zeros_like(w),where=w>0)
        f=albedos[:,None]*ratio/(1.-albedos[:,None]*(1.-ratio))
        return np.column_stack([b+f*(w-b),rb.sum(1)+f@(rw-rb).T])
    times=[[],[]]
    check={}
    for i in range(3):
        for j in [i%2,1-i%2]:
            t=time.perf_counter();check[j]=[loops,optimized][j]()
            times[j].append(time.perf_counter()-t)
    a,b=check[0],check[1]
    ground=float(np.max(abs(a[:,:len(wave)]-b[:,:len(wave)])))
    rate=float(np.max(abs(a[:,len(wave):]-b[:,len(wave):])/np.maximum(abs(a[:,len(wave):]),1)))
    report=dict(elapsed_s=times,speedup=float(np.median(times[0])/np.median(times[1])),cases=len(a),
              max_transmission_delta=ground,max_relative_photolysis_error=rate)
    save('evidence/albedo.json',report);print(report)
    assert ground<1e-12 and rate<1.e-9
if __name__=='__main__':speed();albedo_sweep()
