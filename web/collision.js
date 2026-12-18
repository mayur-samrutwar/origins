'use strict';
// N + O2. JS adaptation of ChemPotPy NO2_{2,4,6}Ap_ZV.f90 (Apache-2.0,
// inputs/pes/LICENSE), Varga et al., doi:10.1063/5.0039771. Changed gradient
// evaluation to reverse accumulation and corrected the doublet angular term.
// Same ordering, units and stopping rules as origins/verlet.f90 and scatter.py.
function collisionEngine(model,polynomial=null) {
  const conv=0.009648533202185009, mass=[15.999,15.999,14.007];
  const pairs=[[0,1],[0,2],[1,2]], mu=mass[2]*2*mass[0]/(2*mass[0]+mass[2]);
  const vec=n=>new Float64Array(n);
  const R=vec(3), radial=vec(3), t=vec(3), dt=vec(3), p=vec(252), g=vec(252);
  const terms=model.terms, index=model.indices;
  const alpha=model.oo.map((_,k)=>0.9439784362354936*1.26224299850681**k);
  const bohr=0.52917726, kcal=Math.fround(23.0609); // source uses a default-real literal
  const dispersion=[12.8,16.7,16.7].map((c6,i)=>{
    const c8=3*c6*2.59361680*(i?2.71175247:2.59361680);
    const a=.5299*Math.sqrt(c8/c6)+2.20;
    return [c6,c8,a**6,a**8];
  });
  // Kept as an independent, readable reference for bitwise parity tests.
  if(!polynomial)polynomial=function reference(t,weights,g){
    p[0]=1; p[1]=t[2]+t[1]; p[2]=t[0]; p[3]=t[2]*t[1];
    for(let i=4;i<p.length;i++){
      const q=terms[i-4];
      let v=p[q[0]]*p[q[1]];
      for(let j=2;j<q.length;j++)v-=p[q[j]];
      p[i]=v;
    }
    g.fill(0);
    let many=0;
    for(let i=0;i<index.length;i++){
      many+=p[index[i]]*weights[i];
      g[index[i]]=weights[i];
    }
    for(let i=p.length-1;i>=4;i--){
      const q=terms[i-4],a=q[0],b=q[1],v=g[i];
      g[a]+=v*p[b]; g[b]+=v*p[a];
      for(let j=2;j<q.length;j++)g[q[j]]-=v;
    }
    return many;
  };
  function evaluate(spin,x,grad) {
    const S=model[spin];
    let energy=348.643;
    for(let i=0;i<3;i++){
      const j=3*pairs[i][0],k=3*pairs[i][1];
      const r=R[i]=Math.sqrt((x[j]-x[k])**2+(x[j+1]-x[k+1])**2+(x[j+2]-x[k+2])**2);
      const d=r-S.re[i];
      let e=0,der=0;
      if(i===0){
        for(let n=0;n<8;n++){
          const term=model.oo[n]*Math.exp(-alpha[n]*(r*r));
          e+=term; der-=2*alpha[n]*r*term;
        }
        e*=.627509523475149; der*=.627509523475149;
      }else{
        const c=S.no,u=Math.exp(-d/c[10]-d*d/c[11]);
        let power=u;
        for(let n=0;n<10;n++){
          const term=c[n]*power;
          e+=term; der+=(n+1)*term; power*=u;
        }
        e*=-S.de; der*=-S.de*(-2*d/c[11]-1/c[10]);
      }
      const D=dispersion[i],c6=D[0],c8=D[1],a6=D[2],a8=D[3];
      const z=r/bohr,z2=z*z,z6=z2*z2*z2,z8=z6*z2;
      const D6=z6+a6,D8=z8+a8;
      energy+=e-627.509541*(c6/D6+2*c8/D8);
      radial[i]=der+627.509541*(6*c6*z6/(D6*D6)+16*c8*z8/(D8*D8))/r;
      t[i]=Math.exp(-d/S.a[i]-d*d/S.ab[i]);
      dt[i]=t[i]*(-1/S.a[i]-2*d/S.ab[i]);
    }
    // Permutation-invariant three-body expansion. Both oxygens are equivalent.
    energy+=polynomial(t,S.weights,g);
    radial[0]+=g[2]*dt[0];
    radial[1]+=(g[1]+g[3]*t[2])*dt[1];
    radial[2]+=(g[1]+g[3]*t[1])*dt[2];
    if(spin===2){
      const a=R[0],b=R[1],c=R[2],cos=(b*b+c*c-a*a)/(2*b*c);
      const d=cos-Math.cos(1.8675023);
      const patch=5*Math.exp(-((b-1.25)**2+(c-1.25)**2)/.01-d*d/.002);
      energy+=patch;
      radial[0]+=2*patch*a*d/(.002*b*c);
      radial[1]+=patch*(-2*(b-1.25)/.01-2*(1/c-cos/b)*d/.002);
      radial[2]+=patch*(-2*(c-1.25)/.01-2*(1/b-cos/c)*d/.002);
    }
    const f0=radial[0]/(kcal*R[0]),f1=radial[1]/(kcal*R[1]),f2=radial[2]/(kcal*R[2]);
    for(let i=0;i<3;i++){
      const u=f0*(x[i]-x[i+3]),v=f1*(x[i]-x[i+6]),w=f2*(x[i+3]-x[i+6]);
      grad[i]=u+v; grad[i+3]=-u+w; grad[i+6]=-v-w;
    }
    return energy/kcal;
  }

  // Preserve molecular vibration, rotation, approach azimuth and center of mass.
  function adjust(state,energy,b,spin){
    const v=state.v.slice();
    if(!(energy>0 && energy<=10 && b>=0 && b<6 && [2,4,6].includes(spin)))throw Error('Invalid collision parameters.');
    if(energy!==state.energy || b!==state.b){
      const dv=[0,1,2].map(i=>v[i+6]-(v[i]+v[i+3])/2);
      const speed=Math.sqrt(2*energy*conv/mu),phi=Math.atan2(dv[2],dv[1]),s=b/6;
      const u=[-Math.sqrt(1-s*s),s*Math.cos(phi),s*Math.sin(phi)];
      for(let k=0;k<3;k++){
        const change=speed*u[k]-dv[k];
        v[k]-=change*mu/(2*mass[0]); v[3+k]-=change*mu/(2*mass[1]);
        v[6+k]+=change*mu/mass[2];
      }
    }
    return {...state,v,spin,energy,b};
  }
  function outgoing(x,v,j){
    const a=(j+1)%3,b=(j+2)%3,tot=mass[a]+mass[b];
    let dot=0,r2=0;
    for(let k=0;k<3;k++){
      const dr=x[3*j+k]-(mass[a]*x[3*a+k]+mass[b]*x[3*b+k])/tot;
      const dv=v[3*j+k]-(mass[a]*v[3*a+k]+mass[b]*v[3*b+k])/tot;
      r2+=dr*dr; dot+=dr*dv;
    }
    return r2>=36 && dot>0;
  }
  function integrate(state,h,trace=true,horizon=1200){
    const x=Float64Array.from(state.x),v=Float64Array.from(state.v),grad=vec(9);
    const coeff=mass.map(m=>.5*h*conv/m),spin=state.spin;
    const time=[],frames=[],distances=[],stride=Math.round(.5/h),limit=Math.round(horizon/h);
    const contacts=[0,1].map(partner=>({partner,min:Infinity,start:null,longest:-1,first:null}));
    const p0=vec(3);
    let initial=0,drift=0,dp=0,step=0;
    for(;step<=limit;step++){
      const pe=evaluate(spin,x,grad);
      let ke=0;
      for(let i=0;i<9;i++){
        if(step)v[i]-=coeff[(i/3)|0]*grad[i];
        ke+=.5*mass[(i/3)|0]*v[i]*v[i]/conv;
      }
      if(!(Math.abs(pe)<=100 && ke<=100))throw Error('Integration left the supported energy range.');
      if(!step)initial=pe+ke;
      drift=Math.max(drift,Math.abs(pe+ke-initial));
      for(let i=0;i<3;i++){
        const momentum=(v[i]+v[i+3])*mass[0]+v[i+6]*mass[2];
        if(!step)p0[i]=momentum;
        dp=Math.max(dp,Math.abs(momentum-p0[i]));
      }
      for(let i=0;i<2;i++){
        const q=contacts[i],r=R[i+1];
        q.min=Math.min(q.min,r);
        if(r>1.55)q.start=null;
        else{
          if(q.start===null)q.start=step;
          if(step-q.start>q.longest){q.longest=step-q.start;q.first=q.start*h}
        }
      }
      const exit=step===limit || (step>0 && ((R[0]<=2.5 && outgoing(x,v,2)) ||
                   (R[1]<=2.5 && outgoing(x,v,1)) || (R[2]<=2.5 && outgoing(x,v,0))));
      if(trace && (step%stride===0 || exit || contacts[0].start===step || contacts[1].start===step)){
        time.push(step*h); distances.push(Array.from(R));
        frames.push([[x[0],x[1],x[2]],[x[3],x[4],x[5]],[x[6],x[7],x[8]]]);
      }
      if(exit)break;
      for(let i=0;i<9;i++){
        v[i]-=coeff[(i/3)|0]*grad[i]; x[i]+=h*v[i];
      }
    }
    // Apply the binding test only after completing the trajectory.
    const final=R.slice(),departed=final[0]<=2.5 && outgoing(x,v,2);
    for(const c of contacts){
      const i=c.partner,j=1-i;
      c.duration_fs=Math.max(0,c.longest)*h;
      c.internal_eV=null;
      if(final[i+1]<2.5 && final[0]>2.5 && outgoing(x,v,j)){
        const q=x.slice();q.set([100,100,0],3*j);
        const free=evaluate(spin,[-100,0,0,0,0,0,100,0,0],grad);
        const rel2=(v[6]-v[3*i])**2+(v[7]-v[3*i+1])**2+(v[8]-v[3*i+2])**2;
        c.internal_eV=evaluate(spin,q,grad)-free+.5*mass[i]*mass[2]/(mass[i]+mass[2])*rel2/conv;
      }
      c.bound=c.internal_eV!==null && c.internal_eV<0;
      c.exchange=c.bound && c.duration_fs>=20-1e-9;
    }
    contacts.sort((a,b)=>b.exchange-a.exchange || b.bound-a.bound || b.duration_fs-a.duration_fs || a.min-b.min);
    const c=contacts[0];
    const m={...c,dt_fs:h,elapsed_fs:step*h,contact_start_fs:c.first,drift_eV:drift,momentum_error:dp,
      quality:drift<=.003 && dp<1e-8,departed,old_final_A:final[0],final_NO_A:final[c.partner+1]};
    return {m,x:frames,time,r:distances.map(row=>[row[1+c.partner],row[0]])};
  }
  function run(state,trace=true,horizon=1200){
    if(horizon!==1200 && horizon!==5000)throw Error('Unsupported time horizon.');
    const coarse=integrate(state,.05,false,horizon).m,fine=integrate(state,.025,trace,horizon);
    const m=fine.m;
    let result='unresolved';
    if(!m.quality || !coarse.quality)result='drift';
    else if(m.exchange && coarse.exchange && m.partner===coarse.partner)result='exchange';
    else if(m.departed && coarse.departed)result='departed';
    else if(m.exchange!==coarse.exchange || m.departed!==coarse.departed || m.exchange)result='conflict';
    return {...fine,coarse,result};
  }
  return {evaluate,adjust,integrate,run};
}
if(typeof module!=='undefined')module.exports=collisionEngine;
