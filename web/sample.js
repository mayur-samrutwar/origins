'use strict';
// Same flux distribution as origins.scatter.draw, independent random stream.
// Mulberry32 with a 32-bit seed. Keep uniform deviates strictly inside (0,1).
function sample(inputs,seed,pulse=0,levels=false){
  function uniform(){
    seed=(seed+0x6D2B79F5)>>>0;
    let t=Math.imul(seed^(seed>>>15),1|seed);
    t^=t+Math.imul(t^(t>>>7),61|t);
    return (((t^(t>>>14))>>>0)+.5)/4294967296;
  }
  const rayleigh=()=>Math.sqrt(-2*Math.log(uniform()));
  const gaussian=()=>rayleigh()*Math.cos(2*Math.PI*uniform());
  if(pulse!==0 && pulse!==2)throw Error('Unknown heating history.');
  const gas=pulse===2?inputs.pulse2:inputs;
  const u=uniform(),j=gas.cdf.findIndex(x=>x>=u),T=gas.T[j];
  const surf=uniform(),spin=surf<1/6?2:(surf<.5?4:6);
  const conv=.009648533202185009,kT=8.617333262145179e-5*T;
  const O=15.999,N=14.007,mu=2*O*N/(2*O+N);
  const dv=[-rayleigh(),gaussian(),gaussian()].map(a=>a*Math.sqrt(kT*conv/mu));
  const axis=[gaussian(),gaussian(),gaussian()];
  // Equilibrium length (Å) and stiffness (eV/Å²) from origins.pes.minimum.
  const r0=1.2076080353912113,stiffness=74.4582930423121;
  const r=r0+gaussian()*Math.sqrt(kT/stiffness);
  const q=axis.map(a=>.5*r*a/Math.hypot(...axis));
  const w=axis.map(()=>.5*gaussian()*Math.sqrt(kT*conv/(O/2)));
  let level=null;
  if(levels){
    // replicate.py: thermal harmonic level plus uniform phase. Keep the same
    // incoming flux, spin, orientation and transverse velocities for paired runs.
    const spacing=.19725205284213781; // hbar * sqrt(stiffness / reduced mass), eV
    level=Math.floor(-Math.log(uniform())*kT/spacing);
    const E=spacing*(level+.5),phase=2*Math.PI*uniform();
    const axisUnit=axis.map(a=>a/Math.hypot(...axis));
    const dr=r0+Math.sqrt(2*E/stiffness)*Math.cos(phase)-r;
    const radial=Math.sqrt(2*E*conv/(O/2))*Math.sin(phase);
    const delta=radial-2*w.reduce((acc,val,i)=>acc+val*axisUnit[i],0);
    for(let i=0;i<3;i++){q[i]+=.5*dr*axisUnit[i];w[i]+=.5*delta*axisUnit[i]}
  }
  const x=[...q,...q.map(a=>-a),6,0,0],v=[...w,...w.map(a=>-a),...dv];
  for(let i=0;i<9;i++){
    if(i%3===0)x[i]-=6*N/(2*O+N);
    v[i]-=dv[i%3]*N/(2*O+N);
  }
  return {x,v,T,spin,b:6*Math.hypot(dv[1],dv[2])/Math.hypot(...dv),energy:.5*mu*Math.hypot(...dv)**2/conv,
          pulse,level,bar:gas.bar[j],time_s:gas.time[j]};
}
if(typeof module!=='undefined')module.exports=sample;
