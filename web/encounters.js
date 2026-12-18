'use strict';
const by=id=>document.getElementById(id);
let pair,key,step=0,playing=false,last=0,offset=0,az=0,tilt=0,drag;
const col=['#087663','#b56318','#697eac','#8b6e7e'];
const spins=['left','right'];
const fix=(n,d=2)=>n.toFixed(d);
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(v,hi));
const timeOf=i=>i*pair.left.dt;
const measure=()=>by('quantity').value;
const end=()=>pair.left.frames.length-1;

function surface(id){
 const c=by(id),w=c.clientWidth,h=c.clientHeight,scale=Math.min(devicePixelRatio||1,2);
 const dw=Math.round(w*scale),dh=Math.round(h*scale);
 if(c.width!==dw||c.height!==dh){c.width=dw;c.height=dh}
 const ctx=c.getContext('2d');ctx.setTransform(scale,0,0,scale,0,0);ctx.clearRect(0,0,w,h);
 ctx.lineCap='round';ctx.lineJoin='round';return {ctx,w,h}
}
function line(c,x,y,u,v,color,width=1){
 c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.lineWidth=width;c.strokeStyle=color;c.stroke()
}
function project(xyz){
 const c=Math.cos(az),s=Math.sin(az),u=Math.cos(tilt),v=Math.sin(tilt);
 return xyz.map(([x,y,z])=>{
  const depth=c*x-s*z;
  return [s*x+c*z,u*y-v*depth,v*y+u*depth];
 })
}
function extents(pts){
 const xx=pts.map(p=>p[0]),yy=pts.map(p=>p[1]),l=Math.min(...xx),r=Math.max(...xx),b=Math.min(...yy),t=Math.max(...yy);
 return {x:(l+r)/2,y:(t+b)/2,dx:r-l,dy:t-b}
}
function dot(c,x,y,r,carbon,marked,color){
 const shade=c.createRadialGradient(x-r*.33,y-r*.39,.05*r,x,y,1.03*r);
 const stops=carbon?['#d6effd','#73b6d7','#2d6890','#1e415d']:['#fff','#f6fcff','#b5ccda','#5a7781'];
 [0,.32,.8,1].forEach((at,j)=>shade.addColorStop(at,stops[j]));
 c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=shade;c.fill();
 if(marked){c.beginPath();c.arc(x,y,r+2.5,0,Math.PI*2);c.strokeStyle=color;c.lineWidth=1.7;c.stroke()}
}
function atoms(){
 const coords=spins.map(k=>project(pair[k].frames[step])),bounds=coords.map(extents);
 const w=by('left').clientWidth,h=by('left').clientHeight;
 const unit=Math.min(...bounds.map(b=>Math.min((w-24)/(b.dx+1.24),(h-38)/(b.dy+1.1))));
 spins.forEach((id,j)=>{
  const {ctx:c,w,h}=surface(id),o=bounds[j],color=j?'#ffbf75':'#83e4cb';
  const pts=coords[j].map(([x,y,z],i)=>({x:w/2+(x-o.x)*unit,y:h/2-6-(y-o.y)*unit,z,i,carbon:pair.elements[i]==='C'}));
  c.setLineDash([4,5]);line(c,pts[0].x,pts[0].y,pts[4].x,pts[4].y,color,1.6);c.setLineDash([]);
  // Only the original scaffold is drawn. The measuring line is never a bond assignment.
  for(const i of [0,...(key!=='h'?[4]:[])]){
   for(let b=i+1;b<i+4;b++){
    const raw=pair[id].frames[step];
    if(Math.hypot(...raw[i].map((v,k)=>v-raw[b][k]))<1.45)
     line(c,pts[i].x,pts[i].y,pts[b].x,pts[b].y,'#829ea6',clamp(unit*.072,1.4,6))
   }
  }
  pts.sort((a,b)=>a.z-b.z).forEach(p=>dot(c,p.x,p.y,clamp(unit*(p.carbon?.325:.20),3.1,p.carbon?30:19),p.carbon,p.i===0||p.i===4,color));
  const length=unit<25?2:1;
  if(unit*length+50<w){
   line(c,5,h-10,5+unit*length,h-10,'#8ba8ad');
   for(const x of [5,5+unit*length])line(c,x,h-13,x,h-7,'#8ba8ad');
   c.fillStyle='#a6c0c5';c.font='11px system-ui';c.fillText(length+' Å',12+unit*length,h-6)
  }
  const p=id[0];
  by(p+'-distance').textContent=fix(pair[id].distance[step],3)+' Å';
  by(p+'-index').textContent=fix(pair[id].index[step],3)
 })
}
function graph(){
 const {ctx:c,w,h}=surface('series'),field=measure(),dist=field==='distance';
 const list=[pair.left,pair.right,pair.half,dist?pair.learned:null];
 const drift=field==='drift';
 const ymax=Math.max(...list.filter(Boolean).map(s=>Math.max(...s[field],drift?-Math.min(...s[field]):0)));
 const stepY=dist?Math.max(1,Math.ceil(ymax/4)):Math.max(.05,Math.ceil(ymax*5)/(drift?10:20));
 const bottom=drift?-2*stepY:0,l=36,r=w-13,up=14,base=h-26;
 const X=t=>l+(r-l)*t/pair.result.fs,Y=value=>base-(base-up)*(value-bottom)/(4*stepY);
 c.font='11px ui-monospace,monospace';c.fillStyle='#526b6c';
 for(let i=0;i<=4;i++){
  const y=Y(i*stepY+bottom),x=X(pair.result.fs*i/4);
  line(c,l,y,r,y,drift&&i===2?'#94a8a4':'#d6e0de');
  c.textAlign='right';c.fillText(fix(i*stepY+bottom,dist?0:drift?1:2),l-7,y+4);
  c.textAlign='center';c.fillText(String(pair.result.fs*i/4),x,h-7)
 }
 list.forEach((s,j)=>{
  if(!s)return;
  c.beginPath();s[field].forEach((value,i)=>{const x=X(i*s.dt),y=Y(value);if(!i)c.moveTo(x,y);else c.lineTo(x,y)});
  c.lineWidth=j===2?1.5:2.1;c.strokeStyle=col[j];c.setLineDash(j===2?[5,5]:[]);c.stroke();c.setLineDash([])
 });
 const x=X(timeOf(step));line(c,x,up,x,base,'#344f59',1.2);
 list.slice(0,2).forEach((s,j)=>{c.beginPath();c.arc(x,Y(s[field][step]),4.5,0,Math.PI*2);c.fillStyle=col[j];c.fill();c.lineWidth=1.7;c.strokeStyle='white';c.stroke()});
 by('chartTitle').textContent=dist?'Separation of the measured atoms':drift?'Change in total energy':'Electronic bond index';
 by('range').textContent=drift?'Time in fs · drift from launch in meV · singlet '+fix(pair.left.drift[step],3)+' · triplet '+fix(pair.right.drift[step],3):'Time in femtoseconds'+(dist?' · distance in Å':' · Wiberg index')+' · Select a point to inspect';
 by('fit').hidden=!(dist&&pair.learned);
 by('refine').hidden=!pair.half;
 if(pair.half) by('refine').textContent='Singlet at half step'+(pair.half.index.length*pair.half.dt<pair.result.fs?' (first '+fix((pair.half.index.length-1)*pair.half.dt,0)+' fs)':'')
}
function show(i){
 step=clamp(Math.round(i),0,end());by('frame').value=String(step);
 by('clock').textContent=fix(timeOf(step),1)+' fs';
 by('frame').setAttribute('aria-valuetext',by('clock').textContent);
 atoms();graph()
}
function stop(){
 playing=false;by('toggle').textContent=step===end()?'Replay':'Play'
}
function jump(i){show(i);stop()}
function tick(t){
 if(!playing)return;
 if(!last)last=t;
 const at=offset+(t-last)*end()/10500;
 show(at);if(step===end())stop();else requestAnimationFrame(tick)
}
function choose(k){
 key=k;pair=STUDY.pairs[k];const a=pair.result,b=pair.control,cc=k!=='h';
 by('extended').hidden=cc||!STUDY.timeline;
 if(!cc)drawLong();
 const names=cc?'C–C':'C–H';
 document.querySelectorAll('[data-pair]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.pair===key)));
 by('frame').max=String(end());by('tracked').textContent=names+' pair';
 by('source').textContent='Trial '+a.trial+'  /  '+a.fs+' fs  /  '+fix(pair.left.dt,1)+' fs step';
 by('observation').textContent=cc?'Carbon meets carbon':'A hydrogen encounter';
 const contacts=a.entries?'The singlet made '+a.entries+' close '+names+' contact'+(a.entries===1?'':'s')+'. The longest lasted '+fix(a.longest_fs,1)+' fs.':'The singlet never crossed the '+names+' contact threshold.';
 by('result').textContent=contacts+' The triplet came within '+fix(b.minimum_A,2)+' Å and reached a peak index of '+fix(b.peak_W,3)+'.';
 const fromStart='Both calculations start on the 8 Å sphere. The gas model supplied reactant counts at '+fix(pair.gas_time_s,1)+' s. The molecular trajectories have their own clock. ';
 const description={
  cc:'This comparison starts '+pair.entry+' fs into the learned trajectory, just before the carbons pass 3 Å. The quantum energy here is 0.53 eV higher than at the original launch. Select “Methyl + methyl” to remove this switch.',
  direct:fromStart+'Here quantum forces govern the entire approach, including the part covered by the learned model in the 3 Å comparison.',
  h:fromStart+'A wider singlet pass stayed at least '+fix(STUDY.wide.minimum_A,2)+' Å from carbon.'+(STUDY.long?' A 1 ps singlet replay ended at '+fix(STUDY.long.final_A,2)+' Å with an index of '+fix(STUDY.long.final_W,3)+'. Its longest contact lasted '+fix(STUDY.long.longest_fs,1)+' fs.':'')
 };
 by('control').textContent=description[k];
 const p=pair.single;
 by('correlated').textContent=p?'At '+fix(p.time_fs,1)+' fs, a separate coupled-cluster calculation gave a bond index of '+fix(p.ccsd_W)+'. The trajectory gave '+fix(p.trajectory_W)+' at the same geometry.':'';
 [az,tilt]=pair.camera;
 jump(pair.start)
}
document.querySelectorAll('[data-pair]').forEach(b=>{
 b.hidden=!STUDY.pairs[b.dataset.pair];b.addEventListener('click',()=>choose(b.dataset.pair))
});
by('toggle').onclick=()=>{if(playing){stop();return}if(step===end())show(0);last=0;offset=step;playing=true;by('toggle').textContent='Pause';requestAnimationFrame(tick)};
by('frame').oninput=e=>jump(+e.target.value);
by('peak').onclick=()=>jump(pair.result.time_of_peak_fs/pair.left.dt);
function csvData(){
 const rows=[['trial','elapsed_fs','time_from_8A_fs','singlet_A','triplet_A','singlet_W','triplet_W','singlet_drift_meV','triplet_drift_meV','ANI_A','half_singlet_A','half_singlet_W']];
 const {left:a,right:b,learned,half}=pair;
 for(let i=0;i<=end();i++){
  const t=timeOf(i),j=learned?Math.round(t/learned.dt):0,k=half?Math.round(t/half.dt):0;
  rows.push([pair.result.trial,fix(t,1),fix(t+pair.entry,1),a.distance[i],b.distance[i],a.index[i],b.index[i],a.drift[i],b.drift[i],
   learned&&Math.abs(t-j*learned.dt)<1e-7?learned.distance[j]:'',half?.distance[k],half?.index[k]])
 }
 return rows.map(r=>r.join(',')).join('\r\n')+'\r\n'
}
function downloadCsv(name,content){
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([content],{type:'text/csv;charset=utf-8'}));
 a.download=name;
 document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
by('csv').onclick=()=>downloadCsv('origins-'+key+'-'+pair.result.trial+'.csv',csvData());
function drawLong(){
 if(!by('extended').open||by('extended').hidden)return;
 const {ctx:c,w,h}=surface('history'),field=by('longMetric').value,data=STUDY.timeline[field];
 const lo=field==='drift'?-1:0,hi=Math.max(...data,-Math.min(...data)),top=Math.ceil(hi*10)/10;
 const bottom=top*lo,left=36,right=w-13,range=data.length-1;
 const X=i=>left+(right-left)*i/range,Y=y=>h-23-(h-36)*(y-bottom)/(top-bottom);
 c.font='11px ui-monospace,monospace';c.fillStyle='#526b6c';
 for(let i=0;i<=4;i++){
  const y=bottom+(top-bottom)*i/4;
  line(c,left,Y(y),right,Y(y),'#d6e0de');
  c.textAlign='right';c.fillText(fix(y,2),left-6,Y(y)+4);
  c.textAlign='center';c.fillText(fix(STUDY.long.fs*i/4,0),X(range*i/4),h-5)
 }
 c.beginPath();data.forEach((y,i)=>i?c.lineTo(X(i),Y(y)):c.moveTo(X(0),Y(y)));
 c.lineWidth=1.45;c.strokeStyle=col[0];c.stroke();
 const k=+by('longStep').value;
 line(c,X(k),13,X(k),h-23,'#344f59');
 c.beginPath();c.arc(X(k),Y(data[k]),4,0,2*Math.PI);c.fillStyle=col[0];c.fill();
 const unit={index:' W',distance:' Å',drift:' meV'}[field];
 by('longValue').textContent=fix(k*STUDY.timeline.dt,1)+' fs  ·  '+fix(data[k],3)+unit;
 by('longStep').setAttribute('aria-valuetext',by('longValue').textContent)
}
if(STUDY.timeline){
 const t=STUDY.timeline;
 by('longStep').max=t.distance.length-1;
 by('extended').ontoggle=drawLong;
 by('longStep').oninput=by('longMetric').onchange=drawLong;
 by('history').onpointerdown=e=>{
  const rect=by('history').getBoundingClientRect();
  by('longStep').value=Math.round((e.clientX-rect.left-36)/(rect.width-49)*(t.distance.length-1));
  drawLong()
 };
 by('longCsv').onclick=()=>downloadCsv('origins-h-singlet-1ps.csv',
  'time_fs,singlet_A,singlet_W,singlet_drift_meV\r\n'+t.index.map((v,i)=>[fix(i*t.dt,1),t.distance[i],v,t.drift[i]].join(',')).join('\r\n')+'\r\n');
 window.addEventListener('resize',drawLong)
}
by('quantity').onchange=graph;
by('reset').onclick=()=>{[az,tilt]=pair.camera;atoms()};
function pick(e){
 const box=by('series').getBoundingClientRect();
 jump((e.clientX-box.left-36)/(box.width-49)*end())
}
by('series').onpointerdown=e=>{e.target.setPointerCapture(e.pointerId);pick(e)};
by('series').onpointermove=e=>{if(e.target.hasPointerCapture(e.pointerId))pick(e)};
spins.forEach(id=>{
 const c=by(id);
 c.onpointerdown=e=>{drag=[e.clientX,e.clientY,az,tilt];c.setPointerCapture(e.pointerId)};
 c.onpointermove=e=>{if(drag&&c.hasPointerCapture(e.pointerId)){az=drag[2]+(e.clientX-drag[0])*.013;tilt=drag[3]-(e.clientY-drag[1])*.013;atoms()}};
 c.onlostpointercapture=()=>{drag=null}
});
for(const data of STUDY.table){
 const tr=by('screen').insertRow();for(const val of data)tr.insertCell().textContent=val
}
if(STUDY.fine){
 const s=STUDY.fine;
 by('sensitivity').textContent='With half the timestep, '+s.changed+' of the '+s.compared.toLocaleString('en-US')+' trials completed at both resolutions changed their contact classification. '+s.retained+' passed at both resolutions.'
}
if(STUDY.gas){
 by('parcel').hidden=false;
 for(const [name,t,r,hf,cc] of STUDY.gas){
  const tr=by('actual').insertRow();
  for(const v of [name,fix(t,1),fix(r,3),fix(hf,5),fix(cc,5)])tr.insertCell().textContent=v
 }
}
if(STUDY.bath){
 by('bath').hidden=false;
 const label=(pair,gas)=>(pair==='hydrogen'?'C–H':'C–C')+' · '+({N2:'N₂',H2O:'H₂O',CO2:'CO₂',CH4:'CH₄'}[gas]||gas);
 const insert=(body,values)=>{
  const row=by(body).insertRow();
  for(const v of values)row.insertCell().textContent=v
 };
 function showBath(){
  const r=STUDY.bath[by('bathRun').value];
  by('frozen').replaceChildren();
  by('bathCheck').textContent='';
  for(const [id,name,gas,gap,ani,mp2,cc] of r.energies){
   insert('frozen',[label(name,gas),id,fix(gap,2),fix(ani,3),fix(mp2,3),fix(cc,3)])
  }
  const worst=r.energies.slice().sort((a,b)=>Math.abs(b[4]-b[6])-Math.abs(a[4]-a[6]))[0];
  if(worst){
   const [id,name,gas,,ani,,cc,learnedForce,mp2Force]=worst;
   const force=value=>fix(Math.abs(value),3)+' eV/Å '+(value>=0?'outward':'inward');
   by('bathCheck').textContent='The largest difference from CCSD(T) was '+fix(Math.abs(cc-ani),3)+' eV in sample '+id+' ('+label(name,gas)+'). The learned model gave a radial force of '+force(learnedForce)+' on the gas molecule. MP2 gave '+force(mp2Force)+'.'
  }
  const excess=r.smallest===null?'':' Among the '+r.free+' samples outside that range at the end, the lowest energy relative to separated fragments was '+fix(r.smallest,3)+' eV.';
  const result=r.flags>0?' Further checks needed for '+r.flags+' samples.':' No complete sample met the energy and contact tests for stabilization.';
  by('bathTotals').textContent=r.exposed+' of '+r.total+' samples reached the 5.2 Å interaction range. '+r.completed+' of those started and finished outside it.'+excess+result;
  by('losses').replaceChildren();
  for(const [id,name,gas,loss,left,drift] of r.loss){
   insert('losses',[label(name,gas),id,fix(loss,4),fix(drift,4),fix(left,4)])
  }
 }
 by('bathRun').onchange=showBath;
 showBath();
}
choose(STUDY.pairs.direct?'direct':'h');
window.addEventListener('resize',()=>show(step));
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()})
