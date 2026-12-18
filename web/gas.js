'use strict';
const el=id=>document.getElementById(id);
const bytes=b64=>Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
function words(b64){
  const data=bytes(b64), view=new DataView(data.buffer);
  return Uint16Array.from({length:data.length/2},(_,i)=>view.getUint16(i*2,true));
}
const xyz=words(DATA.xyz), group=words(DATA.group), gas=bytes(DATA.gas), element=bytes(DATA.element);
const N=DATA.atoms,L=DATA.length_A,colors=['#f7fafb','#64daaa','#71b5fb','#ff9563'];
const first=new Int32Array(DATA.molecules).fill(-1), tags=DATA.species, ids=tags.map(()=>[]);
for(let i=0;i<N;i++){
  const j=group[i];
  if(first[j]<0||element[first[j]]<element[i])first[j]=i;
}
for(let j=0;j<gas.length;j++)ids[gas[j]].push(j);
const fmt=n=>n.toLocaleString('en-US');
const chem=s=>s.replace(/[0-9]/g,k=>'₀₁₂₃₄₅₆₇₈₉'[Number(k)]);
for(const s of tags.slice().sort((a,b)=>DATA.counts[b]-DATA.counts[a])){
  el('species').add(new Option(chem(s)+' · '+fmt(DATA.counts[s]),tags.indexOf(s)));
}
const initialTag=tags.includes('CH4')?'CH4':tags.includes('H2O')?'H2O':tags[0];
let frame=0,center=first[ids[tags.indexOf(initialTag)][0]],visible=[];
const coord=(i,k)=>(xyz[3*(frame*N+i)+k]+.5)/65536;
const wrap=x=>x-Math.round(x);
function surface(id){
  const c=el(id),r=c.getBoundingClientRect(),dpr=Math.min(3,window.devicePixelRatio||1);
  c.width=Math.round(r.width*dpr);c.height=Math.round(r.height*dpr);
  const ctx=c.getContext('2d');ctx.scale(dpr,dpr);
  return [ctx,r.width,r.height];
}
function paint(){
  const [ctx,w,h]=surface('map'),[zoom,zw,zh]=surface('detail');
  const a=coord(center,0),b=coord(center,1),c=coord(center,2);
  const depth=Number(el('depth').value)/100;
  const width=32/L, height=width*zh/zw;
  const near=[];
  visible=[];
  const point=Math.max(.95,Math.min(2.7,w/310*Math.sqrt(.16/depth)));
  for(let i=0;i<N;i++){
    const dz=wrap(coord(i,2)-c);
    if(Math.abs(dz)>depth/2)continue;
    const x=coord(i,0),y=coord(i,1);
    visible.push(i);
    ctx.fillStyle=colors[element[i]];
    ctx.globalAlpha=.9-.8*Math.abs(dz)/depth;
    ctx.fillRect(x*w-point/2,y*h-point/2,point,point);
    const dx=wrap(x-a),dy=wrap(y-b);
    if(Math.abs(dx)<=width/2&&Math.abs(dy)<=height/2)near.push([i,dx,dy,dz]);
  }
  ctx.globalAlpha=1;
  ctx.strokeStyle='#b9d2d6';ctx.lineWidth=1;
  for(let u=-1;u<=1;u++)for(let v=-1;v<=1;v++){
    ctx.strokeRect((a+u-width/2)*w,(b+v-height/2)*h,width*w,height*h);
  }
  ctx.strokeStyle='#f7fafb';ctx.beginPath();ctx.arc(a*w,b*h,4,0,Math.PI*2);ctx.stroke();
  near.sort((u,v)=>v[3]-u[3]);
  for(const [i,dx,dy,dz] of near){
    const x=(.5+dx/width)*zw,y=(.5+dy/height)*zh;
    const selected=group[i]===group[center];
    const radius=(element[i]===0?.33:.5)*zw/32;
    zoom.globalAlpha=selected?1:.75-.85*Math.abs(dz)/depth;
    zoom.beginPath();zoom.arc(x,y,radius,0,2*Math.PI);
    zoom.fillStyle=colors[element[i]];zoom.fill();
  }
  zoom.globalAlpha=1;
  zoom.strokeStyle='#b9d2d6';zoom.lineWidth=1;
  zoom.beginPath();zoom.arc(zw/2,zh/2,2.4*zw/32,0,2*Math.PI);zoom.stroke();
  zoom.fillStyle='#d1e7e8';zoom.font='11px ui-monospace, monospace';
  zoom.fillRect(14,zh-15,zw/6.4,1.5);zoom.fillText('0.5 nm',14,zh-23);
  el('particle').textContent=chem(tags[gas[group[center]]])+' · #'+fmt(group[center]+1);
  el('species').value=gas[group[center]];
  el('nm').textContent=(L*depth/10).toFixed(2)+' nm';
  el('shown').textContent=fmt(visible.length)+' atoms shown';
  el('start').setAttribute('aria-pressed',String(!frame));
  el('end').setAttribute('aria-pressed',String(!!frame));
}
el('start').onclick=()=>{frame=0;paint()};
el('end').onclick=()=>{frame=1;paint()};
el('species').onchange=()=>{center=first[ids[+el('species').value][0]];paint()};
el('next').onclick=()=>{
  const list=ids[gas[group[center]]];
  center=first[list[(list.indexOf(group[center])+1)%list.length]];paint();
};
el('depth').oninput=paint;
el('map').onclick=e=>{
  const r=el('map').getBoundingClientRect(),x=(e.clientX-r.left)/r.width,y=(e.clientY-r.top)/r.height;
  let closest=Infinity;
  for(const i of visible){
    const distance=(coord(i,0)-x)**2+(coord(i,1)-y)**2;
    if(distance<closest){closest=distance;center=i}
  }
  paint();
};
window.addEventListener('resize',paint);
paint();
