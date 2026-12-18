'use strict';
const el=id=>document.getElementById(id);
const numeric=n=>Number(n).toLocaleString('en-US',{maximumFractionDigits:4});
function sci(n, digits=3){
  const x=Number(n);
  if(x===0)return '0';
  if(x>=.01&&x<10000)return numeric(Number(x.toPrecision(digits)));
  const [a,b]=x.toExponential(digits-1).split('e');
  const power=String(Number(b)).replace(/[-0-9]/g,c=>c==='-'?'⁻':'⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]);
  return a+' × 10'+power;
}
const descriptions={
  target:'The target is a chosen inventory for an Earth-sized planet. Keeping the published vertical profile and matching this atom count gives 1.0094 bar at the surface.',
  bar:'Holding pressure at 1 bar instead gives a slightly smaller inventory. Water vapor is less abundant high in this profile than in a uniform mixture with surface composition.',
  no_ozone:'We replaced the initial ozone with nitrogen and kept the same atom budget. Removing ozone eliminates a major source of UV breakups in this prescribed atmosphere.',
  dark:'Switching the Sun off gives zero events in this limited photochemistry model. Thermal chemistry, lightning and atmospheric mixing are outside this calculation.'
};
const elementName={C:'Carbon',H:'Hydrogen',N:'Nitrogen',O:'Oxygen',S:'Sulfur'};
let key='target',ring=8,layer=17,filter=0,values,peak,low,high,layout;
const canvas=el('grid'),ctx=canvas.getContext('2d');
const colors=[[37,55,101],[35,102,154],[22,153,150],[109,193,138],[237,200,91],[255,232,180]];
function color(v){
  if(v===0)return '#041114';
  const x=(Math.log10(v)-low)/(high-low)*(colors.length-1);
  const i=Math.min(colors.length-2,Math.max(0,Math.floor(x))),t=Math.min(1,Math.max(0,x-i));
  return 'rgb('+colors[i].map((z,k)=>Math.round(z*(1-t)+colors[i+1][k]*t)).join(',')+')';
}
function paint(){
  const d=RUNS[key],box=canvas.getBoundingClientRect(),w=box.width,h=box.height,ratio=Math.min(3,devicePixelRatio||1);
  if(!w||!h)return;
  canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);ctx.scale(ratio,ratio);
  const left=w<450?31:43,top=16,right=5,bottom=43,dx=(w-left-right)/d.mu.length,dy=(h-top-bottom)/d.layers;
  layout={left,top,dx,dy};
  ctx.font=(w<440?'10':'12')+'px ui-monospace,monospace';
  for(let i=0;i<d.mu.length;i++){
    for(let k=0;k<d.layers;k++){
      ctx.fillStyle=color(values[i*d.layers+k]);
      ctx.fillRect(left+i*dx,top+(d.layers-k-1)*dy,dx-.9,dy+.5);
    }
    ctx.fillStyle='#c5dadb';ctx.textBaseline='middle';ctx.textAlign='center';
    const label=i===0?'Dark':Math.round(Math.acos(d.mu[i])*180/Math.PI)+'°';
    ctx.fillText(label,left+(i+.5)*dx,h-bottom+14);
  }
  ctx.fillText('Sun angle from overhead',left+(w-left-right)/2,h-5);
  ctx.textAlign='right';
  for(let k=0;k<=100;k+=20){
    const y=top+(d.layers-k)*dy;
    ctx.fillStyle='#c5dadb';ctx.fillText(k,left-6,y);
    ctx.fillStyle='#f1faf82e';ctx.fillRect(left,y,w-left-right,.65);
  }
  ctx.fillStyle='#c5dadb';ctx.fillText('km',left-6,5);
  const y=top+(d.layers-layer-.5)*dy,x=left+ring*dx;
  ctx.fillStyle='#ffffffb0';ctx.fillRect(left,y,w-left-right,1);
  ctx.lineWidth=2;ctx.strokeStyle='white';
  ctx.strokeRect(x+1,y-4,dx-3,8);
  ctx.lineWidth=1;ctx.strokeStyle='#0d2529';ctx.strokeRect(x+2,y-3,dx-5,6);
}
function display(){
  const d=RUNS[key],i=ring*d.layers+layer,c=d.cells[i];
  el('zone').value=ring;el('alt').value=layer;
  el('height').textContent=c[1].toFixed(1)+' km';
  el('temp').textContent=c[2].toFixed(1)+' K';
  el('bar').textContent=sci(c[3],4)+' bar';
  el('inventory').textContent=sci(c[4]);
  el('type').textContent=el('gas').selectedOptions[0].textContent;
  el('local').textContent=sci(values[i]);
  paint();
}
function refresh(){
  const d=RUNS[key];
  for(const b of document.querySelectorAll('[data-run]'))b.setAttribute('aria-pressed',String(key===b.dataset.run));
  el('total').textContent=sci(d.atoms);
  el('pres').textContent=numeric(d.pressure)+' bar';
  el('events').textContent=sci(d.events);
  el('context').textContent=descriptions[key];
  el('source').href='https://github.com/mayur-samrutwar/origins/tree/main/evidence/planet/'+key;
  el('full').textContent=BigInt(d.atoms).toLocaleString('en-US');
  const entries=Object.entries(d.elements).sort((a,b)=>Number(b[1])-Number(a[1]));
  el('elements').replaceChildren();
  for(const [s,n] of entries){
    const pair=document.createElement('div'),term=document.createElement('dt'),value=document.createElement('dd');
    term.textContent=elementName[s];value.textContent=sci(n)+' atoms';
    pair.append(term,value);el('elements').append(pair);
  }
  el('delta').textContent=String(entries.reduce((n,[s,v])=>n+BigInt(d.finalElements[s])-BigInt(v),0n));
  filter=el('gas').selectedIndex;
  values=d.cells.map(c=>{
    const n=filter?Number(c[filter+4]):c.slice(5).reduce((s,v)=>s+Number(v),0);
    return n/(c[0]*d.dz);
  });
  const v=values.filter(x=>x>0);
  el('peak').disabled=!v.length;
  el('low').parentElement.style.visibility=v.length?'visible':'hidden';
  if(v.length){
    high=Math.ceil(Math.log10(Math.max(...v)));low=Math.min(high-1,Math.floor(Math.log10(Math.min(...v))));
    el('low').textContent=sci(10**low,1);el('high').textContent=sci(10**high,1);
    peak=values.indexOf(Math.max(...values));
  }
  display();
}
for(const [i,mu] of RUNS.target.mu.entries()){
  const angle=(Math.acos(mu)*180/Math.PI).toFixed(1);
  el('zone').add(new Option(i?angle+'° from overhead':'Night hemisphere',i));
}
function select(e){
  const box=canvas.getBoundingClientRect(),{left,top,dx,dy}=layout;
  const i=Math.floor((e.clientX-box.left-left)/dx),k=99-Math.floor((e.clientY-box.top-top)/dy);
  if(i>=0&&i<9&&k>=0&&k<100){ring=i;layer=k;display()}
}
canvas.addEventListener('click',select);
canvas.addEventListener('pointermove',e=>{if(e.pointerType==='mouse')select(e)});
canvas.addEventListener('keydown',e=>{
  if(!['ArrowDown','ArrowUp','ArrowRight','ArrowLeft'].includes(e.key))return;
  e.preventDefault();
  layer=Math.min(99,Math.max(0,layer+(e.key==='ArrowUp')-(e.key==='ArrowDown')));
  ring=Math.min(8,Math.max(0,ring+(e.key==='ArrowRight')-(e.key==='ArrowLeft')));
  display();
});
el('peak').onclick=()=>{layer=peak%100;ring=Math.floor(peak/100);display()};
el('gas').onchange=refresh;
el('zone').onchange=()=>{ring=Number(el('zone').value);display()};
el('alt').oninput=()=>{layer=Number(el('alt').value);display()};
for(const b of document.querySelectorAll('[data-run]'))b.onclick=()=>{key=b.dataset.run;refresh()};
window.addEventListener('resize',paint);
refresh();
