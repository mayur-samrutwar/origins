'use strict';
const el=id=>document.getElementById(id);
const fmt=n=>n.toLocaleString('en-US'),gas=el('gas'),minute=el('minute'),canvas=el('line');
const labels=['Steady sunlight','No sunlight','No local methane','Sun 66° off vertical','No ozone','Finer UV spectrum'];
const chemical=s=>s.replace(/[0-9]/g,k=>'₀₁₂₃₄₅₆₇₈₉'[+k]);
let which='hour';
function plot(){
  const g=gas.selectedIndex+2,t=+minute.value,points=RUNS[which].map(row=>row[g]);
  const range=Math.max(1,Math.ceil(Math.max(...RUNS.hour.map(r=>r[g]))/4))*4;
  const ctx=canvas.getContext('2d'),ratio=Math.min(devicePixelRatio||1,3),w=canvas.clientWidth,h=canvas.clientHeight;
  canvas.width=w*ratio;canvas.height=h*ratio;ctx.scale(ratio,ratio);
  const x=i=>42+(w-58)*i/60,y=v=>10+(h-40)*(1-v/range);
  ctx.font='12px ui-monospace,monospace';ctx.fillStyle='#d3e9e4';ctx.textAlign='right';
  for(let k=0;k<=4;k++){
    const n=range*k/4;ctx.fillText(fmt(n),34,y(n)+4);ctx.fillStyle='#d3e9e42c';
    ctx.fillRect(x(0),y(n),x(60)-x(0),1);ctx.fillStyle='#d3e9e4';
  }
  ctx.textAlign='center';
  for(let k=0;k<=60;k+=15)ctx.fillText(k,x(k),h-8);
  ctx.fillStyle='#e6fff978';ctx.fillRect(x(t),y(range),1,y(0)-y(range));
  ctx.beginPath();points.forEach((v,i)=>ctx.lineTo(x(i),y(v)));
  ctx.strokeStyle='#7ce5c2';ctx.lineWidth=2.5;ctx.stroke();
  ctx.beginPath();ctx.arc(x(t),y(points[t]),5.2,0,Math.PI*2);ctx.fillStyle='#ffcf78';ctx.fill();
}
function update(){
  const t=+minute.value,row=RUNS[which][t];
  el('clock').textContent=t+' min';el('total').textContent=fmt(row[0]);el('breakups').textContent=fmt(row[1]);
  el('value').textContent=t+' min · '+fmt(row[gas.selectedIndex+2])+' '+chemical(RUNS.gases[gas.selectedIndex]);
  el('state').replaceChildren();
  RUNS.gases.forEach((s,i)=>{
    const entry=document.createElement('div'),name=document.createElement('dt'),count=document.createElement('dd');
    name.textContent=gas.options[i].textContent+' · '+chemical(s);count.textContent=fmt(row[2+i]);
    entry.append(name,count);el('state').append(entry);
  });
  el('desc').textContent=which==='hour'?'Sun 11.4° from overhead. Counts include formation and subsequent loss.':'Same initial gas, no photons. Thermal reactions remain available.';
  el('eventLink').href='https://github.com/mayur-samrutwar/origins/tree/main/evidence/long/'+which;
  for(const b of document.querySelectorAll('[data-run]'))b.setAttribute('aria-pressed',String(which===b.dataset.run));
  plot();
}
function compare(){
  el('heading').textContent=gas.selectedOptions[0].textContent+' after one hour';
  const trials=RUNS.comparisons.map(a=>a[gas.selectedIndex]),max=Math.max(1,...trials.flat());
  el('dist').replaceChildren();
  trials.forEach((values,i)=>{
    const row=document.createElement('div'),title=document.createElement('span'),summary=document.createElement('div'),strip=document.createElement('div');
    row.className='sample';strip.className='strip';summary.className='val';title.textContent=labels[i];
    const sorted=[...values].sort((a,b)=>a-b);
    const med=(sorted[15]+sorted[16])/2;
    const b=document.createElement('b');b.textContent=fmt(med);summary.append(b,'  ('+fmt(sorted[0])+'–'+fmt(sorted[31])+')');
    values.forEach((v,k)=>{
      const dot=document.createElement('span');dot.style.left=(1+98*v/max)+'%';dot.style.top=(18+64*((k*19)%32)/31)+'%';
      dot.title='Trial '+(k+1)+' · '+fmt(v);strip.append(dot);
    });
    row.append(title,strip,summary);el('dist').append(row);
  });
}
canvas.onclick=e=>{const r=canvas.getBoundingClientRect();minute.value=Math.round((e.clientX-r.left-42)*60/(r.width-58));update()};
for(const b of document.querySelectorAll('[data-run]'))b.onclick=()=>{which=b.dataset.run;update()};
minute.oninput=update;gas.onchange=()=>{update();compare()};window.addEventListener('resize',plot);
update();compare();
