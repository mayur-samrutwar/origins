'use strict';
const palette={exchange:'#87f5ba',departed:'#8db3d1',unresolved:'#f9bb79',conflict:'#f9bb79',drift:'#ff816c',error:'#ff816c'};
let chartMode='gas',points=[];
function renderChart(){
  const gas=chartMode==='gas',canvas=$('chart');
  const data=gas?HISTORIES[$('pulse').value]:null;
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(3,window.devicePixelRatio||1);
  if(!w||!h)return;
  canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  const ctx=canvas.getContext('2d');
  ctx.setTransform(d,0,0,d,0,0);
  ctx.font='11px ui-monospace,monospace';
  const left=43,bottom=h-30,top=24,right=w-14;
  const xmax=gas?data.trace.at(-1)[0]:6,ymax=gas?3200:Math.max(2,Math.ceil(maxEnergy*2)/2);
  const X=x=>left+x/xmax*(right-left),Y=y=>bottom-y/ymax*(bottom-top);
  function line(x,y,x1,y1,color){
    ctx.beginPath();ctx.strokeStyle=color;ctx.moveTo(x,y);ctx.lineTo(x1,y1);ctx.stroke();
  }
  ctx.fillStyle='#c0dad8';ctx.textAlign='left';
  ctx.fillText(gas?'Gas temperature · K':'Incident energy · eV',0,10);
  for(let i=0;i<=4;i++){
    const y=ymax*i/4;
    ctx.textAlign='right';ctx.fillText(gas?String(y):Number(y.toFixed(2)).toString(),left-7,Y(y)+4);
    line(left,Y(y),right,Y(y),'#99c7c632');
  }
  const ticks=w<450?3:6;
  for(let i=0;i<=ticks;i++){
    const x=xmax*i/ticks;
    ctx.textAlign=i===ticks?'right':'center';
    ctx.fillText(gas?x.toFixed(1):String(x),X(x),bottom+17);
    line(X(x),top,X(x),bottom,'#99c7c61f');
  }
  $('gas').setAttribute('aria-pressed',gas);
  $('cloud').setAttribute('aria-pressed',!gas);
  canvas.classList.toggle('selectable',!gas);
  points=[];
  if(gas){
    $('inspect').hidden=true;
    canvas.setAttribute('aria-label','Gas temperature in kelvin versus microseconds after the shock front');
    put('chartkey',data.label);
    put('legend','Time since shock arrival · μs');
    put('aboutplot','Peak '+fmt(data.peak)+' K · Encounter-weighted mean '+fmt(data.mean)+' K. '+data.exposure+' modeled N + O₂ crossings per kg during release.');
    ctx.beginPath();ctx.moveTo(X(0),bottom);
    for(const [x,y] of data.trace)ctx.lineTo(X(x),Y(y));
    ctx.lineTo(right,bottom);ctx.closePath();
    const fill=ctx.createLinearGradient(0,top,0,bottom);
    fill.addColorStop(0,'#63d9b755');fill.addColorStop(1,'#63d9b705');ctx.fillStyle=fill;ctx.fill();
    ctx.beginPath();
    for(const [x,y] of data.trace)ctx.lineTo(X(x),Y(y));
    ctx.lineWidth=2.5;ctx.strokeStyle='#8de5c7';ctx.stroke();
  }else{
    canvas.setAttribute('aria-label','Each point is a collision. The table lists results and replay links.');
    put('chartkey','Impact parameter · Å');
    $('legend').innerHTML=['exchange','departed','unresolved','error'].map((k,i)=>
      '<span><i style="background:'+palette[k]+'"></i>'+['Bound NO','No exchange','Unresolved or split','Failed'][i]+'</span>').join('');
    if($('inspect').hidden)put('aboutplot','Each point is one collision. Select a point to inspect its trajectory.');
    // Draw common outcomes first so rare contacts remain visible.
    for(let pass=0;pass<2;pass++){
      for(const row of received){
        const miss=row.result==='departed';
        if(miss!==(pass===0))continue;
        const x=X(row.b_A),y=Y(row.energy_eV);
        points.push({x,y,row});
        ctx.fillStyle=palette[row.result];
        if(miss){
          ctx.globalAlpha=received.length>4096 ? .15 : .58;
          ctx.fillRect(x-1,y-1,2,2);
        }else{
          ctx.globalAlpha=1;ctx.beginPath();ctx.arc(x,y,row.result==='exchange'?4:3,0,2*Math.PI);ctx.fill();
        }
      }
    }
  }
}
$('chart').onclick=e=>{
  if(chartMode==='gas')return;
  const rect=e.currentTarget.getBoundingClientRect();
  let best=null,d=16;
  for(const p of points){
    const dist=Math.hypot(p.x+rect.left-e.clientX,p.y+rect.top-e.clientY);
    if(dist<=d){best=p.row;d=dist}
  }
  if(!best)return;
  put('aboutplot','Seed '+best.seed+' · '+verdicts[best.result]+' · '+best.energy_eV.toFixed(3)+' eV · '+best.b_A.toFixed(3)+' Å');
  $('inspect').href=replayPath(active.config,best.seed);$('inspect').hidden=false;
};
$('gas').onclick=()=>{chartMode='gas';renderChart()};
$('cloud').onclick=()=>{chartMode='cloud';renderChart()};
window.addEventListener('resize',renderChart);
