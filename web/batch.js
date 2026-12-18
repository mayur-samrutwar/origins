'use strict';
function $(id){return document.getElementById(id)}
function put(id,text){$(id).textContent=text}
const fmt=n=>Math.round(n).toLocaleString('en-US'),pct=p=>(p*100).toFixed(3)+'%';
let active=null,received=[],currentJob=null,maxEnergy=0,painted=0,lastPaint=0;
let filtered=[],page=0;
const pageSize=8,query=new URLSearchParams(location.search);
const option=(node,value,label)=>node.add(new Option(label,String(value)));
const maxWorkers=Math.min(8,Math.max(1,navigator.hardwareConcurrency||2));
for(let n=1;n<=maxWorkers;n++)option($('workers'),n,n);
$('workers').value=Math.max(1,Math.min(4,maxWorkers-1));
for(const [k,label] of Object.entries(verdicts))option($('filter'),k,label);
for(const field of ['pulse','levels','count','horizon']){
  if([...$(field).options].some(o=>o.value===query.get(field)))$(field).value=query.get(field);
}
const newSeed=()=>$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0];
const initial=Number(query.get('seed'));
if(query.has('seed')&&Number.isInteger(initial)&&initial>=0&&initial<=4294967295)$('seed').value=initial;
else newSeed();
$('fresh').onclick=newSeed;
function sync(){
  put('hint',$('levels').value==='1'?'O₂ starts in a thermal harmonic level with zero-point energy. Motion remains classical.':
      'Thermal positions and velocities. The incoming energy, angle and spin vary with each draw.');
  chartMode='gas';renderChart();
}
$('levels').onchange=sync;
$('pulse').onchange=sync;
function detailRows(){
  const tbody=$('rows');
  tbody.replaceChildren();
  const start=page*pageSize,end=Math.min(filtered.length,start+pageSize);
  put('number',end?fmt(start+1)+'–'+fmt(end)+' of '+fmt(filtered.length):'No matching trials');
  $('next').disabled=end>=filtered.length;$('prev').disabled=!page;
  for(const row of filtered.slice(start,end)){
    const tr=tbody.insertRow();
    if(row.result==='exchange')tr.className='hit';
    for(const value of [row.seed,verdicts[row.result],row.T_K.toFixed(1),row.energy_eV.toFixed(3),
                       row.b_A.toFixed(3),row.fine_contact_fs?.toFixed(2)??'—']){
      tr.insertCell().textContent=value;
    }
    const link=document.createElement('a');
    link.href=replayPath(active.config,row.seed);
    link.textContent='Replay ↗';link.rel='noopener noreferrer';link.target='_blank';
    link.setAttribute('aria-label','Replay seed '+row.seed);
    tr.insertCell().append(link);
  }
}
function filterRows(){
  const choice=$('filter').value;
  filtered=active.rows.filter(row=>row && (choice==='all'||row.result===choice));
  page=0;detailRows();
}
$('filter').onchange=filterRows;
$('prev').onclick=()=>{page--;detailRows()};
$('next').onclick=()=>{page++;detailRows()};
function update(run){
  const now=performance.now(),running=run.state==='running',complete=run.state==='complete';
  active=run;received=run.arrived;
  if(running && run.done && now-lastPaint<220)return;
  lastPaint=now;
  while(painted<received.length)maxEnergy=Math.max(maxEnergy,received[painted++].energy_eV);
  const n=run.done,c=run.counts,k=c.exchange,config=run.config;
  const elapsed=running?(now-run.started)/1000:run.elapsed;
  $('fields').disabled=running;$('cancel').hidden=!running;
  $('progress').max=config.count;$('progress').value=n;
  put('completed',fmt(n)+' / '+fmt(config.count));put('bound',fmt(k));put('departed',fmt(c.departed));
  put('unknown',fmt(c.unresolved));put('conflict',fmt(c.conflict));put('failed',fmt(c.drift+c.error));
  put('title',({running:'Running batch',complete:'Completed batch',stopped:'Stopped · partial sample',failed:'Interrupted · partial sample'})[run.state]);
  put('provenance','First seed '+config.seed+' · '+HISTORIES[config.pulse].label+' · '+
    (config.levels?'Thermal levels':'Classical')+' · '+config.horizon/1000+' ps · '+config.workers+
    (config.workers===1?' worker':' workers')+(run.solver?' · Solver '+run.solver:''));
  const rate=elapsed>0?n/elapsed:0;
  put('speed',n?elapsed.toFixed(1)+' s · '+fmt(rate)+' collisions/s':'');
  if(complete){
    const [lo,hi]=interval(k,n);
    put('fraction',pct(k/n)+' confirmed · 95% Wilson interval '+pct(lo)+' to '+pct(hi));
  }else{
    put('fraction',running?'Counting every draw. The interval appears when the batch finishes.':
        'Incomplete sample. The interval is withheld. Export includes completed draws only.');
  }
  put('status',running?(n?'Running locally · Keep this tab open':'Starting local workers…'):
      (run.note||'Two time steps per encounter · 0.05 and 0.025 fs'));
  $('link').disabled=false;$('download').disabled=running||!n;$('cloud').disabled=!n;
  if(n===0)chartMode='gas';
  if(n && !run.opened){run.opened=true;chartMode='cloud'}
  renderChart();
  $('records').hidden=running||!n;
  if(!running && n){$('filter').value='all';filterRows()}
}
$('setup').onsubmit=e=>{
  e.preventDefault();
  if(active?.state==='running')return;
  const config={count:+$('count').value,seed:+$('seed').value,pulse:+$('pulse').value,
    levels:$('levels').value==='1',horizon:+$('horizon').value,workers:+$('workers').value};
  const url=new URL(location.href);
  const {count,seed,pulse,horizon}=config;
  url.search=new URLSearchParams({count,seed,pulse,horizon,levels:Number(config.levels)});
  history.replaceState(null,'',url);
  $('inspect').hidden=true;
  received=[];painted=0;maxEnergy=0;
  currentJob=ensemble(config,()=>new Worker('/projects/origins/worker.js'),update);
  update(currentJob.run);
};
$('cancel').onclick=()=>currentJob?.stop();
window.addEventListener('pagehide',()=>currentJob?.stop());
$('download').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([csvReport(active)],{type:'text/csv;charset=utf-8'}));
  a.download='origins-'+active.config.seed+'-'+active.done+'-'+active.state+'.csv';
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
};
$('link').onclick=async()=>{
  try{await navigator.clipboard.writeText(location.href);put('link','Link copied')}
  catch{put('link','Copy address bar URL')}
  setTimeout(()=>put('link','Copy setup'),2200);
};
sync();
