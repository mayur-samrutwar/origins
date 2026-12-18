'use strict';
const messages={
  exchange:['Bound N–O at exit','Both time steps produced nitric oxide with the same oxygen atom.'],
  departed:['No exchange','At both time steps nitrogen left the original oxygen pair behind.'],
  conflict:['Time steps disagree','This trajectory does not give a repeatable result.'],
  unresolved:['Unresolved','Both runs must resolve to the same outcome within the time limit to count.'],
  drift:['Conservation check failed','At least one run exceeded the energy or momentum tolerance.']
};
let draft,worker,shareTimer,playAfterRun;
function initialSettings(){
  const q=new URLSearchParams(location.search);
  const trial=q.get('trial')||'248',seed=Number(q.get('seed'));
  if(!['248','0','1074','random'].includes(trial))return {trial:'248'};
  const params={trial};
  if(trial==='random')params.seed=Number.isInteger(seed)?seed>>>0:0;
  if(trial==='random' && q.get('pulse')==='2')params.pulse=2;
  if(trial==='random' && q.get('levels')==='1')params.levels=1;
  if(q.get('horizon')==='5000')params.horizon=5000;
  for(const [k,min,max] of [['energy',.001,10],['b',0,5.999],['spin',2,6]]){
    if(!q.has(k))continue;
    const value=Number(q.get(k));
    if(Number.isFinite(value) && value>=min && value<=max && (k!=='spin'||[2,4,6].includes(value)))params[k]=value;
  }
  return params;
}
function randomSettings(){
  return {trial:'random',seed:crypto.getRandomValues(new Uint32Array(1))[0],
    pulse:+$('pulse').value,levels:+$('levels').value,horizon:+$('horizon').value};
}
function setReadouts(e,b){
  put('ev',fixed(e,3)+' eV');
  put('ang',fixed(b,3)+' Å');
}
function pending(yes){
  document.body.classList.toggle('pending',yes);
  for(const element of document.querySelectorAll('.stage,.second'))element.inert=yes;
}
function edit(k,value){
  stop();
  draft[k]=Number(value);
  setReadouts($('energy').value,$('offset').value);
  pending(true);
  html('verdict','<h2>Settings changed</h2><p>Run the collision to recalculate motion and binding.</p>');
}
function calculate(params,animate=true){
  playAfterRun=animate && !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  stop();
  clearTimeout(shareTimer);put('share','Copy run link');
  draft={...params};
  $('controls').disabled=true;pending(true);
  html('verdict','<h2>Calculating trajectory…</h2><p>Checking 0.05 and 0.025 fs time steps.</p>');
  worker.postMessage(draft);
}
function failed(message){
  $('controls').disabled=!worker;
  pending(true);
  html('verdict','<h2>Could not run</h2><p id="error"></p>');
  put('error',message);
}
function show(data){
  if(data.error){failed(data.error);return}
  current=data;
  const {state,m,coarse}=data;
  const isRandom=draft.trial==='random',id=isRandom?draft.seed:draft.trial;
  const edited=draft.energy!=null||draft.b!=null||draft.spin!=null;
  $('trial').value=draft.trial;
  $('spin').value=state.spin;
  $('pulse').value=draft.pulse??0;
  $('levels').value=draft.levels??0;
  $('horizon').value=draft.horizon??1200;
  $('energy').min=Math.min(.01,state.energy);
  $('energy').max=Math.max(2.5,Math.ceil(state.energy));
  $('energy').value=state.energy;
  $('offset').value=state.b;
  setReadouts(state.energy,state.b);
  put('reaction','N + O₂  /  '+(isRandom?'Draw':'#'+id)+(edited?' · edited':''));
  const [head,note]=messages[data.result];
  html('verdict','<h2>'+head+'</h2><p>'+note+'</p>');
  metrics('metrics',[
    [isRandom?'Random seed':'Starting example',isRandom?id:'#'+id],
    ['Source gas',fixed(state.T,1)+' K'+(state.bar!=null?' · '+fixed(state.bar,2)+' bar':'')],
    ['Heating · limit',(draft.pulse?'2 μs':'Impulse')+' · '+(draft.horizon??1200)/1000+' ps'],
    ...(state.level==null?[]:[['Initial vibration','v = '+state.level]]),
    ['Time steps','0.05 / 0.025 fs'],
    ['Longest N–O contact · fine',fixed(m.duration_fs,2)+' fs'],
    ['Max energy drift · both',sci(Math.max(m.drift_eV,coarse.drift_eV))+' eV'],
    ['NO energy at exit · fine',m.internal_eV===null?'—':fixed(m.internal_eV,3)+' eV']
  ]);
  const url=new URL(location.href);
  url.search=new URLSearchParams(draft).toString();
  if(!edited && draft.trial==='248' && (draft.horizon??1200)===1200)url.search='';
  history.replaceState(null,'',url);
  m.group=isRandom?'N_O2_seed':'N_O2_example';m.number=id;
  current.exportNote='display samples, '+url.href;
  current.s=2;current.atoms=['O₀','O₁','N'];
  current.series=[0,1].map(j=>[j?amber:teal,current.r.map((x,i)=>[current.time[i],x[j]])]);
  $('contact').disabled=m.contact_start_fs==null;
  $('time').max=current.time.length-1;
  frame=nearest(m.contact_start_fs!=null?m.contact_start_fs+Math.min(39,.53*m.duration_fs):.45*m.elapsed_fs);
  $('controls').disabled=false;pending(false);
  if(playAfterRun)frame=0;
  render();
  if(playAfterRun)$('play').click();
}
$('energy').oninput=e=>edit('energy',e.target.value);
$('offset').oninput=e=>edit('b',e.target.value);
$('spin').onchange=e=>edit('spin',e.target.value);
$('trial').onchange=e=>calculate(e.target.value==='random'?randomSettings():{trial:e.target.value});
$('sample').onclick=()=>calculate(randomSettings());
$('pulse').onchange=$('levels').onchange=()=>{
  if(draft.trial!=='random'){
    draft=randomSettings();
    $('trial').value='random';
  }
  Object.assign(draft,{pulse:+$('pulse').value,levels:+$('levels').value});
  stop();pending(true);
  html('verdict','<h2>New gas settings</h2><p>Run the collision to sample the new state. Energy and spin update with the draw unless manually set.</p>');
};
$('horizon').onchange=e=>edit('horizon',e.target.value);
$('gas-settings').ontoggle=()=>{if(current)render()};
$('run').onclick=()=>calculate(draft);
$('share').onclick=async()=>{
  try{await navigator.clipboard.writeText(location.href);put('share','Link copied')}
  catch{put('share','Copy the address bar URL')}
  shareTimer=setTimeout(()=>put('share','Copy run link'),2400);
};
window.addEventListener('resize',render);
pending(true);
try{
  worker=new Worker('/projects/origins/worker.js');
  worker.onerror=()=>{worker=null;failed('Reload to start the collision worker, or open Study & replays.')};
  worker.onmessage=e=>show(e.data);
  calculate(initialSettings(),false);
}catch{failed('This browser could not start a Web Worker. Try Study & replays.')}
