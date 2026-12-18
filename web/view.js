'use strict';
const $=id=>document.getElementById(id),put=(id,t)=>$(id).textContent=t,html=(id,s)=>$(id).innerHTML=s;
const fixed=(v,n=2)=>Number(v).toFixed(n),sci=(x,n=2)=>x===0?'0':Number(x).toExponential(n).replace('e-','e−');
const count=x=>x.toLocaleString('en-US'),clamp=(x,l,h)=>Math.min(h,Math.max(l,x));
const teal='#08765e',amber='#d86334',blue='#407fd0',slate='#819997';
const key=items=>items.map(([c,t])=>'<span><i style="background:'+c+'"></i>'+t+'</span>').join('');
const metrics=(id,items)=>html(id,items.map(([a,b])=>'<div class="recap"><span>'+a+'</span><b>'+b+'</b></div>').join(''));
const table=(id,heads,rows)=>html(id,'<table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>');
function canvas(id){
  const el=$(id),d=Math.min(3,window.devicePixelRatio||1),w=el.clientWidth,h=el.clientHeight;
  if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){el.width=Math.round(w*d);el.height=Math.round(h*d)}
  const g=el.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);return {g,w,h};
}
function line(g,x1,y1,x2,y2,c,width=1,dash=[]){
  g.beginPath();g.setLineDash(dash);g.moveTo(x1,y1);g.lineTo(x2,y2);g.strokeStyle=c;g.lineWidth=width;g.stroke();g.setLineDash([]);
}
function plot(id,lines,xmax,ymax,opt={}){
  let {g,w,h}=canvas(id);if(!w||!h)return;
  const l=opt.left||39,r=w-21,t=14,b=h-24;
  const X=x=>l+(r-l)*(x-(opt.minX||0))/(xmax-(opt.minX||0)),Y=y=>b-(b-t)*(y-(opt.min||0))/(ymax-(opt.min||0));
  g.font='11px ui-monospace, monospace';g.textAlign='right';g.fillStyle='#5c716e';
  for(const y of opt.yticks||[0,ymax*.25,ymax*.5,ymax*.75,ymax]){
    line(g,l,Y(y),r,Y(y),'#e2ebe7');g.fillText(opt.fy?opt.fy(y):(+y.toFixed(2)).toString(),l-8,Y(y)+4)
  }
  g.textAlign='center';
  for(const x of opt.xticks||[0,.25*xmax,.5*xmax,.75*xmax,xmax])g.fillText(opt.fx?opt.fx(x):Math.round(x).toString(),X(x),b+18);
  if(opt.threshold)line(g,l,Y(opt.threshold),r,Y(opt.threshold),'#849794',1,[4,4]);
  for(const [c,points] of lines){
    g.beginPath();for(let i=0;i<points.length;i++){const [x,y]=points[i];g[i?'lineTo':'moveTo'](X(x),Y(y))}
    g.strokeStyle=c;g.lineWidth=1.85;g.lineJoin='round';g.stroke();
    if(opt.points)for(const [x,y] of points){g.beginPath();g.arc(X(x),Y(y),3.5,0,Math.PI*2);g.fillStyle=c;g.fill()}
  }
  if(opt.at!=null){
    line(g,X(opt.at),t,X(opt.at),b,'#193e40',1.15);
    for(const [c,values] of lines){
      let p=values[opt.index];g.beginPath();g.arc(X(p[0]),Y(p[1]),4.8,0,Math.PI*2);g.fillStyle=c;g.fill();g.strokeStyle='white';g.lineWidth=1.5;g.stroke()
    }
  }
  $(id).bounds=[l,r]
}
const fraction=(e,id)=>{const [l,r]=$(id).bounds;return clamp((e.clientX-$(id).getBoundingClientRect().left-l)/(r-l),0,1)};
let request=0;
let tab='bond',frame=0,current,wasPlaying=false,yaw=.08,pitch=1.07,drag=null,paths=true;
function go(id){
  stop();tab=id;document.querySelectorAll('section').forEach(x=>x.hidden=x.id!==id);
  document.querySelectorAll('nav button').forEach(x=>{if(x.dataset.tab===id)x.setAttribute('aria-current','page');else x.removeAttribute('aria-current')});
  window.scrollTo(0,0);redraw()
}
document.querySelectorAll('[data-tab],[data-go]').forEach(b=>b.onclick=()=>go(b.dataset.tab||b.dataset.go));
function redraw(){if(tab==='bond')render();if(tab==='sky')solar();if(tab==='flash')pulse()}
window.addEventListener('resize',redraw);
function options(id,items){$(id).replaceChildren(...items.map(([v,k])=>new Option(k,v)))}
const P=DATA.primary,prods=DATA.products;
options('case',[[248,'#248 · Exchange'],[1074,'#1074 · Rejected'],[1461,'#1461 · Delayed'],[0,'#0 · No exchange'],[1,'#1 · No exchange'],[2,'#2 · No exchange'],['shock_O_N2','O + N₂ · Shock'],['solar_O_N2','O + N₂ · UV'],...prods.slice(1).map(p=>[p.trial,'#'+p.trial+' · Exchange'])]);
function nearest(t){let a=current.time;let i=0;while(i<a.length-1 && (a[i]+a[i+1])/2<t)i++;return i}
function choose(resetTime=true){
  stop();
  const old=current?current.time[frame]:null;
  current=DATA.cases[$('case').value+'_'+$('step').value];
  const m=current.m,s=m.group.endsWith('O2'),p=prods.find(x=>x.trial===m.number && s);
  current.s=s?2:0;current.old=s?[0,1]:[1,2];current.atoms=s?['O₀','O₁','N']:['O','N₁','N₂'];
  
  $('time').max=current.time.length-1;
  frame=nearest(!resetTime?old:(m.contact_start_fs!=null?m.contact_start_fs+Math.min(39,.53*m.duration_fs):m.elapsed_fs*.45));
  put('reaction',s?'N + O₂   /   #'+m.number:'O + N₂   /   '+(m.group.startsWith('solar')?'UV':'Shock'));
  let result='No exchange',note='The incoming atom departed. The original molecule remained intact.';
  if(p){result='Bound N–O at exit';note=(p.alternate_match==='True'?'Both fits identified the same oxygen partner.':'The alternate fit did not reproduce this partner.')+' All four time steps agreed on the primary surface.'}
  if(m.number===1074){result='Excluded from the count';note=m.exchange?'This time step gave NO, but the 0.05 fs replay returned O₂.':'The finer time steps returned O₂. Switch to 0.10 fs to see the conflicting result.'}
  if(m.number===1461){result='Unresolved at 1.2 ps';note='A longer run produced an exchange after this replay ends. It stays outside the primary count.'}
  if(!m.resolved&&m.number!==1461){result='Still interacting';note='The longer check found no exchange. This view ends at 1.2 ps.'}
  html('verdict','<h2>'+result+'</h2><p>'+note+'</p>');
  const value=p && m.dt_fs===.05?p.signed_triple_eV:m.internal_eV;
  metrics('metrics',[['Sample temperature',fixed(m.T_K,1)+' K'],['Incident energy',fixed(m.incoming_eV,3)+' eV'],['Impact parameter',fixed(m.offset_A,3)+' Å'],['Longest N–O contact',fixed(m.duration_fs,1)+' fs'],['Max energy drift',sci(m.drift_eV)+' eV'],[p&&m.dt_fs===.05?'NO energy · CCSD(T)':'NO energy · force model',value==null?'—':fixed(value,3)+' eV']]);
  $('contact').disabled=m.contact_start_fs==null;
  current.series=[0,1].map(j=>[j?amber:teal,current.r.map((x,i)=>[current.time[i],x[j]])]);
  render();
}
function scene(){
  const {g,w,h}=canvas('scene');if(!w||!h)return;
  const x=current.x[frame],m=current.m,cx=w/2,cy=h*.49;
  const a=Math.cos(yaw),b=Math.sin(yaw),c=Math.cos(pitch),d=Math.sin(pitch);
  if(!current.camera||current.camera.yaw!==yaw||current.camera.pitch!==pitch){
    let mx=2,my=1.5;
    for(const q of current.x)for(const [X,Y,Z] of q){
      mx=Math.max(mx,Math.abs(a*X+b*Z));my=Math.max(my,Math.abs(c*Y-d*(a*Z-b*X)))
    }
    current.camera={mx,my,yaw,pitch}
  }
  const unit=Math.min((w-62)/(2*current.camera.mx),(h-142)/(2*current.camera.my),95);
  const proj=([X,Y,Z])=>[cx+unit*(a*X+b*Z),cy-unit*(c*Y-d*(a*Z-b*X)),d*Y+c*(a*Z-b*X)];
  const pos=x.map(proj),colors=current.atoms.map(t=>t[0]==='N'?['#d5f0ff','#58aff1','#185098']:['#ffe1c9','#f88860','#a43427']);
  let bg=g.createRadialGradient(cx,cy,8,cx,cy,w*.66);bg.addColorStop(0,'#173e45');bg.addColorStop(1,'#081d24');g.fillStyle=bg;g.fillRect(0,0,w,h);
  g.fillStyle='#8db4b522';
  for(let i=cx%24;i<w;i+=24)for(let j=cy%24;j<h;j+=24)g.fillRect(i,j,1.15,1.15);
  if(paths){
    for(let k=0;k<3;k++){
      g.beginPath();for(let i=0;i<=frame;i++){let v=proj(current.x[i][k]);g[i?'lineTo':'moveTo'](v[0],v[1])}
      g.lineWidth=1.35;g.strokeStyle=colors[k][1]+'82';g.stroke();
      let start=proj(current.x[0][k]);g.beginPath();g.arc(start[0],start[1],3,0,Math.PI*2);g.stroke()
    }
  }
  const rpx=clamp(unit*.32,10,25);
  for(let k=0;k<3;k++)for(let j=k+1;j<3;j++){
    const length=Math.hypot(...x[k].map((v,l)=>v-x[j][l])),p=pos[k],q=pos[j];
    if(length<=1.55){g.lineCap='round';line(g,p[0],p[1],q[0],q[1],'#91b9b4',rpx*.46);line(g,p[0],p[1]-1,q[0],q[1]-1,'#e1f6e9',rpx*.2)}
    else if(length<2.5)line(g,p[0],p[1],q[0],q[1],'#adc9c79a',1.5,[3,5])
  }
  for(const k of [0,1,2].sort((a,b)=>pos[a][2]-pos[b][2])){
    const [X,Y]=pos[k],R=rpx*(1+pos[k][2]*.018);
    const shade=g.createRadialGradient(X-.35*R,Y-.39*R,R*.04,X,Y,R*1.05);
    shade.addColorStop(0,colors[k][0]);shade.addColorStop(.47,colors[k][1]);shade.addColorStop(1,colors[k][2]);
    g.beginPath();g.arc(X,Y,R,0,Math.PI*2);g.fillStyle=shade;g.shadowColor='#020c1255';g.shadowBlur=9;g.shadowOffsetY=4;g.fill();g.shadowBlur=0;g.shadowOffsetY=0;
    g.fillStyle='#10262a';g.font='bold '+clamp(rpx*.85,11,16)+'px -apple-system, sans-serif';g.textAlign='center';g.fillText(current.atoms[k],X,Y+4)
  }
  const x0=21,y=h-47;
  line(g,x0,y,x0+unit,y,'#cce6e3',1.1);for(let a of [x0,x0+unit])line(g,a,y-3,a,y+3,'#cce6e3');
  g.textAlign='left';g.font='11px ui-monospace, monospace';g.fillStyle='#cce6e3';g.fillText('1 Å',x0+unit+7,y+3);
  put('instant',current.atoms[current.s]+'–'+current.atoms[m.partner]+'   '+fixed(current.r[frame][0],3)+' Å')
}
function render(){
  if(!current||tab!=='bond')return;
  $('time').value=frame;put('now',fixed(current.time[frame],1)+' fs');scene();
  html('distkey',key([[teal,'N–O  '+fixed(current.r[frame][0])],[amber,(current.s===2?'O–O':'N–N')+'  '+fixed(current.r[frame][1])]]));
  const ymax=Math.max(4,Math.ceil(Math.max(...current.r.flat())/2)*2);
  plot('distances',current.series,current.m.elapsed_fs,ymax,{threshold:1.55,at:current.time[frame],index:frame})
}
function stop(){cancelAnimationFrame(request);wasPlaying=false;put('play','Play')}
$('play').onclick=()=>{
  if(wasPlaying){stop();return}
  if(frame===current.time.length-1)frame=0;
  put('play','Pause');wasPlaying=true;let t=current.time[frame],prev=performance.now();
  function advance(now){
    if(!wasPlaying)return;
    t+=(now-prev)*current.m.elapsed_fs/7000*Number($('speed').value);prev=now;
    frame=nearest(t);render();
    if(frame===current.time.length-1)stop();else request=requestAnimationFrame(advance)
  }
  request=requestAnimationFrame(advance)
};
function move(i){stop();frame=i;render()}
$('case').onchange=()=>choose();$('step').onchange=()=>choose(false);
$('time').oninput=e=>move(+e.target.value);$('end').onclick=()=>move(current.time.length-1);
$('contact').onclick=()=>move(current.time.findIndex(t=>t>=current.m.contact_start_fs));
$('distances').onclick=e=>move(nearest(current.m.elapsed_fs*fraction(e,'distances')));
$('scene').onpointerdown=e=>{e.target.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,yaw,pitch]};
$('scene').onpointermove=e=>{if(!drag)return;yaw=drag[2]+.012*(e.clientX-drag[0]);pitch=drag[3]+.012*(e.clientY-drag[1]);scene()};
$('scene').onlostpointercapture=()=>drag=null;
$('reset').onclick=()=>{pitch=1.07;yaw=.08;scene()};
$('trails').onclick=()=>{paths=!paths;put('trails',paths?'Trails on':'Trails off');$('trails').setAttribute('aria-pressed',paths);scene()};
$('export').onclick=()=>{
  let text=current.x.map((f,i)=>'3\n'+current.m.group+' #'+current.m.number+'   '+current.time[i]+' fs   angstrom, rounded display sample\n'+f.map((p,k)=>current.atoms[k][0]+' '+p.join(' ')).join('\n')).join('\n')+'\n';
  let a=document.createElement('a');a.download=current.m.group+'_'+current.m.number+'_'+current.m.dt_fs+'.xyz';a.href=URL.createObjectURL(new Blob([text],{type:'text/plain'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
};
metrics('recap',[['Sampled N + O₂ encounters','4,096'],['Same partner at four time steps',P.primary],['Same partner on both fits',P.alternate_match],['Independent sample',P.heldout+' / 32,768'],['Conditional share',fixed(100*P.fraction,3)+'%']]);
const shells=[...new Set(DATA.grid.map(r=>r.energy_J_m+'|'+r.radius_mm))];
options('shell',shells.map(t=>{const [E,r]=t.split('|');return [t,E/1000+' kJ/m · '+r+' mm']}));
let width=0;
const widths=[0,1,2,5,10,20,50],widthLabel=n=>n===0?'Impulse':n+' μs';
for(const n of widths){let b=document.createElement('button');b.textContent=widthLabel(n);b.onclick=()=>{width=n;pulse()};$('widths').append(b)}
function pulse(){
 let rs=DATA.grid.filter(x=>x.energy_J_m+'|'+x.radius_mm===$('shell').value),i=widths.indexOf(width),q=rs[i];
 plot('peaks',[[teal,rs.map((v,i)=>[i,v.peak_K])]],6,3500,{points:true,xticks:[0,1,2,3,4,5,6],yticks:[0,1000,2000,3000,3500],fx:i=>widths[i],index:i,at:i,left:46});
 Array.from($('widths').children).forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
 put('pulseTitle',widthLabel(width)+' · '+q.radius_mm+' mm');
 metrics('pulse',[['Peak temperature',fixed(q.peak_K,1)+' K'],['Shock front',fixed(q.Mach,2)+' Mach'],['Post-shock pressure',fixed(q.bar,2)+' bar'],['Energy at arrival',fixed(q.delivered*100,1)+'%'],['Release time',fixed(q.duration_us,2)+' μs'],['Final NO mole fraction',q.NO>1e-16?sci(q.NO,3):'< 10⁻¹⁶']]);
 put('pulseNote',q.NO<=1e-16?'Below the display floor. Trace numerical values are retained in the CSV.':width===0?'This scenario deposits the full effective energy before the shock arrives.':q.delivered>=.99999?'The front arrives after deposition is complete. This model recovers nearly the impulse temperature.':'The front reaches this parcel before deposition ends. Its temperature and reaction rates change sharply.');
 const series=k=>DATA.trace[k].map(q=>q.slice(0,2)),ref=series(0),now=series(width);
 plot('cooling',[[slate,ref],[teal,now]],Math.ceil(Math.max(ref.at(-1)[0],now.at(-1)[0])),3500,{left:46,yticks:[0,1000,2000,3000]})
}
$('shell').onchange=pulse;
$('peaks').onclick=e=>{width=widths[Math.round(6*fraction(e,'peaks'))];pulse()};
function solar(){
 const n=$('streams').value,sky=DATA['a'+n],s=DATA.spectra[n];
 html('sunkey',key([[slate,'Top of atmosphere'],[teal,'Diffuse at ground'],[amber,'Direct at ground']]));
 const curve=i=>s.map(q=>[q[0],clamp(Math.log10(Math.max(1,q[i])),12,19)]);
 plot('light',[[slate,curve(1)],[teal,curve(3)],[amber,curve(2)]],500,19,{left:48,min:12,minX:100,xticks:[100,200,300,400,500],yticks:[12,14,16,18,19],fy:y=>'1e'+y});
 html('uvdata','<div class="big">'+fixed(100*(sky.ground_direct_200_300+sky.ground_diffuse_200_300)/sky.incoming_200_300,1)+'% <small>of incoming flux</small></div><div id="photons"></div>');
 metrics('photons',[['Incoming',sci(sky.incoming_200_300)],['Direct at surface',sci(sky.ground_direct_200_300)],['Diffuse at surface',sci(sky.ground_diffuse_200_300)],['Peak atomic O source',sky.peak_source_km+' km'],['Max photon budget error',sci(sky.max_photon_residual)]]);
 table('atmospheres',['Profile','O source','OH from UV','OH from O(¹D)'],DATA.sky.filter(q=>q.diffuse_streams===8).map((q,i)=>[['Reference','Without O₃','Without O₂ or O₃'][i],sci(q.thermal_O),sci(q.primary_OH),sci(q.secondary_OH)]))
}
$('streams').onchange=solar;
function jumpTo(v){$('step').value='0.05';$('case').value=v;choose();go('bond')}
$('solarcase').onclick=()=>jumpTo('solar_O_N2');
$('switchcase').onclick=()=>jumpTo('1074');
table('laboratory',['Temperature','Confirmed / sampled','Simulated rate','95% sampling interval','Lab comparison','2005 evaluation'],DATA.lab.map(q=>[q.temperature+' K',q.confirmed+' / '+count(q.attempts),sci(q.rate_cm3_molecule_s),q.Wilson_95.map(v=>sci(v)).join(' – '),sci(q.experimental_comparator),sci(q.Baulch_2005)]));
put('labnote','At 1,200 K the computed rate is '+fixed(DATA.lab[0].rate_cm3_molecule_s/DATA.lab[0].experimental_comparator,2)+'× the fit to laboratory measurements. Even the alternate doublet contribution alone exceeds it. The 2,880 K comparison comes from an indirect flame estimate. These differences limit quantitative predictions.');
metrics('evidence',[['First-pass contacts lasting ≥ 20 fs','27'],['First-pass products','24'],['Matched on four grids',P.primary],['Matched across both force models',P.alternate_match],['Still bound at 1.2 ps',P.same_after_continuation],['Bound in both CCSD(T) checks',P.primary],['Weakest checked binding margin',fixed(P.min_abs_binding_TZ_eV,2)+' eV']]);
put('correction','A missing factor in the angular derivative affected both doublet fits. The primary scan’s largest gradient error fell from 0.270 to 0.00000183 eV/Å. The sampled energies stayed identical.');
put('extra','Three energy failures cleared in the independent batch. Its confirmed count rose from 176 to '+P.heldout+'. Trial 1461 in the primary batch reacted after the cutoff and remains separate.');
table('reactants',['Initial gas','Peak O₂','Final NO'],DATA.controls.map((v,i)=>[['Reference','No O₂','No O₂ or CH₄','Pure N₂'][i],sci(v.peak_O2),sci(v.final_NO)]));
put('caution','Among 32,768 fresh N + O₂ crossings, '+P.heldout+' repeated on two grids. The 95% sampling interval is '+P.sampling_interval.map(v=>fixed(100*v,3)+'%').join(' to ')+'. All 130 unresolved at 1.2 ps stay in the denominator. Model uncertainty is larger.');
choose();
