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
function nearest(t){let a=current.time;let i=0;while(i<a.length-1 && (a[i]+a[i+1])/2<t)i++;return i}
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
$('time').oninput=e=>move(+e.target.value);$('end').onclick=()=>move(current.time.length-1);
$('contact').onclick=()=>move(current.time.findIndex(t=>t>=current.m.contact_start_fs));
$('distances').onclick=e=>move(nearest(current.m.elapsed_fs*fraction(e,'distances')));
$('scene').onpointerdown=e=>{e.target.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,yaw,pitch]};
$('scene').onpointermove=e=>{if(!drag)return;yaw=drag[2]+.012*(e.clientX-drag[0]);pitch=drag[3]+.012*(e.clientY-drag[1]);scene()};
$('scene').onlostpointercapture=()=>drag=null;
$('reset').onclick=()=>{pitch=1.07;yaw=.08;scene()};
$('trails').onclick=()=>{paths=!paths;put('trails',paths?'Trails on':'Trails off');$('trails').setAttribute('aria-pressed',paths);scene()};
$('export').onclick=()=>{
  let text=current.x.map((f,i)=>'3\n'+current.m.group+' #'+current.m.number+'   '+current.time[i]+' fs   angstrom, '+(current.exportNote||'rounded display sample')+'\n'+f.map((p,k)=>current.atoms[k][0]+' '+p.join(' ')).join('\n')).join('\n')+'\n';
  let a=document.createElement('a');a.download=current.m.group+'_'+current.m.number+'_'+current.m.dt_fs+'.xyz';a.href=URL.createObjectURL(new Blob([text],{type:'text/plain'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
};
