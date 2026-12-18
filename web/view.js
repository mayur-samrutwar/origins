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
$('case').onchange=()=>choose();$('step').onchange=()=>choose(false);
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
