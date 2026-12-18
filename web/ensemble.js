'use strict';
// Each draw is addressed by (first seed + trial index) mod 2^32. The worker
// count and the order in which blocks arrive cannot change the sample.
const verdicts={
  exchange:'Bound NO',departed:'No exchange',unresolved:'Unresolved',
  conflict:'Time steps disagree',drift:'Conservation failed',error:'Calculation failed'
};
function interval(k,n){
  if(!n)return null;
  const z=1.95996398454,p=k/n,d=1+z*z/n,c=(p+z*z/(2*n))/d;
  const w=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;
  return [k?Math.max(0,c-w):0,k<n?Math.min(1,c+w):1];
}
function replayPath(cfg,seed){
  const q=new URLSearchParams({trial:'random',seed,pulse:cfg.pulse,levels:Number(cfg.levels),horizon:cfg.horizon});
  return '/projects/origins?'+q;
}
function csvReport(run){
  const {config,rows,solver,done}=run;
  const meta={solver,first_seed:config.seed,requested:config.count,finished:done,pulse_us:config.pulse,
    quantized_initial:Number(config.levels),horizon_fs:config.horizon,coarse_step_fs:.05,fine_step_fs:.025};
  const fields=new Set();
  for(const row of rows)if(row)for(const key of Object.keys(row))if(key!=='error')fields.add(key);
  const names=[...fields],prefix=Object.values(meta).join(',');
  const lines=[[...Object.keys(meta),...names].join(',')];
  for(const row of rows)if(row)lines.push(prefix+','+names.map(k=>row[k]??'').join(','));
  return lines.join('\r\n')+'\r\n';
}
function ensemble(config,makeWorker,update){
  const pool=[];
  const run={config,done:0,arrived:[],rows:new Array(config.count),solver:null,counts:{},started:performance.now(),
    state:'running',elapsed:0};
  for(const k of Object.keys(verdicts))run.counts[k]=0;
  let next=0;
  function finish(status,note=''){
    if(run.state!=='running')return;
    run.state=status;run.note=note;
    run.elapsed=(performance.now()-run.started)/1000;
    for(const w of pool)w.terminate();
    update(run);
  }
  function dispatch(w){
    if(next>=config.count)return;
    const start=next;
    // Short blocks keep load balanced for long-lived trajectories.
    const count=Math.min(config.count-next,config.count<256?1:4);
    next+=count;
    w.onmessage=({data})=>{
      if(run.state!=='running')return;
      if(data.error || !data.solver || (run.solver && data.solver!==run.solver)){
        finish('failed',data.error||'Workers loaded different solver versions. Reload before retrying.');return;
      }
      run.solver=data.solver;
      const valid=Array.isArray(data.rows) && data.rows.length===count && data.rows.every((row,i)=>
        row.index===start+i && row.seed===((config.seed+start+i)>>>0) &&
        !run.rows[row.index] && Object.hasOwn(verdicts,row.result));
      if(!valid){finish('failed','Incomplete or duplicate block.');return}
      for(const row of data.rows){
        run.rows[row.index]=row;run.arrived.push(row);run.counts[row.result]++;run.done++;
      }
      if(run.done===config.count){finish('complete');return}
      dispatch(w);
      update(run);
    };
    w.postMessage({mode:'batch',start,count,config});
  }
  try{
    for(let i=0;i<config.workers && next<config.count;i++){
      const w=makeWorker();
      pool.push(w);
      w.onerror=()=>finish('failed','A worker stopped. Try fewer workers.');
      w.onmessageerror=()=>finish('failed','Could not read a worker result.');
      dispatch(w);
    }
  }catch{finish('failed','Could not start the local workers.')}
  return {run,stop:()=>finish('stopped')};
}
if(typeof module!=='undefined')module.exports={interval,ensemble,csvReport,replayPath};
