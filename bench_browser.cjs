'use strict';
// Run the exact site's arithmetic without a graphical browser. CPU timings
// include thread start, JIT, scheduling and summarization. No network or UI.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads');
const hash=x=>crypto.createHash('sha256').update(JSON.stringify(x)).digest('hex');
const seed=20261218;
if(!isMainThread){
  const {engine,sample,INPUTS,batchRow}=require(workerData.file);
  parentPort.on('message',({start,end,config})=>{
    const rows=[];
    for(let i=start;i<end;i++){
      if(config.study)rows.push(batchRow(config,i));
      else{
        const state=sample(INPUTS,seed+i);
        const {m,coarse,result}=engine.run(state,!config.summary);
        // Compare every endpoint field on both grids, including drift and contact history.
        rows.push({result,digest:hash([result,m,coarse]),steps:Math.round(m.elapsed_fs/.025+coarse.elapsed_fs/.05)+2});
      }
    }
    parentPort.postMessage({start,rows});
  });
}else{
  const [, ,mode,dest,folder,workersArg,countArg,baseline]=process.argv;
  const count=Number(countArg),workers=Number(workersArg);
  const file=version=>path.join(folder,version+'.cjs');
  const {SOLVER_ID}=require(file('current'));
  const info={node:process.version,arch:process.arch,platform:process.platform,solver:SOLVER_ID,seed,count,workers};
  const write=(name,data)=>fs.writeFileSync(path.join(dest,name),JSON.stringify(data,null,2)+'\n');
  async function run(version,n,config){
    const started=performance.now();
    const rows=new Array(count);
    let next=0;
    const pool=Array.from({length:n},()=>new Worker(__filename,{workerData:{file:file(version)}}));
    try{
      await Promise.all(pool.map(w=>new Promise((resolve,reject)=>{
        function dispatch(){
          if(next>=count){resolve();return}
          const start=next;next=Math.min(next+8,count);
          w.postMessage({start,end:next,config});
        }
        w.on('error',reject);
        w.on('message',msg=>{msg.rows.forEach((row,j)=>rows[msg.start+j]=row);dispatch()});
        dispatch();
      })));
    }finally{await Promise.all(pool.map(w=>w.terminate()))}
    const seconds=(performance.now()-started)/1000;
    const outcomes={};
    for(const r of rows)outcomes[r.result]=(outcomes[r.result]||0)+1;
    const record={seconds,outcomes,digest:hash(rows)};
    console.log(version,n,config,seconds.toFixed(3),outcomes,record.digest.slice(0,14));
    return {record,rows};
  }
  async function speed(){
    const jobs=[['original','old',1,false],['compiled','current',1,false],['batch','current',workers,true]];
    const report={...info,baseline,times_s:{original:[],compiled:[],batch:[]}};
    for(let pass=0;pass<3;pass++){
      for(let j=0;j<3;j++){
        const [name,version,n,summary]=jobs[(j+pass)%3];
        const {record,rows}=await run(version,n,{summary});
        if(report.digest && report.digest!==record.digest)throw Error('Results differ');
        report.times_s[name].push(record.seconds);
        report.digest=record.digest;report.outcomes=record.outcomes;
        report.integration_force_calls=rows.reduce((v,r)=>v+r.steps,0);
      }
    }
    report.median_s={};
    for(const [k,ts] of Object.entries(report.times_s))report.median_s[k]=ts.slice().sort((a,b)=>a-b)[1];
    write('speed.json',report);
  }
  async function paired(){
    const report={...info,runs:[]};
    // All comparisons share draw indices. Never redraw an unresolved case.
    for(const [pulse,levels,horizon] of [[0,false,1200],[0,false,5000],[2,false,5000],[2,true,5000]]){
      const config={study:true,seed,pulse,levels,horizon};
      const {record,rows}=await run('current',workers,config);
      const key=[pulse,Number(levels),horizon].join('_');
      const fields=[...new Set(rows.flatMap(Object.keys))];
      const csv=[fields.join(','),...rows.map(row=>fields.map(k=>row[k]??'').join(','))].join('\n')+'\n';
      fs.writeFileSync(path.join(dest,key+'.csv'),csv);
      report.runs.push({key,...config,...record});
      write('paired.json',report);
    }
  }
  (mode==='speed'?speed():paired()).catch(e=>{console.error(e);process.exitCode=1});
}
