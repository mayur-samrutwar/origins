'use strict';
// Drive the shipping worker and browser queue through Node worker_threads.
// Build the local worker from this checkout with build_site.py first.
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads');
if(!isMainThread){
  global.self={postMessage:payload=>parentPort.postMessage(payload)};
  require(workerData);
  parentPort.on('message',data=>self.onmessage({data}));
}else{
  const fs=require('node:fs'),path=require('node:path'),{parseArgs}=require('node:util');
  const {ensemble,csvReport,interval}=require('./web/ensemble');
  const {values,positionals}=parseArgs({allowPositionals:true,options:{
    count:{type:'string',default:'256'},seed:{type:'string',default:'20261218'},
    workers:{type:'string',default:'4'},pulse:{type:'string',default:'0'},
    levels:{type:'boolean'},horizon:{type:'string',default:'1200'}
  }});
  if(positionals.length!==2)throw Error('Specify a locally built worker.js and a new output CSV path.');
  const [file,out]=positionals.map(f=>path.resolve(f));
  if(fs.existsSync(out))throw Error('Choose a new CSV path.');
  if(!fs.existsSync(file))throw Error('Build the local worker.js with build_site.py first.');
  function integer(key,low,high){
    const n=Number(values[key]);
    if(!Number.isInteger(n)||n<low||n>high)throw Error('Invalid '+key);
    return n;
  }
  const config={count:integer('count',1,65536),seed:integer('seed',0,4294967295),
    workers:integer('workers',1,8),pulse:integer('pulse',0,2),levels:!!values.levels,horizon:integer('horizon',1200,5000)};
  if(![0,2].includes(config.pulse)||![1200,5000].includes(config.horizon))throw Error('Invalid pulse or horizon.');
  function adapter(){
    const w=new Worker(__filename,{workerData:file});
    const port={terminate:()=>w.terminate(),postMessage:msg=>w.postMessage(msg)};
    w.on('message',data=>port.onmessage({data}));
    w.on('error',e=>{console.error(e.message);port.onerror()});
    w.on('messageerror',()=>port.onmessageerror());
    return port;
  }
  const job=ensemble(config,adapter,run=>{
    if(run.state==='running'){
      if(run.done%4096===0)console.error(run.done,'/',config.count);
      return;
    }
    const complete=run.state==='complete';
    const report={config,solver:run.solver,done:run.done,counts:run.counts,status:run.state,
      seconds:run.elapsed,CI95:complete?interval(run.counts.exchange,run.done):null};
    if(!complete){console.error(run.note||run.state);process.exitCode=1}
    if(run.done)fs.writeFileSync(out,csvReport(run),{flag:'wx'});
    console.log(JSON.stringify(report,null,2));
  });
  process.once('SIGINT',()=>job.stop());
}
