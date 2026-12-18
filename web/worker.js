// MODEL and INPUTS are included at build time. Only the initial coordinates,
// velocities and incident distribution are supplied, never final positions.
const engine=collisionEngine(MODEL,compiledPolynomial);

function batchRow(config,index){
  const seed=(config.seed+index)>>>0;
  const state=sample(INPUTS,seed,config.pulse,config.levels);
  const row={index,seed,T_K:state.T,bar:state.bar,gas_time_s:state.time_s,spin:state.spin,
    energy_eV:state.energy,b_A:state.b,vibrational_level:state.level};
  try{
    // Both grids for every draw. Discard only the animation frames.
    const {result,coarse,m}=engine.run(state,false,config.horizon);
    row.result=result;
    for(const [prefix,d] of [['coarse',coarse],['fine',m]]){
      row[prefix+'_fs']=d.elapsed_fs;
      row[prefix+'_partner']=d.partner;
      row[prefix+'_contact_fs']=d.duration_fs;
      row[prefix+'_binding_eV']=d.internal_eV;
      row[prefix+'_drift_eV']=d.drift_eV;
      row[prefix+'_momentum_error']=d.momentum_error;
      row[prefix+'_outcome']=!d.quality?'drift':d.exchange?'exchange':d.departed?'departed':'unresolved';
    }
  }catch(error){
    row.result='error';
    row.error=error.message;
  }
  return row;
}

self.onmessage=({data})=>{
  try{
    if(data.mode==='batch'){
      const {config,start,count}=data;
      if(!Number.isInteger(start)||start<0||!Number.isInteger(count)||count<1||count>64)throw Error('Invalid block.');
      const rows=Array.from({length:count},(_,i)=>batchRow(config,start+i));
      self.postMessage({rows,solver:SOLVER_ID});
      return;
    }
    const initial=data.trial==='random'?sample(INPUTS,data.seed,data.pulse,data.levels):INPUTS.states[data.trial];
    const state=engine.adjust(initial,data.energy??initial.energy,data.b??initial.b,data.spin??initial.spin);
    self.postMessage({state,...engine.run(state,true,data.horizon),solver:SOLVER_ID});
  }catch(error){
    self.postMessage({error:error.message});
  }
};
