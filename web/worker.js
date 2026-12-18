// MODEL and INPUTS are included at build time. Only the initial coordinates,
// velocities and incident distribution are supplied, never final positions.
const engine=collisionEngine(MODEL);
self.onmessage=({data})=>{
  try{
    const initial=data.trial==='random'?sample(INPUTS,data.seed):INPUTS.states[data.trial];
    const state=engine.adjust(initial,data.energy??initial.energy,data.b??initial.b,data.spin??initial.spin);
    self.postMessage({state,...engine.run(state)});
  }catch(error){
    self.postMessage({error:error.message});
  }
};
