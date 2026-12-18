from flash import *
from concurrent.futures import ProcessPoolExecutor
def case(cfg):
    us,E,r=cfg
    params=dict(width_us=us,energy_J_m=E,radius_mm=r)
    try:
        m,seq=evolve(E,r/1000.,pulse_s=us*1.e-6,method="Radau",rtol=2e-8,atol=1e-19,analytic=True,max_calls=16000)
    except (RuntimeError,ValueError) as exc:
        return {**params,'reason':str(exc)}
    print(us,E,r,m['nfev'],flush=True)
    if r==5.5 and E==1000.:
        table('evidence/pulses/trace_'+str(us)+'.csv',seq)
    final=seq[-1]
    return dict(**params,arrival_us=m['arrival_s']*1.e6,delivered=m.get('deposited_at_arrival',1.),
        peak_K=m['T_K'],Mach=m['Mach'],bar=m['p_Pa']*1e-5,duration_us=m['duration_s']*1e6,
        final_K=final['T_K'],NO=final['NO'],CO=final['CO'],O2=final['O2'],N_peak=max(q['N'] for q in seq),
        O_peak=max(q['O'] for q in seq),energy_error_J_kg=m['max_energy_error_J_kg'],element_error=m['max_element_error'])
def main():
    jobs=[(u,E,r) for E,r in [(1000.,5.5),(1000.,6.),(1000.,8.),(3000.,10.),(3000.,12.),(1.e4,17.),(1.e4,20.)] for u in [0.,1.,2.,5.,10.,20.,50.]]
    with ProcessPoolExecutor(4) as p:out=list(p.map(case,jobs))
    ok=[r for r in out if 'reason' not in r]
    table('evidence/pulses/grid.csv',ok)
    save('evidence/pulses/excluded.json',[r for r in out if 'reason' in r])
    print(len(ok),[(r['width_us'],r['peak_K'],r['NO']) for r in ok[:7]])
if __name__=='__main__':main()
