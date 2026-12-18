"""Post-run duration check and time-quadrature audit on a common solution."""
from comparison import *
from refine import recompute
import csv
def check():
    folder=Path('evidence/refine')
    with (folder/'grid_0.025_5000.csv').open() as f: ext=list(csv.DictReader(f))
    with ProcessPoolExecutor(4) as pool:
        for dt in (.05,.0125):
            r=list(pool.map(recompute,[(int(t['number']),dt,5000.) for t in ext]))
            table(folder/f'grid_{dt}_5000.csv',r)
            print(dt,[(q['number'],q['exchange'],q['quality'],q['partner']) for q in r if q['exchange'] or not q['quality']],flush=True)
    m,seq=evolve(1000.,.0055,rtol=2e-10,atol=1e-24,samples=7681)
    grid=[]
    for step in [64,32,16,8,4,2,1]:
        rows=seq[::step]
        detail,r=audit(rows)
        proxy=crossing(rows,'N','O2')
        mean=float(np.dot(np.diff([0.]+proxy['cdf']),proxy['T']))
        grid.append(dict(nodes=len(rows),relative_NO_error=r['net_by_quadrature_per_kg']/r['endpoint_per_kg']-1,
                        crossing_mean_K=mean,**r))
    table(folder/'quadrature.csv',grid)
    table(folder/'NO_flux_7681.csv',detail)
    print(grid[-1])
if __name__=='__main__':check()
