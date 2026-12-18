import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
from origins.shock import *
from origins.common import table,save,distribution
from scipy.constants import Boltzmann,atomic_mass

def crossing(rows,atom,diatom):
    t=np.array([q['time_s'] for q in rows])
    T=np.array([q['T_K'] for q in rows]);rho=np.array([q['density_kg_m3'] for q in rows])
    p=np.array([q['bar'] for q in rows])*1e5
    n=p/(Boltzmann*T)
    g=gas_model()
    m1,m2=[g.molecular_weights[g.species_index(name)]*atomic_mass for name in [atom,diatom]]
    mu=m1*m2/(m1+m2)
    rate=np.sqrt(8*Boltzmann*T/(np.pi*mu))*np.pi*(6.e-10)**2*n**2/rho
    for species in [atom,diatom]:rate*=np.maximum(0.,[q[species] for q in rows])
    widths=np.diff(t)
    trap=np.r_[0.,widths]/2+np.r_[widths,0.]/2
    return distribution(rate*trap,T,t)
def main():
    meta,rows=evolve(1000.,.0055,rtol=2e-10,atol=1e-24)
    save('evidence/flash/primary.json',meta)
    table('evidence/flash/primary.csv',rows)
    for a,b in [('N','O2'),('O','N2')]:
        dist=crossing(rows,a,b)
        save(f'evidence/inputs/shock_{a}_{b}.json',dist)
        print(a,b,'encounters/kg',dist['total'],'weighted mean K',np.dot(np.diff([0]+dist['cdf']),dist['T']))
    print(meta)
if __name__=='__main__':main()
