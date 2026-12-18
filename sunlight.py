import os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from origins.solar import calculate
from origins.common import save,table
def main():
    for name,kw in [('sun',{}),('dark',dict(scale=0)),('direct',dict(streams=False,albedo=0)),('black',dict(albedo=0)),('overhead',dict(angle=0)),('slant',dict(angle=75))]:
        r,d,l,s=calculate(**kw)
        save('evidence/sun/'+name+'.json',r)
        print(name,r['max_photon_residual'],r['primary_ground_O'],r['OH_from_water_O1D'],r['peak_source_km'],flush=True)
        if name=='sun':
            table('evidence/sun/layers.csv',l)
            save('evidence/inputs/solar_O_N2.json',d)
            np.savetxt('evidence/sun/photons.csv',s,delimiter=',',header='nm,top,direct_ground,diffuse_ground,escaped,absorbed',comments='')
if __name__=='__main__':main()
