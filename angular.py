"""Reference angular and composition sensitivity. Same incident flux and spectral grid."""
from sunlight import *
from origins.solar import spectral
import time
def run():
    rows=[]
    for profile,n in [('archive',0),('no_ozone',0),('no_oxygen',0),('archive',1),('archive',2),('archive',4),('archive',6),('no_ozone',4),('no_oxygen',4)]:
        t=time.perf_counter()
        r,d,l,s=calculate(directions=n,profile=profile)
        save(f'evidence/sun/{profile}_{n}.json',r)
        row=dict(profile=profile,method='ordinates' if n else 'two stream',diffuse_streams=2*max(n,1),
           ground_UV=r['ground_direct_200_300']+r['ground_diffuse_200_300'],thermal_O=r['primary_ground_O']+r['quench_to_O'],
           primary_OH=r['primary_OH'],secondary_OH=r['OH_from_water_O1D'],closure=r['max_photon_residual'],wall_s=time.perf_counter()-t)
        rows.append(row)
        print(row,flush=True)
        if profile=='archive' and n==6:
            table('evidence/sun/ordinates_layers.csv',l)
            np.savetxt('evidence/sun/ordinates_photons.csv',s,delimiter=',',header='nm,top,direct_ground,diffuse_ground,escaped,absorbed',comments='')
        table('evidence/sun/angular.csv',rows)
        spectral.cache_clear()
if __name__=='__main__':run()
