from sunlight import *
from origins.solar import spectral
def test():
    rows=[]
    for step in [.2,.1,.05,.025]:
        report,dist,layers,beam=calculate(bin_nm=step)
        x=report['dissociations_m2_s']
        row=dict(bin_nm=step,primary_O=report['primary_ground_O'],excited_O=report['excited_O1D'],
             UV_ground=report['ground_direct_200_300']+report['ground_diffuse_200_300'],
             OH_rate=report['primary_OH'],CO2_rate=sum(v for k,v in x.items() if k.startswith('CO2 ')),
             max_closure=report['max_photon_residual'])
        rows.append(row)
        spectral.cache_clear()
        print(row,flush=True)
    table('evidence/sun/resolution.csv',rows)
if __name__=='__main__':test()
