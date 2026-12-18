"""Fixed, optically thin flash parcel in the surface actinic field.
Photolysis rates carry the absorbed photon energy into the gas energy equation.
"""
from functools import lru_cache
from scipy.constants import h,c,Avogadro
import h5py,numpy as np
from .solar import spectral,transport,INPUT,MD
@lru_cache(None)
def channel_rates(angle=60.,albedo=.20):
    air,w,absorb,ray,photons,col,branches,err=spectral()
    mu=np.cos(np.deg2rad(angle))
    s=transport(absorb,ray,mu,albedo)
    # Integrated spectral bins, photons cm^-2 s^-1 from all directions.
    field=1e-4*photons*mu*(s['direct'][0]/mu+(s['down'][0]+s['up'][0])/MD)
    energy=h*c/(w*1.e-9)*Avogadro*1000 # J per kmol
    channel={k:v for k,(_,v) in branches.items() if not k.startswith(('O3 ','N2 '))}
    # These extra species need not be constituents of the prescribed column.
    for parent in ['NO','NO2','CO','H2']:
        with h5py.File(INPUT/'photo'/(parent+'.h5')) as f:
            xs=np.interp(w,f['wavelengths'][:],f['photodissociation'][:],left=0.,right=0.)
            y=f['photodissociation-qy']
            qy={name:np.interp(w,y['wavelengths'][:],y[name][:]) for name in y if name!='wavelengths'}
            for name,p in qy.items():channel[name]=xs*p/sum(qy.values())
    return {name:(float(val@field),float((val*field)@energy)) for name,val in channel.items()}

class Light:
    def __init__(self,gas,scale=1.,angle=60.,albedo=.2):
        rates=channel_rates(angle,albedo);n=gas.n_species
        self.loss=np.zeros((n,n))
        self.heat=np.zeros(n)
        self.excited=np.zeros(n)
        self.ix={name:gas.species_index(name) for name in ['O','OH','H2O','N2','CO2','O2','CO','H2','H','CH4','CH3','CH2OH']}
        for key,(j,hv) in rates.items():
            parent,products=key.split(' + hv => ')
            idx=gas.species_index(parent);self.loss[idx,idx]-=j
            self.heat[idx]+=hv
            for k in products.split(' + '):
                if k=='O1D':self.excited[idx]+=j
                else:self.loss[gas.species_index('CH2(S)' if k=='1CH2' else k),idx]+=j
        self.scale=scale
    def __call__(self,gas):
        cc=gas.concentrations
        rate=self.loss@cc
        T=gas.T
        i=self.ix
        # QSS competition for O(1D). Quenching creates O, reaction with water creates two OH.
        # The O(1D) steady-state approximation is diagnostic in the much hotter shock.
        quench=cc[i['N2']]*1.8e-11*np.exp(110/T)+cc[i['CO2']]*7.4e-11*np.exp(120/T)
        quench+=cc[i['O2']]*3.2e-11*np.exp(70/T)+cc[i['CO']]*4.7e-11*np.exp(60/T)
        quench+=1./(110.*Avogadro*1.e-3)
        w=cc[i['H2O']]*2.2e-10
        hydro=cc[i['H2']]*1.5e-10
        methane=cc[i['CH4']]*1.5e-10
        fact=(self.excited@cc)/(quench+w+hydro+methane)
        rate[i['O']]+=fact*quench
        rate[i['H2O']]-=fact*w
        rate[i['OH']]+=fact*(2*w+hydro+.8*methane)
        rate[i['H2']]-=fact*hydro
        rate[i['H']]+=fact*(hydro+.2*methane)
        rate[i['CH4']]-=fact*methane
        rate[i['CH3']]+=fact*.8*methane
        rate[i['CH2OH']]+=fact*.2*methane
        return self.scale*rate,self.scale*(self.heat@cc)
