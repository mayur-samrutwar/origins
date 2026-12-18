"""Chain rule for a prescribed-pressure neutral gas using Cantera concentration derivatives."""
import numpy as np

def derivative(gas,dp):
    T=gas.T
    P=gas.P
    rho=gas.density
    cp=gas.cp_mass
    W=gas.molecular_weights
    Y=gas.Y
    mw=gas.mean_molecular_weight
    c=gas.concentrations
    rate=gas.net_production_rates
    h=gas.partial_molar_enthalpies
    cps=gas.partial_molar_cp
    dwdc=gas.net_production_rates_ddCi
    dwdT=gas.net_production_rates_ddT-dwdc@c/T
    dwdY=dwdc@(np.diag(rho/W)-np.outer(c,mw/W))
    # NASA heat capacities are piecewise, so avoid crossing a polynomial knot.
    eps=1.e-5
    gas.TP=T+eps,P
    dcp=(gas.cp_mass-cp)/eps
    gas.TP=T,P
    n=len(W)
    out=np.zeros((n+2,n+2))
    out[1:-1,0]=W/rho*(dwdT+rate/T)
    out[1:-1,1:-1]=(W/rho)[:,None]*(dwdY+np.outer(rate,mw/W))
    out[-1,0]=dp/(rho*T)
    out[-1,1:-1]=dp/rho*mw/W
    f=(dp-h@rate)/(rho*cp)
    out[0,0]=-(cps@rate+h@dwdT)/(rho*cp)+f*(1/T-dcp/cp)
    out[0,1:-1]=-h@dwdY/(rho*cp)+f*(mw/W-cps/(W*cp))
    return out
