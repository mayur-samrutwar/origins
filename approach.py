"""Generate a fixed sample of geometries. No refitting from post-run single points."""
from summary import *
from batch import draw,integrate,evaluate,save,table
def main():
    root=A/'approach'
    root.mkdir(exist_ok=True)
    runs=by(A/'benchmarks/1200.csv')
    first=obj(A/'benchmarks/1200.json')['matched_indices'][0]
    E=float(runs[first]['incoming_eV'])
    second=min((i for i,r in runs.items() if r['surface']=='NO2_2Ap_fast' and r['resolved']=='True' and r['exchange']=='False'
              and abs(float(r['incoming_eV'])-E)<.05),key=lambda i:float(runs[i]['cross_min_A']))
    records=[]
    for i in [first,second]:
        m,x,v=draw('shock_N_O2',i,dict(cdf=[1.],T=[1200.],location=[0.]))
        assert m['surface'].startswith('NO2_2Ap')
        xyz,vel,e=integrate('NO2_2Ap_fast',x,v,.05,5000.)
        r=np.min(np.linalg.norm(xyz[:,:2]-xyz[:,2:3],axis=2),axis=1)
        ids=[0]+[int(np.flatnonzero(r<=q)[0]) for q in [2.5,2.1,1.9]]
        ids.append(int(np.flatnonzero(r<=1.55)[0]) if i==first else int(np.argmin(r)))
        for j,k in enumerate(ids):
            x=xyz[k]
            q=dict(index=i,point=j,time_fs=k*.05,nearest_NO_A=r[k],OO_A=np.linalg.norm(x[0]-x[1]),
                   poly_eV=e[k,0],nn_eV=evaluate('NO2_2Ap_fixed_nn',x)[0],
                   xyz_A=x.tolist(),incoming_eV=m['incoming_eV'],exchange=i==first)
            save(root/f'{i}_{j}.json',q);records.append(q)
    table(root/'geometry.csv',records)
if __name__=='__main__':main()
