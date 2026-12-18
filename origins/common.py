from pathlib import Path
import csv,json,hashlib
import numpy as np
def table(path,rows):
    p=Path(path)
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def save(path,obj):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else v))
def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def distribution(weight,temperature,location):
    w=np.asarray(weight,dtype=float)
    if not np.isfinite(w).all() or w.min()<0 or not w.sum()>0:raise ValueError('no physical incident flux')
    cdf=np.cumsum(w)
    return dict(T=list(temperature),location=list(location),cdf=list(cdf/cdf[-1]),total=float(w.sum()))
