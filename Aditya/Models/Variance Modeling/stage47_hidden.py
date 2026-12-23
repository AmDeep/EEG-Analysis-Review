"""Healthy laser cohorts only. Run locally from response_analysis."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import stage45_reference as r

OUT=Path("stage47_hidden")
base=r.stage43.base
ID=r.ID
sites=["C3","Cz","C4","F3","Fz","F4"]
order=[r.CHANNELS.index(c) for c in sites]+[i for i,c in enumerate(r.CHANNELS) if c not in sites]

def features(x):
    x=x[:,order]
    x=x-x[:,6:].mean(1,keepdims=True)
    p=abs(np.fft.rfft(r.center(x)*np.hanning(125),axis=-1))**2
    return np.log(np.stack([x.std(-1)]+[np.sqrt(p[:,:,a:b].sum(-1)) for a,b in [(2,4),(4,7),(7,15)]],1).clip(1e-10))

def extract(name):
    d=base.zhao() if name=="Zhao" else base.training_data(name).assign(dataset=name)
    x=np.full((len(d),2,4,28),np.nan)
    for person,ix,v in r.stream(r.PATHS[name],d):
        x[ix]=np.stack(list(map(features,r.windows(v))),1)
    assert np.isfinite(x).all()
    d=d[[ID,"dataset","epoch","rating",base.DOSE,"context","period"]].copy()
    d["late"]=d.groupby(ID).cumcount()>=d.groupby(ID).epoch.transform("size")//2
    return d,x

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        for name in r.PATHS:
            d,x=extract(name)
            d.to_csv(OUT/(name+".local.csv"),index=False)
            np.save(OUT/(name+".local.npy"),x)
            print(name,d[ID].nunique(),len(d),flush=True)
