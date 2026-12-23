"""Held-out personalized reference selection and local spatial filters."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import stage45_reference as r

LOCAL = {"Cz":["FC1","FC2","CP1","CP2","C3","C4","Fz","Pz"],
         "C3":["FC1","FC5","CP1","CP5","T7","Cz","F3","P3"],
         "C4":["FC2","FC6","CP2","CP6","T8","Cz","F4","P4"]}


def references(train,target):
    t=r.CHANNELS.index(target)
    pre,post=map(r.center,r.windows(train))
    correlation=np.median(r.corr(pre,pre[:,t:t+1]),axis=0)
    correlation[t]=-np.inf
    shift=np.median(np.log(post.std(-1)/pre.std(-1)),axis=0)
    rms=post.mean(0).std(-1)/pre.std(-1).mean(0)
    covariance=(pre*pre[:,t:t+1]).sum(axis=(0,2))
    correlation[covariance<=0]=-np.inf
    assert np.isfinite(correlation).any()
    choices={"match":correlation.argmax(),
             "stability":(correlation-abs(shift)-.5*rms).argmax()}
    result={}
    for label,k in choices.items():
        weights=np.zeros(len(r.CHANNELS))
        weights[k]=np.clip((pre[:,k]*pre[:,t]).sum()/(pre[:,k]**2).sum(),0,2)
        result[label]=weights
    ix=[r.CHANNELS.index(c) for c in LOCAL[target]]
    x=pre[:,ix].transpose(0,2,1).reshape(-1,len(ix))
    y=pre[:,t].ravel()
    gram=x.T@x/len(x)
    ridge=np.eye(len(ix))*.1*np.trace(gram)/len(ix)
    response=post[:,ix].mean(0)
    for label,penalty in [("local",0),("protected",10)]:
        w=np.zeros(len(r.CHANNELS))
        w[ix]=np.linalg.solve(gram+ridge+penalty*(response@response.T)/response.shape[1],x.T@y/len(x))
        result[label]=w
    # Penalize directions with increased post-event power in training.
    z=post[:,ix].transpose(0,2,1).reshape(-1,len(ix))
    val,vec=np.linalg.eigh(z.T@z/len(z)-gram)
    increase=(vec*val.clip(min=0))@vec.T
    for label,scale in [("constrained",3),("strict",15)]:
        w=np.zeros(len(r.CHANNELS))
        w[ix]=np.linalg.solve(gram+ridge+scale*(increase+response@response.T/response.shape[1]),x.T@y/len(x))
        result[label]=w
    return result


def evaluate(x,target,i,j,rating):
    split=len(x)//2
    t=r.CHANNELS.index(target)
    models=references(x[:split],target)
    weights=np.stack(list(models.values()))
    assert np.all(weights[:,t]==0)
    ref=np.einsum("nct,kc->nkt",x[split:],weights)
    central=x[split:,t:t+1]
    before,after=r.windows(np.concatenate([central,ref],axis=1))
    match=np.median(r.corr(before,before[:,:1]),axis=0)
    shift=np.median(np.log(after.std(-1)/before.std(-1)),axis=0)
    scaled=r.center(after)/before.std(-1).mean(0).clip(min=1e-12)[None,:,None]
    energy=((scaled.sum(0)**2-(scaled*scaled).sum(0)).mean(-1))/(len(scaled)*(len(scaled)-1))
    residual=np.concatenate([central,central-ref],axis=1)
    sd,amp=r.direction(residual,rating[split:],i-split,j-split)
    pre,post=r.windows(residual)
    ratio=np.median(pre.std(-1)/pre[:,:1].std(-1),axis=0)
    return [dict(model=model,match=match[k],shift=shift[k],energy=energy[k],target_energy=energy[0],
                 pre_ratio=ratio[k],sd=sd[k],amp=amp[k],sd_gain=sd[k]-sd[0],amp_gain=amp[k]-amp[0],
                 meets=(match[k]>=.6 and abs(np.expm1(shift[k]))<=.05))
            for k,model in enumerate(["original",*models])]


def main():
    rows=[]
    r.OUT.mkdir(exist_ok=True)
    for cohort,path in r.PATHS.items():
        d=r.stage43.base.zhao() if cohort=="Zhao" else r.stage43.base.training_data(cohort).assign(dataset=cohort)
        d=d.reset_index(drop=True)
        pairs,first,last=r.stage43.matched(d)
        lookup=pairs.groupby(r.ID).indices
        for person,ix,stored in r.stream(path,d):
            if person not in lookup or len(ix)<16:
                continue
            idx=lookup[person]
            i,j=np.searchsorted(ix,first[idx]),np.searchsorted(ix,last[idx])
            keep=i>=len(ix)//2
            if not keep.any():
                continue
            x=stored-stored.mean(axis=1,keepdims=True)
            for target in r.CENTRAL:
                for row in evaluate(x,target,i[keep],j[keep],d.rating.values[ix]):
                    rows.append(dict(cohort=cohort,target=target,pairs=keep.sum(),**row))
    results=[]
    for (cohort,target,model),g in pd.DataFrame(rows).groupby(["cohort","target","model"]):
        weights=np.random.default_rng(46).multinomial(len(g),np.full(len(g),1/len(g)),size=3000)/len(g)
        row=dict(cohort=cohort,target=target,model=model,people=len(g),pairs=g.pairs.sum(),
                 match=g.match.mean(),sd_pct=100*np.expm1(g["shift"].mean()),
                 evoked_ratio=np.sqrt(max(0,g.energy.mean())/g.target_energy.mean()),
                 pre_ratio=g.pre_ratio.mean(),individual_match=g.meets.mean(),sd=g.sd.mean(),amp=g.amp.mean())
        for metric in ["sd_gain","amp_gain"]:
            lo,hi=np.percentile(weights@g[metric].values,[2.5,97.5])
            row.update({metric:g[metric].mean(),metric+"_lo":lo,metric+"_hi":hi})
        results.append(row)
    table=pd.DataFrame(results)
    assert np.isfinite(table.select_dtypes("number")).all().all()
    table.to_csv(r.OUT/"personalized.csv",index=False)
    print(table.query("target=='Cz'").round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(1):
        main()
