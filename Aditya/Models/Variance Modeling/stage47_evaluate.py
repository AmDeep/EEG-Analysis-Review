"""Run after stage47_hidden.py. All training is in the opposite cohort."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from stage47_hidden import OUT,ID,base,sites,order,r

def read(n):
    d=pd.read_csv(OUT/(n+".local.csv"))
    x=np.load(OUT/(n+".local.npy"))
    ix,people=pd.factorize(d[ID])
    late=d.late.values
    def avg(a,m):
        return pd.DataFrame(a[m].reshape(m.sum(),-1)).groupby(ix[m]).mean().reindex(range(len(people))).values.reshape(-1,*a.shape[1:])
    early=avg(x[:,0],~late)
    zero=(~late)&(d.rating.values==0)
    proxy=avg(x[:,1]-x[:,0],zero)
    j=d[late & d.rating.notna()].copy()
    keys=[ID,"context","period",base.DOSE]
    j["pair"]=j.groupby(keys).cumcount()//2
    pairs=j.reset_index().groupby(keys+["pair"])["index"].agg(["first","last","size"])
    a,b=pairs.loc[pairs["size"]==2,["first","last"]].values.T
    return early,avg(x,late),x,ix,j.index.values,d.rating.values,a,b,proxy,d[base.DOSE].values,late

def fit(x,y):
    mu=x.mean(0)
    sd=x.std(0).clip(.001)
    model=Ridge(alpha=.1*len(x)).fit((x-mu)/sd,y)
    return lambda z:model.predict((z-mu)/sd)

def ci(v):
    v=np.array(v)
    rng=np.random.default_rng(47)
    return np.quantile(rng.choice(v,(3000,len(v))).mean(1),[.025,.975])

recovery=[]
scores=[]
gain=[]
def evaluate(name,train,test):
    t,u,tx,ti,tj,ty,_,_,tg,_,_=train
    e,l,x,i,j,y,a,b,g,dose,late=test
    for band,label in enumerate(["SD","theta","alpha","beta"]):
        for layout in ["all","outer","calibrated"]:
            cols=[k for k in range(6,28) if layout!="outer" or not r.CHANNELS[order[k]].startswith(("FC","CP"))]
            model=fit(t[:,band,cols],t[:,band,:6])
            def predict(z):
                return model(z[:,band,cols])
            pre=predict(l[:,0])
            post=predict(l[:,1])
            if layout=="calibrated":
                # Alternative learns the average stimulus shift from training EEG only.
                shift=(predict(u[:,1])-predict(u[:,0])).mean(0)
                post-=shift
            actual=e[:,band,:6]
            q=predict(x[:,1])-predict(x[:,0])
            h=pd.DataFrame(q[late]).groupby([i[late],dose[late]]).mean()
            diff=h.groupby(level=0).last()-h.groupby(level=0).first()
            for method,z in [("post",post),("pre",pre),("repeat",l[:,0,band,:6])]:
                if layout!="all" and method!="post": continue
                for k,site in enumerate(sites):
                    truth=actual[:,k]
                    err=z[:,k]-truth
                    drift=post[:,k]-pre[:,k]
                    pct=lambda v:100*np.expm1(v)
                    reference=t[:,band,k].mean()
                    recovery.append([name,label,layout,method,site,len(e),np.corrcoef(truth,z[:,k])[0,1],
                        np.median(abs(pct(err))),np.median(pct(err)),1-np.mean(err**2)/np.mean((truth-reference)**2),
                        np.median(pct(drift)),np.mean((abs(pct(err))<=5)&(abs(pct(drift))<=5)),
                        np.mean(pct(diff.values[:,k]))] if method=="post" else
                        [name,label,layout,method,site,len(e),np.corrcoef(truth,z[:,k])[0,1],np.median(abs(pct(err))),np.median(pct(err)),1-np.mean(err**2)/np.mean((truth-reference)**2),np.nan,np.nan,np.nan])
            if layout=="calibrated": continue
            def variants(E,L,X,I):
                raw=X[:,1,band,:6]
                return dict(raw=raw,mean=np.zeros_like(raw),personal=raw-E[I,band,:6],spatial=raw-predict(L[:,1])[I],
                    instant=raw-predict(X[:,1]),paired=raw-X[:,0,band,:6])
            tr=variants(t,u,tx,ti)
            te=variants(e,l,x,i)
            for region,sl in [("central",slice(3)),("frontal",slice(3,6)),("Cz",slice(1,2))]:
                for m in tr:
                    if layout=="outer" and m not in ["raw","instant","spatial"]: continue
                    def scalar(v): return v[:,sl].mean(1,keepdims=True)
                    pred=fit(scalar(tr[m])[tj],ty[tj])(scalar(te[m]))
                    def means(v,idx): return pd.Series(v).groupby(i[idx]).mean()
                    mae=means(abs(pred[j]-y[j]),j)
                    bias=means(pred[j]-y[j],j)
                    acc=means(.5+.5*np.sign(pred[b]-pred[a])*np.sign(y[b]-y[a]),a)
                    if m=="raw":
                        ref=mae
                        if layout=="outer": continue
                    delta=ref-mae
                    scores.append([name,label,layout,region,m,len(mae),mae.mean(),bias.var(),delta.mean(),*ci(delta),len(a),acc.mean()])
                if layout=="all" and label=="SD":
                    # Zero-rated laser response as an exploratory gain covariate.
                    A=scalar(tr["personal"])
                    B=scalar(te["personal"])
                    G=scalar(tg[:,band,:6])[ti]
                    H=scalar(g[:,band,:6])[i]
                    p=tj[np.isfinite(G[tj,0])]
                    w=j[np.isfinite(H[j,0])]
                    for mode,V,W in [("alone",A,B),("gain",np.hstack([A,G,A*G]),np.hstack([B,H,B*H]))]:
                        err=abs(fit(V[p],ty[p])(W[w])-y[w])
                        gain.append([name,region,mode,len(set(ti[p])),len(set(i[w])),means(err,w).mean()])

if __name__=="__main__":
    with threadpool_limits(1):
        z,t=map(read,r.PATHS)
        evaluate("Zhao",t,z)
        evaluate("Tiemann",z,t)
        for key,rows,cols in [
            ("recovery",recovery,"test band layout source site people r median_abs_pct bias_pct mse_reduction drift_pct joint5 high_low_pct"),
            ("ratings",scores,"test band layout region method people mae bias_variance improvement low high pairs direction"),
            ("gain",gain,"test region mode train_people test_people mae")]:
            f=pd.DataFrame(rows,columns=cols.split())
            f.to_csv(OUT/(key+".csv"),index=False,float_format="%.6f")
            if key=="recovery": print(f.query("band=='SD' and site=='Cz'").round(3).to_string(index=False))
            elif key=="ratings": print(f.query("band=='SD' and region=='Cz'").round(4).to_string(index=False))
            else: print(f.round(3).to_string(index=False))
