"""Does a stimulus-aware model or beta proxy transfer to the other study?"""
from stage47_check import read,fit,ci,KFold,threadpool_limits,r,OUT,np,pd

def run(name,train,test):
    t,u,tx,ti,tj,ty=train[:6]
    e,l,x,i,j,y=test[:6]
    for mode in ["direct","beta_pre","beta_post","sd_post","multiband_post"]:
        def controls(v):
            if mode=="multiband_post": return v[:,:,6:].reshape(len(v),-1)
            return v[:,3 if mode.startswith("beta") else 0,6:]
        def estimate(learn,apply,V):
            if mode=="direct": return V[:,0,1]
            model=fit(controls(t if mode=="beta_pre" else u[:,1])[learn],t[learn,0,1])
            return model(controls(apply))
        tr=np.zeros(len(t))
        for a,b in KFold(5,shuffle=True,random_state=47).split(t):
            tr[b]=estimate(a,u[b,1],t[b])
        baseline=estimate(np.arange(len(t)),l[:,1],e)
        target=e[:,0,1]
        def feature(X,I,B,J): return (X[J,1,0,1]-B[I[J]])[:,None]
        pred=fit(feature(tx,ti,tr,tj),ty[tj])(feature(x,i,baseline,j))
        def person(v): return pd.Series(v).groupby(i[j]).mean()
        err=person(abs(pred-y[j]))
        delta=person(abs(ty[tj].mean()-y[j]))-err
        rows.append([name,mode,np.corrcoef(target,baseline)[0,1],100*np.median(abs(np.expm1(baseline-target))),
            err.mean(),delta.mean(),*ci(delta),person(pred-y[j]).var()])
if __name__=="__main__":
    rows=[]
    with threadpool_limits(1):
        z,t=map(read,r.PATHS)
        run("Zhao",t,z)
        run("Tiemann",z,t)
    f=pd.DataFrame(rows,columns="test method r error_pct mae gain_vs_mean low high bias_variance".split())
    f.to_csv(OUT/"transfer.csv",index=False,float_format="%.6f")
    print(f.round(4).to_string(index=False))
