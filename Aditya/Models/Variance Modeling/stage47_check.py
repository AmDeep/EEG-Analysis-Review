"""Within-cohort sensitivity and short direct calibration."""
from stage47_evaluate import *
from sklearn.model_selection import KFold

def check(name):
    e,l,x,i,j,y,a,b,g,dose,late=read(name)
    early=x[~late,0,0,1]
    for k in [1,3,5,10]:
        v=pd.Series(early).groupby(i[~late]).head(k)
        z=v.groupby(i[~late][v.index]).mean().values
        keep=np.bincount(i[~late])>=k
        rows.append([name,"direct"+str(k),keep.sum(),np.corrcoef(z[keep],l[keep,0,0,1])[0,1],
            np.median(abs(np.expm1(z[keep]-l[keep,0,0,1])))*100,np.nan,np.nan])
    for band,label in enumerate(["SD","theta","alpha","beta"]):
        for mode in ["average","quiet","adjust"]:
            pred=np.zeros((len(e),2))
            for tr,te in KFold(5,shuffle=True,random_state=47).split(e):
                model=fit(e[tr,band,6:],e[tr,band,1])
                for h in range(2):
                    if mode=="quiet":
                        v=pd.Series(model(x[late,h,band,6:])).groupby(i[late]).quantile(.25).values
                        offset=(pd.Series(model(x[~late,0,band,6:])).groupby(i[~late]).quantile(.25).values-e[:,band,1])[tr].mean()
                        pred[te,h]=v[te]-offset
                    elif mode=="adjust" and h:
                        pred[te,h]=fit(l[tr,h,band,6:],e[tr,band,1])(l[te,h,band,6:])
                    else:
                        pred[te,h]=model(l[te,h,band,6:])
            z=pred[:,1]
            err=abs(np.expm1(z-e[:,band,1]))*100
            drift=100*np.expm1(z-pred[:,0])
            rows.append([name,label+"_"+mode,len(z),np.corrcoef(z,e[:,band,1])[0,1],np.median(err),np.median(drift),np.mean((err<=5)&(abs(drift)<=5))])
if __name__=="__main__":
    rows=[]
    with threadpool_limits(1):
        for n in r.PATHS: check(n)
    f=pd.DataFrame(rows,columns="test method people r error_pct drift_pct joint5".split())
    f.to_csv(OUT/"sensitivity.csv",index=False,float_format="%.6f")
    print(f.round(3).to_string(index=False))
