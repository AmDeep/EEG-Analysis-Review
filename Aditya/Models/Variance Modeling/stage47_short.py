"""Equal eligibility across calibration sizes, Cz only."""
from stage47_evaluate import read,fit,ci,threadpool_limits,r,OUT,np,pd

def inputs(data,k):
    e,l,x,i,j,y,_,_,_,_,late=data
    eligible=np.bincount(i[~late])>=10
    j=j[eligible[i[j]]]
    if k=="all": z=e[:,0,1]
    elif k=="spatial": z=l[:,1,0,6:]
    else:
        v=pd.Series(x[~late,0,0,1]).groupby(i[~late]).head(int(k))
        z=v.groupby(i[~late][v.index]).mean().values
    return x[j,1,0,1],i[j],y[j],z,e[:,0,1],eligible

def run(name,train,test):
    for k in ["1","3","5","10","all","spatial"]:
        a,b,c,d,t,ok=inputs(train,k)
        x,i,y,z,e,keep=inputs(test,k)
        if k=="spatial":
            model=fit(take_pre(train)[ok],t[ok])
            d,z=model(d),model(z)
        pred=fit((a-d[b])[:,None],c)((x-z[i])[:,None])
        err=pd.Series(abs(y-pred)).groupby(i).mean()
        delta=pd.Series(abs(y-c.mean())).groupby(i).mean()-err
        if k=="5": five=err
        rows.append([name,k,len(err),err.mean(),delta.mean(),*ci(delta)])
        if k=="spatial": print(name,"spatial minus five", (err-five).mean(),ci(err-five))

def take_pre(data):
    return data[0][:,0,6:]

if __name__=="__main__":
    rows=[]
    with threadpool_limits(1):
        z,t=map(read,r.PATHS)
        run("Zhao",t,z)
        run("Tiemann",z,t)
    f=pd.DataFrame(rows,columns="test calibration people mae gain_vs_mean low high".split())
    f.to_csv(OUT/"short.csv",index=False,float_format="%.6f")
    print(f.round(4).to_string(index=False))
