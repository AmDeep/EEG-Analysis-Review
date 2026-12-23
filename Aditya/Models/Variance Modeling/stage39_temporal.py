"""Stage 39. Run python -B stage39_temporal.py after stage39_extract.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import stage38_clinical as h

OUT=Path("stage39_temporal")
V=["alpha_var","beta_var"]
T=["alpha_rough","beta_rough","alpha_drift","beta_drift","coupling"]
SETS={"control":[],"variance":V,"timing":T,"combined":V+T}


def summarize(w,seconds):
    rows=[]
    for key,d in w[(w.seconds==seconds)&(w.artifact_uv<=150)].groupby(["participant","visit"]):
        d=d.sort_values("start_s")
        x=d[h.BANDS].values
        t=d.start_s.values
        valid=np.diff(t)==seconds
        if len(t)<(8 if seconds==5 else 5) or valid.sum()<3:
            continue
        sd=x.std(axis=0,ddof=1)
        if min(sd)<=0:
            continue
        z=(x-x.mean(0))/sd
        rough=np.mean(np.diff(z,axis=0)[valid]**2,axis=0)
        drift=((t-t.mean())/t.std())@z/len(t)
        rows.append(dict(participant=key[0],visit=key[1],windows=len(d),
            **dict(zip(V+T,[*np.log(sd**2),*rough,*drift,np.corrcoef(z.T)[0,1]]))))
    return pd.DataFrame(rows).set_index(["participant","visit"])


def predict(train,test,cols):
    if not cols:
        return np.repeat(train.actual.mean(),len(test))
    fit=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(train[cols],train.actual)
    return fit.predict(test[cols]).clip(0,10)


def assess(train,test,task,sec,prior=False,loo=False):
    out=[]
    preds={}
    for label,features in SETS.items():
        cols=(["prior"] if prior else [])+features
        if loo:
            p=np.array([predict(train.drop(index=i),test.loc[[i]],cols)[0] for i in test.index])
        else:
            assert set(train.index).isdisjoint(test.index)
            p=predict(train,test,cols)
        preds[label]=p
        y=test.actual.values
        err=np.abs(p-y)
        gain=abs(preds["control"]-y)-err
        low,high=h.ci(gain)
        vs_var=abs(preds["variance"]-y)-err if "variance" in preds else np.zeros(len(y))
        vl,vh=h.ci(vs_var)
        row=dict(task=task,seconds=sec,model=label,n_train=len(train)-int(loo),n_test=len(y),
                 mae=err.mean(),gain=gain.mean(),low=low,high=high,vs_var=vs_var.mean(),var_low=vl,var_high=vh,
                 bias=(p-y).mean(),within1=(err<=1).mean(),mean_target=y.mean(),
                 rho=spearmanr(y,p).statistic if np.ptp(p)>1e-9 and not (loo and not cols) else np.nan)
        if prior:
            actual=y-test.prior.values
            change=p-test.prior.values
            row.update(up=(actual>=1).sum(),up_hits=((actual>=1)&(change>0)).sum(),
                       down=(actual<=-1).sum(),down_hits=((actual<=-1)&(change<0)).sum())
        out.append(row)
    return out

def main():
    w,y=h.load()
    mx=pd.read_csv(OUT/"mexico_windows.csv")
    labels=pd.read_csv(OUT/"mexico_labels.csv").set_index("participant")[["actual"]]
    assert len(labels)==36 and labels.actual.between(0,10).all()
    results=[]
    stability=[]
    for sec in [5,10]:
        base=summarize(w,sec)
        start=base.xs("ses-baseline",level=1)
        finish=base.xs("ses-followup",level=1)
        delta=(finish-start).join(y,how="inner").dropna()
        train=delta[~delta.new]
        held=delta[delta.new]
        results.extend(assess(train,train,"earlier_visits",sec,True,True))
        results.extend(assess(train,held,"recovered_visits",sec,True))
        dev=start.join(y.prior.rename("actual"),how="inner")
        results.extend(assess(dev,dev,"baseline_loo",sec,False,True))
        windows={}
        for tag,lower,upper in [("first",10,90),("second",90,170),("third",170,250),("long",10,290)]:
            block=mx[(mx.start_s>=lower)&(mx.start_s<upper)]
            test=summarize(block,sec).xs("closed",level=1).join(labels,how="inner")
            windows[tag]=test
            results.extend(assess(dev,test,"external_"+tag,sec))
        shared=windows["first"].index
        for block in windows.values():
            shared=shared.intersection(block.index)
        for tag,block in windows.items():
            results.extend(assess(dev,block.loc[shared],"matched_"+tag,sec))
        # Distinct exploratory fit, after the frozen transfer analysis.
        for tag in ["first","long"]:
            local=windows[tag]
            results.extend(assess(local,local,"local_"+tag,sec,loo=True))
        for tag in ["second","third"]:
            common=windows["first"].index.intersection(windows[tag].index)
            for f in V+T:
                a=windows["first"].loc[common,f]
                b=windows[tag].loc[common,f]
                stability.append(dict(seconds=sec,repeat=tag,n=len(common),feature=f,rho=spearmanr(a,b).statistic))
    report=pd.DataFrame(results)
    report.to_csv(OUT/"validation.csv",index=False)
    stable=pd.DataFrame(stability)
    stable.to_csv(OUT/"repeatability.csv",index=False)
    print(report[report.task.str.startswith(("matched","local"))].pivot(index=["task","seconds","n_test"],columns="model",values="mae").round(3))
    assert np.isclose(report.query("task=='external_first' and seconds==5 and model=='combined'").mae.iat[0],2.042,atol=.001)
    assert np.isclose(report.query("task=='earlier_visits' and seconds==5 and model=='variance'").mae.iat[0],1.217,atol=.001)
    print(stable.query("seconds==5").pivot(index="feature",columns="repeat",values="rho").round(3))

if __name__=="__main__":
    main()
