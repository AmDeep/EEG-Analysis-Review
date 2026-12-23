"""Retrospective resting EEG benchmark. Python -B stage38_clinical.py"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

OUT=Path("stage38_clinical")
SRC=Path("stage31_clinical_nonlaser")
BANDS=["sensorimotor_alpha","sensorimotor_beta"]
CACHE=OUT/"new_windows"
RECOVERED = {f"sub-{p}_ses-followup.csv" for p in (43,44,45,47,48,50)}
RECOVERED.update(f"sub-{p}_ses-baseline.csv" for p in (47,48,50))


def load():
    by_name={}
    for folder in [SRC/"resting_windows", CACHE]:
        for path in folder.glob("*.csv"):
            if path.name in by_name and by_name[path.name].read_bytes()!=path.read_bytes():
                raise ValueError(f"Conflicting windows for {path.name}")
            by_name[path.name]=path
    files=list(by_name.values())
    assert len(files)==len({f.name for f in files})
    w=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    assert not w.duplicated(["participant","visit","seconds","start_s"]).any()
    labels=pd.read_csv(SRC/"heitmann_participants.tsv",sep="\t",na_values="n/a").set_index("participant_id")
    y=labels[["avg_pain_BL","avg_pain_FU"]].dropna().rename(columns={"avg_pain_BL":"prior","avg_pain_FU":"actual"})
    y["new"]=y.index.isin([name.split("_")[0] for name in RECOVERED])
    return w,y


def features(w,sec=5,limit=150,part="full"):
    z=w[(w.seconds==sec)&(w.artifact_uv<=limit)]
    if part!="full":
        z=z[z.start_s.lt(50) if part=="early" else z.start_s.ge(50)]
    minimum=4 if part!="full" else (8 if sec==5 else 5)
    g=z.groupby(["participant","visit"])
    v=np.log(g[BANDS].var().where(g.size()>=minimum,axis=0))
    diff=v.xs("ses-followup",level=1)-v.xs("ses-baseline",level=1)
    return diff.replace([np.inf,-np.inf],np.nan).dropna()


def estimates(d):
    # Fit the Stage 34 design unchanged. Every original patient gets a held-out prediction.
    # Recovered patients always share the same original-only fit.
    out=d.copy()
    out["observed"]=d.actual-d.prior
    out["unrated_direction"]=-d[BANDS].mean(axis=1)
    out["beta_direction"]=-d.sensorimotor_beta
    for name,cols in [("prior_only",["prior"]),("paired",["prior"]+BANDS)]:
        for person in d.index:
            a=d[(~d.new)&(d.index!=person)]
            assert not a.new.any() and person not in a.index
            fit=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(a[cols],a.actual)
            out.loc[person,name]=float(fit.predict(d.loc[[person],cols]).clip(0,10)[0])
    return out


def ci(x):
    return np.percentile(np.random.default_rng(38).choice(x,size=(5000,len(x))).mean(1),[2.5,97.5])


def summarize(d,setting,rows,directions):
    for label,part in [("original",d[~d.new]),("recovered",d[d.new]),("combined",d)]:
        if part.empty:
            continue
        base=abs(part.prior_only-part.actual)
        error=abs(part.paired-part.actual)
        lo,hi=ci(base-error)
        rows.append(dict(setting=setting,cohort=label,n=len(part),carry_forward=abs(part.observed).mean(),
                         prior_mae=base.mean(),paired_mae=error.mean(),gain=(base-error).mean(),low=lo,high=hi,
                         improved=(error<base).sum(),within_one=(error<=1).mean(),
                         rho=spearmanr(part.observed,part.unrated_direction).statistic if len(part)>=4 else np.nan))
        for model in ["always_lower","prior_only","paired","unrated_direction","beta_direction"]:
            change=(-1+part.prior*0 if model=="always_lower" else
                    part[model] if model.endswith("direction") else part[model]-part.prior)
            for threshold in ([0,.5,1] if model in ["prior_only","paired"] else [0]):
                call=np.sign(change).where(abs(change)>threshold,0)
                # The one-point gap defines an analysis category, not clinical importance.
                target=np.sign(part.observed).where(abs(part.observed)>=1-1e-8,0)
                up=target==1
                down=target==-1
                flat=target==0
                correct=(call==target)&~flat
                directions.append(dict(setting=setting,cohort=label,model=model,threshold=threshold,n=len(part),
                    up=up.sum(),down=down.sum(),flat=flat.sum(),up_hits=(call[up]==1).sum(),down_hits=(call[down]==-1).sum(),
                    false_change=(call[flat]!=0).sum(),abstain=(call==0).sum(),
                    opposite=(call*target<0).sum(),correct_move=correct.sum(),
                    balanced_recall=((call[up]==1).mean()+(call[down]==-1).mean())/2))


def safeguards(preds):
    d=preds["5s"]
    old=d[~d.new]
    # Fully nested leave-one-person-out residual quantiles for original patients.
    # Recovered patients share original-only residuals and coefficients.
    checks=[]
    for col in ["prior_only","paired"]:
        vals=[]
        for person in d.index:
            train=old.drop(index=person,errors="ignore")
            calibration=old if d.loc[person,"new"] else estimates(train)
            residual=abs(calibration[col]-calibration.actual).sort_values().values
            radius=residual[int(np.ceil(.9*(len(residual)+1)))-1]
            p=d.loc[person,col]
            lo=max(0,p-radius)
            hi=min(10,p+radius)
            vals.append(dict(new=d.loc[person,"new"],covered=lo<=d.loc[person,"actual"]<=hi,
                             width=hi-lo,excludes_prior=not lo<=d.loc[person,"prior"]<=hi))
        for flag,g in pd.DataFrame(vals).groupby("new"):
            checks.append(dict(model=col,new=flag,n=len(g),covered=g.covered.sum(),
                               width=g.width.mean(),excludes_prior=g.excludes_prior.sum()))
    pd.DataFrame(checks).to_csv(OUT/"intervals.csv",index=False)
    both=d.index.intersection(preds["early"].index).intersection(preds["late"].index)
    results=[]
    for col in ["paired","unrated_direction","beta_direction"]:
        def direction(key):
            x=preds[key].loc[both]
            return np.sign(x[col]-x.prior if col=="paired" else x[col])
        pred=direction("5s")
        for rule in ["full","halves_agree"]:
            call=pred.copy()
            if rule=="halves_agree":
                call[(direction("early")!=pred)|(direction("late")!=pred)]=0
            for tag,part in [("all",d.loc[both]),("recovered",d.loc[both].query("new"))]:
                q=call.loc[part.index]
                obs=np.sign(part.observed).where(abs(part.observed)>=1-1e-8,0)
                results.append(dict(model=col,rule=rule,group=tag,n=len(q),abstained=(q==0).sum(),
                                    correct=(obs*q>0).sum(),opposite=(obs*q<0).sum(),
                                    false_move=((obs==0)&(q!=0)).sum(),
                                    worse_hits=((obs==1)&(q==1)).sum(),better_hits=((obs==-1)&(q==-1)).sum()))
    pd.DataFrame(results).to_csv(OUT/"abstention.csv",index=False)


def main():
    w,y=load()
    tables={"5s":features(w),"10s":features(w,10),"5s_strict":features(w,5,100),
            "early":features(w,part="early"),"late":features(w,part="late")}
    preds={k:estimates(y.join(v,how="inner")) for k,v in tables.items()}
    old=preds["5s"].query("not new")
    assert len(old)==35 and abs(abs(old.paired-old.actual).mean()-1.217)<.001
    shared=preds["10s"].index.intersection(preds["5s"].index)
    for key in ["5s","10s"]:
        preds[key+"_matched"]=estimates(y.join(tables[key],how="inner").loc[shared])
    assert preds["5s"].new.sum()==6
    safeguards(preds)
    rows,dirs=[],[]
    for name,d in preds.items():
        summarize(d,name,rows,dirs)
    metrics=pd.DataFrame(rows)
    directions=pd.DataFrame(dirs)
    agreement=[]
    for left,right in [("early","late"),("5s","10s"),("5s","5s_strict")]:
        a,b=preds[left].align(preds[right],join="inner",axis=0)
        for col in ["unrated_direction","beta_direction","paired"]:
            x=a[col]-(a.prior if col=="paired" else 0)
            z=b[col]-(b.prior if col=="paired" else 0)
            agreement.append(dict(left=left,right=right,model=col,n=len(x),same_direction=(np.sign(x)==np.sign(z)).mean(),
                                  rho=spearmanr(x,z).statistic))
    metrics.to_csv(OUT/"absolute.csv",index=False)
    directions.to_csv(OUT/"direction.csv",index=False)
    pd.DataFrame(agreement).to_csv(OUT/"agreement.csv",index=False)
    print(metrics.query("setting=='5s' or cohort=='combined'").round(3).to_string(index=False))
    print(directions.query("setting=='5s' and cohort=='combined'").round(3).to_string(index=False))
    print(pd.DataFrame(agreement).round(3).to_string(index=False))


if __name__=="__main__":
    main()
