"""Cross-family replication of EEG change detection. No Stage 29 estimator used."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from stage35_matched import s, ID, DOSE
from pathlib import Path

OUT = Path("stage37_change")
FEATURES = s.m.s.TRIAL_FEATURES
PRE = [f+"_pre" for f in s.m.s.FEATURE_NAMES]


def training_data(name):
    d = pd.read_csv(s.FILES[name], low_memory=False)
    d = d[d.qc_keep].copy()
    if "catch_trial" in d:
        d = d[~d.catch_trial]
    d["session"] = d.get("session", 1)
    d["context"] = d.get("expectation_cue", "all")
    d["period"] = d.get("run", d.epoch//40)
    d["rating"] /= 10
    d = d.sort_values(s.m.KEY+["epoch"]).reset_index(drop=True)
    assert not d.duplicated(s.m.KEY+["epoch"]).any()
    return d


def zhao():
    keys = ["dataset", ID, "epoch", "laser_power"]
    f = pd.read_csv("stage18_features.csv")
    y = pd.read_csv("stage18_nrs_scored_trials.csv",usecols=keys+["rating"])
    d = f.merge(y,on=keys,validate="one_to_one",how="left")
    assert len(d)==len(f) and d.rating.notna().sum()==len(y) and y.rating.between(0,10).all()
    d = d.rename(columns={"laser_power":DOSE,"spectral_entropy_baseline":"review_spectral_entropy_baseline",
                          "spectral_entropy_response":"review_spectral_entropy_response"})
    return d.sort_values([ID,"epoch"]).assign(session=1,period=d.epoch//40,context="all").reset_index(drop=True)


def make(d):
    # z and pz use the same denominator. Their difference cancels the response exactly.
    # Recompute with the warm-up rows present on both sides of the split.
    x = s.m.past_features(d)
    for f in s.m.s.FEATURE_NAMES:
        x[f+"_pre"] = x[f+"_pz"] - x[f+"_z"]
    x["raw"] = d.n2p2_amplitude_response
    keys = ["dataset",ID,"session",DOSE,"context","period"]
    x = x.join(d[keys+["epoch","rating"]]).dropna().sort_values([ID,"session","epoch"])
    x = x.assign(pair=x.groupby(keys).cumcount()//2)
    g = x.groupby(keys+["pair"])
    cols = FEATURES+PRE+["raw","rating","epoch"]
    a = g[cols].first()
    b = g[cols].last()
    pairs = (b-a)[g.size()==2].reset_index()
    assert (pairs.epoch>0).all()
    return pairs


def train(a, cols):
    w = 1/(a.groupby(ID).rating.transform("size") * a.groupby("dataset")[ID].transform("nunique"))
    w /= w.mean()
    x = a[cols].clip(-8,8).to_numpy()
    # Odd function so swapping observations exactly reverses the direction.
    reg = Ridge(alpha=500,fit_intercept=False).fit(x,a.rating,sample_weight=w)
    return pd.Series(reg.coef_,index=cols)


def score(x, coef):
    return x[coef.index].clip(-8,8).to_numpy() @ coef.values


def summary(test,cut):
    rows=[]
    for study,d in [("all",test),*list(test.groupby("dataset"))]:
        for subset,mask in {"all":d.rating.notna(),"non_tie":d.rating.abs()>1e-8,
                            "gap1":d.rating.abs()>=1-1e-8,"gap2":d.rating.abs()>=2-1e-8,
                            "selected":d.eeg.abs()>=cut,"adjacent":d.epoch==1}.items():
            v=d[mask]
            if not len(v):
                continue
            metrics={}
            for signal in ["eeg","pre","raw","later"]:
                signed = v.rating*np.sign(v[signal])
                metrics[signal] = (1+np.sign(signed))/2
            metrics["correct"] = ((v.eeg*v.rating)>0).astype(float)
            metrics["wrong"] = ((v.eeg*v.rating)<0).astype(float)
            metrics["signed_change"] = v.rating*np.sign(v.eeg)
            metrics["over_raw"]=metrics["eeg"]-metrics["raw"]
            per=pd.DataFrame(metrics).groupby(v[ID]).mean()
            lo,hi=s.bootstrap(per.eeg)
            l,h=s.bootstrap(per.over_raw)
            rows.append(dict(study=study,subset=subset,people=len(per),pairs=len(v),fraction=len(v)/len(d),
                             ci_low=lo,ci_high=hi,vs_raw_low=l,vs_raw_high=h,**per.mean().to_dict()))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    pieces=[]
    for name in ["Munich","Nickel","Tiemann"]:
        d=training_data(name)
        pieces.append(make(d.assign(dataset=name)))
    a=pd.concat(pieces,ignore_index=True)
    weights = train(a,FEATURES)
    pre = train(a,PRE)
    cut=np.percentile(abs(score(a,weights)),85)
    b=make(zhao())
    assert set(a[ID]).isdisjoint(b[ID]) and len(b.dataset.unique())==9
    b["eeg"]=score(b,weights)
    b["pre"]=score(b,pre)
    b["later"]=1
    assert np.allclose(score(-b[FEATURES],weights),-b.eeg)
    res=summary(b,cut)
    res.to_csv(OUT/"replication.csv",index=False)
    weights.rename("weight").to_csv(OUT/"change_weights.csv")
    pd.DataFrame([dict(training_people=a[ID].nunique(),training_pairs=len(a),threshold=cut,
                       test_people=b[ID].nunique(),test_pairs=len(b))]).to_csv(OUT/"design.csv",index=False)
    print("threshold",cut)
    print(res.query("study=='all' or subset=='selected'").round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(1):
        main()
