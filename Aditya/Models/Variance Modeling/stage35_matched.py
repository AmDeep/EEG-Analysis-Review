"""Stage 35. Run from response_analysis with python -B stage35_matched.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits
import stage34_transfer as s

OUT = Path("stage35_matched")
ID = s.ID
DOSE = s.m.DOSE
PANEL = s.m.PANEL


def trials(name, path, model):
    cols = set(PANEL + ["epoch", "rating", "qc_keep", "catch_trial", "expectation_cue", "flicker", "run"])
    for f in s.m.s.FEATURE_NAMES:
        base = "review_spectral_entropy" if f == "spectral_entropy" else f
        cols.update([base+"_baseline", base+"_response"])
    d = pd.read_csv(path, usecols=lambda c:c in cols)
    d["session"] = d.get("session", 1)
    d = d[d.qc_keep].copy()
    if "catch_trial" in d:
        d = d[~d.catch_trial]
    d = d.sort_values(s.m.KEY+["epoch"]).reset_index(drop=True)
    assert not d.duplicated(s.m.KEY+["epoch"]).any()
    d["rating"] /= 1 if name == "Coll" else 10
    d["context"] = d.get("expectation_cue", d.get("flicker", "all"))
    d["period"] = d.get("run", d.epoch//40)
    x = s.m.past_features(d)
    d = d[np.isfinite(x).all(axis=1)].copy()
    d["p"] = model.predict(x.loc[d.index].values)
    d["raw"] = d.n2p2_amplitude_response
    d["baseline"] = d.n2p2_amplitude_baseline
    d["dose"] = (d[DOSE]-1)/({"Tiemann":2, "Munich":3}.get(name,1))
    assert d.dose.between(0,1).all()
    return d


def contrasts(d, name, signals, rows):
    # Disjoint consecutive events within person, visit, intensity, context and time block.
    keys = PANEL + ["context", "period"]
    d = d.sort_values([ID, "session", "epoch"]).dropna(subset=keys+signals+["rating"])
    d = d.assign(pair=d.groupby(keys).cumcount()//2)
    g = d.groupby(keys+["pair"])
    dif = (g[["rating"]+signals].last()-g[["rating"]+signals].first())[g.size()==2].reset_index()
    for gap in [0,1,2]:
        z = dif[(dif.rating.abs()+1e-8>=gap)&(dif.rating.abs()>1e-8)]
        if z.empty:
            continue
        for signal in signals+["later"]:
            v = z[signal] if signal!="later" else 1
            agree = (1+np.sign(v*z.rating))/2
            a = agree.groupby(z[ID]).mean()
            lo,hi = s.bootstrap(a)
            rows.append(dict(study=name, signal=signal, gap=gap, people=len(a), pairs=len(z),
                             accuracy=a.mean(), low=lo, high=hi))


def extras(rows):
    li = pd.read_csv("stage30_public_variance/data_with_postpain_prestim_lmm_new.csv")
    li = li.rename(columns={"pid":ID,"painname":DOSE,"cuename":"context","trialintask":"epoch"})
    li = li.assign(session=1,period=(li.epoch-1)//40,rating=li.intensity/10)
    contrasts(li,"Li",["lep_pp","lepamp"],rows)
    z = pd.read_csv(s.CL/"raspopovic_eeg_trials.csv").query("Area == 1")
    subjects = pd.read_csv(s.CL/"raspopovic_subjects_minimal.csv").query("cohort_HC == 0")
    z = z[z.id.isin(subjects.id)]
    bands = ["EEG_alpha","EEG_beta","EEG_gamma"]
    idx = ["id","B","iTrial"]
    base = z[z.pain==0].set_index(idx)[bands].add_suffix("_pre")
    z = z[z.pain==1].join(base,on=idx,validate="one_to_one")
    z = z.rename(columns={"id":ID,"iTrial":"epoch","NRS":"rating","B":"period"})
    z[DOSE] = 1
    contrasts(z.assign(session=1,context=1),"FixedHeat",bands+list(base.columns),rows)


def build(d, name):
    first = d[d.session==1].groupby(ID).head(10)
    history = first.groupby(ID).p.agg(["size","mean"]).query("size==10").rename(columns={"mean":"history"})
    history = history[first.groupby(ID).rating.count().reindex(history.index)==10]
    late = d[d.session==2] if name=="Munich" else d.drop(first.index)
    late = late[late[ID].isin(history.index)]
    assert set(first.index).isdisjoint(late.index)
    # Reproduce the five-rated benchmark. An alternative chooses a subset using only known settings.
    head = first.groupby(ID).head(5)
    selected = []
    for _, group in first.groupby(ID):
        if len(group)<10:
            continue
        chosen = []
        for step in range(5):
            left = group.drop(chosen)
            # Cover the observed levels evenly. Break ties by recording order.
            counts = group.loc[chosen, "dose"].value_counts()
            chosen.append(left.dose.map(counts).fillna(0).idxmin())
        selected.extend(chosen)
    balanced = first.loc[selected]
    for label, anchor in [("first",head),("balanced",balanced)]:
        r = anchor.groupby(ID).agg(y0=("rating","mean"), p0=("p","mean"), dose0=("dose","mean"))
        for size in [1,5]:
            g = late.assign(batch=late.groupby(PANEL).cumcount()//size).groupby(PANEL+["batch"])
            t = g.agg(y=("rating","mean"), n=("rating","count"), p=("p","mean"), dose=("dose","mean"))
            t = t[t.n==size].join(history,on=ID).join(r,on=ID).reset_index()
            t["dp"] = t.p-t.p0
            t["dd"] = t.dose-t.dose0
            t["interaction"] = t.y0*t.dd
            yield t.assign(study=name, anchor=label, events=size)


def check_models(data):
    rows = []
    predrows = []
    benchmark = pd.read_csv(s.OUT/"by_study.csv").query("scheme=='held_study' and model=='paired5'").set_index("study")
    designs = {"ratings":["y0"],"stage34":["y0","p","history"],
               "change":["y0","dp"],"setting":["y0","dd","interaction"],
               "setting_eeg":["y0","dd","interaction","dp"],
               "setting_eeg_full":["y0","dd","interaction","dp","p0","history"]}
    for (anchor, events),d in data.groupby(["anchor","events"]):
        for i,j in LeaveOneGroupOut().split(d,groups=d.study):
            a,b = d.iloc[i],d.iloc[j]
            assert set(a[ID]).isdisjoint(b[ID])
            study = b.study.iat[0]
            w = 1/(a.groupby(ID).y.transform("size")*a.groupby("study")[ID].transform("nunique"))
            pred = b[[ID,"study","anchor","events","y",DOSE]].copy()
            high = b.y>6
            low = b.y<=3
            losses = {}
            for label,cols in designs.items():
                fit = LinearRegression().fit(a[cols],a.y,sample_weight=w)
                p = fit.predict(b[cols]).clip(0,10)
                pred[label] = p
                loss = (b.y-p).abs().groupby(b[ID]).mean()
                losses[label] = loss
                ref = "setting" if label.startswith("setting_") else "ratings"
                delta = losses[ref]-loss
                lo,hi = s.bootstrap(delta)
                if label=="stage34" and events==5 and anchor=="first":
                    assert np.isclose(loss.mean(),benchmark.loc[study,"mae"])
                rows.append(dict(study=study, anchor=anchor, events=events, model=label,
                    people=len(loss), readings=len(b), high=high.sum(), mae=loss.mean(), ref=ref,
                    gain=delta.mean(), low=lo, high_ci=hi, miss2=((b.y-p)[high]>=2).mean(),
                    over2=((p-b.y)[low]>=2).mean(), detect5=(p[high]>5).mean(),
                    false5=(p[~high]>5).mean(), detect6=(p[high]>6).mean(), false6=(p[~high]>6).mean()))
            predrows.append(pred)
    return pd.DataFrame(rows),pd.concat(predrows,ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    model = s.joblib.load(s.m.s.OUT/"nurovo_pain_score.joblib")["mean_model"]
    rows, parts = [], []
    for name,path in s.FILES.items():
        d = trials(name,path,model)
        contrasts(d,name,["p","raw","baseline"],rows)
        parts.extend(build(d,name))
    extras(rows)
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT/"pairs.csv",index=False)
    print(pairs.query("gap==1").round(3).to_string(index=False))
    results,pred = check_models(pd.concat(parts,ignore_index=True))
    results.to_csv(OUT/"transfer.csv",index=False)
    pred.to_csv(OUT/"research_predictions.csv",index=False)
    print(results.query("events==5").groupby(["anchor","model"])[["mae","miss2","over2","detect5","false5"]].mean().round(3))

if __name__ == "__main__":
    with threadpool_limits(1):
        main()
