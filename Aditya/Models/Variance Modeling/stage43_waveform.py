"""Matched laser changes using fixed, individual and waveform features at Cz."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

import stage41_increment as inc
from stage41_increment import base, counts_by_study

ID = base.ID
OUT = Path("stage43_waveform")
REF = inc.AMP + inc.SD
FIXED = ["fixed_n", "fixed_p"]
PERSONAL = ["personal_n", "personal_p", "projection"]
TIMING = ["n_time", "p_time"]
BINS = [f"bin_{i}" for i in range(10)]
SHAPE = [f"shape_{i}" for i in range(10)]
DRAWS = 3000


def matched(d):
    """Rebuild indices while preserving the Stage 37 pair order and eligibility."""
    d = d.reset_index(drop=True)
    ref = base.make(d)
    x = base.s.m.past_features(d)
    keys = ["dataset", ID, "session", base.DOSE, "context", "period"]
    v = d.loc[x.notna().all(axis=1), keys+["epoch","rating"]].dropna().copy()
    v["idx"] = v.index
    v["pair"] = v.groupby(keys).cumcount()//2
    g = v.groupby(keys+["pair"])
    loc = g.idx.agg(["first","last","size"]).query("size == 2").reset_index()
    pd.testing.assert_frame_equal(ref[keys+["pair"]],loc[keys+["pair"]])
    i,j = loc["first"].values,loc["last"].values
    np.testing.assert_allclose(ref.rating,d.rating.values[j]-d.rating.values[i])
    assert np.all(i < j) and len(np.unique(np.r_[i,j])) == len(i)*2
    return inc.prepare(ref),i,j


def voltage(d, path):
    # Use only trusted local epoch archives, as in Stage 18.
    with np.load(path,allow_pickle=True) as z:
        fs = int(z["sfreq"].item())
        assert z["tmin"].item() == -1 and fs in (250,500)
        index = pd.MultiIndex.from_arrays([z[ID].astype(str),z["epoch"]])
        ix = index.get_indexer(pd.MultiIndex.from_frame(d[[ID,"epoch"]]))
        assert (ix>=0).all() and len(set(ix))==len(ix)
        np.testing.assert_allclose(z["power"][ix].astype(float),d[base.DOSE])
        v = z["X"][ix,z["ch_names"].tolist().index("Cz"),:].astype(float)
    assert v.shape == (len(d),2*fs)
    # Reproduce the fixed 224-256 and 360-392 ms windows in Stage 25.
    erp = sosfiltfilt(butter(4,[1,30],btype="bandpass",fs=fs,output="sos"),v,axis=1)
    erp -= erp[:,:fs].mean(axis=1,keepdims=True)
    return erp[:,fs::fs//250]


def prior_template(waves, people, first):
    """Use one common template from events strictly earlier than the pair."""
    means = np.zeros_like(waves,dtype=float)
    for ix in pd.Series(np.arange(len(waves))).groupby(people,sort=False).indices.values():
        means[ix[1:]] = np.cumsum(waves[ix[:-1]],axis=0)/np.arange(1,len(ix))[:,None]
    return means[first]


def waveform_features(w, people, i, j, shared=None):
    assert w.shape[1]==250
    a,b = w[i],w[j]
    hist = (prior_template(w,people,i) if shared is None else
            np.broadcast_to(shared, (len(i),w.shape[1])))
    out = {}
    for key,sign,left,right in [("n",-1,38,75),("p",1,75,125)]:
        def peak(x):
            return left + np.argmax(sign*x[:,left:right],axis=1)
        centers = peak(hist)
        ix = centers[:,None]+np.arange(-4,4)
        out["personal_"+key] = sign*np.take_along_axis(b-a,ix,axis=1).mean(1)/5
        out[key+"_time"] = (peak(b)-peak(a))/12.5
    region = slice(30,130)
    template = hist[:,region]
    unit = template / np.maximum(np.linalg.norm(template,axis=1,keepdims=True),1e-8)
    out["projection"] = ((b-a)[:,region]*unit).mean(1)*2
    out["fixed_n"] = -(b-a)[:,56:64].mean(1)/5
    out["fixed_p"] = (b-a)[:,90:98].mean(1)/5
    def bins(x):
        return x[:,region].reshape(-1,10,10).mean(2)
    def norm(x):
        return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(min=1e-8)
    out.update(zip(BINS,((bins(b)-bins(a))/5).T))
    out.update(zip(SHAPE,(norm(bins(b))-norm(bins(a))).T))
    return pd.DataFrame(out)


def build(name):
    d = base.zhao() if name=="Zhao" else base.training_data(name).assign(dataset=name)
    d = d.reset_index(drop=True)
    assert d.sort_values([ID,"session","epoch"]).index.equals(d.index)
    pairs,i,j = matched(d)
    if name in ["Munich","Nickel"]:
        fixed = d[["focused_n2_response","focused_p2_response"]].values
        pairs[FIXED] = (fixed[j]-fixed[i])/5
    else:
        path = "nurovo_epochs_baseline_all.npz" if name=="Zhao" else "stage23_bsv86/epochs_all.npz"
        w = voltage(d,path)
        pairs = pairs.join(waveform_features(w,d[ID].values,i,j))
        count = d.groupby(ID).cumcount().values
        assert count[i].min()>=4
        pairs["history"] = count[i]
    assert np.isfinite(pairs[REF+FIXED]).all().all()
    return pairs


def evaluate(a,b,split,specs):
    assert set(a[ID]).isdisjoint(b[ID])
    people,ids = pd.factorize(b[ID])
    family = b.groupby(ID).dataset.first().loc[ids]
    freq = counts_by_study(family,np.random.default_rng(44),DRAWS)
    freq = freq / len(ids)
    freq = freq / np.bincount(people)
    y = b.rating.values
    rows,sites,metrics = [],[],{}
    for label,extra in specs.items():
        cols = REF+extra
        beta = inc.refit(a,cols,DRAWS,np.random.default_rng(43))
        x = b[cols].clip(-8,8).values
        assert np.isfinite(x).all()
        acc,err=[],[]
        for start in range(0,DRAWS+1,64):
            sl = slice(start,start+64)
            p = beta[sl] @ x.T
            weights = freq[sl][:,people]
            acc.extend((((1+np.sign(p)*np.sign(y))/2)*weights).sum(1))
            err.extend((abs(p-y)*weights).sum(1))
        metrics[label] = np.array([acc,err])
        pred = x @ beta[0]
        per = b[["dataset",ID]].assign(acc=(1+np.sign(pred)*np.sign(y))/2,mae=abs(pred-y))
        for study,g in per.groupby("dataset"):
            stats=g.groupby(ID)[["acc","mae"]].mean()
            sites.append(dict(split=split,study=study,model=label,people=len(stats),pairs=len(g),
                              direction=stats.acc.mean(),mae=stats.mae.mean()))
    for label,values in metrics.items():
        for reference in ["base","fixed"]:
            if label==reference or (label=="base" and reference=="fixed"):
                continue
            gain = (values-metrics[reference])*np.array([[1],[-1]])
            intervals=np.percentile(gain[:,1:],[2.5,97.5],axis=1)
            rows.append(dict(split=split,people=len(ids),pairs=len(b),model=label,reference=reference,
                             direction=values[0,0],direction_gain=gain[0,0],low=intervals[0,0],high=intervals[1,0],
                             mae=values[1,0],error_reduction=gain[1,0],err_low=intervals[0,1],err_high=intervals[1,1]))
    return rows,sites


def main():
    OUT.mkdir(exist_ok=True)
    z = build("Zhao")
    t = build("Tiemann")
    lab = pd.concat([build("Munich"),build("Nickel"),t],ignore_index=True)
    assert (len(z),len(lab))==(12283,16235)
    narrow = {"base":[],"fixed":FIXED}
    full = dict(narrow, latency=TIMING, personal=PERSONAL, shape=SHAPE, waveform=BINS,
                fixed_personal=FIXED+PERSONAL, fixed_latency=FIXED+TIMING)
    rows,sites=[],[]
    for a,b,label,specs in [(lab,z,"three_to_Zhao",narrow),(z,lab,"Zhao_to_three",narrow),
                             (z,t,"Zhao_to_Tiemann",full),(t,z,"Tiemann_to_Zhao",full)]:
        r,g = evaluate(a,b,label,specs)
        rows.extend(r)
        sites.extend(g)
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"comparisons.csv",index=False)
    pd.DataFrame(sites).to_csv(OUT/"by_study.csv",index=False)
    print(results.query("reference=='base' or model=='fixed_personal'").round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(1):
        main()
