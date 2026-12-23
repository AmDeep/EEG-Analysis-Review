"""Audit raw voltage spread versus peak-to-peak amplitude, with no learned weights."""
import numpy as np
import pandas as pd
from pathlib import Path
import stage37_change as base
from stage40_refit import counts_by_study

OUT = Path("stage42_raw")
ID = base.ID


def raw_pairs(d):
    reference = base.make(d)
    x = base.s.m.past_features(d)
    keys = ["dataset", ID, "session", base.DOSE, "context", "period"]
    cols = ["epoch", "rating", "n2p2_amplitude_response", "response_variability_response",
            "response_variability_baseline"]
    v = d.loc[x.notna().all(axis=1), keys+cols].dropna().sort_values([ID,"session","epoch"])
    v["pair"] = v.groupby(keys).cumcount() // 2
    g = v.groupby(keys+["pair"])
    diff = (g[cols].last() - g[cols].first())[g.size()==2].reset_index()
    pd.testing.assert_frame_equal(reference[keys+["pair","rating","epoch"]], diff[keys+["pair","rating","epoch"]])
    np.testing.assert_allclose(reference.raw, diff.n2p2_amplitude_response)
    return diff.rename(columns={"n2p2_amplitude_response":"amp", "response_variability_response":"sd",
                                "response_variability_baseline":"pre"})


def analyze(name, data):
    rows = []
    agreement = np.sign(data.amp)*np.sign(data.sd)
    for subset,mask in {"all":np.ones(len(data),bool), "agree":agreement>0,
                        "disagree":agreement<0, "consecutive_disagree":(agreement<0)&data.epoch.eq(1),
                        "disagree_amp_le5":(agreement<0)&data.amp.abs().le(5),
                        "disagree_amp_gt5":(agreement<0)&data.amp.abs().gt(5)}.items():
        z = data.loc[mask]
        if z.empty:
            continue
        outcomes = pd.DataFrame(index=z.index)
        for signal in ["amp", "sd", "pre"]:
            outcomes[signal] = (1 + np.sign(z[signal])*np.sign(z.rating))/2
        signed = np.sign(z.sd)*z.rating
        outcomes["correct"] = (signed>0).astype(float)
        outcomes["wrong"] = (signed<0).astype(float)
        outcomes["tie"] = (signed==0).astype(float)
        per = outcomes.groupby(z[ID]).mean()
        sites = z.groupby(ID).dataset.first().loc[per.index]
        weights = counts_by_study(sites,np.random.default_rng(42),5000)
        gains = weights @ (per.sd-per.amp).values/len(per)
        lo,hi = np.percentile(gains[1:], [2.5,97.5])
        rows.append(dict(study=name,subset=subset,n=len(per),pairs=len(z),coverage=len(z)/len(data),
                         gain=gains[0],low=lo,high=hi,**per.mean().to_dict()))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    z = raw_pairs(base.zhao())
    a = pd.concat([raw_pairs(base.training_data(k).assign(dataset=k))
                   for k in ["Munich","Nickel","Tiemann"]],ignore_index=True)
    assert (len(z),len(a))==(12283,16235)
    rows = analyze("Zhao",z)+analyze("three_laser",a)
    for name,d in pd.concat([z,a],ignore_index=True).groupby("dataset"):
        rows.extend(analyze(name,d))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"raw_comparison.csv",index=False)
    print(table.query("study in ['Zhao','three_laser']").round(4).to_string(index=False))
    print(table.query("subset=='all'")[["study","gain","low","high"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
