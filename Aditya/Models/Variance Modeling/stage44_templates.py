"""Repeatability of Cz peak timing and template specificity after more history."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

import stage43_waveform as w


def peaks(x):
    return np.column_stack([38+x[:,38:75].argmin(1),75+x[:,75:125].argmax(1)])*4


def load(name):
    d = w.base.zhao() if name=="Zhao" else w.base.training_data(name).assign(dataset=name)
    d = d.reset_index(drop=True)
    pairs,i,j = w.matched(d)
    path = "nurovo_epochs_baseline_all.npz" if name=="Zhao" else "stage23_bsv86/epochs_all.npz"
    v = w.voltage(d,path)
    groups = list(d.groupby(w.ID).indices.values())
    shared = np.mean([v[ix].mean(0) for ix in groups],axis=0)
    personal = w.waveform_features(v,d[w.ID].values,i,j)[w.PERSONAL]
    data = pairs.join(personal)
    data["history"] = d.groupby(w.ID).cumcount().values[i]
    return d,v,groups,shared,data,i,j


def stability(cohort, bundle):
    _,v,groups,*_ = bundle
    rows = []
    for subset,k in [(s,n) for s in ("eligible","common_40") for n in (5,10,20)]:
        groups_ok = [ix for ix in groups if len(ix)>=(2*k if subset=="eligible" else 40)]
        a = peaks(np.stack([v[ix[:k]].mean(0) for ix in groups_ok]))
        b = peaks(np.stack([v[ix[k:2*k]].mean(0) for ix in groups_ok]))
        for channel,label in enumerate(["N2","P2"]):
            prev,post = a[:,channel],b[:,channel]
            rows.append(dict(cohort=cohort,subset=subset,peak=label,k=k,people=len(a),
                             median_abs_ms=np.median(abs(post-prev)),
                             within_16ms=np.mean(abs(post-prev)<=16),
                             rho=spearmanr(prev,post).statistic))
    return rows


def attach(bundle,shared):
    d,v,_,_,data,i,j = bundle
    generic = w.waveform_features(v,d[w.ID].values,i,j,shared=shared)[w.PERSONAL]
    return data.join(generic.add_prefix("shared_"))


def main():
    w.OUT.mkdir(exist_ok=True)
    z,t = load("Zhao"),load("Tiemann")
    stable = pd.DataFrame(stability("Zhao",z)+stability("Tiemann",t))
    stable.to_csv(w.OUT/"repeatability.csv",index=False)
    print(stable.round(3).to_string(index=False))
    rows=[]
    # Use the fixed reference slot in evaluate for a training-cohort template.
    specs={"base":[],"fixed":["shared_"+k for k in w.PERSONAL],"personal":w.PERSONAL}
    for train,test,name in [(z,t,"Zhao_to_Tiemann"),(t,z,"Tiemann_to_Zhao")]:
        a,b = attach(train,train[3]),attach(test,train[3])
        for minimum in [4,20]:
            select = b[b.history>=minimum].copy()
            results,_ = w.evaluate(a,select,name,specs)
            for r in results:
                r["minimum_history"]=minimum
                for key in ["model","reference"]:
                    if r[key]=="fixed":
                        r[key]="shared"
                rows.append(r)
    results=pd.DataFrame(rows)
    check=pd.read_csv(w.OUT/"comparisons.csv").query("model=='personal' and reference=='base'")
    repeated=results.query("minimum_history==4 and model=='personal' and reference=='base'")
    for key in ["direction","mae","direction_gain"]:
        np.testing.assert_allclose(repeated[key].values,check[key].values)
    results.to_csv(w.OUT/"template_specificity.csv",index=False)
    print(results.query("model=='personal'").round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(1):
        main()
