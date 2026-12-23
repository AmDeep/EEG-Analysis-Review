"""Compare selection rules fitted on the three training cohorts only."""
import numpy as np
import pandas as pd
import stage37_change as c
from stage37_change import ID, OUT

def compare_changes(earlier, later, weights, threshold):
    """Aligned (n,26) finite Stage 33 feature arrays. Return direction or 0 to abstain."""
    u,v = np.asarray(earlier,float),np.asarray(later,float)
    if u.shape != v.shape or u.ndim != 2 or u.shape[1] != len(c.FEATURES):
        raise ValueError("Expected two matched (n,26) arrays in Stage 37 feature order")
    if not np.isfinite(u).all() or not np.isfinite(v).all() or not np.isfinite(threshold) or threshold<=0:
        raise ValueError("Nonfinite input or invalid threshold")
    delta = (v-u).clip(-8,8) @ weights.loc[c.FEATURES].values
    return np.where(abs(delta)>=threshold,np.sign(delta),0).astype(int)


def main():
    a=pd.concat([c.make(c.training_data(n).assign(dataset=n)) for n in ["Munich","Nickel","Tiemann"]],ignore_index=True)
    b=c.make(c.zhao())
    w=pd.read_csv(OUT/"change_weights.csv",index_col=0).weight
    cut=pd.read_csv(OUT/"design.csv").threshold.iat[0]
    for d in [a,b]:
        d["eeg"]=c.score(d,w)
        d["standard"]=d.n2p2_amplitude_pz
    assert np.isclose(np.percentile(abs(a.eeg),85),cut)
    x=b[c.FEATURES].to_numpy()
    direction=compare_changes(np.zeros_like(x),x,w,cut)
    assert np.array_equal(direction,-compare_changes(x,np.zeros_like(x),w,cut))
    assert (direction!=0).sum()==3089
    assert (compare_changes(x,x,w,cut)==0).all()
    rows=[]
    for signal in ["eeg","standard","raw"]:
        for percentile in [0,50,70,85,95]:
            threshold=np.percentile(abs(a[signal]),percentile) if percentile else 0
            for name,group in [("all",b),*list(b.groupby("dataset"))]:
                z=group[abs(group[signal])>=threshold]
                if z.empty:
                    continue
                success=np.sign(z[signal])*z.rating
                by=pd.DataFrame(dict(correct=success>0,wrong=success<0,tied=success==0,
                                     net=np.sign(success),delta=success)).groupby(z[ID]).mean()
                lo,hi=c.s.bootstrap(by.net)
                rows.append(dict(signal=signal,percentile=percentile,threshold=threshold,study=name,
                    people=len(by),pairs=len(z),coverage=len(z)/len(group),net_low=lo,net_high=hi,**by.mean().to_dict()))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"selection.csv",index=False)
    print(out.query("study=='all'").round(3).to_string(index=False))
    print(out.query("study=='ds005293' and percentile==0").round(3).to_string(index=False))

if __name__=="__main__":
    main()
