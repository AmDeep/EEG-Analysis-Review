"""Stage 36. No setting at prediction or grouping time. Run from response_analysis."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import stage35_matched as t
from stage35_matched import s, ID

OUT = t.Path("stage36_no_dose")


def compare_pairs(d, name, rows):
    # Setting only used in retrospective matching for this diagnostic.
    for kind in ["matched", "consecutive"]:
        keys = s.m.KEY + ([t.DOSE,"context","period"] if kind=="matched" else [])
        z = d.assign(pair=d.groupby(keys).cumcount()//2)
        g = z.groupby(keys+["pair"])
        v = (g[["p","rating"]].last()-g[["p","rating"]].first())[g.rating.count()==2].reset_index()
        for cut in [0, .5, 1, 1.5, 2]:
            a = v[v.p.abs()>=cut].copy()
            if a.empty:
                continue
            a["signed"] = np.sign(a.p)*a.rating
            a["win"] = (a.signed>0).astype(float)
            a["loss"] = (a.signed<0).astype(float)
            a["net"] = np.sign(a.signed)
            a["bigwin"] = (a.signed>=1-1e-8).astype(float)
            a["bigloss"] = (a.signed<=-1+1e-8).astype(float)
            indiv = a.groupby(ID)[["net","win","loss","bigwin","bigloss","signed"]].mean()
            lo,hi = s.bootstrap(indiv.net)
            rows.append(dict(study=name,kind=kind,cut=cut,people=len(indiv),pairs=len(a),
                             coverage=len(a)/len(v),net_low=lo,net_high=hi,**indiv.mean().to_dict()))


def blocks(d, name):
    keys = s.m.KEY
    first = d[d.session==1].groupby(ID).head(10)
    history = first.groupby(ID).agg(n=("rating","count"), mu=("p","mean"),sd=("p","std")).query("n==10")
    early = first.groupby(ID).head(5)
    history["rating5"] = early.groupby(ID).rating.mean()
    history["paired"] = early.groupby(ID).p.mean()
    history["rating10"] = first.groupby(ID).rating.mean()
    late = d[d.session==2] if name=="Munich" else d.drop(first.index)
    assert not set(late.index).intersection(first.index)
    late = late[late[ID].isin(history.index)].copy()
    late["batch"] = late.groupby(keys).cumcount()//5
    g = late.groupby(keys+["batch"])
    r = g.agg(y=("rating","mean"), count=("rating","count"), current=("p","mean"))
    r = r[r["count"]==5].join(history,on=ID).reset_index()
    r["delta"] = r.current-r.mu
    r["relative"] = r.delta / np.sqrt(r.sd**2 + .25)
    r["diff"] = r.current-r.paired
    r["slope"] = r.relative*r.rating5
    return r.assign(study=name)


def validate(d):
    settings = {"zero":["current","mu","sd"],"prior5":["rating5"],
                "five":["current","mu","rating5"],"relative5":["relative","rating5"],
                "adaptive5":["relative","rating5","diff","slope"],
                "prior10":["rating10"],"ten":["current","mu","rating10"]}
    rows = []
    for i,j in LeaveOneGroupOut().split(d, groups=d.study):
        a,b = d.iloc[i],d.iloc[j]
        study = b.study.iat[0]
        assert set(a[ID]).isdisjoint(b[ID])
        w = 1/(a.groupby(ID).y.transform("size")*a.groupby("study")[ID].transform("nunique"))
        w /= w.mean()
        predictions = {"mean":np.full(len(b),np.average(a.y,weights=w))}
        for key, cols in settings.items():
            scaler=StandardScaler().fit(a[cols],sample_weight=w)
            model=Ridge(alpha=10) if key=="adaptive5" else LinearRegression()
            model.fit(scaler.transform(a[cols]),a.y,sample_weight=w)
            predictions[key] = model.predict(scaler.transform(b[cols])).clip(0,10)
        high = b.y>6
        for key,p in predictions.items():
            ref = "prior10" if key.endswith("10") or key=="ten" else "mean" if key in ["zero","mean"] else "prior5"
            loss = abs(b.y-p).groupby(b[ID]).mean()
            gain = abs(b.y-predictions[ref]).groupby(b[ID]).mean()-loss
            lo,hi = s.bootstrap(gain)
            rows.append(dict(study=study,model=key,people=len(loss),readings=len(b),high_n=high.sum(),
                             high_people=b.loc[high,ID].nunique(),mae=loss.mean(),ref=ref,gain=gain.mean(),lo=lo,hi=hi,
                             detect5=(p[high]>5).mean(),false5=(p[~high]>5).mean(),
                             miss2=((b.y-p)[high]>=2).mean(),within1=(abs(b.y-p)<=1).mean()))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    model=s.joblib.load(s.m.s.OUT/"nurovo_pain_score.joblib")["mean_model"]
    pieces,rows=[],[]
    for name,path in s.FILES.items():
        d = t.trials(name,path,model)
        compare_pairs(d,name,rows)
        piece=blocks(d,name)
        # Group formation and inference features must not depend on cue, setting, or later rating.
        blank=d.drop(columns=[t.DOSE,"context","period","dose"]).copy()
        test=blank[blank.session==2] if name=="Munich" else blank.drop(blank.groupby(ID).head(10).index)
        blank.loc[test.index,"rating"]=10-blank.loc[test.index,"rating"]
        pd.testing.assert_frame_equal(piece.drop(columns="y"),blocks(blank,name).drop(columns="y"))
        pieces.append(piece)
    pairs=pd.DataFrame(rows)
    pairs.to_csv(OUT/"selectivity.csv",index=False)
    print(pairs.query("kind=='matched' and cut in [0,1,1.5]").round(3).to_string(index=False))
    scores=validate(pd.concat(pieces,ignore_index=True))
    scores.to_csv(OUT/"consecutive.csv",index=False)
    print(scores.query("model=='five'").round(3).to_string(index=False))
    print(scores.groupby("model")[["mae","gain","detect5","false5","miss2"]].mean().round(3))


if __name__=="__main__":
    with threadpool_limits(1):
        main()
