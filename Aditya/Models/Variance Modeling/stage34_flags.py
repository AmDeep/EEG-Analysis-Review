"""Stage 34 follow-up. Independent study splits, same readers as stage34_transfer.py."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits
import stage34_transfer as s

def run():
    model = s.joblib.load(s.m.s.OUT/"nurovo_pain_score.joblib")["mean_model"]
    d = pd.concat([s.read_study(n, f, model) for n, f in s.FILES.items()], ignore_index=True)
    original = pd.read_csv(s.OUT/"by_study.csv").query("scheme == 'held_study'").set_index(["study","model"])
    rows, flags = [], []
    d["change"] = d.p - d.history
    for i, j in LeaveOneGroupOut().split(d, groups=d.study):
        a, b = d.iloc[i], d.iloc[j]
        assert set(a[s.ID]).isdisjoint(b[s.ID])
        study = b.study.iat[0]
        y = b.y.to_numpy()
        high, low = y > 6, y <= 3
        weights = 1/(a.groupby(s.ID).y.transform("size")*a.groupby("study")[s.ID].transform("nunique"))
        weights /= weights.mean()
        for k in [0, 1, 5, 10]:
            cols = ["p","history"] + (["y"+str(k)] if k else ["variability"])
            x = cols + ["change"] + (["variability"] if k else [])
            lin = LinearRegression().fit(a[cols], a.y, sample_weight=weights).predict(b[cols]).clip(0, 10)
            ref = original.loc[(study, "paired"+str(k) if k else "unrated")]
            def loss(v):
                return pd.Series(abs(v-y)).groupby(b[s.ID].to_numpy()).mean()
            assert np.isclose(loss(lin).mean(), ref.mae) and len(y) == ref.readings
            scaler = StandardScaler().fit(a[x], sample_weight=weights)
            clf = LogisticRegression().fit(scaler.transform(a[x]), a.y > 6, sample_weight=weights)
            prob = clf.predict_proba(scaler.transform(b[x]))[:, 1]
            if k:
                prior = LinearRegression().fit(a[["y"+str(k)]], a.y, sample_weight=weights).predict(b[["y"+str(k)]]).clip(0,10)
            else:
                prior = np.full(len(b), np.average(a.y, weights=weights))
            candidates = {"linear":lin}
            for factor in [1, 2]:
                fit = HistGradientBoostingRegressor(max_iter=70, learning_rate=.05, max_leaf_nodes=7,
                         min_samples_leaf=60, l2_regularization=10, early_stopping=False, random_state=34)
                fit.fit(a[x], a.y, sample_weight=weights*np.where(a.y>6, factor, 1))
                candidates["tree"+str(factor)] = fit.predict(b[x]).clip(0,10)
            for label, p in candidates.items():
                gain = loss(prior)-loss(p)
                lo, hi = s.bootstrap(gain)
                rows.append(dict(study=study, k=k, model=label, mae=loss(p).mean(), gain_over_no_eeg=gain.mean(),
                                 ci_low=lo, ci_high=hi, high_miss2=(p[high]<=y[high]-2).mean(),
                                 low_over2=(p[low]>=y[low]+2).mean()))
            for label, values, cuts in [("linear", lin, [5, 5.5, 6]), ("logistic", prob, [.2,.3,.4,.5])]:
                for cut in cuts:
                    f = values > cut
                    flags.append(dict(study=study, k=k, model=label, threshold=cut, auc=roc_auc_score(high,values),
                                      detected=f[high].mean(), false_positive=f[~high].mean(), low_alert=f[low].mean(),
                                      alerts=f.sum(), correct=(f & high).sum()))
    for name, data, keys in [("nonlinear", rows, ["k","model"]), ("flags", flags, ["k","model","threshold"])]:
        r = pd.DataFrame(data)
        r.to_csv(s.OUT/(name+".csv"), index=False)
        print(r.groupby(keys).mean(numeric_only=True).round(3).to_string() if name=="nonlinear" else
              r.query("k == 10").groupby(keys).mean(numeric_only=True).round(3).to_string())

if __name__ == "__main__":
    with threadpool_limits(1):
        run()
