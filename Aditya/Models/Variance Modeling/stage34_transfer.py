"""Run python -B stage34_transfer.py from response_analysis. Research use only."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import stage33_munich as m

OUT = Path("stage34_transfer")
CL = Path("stage31_clinical_nonlaser")
FILES = {
    "Munich": "stage25_munich/scored_trials_1s.csv",
    "Nickel": "stage26_nickel/features_combined_1s.csv",
    "Tiemann": "stage23_bsv86/scored_trials_1s.csv",
    "Coll": "stage27_coll/features_combined_1s.csv",
}
ID = m.ID


def read_study(name, path, model):
    cols = set(m.PANEL + ["epoch", "rating", "qc_keep", "catch_trial"])
    for feature in m.s.FEATURE_NAMES:
        base = "review_spectral_entropy" if feature == "spectral_entropy" else feature
        cols.update([base + "_baseline", base + "_response"])
    d = pd.read_csv(path, usecols=lambda x: x in cols)
    d["session"] = d.get("session", 1)
    d = d[d.qc_keep & ~d.get("catch_trial", pd.Series(False, index=d.index))].copy()
    d["rating"] /= 1 if name == "Coll" else 10
    d = d.sort_values(m.KEY + ["epoch"]).reset_index(drop=True)
    assert not d.duplicated(m.KEY + ["epoch"]).any()
    x = m.past_features(d)
    d = d[np.isfinite(x).all(axis=1)].copy()
    d["p"] = model.predict(x.loc[d.index].to_numpy())
    # Reserve the same ten rows even for no-rating models. Do not select on rating.
    early = d[d.session.eq(1)].groupby(ID).head(10)
    prior = early.groupby(ID).p.agg(["mean", "std", "size"]).query("size == 10")
    prior = prior.rename(columns={"mean": "history", "std": "variability"})
    for k in [1, 5, 10]:
        y = early.groupby(ID).head(k).rating
        prior["y"+str(k)] = y.groupby(early[ID]).mean().where(y.groupby(early[ID]).count().eq(k))
    prior = prior.dropna()
    late = d[d.session.eq(2)] if name == "Munich" else d.drop(early.index)
    late = late[late[ID].isin(prior.index)]
    assert set(late.index).isdisjoint(early.index)
    if name != "Munich":
        assert (late.groupby(ID).epoch.min() > early.groupby(ID).epoch.max().reindex(late.groupby(ID).epoch.min().index)).all()
    late = late.assign(batch=late.groupby(m.PANEL).cumcount() // 5)
    groups = late.groupby(m.PANEL + ["batch"])
    r = groups.agg(y=("rating", "mean"), n=("rating", "count"), p=("p", "mean"))
    r = r[r.n == 5].join(prior, on=ID).reset_index(level=ID).reset_index(drop=True)
    r["study"] = name
    return r


def bootstrap(v):
    draws = np.random.default_rng(34).choice(v, (5000, len(v))).mean(1)
    return np.percentile(draws, [2.5, 97.5])


def evaluate(d):
    specs = {"local_scale": ["p"], "unrated": ["p", "history", "variability"]}
    for k in ["1", "5", "10"]:
        specs["prior"+k] = ["y"+k]
        specs["paired"+k] = ["p", "history", "y"+k]
    rows = []
    for scheme in ["within_study", "held_study"]:
        folds = (LeaveOneGroupOut().split(d, groups=d.study) if scheme == "held_study" else
                 ((g.index[i], g.index[j]) for _, g in d.groupby("study")
                  for i, j in GroupKFold(5).split(g, groups=g[ID])))
        pred = pd.DataFrame(index=d.index)
        pred["frozen"] = d.p
        seen = np.zeros(len(d), int)
        for i, j in folds:
            a, b = d.loc[i], d.loc[j]
            assert set(a[ID]).isdisjoint(b[ID])
            if scheme == "held_study":
                assert set(a.study).isdisjoint(b.study)
            seen[j] += 1
            w = 1 / (a.groupby(ID).y.transform("size") * a.groupby("study")[ID].transform("nunique"))
            pred.loc[j, "population"] = np.average(a.y, weights=w)
            for name, features in specs.items():
                for factor in ([1, 2, 4] if name in ["local_scale", "unrated", "paired5", "paired10"] else [1]):
                    model = LinearRegression().fit(a[features], a.y, sample_weight=w*np.where(a.y > 6, factor, 1))
                    key = name if factor == 1 else name+"_x"+str(factor)
                    pred.loc[j, key] = model.predict(b[features]).clip(0, 10)
        assert (seen == 1).all() and np.isfinite(pred).all().all()
        for study, g in d.groupby("study"):
            high, low = g.y > 6, g.y <= 3
            for model in pred:
                p = pred.loc[g.index, model]
                err = p - g.y
                ref = model.split("_x")[0] if "_x" in model else "local_scale"
                loss = abs(err).groupby(g[ID]).mean()
                gain = (pred.loc[g.index, ref]-g.y).abs().groupby(g[ID]).mean()-loss
                lo, hi = bootstrap(gain)
                rows.append(dict(scheme=scheme, study=study, model=model, people=len(loss), readings=len(g),
                                 mae=loss.mean(), reference=ref, gain=gain.mean(), ci_low=lo, ci_high=hi,
                                 n_high=high.sum(), high_people=g.loc[high, ID].nunique(),
                                 high_miss2=(err[high] <= -2).mean(), high_detect=(p[high] > 6).mean(),
                                 n_low=low.sum(), low_over2=(err[low] >= 2).mean(), low_alert=(p[low] > 6).mean(),
                                 low_mae=abs(err[low]).mean(), high_mae=abs(err[high]).mean(),
                                 false_alert=(p[~high] > 6).mean(), within_one=(abs(err) <= 1).mean()))
    return pd.DataFrame(rows)


def clinical():
    rows = []
    def compare(target, y, x, prior=None):
        y = np.array(y, float)
        base = np.ones((len(y), 1)) if prior is None else np.array(prior)[:, None]
        assert np.isfinite(x).all().all() and np.isfinite(y).all()
        losses = {}
        for label, z in [("control", base), ("with_eeg", np.column_stack([base, x]))]:
            out = np.empty(len(y))
            for i, j in LeaveOneOut().split(y):
                fit = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(z[i], y[i])
                out[j] = fit.predict(z[j]).clip(0, 10)
            losses[label] = abs(y-out)
        gain = losses["control"]-losses["with_eeg"]
        lo, hi = bootstrap(gain)
        rows.append(dict(target=target, people=len(y), control_mae=losses["control"].mean(),
                         eeg_mae=losses["with_eeg"].mean(), gain=gain.mean(), ci_low=lo, ci_high=hi))

    people = pd.read_csv(CL/"heitmann_participants.tsv", sep="\t", na_values="n/a").set_index("participant_id")
    win = pd.concat([pd.read_csv(f) for f in (CL/"resting_windows").glob("*.csv")])
    pairs = {}
    for sec, minimum in [(5, 8), (10, 5)]:
        group = win[(win.seconds == sec) & (win.artifact_uv <= 150)].groupby(["participant", "visit"])
        var = np.log(group[["sensorimotor_alpha", "sensorimotor_beta"]].var().where(group.size() >= minimum, axis=0))
        a, b = [var.xs("ses-"+visit, level=1) for visit in ["baseline", "followup"]]
        first = a.join(people.avg_pain_BL).dropna()
        compare(f"rest_baseline_{sec}s", first.avg_pain_BL, first[a.columns].values)
        pair = (b-a).join(people[["avg_pain_BL", "avg_pain_FU"]]).dropna()
        pairs[sec] = pair
        compare(f"rest_followup_{sec}s", pair.avg_pain_FU, pair[a.columns].values, pair.avg_pain_BL)
    shared = pairs[5].index.intersection(pairs[10].index)
    for sec, pair in pairs.items():
        paired = pair.loc[shared]
        compare(f"matched_followup_{sec}s", paired.avg_pain_FU,
                paired[["sensorimotor_alpha","sensorimotor_beta"]].values, paired.avg_pain_BL)
    patients = pd.read_csv(CL/"raspopovic_subjects_minimal.csv").set_index("id")
    patients = patients[patients.cohort_HC.eq(0)]
    trials = pd.read_csv(CL/"raspopovic_eeg_trials.csv").query("Area == 1 and pain == 0")
    bands = ["EEG_alpha", "EEG_beta"]
    v = np.log(trials.set_index("id")[bands]).groupby(level=0).var()
    v = v.loc[trials.groupby("id").size() >= 8].join(patients[["NRS_now", "NRS_avg4wk"]], how="inner").dropna()
    for label in ["NRS_now", "NRS_avg4wk"]:
        compare("between_trial_"+label, v[label], v[bands].values)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    model = joblib.load(m.s.OUT/"nurovo_pain_score.joblib")["mean_model"]
    d = pd.concat([read_study(name, path, model) for name, path in FILES.items()], ignore_index=True)
    assert d.groupby(ID).study.nunique().max() == 1 and d.y.between(0, 10).all()
    results = evaluate(d)
    results.to_csv(OUT/"by_study.csv", index=False)
    means = results.groupby(["scheme", "model"])[["mae", "high_miss2", "high_detect", "low_over2", "false_alert"]].mean()
    means.to_csv(OUT/"study_means.csv")
    print(means.round(3).to_string())
    c = clinical()
    c.to_csv(OUT/"clinical.csv", index=False)
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
