"""Munich two-visit validation. Run python -B stage33_munich.py from this directory."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import stage29_nurovo_pain_score as s

OUT = Path("stage33_munich")
ID = "global_subject"
DOSE = "intensity_level"
KEY = [ID, "session"]
PANEL = KEY + [DOSE]
N = 5000


def inputs():
    cols = set(PANEL + ["epoch", "rating", "nurovo_ridge", "n2p2_amplitude_z"])
    for name in s.FEATURE_NAMES:
        base = "review_spectral_entropy" if name == "spectral_entropy" else name
        cols.update([base + "_baseline", base + "_response"])
    d = pd.read_csv("stage25_munich/scored_trials_1s.csv", usecols=cols).sort_values(KEY + ["epoch"])
    assert not d.duplicated(KEY + ["epoch"]).any()
    d["rating"] /= 10
    d["condition"] = d[DOSE]
    return d.reset_index(drop=True)


def past_features(d):
    """Use current pre-event window and earlier pre-event windows in this visit."""
    x = {}
    for name in s.FEATURE_NAMES:
        base = "review_spectral_entropy" if name == "spectral_entropy" else name
        b = d[base + "_baseline"]
        y = d[base + "_response"]
        history = b.groupby([d[k] for k in KEY]).expanding(min_periods=5)
        mean = history.mean().droplevel([0, 1])
        sd = history.std().droplevel([0, 1]).replace(0, np.nan)
        x[name + "_z"] = (y - b) / sd
        x[name + "_pz"] = (y - mean) / sd
    return pd.DataFrame(x)[s.TRIAL_FEATURES].reindex(d.index)


def score(d, model, mode):
    x = past_features(d) if mode == "past" else s.prepare_features(d, external=True)
    ok = d.rating.between(0, 10) & np.isfinite(x).all(axis=1)
    return d.loc[ok].assign(p=model.predict(x.loc[ok].to_numpy())).reset_index(drop=True)


def readings(d, mode):
    if mode == "random":
        ix = s.reading_groups(d, 5)
    else:
        # Close each reading when five matching events have arrived.
        ix = np.vstack([i[:len(i)//5*5].reshape(-1, 5)
                        for i in d.groupby(PANEL).indices.values()])
    t = d.iloc[ix[:, 0]][PANEL].copy()
    for col in ["rating", "p"]:
        t[col] = d[col].to_numpy()[ix].mean(axis=1)
    t["spread"] = d.p.to_numpy()[ix].std(axis=1, ddof=1)
    t["end_epoch"] = d.epoch.to_numpy()[ix].max(axis=1)
    return t[t.session == 2].reset_index(drop=True)


def bounds(x):
    return np.percentile(x, [2.5, 97.5])


def evaluate(d, mode):
    a = d[d.session == 1]
    t = readings(d, mode)
    for k in [1, 5, 10, 20, 80]:
        prior = a.groupby(ID).head(k).groupby(ID)[["rating", "p"]].mean()
        t = t.join(prior.add_suffix(str(k)), on=ID)
    t = t.dropna().reset_index(drop=True)
    dose = pd.get_dummies(t[DOSE], prefix="dose", dtype=float)
    t = t.join(dose)
    dose = list(dose)
    models = {"frozen": (None, None), "population": ([], "frozen"),
              "local": (["p"], "population"), "local_sd": (["p", "spread"], "local"),
              "dose": (dose, "population"), "dose_eeg": (dose + ["p"], "dose")}
    for k in ["1", "5", "10", "20", "80"]:
        y, p = "rating" + k, "p" + k
        models["prior" + k] = ([y], "population")
        models["personal" + k] = ([y, p, "p"], "local")
    models.update(personal5_sd=(["rating5", "p5", "p", "spread"], "personal5"),
                  dose_prior5=(dose + ["rating5"], "dose"),
                  dose_personal5=(dose + ["rating5", "p5", "p"], "dose_prior5"))
    folds = list(GroupKFold(5).split(t, groups=t[ID]))
    t["fold"] = -1
    for j, (train, test) in enumerate(folds):
        assert not set(t.loc[train, ID]).intersection(t.loc[test, ID])
        t.loc[test, "fold"] = j
    losses, rows = {}, []
    people = t[ID].nunique()
    boot = np.random.default_rng(33).integers(people, size=(N, people))
    for name, (cols, ref) in models.items():
        pred = t.p.to_numpy().copy()
        if cols is not None:
            for train, test in folds:
                pred[test] = (LinearRegression().fit(t.loc[train, cols], t.rating.iloc[train])
                              .predict(t.loc[test, cols]) if cols else t.rating.iloc[train].mean())
        t[name] = pred.clip(0, 10)
        err = t[name] - t.rating
        loss = abs(err).groupby(t[ID]).mean().to_numpy()
        losses[name] = loss
        delta = losses[ref] - loss if ref else loss * np.nan
        lo, hi = bounds(delta[boot].mean(1)) if ref else (np.nan, np.nan)
        rows.append(dict(mode=mode, model=name, people=people, readings=len(t),
                         mae=loss.mean(), reading_mae=abs(err).mean(), bias=err.groupby(t[ID]).mean().mean(),
                         within_one=err.abs().le(1).groupby(t[ID]).mean().mean(),
                         reference=ref, improvement=delta.mean(), low=lo, high=hi))
    t.to_csv(OUT / f"predictions_{mode}.csv", index=False)
    return rows


def stability(d):
    # Same people at both visits and all four doses. Compare low, high and change.
    d = d.assign(error=d.p - d.rating)
    rows = []
    for col in ["nurovo_ridge", "n2p2_amplitude_z", "rating", "p", "error"]:
        panel = d.groupby(PANEL)[col].mean().unstack(["session", DOSE]).dropna()
        x = np.stack([panel[v][[1, 2, 3, 4]].values for v in [1, 2]], axis=1)
        ix = np.random.default_rng(34).integers(len(x), size=(N, len(x)))
        for label, pair in [("low", x[:, :, 0]), ("high", x[:, :, 3]),
                            ("high_minus_low", x[:, :, 3]-x[:, :, 0]), ("mean", x.mean(2))]:
            z = pair[ix]
            z -= z.mean(1, keepdims=True)
            corr = (z[:, :, 0]*z[:, :, 1]).mean(1)/z.std(1).prod(1)
            lo, hi = bounds(corr)
            rows.append(dict(metric=col, contrast=label, people=len(pair),
                             sd1=pair[:, 0].std(ddof=1), sd2=pair[:, 1].std(ddof=1),
                             r=np.corrcoef(pair.T)[0, 1], low=lo, high=hi))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    d = inputs()
    model = joblib.load(s.OUT / "nurovo_pain_score.joblib")["mean_model"]
    full = score(d, model, "full")
    results = evaluate(full, "random") + evaluate(full, "ordered") + evaluate(score(d, model, "past"), "past")
    stats = pd.DataFrame(results)
    stable = pd.DataFrame(stability(full))
    stats.to_csv(OUT / "validation.csv", index=False)
    stable.to_csv(OUT / "stability.csv", index=False)
    print(stats.pivot(index="model", columns="mode", values="mae").round(3))
    print(stable.round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
