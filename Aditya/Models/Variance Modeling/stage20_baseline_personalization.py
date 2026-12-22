"""Stage 20: can a person's own baseline EEG stand in for rated calibration trials?

Stage 19 found the error that survives trial averaging is mostly a stable per-person
offset, and that a few rated calibration trials remove part of it. The target
deployment has each person's baseline (pre-stimulus, resting) EEG but no rated
stimuli, so this asks whether the baseline recording alone can predict that offset.

Person baseline profile = mean and SD of each of Stage 18's 14 metrics across that
person's baseline windows (28 numbers; no stimulus, rating or intensity involved).

Models, all gradient boosting (Stage 19's best), GroupKFold on global_subject:
  A  trial            14 trial delta-z features (Stage 19 baseline)
  B  trial+dataset    A + dataset one-hot. CONTROL: how much any extra person-level
                      input gains just by identifying the study (equipment, protocol,
                      and in 7/9 datasets the fixed intensity each person received)
  C  trial+profile    A + person baseline profile
  D  trial+dataset+profile   C + dataset one-hot; D vs. B = what the profile adds
                      beyond study identity, the number that matters
  E  two-stage        A's prediction + ridge-predicted person offset from the profile
                      (fit to inner out-of-fold mean residuals per person); the simple,
                      deployable "baseline calibration" formula
  F  personal-z       14 features re-expressed against the person's baseline
                      distribution, (response - person baseline mean) / person baseline
                      SD, instead of this trial's own baseline, + profile + dataset

Reported for all 9 datasets and for the 124-subject within-subject cohort (ds005293 +
ds005473, many intensities per person), where intensity is not given away by a
person's study.

    python stage20_baseline_personalization.py
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import stage18_review_feature_score as s18

PREFIX = "stage20"
TRIAL = [f"{f}_z" for f in s18.FEATURES]
TARGETS = {"laser_power": 0.5, "rating": 1.0}
WITHIN = ["ds005293", "ds005473"]
N_SPLITS = 5


def hgb():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, l2_regularization=1.0,
                                         min_samples_leaf=50, random_state=0)


def load():
    raw = pd.read_csv("stage18_features.csv")
    scored = pd.read_csv("stage18_nrs_scored_trials.csv")
    keys = ["dataset", "global_subject", "epoch"]
    base = [f"{f}_baseline" for f in s18.FEATURES]
    g = raw.groupby("global_subject")[base]
    prof = pd.concat([g.mean().add_suffix("_pmean"), g.std().add_suffix("_psd")], axis=1).reset_index()
    pz = raw[keys].copy()
    for f in s18.FEATURES:
        m = raw.groupby("global_subject")[f"{f}_baseline"].transform("mean")
        s = raw.groupby("global_subject")[f"{f}_baseline"].transform("std")
        pz[f"{f}_pz"] = (raw[f"{f}_response"] - m) / s.replace(0, np.nan)
    df = scored.merge(pz, on=keys, validate="one_to_one").merge(prof, on="global_subject", validate="many_to_one")
    ds = pd.get_dummies(df["dataset"], prefix="ds", dtype=float)
    df = pd.concat([df, ds], axis=1)
    df = df.dropna(subset=TRIAL + ["laser_power", "rating"]).reset_index(drop=True)
    return df, [c for c in prof.columns if c != "global_subject"], list(ds.columns)


def two_stage(df, tr, te, target, prof_cols):
    """A + ridge(profile -> person offset). Offsets are inner-OOF mean residuals per person."""
    X, y, g = df[TRIAL].to_numpy(), df[target].to_numpy(float), df["global_subject"].to_numpy()
    inner = np.zeros(len(tr))
    for a, b in GroupKFold(n_splits=N_SPLITS).split(X[tr], y[tr], g[tr]):
        inner[b] = hgb().fit(X[tr][a], y[tr][a]).predict(X[tr][b])
    res = pd.DataFrame({"s": g[tr], "res": y[tr] - inner}).groupby("s")["res"].mean()
    P = df.iloc[tr].groupby("global_subject")[prof_cols].first().loc[res.index]
    sc = StandardScaler().fit(P)
    off_model = Ridge(alpha=10.0).fit(sc.transform(P), res.to_numpy())
    off_te = off_model.predict(sc.transform(df.iloc[te][prof_cols].to_numpy()))
    return hgb().fit(X[tr], y[tr]).predict(X[te]) + off_te


def metrics(p, y, tol, subj):
    e = p - y
    d = pd.DataFrame({"s": subj, "p": p, "y": y})
    rho = [spearmanr(g["p"], g["y"])[0] for _, g in d.groupby("s") if g["y"].nunique() >= 3]
    rho = [r for r in rho if np.isfinite(r)]
    return {"pearson_r": pearsonr(p, y)[0], "mae": float(np.mean(np.abs(e))),
            "within_tol": float(np.mean(np.abs(e) <= tol)),
            "within_person_rho": float(np.mean(rho)) if rho else np.nan}


def main():
    df, prof, dsc = load()
    print(f"{len(df)} trials, {df['global_subject'].nunique()} subjects, {len(prof)} profile features")
    pz = [f"{f}_pz" for f in s18.FEATURES]
    sets = {"A_trial": TRIAL, "B_trial+dataset": TRIAL + dsc, "C_trial+profile": TRIAL + prof,
            "D_trial+dataset+profile": TRIAL + dsc + prof, "F_personal_z+profile+dataset": pz + prof + dsc}
    rows = []
    for target, tol in TARGETS.items():
        y = df[target].to_numpy(float)
        oof = {k: np.zeros(len(df)) for k in list(sets) + ["E_two_stage"]}
        for k, (tr, te) in enumerate(GroupKFold(n_splits=N_SPLITS).split(df, y, df["global_subject"])):
            for name, cols in sets.items():
                X = df[cols].to_numpy(float)
                oof[name][te] = hgb().fit(X[tr], y[tr]).predict(X[te])
            oof["E_two_stage"][te] = two_stage(df, tr, te, target, prof)
            print(f"  {target}: fold {k + 1}/{N_SPLITS}", flush=True)
        for cohort, mask in (("all_9_datasets", np.ones(len(df), bool)),
                             ("within_subject_124", df["dataset"].isin(WITHIN).to_numpy())):
            for name, p in oof.items():
                rows.append({"target": target, "cohort": cohort, "model": name, "tol": tol,
                             **metrics(p[mask], y[mask], tol, df["global_subject"].to_numpy()[mask])})
        df[[f"pred_{target}_{n}" for n in oof]] = np.column_stack(list(oof.values()))
    res = pd.DataFrame(rows)
    res.to_csv(f"{PREFIX}_cv_results.csv", index=False)
    df[["dataset", "global_subject", "epoch", "laser_power", "rating"]
       + [c for c in df.columns if c.startswith("pred_")]].to_csv(f"{PREFIX}_oof_predictions.csv", index=False)
    pd.set_option("display.width", 170)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
