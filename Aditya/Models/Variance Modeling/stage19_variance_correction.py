"""Stage 19: does accounting for the growing variance improve point prediction?

The fan is in Var(EEG score | intensity): it grows with intensity (Stages 3-4, and
plots/variance_vs_intensity_nurovo_vs_rating.png). Our models predict the other way,
target from EEG, so the methods are compared head-to-head on held-out subjects:

  ridge / hgb          baselines (linear mean, and a nonlinear mean via gradient boosting)
  ridge_wls / hgb_wls  inverse-variance weighted refit. sigma^2 is modeled as
                       log(resid^2) ~ quadratic(prediction) on INNER out-of-fold residuals,
                       back-transformed with Duan smearing; weights normalized to mean 1 and
                       clipped to [0.1, 10]
  gen_homo             generative inverse with ONE pooled sigma: score ~ N(mu(L), sigma^2)
  gen_hetero           generative inverse with sigma(L) per level: score ~ N(mu(L), sigma(L)^2),
                       prediction = posterior mean of L over the training levels, prior =
                       training level frequencies. gen_hetero vs. gen_homo isolates the effect
                       of modeling the fan itself.

Score for the generative models = ridge prediction (14 Stage 18 delta-z features). mu/sigma
are fit on inner out-of-fold scores, so they reflect held-out score noise, not in-sample fit.

Targets: laser_power (15 levels) and NRS rating (rounded to integer levels 0-10 for the
generative model's grid; all metrics use the unrounded rating). Outer CV: GroupKFold on
global_subject. Reads stage18_nrs_scored_trials.csv (rated trials, ratings already joined).

    python stage19_variance_correction.py
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, pearsonr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import stage18_review_feature_score as s18

IN = "stage18_nrs_scored_trials.csv"
PREFIX = "stage19"
FEATS = [f"{f}_z" for f in s18.FEATURES]
TARGETS = {"laser_power": 0.5, "rating": 1.0}   # target -> "within +/- tol" tolerance
N_SPLITS = 5


def ridge():
    return Ridge(alpha=1.0)


def hgb():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, l2_regularization=1.0,
                                         min_samples_leaf=50, random_state=0)


def inner_oof(make, X, y, g):
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=N_SPLITS).split(X, y, g):
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
    return pred


def wls_weights(pred_oof, y):
    """sigma^2(pred) from log(resid^2) ~ 1 + p + p^2, Duan-smeared; returns normalized, clipped 1/sigma^2."""
    P = sm.add_constant(np.column_stack([pred_oof, pred_oof ** 2]))
    fit = sm.OLS(np.log((y - pred_oof) ** 2 + 1e-6), P).fit()
    var = np.exp(fit.fittedvalues) * np.mean(np.exp(fit.resid))
    w = 1.0 / var
    return np.clip(w / w.mean(), 0.1, 10.0)


def generative(score_oof, y_grid, score_test, pooled):
    levels = np.sort(np.unique(y_grid))
    mu = np.array([score_oof[y_grid == lv].mean() for lv in levels])
    sd = np.array([score_oof[y_grid == lv].std(ddof=1) for lv in levels])
    if pooled:
        sd = np.full_like(sd, np.sqrt(np.mean((score_oof - mu[np.searchsorted(levels, y_grid)]) ** 2)))
    prior = np.array([(y_grid == lv).mean() for lv in levels])
    loglik = norm.logpdf(score_test[:, None], mu[None, :], sd[None, :]) + np.log(prior)[None, :]
    post = np.exp(loglik - loglik.max(1, keepdims=True))
    post /= post.sum(1, keepdims=True)
    return post @ levels


def run_target(df, target):
    X_all = df[FEATS].to_numpy()
    y_all = df[target].to_numpy(float)
    g_all = df["global_subject"].to_numpy()
    grid_all = np.round(y_all) if target == "rating" else y_all
    oof = {m: np.zeros(len(df)) for m in ["ridge", "ridge_wls", "hgb", "hgb_wls", "gen_homo", "gen_hetero"]}
    for k, (tr, te) in enumerate(GroupKFold(n_splits=N_SPLITS).split(X_all, y_all, g_all)):
        sc = StandardScaler().fit(X_all[tr])
        Xtr, Xte, ytr, gtr = sc.transform(X_all[tr]), sc.transform(X_all[te]), y_all[tr], g_all[tr]
        for name, make in (("ridge", ridge), ("hgb", hgb)):
            base = make().fit(Xtr, ytr)
            oof[name][te] = base.predict(Xte)
            p_in = inner_oof(make, Xtr, ytr, gtr)
            oof[f"{name}_wls"][te] = make().fit(Xtr, ytr, sample_weight=wls_weights(p_in, ytr)).predict(Xte)
            if name == "ridge":
                s_te = base.predict(Xte)
                oof["gen_homo"][te] = generative(p_in, grid_all[tr], s_te, pooled=True)
                oof["gen_hetero"][te] = generative(p_in, grid_all[tr], s_te, pooled=False)
        print(f"  {target}: fold {k + 1}/{N_SPLITS} done", flush=True)
    return oof


def summarize(df, target, oof, tol):
    y = df[target].to_numpy(float)
    q = pd.qcut(pd.Series(y).rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)])
    rows, reg = [], []
    for m, p in oof.items():
        e = p - y
        rows.append({"target": target, "model": m, "pearson_r": pearsonr(p, y)[0],
                     "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
                     f"within_tol": float(np.mean(np.abs(e) <= tol)), "tol": tol})
        mae_q = pd.Series(np.abs(e)).groupby(q.values).mean()
        reg.append({"target": target, "model": m, **mae_q.round(4).to_dict()})
    return pd.DataFrame(rows), pd.DataFrame(reg)


def main():
    df = pd.read_csv(IN).dropna(subset=FEATS + ["laser_power", "rating"]).reset_index(drop=True)
    print(f"{len(df)} trials, {df['global_subject'].nunique()} subjects")
    res, reg = [], []
    for target, tol in TARGETS.items():
        oof = run_target(df, target)
        r, q = summarize(df, target, oof, tol)
        res.append(r)
        reg.append(q)
        df = df.assign(**{f"pred_{target}_{m}": p for m, p in oof.items()})
    res, reg = pd.concat(res), pd.concat(reg)
    res.to_csv(f"{PREFIX}_cv_results.csv", index=False)
    reg.to_csv(f"{PREFIX}_mae_by_target_quintile.csv", index=False)
    df[["dataset", "global_subject", "epoch", "laser_power", "rating"]
       + [c for c in df.columns if c.startswith("pred_")]].to_csv(f"{PREFIX}_oof_predictions.csv", index=False)
    pd.set_option("display.width", 160)
    print("\nHeld-out subjects (GroupKFold), all trials:")
    print(res.round(4).to_string(index=False))
    print("\nMAE by quintile of the TRUE target (Q1 = lowest, Q5 = highest):")
    print(reg.to_string(index=False))
    print(f"\nsaved {PREFIX}_cv_results.csv, {PREFIX}_mae_by_target_quintile.csv, {PREFIX}_oof_predictions.csv")


if __name__ == "__main__":
    main()
