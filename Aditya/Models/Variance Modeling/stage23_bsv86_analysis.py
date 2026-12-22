"""Subject-aware intensity/variance replication on independent laser-pain EEG.

Run after stage23_bsv86_features.py. Primary: 1-second window, <=150 uV QC,
within-subject baseline-SD-normalized changes; Stage 18 ridge is the primary
Nurovo score. All score fitting/standardization is training-subject-only.
The original and expanded feature sets, rank/r-weighted scores, raw deltas,
600 ms windows, stricter/no amplitude QC, and early/late trials are checks.
"""
import argparse
import html
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "stage23_bsv86"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from stage1_baseline_normalization import base_feature_names
import stage18_review_feature_score as s18

KEYS = ["dataset", "global_subject", "epoch", "laser_power"]
META_KEYS = ["global_subject", "epoch"]
ORIGINAL = ["theta_power_abs", "theta_power_rel", "alpha_power_abs", "alpha_power_rel",
            "beta_power_abs", "beta_power_rel", "gamma_power_abs", "gamma_power_rel",
            "beta_alpha_ratio", "gamma_alpha_ratio", "theta_alpha_ratio", "peak_freq",
            "rms", "variance", "std", "hjorth_activity", "spectral_entropy", "hjorth_mobility",
            "hjorth_complexity", "sample_entropy"]
REVIEW = ["review_spectral_entropy" if f == "spectral_entropy" else f for f in s18.FEATURES]


def normalized(raw):
    d = raw.copy()
    extra = {}
    for f in base_feature_names(d.columns):
        b, r = d[f + "_baseline"], d[f + "_response"]
        sd = b.groupby(d.global_subject).transform("std")
        extra[f + "_delta_abs"] = r - b
        extra[f + "_z"] = ((r - b) / sd).replace([np.inf, -np.inf], np.nan)
        extra[f + "_personal_z"] = ((r - b.groupby(d.global_subject).transform("mean")) / sd).replace([np.inf, -np.inf], np.nan)
    return pd.concat([d, pd.DataFrame(extra)], axis=1)


def spearman(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(stats.spearmanr(x, y).statistic)


def scores(d, features, repeats=3):
    """Fixed feature families, no global outcome-based feature selection.

    Per-person baseline normalization uses unlabeled baseline windows; this
    assumes a batch of baseline EEG, not a baseline-naive first trial.
    Riemann distance to a cohort mean is descriptive only and excluded here.
    """
    families = {
        "original_ridge": [f + "_z" for f in ORIGINAL],
        "expanded_ridge": [f + "_z" for f in features if f not in REVIEW and f not in
                           ["riemann_dist_from_mean", "gamma_cz_low", "delta_power_abs", "delta_power_rel"]],
        "nurovo_ridge": [f + "_z" for f in REVIEW],
        "nurovo_rank": [f + "_z" for f in REVIEW],
        "nurovo_r_weighted": [f + "_z" for f in REVIEW],
        "personalized_ridge": [f + s for f in REVIEW for s in ["_z", "_personal_z"]],
        "nurovo_no_gamma_ridge": [f + "_z" for f in REVIEW if f != "gamma_cz"],
    }
    y = d.intensity_level.to_numpy(float)
    output, rows, weight_rows = {}, [], []
    for name, cols in families.items():
        predictions = np.zeros((len(d), repeats))
        for repeat in range(repeats):
            splitter = GroupKFold(n_splits=5, shuffle=True, random_state=23 + repeat)
            for fold, (tr, te) in enumerate(splitter.split(d, y, d.global_subject)):
                train = d.iloc[tr][cols]
                mu, sd = train.mean(), train.std().replace(0, 1)
                xt = ((train - mu) / sd).fillna(0).to_numpy()
                xe = ((d.iloc[te][cols] - mu) / sd).fillna(0).to_numpy()
                if name in ["nurovo_rank", "nurovo_r_weighted"]:
                    r = np.array([spearman(xt[:, j], y[tr]) for j in range(len(cols))])
                    r = np.nan_to_num(r)
                    ranks = stats.rankdata(np.abs(r), method="ordinal")
                    w = np.sign(r) * ranks if name == "nurovo_rank" else r
                    train_score, test_score = xt @ w, xe @ w
                else:
                    model = Ridge(alpha=1.0).fit(xt, y[tr])
                    w = model.coef_
                    train_score, test_score = model.predict(xt), model.predict(xe)
                predictions[te, repeat] = 50 + 10 * (test_score - train_score.mean()) / max(train_score.std(ddof=1), 1e-12)
                rows.append(dict(score=name, repeat=repeat, fold=fold, n_test=len(te),
                                 pearson_r=float(stats.pearsonr(test_score, y[te]).statistic),
                                 spearman_r=spearman(test_score, y[te])))
                if repeat == 0:
                    weight_rows.extend(dict(score=name, fold=fold, feature=c, weight=float(wi)) for c, wi in zip(cols, w))
        output[name] = predictions.mean(axis=1)
        output[name + "_fold_sd"] = predictions.std(axis=1)
        print(f"OOF {name}: r={stats.pearsonr(output[name], y).statistic:.3f}", flush=True)
    return pd.DataFrame(output, index=d.index), pd.DataFrame(rows), pd.DataFrame(weight_rows)


def adjust_order(d, cols):
    """Remove nuisance time/carryover terms while preserving subject-by-level means.

    Also returns residuals after removing those means, for within-person
    variance. Fixed effects are exploratory nuisance fits, not score training.
    """
    cov = d[["global_subject", "intensity_level", "trial_fraction", "previous_intensity", "previous_isi_s"]].copy()
    cov["previous_intensity"] = cov.previous_intensity.fillna(2)
    cov["previous_isi_s"] = cov.previous_isi_s.fillna(cov.previous_isi_s.median())
    base = patsy.dmatrix("0 + C(global_subject):C(intensity_level)", cov)
    nuisance = patsy.dmatrix("0 + C(intensity_level):trial_fraction + previous_intensity + previous_isi_s", cov)
    a = np.column_stack([base, nuisance])
    y = d[cols].replace([np.inf, -np.inf], np.nan)
    complete = y.notna().all()
    adjusted = pd.DataFrame(np.nan, index=d.index, columns=cols)
    residual = adjusted.copy()
    validcols = complete[complete].index
    if len(validcols):
        values = y[validcols].to_numpy()
        coef = np.linalg.lstsq(a, values, rcond=None)[0]
        adjusted.loc[:, validcols] = values - np.asarray(nuisance) @ coef[base.shape[1]:]
        residual.loc[:, validcols] = values - a @ coef
    for c in complete[~complete].index:
        ok = y[c].notna().to_numpy()
        if ok.sum() < 30:
            continue
        coef = np.linalg.lstsq(a[ok], y.loc[ok, c], rcond=None)[0]
        adjusted.loc[ok, c] = y.loc[ok, c] - np.asarray(nuisance)[ok] @ coef[base.shape[1]:]
        residual.loc[ok, c] = y.loc[ok, c] - a[ok] @ coef
    return adjusted, residual


def variance_table(d, cols, label, boots=4999, minimum_trials=8, level_values=None):
    """Bootstrap resamples entire participants, keeping supplied levels paired.

    Across-person variance uses each person's level mean (equal subject weights).
    Optional level_values supports other ordered dose grids; historical default is 1/2/3.
    Within-person variance uses each person's repeated trials at each level.
    Levene is a historical descriptive check; paired subject tests drive FDR.
    """
    rng = np.random.default_rng(2301)
    level_values = [1, 2, 3] if level_values is None else list(level_values)
    rows, levels = [], []
    for c in cols:
        sub = d[["global_subject", "intensity_level", c]].replace([np.inf, -np.inf], np.nan).dropna()
        grouped = sub.groupby(["global_subject", "intensity_level"])[c].agg(["mean", "var", "count"])
        means = grouped["mean"].unstack("intensity_level").reindex(columns=level_values)
        variances = grouped["var"].unstack("intensity_level").reindex(columns=level_values)
        counts = grouped["count"].unstack("intensity_level").reindex(columns=level_values)
        eligible = means.notna().all(axis=1) & (counts >= minimum_trials).all(axis=1)
        arr = means.loc[eligible].to_numpy()
        v = variances.loc[eligible].to_numpy()
        n = len(arr)
        if n < 10:
            continue
        level_var = arr.var(axis=0, ddof=1)
        ratio = level_var[-1] / level_var[0] if level_var[0] else np.nan
        boot = rng.integers(0, n, size=(boots, n))
        bvars = arr[boot].var(axis=1, ddof=1)
        bratio = bvars[:, -1] / np.maximum(bvars[:, 0], 1e-30)
        ci = np.quantile(bratio, [0.025, 0.975])
        deviations = np.abs(arr - np.median(arr, axis=0))
        # Participant-paired Brown-Forsythe-style high-low dispersion comparison.
        diff = deviations[:, -1] - deviations[:, 0]
        dispersion_test = stats.ttest_1samp(diff, 0)
        mean_test = stats.ttest_1samp(arr[:, -1] - arr[:, 0], 0)
        eta_ss = n * np.sum((arr.mean(axis=0) - arr.mean()) ** 2)
        eta2 = eta_ss / np.sum((arr - arr.mean()) ** 2)
        row = dict(analysis=label, metric=c, n_subjects=n, n_trials=len(sub),
                   between_var_ratio_high_low=ratio, between_ratio_ci_low=ci[0], between_ratio_ci_high=ci[1],
                   between_dispersion_p=float(dispersion_test.pvalue),
                   mean_high_minus_low=float((arr[:, -1] - arr[:, 0]).mean()), mean_p=float(mean_test.pvalue), eta2=eta2,
                   between_monotonic=bool(np.all(np.diff(level_var) > 0)),
                   levene_descriptive_p=float(stats.levene(*arr.T, center="median").pvalue))
        ok = np.all(np.isfinite(v) & (v > 0), axis=1)
        if ok.sum() >= 10:
            logratio = np.log(v[ok, -1] / v[ok, 0])
            bidx = rng.integers(0, len(logratio), size=(boots, len(logratio)))
            wci = np.exp(np.quantile(logratio[bidx].mean(axis=1), [0.025, 0.975]))
            row.update(within_n_subjects=int(ok.sum()), within_geomean_var_ratio=float(np.exp(logratio.mean())),
                       within_ratio_ci_low=wci[0], within_ratio_ci_high=wci[1],
                       within_variance_p=float(stats.ttest_1samp(logratio, 0).pvalue),
                       within_fraction_increasing=float(np.mean(logratio > 0)))
        rows.append(row)
        for i, level in enumerate(level_values):
            levels.append(dict(analysis=label, metric=c, intensity_level=level, n_subjects=n,
                               subject_mean=float(arr[:, i].mean()), between_sd=float(np.sqrt(level_var[i])),
                               between_variance=float(level_var[i]), within_mean_variance=float(np.nanmean(v[:, i])),
                               within_geomean_sd=float(np.exp(np.mean(np.log(v[ok, i]))/2)) if ok.any() else np.nan,
                               within_median_sd=float(np.nanmedian(np.sqrt(v[:, i])))))
    result = pd.DataFrame(rows)
    if len(result):
        for p in ["between_dispersion_p", "within_variance_p", "mean_p"]:
            result[p.replace("_p", "_q")] = np.nan
            # Score hypotheses and feature families are separate multiple-testing families.
            isscore = result.metric.str.startswith(("nurovo_", "original_ridge", "expanded_ridge", "personalized_ridge"))
            for mask in [isscore, ~isscore]:
                valid = mask & result[p].notna()
                if valid.any():
                    result.loc[valid, p.replace("_p", "_q")] = multipletests(result.loc[valid, p], method="fdr_bh")[1]
    return result, pd.DataFrame(levels)


def habituation(d, cols):
    rows = []
    for c in cols:
        for level, part in d.groupby("intensity_level"):
            slopes = []
            for _, g in part.groupby("global_subject"):
                ok = g[c].notna()
                if ok.sum() >= 8:
                    slopes.append(np.polyfit(g.loc[ok, "trial_fraction"], g.loc[ok, c], 1)[0])
            if len(slopes) >= 10:
                t = stats.ttest_1samp(slopes, 0)
                se = stats.sem(slopes)
                half = stats.t.ppf(0.975, len(slopes) - 1) * se
                rows.append(dict(metric=c, intensity_level=level, n_subjects=len(slopes),
                                 mean_session_slope=np.mean(slopes), ci_low=np.mean(slopes)-half,
                                 ci_high=np.mean(slopes)+half, p=t.pvalue,
                                 fraction_declining=np.mean(np.array(slopes) < 0)))
    df = pd.DataFrame(rows)
    df["q"] = multipletests(df.p.fillna(1), method="fdr_bh")[1]
    return df


def correlations(d, cols):
    rows = []
    for c in cols:
        for target in ["intensity_level", "rating"]:
            sub = d[["global_subject", c, target]].dropna()
            within = sub.groupby("global_subject").apply(lambda g: spearman(g[c], g[target]), include_groups=False).dropna()
            rows.append(dict(metric=c, target=target, n_trials=len(sub), n_subjects=sub.global_subject.nunique(),
                             pearson_r=stats.pearsonr(sub[c], sub[target]).statistic,
                             spearman_r=spearman(sub[c], sub[target]), within_person_rho=within.mean()))
    return pd.DataFrame(rows)


def analyze_window(window, boots):
    raw = pd.read_csv(OUT / f"features_combined_{window}.csv")
    meta = pd.read_csv(OUT / "epoch_metadata.csv")
    all_d = raw.merge(meta.drop(columns=["dataset", "laser_power"]), on=META_KEYS, validate="one_to_one")
    exposure = pd.read_csv(OUT / "perception_block_order.csv")
    all_d = all_d.merge(exposure[["global_subject", "block_position", "prior_laser_count", "elapsed_minutes"]],
                        on="global_subject", validate="many_to_one")
    features = base_feature_names(raw.columns)
    primary = normalized(all_d[all_d.qc_keep].copy().reset_index(drop=True))
    sc, cv, weights = scores(primary, features)
    d = pd.concat([primary, sc], axis=1)
    d.to_csv(OUT / f"scored_trials_{window}.csv", index=False)
    cv.to_csv(OUT / f"score_cv_{window}.csv", index=False)
    weights.to_csv(OUT / f"score_fold_weights_{window}.csv", index=False)
    scorecols = [c for c in sc if not c.endswith("_fold_sd")]
    zcols = [f + "_z" for f in features] + scorecols
    all_tables, all_levels = [], []
    def save_variance(frame, cols, name, nboots=boots, mintrials=8):
        table, perlevel = variance_table(frame, cols, name, nboots, mintrials)
        all_tables.append(table)
        all_levels.append(perlevel)
    save_variance(d, zcols, "primary_z")
    # One common training reference for every tested participant checks whether
    # differences between cross-validation models created an apparent spread trend.
    people = np.array(sorted(d.global_subject.unique()))
    rng = np.random.default_rng(23)
    rng.shuffle(people)
    train_mask = d.global_subject.isin(people[:len(people)//2])
    cols = [f + "_z" for f in REVIEW]
    train = d.loc[train_mask, cols]
    mu, sd = train.mean(), train.std().replace(0, 1)
    xt = ((train-mu)/sd).fillna(0)
    model = Ridge(alpha=1).fit(xt, d.loc[train_mask, "intensity_level"])
    tr_score = model.predict(xt)
    holdout = d.loc[~train_mask].copy()
    pred = model.predict(((holdout[cols]-mu)/sd).fillna(0))
    holdout["nurovo_ridge"] = 50 + 10 * (pred-tr_score.mean())/tr_score.std(ddof=1)
    holdout[["global_subject", "epoch", "intensity_level", "nurovo_ridge"]].to_csv(OUT / f"common_reference_holdout_{window}.csv", index=False)
    save_variance(holdout, ["nurovo_ridge"], "common_reference_holdout")
    adjusted, residual = adjust_order(d, zcols)
    for name, values in [("order_adjusted_z", adjusted), ("within_residual_z", residual)]:
        frame = d[["global_subject", "intensity_level"]].join(values)
        save_variance(frame, zcols, name)
    # Raw-scale changes check whether baseline normalization created the variance trend.
    save_variance(d, [f + "_delta_abs" for f in features], "raw_delta", min(boots, 1999))
    save_variance(d, [f + "_baseline" for f in features], "baseline_control", min(boots, 1999))
    save_variance(d, [f + "_response" for f in features], "raw_response", min(boots, 1999))
    for name, frame in [("strict_100uv", d[d.qc_keep_100uv]),
                        ("perception_first_block", d[d.block_position == 1]),
                        ("exclude_first_10", d[d.trial_order > 10]),
                        ("early_half", d[d.trial_order <= 30]), ("late_half", d[d.trial_order > 30]),
                        ("rating_comment_after_1250ms", d[d.rating_latency_s > 1.25])]:
        save_variance(frame, zcols, name, min(boots, 1999), mintrials=4)
    # Separate across-person prior-exposure control; subject-by-level fixed effects
    # cannot identify a covariate that is constant within each subject/level.
    exposure_adjusted = d.copy()
    means = d.groupby(["global_subject", "intensity_level"])[zcols].mean().reset_index()
    means = means.merge(exposure[["global_subject", "prior_laser_count"]], on="global_subject")
    for level in [1, 2, 3]:
        group = means[means.intensity_level == level]
        x = group.prior_laser_count.to_numpy(float)
        x -= x.mean()
        slope = np.linalg.lstsq(x[:, None], group[zcols].to_numpy(), rcond=None)[0][0]
        sel = exposure_adjusted.intensity_level == level
        exposure_adjusted.loc[sel, zcols] -= (exposure_adjusted.loc[sel, "prior_laser_count"].to_numpy()-group.prior_laser_count.mean())[:, None]*slope
    save_variance(exposure_adjusted, zcols, "prior_exposure_adjusted", min(boots, 1999))
    # Same OOF predictions restricted to QC subsets above; the no-rejection score is refit separately.
    all_d = normalized(all_d.reset_index(drop=True))
    all_sc, all_cv, _ = scores(all_d, features, repeats=1)
    all_sc.to_csv(OUT / f"no_rejection_scores_{window}.csv", index=False)
    no_rej = pd.concat([all_d.reset_index(drop=True), all_sc], axis=1)
    save_variance(no_rej, zcols, "no_amplitude_rejection", min(boots, 1999))
    var = pd.concat(all_tables, ignore_index=True)
    levels = pd.concat(all_levels, ignore_index=True)
    var.to_csv(OUT / f"variance_tests_{window}.csv", index=False)
    levels.to_csv(OUT / f"per_level_spread_{window}.csv", index=False)
    habits = habituation(d, zcols + ["rating"])
    habits.to_csv(OUT / f"habituation_{window}.csv", index=False)
    correlations(d, scorecols).to_csv(OUT / f"score_correlations_{window}.csv", index=False)
    retention = all_d.groupby("intensity_level").agg(n=("epoch", "size"), retained=("qc_keep", "sum"), strict_retained=("qc_keep_100uv", "sum"))
    retention.to_csv(OUT / "retention_by_intensity.csv")
    # Subject/level means, repeated trials and baselines retained for direct follow-up.
    d.groupby(["global_subject", "intensity_level"])[zcols].agg(["mean", "std", "count"]).to_csv(OUT / f"subject_level_{window}.csv")
    return d, var, levels, habits


def plots_and_report(d, var, levels, habits, short_var):
    focus = ["nurovo_ridge", "nurovo_rank", "nurovo_r_weighted", "original_ridge", "expanded_ridge", "personalized_ridge"]
    primary = var[(var.analysis == "primary_z") & var.metric.isin(focus)]
    primary_corr = pd.read_csv(OUT / "score_correlations_1s.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for c, color in [("nurovo_ridge", "#256abf"), ("nurovo_rank", "#e47736"), ("expanded_ridge", "#38866b")]:
        g = levels[(levels.analysis == "primary_z") & (levels.metric == c)]
        axes[0].plot(g.intensity_level, g.subject_mean, "o-", label=c, color=color)
        axes[1].plot(g.intensity_level, g.between_sd, "o-", color=color)
        axes[2].plot(g.intensity_level, g.within_median_sd, "o-", color=color)
    for ax, title in zip(axes, ["Mean score", "Across-person SD of level means", "Median within-person trial SD"]):
        ax.set(title=title, xlabel="Individually calibrated intensity level", xticks=[1, 2, 3], xticklabels=["Low", "Medium", "High"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "score_intensity_spread.png", dpi=180)
    plt.close(fig)
    feature_rows = var[(var.analysis == "primary_z") & var.metric.str.endswith("_z")].copy()
    selected = feature_rows.sort_values("within_geomean_var_ratio", ascending=False).head(18).sort_values("within_geomean_var_ratio")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.errorbar(selected.within_geomean_var_ratio, np.arange(len(selected)),
                xerr=np.array([selected.within_geomean_var_ratio-selected.within_ratio_ci_low,
                              selected.within_ratio_ci_high-selected.within_geomean_var_ratio]), fmt="o", color="#256abf")
    ax.set_yticks(np.arange(len(selected)), selected.metric)
    ax.axvline(1, color="gray", linestyle="--")
    ax.set(xlabel="High / low within-person variance ratio (geometric mean; 95% subject-bootstrap CI)",
           title="Largest variance ratios among EEG features (descriptive ranking)")
    fig.tight_layout()
    fig.savefig(OUT / "feature_variance_ratios.png", dpi=180)
    plt.close(fig)
    summary = {
        "dataset": "OSF bsv86, Paradigm1_Perception", "n_subjects": int(d.global_subject.nunique()),
        "n_primary_trials": len(d), "n_features": int(len(feature_rows)),
        "feature_within_variance_increases_fdr": int(((feature_rows.within_variance_q < 0.05) & (feature_rows.within_geomean_var_ratio > 1)).sum()),
        "feature_between_variance_increases_fdr": int(((feature_rows.between_dispersion_q < 0.05) & (feature_rows.between_var_ratio_high_low > 1)).sum()),
        "primary_scores": json.loads(primary.to_json(orient="records")),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    displaycols = ["metric", "n_subjects", "between_var_ratio_high_low", "between_ratio_ci_low", "between_ratio_ci_high",
                   "between_dispersion_q", "within_geomean_var_ratio", "within_ratio_ci_low", "within_ratio_ci_high", "within_variance_q"]
    sensitivities = var[var.metric == "nurovo_ridge"][ ["analysis"] + displaycols]
    short = short_var[short_var.metric == "nurovo_ridge"][["analysis"] + displaycols]
    h = habits[habits.metric.isin(["nurovo_ridge", "rating"])]
    ridge = primary[primary.metric == "nurovo_ridge"].iloc[0]
    ridge_r = primary_corr[(primary_corr.metric == "nurovo_ridge") & (primary_corr.target == "intensity_level")].pearson_r.iloc[0]
    mixed = pd.read_csv(OUT / "stage4_random_slopes.csv") if (OUT / "stage4_random_slopes.csv").exists() else pd.DataFrame()
    body = f"""<!doctype html><html><head><meta charset="utf-8"><title>Independent nociceptive EEG replication — bsv86</title>
    <style>body{{font:16px system-ui;max-width:1400px;margin:36px auto;padding:0 24px;color:#18314b}}table{{border-collapse:collapse;font-size:12px}}td,th{{padding:7px;border-bottom:1px solid #ddd;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{max-width:100%}}.scroll{{overflow:auto}}p{{max-width:1000px;line-height:1.6}}</style></head><body>
    <h1>Independent laser-pain EEG: intensity and variance</h1>
    <p><strong>The strong, general variance-growth finding did not replicate.</strong>
    The Stage 18 ridge score's high/low variance ratio was {ridge.between_var_ratio_high_low:.2f} across people
    (95% CI {ridge.between_ratio_ci_low:.2f}–{ridge.between_ratio_ci_high:.2f}) and {ridge.within_geomean_var_ratio:.2f}
    within people (95% CI {ridge.within_ratio_ci_low:.2f}–{ridge.within_ratio_ci_high:.2f}).
    Both intervals include 1. Held-out intensity correlation was weak (r = {ridge_r:.3f}), limiting the
    strength of a negative replication conclusion. This does not establish that variance never grows.</p>
    <p>{len(d)} retained trials from {d.global_subject.nunique()} participants; {len(feature_rows)} feature measures.
    Source: <a href="https://osf.io/bsv86/">Brain mediators of pain</a>,
    <a href="https://www.nature.com/articles/s41467-018-06875-x">Tiemann et al. (2018)</a>.
    Only the perception condition is analyzed. Levels are individually calibrated low/medium/high, not common Joule doses.</p>
    <p>The primary Nurovo score is the Stage 18 14-feature ridge recipe, refit on independent training participants.
    Predictions average three shuffled five-fold subject-held-out fits. All feature scaling, ranks, signs and score scaling
    use training participants only; no global supervised feature selection is used. Scores use a 50 + 10 SD reference scale.
    Baseline normalization uses the batch of each person's unlabeled pre-stimulus windows.</p>
    <p>Preprocessing starts from checksum-verified 1000 Hz raw EEG with a 250 Hz acquisition low-pass.
    Continuous filtering: 0.5–120 Hz, 50 Hz notch, resample to 500 Hz, restore FCz then average reference,
    label-blind bad-channel interpolation and ICA EOG correction. Epochs align to L1 (actual laser),
    not S1/S2/S3 (command about one second earlier). Baseline: −1 to 0 s; response: 0 to 1 s.
    Primary amplitude limit: ±150 µV over scalp channels; retained counts by intensity are supplied separately.</p>
    <p>The raw files contain 62 recorded scalp channels, two EOG channels and auxiliary recordings;
    FCz is restored as the original reference. All 51 ICA fits converged. The preparation is an automated
    independent pipeline, not a reproduction of the authors' manual artifact decisions.</p>
    <img src="event_alignment_and_bandwidth.png" alt="Laser-locked Cz response and EEG spectrum beyond 30 Hz">
    <h2>Score results</h2><img src="score_intensity_spread.png"><div class="scroll">{primary[displaycols].to_html(index=False, float_format=lambda x:f'{x:.4g}')}</div>
    <div class="scroll">{primary_corr.to_html(index=False,float_format=lambda x:f'{x:.4g}')}</div>
    <p>Across-person variance is the variance of participant-specific level means, with equal participant weights.
    Within-person variance is repeated-trial variance at each intensity; ratios are combined on the log scale.
    Intervals resample whole participants, retaining all three paired levels. Across-person significance uses a
    participant-paired Brown–Forsythe-style comparison of absolute median deviations; within-person significance
    uses a paired t-test of log trial variances. Benjamini–Hochberg FDR is applied separately to feature and score
    families in each analysis. Historical Levene p-values are descriptive because they ignore level pairing.
    A rising mean alone does not establish rising variance.</p>
    <h2>Feature variance</h2><p>{summary['feature_within_variance_increases_fdr']} / {len(feature_rows)} features show increased within-person variance at q &lt; .05;
    {summary['feature_between_variance_increases_fdr']} / {len(feature_rows)} show increased across-person dispersion at q &lt; .05.
    These are feature measures, several correlated or mathematically redundant, not independent discoveries.</p>
    <p>The one across-person feature finding is exploratory 1–4 Hz absolute delta power normalized to baseline SD.
    With short windows this can reflect the evoked waveform as well as oscillatory activity; it is not evidence
    for widespread band-by-band variance growth. Original Stage 1, expanded Stage 17 and review Stage 18
    features are supplied alongside added delta-band and low-gamma diagnostic measures. The expanded score
    uses only the Stage 17 family, excluding cohort-referenced Riemannian distance.</p>
    <img src="feature_variance_ratios.png"><div class="scroll">{feature_rows[displaycols].to_html(index=False,float_format=lambda x:f'{x:.4g}')}</div>
    <h2>Habituation and sensitivity checks</h2><div class="scroll">{h.to_html(index=False,float_format=lambda x:f'{x:.4g}')}</div>
    <p>Trial-order slopes are estimated separately within each person's intensity level. Order adjustment removes
    intensity-specific linear time trends, previous intensity and inter-stimulus interval while preserving
    subject-by-level means. Within-residual analysis additionally removes those means. Sensitivity subsets
    reuse primary OOF predictions; the no-rejection model is refit using one subject-grouped five-fold split.
    Prior exposure is reconstructed from the timestamps and laser counts of all four experimental tasks.
    The first-block subset contains participants who performed perception before the other tasks.
    The prior-exposure adjustment removes level-specific linear associations between subject means and prior laser count;
    it is a sensitivity analysis, not a causal removal of habituation.</p>
    <div class="scroll">{sensitivities.to_html(index=False,float_format=lambda x:f'{x:.4g}')}</div>
    <h3>600 ms window sensitivity</h3><div class="scroll">{short.to_html(index=False,float_format=lambda x:f'{x:.4g}')}</div>
    <h2>Historical mixed-model follow-up</h2><div class="scroll">{mixed.to_html(index=False,float_format=lambda x:f'{x:.4g}')}</div>
    <p>Random-slope comparisons use finite, converged maximum-likelihood fits. The two-degree-of-freedom
    likelihood-ratio p-values are approximate because variance components lie on a parameter boundary.
    Mean-response mixed-model results are in <a href="stage1_mixed_mean_results.csv">the Stage 1 table</a>;
    a significant mean response should not be confused with heteroscedasticity.</p>
    <p>Some manually added rating comments occur within 1 s; comment time is not a precise speech-onset measure.
    The 600 ms response window and delayed-comment subset probe possible contamination. The shorter window
    changes spectral resolution and time-bin lengths. A randomized/interleaved design and moved stimulation
    sites mitigate adaptation but cannot prove its absence. Only three calibrated levels limit inference about
    a continuous dose–variance law or absolute intensity across people. Gamma remains vulnerable to muscle
    artifacts; ICA, amplitude checks and no-gamma score comparisons are controls, not proof of a cortical source.
    Delta estimates from 0.6–1 s windows are exploratory. Cohort-referenced Riemannian distance is descriptive
    and excluded from OOF score training.</p>
    <p>Detailed machine-readable results: <a href="variance_tests_1s.csv">variance tests</a>,
    <a href="per_level_spread_1s.csv">per-level spreads</a>, <a href="score_correlations_1s.csv">score correlations</a>,
    <a href="habituation_1s.csv">trial-order tests</a>, <a href="retention_by_intensity.csv">QC retention</a>.
    Frozen Zhao model transfer, raw CNN training and clinical validation are not claimed by this replication.</p></body></html>"""
    (OUT / "report.html").write_text(body, encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bootstrap", type=int, default=4999)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    required = [OUT / "features_combined_600ms.csv", OUT / "perception_block_order.csv"]
    while not all(p.exists() for p in required):
        if not a.watch:
            raise SystemExit("Prepare both feature windows and audit block order first")
        time.sleep(10)
    with threadpool_limits(limits=2):
        if a.report_only:
            plots_and_report(pd.read_csv(OUT / "scored_trials_1s.csv"),
                             pd.read_csv(OUT / "variance_tests_1s.csv"),
                             pd.read_csv(OUT / "per_level_spread_1s.csv"),
                             pd.read_csv(OUT / "habituation_1s.csv"),
                             pd.read_csv(OUT / "variance_tests_600ms.csv"))
            return
        d, v, l, h = analyze_window("1s", a.bootstrap)
        _, sv, _, _ = analyze_window("600ms", min(a.bootstrap, 1999))
        plots_and_report(d, v, l, h, sv)


if __name__ == "__main__":
    main()
