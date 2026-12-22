"""Historical mean-response / random-slope follow-up for the bsv86 replication.

Reuses Stage 1 mixed models, then reproduces Stage 4 random-intercept/slope
comparisons without its assumption of >=4 intensity levels for curvature.
The subject-aware variance tables in stage23_bsv86_analysis.py are primary.
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "stage23_bsv86"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits
from stage1_intensity_analysis import fit_one
from stage1_baseline_normalization import base_feature_names


def fit_mixed(model):
    """Reject singular infinite-likelihood solutions rather than reporting a false LRT."""
    result = model.fit(reml=False, method="lbfgs")
    if not np.isfinite(result.llf) or not result.converged:
        result = model.fit(reml=False, method="powell")
    if not np.isfinite(result.llf) or not result.converged:
        raise RuntimeError("Mixed model did not obtain a finite converged likelihood")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true")
    a = ap.parse_args()
    # The variance output is written after the scored trial table is complete.
    while not (OUT / "variance_tests_1s.csv").exists():
        if not a.watch:
            raise SystemExit("Run the primary analysis first")
        time.sleep(10)
    d = pd.read_csv(OUT / "scored_trials_1s.csv")
    features = base_feature_names(d.columns)
    mean_rows = []
    with threadpool_limits(limits=2), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not (OUT / "stage1_mixed_mean_results.csv").exists():
            for f in features:
                for norm in ["z", "delta_abs"]:
                    row = fit_one(d, f, norm)
                    if row is not None:
                        mean_rows.append(row)
                print(f"Mixed models: {f}", flush=True)
            mean = pd.DataFrame(mean_rows)
            mean["q_linear"] = np.nan
            for norm, group in mean.groupby("normalization"):
                mean.loc[group.index, "q_linear"] = multipletests(group.p_linear, method="fdr_bh")[1]
            mean.to_csv(OUT / "stage1_mixed_mean_results.csv", index=False)
        comparisons = []
        for score in ["nurovo_ridge", "nurovo_rank", "expanded_ridge"]:
            for adjusted in [False, True]:
                formula = f"{score} ~ intensity_level"
                if adjusted:
                    formula += " * trial_fraction + intensity_level * prior_laser_count"
                m0 = fit_mixed(smf.mixedlm(formula, d, groups=d.global_subject))
                m1 = fit_mixed(smf.mixedlm(formula, d, groups=d.global_subject, re_formula="~intensity_level"))
                if m1.llf < m0.llf - 1e-4:
                    m1 = smf.mixedlm(formula, d, groups=d.global_subject, re_formula="~intensity_level").fit(reml=False, method="powell")
                if not np.isfinite(m1.llf) or m1.llf < m0.llf - 1e-4:
                    raise RuntimeError("Random slope fit worse than nested intercept model")
                lr = max(0, 2 * (m1.llf-m0.llf))
                comparisons.append(dict(score=score, order_adjusted=adjusted, converged_intercept=bool(m0.converged),
                                         converged_slopes=bool(m1.converged), lr_stat=lr,
                                         approximate_boundary_lrt_p=float(stats.chi2.sf(lr, 2)),
                                         loglike_intercept=float(m0.llf), loglike_slopes=float(m1.llf),
                                         intercept_variance=float(m1.cov_re.iloc[0,0]),
                                         slope_variance=float(m1.cov_re.loc["intensity_level", "intensity_level"]),
                                         residual_variance=float(m1.scale),
                                         population_slope=float(m1.fe_params["intensity_level"])))
                if not adjusted:
                    blup = pd.DataFrame({"global_subject": list(m1.random_effects),
                                         "slope_blup": [v["intensity_level"] for v in m1.random_effects.values()]})
                    blup["fitted_slope"] = blup.slope_blup + m1.fe_params.intensity_level
                    blup.to_csv(OUT / f"{score}_subject_slopes.csv", index=False)
                    baseline = d.groupby("global_subject")[[f + "_baseline" for f in features]].mean()
                    merged = blup.merge(baseline, on="global_subject")
                    rows = []
                    for f in features:
                        sub = merged[[f + "_baseline", "fitted_slope"]].dropna()
                        r, p = stats.spearmanr(sub.iloc[:,0], sub.fitted_slope)
                        rows.append(dict(feature=f, spearman_r=float(r), p=float(p), n_subjects=len(sub)))
                    diffs = pd.DataFrame(rows)
                    diffs["q"] = multipletests(diffs.p.fillna(1), method="fdr_bh")[1]
                    diffs.to_csv(OUT / f"{score}_baseline_individual_differences.csv", index=False)
                print(f"Random slope model: {score}, adjusted={adjusted}", flush=True)
        pd.DataFrame(comparisons).to_csv(OUT / "stage4_random_slopes.csv", index=False)


if __name__ == "__main__":
    main()
