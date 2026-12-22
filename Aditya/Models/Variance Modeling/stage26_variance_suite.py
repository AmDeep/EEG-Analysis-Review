"""Shared feature-variance and heteroscedasticity tests for every dataset.

Two complementary views, both on the same trials:

1. variance ratios (stage23_bsv86_analysis.variance_table): highest/lowest dose
   ratio of the ACROSS-person variance of person means, and the geometric mean
   WITHIN-person trial-variance ratio. Participant bootstrap CIs.
2. heteroscedasticity in the historical Stage 4 sense: residuals after removing
   each person's offset (random-intercept-like) and the average dose effect are
   squared and regressed on dose (Breusch-Pagan style, scaled so the slope is the
   fractional change in residual variance from lowest to highest dose), with
   person-clustered standard errors because trials are not independent. A
   within-person version removes each person-by-dose mean first, so it only sees
   trial-to-trial noise; the "total" version also absorbs people's differing
   dose slopes. Levene (median) across doses is descriptive (ignores clustering).
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

SCORE_PREFIXES = ('nurovo_', 'original_ridge', 'expanded_ridge', 'personalized_ridge')


def eligible_people(d, level_values, minimum=8, subject='global_subject'):
    n = d.groupby([subject, 'intensity_level']).size().unstack().reindex(columns=level_values)
    return n.index[(n >= minimum).all(axis=1)]


def heteroscedasticity(d, cols, label, level_values, minimum=8, subject='global_subject'):
    levels = list(level_values)
    position = {lv: i / (len(levels) - 1) for i, lv in enumerate(levels)}
    rows = []
    for c in cols:
        sub = d[[subject, 'intensity_level', c]].replace([np.inf, -np.inf], np.nan).dropna()
        sub = sub[sub.intensity_level.isin(levels)]
        sub = sub[sub[subject].isin(eligible_people(sub, levels, minimum, subject))]
        if sub[subject].nunique() < 10:
            continue
        y = sub[c].to_numpy(float)
        y = (y - y.mean()) / (y.std() or 1)
        cell = pd.Series(y, index=sub.index).groupby([sub[subject], sub.intensity_level]).transform('mean').to_numpy()
        person = pd.Series(y, index=sub.index).groupby(sub[subject]).transform('mean').to_numpy()
        dose = pd.Series(y, index=sub.index).groupby(sub.intensity_level).transform('mean').to_numpy()
        x = sub.intensity_level.map(position).to_numpy(float)
        row = dict(analysis=label, metric=c, n_subjects=int(sub[subject].nunique()), n_trials=len(sub))
        for kind, resid in [('total', y - person - dose + y.mean()), ('within', y - cell)]:
            r2 = resid ** 2
            fit = sm.OLS(r2, sm.add_constant(x)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(sub[subject])[0]})
            low = fit.params[0]
            row[f'bp_{kind}_relative_increase'] = fit.params[1] / low if low > 0 else np.nan
            row[f'bp_{kind}_high_low_ratio'] = (low + fit.params[1]) / low if low > 0 else np.nan
            row[f'bp_{kind}_p'] = float(fit.pvalues[1])
            groups = [resid[sub.intensity_level.to_numpy() == lv] for lv in levels]
            row[f'levene_{kind}_p'] = float(stats.levene(*groups, center='median').pvalue)
        rows.append(row)
    result = pd.DataFrame(rows)
    if len(result):
        isscore = result.metric.str.startswith(SCORE_PREFIXES)
        israting = result.metric.eq('rating')
        for p in ['bp_total_p', 'bp_within_p']:
            q = p[:-2] + '_q'
            result[q] = np.nan
            for mask in [isscore, israting, ~isscore & ~israting]:
                valid = mask & result[p].notna()
                if valid.any():
                    result.loc[valid, q] = multipletests(result.loc[valid, p], method='fdr_bh')[1]
    return result


def cue_adjust(d, cols, factor):
    """Remove a within-person-dose nuisance factor (e.g. expectation cue).

    Each trial is shifted by its (person, dose, factor) cell mean minus the
    equal-weighted average of that person's factor cells at the same dose, so
    unequal cue proportions per dose (75/25 designs) cannot create spurious
    mean or variance differences between doses.
    """
    out = d.copy()
    for c in cols:
        y = d[c].replace([np.inf, -np.inf], np.nan)
        cell = y.groupby([d.global_subject, d.intensity_level, d[factor]]).transform('mean')
        means = y.groupby([d.global_subject, d.intensity_level, d[factor]]).mean()
        balanced = means.groupby(level=[0, 1]).mean()
        target = pd.Series(list(zip(d.global_subject, d.intensity_level)), index=d.index).map(balanced)
        out[c] = y - cell + target
    return out


def summarize(var, het, metric):
    """One-row summary for the cross-dataset comparison."""
    v = var[var.metric == metric]
    h = het[het.metric == metric]
    if v.empty or h.empty:
        return {}
    v, h = v.iloc[0], h.iloc[0]
    return dict(metric=metric, n_subjects=int(v.n_subjects),
                between_ratio=v.between_var_ratio_high_low, between_ci_low=v.between_ratio_ci_low,
                between_ci_high=v.between_ratio_ci_high, between_q=v.get('between_dispersion_q', np.nan),
                within_ratio=v.get('within_geomean_var_ratio', np.nan), within_ci_low=v.get('within_ratio_ci_low', np.nan),
                within_ci_high=v.get('within_ratio_ci_high', np.nan), within_q=v.get('within_variance_q', np.nan),
                bp_total_ratio=h.bp_total_high_low_ratio, bp_total_p=h.bp_total_p,
                bp_within_ratio=h.bp_within_high_low_ratio, bp_within_p=h.bp_within_p,
                levene_total_p=h.levene_total_p)
