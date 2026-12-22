"""Participant-level summaries for paired variance comparisons."""

from collections import defaultdict

import numpy as np
from scipy import stats


def cells(rows, metrics):
    """Reduce (participant, level, covariate, values) rows to feature-specific cells."""
    grouped = defaultdict(list)
    for participant, level, covariate, values in rows:
        for metric in metrics:
            value = values[metric]
            if np.isfinite(value):
                grouped[metric, participant, level, covariate].append(value)
    return grouped


def paired_cells(grouped, metric, participants, covariates, minimum):
    means, variances, counts = [], [], []
    for participant in sorted(participants):
        groups = [[grouped.get((metric, participant, j, covariate), ()) for covariate in covariates]
                  for j in (0, 1)]
        if any(len(x) < minimum for level in groups for x in level):
            continue
        cell_vars = [np.mean([np.var(x, ddof=1) for x in level]) for level in groups]
        if min(cell_vars) <= 0:
            continue
        means.append([np.mean([np.mean(x) for x in level]) for level in groups])
        variances.append(cell_vars)
        counts.append(sum(len(x) for level in groups for x in level))
    return np.asarray(means), np.asarray(variances), np.asarray(counts)


def interval(draws):
    finite = np.asarray(draws)[np.isfinite(draws)]
    return tuple(np.quantile(finite, [0.025, 0.975])) if finite.size else (np.nan, np.nan)


def paired_stats(means, spreads, counts):
    result = dict(n_people=len(means), n_observations=int(sum(counts)))
    if len(means) < 2:
        return result
    low, high = means.T
    low_var, high_var = spreads.T
    log_ratios = np.log(high_var) - np.log(low_var)
    between = np.var(means, axis=0, ddof=1)
    centered = np.abs(means - np.median(means, axis=0))
    diff = high - low
    result.update(between_ratio=between[1] / between[0] if between[0] > 0 else np.nan,
                  within_ratio=np.exp(log_ratios.mean()), mean_difference=diff.mean(),
                  median_standardized_mean_difference=np.median(diff / np.sqrt((low_var + high_var) / 2)),
                  fraction_within_increasing=np.mean(log_ratios > 0))
    if len(means) < 10:
        return result
    rng = np.random.default_rng(2301)
    indices = rng.integers(len(means), size=(4999, len(means)))
    draw_spread = np.var(means[indices], axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        between_draws = draw_spread[:, 1] / draw_spread[:, 0]
    within_draws = np.exp(log_ratios[indices].mean(axis=1))
    for name, draws in (("between", between_draws), ("within", within_draws),
                        ("between_over_within", between_draws / within_draws), ("mean", diff[indices].mean(axis=1))):
        result[f"{name}_ci_low"], result[f"{name}_ci_high"] = interval(draws)
    result.update(between_p=stats.ttest_rel(centered[:, 1], centered[:, 0]).pvalue,
                  within_p=stats.ttest_1samp(log_ratios, 0).pvalue)
    return result


def unpaired_stats(lower, higher):
    result = dict(n_lower=len(lower), n_higher=len(higher))
    if min(len(lower), len(higher)) < 5:
        return result
    low_means, low_logs = np.asarray(lower).T
    high_means, high_logs = np.asarray(higher).T
    rng = np.random.default_rng(2301)
    low_index = rng.integers(len(lower), size=(4999, len(lower)))
    high_index = rng.integers(len(higher), size=(4999, len(higher)))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = np.var(high_means, ddof=1) / np.var(low_means, ddof=1)
        draws = np.var(high_means[high_index], axis=1, ddof=1) / np.var(low_means[low_index], axis=1, ddof=1)
    within_draws = np.exp(high_logs[high_index].mean(axis=1) - low_logs[low_index].mean(axis=1))
    result.update(between_ratio=between, within_ratio=np.exp(high_logs.mean() - low_logs.mean()),
                  between_p=stats.levene(low_means, high_means, center="median").pvalue,
                  within_p=stats.ttest_ind(low_logs, high_logs, equal_var=False).pvalue)
    for name, values in (("between", draws), ("within", within_draws)):
        result[f"{name}_ci_low"], result[f"{name}_ci_high"] = interval(values)
    return result


def adjust_fdr(rows, p_columns):
    for column in p_columns:
        present = [row for row in rows if np.isfinite(row.get(column, np.nan))]
        if present:
            qs = stats.false_discovery_control([row[column] for row in present])
            for row, q in zip(present, qs):
                row[column.removesuffix("_p") + "_q"] = q
