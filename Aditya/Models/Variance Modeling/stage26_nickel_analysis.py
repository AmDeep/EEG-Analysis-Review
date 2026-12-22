"""Nickel et al. (2022) two-energy replication: held-out scores, variance, heteroscedasticity.

Same recipe as Stage 25 (Munich): Stage 18 ridge is primary, scores are refit in
person-separated 5-fold CV (x3), baseline normalization within person.
Only two physical doses exist (3.0 / 3.5 J), so dose trends cannot be tested;
high/low contrasts are the whole story here. The expectation cue is a 75/25
manipulation, so the low dose is mostly LE-cued and the high dose mostly HE-cued:
cue-adjusted and same-cue analyses check that cue is not driving the result.
"""
import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / '.numba-cache'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mpl-cache'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

import stage23_bsv86_analysis as legacy
from stage25_munich_analysis import focused_scores, adaptation_variance, FOCUS
from stage1_baseline_normalization import base_feature_names
from stage26_nickel_prepare import SUBJECTS
from stage26_fetch_nickel import OUT
from stage26_variance_suite import heteroscedasticity, cue_adjust

LEVELS = [1, 2]
ENERGIES = np.array([3.0, 3.5])


def order_adjust(d, cols):
    """Remove within-person-dose linear/quadratic trial-order and carryover trends."""
    t = d.trial_fraction.to_numpy() - .5
    prev = d.previous_intensity.fillna(1.5).to_numpy() - 1.5
    z = np.column_stack([*(t * (d.intensity_level.to_numpy() == k) for k in LEVELS),
                         *(t * t * (d.intensity_level.to_numpy() == k) for k in LEVELS), prev])
    groups = d.global_subject.astype(str) + '_' + d.intensity_level.astype(str)
    zn = pd.DataFrame(z, index=d.index)
    zr = (zn - zn.groupby(groups).transform('mean')).to_numpy()
    out = d.copy()
    for c in cols:
        y = d[c].replace([np.inf, -np.inf], np.nan)
        yr = y - y.groupby(groups).transform('mean')
        ok = yr.notna().to_numpy()
        if ok.sum() < 30:
            continue
        beta = np.linalg.lstsq(zr[ok], yr.to_numpy()[ok], rcond=None)[0]
        out.loc[ok, c] = y.loc[ok] - z[ok] @ beta
    return out


def load():
    files = sorted(SUBJECTS.glob('sub-*_features_1s.csv'))
    raw = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    if raw.duplicated(['global_subject', 'epoch']).any():
        raise ValueError('Duplicate trials')
    return raw


def analyze(boots):
    raw = load()
    raw.to_csv(OUT / 'features_combined_1s.csv', index=False)
    features = base_feature_names(raw.columns)
    d = legacy.normalized(raw[raw.qc_keep].reset_index(drop=True))
    sc, cv, weights = legacy.scores(d, [f for f in features if f not in FOCUS])
    d = pd.concat([d, sc], axis=1)
    d['nurovo_focused_ridge'] = focused_scores(d)
    scores = [c for c in sc if not c.endswith('_fold_sd')] + ['nurovo_focused_ridge']
    cv.to_csv(OUT / 'score_cv_1s.csv', index=False)
    weights.to_csv(OUT / 'score_fold_weights_1s.csv', index=False)
    usable = [f for f in features if f != 'riemann_dist_from_mean']
    cols = [f + '_z' for f in usable] + scores
    tables, levels, hets = [], [], []

    def run(frame, chosen, label, minimum=8):
        if frame.global_subject.nunique() < 10:
            return
        a, b = legacy.variance_table(frame, chosen, label, boots, minimum, level_values=LEVELS)
        tables.append(a); levels.append(b)
        hets.append(heteroscedasticity(frame, chosen, label, LEVELS, minimum))

    run(d, cols, 'primary_z')
    run(d, ['rating'], 'rating')
    cue_cols = cols + ['rating']
    run(cue_adjust(d, cue_cols, 'expectation_cue'), cue_cols, 'cue_adjusted')
    run(d[d.expectation_cue == 'HE'], cols, 'same_cue_HE', 8)   # ~60 high vs ~20 low per person
    run(d[d.expectation_cue == 'LE'], cols, 'same_cue_LE', 8)   # ~20 high vs ~60 low per person
    run(d[d.cue_congruent], cols, 'congruent_only')
    run(order_adjust(d, cols), cols, 'order_adjusted')
    run(d[d.qc_keep_100uv], cols, 'strict_100uv')
    run(d[d.half == 'early'], cols, 'early_runs_1_2')
    run(d[d.half == 'late'], cols, 'late_runs_3_4')
    run(d[~d.catch_trial], cols, 'exclude_catch_trials')
    run(d, [f + '_delta_abs' for f in usable], 'raw_delta')
    run(d, [f + '_baseline' for f in usable], 'baseline_control')
    run(d, [f + '_response' for f in usable], 'raw_response')
    all_d = legacy.normalized(raw.reset_index(drop=True))
    all_sc, _, _ = legacy.scores(all_d, [f for f in features if f not in FOCUS], repeats=1)
    run(pd.concat([all_d, all_sc], axis=1), [c for c in cols if c in all_sc or c in all_d], 'no_amplitude_rejection')
    var = pd.concat(tables, ignore_index=True)
    lev = pd.concat(levels, ignore_index=True)
    het = pd.concat(hets, ignore_index=True)
    var.to_csv(OUT / 'variance_tests_1s.csv', index=False)
    lev.to_csv(OUT / 'per_level_spread_1s.csv', index=False)
    het.to_csv(OUT / 'heteroscedasticity_1s.csv', index=False)
    h = legacy.habituation(d, cols + ['rating'])
    is_score, is_rating = h.metric.isin(scores), h.metric.eq('rating')
    for mask in [is_score, is_rating, ~is_score & ~is_rating]:
        valid = mask & h.p.notna()
        if valid.any():
            h.loc[valid, 'q'] = multipletests(h.loc[valid, 'p'], method='fdr_bh')[1]
    h.to_csv(OUT / 'habituation_1s.csv', index=False)
    adaptation_variance(d, cols + ['rating'], 'all').to_csv(OUT / 'adaptation_variance_1s.csv', index=False)
    legacy.correlations(d, scores).to_csv(OUT / 'score_correlations_1s.csv', index=False)
    raw.groupby(['intensity_level', 'expectation_cue']).agg(n=('epoch', 'size'), retained=('qc_keep', 'sum'),
        strict_retained=('qc_keep_100uv', 'sum')).to_csv(OUT / 'retention_by_condition.csv')
    raw.groupby(['laser_energy_j', 'expectation_cue']).rating.agg(['count', 'mean', 'median', 'std']).to_csv(OUT / 'rating_summary_by_condition.csv')
    keep = ['global_subject', 'epoch', 'run', 'trial_order', 'intensity_level', 'laser_energy_j', 'expectation_cue',
            'cue_congruent', 'catch_trial', 'rating', 'qc_keep_100uv', 'half'] + cols
    d[keep].to_csv(OUT / 'scored_trials_1s.csv', index=False)
    return d, var, lev, het


def plots(d, var, lev, out=OUT, title='Nickel 2022 (48 people, fixed 3.0 / 3.5 J)',
          x=ENERGIES, xlabel='Laser pulse energy (J)', ratio_label='3.5 / 3.0 J'):
    colors = {'nurovo_ridge': '#2a78d6', 'expanded_ridge': '#eb6834', 'nurovo_focused_ridge': '#38866b'}
    labels = {'nurovo_ridge': 'Original Nurovo', 'expanded_ridge': 'Expanded feature score',
              'nurovo_focused_ridge': 'Focused ERP/gamma score'}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for score, color in colors.items():
        g = lev[(lev.analysis == 'primary_z') & (lev.metric == score)]
        for j, y in enumerate(['subject_mean', 'between_sd', 'within_geomean_sd']):
            axes[j].plot(x, g[y], 'o-', color=color, label=labels[score])
    for ax, name in zip(axes, ['Mean score', 'Across-person SD of dose means', 'Geometric mean within-person trial SD']):
        ax.set(title=name, xlabel=xlabel, xticks=x)
        ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / 'score_intensity_spread.png', dpi=180); plt.close(fig)
    selected = ['std_z', 'variance_z', 'delta_power_abs_z', 'theta_power_abs_z', 'alpha_power_abs_z',
                'beta_power_abs_z', 'gamma_power_abs_z', 'n2p2_amplitude_z', 'gamma_cz_z',
                'review_spectral_entropy_z', 'sample_entropy_z', 'higuchi_fd_z', 'nurovo_ridge']
    p = var[(var.analysis == 'primary_z') & var.metric.isin(selected)].set_index('metric').reindex(selected).dropna(subset=['between_var_ratio_high_low'])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, prefix, name in [(axes[0], 'between', 'Across-person variance'), (axes[1], 'within', 'Within-person trial variance')]:
        ratio = p.between_var_ratio_high_low if prefix == 'between' else p.within_geomean_var_ratio
        lo = p.between_ratio_ci_low if prefix == 'between' else p.within_ratio_ci_low
        hi = p.between_ratio_ci_high if prefix == 'between' else p.within_ratio_ci_high
        ax.errorbar(ratio, np.arange(len(p)), xerr=np.maximum(0, np.array([ratio - lo, hi - ratio])), fmt='o', color='#2a78d6')
        ax.set_yticks(np.arange(len(p)), p.index)
        ax.axvline(1, color='gray', ls='--')
        ax.set(xscale='log', xlabel=f'{ratio_label} variance ratio (95% participant-bootstrap CI)', title=name)
        ax.grid(axis='x', alpha=.2)
    fig.tight_layout(); fig.savefig(out / 'feature_variance_ratios.png', dpi=180); plt.close(fig)


def report(d, var, het):
    corr = pd.read_csv(OUT / 'score_correlations_1s.csv')
    def row(analysis, metric='nurovo_ridge'):
        return var[(var.analysis == analysis) & (var.metric == metric)].iloc[0]
    def hrow(analysis, metric='nurovo_ridge'):
        return het[(het.analysis == analysis) & (het.metric == metric)].iloc[0]
    p, hp = row('primary_z'), hrow('primary_z')
    f = var[(var.analysis == 'primary_z') & var.metric.str.endswith('_z')]
    hf = het[(het.analysis == 'primary_z') & het.metric.str.endswith('_z')]
    c = corr[corr.metric == 'nurovo_ridge'].set_index('target')
    rr, rh = row('rating', 'rating'), hrow('rating', 'rating')
    summary = dict(n_people=int(d.global_subject.nunique()), n_primary_trials=len(d),
        heldout_intensity_r=float(c.loc['intensity_level', 'pearson_r']), heldout_rating_r=float(c.loc['rating', 'pearson_r']),
        primary=p.to_dict(), heteroscedasticity=hp.to_dict(),
        features_between_increasing_q05=int(((f.between_dispersion_q < .05) & (f.between_var_ratio_high_low > 1)).sum()),
        features_within_increasing_q05=int(((f.within_variance_q < .05) & (f.within_geomean_var_ratio > 1)).sum()),
        features_bp_total_increasing_q05=int(((hf.bp_total_q < .05) & (hf.bp_total_high_low_ratio > 1)).sum()),
        features_bp_within_increasing_q05=int(((hf.bp_within_q < .05) & (hf.bp_within_high_low_ratio > 1)).sum()),
        n_features=len(f), source='https://osf.io/jw8rv/')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    def fmt(r):
        return (f'across-person {r.between_var_ratio_high_low:.3f} (CI {r.between_ratio_ci_low:.3f}-{r.between_ratio_ci_high:.3f}, '
                f'q={r.between_dispersion_q:.3g}); within-person {r.within_geomean_var_ratio:.3f} '
                f'(CI {r.within_ratio_ci_low:.3f}-{r.within_ratio_ci_high:.3f}, q={r.within_variance_q:.3g})')
    lines = ['NICKEL 2022 DATASET AND RESULTS', '',
        'Question: does increasing laser pulse energy increase EEG-feature or Nurovo-score variance?',
        f'Processed cohort: {summary["n_people"]} people, {len(d)} retained trials (+/-150 uV).',
        'Doses fixed across participants: 3.0 J and 3.5 J, 80 trials each over four runs.',
        'Expectation cues (75/25) were manipulated, so the low dose is mostly low-cued and vice versa.',
        'Source: https://osf.io/jw8rv/ ; paper: https://doi.org/10.1073/pnas.2116616119', '',
        'PRIMARY STAGE 18 RIDGE SCORE (held-out people)',
        f'  Variance ratio 3.5/3.0 J: {fmt(p)}.',
        f'  Breusch-Pagan style: residual variance x{hp.bp_total_high_low_ratio:.3f} high vs low (person-clustered p={hp.bp_total_p:.3g});'
        f' within-person only x{hp.bp_within_high_low_ratio:.3f} (p={hp.bp_within_p:.3g}). Levene p={hp.levene_total_p:.3g}.',
        f'  Held-out correlation: dose r={summary["heldout_intensity_r"]:.3f}; rating r={summary["heldout_rating_r"]:.3f}.',
        f'  Features with q<0.05 increasing variance ({len(f)} tested): {summary["features_between_increasing_q05"]} across people; '
        f'{summary["features_within_increasing_q05"]} within people; BP total {summary["features_bp_total_increasing_q05"]}; '
        f'BP within {summary["features_bp_within_increasing_q05"]}.', '',
        'PAIN RATINGS (0-100 NRS)',
        f'  Variance ratio: {fmt(rr)}.',
        f'  Breusch-Pagan style: x{rh.bp_total_high_low_ratio:.3f} (p={rh.bp_total_p:.3g}).', '',
        'SENSITIVITY CHECKS (primary score)']
    for analysis in ['cue_adjusted', 'same_cue_HE', 'same_cue_LE', 'congruent_only', 'order_adjusted', 'strict_100uv',
                     'early_runs_1_2', 'late_runs_3_4', 'exclude_catch_trials', 'no_amplitude_rejection']:
        sel = var[(var.analysis == analysis) & (var.metric == 'nurovo_ridge')]
        if len(sel):
            lines.append(f'  {analysis}: {fmt(sel.iloc[0])}.')
    lines += ['', 'HOW TO READ',
        'Across-person = spread of each person\'s mean at a dose. Within-person = trial-to-trial spread at a dose.',
        'Ratios >1 mean more variation at 3.5 J than 3.0 J. CIs resample whole people; scores are held-out and fixed.',
        'Only two doses: no dose-trend or curvature test is possible. The dose step (0.5 J) is small.',
        'Same-cue analyses compare doses within one cue type, removing the cue confound at the cost of unequal trial counts.',
        'The -1..0 s baseline follows the cue by >=1.5 s and may contain anticipatory activity.',
        'Preprocessing matches Stage 25 (Munich) exactly; ratings are verbal, entered at about 3 s.',
        'Raw EEG was deleted after feature extraction; rerun stage26_fetch_nickel.py to restore it.']
    (OUT / 'dataset_and_results_explained.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--boots', type=int, default=4999)
    args = ap.parse_args()
    status = json.loads((OUT / 'processing_status.json').read_text())
    if status['failed']:
        print('WARNING: failed people excluded:', status['failed'])
    with threadpool_limits(limits=4):
        d, var, lev, het = analyze(args.boots)
        plots(d, var, lev)
        report(d, var, het)
    (OUT / 'analysis_complete.json').write_text(json.dumps({'time': time.time(), 'bootstrap_samples': args.boots}))


if __name__ == '__main__':
    main()
