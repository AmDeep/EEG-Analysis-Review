"""ds006897 contact-heat replication: held-out scores, variance, heteroscedasticity.

Same recipe as Stages 25/26. Differences that matter for interpretation:
contact heat (not laser), two INDIVIDUALLY calibrated temperatures (not shared
doses), 0-10 ratings, and rhythmic visual flicker on 3/4 of trials. Flicker is
balanced across temperatures (20 trials per cell), so it adds noise rather than
bias; flicker-adjusted and control-only (no flicker) checks are reported.
"""
import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / '.numba-cache'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mpl-cache'))

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

import stage23_bsv86_analysis as legacy
from stage25_munich_analysis import focused_scores, adaptation_variance, FOCUS
from stage1_baseline_normalization import base_feature_names
from stage26_nickel_analysis import LEVELS, order_adjust, plots
from stage26_variance_suite import heteroscedasticity, cue_adjust
from stage27_coll_prepare import SUBJECTS
from stage27_fetch_coll import OUT


def analyze_long(boots):
    """Secondary 3 s window (-3..0 s baseline vs 0..3 s response). Contact heat lasts
    seconds, so a 1 s laser-style window may end before the cortical response peaks."""
    raw = pd.concat([pd.read_csv(p) for p in sorted(SUBJECTS.glob('sub-*_3s_features_3s.csv'))], ignore_index=True)
    features = base_feature_names(raw.columns)
    d = legacy.normalized(raw[raw.qc_keep_3s].reset_index(drop=True))
    sc, cv, _ = legacy.scores(d, features)
    d = pd.concat([d, sc], axis=1)
    scores = [c for c in sc if not c.endswith('_fold_sd')]
    cols = [f + '_z' for f in features if f != 'riemann_dist_from_mean'] + scores
    tables, hets = [], []
    for frame, chosen, label in [(d, cols, 'primary_z_3s'), (d, ['rating'], 'rating_3s'),
                                 (cue_adjust(d, cols, 'flicker'), cols, 'flicker_adjusted_3s'),
                                 (d[d.flicker == 'control'], cols, 'control_no_flicker_3s')]:
        a, _ = legacy.variance_table(frame, chosen, label, boots, 8, level_values=LEVELS)
        tables.append(a)
        hets.append(heteroscedasticity(frame, chosen, label, LEVELS, 8))
    var, het = pd.concat(tables, ignore_index=True), pd.concat(hets, ignore_index=True)
    var.to_csv(OUT / 'variance_tests_3s.csv', index=False)
    het.to_csv(OUT / 'heteroscedasticity_3s.csv', index=False)
    cv.to_csv(OUT / 'score_cv_3s.csv', index=False)
    legacy.correlations(d, scores).to_csv(OUT / 'score_correlations_3s.csv', index=False)
    d[['global_subject', 'epoch', 'intensity_level', 'flicker', 'rating'] + cols].to_csv(OUT / 'scored_trials_3s.csv', index=False)
    return var, het


def analyze(boots):
    raw = pd.concat([pd.read_csv(p) for p in sorted(SUBJECTS.glob('sub-*_features_1s.csv'))], ignore_index=True)
    if raw.duplicated(['global_subject', 'epoch']).any():
        raise ValueError('Duplicate trials')
    raw.to_csv(OUT / 'features_combined_1s.csv', index=False)
    features = base_feature_names(raw.columns)
    d = legacy.normalized(raw[raw.qc_keep].reset_index(drop=True))
    sc, cv, weights = legacy.scores(d, [f for f in features if f not in FOCUS])
    d = pd.concat([d, sc], axis=1)
    d['laser_energy_j'] = d.intensity_level  # focused_scores target: ordinal level here, not Joules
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
    adj_cols = cols + ['rating']
    run(cue_adjust(d, adj_cols, 'flicker'), adj_cols, 'flicker_adjusted')
    run(d[d.flicker == 'control'], cols + ['rating'], 'control_no_flicker', 8)
    run(order_adjust(d, cols), cols, 'order_adjusted')
    run(d[d.qc_keep_100uv], cols, 'strict_100uv')
    run(d[d.half == 'early'], cols, 'early_half')
    run(d[d.half == 'late'], cols, 'late_half')
    gap = d.groupby('global_subject').temperature_gap_c.first()
    run(d[d.global_subject.isin(gap.index[gap >= gap.median()])], cols, 'larger_temperature_gap')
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
    raw.groupby(['intensity_level', 'flicker']).agg(n=('epoch', 'size'), retained=('qc_keep', 'sum'),
        strict_retained=('qc_keep_100uv', 'sum')).to_csv(OUT / 'retention_by_condition.csv')
    raw.groupby(['intensity_level', 'flicker']).rating.agg(['count', 'mean', 'median', 'std']).to_csv(OUT / 'rating_summary_by_condition.csv')
    raw.groupby('global_subject')[['temperature_c']].agg(['min', 'max']).to_csv(OUT / 'temperatures_per_person.csv')
    keep = ['global_subject', 'epoch', 'trial_order', 'intensity_level', 'temperature_c', 'flicker',
            'rating', 'qc_keep_100uv', 'half'] + cols
    d[keep].to_csv(OUT / 'scored_trials_1s.csv', index=False)
    return d, var, lev, het


def report(d, var, het, var3=None, het3=None):
    corr = pd.read_csv(OUT / 'score_correlations_1s.csv')
    pick = lambda t, a, m='nurovo_ridge': t[(t.analysis == a) & (t.metric == m)].iloc[0]
    p, hp = pick(var, 'primary_z'), pick(het, 'primary_z')
    rr, rh = pick(var, 'rating', 'rating'), pick(het, 'rating', 'rating')
    f = var[(var.analysis == 'primary_z') & var.metric.str.endswith('_z')]
    hf = het[(het.analysis == 'primary_z') & het.metric.str.endswith('_z')]
    c = corr[corr.metric == 'nurovo_ridge'].set_index('target')
    temps = d.groupby(['global_subject', 'intensity_level']).temperature_c.first().unstack()
    summary = dict(n_people=int(d.global_subject.nunique()), n_primary_trials=len(d),
        heldout_intensity_r=float(c.loc['intensity_level', 'pearson_r']), heldout_rating_r=float(c.loc['rating', 'pearson_r']),
        primary=p.to_dict(), heteroscedasticity=hp.to_dict(),
        features_between_increasing_q05=int(((f.between_dispersion_q < .05) & (f.between_var_ratio_high_low > 1)).sum()),
        features_within_increasing_q05=int(((f.within_variance_q < .05) & (f.within_geomean_var_ratio > 1)).sum()),
        features_bp_total_increasing_q05=int(((hf.bp_total_q < .05) & (hf.bp_total_high_low_ratio > 1)).sum()),
        features_bp_within_increasing_q05=int(((hf.bp_within_q < .05) & (hf.bp_within_high_low_ratio > 1)).sum()),
        n_features=len(f), median_low_c=float(temps[1].median()), median_high_c=float(temps[2].median()),
        median_gap_c=float((temps[2] - temps[1]).median()), source='https://openneuro.org/datasets/ds006897')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    fmt = lambda r: (f'across-person {r.between_var_ratio_high_low:.3f} (CI {r.between_ratio_ci_low:.3f}-{r.between_ratio_ci_high:.3f}, '
                     f'q={r.between_dispersion_q:.3g}); within-person {r.within_geomean_var_ratio:.3f} '
                     f'(CI {r.within_ratio_ci_low:.3f}-{r.within_ratio_ci_high:.3f}, q={r.within_variance_q:.3g})')
    lines = ['DS006897 (COLL LAB, CONTACT HEAT) DATASET AND RESULTS', '',
        'Question: does a hotter (more painful) stimulus increase EEG-feature or Nurovo-score variance?',
        f'Processed cohort: {summary["n_people"]} people, {len(d)} retained trials (+/-150 uV).',
        f'Two individually calibrated temperatures, 80 trials each: median {summary["median_low_c"]:.1f} vs '
        f'{summary["median_high_c"]:.1f} C (median gap {summary["median_gap_c"]:.1f} C). Not shared doses.',
        'Rhythmic visual flicker (10/20/40 Hz) accompanied 3/4 of trials, balanced across temperatures.',
        'Source: https://openneuro.org/datasets/ds006897 ; paper: https://doi.org/10.1097/j.pain.0000000000004044', '',
        'PRIMARY STAGE 18 RIDGE SCORE (held-out people)',
        f'  Variance ratio high/low: {fmt(p)}.',
        f'  Breusch-Pagan style: residual variance x{hp.bp_total_high_low_ratio:.3f} (person-clustered p={hp.bp_total_p:.3g});'
        f' within-person only x{hp.bp_within_high_low_ratio:.3f} (p={hp.bp_within_p:.3g}). Levene p={hp.levene_total_p:.3g}.',
        f'  Held-out correlation: level r={summary["heldout_intensity_r"]:.3f}; rating r={summary["heldout_rating_r"]:.3f}.',
        f'  Features with q<0.05 increasing variance ({len(f)} tested): {summary["features_between_increasing_q05"]} across people; '
        f'{summary["features_within_increasing_q05"]} within people; BP total {summary["features_bp_total_increasing_q05"]}; '
        f'BP within {summary["features_bp_within_increasing_q05"]}.', '',
        'PAIN RATINGS (0-10)', f'  Variance ratio: {fmt(rr)}.',
        f'  Breusch-Pagan style: x{rh.bp_total_high_low_ratio:.3f} (p={rh.bp_total_p:.3g}).', '',
        'SENSITIVITY CHECKS (primary score)']
    for analysis in ['flicker_adjusted', 'control_no_flicker', 'order_adjusted', 'strict_100uv', 'early_half',
                     'late_half', 'larger_temperature_gap', 'no_amplitude_rejection']:
        sel = var[(var.analysis == analysis) & (var.metric == 'nurovo_ridge')]
        if len(sel):
            lines.append(f'  {analysis}: {fmt(sel.iloc[0])}.')
    if var3 is not None:
        c3 = pd.read_csv(OUT / 'score_correlations_3s.csv')
        c3 = c3[c3.metric == 'nurovo_ridge'].set_index('target')
        p3, h3 = pick(var3, 'primary_z_3s'), pick(het3, 'primary_z_3s')
        f3 = var3[(var3.analysis == 'primary_z_3s') & var3.metric.str.endswith('_z')]
        lines += ['', 'SECONDARY 3 s WINDOW (-3..0 s baseline vs 0..3 s response)',
            f'  Held-out correlation: level r={c3.loc["intensity_level", "pearson_r"]:.3f}; rating r={c3.loc["rating", "pearson_r"]:.3f}.',
            f'  Variance ratio high/low: {fmt(p3)}.',
            f'  Breusch-Pagan style: x{h3.bp_total_high_low_ratio:.3f} (p={h3.bp_total_p:.3g}).',
            f'  Features with q<0.05 increasing variance: {int(((f3.between_dispersion_q < .05) & (f3.between_var_ratio_high_low > 1)).sum())} across, '
            f'{int(((f3.within_variance_q < .05) & (f3.within_geomean_var_ratio > 1)).sum())} within (of {len(f3)}).']
        for analysis in ['flicker_adjusted_3s', 'control_no_flicker_3s']:
            lines.append(f'  {analysis}: {fmt(pick(var3, analysis))}.')
    lines += ['', 'Data audit: sub-044..049 headers are 1000 Hz (eeg.json says 500); resampled to 500 Hz.',
        'sub-049 and sub-050 EEG files end before their event logs; 76 and 73 trials outside the recording were dropped.']
    lines += ['', 'HOW TO READ',
        'Across-person = spread of each person\'s mean at a level. Within-person = trial-to-trial spread at a level.',
        'Ratios >1 mean more variation at the hotter level. CIs resample whole people; scores are held-out and fixed.',
        'Calibration targets each person\'s own pain levels, which by design shrinks across-person differences',
        'relative to shared physical doses (Munich/Nickel). Contact heat has a slower, less synchronous onset than',
        'laser, so evoked-potential features are expected to be weaker. Epochs lock to the thermode trigger.',
        'Raw EEG was deleted after feature extraction; rerun stage27_fetch_coll.py to restore it.']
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
        plots(d, var, lev, out=OUT, title=f'ds006897 contact heat ({d.global_subject.nunique()} people, calibrated low / high)',
              x=np.array([1, 2]), xlabel='Calibrated level (1 = low, 2 = high)', ratio_label='High / low')
        var3, het3 = analyze_long(args.boots)
        report(d, var, het, var3, het3)
    (OUT / 'analysis_complete.json').write_text(json.dumps({'time': time.time(), 'bootstrap_samples': args.boots}))


if __name__ == '__main__':
    main()
