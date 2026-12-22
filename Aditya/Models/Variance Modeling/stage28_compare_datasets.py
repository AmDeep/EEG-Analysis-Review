"""Cross-dataset comparison of feature/score variance and heteroscedasticity.

Recomputes every metric from trial-level held-out scores with ONE code path
(stage26_variance_suite + legacy variance_table), highest vs lowest level of each
dataset, so numbers are comparable across:
  Zhao (Stage 24 matched, 30 Hz derivative, 124 within-person people, 3 energies)
  bsv86 (Stage 23, 3 calibrated levels)  Munich (Stage 25, 4 shared doses, 2 visits)
  Nickel 2022 (Stage 26, 2 shared doses)  ds006897 (Stage 27, 2 calibrated temperatures)
Metrics: across-person and within-person high/low variance ratios with participant
bootstrap CIs; Breusch-Pagan-style residual-variance ratio (person-clustered p);
Levene; held-out score separation; and how many features show increasing variance.
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'stage28_comparison'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mpl-cache'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter
import numpy as np
import pandas as pd
from scipy import stats

import stage23_bsv86_analysis as legacy
from stage26_variance_suite import heteroscedasticity

COMMON = ['sensorimotor_alpha', 'peak_alpha_freq', 'alpha_envelope_cv', 'frontal_alpha_asym', 'sensorimotor_beta',
          'theta_cz', 'midline_theta', 'plv_theta', 'plv_alpha', 'plv_beta', 'spectral_entropy',
          'response_variability', 'n2p2_amplitude']
SCORE_COLOR, RATING_COLOR = '#2a78d6', '#eb6834'


def load_zhao():
    z = pd.read_csv(ROOT / 'stage24_matched/zhao_stored_30hz_250hz_scored.csv')
    n = pd.read_csv(ROOT / 'stage18_nrs_scored_trials.csv', usecols=['global_subject', 'epoch', 'rating'])
    z = z.merge(n, on=['global_subject', 'epoch'], how='left', validate='one_to_one')
    return z.rename(columns={'nurovo_common13': 'score'}), [1, 2, 3], 10


def rename_broadband(d, score='nurovo_ridge'):
    d = d.rename(columns={'spectral_entropy_z': 'spectral_entropy_orig_z'})
    return d.rename(columns={'review_spectral_entropy_z': 'spectral_entropy_z', score: 'score'})


def read(path, extra=()):
    head = pd.read_csv(path, nrows=0).columns
    keep = [c for c in head if (c.endswith('_z') and not c.endswith('_personal_z')) or c in ('global_subject', 'intensity_level', 'rating', 'nurovo_ridge', 'session', *extra)]
    return pd.read_csv(path, usecols=keep)


DATASETS = {
    'Zhao (30 Hz derivative)': dict(loader=load_zhao, stimulus='laser', doses='3 per-person energies (min/mid/max of 2.5-4.5 J)', broadband=False),
    'bsv86 (Tiemann 2018)': dict(loader=lambda: (rename_broadband(read(ROOT / 'stage23_bsv86/scored_trials_1s.csv')), [1, 2, 3], 100),
                                 stimulus='laser', doses='3 individually calibrated levels', broadband=True),
    'Munich visit 1': dict(loader=lambda: munich(1), stimulus='laser', doses='4 shared doses 2.5-4.0 J', broadband=True),
    'Munich visit 2': dict(loader=lambda: munich(2), stimulus='laser', doses='4 shared doses 2.5-4.0 J', broadband=True),
    'Nickel 2022': dict(loader=lambda: (rename_broadband(read(ROOT / 'stage26_nickel/scored_trials_1s.csv')), [1, 2], 100),
                        stimulus='laser', doses='2 shared doses 3.0/3.5 J', broadband=True),
    'ds006897 (Coll 2026)': dict(loader=lambda: (rename_broadband(read(ROOT / 'stage27_coll/scored_trials_1s.csv')), [1, 2], 10),
                                 stimulus='contact heat', doses='2 individually calibrated temperatures', broadband=True),
}
_MUNICH = {}


def felt_low(loader, max_zero=.10):
    """Floor check: keep people who rated the LOWEST level above 0 on >=90% of trials.

    Person-level selection on the low level only, so it cannot select on the
    high-level spread being tested. If variance growth were only people who feel
    nothing at low intensity piling up at the floor, it should vanish here."""
    def load():
        d, levels, scale = loader()
        low = d[d.intensity_level == levels[0]].dropna(subset=['rating'])
        zero = (low.rating == 0).groupby(low.global_subject).mean()
        return d[d.global_subject.isin(zero.index[zero < max_zero])].reset_index(drop=True), levels, scale
    return load


for _name in ['Munich visit 1', 'Munich visit 2', 'Nickel 2022']:
    _cfg = DATASETS[_name]
    DATASETS[_name + ' | felt lowest dose'] = dict(_cfg, loader=felt_low(_cfg['loader']), broadband=False)


def munich(session):
    if 'd' not in _MUNICH:
        _MUNICH['d'] = rename_broadband(read(ROOT / 'stage25_munich/scored_trials_1s.csv'))
    d = _MUNICH['d']
    return d[d.session == session].reset_index(drop=True), [1, 2, 3, 4], 100


def separation(d, col, levels):
    """Within-person standardized mean difference, highest vs lowest level."""
    g = d.groupby(['global_subject', 'intensity_level'])[col].agg(['mean', 'var']).unstack()
    lo, hi = levels[0], levels[-1]
    ok = g['mean'][[lo, hi]].notna().all(axis=1)
    diff = g['mean'].loc[ok, hi] - g['mean'].loc[ok, lo]
    pooled = np.sqrt((g['var'].loc[ok, hi] + g['var'].loc[ok, lo]) / 2)
    return float((diff / pooled).median()), float(diff.mean())


def run(boots, wanted):
    rows, feature_rows, level_rows = [], [], []
    for name, cfg in DATASETS.items():
        if wanted and name not in wanted:
            continue
        try:
            d, levels, scale = cfg['loader']()
        except FileNotFoundError as exc:
            print('Skipping', name, exc)
            continue
        d = d[d.intensity_level.isin(levels)].reset_index(drop=True)
        print(name, len(d), 'trials', d.global_subject.nunique(), 'people', flush=True)
        common = [f + '_z' for f in COMMON if f + '_z' in d]
        allz = [c for c in d if c.endswith('_z') and not c.endswith('_personal_z') and c != 'riemann_dist_from_mean_z']
        cols = ['score', 'rating'] + (allz if cfg['broadband'] else common)
        var, lev = legacy.variance_table(d, cols, name, boots, 8, level_values=levels)
        het = heteroscedasticity(d, cols, name, levels, 8)
        m = var.merge(het.drop(columns=['analysis', 'n_subjects', 'n_trials']), on='metric', suffixes=('', '_het'))
        m['dataset'] = name
        feature_rows.append(m)
        lev['dataset'] = name
        level_rows.append(lev)
        rr = d[['global_subject', 'score', 'rating']].dropna()
        for metric in ['score', 'rating']:
            r = m[m.metric == metric]
            if r.empty:
                continue
            r = r.iloc[0]
            d_sep, raw_diff = separation(d.dropna(subset=[metric]), metric, levels)
            rows.append(dict(dataset=name, stimulus=cfg['stimulus'], doses=cfg['doses'], metric=metric,
                n_people=int(r.n_subjects), n_trials=int(r.n_trials), levels=len(levels),
                within_person_effect_size=d_sep, mean_high_minus_low=raw_diff / (scale if metric == 'rating' else 1),
                across_ratio=r.between_var_ratio_high_low, across_ci_low=r.between_ratio_ci_low, across_ci_high=r.between_ratio_ci_high,
                across_dispersion_p=r.between_dispersion_p, across_monotonic=r.between_monotonic,
                within_ratio=r.within_geomean_var_ratio, within_ci_low=r.within_ratio_ci_low, within_ci_high=r.within_ratio_ci_high,
                within_p=r.within_variance_p, within_fraction_increasing=r.within_fraction_increasing,
                bp_total_ratio=r.bp_total_high_low_ratio, bp_total_p=r.bp_total_p,
                bp_within_ratio=r.bp_within_high_low_ratio, bp_within_p=r.bp_within_p, levene_total_p=r.levene_total_p,
                rating_zero_fraction_low=float((d.loc[d.intensity_level == levels[0], 'rating'].dropna() == 0).mean()),
                rating_zero_fraction_high=float((d.loc[d.intensity_level == levels[-1], 'rating'].dropna() == 0).mean()),
                score_rating_r=float(stats.pearsonr(rr.score, rr.rating).statistic) if metric == 'score' and len(rr) > 10 else np.nan))
    return pd.DataFrame(rows), pd.concat(feature_rows, ignore_index=True), pd.concat(level_rows, ignore_index=True)


def feature_counts(features):
    rows = []
    for name, f in features.groupby('dataset', sort=False):
        f = f[f.metric.str.endswith('_z')]
        common = f[f.metric.isin([c + '_z' for c in COMMON])]
        for label, part in [('all broadband features', f), ('13 common features', common)]:
            if part.empty:
                continue
            rows.append(dict(dataset=name, feature_set=label, n_features=len(part),
                across_increasing_q05=int(((part.between_dispersion_q < .05) & (part.between_var_ratio_high_low > 1)).sum()),
                across_decreasing_q05=int(((part.between_dispersion_q < .05) & (part.between_var_ratio_high_low < 1)).sum()),
                within_increasing_q05=int(((part.within_variance_q < .05) & (part.within_geomean_var_ratio > 1)).sum()),
                within_decreasing_q05=int(((part.within_variance_q < .05) & (part.within_geomean_var_ratio < 1)).sum()),
                bp_total_increasing_q05=int(((part.bp_total_q < .05) & (part.bp_total_high_low_ratio > 1)).sum()),
                bp_within_increasing_q05=int(((part.bp_within_q < .05) & (part.bp_within_high_low_ratio > 1)).sum()),
                median_across_ratio=float(part.between_var_ratio_high_low.median()),
                median_within_ratio=float(part.within_geomean_var_ratio.median())))
    return pd.DataFrame(rows)


def forest(summary):
    names = list(dict.fromkeys(summary.dataset))
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharey=True)
    panels = [('across', 'Across-person variance ratio\n(spread of people\'s means)'),
              ('within', 'Within-person variance ratio\n(trial-to-trial spread)'),
              ('bp_total', 'Breusch-Pagan residual-variance ratio\n(after removing person offsets)')]
    for row, (metric, color, label) in enumerate([('score', SCORE_COLOR, 'Nurovo score'), ('rating', RATING_COLOR, 'Pain rating')]):
        s = summary[summary.metric == metric].set_index('dataset').reindex(names)
        y = np.arange(len(names))[::-1]
        for ax, (key, title) in zip(axes[row], panels):
            value = s[f'{key}_ratio']
            ax.axvline(1, color='#898781', lw=1, ls='--', zorder=0)
            if key != 'bp_total':
                lo, hi = s[f'{key}_ci_low'], s[f'{key}_ci_high']
                ax.hlines(y, lo, hi, color=color, lw=2)
            ax.plot(value, y, 'o', ms=8, color=color, mec='white', mew=2, zorder=3)
            for yi, v, p in zip(y, value, s['bp_total_p'] if key == 'bp_total' else s[f'{key}_ci_high']):
                if np.isfinite(v):
                    text = f'{v:.2f}' + (f'  p={p:.2g}' if key == 'bp_total' else '')
                    ax.annotate(text, (v, yi), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=8, color='#3d3d3a')
            ax.set_xscale('log')
            lo_x, hi_x = ax.get_xlim()
            ax.xaxis.set_major_locator(FixedLocator([t for t in [.5, .7, 1, 1.5, 2, 3, 5, 10, 20, 50] if lo_x <= t <= hi_x]))
            ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(-.6, len(names) - .2)
            checks = [i for i, n in zip(y, names) if '|' in n]
            if checks:
                ax.axhline(max(checks) + .5, color='#c3c2bc', lw=1)
            ax.set_yticks(y, names)
            for tick in ax.get_yticklabels():
                if '|' in tick.get_text():
                    tick.set_color('#6b6a65')
            ax.set_title(f'{label}: {title}', fontsize=10, color='#1f1f1e', loc='left')
            ax.grid(axis='x', alpha=.25)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.tick_params(axis='y', length=0)
            ax.set_xlabel('highest / lowest intensity (log scale; 1 = no change)', fontsize=8, color='#5f5e5a')
    fig.suptitle('Does variance grow with stimulus intensity? Same tests on six cohorts; grey rows below the line are floor checks (95% participant-bootstrap CIs)',
                 x=.01, ha='left', fontsize=12, color='#1f1f1e')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'variance_comparison_forest.{ext}', dpi=180)
    plt.close(fig)


def spread_panels(levels):
    names = list(dict.fromkeys(levels.dataset))
    fig, axes = plt.subplots(2, len(names), figsize=(3.1 * len(names), 6.2))
    for j, name in enumerate(names):
        for i, (metric, color, label) in enumerate([('score', SCORE_COLOR, 'Nurovo score'), ('rating', RATING_COLOR, 'Pain rating')]):
            g = levels[(levels.dataset == name) & (levels.metric == metric)].sort_values('intensity_level')
            ax = axes[i, j]
            if g.empty:
                ax.set_visible(False); continue
            x = np.arange(1, len(g) + 1)
            ax.plot(x, g.between_sd, 'o-', color=color, lw=2, ms=8, mec='white', mew=2, label='across-person SD')
            ax.plot(x, g.within_geomean_sd, 's--', color=color, lw=2, ms=8, mec='white', mew=2, alpha=.6, label='within-person SD')
            ax.set_xticks(x, [f'L{k}' for k in x])
            ax.set_title(name if i == 0 else '', fontsize=9, color='#1f1f1e')
            if j == 0:
                ax.set_ylabel(f'{label} SD', color='#3d3d3a')
                ax.legend(fontsize=7, frameon=False)
            ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('SD by intensity level (L1 = lowest). Solid: across people. Dashed: within a person.', x=.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'sd_by_level_all_datasets.png', dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--boots', type=int, default=4999)
    ap.add_argument('--datasets', nargs='*')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    summary, features, levels = run(args.boots, args.datasets)
    summary.to_csv(OUT / 'comparison_summary.csv', index=False)
    features.to_csv(OUT / 'comparison_all_metrics.csv', index=False)
    levels.to_csv(OUT / 'comparison_per_level_spread.csv', index=False)
    counts = feature_counts(features)
    counts.to_csv(OUT / 'comparison_feature_counts.csv', index=False)
    forest(summary)
    spread_panels(levels)
    pd.set_option('display.width', 250)
    print(summary[['dataset', 'metric', 'n_people', 'within_person_effect_size', 'across_ratio', 'across_ci_low', 'across_ci_high',
                   'within_ratio', 'within_ci_low', 'within_ci_high', 'bp_total_ratio', 'bp_total_p']].round(3).to_string())
    print(counts.to_string())


if __name__ == '__main__':
    main()
