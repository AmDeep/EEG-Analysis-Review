"""Plots of EEG variance against pain in the three non-laser datasets.

Writes PNGs only, to stage31_clinical_nonlaser/plots/. Nothing else is written.

A) feature_vs_<x>_<dataset>_<feature>.png: two-panel figure in the style of ../plots.py
   (trials + mean ± SE per level + linear/quadratic fits; per-person lines + group mean).
   Title beta/p from a random-intercept mixed model; nonlinear = likelihood-ratio test of an
   added quadratic term (p < 0.05).
B) sd_by_level_<contrast>.png and sd_by_level_all_nonlaser.png: between-person SD (spread of
   person means) and within-person SD (geometric mean of person trial SDs) at each level of
   the published contrasts, on exactly the participants and cells used for the published ratios.
   Squared SD ratios reproduce the published between/within variance ratios (checked at run time).
C) forest_variance_ratios.png: published ratios and 95% CIs read straight from the result CSVs,
   plus the laser reference row (Li et al.).

Data loading reuses analyze_fixed_heat.py, analyze_contact_heat.py and analyze_heitmann.py,
with the primary settings: log10 band power, pooled blocks/flicker, 150 µV, 5 s windows, NRS gap >= 1.
"""

import os
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(HERE.parent / ".mpl-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import analyze_contact_heat as ach
import analyze_fixed_heat as afh
import analyze_heitmann as ah
from variance import cells, paired_cells

OUT = HERE / "plots"

# Style copied from ../plots.py
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE_AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": BASELINE_AXIS,
    "axes.labelcolor": INK_PRIMARY,
    "text.color": INK_PRIMARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "grid.color": GRIDLINE,
    "font.family": "sans-serif",
})

FIXED_LABELS = {"EEG_delta": "Cz log10 delta power", "EEG_theta": "Cz log10 theta power",
                "EEG_alpha": "Cz log10 alpha power", "EEG_beta": "Cz log10 beta power",
                "EEG_gamma": "Cz log10 gamma power"}
COLL_LABELS = {"theta_cz": "Cz theta change", "sensorimotor_alpha": "Sensorimotor alpha change",
               "sensorimotor_beta": "Sensorimotor beta change", "gamma_cz": "Cz gamma change",
               "n2p2_amplitude": "N2-P2 amplitude change"}
COLL_UNIT = "(baseline SD units)"
HEIT_LABELS = {"central_theta": "Cz log10 theta power", "sensorimotor_alpha": "Sensorimotor log10 alpha power",
               "posterior_alpha": "Posterior log10 alpha power", "sensorimotor_beta": "Sensorimotor log10 beta power",
               "central_low_gamma": "Cz log10 low gamma power"}


# ---------------------------------------------------------------- loading (mirrors analyze_*.py)

def load_fixed():
    """Heat trials (pain == 1) at the selected body area (Area 1), all chronic-pain patients."""
    subjects = {r["id"]: r for r in afh.read(HERE / "raspopovic_subjects_minimal.csv")}
    trials = [r for r in afh.read(HERE / "raspopovic_eeg_trials.csv") if r["Area"] == "1"]
    available = {r["id"] for r in trials}
    patients = {p for p in available
                if any(subjects[p][f"cohort_{label}"] == "1" for label in afh.COHORTS if label != "HC")}
    rows = []
    for r in trials:
        if r["id"] not in patients or r["pain"] != "1":
            continue
        row = dict(person=r["id"], nrs=float(r["NRS"]))
        for band in afh.BANDS:
            v = float(r[band])
            row[band] = np.log10(v) if v > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows), patients


def load_coll():
    with ach.SOURCE.open(newline="", encoding="utf-8") as handle:
        import csv
        raw = list(csv.DictReader(handle))
    data = ach.normalized(raw, 150)
    df = pd.DataFrame([dict(person=p, level=lvl, flicker=f, **vals) for p, lvl, f, vals in data])
    return data, df


def load_heitmann():
    cohort, windows = ah.load_data()
    pain = {p: (float(r["avg_pain_BL"]), float(r["avg_pain_FU"]))
            for p, r in cohort.items() if "n/a" not in (r["avg_pain_BL"], r["avg_pain_FU"])}
    order = {p: ((0, 1) if v[0] <= v[1] else (1, 0)) for p, v in pain.items()}
    retained = [r for r in windows if r["seconds"] == 5 and r["artifact_uv"] <= 150 and r["participant"] in pain]
    rows = []
    for r in retained:
        follow = r["visit"] == "ses-followup"
        rows.append(dict(person=r["participant"], visit=int(follow), nrs=pain[r["participant"]][int(follow)],
                         level=order[r["participant"]][follow], **{m: r[m] for m in ah.BANDS}))
    df = pd.DataFrame(rows)
    gap_people = {p for p, (a, b) in pain.items() if abs(b - a) >= 1}
    return df, gap_people


# ---------------------------------------------------------------- statistics

def mixed_model(sub, two_levels=False):
    """Random-intercept model y ~ x; LRT for an added (centred) quadratic term."""
    d = sub[["person", "x", "y"]].dropna().copy()
    d["xc2"] = (d["x"] - d["x"].mean()) ** 2
    def fit(formula):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for method in ("lbfgs", "powell", "nm"):
                result = smf.mixedlm(formula, d, groups=d["person"]).fit(reml=False, method=method)
                if np.isfinite(result.llf) and np.isfinite(result.pvalues).all():
                    return result
        raise RuntimeError(f"Mixed model did not converge: {formula}")

    lin = fit("y ~ x")
    if two_levels:
        return lin.params["x"], lin.pvalues["x"], None
    quad = fit("y ~ x + xc2")
    p_nl = stats.chi2.sf(max(2 * (quad.llf - lin.llf), 0), 1)
    return lin.params["x"], lin.pvalues["x"], p_nl < 0.05


def level_spread(observations, metric, people, minimum, boots=2000):
    """Per-level between/within SD on the same cells as variance.paired_cells (published ratios)."""
    grouped = cells(observations, (metric,))
    means, variances, _ = paired_cells(grouped, metric, people, (None,), minimum)
    n = len(means)
    out = dict(n=n)
    if n < 2:
        return out
    between_sd = np.std(means, axis=0, ddof=1)
    within_sd = np.sqrt(np.exp(np.log(variances).mean(axis=0)))
    out.update(between_sd=between_sd, within_sd=within_sd,
               between_ratio=(between_sd[1] / between_sd[0]) ** 2,
               within_ratio=(within_sd[1] / within_sd[0]) ** 2)
    if n >= 10:
        idx = np.random.default_rng(2301).integers(n, size=(boots, n))
        b = np.std(means[idx], axis=1, ddof=1)
        w = np.sqrt(np.exp(np.log(variances[idx]).mean(axis=1)))
        out.update(between_lo=np.quantile(b, .025, axis=0), between_hi=np.quantile(b, .975, axis=0),
                   within_lo=np.quantile(w, .025, axis=0), within_hi=np.quantile(w, .975, axis=0))
    return out


# ---------------------------------------------------------------- A) feature vs intensity

def style_axis(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, lw=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")


def feature_figure(sub, ylabel, xlabel, x_name, path, note, ticks=None):
    """sub: DataFrame with person, x (continuous), xbin (level used for means), y."""
    sub = sub.dropna(subset=["x", "y"])
    two_levels = sub["x"].nunique() == 2
    beta, p, nonlinear = mixed_model(sub, two_levels)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    ax = axes[0]
    means = sub.groupby("xbin")["y"].agg(["mean", "sem"]).reset_index()
    jitter = np.random.default_rng(0).uniform(-.06, .06, len(sub)) if two_levels else 0
    ax.scatter(sub["x"] + jitter, sub["y"], s=6, color=INK_MUTED, alpha=0.15, linewidths=0)
    ax.errorbar(means["xbin"], means["mean"], yerr=means["sem"], fmt="o", color=BLUE, markersize=6,
                capsize=3, zorder=3, label=f"Mean ± SE per {x_name}")
    x_fit = np.linspace(sub["x"].min(), sub["x"].max(), 100)
    ax.plot(x_fit, np.polyval(np.polyfit(sub["x"], sub["y"], 1), x_fit), color=BLUE, lw=2, label="Linear fit")
    if not two_levels:
        ax.plot(x_fit, np.polyval(np.polyfit(sub["x"], sub["y"], 2), x_fit), color=ORANGE, lw=2, ls="--",
                label="Quadratic fit")
    # Trial clouds can have long tails; keep the means readable.
    lo, hi = np.nanpercentile(sub["y"], [0.5, 99.5])
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    style_axis(ax, xlabel, ylabel)

    ax = axes[1]
    per = sub.groupby(["person", "xbin"])["y"].mean().reset_index()
    for _, g in per.groupby("person"):
        g = g.sort_values("xbin")
        ax.plot(g["xbin"], g["y"], color=INK_MUTED, alpha=0.35, lw=0.8)
    gm = per.groupby("xbin")["y"].mean().reset_index().sort_values("xbin")
    ax.plot(gm["xbin"], gm["y"], color=BLUE, lw=2.5, label="Group mean")
    style_axis(ax, xlabel, ylabel)

    if ticks is not None:
        for a in axes:
            a.set_xticks(*ticks)
            a.set_xlim(min(ticks[0]) - .4, max(ticks[0]) + .4)
    nl = "n/a (2 levels)" if nonlinear is None else ("yes" if nonlinear else "no")
    fig.suptitle(f"{ylabel.split(' (')[0]} vs. {x_name}  [β={beta:.3g}, p={p:.2g}, nonlinear={nl}]",
                 color=INK_PRIMARY, fontsize=11, y=0.985)
    fig.text(0.5, 0.925, note, ha="center", color=INK_SECONDARY, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def make_feature_figures(fixed, coll_df, heit, heit_people):
    paths = []
    n = fixed.person.nunique()
    for band in afh.BANDS:
        sub = fixed.assign(x=fixed.nrs, xbin=fixed.nrs.round(), y=fixed[band])
        paths.append(feature_figure(
            sub, FIXED_LABELS[band], "Trial pain rating (NRS 0–10)", "trial NRS",
            OUT / f"feature_vs_nrs_fixed_heat_{band.split('_')[1]}.png",
            f"Fixed 52 °C contact heat, heat trials at the selected body area, {n} chronic-pain patients"))
    n = coll_df.person.nunique()
    for m in ach.METRICS:
        lab = f"{COLL_LABELS[m]} {COLL_UNIT}"
        sub = coll_df.assign(x=coll_df.level.astype(float), xbin=coll_df.level.astype(float), y=coll_df[m])
        paths.append(feature_figure(
            sub, lab, "Calibrated temperature", "temperature level", OUT / f"feature_vs_temperature_coll_{m}.png",
            f"Coll calibrated contact heat (ds006897), 150 µV, all flicker conditions, {n} participants",
            ticks=([1, 2], ["Low", "High"])))
        sub = coll_df.assign(x=coll_df.rating, xbin=coll_df.rating.round(), y=coll_df[m])
        paths.append(feature_figure(
            sub, lab, "Trial pain rating (NRS 0–10)", "trial NRS", OUT / f"feature_vs_nrs_coll_{m}.png",
            f"Coll calibrated contact heat (ds006897), both temperatures pooled, {n} participants"))
    h = heit[heit.person.isin(heit_people)]
    counts = h.groupby(["person", "visit"]).size().unstack()
    keep = counts.index[(counts >= 8).all(axis=1)]
    h = h[h.person.isin(keep)]
    for m in ah.BANDS:
        sub = h.assign(x=h.nrs, xbin=h.nrs, y=h[m])
        paths.append(feature_figure(
            sub, HEIT_LABELS[m], "Visit pain rating (NRS 0–10, past 4 weeks)", "visit NRS",
            OUT / f"feature_vs_nrs_heitmann_{m}.png",
            f"Heitmann resting EEG, 5 s windows, 150 µV, {len(keep)} patients with visit NRS differing by ≥1"))
    return paths


# ---------------------------------------------------------------- B) SD by level

def contrasts(fixed, patients, coll_data, heit, heit_people):
    """Yield (key, title, level labels, metrics, labels, results) for each published contrast."""
    out = []
    obs = [(r.person, int(r.nrs >= 5), None, r._asdict()) for r in fixed.itertuples(index=False)
           if 0 <= r.nrs <= 3 or 5 <= r.nrs <= 10]
    out.append(("fixed_heat_trial_nrs", "Fixed 52 °C heat: trials rated 0–3 vs 5–10", ["0–3", "5–10"],
                list(afh.BANDS), FIXED_LABELS, {m: level_spread(obs, m, patients, 8) for m in afh.BANDS},
                ("higher_vs_lower_trial_nrs",)))
    people = {r[0] for r in coll_data}
    obs = [(p, lvl - 1, None, v) for p, lvl, f, v in coll_data]
    out.append(("coll_temperature", "Coll calibrated heat: low vs high temperature", ["Low", "High"],
                list(ach.METRICS), COLL_LABELS, {m: level_spread(obs, m, people, 8) for m in ach.METRICS},
                ("administered_temperature",)))
    for dose, name in ((1, "low"), (2, "high")):
        rows = [r for r in coll_data if r[1] == dose]
        people = {r[0] for r in rows}
        obs = [(p, int(v["rating"] >= 5), None, v) for p, lvl, f, v in rows
               if 0 <= v["rating"] <= 3 or 5 <= v["rating"] <= 10]
        out.append((f"coll_rating_{name}_temperature", f"Coll at the {name} temperature: trials rated 0–3 vs 5–10",
                    ["0–3", "5–10"], list(ach.METRICS), COLL_LABELS,
                    {m: level_spread(obs, m, people, 8) for m in ach.METRICS}, (f"reported_pain_at_{name}_dose",)))
    obs = [(r.person, r.level, None, r._asdict()) for r in heit.itertuples(index=False)]
    out.append(("heitmann_visit_nrs", "Heitmann resting EEG: lower vs higher NRS visit", ["Lower", "Higher"],
                list(ah.BANDS), HEIT_LABELS, {m: level_spread(obs, m, heit_people, 8) for m in ah.BANDS}, ()))
    return out


def short(label):
    return label.replace(" log10", "").replace(" change", "").replace(" power", "")


def spread_axis(ax, res, levels, title, show_legend, ylabel):
    if res.get("n", 0) < 2:
        ax.text(.5, .5, "too few people", ha="center", va="center", transform=ax.transAxes, color=INK_MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=9, color=INK_PRIMARY)
        return
    x = np.array([1, 2])
    for key, marker, ls, alpha, lab in (("between", "o", "-", 1, "Between-person SD"),
                                         ("within", "s", "--", .6, "Within-person SD")):
        y = res[f"{key}_sd"]
        if f"{key}_lo" in res:
            ax.errorbar(x + (-.03 if key == "between" else .03), y,
                        yerr=[y - res[f"{key}_lo"], res[f"{key}_hi"] - y], fmt="none", ecolor=BLUE,
                        alpha=.35 * alpha + .1, capsize=2, lw=1)
        ax.plot(x, y, marker=marker, ls=ls, color=BLUE, lw=2, ms=7, mec="white", mew=1.5, alpha=alpha, label=lab)
    ax.set_xticks(x, levels)
    ax.set_xlim(.6, 2.4)
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=9.5, color=INK_PRIMARY, pad=16)
    ax.text(.5, 1.015, f"n={res['n']}, variance ratio between {res['between_ratio']:.2f}, "
            f"within {res['within_ratio']:.2f}", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7.5, color=INK_SECONDARY)
    ax.grid(True, lw=.5)
    ax.spines[["top", "right"]].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)


def add_spread_legend(fig):
    handles = [plt.Line2D([], [], color=BLUE, marker="o", lw=2, mec="white", label="Between-person SD"),
               plt.Line2D([], [], color=BLUE, marker="s", ls="--", lw=2, alpha=.6, mec="white",
                          label="Within-person SD")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8.5)


def make_spread_figures(all_contrasts):
    paths = []
    for key, title, levels, metrics, labels, results, _ in all_contrasts:
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics), 3.6))
        for j, m in enumerate(metrics):
            spread_axis(axes[j], results[m], levels, short(labels[m]), j == 0, "SD" if j == 0 else None)
        fig.suptitle(f"{title}. Between: SD of person means. Within: geometric-mean trial SD. "
                     "Bars: 95% participant bootstrap.",
                     x=.01, ha="left", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, .9])
        add_spread_legend(fig)
        path = OUT / f"sd_by_level_{key}.png"
        fig.savefig(path, dpi=150, facecolor=SURFACE)
        plt.close(fig)
        paths.append(path)

    fig, axes = plt.subplots(len(all_contrasts), 5, figsize=(16, 3.0 * len(all_contrasts)))
    for i, (key, title, levels, metrics, labels, results, _) in enumerate(all_contrasts):
        for j, m in enumerate(metrics):
            spread_axis(axes[i, j], results[m], levels, short(labels[m]), i == 0 and j == 0,
                        "SD" if j == 0 else None)
        title_text = axes[i, 0].annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(-40, 36),
                                         textcoords="offset points", fontsize=10.5, fontweight="bold",
                                         color=INK_PRIMARY)
        title_text.set_in_layout(False)
    fig.suptitle("SD by pain level in the non-laser datasets. Between: SD of person means. "
                 "Within: geometric-mean trial SD. Bars: 95% participant bootstrap.",
                 x=.01, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .965], h_pad=4.5, w_pad=2)
    add_spread_legend(fig)
    path = OUT / "sd_by_level_all_nonlaser.png"
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    paths.append(path)
    return paths


# ---------------------------------------------------------------- C) forest plot

def published_rows():
    f = pd.read_csv(HERE / "fixed_heat_2024_variance.csv")
    f = f.query("contrast == 'higher_vs_lower_trial_nrs' and cohort == 'all_patients' and scale == 'log10' "
                "and block == 'pooled'")
    c = pd.read_csv(HERE / "coll_dose_and_rating_variance.csv").query("cutoff_uv == 150 and flicker == 'pooled'")
    c = c[c.feature != "rating"]
    h = pd.read_csv(HERE / "heitmann_paired_variance.csv").query(
        "seconds == 5 and cutoff_uv == 150 and nrs_gap == 1 and subgroup == 'all_diagnoses'")
    groups = [
        ("Fixed 52 °C heat, trials rated 5–10 vs 0–3", f, FIXED_LABELS),
        ("Coll calibrated heat, high vs low temperature", c[c.contrast == "administered_temperature"], COLL_LABELS),
        ("Coll, rated 5–10 vs 0–3 at the low temperature", c[c.contrast == "reported_pain_at_low_dose"], COLL_LABELS),
        ("Coll, rated 5–10 vs 0–3 at the high temperature", c[c.contrast == "reported_pain_at_high_dose"], COLL_LABELS),
        ("Heitmann resting EEG, higher vs lower NRS visit", h, HEIT_LABELS),
    ]
    return groups


def make_forest():
    groups = published_rows()
    rows = []  # (label, is_header, color, values dict or None)
    for title, d, labels in groups:
        n = int(d.n_people.iloc[0])
        rows.append((f"{title} (n={n}{', no CI' if n < 10 else ''})", True, None, None))
        for r in d.itertuples(index=False):
            rows.append((short(labels[r.feature]), False, BLUE, r._asdict()))
    rows.append(("Laser reference, Li et al.", True, None, None))
    rows.append(("Low-frequency LEP power", False, ORANGE,
                 dict(between_ratio=1.85, between_ci_low=1.26, between_ci_high=2.96,
                      within_ratio=1.87, within_ci_low=1.57, within_ci_high=2.23)))
    y = np.arange(len(rows))[::-1].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.36 * len(rows) + 1.6), sharey=True)
    for ax, key, name in ((axes[0], "between", "Between-person variance ratio (spread of person means)"),
                          (axes[1], "within", "Within-person variance ratio (trial-to-trial spread)")):
        ax.axvline(1, color=INK_MUTED, lw=1, ls="--", zorder=0)
        for yi, (label, header, color, v) in zip(y, rows):
            if header:
                continue
            est, lo, hi = v[f"{key}_ratio"], v.get(f"{key}_ci_low", np.nan), v.get(f"{key}_ci_high", np.nan)
            has_ci = np.isfinite(lo) and np.isfinite(hi)
            excludes = has_ci and (lo > 1 or hi < 1)
            if has_ci:
                ax.hlines(yi, lo, hi, color=color, lw=2)
            ax.plot(est, yi, "o", ms=7, color=color if excludes else SURFACE,
                    mec=color, mew=1.8, zorder=3)
            text = f"{est:.2f} ({lo:.2f}–{hi:.2f})" if has_ci else f"{est:.2f}"
            ax.annotate(text, (1, yi), xycoords=("axes fraction", "data"), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK_SECONDARY)
        ax.set_xscale("log")
        ax.set_xlim(.15, 10)
        ax.xaxis.set_major_locator(FixedLocator([.25, .5, 1, 2, 4, 8]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(name, fontsize=10, loc="left", color=INK_PRIMARY)
        ax.set_xlabel("Higher / lower pain (log scale; 1 = no change)", fontsize=9, color=INK_SECONDARY)
        ax.grid(axis="x", lw=.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for yi, (label, header, _, _) in zip(y, rows):
            if header:
                ax.axhspan(yi - .5, yi + .5, color=GRIDLINE, alpha=.45, lw=0, zorder=0)
    axes[0].set_yticks(y, [r[0] for r in rows])
    for tick, (label, header, color, _) in zip(axes[0].get_yticklabels(), rows):
        tick.set_color(INK_PRIMARY if header else (color if color == ORANGE else INK_SECONDARY))
        tick.set_fontweight("bold" if header else "normal")
        tick.set_fontsize(8.5)
    axes[0].set_ylim(-.6, len(rows) - .4)
    fig.suptitle("Published EEG variance ratios, non-laser datasets vs. laser reference. "
                 "Filled: 95% participant-bootstrap CI excludes 1. Open: CI includes 1 or not estimated.",
                 x=.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, .96], w_pad=8)
    path = OUT / "forest_variance_ratios.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- checks

def check_against_csv(all_contrasts):
    f = pd.read_csv(HERE / "fixed_heat_2024_variance.csv").query(
        "cohort == 'all_patients' and scale == 'log10' and block == 'pooled'")
    c = pd.read_csv(HERE / "coll_dose_and_rating_variance.csv").query("cutoff_uv == 150 and flicker == 'pooled'")
    h = pd.read_csv(HERE / "heitmann_paired_variance.csv").query(
        "seconds == 5 and cutoff_uv == 150 and nrs_gap == 1 and subgroup == 'all_diagnoses'")
    worst = 0
    print(f"{'contrast':34s} {'feature':20s} {'n':>4s} {'between plot/csv':>20s} {'within plot/csv':>20s}")
    for key, _, _, metrics, _, results, csv_contrast in all_contrasts:
        table = h if key.startswith("heitmann") else (f if key.startswith("fixed") else c)
        if csv_contrast:
            table = table[table.contrast == csv_contrast[0]]
        for m in metrics:
            res, row = results[m], table[table.feature == m].iloc[0]
            if res.get("n", 0) < 2:
                continue
            worst = max(worst, abs(res["between_ratio"] - row.between_ratio), abs(res["within_ratio"] - row.within_ratio))
            print(f"{key:34s} {m:20s} {res['n']:4d} {res['between_ratio']:9.4f}/{row.between_ratio:<9.4f} "
                  f"{res['within_ratio']:9.4f}/{row.within_ratio:<9.4f}  csv n={int(row.n_people)}")
    print(f"Largest absolute difference between plotted and published ratios: {worst:.2e}")
    if worst > 1e-6:
        raise ValueError("Plotted data do not reproduce the published ratios.")


def main():
    OUT.mkdir(exist_ok=True)
    fixed, patients = load_fixed()
    coll_data, coll_df = load_coll()
    heit, heit_people = load_heitmann()
    all_contrasts = contrasts(fixed, patients, coll_data, heit, heit_people)
    check_against_csv(all_contrasts)
    paths = make_feature_figures(fixed, coll_df, heit, heit_people)
    paths += make_spread_figures(all_contrasts)
    paths.append(make_forest())
    missing = [p for p in paths if not p.exists()]
    for p in paths:
        print("saved", p.relative_to(HERE))
    print(f"{len(paths)} PNGs, {len(missing)} missing")


if __name__ == "__main__":
    main()
