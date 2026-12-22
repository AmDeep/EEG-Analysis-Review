#!/usr/bin/env python3
"""Stage 32: in laser data, is the variance increase driven by dose or by perceived pain?

The non-laser datasets (Stage 31) showed EEG variance rising with perceived pain at a
fixed stimulus, but not with a calibrated temperature step. This reruns the between-
and within-person variance analysis on the laser datasets, separating the two:

  dose                highest vs lowest laser energy, same person (as in Stage 28)
  perception_fixed    trials rated 5-10 vs 0-3 at the SAME energy, same person
                      (the fixed-heat contrast; median split as a sensitivity check)
  joint model         log variance of person x energy x rating-band cells regressed on
                      within-person energy and within-person rating together, so each
                      effect is estimated with the other held fixed

Datasets (trial tables already produced by earlier stages):
  Munich visit 1/2 (4 shared doses), Nickel (2 shared doses), bsv86 (3 calibrated
  levels), Zhao within-person cohort (ds005293/ds005473, many doses), Zhao
  fixed-dose cohorts (7 datasets, perception contrast only), Li et al. (2 doses).

Ratings are put on 0-10. Ratios are higher / lower. Between = variance of person means;
within = geometric mean of each person's variance ratio. 95% intervals resample people.

Run from response_analysis/:  python stage32_laser_perception_vs_dose.py
Outputs: stage32_laser_perception/ (start with results.md)
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "stage32_laser_perception"
N_BOOT = 1999
MIN_TRIALS = 8          # per person x energy x rating group (fixed-heat rule)
MIN_SPLIT = 5           # per half in the median-split sensitivity check
MIN_MODEL_CELL = 5      # trials per cell in the joint model
MIN_PEOPLE = 5
FEATURES = ["sensorimotor_alpha_z", "sensorimotor_beta_z", "theta_cz_z", "gamma_cz_z",
            "n2p2_amplitude_z", "response_variability_z"]
LABELS = {"score": "Nurovo score (held-out)", "sensorimotor_alpha_z": "Sensorimotor alpha",
          "sensorimotor_beta_z": "Sensorimotor beta", "theta_cz_z": "Cz theta", "gamma_cz_z": "Cz gamma",
          "n2p2_amplitude_z": "N2–P2 amplitude", "response_variability_z": "Cz signal SD",
          "lep_pp": "Low-frequency LEP power", "alpha_pp2": "Poststimulus alpha", "gamma_pp": "Poststimulus gamma",
          "lepamp": "LEP amplitude"}
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#898781"


# ----------------------------------------------------------------------------- data

def load():
    sets = {}
    cols = ["global_subject", "rating", "nurovo_ridge", *FEATURES]
    m = pd.read_csv(ROOT / "stage25_munich/scored_trials_1s.csv",
                    usecols=cols + ["session", "laser_energy_j", "rating_ambiguous", "rating_out_of_range"])
    m = m[~m.rating_ambiguous.astype(bool) & ~m.rating_out_of_range.astype(bool)]
    for s in (1, 2):
        part = m[m.session.eq(s)]
        sets[f"Munich visit {s}"] = part.assign(person=part.global_subject, energy=part.laser_energy_j,
                                                rating10=part.rating / 10, score=part.nurovo_ridge)
    n = pd.read_csv(ROOT / "stage26_nickel/scored_trials_1s.csv", usecols=cols + ["laser_energy_j", "catch_trial"])
    n = n[~n.catch_trial.astype(bool)] if n.catch_trial.dtype != object else n[n.catch_trial.astype(str).str.lower().ne("true")]
    sets["Nickel"] = n.assign(person=n.global_subject, energy=n.laser_energy_j, rating10=n.rating / 10,
                              score=n.nurovo_ridge)
    b = pd.read_csv(ROOT / "stage23_bsv86/scored_trials_1s.csv", usecols=cols + ["intensity_level", "qc_keep"])
    b = b[b.qc_keep.astype(bool)]
    sets["bsv86 (calibrated)"] = b.assign(person=b.global_subject, energy=b.intensity_level, rating10=b.rating / 10,
                                          score=b.nurovo_ridge)
    zn = pd.read_csv(ROOT / "stage18_nrs_scored_trials.csv",
                     usecols=["dataset", "global_subject", "epoch", "laser_power", "rating", *FEATURES])
    zs = pd.read_csv(ROOT / "stage18_scored_trials.csv", usecols=["global_subject", "epoch", "pain_score_oof_raw"])
    z = zn.merge(zs, on=["global_subject", "epoch"], how="left", validate="one_to_one")
    z = z.assign(person=z.global_subject, energy=z.laser_power, rating10=z.rating, score=z.pain_score_oof_raw)
    within = z.dataset.isin(["ds005293", "ds005473"])
    sets["Zhao within-person"] = z[within]
    sets["Zhao fixed-dose cohorts"] = z[~within]
    li = pd.read_csv(ROOT / "stage30_public_variance/data_with_postpain_prestim_lmm_new.csv",
                     usecols=["pid", "painname", "intensity", "lep_pp", "alpha_pp2", "gamma_pp", "lepamp"])
    for c in ["intensity", "lep_pp", "alpha_pp2", "gamma_pp", "lepamp"]:
        li[c] = pd.to_numeric(li[c], errors="coerce")
    li = li.assign(person=li.pid.astype(str), energy=li.painname.map({"LowPain": 3.25, "HighPain": 3.75}),
                   rating10=li.intensity / 10 if li.intensity.max() > 10 else li.intensity)
    sets["Li et al."] = li
    return sets


def metrics_for(name):
    return ["lep_pp", "alpha_pp2", "gamma_pp", "lepamp"] if name == "Li et al." else ["score", *FEATURES]


# ------------------------------------------------------------------------ contrasts

def ci(draws):
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return (np.quantile(d, 0.025), np.quantile(d, 0.975)) if len(d) > 20 else (np.nan, np.nan)


def tp(x):
    from scipy import stats
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(stats.ttest_1samp(x, 0).pvalue) if len(x) > 2 and np.ptp(x) > 0 else np.nan


def stratified(cells, seed=3201):
    """cells: person, stratum, mean_lo, mean_hi, var_lo, var_hi (one row per person x stratum).
    Within: per person, mean log ratio over strata. Between: per stratum, log ratio of the
    variance of person means, averaged over strata weighted by people."""
    cells = cells[(cells.var_lo > 0) & (cells.var_hi > 0)]
    people = cells.person.unique()
    n = len(people)
    row = dict(n_people=n, n_cells=len(cells))
    if n < 2:
        return dict(row, status="too_few_people")
    idx = {p: i for i, p in enumerate(people)}
    cells = cells.assign(pi=cells.person.map(idx), lr=np.log(cells.var_hi / cells.var_lo))
    per_person = cells.groupby("pi").lr.mean().reindex(range(n)).to_numpy()
    strata = [g for _, g in cells.groupby("stratum") if len(g) >= 3]

    def between(weights):
        num = den = 0.0
        for g in strata:
            w = weights[g.pi.to_numpy()]
            if w.sum() < 3:
                continue
            def wvar(x):
                mu = np.sum(w * x) / w.sum()
                return np.sum(w * (x - mu) ** 2) / (w.sum() - 1)
            lo, hi = wvar(g.mean_lo.to_numpy()), wvar(g.mean_hi.to_numpy())
            if lo > 0 and hi > 0:
                num += w.sum() * np.log(hi / lo)
                den += w.sum()
        return np.exp(num / den) if den else np.nan

    row.update(within_ratio=float(np.exp(per_person.mean())), within_p=tp(per_person),
               fraction_within_increasing=float((per_person > 0).mean()),
               between_ratio=between(np.ones(n)), mean_difference=float((cells.mean_hi - cells.mean_lo).mean()),
               status="ok" if n >= MIN_PEOPLE else "point_estimate_only")
    if n >= MIN_PEOPLE:
        rng = np.random.default_rng(seed)
        w_draws, b_draws = [], []
        for _ in range(N_BOOT):
            counts = np.bincount(rng.integers(n, size=n), minlength=n).astype(float)
            w_draws.append(np.exp(np.sum(counts * per_person) / n))
            b_draws.append(between(counts))
        row["within_ci_low"], row["within_ci_high"] = ci(w_draws)
        row["between_ci_low"], row["between_ci_high"] = ci(b_draws)
    return row


def cell_table(d, metric, lo_mask, hi_mask, min_n, stratum):
    keys = ["person"] + ([stratum] if stratum else [])
    lo = d[lo_mask].groupby(keys)[metric].agg(["mean", "var", "count"])
    hi = d[hi_mask].groupby(keys)[metric].agg(["mean", "var", "count"])
    j = lo.join(hi, lsuffix="_lo", rsuffix="_hi", how="inner")
    j = j[(j.count_lo >= min_n) & (j.count_hi >= min_n)].reset_index()
    j["stratum"] = j[stratum] if stratum else "all"
    return j


def contrasts(name, d):
    rows = []
    for metric in metrics_for(name):
        x = d[d[metric].notna() & d.energy.notna()]
        base = dict(dataset=name, metric=metric)
        if x.groupby("person").energy.nunique().gt(1).any():
            ext = x.groupby("person").energy.agg(["min", "max"])
            lo = x.energy.eq(x.person.map(ext["min"])) & x.person.map(ext["max"] > ext["min"])
            hi = x.energy.eq(x.person.map(ext["max"])) & x.person.map(ext["max"] > ext["min"])
            rows.append(dict(base, contrast="dose: highest vs lowest energy",
                             **stratified(cell_table(x, metric, lo, hi, MIN_TRIALS, None))))
        xr = x[x.rating10.notna()]
        rows.append(dict(base, contrast="perception: rated 5–10 vs 0–3, same energy",
                         **stratified(cell_table(xr, metric, xr.rating10.le(3), xr.rating10.ge(5), MIN_TRIALS, "energy"))))
        med = xr.groupby(["person", "energy"]).rating10.transform("median")
        rows.append(dict(base, contrast="perception: above vs below own median, same energy",
                         **stratified(cell_table(xr, metric, xr.rating10.lt(med), xr.rating10.gt(med), MIN_SPLIT, "energy"))))
    return rows


# ------------------------------------------------------------------------ joint model

def joint_models(name, d):
    rows = []
    x = d[d.rating10.notna() & d.energy.notna()].copy()
    x["band"] = pd.cut(x.rating10, [-0.01, 3, 6, 10.01], labels=False)
    multi_dose = x.groupby("person").energy.nunique().gt(1).any()
    step = 1.0 if name == "bsv86 (calibrated)" else 0.5
    for metric in metrics_for(name):
        g = x[x[metric].notna()].groupby(["person", "energy", "band"])
        c = g.agg(n=(metric, "size"), var=(metric, "var"), rating=("rating10", "mean")).reset_index()
        c = c[(c.n >= MIN_MODEL_CELL) & (c["var"] > 0)]
        c["logvar"] = np.log(c["var"])
        for col in ("energy", "rating"):
            c[col + "_b"] = c.groupby("person")[col].transform("mean")
            c[col + "_w"] = c[col] - c[col + "_b"]
        terms = (["energy_w", "rating_w"] if multi_dose else ["rating_w"])
        formula = "logvar ~ " + " + ".join(terms + ["energy_b", "rating_b"] if multi_dose else terms + ["rating_b"])
        row = dict(dataset=name, metric=metric, n_people=c.person.nunique(), n_cells=len(c),
                   energy_unit=("1 level" if step == 1.0 else "0.5 J"))
        if c.person.nunique() < MIN_PEOPLE or len(c) < 15:
            rows.append(dict(row, status="insufficient"))
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.mixedlm(formula, c, groups=c.person).fit(reml=True, method=["lbfgs", "powell"])
            if not np.isfinite(fit.llf):
                raise ValueError("non-finite")
            row["method"] = "mixed"
        except Exception:
            fit = smf.ols(formula, c).fit(cov_type="cluster", cov_kwds={"groups": c.person.astype("category").cat.codes})
            row["method"] = "ols_cluster"
        conf = fit.conf_int()
        for term, scale, label in (("energy_w", step, "dose"), ("rating_w", 1.0, "rating")):
            if term in fit.params:
                b = fit.params[term] * scale
                row.update({f"{label}_variance_multiplier": np.exp(b),
                            f"{label}_ci_low": np.exp(conf.loc[term, 0] * scale),
                            f"{label}_ci_high": np.exp(conf.loc[term, 1] * scale),
                            f"{label}_p": fit.pvalues[term]})
        rows.append(dict(row, status="ok"))
    return rows


def fdr(frame, cols, group):
    for col in cols:
        q = col.replace("_p", "_q")
        frame[q] = np.nan
        for _, part in frame.groupby(group):
            v = part[col].dropna()
            if len(v):
                frame.loc[v.index, q] = multipletests(v, method="fdr_bh")[1]
    return frame


# ---------------------------------------------------------------------------- plots

def style(ax):
    ax.set_facecolor("#fcfcfb")
    ax.grid(color="#e4e2dd", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def forest(c, path):
    want = ["dose: highest vs lowest energy", "perception: rated 5–10 vs 0–3, same energy"]
    s = c[c.contrast.isin(want) & c.within_ratio.notna()].copy()
    s["key"] = s.dataset + " · " + s.metric.map(LABELS)
    keys = list(dict.fromkeys(s.key))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.3 * len(keys) + 2), dpi=150, sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    y = {k: i for i, k in enumerate(keys[::-1])}
    for ax, kind in zip(axes, ("within", "between")):
        for contrast, color, off in ((want[0], BLUE, 0.17), (want[1], ORANGE, -0.17)):
            part = s[s.contrast.eq(contrast)]
            for _, r in part.iterrows():
                yy = y[r.key] + off
                lo, hi = r.get(f"{kind}_ci_low"), r.get(f"{kind}_ci_high")
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([max(lo, 0.1), min(hi, 50)], [yy, yy], color=color, lw=1.3)
                est = r[f"{kind}_ratio"]
                if np.isfinite(est):
                    sig = np.isfinite(lo) and (lo > 1 or hi < 1)
                    ax.scatter(np.clip(est, 0.1, 50), yy, s=26, color=color, facecolors=color if sig else "none", lw=1.3, zorder=3)
            ax.scatter([], [], color=color, label="Dose (highest vs lowest energy)" if contrast == want[0]
                       else "Perception (rated 5–10 vs 0–3 at the same energy)")
        ax.axvline(1, color="#14161a", lw=1)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(f"{kind.capitalize()}-person variance ratio", fontsize=10)
        ax.set_yticks(list(y.values()), list(y.keys()), fontsize=7)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Laser: does variance follow the dose or the perceived pain? (filled = CI excludes 1)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def model_plot(mo, path):
    s = mo[mo.status.eq("ok")].copy()
    s["key"] = s.dataset + " · " + s.metric.map(LABELS)
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(s) + 1.8), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    y = np.arange(len(s))[::-1]
    for off, label, color in ((0.15, "dose", BLUE), (-0.15, "rating", ORANGE)):
        if f"{label}_variance_multiplier" not in s:
            continue
        est, lo, hi = (s[f"{label}_{k}"].to_numpy(float) for k in ("variance_multiplier", "ci_low", "ci_high"))
        ok = np.isfinite(est)
        ax.hlines(y[ok] + off, lo[ok], hi[ok], color=color, lw=1.3)
        ax.scatter(est[ok], y[ok] + off, color=color, s=22, zorder=3,
                   label="Per dose step (0.5 J or 1 level), rating held fixed" if label == "dose"
                   else "Per NRS point, dose held fixed")
    ax.axvline(1, color="#14161a", lw=1)
    ax.set_yticks(y, s.key, fontsize=7)
    ax.set_xlabel("Within-person variance multiplier (95% CI)")
    ax.set_title("Joint model: dose and perceived pain effects on within-person variance", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def sd_plot(sets, path, metric_by_set):
    names = [n for n in sets if n != "Zhao fixed-dose cohorts"]
    fig, axes = plt.subplots(2, len(names), figsize=(3.1 * len(names), 6), dpi=150, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for j, name in enumerate(names):
        d, metric = sets[name], metric_by_set(name)
        x = d[d[metric].notna() & d.rating10.notna()]
        levels = sorted(x.energy.unique())
        if len(levels) > 6:
            levels = [l for l in levels if x[x.energy.eq(l)].person.nunique() >= 20]
        for band, mask, color in (("Rated 0–3", x.rating10.le(3), BLUE), ("Rated 5–10", x.rating10.ge(5), ORANGE)):
            within, between = [], []
            for lv in levels:
                g = x[mask & x.energy.eq(lv)].groupby("person")[metric].agg(["mean", "var", "count"])
                g = g[g["count"] >= MIN_TRIALS]
                within.append(np.sqrt(g["var"].mean()) if len(g) >= 3 else np.nan)
                between.append(g["mean"].std() if len(g) >= 3 else np.nan)
            axes[0, j].plot(levels, within, marker="o", color=color, lw=2, label=band)
            axes[1, j].plot(levels, between, marker="o", color=color, lw=2, label=band)
        axes[0, j].set_title(f"{name}\n{LABELS.get(metric, metric)}", fontsize=8)
        axes[1, j].set_xlabel("Laser energy" if "bsv86" not in name else "Calibrated level", fontsize=8)
        for i in (0, 1):
            style(axes[i, j])
            axes[i, j].tick_params(labelsize=7)
    axes[0, 0].set_ylabel("Within-person SD", fontsize=8)
    axes[1, 0].set_ylabel("Between-person SD", fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Spread at each energy, split by how painful the trial was rated", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------- report

def fmt(r, kind):
    e = r.get(f"{kind}_ratio", np.nan)
    if not np.isfinite(e):
        return "–"
    lo, hi = r.get(f"{kind}_ci_low", np.nan), r.get(f"{kind}_ci_high", np.nan)
    t = f"{e:.2f}" + (f" ({lo:.2f}–{hi:.2f})" if np.isfinite(lo) else "")
    return f"**{t}**" if np.isfinite(lo) and (lo > 1 or hi < 1) else t


def report(c, mo):
    lines = ["# Stage 32: laser variance, dose vs perceived pain", "",
             "Ratios are higher / lower. Bold = 95% person-bootstrap interval excludes 1. "
             "Perception contrast = trials rated 5–10 vs 0–3 at the same laser energy (fixed-heat rule, ≥8 trials per group).",
             "", "| Dataset | Metric | Dose within | Dose between | Perception within | Perception between | People (dose / perception) |",
             "|---|---|---|---|---|---|---|"]
    dose = c[c.contrast.str.startswith("dose")].set_index(["dataset", "metric"])
    per = c[c.contrast.eq("perception: rated 5–10 vs 0–3, same energy")].set_index(["dataset", "metric"])
    for key in per.index:
        dr = dose.loc[key].to_dict() if key in dose.index else {}
        pr = per.loc[key].to_dict()
        lines.append(f"| {key[0]} | {LABELS.get(key[1], key[1])} | {fmt(dr, 'within')} | {fmt(dr, 'between')} | "
                     f"{fmt(pr, 'within')} | {fmt(pr, 'between')} | {int(dr.get('n_people', 0))} / {int(pr.get('n_people', 0))} |")
    lines += ["", "## Joint model (within-person variance multiplier)", "",
              "| Dataset | Metric | Per dose step, rating fixed | Per NRS point, dose fixed | People | Method |", "|---|---|---|---|---|---|"]
    for _, r in mo[mo.status.eq("ok")].iterrows():
        def m(label):
            e = r.get(f"{label}_variance_multiplier", np.nan)
            if not np.isfinite(e):
                return "–"
            t = f"{e:.3f} ({r[f'{label}_ci_low']:.3f}–{r[f'{label}_ci_high']:.3f})"
            q = r.get(f"{label}_q", np.nan)
            return f"**{t}**" if np.isfinite(q) and q < 0.05 else t
        lines.append(f"| {r.dataset} | {LABELS.get(r.metric, r.metric)} | {m('dose')} ({r.energy_unit}) | {m('rating')} | {r.n_people} | {r.method} |")
    lines += ["", "Bold in the model table = q < 0.05 across metrics within dataset.", "",
              "Files: `contrasts.csv` (all contrasts incl. median-split sensitivity), `joint_models.csv`, "
              "`forest_dose_vs_perception.png`, `joint_model_effects.png`, `sd_by_energy_and_rating.png`."]
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    sets = load()
    for name, d in sets.items():
        print(f"{name}: {d.person.nunique()} people, {len(d)} trials, energies {sorted(d.energy.dropna().unique())[:6]}", flush=True)
    c = pd.DataFrame([r for name, d in sets.items() for r in contrasts(name, d)])
    c.to_csv(OUT / "contrasts.csv", index=False)
    mo = pd.DataFrame([r for name, d in sets.items() for r in joint_models(name, d)])
    mo = fdr(mo, [col for col in ("dose_p", "rating_p") if col in mo], "dataset")
    mo.to_csv(OUT / "joint_models.csv", index=False)
    forest(c, OUT / "forest_dose_vs_perception.png")
    model_plot(mo, OUT / "joint_model_effects.png")
    sd_plot(sets, OUT / "sd_by_energy_and_rating.png", lambda n: "lep_pp" if n == "Li et al." else "score")
    report(c, mo)
    print("Done:", OUT / "results.md")


if __name__ == "__main__":
    main()
