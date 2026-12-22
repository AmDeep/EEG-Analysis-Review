"""Coll contact heat: pain rating across the session for every participant, and EEG
signals against the rating.

1. plots/coll_rating_by_trial_all_patients.png  one panel per participant: trial number vs
   0-10 rating, the two calibrated temperatures in separate colours with their own
   running mean (temperatures never pooled). Also one PNG per participant in
   plots/coll_rating_by_trial/.
2. plots/coll_eeg_vs_rating.png  for each EEG feature (baseline-SD-normalised response,
   150 uV QC, as in analyze_contact_heat.py): top row = change from the person's own mean
   at that temperature, by rating; bottom row = each person's trial-to-trial SD at that
   rating. Lower and higher temperature shown separately.

Run: python plot_coll_trials_and_eeg.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "stage27_coll" / "features_combined_1s.csv"
PLOTS = ROOT / "plots"
FEATURES = {"theta_cz": "Cz theta", "sensorimotor_alpha": "Sensorimotor alpha",
            "sensorimotor_beta": "Sensorimotor beta", "gamma_cz": "Cz gamma", "n2p2_amplitude": "N2–P2 amplitude"}
TEMP = {1: ("Lower temperature", "#2a78d6"), 2: ("Higher temperature", "#eb6834")}
MIN_TRIALS_SD = 5


def style(ax):
    ax.set_facecolor("#fcfcfb")
    ax.grid(color="#e4e2dd", lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def load():
    cols = ["global_subject", "trial_order", "intensity_level", "temperature_c", "rating", "qc_keep"]
    cols += [f + s for f in FEATURES for s in ("_baseline", "_response")]
    d = pd.read_csv(SOURCE, usecols=cols)
    d = d[d.rating.notna()].copy()
    d["subject"] = d.global_subject.str.replace("coll_", "", regex=False)
    d["trial"] = d.groupby("subject").trial_order.rank(method="first").astype(int)
    kept = d[d.qc_keep.astype(str).eq("True")]
    for f in FEATURES:
        sd = kept.groupby("subject")[f + "_baseline"].std()
        n = kept.groupby("subject")[f + "_baseline"].count()
        scale = d.subject.map(sd.where(n >= 8))
        d[f] = ((d[f + "_response"] - d[f + "_baseline"]) / scale.where(scale > 0)).where(d.qc_keep.astype(str).eq("True"))
    return d


def trial_panel(ax, g, small):
    for level, (label, color) in TEMP.items():
        t = g[g.intensity_level.eq(level)].sort_values("trial")
        if t.empty:
            continue
        temp = t.temperature_c.iloc[0]
        ax.scatter(t.trial, t.rating, s=6 if small else 14, color=color, alpha=0.45, lw=0)
        ax.plot(t.trial, t.rating.rolling(9, center=True, min_periods=3).mean(), color=color, lw=1.6 if small else 2.2,
                label=f"{label} ({temp:g} °C), mean {t.rating.mean():.1f}")
    ax.set_ylim(-0.5, 10.5)
    style(ax)


def rating_by_trial(d):
    subjects = sorted(d.subject.unique())
    cols = 6
    rows = int(np.ceil(len(subjects) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.2 * rows), dpi=130, sharex=True, sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, s in zip(axes.flat, subjects):
        g = d[d.subject.eq(s)]
        trial_panel(ax, g, small=True)
        temps = " / ".join(f"{g[g.intensity_level.eq(l)].temperature_c.iloc[0]:g}" for l in (1, 2)
                           if g.intensity_level.eq(l).any())
        ax.set_title(f"{s}  ({temps} °C)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(subjects):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Trial number", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Pain (0–10)", fontsize=8)
    handles = [plt.Line2D([], [], color=c, lw=2, label=l) for l, c in TEMP.values()]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle("Coll contact heat: pain rating on every trial, by participant (line = 9-trial running mean)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(PLOTS / "coll_rating_by_trial_all_patients.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    out = PLOTS / "coll_rating_by_trial"
    out.mkdir(exist_ok=True)
    for s in subjects:
        fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
        fig.patch.set_facecolor("#fcfcfb")
        trial_panel(ax, d[d.subject.eq(s)], small=False)
        ax.set(xlabel="Trial number", ylabel="Pain rating (0–10)", title=f"Coll {s}: pain rating across the session")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig(out / f"{s}.png", facecolor=fig.get_facecolor())
        plt.close(fig)


def eeg_vs_rating(d):
    d = d.copy()
    d["r"] = d.rating.round().clip(0, 10)
    fig, axes = plt.subplots(2, len(FEATURES), figsize=(3.4 * len(FEATURES), 6.4), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    for j, (f, name) in enumerate(FEATURES.items()):
        x = d[d[f].notna()].copy()
        x["centered"] = x[f] - x.groupby(["subject", "intensity_level"])[f].transform("mean")
        for level, (label, color) in TEMP.items():
            t = x[x.intensity_level.eq(level)]
            person = t.groupby(["subject", "r"]).agg(m=("centered", "mean"), sd=(f, "std"), n=(f, "size")).reset_index()
            for _, p in person.groupby("subject"):
                axes[0, j].plot(p.r, p.m, color=color, alpha=0.12, lw=0.8)
            mean = person.groupby("r").m.agg(["mean", "sem", "count"])
            mean = mean[mean["count"] >= 3]
            axes[0, j].errorbar(mean.index, mean["mean"], yerr=mean["sem"], color=color, lw=2, marker="o", ms=4,
                                capsize=2, label=label)
            sdp = person[person.n >= MIN_TRIALS_SD].groupby("r").sd.agg(["mean", "sem", "count"])
            sdp = sdp[sdp["count"] >= 3]
            axes[1, j].errorbar(sdp.index, sdp["mean"], yerr=sdp["sem"], color=color, lw=2, marker="o", ms=4,
                                capsize=2, label=label)
        axes[0, j].axhline(0, color="#14161a", lw=0.8)
        axes[0, j].set_ylim(np.nanpercentile(x.centered, [3, 97]) * 0.6)
        axes[0, j].set_title(name, fontsize=10)
        axes[1, j].set_xlabel("Pain rating on that trial (0–10)", fontsize=8)
        for i in (0, 1):
            style(axes[i, j])
            axes[i, j].set_xticks(range(0, 11, 2))
            axes[i, j].tick_params(labelsize=7)
    axes[0, 0].set_ylabel("Change from own mean\nat that temperature (baseline SD)", fontsize=8)
    axes[1, 0].set_ylabel(f"Within-person SD across trials\n(people with ≥{MIN_TRIALS_SD} trials at that rating)", fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Coll contact heat: EEG response as the reported pain changes (thin lines = individual participants)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PLOTS / "coll_eeg_vs_rating.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    PLOTS.mkdir(exist_ok=True)
    d = load()
    print(f"{d.subject.nunique()} participants, {len(d)} rated trials, "
          f"median {d.groupby('subject').size().median():.0f} per person")
    rating_by_trial(d)
    eeg_vs_rating(d)
    print("Wrote", PLOTS / "coll_rating_by_trial_all_patients.png", "and", PLOTS / "coll_eeg_vs_rating.png")


if __name__ == "__main__":
    main()
