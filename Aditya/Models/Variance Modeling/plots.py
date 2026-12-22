"""Stage 1 diagnostic plots: for the top features from intensity_analysis.py,
a group-level scatter (binned means + linear/quadratic fit) and a per-subject
spaghetti plot.

Colors follow the Nurovo dataviz palette (see response_analysis/README.md):
single muted hue for the many per-subject lines (too many series for
categorical identity), the first two categorical slots (blue/orange) reserved
for the two fit curves, which is the only place two distinct series appear on
one axis.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE_AXIS = "#c3c2b7"
BLUE = "#2a78d6"     # categorical slot 1 -- linear fit / group mean
ORANGE = "#eb6834"   # categorical slot 2 -- quadratic fit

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


def group_scatter(ax, sub, feature, norm):
    means = sub.groupby("laser_power")["y"].agg(["mean", "sem"]).reset_index()

    ax.scatter(sub["laser_power"], sub["y"], s=6, color=INK_MUTED, alpha=0.15, linewidths=0)
    ax.errorbar(means["laser_power"], means["mean"], yerr=means["sem"], fmt="o",
                color=BLUE, markersize=6, capsize=3, zorder=3, label="Mean ± SE per power level")

    x_fit = np.linspace(sub["laser_power"].min(), sub["laser_power"].max(), 100)
    lin_coef = np.polyfit(sub["laser_power"], sub["y"], 1)
    ax.plot(x_fit, np.polyval(lin_coef, x_fit), color=BLUE, lw=2, label="Linear fit")
    quad_coef = np.polyfit(sub["laser_power"], sub["y"], 2)
    ax.plot(x_fit, np.polyval(quad_coef, x_fit), color=ORANGE, lw=2, ls="--", label="Quadratic fit")

    ax.set_xlabel("Laser power")
    ax.set_ylabel(f"{feature} ({norm})")
    ax.grid(True, lw=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")


def subject_spaghetti(ax, sub, feature, norm):
    per_subj = sub.groupby(["global_subject", "laser_power"])["y"].mean().reset_index()
    for _, g in per_subj.groupby("global_subject"):
        g = g.sort_values("laser_power")
        ax.plot(g["laser_power"], g["y"], color=INK_MUTED, alpha=0.25, lw=0.8)

    group_mean = per_subj.groupby("laser_power")["y"].mean().reset_index().sort_values("laser_power")
    ax.plot(group_mean["laser_power"], group_mean["y"], color=BLUE, lw=2.5, label="Group mean")

    ax.set_xlabel("Laser power")
    ax.set_ylabel(f"{feature} ({norm})")
    ax.grid(True, lw=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features_normalized.csv")
    ap.add_argument("--results", default="stage1_results.csv")
    ap.add_argument("--outdir", default="plots")
    ap.add_argument("--top-n", type=int, default=8)
    a = ap.parse_args()

    outdir = Path(a.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    df = pd.read_csv(a.features)
    results = pd.read_csv(a.results)
    top = results.sort_values("p_linear").drop_duplicates("feature").head(a.top_n)

    for _, row in top.iterrows():
        feature, norm = row["feature"], row["normalization"]
        col = f"{feature}_{norm}"
        sub = df[["global_subject", "laser_power", col]].rename(columns={col: "y"}).dropna()

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        group_scatter(axes[0], sub, feature, norm)
        subject_spaghetti(axes[1], sub, feature, norm)
        fig.suptitle(f"{feature} ({norm}) vs. laser power  "
                     f"[β={row['linear_beta']:.3g}, p={row['p_linear']:.2g}, "
                     f"nonlinear={'yes' if row['nonlinear'] else 'no'}]",
                     color=INK_PRIMARY, fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])

        out_path = outdir / f"{feature}_{norm}.png"
        fig.savefig(out_path, dpi=150, facecolor=SURFACE)
        plt.close(fig)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
