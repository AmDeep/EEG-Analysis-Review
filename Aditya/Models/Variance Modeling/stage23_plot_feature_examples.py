"""Two-panel feature plots for bsv86, matching the original Stage 1 layout."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plots import BLUE, ORANGE, INK_MUTED, SURFACE

OUT = ROOT / "stage23_bsv86" / "feature_examples"
FEATURES = [
    ("std", "Voltage standard deviation", "Response − baseline (µV)"),
    ("n2p2_amplitude", "N2–P2 amplitude", "Response − baseline (µV)"),
    ("gamma_cz", "Gamma power at Cz (30–80 Hz)", "Response − baseline (log10 power)"),
]


def draw(axes, data, feature, title, ylabel, result):
    col = feature + "_delta_abs"
    trial = data[["global_subject", "intensity_level", col]].dropna()
    person = trial.groupby(["global_subject", "intensity_level"])[col].mean().reset_index()
    group = person.groupby("intensity_level")[col].agg(["mean", "sem"])
    x = group.index.to_numpy(float)
    xx = np.linspace(1, 3, 150)
    left, right = axes
    left.scatter(trial.intensity_level, trial[col], s=8, color=INK_MUTED, alpha=.16, linewidths=0)
    left.plot(xx, np.polyval(np.polyfit(person.intensity_level, person[col], 1), xx),
              color=BLUE, lw=2, label="Linear guide")
    left.plot(xx, np.polyval(np.polyfit(person.intensity_level, person[col], 2), xx),
              color=ORANGE, lw=2, ls="--", label="Quadratic guide (3 levels)")
    left.errorbar(x, group["mean"], yerr=group["sem"], fmt="o", color=BLUE,
                  markersize=7, capsize=4, zorder=5, label="Participant mean ± SE")
    for _, g in person.groupby("global_subject"):
        right.plot(g.intensity_level, g[col], color=INK_MUTED, alpha=.25, lw=.9)
    right.plot(x, group["mean"], color=BLUE, lw=3, label="Group mean")
    for ax in axes:
        ax.set(xlabel="Individually calibrated stimulus intensity", ylabel=ylabel,
               xticks=[1, 2, 3], xticklabels=["Low", "Medium", "High"], xlim=(.85, 3.15))
        ax.grid(True, lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="best")
    left.set_title("Individual trials and group trend", fontsize=11, pad=12)
    right.set_title("One line per participant", fontsize=11, pad=12)
    return (f"{title}: response − baseline vs. stimulus intensity\n"
            f"Mixed-model β={result.linear_beta:.3g}, p={result.p_linear:.3g}, "
            f"FDR q={result.q_linear:.3g}; quadratic p={result.p_nonlinear:.3g}")


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "stage23_bsv86" / "scored_trials_1s.csv")
    results = pd.read_csv(ROOT / "stage23_bsv86" / "stage1_mixed_mean_results.csv")
    results = results[results.normalization == "delta_abs"].set_index("feature")
    footer = ("bsv86 perception task · 51 participants · 2,950 retained trials · "
              "baseline −1–0 s; response 0–1 s\n"
              "SE is across participant-level means. Curves are descriptive guides; "
              "three personalized levels are not common Joule doses.")
    overview, rows = plt.subplots(3, 2, figsize=(14, 15))
    for index, (feature, title, ylabel) in enumerate(FEATURES):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
        heading = draw(axes, data, feature, title, ylabel, results.loc[feature])
        fig.suptitle(heading, fontsize=14, y=.97)
        fig.text(.5, .025, footer, ha="center", fontsize=9, color=INK_MUTED)
        fig.subplots_adjust(left=.07, right=.985, bottom=.22, top=.78, wspace=.19)
        fig.savefig(OUT / f"{feature}_delta_abs.png", dpi=180, facecolor=SURFACE)
        fig.savefig(OUT / f"{feature}_delta_abs.pdf", facecolor=SURFACE)
        plt.close(fig)
        draw(rows[index], data, feature, title, ylabel, results.loc[feature])
        for ax in rows[index]:
            ax.set_title(title + (" — trials" if ax is rows[index, 0] else " — participant means"), fontsize=12)
    overview.suptitle("EEG feature changes across stimulus intensity — independent bsv86 dataset", fontsize=16, y=.985)
    overview.text(.5, .015, footer, ha="center", fontsize=10, color=INK_MUTED)
    overview.tight_layout(rect=[0, .055, 1, .965], h_pad=3)
    overview.savefig(OUT / "feature_examples_overview.png", dpi=180, facecolor=SURFACE)
    overview.savefig(OUT / "feature_examples_overview.pdf", facecolor=SURFACE)
    plt.close(overview)
    print(f"Saved three feature figures and combined overview to {OUT}")


if __name__ == "__main__":
    main()
