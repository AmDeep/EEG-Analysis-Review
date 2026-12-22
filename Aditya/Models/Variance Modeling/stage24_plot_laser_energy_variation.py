"""Plot published bsv86 energy summaries, without inventing participant values.

Source: Tiemann et al. (2018), Methods > Stimulation.
https://www.nature.com/articles/s41467-018-06875-x
The released demographics contain thresholds, not the three calibration energies.
"""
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


def main():
    out = ROOT / "stage24_matched"
    out.mkdir(exist_ok=True)
    source = "https://www.nature.com/articles/s41467-018-06875-x"
    table = pd.DataFrame({"level": ["Low", "Medium", "High"],
                          "published_mean_energy_mJ": [480, 530, 580],
                          "published_between_person_sd_mJ": [40, 40, 50],
                          "source": source,
                          "individual_energies_available": False})
    table.to_csv(out / "laser_energy_published_summary.csv", index=False)
    x = np.arange(3)
    mean = table.published_mean_energy_mJ.to_numpy()
    sd = table.published_between_person_sd_mJ.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    axes[0].errorbar(x, mean, yerr=sd, fmt="o", color=BLUE, markersize=10,
                     capsize=10, elinewidth=3, capthick=2)
    for pos, value, spread in zip(x, mean, sd):
        axes[0].annotate(f"{value} ± {spread} mJ", (pos, value+spread),
                         xytext=(0, 12), textcoords="offset points", ha="center", fontsize=12)
    axes[0].set(title="Energy assigned at each intensity level", ylabel="Laser energy (mJ)",
                 ylim=(375, 675), xlim=(-.5, 2.5))
    bars = axes[1].bar(x, sd, color=[BLUE, BLUE, ORANGE], width=.55, alpha=.9)
    axes[1].bar_label(bars, labels=[f"{v} mJ" for v in sd], padding=6, fontsize=12)
    axes[1].set(title="How much energy varies between people", ylabel="Reported between-person SD (mJ)",
                 ylim=(0, 65), xlim=(-.5, 2.5))
    for ax in axes:
        ax.set_xticks(x, table.level)
        ax.set_xlabel("Individually calibrated stimulus level")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, axis="y", alpha=.45)
        ax.set_axisbelow(True)
    fig.suptitle("Laser-energy variation across people — Brain mediators of pain", fontsize=16, y=.98)
    fig.text(.5, .90, "Published study summaries; individual low/medium/high energies are not included in the released files",
             ha="center", fontsize=10, color=INK_MUTED)
    fig.subplots_adjust(left=.08, right=.98, bottom=.24, top=.76, wspace=.3)
    fig.text(.5, .105, "Left: mean ± 1 standard deviation. SD bounds are not observed minima/maxima or confidence intervals.",
             ha="center", fontsize=9, color=INK_MUTED)
    fig.text(.5, .055, "Source: Tiemann et al. (2018), Methods: Stimulation · doi:10.1038/s41467-018-06875-x",
             ha="center", fontsize=9, color=INK_MUTED)
    for extension in ["png", "pdf"]:
        fig.savefig(out / f"laser_energy_variation.{extension}", dpi=180, facecolor=SURFACE)
    plt.close(fig)
    print(out / "laser_energy_variation.png")


if __name__ == "__main__":
    main()
