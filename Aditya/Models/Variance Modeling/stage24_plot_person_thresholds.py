"""Plot the available individual laser pain-threshold energies, not stimulus doses."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plots import BLUE, INK_MUTED, SURFACE


def main():
    d = pd.read_csv(ROOT / "stage23_bsv86" / "demographics.csv").sort_values("subject_number")
    assert len(d) == 51 and d.subject_number.is_unique and d.pain_threshold_mJ.notna().all()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.scatter(d.subject_number, d.pain_threshold_mJ, s=54, color=BLUE, zorder=3)
    ax.set(xlabel="Participant number", ylabel="Laser energy at pain threshold (mJ)",
           title="Laser pain-threshold energy for each participant — bsv86",
           xlim=(0, 52), ylim=(0, max(450, d.pain_threshold_mJ.max()+40)))
    ax.set_xticks(np.arange(1, 52, 2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", alpha=.45)
    fig.subplots_adjust(left=.07, right=.985, bottom=.23, top=.83)
    fig.text(.5, .075, "Each point is one person's measured pain threshold. Individual low/medium/high stimulation energies were not released.",
             ha="center", fontsize=10, color=INK_MUTED)
    out = ROOT / "stage24_matched"
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"laser_threshold_per_person.{ext}", dpi=180, facecolor=SURFACE)
    d[["subject_number", "global_subject", "pain_threshold_mJ"]].to_csv(out / "laser_threshold_per_person.csv", index=False)
    plt.close(fig)
    print(f"Saved {len(d)} individual thresholds; range {d.pain_threshold_mJ.min():g}–{d.pain_threshold_mJ.max():g} mJ")


if __name__ == "__main__":
    main()
