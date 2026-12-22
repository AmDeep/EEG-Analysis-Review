"""Verify replication artifacts and plot event timing and preserved bandwidth."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "stage23_bsv86"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch


def main():
    with np.load(OUT / "epochs_all.npz", allow_pickle=False) as z:
        assert z["X"].shape == (3060, 30, 1000)
        assert float(z["sfreq"]) == 500
        x = z["X"][:, z["ch_names"].tolist().index("Cz")]
        power = z["power"]
        subjects = z["global_subject"]
        epochs = z["epoch"]
    meta = pd.read_csv(OUT / "epoch_metadata.csv")
    np.testing.assert_array_equal(meta.intensity_level, power)
    np.testing.assert_array_equal(meta.global_subject, subjects)
    np.testing.assert_array_equal(meta.epoch, epochs)
    assert meta.groupby("global_subject").size().eq(60).all()
    raw = pd.read_csv(OUT / "features_combined_1s.csv")
    np.testing.assert_array_equal(raw.global_subject, subjects)
    np.testing.assert_array_equal(raw.epoch, epochs)
    assert raw.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan).isna().sum().sum() == 0
    scored = pd.read_csv(OUT / "scored_trials_1s.csv")
    assert len(scored) == meta.qc_keep.sum() == 2950
    assert scored.groupby("global_subject").size().min() >= 5
    assert np.isfinite(scored.nurovo_ridge).all()
    header = pd.read_csv(OUT / "header_audit.csv")
    assert header.sampling_interval_us.eq(1000).all()
    assert header.has_250_hz_hardware_lowpass.all()
    qc = [json.loads(p.read_text()) for p in (OUT / "subjects").glob("*_qc.json")]
    assert len(qc) == 51 and all(r["ica_converged"] for r in qc)
    t = np.arange(1000)/500-1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    peaks = []
    for level, color in zip([1, 2, 3], ["#91b5de", "#467fc1", "#163e71"]):
        use = (power == level) & meta.qc_keep.to_numpy()
        mean = x[use].mean(axis=0)
        axes[0].plot(t, mean, label=["Low", "Medium", "High"][level-1], color=color)
        f, psd = welch(x[use, :500], fs=500, nperseg=500, axis=-1)
        selection = (f >= 1) & (f <= 120)
        axes[1].semilogy(f[selection], psd.mean(axis=0)[selection], color=color)
        n2 = (t >= .15) & (t <= .3)
        p2 = (t >= .25) & (t <= .45)
        peaks.append(dict(level=level, negative_peak_s=float(t[n2][np.argmin(mean[n2])]),
                          positive_peak_s=float(t[p2][np.argmax(mean[p2])]),
                          mean_baseline_gamma_60_90=float(np.trapezoid(psd[:,(f>=60)&(f<=90)], f[(f>=60)&(f<=90)], axis=-1).mean())))
    axes[0].axvline(0, color="gray", linestyle="--")
    axes[0].set(xlabel="Seconds relative to actual L1 laser marker", ylabel="Cz voltage (µV)", title="Event alignment: retained-trial average")
    axes[0].legend()
    axes[1].axvline(30, color="gray", linestyle="--", label="Old derivative cutoff")
    axes[1].axvspan(60, 90, alpha=.12, color="#467fc1", label="High gamma range")
    axes[1].set(xlabel="Frequency (Hz)", ylabel="Baseline PSD (µV² / Hz)", title="Preserved power beyond 30 Hz")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(OUT / "event_alignment_and_bandwidth.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(peaks).to_csv(OUT / "event_alignment_qc.csv", index=False)
    summary = dict(n_subjects=51, n_original_trials=3060, n_retained=2950,
                   aligned_feature_rows=True, all_headers_1000hz_250hz=True,
                   all_ica_converged=True, feature_values_finite=True)
    (OUT / "validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
