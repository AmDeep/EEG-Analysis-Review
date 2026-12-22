"""Build stage18_pain_score_demo.html: a self-contained page (no network, no server)
that walks through the Stage 18 pain score for example trials.

Reads stage18_features.csv + the epoch tensor (for the raw EEG traces), refits the
three weighting schemes on all data (same code as stage18_review_feature_score.py),
picks example trials, and embeds everything as JSON in the HTML template.

    python stage18_build_demo.py
"""
import json

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import Ridge

import stage18_review_feature_score as s18

NPZ = "nurovo_epochs_baseline_all.npz"
FEATS_CSV = "stage18_features.csv"
OUT = "stage18_pain_score_demo.html"
SHOW_CH = ["Cz", "Fz", "Pz", "C3", "C4", "F3", "F4", "Oz"]
LEVELS = [1.0, 2.0, 3.0, 4.0, 4.5]
WITHIN = ["ds005293", "ds005473"]

LABEL = {
    "n2p2_amplitude": ("N2-P2 amplitude", "Vertex evoked peak-to-peak size", "µV"),
    "response_variability": ("Response variability", "Spread of the vertex voltage", "log10 µV"),
    "spectral_entropy": ("Spectral entropy", "How evenly power spreads across frequencies", "0-1"),
    "alpha_envelope_cv": ("Alpha envelope dynamics", "Moment-to-moment alpha fluctuation (CV)", "ratio"),
    "theta_cz": ("Theta power (Cz)", "4-8 Hz power at the vertex", "log10 power"),
    "midline_theta": ("Midline theta (Fz)", "4-8 Hz power, frontal midline", "log10 power"),
    "sensorimotor_alpha": ("Sensorimotor alpha", "8-13 Hz power over C3/Cz/C4", "log10 power"),
    "plv_theta": ("Theta synchronization", "Phase locking between site pairs", "0-1"),
    "sensorimotor_beta": ("Sensorimotor beta", "13-30 Hz power over C3/Cz/C4", "log10 power"),
    "frontal_alpha_asym": ("Frontal alpha asymmetry", "ln alpha(F4) - ln alpha(F3)", "ln ratio"),
    "peak_alpha_freq": ("Peak alpha frequency", "Alpha centre of gravity, Pz/Oz", "Hz"),
    "plv_alpha": ("Alpha synchronization", "Phase locking between site pairs", "0-1"),
    "gamma_cz": ("Gamma power (Cz)", "30-80 Hz power at the vertex", "log10 power"),
    "plv_beta": ("Beta synchronization", "Phase locking between site pairs", "0-1"),
}


def main():
    raw = pd.read_csv(FEATS_CSV)
    Z = s18.add_delta_z(raw).dropna(subset=["laser_power"]).reset_index(drop=True)
    assert len(Z) == len(raw), "rows dropped; positional match to the epoch tensor would break"
    feats = [f"{f}_z" for f in s18.FEATURES]
    y = Z["laser_power"]

    # ---- refit the three schemes on everything (deployable weights)
    mu, sd = Z[feats].mean(), Z[feats].std().replace(0, 1)
    tbl = s18.fit_ranks(Z, y, feats).set_index("feature").loc[feats]
    Xs = ((Z[feats] - mu) / sd).fillna(0.0)
    weights = {
        "rank": (tbl["sign"] * tbl["rank"]).values,
        "r_weighted": tbl["r"].values,
        "ridge": Ridge(alpha=1.0).fit(Xs, y).coef_,
    }
    raw_scores = {k: Xs.values @ w for k, w in weights.items()}
    stats = {k: (float(v.mean()), float(v.std(ddof=1))) for k, v in raw_scores.items()}

    curve = {}
    for k, v in raw_scores.items():
        p = 50 + 10 * (pd.Series(v) - stats[k][0]) / stats[k][1]
        g = pd.DataFrame({"p": p, "y": y}).groupby("y")["p"].agg(["mean", "count"])
        curve[k] = {"power": g.index.tolist(), "mean": g["mean"].round(2).tolist(), "n": g["count"].tolist()}

    # ---- percentile of each metric's raw baseline / pain value (pooled ECDF over both windows)
    ecdf = {}
    for f in s18.FEATURES:
        pooled = np.sort(np.concatenate([raw[f"{f}_baseline"], raw[f"{f}_response"]]))
        ecdf[f] = pooled

    def level(f, v):
        return float(np.searchsorted(ecdf[f], v) / len(ecdf[f]) * 100)

    # ---- pick examples separately for each scheme, so "typical" / "weak" is true for the scheme shown:
    # per level, the trial whose score is closest to that level's median (typical) or 10th percentile (weak)
    pool = Z[Z["dataset"].isin(WITHIN)].index
    example_sets, needed = {}, {}
    for scheme in weights:
        sc_all = pd.Series(raw_scores[scheme])
        lst = []
        for lv in LEVELS:
            idx = [i for i in pool if Z.at[i, "laser_power"] == lv]
            if not idx:
                continue
            sc = sc_all.loc[idx]
            typical = (sc - sc.median()).abs().idxmin()
            weak = (sc - sc.quantile(0.10)).abs().idxmin()
            lst += [{"id": int(typical), "tag": "typical response"}, {"id": int(weak), "tag": "weak responder"}]
        example_sets[scheme] = lst
        for e in lst:
            needed[e["id"]] = True

    # ---- raw EEG traces + feature values for every chosen trial (each stored once)
    z = np.load(NPZ, allow_pickle=True)
    ch_names = z["ch_names"].tolist()
    fs = float(z["sfreq"])
    sos = butter(4, [1.0, 40.0], btype="band", fs=fs, output="sos")
    ch_idx = [ch_names.index(c) for c in SHOW_CH]
    X = z["X"]
    trials = {}
    for i in needed:
        eeg = sosfiltfilt(sos, np.asarray(X[i][ch_idx], dtype=np.float64), axis=-1)
        trials[str(i)] = {
            "power": float(Z.at[i, "laser_power"]),
            "dataset": str(Z.at[i, "dataset"]), "subject": str(Z.at[i, "global_subject"]),
            "eeg": {c: np.round(eeg[k], 2).tolist() for k, c in enumerate(SHOW_CH)},
            "base": [float(raw.at[i, f"{f}_baseline"]) for f in s18.FEATURES],
            "pain": [float(raw.at[i, f"{f}_response"]) for f in s18.FEATURES],
            "base_pct": [level(f, raw.at[i, f"{f}_baseline"]) for f in s18.FEATURES],
            "pain_pct": [level(f, raw.at[i, f"{f}_response"]) for f in s18.FEATURES],
            "dz": [float(Z.at[i, c]) for c in feats],
        }
    examples = trials

    data = {
        "fs": fs, "tmin": float(z["tmin"]), "channels": SHOW_CH,
        "features": [{"key": f, "name": LABEL[f][0], "desc": LABEL[f][1], "unit": LABEL[f][2],
                      "rank": int(tbl.loc[f"{f}_z", "rank"]), "r": float(tbl.loc[f"{f}_z", "r"])}
                     for f in s18.FEATURES],
        "schemes": {k: {"w": [float(x) for x in w], "mu": mu.tolist(), "sd": sd.tolist(),
                        "raw_mean": stats[k][0], "raw_sd": stats[k][1]} for k, w in weights.items()},
        "curve": curve, "trials": trials, "example_sets": example_sets,
    }
    html = open("stage18_demo_template.html", encoding="utf-8").read().replace(
        "/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    open(OUT, "w", encoding="utf-8").write(html)
    print(f"saved {OUT}: {len(trials)} distinct trials, {len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
