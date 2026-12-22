"""Stage 18: review-table EEG features -> per-feature rank -> arbitrary "pain score".

Features come from Table 2 of the pain-EEG review (sensorimotor alpha, peak alpha
frequency, alpha envelope dynamics, frontal alpha asymmetry, sensorimotor beta,
theta, midline theta, gamma, connectivity/phase synchronization, spectral entropy,
response variability, vertex N2-P2). The infant template is skipped (neonatal
pathway, not an adult feature).

Pipeline
  1. For every trial, compute each feature on the baseline window [-1, 0) and on the
     response window [0, 1), then delta = response - baseline, normalized to a z-value
     by that subject's baseline SD for the feature (same convention as
     stage1_baseline_normalization.py's `_z`).
  2. Rank features by |Spearman r| between delta_z and laser_power
     (strongest feature = rank n, weakest = 1, all ranks unique).
  3. Score = sum_i sign_i * rank_i * zscore(delta_z_i)   (sign_i = sign of that r, so a
     feature that FALLS with intensity, e.g. alpha ERD, still pushes the score up).
     Deltas are re-standardized with training-subject statistics so units don't decide
     the weighting; only the rank does.
  4. The raw score is put on an UNCAPPED linear scale: pain_score = 50 + 10 * (raw - mean) / SD,
     with mean/SD from the reference set (50 = typical trial, +10 per SD, no upper or lower limit).
     A percentile version (0-100, capped) is kept as pain_score_percentile.

Leakage control: ranks/signs/standardization are fit on training subjects only
(GroupKFold on global_subject); the reported r is on held-out subjects. The final
deployable ranks come from a refit on everyone and are reported separately.

Rank weights are compared against two alternatives under identical CV:
  - r-weighted: weight_i = r_i (keeps the *size* of the correlation gaps that ranks throw away)
  - ridge:      learned jointly (Stage 2 recipe), which accounts for features overlapping.

Assumes sfreq=250 Hz epochs from build_epochs.py --tmin -1.0 --tmax 1.0 (works for any
sfreq; windows are split at t=0).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

# ------------------------------------------------------------------ channels ----
SENSORIMOTOR = ["C3", "Cz", "C4"]
MIDLINE_FRONTAL = ["Fz", "FCz"]          # whichever exist, averaged
VERTEX = ["Cz", "CPz", "FCz"]
PAF_SITES = ["Pz", "Oz"]
FRONTAL_LEFT = ["F3", "F7", "FC3"]       # first match wins
FRONTAL_RIGHT = ["F4", "F8", "FC4"]
PLV_PAIRS = [("Fz", "Cz"), ("Cz", "Pz"), ("C3", "C4")]

BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
GAMMA = (30.0, 80.0)         # fixed upper limit, per the table
GAMMA_LOW = (30.0, 45.0)     # EMG-robustness check (diagnostic only, not ranked)
N2_WIN, P2_WIN = (0.150, 0.350), (0.300, 0.550)   # s post-stimulus (same offsets used on baseline)

FEATURES = [
    "sensorimotor_alpha", "peak_alpha_freq", "alpha_envelope_cv", "frontal_alpha_asym",
    "sensorimotor_beta", "theta_cz", "midline_theta", "gamma_cz",
    "plv_theta", "plv_alpha", "plv_beta", "spectral_entropy",
    "response_variability", "n2p2_amplitude",
]
DIAGNOSTIC = ["gamma_cz_low"]
DESCRIPTION = {
    "sensorimotor_alpha": "log 8-13 Hz power, mean of C3/Cz/C4",
    "peak_alpha_freq": "alpha centre of gravity (7-13 Hz), mean of Pz/Oz",
    "alpha_envelope_cv": "CV of alpha Hilbert envelope, mean of C3/Cz/C4",
    "frontal_alpha_asym": "ln alpha(F4) - ln alpha(F3)",
    "sensorimotor_beta": "log 13-30 Hz power, mean of C3/Cz/C4",
    "theta_cz": "log 4-8 Hz power at vertex",
    "midline_theta": "log 4-8 Hz power, mean of Fz/FCz",
    "gamma_cz": "log 30-80 Hz power at vertex",
    "plv_theta": "single-trial theta PLV, mean of Fz-Cz/Cz-Pz/C3-C4",
    "plv_alpha": "single-trial alpha PLV, mean of Fz-Cz/Cz-Pz/C3-C4",
    "plv_beta": "single-trial beta PLV, mean of Fz-Cz/Cz-Pz/C3-C4",
    "spectral_entropy": "normalized Shannon entropy of Welch PSD (1-45 Hz) at vertex",
    "response_variability": "log SD of the vertex voltage in the window",
    "n2p2_amplitude": "P2 max - N2 min at vertex (0.5-30 Hz), same latency offsets in both windows",
    "gamma_cz_low": "diagnostic: log 30-45 Hz power at vertex (EMG robustness)",
}


def idx_of(ch_names, name):
    lower = {c.lower(): i for i, c in enumerate(ch_names)}
    return lower.get(name.lower())


def idx_list(ch_names, names, required=True, label=""):
    out = [idx_of(ch_names, n) for n in names]
    out = [i for i in out if i is not None]
    if required and not out:
        raise ValueError(f"No channels from {names} ({label}) in {ch_names}")
    return out


def first_match(ch_names, names, label):
    for n in names:
        i = idx_of(ch_names, n)
        if i is not None:
            return i, n
    raise ValueError(f"No channel from {names} ({label}) in {ch_names}")


def bandpass(x, lo, hi, fs, order=4):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def lowpass_bp(x, fs):
    sos = butter(2, [0.5, 30.0], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def band_power(freqs, psd, lo, hi):
    m = (freqs >= lo) & (freqs <= hi)
    return _trapz(psd[..., m], freqs[m], axis=-1)


def extract_chunk(X, fs, split, ch):
    """X: trials x channels x time. Returns {feature: (baseline[trials], response[trials])}."""
    n_tr = X.shape[0]
    # filter the WHOLE epoch (avoids window-edge transients), then slice
    filt = {b: bandpass(X, lo, hi, fs) for b, (lo, hi) in BANDS.items()}
    env_alpha = np.abs(hilbert(filt["alpha"], axis=-1))
    phase = {b: np.angle(hilbert(filt[b], axis=-1)) for b in BANDS}
    erp = lowpass_bp(X[:, ch["vertex"]], fs)

    sl = {"b": slice(0, split), "r": slice(split, None)}
    out = {f: {} for f in FEATURES + DIAGNOSTIC}
    for w, s in sl.items():
        seg = X[:, :, s]
        nfft = 4 * seg.shape[-1]
        freqs, psd = welch(seg, fs=fs, nperseg=seg.shape[-1], nfft=nfft, axis=-1)  # trials x ch x f
        eps = 1e-30
        lg = lambda p: np.log10(p + eps)

        out["sensorimotor_alpha"][w] = lg(band_power(freqs, psd[:, ch["sm"]], *BANDS["alpha"])).mean(1)
        out["sensorimotor_beta"][w] = lg(band_power(freqs, psd[:, ch["sm"]], *BANDS["beta"])).mean(1)
        out["theta_cz"][w] = lg(band_power(freqs, psd[:, ch["vertex"]], *BANDS["theta"]))
        out["midline_theta"][w] = lg(band_power(freqs, psd[:, ch["mid"]], *BANDS["theta"])).mean(1)
        out["gamma_cz"][w] = lg(band_power(freqs, psd[:, ch["vertex"]], *GAMMA))
        out["gamma_cz_low"][w] = lg(band_power(freqs, psd[:, ch["vertex"]], *GAMMA_LOW))
        out["frontal_alpha_asym"][w] = (
            np.log(band_power(freqs, psd[:, ch["fr"]], *BANDS["alpha"]) + eps)
            - np.log(band_power(freqs, psd[:, ch["fl"]], *BANDS["alpha"]) + eps))

        # peak alpha frequency: centre of gravity over 7-13 Hz (defined even when no clear peak)
        m = (freqs >= 7) & (freqs <= 13)
        p = psd[:, ch["paf"]][..., m].mean(1)
        out["peak_alpha_freq"][w] = (p * freqs[m]).sum(-1) / p.sum(-1)

        # spectral entropy at the vertex, 1-45 Hz
        m = (freqs >= 1) & (freqs <= 45)
        pv = psd[:, ch["vertex"]][..., m]
        pn = pv / pv.sum(-1, keepdims=True)
        out["spectral_entropy"][w] = -(pn * np.log2(pn + eps)).sum(-1) / np.log2(pn.shape[-1])

        out["response_variability"][w] = np.log10(X[:, ch["vertex"], s].std(-1) + eps)

        env = env_alpha[:, ch["sm"], s]
        out["alpha_envelope_cv"][w] = (env.std(-1) / (env.mean(-1) + eps)).mean(1)

        for b in BANDS:
            ph = phase[b][:, :, s]
            vals = [np.abs(np.exp(1j * (ph[:, i] - ph[:, j])).mean(-1)) for i, j in ch["pairs"]]
            out[f"plv_{b}"][w] = np.mean(vals, axis=0)

        # N2-P2 with the same latency offsets measured from the window start
        e = erp[:, s]
        n0, n1 = int(N2_WIN[0] * fs), int(N2_WIN[1] * fs)
        p0, p1 = int(P2_WIN[0] * fs), int(P2_WIN[1] * fs)
        out["n2p2_amplitude"][w] = e[:, p0:p1].max(-1) - e[:, n0:n1].min(-1)

    return {f: (v["b"], v["r"]) for f, v in out.items()}


def extract(npz_path, out_csv, max_trials=None, chunk=500):
    z = np.load(npz_path, allow_pickle=True)
    X = z["X"]
    ch_names = z["ch_names"].tolist()
    fs, tmin = float(z["sfreq"]), float(z["tmin"])
    split = int(round(-tmin * fs))
    n = X.shape[0] if max_trials is None else min(max_trials, X.shape[0])
    print(f"{X.shape} @ {fs:.0f} Hz, t=0 at sample {split}; channels: {ch_names}")

    pairs = []
    for a, b in PLV_PAIRS:
        ia, ib = idx_of(ch_names, a), idx_of(ch_names, b)
        if ia is not None and ib is not None:
            pairs.append((ia, ib))
    il, nl = first_match(ch_names, FRONTAL_LEFT, "frontal left")
    ir, nr = first_match(ch_names, FRONTAL_RIGHT, "frontal right")
    ch = {
        "sm": idx_list(ch_names, SENSORIMOTOR, label="sensorimotor"),
        "mid": idx_list(ch_names, MIDLINE_FRONTAL, label="midline frontal"),
        "vertex": first_match(ch_names, VERTEX, "vertex")[0],
        "paf": idx_list(ch_names, PAF_SITES, label="PAF"),
        "fl": il, "fr": ir, "pairs": pairs,
    }
    print(f"vertex={ch_names[ch['vertex']]}, frontal asym={nr}-{nl}, PLV pairs={len(pairs)}, "
          f"sensorimotor={[ch_names[i] for i in ch['sm']]}, midline={[ch_names[i] for i in ch['mid']]}")

    cols = {f"{f}_{w}": [] for f in FEATURES + DIAGNOSTIC for w in ("baseline", "response")}
    for start in range(0, n, chunk):
        Xc = np.asarray(X[start:start + chunk], dtype=np.float64)
        res = extract_chunk(Xc, fs, split, ch)
        for f, (b, r) in res.items():
            cols[f"{f}_baseline"].append(b)
            cols[f"{f}_response"].append(r)
        print(f"  {min(start + chunk, n)}/{n}", flush=True)

    df = pd.DataFrame({
        "dataset": z["dataset"][:n], "global_subject": z["global_subject"][:n],
        "epoch": z["epoch"][:n], "laser_power": z["power"][:n],
        **{k: np.concatenate(v) for k, v in cols.items()},
    })
    df.to_csv(out_csv, index=False)
    print(f"saved {out_csv}: {df.shape}")
    return df


# ---------------------------------------------------------------- deltas / z ----

def add_delta_z(df, min_baseline_trials=5):
    """delta = response - baseline; z = delta / subject baseline SD (Stage 1 convention)."""
    out = df[["dataset", "global_subject", "epoch", "laser_power"]].copy()
    for f in FEATURES + DIAGNOSTIC:
        b, r = df[f"{f}_baseline"], df[f"{f}_response"]
        sigma = b.groupby(df["global_subject"]).transform("std")
        nvalid = b.groupby(df["global_subject"]).transform(lambda s: s.notna().sum())
        z = (r - b) / sigma
        z[(nvalid < min_baseline_trials) | (sigma == 0)] = np.nan
        out[f"{f}_z"] = z.replace([np.inf, -np.inf], np.nan)
    return out


# ------------------------------------------------------------ rank + scoring ----

def fit_ranks(Z, y, feats):
    """Spearman r per feature -> unique ranks (strongest |r| = n) and signs."""
    rows = []
    for f in feats:
        ok = Z[f].notna()
        r, p = spearmanr(Z.loc[ok, f], y[ok])
        rows.append({"feature": f, "r": r, "abs_r": abs(r), "p": p, "sign": np.sign(r)})
    t = pd.DataFrame(rows).sort_values("abs_r", kind="stable").reset_index(drop=True)
    t["rank"] = np.arange(1, len(t) + 1)          # unique 1..n, strongest = n
    return t.sort_values("rank", ascending=False).reset_index(drop=True)


def fit_scorer(Zt, yt, feats, scheme):
    """Everything learned on training data only. Returns a function Z -> raw score."""
    mu, sd = Zt[feats].mean(), Zt[feats].std().replace(0, 1)
    tbl = fit_ranks(Zt, yt, feats).set_index("feature").loc[feats]
    if scheme == "rank":
        w = tbl["sign"] * tbl["rank"]
    elif scheme == "r_weighted":
        w = tbl["r"]
    elif scheme == "ridge":
        X = ((Zt[feats] - mu) / sd).fillna(0.0)
        w = pd.Series(Ridge(alpha=1.0).fit(X, yt).coef_, index=feats)
    else:
        raise ValueError(scheme)

    def score(Z):
        X = ((Z[feats] - mu) / sd).fillna(0.0)    # missing delta -> 0 (= typical response)
        return (X * w).sum(axis=1)
    return score, w, tbl.reset_index()


def within_subject_r(df, score, y, min_levels=3):
    """Mean per-subject Spearman r, only for subjects who saw >= min_levels distinct intensities."""
    d = pd.DataFrame({"s": df["global_subject"].values, "score": score, "y": y})
    rs = []
    for _, g in d.groupby("s"):
        if g["y"].nunique() >= min_levels:
            r = spearmanr(g["score"], g["y"])[0]
            if np.isfinite(r):
                rs.append(r)
    return (float(np.mean(rs)), len(rs)) if rs else (np.nan, 0)


def cross_validate(Z, feats, n_splits):
    y = Z["laser_power"]
    groups = Z["global_subject"]
    schemes = ["rank", "r_weighted", "ridge"]
    oof = {s: pd.Series(np.nan, index=Z.index) for s in schemes}
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(Z, y, groups)):
        Ztr, Zte = Z.iloc[tr], Z.iloc[te]
        for s in schemes:
            score, _, _ = fit_scorer(Ztr, Ztr["laser_power"], feats, s)
            pred = score(Zte)
            oof[s].iloc[te] = pred.values
            r = pearsonr(pred, Zte["laser_power"])[0]
            rho = spearmanr(pred, Zte["laser_power"])[0]
            w_r, w_n = within_subject_r(Zte, pred.values, Zte["laser_power"].values)
            rows.append({"fold": fold, "scheme": s, "pearson_r": r, "spearman_r": rho,
                         "within_subject_rho": w_r, "n_within_subjects": w_n})
    return pd.DataFrame(rows), oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="nurovo_epochs_baseline_all.npz")
    ap.add_argument("--features-csv", default="stage18_features.csv")
    ap.add_argument("--reuse-features", action="store_true", help="skip extraction if --features-csv exists")
    ap.add_argument("--max-trials", type=int, default=None, help="smoke-test on the first N trials")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--output-prefix", default="stage18")
    a = ap.parse_args()

    if a.reuse_features and Path(a.features_csv).exists():
        raw = pd.read_csv(a.features_csv)
    else:
        raw = extract(a.input, a.features_csv, a.max_trials)

    Z = add_delta_z(raw)
    Z = Z.dropna(subset=["laser_power"]).reset_index(drop=True)
    feats = [f"{f}_z" for f in FEATURES]
    print(f"\n{len(Z)} trials, {Z['global_subject'].nunique()} subjects, {len(feats)} ranked features")
    print("NaN rate of delta_z per feature:\n", Z[feats].isna().mean().round(3).to_string())

    # --- per-feature ranking on everything (descriptive) + within-subject cohort check
    ranks_all = fit_ranks(Z, Z["laser_power"], feats)
    within = Z[Z["dataset"].isin(["ds005293", "ds005473"])]
    wr = {}
    if len(within):
        for f in feats:
            ok = within[f].notna()
            wr[f] = spearmanr(within.loc[ok, f], within.loc[ok, "laser_power"])[0]
    ranks_all["r_within_2datasets"] = ranks_all["feature"].map(wr)
    ranks_all["feature"] = ranks_all["feature"].str.replace("_z$", "", regex=True)
    ranks_all["definition"] = ranks_all["feature"].map(DESCRIPTION)
    ranks_all.to_csv(f"{a.output_prefix}_feature_ranks.csv", index=False)
    print("\nFinal (all-data) feature ranks, n =", len(feats), "(strongest = n):")
    print(ranks_all[["rank", "feature", "r", "p", "r_within_2datasets"]].to_string(index=False))

    # diagnostic: gamma EMG robustness
    g_lo = Z["gamma_cz_low_z"]
    ok = g_lo.notna()
    print(f"\nGamma robustness: r(30-80Hz)={spearmanr(Z.loc[Z['gamma_cz_z'].notna(), 'gamma_cz_z'], Z.loc[Z['gamma_cz_z'].notna(), 'laser_power'])[0]:.3f}"
          f"  vs r(30-45Hz)={spearmanr(g_lo[ok], Z.loc[ok, 'laser_power'])[0]:.3f}")

    # --- leakage-free CV of the rank scheme and alternatives
    cv, oof = cross_validate(Z, feats, a.n_splits)
    cv.to_csv(f"{a.output_prefix}_cv_results.csv", index=False)
    summ = cv.groupby("scheme")[["pearson_r", "spearman_r", "within_subject_rho"]].agg(["mean", "std"]).round(3)
    print("\nHeld-out-subject performance of the score vs laser_power (GroupKFold):")
    print(summ.to_string())
    Z["pain_score_oof_raw"] = oof["rank"]

    # --- final deployable rank score + 0-100 mapping (percentile in the reference population)
    score_fn, w, tbl = fit_scorer(Z, Z["laser_power"], feats, "rank")
    raw_score = score_fn(Z)
    Z["pain_score_raw"] = raw_score
    Z["pain_score"] = 50 + 10 * (raw_score - raw_score.mean()) / raw_score.std()
    Z["pain_score_percentile"] = raw_score.rank(pct=True) * 100
    pd.DataFrame({"feature": [f[:-2] for f in feats], "weight_sign_x_rank": w.values}).to_csv(
        f"{a.output_prefix}_final_weights.csv", index=False)
    Z.to_csv(f"{a.output_prefix}_scored_trials.csv", index=False)
    print(f"\nin-sample (final refit) pearson r={pearsonr(raw_score, Z['laser_power'])[0]:.3f} "
          f"(optimistic; use the CV numbers above)")
    print("mean (uncapped) pain score by laser_power:")
    print(Z.groupby("laser_power")["pain_score"].mean().round(1).to_string())
    print(f"\nsaved {a.output_prefix}_feature_ranks.csv, _cv_results.csv, _final_weights.csv, _scored_trials.csv")


if __name__ == "__main__":
    main()
