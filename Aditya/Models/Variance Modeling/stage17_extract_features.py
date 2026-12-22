"""Stage 17 feature extraction: adds the literature-grounded features
identified in the feature-engineering research pass on top of the original
20-feature Stage 1 set, to test whether "the features are the bottleneck" for
Stages 2-4's variance-explained numbers.

New features (all computed per-window, `<name>_baseline` / `<name>_response`,
so they drop straight into the existing normalization -> mixed-model ->
composite-score -> consistency -> variance-decomposition pipeline with NO
changes needed to those scripts -- base_feature_names() in
stage1_baseline_normalization.py auto-discovers any matched baseline/response
pair):

  Vertex channel (Cz):
    - gamma_burst_power: narrowband 60-90 Hz instantaneous power, averaged
      150-250 ms into the window (not the whole-window 30-100 Hz average
      already in Stage 1 -- that dilutes this literature-reported transient
      burst into near-nothing).
    - {theta,alpha,beta,gamma}_tfr_bin{1-5}: instantaneous band power in 5
      equal (200 ms) time bins across the window -- a lightweight time-
      frequency decomposition (bandpass + Hilbert envelope, not full
      wavelet/Morlet CWT) so the model can see the N1/N2/gamma-burst/P2/ERD
      sequence instead of one whole-window average.
    - aperiodic_exponent, aperiodic_offset: plain log-log linear fit to the
      Welch PSD over 2-40 Hz (FOOOF/specparam not installed in this
      environment -- this is a standard, transparent approximation, not a
      knee- or peak-aware fit).
    - higuchi_fd: Higuchi fractal dimension (nonlinear complexity).
    - cvue_beta: coefficient of variation of the beta-band Hilbert envelope.

  Multi-channel (uses channels beyond Cz for the first time in this feature
  set; the raw epochs already have all 28):
    - paf_oz: peak alpha frequency at Oz (classic occipital alpha site,
      relevant to thalamocortical-dysrhythmia-style alpha slowing).
    - frontal_theta_perm_entropy: permutation entropy of theta-filtered Fz.
    - {beta,gamma}_asymmetry_frontal: (Fp2-Fp1)/(Fp2+Fp1) band power.
    - plv_{alpha,theta}_fz_pz, plv_{alpha,theta}_fp1_fp2: phase-locking value
      (PLV, not the more volume-conduction-robust wPLI -- simpler, still
      literature-standard) between a frontal-parietal pair and an
      interhemispheric-frontal pair. "Limbic network" connectivity from the
      research notes is approximated this way -- scalp EEG cannot directly
      record limbic structures; these are the standard cortical proxies used
      in that literature.
    - pac_theta_gamma_frontal: Tort's modulation index, theta phase
      modulating gamma amplitude, both at Fz.
    - riemann_dist_from_mean, cov_logdet: each trial's 8-channel (Fp1, Fp2,
      Fz, C3, Cz, C4, Pz, Oz) covariance matrix, summarized as its Riemannian
      distance from the population-mean covariance and its log-determinant --
      a compact summary of whole-head covariance structure, not a full
      tangent-space embedding.

N2/P2 LATENCY is deliberately NOT folded in here -- it's an ERP-aligned,
response-only quantity with no baseline-window analog, so it doesn't fit this
script's baseline/response delta contract. It's tested separately as an
ANCOVA covariate (same mechanism Stage 9 already uses for ERP features) in
stage9_ancova_covariates.py.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.signal import welch, hilbert, butter, sosfiltfilt
from pyriemann.utils.distance import distance_riemann
from pyriemann.utils.mean import mean_riemann

try:
    import antropy as ant
    HAVE_ANTROPY = True
except ImportError:
    HAVE_ANTROPY = False
    print("[!] antropy not installed -- entropy/Hjorth/Higuchi features will be NaN.")

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

VERTEX_PRIORITY = ["Cz", "CPz", "FCz", "Fz", "Pz"]
BASE_BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
RATIO_PAIRS = [("beta", "alpha"), ("gamma", "alpha"), ("theta", "alpha")]
RIEMANN_CHANNELS = ["Fp1", "Fp2", "Fz", "C3", "Cz", "C4", "Pz", "Oz"]


def pick_channel(ch_names, priority):
    lower = {c.lower(): i for i, c in enumerate(ch_names)}
    for name in priority:
        if name.lower() in lower:
            i = lower[name.lower()]
            return i, ch_names[i]
    raise ValueError(f"None of {priority} found in {ch_names}")


# ---------------------------------------------------------------- Stage 1 (original) ----

def window_features(sig, sfreq):
    """Original Stage 1 features for one 1D time window, unchanged."""
    out = {}
    gamma_hi = min(100.0, sfreq / 2 - 5)
    bands = dict(BASE_BANDS, gamma=(30.0, gamma_hi))

    nperseg = min(len(sig), 256)
    freqs, psd = welch(sig, fs=sfreq, nperseg=nperseg)
    broadband = (freqs >= 1) & (freqs <= gamma_hi)
    total_power = float(_trapz(psd[broadband], freqs[broadband])) if broadband.sum() > 1 else np.nan

    band_power = {}
    for name, band in bands.items():
        mask = (freqs >= band[0]) & (freqs <= band[1])
        p = float(_trapz(psd[mask], freqs[mask])) if mask.sum() > 1 else np.nan
        band_power[name] = p
        out[f"{name}_power_abs"] = p
        out[f"{name}_power_rel"] = p / total_power if total_power else np.nan

    for num, den in RATIO_PAIRS:
        d = band_power.get(den)
        out[f"{num}_{den}_ratio"] = band_power[num] / d if d else np.nan

    out["peak_freq"] = float(freqs[broadband][np.argmax(psd[broadband])]) if broadband.any() else np.nan

    out["rms"] = float(np.sqrt(np.mean(sig ** 2)))
    out["variance"] = float(np.var(sig))
    out["std"] = float(np.std(sig))
    out["hjorth_activity"] = out["variance"]

    if HAVE_ANTROPY:
        try:
            out["spectral_entropy"] = float(ant.spectral_entropy(sig, sf=sfreq, method="welch", normalize=True))
        except Exception:
            out["spectral_entropy"] = np.nan
        try:
            mobility, complexity = ant.hjorth_params(sig)
            out["hjorth_mobility"] = float(mobility)
            out["hjorth_complexity"] = float(complexity)
        except Exception:
            out["hjorth_mobility"] = out["hjorth_complexity"] = np.nan
        try:
            out["sample_entropy"] = float(ant.sample_entropy(sig))
        except Exception:
            out["sample_entropy"] = np.nan
        try:
            out["higuchi_fd"] = float(ant.higuchi_fd(sig))
        except Exception:
            out["higuchi_fd"] = np.nan
    else:
        out["spectral_entropy"] = out["hjorth_mobility"] = out["hjorth_complexity"] = np.nan
        out["sample_entropy"] = out["higuchi_fd"] = np.nan

    return out


def baseline_drift(sig, n_quarters=4):
    n = len(sig)
    edges = np.linspace(0, n, n_quarters + 1).astype(int)
    rms_vals = [float(np.sqrt(np.mean(sig[edges[i]:edges[i + 1]] ** 2))) for i in range(n_quarters)]
    slope = float(np.polyfit(np.arange(n_quarters), rms_vals, 1)[0])
    out = {f"baseline_rms_q{i + 1}": v for i, v in enumerate(rms_vals)}
    out["baseline_drift_slope"] = slope
    return out


# ---------------------------------------------------------------- new: vectorized helpers ----

def bandpass(data, sfreq, low, high, order=4):
    """data: (..., n_samples). Vectorized zero-phase bandpass along last axis."""
    sos = butter(order, [low, high], btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, data, axis=-1)


def band_envelope_power(data, sfreq, low, high):
    filt = bandpass(data, sfreq, low, high)
    analytic = hilbert(filt, axis=-1)
    return np.abs(analytic) ** 2


def band_phase(data, sfreq, low, high):
    filt = bandpass(data, sfreq, low, high)
    return np.angle(hilbert(filt, axis=-1))


def time_resolved_band_power(data_2d, sfreq, bands, n_bins=5):
    """data_2d: (n_trials, n_samples) for ONE channel. Returns
    {f"{band}_tfr_bin{i}": (n_trials,) array}."""
    n_samples = data_2d.shape[-1]
    edges = np.linspace(0, n_samples, n_bins + 1).astype(int)
    out = {}
    for name, (lo, hi) in bands.items():
        power = band_envelope_power(data_2d, sfreq, lo, hi)
        for b in range(n_bins):
            out[f"{name}_tfr_bin{b + 1}"] = power[:, edges[b]:edges[b + 1]].mean(axis=-1)
    return out


def gamma_burst_feature(data_2d, sfreq, t0_ms=150, t1_ms=250):
    power = band_envelope_power(data_2d, sfreq, 60, 90)
    i0 = int(round(t0_ms / 1000 * sfreq))
    i1 = max(int(round(t1_ms / 1000 * sfreq)), i0 + 1)
    i1 = min(i1, power.shape[-1])
    return power[:, i0:i1].mean(axis=-1)


def aperiodic_fit_batch(data_2d, sfreq, fit_range=(2, 40)):
    """Vectorized plain log-log OLS fit per trial. data_2d: (n_trials, n_samples).
    Returns (exponent, offset), each (n_trials,)."""
    nperseg = min(data_2d.shape[-1], 256)
    freqs, psd = welch(data_2d, fs=sfreq, nperseg=nperseg, axis=-1)
    mask = (freqs >= fit_range[0]) & (freqs <= fit_range[1])
    x = np.log10(freqs[mask])
    y = np.log10(np.clip(psd[:, mask], 1e-20, None))
    xbar = x.mean()
    dx = x - xbar
    ybar = y.mean(axis=1, keepdims=True)
    slope = (dx[None, :] * (y - ybar)).sum(axis=1) / (dx ** 2).sum()
    intercept = ybar[:, 0] - slope * xbar
    return -slope, intercept  # exponent = -slope (convention: steeper 1/f -> larger positive exponent)


def peak_freq_batch(data_2d, sfreq, band):
    nperseg = min(data_2d.shape[-1], 256)
    freqs, psd = welch(data_2d, fs=sfreq, nperseg=nperseg, axis=-1)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    sub = psd[:, mask]
    idx = np.argmax(sub, axis=1)
    return freqs[mask][idx]


def plv_batch(phase1, phase2):
    return np.abs(np.mean(np.exp(1j * (phase1 - phase2)), axis=-1))


def tort_mi_batch(phase, amp, n_bins=18):
    """Vectorized Tort's Modulation Index. phase, amp: (n_trials, n_samples)."""
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    bin_idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    n_trials = phase.shape[0]
    mean_amp = np.zeros((n_trials, n_bins))
    for b in range(n_bins):
        mask = bin_idx == b
        counts = mask.sum(axis=1)
        sums = np.where(mask, amp, 0.0).sum(axis=1)
        mean_amp[:, b] = np.divide(sums, counts, out=np.zeros(n_trials), where=counts > 0)
    totals = mean_amp.sum(axis=1, keepdims=True)
    p = np.divide(mean_amp, totals, out=np.zeros_like(mean_amp), where=totals > 0)
    p_safe = np.where(p > 0, p, 1e-12)
    h = -np.sum(p_safe * np.log(p_safe), axis=1)
    h_max = np.log(n_bins)
    mi = (h_max - h) / h_max
    mi[totals[:, 0] == 0] = np.nan
    return mi


def riemann_features(data_subset, sample_size=3000, seed=0):
    """data_subset: (n_trials, n_channels_subset, n_samples). Returns
    (riemann_dist_from_mean, cov_logdet), each (n_trials,)."""
    n_trials, n_ch, n_t = data_subset.shape
    centered = data_subset - data_subset.mean(axis=-1, keepdims=True)
    covs = np.einsum("ncd,ned->nce", centered, centered) / (n_t - 1)
    covs += np.eye(n_ch)[None, :, :] * 1e-8 * np.trace(covs, axis1=1, axis2=2).mean()

    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(n_trials, size=min(sample_size, n_trials), replace=False)
    mean_cov = mean_riemann(covs[sample_idx])

    dist = np.array([distance_riemann(covs[i], mean_cov) for i in range(n_trials)])
    sign, logdet = np.linalg.slogdet(covs)
    return dist, logdet


# ---------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="epoch tensor from build_epochs.py --tmin -1.0 --tmax 1.0")
    ap.add_argument("--output", default="features_baseline_response_expanded.csv")
    ap.add_argument("--channels", nargs="+", default=None)
    a = ap.parse_args()

    z = np.load(a.input, allow_pickle=True)
    X = z["X"]
    ch_names = z["ch_names"].tolist()
    sfreq = float(z["sfreq"])
    tmin = float(z["tmin"])
    power, dataset, global_subject, epoch = z["power"], z["dataset"], z["global_subject"], z["epoch"]

    n_t = X.shape[-1]
    split = int(round(-tmin * sfreq))
    ch_idx, ch_used = pick_channel(ch_names, a.channels or VERTEX_PRIORITY)
    print(f"Using vertex channel: {ch_used} ({X.shape[0]} trials, baseline={split}, "
          f"response={n_t - split} samples @ {sfreq:.0f} Hz)")

    multi_idx = {name: ch_names.index(name) for name in ["Fp1", "Fp2", "Fz", "Pz", "Oz", "C3", "C4"]
                 if name in ch_names}
    riemann_idx = [ch_names.index(c) for c in RIEMANN_CHANNELS if c in ch_names]
    print(f"Multi-channel features use: {list(multi_idx)}; Riemann subset: "
          f"{[ch_names[i] for i in riemann_idx]}")

    print("\n--- Stage 1 original per-trial features (vertex channel) ---")
    rows = []
    for i in range(X.shape[0]):
        sig = X[i, ch_idx, :]
        baseline_sig, response_sig = sig[:split], sig[split:]
        row = {"dataset": dataset[i], "global_subject": global_subject[i], "epoch": epoch[i],
               "laser_power": power[i], "vertex_channel": ch_used}
        for k, v in window_features(baseline_sig, sfreq).items():
            row[f"{k}_baseline"] = v
        for k, v in window_features(response_sig, sfreq).items():
            row[f"{k}_response"] = v
        row.update(baseline_drift(baseline_sig))
        rows.append(row)
    df = pd.DataFrame(rows)
    print(f"done: {df.shape}")

    new_cols = {}

    print("\n--- New vectorized features ---")
    for win_name, (lo, hi) in (("baseline", (0, split)), ("response", (split, n_t))):
        vertex_2d = X[:, ch_idx, lo:hi]

        new_cols[f"gamma_burst_power_{win_name}"] = gamma_burst_feature(vertex_2d, sfreq)

        tfr = time_resolved_band_power(vertex_2d, sfreq,
                                        dict(BASE_BANDS, gamma=(30.0, min(100.0, sfreq / 2 - 5))))
        for k, v in tfr.items():
            new_cols[f"{k}_{win_name}"] = v

        exponent, offset = aperiodic_fit_batch(vertex_2d, sfreq)
        new_cols[f"aperiodic_exponent_{win_name}"] = exponent
        new_cols[f"aperiodic_offset_{win_name}"] = offset

        cvue_env = np.abs(hilbert(bandpass(vertex_2d, sfreq, 13, 30), axis=-1))
        new_cols[f"cvue_beta_{win_name}"] = cvue_env.std(axis=-1) / np.clip(cvue_env.mean(axis=-1), 1e-12, None)

        if "Oz" in multi_idx:
            new_cols[f"paf_oz_{win_name}"] = peak_freq_batch(X[:, multi_idx["Oz"], lo:hi], sfreq, (8, 13))

        if "Fz" in multi_idx:
            fz_2d = X[:, multi_idx["Fz"], lo:hi]
            if HAVE_ANTROPY:
                theta_fz = bandpass(fz_2d, sfreq, 4, 8)
                new_cols[f"frontal_theta_perm_entropy_{win_name}"] = np.array(
                    [ant.perm_entropy(theta_fz[i], normalize=True) for i in range(theta_fz.shape[0])])
            theta_phase_fz = band_phase(fz_2d, sfreq, 4, 8)
            gamma_amp_fz = np.abs(hilbert(bandpass(fz_2d, sfreq, 30.0, min(100.0, sfreq / 2 - 5)), axis=-1))
            new_cols[f"pac_theta_gamma_frontal_{win_name}"] = tort_mi_batch(theta_phase_fz, gamma_amp_fz)

        if "Fp1" in multi_idx and "Fp2" in multi_idx:
            fp1_2d, fp2_2d = X[:, multi_idx["Fp1"], lo:hi], X[:, multi_idx["Fp2"], lo:hi]
            for band_name, (blo, bhi) in (("beta", (13, 30)), ("gamma", (30.0, min(100.0, sfreq / 2 - 5)))):
                p1 = band_envelope_power(fp1_2d, sfreq, blo, bhi).mean(axis=-1)
                p2 = band_envelope_power(fp2_2d, sfreq, blo, bhi).mean(axis=-1)
                new_cols[f"{band_name}_asymmetry_frontal_{win_name}"] = (p2 - p1) / (p2 + p1)
            for band_name, (blo, bhi) in (("alpha", (8, 13)), ("theta", (4, 8))):
                new_cols[f"plv_{band_name}_fp1_fp2_{win_name}"] = plv_batch(
                    band_phase(fp1_2d, sfreq, blo, bhi), band_phase(fp2_2d, sfreq, blo, bhi))

        if "Fz" in multi_idx and "Pz" in multi_idx:
            fz_2d, pz_2d = X[:, multi_idx["Fz"], lo:hi], X[:, multi_idx["Pz"], lo:hi]
            for band_name, (blo, bhi) in (("alpha", (8, 13)), ("theta", (4, 8))):
                new_cols[f"plv_{band_name}_fz_pz_{win_name}"] = plv_batch(
                    band_phase(fz_2d, sfreq, blo, bhi), band_phase(pz_2d, sfreq, blo, bhi))

        if len(riemann_idx) == len(RIEMANN_CHANNELS):
            dist, logdet = riemann_features(X[:, riemann_idx, lo:hi])
            new_cols[f"riemann_dist_from_mean_{win_name}"] = dist
            new_cols[f"cov_logdet_{win_name}"] = logdet

        print(f"  {win_name} window done ({len(new_cols)} cumulative new columns)")

    df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)
    df.to_csv(a.output, index=False)
    n_new = len({c.rsplit('_baseline', 1)[0].rsplit('_response', 1)[0] for c in new_cols})
    print(f"\nsaved {a.output}: {df.shape} ({n_new} new base features added on top of Stage 1's 20)")


if __name__ == "__main__":
    main()
