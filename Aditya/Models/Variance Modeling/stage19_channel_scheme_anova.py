"""Stage 19: how well does each (channel set x weighting scheme) pain score predict laser intensity?

For every channel configuration (each of the 28 single channels, plus pooled sets such as
C3+Cz+C4) the Stage 18 pipeline is rerun with the features computed on THOSE channels:

  univariate features (per channel, then averaged over the set's channels):
      alpha / beta / theta / gamma power (log10), peak alpha frequency (centre of gravity),
      alpha-envelope CV, spectral entropy, response variability (log10 SD), N2-P2 amplitude
  pair features (only for sets that contain the pair):
      theta / alpha / beta PLV (mean over the pairs inside the set),
      frontal / central alpha asymmetry ln a(right) - ln a(left) for F3/F4 and C3/C4

Each feature is baseline->pain delta, z-scaled by the subject's baseline SD (Stage 1 convention).
Then for each config and each scheme (rank / r_weighted / ridge) -- same subject-grouped
5-fold CV and same folds everywhere -- we get the held-out score, its correlation with
laser_power, and a one-way ANOVA of the held-out score across laser levels (eta^2).

Finally a two-way ANOVA on Fisher-z of the per-fold r: r ~ channel_config + scheme +
channel_config:scheme (5 folds = replicates; the folds share trials/subjects, so the p-values
are descriptive, not a strict independent-sample test).

    python stage19_channel_scheme_anova.py            # extracts (cached), then analyses
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.stats import f_oneway
import statsmodels.api as sm
from statsmodels.formula.api import ols

import stage18_review_feature_score as s18

UNI = ["alpha_power", "beta_power", "theta_power", "gamma_power", "peak_alpha_freq",
       "alpha_envelope_cv", "spectral_entropy", "response_variability", "n2p2_amplitude"]
BANDS, GAMMA = s18.BANDS, s18.GAMMA
PAIRS = [("Cz", "C3"), ("Cz", "C4"), ("C3", "C4"), ("Fz", "Cz"), ("Cz", "Pz"), ("Fz", "Pz")]
ASYM = [("C3", "C4"), ("F3", "F4")]   # (left, right)
SETS = {
    "C3+Cz+C4": ["C3", "Cz", "C4"],
    "Fz+Cz+Pz": ["Fz", "Cz", "Pz"],
    "F3+Fz+F4": ["F3", "Fz", "F4"],
    "all_28_mean": None,
}


# ------------------------------------------------------------------ extraction ----

def chunk_features(Xc, fs, split, ch_names):
    n_ch = Xc.shape[1]
    filt = {b: s18.bandpass(Xc, lo, hi, fs) for b, (lo, hi) in BANDS.items()}
    env_alpha = np.abs(hilbert(filt["alpha"], axis=-1))
    phase = {b: np.angle(hilbert(filt[b], axis=-1)) for b in BANDS}
    erp = s18.lowpass_bp(Xc, fs)
    ci = {c: i for i, c in enumerate(ch_names)}
    eps = 1e-30
    out = {}
    for w, sl in (("baseline", slice(0, split)), ("response", slice(split, None))):
        seg = Xc[:, :, sl]
        freqs, psd = welch(seg, fs=fs, nperseg=seg.shape[-1], nfft=4 * seg.shape[-1], axis=-1)
        bp = lambda lo, hi: s18.band_power(freqs, psd, lo, hi)
        out[("alpha_power", w)] = np.log10(bp(*BANDS["alpha"]) + eps)
        out[("beta_power", w)] = np.log10(bp(*BANDS["beta"]) + eps)
        out[("theta_power", w)] = np.log10(bp(*BANDS["theta"]) + eps)
        out[("gamma_power", w)] = np.log10(bp(*GAMMA) + eps)
        m = (freqs >= 7) & (freqs <= 13)
        out[("peak_alpha_freq", w)] = (psd[..., m] * freqs[m]).sum(-1) / psd[..., m].sum(-1)
        m = (freqs >= 1) & (freqs <= 45)
        pn = psd[..., m] / psd[..., m].sum(-1, keepdims=True)
        out[("spectral_entropy", w)] = -(pn * np.log2(pn + eps)).sum(-1) / np.log2(pn.shape[-1])
        out[("response_variability", w)] = np.log10(seg.std(-1) + eps)
        env = env_alpha[:, :, sl]
        out[("alpha_envelope_cv", w)] = env.std(-1) / (env.mean(-1) + eps)
        e = erp[:, :, sl]
        n0, n1 = int(s18.N2_WIN[0] * fs), int(s18.N2_WIN[1] * fs)
        p0, p1 = int(s18.P2_WIN[0] * fs), int(s18.P2_WIN[1] * fs)
        out[("n2p2_amplitude", w)] = e[:, :, p0:p1].max(-1) - e[:, :, n0:n1].min(-1)
        for b in BANDS:
            ph = phase[b][:, :, sl]
            out[(f"plv_{b}", w)] = np.stack(
                [np.abs(np.exp(1j * (ph[:, ci[a]] - ph[:, ci[c]])).mean(-1)) for a, c in PAIRS], axis=1)
    return out


def extract(npz_path, cache, chunk=250):
    z = np.load(npz_path, allow_pickle=True)
    X = z["X"]
    ch_names = z["ch_names"].tolist()
    fs, tmin = float(z["sfreq"]), float(z["tmin"])
    split = int(round(-tmin * fs))
    acc = {}
    n = X.shape[0]
    for start in range(0, n, chunk):
        res = chunk_features(np.asarray(X[start:start + chunk], dtype=np.float64), fs, split, ch_names)
        for k, v in res.items():
            acc.setdefault(k, []).append(v)
        print(f"  {min(start + chunk, n)}/{n}", flush=True)
    arrays = {f"{f}|{w}": np.concatenate(v) for (f, w), v in acc.items()}
    meta = {k: z[k] for k in ("dataset", "global_subject", "epoch", "power")}
    np.savez(cache, ch_names=np.array(ch_names), **arrays, **meta)
    print(f"saved {cache}")


# ---------------------------------------------------------------- config -> Z ----

def delta_z(b, r, subj, min_trials=5):
    """(r - b) / subject baseline SD; b, r are 1-D arrays over trials."""
    b, r = pd.Series(b), pd.Series(r)
    g = pd.Series(subj)
    sigma = b.groupby(g).transform("std")
    nvalid = b.groupby(g).transform(lambda s: s.notna().sum())
    z = (r - b) / sigma
    z[(nvalid < min_trials) | (sigma == 0)] = np.nan
    return z.replace([np.inf, -np.inf], np.nan).values


def build_config_Z(C, ch_names, channels, meta):
    """Z table (meta + one column per feature) for a channel list."""
    ci = {c: i for i, c in enumerate(ch_names)}
    idx = [ci[c] for c in channels] if channels is not None else list(range(len(ch_names)))
    names = [ch_names[i] for i in idx]
    cols = {}
    for f in UNI:
        b = C[f"{f}|baseline"][:, idx].mean(1)
        r = C[f"{f}|response"][:, idx].mean(1)
        cols[f] = delta_z(b, r, meta["global_subject"])
    pidx = [k for k, (a, c) in enumerate(PAIRS) if a in names and c in names]
    if pidx:
        for bnd in BANDS:
            b = C[f"plv_{bnd}|baseline"][:, pidx].mean(1)
            r = C[f"plv_{bnd}|response"][:, pidx].mean(1)
            cols[f"plv_{bnd}"] = delta_z(b, r, meta["global_subject"])
    asym = [(l, r_) for l, r_ in ASYM if l in names and r_ in names]
    if asym:
        def a_(w):   # ln a(right) - ln a(left), from log10 alpha power
            return np.mean([(C[f"alpha_power|{w}"][:, ci[r_]] - C[f"alpha_power|{w}"][:, ci[l]]) * np.log(10)
                            for l, r_ in asym], axis=0)
        cols["alpha_asymmetry"] = delta_z(a_("baseline"), a_("response"), meta["global_subject"])
    Z = pd.DataFrame({"dataset": meta["dataset"], "global_subject": meta["global_subject"],
                      "epoch": meta["epoch"], "laser_power": meta["power"]})
    for k, v in cols.items():
        Z[k] = v
    return Z, list(cols)


# --------------------------------------------------------------------- analysis ----

def eta_squared(score, y):
    """One-way ANOVA of score across laser_power levels. Returns eta^2, F, p."""
    d = pd.DataFrame({"s": score, "y": y})
    groups = [g["s"].values for _, g in d.groupby("y") if len(g) > 1]
    F, p = f_oneway(*groups)
    gm = d["s"].mean()
    ss_b = sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
    ss_t = ((d["s"] - gm) ** 2).sum()
    return ss_b / ss_t, F, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="nurovo_epochs_baseline_all.npz")
    ap.add_argument("--cache", default="stage19_channel_features.npz")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--output-prefix", default="stage19")
    a = ap.parse_args()

    if not Path(a.cache).exists():
        extract(a.input, a.cache)
    CH = dict(np.load(a.cache, allow_pickle=True))
    ch_names = CH["ch_names"].tolist()
    meta = {k: CH[k] for k in ("dataset", "global_subject", "epoch", "power")}

    configs = {c: [c] for c in ch_names}
    for name, chans in SETS.items():
        configs[name] = chans
    rows, fold_rows = [], []
    for name, chans in configs.items():
        Z, feats = build_config_Z(CH, ch_names, chans, meta)
        Z = Z.dropna(subset=["laser_power"]).reset_index(drop=True)
        cv, oof = s18.cross_validate(Z, feats, a.n_splits)
        kind = "single channel" if len(chans or ch_names) == 1 else "channel set"
        cv.insert(0, "config", name)
        cv.insert(1, "kind", kind)
        fold_rows.append(cv)
        for scheme, s in oof.items():
            eta2, F, p = eta_squared(s.values, Z["laser_power"].values)
            c = cv[cv["scheme"] == scheme]
            rows.append({"config": name, "kind": kind, "n_channels": len(chans or ch_names),
                         "n_features": len(feats), "scheme": scheme,
                         "pearson_r": c["pearson_r"].mean(), "pearson_sd": c["pearson_r"].std(),
                         "spearman_r": c["spearman_r"].mean(),
                         "within_subject_rho": c["within_subject_rho"].mean(),
                         "eta2_oof": eta2, "anova_F": F, "anova_p": p})
        best = max((r for r in rows if r["config"] == name), key=lambda r: r["pearson_r"])
        print(f"{name:12s} feats={len(feats):2d}  best={best['scheme']:10s} r={best['pearson_r']:.3f}", flush=True)

    res = pd.DataFrame(rows)
    folds = pd.concat(fold_rows, ignore_index=True)
    res.to_csv(f"{a.output_prefix}_results.csv", index=False)
    folds.to_csv(f"{a.output_prefix}_fold_results.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== Top 15 (config, scheme) by held-out r vs laser_power ===")
    cols = ["config", "scheme", "n_features", "pearson_r", "pearson_sd", "within_subject_rho", "eta2_oof"]
    print(res.sort_values("pearson_r", ascending=False).head(15)[cols].round(3).to_string(index=False))
    print("\n=== Held-out r: channel config x scheme (sorted by best scheme) ===")
    piv = res.pivot(index="config", columns="scheme", values="pearson_r")
    print(piv.loc[piv.max(axis=1).sort_values(ascending=False).index].round(3).to_string())

    # ---- two-way ANOVA on Fisher-z of fold-level r
    folds["z"] = np.arctanh(folds["pearson_r"].clip(-0.999, 0.999))
    model = ols("z ~ C(config) + C(scheme) + C(config):C(scheme)", data=folds).fit()
    tab = sm.stats.anova_lm(model, typ=2)
    tab["eta2_partial"] = tab["sum_sq"] / (tab["sum_sq"] + tab.loc["Residual", "sum_sq"])
    tab.to_csv(f"{a.output_prefix}_two_way_anova.csv")
    print("\n=== Two-way ANOVA on Fisher-z(fold r): config x scheme ===")
    print(tab.round(4).to_string())
    print("\nMean held-out r by scheme:\n", res.groupby("scheme")["pearson_r"].mean().round(3).to_string())
    print("\nMean held-out r by kind:\n", res.groupby("kind")["pearson_r"].mean().round(3).to_string())

    # ---- one-way ANOVA across the 3 schemes within the best config, and a Tukey on schemes overall
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    tk = pairwise_tukeyhsd(folds["z"], folds["scheme"])
    print("\n=== Tukey HSD between schemes (Fisher-z of fold r, all configs pooled) ===")
    print(tk.summary())
    print(f"\nsaved {a.output_prefix}_results.csv, _fold_results.csv, _two_way_anova.csv")


if __name__ == "__main__":
    main()
