"""Extract fixed-window and final-band-matched features without changing Stage 23.

Cached input epochs retain their original artifact-cleaning histories. The
comparison harmonizes final filtering, sample rate, channels and measurements;
it is not a fresh, fully matched raw-data preprocessing of both studies.
"""
import json
import os
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "stage24_matched"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, resample_poly, periodogram
from threadpoolctl import threadpool_limits
import stage18_review_feature_score as review

COMMON = ["Cz", "C3", "C4", "Fz", "Pz", "Oz", "F3", "F4"]
REVIEW_COLS = [f + "_z" for f in review.FEATURES if f != "gamma_cz"]


def bandpass(x, fs, low, high):
    return sosfiltfilt(butter(4, [low, high], btype="bandpass", fs=fs, output="sos"), x, axis=-1)


def gamma_tfr(x, fs):
    """250 ms Hann PSD windows, centers 150:20:350 ms; 70–90 Hz power.

    Baseline windows stay wholly within [-1,0). Power is averaged across
    channels and windows. Padding interpolates frequency bins, not resolution.
    """
    n = int(round(.250 * fs))
    response_times = np.arange(.150, .350 + 1e-8, .020)
    baseline_times = np.arange(-.875, -.125 + 1e-8, .020)
    def power(times):
        output = []
        for t in times:
            start = int(round((1 + t) * fs - n/2))
            seg = x[..., start:start+n]
            if seg.shape[-1] != n:
                raise ValueError("Incomplete Hann window")
            f, psd = periodogram(seg, fs=fs, window="hann", detrend="constant",
                                 nfft=int(fs), scaling="density", axis=-1)
            selected = (f >= 70) & (f <= 90)
            output.append(np.trapezoid(psd[..., selected], f[selected], axis=-1).mean(axis=1))
        return np.mean(output, axis=0)
    return power(baseline_times), power(response_times)


def measurements(x, fs, channels, lowpassed=False, gamma=False):
    split = int(fs)
    cz = x[:, channels.index("Cz")]
    erp = cz if lowpassed else bandpass(cz, fs, 1, 30)
    erp = erp - erp[:, :split].mean(axis=-1, keepdims=True)
    def mean_window(start, end):
        return erp[:, int(round((1+start)*fs)):int(round((1+end)*fs))].mean(axis=-1)
    n2 = mean_window(.180, .210)
    p2 = mean_window(.290, .320)
    n2b = mean_window(-.820, -.790)
    p2b = mean_window(-.710, -.680)
    out = dict(n2_magnitude_uv=-n2, p2_mean_uv=p2, n2p2_mean_uv=p2-n2,
               n2_baseline_magnitude_uv=-n2b, p2_baseline_mean_uv=p2b,
               n2p2_mean_delta_uv=(p2-n2)-(p2b-n2b),
               std_baseline=cz[:, :split].std(axis=-1), std_response=cz[:, split:].std(axis=-1))
    out["std_delta_abs"] = out["std_response"] - out["std_baseline"]
    lookup = {c: channels.index(c) for c in COMMON}
    ch = dict(sm=[lookup[c] for c in ["C3", "Cz", "C4"]], mid=[lookup["Fz"]],
              vertex=lookup["Cz"], paf=[lookup["Pz"], lookup["Oz"]], fl=lookup["F3"], fr=lookup["F4"],
              pairs=[(lookup["Fz"], lookup["Cz"]), (lookup["Cz"], lookup["Pz"]), (lookup["C3"], lookup["C4"])])
    rv = review.extract_chunk(x, fs, split, ch)
    for f, (b, r) in rv.items():
        out[f+"_baseline"], out[f+"_response"] = b, r
    out["legacy_n2p2_delta_uv"] = out["n2p2_amplitude_response"] - out["n2p2_amplitude_baseline"]
    out["legacy_gamma_logratio"] = out["gamma_cz_response"] - out["gamma_cz_baseline"]
    if gamma:
        for label, sites in [("cz", ["Cz"]), ("roi", ["Cz", "FCz", "C2"])]:
            b, r = gamma_tfr(x[:, [channels.index(c) for c in sites]], fs)
            out[f"gamma7090_{label}_baseline"] = b
            out[f"gamma7090_{label}_response"] = r
            out[f"gamma7090_{label}_logratio"] = np.log10(np.maximum(r, 1e-30)/np.maximum(b, 1e-30))
            out[f"gamma7090_{label}_delta"] = r-b
    return pd.DataFrame(out)


def zhao_tensor():
    """Stream the large pooled X member, retaining only two within-person cohorts."""
    source = ROOT / "nurovo_epochs_baseline_all.npz"
    z = np.load(source, allow_pickle=True)
    use = np.isin(z["dataset"], ["ds005293", "ds005473"])
    names = z["ch_names"].tolist()
    fs = float(z["sfreq"])
    assert fs == 250 and float(z["tmin"]) == -1
    selected = [names.index(c) for c in COMMON]
    arrays = []
    with ZipFile(source) as archive, archive.open("X.npy") as stream:
        version = np.lib.format.read_magic(stream)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(stream)
        if fortran or shape[0] != len(use):
            raise ValueError("Unexpected Zhao tensor layout")
        rowbytes = int(np.prod(shape[1:])) * dtype.itemsize
        for start in range(0, shape[0], 256):
            stop = min(start+256, shape[0])
            raw = stream.read((stop-start)*rowbytes)
            if len(raw) != (stop-start)*rowbytes:
                raise ValueError("Truncated epoch tensor")
            mask = use[start:stop]
            if mask.any():
                chunk = np.frombuffer(raw, dtype=dtype).reshape((stop-start, *shape[1:]))
                arrays.append(chunk[mask][:, selected].copy())
    x = np.concatenate(arrays)
    meta = pd.DataFrame({"global_subject": z["global_subject"][use], "dataset": z["dataset"][use],
                         "epoch": z["epoch"][use], "laser_power": z["power"][use]})
    return x, fs, COMMON, meta


def extract_batches(x, fs, names, meta, condition, gamma=False):
    parts = []
    for start in range(0, len(x), 128):
        stop = min(start+128, len(x))
        values = np.asarray(x[start:stop], dtype=float)
        target_fs = fs
        if condition == "matched_30hz_250hz":
            if fs == 500:
                values = resample_poly(values, 1, 2, axis=-1)
            target_fs = 250
            values = bandpass(values, target_fs, 1, 30)
        elif condition == "matched_30hz_500hz":
            values = bandpass(values, fs, 1, 30)
        elif condition == "matched_100hz_500hz":
            values = bandpass(values, fs, 1, 100)
        m = measurements(values, target_fs, names, lowpassed="30hz" in condition, gamma=gamma)
        parts.append(m)
    result = pd.concat(parts, ignore_index=True)
    result = pd.concat([meta.reset_index(drop=True), result], axis=1)
    result["condition"] = condition
    print(f"Extracted {condition}: {len(result)} trials", flush=True)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        target = OUT / "bsv86_measurements.csv"
        if not target.exists():
            z = np.load(ROOT / "stage23_bsv86" / "epochs_all.npz", allow_pickle=False)
            x = z["X"]
            meta = pd.read_csv(ROOT / "stage23_bsv86" / "epoch_metadata.csv")
            names = z["ch_names"].tolist()
            rows = []
            for condition in ["native_500hz", "matched_100hz_500hz", "matched_30hz_500hz", "matched_30hz_250hz"]:
                rows.append(extract_batches(x, 500, names, meta, condition, gamma=condition == "native_500hz"))
            pd.concat(rows, ignore_index=True).to_csv(target, index=False)
            del x, z
        target = OUT / "zhao_measurements.csv"
        if not target.exists():
            print("Streaming existing Zhao archive", flush=True)
            x, fs, names, meta = zhao_tensor()
            rows = [extract_batches(x, fs, names, meta, c) for c in ["stored_30hz_250hz", "matched_30hz_250hz"]]
            pd.concat(rows, ignore_index=True).to_csv(target, index=False)
        # Older cached bundles lack the separate baseline ERP windows. Add just
        # these cheap Cz measurements without repeating all spectral extraction.
        target = OUT / "bsv86_measurements.csv"
        cached = pd.read_csv(target)
        if "n2_baseline_magnitude_uv" not in cached:
            z = np.load(ROOT / "stage23_bsv86" / "epochs_all.npz", allow_pickle=False)
            cz = z["X"][:, z["ch_names"].tolist().index("Cz")].astype(float)
            for condition, part in cached.groupby("condition"):
                values, fs = cz.copy(), 500
                if condition == "matched_30hz_250hz":
                    values, fs = resample_poly(values, 1, 2, axis=-1), 250
                    values = bandpass(values, fs, 1, 30)
                elif condition == "matched_30hz_500hz":
                    values = bandpass(values, fs, 1, 30)
                elif condition == "matched_100hz_500hz":
                    values = bandpass(values, fs, 1, 100)
                erp = values if "30hz" in condition else bandpass(values, fs, 1, 30)
                erp -= erp[:, :fs].mean(axis=-1, keepdims=True)
                n2 = erp[:, int(round(1.180*fs)):int(round(1.210*fs))].mean(axis=-1)
                p2 = erp[:, int(round(1.290*fs)):int(round(1.320*fs))].mean(axis=-1)
                np.testing.assert_allclose(-n2, part.n2_magnitude_uv, atol=1e-9)
                np.testing.assert_allclose(p2, part.p2_mean_uv, atol=1e-9)
                cached.loc[part.index, "n2_baseline_magnitude_uv"] = -erp[:, int(round(.180*fs)):int(round(.210*fs))].mean(axis=-1)
                cached.loc[part.index, "p2_baseline_mean_uv"] = erp[:, int(round(.290*fs)):int(round(.320*fs))].mean(axis=-1)
            cached.to_csv(target, index=False)
        (OUT / "measurement_methods.json").write_text(json.dumps({
            "common_channels": COMMON, "matched_final_band_hz": [1,30], "matched_sfreq": 250,
            "filter": "fourth-order Butterworth SOS, forward/backward, on cached 2 s epochs",
            "n2_window_s": [.180,.210], "p2_window_s": [.290,.320],
            "gamma_band_hz": [70,90], "gamma_window_centers_s": [.15,.35], "hann_length_s": .250,
            "gamma_step_s": .020, "gamma_roi": ["Cz","FCz","C2"],
            "baseline": "[-1,0); gamma windows wholly within baseline",
            "source": "https://www.nature.com/articles/s41467-018-06875-x",
            "limits": ["Earlier artifact cleaning remains different between datasets",
                       "Final filters applied to cached 2 s epochs, not continuous raw recordings",
                       "Zhao gamma is excluded because the stored input already has a 30 Hz low-pass",
                       "FCz/C2 gamma ROI is available only in bsv86; ERP comparisons use common Cz",
                       "Three within-person ranks do not match physical dose or subjective pain between studies"]
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
