"""Prepare independent, broadband laser EEG replication (OSF bsv86).

Only Paradigm1_Perception. Epochs align to actual L1 laser markers, NOT the
S1/S2/S3 commands ~1 second earlier. `power` in compatibility tensors denotes
ordinal individualized intensity (1/2/3), never Joules. Raw files stay intact.
"""
import argparse
import json
import os
import re
import time
import warnings
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parent / ".numba-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl-cache"))

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from threadpoolctl import threadpool_limits

import stage18_review_feature_score as s18

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_bsv86"
OUT = ROOT / "stage23_bsv86"
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6",
            "T7", "C3", "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz",
            "P4", "P8", "O1", "Oz", "O2", "FCz", "C2"]


def markers(path):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if re.match(r"Mk\d+=", line):
            values = line.split("=", 1)[1].split(",")
            rows.append((values[0], values[1].strip(), int(values[2]) - 1))
    # Some experimenter comments were appended later but retain earlier sample positions.
    return sorted(rows, key=lambda r: r[2])


def trial_table(path):
    """Associate each laser with exactly one preceding command and its next rating."""
    rows, pending = [], None
    for kind, desc, sample in markers(path):
        if kind == "Stimulus" and re.fullmatch(r"S\s*[123]", desc):
            if pending is not None:
                raise ValueError(f"Command without laser: {path.name}")
            pending = (int(desc[-1]), sample)
        elif kind == "Laser" and re.fullmatch(r"L\s*1", desc):
            if pending is None:
                raise ValueError(f"Laser without intensity: {path.name}")
            level, command = pending
            rows.append(dict(epoch=len(rows), intensity_level=level, laser_power=level,
                             laser_sample=sample, command_sample=command, rating=np.nan,
                             rating_sample=np.nan, rating_ambiguous=False, rating_count=0,
                             trial_order=len(rows) + 1))
            pending = None
        elif kind == "Comment" and rows and re.fullmatch(r"\d+(\.\d+)?", desc):
            row = rows[-1]
            if row["rating_count"] and row["rating"] != float(desc):
                row["rating_ambiguous"] = True
            row["rating_count"] += 1
            rows[-1]["rating"] = float(desc)
            rows[-1]["rating_sample"] = sample
    if pending is not None or len(rows) != 60:
        raise ValueError(f"Expected 60 complete laser events in {path.name}, found {len(rows)}")
    df = pd.DataFrame(rows)
    df.loc[df.rating_ambiguous, "rating"] = np.nan  # retain EEG/intensity; exclude ambiguous rating target
    if df.groupby("intensity_level").size().to_dict() != {1: 20, 2: 20, 3: 20}:
        raise ValueError(f"Unbalanced intensities: {path.name}")
    df["global_subject"] = "bsv86_" + re.search(r"vp\d+", path.name)[0]
    df["dataset"] = "bsv86_perception"
    df["onset_s"] = df.laser_sample / 1000
    df["command_to_laser_s"] = (df.laser_sample - df.command_sample) / 1000
    df["previous_isi_s"] = df.onset_s.diff()
    df["previous_intensity"] = df.intensity_level.shift(1)
    df["rating_latency_s"] = (df.rating_sample - df.laser_sample) / 1000
    df["trial_fraction"] = (df.trial_order - 1) / 59
    df["half"] = np.where(df.trial_order <= 30, "early", "late")
    return df


def audit():
    trials = pd.concat([trial_table(p) for p in sorted(DATA.glob("*Paradigm1*.vmrk"))], ignore_index=True)
    if trials.global_subject.nunique() != 51:
        raise ValueError("Need markers for all 51 participants")
    trials.to_csv(OUT / "trial_metadata.csv", index=False)
    demo = pd.read_excel(next(DATA.glob("*demographic*")))
    demo.columns = ["subject_number", "sex_code", "age_years", "pain_threshold_mJ"]
    demo["global_subject"] = demo.subject_number.map(lambda x: f"bsv86_vp{int(x):02d}")
    demo.to_csv(OUT / "demographics.csv", index=False)
    headers = []
    for p in sorted(DATA.glob("*Paradigm1*.vhdr")):
        txt = p.read_text(encoding="utf-8-sig")
        headers.append({"file": p.name, "sampling_interval_us": int(re.search(r"SamplingInterval=(\d+)", txt)[1]),
                        "channels": int(re.search(r"NumberOfChannels=(\d+)", txt)[1]),
                        "has_250_hz_hardware_lowpass": bool(re.search(r"250\s+Off", txt))})
    pd.DataFrame(headers).to_csv(OUT / "header_audit.csv", index=False)
    print(f"Audited {len(trials)} trials, 51 subjects; ISI median {trials.previous_isi_s.median():.2f} s; "
          f"command delay {trials.command_to_laser_s.median():.3f} s", flush=True)
    return trials


def audit_block_order():
    """Recover preceding experimental exposure from all tasks' recording timestamps."""
    rows = []
    for p in sorted(DATA.glob("*.vmrk")):
        txt = p.read_text(encoding="utf-8-sig")
        date = re.search(r"New Segment,,\d+,\d+,\d+,(\d{20})", txt)
        if not date:
            raise ValueError(f"Missing recording timestamp: {p.name}")
        parsed = markers(p)
        rows.append(dict(global_subject="bsv86_" + re.search(r"vp\d+", p.name)[0],
                         task=re.search(r"Paradigm\d+_([^_]+)_", p.name)[1],
                         start=pd.to_datetime(date[1], format="%Y%m%d%H%M%S%f"),
                         duration_s=max(x[2] for x in parsed)/1000,
                         n_lasers=sum(x[0] == "Laser" for x in parsed)))
    if len(rows) != 203:
        raise ValueError(f"Need all 203 task marker files for exposure audit, found {len(rows)}")
    sessions = pd.DataFrame(rows).sort_values(["global_subject", "start"])
    sessions["block_position"] = sessions.groupby("global_subject").cumcount() + 1
    sessions["prior_laser_count"] = sessions.groupby("global_subject").n_lasers.cumsum() - sessions.n_lasers
    sessions["elapsed_minutes"] = (sessions.start-sessions.groupby("global_subject").start.transform("min")).dt.total_seconds()/60
    sessions.to_csv(OUT / "all_task_timing.csv", index=False)
    sessions[sessions.task == "Perception"].to_csv(OUT / "perception_block_order.csv", index=False)
    print("Perception block positions:", sessions[sessions.task == "Perception"].block_position.value_counts().to_dict(), flush=True)


def preprocess(header, metadata):
    subject = metadata.global_subject.iloc[0]
    dest = OUT / "subjects" / f"{subject}.npz"
    if dest.exists() and dest.with_name(dest.stem + "_qc.json").exists():
        return
    print(f"Preparing {subject}", flush=True)
    raw = mne.io.read_raw_brainvision(header, preload=True, verbose="ERROR")
    fs = raw.info["sfreq"]
    if fs != 1000 or raw.info["lowpass"] < 120:
        raise ValueError(f"Unexpected acquisition bandwidth: {header}")
    auxiliary = {c: ("eog" if c in ["LE", "RE"] else "ecg" if c == "ECG" else "misc")
                 for c in raw.ch_names if c in ["LE", "RE", "ECG", "Ne", "Ma", "Ext"] or c.startswith("GSR")}
    raw.set_channel_types(auxiliary, verbose="ERROR")
    raw.pick([c for c in raw.ch_names if raw.get_channel_types(picks=[c])[0] in ["eeg", "eog"]])
    raw.set_montage("standard_1005", on_missing="ignore", verbose="ERROR")
    # Label-blind bad-channel screening on preprocessed continuous EEG.
    raw.filter(0.5, 120.0, method="iir", iir_params={"order": 4, "ftype": "butter"}, verbose="ERROR")
    raw.notch_filter([50.0], method="iir", verbose="ERROR")
    raw.resample(500, verbose="ERROR")
    picks = mne.pick_types(raw.info, eeg=True)
    sd = raw.get_data(picks=picks).std(axis=1)
    logsd = np.log(np.maximum(sd, 1e-15))
    mad = np.median(abs(logsd - np.median(logsd))) * 1.4826
    bad = (sd < 1e-9) | (abs(logsd - np.median(logsd)) > max(6 * mad, 1.5))
    raw.info["bads"] = [raw.ch_names[p] for p in picks[bad]]
    bad_names = list(raw.info["bads"])
    if len(bad_names) > 8:
        raise ValueError(f"Too many bad channels for {subject}: {bad_names}")
    if bad_names:
        raw.interpolate_bads(reset_bads=True, verbose="ERROR")
    # Restore recording reference before average referencing; the original FCz was unrecorded.
    raw = mne.add_reference_channels(raw, ["FCz"], copy=False)
    raw.set_montage("standard_1005", on_missing="ignore", verbose="ERROR")
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    fit_raw = raw.copy().filter(1.0, None, method="iir", verbose="ERROR")
    ica = mne.preprocessing.ICA(n_components=25, method="fastica", random_state=23,
                                max_iter=500, fit_params={"tol": 0.001})
    ica.fit(fit_raw, picks="eeg", decim=5, verbose="ERROR")
    exclude, _ = ica.find_bads_eog(fit_raw, ch_name=["LE", "RE"], threshold=0.35,
                                  measure="correlation", verbose="ERROR")
    ica.exclude = sorted(int(i) for i in set(exclude))
    ica.apply(raw, verbose="ERROR")
    del fit_raw
    events = np.column_stack([np.rint(metadata.laser_sample.to_numpy() * 0.5).astype(int),
                              np.zeros(len(metadata), int), metadata.intensity_level.to_numpy()])
    ep = mne.Epochs(raw, events, event_id={"low": 1, "medium": 2, "high": 3},
                    tmin=-1.0, tmax=0.998, baseline=(-1.0, -0.002), picks="eeg",
                    preload=True, reject_by_annotation=False, verbose="ERROR")
    if len(ep) != 60:
        raise ValueError(f"Epoch boundary loss: {subject}")
    all_x = ep.get_data(copy=True) * 1e6
    metadata = metadata.copy()
    metadata["peak_abs_uv"] = np.abs(all_x).max(axis=(1, 2))
    metadata["peak_to_peak_uv"] = np.ptp(all_x, axis=-1).max(axis=1)
    metadata["qc_keep"] = metadata.peak_abs_uv <= 150
    metadata["qc_keep_100uv"] = metadata.peak_abs_uv <= 100
    metadata.to_csv(OUT / "subjects" / f"{subject}_metadata.csv", index=False)
    ep.pick(CHANNELS).reorder_channels(CHANNELS)
    x = (ep.get_data(copy=True) * 1e6).astype(np.float32)
    np.savez_compressed(dest, X=x, power=metadata.intensity_level.to_numpy(),
                        dataset=metadata.dataset.to_numpy(str), global_subject=metadata.global_subject.to_numpy(str),
                        epoch=metadata.epoch.to_numpy(), ch_names=np.array(CHANNELS), sfreq=500.0, tmin=-1.0)
    (OUT / "subjects" / f"{subject}_qc.json").write_text(json.dumps({
        "bad_channels": bad_names, "ica_excluded": ica.exclude, "ica_iterations": int(ica.n_iter_),
        "ica_converged": bool(ica.n_iter_ < 500), "n_recorded_scalp_channels": len(picks),
        "n_kept_150uv": int(metadata.qc_keep.sum()), "n_kept_100uv": int(metadata.qc_keep_100uv.sum()),
        "acquisition_sfreq": fs, "hardware_lowpass_hz": 250,
        "analysis_band_hz": [0.5, 120], "notch_hz": 50, "analysis_sfreq": 500,
        "reference": "average including restored FCz", "units": "microvolts",
    }, indent=2), encoding="utf-8")
    print(f"Saved {subject}: {metadata.qc_keep.sum()}/60 retained (150 uV QC)", flush=True)


def assemble():
    paths = sorted((OUT / "subjects").glob("bsv86_vp??.npz"))
    if len(paths) != 51:
        raise ValueError(f"Only {len(paths)}/51 processed subjects")
    tensors = [np.load(p, allow_pickle=False) for p in paths]
    combined = {k: np.concatenate([z[k] for z in tensors])
                for k in ["X", "power", "dataset", "global_subject", "epoch"]}
    combined.update(ch_names=tensors[0]["ch_names"], sfreq=500.0, tmin=-1.0)
    np.savez_compressed(OUT / "epochs_all.npz", **combined)
    meta = pd.concat([pd.read_csv(p.with_name(p.stem + "_metadata.csv")) for p in paths], ignore_index=True)
    meta.to_csv(OUT / "epoch_metadata.csv", index=False)
    keep = meta.qc_keep.to_numpy(bool)
    kept = {k: (v[keep] if k in ["X", "power", "dataset", "global_subject", "epoch"] else v)
            for k, v in combined.items()}
    np.savez_compressed(OUT / "epochs_qc.npz", **kept)
    print(f"Assembled {len(meta)} epochs, {keep.sum()} primary QC epochs", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true", help="process as downloads complete")
    ap.add_argument("--max-subjects", type=int)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--block-order-only", action="store_true")
    a = ap.parse_args()
    (OUT / "subjects").mkdir(parents=True, exist_ok=True)
    if a.block_order_only:
        audit_block_order()
        return
    all_meta = audit()
    if a.audit_only:
        return
    with threadpool_limits(limits=2):
        while True:
            done = 0
            for subject, meta in all_meta.groupby("global_subject", sort=True):
                header = DATA / f"Exp_Mediation_Paradigm1_Perception_{subject.split('_')[-1]}.vhdr"
                if header.with_suffix(".eeg").exists():
                    preprocess(header, meta)
                    done += 1
                    if a.max_subjects and done >= a.max_subjects:
                        return
            if done == 51:
                assemble()
                return
            if not a.watch:
                raise RuntimeError(f"Only {done}/51 recordings downloaded; rerun with --watch")
            print(f"Processed {done}/51; waiting for verified downloads", flush=True)
            time.sleep(10)


if __name__ == "__main__":
    main()
