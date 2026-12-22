#!/usr/bin/env python3
"""Nurovo partner-lab EEG pipeline, one file: preprocessing, window extraction, condition
summaries, Stage 18 ridge comparison, formula toolkit, and the Nurovo EEG variance study.

Install (Python 3.11+, desktop session for the review GUI):
    python -m pip install "mne>=1.8,<1.14" "numpy>=1.26,<3" "scipy>=1.12,<2" "pandas>=2.2,<4" \
        "scikit-learn>=1.6,<2" "statsmodels>=0.14.4,<1" "matplotlib>=3.8,<4" threadpoolctl

Inputs:
    participants/SS-P###/SS-P###.{vhdr,eeg,vmrk}   one BrainVision recording per participant
    windows_draft.csv     reviewed 2 s window manifest (participant,task,window_id,kind,end_s,baseline_group)
                          tasks: rest (kind=baseline), bp_cuff, tens, cold_pressor; no rating/level columns
    condition_ratings.csv participant, condition (BP/TENS/COLD), pain_0_10
    empirical_formulae/ or empirical_formulae.zip   the lab's formula toolkit (optional stage)

Commands:
    python nurovo_lab_analysis.py markers --data participants --out markers.csv
        List acquisition annotations so the task log and EEG clock can be reconciled.
    python nurovo_lab_analysis.py preprocess --data participants [--participant SS-P016]
        Interactive review: 0.1-100 Hz filter, F3 check, bad channels, BAD_artifact marking,
        ICA with ocular/muscle suggestions, interpolation, average reference. Saves
        cleaned/SS-P###/SS-P###_preprocessed_raw.fif and _QC.json. Reviewed outputs are reused.
    python nurovo_lab_analysis.py run --windows windows_draft.csv --ratings condition_ratings.csv --data participants
        Everything: preprocessing for anyone not yet reviewed (add --skip-preprocess to use only
        existing outputs), extraction, summaries at 150/100 uV and no cutoff, ridge refits,
        variance study, formula toolkit. Results go in a new dev_lab_results_<time>/ folder.
    python nurovo_lab_analysis.py variance results/window_features_and_qc.csv condition_ratings.csv --out variance_study
        Variance study only, from an earlier run's window table (no EEG reading).

Options for run and variance: --levels stimulus_levels.csv (participant,task,start_s,end_s,level)
for administered stimulus steps, --bootstrap, --min-windows, --min-people.
Start with <results>/variance_study/results.md. All reads and writes are local; inputs are never modified.

Sections:
  1. Preprocessing, EEG layout, window manifest and feature extraction (lab workflow)
  2. Stage 18 ridge comparison
  3. Nurovo variance study (between- and within-person variance vs pain and stimulation)
  4. Lab run: extraction, condition summaries, formula toolkit
  5. Command line
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import traceback
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import scipy
import scipy.signal
import sklearn
import statsmodels
import statsmodels.formula.api as smf
from mne.preprocessing import ICA
from scipy import stats
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from statsmodels.formula.api import mixedlm
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits


# ============================================================================
# 1. Preprocessing, EEG layout, window manifest and feature extraction (lab workflow)
# ============================================================================

# Lab preprocessing helpers are embedded here from PREPROCESS.zip.
CHANNELS = [
    "Fp1","Fp2","F3","F4","C3","O1","P3","P4","C4","O2",
    "F7","F8","T7","T8","P7","P8","Fz","Cz","Pz","Oz",
    "FC1","FC2","CP1","CP2","FC5","FC6","CP5","CP6",
    "FT9","FT10","TP9","TP10"
]


EXPECTED_SFREQ = 500.0


MAIN_L_FREQ = 0.1


MAIN_H_FREQ = 100.0


ICA_L_FREQ = 1.0


ICA_METHOD = "fastica"


ICA_RANDOM_STATE = 97


def _rename_numeric_channels(raw):
    """Rename BrainVision channels 1..32 to the locked study mapping."""
    if raw.ch_names == CHANNELS:
        return raw

    expected_numeric = [str(i) for i in range(1, 33)]
    if raw.ch_names != expected_numeric:
        raise RuntimeError(
            "Unexpected channel names/order.\n"
            f"Found: {raw.ch_names}\n"
            f"Expected numeric 1..32 or mapped names: {CHANNELS}\n"
            "STOP and escalate; do not manually improvise a mapping."
        )
    raw.rename_channels(dict(zip(expected_numeric, CHANNELS)))
    return raw


def load_and_verify(vhdr_path):
    """Load BrainVision recording, verify fixed study properties, apply montage."""
    vhdr_path = Path(vhdr_path)
    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)

    if len(raw.ch_names) != 32:
        raise RuntimeError(f"Expected 32 channels; found {len(raw.ch_names)}.")

    _rename_numeric_channels(raw)

    if not np.isclose(raw.info["sfreq"], EXPECTED_SFREQ):
        raise RuntimeError(
            f"Expected {EXPECTED_SFREQ:g} Hz; found {raw.info['sfreq']:g} Hz."
        )

    montage = mne.channels.make_standard_montage("standard_1020")
    raw.set_montage(montage, on_missing="raise")

    if len(raw.annotations) == 0:
        raise RuntimeError(
            "No BrainVision annotations/markers were found. "
            "Check that .vhdr, .eeg, and .vmrk are together."
        )

    return raw


def verify_f3_dead(raw, ptp_uv_threshold=0.5, std_uv_threshold=0.1):
    """
    Objective safety check for the known F3 hardware failure.

    Thresholds are used only to verify that F3 is essentially flat/dead,
    not to discover other bad channels.
    """
    x = raw.get_data(picks=["F3"])[0] * 1e6
    ptp_uv = float(np.ptp(x))
    std_uv = float(np.std(x))
    confirmed = (ptp_uv <= ptp_uv_threshold) and (std_uv <= std_uv_threshold)
    return {"confirmed_dead": confirmed, "ptp_uv": ptp_uv, "std_uv": std_uv}


def filter_main(raw):
    """Locked main preprocessing filter. No default 60-Hz notch."""
    clean = raw.copy()
    clean.filter(
        l_freq=MAIN_L_FREQ,
        h_freq=MAIN_H_FREQ,
        picks="eeg",
        method="fir",
        phase="zero",
        fir_design="firwin",
        verbose=False,
    )
    return clean


def set_bad_channels(raw, additional_bads=None):
    """
    Verify F3, then set F3 + RA-confirmed additional bad channels.

    If F3 is not dead as expected, STOP and escalate rather than blindly
    marking it bad.
    """
    additional_bads = additional_bads or []
    invalid = sorted(set(additional_bads) - set(CHANNELS))
    if invalid:
        raise ValueError(f"Unknown channel(s): {invalid}")

    f3 = verify_f3_dead(raw)
    if not f3["confirmed_dead"]:
        raise RuntimeError(
            "F3 was NOT confirmed flat/dead in this recording. "
            f"Peak-to-peak={f3['ptp_uv']:.4f} µV, SD={f3['std_uv']:.4f} µV. "
            "STOP and escalate for review."
        )

    raw.info["bads"] = list(dict.fromkeys(["F3"] + list(additional_bads)))
    return f3


def fit_ica(raw):
    """
    Fit FastICA on a temporary 1-Hz high-pass copy.
    MNE excludes raw.info['bads']; reject_by_annotation ignores BAD_* spans.
    """
    ica_raw = raw.copy()
    ica_raw.filter(
        l_freq=ICA_L_FREQ,
        h_freq=None,
        picks="eeg",
        method="fir",
        phase="zero",
        fir_design="firwin",
        verbose=False,
    )

    ica = ICA(
        n_components=None,
        method=ICA_METHOD,
        random_state=ICA_RANDOM_STATE,
        max_iter="auto",
    )
    ica.fit(
        ica_raw,
        picks="eeg",
        reject_by_annotation=True,
        verbose=False,
    )
    return ica, ica_raw


def apply_ica(raw, ica, remove_components):
    remove_components = sorted(set(int(x) for x in remove_components))
    bad_ids = [x for x in remove_components if x < 0 or x >= ica.n_components_]
    if bad_ids:
        raise ValueError(
            f"Invalid ICA component(s) {bad_ids}; "
            f"valid IDs are 0..{ica.n_components_ - 1}."
        )
    cleaned = raw.copy()
    ica.apply(cleaned, exclude=remove_components, verbose=False)
    return cleaned


def interpolate_and_reference(raw):
    """
    Interpolate channels marked bad, then clear active MNE bad flags and apply
    common-average reference. Original bad/interpolated channel names remain
    preserved in the QC log for provenance.
    """
    cleaned = raw.copy()
    cleaned.interpolate_bads(reset_bads=False, verbose=False)
    # The reconstructed channels are now usable for downstream analysis.
    # Provenance is retained separately in the QC log.
    cleaned.info["bads"] = []
    cleaned.set_eeg_reference(ref_channels="average", projection=False, verbose=False)
    return cleaned


def save_outputs(raw, ica, participant, output_dir, qc):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fif = output_dir / f"{participant}_preprocessed_raw.fif"
    ica_path = output_dir / f"{participant}-ica.fif"
    qc_path = output_dir / f"{participant}_QC.json"

    raw.save(fif, overwrite=True)
    ica.save(ica_path, overwrite=True)

    qc = dict(qc)
    qc["participant"] = participant
    qc["saved_at"] = datetime.now().isoformat(timespec="seconds")
    qc["output_fif"] = fif.name
    qc["ica_file"] = ica_path.name

    with open(qc_path, "w") as f:
        json.dump(qc, f, indent=2)

    return fif, ica_path, qc_path


def banner(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def bad_annotation_rows(raw):
    rows = []
    for ann in raw.annotations:
        desc = str(ann["description"])
        if desc.lower().startswith("bad"):
            rows.append(
                {
                    "onset_s": round(float(ann["onset"]), 4),
                    "duration_s": round(float(ann["duration"]), 4),
                    "description": desc,
                }
            )
    return rows


def detect_gross_artifact_candidates(raw, window_s=1.0, step_s=0.5, max_candidates=10):
    """
    Rank possible gross BAD_artifact periods for HUMAN REVIEW.

    This never creates BAD annotations. It looks for windows where many usable
    EEG channels simultaneously show unusually large peak-to-peak amplitude
    and/or abrupt change relative to the rest of THIS recording.

    Thresholds are deliberately relative/robust (median + MAD) and are triage
    criteria only — not scientific rejection thresholds.
    """
    picks = mne.pick_types(
        raw.info, eeg=True, meg=False, eog=False, ecg=False,
        exclude="bads"
    )
    data = raw.get_data(picks=picks)
    sfreq = float(raw.info["sfreq"])
    n_ch, n_times = data.shape

    win = max(2, int(round(window_s * sfreq)))
    step = max(1, int(round(step_s * sfreq)))
    if n_times < win or n_ch == 0:
        return []

    starts = np.arange(0, n_times - win + 1, step, dtype=int)
    ptp = np.empty((len(starts), n_ch), dtype=float)
    jump = np.empty((len(starts), n_ch), dtype=float)

    for j, s in enumerate(starts):
        seg = data[:, s:s + win]
        ptp[j] = np.ptp(seg, axis=1)
        jump[j] = np.max(np.abs(np.diff(seg, axis=1)), axis=1)

    # Per-channel robust normalization prevents one naturally large-amplitude
    # channel from dominating the screen.
    def robust_z(mat):
        med = np.median(mat, axis=0)
        mad = np.median(np.abs(mat - med), axis=0)
        scale = 1.4826 * mad
        # Fall back safely for nearly constant channels.
        fallback = np.std(mat, axis=0)
        scale = np.where(scale > np.finfo(float).eps, scale, fallback)
        scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
        return (mat - med) / scale

    z_ptp = robust_z(ptp)
    z_jump = robust_z(jump)

    # A channel is "affected" only when it is a strong outlier for this recording.
    # These values rank candidate windows; they DO NOT automatically reject data.
    amp_affected = z_ptp >= 6.0
    jump_affected = z_jump >= 6.0
    affected = amp_affected | jump_affected

    frac = affected.mean(axis=1)
    amp_frac = amp_affected.mean(axis=1)
    jump_frac = jump_affected.mean(axis=1)

    # Require multi-channel agreement. Review tier is >=25% of usable channels;
    # high priority is >=50%. This is only a shortlist for visual confirmation.
    candidate_idx = np.where(frac >= 0.25)[0]
    if len(candidate_idx) == 0:
        return []

    # Merge neighboring flagged windows into human-readable intervals.
    intervals = []
    current = [int(candidate_idx[0])]
    for idx in candidate_idx[1:]:
        if starts[idx] <= starts[current[-1]] + win + step:
            current.append(int(idx))
        else:
            intervals.append(current)
            current = [int(idx)]
    intervals.append(current)

    rows = []
    for group in intervals:
        g = np.array(group, dtype=int)
        best = int(g[np.argmax(frac[g])])
        onset = starts[g[0]] / sfreq
        end = (starts[g[-1]] + win) / sfreq
        affected_n = int(round(frac[best] * n_ch))
        priority = "HIGH" if frac[best] >= 0.50 else "REVIEW"

        reasons = []
        if amp_frac[best] >= 0.25:
            reasons.append("unusually large amplitude across multiple channels")
        if jump_frac[best] >= 0.25:
            reasons.append("abrupt multi-channel change")
        if not reasons:
            reasons.append("multi-channel outlier activity")

        rows.append({
            "onset_s": round(float(onset), 2),
            "end_s": round(float(end), 2),
            "duration_s": round(float(end - onset), 2),
            "priority": priority,
            "affected_channels": affected_n,
            "usable_channels": int(n_ch),
            "affected_fraction": round(float(frac[best]), 3),
            "reasons": reasons,
        })

    rows.sort(
        key=lambda r: (r["priority"] == "HIGH", r["affected_fraction"]),
        reverse=True
    )
    return rows[:max_candidates]


def show_bad_artifact_assistant(raw, candidates):
    banner("TASK 2 — BAD-ARTIFACT ASSISTANT")
    print(
        "The computer is ONLY pointing you to periods worth checking.\n"
        "It has NOT marked anything BAD and it cannot make the final decision.\n\n"
        "BAD_artifact means the EEG is globally/completely unusable for that span.\n"
        "One ugly channel, a blink, ordinary muscle, or merely noisy EEG = KEEP.\n"
    )

    if not candidates:
        print(
            "No strong multi-channel gross-artifact candidates were detected.\n"
            "Still do a quick overall visual scan."
        )
    else:
        print(f"Found {len(candidates)} period(s) worth checking first:\n")
        for i, row in enumerate(candidates, 1):
            print(
                f"{i}. {row['onset_s']:.2f}–{row['end_s']:.2f} s"
                f"   [{row['priority']} PRIORITY]"
            )
            print(
                f"   • {row['affected_channels']}/{row['usable_channels']} usable "
                "channels looked unusually affected"
            )
            for reason in row["reasons"]:
                print(f"   • {reason}")
            print("   → Inspect visually; annotate only if truly globally unusable.\n")

    print(
        "In the viewer:\n"
        "  1. Use the timestamps above to check candidates first.\n"
        "  2. Press A to enter annotation mode.\n"
        "  3. Create/select BAD_artifact.\n"
        "  4. Drag ONLY over spans you visually confirm are completely unusable.\n"
        "  5. Then do a quick overall scan and close the viewer.\n"
    )


def _fallback_candidate_metrics(ica, icaraw):
    """Metrics used only to explain/triage candidates; never auto-delete."""
    sources = ica.get_sources(icaraw).get_data()
    sfreq = float(icaraw.info["sfreq"])
    n = sources.shape[0]

    psd, freqs = mne.time_frequency.psd_array_welch(
        sources, sfreq=sfreq, fmin=1.0, fmax=min(100.0, sfreq / 2.0 - 1e-6),
        n_fft=min(2048, sources.shape[1]),
        n_per_seg=min(2048, sources.shape[1]),
        average="mean", verbose=False
    )
    total = np.maximum(psd.sum(axis=1), np.finfo(float).eps)
    low = psd[:, freqs <= 4].sum(axis=1) / total
    hi_mask = (freqs >= 30) & (freqs <= min(100.0, freqs.max()))
    high = psd[:, hi_mask].sum(axis=1) / total if np.any(hi_mask) else np.zeros(n)

    mixing = np.abs(ica.get_components())
    names = list(ica.ch_names)
    pos = {name: i for i, name in enumerate(names)}
    frontal_names = [x for x in ("Fp1","Fp2","F7","F8","Fz") if x in pos]
    edge_names = [x for x in ("F7","F8","T7","T8","P7","P8","FT9","FT10","TP9","TP10") if x in pos]
    denom = np.maximum(mixing.sum(axis=0), np.finfo(float).eps)

    frontal = np.array([
        mixing[[pos[x] for x in frontal_names], k].sum() / denom[k] if frontal_names else 0
        for k in range(n)
    ])
    edge = np.array([
        mixing[[pos[x] for x in edge_names], k].sum() / denom[k] if edge_names else 0
        for k in range(n)
    ])
    return low, high, frontal, edge


def _component_score_vector(scores, n_components):
    """Return one finite score per ICA component regardless of MNE output shape."""
    if scores is None:
        return np.zeros(n_components, dtype=float)
    arr = np.asarray(scores, dtype=float)
    if arr.size == 0:
        return np.zeros(n_components, dtype=float)
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        if arr.size == n_components:
            return arr
        return np.resize(arr, n_components)
    # MNE can return one score vector per proxy/channel. Find the component axis
    # and conservatively keep the largest absolute score across the other axes.
    axes = [i for i, size in enumerate(arr.shape) if size == n_components]
    if not axes:
        flat = arr.ravel()
        return np.resize(flat, n_components)
    arr = np.moveaxis(arr, axes[-1], -1)
    arr = arr.reshape(-1, n_components)
    pick = np.argmax(np.abs(arr), axis=0)
    return arr[pick, np.arange(n_components)]


def build_ica_assistant(ica, icaraw):
    """
    Guided ICA triage.

    Uses MNE's ocular detector with Fp1/Fp2 as frontal EEG proxies and, when
    supported by the installed MNE version, MNE's muscle detector. These are
    recommendations for human confirmation, never automatic exclusions.
    """
    low, high, frontal, edge = _fallback_candidate_metrics(ica, icaraw)
    n = ica.n_components_

    eye_ids, eye_scores = [], np.zeros(n)
    eye_note = ""
    try:
        eye_ids, eye_scores = ica.find_bads_eog(
            icaraw, ch_name=["Fp1", "Fp2"], verbose=False
        )
        eye_ids = [int(x) for x in eye_ids]
        eye_scores = _component_score_vector(eye_scores, n)
        eye_note = "MNE ocular detector using Fp1/Fp2 frontal EEG proxies"
    except Exception as exc:
        # Conservative fallback: do not manufacture REMOVE recommendations.
        eye_note = f"Ocular detector unavailable ({type(exc).__name__}); no automatic eye REMOVE recommendation"

    raw_muscle_ids, muscle_scores = [], np.zeros(n)
    muscle_note = ""
    try:
        raw_muscle_ids, muscle_scores = ica.find_bads_muscle(icaraw, verbose=False)
        raw_muscle_ids = [int(x) for x in raw_muscle_ids]
        muscle_scores = _component_score_vector(muscle_scores, n)
        muscle_note = "MNE muscle detector + conservative spatial/spectral confirmation"
    except Exception as exc:
        muscle_note = f"Muscle detector unavailable ({type(exc).__name__}); conservative spatial/spectral triage used"

    # IMPORTANT: MNE muscle detection alone is NOT enough to surface a component.
    # Require converging evidence: strong edge/temporal weighting AND broad
    # high-frequency enrichment. Thresholds are relative to this recording so
    # they are triage criteria, not universal physiological cutoffs.
    edge_q75 = float(np.quantile(edge, 0.75))
    high_q75 = float(np.quantile(high, 0.75))
    edge_q90 = float(np.quantile(edge, 0.90))
    high_q90 = float(np.quantile(high, 0.90))

    muscle_ids = []
    for idx in range(n):
        detector_support = idx in raw_muscle_ids
        strong_both = edge[idx] >= edge_q90 and high[idx] >= high_q90
        supported_both = detector_support and edge[idx] >= edge_q75 and high[idx] >= high_q75
        if strong_both or supported_both:
            muscle_ids.append(int(idx))

    # Keep the shortlist intentionally small. Rank by combined relative evidence
    # and surface at most 3 muscle REVIEW candidates.
    if muscle_ids:
        edge_scale = max(edge_q75, np.finfo(float).eps)
        high_scale = max(high_q75, np.finfo(float).eps)
        muscle_ids = sorted(
            muscle_ids,
            key=lambda i: (edge[i] / edge_scale) * (high[i] / high_scale),
            reverse=True,
        )[:3]

    # Eye detections are "LIKELY REMOVE — CONFIRM". Muscle remains REVIEW.
    likely_remove = sorted(set(eye_ids))
    review = sorted(set(muscle_ids) - set(likely_remove))

    details = {}
    for idx in sorted(set(likely_remove + review)):
        reasons = []
        if idx in eye_ids:
            reasons.append("flagged by ocular detector")
        if idx in muscle_ids:
            reasons.append("edge/temporal AND broad high-frequency evidence both passed")
            if idx in raw_muscle_ids:
                reasons.append("MNE muscle detector also supported this component")
        if frontal[idx] >= np.quantile(frontal, 0.75):
            reasons.append("relatively frontal scalp weighting")
        if low[idx] >= np.quantile(low, 0.75):
            reasons.append("relatively strong 1–4 Hz power")
        if edge[idx] >= np.quantile(edge, 0.75):
            reasons.append("relatively edge/temporal scalp weighting")
        if high[idx] >= np.quantile(high, 0.75):
            reasons.append("relatively strong 30–100 Hz power")

        details[idx] = {
            "recommendation": "LIKELY_REMOVE_CONFIRM" if idx in likely_remove else "REVIEW",
            "reasons": reasons,
            "low_1_4hz_power_fraction": float(low[idx]),
            "high_30_100hz_power_fraction": float(high[idx]),
            "frontal_weight_fraction": float(frontal[idx]),
            "edge_weight_fraction": float(edge[idx]),
            "eye_detector_score": float(eye_scores[idx]) if idx < len(eye_scores) else None,
            "muscle_detector_score": float(muscle_scores[idx]) if idx < len(muscle_scores) else None,
        }

    return {
        "likely_remove": likely_remove,
        "review": review,
        "details": details,
        "eye_detector_note": eye_note,
        "muscle_detector_note": muscle_note,
    }


def browser():
    """Load the desktop viewer only for manual preprocessing."""
    import matplotlib.pyplot as plt

    mne.viz.set_browser_backend("matplotlib")
    if str(matplotlib.get_backend()).lower() in {"agg", "pdf", "svg", "ps", "cairo", "template"}:
        raise RuntimeError("Manual QC requires a desktop Matplotlib GUI (for example TkAgg or QtAgg).")
    return plt


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def reviewed_paths(participant, data, clean):
    roots = [clean / participant, data / participant / "preprocessed"]
    for root in roots:
        fif = root / f"{participant}_preprocessed_raw.fif"
        qc = root / f"{participant}_QC.json"
        if fif.exists() and qc.exists():
            return fif, qc
    return None


def header(data, participant):
    root = data / participant
    trio = [root / (participant + suffix) for suffix in (".vhdr", ".eeg", ".vmrk")]
    missing = [path.name for path in trio if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{participant}: missing BrainVision files {', '.join(missing)}")
    return trio[0]


def participants_in(data):
    found = sorted(path.name for path in data.iterdir()
                   if path.is_dir() and re.fullmatch(r"SS-P\d+", path.name))
    if not found:
        raise ValueError(f"No SS-P participant folders found in {data}")
    return found


def marker_rows(raw):
    return [(str(a["description"]), float(a["onset"] - raw.first_time), float(a["duration"]))
            for a in raw.annotations]


def inventory(data, participant_ids, out):
    rows = []
    for participant in participant_ids:
        raw = mne.io.read_raw_brainvision(header(data, participant), preload=False, verbose=False)
        for index, (marker, onset, duration) in enumerate(marker_rows(raw), 1):
            rows.append((participant, index, marker, onset, duration))
    write_table(out, rows, ["participant", "index", "annotation", "onset_s", "duration_s"])


def preprocess(data, clean, participants):
    for participant in participants:
        if reviewed_paths(participant, data, clean):
            print(f"{participant} has reviewed outputs. Reusing them.", flush=True)
            continue
        plt = browser()
        source = header(data, participant)
        root = clean / participant
        root.mkdir(parents=True, exist_ok=True)
        started = datetime.now().isoformat(timespec="seconds")
        raw = load_and_verify(source)
        filtered = filter_main(raw)
        del raw
        f3 = set_bad_channels(filtered)
        print(f"{participant} • Mark persistent bad channels in the viewer. F3 is already flagged.")
        filtered.plot(n_channels=32, duration=20, scalings="auto", block=True,
                      title=f"{participant} – bad-channel review")
        filtered.info["bads"] = list(dict.fromkeys(["F3", *filtered.info["bads"]]))
        candidates = detect_gross_artifact_candidates(filtered)
        show_bad_artifact_assistant(filtered, candidates)
        filtered.plot(n_channels=32, duration=20, scalings="auto", block=True,
                      title=f"{participant} – BAD_artifact review")
        bads = list(dict.fromkeys(["F3", *filtered.info["bads"]]))
        filtered.info["bads"] = bads
        bad_periods = bad_annotation_rows(filtered)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ica, fit_raw = fit_ica(filtered)
        ica_warnings = list(dict.fromkeys(str(item.message) for item in caught))
        for note in ica_warnings:
            print(f"ICA fit warning: {note}")
        assistant = build_ica_assistant(ica, fit_raw)
        print("Review suggested sources against their time course, topography and spectrum.")
        print("Ocular suggestions:", assistant["likely_remove"])
        print("Muscle review suggestions:", assistant["review"])
        print("View component properties by clicking a map. Record visually confirmed IDs below.")
        ica.plot_components(inst=fit_raw, show=True)
        plt.show(block=True)
        while True:
            answer = input("Type confirmed ICA indices separated by commas, or 'none': ").strip()
            try:
                removed = [] if answer.lower() == "none" else sorted(set(map(int, answer.split(","))))
                if any(index < 0 or index >= ica.n_components_ for index in removed):
                    raise ValueError
            except ValueError:
                print(f"Enter 'none' or valid indices 0–{ica.n_components_ - 1}.")
                continue
            break
        del fit_raw
        ica.exclude = removed
        final = interpolate_and_reference(apply_ica(filtered, ica, removed))
        del filtered
        final.plot(n_channels=32, duration=20, scalings="auto", block=True,
                   title=f"{participant} – final review")
        if input("Type 'accept' to save the reviewed EEG: ").strip().lower() != "accept":
            raise ValueError(f"{participant}: final review did not accept the EEG.")
        qc = dict(workflow_version="lab-eeg-variance-1", started_at_local=started,
                  source_sha256={ext: digest(source.with_suffix(ext))
                                 for ext in (".vhdr", ".eeg", ".vmrk")},
                  sampling_rate_hz=EXPECTED_SFREQ, main_filter_hz=[MAIN_L_FREQ, MAIN_H_FREQ],
                  default_60hz_notch=False, acquisition_reference="FCz",
                  f3_check=f3, bad_channels=bads, bad_periods=bad_periods,
                  ica_method=ICA_METHOD, ica_removed=removed, interpolated_channels=bads,
                  ica_n_iter=int(ica.n_iter_), ica_fit_warnings=ica_warnings,
                  final_reference="average EEG reference", ica_assistant=assistant,
                  bad_artifact_assistant_candidates=candidates)
        save_outputs(final, ica, participant, root, qc)


WINDOW_COLUMNS = ["participant", "task", "window_id", "kind", "end_s", "baseline_group"]


FEATURES = (
    "theta_power_abs", "alpha_power_abs", "beta_power_abs", "gamma_power_abs",
    "theta_power_rel", "alpha_power_rel", "beta_power_rel", "gamma_power_rel",
    "theta_cz", "sensorimotor_alpha", "sensorimotor_beta", "midline_theta",
    "gamma_cz", "gamma_cz_low", "peak_alpha_freq", "alpha_envelope_cv",
    "frontal_alpha_asym_f8_f7", "spectral_entropy", "response_variability",
    "rms_uv", "variance_uv2", "plv_theta", "plv_alpha", "plv_beta",
    "coherence_theta", "coherence_alpha", "coherence_beta",
)


REVIEW_FEATURES = (
    "theta_cz", "sensorimotor_alpha", "sensorimotor_beta", "midline_theta",
    "gamma_cz", "peak_alpha_freq", "alpha_envelope_cv", "frontal_alpha_asym_f8_f7",
    "spectral_entropy", "response_variability", "plv_theta", "plv_alpha", "plv_beta",
)


POSITIVE_FEATURES = (
    "theta_power_abs", "alpha_power_abs", "beta_power_abs", "gamma_power_abs",
    "rms_uv", "variance_uv2",
)


BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 80)}


PAIRS = [("Fz", "Cz"), ("Cz", "Pz"), ("C3", "C4")]


def read_windows(path, seconds):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if table.empty or not set(WINDOW_COLUMNS).issubset(table):
        raise ValueError(f"Window CSV needs rows and these columns: {', '.join(WINDOW_COLUMNS)}")
    optional = ["rating", "level", "block"]
    d = table.reindex(columns=WINDOW_COLUMNS + optional, fill_value="").apply(lambda col: col.str.strip())
    if d[WINDOW_COLUMNS].eq("").any().any():
        raise ValueError("Required window columns contain blank values.")
    if not d.participant.str.fullmatch(r"SS-P\d+").all() or not d.kind.isin(["baseline", "task"]).all():
        raise ValueError("Use coded SS-P participant IDs and kind 'baseline' or 'task'.")
    if d.duplicated(["participant", "window_id"]).any() or not d.kind.eq("task").any():
        raise ValueError("Window IDs must be unique per participant and at least one task row is required.")
    for col in ["end_s", "rating", "level"]:
        source = d[col].replace("", np.nan)
        d[col] = pd.to_numeric(source, errors="coerce")
        if (source.notna() & ~np.isfinite(d[col])).any():
            raise ValueError(f"Column {col} permits finite numeric values only.")
    if d.loc[d.kind.eq("baseline"), ["rating", "level"]].notna().any().any():
        raise ValueError("Baseline rows must have blank rating and level.")
    with np.errstate(over="ignore"):
        samples = np.rint(d.end_s * EXPECTED_SFREQ)
    if (samples.lt(0) | samples.ge(float(2**63))).any():
        raise ValueError("end_s must represent a finite nonnegative recording time.")
    d["stop_sample"] = samples.astype("int64")
    d["start_sample"] = d.stop_sample - round(seconds * EXPECTED_SFREQ)
    d = d.sort_values(["participant", "stop_sample"]).reset_index(drop=True)
    last = d.groupby("participant").stop_sample.shift()
    invalid = d.start_sample.lt(0) | d.start_sample.lt(last)
    if invalid.any():
        row = d.loc[invalid].iloc[0]
        raise ValueError(f"{row.participant}/{row.window_id}: overlapping window or start before recording.")
    tasks = d.loc[d.kind.eq("task")]
    blocks = tasks.groupby(["participant", "task", "block"], sort=False)
    for _, block in blocks:
        preceding = block.stop_sample.shift()
        d.loc[block.index, "previous_isi_s"] = (block.stop_sample - preceding) / EXPECTED_SFREQ
        d.loc[block.index, "previous_level"] = block.level.shift()
        d.loc[block.index, "previous_rating"] = block.rating.shift()
        d.loc[block.index, "trial_fraction"] = np.linspace(0, 1, len(block))
    return d


def feature_values(data, fs):
    """Sustained-window adaptations of Stages 1 and 18, in microvolt units."""
    index = {name: i for i, name in enumerate(CHANNELS)}
    cz = index["Cz"]
    sm = [index[name] for name in ["C3", "Cz", "C4"]]
    paf = [index[name] for name in ["Pz", "Oz"]]
    nperseg = min(data.shape[-1], round(fs))
    welch_args = dict(fs=fs, nperseg=nperseg, nfft=4 * nperseg, axis=-1)
    freqs, psd = welch(data, **welch_args)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    def select(lo, hi):
        return (freqs >= lo) & (freqs <= hi)

    def power(lo, hi):
        mask = select(lo, hi)
        return trapz(psd[:, mask], freqs[mask], axis=-1)

    def log10(values):
        return np.log10(np.where(values > 0, values, np.nan))

    totals = power(1, 80)[cz]
    powers = {name: power(*edges) for name, edges in BANDS.items()}
    out = {f"{band}_power_abs": values[cz] for band, values in powers.items()}
    out.update({f"{band}_power_rel": values[cz] / totals if totals > 0 else np.nan
                for band, values in powers.items()})
    mask = select(7, 13)
    p = psd[paf][:, mask].mean(axis=0)
    entropy = psd[cz, select(1, 45)]
    alpha = powers["alpha"]
    sd = data[cz].std()
    out.update(theta_cz=log10(powers["theta"][cz]), midline_theta=log10(powers["theta"][index["Fz"]]),
               sensorimotor_alpha=log10(alpha[sm]).mean(),
               sensorimotor_beta=log10(powers["beta"][sm]).mean(),
               gamma_cz=log10(powers["gamma"][cz]), gamma_cz_low=log10(power(30, 45)[cz]),
               peak_alpha_freq=np.average(freqs[mask], weights=p) if p.sum() > 0 else np.nan,
               frontal_alpha_asym_f8_f7=np.log(10) * (log10(alpha[index["F8"]]) - log10(alpha[index["F7"]])),
               spectral_entropy=stats.entropy(entropy) / np.log(len(entropy)),
               response_variability=log10(sd), rms_uv=np.sqrt(np.mean(data[cz] ** 2)), variance_uv2=sd**2)
    for name in ("theta", "alpha", "beta"):
        edges = BANDS[name]
        sos = butter(4, edges, btype="bandpass", fs=fs, output="sos")
        analytic = hilbert(sosfiltfilt(sos, data, axis=-1), axis=-1)
        if name == "alpha":
            env = np.abs(analytic[sm])
            mean = env.mean(axis=-1)
            out["alpha_envelope_cv"] = np.mean(env.std(axis=-1) / np.where(mean > 0, mean, np.nan))
        phase = np.angle(analytic)
        plv, coherence = [], []
        mask = select(*edges)
        for left, right in PAIRS:
            a, b = index[left], index[right]
            if np.std(data[a]) == 0 or np.std(data[b]) == 0:
                continue
            plv.append(np.abs(np.exp(1j * (phase[a] - phase[b])).mean()))
            _, cross = scipy.signal.csd(data[a], data[b], **welch_args)
            den = psd[a, mask] * psd[b, mask]
            valid = den > 0
            if valid.any():
                coherence.append(np.mean(np.clip(np.abs(cross[mask][valid])**2 / den[valid], 0, 1)))
        out[f"plv_{name}"] = np.mean(plv) if plv else np.nan
        out[f"coherence_{name}"] = np.mean(coherence) if coherence else np.nan
    return out


def normalize_windows(d, threshold, minimum):
    keys = ["participant", "baseline_group"]
    baseline = d[d.kind.eq("baseline") & d.max_abs_uv.le(threshold)]
    task = d[d.kind.eq("task") & d.max_abs_uv.le(threshold)].copy()
    grouped = baseline.groupby(keys)[list(FEATURES)]
    means = grouped.mean()
    counts = grouped.count()
    scales = grouped.std().where(counts.ge(minimum))
    idx = pd.MultiIndex.from_frame(task[keys])
    response = task[list(FEATURES)]
    delta = response - means.reindex(idx).set_axis(task.index)
    sd = scales.reindex(idx).set_axis(task.index)
    z = delta / sd.where(sd.gt(0))
    group_count = baseline.groupby(keys).size()
    task["baseline_windows"] = group_count.reindex(idx, fill_value=0).to_numpy()
    return pd.concat([task, delta.add_suffix("_delta"), z.add_suffix("_z")], axis=1)


def t_pvalue(values):
    if len(values) < 2 or np.ptp(values) == 0:
        return np.nan
    return float(stats.ttest_1samp(values, 0).pvalue)


def confidence(values):
    finite = np.asarray(values)[np.isfinite(values)]
    if not len(finite):
        return np.nan, np.nan
    return np.quantile(finite, [0.025, 0.975])


def add_fdr(frame, p_columns, group):
    if frame.empty:
        return frame
    families = frame.metric.str.startswith("score_").map({True: "score", False: "feature"})
    for col in p_columns:
        frame[col.replace("_p", "_q")] = np.nan
        if col not in frame:
            continue
        for _, part in frame.groupby([*group, families]):
            valid = part[col].dropna()
            if len(valid):
                frame.loc[valid.index, col.replace("_p", "_q")] = multipletests(valid, method="fdr_bh")[1]
    return frame


def write_table(path, rows, columns):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    if frame.empty and not len(frame.columns):
        frame = pd.DataFrame(columns=columns)
    frame.to_csv(path, index=False)


# ============================================================================
# 2. Stage 18 ridge comparison
# ============================================================================

RIDGE_DOC = 'Refit the Nurovo Stage 18 ridge score and compare feature directions by task.\n\nInstall with Python 3.11+:\n    python -m pip install numpy pandas scipy scikit-learn\n\nWith the lab variance outputs in results/:\n    python lab_eeg_ridge_comparison.py results/window_features_and_qc.csv --out ridge_results\n\nThe script reads run_metadata.json beside the input when available. It refits at\nthe primary and strict amplitude limits, including a fresh baseline normalization\nat each limit. Pass --rating-max 10 or --rating-max 100 if the lab confirmed that\nVAS range starts at zero. This adds coefficients in common 0–10 rating units.\nEach task and target (rating or administered level) is fitted independently.\nChoose a new output directory. All data stay local.\n\nOptional Stage 18 input for verified compatible feature tables:\n    python lab_eeg_ridge_comparison.py stage18_input.csv --input-format stage18 --out ridge_results\nThis accepts global_subject, optional task, rating and/or laser_power (or level),\nand the 12 required *_z columns. The predictors must have been extracted and\nnormalized upstream. This mode leaves the supplied QC and feature values as-is.\n\nStart with feature_comparison.csv. It has exact numeric coefficients, univariate\ncorrelations, sign agreement and participant-bootstrap intervals. For transfer\ncomparisons use ridge_beta_in_target_sd, which expresses one predictor SD in units of\nthe target SD. Raw coefficients are also saved with their target units.'


RIDGE_FEATURES = [
    "sensorimotor_alpha", "peak_alpha_freq", "alpha_envelope_cv", "sensorimotor_beta",
    "theta_cz", "midline_theta", "gamma_cz", "plv_theta", "plv_alpha", "plv_beta",
    "spectral_entropy", "response_variability",
]


RIDGE_Z_COLUMNS = [name + "_z" for name in RIDGE_FEATURES]


# Aggregates from Ridge(alpha=1) refits on the shared 12-feature panel.
# Each row stores beta in original target units, beta in target SD units,
# pooled Pearson r, pooled Spearman rho, and mean within-participant Spearman rho.
RIDGE_REFERENCE = {
    'dose': {
        'n_trials': 29511,
        'n_subjects': 677,
        'target_sd': 0.7152573802340213,
        'features': {
            'sensorimotor_alpha': (-0.07199386114022649, -0.100654482050463, -0.04480773931540249, -0.04552410540510845, -0.028431344284761198),
            'peak_alpha_freq': (0.008359476581923517, 0.01168736850948455, -0.018163163222311665, -0.014650178064416089, -0.028068455253529447),
            'alpha_envelope_cv': (0.04432606691388963, 0.06197219090474371, 0.1390767771210911, 0.13494589771341484, 0.12239506641847529),
            'sensorimotor_beta': (-0.024866452451267226, -0.03476574047111727, -0.024777768067843188, -0.025630908366625682, -0.022176996768398297),
            'theta_cz': (-0.05115543868286463, -0.07152032274889264, 0.08861238992580123, 0.08112128984828633, 0.10453932916488229),
            'midline_theta': (0.013720104911285618, 0.019182052909117286, 0.07360433657149243, 0.07446059107887726, 0.08999286731506499),
            'gamma_cz': (0.004375289758374409, 0.006117084394072077, 0.011348235424688373, 0.011685560463981063, 0.00262327433894103),
            'plv_theta': (-0.003391050696960605, -0.004741021610781709, 0.0321759738372153, 0.02961494526858474, 0.016633671115250808),
            'plv_alpha': (0.0035600430404578933, 0.004977289488845402, -0.01597989464748685, -0.012833451570330754, -0.005079127543671938),
            'plv_beta': (0.0016877829996792073, 0.0023596862420727353, -0.0073273064510477656, -0.007145612013818266, -0.015507877033319453),
            'spectral_entropy': (0.02153611383713748, 0.03010960030931969, -0.1934624735004731, -0.19654687685656932, -0.17788404743162722),
            'response_variability': (0.25833752259293424, 0.3611812051605957, 0.30102230009895803, 0.30615529667059094, 0.28108950859437737),
        },
    },
    'rating': {
        'n_trials': 28448,
        'n_subjects': 677,
        'target_sd': 2.3583631796168882,
        'features': {
            'sensorimotor_alpha': (-0.15825490221742736, -0.06710370293481921, -0.013694546022525383, -0.014478450150453508, -0.006695348822941588),
            'peak_alpha_freq': (-0.020008211673096066, -0.008483939982622339, -0.03871774853210325, -0.03665595241996544, -0.02618062508584767),
            'alpha_envelope_cv': (0.1510383513848396, 0.0640437201064916, 0.13495052054795506, 0.12818036104361935, 0.11019233502963237),
            'sensorimotor_beta': (-0.05898625527170186, -0.02501152315364933, -0.008834880299150224, -0.014782104590831928, -0.0068781757645658735),
            'theta_cz': (-0.07064037931785987, -0.02995313865497818, 0.1215796519553815, 0.11650213042248943, 0.10629369687459922),
            'midline_theta': (0.06585291599890229, 0.027923144564019176, 0.09526255223008474, 0.09282867996954572, 0.09227560446896668),
            'gamma_cz': (0.05247812777157502, 0.02225192804277923, 0.02807205602172467, 0.025074794479586424, 0.006133530324446494),
            'plv_theta': (-0.008994420730690482, -0.003813840382358585, 0.03817113735147689, 0.036015590812902946, 0.013859672969960261),
            'plv_alpha': (-0.005095556157711444, -0.002160632510612385, -0.01693392942673279, -0.018232618257234635, -0.013944592833704302),
            'plv_beta': (-0.010270514080639193, -0.00435493318815621, -0.011725961190074526, -0.01278699062785082, -0.009528909565554971),
            'spectral_entropy': (0.05717890125343199, 0.024245163657414543, -0.1771808422775698, -0.1743244268945284, -0.16601445300564632),
            'response_variability': (0.7462761808946278, 0.3164381921090962, 0.292503817289453, 0.2894758721908252, 0.28290989019626406),
        },
    },
}


def ridge_numeric(d, columns):
    for col in columns:
        source = d[col]
        parsed = pd.to_numeric(source, errors="coerce")
        if (source.notna() & ~np.isfinite(parsed)).any():
            raise ValueError(f"Column {col} contains a nonnumeric or infinite value.")
        d[col] = parsed


def ridge_require(d, columns):
    missing = set(columns).difference(d.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")


def ridge_source_data(args):
    d = pd.read_csv(args.input, dtype={name: str for name in
                    ["participant", "global_subject", "task", "window_id", "baseline_group"]},
                    keep_default_na=False, na_values=[""])
    if d.empty:
        raise ValueError("Input CSV has no rows.")
    if args.input_format == "stage18":
        ridge_require(d, ["global_subject", *RIDGE_Z_COLUMNS])
        d = d.rename(columns={"global_subject": "participant"})
        if "level" not in d and "laser_power" in d:
            d["level"] = d["laser_power"]
        if "task" not in d:
            d["task"] = "stage18_input"
        if "window_id" not in d:
            d["window_id"] = np.arange(1, len(d) + 1)
        ridge_numeric(d, RIDGE_Z_COLUMNS)
    else:
        ridge_require(d, ["participant", "window_id", "task", "kind", "baseline_group",
                    "qc_reason", "max_abs_uv", *RIDGE_FEATURES])
        if not d.kind.isin(["baseline", "task"]).all() or d.baseline_group.isna().any():
            raise ValueError("Expected baseline and task rows with explicit baseline groups.")
        if not d.qc_reason.isin(["kept", "amplitude", "bad_annotation", "outside_recording", "invalid_signal"]).all():
            raise ValueError("Unknown window QC reason.")
        ridge_numeric(d, ["max_abs_uv", *RIDGE_FEATURES])
        if d.max_abs_uv.dropna().lt(0).any():
            raise ValueError("max_abs_uv must be nonnegative.")
    ridge_require(d, ["participant", "window_id", "task"])
    identifiers = d[["participant", "window_id", "task"]]
    if identifiers.isna().any().any() or identifiers.astype(str).apply(lambda x: x.str.strip().eq("")).any().any():
        raise ValueError("Participant, task and window identifiers must be present.")
    if d.duplicated(["task", "participant", "window_id"]).any():
        raise ValueError("Duplicate task, participant and window ID.")
    if not {"rating", "level"}.intersection(d):
        raise ValueError("Include a rating or administered level column.")
    for name in ("rating", "level"):
        if name not in d:
            d[name] = np.nan
    ridge_numeric(d, ["rating", "level"])
    if args.rating_max is not None and not d.rating.dropna().between(0, args.rating_max).all():
        raise ValueError("Ratings fall outside the declared 0-to-maximum VAS range.")
    return d


def ridge_normalized(d, threshold, minimum):
    kept = d.loc[d.qc_reason.isin(["kept", "amplitude"]) & d.max_abs_uv.le(threshold)]
    keys = ["participant", "baseline_group"]
    base = kept.loc[kept.kind.eq("baseline")].groupby(keys)[RIDGE_FEATURES]
    task = kept.loc[kept.kind.eq("task")].copy()
    index = pd.MultiIndex.from_frame(task[keys])
    center = base.mean().reindex(index).set_axis(task.index)
    sd = base.std().where(base.count().ge(minimum)).reindex(index).set_axis(task.index)
    z = (task[RIDGE_FEATURES] - center) / sd.where(sd.gt(0))
    return task.join(z.set_axis(RIDGE_Z_COLUMNS, axis=1))


def ridge_design(x, center, scale):
    return np.divide(x - center, scale, out=np.zeros_like(x), where=np.isfinite(x) & (scale > 0))


def ridge_fit(x, y):
    frame = pd.DataFrame(x)
    center = frame.mean().to_numpy()
    scale = frame.std().fillna(0).to_numpy()
    model = Ridge(alpha=1.0).fit(ridge_design(x, center, scale), y)
    return center, scale, model


def ridge_corr(x, y, kind):
    valid = np.isfinite(x) & np.isfinite(y)
    a, b = x[valid], y[valid]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(kind(a, b).statistic)


def ridge_agreement(local, prior):
    if not np.isfinite([local, prior]).all() or local == 0 or prior == 0:
        return "undefined"
    return "same" if np.sign(local) == np.sign(prior) else "opposite"


def ridge_intervals(estimate, index):
    values = np.asarray(estimate)[:, index]
    valid = values[np.isfinite(values)]
    if len(valid) < 20:
        return np.nan, np.nan, len(valid)
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return lo, hi, len(valid)


def ridge_bootstrap(x, y, groups, n_draws):
    """Resample participants and recompute scaling as well as ridge weights."""
    result = np.full((n_draws, x.shape[1]), np.nan)
    rng = np.random.default_rng(1829)
    if len(groups) < 3:
        return result
    for i in range(n_draws):
        indices = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        sample_y = y[indices]
        if np.ptp(sample_y) == 0:
            continue
        _, sd, model = ridge_fit(x[indices], sample_y)
        valid = sd > 0
        result[i, valid] = model.coef_[valid] / sample_y.std(ddof=1)
    return result


def ridge_grouped_validation(x, y, participants, meta):
    oof = np.full(len(y), np.nan)
    folds = np.full(len(y), np.nan)
    metrics = []
    n_groups = len(np.unique(participants))
    if n_groups < 3:
        return oof, folds, [dict(meta, status="at_least_3_participants_required")]
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=min(5, n_groups)).split(x, y, participants), 1):
        row = dict(meta, fold=fold, n_test=len(te), n_test_participants=len(np.unique(participants[te])))
        if np.ptp(y[tr]) == 0:
            metrics.append(dict(row, status="constant_training_target"))
            continue
        center, scale, model = ridge_fit(x[tr], y[tr])
        test = np.isfinite(x[te][:, scale > 0]).any(axis=1)
        scored = te[test]
        if not len(scored):
            metrics.append(dict(row, status="no_usable_test_predictors"))
            continue
        pred = model.predict(ridge_design(x[scored], center, scale))
        oof[scored], folds[scored] = pred, fold
        metrics.append(dict(row, status="ok", n_scored=len(scored),
                            pearson_r=ridge_corr(pred, y[scored], stats.pearsonr),
                            spearman_rho=ridge_corr(pred, y[scored], stats.spearmanr),
                            mae=np.mean(np.abs(pred - y[scored])),
                            training_mean_mae=np.mean(np.abs(y[scored] - y[tr].mean()))))
    return oof, folds, metrics


def ridge_analyze(d, target, meta, args):
    d = d.loc[d[target].notna() & d[RIDGE_Z_COLUMNS].notna().any(axis=1)]
    people = d.participant.to_numpy()
    x, y = d[RIDGE_Z_COLUMNS].to_numpy(dtype=float), d[target].to_numpy(dtype=float)
    ref = RIDGE_REFERENCE["rating" if target == "rating" else "dose"]
    meta = dict(meta, n_trials=len(y), n_participants=d.participant.nunique(),
                reference_n_trials=ref["n_trials"], reference_n_participants=ref["n_subjects"])
    if len(y) < 3 or np.ptp(y) == 0:
        return [], [], pd.DataFrame(), dict(meta, status="insufficient_labeled_windows_or_target_variation")

    center, scale, model = ridge_fit(x, y)
    if not (scale > 0).any():
        return [], [], pd.DataFrame(), dict(meta, status="no_varying_predictor")
    design_matrix = ridge_design(x, center, scale)
    raw = design_matrix @ model.coef_
    target_sd = y.std(ddof=1)
    groups = list(d.reset_index(drop=True).groupby("participant", sort=False).indices.values())
    draws = ridge_bootstrap(x, y, groups, args.bootstrap)
    rows = []
    for i, feature in enumerate(RIDGE_FEATURES):
        ref_beta, ref_standardized, ref_pearson, ref_spearman, ref_within = ref["features"][feature]
        beta = model.coef_[i] if scale[i] > 0 else np.nan
        standardized = beta / target_sd
        pearson = ridge_corr(x[:, i], y, stats.pearsonr)
        spearman = ridge_corr(x[:, i], y, stats.spearmanr)
        per_person = np.array([ridge_corr(x[g, i], y[g], stats.spearmanr) for g in groups])
        per_person = per_person[np.isfinite(per_person)]
        within = per_person.mean() if len(per_person) else np.nan
        low, high, n_boot = ridge_intervals(draws, i)
        within_low, within_high = np.nan, np.nan
        if len(per_person) >= 3 and args.bootstrap:
            rng = np.random.default_rng(1830)
            sampled = per_person[rng.integers(len(per_person), size=(args.bootstrap, len(per_person)))]
            within_low, within_high = np.quantile(sampled.mean(axis=1), [0.025, 0.975])
        local_0_10 = beta * (10 / args.rating_max) if target == "rating" and args.rating_max is not None else np.nan
        rows.append(dict(meta, feature=feature, predictor_n_finite=int(np.isfinite(x[:, i]).sum()),
                         predictor_mean=center[i], predictor_sd=scale[i],
                         ridge_beta_target_units=beta, ridge_beta_in_target_sd=standardized,
                         beta_ci_low_in_target_sd=low, beta_ci_high_in_target_sd=high,
                         beta_bootstrap_draws=n_boot, ridge_beta_rating_0_10=local_0_10,
                         reference_ridge_beta_target_units=ref_beta,
                         reference_ridge_beta_in_target_sd=ref_standardized,
                         delta_beta_in_target_sd=standardized - ref_standardized,
                         delta_beta_rating_0_10=local_0_10 - ref_beta,
                         beta_sign_agreement=ridge_agreement(standardized, ref_standardized),
                         pearson_r=pearson, reference_pearson_r=ref_pearson,
                         delta_pearson_r=pearson - ref_pearson, pearson_sign_agreement=ridge_agreement(pearson, ref_pearson),
                         spearman_rho=spearman, reference_spearman_rho=ref_spearman,
                         delta_spearman_rho=spearman - ref_spearman,
                         spearman_sign_agreement=ridge_agreement(spearman, ref_spearman),
                         within_mean_spearman_rho=within, within_spearman_ci_low=within_low,
                         within_spearman_ci_high=within_high, reference_within_mean_spearman_rho=ref_within,
                         delta_within_mean_spearman_rho=within - ref_within,
                         within_spearman_sign_agreement=ridge_agreement(within, ref_within),
                         n_within_participants=len(per_person)))
    oof, folds, cv = ridge_grouped_validation(x, y, people, meta)
    raw_sd = raw.std(ddof=1)
    scores = d[["participant", "task", "window_id"]].assign(
        target=target, qc=meta["qc"], label=y, weighted_sum=raw,
        full_fit_prediction=raw + model.intercept_,
        full_fit_score_50_10=50 + 10 * (raw - raw.mean()) / raw_sd if raw_sd > 0 else np.nan,
        held_out_prediction=oof, held_out_fold=folds)
    return rows, cv, scores, dict(meta, status="ok", alpha=1.0, target_sd=target_sd,
                                  target_mean=y.mean(), ridge_intercept=model.intercept_,
                                  weighted_sum_mean=raw.mean(), weighted_sum_sd=raw_sd,
                                  held_out_pearson_r=ridge_corr(oof, y, stats.pearsonr),
                                  held_out_spearman_rho=ridge_corr(oof, y, stats.spearmanr))


def ridge_save(path, rows, fallback):
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=fallback)
    frame.to_csv(path, index=False, float_format="%.17g")


def ridge_main(argv=None):
    parser = argparse.ArgumentParser(description=RIDGE_DOC.split("\n\n", 1)[0],
                                     epilog=RIDGE_DOC.split("\n\n", 1)[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--input-format", choices=["lab", "stage18"], default="lab")
    parser.add_argument("--target", choices=["all", "rating", "level"], default="all")
    parser.add_argument("--amplitude-uv", type=float)
    parser.add_argument("--strict-amplitude-uv", type=float)
    parser.add_argument("--minimum-baseline", type=int)
    parser.add_argument("--rating-max", type=float)
    parser.add_argument("--bootstrap", type=int, default=499, help="Participant resamples. Use 0 to skip.")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a new output directory.")
    if (0 < args.bootstrap < 100 or args.bootstrap < 0
            or args.rating_max is not None and (not np.isfinite(args.rating_max) or args.rating_max <= 0)):
        parser.error("Use 0 or at least 100 bootstrap draws and a positive finite rating maximum.")

    source = ridge_source_data(args)
    source_meta = {}
    if args.input_format == "lab":
        metadata_path = args.input.with_name("run_metadata.json")
        if metadata_path.is_file():
            source_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        primary = args.amplitude_uv if args.amplitude_uv is not None else source_meta.get("amplitude_uv", 150)
        strict = args.strict_amplitude_uv if args.strict_amplitude_uv is not None else source_meta.get("strict_amplitude_uv", 100)
        minimum = args.minimum_baseline if args.minimum_baseline is not None else source_meta.get("minimum_baseline", 5)
        if not np.isfinite([primary, strict]).all() or not 0 < strict <= primary or minimum < 2:
            parser.error("Use 0 < strict threshold ≤ primary threshold and a baseline minimum of at least 2.")
        analyses = [(name, cutoff, ridge_normalized(source, cutoff, minimum))
                    for name, cutoff in [("primary", primary), ("strict", strict)]]
        planned = source.loc[source.kind.eq("task")]
    else:
        if any(value is not None for value in (args.amplitude_uv, args.strict_amplitude_uv, args.minimum_baseline)):
            parser.error("Stage 18 input uses its supplied feature values and upstream QC.")
        minimum = None
        analyses = [("upstream", None, source)]
        planned = source
    targets = ["rating", "level"] if args.target == "all" else [args.target]
    results, cv, scores, summaries = [], [], [], []
    with threadpool_limits(limits=2):
        for qc, cutoff, d in analyses:
            for task, scheduled in planned.groupby("task"):
                for target in targets:
                    if not scheduled[target].notna().any():
                        continue
                    subset = d.loc[d.task.eq(task)]
                    meta = dict(task=task, qc=qc, amplitude_uv=cutoff, target=target,
                                n_scheduled_labeled=int(scheduled[target].notna().sum()))
                    rows, folds, trial_scores, summary = ridge_analyze(subset, target, meta, args)
                    results.extend(rows)
                    cv.extend(folds)
                    if len(trial_scores):
                        scores.append(trial_scores)
                    summaries.append(summary)
                    print(f"{task} / {qc} / {target}: {summary['status']} ({summary['n_trials']} windows)", flush=True)
    if not summaries:
        raise ValueError("No task windows have labels for the selected target.")
    args.out.mkdir(parents=True, exist_ok=False)
    ridge_save(args.out / "feature_comparison.csv", results, ["task", "qc", "target", "feature"])
    ridge_save(args.out / "fit_summary.csv", summaries, ["task", "qc", "target", "status"])
    ridge_save(args.out / "held_out_cv.csv", cv, ["task", "qc", "target", "fold", "status"])
    all_scores = pd.concat(scores, ignore_index=True) if scores else []
    ridge_save(args.out / "trial_scores.csv", all_scores, ["participant", "task", "window_id", "target", "qc"])
    metadata = {
        "input_format": args.input_format,
        "window_seconds": source_meta.get("window_seconds"),
        "minimum_baseline": minimum,
        "rating_max": args.rating_max,
        "bootstrap_draws": args.bootstrap,
        "feature_panel": RIDGE_FEATURES,
        "historical_inputs": {"rating": "stage18_nrs_scored_trials.csv",
                              "dose": "stage18_scored_trials.csv"},
        "method": "Ridge alpha=1 with sample-SD predictor scaling and training-mean imputation.",
        "interpretation": [
            "Positive feature correlation means the feature moves up with the label in a marginal comparison. Ridge coefficients describe the feature's direction conditional on the other predictors.",
            "Historical coefficients were refit on the shared 12-feature panel. Frontal asymmetry and N2–P2 were omitted because the lab extraction uses different frontal electrodes and sustained windows.",
            "Historical features used paired baseline and response windows around discrete laser events. Lab features use sustained EEG windows and a matched resting-baseline group. Spectral estimators and window duration can also differ.",
            "Compare coefficient signs and target-SD magnitudes as descriptive transfer checks. The difference columns subtract historical point estimates. Bootstrap intervals describe the local estimates only.",
            "Historical dose coefficients use the original laser labels. Local dose coefficients use the lab's administered levels. Rating coefficients on the common 0–10 scale require declaring the lab VAS maximum.",
            "Held-out metrics use participant-grouped folds. Full-fit trial scores and weights are for reproduction and inspection.",
        ],
    }
    (args.out / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Open {args.out / 'feature_comparison.csv'}", flush=True)


# ============================================================================
# 3. Nurovo variance study
# ============================================================================

FS = EXPECTED_SFREQ


GREY, BLUE, ORANGE, PURPLE = "#898781", "#2a78d6", "#eb6834", "#7a3b8f"


LOG_FEATURES = list(POSITIVE_FEATURES)


FEATURES = list(FEATURES)


SCORES = ["score_frozen_rating", "score_frozen_dose"]


PRIMARY = ["sensorimotor_alpha", "sensorimotor_beta", "theta_cz", "midline_theta", "gamma_cz",
           "alpha_power_abs", "beta_power_abs", "response_variability", "spectral_entropy",
           "alpha_envelope_cv"]


LABELS = {
    "sensorimotor_alpha": "Sensorimotor alpha (log)", "sensorimotor_beta": "Sensorimotor beta (log)",
    "theta_cz": "Cz theta (log)", "midline_theta": "Fz theta (log)", "gamma_cz": "Cz gamma (log)",
    "alpha_power_abs": "Cz alpha power (log)", "beta_power_abs": "Cz beta power (log)",
    "response_variability": "Cz signal SD (log)", "spectral_entropy": "Spectral entropy",
    "alpha_envelope_cv": "Alpha envelope CV",
    "score_frozen_rating": "Nurovo score, historical NRS weights",
    "score_frozen_dose": "Nurovo score, historical laser weights",
}


TASK_LABELS = {"rest": "Rest", "bp_cuff": "BP cuff", "tens": "TENS", "cold_pressor": "Cold pressor"}


NRS_BINS = [-0.001, 3, 7, 10]


NRS_BIN_LABELS = ["0–3", ">3–7", ">7–10"]


# Published Nurovo results to compare against (within / between ratios, higher over lower).
REFERENCE_RESULTS = [
    dict(study="Laser, shared doses (Munich, Nickel)", analogue="none (dose)", metric="Nurovo score",
         between="3.4–32.9", within="1.45–1.58", lo=1.45, hi=1.58, band="laser"),
    dict(study="Laser, Li et al. 3.75 vs 3.25 J", analogue="none (dose)", metric="Low-frequency LEP power",
         between="1.85", within="1.87", lo=1.87, hi=1.87, band="laser"),
    dict(study="Laser, Zhao within-person cohort", analogue="none (dose)", metric="Nurovo score",
         between="22.6", within="1.78", lo=1.78, hi=1.78, band="laser"),
    dict(study="Laser, calibrated levels (bsv86)", analogue="higher_vs_lower_rated", metric="Nurovo score",
         between="1.24 (ns)", within="1.03 (ns)", lo=1.03, hi=1.03, band=None),
    dict(study="Contact heat, calibrated (Coll)", analogue="higher_vs_lower_rated", metric="Nurovo score",
         between="1.76 (ns)", within="0.94 (ns)", lo=0.94, hi=0.94, band=None),
    dict(study="Fixed 52°C heat, rated 5–10 vs 0–3", analogue="higher_vs_lower_rated",
         metric="Cz alpha / beta / gamma", between="1.28–1.48 (ns)", within="1.70–1.96",
         lo=1.70, hi=1.96, band="same_stimulus"),
    dict(study="Fixed 52°C heat vs between-trial baseline", analogue="stimulus_vs_rest",
         metric="Cz beta / gamma", between="ns", within="1.48 / 1.30", lo=1.30, hi=1.48, band="stimulus"),
    dict(study="Chronic pain rest, higher vs lower NRS visit", analogue="higher_vs_lower_rated",
         metric="Sensorimotor alpha / beta", between="1.13–1.19 (ns)", within="0.66–0.68",
         lo=0.66, hi=0.68, band="chronic"),
]


REF_BANDS = {"laser": ("Laser dose, within-person", "#2a78d6"),
         "same_stimulus": ("Same heat, higher rating", "#eb6834"),
         "stimulus": ("Heat vs between-trial rest", "#3a9e6f"),
         "chronic": ("Chronic pain, higher visit", "#7a3b8f")}


def prepare(d, ratings, limit, min_baseline=5, levels=None):
    """Kept windows with log-scaled features, baseline z features and frozen scores."""
    keep = d.qc_reason.isin(["kept", "amplitude"]) & pd.to_numeric(d.max_abs_uv, errors="coerce").le(limit)
    x = d.loc[keep].drop(columns=["rating", "level"], errors="ignore").copy()
    for f in LOG_FEATURES:
        x[f] = np.log10(x[f].where(x[f] > 0))
    keys = ["participant", "baseline_group"]
    base = x[x.kind.eq("baseline")].groupby(keys)[FEATURES]
    center, scale = base.mean(), base.std().where(base.count().ge(min_baseline))
    idx = pd.MultiIndex.from_frame(x[keys])
    sd = scale.reindex(idx).set_axis(x.index)
    z = (x[FEATURES] - center.reindex(idx).set_axis(x.index)) / sd.where(sd > 0)
    x = x.join(z.add_suffix("_z"))
    task = x.kind.eq("task")
    for target in ("rating", "dose"):
        weights = pd.Series({f + "_z": RIDGE_REFERENCE[target]["features"][f][1] for f in RIDGE_FEATURES})
        cols = list(weights.index)
        c, s = x.loc[task, cols].mean(), x.loc[task, cols].std()
        standardized = (x[cols] - c) / s.where(s > 0)
        enough = standardized.notna().sum(axis=1) >= len(cols) / 2
        x["score_frozen_" + target] = (standardized.fillna(0) * weights).sum(axis=1).where(enough)
    if "trial_fraction" not in x or x.loc[task, "trial_fraction"].isna().any():
        order = x[task].groupby(["participant", "task"]).stop_sample.rank(method="first")
        size = x[task].groupby(["participant", "task"]).stop_sample.transform("size")
        x.loc[task, "trial_fraction"] = ((order - 1) / (size - 1).where(size > 1)).fillna(0)
    rated = ratings.set_index(["participant", "task"]).rating
    x["rating"] = pd.MultiIndex.from_frame(x[["participant", "task"]]).map(rated.to_dict().get).astype(float)
    x.loc[~task, "rating"] = np.nan
    x["level"] = np.nan
    if levels is not None:
        for row in levels.itertuples():
            m = (task & x.participant.eq(row.participant) & x.task.eq(row.task)
                 & x.start_sample.ge(round(row.start_s * FS)) & x.stop_sample.le(round(row.end_s * FS)))
            x.loc[m, "level"] = float(row.level)
    return x


def task_order(x, ratings):
    """Tasks ordered by group-mean NRS (lowest first)."""
    tasks = [t for t in x.loc[x.kind.eq("task"), "task"].unique()]
    means = ratings.groupby("task").rating.mean()
    return sorted(tasks, key=lambda t: (means.get(t, np.inf), t))


def paired(x, col, low, high, min_windows, min_people, n_boot, seed=2401):
    """Between- and within-person variance ratio, high over low, on paired participants."""
    lo = x.loc[low].groupby("participant")[col].agg(["mean", "var", "count"])
    hi = x.loc[high].groupby("participant")[col].agg(["mean", "var", "count"])
    j = lo.join(hi, lsuffix="_lo", rsuffix="_hi", how="inner")
    j = j[(j.count_lo >= min_windows) & (j.count_hi >= min_windows)].dropna(subset=["mean_lo", "mean_hi"])
    n = len(j)
    row = dict(n_people=n, n_windows=int(j.count_lo.sum() + j.count_hi.sum()) if n else 0)
    if n < 2:
        return dict(row, status="too_few_people")
    m_lo, m_hi = j.mean_lo.to_numpy(), j.mean_hi.to_numpy()
    spread_lo, spread_hi = m_lo.var(ddof=1), m_hi.var(ddof=1)
    pooled = np.sqrt((j.var_lo + j.var_hi) / 2)
    row.update(mean_low=m_lo.mean(), mean_high=m_hi.mean(),
               median_standardized_difference=float(np.median((m_hi - m_lo) / pooled.where(pooled > 0))),
               between_var_low=spread_lo, between_var_high=spread_hi,
               between_ratio=spread_hi / spread_lo if spread_lo > 1e-12 else np.nan)
    valid = (j.var_lo > 0) & (j.var_hi > 0)
    logr = np.log(j.var_hi[valid] / j.var_lo[valid]).to_numpy()
    if len(logr):
        row.update(within_ratio=float(np.exp(logr.mean())), fraction_within_increasing=float((logr > 0).mean()),
                   within_n=len(logr))
    dev_lo, dev_hi = np.abs(m_lo - np.median(m_lo)), np.abs(m_hi - np.median(m_hi))
    row["status"] = "ok" if n >= min_people else "point_estimate_only"
    if n >= min_people:
        rng = np.random.default_rng(seed)
        draw = rng.integers(n, size=(n_boot, n))
        b_lo, b_hi = m_lo[draw].var(axis=1, ddof=1), m_hi[draw].var(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(b_lo > 1e-12, b_hi / b_lo, np.nan)
        row["between_ci_low"], row["between_ci_high"] = confidence(ratio)
        row["between_p"] = t_pvalue(dev_hi - dev_lo)
        if len(logr) >= min_people:
            wd = rng.integers(len(logr), size=(n_boot, len(logr)))
            row["within_ci_low"], row["within_ci_high"] = confidence(np.exp(logr[wd].mean(axis=1)))
            row["within_p"] = t_pvalue(logr)
            if np.ptp(logr) > 0:
                row["within_wilcoxon_p"] = float(stats.wilcoxon(logr).pvalue)
            row["within_detectable_ratio_80pct"] = float(np.exp(2.8 * logr.std(ddof=1) / np.sqrt(len(logr))))
    return row


def first_n(x, masks, n_by_person):
    """Restrict each mask to the person's first N windows (time order)."""
    out = []
    for m in masks:
        rank = x.loc[m].groupby("participant").stop_sample.rank(method="first")
        limit = x.loc[m, "participant"].map(n_by_person)
        keep = pd.Series(False, index=x.index)
        keep.loc[rank.index] = rank.le(limit)
        out.append(keep)
    return out


def rated_extremes(x, gap, min_windows):
    """Per participant: (lowest-rated task, highest-rated task); ties go to the task with more windows."""
    t = x[x.kind.eq("task") & x.rating.notna()]
    c = t.groupby(["participant", "task"]).agg(rating=("rating", "first"), n=("stop_sample", "size")).reset_index()
    c = c[c.n >= min_windows]
    low, high = {}, {}
    for pid, g in c.groupby("participant"):
        lo = g.sort_values(["rating", "n"], ascending=[True, False]).iloc[0]
        hi = g.sort_values(["rating", "n"], ascending=[False, False]).iloc[0]
        if hi.rating - lo.rating >= gap:
            low[pid], high[pid] = lo.task, hi.task
    return low, high


def contrasts(x, order, args, qc):
    rows = []
    raw_cols, z_cols = FEATURES, [f + "_z" for f in FEATURES]
    task = x.kind.eq("task")

    def add(meta, low, high, cols, names):
        for col, name in zip(cols, names):
            res = paired(x, col, low, high, args.min_windows, args.min_people, args.bootstrap)
            rows.append(dict(meta, qc=qc, metric=name, **res))

    rest = x.kind.eq("baseline")
    for t in order:
        tm = task & x.task.eq(t)
        groups = x.loc[tm].groupby("participant").baseline_group.agg(lambda s: s.mode().iloc[0])
        low = rest & x.baseline_group.eq(x.participant.map(groups))
        add(dict(contrast="stimulus_vs_rest", task=t, variant="raw_features", low_label="rest", high_label=t),
            low, tm, raw_cols + SCORES, FEATURES + SCORES)
    for gap in (1, 2):
        lo_t, hi_t = rated_extremes(x, gap, args.min_windows)
        low = task & x.task.eq(x.participant.map(lo_t))
        high = task & x.task.eq(x.participant.map(hi_t))
        meta = dict(contrast="higher_vs_lower_rated", task="within_person_pair", min_nrs_gap=gap,
                    low_label="lowest-rated task", high_label="highest-rated task")
        add(dict(meta, variant="all_windows"), low, high, z_cols + SCORES, FEATURES + SCORES)
        if gap == 1:
            n_lo = x.loc[low].groupby("participant").size()
            n_hi = x.loc[high].groupby("participant").size()
            n = pd.concat([n_lo, n_hi], axis=1).min(axis=1)
            el, eh = first_n(x, [low, high], n)
            add(dict(meta, variant="equal_window_count"), el, eh, z_cols + SCORES, FEATURES + SCORES)
    for t in order:
        tm = task & x.task.eq(t)
        add(dict(contrast="late_vs_early_third", task=t, variant="exploratory", low_label="first third",
                 high_label="last third"),
            tm & x.trial_fraction.le(1 / 3), tm & x.trial_fraction.ge(2 / 3), z_cols + SCORES, FEATURES + SCORES)
    if x.level.notna().any():
        for t, g in x[task & x.level.notna()].groupby("task"):
            per = g.groupby("participant")["level"].agg(["min", "max"])
            per = per[per["max"] > per["min"]]
            tm = task & x.task.eq(t)
            low = tm & x.level.eq(x.participant.map(per["min"]))
            high = tm & x.level.eq(x.participant.map(per["max"]))
            add(dict(contrast="highest_vs_lowest_level", task=t, variant="administered_level",
                     low_label="lowest level", high_label="highest level"),
                low, high, z_cols + SCORES, FEATURES + SCORES)
    frame = pd.DataFrame(rows)
    frame["min_nrs_gap"] = frame.get("min_nrs_gap", pd.Series(0, index=frame.index)).fillna(0).astype(int)
    group = ["contrast", "task", "variant", "qc", "min_nrs_gap"]
    for col in ["between_p", "within_p", "within_wilcoxon_p"]:
        if col not in frame:
            frame[col] = np.nan
    return add_fdr(frame, ["between_p", "within_p", "within_wilcoxon_p"], group)


def person_table(x, min_windows):
    t = x[x.kind.eq("task") & x.rating.notna()]
    g = t.groupby(["participant", "task"])
    out = g.size().rename("n_windows").to_frame()
    out["rating"] = g.rating.first()
    means = g[[f + "_z" for f in FEATURES] + SCORES].mean()
    means.columns = [c.removesuffix("_z") + "__mean" for c in means.columns]
    var = g[FEATURES + SCORES].var()
    logvar = np.log(var.where(var > 0))
    logvar.columns = [c + "__logvar" for c in logvar.columns]
    out = out.join(means).join(logvar).reset_index()
    return out[out.n_windows >= min_windows]


def fit_mixed(df, formula):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = mixedlm(formula, df, groups=df.participant).fit(reml=True, method=["lbfgs", "powell"], disp=False)
    if not np.isfinite(fit.llf):
        raise ValueError("non-finite likelihood")
    return fit, " | ".join(dict.fromkeys(str(w.message)[:80] for w in caught))


def nrs_models(pt, min_people):
    """Within-condition log variance and condition mean vs NRS, within- vs between-person."""
    rows = []
    for metric in FEATURES + SCORES:
        for outcome in ("logvar", "mean"):
            col = f"{metric}__{outcome}"
            df = pt[["participant", "task", "rating", col]].dropna().rename(columns={col: "y"})
            df["nrs_between"] = df.groupby("participant").rating.transform("mean")
            df["nrs_within"] = df.rating - df.nrs_between
            varying = df.groupby("participant").rating.nunique().gt(1)
            df = df[df.participant.map(varying)]
            n = df.participant.nunique()
            for adjust, formula in (("task_adjusted", "y ~ C(task) + nrs_within + nrs_between"),
                                    ("unadjusted", "y ~ nrs_within + nrs_between")):
                row = dict(metric=metric, outcome=outcome, model=adjust, n_people=n, n_conditions=len(df))
                if n < min_people or df.y.std() == 0:
                    rows.append(dict(row, status="insufficient_data"))
                    continue
                try:
                    fit, note = fit_mixed(df, formula)
                    row["method"] = "mixed_random_intercept"
                except Exception as error:  # singular fits are common with few people; fall back
                    try:
                        codes = df.participant.astype("category").cat.codes
                        fit = smf.ols(formula, df).fit(cov_type="cluster", cov_kwds={"groups": codes})
                        fit.converged = True
                        note = "mixed model failed (" + str(error)[:60] + "); OLS with participant-clustered SE"
                        row["method"] = "ols_cluster_robust"
                    except Exception as error2:
                        rows.append(dict(row, status="fit_failed", note=str(error2)[:120]))
                        continue
                ci = fit.conf_int()
                for term in ("nrs_within", "nrs_between"):
                    b, lo, hi = fit.params[term], ci.loc[term, 0], ci.loc[term, 1]
                    row.update({f"{term}_beta": b, f"{term}_ci_low": lo, f"{term}_ci_high": hi,
                                f"{term}_p": fit.pvalues[term]})
                    if outcome == "logvar":
                        row.update({f"{term}_variance_multiplier_per_nrs": np.exp(b),
                                    f"{term}_multiplier_ci_low": np.exp(lo),
                                    f"{term}_multiplier_ci_high": np.exp(hi)})
                rows.append(dict(row, status="ok" if fit.converged else "not_converged", warnings=note))
    frame = pd.DataFrame(rows)
    for col in ("nrs_within_p", "nrs_between_p"):
        if col not in frame:
            frame[col] = np.nan
    return add_fdr(frame, ["nrs_within_p", "nrs_between_p"], ["outcome", "model"])


def between_by_task(pt, order, min_people):
    """Per task, across people: does spread (within and between) grow with NRS?"""
    rows, bins = [], []
    for t in order:
        g = pt[pt.task.eq(t)].copy()
        g["nrs_bin"] = pd.cut(g.rating, NRS_BINS, labels=NRS_BIN_LABELS)
        for metric in FEATURES + SCORES:
            m, lv = g[f"{metric}__mean"], g[f"{metric}__logvar"]
            ok = m.notna() & lv.notna()
            dev = (m - m[ok].median()).abs()
            row = dict(task=t, metric=metric, n_people=int(ok.sum()))
            if ok.sum() >= max(min_people, 3) and g.rating[ok].nunique() > 1:
                rho, p = stats.spearmanr(g.rating[ok], lv[ok])
                rho2, p2 = stats.spearmanr(g.rating[ok], dev[ok])
                row.update(rho_nrs_vs_within_logvar=rho, within_p=p, rho_nrs_vs_abs_deviation=rho2, between_p=p2)
            rows.append(row)
            for b, cell in g[ok].groupby("nrs_bin", observed=True):
                bins.append(dict(task=t, metric=metric, nrs_bin=b, n_people=len(cell),
                                 between_sd=cell[f"{metric}__mean"].std(),
                                 within_sd=float(np.sqrt(np.exp(cell[f"{metric}__logvar"]).mean()))))
    frame = pd.DataFrame(rows)
    for col in ("within_p", "between_p"):
        if col not in frame:
            frame[col] = np.nan
    return add_fdr(frame, ["within_p", "between_p"], ["task"]), pd.DataFrame(bins)


def nrs_variance(ratings, order, n_boot, min_people):
    """Spread of reported pain across people for each condition."""
    rows = []
    rt = ratings[ratings.task.isin(order)]
    for t in order:
        s = rt.loc[rt.task.eq(t), "rating"]
        rows.append(dict(task=t, n_people=len(s), mean=s.mean(), sd=s.std(), median=s.median(),
                         fraction_zero=(s == 0).mean(), fraction_ten=(s == 10).mean()))
    frame = pd.DataFrame(rows)
    wide = rt.pivot(index="participant", columns="task", values="rating")
    lo, hi = order[0], order[-1]
    summary = dict(lowest_mean_task=lo, highest_mean_task=hi)
    pair = wide[[lo, hi]].dropna() if lo != hi else pd.DataFrame()
    if len(pair) >= 2:
        summary["sd_ratio_high_over_low"] = pair[hi].std() / pair[lo].std() if pair[lo].std() > 0 else np.nan
        summary["n_paired"] = len(pair)
        if len(pair) >= min_people:
            rng = np.random.default_rng(2402)
            d = rng.integers(len(pair), size=(n_boot, len(pair)))
            a, b = pair[lo].to_numpy()[d].std(axis=1, ddof=1), pair[hi].to_numpy()[d].std(axis=1, ddof=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                summary["sd_ratio_ci_low"], summary["sd_ratio_ci_high"] = confidence(np.where(a > 0, b / a, np.nan))
    groups = [rt.loc[rt.task.eq(t), "rating"].to_numpy() for t in order]
    if len(groups) > 1 and all(len(g) > 1 for g in groups):
        summary["levene_p_descriptive"] = float(stats.levene(*groups, center="median").pvalue)
    within_sd = wide.std(axis=1)
    summary["median_within_person_sd_across_conditions"] = float(within_sd.median()) if len(within_sd) else np.nan
    return frame, summary


def spread_tables(x, pt, order, min_windows):
    rows = []
    conditions = ["rest"] + order
    for pos, cond in enumerate(conditions):
        m = x.kind.eq("baseline") if cond == "rest" else (x.kind.eq("task") & x.task.eq(cond))
        g = x.loc[m].groupby("participant")
        n = g.size()
        ok = n[n >= min_windows].index
        for metric in FEATURES + SCORES:
            means, var = g[metric].mean().loc[ok], g[metric].var().loc[ok]
            rows.append(dict(view="condition", x=pos, x_label=TASK_LABELS.get(cond, cond), metric=metric,
                             n_people=int(means.notna().sum()), between_sd=means.std(),
                             within_sd=float(np.sqrt(var.mean())) if var.notna().any() else np.nan))
    ranked = pt.copy()
    distinct = ranked.groupby("participant").rating.transform("nunique").eq(ranked.groupby("participant").rating.transform("size"))
    ranked = ranked[distinct & ranked.groupby("participant").rating.transform("size").ge(2)]
    ranked["rank"] = ranked.groupby("participant").rating.rank(method="first")
    ranked["rank"] = np.where(ranked["rank"].eq(1), 1, np.where(ranked["rank"].eq(ranked.groupby("participant").rating.transform("size")), 3, 2))
    for k, label in ((1, "Lowest-rated"), (2, "Middle"), (3, "Highest-rated")):
        cell = ranked[ranked["rank"].eq(k)]
        for metric in FEATURES + SCORES:
            rows.append(dict(view="nrs_rank", x=k - 1, x_label=label, metric=metric, n_people=len(cell),
                             between_sd=cell[f"{metric}__mean"].std(),
                             within_sd=float(np.sqrt(np.exp(cell[f"{metric}__logvar"]).mean())) if len(cell) else np.nan))
    binned = pt.assign(nrs_bin=pd.cut(pt.rating, NRS_BINS, labels=NRS_BIN_LABELS))
    for k, label in enumerate(NRS_BIN_LABELS):
        cell = binned[binned.nrs_bin.eq(label)]
        for metric in FEATURES + SCORES:
            rows.append(dict(view="nrs_bin", x=k, x_label=label, metric=metric, n_people=len(cell),
                             between_sd=cell[f"{metric}__mean"].std(),
                             within_sd=float(np.sqrt(np.exp(cell[f"{metric}__logvar"]).mean())) if len(cell) else np.nan))
    return pd.DataFrame(rows)


def style(ax):
    ax.set_facecolor("#fcfcfb")
    ax.grid(color="#e4e2dd", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbbb5")
    ax.tick_params(colors="#6b6a66")


def slope_stats(points):
    """Population slope, p and quadratic LRT from a random-intercept model; OLS fallback."""
    df = points[["participant", "x", "y"]].dropna()
    if df.x.nunique() < 2 or len(df) < 4:
        return np.nan, np.nan, np.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m0 = mixedlm("y ~ x", df, groups=df.participant).fit(reml=False, method=["lbfgs"], disp=False)
            p_nl = np.nan
            if df.x.nunique() >= 3:
                m1 = mixedlm("y ~ x + I(x**2)", df, groups=df.participant).fit(reml=False, method=["lbfgs"], disp=False)
                p_nl = stats.chi2.sf(max(0, 2 * (m1.llf - m0.llf)), 1)
        return m0.fe_params["x"], m0.pvalues["x"], p_nl
    except Exception:
        res = stats.linregress(df.x, df.y)
        return res.slope, res.pvalue, np.nan


def two_panel(points, person, title_name, xlabel, ylabel, path, xticks=None, bin_width=1.0):
    """Left: every observation, mean±SE per level, linear and quadratic fit. Right: one line per person."""
    pts = points.dropna(subset=["x", "y"])
    if pts.empty:
        return
    b, p, p_nl = slope_stats(pts)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    rng = np.random.default_rng(0)
    span = np.ptp(pts.x) or 1
    a1.scatter(pts.x + rng.uniform(-0.012, 0.012, len(pts)) * span, pts.y, s=6, color=GREY, alpha=0.3, lw=0)
    xb = (pts.x / bin_width).round() * bin_width
    agg = pts.groupby(xb).y.agg(["mean", "sem", "count"])
    grid = np.linspace(pts.x.min(), pts.x.max(), 100)
    if pts.x.nunique() >= 2:
        a1.plot(grid, np.polyval(np.polyfit(pts.x, pts.y, 1), grid), color=BLUE, lw=2, label="Linear fit")
    if pts.x.nunique() >= 3:
        a1.plot(grid, np.polyval(np.polyfit(pts.x, pts.y, 2), grid), color=ORANGE, lw=2, ls="--", label="Quadratic fit")
    a1.errorbar(agg.index, agg["mean"], yerr=agg["sem"].fillna(0), fmt="o", color=BLUE, ms=6, capsize=3,
                label="Mean ± SE per level", zorder=5)
    a1.set(xlabel=xlabel, ylabel=ylabel)
    a1.legend(frameon=False, fontsize=8, loc="best")
    per = person.dropna(subset=["x", "y"])
    for _, g in per.groupby("participant"):
        g = g.sort_values("x")
        a2.plot(g.x, g.y, color=GREY, alpha=0.45, lw=1, marker="o", ms=3)
    gm = per.assign(xb=(per.x / bin_width).round() * bin_width).groupby("xb").y.agg(["mean", "count"])
    gm = gm[gm["count"] >= 2]
    if len(gm):
        a2.plot(gm.index, gm["mean"], color=BLUE, lw=3, label="Group mean")
        a2.legend(frameon=False, fontsize=8, loc="upper left")
    a2.set(xlabel=xlabel, ylabel=ylabel)
    for ax in (a1, a2):
        style(ax)
        if xticks:
            ax.set_xticks(list(xticks), list(xticks.values()))
    nonlinear = "n/a" if not np.isfinite(p_nl) else ("yes" if p_nl < 0.05 else "no")
    fig.suptitle(f"{title_name} vs. {xlabel.split(' (')[0].lower()}  [β={b:.3g}, p={p:.2g}, nonlinear={nonlinear}]",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def fan_plot(spread, view, metrics, path, xlabel, title):
    s = spread[spread.view.eq(view)]
    if s.empty:
        return
    cols = 4
    rows = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.8 * rows), dpi=150, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, metric in zip(axes.flat, metrics):
        m = s[s.metric.eq(metric)].sort_values("x")
        ax.plot(m.x, m.between_sd, color=BLUE, lw=2, marker="o", label="Between-person SD")
        ax.plot(m.x, m.within_sd, color=ORANGE, lw=2, ls="--", marker="s", label="Within-person SD")
        ax.set_xticks(m.x, m.x_label, fontsize=7)
        ax.set_title(LABELS.get(metric, metric), fontsize=9)
        style(ax)
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{title}\n{xlabel}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def forest(rows, metrics, title, path, bands=()):
    rows = rows.set_index("metric").reindex(metrics)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(metrics) + 1.8), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    y = np.arange(len(metrics))[::-1]
    for key in bands:
        ref = [rr for rr in REFERENCE_RESULTS if rr["band"] == key]
        lo, hi = min(rr["lo"] for rr in ref), max(rr["hi"] for rr in ref)
        label, color = REF_BANDS[key]
        ax.axvspan(lo * 0.985, hi * 1.015, color=color, alpha=0.14, lw=0, label=f"Nurovo: {label}")
    for off, kind, color, face in ((0.13, "within", BLUE, BLUE), (-0.13, "between", ORANGE, "none")):
        est = rows[f"{kind}_ratio"].to_numpy(dtype=float)
        lo = rows.get(f"{kind}_ci_low", pd.Series(np.nan, index=rows.index)).to_numpy(dtype=float)
        hi = rows.get(f"{kind}_ci_high", pd.Series(np.nan, index=rows.index)).to_numpy(dtype=float)
        for yy, e, l, h in zip(y + off, est, lo, hi):
            if np.isfinite(l) and np.isfinite(h):
                ax.plot([max(l, 0.05), min(h, 40)], [yy, yy], color=color, lw=1.6)
        ok = np.isfinite(est)
        ax.scatter(np.clip(est[ok], 0.05, 40), (y + off)[ok], s=36, color=color, facecolors=face, lw=1.5,
                   zorder=4, label=f"{kind.capitalize()}-person ratio")
    ax.axvline(1, color="#14161a", lw=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda val, _: f"{val:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(y, [LABELS.get(m, m) for m in metrics], fontsize=8)
    ax.set_xlabel("Variance ratio, higher / lower (log scale, 95% participant bootstrap)")
    ax.set_title(title, fontsize=10)
    style(ax)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def nrs_plot(ratings, order, nrs_table, path):
    rt = ratings[ratings.task.isin(order)]
    pos = {t: i for i, t in enumerate(order)}
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    for _, g in rt.groupby("participant"):
        g = g.assign(p=g.task.map(pos)).sort_values("p")
        ax.plot(g.p, g.rating, color=GREY, alpha=0.45, lw=1, marker="o", ms=4)
    t = nrs_table.set_index("task").reindex(order)
    ax.errorbar(range(len(order)), t["mean"], yerr=t["sd"], color=BLUE, lw=3, capsize=5, marker="o", ms=8,
                label="Mean ± SD across people")
    ax.set_xticks(range(len(order)), [f"{TASK_LABELS.get(o, o)}\nSD {t.loc[o, 'sd']:.2f}" for o in order])
    ax.set(ylabel="Reported pain (NRS 0–10)", ylim=(-0.5, 10.5),
           title="Pain ratings by condition (ordered by mean pain)")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_plots(out, x, pt, order, spread, comps, ratings, nrs_table):
    metrics = PRIMARY + SCORES
    dirs = {k: out / "plots" / k for k in ("feature_vs_nrs", "feature_vs_condition", "variance_vs_nrs", "feature_vs_level")}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    task = x[x.kind.eq("task") & x.rating.notna()]
    conditions = ["rest"] + order
    cpos = {c: i for i, c in enumerate(conditions)}
    cond = x.assign(cx=np.where(x.kind.eq("baseline"), 0, x.task.map(cpos)))
    cond = cond[cond.cx.notna()]
    ticks = {i: TASK_LABELS.get(c, c) for i, c in enumerate(conditions)}
    for metric in metrics:
        name = LABELS.get(metric, metric)
        zc = metric if metric in SCORES else metric + "_z"
        pts = task[["participant", "rating", zc]].rename(columns={"rating": "x", zc: "y"})
        per = pt[["participant", "rating", f"{metric}__mean"]].rename(columns={"rating": "x", f"{metric}__mean": "y"})
        ylabel = "Score" if metric in SCORES else "Change from rest (baseline z)"
        two_panel(pts, per, name, "Reported pain (NRS 0–10)", ylabel, dirs["feature_vs_nrs"] / f"{metric}.png")
        pts = cond[["participant", "cx", metric]].rename(columns={"cx": "x", metric: "y"})
        per = pts.groupby(["participant", "x"]).y.mean().reset_index()
        two_panel(pts, per, name, "Condition (ordered by mean pain)", "Window value",
                  dirs["feature_vs_condition"] / f"{metric}.png", xticks=ticks)
        per = pt[["participant", "rating", f"{metric}__logvar"]].rename(columns={"rating": "x", f"{metric}__logvar": "y"})
        two_panel(per, per, f"{name}: within-condition variance", "Reported pain (NRS 0–10)",
                  "log variance across windows", dirs["variance_vs_nrs"] / f"{metric}.png")
        lv = task[task.level.notna()] if "level" in task else task.iloc[:0]
        if len(lv):
            pts = lv[["participant", "level", zc]].rename(columns={"level": "x", zc: "y"})
            per = pts.groupby(["participant", "x"]).y.mean().reset_index()
            two_panel(pts, per, name, "Administered level", ylabel, dirs["feature_vs_level"] / f"{metric}.png",
                      bin_width=float(np.median(np.diff(np.sort(lv.level.unique())))) if lv.level.nunique() > 1 else 1.0)
    fan_plot(spread, "condition", metrics, out / "plots" / "spread_by_condition.png",
             "Rest, then conditions ordered by mean pain", "How spread changes with stimulation (raw feature units)")
    fan_plot(spread, "nrs_rank", metrics, out / "plots" / "spread_by_nrs_rank.png",
             "Each person's conditions ranked by their own pain rating", "How spread changes with each person's pain")
    fan_plot(spread, "nrs_bin", metrics, out / "plots" / "spread_by_nrs_bin.png",
             "Conditions pooled and grouped by reported pain", "How spread changes with reported pain across people")
    prim = comps[comps.qc.eq("primary_150uv")]
    sel = prim[prim.contrast.eq("higher_vs_lower_rated") & prim.variant.eq("all_windows") & prim.min_nrs_gap.eq(1)]
    forest(sel, metrics, "Highest- vs lowest-rated condition, same person (NRS gap ≥ 1)",
           out / "plots" / "forest_higher_vs_lower_rated.png", bands=("same_stimulus", "laser", "chronic"))
    for t in order:
        sel = prim[prim.contrast.eq("stimulus_vs_rest") & prim.task.eq(t)]
        forest(sel, metrics, f"{TASK_LABELS.get(t, t)} vs rest, same person",
               out / "plots" / f"forest_{t}_vs_rest.png", bands=("stimulus",))
        sel = prim[prim.contrast.eq("late_vs_early_third") & prim.task.eq(t)]
        forest(sel, metrics, f"{TASK_LABELS.get(t, t)}: last vs first third (exploratory)",
               out / "plots" / f"forest_{t}_late_vs_early.png", bands=("laser",))
    nrs_plot(ratings, order, nrs_table, out / "plots" / "nrs_by_condition.png")


def fmt(row, kind):
    e = row.get(f"{kind}_ratio", np.nan)
    if not np.isfinite(e):
        return "–"
    lo, hi = row.get(f"{kind}_ci_low", np.nan), row.get(f"{kind}_ci_high", np.nan)
    q = row.get(f"{kind}_q", np.nan)
    text = f"{e:.2f}" + (f" ({lo:.2f}–{hi:.2f})" if np.isfinite(lo) else "")
    if np.isfinite(q):
        text += f", q={q:.2g}"
        if q < 0.05:
            text = f"**{text}**"
    return text


def headline(comps, models, order):
    prim = comps[comps.qc.eq("primary_150uv")]
    lines = ["| Metric | Highest vs lowest rated: between | Highest vs lowest rated: within | "
             + " | ".join(f"{TASK_LABELS.get(t, t)} vs rest: within" for t in order)
             + " | Within-person variance × per NRS point (task-adjusted) |",
             "|---" * (4 + len(order)) + "|"]
    hv = prim[prim.contrast.eq("higher_vs_lower_rated") & prim.variant.eq("all_windows") & prim.min_nrs_gap.eq(1)].set_index("metric")
    mm = models[models.outcome.eq("logvar") & models.model.eq("task_adjusted")].set_index("metric")
    for metric in PRIMARY + SCORES:
        cells = [LABELS.get(metric, metric)]
        row = hv.loc[metric].to_dict() if metric in hv.index else {}
        cells += [fmt(row, "between"), fmt(row, "within")]
        for t in order:
            sr = prim[prim.contrast.eq("stimulus_vs_rest") & prim.task.eq(t) & prim.metric.eq(metric)]
            cells.append(fmt(sr.iloc[0].to_dict(), "within") if len(sr) else "–")
        if metric in mm.index and mm.loc[metric, "status"] in ("ok", "not_converged"):
            m = mm.loc[metric]
            text = (f"{m.nrs_within_variance_multiplier_per_nrs:.2f} "
                    f"({m.nrs_within_multiplier_ci_low:.2f}–{m.nrs_within_multiplier_ci_high:.2f}), q={m.nrs_within_q:.2g}")
            cells.append(f"**{text}**" if m.nrs_within_q < 0.05 else text)
        else:
            cells.append("–")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def tally(comps, contrast, **filters):
    s = comps[comps.qc.eq("primary_150uv") & comps.contrast.eq(contrast) & comps.metric.isin(FEATURES)]
    for k, val in filters.items():
        s = s[s[k].eq(val)]
    sig = s.within_q.lt(0.05)
    return int((sig & s.within_ratio.gt(1)).sum()), int((sig & s.within_ratio.lt(1)).sum()), len(s)


def write_variance_report(out, x, d, comps, models, between, nrs_table, nrs_summary, order, audit):
    n_people = x.participant.nunique()
    kept = d.groupby(["kind", "task"]).qc_reason.value_counts().unstack(fill_value=0)
    up_r, down_r, tot_r = tally(comps, "higher_vs_lower_rated", variant="all_windows", min_nrs_gap=1)
    rest_lines = []
    for t in order:
        up, down, tot = tally(comps, "stimulus_vs_rest", task=t)
        rest_lines.append(f"- {TASK_LABELS.get(t, t)} vs rest: {up} of {tot} features with significantly higher "
                          f"within-person variance during stimulation, {down} significantly lower.")
    hv = comps[comps.qc.eq("primary_150uv") & comps.contrast.eq("higher_vs_lower_rated")
               & comps.variant.eq("all_windows") & comps.min_nrs_gap.eq(1)]
    n_pair = int(hv.n_people.max()) if len(hv) else 0
    ref = "\n".join(f"| {rr['study']} | {rr['metric']} | {rr['between']} | {rr['within']} | {rr['analogue']} |"
                    for rr in REFERENCE_RESULTS)
    nrs_rows = "\n".join(f"| {TASK_LABELS.get(rw.task, rw.task)} | {rw.n_people} | {rw['mean']:.2f} | {rw.sd:.2f} | "
                         f"{rw.fraction_zero:.0%} | {rw.fraction_ten:.0%} |" for _, rw in nrs_table.iterrows())
    sdr = nrs_summary.get("sd_ratio_high_over_low", np.nan)
    sdr_ci = (f" ({nrs_summary['sd_ratio_ci_low']:.2f}–{nrs_summary['sd_ratio_ci_high']:.2f})"
              if "sd_ratio_ci_low" in nrs_summary else "")
    text = f"""# Partner-lab EEG variance study

Generated by `nurovo_lab_analysis.py` on the lab's own extracted windows. All numbers are recomputed from
`window_features_and_qc.csv` at the ±150 µV primary cutoff unless a file says otherwise (`strict_100uv` is the
sensitivity rerun). Ratios are higher-pain over lower-pain condition. Bold = q < 0.05 after correction across features.

## Data used

- Participants with extracted windows: {n_people} (see `../participant_audit.csv` for exclusions).
- Conditions, ordered by mean pain: {', '.join(TASK_LABELS.get(t, t) for t in order)}; resting windows are the baseline.
- People entering the highest- vs lowest-rated comparison (NRS gap ≥ 1, ≥ minimum windows in both): {n_pair}.
- Window retention by condition is in `window_retention.csv`.

## Headline results

{headline(comps, models, order)}

- Highest- vs lowest-rated condition: {up_r} of {tot_r} features with significantly higher within-person variance at
  the more painful condition, {down_r} significantly lower.
{chr(10).join(rest_lines)}

The two "Nurovo score" rows apply our historical Stage 18 weights unchanged, so they test the existing score on
independent data rather than a model fitted to this lab.

## Pain ratings

| Condition | People | Mean NRS | SD | Rated 0 | Rated 10 |
|---|---|---|---|---|---|
{nrs_rows}

SD of ratings in the most painful condition over the least painful: {sdr:.2f}{sdr_ci}. In the laser datasets, rating
SD rose about 1.5× from lowest to highest intensity, and part of that came from many 0 ratings at low intensity.

## Comparison with Nurovo results

| Nurovo dataset | Metric | Between | Within | Closest lab contrast |
|---|---|---|---|---|
{ref}

How to read the comparison:
- **Same direction as the fixed-heat result** (perceived pain at a fixed stimulus): within-person ratios above 1 for
  Cz alpha, beta and gamma in the highest- vs lowest-rated comparison, and a variance multiplier above 1 per NRS point
  in the task-adjusted model.
- **Same direction as the heat vs between-trial baseline result**: within-person beta and gamma ratios above 1 for
  each stimulus vs rest.
- **Laser-style between-person growth**: between-person ratios well above 1 with intervals excluding 1. None of our
  non-laser datasets showed this.
- **Chronic resting pattern**: ratios below 1 for sensorimotor alpha and beta.

## Caveats

- One rating per person and condition. The highest-rated condition is often the same task for everyone (usually cold
  pressor), so the rated contrast mixes pain with stimulus type. The task-adjusted model and the per-task
  between-person tests separate the two, at the cost of power.
- Small sample: intervals are shown from {5} people up but are unstable below about 10. `within_detectable_ratio_80pct`
  in `variance_contrasts.csv` gives the smallest within-person ratio this sample could reliably detect.
- Consecutive 2-second windows are autocorrelated, so within-person variance is estimated from fewer effective samples
  than the window count suggests. The participant bootstrap stays valid because it resamples whole people.
- NRS models use a random-intercept mixed model; where it is singular (common with few people) they fall back to
  OLS with participant-clustered errors (`method` column), which is optimistic with fewer than about 20 people.
- The cold pressor late-vs-early contrast assumes pain rises over the task; there are no time-resolved ratings.
- Windows end at the times in the lab's window manifest. F3 was interpolated where the lab documented it (audit table).

## Files

| File | Contents |
|---|---|
| `variance_contrasts.csv` | Every paired contrast, feature, cutoff and variant, with CIs, p and q |
| `nrs_variance_models.csv` | Mixed models of within-condition log variance and condition mean vs within- and between-person NRS |
| `between_person_by_task.csv` | Per task, across people: NRS vs within-condition variance and vs distance from the group median |
| `spread_by_level.csv` | Between- and within-person SD by condition, by each person's NRS rank, and by NRS bin |
| `nrs_by_condition.csv`, `nrs_summary.json` | Rating spread per condition |
| `person_condition_table.csv` | One row per person and condition: rating, window count, mean and log variance per metric |
| `plots/feature_vs_nrs/` | Each feature (baseline z) against reported pain: all windows with fits, and one line per person |
| `plots/feature_vs_condition/` | Each feature from rest through the conditions in order of mean pain |
| `plots/variance_vs_nrs/` | Each person's within-condition variance against their pain rating |
| `plots/spread_by_*.png` | Between- and within-person SD as stimulation or pain increases |
| `plots/forest_*.png` | Variance ratios with intervals, against shaded bands from the Nurovo datasets |
| `plots/nrs_by_condition.png` | Ratings by condition with one line per person |
"""
    (out / "results.md").write_text(text, encoding="utf-8")
    kept.to_csv(out / "window_retention.csv")


class VarianceSettings:
    def __init__(self, bootstrap=4999, min_windows=8, min_people=5, min_baseline=5):
        self.bootstrap, self.min_windows, self.min_people, self.min_baseline = bootstrap, min_windows, min_people, min_baseline


def run_variance_study(out, d, ratings, levels=None, bootstrap=4999, min_windows=8, min_people=5, min_baseline=5, audit=None):
    """Run the full variance study. d: window_features_and_qc table. ratings: participant, task, rating."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    args = VarianceSettings(bootstrap, min_windows, min_people, min_baseline)
    ratings = ratings[["participant", "task", "rating"]].dropna()
    comps, saved = [], {}
    for qc, limit in (("primary_150uv", 150), ("strict_100uv", 100)):
        x = prepare(d, ratings, limit, min_baseline, levels)
        order = task_order(x, ratings)
        comps.append(contrasts(x, order, args, qc))
        pt = person_table(x, min_windows)
        models = nrs_models(pt, min_people).assign(qc=qc)
        between, bins = between_by_task(pt, order, min_people)
        saved[qc] = (x, pt, order, models, between.assign(qc=qc), bins.assign(qc=qc))
    comps = pd.concat(comps, ignore_index=True)
    x, pt, order, models, between, bins = saved["primary_150uv"]
    nrs_table, nrs_summary = nrs_variance(ratings, order, bootstrap, min_people)
    spread = spread_tables(x, pt, order, min_windows)
    comps.to_csv(out / "variance_contrasts.csv", index=False)
    pd.concat([saved[q][3] for q in saved]).to_csv(out / "nrs_variance_models.csv", index=False)
    pd.concat([saved[q][4] for q in saved]).to_csv(out / "between_person_by_task.csv", index=False)
    pd.concat([saved[q][5] for q in saved]).to_csv(out / "between_person_by_nrs_bin.csv", index=False)
    spread.to_csv(out / "spread_by_level.csv", index=False)
    pt.to_csv(out / "person_condition_table.csv", index=False)
    nrs_table.to_csv(out / "nrs_by_condition.csv", index=False)
    (out / "nrs_summary.json").write_text(json.dumps(nrs_summary, indent=2, default=float))
    make_plots(out, x, pt, order, spread, comps, ratings, nrs_table)
    write_variance_report(out, x, d, comps, models, between, nrs_table, nrs_summary, order, audit)
    return dict(n_people=int(x.participant.nunique()), conditions=order, out=str(out))


# ============================================================================
# 4. Lab run: extraction, condition summaries, formula toolkit
# ============================================================================

# Actual filtered F3 checks reported by the lab; not inferred from interpolation.
F3 = {
 'SS-P001':(False,94561.06708674866,145.68440177416278),
 'SS-P003':(False,402923.0574171983,8795.136665112133),
 'SS-P004':(True,3.800128614561693e-10,5.352769675309564e-11),
 'SS-P010':(False,501799.3464564858,9431.1349328658),
 'SS-P011':(True,3.8781911709806494e-10,5.396759392008285e-11),
 'SS-P012':(False,370071.0670910142,1344.5053755427643),
 'SS-P014':(True,3.8695175536007653e-10,5.4104691326110586e-11),
 'SS-P015':(True,3.973600962159374e-10,5.3618308743216427e-11),
 'SS-P016':(True,4.0202216555762504e-10,5.3533647598186355e-11),
}


TASKS={'BP':'bp_cuff','TENS':'tens','COLD':'cold_pressor'}


def canonical(raw, numeric=False):
    names=raw.ch_names
    if not ([x.casefold() for x in names]==[x.casefold() for x in CHANNELS] or
            (numeric and names==[str(i) for i in range(1,33)])):
        raise ValueError('Channel ordering mismatch')
    raw.rename_channels({a:b for a,b in zip(names,CHANNELS) if a!=b})


def extract(pid,w,data):
    paths=reviewed_paths(pid,data,Path('cleaned'))
    if paths is None: raise ValueError('Final FIF and QC JSON required')
    fif,qpath=paths
    q=json.loads(qpath.read_text(encoding='utf-8-sig'))
    if q.get('participant')!=pid or q.get('main_filter_hz')!=[0.1,100.0] or q.get('default_60hz_notch') is not False or q.get('final_reference')!='average EEG reference':
        raise ValueError('Preprocessing metadata mismatch')
    interp=q.get('interpolated_channels',[])
    if 'F3' not in interp or 'F3' not in q.get('bad_channels',[]): raise ValueError('F3 interpolation not documented')
    with mne.io.read_raw_brainvision(header(data,pid),preload=False,verbose=False) as source:
        canonical(source,numeric=True)
        if not np.isclose(source.info['sfreq'],500): raise ValueError('Unexpected source sampling rate')
        n,first=source.n_times,source.first_samp
    rows=[]
    with mne.io.read_raw_fif(fif,preload=False,verbose=False) as raw:
        canonical(raw)
        if not np.isclose(raw.info['sfreq'],500) or raw.info['bads'] or not raw.info['custom_ref_applied'] or raw.n_times!=n or raw.first_samp!=first:
            raise ValueError('Final FIF layout, reference, or sample alignment mismatch')
        bad=[(round(s*500),round((s+d)*500)) for name,s,d in marker_rows(raw) if name.lower().startswith(('bad','edge'))]
        for b in q.get('bad_periods',[]):
            if str(b.get('description','')).lower().startswith(('bad','edge')):
                s=float(b['onset_s'])-raw.first_time; d=float(b['duration_s'])
                bad.append((round(s*500),round((s+d)*500)))
        for row in w.to_dict('records'):
            lo,hi=int(row['start_sample']),int(row['stop_sample'])
            row.update(qc_reason='kept',max_abs_uv=np.nan,**dict.fromkeys(FEATURES,np.nan))
            if hi>raw.n_times: row['qc_reason']='outside_recording'
            elif any(lo<b and hi>a for a,b in bad): row['qc_reason']='bad_annotation'
            else:
                x=raw.get_data(start=lo,stop=hi)*1e6
                if not np.isfinite(x).all() or not np.any(x): row['qc_reason']='invalid_signal'
                else:
                    peak=float(np.abs(x).max()); row['max_abs_uv']=peak
                    if peak>150: row['qc_reason']='amplitude'
                    row.update(feature_values(x,500))
            rows.append(row)
    flat,ptp,sd=F3.get(pid,(None,None,None))
    return pd.DataFrame(rows),dict(f3_flat=flat,f3_ptp_uv=ptp,f3_sd_uv=sd,interpolated_channels=','.join(interp),qc_sha256=hashlib.sha256(qpath.read_bytes()).hexdigest(),workflow=q.get('workflow_version'))


def formula_package(out, w, ratings, included, data, quick):
    """Run original condition extractor and scoring scripts with narrow missing-I/O adapters."""
    src=Path('empirical_formulae'); archive=Path('empirical_formulae.zip')
    root=out/'formula_toolkit'; pkg=root/'eegpain'; pkg.mkdir(parents=True)
    needed=['features.py','research_features.py','modeling.py','statistics.py','empirical_formulae.py','02_score_validate.py']
    def get(name):
        if (src/name).is_file(): return (src/name).read_bytes()
        with zipfile.ZipFile(archive) as z: return z.read(name)
    for name in needed: (pkg/name).write_bytes(get(name))
    (pkg/'__init__.py').write_text('')
    for name in ['config.json','config (12).json']:
        try: (root/'config.json').write_bytes(get(name)); break
        except (KeyError,FileNotFoundError): pass
    if not (root/'config.json').exists(): raise FileNotFoundError('Original formula config not found')
    (pkg/'config.py').write_text('import json\nfrom pathlib import Path\ndef load_config(path): return json.loads(Path(path).read_text())\n')
    # Original package lacks io.py. Only explicit, previously reviewed seconds are used.
    (pkg/'io.py').write_text('''from pathlib import Path
import pandas as pd
import mne
def find_preprocessed_fifs(root): return sorted(Path(root).glob('*/preprocessed/*_preprocessed_raw.fif'))
def participant_from_fif(path): return Path(path).name.split('_')[0]
def inventory_recording(path, expected_sfreq, expected_n_channels):
    with mne.io.read_raw_fif(path, preload=False, verbose=False) as raw:
        if raw.info['sfreq'] != expected_sfreq or len(raw.ch_names) != expected_n_channels: raise ValueError('Recording layout mismatch')
    return {}, []
def read_selection_table(path): return pd.read_csv(path)
def resolve_segment_bounds(raw, sel, ann_rows):
    a,b=float(sel.start_sec),float(sel.end_sec)
    if not 0 <= a < b <= raw.n_times/raw.info['sfreq']: raise ValueError('Invalid segment bounds')
    return a,b
''')
    sys.path.insert(0,str(root.resolve()))
    from eegpain import features as ef
    cfg=json.loads((root/'config.json').read_text())
    selections=[]
    mapping={'rest':'eyes_open','bp_cuff':'blood_pressure','tens':'tens','cold_pressor':'cold_pressor'}
    for (pid,task),g in w[w.participant.isin(included)].groupby(['participant','task']):
        g=g.sort_values('start_sample')
        if not (g.start_sample.iloc[1:].to_numpy()==g.stop_sample.iloc[:-1].to_numpy()).all(): raise ValueError('Noncontiguous selection: '+pid+'/'+task)
        selections.append(dict(participant_id=pid,segment=mapping[task],start_sec=g.start_sample.min()/500,end_sec=g.stop_sample.max()/500,confirmed_by='local operator',selection_notes='Reviewed draft windows; formula toolkit applies its original 120s cap'))
    selection=root/'segment_selection.csv'; pd.DataFrame(selections).to_csv(selection,index=False)
    rr=ratings[ratings.participant.isin(included)].copy(); rr['condition']=rr.task.map(mapping); rr=rr.rename(columns={'participant':'participant_id','rating':'nrs'})
    rating_path=root/'pain_ratings.csv'; rr[['participant_id','condition','nrs']].to_csv(rating_path,index=False)
    original=mne.io.read_raw_fif
    def read(*args,**kwargs):
        raw=original(*args,**kwargs); canonical(raw); return raw
    ef.find_preprocessed_fifs=lambda root: [reviewed_paths(pid,data,Path('cleaned'))[0] for pid in sorted(included)]
    # Preserve original extractor and its own annotation-based rejection and robust MAD scaling.
    try:
        mne.io.read_raw_fif=read
        ef.run_feature_extraction(data,selection,out/'formula_features',cfg)
    finally: mne.io.read_raw_fif=original
    cmd=[sys.executable,str(pkg/'02_score_validate.py'),'--features',str(out/'formula_features'/'condition_features.csv'),'--ratings',str(rating_path),'--config',str(root/'config.json'),'--output-dir',str(out/'formula_validation')]
    if quick: cmd.append('--quick')
    subprocess.run(cmd,check=True)


def plots(out, g, var, comp, scores):
    for task, cell in g.groupby('task'):
        fig,axes=plt.subplots(4,3,figsize=(12,12)); vv=var[var.task.eq(task)]
        for f,ax in zip(RIDGE_Z_COLUMNS,axes.flat):
            ax.scatter(cell.rating,cell[f]); ax.set(title=f[:-2],xlabel='Reported pain (0–10)',ylabel='Mean baseline z')
        fig.tight_layout(); fig.savefig(out/(task+'_features_vs_rating.png'),dpi=150); plt.close(fig)
        fig,axes=plt.subplots(4,3,figsize=(12,12))
        for f,ax in zip(RIDGE_Z_COLUMNS,axes.flat):
            ax.scatter(vv.rating,vv[f]); ax.set(title=f[:-2],xlabel='Reported pain (0–10)',ylabel='Within-condition variance')
        fig.tight_layout(); fig.savefig(out/(task+'_variance_vs_rating.png'),dpi=150); plt.close(fig)
    if len(comp):
        for task,c in comp.groupby('task'):
            fig,ax=plt.subplots(figsize=(10,7)); y=np.arange(len(c)); ax.barh(y-.18,c.ridge_beta_in_target_sd,height=.36,label='Lab'); ax.barh(y+.18,c.reference_ridge_beta_in_target_sd,height=.36,label='Historical'); ax.set_yticks(y); ax.set_yticklabels(c.feature); ax.set_xlabel('Ridge coefficient in target SD units'); ax.legend(); ax.set_title(task); fig.tight_layout(); fig.savefig(out/(task+'_ridge_comparison.png'),dpi=150); plt.close(fig)
    if len(scores):
        for task,c in scores.groupby('task'):
            fig,ax=plt.subplots(); ax.scatter(c.label,c.held_out_prediction); ax.plot([0,10],[0,10],'--'); ax.set(xlabel='Reported pain',ylabel='Held-out predicted pain',title=task); fig.tight_layout(); fig.savefig(out/(task+'_held_out_predictions.png'),dpi=150); plt.close(fig)


def run_main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--windows',type=Path,default=Path('windows_draft.csv')); p.add_argument('--ratings',type=Path,default=Path('condition_ratings.csv')); p.add_argument('--data',type=Path,default=Path('participants')); p.add_argument('--out',type=Path); p.add_argument('--quick-formulas',action='store_true')
    p.add_argument('--skip-preprocess',action='store_true',help='Use existing reviewed outputs only; never open the review GUI')
    p.add_argument('--levels',type=Path,help='Optional administered stimulus levels: participant,task,start_s,end_s,level')
    p.add_argument('--bootstrap',type=int,default=4999,help='Participant bootstrap draws for variance intervals')
    p.add_argument('--min-windows',type=int,default=8,help='Minimum kept 2 s windows per person and condition')
    p.add_argument('--min-people',type=int,default=5,help='Minimum paired participants before intervals are reported')
    a=p.parse_args(argv)
    out=a.out or Path('dev_lab_results_'+datetime.now().strftime('%Y%m%d_%H%M%S')); out.mkdir(parents=True,exist_ok=False)
    w=read_windows(a.windows,2); ratings=pd.read_csv(a.ratings); ratings['task']=ratings.condition.map(TASKS); ratings['rating']=pd.to_numeric(ratings.pain_0_10,errors='raise')
    if ratings.task.isna().any() or ratings.duplicated(['participant','task']).any() or not ratings.rating.between(0,10).all(): raise ValueError('Invalid ratings')
    if w.rating.notna().any() or w.level.notna().any(): raise ValueError('Expected unlabeled manifest')
    if not a.skip_preprocess:
        # Lab preprocessing (interactive review) for any participant without reviewed FIF + QC JSON.
        for pid in sorted(w.participant.unique()):
            try: preprocess(a.data, Path('cleaned'), [pid])
            except Exception as e: print(pid, 'preprocessing not completed:', e, flush=True)
    plt.switch_backend('Agg')
    levels=None
    if a.levels:
        levels=pd.read_csv(a.levels)
        if not {'participant','task','start_s','end_s','level'}.issubset(levels) or levels[['start_s','end_s','level']].isna().any().any() or not levels.end_s.gt(levels.start_s).all():
            raise ValueError('Levels file needs participant,task,start_s,end_s,level with end_s > start_s')
    mne.set_log_level('WARNING'); frames=[]; audit=[]
    for pid,part in w.groupby('participant'):
        rec={'participant':pid}
        try:
            frame,meta=extract(pid,part,a.data); frames.append(frame); rec.update(meta,status='included')
        except Exception as e: rec.update(status='excluded',reason=str(e))
        audit.append(rec); print(pid,rec['status'],rec.get('reason',''),flush=True)
    pd.DataFrame(audit).to_csv(out/'participant_audit.csv',index=False)
    if not frames: raise ValueError('No eligible recordings')
    d=pd.concat(frames,ignore_index=True); d.to_csv(out/'window_features_and_qc.csv',index=False)
    keys=['participant','task']; planned=w[w.kind.eq('task')].groupby(keys).size().rename('scheduled_windows').reset_index()
    for name,limit in [('primary',150),('strict',100),('no_amplitude_cut',np.inf)]:
        dest=out/name; dest.mkdir(); z=normalize_windows(d,limit,5); cols=[f+'_z' for f in FEATURES]; grp=z.groupby(keys)
        means=grp[cols].mean().reset_index().dropna(subset=cols,how='all'); g=means.merge(ratings[keys+['rating']],on=keys); var=grp[cols].var().reset_index().merge(g[keys+['rating']],on=keys); g.to_csv(dest/'condition_features.csv',index=False); var.to_csv(dest/'condition_feature_variance.csv',index=False)
        planned.merge(grp.size().rename('kept_windows').reset_index(),on=keys,how='left').fillna({'kept_windows':0}).to_csv(dest/'window_counts.csv',index=False)
        g['rating_bin']=pd.cut(g.rating,[-0.001,3,7,10],labels=['0–3','>3–7','>7–10'],include_lowest=True); var=var.merge(g[keys+['rating_bin']],on=keys)
        rows=[]
        for (task,bin_),cell in g.groupby(['task','rating_bin'],observed=True):
            vv=var[(var.task==task)&(var.rating_bin==bin_)]
            for f in cols: rows.append(dict(task=task,rating_bin=bin_,feature=f,n_participants=cell[f].count(),mean=cell[f].mean(),between_participant_variance=cell[f].var(),mean_within_condition_variance=vv[f].mean(),n_within=vv[f].count()))
        pd.DataFrame(rows).to_csv(dest/'variance_by_rating_bin.csv',index=False)
        comp=pd.DataFrame(); scores=pd.DataFrame()
        if name!='no_amplitude_cut' and len(g):
            inp=dest/'ridge_input.csv'; g.rename(columns={'participant':'global_subject'}).to_csv(inp,index=False)
            ridge_main([str(inp),'--input-format','stage18','--target','rating','--rating-max','10','--out',str(dest/'ridge')]); comp=pd.read_csv(dest/'ridge'/'feature_comparison.csv'); scores=pd.read_csv(dest/'ridge'/'trial_scores.csv')
        plots(dest,g,var,comp,scores)
    notes='Original variance feature calculations and ridge fitter retained. Two-second reviewed windows, 150/100 µV and no-amplitude sensitivity; documented F3 interpolation accepted, prior F3 values audited. One rating per participant/task. The per-folder variance bins compare different participants. No raw files or original scripts modified.\n'
    # Nurovo variance study: paired within- and between-person variance ratios on the same extracted windows.
    try:
        res=run_variance_study(out/'variance_study',d,ratings[['participant','task','rating']],levels=levels,bootstrap=a.bootstrap,min_windows=a.min_windows,min_people=a.min_people,audit=audit)
        notes+=f"Variance study completed for {res['n_people']} participants ({', '.join(res['conditions'])}): stimulus vs rest, highest- vs lowest-rated condition, NRS mixed models, time-in-task and NRS spread. See variance_study/results.md.\n"
        print('Variance study:',res['out'],flush=True)
    except Exception as e: notes+='Variance study FAILED: '+str(e)+'\n'+traceback.format_exc(); print('Variance study failed; other results retained:',e,flush=True)
    try: formula_package(out,w,ratings,{x['participant'] for x in audit if x['status']=='included'},a.data,a.quick_formulas); notes+='Original formula extraction and validation completed.\n'
    except Exception as e: notes+='Formula stage FAILED: '+str(e)+'\n'+traceback.format_exc(); print('Formula stage failed; ridge and variance results retained:',e,flush=True)
    (out/'notes.txt').write_text(notes); print('Results:',out,flush=True)


def variance_main(argv):
    """Run only the variance study on an existing window_features_and_qc.csv."""
    p = argparse.ArgumentParser(prog="nurovo_lab_analysis.py variance",
                                description=variance_main.__doc__)
    p.add_argument("windows_table", type=Path)
    p.add_argument("ratings", type=Path, help="condition_ratings.csv (participant, condition, pain_0_10)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--levels", type=Path)
    p.add_argument("--bootstrap", type=int, default=4999)
    p.add_argument("--min-windows", type=int, default=8)
    p.add_argument("--min-people", type=int, default=5)
    a = p.parse_args(argv)
    d = pd.read_csv(a.windows_table, dtype={"participant": str, "task": str, "window_id": str,
                                            "baseline_group": str, "block": str}, keep_default_na=False,
                    na_values=[""])
    d["block"] = d.get("block", pd.Series("", index=d.index)).fillna("")
    ratings = pd.read_csv(a.ratings)
    ratings["task"] = ratings.condition.map(TASKS)
    ratings["rating"] = pd.to_numeric(ratings.pain_0_10, errors="raise")
    if ratings.task.isna().any() or not ratings.rating.between(0, 10).all():
        raise ValueError("Ratings need condition in BP/TENS/COLD and pain_0_10 between 0 and 10")
    levels = pd.read_csv(a.levels) if a.levels else None
    res = run_variance_study(a.out, d, ratings[["participant", "task", "rating"]], levels=levels,
                             bootstrap=a.bootstrap, min_windows=a.min_windows, min_people=a.min_people)
    print("Variance study:", res["out"], flush=True)


def lab_main(argv):
    """markers / preprocess commands, as in the lab workflow."""
    parser = argparse.ArgumentParser(prog="nurovo_lab_analysis.py " + argv[0])
    parser.add_argument("--data", type=Path, default=Path("participants"))
    parser.add_argument("--participant", action="append", help="Process only this ID. Repeat for more.")
    if argv[0] == "markers":
        parser.add_argument("--out", type=Path, required=True, help="New CSV path.")
    else:
        parser.add_argument("--clean", type=Path, default=Path("cleaned"))
    args = parser.parse_args(argv[1:])
    mne.set_log_level("WARNING")
    chosen = list(dict.fromkeys(args.participant)) if args.participant else participants_in(args.data)
    if any(not re.fullmatch(r"SS-P\d+", pid) for pid in chosen):
        parser.error("Participant IDs must have the form SS-P followed by digits.")
    if argv[0] == "markers":
        if args.out.exists():
            parser.error("Choose a new marker CSV path.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        inventory(args.data, chosen, args.out)
    else:
        preprocess(args.data, args.clean, chosen)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    command = argv[0] if argv and not argv[0].startswith("-") else "run"
    rest = argv[1:] if argv and not argv[0].startswith("-") else argv
    if command in ("markers", "preprocess"):
        lab_main([command, *rest])
    elif command == "variance":
        plt.switch_backend("Agg")
        variance_main(rest)
    elif command == "run":
        run_main(rest)
    else:
        sys.exit("Commands: markers, preprocess, run, variance (see the top of this file).")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Error: {error}")
