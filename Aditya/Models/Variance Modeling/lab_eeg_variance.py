#!/usr/bin/env python3
"""BrainVision EEG preprocessing and participant-aware pain variance analysis.

Install in Python 3.11+:
    python -m pip install "mne>=1.8,<1.14" "numpy>=1.26,<3" "scipy>=1.12,<2" "pandas>=2.2,<4" "scikit-learn>=1.6,<2" "statsmodels>=0.14.4,<1" "matplotlib>=3.8,<4"

Raw data: participants/SS-P016/SS-P016.{vhdr,eeg,vmrk}, and so on.
One BrainVision recording per participant. Operate on coded study data only.

    python lab_eeg_variance.py markers --data participants --out markers.csv
    python lab_eeg_variance.py preprocess --data participants --clean cleaned
    python lab_eeg_variance.py run --data participants --clean cleaned --windows windows.csv --out results
    python lab_eeg_variance.py analyze --clean cleaned --windows windows.csv --out results

Run opens the review GUI for recordings lacking clean outputs, then analyzes.
Analyze reads existing FIF and QC JSON from either --clean SS-P*/ subfolders
or, for archive-processed recordings, --data SS-P*/preprocessed/ subfolders.
Preprocess can be resumed, or restricted with --participant SS-P016.
Use a fresh --out path for each analysis. All reads and writes are local.

windows.csv schema (example times, levels and ratings are illustrative):
participant,task,window_id,kind,end_s,baseline_group,rating,level,block
SS-P016,rest,b01,baseline,16,eyes_open,,,
SS-P016,rest,b02,baseline,20,eyes_open,,,
SS-P016,cold_pressor,t01,task,119,eyes_open,2,,first
SS-P016,cold_pressor,t02,task,139,eyes_open,4,,first
SS-P016,tens,t03,task,219,eyes_open,5,1,first

Include at least five clean, distinct baseline windows per participant and
baseline_group for z normalization. Match resting eye state to the task when
possible. Each row identifies a single fixed-duration half-open window ending
at end_s in seconds from the first EEG sample. Default duration is 4 s. Choose
end_s from the synchronized task/rating log, inside the task or resting block,
with a guard before the prompt, speech or movement. The protocol does not give
marker codes or synchronized timing. The markers command inventories acquisition
annotations so the lab can reconcile the task log and EEG clock before use.
Designate recovery or other control conditions with distinct task names.

level is optional and denotes an ordered administered dose with comparable
meaning within its task. Leave it blank when dose is unavailable. rating is
the synchronized VAS, in one consistent unit per task. To compare VAS strata,
pass prespecified edges such as --vas-bins 0 3 7 10 for a verified 0–10 VAS.
Bins are left-closed, with the last right edge included. Each task is analyzed
separately. block is optional and identifies a contiguous run within a task.
Windows must be disjoint across the recording, including across task names.

Summary and methods are in report.html. CSVs contain window-level QC and
features, participant/level summaries, paired variance ratios and intervals,
rating/dose associations, order checks, ridge scores and mixed models. The
windowed analysis is for sustained tasks. ERP peaks require synchronized,
discrete stimulus events and have no default in this script.
"""

import argparse
import hashlib
import json
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
import mne
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
from mne.preprocessing import ICA
from scipy import stats
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from statsmodels.formula.api import mixedlm
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits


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


def extract_windows(d, args):
    values, audit = {}, []
    for participant, windows in d.groupby("participant", sort=False):
        paths = reviewed_paths(participant, args.data, args.clean)
        if paths is None:
            raise FileNotFoundError(f"{participant}: reviewed FIF and QC JSON required; run preprocess.")
        fif, qc_path = paths
        qc = json.loads(qc_path.read_text(encoding="utf-8-sig"))
        if (qc.get("participant") != participant or not qc.get("f3_check", {}).get("confirmed_dead")
                or qc.get("main_filter_hz") != [0.1, 100.0]
                or qc.get("default_60hz_notch") is not False
                or qc.get("final_reference") != "average EEG reference"):
            raise ValueError(f"{participant}: QC JSON failed the supplied preprocessing workflow checks.")
        raw = mne.io.read_raw_fif(fif, preload=False, verbose=False)
        if (raw.ch_names != CHANNELS or not np.isclose(raw.info["sfreq"], EXPECTED_SFREQ)
                or raw.info["bads"] or not raw.info["custom_ref_applied"]):
            raise ValueError(f"{participant}: cleaned FIF layout, rate, reference or bad flags are unexpected.")
        fs = raw.info["sfreq"]
        bad = [(round(onset * fs), round((onset + duration) * fs))
               for name, onset, duration in marker_rows(raw)
               if name.lower().startswith(("bad", "edge"))]
        for row in windows.itertuples():
            result = {"qc_reason": "kept", "max_abs_uv": np.nan, **dict.fromkeys(FEATURES, np.nan)}
            if row.stop_sample > raw.n_times:
                result["qc_reason"] = "outside_recording"
            elif any(row.start_sample < end and row.stop_sample > start for start, end in bad):
                result["qc_reason"] = "bad_annotation"
            else:
                data = raw.get_data(start=row.start_sample, stop=row.stop_sample) * 1e6
                if not np.isfinite(data).all() or not np.any(data):
                    result["qc_reason"] = "invalid_signal"
                else:
                    peak = np.abs(data).max()
                    result.update(feature_values(data, fs), max_abs_uv=peak)
                    if peak > args.amplitude_uv:
                        result["qc_reason"] = "amplitude"
            values[row.Index] = result
        raw.close()
        audit.append(dict(participant=participant, fif_file=fif.name, fif_part_count=len(raw.filenames),
                          qc_sha256=digest(qc_path), workflow=qc.get("workflow_version"),
                          interpolated_channels=",".join(qc.get("interpolated_channels", [])),
                          ica_removed=",".join(map(str, qc.get("ica_removed", [])))))
        print(f"{participant}: extracted {len(windows)} scheduled windows", flush=True)
    return d.join(pd.DataFrame.from_dict(values, orient="index")), audit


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


def adjust_order(d, columns, stratum, target):
    """Fit carryover after removing participant-by-level means from both sides."""
    keys = ["participant", stratum]
    cov = pd.get_dummies(d[stratum], dtype=float).mul(d.trial_fraction, axis=0)
    for col in [f"previous_{target}", "previous_isi_s"]:
        if d[col].notna().any():
            cov[f"{col}_missing"] = d[col].isna().astype(float)
            cov[col] = d[col].fillna(d[col].median())
    adjusted = pd.DataFrame(index=d.index, columns=columns, dtype=float)
    for col in columns:
        part = d.loc[d[col].notna(), keys + [col]]
        x = cov.loc[part.index]
        groups = [part[key] for key in keys]
        centered_x = x - x.groupby(groups).transform("mean")
        y = part[col]
        centered_y = y - y.groupby(groups).transform("mean")
        if len(y) - part.groupby(keys).ngroups <= x.shape[1]:
            continue
        coeff = np.linalg.lstsq(centered_x, centered_y, rcond=None)[0]
        adjusted.loc[part.index, col] = y - centered_x @ coeff
    return adjusted


def t_pvalue(values):
    if len(values) < 2 or np.ptp(values) == 0:
        return np.nan
    return float(stats.ttest_1samp(values, 0).pvalue)


def confidence(values):
    finite = np.asarray(values)[np.isfinite(values)]
    if not len(finite):
        return np.nan, np.nan
    return np.quantile(finite, [0.025, 0.975])


def variance_table(d, columns, stratum, grid, meta, args):
    ratios, levels, subjects = [], [], []
    if len(grid) < 2:
        return ratios, levels, subjects
    for metric in columns:
        grouped = d.groupby(["participant", stratum])[metric].agg(["mean", "var", "count"])
        means, variances, counts = (
            grouped[key].unstack().reindex(columns=grid) for key in ("mean", "var", "count")
        ) if len(grouped) else (pd.DataFrame(columns=grid, dtype=float),) * 3
        eligible = counts.ge(args.minimum_repeats).all(axis=1) & means.notna().all(axis=1)
        arr = means.loc[eligible].to_numpy()
        v = variances.loc[eligible].to_numpy()
        n = len(arr)
        valid = (np.isfinite(v) & (v > 0)).all(axis=1)
        row = dict(meta, metric=metric, low_level=grid[0], high_level=grid[-1],
                   n_levels=len(grid), n_subjects=n, within_n_subjects=int(valid.sum()),
                   n_trials=int(counts.loc[eligible].sum().sum()),
                   status="ok" if n >= args.minimum_subjects else "insufficient_paired_subjects")
        if n >= 2:
            spread = arr.var(axis=0, ddof=1)
            n_cell = counts.loc[eligible].to_numpy()
            offset_var = spread - (v / n_cell).mean(axis=0)
            pooled_within = (v * (n_cell - 1)).sum(axis=0) / (n_cell - 1).sum(axis=0)
            dev = np.abs(arr - np.median(arr, axis=0))
            diff = arr[:, -1] - arr[:, 0]
            ss = np.sum((arr - arr.mean()) ** 2)
            row.update(between_ratio=spread[-1] / spread[0] if spread[0] > 0 else np.nan,
                       mean_high_minus_low=diff.mean(),
                       eta_squared=len(arr) * np.sum((arr.mean(axis=0) - arr.mean()) ** 2) / ss if ss else np.nan,
                       between_monotonic=bool(np.all(np.diff(spread) > 0)))
            if n >= args.minimum_subjects:
                rng = np.random.default_rng(2301)
                boot_spread = arr[rng.integers(n, size=(args.bootstrap, n))].var(axis=1, ddof=1)
                denominator = boot_spread[:, 0]
                boot_ratio = boot_spread[:, -1] / np.where(denominator > 0, denominator, np.nan)
                row["between_boot_valid_fraction"] = np.isfinite(boot_ratio).mean()
                row["between_ci_low"], row["between_ci_high"] = confidence(boot_ratio)
                boot_effect = diff[rng.integers(n, size=(args.bootstrap, n))].mean(axis=1)
                row["mean_ci_low"], row["mean_ci_high"] = confidence(boot_effect)
                row["between_p"] = t_pvalue(dev[:, -1] - dev[:, 0])
                row["mean_p"] = t_pvalue(diff)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    row["levene_descriptive_p"] = stats.levene(*arr.T, center="median").pvalue
            for index, level in enumerate(grid):
                levels.append(dict(meta, metric=metric, stratum=level, n_subjects=n,
                                   subject_mean=arr[:, index].mean(), between_variance=spread[index],
                                   between_sd=np.sqrt(spread[index]),
                                   within_mean_variance=v[:, index].mean(),
                                   within_median_sd=np.median(np.sqrt(v[:, index])),
                                   pooled_within_variance=pooled_within[index],
                                   between_variance_noise_corrected=offset_var[index]))
        if valid.any():
            log_ratio = np.log(v[valid, -1]) - np.log(v[valid, 0])
            row.update(within_ratio=np.exp(log_ratio.mean()), within_fraction_increasing=(log_ratio > 0).mean())
            if len(log_ratio) >= args.minimum_subjects:
                rng = np.random.default_rng(2302)
                draw = log_ratio[rng.integers(len(log_ratio), size=(args.bootstrap, len(log_ratio)))]
                row["within_ci_low"], row["within_ci_high"] = confidence(np.exp(draw.mean(axis=1)))
                row["within_p"] = t_pvalue(log_ratio)
        ratios.append(row)
        if meta["variant"] in {"baseline_z", "held_out_scores"}:
            for (pid, label), cell in grouped.loc[grouped["count"].gt(0)].iterrows():
                subjects.append(dict(meta, metric=metric, participant=pid, stratum=label,
                                     mean=cell["mean"], variance=cell["var"], n_trials=int(cell["count"]),
                                     paired_eligible=bool(eligible.get(pid, False))))
    return ratios, levels, subjects


def safe_correlation(x, y, kind):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(kind(x, y).statistic)


def associations(d, columns, target, task, args):
    rows = []
    for metric in columns:
        complete = d[["participant", metric, target]].dropna()
        slopes = np.array([safe_correlation(g[metric], g[target], stats.spearmanr)
                           for _, g in complete.groupby("participant")])
        slopes = slopes[np.isfinite(slopes)]
        row = dict(task=task, target=target, metric=metric, n_windows=len(complete),
                   n_subjects=complete.participant.nunique(), n_within_subjects=len(slopes),
                   pooled_pearson=safe_correlation(complete[metric], complete[target], stats.pearsonr),
                   pooled_spearman=safe_correlation(complete[metric], complete[target], stats.spearmanr),
                   within_mean_rho=slopes.mean() if len(slopes) else np.nan)
        if len(slopes) >= args.minimum_subjects:
            row["within_p"] = t_pvalue(slopes)
            rng = np.random.default_rng(2303)
            draws = slopes[rng.integers(len(slopes), size=(args.bootstrap, len(slopes)))]
            row["within_ci_low"], row["within_ci_high"] = confidence(draws.mean(axis=1))
        rows.append(row)
    return rows


def score_against_vas(d, scores, task, args):
    """Test a dose-trained held-out score against VAS at the same administered level."""
    rows = []
    for metric in scores:
        complete = d[["participant", "level", "rating", metric]].dropna()
        estimates = []
        for _, person in complete.groupby("participant"):
            cell_means = person.groupby("level")[["rating", metric]].transform("mean")
            residual = person[["rating", metric]] - cell_means
            if len(person) - person.level.nunique() >= 3:
                estimates.append(safe_correlation(residual[metric], residual.rating, stats.pearsonr))
        finite = np.array(estimates)[np.isfinite(estimates)]
        row = dict(task=task, metric=metric, n_windows=len(complete), n_subjects=complete.participant.nunique(),
                   n_within_subjects=len(finite), within_dose_mean_r=finite.mean() if len(finite) else np.nan)
        if len(finite) >= args.minimum_subjects:
            row["within_dose_p"] = t_pvalue(finite)
            rng = np.random.default_rng(2304)
            draws = finite[rng.integers(len(finite), size=(args.bootstrap, len(finite)))]
            row["within_dose_ci_low"], row["within_dose_ci_high"] = confidence(draws.mean(axis=1))
        rows.append(row)
    return rows


def held_out_scores(d, target, task, args):
    cols = [name + "_z" for name in REVIEW_FEATURES]
    names = ["score_ridge", "score_ridge_no_gamma", "score_signed_rank"]
    available = d[target].notna() & d[cols].notna().any(axis=1)
    valid = d.loc[available]
    scores = pd.DataFrame(index=d.index, columns=names, dtype=float)
    n_subjects = valid.participant.nunique()
    meta = dict(task=task, target=target, n_subjects=n_subjects, n_windows=len(valid))
    if n_subjects < max(3, args.minimum_subjects) or valid[target].nunique() < 2:
        return scores.iloc[:, :0], [dict(meta, status="insufficient_participants_or_target_variation")]
    rows = []
    splitter = GroupKFold(n_splits=min(5, n_subjects))
    for fold, (train_i, test_i) in enumerate(splitter.split(valid, groups=valid.participant), 1):
        train, test = valid.iloc[train_i], valid.iloc[test_i]
        x, y = train[cols], train[target]
        center, scale = x.mean(), x.std()
        usable = scale.index[scale.gt(0)]
        sx = ((x[usable] - center[usable]) / scale[usable]).fillna(0)
        tx = ((test[usable] - center[usable]) / scale[usable]).fillna(0)
        for name in names:
            chosen = usable.drop("gamma_cz_z", errors="ignore") if name.endswith("no_gamma") else usable
            scored = test[chosen].notna().any(axis=1)
            if not scored.any() or y.nunique() < 2:
                rows.append(dict(meta, metric=name, fold=fold, status="insufficient_training_or_test_features"))
                continue
            xt, xe = sx[chosen], tx.loc[scored, chosen]
            if name == "score_signed_rank":
                corr = np.array([safe_correlation(xt[c], y, stats.spearmanr) for c in chosen])
                corr = np.nan_to_num(corr)
                weights = np.sign(corr) * stats.rankdata(np.abs(corr), method="average")
                reference = xt.to_numpy() @ weights
                if reference.std() == 0:
                    rows.append(dict(meta, metric=name, fold=fold, status="flat_training_score"))
                    continue
                pred = y.mean() + y.std(ddof=0) * ((xe.to_numpy() @ weights) - reference.mean()) / reference.std()
            else:
                model = Ridge(alpha=1.0).fit(xt, y)
                pred = model.predict(xe)
            scores.loc[xe.index, name] = pred
            truth = test.loc[xe.index, target]
            rows.append(dict(meta, metric=name, fold=fold, status="ok",
                             n_test=len(pred), n_test_subjects=test.participant.nunique(),
                             n_features=len(chosen), mae=np.mean(np.abs(truth - pred)),
                             training_mean_mae=np.mean(np.abs(truth - y.mean())),
                             pearson=safe_correlation(truth, pred, stats.pearsonr)))
    return scores, rows


def habituation(d, columns, stratum, meta, args):
    rows = []
    for label, g in d.groupby(stratum):
        for metric in columns:
            slopes = []
            complete = g[["participant", "block", "trial_fraction", metric]].dropna()
            for _, person in complete.groupby("participant"):
                if len(person) < args.minimum_repeats:
                    continue
                centered = person[["trial_fraction", metric]] - person.groupby("block")[["trial_fraction", metric]].transform("mean")
                x, y = centered.trial_fraction, centered[metric]
                if np.dot(x, x) > 0:
                    slopes.append(np.dot(x, y) / np.dot(x, x))
            if slopes:
                rows.append(dict(meta, metric=metric, stratum=label, n_subjects=len(slopes),
                                 mean_session_slope=np.mean(slopes), fraction_declining=np.mean(np.array(slopes) < 0),
                                 p=t_pvalue(slopes) if len(slopes) >= args.minimum_subjects else np.nan))
    return rows


def fit_mixed_model(d, random_slopes):
    model = mixedlm("value ~ dose", d, groups=d.participant,
                    re_formula="~dose" if random_slopes else "1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = model.fit(reml=False, method=["lbfgs", "powell"], maxiter=300, disp=False)
    if not fitted.converged or not np.isfinite(fitted.llf) or not np.isfinite(fitted.fe_params).all():
        raise ValueError("No finite converged fit.")
    return fitted, " | ".join(dict.fromkeys(str(item.message) for item in caught))


def mixed_models(d, columns, target, task, args):
    rows = []
    for metric in columns:
        sample = d[["participant", metric, target]].dropna().rename(columns={metric: "value", target: "dose"})
        n = sample.participant.nunique()
        varying = int(sample.groupby("participant").dose.nunique().gt(1).sum())
        row = dict(task=task, target=target, metric=metric, n_windows=len(sample),
                   n_subjects=n, n_subjects_varying_target=varying, status="insufficient_data")
        rows.append(row)
        if varying < args.minimum_subjects or not sample.value.std() > 0 or not sample.dose.std() > 0:
            continue
        xscale = sample.dose.std()
        scale = sample.value.std()
        sample["dose"] = (sample.dose - sample.dose.mean()) / xscale
        sample["value"] = (sample.value - sample.value.mean()) / scale
        try:
            intercept, note = fit_mixed_model(sample, random_slopes=False)
            row.update(status="intercept_only", population_slope=intercept.fe_params["dose"] * scale / xscale,
                       mean_p=intercept.pvalues["dose"], intercept_variance=intercept.cov_re.iloc[0, 0] * scale**2,
                       residual_variance=intercept.scale * scale**2, intercept_fit_warnings=note)
            slopes, note = fit_mixed_model(sample, random_slopes=True)
            if slopes.llf < intercept.llf - 1e-4:
                raise ValueError("Random slope likelihood fell below intercept-only fit.")
            lr = max(0, 2 * (slopes.llf - intercept.llf))
            row.update(status="ok", random_slope_population_slope=slopes.fe_params["dose"] * scale / xscale,
                       random_slope_intercept_variance=slopes.cov_re.iloc[0, 0] * scale**2,
                       slope_variance=slopes.cov_re.loc["dose", "dose"] * (scale / xscale)**2,
                       intercept_slope_covariance=slopes.cov_re.iloc[0, 1] * scale**2 / xscale,
                       random_slope_residual_variance=slopes.scale * scale**2,
                       likelihood_ratio=lr, approximate_boundary_p=stats.chi2.sf(lr, 2),
                       slopes_fit_warnings=note)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            if row["status"] != "intercept_only":
                row["status"] = "fit_failed"
            row["fit_error"] = str(error)
    return rows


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


def stratify(d, vas_edges):
    d = d.copy()
    if vas_edges is not None:
        edges = np.array(vas_edges)
        rating = d.rating.dropna()
        if not rating.between(edges[0], edges[-1]).all():
            raise ValueError("A rating is outside selected --vas-bins edges. Verify the VAS units and edges.")
        d["vas_bin"] = np.nan
        d.loc[rating.index, "vas_bin"] = np.minimum(np.searchsorted(edges, rating, side="right") - 1, len(edges) - 2) + 1
    return d


def run_analysis(raw, args):
    planned = raw[raw.kind.eq("task")]
    normalized = normalize_windows(raw, args.amplitude_uv, args.minimum_baseline)
    strict = normalize_windows(raw, args.strict_amplitude_uv, args.minimum_baseline)
    loose = normalize_windows(raw, np.inf, args.minimum_baseline)
    z_columns = [name + "_z" for name in FEATURES]
    delta_columns = [name + "_delta" for name in FEATURES]
    order_rows, comparisons, levels, person_levels, associations_rows, cv_rows, mixed_rows = ([] for _ in range(7))
    all_scores, cross_target_rows = [], []
    for task, schedule in planned.groupby("task"):
        print(f"Analyzing {task} ({len(schedule)} scheduled windows)", flush=True)
        baseline = normalized[normalized.task.eq(task)]
        for target, stratum in [("level", "level"), ("rating", "vas_bin")]:
            if not schedule[target].notna().any():
                continue
            score, fold_rows = held_out_scores(baseline, target, task, args)
            cv_rows.extend(fold_rows)
            combined = baseline.join(score)
            for name in score:
                part = combined[["participant", "window_id", "task", target, name]].rename(
                    columns={target: "target_value", name: "score"})
                all_scores.append(part.assign(target=target, metric=name))
            associations_rows.extend(associations(combined, z_columns + list(score), target, task, args))
            if target == "level" and schedule.rating.notna().any():
                dose_rows = associations(combined, ["level"] + list(score), "rating", task, args)
                for row in dose_rows:
                    if row["metric"].startswith("score_"):
                        row["metric"] += "_trained_on_dose"
                associations_rows.extend(dose_rows)
                cross_target_rows.extend(score_against_vas(combined, list(score), task, args))
            diagnostics = ["theta_cz_z", "sensorimotor_alpha_z", "sensorimotor_beta_z", "gamma_cz_z"]
            mixed_rows.extend(mixed_models(combined, diagnostics + list(score), target, task, args))
            if stratum not in schedule:
                continue
            grid = sorted(schedule[stratum].dropna().unique()) if target == "level" else list(range(1, len(args.vas_bins)))
            if len(grid) < 2:
                continue
            primary = combined.dropna(subset=[stratum])
            meta = dict(task=task, target=target, strata=stratum)
            order_rows.extend(habituation(primary, z_columns + list(score), stratum, meta, args))
            log_values = np.log(primary[list(POSITIVE_FEATURES)].where(primary[list(POSITIVE_FEATURES)].gt(0))).add_suffix("_log")
            adjusted = adjust_order(primary, z_columns + list(score), stratum, target)
            variants = [
                ("baseline_z", primary, z_columns),
                ("raw_difference", primary, delta_columns),
                ("raw_response", primary, list(FEATURES)),
                ("log_positive_response", primary.join(log_values), list(log_values)),
                ("stricter_amplitude_z", strict[strict.task.eq(task)], z_columns),
                ("no_amplitude_cut_z", loose[loose.task.eq(task)], z_columns),
                ("order_adjusted_z", primary.drop(columns=z_columns).join(adjusted[z_columns]), z_columns),
                ("held_out_scores", primary, list(score)),
                ("observed_vas_by_dose", primary, ["rating"] if target == "level" and schedule.rating.notna().any() else []),
                ("order_adjusted_scores", primary.drop(columns=list(score)).join(adjusted[list(score)]), list(score)),
            ]
            midpoint = primary.trial_fraction.le(0.5)
            variants += [("early_z", primary.loc[midpoint], z_columns),
                         ("late_z", primary.loc[~midpoint], z_columns)]
            for variant, frame, columns in variants:
                a, b, c = variance_table(frame.dropna(subset=[stratum]), columns, stratum, grid,
                                         dict(meta, variant=variant), args)
                comparisons.extend(a)
                levels.extend(b)
                person_levels.extend(c)
    ratios = add_fdr(pd.DataFrame(comparisons), ["between_p", "within_p", "mean_p"], ["task", "target", "variant"])
    assoc = add_fdr(pd.DataFrame(associations_rows), ["within_p"], ["task", "target"])
    order = pd.DataFrame(order_rows)
    if not order.empty:
        order = add_fdr(order.rename(columns={"p": "order_p"}), ["order_p"], ["task", "target"])
    mixed = add_fdr(pd.DataFrame(mixed_rows), ["mean_p", "approximate_boundary_p"], ["task", "target"])
    cross_target = add_fdr(pd.DataFrame(cross_target_rows), ["within_dose_p"], ["task"])
    tables = [
        ("task_features", normalized, ["participant", "task", "window_id"]),
        ("variance_ratios", ratios, ["task", "target", "variant", "metric", "status"]),
        ("variance_by_level", pd.DataFrame(levels), ["task", "target", "variant", "metric", "stratum"]),
        ("participant_level", pd.DataFrame(person_levels), ["task", "target", "variant", "metric", "participant", "stratum"]),
        ("associations", assoc, ["task", "target", "metric", "within_mean_rho"]),
        ("dose_trained_score_vs_vas", cross_target, ["task", "metric", "within_dose_mean_r"]),
        ("trial_order", order, ["task", "target", "metric", "stratum", "order_p", "order_q"]),
        ("score_cv", pd.DataFrame(cv_rows), ["task", "target", "metric", "fold", "status"]),
        ("scores", pd.concat(all_scores, ignore_index=True) if all_scores else pd.DataFrame(),
         ["participant", "window_id", "task", "target", "target_value", "metric", "score"]),
        ("mixed_models", mixed, ["task", "target", "metric", "status"]),
    ]
    for filename, rows, columns in tables:
        write_table(args.out / (filename + ".csv"), rows, columns)
    return ratios, assoc


def write_report(raw, ratios, assoc, args, audit):
    retention = (
        raw.groupby(["kind", "task", "level", "vas_bin"] if "vas_bin" in raw
                    else ["kind", "task", "level"], dropna=False)
        .agg(scheduled=("qc_reason", "size"), retained=("qc_reason", lambda s: s.eq("kept").sum()),
             bad_annotations=("qc_reason", lambda s: s.eq("bad_annotation").sum()),
             amplitude_excluded=("qc_reason", lambda s: s.eq("amplitude").sum()),
             other_excluded=("qc_reason", lambda s: s.isin(["outside_recording", "invalid_signal"]).sum()))
        .reset_index()
    )
    retention["retained_fraction"] = retention.retained / retention.scheduled
    retention.to_csv(args.out / "retention.csv", index=False)
    qc_summary = raw.groupby(["participant", "task", "kind", "qc_reason"]).size().rename("n_windows").reset_index()
    qc_summary.to_csv(args.out / "retention_by_participant.csv", index=False)
    baseline = raw[raw.kind.eq("baseline") & raw.qc_reason.eq("kept")]
    baseline_stats = baseline.groupby(["participant", "baseline_group"])[list(FEATURES)].agg(["count", "mean", "std"])
    baseline_stats.columns = [f"{feature}_{statistic}" for feature, statistic in baseline_stats.columns]
    baseline_stats.reset_index().to_csv(args.out / "baseline_reference.csv", index=False)
    config = dict(window_seconds=args.window_seconds, amplitude_uv=args.amplitude_uv,
                  strict_amplitude_uv=args.strict_amplitude_uv, minimum_baseline=args.minimum_baseline,
                  minimum_repeats=args.minimum_repeats, minimum_subjects=args.minimum_subjects,
                  bootstrap=args.bootstrap, vas_bin_edges=args.vas_bins, manifest_sha256=digest(args.windows),
                  python=sys.version.split()[0], packages={module.__name__: module.__version__ for module in
                    (mne, np, pd, scipy, sklearn, statsmodels, matplotlib)},
                  recordings=audit)
    (args.out / "run_metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    retained = raw.qc_reason.eq("kept").sum()
    main = ratios[ratios.variant.isin(["baseline_z", "held_out_scores", "observed_vas_by_dose"])] if len(ratios) else ratios
    shown = ["task", "target", "metric", "status", "n_subjects", "within_n_subjects", "between_ratio",
             "between_ci_low", "between_ci_high", "between_q", "within_ratio", "within_ci_low", "within_ci_high",
             "within_q"]
    content = main.reindex(columns=shown).to_html(index=False, na_rep="—", float_format="{:.3g}".format)
    if main.empty:
        content = "<p>Variance ratios require two or more administered levels or configured VAS bins.</p>"
    summary = assoc.reindex(columns=["task", "target", "metric", "n_within_subjects", "pooled_spearman",
                                      "within_mean_rho", "within_ci_low", "within_ci_high", "within_q"])
    correlations = summary.to_html(index=False, na_rep="—", float_format="{:.3g}".format)
    bin_description = (
        f"VAS edges in input units are {', '.join(map(str, args.vas_bins))}. Bins are numbered from 1."
        if args.vas_bins else "VAS is analyzed continuously. No VAS bins were configured."
    )
    report = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EEG pain variance analysis</title>
<style>
body {{font: 15px/1.5 system-ui, sans-serif; color:#172433; background:#f4f7fa; margin:2rem auto; padding:0 1rem; max-width:85rem}}
section {{background:white; padding:1rem 1.5rem; margin:1rem 0; border-radius:.5rem}}
h1,h2 {{line-height:1.2}} .scroll {{overflow-x:auto}} table {{border-collapse:collapse; width:100%}}
th,td {{padding:.35rem .55rem; border-bottom:1px solid #dbe2eb; text-align:left}} th {{background:#edf3f9}}
li {{margin:.35rem 0}} a {{color:#164c90}}
</style>
<h1>EEG pain variance analysis</h1>
<p>{raw.participant.nunique()} participants · {len(raw)} scheduled baseline and task windows · {retained} retained</p>
<section><h2>Window retention</h2><div class="scroll">{retention.to_html(index=False, na_rep="—", float_format="{:.3g}".format)}</div></section>
<section><h2>Primary variance comparisons</h2><div class="scroll">{content}</div></section>
<section><h2>EEG associations with administered dose and VAS</h2><div class="scroll">{correlations}</div></section>
<section><h2>Methods</h2><ul>
<li>Each task is analyzed separately using disjoint {args.window_seconds:g}-second windows and a matched resting baseline group per participant. Raw differences subtract the clean baseline mean. Baseline z values divide those differences by the baseline SD from at least {args.minimum_baseline} clean windows. Baseline and task windows share the same amplitude limit.</li>
<li>QC excludes windows that overlap BAD annotations or recording boundaries, fall outside the recording, have invalid EEG, or exceed ±{args.amplitude_uv:g} µV on any channel. Sensitivities use ±{args.strict_amplitude_uv:g} µV and remove only the amplitude filter while retaining annotation, range and signal checks. Gamma can include residual muscle and mains activity.</li>
<li>Power is estimated by Welch PSD. Sensorimotor power averages log power at C3, Cz and C4. Frontal asymmetry uses F8/F7 because F3 is reconstructed. PLV and coherence summarize Fz–Cz, Cz–Pz and C3–C4. The feature CSV uses µV and µV² for signal amplitude and power.</li>
<li>Variance uses participants with at least {args.minimum_repeats} usable observations at every level for that metric. Across-person variance is the sample variance of equally weighted participant means. Level summaries include an exploratory estimate that subtracts the expected variance of each sample mean under independent windows. Within-person variance is repeated-window variance, summarized as the geometric mean high/low ratio among participants with positive variance across the grid. Reported point estimates may be descriptive when fewer than {args.minimum_subjects} paired participants are available.</li>
<li>Intervals use {args.bootstrap:,} participant bootstrap draws. Across-person dispersion uses a paired test on median-centered absolute deviations. Within-person variance uses a paired log-variance test. Benjamini–Hochberg correction is applied within task, target, analysis variant and feature or score family as applicable. A ratio above 1 indicates larger variance at the higher stratum. Mean trends are reported separately.</li>
<li>Administered levels come from the task log. {bin_description} VAS bins describe self-reported pain. Adjacent windows can remain serially dependent. Order-adjusted results are exploratory and preserve participant-by-level means while removing fitted within-cell time and carryover effects. Early/late results split each block at its midpoint.</li>
<li>Scores use participant-grouped folds within each task and target, with scaling and weights fit on training participants. Held-out subjects contribute only their unlabeled resting baseline to normalization. Score variance intervals condition on the held-out predictions. Mixed models estimate linear mean trends and variance components for primary band metrics and scores, with an approximate boundary test for random slopes.</li>
</ul>
<p><a href="variance_ratios.csv">Variance and sensitivity tests</a> · <a href="variance_by_level.csv">Level summaries</a> · <a href="participant_level.csv">Participant summaries</a> · <a href="trial_order.csv">Order checks</a> · <a href="score_cv.csv">Held-out score performance</a> · <a href="dose_trained_score_vs_vas.csv">Dose-trained score versus VAS within dose</a> · <a href="mixed_models.csv">Mixed models</a> · <a href="run_metadata.json">Provenance</a></p>
</section></html>
"""
    (args.out / "report.html").write_text(report, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=__doc__.split("\n\n", 1)[1],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("markers", "preprocess", "run", "analyze"):
        command = actions.add_parser(action)
        command.add_argument("--data", type=Path, default=Path("participants"))
        if action in ("markers", "preprocess"):
            command.add_argument("--participant", action="append", help="Process only this ID. Repeat for more.")
        if action != "markers":
            command.add_argument("--clean", type=Path, default=Path("cleaned"))
        if action == "markers":
            command.add_argument("--out", type=Path, required=True, help="New CSV path.")
        if action in ("run", "analyze"):
            command.add_argument("--windows", type=Path, required=True)
            command.add_argument("--out", type=Path, required=True, help="New directory for this run.")
            command.add_argument("--window-seconds", type=float, default=4)
            command.add_argument("--amplitude-uv", type=float, default=150)
            command.add_argument("--strict-amplitude-uv", type=float, default=100)
            command.add_argument("--minimum-baseline", type=int, default=5)
            command.add_argument("--minimum-repeats", type=int, default=8)
            command.add_argument("--minimum-subjects", type=int, default=10)
            command.add_argument("--bootstrap", type=int, default=4999)
            command.add_argument("--vas-bins", type=float, nargs="+", metavar="EDGE")
    args = parser.parse_args(argv)
    mne.set_log_level("WARNING")
    if args.action in ("markers", "preprocess"):
        chosen = list(dict.fromkeys(args.participant)) if args.participant else participants_in(args.data)
        if any(not re.fullmatch(r"SS-P\d+", pid) for pid in chosen):
            parser.error("Participant IDs must have the form SS-P followed by digits.")
        if args.action == "markers":
            if args.out.exists():
                parser.error("Choose a new marker CSV path.")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            inventory(args.data, chosen, args.out)
        else:
            preprocess(args.data, args.clean, chosen)
        return
    if (not np.isfinite([args.window_seconds, args.amplitude_uv, args.strict_amplitude_uv]).all()
            or args.window_seconds < 2 or not 0 < args.strict_amplitude_uv <= args.amplitude_uv
            or min(args.minimum_baseline, args.minimum_repeats, args.minimum_subjects) < 2
            or args.bootstrap < 100):
        parser.error("Use windows ≥2 s, 0 < strict amplitude ≤ primary amplitude, minimum counts ≥2, and bootstrap ≥100.")
    if args.vas_bins is not None and (len(args.vas_bins) < 3 or not np.isfinite(args.vas_bins).all()
                                       or not np.all(np.diff(args.vas_bins) > 0)):
        parser.error("--vas-bins requires at least three finite strictly increasing edges.")
    if args.out.exists():
        parser.error("Choose a new --out directory.")
    windows = stratify(read_windows(args.windows, args.window_seconds), args.vas_bins)
    if args.action == "run":
        preprocess(args.data, args.clean, windows.participant.unique())
    with threadpool_limits(limits=2):
        features, audit = extract_windows(windows, args)
        args.out.mkdir(parents=True, exist_ok=False)
        features.to_csv(args.out / "window_features_and_qc.csv", index=False)
        ratios, assoc = run_analysis(features, args)
        write_report(features, ratios, assoc, args, audit)
    print(f"Completed. Open {args.out / 'report.html'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Error: {error}")
