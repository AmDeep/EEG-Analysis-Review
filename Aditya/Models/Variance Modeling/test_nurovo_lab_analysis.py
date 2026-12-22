"""Synthetic checks of nurovo_lab_analysis.py (no lab data needed).

Plants a within-person variance increase with pain in sensorimotor beta and none in
the other features, then checks the study recovers it and writes every output.
Run: python -m pytest test_nurovo_lab_analysis.py -q
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import subprocess
import sys

import matplotlib
matplotlib.use("Agg")

import nurovo_lab_analysis as study

v = study


def synthetic(n_people=12, seed=7):
    rng = np.random.default_rng(seed)
    rows, ratings = [], []
    tasks = {"bp_cuff": 2.5, "tens": 4.0, "cold_pressor": 6.5}
    for i in range(n_people):
        pid = f"SS-P{i + 1:03d}"
        offset = rng.normal(0, 1)
        t0 = 0
        plan = [("rest", "baseline", 40, np.nan)]
        for task, mean in tasks.items():
            rating = float(np.clip(np.round(mean + rng.normal(0, 1.5)), 0, 10))
            ratings.append(dict(participant=pid, task=task, rating=rating))
            plan.append((task, "task", 50, rating))
        for task, kind, n, rating in plan:
            for k in range(n):
                t0 += 2
                feats = {f: offset * 0.3 + rng.normal(0, 1) for f in v.FEATURES}
                for f in v.POSITIVE_FEATURES:
                    feats[f] = float(np.exp(rng.normal(1, 0.3)))
                if kind == "task":
                    feats["sensorimotor_beta"] = offset * 0.3 + rng.normal(0, 1 + 0.25 * rating)
                rows.append(dict(participant=pid, task=task, window_id=f"{task}{k}", kind=kind, end_s=t0,
                                 baseline_group="eyes_open", block="", stop_sample=t0 * 500,
                                 start_sample=(t0 - 2) * 500, trial_fraction=k / (n - 1) if kind == "task" else np.nan,
                                 rating=np.nan, level=np.nan, qc_reason="kept",
                                 max_abs_uv=float(rng.uniform(20, 160)), **feats))
    d = pd.DataFrame(rows)
    d.loc[d.max_abs_uv > 150, "qc_reason"] = "amplitude"
    return d, pd.DataFrame(ratings)


def test_recovers_planted_effect_and_writes_outputs():
    d, ratings = synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "variance_study"
        res = study.run_variance_study(out, d, ratings, bootstrap=499)
        assert res["n_people"] == 12
        comps = pd.read_csv(out / "variance_contrasts.csv")
        hv = comps[(comps.qc == "primary_150uv") & (comps.contrast == "higher_vs_lower_rated")
                   & (comps.variant == "all_windows") & (comps.min_nrs_gap == 1)].set_index("metric")
        assert hv.loc["sensorimotor_beta", "within_ratio"] > 1.5
        assert hv.loc["sensorimotor_beta", "within_q"] < 0.05
        others = hv.drop(index=["sensorimotor_beta", *study.SCORES], errors="ignore")
        assert (others.within_q < 0.05).sum() <= 2
        models = pd.read_csv(out / "nrs_variance_models.csv")
        m = models[(models.qc == "primary_150uv") & (models.metric == "sensorimotor_beta")
                   & (models.outcome == "logvar") & (models.model == "unadjusted")].iloc[0]
        assert m.nrs_within_variance_multiplier_per_nrs > 1
        for name in ["results.md", "spread_by_level.csv", "nrs_summary.json", "person_condition_table.csv",
                     "plots/forest_higher_vs_lower_rated.png", "plots/spread_by_condition.png",
                     "plots/nrs_by_condition.png", "plots/feature_vs_nrs/sensorimotor_beta.png",
                     "plots/variance_vs_nrs/sensorimotor_beta.png",
                     "plots/feature_vs_condition/score_frozen_rating.png"]:
            assert (out / name).exists(), name
        assert "Headline results" in (out / "results.md").read_text(encoding="utf-8")


def test_levels_contrast():
    d, ratings = synthetic(n_people=8, seed=3)
    tens = d[d.task.eq("tens")]
    levels = []
    for pid, g in tens.groupby("participant"):
        mid = g.end_s.median()
        levels += [dict(participant=pid, task="tens", start_s=g.end_s.min() - 2, end_s=mid, level=1),
                   dict(participant=pid, task="tens", start_s=mid, end_s=g.end_s.max(), level=2)]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "vs"
        study.run_variance_study(out, d, ratings, levels=pd.DataFrame(levels), bootstrap=199)
        comps = pd.read_csv(out / "variance_contrasts.csv")
        assert (comps.contrast == "highest_vs_lowest_level").any()
        assert any((out / "plots" / "feature_vs_level").iterdir())


def test_extraction_helpers_and_ridge_refit():
    rng = np.random.default_rng(1)
    feats = study.feature_values(rng.normal(0, 10, (32, 1000)), 500)
    assert set(study.FEATURES) <= set(feats) and all(np.isfinite(feats[f]) for f in study.FEATURES)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        manifest = pd.DataFrame(dict(participant="SS-P001", task=["rest"] * 6 + ["tens"] * 4,
                                     window_id=[f"w{i}" for i in range(10)],
                                     kind=["baseline"] * 6 + ["task"] * 4,
                                     end_s=[2 * (i + 1) for i in range(10)], baseline_group="eyes_open"))
        manifest.to_csv(tmp / "windows.csv", index=False)
        w = study.read_windows(tmp / "windows.csv", 2)
        assert (w.stop_sample - w.start_sample).eq(1000).all()
        g = pd.DataFrame({c: rng.normal(size=30) for c in study.RIDGE_Z_COLUMNS})
        g["global_subject"] = [f"SS-P{i:03d}" for i in range(30)]
        g["task"] = "tens"
        g["rating"] = rng.integers(0, 11, 30)
        g.to_csv(tmp / "ridge_input.csv", index=False)
        study.ridge_main([str(tmp / "ridge_input.csv"), "--input-format", "stage18", "--target", "rating",
                          "--rating-max", "10", "--out", str(tmp / "ridge")])
        assert (tmp / "ridge" / "feature_comparison.csv").exists()


def test_variance_only_command_from_csv():
    d, ratings = synthetic(n_people=8, seed=5)
    names = {"bp_cuff": "BP", "tens": "TENS", "cold_pressor": "COLD"}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        d.to_csv(tmp / "window_features_and_qc.csv", index=False)
        ratings.assign(condition=ratings.task.map(names), pain_0_10=ratings.rating)[
            ["participant", "condition", "pain_0_10"]].to_csv(tmp / "condition_ratings.csv", index=False)
        script = Path(__file__).with_name("nurovo_lab_analysis.py")
        subprocess.run([sys.executable, str(script), "variance", str(tmp / "window_features_and_qc.csv"),
                        str(tmp / "condition_ratings.csv"), "--out", str(tmp / "vs"), "--bootstrap", "199"],
                       check=True, cwd=tmp)
        assert (tmp / "vs" / "results.md").exists()


def write_brainvision(folder, pid, data, fs=500):
    """Minimal BrainVision writer: numeric channel names 1..32, float32 multiplexed, microvolts."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{pid}.eeg").write_bytes((data.T * 1e6).astype("<f4").tobytes())
    chans = "\n".join(f"Ch{i}={i},,1,µV" for i in range(1, data.shape[0] + 1))
    (folder / f"{pid}.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\nCodepage=UTF-8\n"
        f"DataFile={pid}.eeg\nMarkerFile={pid}.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        f"NumberOfChannels={data.shape[0]}\nSamplingInterval={int(1e6 / fs)}\n[Binary Infos]\n"
        f"BinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\n{chans}\n", encoding="utf-8")
    (folder / f"{pid}.vmrk").write_text(
        "Brain Vision Data Exchange Marker File Version 1.0\n[Common Infos]\nCodepage=UTF-8\n"
        f"DataFile={pid}.eeg\n[Marker Infos]\nMk1=New Segment,,1,1,0\n", encoding="utf-8")


def test_full_run_from_recordings(monkeypatch, tmp_path):
    """Synthetic BrainVision + reviewed FIF/QC -> the full 'run' command (skip GUI)."""
    import json
    import mne
    rng = np.random.default_rng(11)
    fs, n_people = 500, 6
    plan = [("rest", "baseline", 12)] + [(t, "task", 10) for t in ("bp_cuff", "tens", "cold_pressor")]
    if True:
        tmp = tmp_path
        monkeypatch.chdir(tmp)
        manifest, ratings = [], []
        for i in range(n_people):
            pid = f"SS-P{i + 1:03d}"
            segs, t = [], 0
            for task, kind, n in plan:
                rating = 0 if kind == "baseline" else int(rng.integers(1, 10))
                if kind == "task":
                    ratings.append(dict(participant=pid, condition={"bp_cuff": "BP", "tens": "TENS",
                                                                    "cold_pressor": "COLD"}[task], pain_0_10=rating))
                for k in range(n):
                    seg = rng.normal(0, 8e-6, (32, 2 * fs))
                    tt = np.arange(2 * fs) / fs
                    seg += (1 + 0.3 * rating * rng.random()) * 5e-6 * np.sin(2 * np.pi * 20 * tt + rng.random() * 6)
                    segs.append(seg)
                    t += 2
                    manifest.append(dict(participant=pid, task=task, window_id=f"{task}{k}", kind=kind, end_s=t,
                                         baseline_group="eyes_open"))
            data = np.concatenate(segs, axis=1)
            write_brainvision(tmp / "participants" / pid, pid, data, fs)
            raw = mne.io.RawArray(data, mne.create_info(study.CHANNELS, fs, "eeg"), verbose=False)
            raw.set_eeg_reference("average", verbose=False)
            clean = tmp / "cleaned" / pid
            clean.mkdir(parents=True)
            raw.save(clean / f"{pid}_preprocessed_raw.fif", verbose=False)
            (clean / f"{pid}_QC.json").write_text(json.dumps(dict(
                participant=pid, main_filter_hz=[0.1, 100.0], default_60hz_notch=False,
                final_reference="average EEG reference", interpolated_channels=["F3"], bad_channels=["F3"],
                bad_periods=[], workflow_version="lab-eeg-variance-1")))
        pd.DataFrame(manifest).to_csv("windows_draft.csv", index=False)
        pd.DataFrame(ratings).to_csv("condition_ratings.csv", index=False)
        study.main(["run", "--skip-preprocess", "--out", "results", "--bootstrap", "199",
                    "--min-windows", "5", "--min-people", "3"])
        out = tmp / "results"
        audit = pd.read_csv(out / "participant_audit.csv")
        assert audit.status.eq("included").all(), audit
        assert (out / "window_features_and_qc.csv").exists()
        assert (out / "primary" / "condition_features.csv").exists()
        assert (out / "variance_study" / "results.md").exists()
        assert "Variance study completed" in (out / "notes.txt").read_text()
