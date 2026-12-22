"""Reanalyze Coll contact-heat trials by administered level and by rating within level."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import stdev

import numpy as np

from analyze_heitmann import write_csv
from variance import adjust_fdr, cells, paired_cells, paired_stats


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "stage27_coll" / "features_combined_1s.csv"
METRICS = ("theta_cz", "sensorimotor_alpha", "sensorimotor_beta", "gamma_cz", "n2p2_amplitude")


def number(value):
    return float(value) if value else np.nan


def normalized(rows, amplitude):
    qc = "qc_keep_100uv" if amplitude == 100 else "qc_keep"
    kept = [r for r in rows if r[qc] == "True"]
    baselines = defaultdict(list)
    for row in kept:
        for feature in METRICS:
            baseline = number(row[feature + "_baseline"])
            if np.isfinite(baseline):
                baselines[row["global_subject"], feature].append(baseline)
    scales = {key: stdev(values) for key, values in baselines.items() if len(values) >= 8}
    normalized_rows = []
    for row in kept:
        person = row["global_subject"]
        features = {"rating": number(row["rating"])}
        for feature in METRICS:
            sd = scales.get((person, feature), np.nan)
            delta = number(row[feature + "_response"]) - number(row[feature + "_baseline"])
            features[feature] = delta / sd if sd > 0 else np.nan
        normalized_rows.append((person, int(row["intensity_level"]), row["flicker"], features))
    return normalized_rows


def contrast(data, name, dose, cutoff, flicker_mode):
    rating_based = dose is not None
    metrics = METRICS if rating_based else (*METRICS, "rating")
    data = [r for r in data if not rating_based or r[1] == dose]
    if flicker_mode == "no_flicker":
        data = [r for r in data if r[2] == "control"]
    covariates = tuple(sorted({r[2] for r in data})) if flicker_mode == "balanced" else (None,)
    people = {r[0] for r in data}
    eligible = []
    for person, level, flicker, values in data:
        if rating_based and not (0 <= values["rating"] <= 3 or 5 <= values["rating"] <= 10):
            continue
        stratum = int(values["rating"] >= 5) if rating_based else level - 1
        eligible.append((person, stratum, flicker if flicker_mode == "balanced" else None, values))
    grouped = cells(eligible, metrics)
    minimum = 3 if flicker_mode == "balanced" else 8
    family = [dict(contrast=name, cutoff_uv=cutoff, flicker=flicker_mode, min_trials_per_cell=minimum,
                   feature=m, **paired_stats(*paired_cells(grouped, m, people, covariates, minimum))) for m in metrics]
    adjust_fdr(family, ("between_p", "within_p"))
    return family


def main():
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        data = list(csv.DictReader(handle))
    keys = {(r["global_subject"], r["epoch"]) for r in data}
    if len(keys) != len(data) or {r["intensity_level"] for r in data} != {"1", "2"}:
        raise ValueError("Unexpected trial identity or dose labels.")
    results = []
    for cutoff in (150, 100):
        rows = normalized(data, cutoff)
        for flicker in ("pooled", "balanced", "no_flicker"):
            for name, dose in (("administered_temperature", None), ("reported_pain_at_low_dose", 1),
                               ("reported_pain_at_high_dose", 2)):
                results.extend(contrast(rows, name, dose, cutoff, flicker))
    write_csv(ROOT / "coll_dose_and_rating_variance.csv", results)
    print(f"Processed {len(data)} trials from {len({r['global_subject'] for r in data})} participants.")


if __name__ == "__main__":
    main()
