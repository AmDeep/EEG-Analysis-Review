"""Compare resting EEG variance at visits with different patient-reported NRS."""

import csv
from pathlib import Path

import numpy as np
from scipy import stats

from extract_heitmann import BANDS, CACHE, ROOT
from variance import adjust_fdr, cells, interval, paired_cells, paired_stats, unpaired_stats


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def load_data():
    with (ROOT / "heitmann_participants.tsv").open(newline="", encoding="utf-8-sig") as handle:
        cohort = {row["participant_id"]: row for row in csv.DictReader(handle, delimiter="\t")}
    windows = []
    for path in sorted(CACHE.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            windows.extend(csv.DictReader(handle))
    if not windows:
        raise ValueError("No extracted EEG windows.")
    for row in windows:
        row.update({key: float(row[key]) for key in (*BANDS, "artifact_uv", "seconds")})
    return cohort, windows


def change_association(grouped, metric, order, pain, minimum):
    changes = []
    for person in sorted(pain):
        start, end = (grouped.get((metric, person, order[person][visit], None), ()) for visit in (0, 1))
        if min(len(start), len(end)) < minimum:
            continue
        va, vb = np.var(start, ddof=1), np.var(end, ddof=1)
        if min(va, vb) > 0:
            changes.append((pain[person][1] - pain[person][0], np.log(vb / va)))
    result = {"n_people": len(changes)}
    if len(changes) >= 10:
        x, y = np.asarray(changes).T
        correlation = stats.spearmanr(x, y)
        indices = np.random.default_rng(2301).integers(len(x), size=(4999, len(x)))
        xr, yr = stats.rankdata(x[indices], axis=1), stats.rankdata(y[indices], axis=1)
        xr -= xr.mean(axis=1, keepdims=True)
        yr -= yr.mean(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (xr * yr).sum(axis=1) / np.sqrt((xr * xr).sum(axis=1) * (yr * yr).sum(axis=1))
        lo, hi = interval(draws)
        result.update(rho=correlation.statistic, rho_ci_low=lo, rho_ci_high=hi, rho_p=correlation.pvalue)
    return result


def baseline_groups(grouped, cohort, metric, minimum):
    groups = ([], [])
    for person, patient in cohort.items():
        nrs = patient["avg_pain_BL"]
        values = grouped.get((metric, person, 0, None), ())
        if nrs == "n/a" or len(values) < minimum:
            continue
        spread = np.var(values, ddof=1)
        if spread > 0:
            groups[int(float(nrs) >= 6)].append((np.mean(values), np.log(spread)))
    return unpaired_stats(*groups)


def main():
    cohort, windows = load_data()
    pain = {person: (float(row["avg_pain_BL"]), float(row["avg_pain_FU"]))
            for person, row in cohort.items() if "n/a" not in (row["avg_pain_BL"], row["avg_pain_FU"])}
    # For a tie the visit index gives a unique cell, used only for the signed-change analysis.
    order = {person: ((0, 1) if values[0] <= values[1] else (1, 0)) for person, values in pain.items()}
    durations = ((5, 8), (10, 5))
    ratio_rows, change_rows, baseline_rows = [], [], []
    for seconds, minimum in durations:
        for cutoff in (150, 100):
            retained = [r for r in windows if r["seconds"] == seconds and r["artifact_uv"] <= cutoff]
            data = [(r["participant"], order[r["participant"]][r["visit"] == "ses-followup"], None, r)
                    for r in retained if r["participant"] in pain]
            grouped = cells(data, BANDS)
            baseline = cells([(r["participant"], 0, None, r) for r in retained if r["visit"] == "ses-baseline"], BANDS)
            family = [dict(seconds=seconds, cutoff_uv=cutoff, feature=m,
                           **baseline_groups(baseline, cohort, m, minimum)) for m in BANDS]
            adjust_fdr(family, ("between_p", "within_p"))
            baseline_rows.extend(family)
            family = [dict(seconds=seconds, cutoff_uv=cutoff, feature=m,
                           **change_association(grouped, m, order, pain, minimum)) for m in BANDS]
            adjust_fdr(family, ("rho_p",))
            change_rows.extend(family)
            for gap in (1, 2):
                for subset in ("all_diagnoses", "chronic_back_pain"):
                    people = {p for p, (a, b) in pain.items() if abs(b - a) >= gap
                              and (subset == "all_diagnoses" or cohort[p]["diagnosis"] == "CBP")}
                    family = [dict(seconds=seconds, cutoff_uv=cutoff, nrs_gap=gap, subgroup=subset, feature=m,
                                   **paired_stats(*paired_cells(grouped, m, people, (None,), minimum))) for m in BANDS]
                    adjust_fdr(family, ("between_p", "within_p"))
                    ratio_rows.extend(family)
    write_csv(ROOT / "heitmann_paired_variance.csv", ratio_rows)
    write_csv(ROOT / "heitmann_nrs_change.csv", change_rows)
    write_csv(ROOT / "heitmann_baseline_groups.csv", baseline_rows)
    print(f"Used {len(windows)} retained windows from {len({(r['participant'], r['visit']) for r in windows})} scans.")


if __name__ == "__main__":
    main()
