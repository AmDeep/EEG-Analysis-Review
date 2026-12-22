"""Compare EEG variance before and after fixed-temperature contact heat, and by NRS."""

import csv
from pathlib import Path

import numpy as np

from analyze_heitmann import write_csv
from variance import adjust_fdr, cells, paired_cells, paired_stats, unpaired_stats


ROOT = Path(__file__).resolve().parent
BANDS = ("EEG_delta", "EEG_theta", "EEG_alpha", "EEG_beta", "EEG_gamma")
COHORTS = ("CRPS", "LBP", "SCI_NP", "HC")


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def contrast(trials, people, name, transform, block_balanced):
    observations = []
    for row in trials:
        if row["id"] not in people:
            continue
        evoked = int(row["pain"])
        if name == "higher_vs_lower_trial_nrs":
            if not evoked or not (0 <= row["NRS"] <= 3 or 5 <= row["NRS"] <= 10):
                continue
            level = int(row["NRS"] >= 5)
        else:
            level = evoked
        observations.append((row["id"], level, row["B"] if block_balanced else None, transform(row)))
    grouped = cells(observations, BANDS)
    covariates, minimum = (("1", "2"), 4) if block_balanced else ((None,), 8)
    return [dict(feature=m, **paired_stats(*paired_cells(grouped, m, people, covariates, minimum))) for m in BANDS]


def background_pain(trials, patients, subjects, label, transform):
    observations = [(r["id"], 0, None, transform(r)) for r in trials if r["id"] in patients and r["pain"] == "0"]
    grouped = cells(observations, BANDS)
    results = []
    for metric in BANDS:
        groups = ([], [])
        for person in sorted(patients):
            rating = subjects[person][label]
            values = grouped.get((metric, person, 0, None), ())
            if not rating or len(values) < 8:
                continue
            v = np.var(values, ddof=1)
            if v > 0:
                groups[int(float(rating) >= 6)].append((np.mean(values), np.log(v)))
        results.append(dict(feature=metric, **unpaired_stats(*groups)))
    return results


def main():
    subjects = {r["id"]: r for r in read(ROOT / "raspopovic_subjects_minimal.csv")}
    trials = [r for r in read(ROOT / "raspopovic_eeg_trials.csv") if r["Area"] == "1"]
    keys = {(r["id"], r["B"], r["iTrial"], r["pain"]) for r in trials}
    if len(keys) != len(trials) or {r["pain"] for r in trials} != {"0", "1"}:
        raise ValueError("Unexpected trial identity or phase labels.")
    for row in trials:
        row.update({name: float(row[name]) for name in (*BANDS, "NRS")})
    available = {r["id"] for r in trials}
    cohorts = {label: {p for p in available if subjects[p][f"cohort_{label}"] == "1"} for label in COHORTS}
    cohorts["all_patients"] = set.union(*(cohorts[label] for label in COHORTS if label != "HC"))
    results = []
    for scale, transform in (("log10", lambda r: {m: np.log10(r[m]) if r[m] > 0 else np.nan for m in BANDS}),
                             ("original", lambda r: r)):
        for cohort, people in cohorts.items():
            for name in ("heat_vs_intertrial_baseline", "higher_vs_lower_trial_nrs"):
                for balanced in (False, True):
                    family = contrast(trials, people, name, transform, balanced)
                    adjust_fdr(family, ("between_p", "within_p"))
                    results.extend(dict(contrast=name, cohort=cohort, scale=scale,
                                        block="balanced" if balanced else "pooled", **r) for r in family)
        for label in ("NRS_now", "NRS_avg4wk"):
            family = background_pain(trials, cohorts["all_patients"], subjects, label, transform)
            adjust_fdr(family, ("between_p", "within_p"))
            results.extend(dict(contrast=f"clinical_{label}_during_intertrial_baseline", cohort="all_patients",
                                scale=scale, block="pooled", **r) for r in family)
    write_csv(ROOT / "fixed_heat_2024_variance.csv", results)
    print(f"Used {len(trials)} phase windows at the selected body area from {len(available)} people.")


if __name__ == "__main__":
    main()
