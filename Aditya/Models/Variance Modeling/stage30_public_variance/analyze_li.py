"""Compare high/low trial variance in Li et al.'s published trial table.

Download the input member from https://doi.org/10.5281/zenodo.18503056.
Run `python stage30_public_variance/analyze_li.py` to write variance_ratios.csv.
"""

import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, quantiles, variance


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data_with_postpain_prestim_lmm_new.csv"
METRICS = {
    "lepamp": "Exported time-domain LEP amplitude",
    "lep_pp": "Low-frequency LEP power",
    "alpha_pp2": "Poststimulus alpha power",
    "gamma_pp": "Poststimulus gamma power",
    "intensity": "Reported pain intensity",
}
DOSES = ("LowPain", "HighPain")
CUES = ("LowCue", "HighCue")
MIN_PER_CELL = 8
BOOTSTRAPS = 4999


def read_trials(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        trials = list(csv.DictReader(source))
    keys = {(row["pid"], row["trialintask"]) for row in trials}
    if len(keys) != len(trials):
        raise ValueError("Participant and trial number must uniquely identify a row.")
    if {row["painname"] for row in trials} != set(DOSES):
        raise ValueError("Unexpected administered dose labels.")
    if {row["cuename"] for row in trials} != set(CUES):
        raise ValueError("Unexpected expectation cue labels.")
    return trials


def trial_cells(trials, metric, cue_balanced):
    cells = defaultdict(list)
    for row in trials:
        value = row[metric].strip()
        if value in {"", "NA", "NaN"}:
            continue
        reading = float(value)
        if math.isfinite(reading):
            cue = row["cuename"] if cue_balanced else "pooled"
            cells[row["pid"], row["painname"], cue].append(reading)
    return cells


def participant_summaries(trials, metric, cue_balanced):
    cells = trial_cells(trials, metric, cue_balanced)
    cues = CUES if cue_balanced else ("pooled",)
    summaries = []
    for participant in sorted({row["pid"] for row in trials}):
        low, high = ([cells.get((participant, dose, cue), []) for cue in cues] for dose in DOSES)
        if any(len(values) < MIN_PER_CELL for values in low + high):
            continue
        low_mean, high_mean = (fmean(map(fmean, groups)) for groups in (low, high))
        low_var, high_var = (fmean(map(variance, groups)) for groups in (low, high))
        if min(low_var, high_var) <= 0:
            continue
        summaries.append((low_mean, high_mean, low_var, high_var, sum(map(len, low + high))))
    return summaries


def variance_ratios(low_means, high_means, log_ratios):
    # A sampled participant contributes both doses and both variance outcomes.
    low_spread = variance(low_means)
    if low_spread <= 0:
        raise ValueError("Between-person variance at the lower level is zero.")
    across = variance(high_means) / low_spread
    within = math.exp(fmean(log_ratios))
    return across, within, across / within


def summarize(trials, metric, cue_balanced):
    values = participant_summaries(trials, metric, cue_balanced)
    low, high, low_var, high_var, counts = zip(*values)
    logs = [math.log(b) - math.log(a) for a, b in zip(low_var, high_var)]
    estimates = variance_ratios(low, high, logs)
    rng = random.Random(2301)
    population = range(len(values))
    bootstrap = []
    for _ in range(BOOTSTRAPS):
        indices = rng.choices(population, k=len(values))
        bootstrap.append(variance_ratios([low[i] for i in indices], [high[i] for i in indices],
                                         [logs[i] for i in indices]))
    result = {
        "analysis": "cue_balanced" if cue_balanced else "pooled_cues",
        "feature": METRICS[metric], "source_column": metric,
        "participants": len(values), "trials": sum(counts),
        "median_standardized_mean_difference": median(
            (b - a) / math.sqrt((v1 + v2) / 2) for a, b, v1, v2 in zip(low, high, low_var, high_var)
        ),
    }
    outcomes = ("between", "within", "between_over_within")
    for name, estimate, draws in zip(outcomes, estimates, zip(*bootstrap)):
        cutoffs = quantiles(draws, n=40, method="inclusive")
        result.update({f"{name}_ratio": estimate, f"{name}_ci_low": cutoffs[0], f"{name}_ci_high": cutoffs[-1]})
    return result


def main():
    trials = read_trials(SOURCE)
    results = [summarize(trials, metric, balanced) for balanced in (True, False) for metric in METRICS]
    with (ROOT / "variance_ratios.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
