"""How many trials per person would Coll need to show higher within-person variance on
higher-rated trials at the same temperature?

Uses the same loading, 150 uV QC and baseline normalisation as analyze_contact_heat.py.
For each feature it estimates, from the Coll data:
  c    sampling noise of one person's log variance ratio, via within-person label permutation
       (var of log ratio ~= c * (1/(n_lo-1) + 1/(n_hi-1)); c = 2 for Gaussian data)
  tau2 true between-person spread of the log ratio (observed variance minus sampling noise)
Then a one-sample test across N people on per-person log ratios has
  SE = sqrt((tau2 + 2c/(n-1)) / N)   with n trials in each rating group.
Power is computed for target ratios 1.3 and 1.7 (the fixed 52 C heat result), at a
two-sided alpha of 0.01 (roughly a Benjamini-Hochberg q of 0.05 across 5 features).
It also reports how many trials per temperature a typical person needs to produce n
trials in each rating group, given Coll participants' own rating distributions.

Run: python power_coll_rating_variance.py   -> power_coll_rating_variance.csv / .txt
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import analyze_contact_heat as ach

ROOT = Path(__file__).resolve().parent
ALPHA = 0.01
TARGETS = (1.3, 1.7)
rng = np.random.default_rng(3101)


def load():
    with ach.SOURCE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return ach.normalized(rows, 150)


def power(delta, tau2, c, n, N):
    se = np.sqrt((tau2 + 2 * c / (n - 1)) / N)
    z = stats.norm.ppf(1 - ALPHA / 2)
    return stats.norm.cdf(abs(delta) / se - z)


def main():
    data = load()
    cells = defaultdict(lambda: defaultdict(list))   # (person, level) -> group -> list of feature dicts
    for person, level, _, values in data:
        r = values["rating"]
        if np.isfinite(r):
            cells[person, level]["all"].append(values)
            if r <= 3:
                cells[person, level]["lo"].append(values)
            elif r >= 5:
                cells[person, level]["hi"].append(values)
    out, text = [], []
    # Rating mix per person and temperature.
    for level in (1, 2):
        mix = [(len(g["lo"]), len(g["hi"]), len(g["all"])) for (p, lv), g in cells.items() if lv == level]
        lo, hi, tot = map(np.array, zip(*mix))
        both = (lo > 0) & (hi > 0)
        frac_min = np.minimum(lo, hi)[both] / tot[both]
        text.append(f"Temperature level {level}: {len(mix)} people, median {np.median(tot):.0f} rated trials each. "
                    f"{both.sum()} people gave both a 0-3 and a 5-10 rating; for them the rarer group is a median "
                    f"{np.median(frac_min):.0%} of trials (IQR {np.quantile(frac_min, .25):.0%}-{np.quantile(frac_min, .75):.0%}). "
                    f"People with >=8 in both groups: {int(((lo >= 8) & (hi >= 8)).sum())}.")
        for n in (8, 15, 20, 30, 40):
            need = n / frac_min
            text.append(f"   n={n} per group needs a median {np.median(need):.0f} trials per person at this temperature "
                        f"(75th percentile {np.quantile(need, .75):.0f}); people already meeting it: "
                        f"{int(((lo >= n) & (hi >= n)).sum())}")
    # Noise and heterogeneity per feature, from people with >=8 trials in both groups at either level.
    text.append("")
    for metric in ach.METRICS:
        obs, perm_c = [], []
        for key, g in cells.items():
            lo = np.array([v[metric] for v in g["lo"]], float)
            hi = np.array([v[metric] for v in g["hi"]], float)
            lo, hi = lo[np.isfinite(lo)], hi[np.isfinite(hi)]
            if len(lo) < 8 or len(hi) < 8:
                continue
            obs.append(np.log(hi.var(ddof=1) / lo.var(ddof=1)))
            pooled = np.concatenate([lo, hi])
            null = []
            for _ in range(400):
                s = rng.permutation(pooled)
                null.append(np.log(s[len(lo):].var(ddof=1) / s[:len(lo)].var(ddof=1)))
            perm_c.append(np.var(null) / (1 / (len(lo) - 1) + 1 / (len(hi) - 1)))
        obs = np.array(obs)
        c = float(np.mean(perm_c))
        row =dict(feature=metric, n_people_cells=len(obs), observed_within_ratio=float(np.exp(obs.mean())),
                   observed_sd_log_ratio=float(obs.std(ddof=1)), noise_constant_c=c)
        out.append(row)
    # Recompute tau2 with actual cell sizes.
    for row in out:
        metric = row["feature"]
        sampling, logs = [], []
        for key, g in cells.items():
            lo = np.array([v[metric] for v in g["lo"]], float)
            hi = np.array([v[metric] for v in g["hi"]], float)
            lo, hi = lo[np.isfinite(lo)], hi[np.isfinite(hi)]
            if len(lo) < 8 or len(hi) < 8:
                continue
            logs.append(np.log(hi.var(ddof=1) / lo.var(ddof=1)))
            sampling.append(row["noise_constant_c"] * (1 / (len(lo) - 1) + 1 / (len(hi) - 1)))
        tau2 = max(0.0, np.var(logs, ddof=1) - np.mean(sampling))
        row["tau2_between_person"] = tau2
        row["tau2_lower_bound_used"] = tau2 == 0.0
        for target in TARGETS:
            d = np.log(target)
            for N in (20, 40, 80):
                ns = [n for n in range(5, 2001) if power(d, tau2, row["noise_constant_c"], n, N) >= 0.8]
                row[f"n_per_group_for_80pct_R{target}_N{N}"] = ns[0] if ns else np.nan
            row[f"power_R{target}_N20_n8"] = float(power(d, tau2, row["noise_constant_c"], 8, 20))
            row[f"max_power_R{target}_N20_infinite_trials"] = float(power(d, tau2, row["noise_constant_c"], 1e9, 20))
    with (ROOT / "power_coll_rating_variance.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for row in out:
        text.append(f"{row['feature']}: c={row['noise_constant_c']:.2f}, tau2={row['tau2_between_person']:.3f}, "
                    f"observed ratio {row['observed_within_ratio']:.2f} ({row['n_people_cells']} person-temperature cells). "
                    f"n per group for 80% power, ratio 1.7: N=20 -> {row['n_per_group_for_80pct_R1.7_N20']}, "
                    f"N=40 -> {row['n_per_group_for_80pct_R1.7_N40']}; ratio 1.3: N=20 -> {row['n_per_group_for_80pct_R1.3_N20']}, "
                    f"N=40 -> {row['n_per_group_for_80pct_R1.3_N40']}, N=80 -> {row['n_per_group_for_80pct_R1.3_N80']}. "
                    f"Power now (N=20, n=8): 1.7 -> {row['power_R1.7_N20_n8']:.0%}, 1.3 -> {row['power_R1.3_N20_n8']:.0%}.")
    (ROOT / "power_coll_rating_variance.txt").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
