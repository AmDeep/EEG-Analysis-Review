"""Stage 20c: accuracy when a reading averages k stimuli from the same person at the same
laser level (disjoint random chunks of k held-out trials), for Stage 20b's models.

    python stage20c_averaging.py
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

d = pd.read_csv("stage20b_oof_predictions.csv")
rows = []
for target, tol in (("laser_power", 0.5), ("rating", 1.0)):
    for model in ("A_trial", "H_both"):
        p = f"pred_{target}_{model}"
        for k in (1, 3, 5, 10):
            rng, out = np.random.default_rng(0), []
            for _, g in d.groupby(["global_subject", "laser_power"]):
                idx = rng.permutation(len(g))
                for c in range(len(g) // k):
                    s = g.iloc[idx[c * k:(c + 1) * k]]
                    out.append((s[p].mean(), s[target].mean()))
            a = np.array(out)
            e = a[:, 0] - a[:, 1]
            rows.append({"target": target, "model": model, "k_trials": k, "n_readings": len(a),
                         "pearson_r": pearsonr(a[:, 0], a[:, 1])[0], "mae": np.abs(e).mean(),
                         "within_tol": np.mean(np.abs(e) <= tol), "tol": tol})
r = pd.DataFrame(rows)
r.to_csv("stage20c_averaging_results.csv", index=False)
print(r.round(3).to_string(index=False))
