"""Stage 20b: isolate the personal-baseline normalization from Stage 20's model F.

Same data, folds and model as stage20_baseline_personalization.py, with NO dataset label
and NO profile (neither is available or meaningful for a new patient on one device):
  A_trial       14 features vs. this trial's own 1 s baseline (Stage 18/19 convention)
  G_personal_z  14 features vs. the person's whole baseline distribution
  H_both        A + G
Within-person Spearman rho (score vs. target across that person's own trials) is compared
per person with a paired Wilcoxon test: it ignores per-person offsets, so it can't be
inflated by study identity.

    python stage20b_personal_z_ablation.py
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.model_selection import GroupKFold

import stage18_review_feature_score as s18
from stage20_baseline_personalization import TARGETS, TRIAL, N_SPLITS, hgb, load, metrics

PZ = [f"{f}_pz" for f in s18.FEATURES]
SETS = {"A_trial": TRIAL, "G_personal_z": PZ, "H_both": TRIAL + PZ}


def per_person_rho(df, p, y):
    d = pd.DataFrame({"s": df["global_subject"], "p": p, "y": y})
    out = {s: spearmanr(g["p"], g["y"])[0] for s, g in d.groupby("s") if g["y"].nunique() >= 3}
    return pd.Series(out).dropna()


def main():
    df, _, _ = load()
    rows, tests = [], []
    for target, tol in TARGETS.items():
        y = df[target].to_numpy(float)
        oof = {k: np.zeros(len(df)) for k in SETS}
        for tr, te in GroupKFold(n_splits=N_SPLITS).split(df, y, df["global_subject"]):
            for name, cols in SETS.items():
                X = df[cols].to_numpy(float)
                oof[name][te] = hgb().fit(X[tr], y[tr]).predict(X[te])
        for name, p in oof.items():
            rows.append({"target": target, "model": name, **metrics(p, y, tol, df["global_subject"].to_numpy())})
        a = per_person_rho(df, oof["A_trial"], y)
        for name in ("G_personal_z", "H_both"):
            b = per_person_rho(df, oof[name], y).reindex(a.index)
            tests.append({"target": target, "compare": f"{name} vs A_trial", "n_people": len(a),
                          "mean_rho_A": a.mean(), "mean_rho_new": b.mean(), "people_improved": float((b > a).mean()),
                          "wilcoxon_p": wilcoxon(b, a).pvalue})
        df[[f"pred_{target}_{n}" for n in oof]] = np.column_stack(list(oof.values()))
    pd.DataFrame(rows).to_csv("stage20b_cv_results.csv", index=False)
    pd.DataFrame(tests).to_csv("stage20b_within_person_tests.csv", index=False)
    df[["dataset", "global_subject", "epoch", "laser_power", "rating"]
       + [c for c in df.columns if c.startswith("pred_")]].to_csv("stage20b_oof_predictions.csv", index=False)
    pd.set_option("display.width", 170)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(tests).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
