"""Stage 21: does the Nurovo score track the pain RATING people reported (not just laser energy)?

The Stage 18 score was trained to predict laser_power. Here we ask how well its held-out
(subject-grouped, out-of-fold) value correlates with the reported 0-10 pain rating, and whether
it carries information about perceived pain beyond the stimulus energy itself.

  A. laser-trained score (all 3 schemes) vs rating: pooled, per dataset, within-subject
  B. benchmark: laser_power vs rating (how much of the rating the stimulus alone explains)
  C. does the score add to laser_power?  rating ~ laser_power + score, pooled and WITHIN subject
     (both sides demeaned inside each subject, so between-person offsets cannot leak in), plus the
     within-subject partial correlation of score and rating controlling laser_power
  D. rating-trained score: same pipeline but ranks/weights fit to the (per-dataset z-scored) rating

Ratings outside 0-10 (ds005291 up to 18, ds005292 up to 34) are impossible values and set to NaN.
Labels are matched on (dataset_subject, epoch) with label epoch = feature epoch + 1 (verified:
laser_power agrees on 99.7% of matched trials).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import stage18_review_feature_score as s18

LABELS = "../../lep_eda_output/labels_combined.csv"


def load_Z(features_csv):
    raw = pd.read_csv(features_csv)
    Z = s18.add_delta_z(raw).dropna(subset=["laser_power"]).reset_index(drop=True)
    lab = pd.read_csv(LABELS)
    lab["global_subject"] = lab["dataset"] + "_" + lab["subject"]
    lab["epoch"] = lab["epoch"] - 1
    lab["rating"] = lab["rating"].where(lab["rating"].between(0, 10))
    Z = Z.merge(lab[["global_subject", "epoch", "rating"]], on=["global_subject", "epoch"], how="left")
    Z["rating_z"] = Z.groupby("dataset")["rating"].transform(lambda s: (s - s.mean()) / s.std())
    return Z


def within_subject_stats(d, a, b, ctrl=None, min_trials=10):
    """Mean per-subject Spearman(a, b); with ctrl, the partial correlation controlling ctrl
    (residualize a and b on ctrl inside each subject, then Pearson)."""
    rs = []
    for _, g in d.groupby("global_subject"):
        g = g.dropna(subset=[a, b] + ([ctrl] if ctrl else []))
        if len(g) < min_trials or g[a].nunique() < 3 or g[b].nunique() < 3:
            continue
        if ctrl:
            if g[ctrl].nunique() < 2:
                continue
            x = np.c_[np.ones(len(g)), g[ctrl].values]
            ra = g[a].values - x @ np.linalg.lstsq(x, g[a].values, rcond=None)[0]
            rb = g[b].values - x @ np.linalg.lstsq(x, g[b].values, rcond=None)[0]
            if ra.std() == 0 or rb.std() == 0:
                continue
            r = pearsonr(ra, rb)[0]
        else:
            r = spearmanr(g[a], g[b])[0]
        if np.isfinite(r):
            rs.append(r)
    rs = np.array(rs)
    if len(rs) == 0:
        return np.nan, np.nan, 0
    return rs.mean(), rs.std(ddof=1) / np.sqrt(len(rs)), len(rs)


def r2(y, X):
    X = np.c_[np.ones(len(X)), X]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    return 1 - res.var() / y.var(), beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-csv", default="stage18_features.csv")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--output-prefix", default="stage21")
    a = ap.parse_args()

    Z = load_Z(a.features_csv)
    feats = [f"{f}_z" for f in s18.FEATURES]
    ok = Z["rating"].notna()
    print(f"{len(Z)} trials, {ok.sum()} with a valid rating ({ok.mean():.1%}), "
          f"{Z.loc[ok, 'global_subject'].nunique()} subjects")

    # ---- B. stimulus-only benchmark
    zr = Z[ok]
    print("\n=== B. laser_power vs rating (the stimulus-only ceiling) ===")
    rows = [{"dataset": "ALL", "n": len(zr), "pearson": pearsonr(zr["laser_power"], zr["rating"])[0],
             "spearman": spearmanr(zr["laser_power"], zr["rating"])[0],
             "within_subject_rho": within_subject_stats(zr, "laser_power", "rating")[0]}]
    for ds, g in zr.groupby("dataset"):
        rows.append({"dataset": ds, "n": len(g), "pearson": pearsonr(g["laser_power"], g["rating"])[0],
                     "spearman": spearmanr(g["laser_power"], g["rating"])[0],
                     "within_subject_rho": within_subject_stats(g, "laser_power", "rating")[0]})
    bench = pd.DataFrame(rows)
    print(bench.round(3).to_string(index=False))
    bench.to_csv(f"{a.output_prefix}_laser_vs_rating.csv", index=False)

    # ---- A. laser-trained held-out score vs rating
    cv, oof = s18.cross_validate(Z, feats, a.n_splits)
    for k, v in oof.items():
        Z[f"score_{k}"] = v.values
    res = []
    for scheme in oof:
        col = f"score_{scheme}"
        d = Z[ok]
        for ds, g in [("ALL", d)] + list(d.groupby("dataset")):
            wr, wse, wn = within_subject_stats(g, col, "rating")
            pr, pn, pnn = within_subject_stats(g, col, "rating", ctrl="laser_power")
            res.append({"target": "laser-trained", "scheme": scheme, "dataset": ds, "n": len(g),
                        "pearson_rating": pearsonr(g[col], g["rating"])[0],
                        "spearman_rating": spearmanr(g[col], g["rating"])[0],
                        "pearson_rating_z": pearsonr(g[col], g["rating_z"])[0],
                        "pearson_laser": pearsonr(g[col], g["laser_power"])[0],
                        "within_subj_rho_rating": wr, "within_subj_rho_se": wse, "n_subjects": wn,
                        "within_subj_partial_r_ctrl_laser": pr, "partial_se": pn, "n_subjects_partial": pnn})
    A = pd.DataFrame(res)

    # ---- D. rating-trained score (target = per-dataset z-scored rating)
    Zr = Z[ok].reset_index(drop=True).copy()
    Zr["laser_power_orig"] = Zr["laser_power"]
    Zr["laser_power"] = Zr["rating_z"]           # cross_validate reads the `laser_power` column as the target
    cvr, oofr = s18.cross_validate(Zr, feats, a.n_splits)
    Zr["laser_power"] = Zr["laser_power_orig"]
    res = []
    for scheme, v in oofr.items():
        Zr[f"rscore_{scheme}"] = v.values
        col = f"rscore_{scheme}"
        for ds, g in [("ALL", Zr)] + list(Zr.groupby("dataset")):
            wr, wse, wn = within_subject_stats(g, col, "rating")
            pr, pn, pnn = within_subject_stats(g, col, "rating", ctrl="laser_power")
            res.append({"target": "rating-trained", "scheme": scheme, "dataset": ds, "n": len(g),
                        "pearson_rating": pearsonr(g[col], g["rating"])[0],
                        "spearman_rating": spearmanr(g[col], g["rating"])[0],
                        "pearson_rating_z": pearsonr(g[col], g["rating_z"])[0],
                        "pearson_laser": pearsonr(g[col], g["laser_power"])[0],
                        "within_subj_rho_rating": wr, "within_subj_rho_se": wse, "n_subjects": wn,
                        "within_subj_partial_r_ctrl_laser": pr, "partial_se": pn, "n_subjects_partial": pnn})
    D = pd.DataFrame(res)
    out = pd.concat([A, D], ignore_index=True)
    out.to_csv(f"{a.output_prefix}_score_vs_rating.csv", index=False)

    pd.set_option("display.width", 220)
    show = ["target", "scheme", "pearson_rating", "spearman_rating", "pearson_laser",
            "within_subj_rho_rating", "within_subj_partial_r_ctrl_laser", "n_subjects"]
    print("\n=== A/D. held-out score vs reported rating, ALL datasets pooled ===")
    print(out[out["dataset"] == "ALL"][show].round(3).to_string(index=False))
    print("\n=== per dataset, rank scheme (laser-trained): score vs rating ===")
    print(out[(out["target"] == "laser-trained") & (out["scheme"] == "rank") & (out["dataset"] != "ALL")][
        ["dataset", "n", "pearson_rating", "pearson_laser", "within_subj_rho_rating",
         "within_subj_partial_r_ctrl_laser", "n_subjects"]].round(3).to_string(index=False))
    print("\n=== per dataset, ridge scheme (laser-trained) ===")
    print(out[(out["target"] == "laser-trained") & (out["scheme"] == "ridge") & (out["dataset"] != "ALL")][
        ["dataset", "n", "pearson_rating", "pearson_laser", "within_subj_rho_rating",
         "within_subj_partial_r_ctrl_laser", "n_subjects"]].round(3).to_string(index=False))

    # ---- C. incremental value over the stimulus: pooled and within-subject R^2
    print("\n=== C. does the score add to laser_power? (rating ~ laser_power [+ score_ridge]) ===")
    d = Z[ok].copy()
    inc = []
    for scheme in ("rank", "r_weighted", "ridge"):
        sc = f"score_{scheme}"
        base, _ = r2(d["rating"].values, d[["laser_power"]].values)
        full, beta = r2(d["rating"].values, d[["laser_power", sc]].values)
        dm = d.copy()
        for c in ("rating", "laser_power", sc):          # within-subject: demean inside each subject
            dm[c] = dm[c] - dm.groupby("global_subject")[c].transform("mean")
        wbase, _ = r2(dm["rating"].values, dm[["laser_power"]].values)
        wfull, wbeta = r2(dm["rating"].values, dm[["laser_power", sc]].values)
        inc.append({"scheme": scheme, "R2_laser_only": base, "R2_laser_plus_score": full,
                    "gain_pooled": full - base, "within_R2_laser_only": wbase,
                    "within_R2_laser_plus_score": wfull, "gain_within_subject": wfull - wbase,
                    "within_score_coef_per_SD": wbeta[2] * dm[sc].std()})
    inc = pd.DataFrame(inc)
    inc.to_csv(f"{a.output_prefix}_incremental_r2.csv", index=False)
    print(inc.round(4).to_string(index=False))
    print(f"\nsaved {a.output_prefix}_laser_vs_rating.csv, _score_vs_rating.csv, _incremental_r2.csv")


if __name__ == "__main__":
    main()
