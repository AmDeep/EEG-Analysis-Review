"""Stage 22: do people who got the SAME laser intensity get similar Nurovo scores?

Uses the held-out (subject-grouped, out-of-fold) Stage 18 scores, uncapped scale (50 +/- 10 per SD).
  1. eta^2: share of score variance explained by laser level (Stage 3's consistency number)
  2. spread at fixed intensity vs. the shift between intensities (SD within level, level-to-level step)
  3. person-to-person: variance of a person's average score around the level mean (stable personal offset
     vs. trial noise), ICC, and the split-half reliability of a person's offset -- within-subject datasets only
  4. AUC: chance a random trial at high intensity out-scores a random trial at low intensity from a DIFFERENT person
"""
import numpy as np, pandas as pd
from scipy.stats import f_oneway
import stage18_review_feature_score as s18

raw = pd.read_csv("stage18_features.csv")
Z = s18.add_delta_z(raw).dropna(subset=["laser_power"]).reset_index(drop=True)
feats = [f"{f}_z" for f in s18.FEATURES]
_, oof = s18.cross_validate(Z, feats, 5)
rows = []

def eta2(d):
    gs = [g.values for _, g in d.groupby("laser_power")["score"] if len(g) > 1]
    gm = d["score"].mean()
    return sum(len(g) * (g.mean() - gm) ** 2 for g in gs) / ((d["score"] - gm) ** 2).sum()

def auc(a, b):  # P(a > b), ties half
    ranks = pd.Series(np.r_[a, b]).rank().values
    return (ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))

for scheme, s in oof.items():
    Z["score"] = 50 + 10 * (s - s.mean()) / s.std()
    sets = {"ALL (9 datasets)": Z, "ds005473 (15 levels, within-subj)": Z[Z.dataset == "ds005473"],
            "ds005293 (8 levels, within-subj)": Z[Z.dataset == "ds005293"],
            "7 between-subj datasets": Z[~Z.dataset.isin(["ds005473", "ds005293"])]}
    for name, d in sets.items():
        lv = d.groupby("laser_power")["score"].agg(["mean", "std", "count"])
        lo, hi = d[d.laser_power <= 2.0], d[d.laser_power >= 4.0]
        r = {"scheme": scheme, "subset": name, "n_trials": len(d), "n_subjects": d.global_subject.nunique(),
             "eta2": eta2(d), "mean_SD_within_level": d.groupby("laser_power")["score"].std().mean(),
             "slope_per_J": np.polyfit(d.laser_power, d.score, 1)[0]}
        if len(lo) > 20 and len(hi) > 20:
            # exclude same-person pairs by comparing subject-disjoint samples
            lo_s = set(lo.global_subject); hi = hi[~hi.global_subject.isin(lo_s)] if name.startswith("7") or name.startswith("ALL") else hi
            r["auc_>=4J_vs_<=2J"] = auc(hi.score.values, lo.score.values)
            r["n_lo"], r["n_hi"] = len(lo), len(hi)
        if name.startswith("ds"):
            d = d.assign(resid=d.score - d.groupby("laser_power")["score"].transform("mean"))
            sub = d.groupby("global_subject")["resid"].agg(["mean", "var", "count"])
            vb = sub["mean"].var() - (sub["var"] / sub["count"]).mean()       # variance of true personal offset
            vw = sub["var"].mean()
            r["icc_person_offset"] = vb / (vb + vw)
            r["SD_personal_offset"] = np.sqrt(max(vb, 0)); r["SD_trial_noise"] = np.sqrt(vw)
            a = d[d.epoch % 2 == 0].groupby("global_subject")["resid"].mean(); b = d[d.epoch % 2 == 1].groupby("global_subject")["resid"].mean()
            r["split_half_offset_r"] = a.corr(b.reindex(a.index))
        rows.append(r)

out = pd.DataFrame(rows); out.to_csv("stage22_consistency.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False))
# per-level table for the clean within-subject dataset
Z["score"] = 50 + 10 * (oof["ridge"] - oof["ridge"].mean()) / oof["ridge"].std()
t = Z[Z.dataset == "ds005473"].groupby("laser_power")["score"].agg(["mean", "std", lambda s: s.quantile(.1), lambda s: s.quantile(.9)]).round(1)
t.columns = ["mean", "SD", "p10", "p90"]; print("\nds005473, ridge, by laser level:\n", t.to_string())
