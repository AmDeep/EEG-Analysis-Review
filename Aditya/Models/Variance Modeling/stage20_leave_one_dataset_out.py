"""Stage 20: leave-one-DATASET-out (LODO) validation of the Nurovo pain score.

For each held-out dataset everything is fit on the other datasets only: feature ranks/signs,
standardization mu/sd, r-weights, ridge weights, and the uncapped calibration
50 + 10*(raw - mean_train)/SD_train. Configs: stage18 14-feature set, stage19 C3+Cz+C4, Cz.
"""
import itertools
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import stage18_review_feature_score as s18
import stage19_channel_scheme_anova as s19

SCHEMES = ["rank", "r_weighted", "ridge"]
CV_REF = {  # subject-grouped 5-fold CV pooled r (from task brief)
    ("stage18_14", "rank"): 0.294, ("stage18_14", "r_weighted"): 0.325, ("stage18_14", "ridge"): 0.364,
    ("Cz", "ridge"): 0.362, ("C3+Cz+C4", "ridge"): 0.356}


class Tee:
    def __init__(self, *f):
        self.f = f

    def write(self, s):
        for x in self.f:
            x.write(s)

    def flush(self):
        for x in self.f:
            x.flush()


def safe(fn, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.unique(b).size < 2 or np.unique(a).size < 2:
        return np.nan
    return fn(a, b)[0]


def level_check(score, y):
    d = pd.DataFrame({"s": score, "y": y}).groupby("y")["s"].mean()
    if len(d) < 3:
        return np.nan, np.nan
    return spearmanr(d.index, d.values)[0], pearsonr(d.index, d.values)[0]


def get_configs():
    raw = pd.read_csv("stage18_features.csv")
    Z18 = s18.add_delta_z(raw).dropna(subset=["laser_power"]).reset_index(drop=True)
    f18 = [f"{f}_z" for f in s18.FEATURES]
    CH = dict(np.load("stage19_channel_features.npz", allow_pickle=True))
    ch = CH["ch_names"].tolist()
    meta = {k: CH[k] for k in ("dataset", "global_subject", "epoch", "power")}
    cfgs = {"stage18_14": (Z18, f18)}
    for name, chans in (("C3+Cz+C4", ["C3", "Cz", "C4"]), ("Cz", ["Cz"])):
        Z, feats = s19.build_config_Z(CH, ch, chans, meta)
        cfgs[name] = (Z.dropna(subset=["laser_power"]).reset_index(drop=True), feats)
    return cfgs


def main():
    cfgs = get_configs()
    res, cal, rk_rows, stab = [], [], [], []
    pooled_scores = {}
    for cname, (Z, feats) in cfgs.items():
        dsets = sorted(Z["dataset"].unique())
        print(f"\n##### config {cname}: {len(feats)} features, {len(Z)} trials, {Z.global_subject.nunique()} subjects")
        for scheme in SCHEMES:
            parts = []
            for ds in dsets:
                te = Z["dataset"] == ds
                Ztr, Zte = Z[~te], Z[te]
                score, w, tbl = s18.fit_scorer(Ztr, Ztr["laser_power"], feats, scheme)
                rtr = score(Ztr)
                m, s = rtr.mean(), rtr.std()
                rte = score(Zte)
                unc = 50 + 10 * (rte - m) / s
                y = Zte["laser_power"].values
                levels = sorted(np.unique(y))
                nlev = len(levels)
                subj_lv = Zte.groupby("global_subject")["laser_power"].nunique()
                wr, wn = s18.within_subject_r(Zte, unc.values, y)
                lv_sp, lv_pe = level_check(unc.values, y)
                sm = pd.DataFrame({"s": unc.values, "y": y, "g": Zte["global_subject"].values}).groupby("g").mean()
                subj_r = safe(spearmanr, sm["s"], sm["y"])
                res.append({
                    "config": cname, "scheme": scheme, "heldout": ds,
                    "n_subjects": Zte.global_subject.nunique(), "n_trials": len(Zte),
                    "levels": " ".join(f"{l:g}" for l in levels), "n_levels": nlev,
                    "max_levels_per_subject": int(subj_lv.max()),
                    "pearson_r": safe(pearsonr, unc.values, y) if nlev >= 2 else np.nan,
                    "spearman_r": safe(spearmanr, unc.values, y) if nlev >= 2 else np.nan,
                    "within_subject_rho": wr if wn else np.nan, "n_within_subjects": wn,
                    "level_spearman": lv_sp, "level_pearson": lv_pe,
                    "subject_mean_spearman": subj_r if nlev >= 2 else np.nan})
                cal.append({"config": cname, "scheme": scheme, "heldout": ds,
                            "train_raw_mean": m, "train_raw_sd": s,
                            "heldout_unc_mean": unc.mean(), "heldout_unc_sd": unc.std(),
                            "offset_from_50": unc.mean() - 50, "sd_ratio_vs_10": unc.std() / 10,
                            "nan_delta_rate": float(Zte[feats].isna().mean().mean())})
                if scheme == "rank":
                    for _, r in tbl.iterrows():
                        rk_rows.append({"config": cname, "heldout": ds, "feature": r["feature"],
                                        "rank": r["rank"], "r": r["r"], "sign": r["sign"]})
                parts.append(pd.DataFrame({"dataset": ds, "score": unc.values, "y": y,
                                           "subj": Zte["global_subject"].values}))
            pooled_scores[(cname, scheme)] = pd.concat(parts)
    R = pd.DataFrame(res)
    C = pd.DataFrame(cal)
    K = pd.DataFrame(rk_rows)

    # ---- rank stability (rank scheme's fitted ranks/signs; also the raw r vectors)
    for cname in cfgs:
        k = K[K.config == cname]
        rkm = k.pivot(index="feature", columns="heldout", values="rank")
        rm = k.pivot(index="feature", columns="heldout", values="r")
        sg = k.pivot(index="feature", columns="heldout", values="sign")
        pair = [spearmanr(rkm[a], rkm[b])[0] for a, b in itertools.combinations(rkm.columns, 2)]
        pair_r = [spearmanr(rm[a], rm[b])[0] for a, b in itertools.combinations(rm.columns, 2)]
        flips = sg.index[(sg.nunique(axis=1) > 1)].tolist()
        stab.append({"config": cname, "level": "summary", "feature": "ALL", "heldout": "",
                     "mean_pairwise_rank_spearman": np.mean(pair), "min_pairwise_rank_spearman": np.min(pair),
                     "mean_pairwise_r_spearman": np.mean(pair_r), "n_sign_flip_features": len(flips),
                     "sign_flip_features": ";".join(flips)})
        for f in rkm.index:
            stab.append({"config": cname, "level": "feature", "feature": f, "heldout": "",
                         "mean_rank": rkm.loc[f].mean(), "min_rank": rkm.loc[f].min(), "max_rank": rkm.loc[f].max(),
                         "mean_r": rm.loc[f].mean(), "min_r": rm.loc[f].min(), "max_r": rm.loc[f].max(),
                         "n_neg_sign": int((sg.loc[f] < 0).sum()), "n_pos_sign": int((sg.loc[f] > 0).sum()),
                         "sign_flips": bool(sg.loc[f].nunique() > 1)})
        for a in rkm.columns:
            oth = [spearmanr(rkm[a], rkm[b])[0] for b in rkm.columns if b != a]
            stab.append({"config": cname, "level": "fold", "feature": "", "heldout": a,
                         "mean_pairwise_rank_spearman": np.mean(oth)})
    S = pd.DataFrame(stab)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    for cname in cfgs:
        for scheme in SCHEMES:
            r = R[(R.config == cname) & (R.scheme == scheme)]
            c = C[(C.config == cname) & (C.scheme == scheme)]
            print(f"\n=== {cname} / {scheme}: per held-out dataset ===")
            print(r[["heldout", "n_subjects", "n_trials", "levels", "pearson_r", "spearman_r", "within_subject_rho",
                     "n_within_subjects", "level_spearman", "subject_mean_spearman"]].round(3).to_string(index=False))
            print(c[["heldout", "heldout_unc_mean", "heldout_unc_sd", "offset_from_50"]].round(2).to_string(index=False))
    print("\n=== rank stability ===")
    print(S[S.level == "summary"].drop(columns=["level", "feature", "heldout"]).dropna(axis=1, how="all").round(3).to_string(index=False))
    print(S[S.level == "fold"][["config", "heldout", "mean_pairwise_rank_spearman"]].round(3).to_string(index=False))
    print(S[(S.level == "feature") & (S.config == "stage18_14")].dropna(axis=1, how="all").drop(columns=["level", "heldout"]).round(3).to_string(index=False))

    rows = []
    for (cname, scheme), P in pooled_scores.items():
        r = R[(R.config == cname) & (R.scheme == scheme)]
        ok = r.dropna(subset=["pearson_r"])
        multi = P[P.dataset.isin(ok.heldout)]
        wr = r.dropna(subset=["within_subject_rho"])
        rows.append({"config": cname, "scheme": scheme,
                     "pooled_LODO_r_all_trials": pearsonr(P.score, P.y)[0],
                     "pooled_LODO_r_multilevel_ds": pearsonr(multi.score, multi.y)[0],
                     "mean_per_ds_r": ok.pearson_r.mean(), "median_per_ds_r": ok.pearson_r.median(),
                     "n_ds_positive": int((ok.pearson_r > 0).sum()), "n_ds_scored": len(ok),
                     "mean_within_subj_rho": wr.within_subject_rho.mean(),
                     "mean_abs_offset": C[(C.config == cname) & (C.scheme == scheme)].offset_from_50.abs().mean(),
                     "subject_CV_r": CV_REF.get((cname, scheme), np.nan)})
    SUM = pd.DataFrame(rows)
    print("\n=== LODO summary vs subject-grouped CV ===")
    print(SUM.round(3).to_string(index=False))
    for lab, col in (("pearson r", "pearson_r"), ("within-subject rho", "within_subject_rho"),
                     ("level-spearman", "level_spearman")):
        print(f"\n=== per-dataset {lab} pivot ===")
        print(R.pivot_table(index=["config", "scheme"], columns="heldout", values=col, dropna=False).round(3).to_string())

    R.to_csv("stage20_lodo_results.csv", index=False)
    C.to_csv("stage20_lodo_calibration.csv", index=False)
    S.to_csv("stage20_lodo_rank_stability.csv", index=False)
    SUM.to_csv("stage20_lodo_summary.csv", index=False)


if __name__ == "__main__":
    log = open("stage20_run.log", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    main()
    log.close()
