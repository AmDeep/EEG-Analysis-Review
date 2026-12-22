"""Stage 18 (NRS variant): the same 14 review-table EEG metrics and the same three
weighting schemes as stage18_review_feature_score.py, but every rank, sign and
weight is fit against the trial's self-reported pain rating (NRS 0-10) instead of
laser_power. Builds stage18_nrs_pain_score_demo.html, a separate copy of the Stage
18 explorer (stage18_nrs_demo_template.html), and leaves the laser-weighted
files untouched.

Ratings come from labels_combined.csv. build_epochs.py numbered each subject's
epochs 0..n-1 after sorting that subject's labels by `epoch`, so labels are joined
the same way; the join is checked by requiring laser_power to agree on every
row. Trials with a missing rating, or a rating > 10 (impossible on a 0-10 NRS),
are dropped. delta_z is computed on all trials first, so each subject's baseline
SD is unchanged from the laser version.

CV is GroupKFold on global_subject. Within each fold, the laser-fit version of
each scheme is also scored against NRS, so the CSV shows whether re-targeting
the weights actually helps.

    python stage18_nrs_score.py
"""
import json

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

import stage18_review_feature_score as s18
from stage18_build_demo import LABEL, NPZ, SHOW_CH

FEATS_CSV = "stage18_features.csv"
LABELS_CSV = "../../Data Analysis/lep_eda_output/labels_combined.csv"
TEMPLATE = "stage18_nrs_demo_template.html"
OUT_HTML = "stage18_nrs_pain_score_demo.html"
PREFIX = "stage18_nrs"
SCHEMES = ["rank", "r_weighted", "ridge"]
NRS_LEVELS = [1, 3, 5, 7, 9]


def attach_ratings(Z):
    lab = pd.read_csv(LABELS_CSV)
    lab["global_subject"] = lab["dataset"] + "_" + lab["subject"].astype(str)
    lab = lab.sort_values(["global_subject", "epoch"], kind="stable")
    lab["epoch"] = lab.groupby("global_subject").cumcount()
    m = Z.merge(lab[["global_subject", "epoch", "laser_power", "rating"]], on=["global_subject", "epoch"],
                how="left", suffixes=("", "_lab"), validate="one_to_one")
    m.index = Z.index
    bad = (m["laser_power"] != m["laser_power_lab"]).sum()
    assert bad == 0, f"{bad} trials disagree on laser_power -- rating join is misaligned"
    Z = Z.assign(rating=m["rating"])
    n_nan, n_hi = Z["rating"].isna().sum(), (Z["rating"] > 10).sum()
    print(f"ratings joined: {len(Z)} trials, {n_nan} missing, {n_hi} > 10 (dropped)")
    return Z[Z["rating"].between(0, 10)]


def cross_validate(Z, feats, n_splits=5):
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(Z, Z["rating"], Z["global_subject"])):
        Ztr, Zte = Z.iloc[tr], Z.iloc[te]
        for target in ("rating", "laser_power"):
            for s in SCHEMES:
                score, _, _ = s18.fit_scorer(Ztr, Ztr[target], feats, s)
                pred = score(Zte)
                w_r, w_n = s18.within_subject_r(Zte, pred.values, Zte["rating"].values)
                rows.append({"fold": fold, "weights_fit_to": target, "scheme": s,
                             "pearson_r_vs_nrs": pearsonr(pred, Zte["rating"])[0],
                             "spearman_r_vs_nrs": spearmanr(pred, Zte["rating"])[0],
                             "within_subject_rho_vs_nrs": w_r, "n_within_subjects": w_n})
    return pd.DataFrame(rows)


def main():
    raw = pd.read_csv(FEATS_CSV)
    Z = s18.add_delta_z(raw)
    assert len(Z) == len(raw)
    Z = attach_ratings(Z)          # keeps raw's index, i.e. the row in the epoch tensor
    feats = [f"{f}_z" for f in s18.FEATURES]
    y = Z["rating"]
    print(f"{len(Z)} rated trials, {Z['global_subject'].nunique()} subjects")

    # ---- ranks vs NRS (all data, descriptive), next to the laser ranks for comparison
    tbl = s18.fit_ranks(Z, y, feats)
    laser = s18.fit_ranks(Z, Z["laser_power"], feats).set_index("feature")
    tbl["r_vs_laser"] = tbl["feature"].map(laser["r"])
    tbl["rank_vs_laser"] = tbl["feature"].map(laser["rank"])
    tbl["feature"] = tbl["feature"].str.replace("_z$", "", regex=True)
    tbl["definition"] = tbl["feature"].map(s18.DESCRIPTION)
    tbl.to_csv(f"{PREFIX}_feature_ranks.csv", index=False)
    print("\nFeature ranks vs NRS (strongest = 14):")
    print(tbl[["rank", "feature", "r", "rank_vs_laser", "r_vs_laser"]].to_string(index=False))

    cv = cross_validate(Z, feats)
    cv.to_csv(f"{PREFIX}_cv_results.csv", index=False)
    summ = cv.groupby(["weights_fit_to", "scheme"])[
        ["pearson_r_vs_nrs", "spearman_r_vs_nrs", "within_subject_rho_vs_nrs"]].agg(["mean", "std"]).round(3)
    print("\nHeld-out-subject agreement with NRS (GroupKFold):")
    print(summ.to_string())

    # ---- deployable refit on all rated trials
    mu, sd = Z[feats].mean(), Z[feats].std().replace(0, 1)
    Xs = ((Z[feats] - mu) / sd).fillna(0.0)
    weights, ranks = {}, None
    for s in SCHEMES:
        _, w, t = s18.fit_scorer(Z, y, feats, s)
        weights[s] = w.loc[feats].values
        ranks = t.set_index("feature").loc[feats]
    pd.DataFrame({"feature": [f[:-2] for f in feats], **{f"w_{s}": weights[s] for s in SCHEMES}}).to_csv(
        f"{PREFIX}_final_weights.csv", index=False)
    raw_scores = {k: pd.Series(Xs.values @ w, index=Z.index) for k, w in weights.items()}
    stats = {k: (float(v.mean()), float(v.std(ddof=1))) for k, v in raw_scores.items()}
    Z = Z.assign(**{f"pain_score_{k}": 50 + 10 * (v - stats[k][0]) / stats[k][1] for k, v in raw_scores.items()})
    Z.to_csv(f"{PREFIX}_scored_trials.csv", index=False)

    nrs_bin = y.round().astype(int)
    curve = {}
    for k in SCHEMES:
        g = Z.groupby(nrs_bin)[f"pain_score_{k}"].agg(["mean", "count"])
        curve[k] = {"x": g.index.tolist(), "mean": g["mean"].round(2).tolist(), "n": g["count"].tolist()}

    ecdf = {f: np.sort(np.concatenate([raw[f"{f}_baseline"], raw[f"{f}_response"]])) for f in s18.FEATURES}
    level = lambda f, v: float(np.searchsorted(ecdf[f], v) / len(ecdf[f]) * 100)

    # ---- examples per scheme: at each NRS level, the trial nearest that level's median score
    # (typical) and 10th percentile (weak responder)
    example_sets, needed = {}, set()
    for k in SCHEMES:
        lst = []
        for lv in NRS_LEVELS:
            sc = raw_scores[k][nrs_bin == lv]
            if sc.empty:
                continue
            lst += [{"id": int((sc - sc.median()).abs().idxmin()), "tag": "typical response"},
                    {"id": int((sc - sc.quantile(0.10)).abs().idxmin()), "tag": "weak responder"}]
        example_sets[k] = lst
        needed |= {e["id"] for e in lst}

    z = np.load(NPZ, allow_pickle=True)
    ch_names = z["ch_names"].tolist()
    fs = float(z["sfreq"])
    sos = butter(4, [1.0, 40.0], btype="band", fs=fs, output="sos")
    ch_idx = [ch_names.index(c) for c in SHOW_CH]
    X = z["X"]
    trials = {}
    for i in needed:
        eeg = sosfiltfilt(sos, np.asarray(X[i][ch_idx], dtype=np.float64), axis=-1)
        trials[str(i)] = {
            "power": float(Z.at[i, "laser_power"]), "rating": float(Z.at[i, "rating"]),
            "dataset": str(Z.at[i, "dataset"]), "subject": str(Z.at[i, "global_subject"]),
            "eeg": {c: np.round(eeg[n], 2).tolist() for n, c in enumerate(SHOW_CH)},
            "base": [float(raw.at[i, f"{f}_baseline"]) for f in s18.FEATURES],
            "pain": [float(raw.at[i, f"{f}_response"]) for f in s18.FEATURES],
            "base_pct": [level(f, raw.at[i, f"{f}_baseline"]) for f in s18.FEATURES],
            "pain_pct": [level(f, raw.at[i, f"{f}_response"]) for f in s18.FEATURES],
            "dz": [float(Z.at[i, c]) for c in feats],
        }

    cv_mean = cv.groupby(["weights_fit_to", "scheme"])[
        ["pearson_r_vs_nrs", "within_subject_rho_vs_nrs"]].mean()
    data = {
        "fs": fs, "tmin": float(z["tmin"]), "channels": SHOW_CH, "n_trials": int(len(Z)),
        "features": [{"key": f, "name": LABEL[f][0], "desc": LABEL[f][1], "unit": LABEL[f][2],
                      "rank": int(ranks.loc[f"{f}_z", "rank"]), "r": float(ranks.loc[f"{f}_z", "r"]),
                      "rank_laser": int(laser.loc[f"{f}_z", "rank"]), "r_laser": float(laser.loc[f"{f}_z", "r"])}
                     for f in s18.FEATURES],
        "schemes": {k: {"w": [float(x) for x in weights[k]], "mu": mu.tolist(), "sd": sd.tolist(),
                        "raw_mean": stats[k][0], "raw_sd": stats[k][1]} for k in SCHEMES},
        "cv": {t: {s: {"r": float(cv_mean.loc[(t, s), "pearson_r_vs_nrs"]),
                       "within": float(cv_mean.loc[(t, s), "within_subject_rho_vs_nrs"])} for s in SCHEMES}
               for t in ("rating", "laser_power")},
        "curve": curve, "trials": trials, "example_sets": example_sets,
    }
    html = open(TEMPLATE, encoding="utf-8").read().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    open(OUT_HTML, "w", encoding="utf-8").write(html)
    print(f"\nsaved {PREFIX}_feature_ranks.csv, _cv_results.csv, _final_weights.csv, _scored_trials.csv")
    print(f"saved {OUT_HTML}: {len(trials)} distinct trials, {len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
