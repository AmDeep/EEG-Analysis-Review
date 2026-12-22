#!/usr/bin/env python3
"""Refit the Nurovo Stage 18 ridge score and compare feature directions by task.

Install with Python 3.11+:
    python -m pip install numpy pandas scipy scikit-learn

With the lab variance outputs in results/:
    python lab_eeg_ridge_comparison.py results/window_features_and_qc.csv --out ridge_results

The script reads run_metadata.json beside the input when available. It refits at
the primary and strict amplitude limits, including a fresh baseline normalization
at each limit. Pass --rating-max 10 or --rating-max 100 if the lab confirmed that
VAS range starts at zero. This adds coefficients in common 0–10 rating units.
Each task and target (rating or administered level) is fitted independently.
Choose a new output directory. All data stay local.

Optional Stage 18 input for verified compatible feature tables:
    python lab_eeg_ridge_comparison.py stage18_input.csv --input-format stage18 --out ridge_results
This accepts global_subject, optional task, rating and/or laser_power (or level),
and the 12 required *_z columns. The predictors must have been extracted and
normalized upstream. This mode leaves the supplied QC and feature values as-is.

Start with feature_comparison.csv. It has exact numeric coefficients, univariate
correlations, sign agreement and participant-bootstrap intervals. For transfer
comparisons use ridge_beta_in_target_sd, which expresses one predictor SD in units of
the target SD. Raw coefficients are also saved with their target units.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


FEATURES = [
    "sensorimotor_alpha", "peak_alpha_freq", "alpha_envelope_cv", "sensorimotor_beta",
    "theta_cz", "midline_theta", "gamma_cz", "plv_theta", "plv_alpha", "plv_beta",
    "spectral_entropy", "response_variability",
]
Z_COLUMNS = [name + "_z" for name in FEATURES]

# Aggregates from Ridge(alpha=1) refits on the shared 12-feature panel.
# Each row stores beta in original target units, beta in target SD units,
# pooled Pearson r, pooled Spearman rho, and mean within-participant Spearman rho.
REFERENCE = {
    'dose': {
        'n_trials': 29511,
        'n_subjects': 677,
        'target_sd': 0.7152573802340213,
        'features': {
            'sensorimotor_alpha': (-0.07199386114022649, -0.100654482050463, -0.04480773931540249, -0.04552410540510845, -0.028431344284761198),
            'peak_alpha_freq': (0.008359476581923517, 0.01168736850948455, -0.018163163222311665, -0.014650178064416089, -0.028068455253529447),
            'alpha_envelope_cv': (0.04432606691388963, 0.06197219090474371, 0.1390767771210911, 0.13494589771341484, 0.12239506641847529),
            'sensorimotor_beta': (-0.024866452451267226, -0.03476574047111727, -0.024777768067843188, -0.025630908366625682, -0.022176996768398297),
            'theta_cz': (-0.05115543868286463, -0.07152032274889264, 0.08861238992580123, 0.08112128984828633, 0.10453932916488229),
            'midline_theta': (0.013720104911285618, 0.019182052909117286, 0.07360433657149243, 0.07446059107887726, 0.08999286731506499),
            'gamma_cz': (0.004375289758374409, 0.006117084394072077, 0.011348235424688373, 0.011685560463981063, 0.00262327433894103),
            'plv_theta': (-0.003391050696960605, -0.004741021610781709, 0.0321759738372153, 0.02961494526858474, 0.016633671115250808),
            'plv_alpha': (0.0035600430404578933, 0.004977289488845402, -0.01597989464748685, -0.012833451570330754, -0.005079127543671938),
            'plv_beta': (0.0016877829996792073, 0.0023596862420727353, -0.0073273064510477656, -0.007145612013818266, -0.015507877033319453),
            'spectral_entropy': (0.02153611383713748, 0.03010960030931969, -0.1934624735004731, -0.19654687685656932, -0.17788404743162722),
            'response_variability': (0.25833752259293424, 0.3611812051605957, 0.30102230009895803, 0.30615529667059094, 0.28108950859437737),
        },
    },
    'rating': {
        'n_trials': 28448,
        'n_subjects': 677,
        'target_sd': 2.3583631796168882,
        'features': {
            'sensorimotor_alpha': (-0.15825490221742736, -0.06710370293481921, -0.013694546022525383, -0.014478450150453508, -0.006695348822941588),
            'peak_alpha_freq': (-0.020008211673096066, -0.008483939982622339, -0.03871774853210325, -0.03665595241996544, -0.02618062508584767),
            'alpha_envelope_cv': (0.1510383513848396, 0.0640437201064916, 0.13495052054795506, 0.12818036104361935, 0.11019233502963237),
            'sensorimotor_beta': (-0.05898625527170186, -0.02501152315364933, -0.008834880299150224, -0.014782104590831928, -0.0068781757645658735),
            'theta_cz': (-0.07064037931785987, -0.02995313865497818, 0.1215796519553815, 0.11650213042248943, 0.10629369687459922),
            'midline_theta': (0.06585291599890229, 0.027923144564019176, 0.09526255223008474, 0.09282867996954572, 0.09227560446896668),
            'gamma_cz': (0.05247812777157502, 0.02225192804277923, 0.02807205602172467, 0.025074794479586424, 0.006133530324446494),
            'plv_theta': (-0.008994420730690482, -0.003813840382358585, 0.03817113735147689, 0.036015590812902946, 0.013859672969960261),
            'plv_alpha': (-0.005095556157711444, -0.002160632510612385, -0.01693392942673279, -0.018232618257234635, -0.013944592833704302),
            'plv_beta': (-0.010270514080639193, -0.00435493318815621, -0.011725961190074526, -0.01278699062785082, -0.009528909565554971),
            'spectral_entropy': (0.05717890125343199, 0.024245163657414543, -0.1771808422775698, -0.1743244268945284, -0.16601445300564632),
            'response_variability': (0.7462761808946278, 0.3164381921090962, 0.292503817289453, 0.2894758721908252, 0.28290989019626406),
        },
    },
}


def numeric(d, columns):
    for col in columns:
        source = d[col]
        parsed = pd.to_numeric(source, errors="coerce")
        if (source.notna() & ~np.isfinite(parsed)).any():
            raise ValueError(f"Column {col} contains a nonnumeric or infinite value.")
        d[col] = parsed


def require(d, columns):
    missing = set(columns).difference(d.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")


def source_data(args):
    d = pd.read_csv(args.input, dtype={name: str for name in
                    ["participant", "global_subject", "task", "window_id", "baseline_group"]},
                    keep_default_na=False, na_values=[""])
    if d.empty:
        raise ValueError("Input CSV has no rows.")
    if args.input_format == "stage18":
        require(d, ["global_subject", *Z_COLUMNS])
        d = d.rename(columns={"global_subject": "participant"})
        if "level" not in d and "laser_power" in d:
            d["level"] = d["laser_power"]
        if "task" not in d:
            d["task"] = "stage18_input"
        if "window_id" not in d:
            d["window_id"] = np.arange(1, len(d) + 1)
        numeric(d, Z_COLUMNS)
    else:
        require(d, ["participant", "window_id", "task", "kind", "baseline_group",
                    "qc_reason", "max_abs_uv", *FEATURES])
        if not d.kind.isin(["baseline", "task"]).all() or d.baseline_group.isna().any():
            raise ValueError("Expected baseline and task rows with explicit baseline groups.")
        if not d.qc_reason.isin(["kept", "amplitude", "bad_annotation", "outside_recording", "invalid_signal"]).all():
            raise ValueError("Unknown window QC reason.")
        numeric(d, ["max_abs_uv", *FEATURES])
        if d.max_abs_uv.dropna().lt(0).any():
            raise ValueError("max_abs_uv must be nonnegative.")
    require(d, ["participant", "window_id", "task"])
    identifiers = d[["participant", "window_id", "task"]]
    if identifiers.isna().any().any() or identifiers.astype(str).apply(lambda x: x.str.strip().eq("")).any().any():
        raise ValueError("Participant, task and window identifiers must be present.")
    if d.duplicated(["task", "participant", "window_id"]).any():
        raise ValueError("Duplicate task, participant and window ID.")
    if not {"rating", "level"}.intersection(d):
        raise ValueError("Include a rating or administered level column.")
    for name in ("rating", "level"):
        if name not in d:
            d[name] = np.nan
    numeric(d, ["rating", "level"])
    if args.rating_max is not None and not d.rating.dropna().between(0, args.rating_max).all():
        raise ValueError("Ratings fall outside the declared 0-to-maximum VAS range.")
    return d


def normalized(d, threshold, minimum):
    kept = d.loc[d.qc_reason.isin(["kept", "amplitude"]) & d.max_abs_uv.le(threshold)]
    keys = ["participant", "baseline_group"]
    base = kept.loc[kept.kind.eq("baseline")].groupby(keys)[FEATURES]
    task = kept.loc[kept.kind.eq("task")].copy()
    index = pd.MultiIndex.from_frame(task[keys])
    center = base.mean().reindex(index).set_axis(task.index)
    sd = base.std().where(base.count().ge(minimum)).reindex(index).set_axis(task.index)
    z = (task[FEATURES] - center) / sd.where(sd.gt(0))
    return task.join(z.set_axis(Z_COLUMNS, axis=1))


def design(x, center, scale):
    return np.divide(x - center, scale, out=np.zeros_like(x), where=np.isfinite(x) & (scale > 0))


def fit(x, y):
    frame = pd.DataFrame(x)
    center = frame.mean().to_numpy()
    scale = frame.std().fillna(0).to_numpy()
    model = Ridge(alpha=1.0).fit(design(x, center, scale), y)
    return center, scale, model


def corr(x, y, kind):
    valid = np.isfinite(x) & np.isfinite(y)
    a, b = x[valid], y[valid]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(kind(a, b).statistic)


def agreement(local, prior):
    if not np.isfinite([local, prior]).all() or local == 0 or prior == 0:
        return "undefined"
    return "same" if np.sign(local) == np.sign(prior) else "opposite"


def intervals(estimate, index):
    values = np.asarray(estimate)[:, index]
    valid = values[np.isfinite(values)]
    if len(valid) < 20:
        return np.nan, np.nan, len(valid)
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return lo, hi, len(valid)


def bootstrap(x, y, groups, n_draws):
    """Resample participants and recompute scaling as well as ridge weights."""
    result = np.full((n_draws, x.shape[1]), np.nan)
    rng = np.random.default_rng(1829)
    if len(groups) < 3:
        return result
    for i in range(n_draws):
        indices = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        sample_y = y[indices]
        if np.ptp(sample_y) == 0:
            continue
        _, sd, model = fit(x[indices], sample_y)
        valid = sd > 0
        result[i, valid] = model.coef_[valid] / sample_y.std(ddof=1)
    return result


def grouped_validation(x, y, participants, meta):
    oof = np.full(len(y), np.nan)
    folds = np.full(len(y), np.nan)
    metrics = []
    n_groups = len(np.unique(participants))
    if n_groups < 3:
        return oof, folds, [dict(meta, status="at_least_3_participants_required")]
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=min(5, n_groups)).split(x, y, participants), 1):
        row = dict(meta, fold=fold, n_test=len(te), n_test_participants=len(np.unique(participants[te])))
        if np.ptp(y[tr]) == 0:
            metrics.append(dict(row, status="constant_training_target"))
            continue
        center, scale, model = fit(x[tr], y[tr])
        test = np.isfinite(x[te][:, scale > 0]).any(axis=1)
        scored = te[test]
        if not len(scored):
            metrics.append(dict(row, status="no_usable_test_predictors"))
            continue
        pred = model.predict(design(x[scored], center, scale))
        oof[scored], folds[scored] = pred, fold
        metrics.append(dict(row, status="ok", n_scored=len(scored),
                            pearson_r=corr(pred, y[scored], stats.pearsonr),
                            spearman_rho=corr(pred, y[scored], stats.spearmanr),
                            mae=np.mean(np.abs(pred - y[scored])),
                            training_mean_mae=np.mean(np.abs(y[scored] - y[tr].mean()))))
    return oof, folds, metrics


def analyze(d, target, meta, args):
    d = d.loc[d[target].notna() & d[Z_COLUMNS].notna().any(axis=1)]
    people = d.participant.to_numpy()
    x, y = d[Z_COLUMNS].to_numpy(dtype=float), d[target].to_numpy(dtype=float)
    ref = REFERENCE["rating" if target == "rating" else "dose"]
    meta = dict(meta, n_trials=len(y), n_participants=d.participant.nunique(),
                reference_n_trials=ref["n_trials"], reference_n_participants=ref["n_subjects"])
    if len(y) < 3 or np.ptp(y) == 0:
        return [], [], pd.DataFrame(), dict(meta, status="insufficient_labeled_windows_or_target_variation")

    center, scale, model = fit(x, y)
    if not (scale > 0).any():
        return [], [], pd.DataFrame(), dict(meta, status="no_varying_predictor")
    design_matrix = design(x, center, scale)
    raw = design_matrix @ model.coef_
    target_sd = y.std(ddof=1)
    groups = list(d.reset_index(drop=True).groupby("participant", sort=False).indices.values())
    draws = bootstrap(x, y, groups, args.bootstrap)
    rows = []
    for i, feature in enumerate(FEATURES):
        ref_beta, ref_standardized, ref_pearson, ref_spearman, ref_within = ref["features"][feature]
        beta = model.coef_[i] if scale[i] > 0 else np.nan
        standardized = beta / target_sd
        pearson = corr(x[:, i], y, stats.pearsonr)
        spearman = corr(x[:, i], y, stats.spearmanr)
        per_person = np.array([corr(x[g, i], y[g], stats.spearmanr) for g in groups])
        per_person = per_person[np.isfinite(per_person)]
        within = per_person.mean() if len(per_person) else np.nan
        low, high, n_boot = intervals(draws, i)
        within_low, within_high = np.nan, np.nan
        if len(per_person) >= 3 and args.bootstrap:
            rng = np.random.default_rng(1830)
            sampled = per_person[rng.integers(len(per_person), size=(args.bootstrap, len(per_person)))]
            within_low, within_high = np.quantile(sampled.mean(axis=1), [0.025, 0.975])
        local_0_10 = beta * (10 / args.rating_max) if target == "rating" and args.rating_max is not None else np.nan
        rows.append(dict(meta, feature=feature, predictor_n_finite=int(np.isfinite(x[:, i]).sum()),
                         predictor_mean=center[i], predictor_sd=scale[i],
                         ridge_beta_target_units=beta, ridge_beta_in_target_sd=standardized,
                         beta_ci_low_in_target_sd=low, beta_ci_high_in_target_sd=high,
                         beta_bootstrap_draws=n_boot, ridge_beta_rating_0_10=local_0_10,
                         reference_ridge_beta_target_units=ref_beta,
                         reference_ridge_beta_in_target_sd=ref_standardized,
                         delta_beta_in_target_sd=standardized - ref_standardized,
                         delta_beta_rating_0_10=local_0_10 - ref_beta,
                         beta_sign_agreement=agreement(standardized, ref_standardized),
                         pearson_r=pearson, reference_pearson_r=ref_pearson,
                         delta_pearson_r=pearson - ref_pearson, pearson_sign_agreement=agreement(pearson, ref_pearson),
                         spearman_rho=spearman, reference_spearman_rho=ref_spearman,
                         delta_spearman_rho=spearman - ref_spearman,
                         spearman_sign_agreement=agreement(spearman, ref_spearman),
                         within_mean_spearman_rho=within, within_spearman_ci_low=within_low,
                         within_spearman_ci_high=within_high, reference_within_mean_spearman_rho=ref_within,
                         delta_within_mean_spearman_rho=within - ref_within,
                         within_spearman_sign_agreement=agreement(within, ref_within),
                         n_within_participants=len(per_person)))
    oof, folds, cv = grouped_validation(x, y, people, meta)
    raw_sd = raw.std(ddof=1)
    scores = d[["participant", "task", "window_id"]].assign(
        target=target, qc=meta["qc"], label=y, weighted_sum=raw,
        full_fit_prediction=raw + model.intercept_,
        full_fit_score_50_10=50 + 10 * (raw - raw.mean()) / raw_sd if raw_sd > 0 else np.nan,
        held_out_prediction=oof, held_out_fold=folds)
    return rows, cv, scores, dict(meta, status="ok", alpha=1.0, target_sd=target_sd,
                                  target_mean=y.mean(), ridge_intercept=model.intercept_,
                                  weighted_sum_mean=raw.mean(), weighted_sum_sd=raw_sd,
                                  held_out_pearson_r=corr(oof, y, stats.pearsonr),
                                  held_out_spearman_rho=corr(oof, y, stats.spearmanr))


def save(path, rows, fallback):
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=fallback)
    frame.to_csv(path, index=False, float_format="%.17g")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0],
                                     epilog=__doc__.split("\n\n", 1)[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--input-format", choices=["lab", "stage18"], default="lab")
    parser.add_argument("--target", choices=["all", "rating", "level"], default="all")
    parser.add_argument("--amplitude-uv", type=float)
    parser.add_argument("--strict-amplitude-uv", type=float)
    parser.add_argument("--minimum-baseline", type=int)
    parser.add_argument("--rating-max", type=float)
    parser.add_argument("--bootstrap", type=int, default=499, help="Participant resamples. Use 0 to skip.")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a new output directory.")
    if (0 < args.bootstrap < 100 or args.bootstrap < 0
            or args.rating_max is not None and (not np.isfinite(args.rating_max) or args.rating_max <= 0)):
        parser.error("Use 0 or at least 100 bootstrap draws and a positive finite rating maximum.")

    source = source_data(args)
    source_meta = {}
    if args.input_format == "lab":
        metadata_path = args.input.with_name("run_metadata.json")
        if metadata_path.is_file():
            source_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        primary = args.amplitude_uv if args.amplitude_uv is not None else source_meta.get("amplitude_uv", 150)
        strict = args.strict_amplitude_uv if args.strict_amplitude_uv is not None else source_meta.get("strict_amplitude_uv", 100)
        minimum = args.minimum_baseline if args.minimum_baseline is not None else source_meta.get("minimum_baseline", 5)
        if not np.isfinite([primary, strict]).all() or not 0 < strict <= primary or minimum < 2:
            parser.error("Use 0 < strict threshold ≤ primary threshold and a baseline minimum of at least 2.")
        analyses = [(name, cutoff, normalized(source, cutoff, minimum))
                    for name, cutoff in [("primary", primary), ("strict", strict)]]
        planned = source.loc[source.kind.eq("task")]
    else:
        if any(value is not None for value in (args.amplitude_uv, args.strict_amplitude_uv, args.minimum_baseline)):
            parser.error("Stage 18 input uses its supplied feature values and upstream QC.")
        minimum = None
        analyses = [("upstream", None, source)]
        planned = source
    targets = ["rating", "level"] if args.target == "all" else [args.target]
    results, cv, scores, summaries = [], [], [], []
    with threadpool_limits(limits=2):
        for qc, cutoff, d in analyses:
            for task, scheduled in planned.groupby("task"):
                for target in targets:
                    if not scheduled[target].notna().any():
                        continue
                    subset = d.loc[d.task.eq(task)]
                    meta = dict(task=task, qc=qc, amplitude_uv=cutoff, target=target,
                                n_scheduled_labeled=int(scheduled[target].notna().sum()))
                    rows, folds, trial_scores, summary = analyze(subset, target, meta, args)
                    results.extend(rows)
                    cv.extend(folds)
                    if len(trial_scores):
                        scores.append(trial_scores)
                    summaries.append(summary)
                    print(f"{task} / {qc} / {target}: {summary['status']} ({summary['n_trials']} windows)", flush=True)
    if not summaries:
        raise ValueError("No task windows have labels for the selected target.")
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "feature_comparison.csv", results, ["task", "qc", "target", "feature"])
    save(args.out / "fit_summary.csv", summaries, ["task", "qc", "target", "status"])
    save(args.out / "held_out_cv.csv", cv, ["task", "qc", "target", "fold", "status"])
    all_scores = pd.concat(scores, ignore_index=True) if scores else []
    save(args.out / "trial_scores.csv", all_scores, ["participant", "task", "window_id", "target", "qc"])
    metadata = {
        "input_format": args.input_format,
        "window_seconds": source_meta.get("window_seconds"),
        "minimum_baseline": minimum,
        "rating_max": args.rating_max,
        "bootstrap_draws": args.bootstrap,
        "feature_panel": FEATURES,
        "historical_inputs": {"rating": "stage18_nrs_scored_trials.csv",
                              "dose": "stage18_scored_trials.csv"},
        "method": "Ridge alpha=1 with sample-SD predictor scaling and training-mean imputation.",
        "interpretation": [
            "Positive feature correlation means the feature moves up with the label in a marginal comparison. Ridge coefficients describe the feature's direction conditional on the other predictors.",
            "Historical coefficients were refit on the shared 12-feature panel. Frontal asymmetry and N2–P2 were omitted because the lab extraction uses different frontal electrodes and sustained windows.",
            "Historical features used paired baseline and response windows around discrete laser events. Lab features use sustained EEG windows and a matched resting-baseline group. Spectral estimators and window duration can also differ.",
            "Compare coefficient signs and target-SD magnitudes as descriptive transfer checks. The difference columns subtract historical point estimates. Bootstrap intervals describe the local estimates only.",
            "Historical dose coefficients use the original laser labels. Local dose coefficients use the lab's administered levels. Rating coefficients on the common 0–10 scale require declaring the lab VAS maximum.",
            "Held-out metrics use participant-grouped folds. Full-fit trial scores and weights are for reproduction and inspection.",
        ],
    }
    (args.out / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Open {args.out / 'feature_comparison.csv'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"Error: {exc}")
