"""Predict reported pain (0–10) with deployable EEG inputs and calibrated intervals.

python stage29_nurovo_pain_score.py --train
python stage29_nurovo_pain_score.py --score trials.csv --output predictions.csv

Trial CSVs use the 26 baseline-normalized feature columns exported in the model
bundle. With --raw, use the 13 matching *_baseline and *_response feature pairs
and a global_subject column (optional session). Supply an unlabeled batch of
baseline windows for each person/session. Optional reading_id groups exactly
five trials from the same person and session into a single reading.
"""
import argparse
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr
from threadpoolctl import threadpool_limits

from stage18_review_feature_score import FEATURES
from stage20_baseline_personalization import hgb, load

OUT = Path("stage29_pain_score")
FEATURE_NAMES = [name for name in FEATURES if name != "gamma_cz"]
TRIAL_FEATURES = [name + "_z" for name in FEATURE_NAMES] + [name + "_pz" for name in FEATURE_NAMES]
KINDS = ("constant", "person_offset", "variance_aware")
READINGS = (1, 5)
COVERAGES = (0.5, 0.8, 0.9)
ROOT = Path(__file__).resolve().parent


def prepare_features(frame, external=False):
    """Construct the Stage 20 baseline features from unlabeled baseline windows."""
    batch_keys = ["global_subject"] + (["session"] if "session" in frame else [])
    groups = [frame[key] for key in batch_keys]
    result = pd.DataFrame(index=frame.index)
    for name in FEATURE_NAMES:
        source = "review_spectral_entropy" if external and name == "spectral_entropy" else name
        baseline = frame[source + "_baseline"]
        response = frame[source + "_response"]
        by_person = baseline.groupby(groups)
        center = by_person.transform("mean")
        sd = by_person.transform("std").where(by_person.transform("count").ge(5)).replace(0, np.nan)
        result[name + "_z"] = (response - baseline) / sd
        result[name + "_pz"] = (response - center) / sd
    return result[TRIAL_FEATURES].replace([np.inf, -np.inf], np.nan)


def external_studies():
    setup = [
        ("Tiemann", "stage23_bsv86/scored_trials_1s.csv", 10),
        ("Munich", "stage25_munich/scored_trials_1s.csv", 10),
        ("Nickel", "stage26_nickel/features_combined_1s.csv", 10),
        ("Coll", "stage27_coll/features_combined_1s.csv", 1),
    ]
    columns = {"global_subject", "rating", "intensity_level", "session", "epoch", "qc_keep"}
    columns.update(f"{'review_spectral_entropy' if name == 'spectral_entropy' else name}_{window}"
                   for name in FEATURE_NAMES for window in ("baseline", "response"))
    for study, path, divisor in setup:
        frame = pd.read_csv(ROOT / path, usecols=lambda col: col in columns)
        if "qc_keep" in frame:
            frame = frame.loc[frame.qc_keep].copy()
        features = prepare_features(frame, external=True)
        frame["rating"] = frame["rating"] / divisor
        frame["condition"] = frame["intensity_level"]
        frame["dataset"] = study
        frame["session"] = frame.get("session", 1)
        frame = frame.join(features)
        yield frame.loc[frame.rating.between(0, 10) & frame[TRIAL_FEATURES].notna().all(axis=1)].reset_index(drop=True)


def fit_predictors(frame, domain="dataset", balanced=False):
    """Cache pair-held-out fits for nested leave-one-study-out calibration."""
    x = frame[TRIAL_FEATURES].to_numpy()
    y = frame.rating.to_numpy()
    study = frame[domain].to_numpy()
    names = sorted(frame[domain].unique())

    def fit(mask):
        weights = None
        if balanced:
            _, group, counts = np.unique(study[mask], return_inverse=True, return_counts=True)
            weights = 1 / counts[group]
            weights /= weights.mean()
        return hgb().fit(x[mask], y[mask], sample_weight=weights)
    outer, inner = {}, {name: np.full(len(frame), np.nan) for name in names}
    for i, (left, right) in enumerate(combinations(names, 2), start=1):
        take_left, take_right = study == left, study == right
        train = ~(take_left | take_right)
        model = fit(train)
        inner[left][take_right] = model.predict(x[take_right])
        inner[right][take_left] = model.predict(x[take_left])
        if i % 6 == 0:
            print(f"Fitted {i} calibration models with two studies held out", flush=True)
    all_oof = np.empty(len(frame))
    for name in names:
        test = study == name
        train = ~test
        assert np.isfinite(inner[name][train]).all() and np.isnan(inner[name][test]).all()
        model = fit(train)
        all_oof[test] = model.predict(x[test])
        outer[name] = (train, test)
    return outer, inner, all_oof, fit(np.ones(len(frame), dtype=bool))


def score_coordinate(prediction):
    return (np.clip(prediction, 0, 10) - 5) / 2


def components(kind, params, prediction):
    """Return the two person-level loadings and independent trial variance."""
    z = score_coordinate(prediction)
    zero = np.zeros_like(z)
    if kind == "constant":
        return zero, zero, np.full_like(z, np.exp(params[0]), dtype=float)
    if kind == "person_offset":
        return zero + np.exp(params[0]), zero, np.full_like(z, np.exp(params[1]), dtype=float)
    a, b, c, trial, growth = params
    return np.exp(a) + b * z, np.exp(c) * z, np.exp(trial + growth * z)


def grouped_nll(kind, params, prediction, residual, person):
    """Gaussian block likelihood with a rank-two covariance update per person."""
    a, b, v = components(kind, params, prediction)
    precision = 1 / v

    def sum_person(values):
        return np.bincount(person, weights=values)

    aa = 1 + sum_person(a * a * precision)
    bb = 1 + sum_person(b * b * precision)
    ab = sum_person(a * b * precision)
    determinant = aa * bb - ab * ab
    ra = sum_person(residual * a * precision)
    rb = sum_person(residual * b * precision)
    adjusted = (bb * ra * ra - 2 * ab * ra * rb + aa * rb * rb) / determinant
    return 0.5 * (np.log(v).sum() + np.log(determinant).sum() + np.dot(residual * precision, residual)
                  - adjusted.sum())


def fit_scales(frame, prediction):
    r = frame.rating.to_numpy() - prediction
    person = pd.factorize(frame.global_subject, sort=False)[0]
    v = max(float(np.mean(r * r)), 1e-6)
    results = {"constant": np.array([np.log(v)])}
    start = [0.5 * np.log(v / 2), np.log(v / 2)]
    for kind, bounds in (
        ("person_offset", [(-5, 2), (-7, 5)]),
        ("variance_aware", [(-5, 2), (-3, 3), (-5, 2), (-7, 5), (-2, 2)]),
    ):
        fitted = minimize(lambda p: grouped_nll(kind, p, prediction, r, person),
                          start, bounds=bounds, method="L-BFGS-B")
        if not fitted.success:
            raise RuntimeError(f"{kind} covariance fit failed: {fitted.message}")
        results[kind] = fitted.x
        start = [fitted.x[0], 0.0, -2.0, fitted.x[1], 0.0]
    return results


def reading_groups(frame, k):
    """Form disjoint evaluation readings from matching physical conditions."""
    if k == 1:
        return np.arange(len(frame)).reshape(-1, 1)
    rng = np.random.default_rng(29)
    arrays = []
    for index in frame.groupby(["global_subject", "session", "condition"], sort=False).indices.values():
        take = len(index) // k * k
        if take:
            arrays.append(rng.permutation(index)[:take].reshape(-1, k))
    return np.concatenate(arrays) if arrays else np.empty((0, k), dtype=int)


def reading_scale(kind, params, prediction, groups):
    a, b, v = components(kind, params, prediction)
    return np.sqrt(a[groups].mean(axis=1) ** 2 + b[groups].mean(axis=1) ** 2
                   + v[groups].sum(axis=1) / groups.shape[1] ** 2)


def calibrate(frame, prediction, balanced=False):
    scales = fit_scales(frame, prediction)
    quantiles = {}
    for k in READINGS:
        groups = reading_groups(frame, k)
        error = frame.rating.to_numpy()[groups].mean(axis=1) - prediction[groups].mean(axis=1)
        quantiles[k] = {}
        weights = None
        if balanced:
            source = frame["family"].to_numpy()[groups[:, 0]]
            _, group, counts = np.unique(source, return_inverse=True, return_counts=True)
            weights = 1 / counts[group]
        for kind, params in scales.items():
            normalized = error / reading_scale(kind, params, prediction, groups)
            levels = [(1 - c) / 2 for c in COVERAGES]
            cutoffs = [[p, 1 - p] for p in levels]
            if weights is None:
                quantiles[k][kind] = np.quantile(normalized, cutoffs)
            else:
                quantiles[k][kind] = np.quantile(normalized, cutoffs, weights=weights, method="inverted_cdf")
    return dict(scales=scales, quantiles=quantiles)


def intervals(calibration, prediction, groups, kind):
    k = groups.shape[1]
    mean = prediction[groups].mean(axis=1)
    scale = reading_scale(kind, calibration["scales"][kind], prediction, groups)
    q = calibration["quantiles"][k][kind]
    return np.clip(mean[:, None, None] + scale[:, None, None] * q[None, :, :], 0, 10)


def evaluate(frame, prediction, calibration, validation):
    evaluations = []
    for k in READINGS:
        groups = reading_groups(frame, k)
        first = frame.iloc[groups[:, 0]]
        observed = frame.rating.to_numpy()[groups].mean(axis=1)
        mean = prediction[groups].mean(axis=1)
        for kind in KINDS:
            bounds = intervals(calibration, prediction, groups, kind)
            for i, coverage in enumerate(COVERAGES):
                lo, hi = bounds[:, i, :].T
                width = hi - lo
                miss = np.maximum(lo - observed, 0) + np.maximum(observed - hi, 0)
                evaluations.append(pd.DataFrame(dict(
                    validation=validation, dataset=first.dataset.to_numpy(), person=first.global_subject.to_numpy(),
                    reading=groups[:, 0], trials=k, model=kind, nominal=coverage, observed=observed,
                    predicted=mean, covered=(observed >= lo) & (observed <= hi), width=width,
                    error=np.abs(observed - mean), interval_score=width + 2 * miss / (1 - coverage),
                )))
    return pd.concat(evaluations, ignore_index=True)


def summarize(results, group_by):
    rows = []
    for key, part in results.groupby(group_by, observed=True):
        correlation = pearsonr(part.predicted, part.observed).statistic if (
            part.predicted.nunique() > 1 and part.observed.nunique() > 1
        ) else np.nan
        rows.append({**dict(zip(group_by, key)),
                     "readings": len(part), "people": part.person.nunique(),
                     "pearson_r": correlation, "mae": part.error.mean(),
                     "coverage": part.covered.mean(), "mean_width": part.width.mean(),
                     "interval_score": part.interval_score.mean()})
    return pd.DataFrame(rows)


def comparison_intervals(results):
    """Paired participant bootstrap, stratified by held-out study."""
    rows = []
    rng = np.random.default_rng(2900)
    primary = results[results.nominal.eq(.9)]
    keys = ["validation", "dataset", "person", "trials", "reading"]
    wide = primary.pivot(index=keys, columns="model", values="interval_score").reset_index()
    for (validation, k), group in wide.groupby(["validation", "trials"]):
        for kind in KINDS[1:]:
            work = group.assign(delta=group[kind] - group.constant)
            bootstrap_sum = np.zeros(4999)
            bootstrap_n = np.zeros(4999)
            for _, study in work.groupby("dataset"):
                by_person = study.groupby("person")["delta"].agg(["sum", "size"]).to_numpy()
                draw = rng.integers(len(by_person), size=(len(bootstrap_sum), len(by_person)))
                total, count = by_person[draw].sum(axis=1).T
                bootstrap_sum += total
                bootstrap_n += count
            lo, hi = np.quantile(bootstrap_sum / bootstrap_n, [0.025, 0.975])
            rows.append(dict(validation=validation, trials=k, model=kind,
                             delta_interval_score=work.delta.mean(), ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def score_trials(bundle, frame, raw=False):
    """Score one trial per row, or average five caller-designated matched trials."""
    model = bundle["mean_model"]
    features = prepare_features(frame) if raw else frame[bundle["features"]]
    numeric = features.to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Every scored trial needs finite baseline-normalized features. "
                         "Raw scoring needs at least five valid baseline windows per person/session.")
    prediction = model.predict(numeric)
    identifiers = [key for key in ("global_subject", "session", "epoch", "reading_id") if key in frame]
    if "reading_id" in frame:
        labels = [k for k in ("global_subject", "session", "reading_id") if k in frame]
        if "global_subject" not in labels or frame[labels].isna().any().any():
            raise ValueError("Grouped readings require a person and a reading ID for every trial.")
        buckets = frame.groupby(labels, sort=False).indices.values()
        sizes = {len(index) for index in buckets}
        if sizes != {5}:
            raise ValueError("Each grouped reading must contain exactly five matched trials.")
        groups = np.stack(list(buckets))
        identifiers = labels
    else:
        groups = np.arange(len(frame)).reshape(-1, 1)
    k = groups.shape[1]
    out = frame.iloc[groups[:, 0]][identifiers].reset_index(drop=True)
    out["n_trials"] = k
    out["pain_score"] = prediction[groups].mean(axis=1)
    default = bundle["default_intervals"][k]
    for kind in KINDS:
        limits = intervals(bundle["uncertainty"], prediction, groups, kind)
        for i, level in enumerate(COVERAGES):
            level_label = int(100 * level)
            out[f"{kind}_lo{level_label}"], out[f"{kind}_hi{level_label}"] = limits[:, i, :].T
        if kind == default:
            out["lo90"], out["hi90"] = limits[:, -1, :].T
    out["interval_model"] = default
    return out


def select_defaults(metrics):
    primary = metrics[metrics.nominal.eq(0.9)]
    return {int(k): min(KINDS, key=entries.set_index("model")["interval_score"].get)
            for k, entries in primary.groupby("trials")}


def train():
    frame, _, _ = load()
    frame = frame.loc[frame.rating.between(0, 10) & np.isfinite(frame[TRIAL_FEATURES]).all(axis=1)].reset_index(drop=True)
    frame["condition"] = frame.laser_power
    frame["session"] = 1
    print(f"{len(frame)} Zhao trials from {frame.global_subject.nunique()} participants", flush=True)
    folds, train_predictions, oof, mean_model = fit_predictors(frame)
    parts = []
    for name, (train_rows, test_rows) in folds.items():
        calibration = calibrate(frame.loc[train_rows], train_predictions[name][train_rows])
        parts.append(evaluate(frame.loc[test_rows], oof[test_rows], calibration, "Zhao study holdout"))
        print(f"Calibrated and evaluated {name}", flush=True)
    calibration = calibrate(frame, oof)
    externals = list(external_studies())
    for external in externals:
        external_prediction = mean_model.predict(external[TRIAL_FEATURES].to_numpy())
        parts.append(evaluate(external, external_prediction, calibration, "External transfer"))
        print(f"Evaluated {external.dataset.iloc[0]} on {len(external)} trials", flush=True)
    frame["family"] = "Zhao"
    multisite = pd.concat([frame] + [df.assign(family=df.dataset) for df in externals], ignore_index=True)
    folds, train_predictions, multisite_oof, multisite_model = fit_predictors(multisite, domain="family", balanced=True)
    for name, (train_rows, test_rows) in folds.items():
        holdout_calibration = calibrate(multisite.loc[train_rows], train_predictions[name][train_rows], balanced=True)
        validation = "Multisite Zhao holdout" if name == "Zhao" else "Multisite external holdout"
        parts.append(evaluate(multisite.loc[test_rows], multisite_oof[test_rows], holdout_calibration, validation))
        print(f"Multisite model evaluated with {name} fully held out", flush=True)
    multisite_calibration = calibrate(multisite, multisite_oof, balanced=True)
    results = pd.concat(parts, ignore_index=True)
    overall = summarize(results, ["validation", "trials", "model", "nominal"])
    by_study = summarize(results, ["validation", "dataset", "trials", "model", "nominal"])
    by_range_input = results.assign(predicted_range=pd.cut(results.predicted, [0, 3, 4, 5, 6, 7, 10], include_lowest=True))
    by_range = summarize(by_range_input, ["validation", "trials", "model", "nominal", "predicted_range"])
    compared = comparison_intervals(results)
    # Choose interval defaults using Zhao holdouts only. External studies stay an independent check.
    defaults = select_defaults(overall[overall.validation.eq("Zhao study holdout")])
    bundle = dict(mean_model=mean_model, uncertainty=calibration, features=TRIAL_FEATURES,
                  default_intervals=defaults)
    multisite_defaults = select_defaults(summarize(
        results[results.validation.str.startswith("Multisite")], ["trials", "model", "nominal"]
    ))
    multisite_bundle = dict(mean_model=multisite_model, uncertainty=multisite_calibration,
                            features=TRIAL_FEATURES, default_intervals=multisite_defaults)
    OUT.mkdir(exist_ok=True)
    overall.to_csv(OUT / "validation_summary.csv", index=False)
    by_study.to_csv(OUT / "validation_by_study.csv", index=False)
    by_range.to_csv(OUT / "validation_by_score_range.csv", index=False)
    compared.to_csv(OUT / "validation_bootstrap.csv", index=False)
    joblib.dump(bundle, OUT / "nurovo_pain_score.joblib")
    joblib.dump(multisite_bundle, OUT / "nurovo_multisite_pain_score.joblib")
    print(overall.query("nominal == 0.9").round(3).to_string(index=False))
    print(compared.round(3).to_string(index=False))
    print(f"Default intervals by trial count. Zhao: {defaults}, multisite: {multisite_defaults}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true")
    action.add_argument("--score", type=Path, metavar="TRIALS_CSV")
    parser.add_argument("--raw", action="store_true", help="Calculate features from baseline/response pairs")
    parser.add_argument("--model", type=Path, default=OUT / "nurovo_pain_score.joblib")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.train:
            train()
        else:
            if args.output is None:
                parser.error("--score requires --output")
            score_trials(joblib.load(args.model), pd.read_csv(args.score), args.raw).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
