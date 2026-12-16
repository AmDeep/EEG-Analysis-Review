"""Reusable scoring functions for the EEG pain formula families developed in this project.

Important:
- Every learned model must be fitted only on its training fold.
- Current study mode uses one post-condition NRS per participant-condition and
  baseline-normalized 2-second ongoing EEG features.
- Event-locked ERP formulas require actual stimulus-locked N1/N2/P2 features and
  trial-aligned ratings; they must not be applied to condition-level 2-second epochs.
- Published aggregate/demo coefficients are retained for reproducibility only and
  are explicitly marked exploratory, not deployable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence, Any
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

from .modeling import model_registry, pain_category


@dataclass(frozen=True)
class FormulaDefinition:
    formula_id: str
    display_name: str
    family: str
    predictors: str
    target: str
    use_in_current_protocol: bool
    status: str
    note: str


# Explicit catalogue for all formula families developed or discussed in this project.
FORMULA_CATALOG: tuple[FormulaDefinition, ...] = (
    FormulaDefinition("F00", "Training-fold mean baseline", "baseline", "none", "condition NRS", True, "reference", "Required comparator for every predictive model."),
    FormulaDefinition("F01", "Single-feature logistic sigmoid", "bounded nonlinear", "one EEG feature; alpha is the primary historical candidate", "condition NRS 0-10", True, "implemented", "Slope and intercept are fitted inside training folds; applies to one-feature sets only."),
    FormulaDefinition("F02", "Ridge linear", "linear", "one or more baseline-normalized EEG features", "condition NRS 0-10", True, "implemented", "L2 shrinkage; recommended multifeature reference."),
    FormulaDefinition("F03", "Elastic Net", "linear sparse", "one or more baseline-normalized EEG features", "condition NRS 0-10", True, "implemented", "L1/L2 regularization; useful with correlated bands/channels."),
    FormulaDefinition("F04", "Huber robust linear", "robust linear", "one or more baseline-normalized EEG features", "condition NRS 0-10", True, "implemented", "Reduces sensitivity to high-error rows; does not solve EEG artifacts."),
    FormulaDefinition("F05", "Polynomial degree-2 Ridge", "nonlinear interaction", "one or more EEG features", "condition NRS 0-10", True, "implemented", "Quadratic terms and pairwise interactions with shrinkage."),
    FormulaDefinition("F06", "Spline GAM approximation + Ridge", "nonlinear additive", "one or more EEG features", "condition NRS 0-10", True, "implemented", "Low-knot spline basis with Ridge; small-sample regularized GAM-style comparator."),
    FormulaDefinition("F07", "RBF Support Vector Regression", "nonlinear kernel", "one or more EEG features", "condition NRS 0-10", True, "implemented", "Nonlinear kernel comparator; tune only inside grouped training folds."),
    FormulaDefinition("F08", "Random Forest", "nonlinear tree ensemble", "one or more EEG features", "condition NRS 0-10", True, "implemented", "Nonlinear comparator; constrain depth and leaf size."),
    FormulaDefinition("F09", "Histogram Gradient Boosting", "nonlinear boosting", "one or more EEG features", "condition NRS 0-10", True, "implemented", "Nonlinear comparator; with small n it may overfit and must beat mean baseline."),
    FormulaDefinition("F10", "Quantile transformed Ridge", "rank/quantile", "one or more EEG features", "condition NRS 0-10", True, "implemented", "Fold-fitted quantile transform followed by Ridge."),
    FormulaDefinition("F11", "Ordinal cumulative-threshold logistic", "ordinal", "one or more EEG features", "expected NRS from pain-category probabilities", True, "implemented", "Cumulative logits; uses configured pain bands and returns expected score."),
    FormulaDefinition("F12", "Isotonic single-feature calibration", "monotone nonparametric", "one EEG feature", "condition NRS 0-10", True, "implemented", "Non-decreasing calibration; only use with adequate distinct training values."),
    FormulaDefinition("F13", "PCA latent score + Ridge", "latent linear", "one or more EEG features", "condition NRS 0-10", True, "implemented", "PCA fitted inside each training fold, then Ridge."),
    FormulaDefinition("F14", "PLS latent regression", "latent linear", "one or more EEG features", "condition NRS 0-10", True, "implemented", "PLS fitted inside each training fold with a safe component cap."),
    FormulaDefinition("F15", "Interaction-only Ridge", "nonlinear interaction", "one or more EEG features", "condition NRS 0-10", True, "implemented", "Pairwise interaction terms only, with Ridge shrinkage."),
    FormulaDefinition("F16", "Within-person centered feature/NRS association", "within-person statistical formula", "EEG feature and participant-centered NRS", "association, not a pain score", True, "implemented elsewhere", "Permutation must shuffle labels within participant; use participant-cluster bootstrap."),
    FormulaDefinition("F17", "Condition-adjusted association", "partial association", "EEG feature, subject and condition", "association, not a pain score", True, "implemented elsewhere", "Residual association controlling participant and condition fixed effects."),
    FormulaDefinition("F18", "Participant-specific intercept calibration", "personalization", "base-model predictions plus >=4 calibration ratings/person", "calibrated NRS", False, "utility implemented; not suitable for current 3-label design", "Requires calibration trials separate from future evaluation trials."),
    FormulaDefinition("F19", "EWMA temporal smoothing", "temporal", "ordered repeated predictions with actual time/trial order", "smoothed NRS", False, "implemented elsewhere; not current condition table", "Do not smooth BP/TENS/cold as if they formed a continuous time series."),
    FormulaDefinition("F20", "P2-only ERP regression", "event-locked ERP", "trial-locked P2 amplitude", "trial NRS", False, "requires event-locked ERP data", "Not estimable from ongoing 2-second epochs."),
    FormulaDefinition("F21", "N2-only ERP regression", "event-locked ERP", "trial-locked N2 amplitude", "trial NRS", False, "requires event-locked ERP data", "Not estimable from ongoing 2-second epochs."),
    FormulaDefinition("F22", "N2 + P2 peak-to-peak regression", "event-locked ERP", "trial-locked P2 minus N2", "trial NRS", False, "requires event-locked ERP data", "Requires validated event onsets and single-trial ERP extraction."),
    FormulaDefinition("F23", "N1/N2/P2 multipeak regression", "event-locked ERP", "trial-locked N1, N2, P2", "trial NRS", False, "requires event-locked ERP data", "Not estimable from ongoing condition epochs."),
    FormulaDefinition("F24", "AEP-6H six-feature model", "personalized ERP/spectral", "N1, N2, P2, alpha, beta, gamma", "trial NRS", False, "implemented in optional_event_locked_ERP", "Personalized temporal variant needs repeated trial ratings."),
    FormulaDefinition("F25", "AEP-6H low-rank nonlinear hybrid", "nonlinear ERP/spectral", "N1, N2, P2, alpha, beta, gamma", "trial NRS", False, "implemented in optional_event_locked_ERP", "Low-rank N2/P2 splines and N2×P2, N2×gamma interactions."),
    FormulaDefinition("F26", "Training-fold P2 power law", "nonlinear ERP", "trial-locked P2", "trial NRS", False, "implemented in optional_event_locked_ERP", "Fits its own exponent/scale only within training folds."),
    FormulaDefinition("F27", "Training-fold N2-P2 power law", "nonlinear ERP", "trial-locked P2-N2", "trial NRS", False, "implemented in optional_event_locked_ERP", "Requires event-locked ERP input."),
    FormulaDefinition("F28", "Published preliminary P2 inverse power law", "published transfer reference", "P2 in source-specific units", "source-specific pain rating", False, "reference only; not validated for this study", "Never use as deployed NRS conversion without same-scale external validation."),
    FormulaDefinition("F29", "Three-group-mean P2 demo line", "aggregate illustration", "published group-average P2", "approximate NRS band midpoint", False, "aggregate demonstration only", "Fit to only three group means; not an individual-level empirical model."),
    FormulaDefinition("F30", "Three-group-mean N2-P2 demo line", "aggregate illustration", "published group-average peak-to-peak amplitude", "approximate NRS band midpoint", False, "aggregate demonstration only", "Fit to only three group means; not an individual-level empirical model."),
    FormulaDefinition("F31", "Alpha/theta and theta/beta ratios", "spectral ratio features", "relative alpha/theta and theta/beta power", "predictor features for F02-F15", True, "implemented as feature functions", "Ratios are extracted by the current ongoing-EEG pipeline; validate incremental value with ablation."),
    FormulaDefinition("F32", "Peak alpha frequency", "spectral feature", "8-13 Hz PSD peak per C3/Cz/C4 and ROI", "predictor feature for F02-F15", True, "implemented", "Resolution depends on epoch length and Welch settings; 2-s epochs at 500 Hz have limited frequency resolution."),
    FormulaDefinition("F33", "Alpha envelope dynamics", "time-frequency feature", "log alpha-envelope mean and coefficient of variation", "predictor features for F02-F15", True, "implemented", "May reflect movement/EMG as well as cortical dynamics; retain artifact sensitivity checks."),
    FormulaDefinition("F34", "Sample entropy", "nonlinear complexity feature", "C3/Cz/C4 sample entropy", "optional predictor for F02-F15", True, "optional implementation", "Disabled by default; define embedding dimension/tolerance and test robustness to artifacts."),
    FormulaDefinition("F35", "Phase-locking value", "connectivity feature", "prespecified C3-Cz, Cz-C4 and C3-C4 band-limited PLV", "optional predictor for F02-F15", True, "optional implementation", "Disabled by default; assess reference, volume conduction and stimulation-artifact sensitivity."),
    FormulaDefinition("F36", "Epoch-to-epoch feature variability", "temporal variability feature", "within-condition SD and MAD across clean 2-s epochs", "predictor features for F02-F15", True, "implemented", "Epochs are aggregated within each participant-condition; they are not independent labelled observations."),
    FormulaDefinition("F37", "Frontal alpha asymmetry", "spatial spectral feature", "ln(right alpha power)-ln(left alpha power)", "optional predictor for F02-F15", False, "function available; excluded from current primary ROI", "The study's F3 electrode is interpolated and excluded; only use an independently recorded valid frontal pair."),
    FormulaDefinition("F38", "Normalized spectral entropy", "spectral complexity feature", "normalized Shannon entropy of 1-45 Hz PSD", "predictor feature for F02-F15", True, "implemented", "Entropy is calculated per epoch and aggregated per participant-condition."),
    FormulaDefinition("F39", "Infant noxious-EEG template matching", "population-specific event-locked template", "neonatal stimulus-locked EEG template and developmental-age metadata", "neonatal procedural-pain class/score", False, "not operationalized", "The earlier review listed this concept but no executable template, coefficients or neonatal dataset were specified. It is not applicable to this adult-volunteer protocol."),
)


FORMULA_CALLABLE_NAMES = {
    **{f"F{i:02d}": "fit_formula / predict_pain_scores" for i in range(0, 16)},
    "F16": "run_within_subject_association",
    "F17": "run_condition_adjusted_association",
    "F18": "fit_personalized_intercept / apply_personalized_intercept",
    "F19": "apply_temporal_ema / ewma_scores",
    **{f"F{i:02d}": "fit_event_locked_formula / predict_pain_scores" for i in range(20, 28)},
    "F28": "published_p2_inverse_power_reference (warning/reference only)",
    "F29": "published_three_group_p2_demo (warning/reference only)",
    "F30": "published_three_group_n2p2_demo (warning/reference only)",
    "F31": "calculate_epoch_features: ratio_alpha_theta / ratio_theta_beta",
    "F32": "calculate_epoch_features: peak_alpha_hz",
    "F33": "calculate_epoch_features: alpha_env_logmean / alpha_env_cv",
    "F34": "research_features.sample_entropy; optional config flag",
    "F35": "research_features.phase_locking_value; optional config flag",
    "F36": "aggregate_epoch_features: SD / MAD across clean epochs",
    "F37": "research_features.frontal_alpha_asymmetry (not current primary ROI)",
    "F38": "calculate_epoch_features: normalized PSD entropy",
    "F39": "infant_noxious_template_not_applicable (raises explanatory NotImplementedError)",
}


def formula_catalog_frame() -> pd.DataFrame:
    """Return all formulas and feature families, including their callable entry points."""
    frame = pd.DataFrame([d.__dict__ for d in FORMULA_CATALOG])
    frame["callable_function"] = frame["formula_id"].map(FORMULA_CALLABLE_NAMES)
    roles = {}
    roles.update({f"F{i:02d}": "pain_score_model" for i in range(0, 16)})
    roles.update({"F16": "statistical_association", "F17": "statistical_association"})
    roles.update({"F18": "personal_calibration_utility", "F19": "temporal_postprocessing"})
    roles.update({f"F{i:02d}": "event_locked_pain_score_model" for i in range(20, 28)})
    roles.update({f"F{i:02d}": "reference_only_not_deployable" for i in range(28, 31)})
    roles.update({f"F{i:02d}": "predictor_feature_family" for i in range(31, 39)})
    roles["F39"] = "not_implemented_population_specific_placeholder"
    frame["role"] = frame["formula_id"].map(roles).fillna("unclassified")
    return frame


def formula_estimators(scale_max: float = 10.0, categories: Mapping[str, Sequence[float]] | None = None,
                       seed: int = 42) -> dict[str, Any]:
    """Return fitted-on-training-data model estimators used by current condition-level formulas."""
    return model_registry(seed=seed, scale_max=scale_max, categories=dict(categories) if categories else None)


FORMULA_ID_TO_ESTIMATOR = {
    "F00": "Mean_baseline",
    "F01": "Sigmoid_single_feature",
    "F02": "Ridge_linear",
    "F03": "ElasticNet_linear",
    "F04": "Huber_robust_linear",
    "F05": "Polynomial2_Ridge",
    "F06": "Spline_GAM_Ridge",
    "F07": "SVR_RBF",
    "F08": "RandomForest",
    "F09": "HistGradientBoosting",
    "F10": "QuantileRank_Ridge",
    "F11": "OrdinalThresholdLogit",
    "F12": "Isotonic_single_feature",
    "F13": "PCA_Ridge_latent",
    "F14": "PLS_latent_linear",
    "F15": "InteractionOnly_Ridge",
}


def fit_formula(formula_name: str, X_train: pd.DataFrame | np.ndarray, y_train: Sequence[float],
                scale_max: float = 10.0, categories: Mapping[str, Sequence[float]] | None = None,
                seed: int = 42):
    """Fit one current-protocol formula by ID (F00-F15) or estimator name.

    This function fits fixed/default hyperparameters only. For scientific
    validation and model selection, call `analysis/02_score_validate.py`, which
    performs nested participant-grouped CV and fold-specific hyperparameter search.
    """
    requested = str(formula_name)
    estimator_name = FORMULA_ID_TO_ESTIMATOR.get(requested, requested)
    non_current = {
        **{f"F{i:02d}": "event-locked ERP features are required; use fit_event_locked_formula" for i in range(20, 28)},
        "F16": "this is an association statistic, not a score; use within_subject_feature_associations",
        "F17": "this is an adjusted association, not a score; use condition_adjusted_associations",
        "F18": "use fit_personalized_intercept with separate calibration data",
        "F19": "use apply_temporal_ema only for genuinely ordered repeated predictions",
        "F28": "reference-only published transfer formula; not a deployable NRS estimator",
        "F29": "aggregate-only illustration; not a deployable individual formula",
        "F30": "aggregate-only illustration; not a deployable individual formula",
    }
    if requested in non_current:
        raise ValueError(f"{requested} cannot be fitted as a current-protocol score: {non_current[requested]}.")
    registry = formula_estimators(scale_max=scale_max, categories=categories, seed=seed)
    if estimator_name not in registry:
        raise KeyError(f"Unknown formula '{formula_name}'. Use F00-F15 or one of: {sorted(registry)}")
    estimator, grid = registry[estimator_name]
    if grid:
        warnings.warn(
            "fit_formula uses default estimator parameters and does not tune them. "
            "Use participant-grouped nested CV in analysis/02_score_validate.py for model comparison.",
            RuntimeWarning, stacklevel=2)
    Xarr = np.asarray(X_train)
    if estimator_name in {"Sigmoid_single_feature", "Isotonic_single_feature"} and (Xarr.ndim != 2 or Xarr.shape[1] != 1):
        raise ValueError(f"{requested} requires exactly one EEG predictor column.")
    fitted = clone(estimator)
    fitted.fit(X_train, np.asarray(y_train, dtype=float))
    return fitted


def score_formula_bank(X_train: pd.DataFrame | np.ndarray, y_train: Sequence[float],
                       X_test: pd.DataFrame | np.ndarray, formula_ids: Sequence[str] | None = None,
                       scale_min: float = 0.0, scale_max: float = 10.0,
                       categories: Mapping[str, Sequence[float]] | None = None,
                       seed: int = 42) -> pd.DataFrame:
    """Fit all requested current-protocol formula IDs and return test predictions.

    Uses default model parameters, so this is for direct scoring / smoke tests.
    Never use these in-sample fitting results as validation; use the nested,
    participant-grouped validation CLI for all performance claims.
    """
    ids = list(formula_ids) if formula_ids is not None else list(FORMULA_ID_TO_ESTIMATOR)
    Xarr = np.asarray(X_train)
    if Xarr.ndim != 2:
        raise ValueError("X_train must be a two-dimensional feature matrix.")
    rows: dict[str, np.ndarray] = {}
    for fid in ids:
        if fid not in FORMULA_ID_TO_ESTIMATOR:
            raise ValueError(f"{fid} is not a current-protocol predictive formula ID. Available IDs: {list(FORMULA_ID_TO_ESTIMATOR)}")
        estimator_name = FORMULA_ID_TO_ESTIMATOR[fid]
        if estimator_name in {"Sigmoid_single_feature", "Isotonic_single_feature"} and Xarr.shape[1] != 1:
            continue
        fitted = fit_formula(fid, X_train, y_train, scale_max=scale_max, categories=categories, seed=seed)
        rows[f"{fid}_{estimator_name}"] = predict_pain_scores(fitted, X_test, scale_min, scale_max)
    if not rows:
        raise ValueError("No requested formula was applicable to the supplied feature matrix.")
    return pd.DataFrame(rows)


def fit_event_locked_formula(formula_id: str, X_train: pd.DataFrame, y_train: Sequence[float],
                             groups: Sequence[str] | None = None, seed: int = 42,
                             inner_splits: int = 3):
    """Fit an event-locked ERP formula F20-F27 from trial-aligned feature rows.

    Required input columns depend on the formula. This API deliberately refuses
    condition-level ongoing EEG tables. If `groups` are provided, hyperparameters
    are tuned with GroupKFold so one person never appears in both inner partitions.
    """
    from sklearn.model_selection import GroupKFold, GridSearchCV
    from optional_event_locked_ERP.aep6h_personalized_pipeline import build_regressors

    feature_map = {
        "F20": (['p2'], 'Ridge_linear'),
        "F21": (['n2'], 'Ridge_linear'),
        "F22": (['n2_p2'], 'Ridge_linear'),
        "F23": (['n1', 'n2', 'p2'], 'Ridge_linear'),
        "F24": (['n1', 'n2', 'p2', 'alpha', 'beta', 'gamma'], 'Ridge_linear'),
        "F25": (['n1', 'n2', 'p2', 'alpha', 'beta', 'gamma'], 'AEP6H_lowrank_spline_interactions'),
        "F26": (['p2'], 'P2_PowerLaw_training_fold'),
        "F27": (['n2_p2'], 'N2P2_PowerLaw_training_fold'),
    }
    if formula_id not in feature_map:
        raise KeyError(f"Event-locked formula ID must be one of {sorted(feature_map)}")
    X = X_train.copy()
    if formula_id == "F22" or formula_id == "F27":
        if "n2_p2" not in X and {"n2", "p2"}.issubset(X.columns):
            X["n2_p2"] = derive_n2_p2(X["p2"].to_numpy(float), X["n2"].to_numpy(float))
    cols, model_name = feature_map[formula_id]
    missing = [c for c in cols if c not in X.columns]
    if missing:
        raise ValueError(f"{formula_id} requires event-locked trial feature columns: {missing}")
    registry = build_regressors(seed=seed, feature_cols=cols)
    estimator, grid = registry[model_name]
    if grid and groups is not None:
        g = np.asarray(groups)
        if len(g) != len(X):
            raise ValueError("groups must have one participant ID per training trial.")
        n_splits = min(int(inner_splits), len(np.unique(g)))
        if n_splits >= 2:
            search = GridSearchCV(estimator, grid, scoring="neg_mean_absolute_error",
                                  cv=GroupKFold(n_splits=n_splits), n_jobs=1, refit=True,
                                  error_score="raise")
            search.fit(X[cols], np.asarray(y_train, float), groups=g)
            return search.best_estimator_
    if grid:
        warnings.warn("No grouped tuning was performed; this fit uses default hyperparameters. Supply groups or use the event-locked validation CLI.",
                      RuntimeWarning, stacklevel=2)
    fitted = clone(estimator)
    fitted.fit(X[cols], np.asarray(y_train, dtype=float))
    return fitted


def predict_pain_scores(fitted_model, X: pd.DataFrame | np.ndarray,
                        scale_min: float = 0.0, scale_max: float = 10.0) -> np.ndarray:
    """Generate bounded pain scores from a fitted formula."""
    pred = np.asarray(fitted_model.predict(X), dtype=float).reshape(-1)
    if not np.isfinite(pred).all():
        raise ValueError("Formula produced non-finite predictions; inspect input features and fitted model.")
    return np.clip(pred, float(scale_min), float(scale_max))


def robust_baseline_z(task_value: Sequence[float] | np.ndarray,
                      baseline_values: Sequence[float] | np.ndarray,
                      clip: float = 5.0) -> np.ndarray:
    """Baseline-normalize task feature(s) using baseline median and MAD scale."""
    task = np.asarray(task_value, dtype=float)
    base = np.asarray(baseline_values, dtype=float)
    base = base[np.isfinite(base)]
    if base.size < 2:
        raise ValueError("At least two finite baseline feature values are required.")
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.std(base, ddof=1)) if base.size > 1 else 1.0
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return np.clip((task - med) / scale, -float(clip), float(clip))


def derive_n2_p2(p2: Sequence[float] | np.ndarray,
                 n2: Sequence[float] | np.ndarray) -> np.ndarray:
    """Compute event-locked N2-P2 peak-to-peak amplitude in the supplied common units."""
    p2_arr, n2_arr = np.asarray(p2, dtype=float), np.asarray(n2, dtype=float)
    if p2_arr.shape != n2_arr.shape:
        raise ValueError("P2 and N2 arrays must have identical shapes.")
    return p2_arr - n2_arr


def fit_personalized_intercept(calibration_predictions: Sequence[float],
                               calibration_ratings: Sequence[float],
                               shrinkage: float = 4.0, min_calibration_rows: int = 4) -> dict[str, float]:
    """Fit a shrinkage-stabilized personal intercept using calibration rows only.

    Do not use the target/test rows in calibration. The current study has at most
    three condition labels/participant, so the default minimum of four deliberately
    prevents fitting a personal intercept from the interim design.
    """
    pred = np.asarray(calibration_predictions, dtype=float)
    y = np.asarray(calibration_ratings, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(y)
    pred, y = pred[valid], y[valid]
    if len(pred) < int(min_calibration_rows):
        raise ValueError(f"Need at least {min_calibration_rows} calibration rows; received {len(pred)}.")
    if shrinkage < 0:
        raise ValueError("shrinkage must be nonnegative.")
    raw = float(np.mean(y - pred))
    factor = len(y) / (len(y) + float(shrinkage))
    return {"raw_offset": raw, "shrinkage_factor": factor, "offset": raw * factor,
            "n_calibration_rows": int(len(y)), "shrinkage": float(shrinkage)}


def apply_personalized_intercept(predictions: Sequence[float], calibration: Mapping[str, float],
                                 scale_min: float = 0.0, scale_max: float = 10.0) -> np.ndarray:
    """Apply a previously fitted personal calibration offset to future predictions."""
    p = np.asarray(predictions, dtype=float)
    return np.clip(p + float(calibration["offset"]), scale_min, scale_max)


def run_within_subject_association(df: pd.DataFrame, features: Sequence[str],
                                   n_perm: int = 2000, n_boot: int = 2000,
                                   seed: int = 42) -> pd.DataFrame:
    """F16: participant-centred EEG-feature/NRS association, with within-person permutations."""
    from .statistics import within_subject_feature_associations
    return within_subject_feature_associations(df, list(features), n_perm=n_perm, n_boot=n_boot, seed=seed)


def run_condition_adjusted_association(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """F17: residual association controlling participant and condition fixed effects."""
    from .statistics import condition_adjusted_associations
    return condition_adjusted_associations(df, list(features))


def smooth_temporal_scores(scores: pd.DataFrame, subject_col: str = "participant_id",
                           time_col: str = "time_s", score_col: str = "predicted_nrs",
                           alpha: float = 0.35) -> pd.DataFrame:
    """F19: apply EWMA to genuine within-person ordered scores; not condition means."""
    from .temporal import apply_temporal_ema
    return apply_temporal_ema(scores, subject_col=subject_col, time_col=time_col,
                              score_col=score_col, alpha=alpha)


def extract_feature_family(formula_id: str, epoch: np.ndarray, sfreq: float, config: dict) -> dict[str, float]:
    """Calculate one conversation-derived EEG feature family from a clean epoch.

    F31 = alpha/theta and theta/beta ratios; F32 = peak alpha frequency;
    F33 = alpha-envelope dynamics; F38 = normalized spectral entropy.
    The calculation delegates to the same deterministic extractor used by the
    main study pipeline, avoiding a second implementation with different PSD
    settings or band definitions.
    """
    from .features import calculate_epoch_features
    allowed = {"F31", "F32", "F33", "F38"}
    if formula_id not in allowed:
        raise ValueError(f"{formula_id} is not an epoch-level feature-family ID; choose one of {sorted(allowed)}.")
    features = calculate_epoch_features(epoch, sfreq, config)
    if formula_id == "F31":
        prefixes = ("ratio_alpha_theta", "ratio_theta_beta")
    elif formula_id == "F32":
        prefixes = ("peak_alpha_hz",)
    elif formula_id == "F33":
        prefixes = ("alpha_env_logmean", "alpha_env_cv")
    else:
        prefixes = ("entropy",)
    return {key: float(value) for key, value in features.items()
            if any(key == prefix or key.startswith(prefix + "_") for prefix in prefixes)}


def infant_noxious_template_not_applicable(*args, **kwargs):
    """Explicit placeholder for the earlier neonatal-template concept.

    No exact template, coefficient set or neonatal source data were supplied in
    the conversation, and this adult protocol cannot validate neonatal signals.
    """
    raise NotImplementedError(
        "F39 is not implemented: a neonatal event-locked reference template, "
        "developmental-age stratification and neonatal validation dataset are required."
    )


def formula_function_for_id(formula_id: str):
    """Resolve a catalogue ID to its callable entry point (not to a fitted model)."""
    from functools import partial
    from .research_features import (sample_entropy, phase_locking_value,
                                    frontal_alpha_asymmetry, peak_alpha_frequency,
                                    alpha_envelope_dynamics, epoch_feature_variability)
    mapping = {
        **{f"F{i:02d}": partial(fit_formula, f"F{i:02d}") for i in range(16)},
        "F16": run_within_subject_association,
        "F17": run_condition_adjusted_association,
        "F18": fit_personalized_intercept,
        "F19": smooth_temporal_scores,
        **{f"F{i:02d}": partial(fit_event_locked_formula, f"F{i:02d}") for i in range(20, 28)},
        "F28": published_p2_inverse_power_reference,
        "F29": published_three_group_p2_demo,
        "F30": published_three_group_n2p2_demo,
        "F32": peak_alpha_frequency,
        "F33": alpha_envelope_dynamics,
        "F34": sample_entropy,
        "F35": phase_locking_value,
        "F36": epoch_feature_variability,
        "F37": frontal_alpha_asymmetry,
        "F39": infant_noxious_template_not_applicable,
    }
    if formula_id in {"F31", "F32", "F33", "F38"}:
        return partial(extract_feature_family, formula_id)
    if formula_id not in mapping:
        raise KeyError(f"Unknown formula/feature ID {formula_id!r}.")
    return mapping[formula_id]


# Historical aggregate-only equations retained as reproducibility references.
# They must not be used as deployable scoring functions.
def published_p2_inverse_power_reference(p2: Sequence[float] | float) -> np.ndarray:
    """Invert the source-reported P2=8.1*NRS^0.78 relationship (reference only)."""
    x = np.asarray(p2, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.power(np.maximum(x, 0.0) / 8.1, 1.0 / 0.78)
    warnings.warn("Source-specific preliminary power-law reference; not validated for this study's scale or EEG units.",
                  RuntimeWarning, stacklevel=2)
    return result


def published_three_group_p2_demo(p2: Sequence[float] | float) -> np.ndarray:
    """Three-group-mean illustration: NRS ~= 3.812 + 0.1653*P2; not deployable."""
    warnings.warn("Aggregate-only line fitted to three published group means; not an individual-level model.",
                  RuntimeWarning, stacklevel=2)
    return 3.812 + 0.1653 * np.asarray(p2, dtype=float)


def published_three_group_n2p2_demo(n2p2: Sequence[float] | float) -> np.ndarray:
    """Three-group-mean illustration: NRS ~= 3.731 + 0.08556*(P2-N2); not deployable."""
    warnings.warn("Aggregate-only line fitted to three published group means; not an individual-level model.",
                  RuntimeWarning, stacklevel=2)
    return 3.731 + 0.08556 * np.asarray(n2p2, dtype=float)


def evaluate_score_groups(y_true: Sequence[float], y_pred: Sequence[float],
                          categories: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """Return observed and predicted pain categories plus a simple exact grouping rate."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0, 10)
    if yt.shape != yp.shape:
        raise ValueError("Observed and predicted score arrays must have identical shapes.")
    obs = pain_category(yt, dict(categories))
    pred = pain_category(yp, dict(categories))
    return {"observed_categories": obs, "predicted_categories": pred,
            "exact_category_accuracy": float(np.mean(obs == pred)),
            "within_one_category_step": float(np.mean([abs(list(categories).index(a)-list(categories).index(b)) <= 1
                for a,b in zip(obs,pred)]))}
