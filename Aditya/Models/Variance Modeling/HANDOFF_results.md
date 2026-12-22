# Nurovo EEG pain-score project: results handoff

Status as of 2026-10-19. Everything here is reproducible from scripts in
`Nurovo/Code/Baseline Models/response_analysis/` (abbreviated `RA/`) unless
another folder is named. `RA/README.md` has full per-stage detail for Stages 1-20.

## 1. Goal and constraints

- **Product goal:** a pain score from EEG that is accurate WITHOUT knowing
  the laser intensity at inference time. Laser intensity and NRS ratings are
  training targets only.
- **Target population:** every patient has their own baseline (resting,
  pre-stimulus) EEG recording. Assume NO rated calibration stimuli are
  available, unless the user says otherwise.
- **Preferred target going forward:** self-reported pain, NRS 0-10
  (`rating`). `laser_power` is a proxy.
- **Validation rule used everywhere:** GroupKFold (5 folds) on
  `global_subject`, so no person appears in both train and test. Any
  normalization or scaling is fit on the training fold only. Report
  held-out numbers only.

## 2. Data

- 9 OpenNeuro laser-evoked-potential datasets (Zhao et al. 2025):
  ds005280, ds005284, ds005285, ds005286, ds005289, ds005291, ds005292,
  ds005293, ds005473.
- Size: 678 subjects, 29,515 trials, 28 EEG channels, 250 Hz.
- Epochs: baseline window [-1, 0) s and response window [0, 1) s.
  - `RA/nurovo_epochs_baseline_all.npz` holds all 9 datasets.
  - `RA/nurovo_epochs_baseline.npz` holds the 2-dataset cohort.
- **Design caveat (important):** only ds005293 + ds005473 (124 subjects,
  10,984 trials) give each person many intensities.
  - The other 7 datasets give each person one or two fixed intensities.
  - So any person-level or study-level input can "predict" intensity by
    identifying the study. Always check gains on the 124-subject cohort,
    and/or against a dataset-identity control.
- Labels file: `Nurovo/Code/Data Analysis/lep_eda_output/labels_combined.csv`.
- **Label join (important):** `CNN/build_epochs.py` numbers each subject's
  epochs 0..n-1 after sorting that subject's labels by `epoch`.
  - Labels start at epoch 1, so a naive join on `epoch` misaligns trials.
  - Correct join: sort by (global_subject, epoch), take cumcount as the
    epoch index. Here global_subject = dataset + "_" + subject, e.g.
    `ds005280_sub-001`.
  - Check: with this join, laser_power agrees on all 29,515 rows.
- Rating quality:
  - 1,061 trials have no rating.
  - 2 trials have ratings > 10 (up to 34), in ds005291/ds005292. These are
    impossible on a 0-10 NRS and were dropped.
  - About 92% of ratings are integers.
- Known feature-file bugs (in `KNNs/`):
  - `permutation_entropy` in `KNNs/features_cz_erp_merged.csv` is constant 0.
  - `n2p2_peaktopeak` is exactly P2 minus N2, a linear dependency.

## 3. Best results so far

All numbers below are on held-out people.

| What | Result | Source |
|---|---|---|
| Two-CNN ensemble, predicting laser energy | 76.9% of trials, 82.1% of subjects (95% CI 80.4-83.8%) within +/-0.5 units; MAE 0.448 | `CNN/confirmed_ensemble_metrics.json` |
| Stage 16 CNN alone (raw 28 channels), laser | r = 0.483 | RA Stage 16 |
| Hand-crafted (Stage 17) + CNN ensemble, laser | r = 0.511 | `RA/stage17_vs_stage16_comparison.csv` |
| Resting EEG -> separately measured pain threshold | r = 0.355 (was 0.21) | RA Stage 7, Stage 17 rerun |
| Population-referenced deployable score, laser | r = 0.392 | RA Stage 8, Stage 17 rerun |
| **NRS: Stage 18 features + patient-baseline normalization, gradient boosting** | **single trial r = 0.359; averaged over 5 stimuli r = 0.429, MAE 1.36, 43% within +/-1 NRS** | RA Stage 20b/20c |

## 4. Stage summary

### Stages 1-17 (detail in `RA/README.md`)

- **Stages 1-2.** Baseline-normalized EEG change (z = (response - trial
  baseline) / subject baseline SD) tracks intensity. The composite "Nurovo
  Neural Response Score" (ridge) gets CV r = 0.494 within-subject and 0.327
  pooled.
- **Stages 3-6.** Intensity explains about half the score variance (eta^2
  0.48, 0.536 with Stage 17 features).
  - The spread grows with intensity: Levene p = 1e-74.
  - Most between-person variance is a stable offset; slope differences are
    about 17%.
  - Resting theta/alpha ratio predicts sensitivity. In Stage 6 (20
    features), sensitivity is predicted at r = 0.439 and explains about 21%
    of slope variance.
- **Stage 7.** Resting EEG alone predicts the separately measured
  Pain_Threshold: r = 0.21, rising to 0.355 with Stage 17 features.
- **Stage 8.** A population-average baseline works as well as each person's
  own baseline (r = 0.320 vs 0.327). Stage 17 features raise it to 0.392.
- **Stage 9.** Adding N2/P2 ERP covariates gives only +0.010 R^2.
- **Stages 10-14.** PCA, t-SNE, UMAP, Kernel PCA, Isomap and LLE all find
  that baseline EEG does not predict the upcoming intensity (<4% R^2). This
  is expected.
- **Stages 15-16.** The push for r > 0.97 was dropped as physiologically
  unreachable. The CNN reached r = 0.483, and a bigger CNN did not improve it
  (0.477).
- **Stage 17.** Added 36 literature-based features: time-resolved band
  power, aperiodic slope, Riemannian covariance, and others.
  - Gains: composite r 0.494 -> 0.521; pain-threshold r 0.21 -> 0.355.
  - Features that failed: gamma-burst power, phase locking (PLV),
    phase-amplitude coupling, frontal asymmetry.

### Work done in this session

**Stage 6 rerun on Stage 17's 56 features** (`stage17_standardized_*`):
the new features make sensitivity prediction WORSE (r 0.439 -> 0.237).

- 56 features over 124 subjects overfits.
- With nested-CV regularization: r = 0.334 for all 56 features, 0.370 for
  the original 20.
- Slope-variance reduction: 12-14.5%, against the correct Stage 17 no-covariate
  slope variance of 0.02755.
- Note: the script hard-codes 0.02202 as its comparison value, so its
  printed "-17.6%" is meaningless.
- Conclusion: the Stage 17 features improve tracking of the response, not
  the explanation of individual differences.

**Is the growing spread caused by normalization?** No (124 subjects).
Spread from lowest to highest intensity:

| Score version | Growth in spread |
|---|---|
| Raw response, no baseline | 2.7x |
| Response minus trial baseline | 2.1x |
| Baseline z-score (current) | 5.1x |

- Prediction r is about the same for all three (0.48-0.49).
- Normalization roughly doubles the visible fan, mostly by shrinking the
  low-intensity spread.
- Much of the fan is multiplicative. Raw signal variance grows 3.8x, but
  only 1.3x on a log scale.
- NRS rating spread:
  - Trial level: grows 1.5x (SD 1.58 -> 2.33), significant but uneven
    (1.31 at 4.25 J).
  - Subject-averaged: flat (Levene p = 0.2).
- Plots:
  - `RA/plots/variance_vs_intensity_nurovo_vs_rating.png`: Stage 17 score
    SD 0.23 -> 0.50 (2.1x) vs NRS 1.5x.
  - `RA/plots/nrs_vs_laser_intensity*.png`.
- NRS vs laser across all 9 datasets: r = 0.32; rating ≈ 1.60 + 1.06 x J.
  Mean rating goes 2.2 -> 6.0 and plateaus from 3.75 J.

**Stage 18 (written by the user before this session; not changed):**
`stage18_review_feature_score.py`.

- 14 metrics from a pain-EEG review table: N2-P2 amplitude, response
  variability, spectral entropy, alpha envelope CV, theta (Cz and midline),
  sensorimotor alpha/beta, gamma, phase locking in theta/alpha/beta,
  frontal alpha asymmetry, peak alpha frequency.
- Each metric is a delta-z.
- Three weighting schemes (rank, r-weighted, ridge), scored vs laser:
  ridge CV r = 0.364.
- Interactive demo: `stage18_pain_score_demo.html`.

**Stage 18 NRS variant** (`stage18_nrs_score.py`):

- Same 14 metrics with ranks, signs and weights fit to NRS. Produces
  `stage18_nrs_pain_score_demo.html` plus `stage18_nrs_*.csv`.
- Fitting to NRS barely changes accuracy. Ridge vs NRS: r = 0.326 when fit
  to NRS, 0.324 when fit to laser.
- The top metrics are the same either way: response variability, N2-P2,
  spectral entropy, alpha envelope CV.
- Better NRS prediction therefore needs better signal, not different
  weights.

**Stage 19: heteroscedasticity corrections** (`stage19_variance_correction.py`).
Methods tested:

- ridge
- ridge with inverse-variance weights (WLS)
- gradient boosting (HGB)
- HGB with WLS
- a generative inverse model, score ~ N(mu(L), sigma(L)^2), predicting the
  posterior mean, with a pooled-sigma control

Results:

- Nothing helps. All methods fall within 0.015 r: laser 0.349-0.364, NRS
  0.318-0.334. HGB is best.
- Error is largest at both ends of the target range. NRS MAE by quintile:
  2.83 / 1.26 / 0.70 / 1.29 / 3.02.
- That pattern is regression to the mean from weak per-trial signal, not a
  variance problem.

Follow-ups:

- Averaging k trials raises r (laser 0.36 -> 0.52 at k = 10) but barely moves
  MAE. The residual is a per-person offset.
- Calibrating that offset from n rated trials (empirical-Bayes shrinkage),
  on the 124 subjects with n = 5:
  - laser r 0.57 -> 0.64, within +/-0.5 J 44% -> 49%
  - NRS r 0.36 -> 0.42
- The all-9-datasets version looks far bigger (laser r 0.72), but early
  trials give away the fixed intensity, so it is invalid.

**Stage 20: what a baseline recording can do** (`stage20_baseline_personalization.py`,
`stage20b_personal_z_ablation.py`, `stage20c_averaging.py`):

- **A person's baseline profile does NOT predict their offset.** The
  profile is the mean and SD of the 14 metrics over that person's baseline
  windows.
  - It adds nothing beyond study identity.
  - The two-stage offset model does nothing.
  - Gains from the profile alone come from identifying the study. The
    dataset one-hot is a control only and is not deployable.
- **Patient-baseline normalization helps:** express each metric as
  (response - person's baseline mean) / person's baseline SD, and use it
  alongside the per-trial delta-z (model `H_both`). No dataset label, no
  profile.

| Target | r across trials | Within-person Spearman rho | People improved | Wilcoxon p |
|---|---|---|---|---|
| NRS (676 people) | 0.334 -> 0.359 | 0.338 -> 0.372 | 66% | < 1e-4 |
| Laser (124 people) | 0.364 -> 0.394 | 0.602 -> 0.622 | 66% | < 1e-4 |

- Combined with averaging k stimuli (same person, same laser level), NRS:

| k | Current model (A_trial) r | Normalized model (H_both) r | Within +/-1 NRS | MAE |
|---|---|---|---|---|
| 1 | 0.334 | 0.359 | 0.32 -> 0.33 | 1.82 -> 1.80 |
| 5 | 0.413 | 0.429 | 0.43 | 1.36 |
| 10 | 0.420 | 0.435 | 0.46 | 1.30 |

- Report for humans: https://claude.ai/artifact/PXXrcZHUhV97fneeEng3kn
  (private; local copy `RA/stage19_20_report.html`).

## 5. Recommended protocol

1. Record a resting baseline before any stimulus.
2. Normalize each response against that person's baseline distribution, in
   addition to the per-trial delta.
3. Average about 5 stimuli per reported reading.

## 6. Open questions and next steps (priority order)

1. **Baseline length.** All Stage 20 numbers use the 1 s pre-stimulus
   windows, pooled across a person's trials. Test how long a standalone
   resting recording must be for the personal mean/SD to stabilize.
2. **Apply patient-baseline normalization to the CNN** (`CNN/train_eegnet.py`,
   `RA/stage16_full_scale_cnn.py`). The CNN is the strongest single model
   and has never been trained on NRS.
3. **Train the CNN on NRS** (`rating`) instead of laser_power. Use the label
   join above.
4. **Rated calibration.** If a short rating step becomes clinically
   acceptable, it is the largest known gain. Do a proper study:
   - randomized calibration trials
   - person-level slope as well as offset (mixed model)
   - minimum number of ratings needed
5. **Signal-limited regime.** Per-trial r is about 0.33-0.36 for NRS.
   Variance correction, reweighting and feature re-weighting are exhausted.
   Gains will come from more signal: better features or models, or more
   trials per reading.

## 7. Pitfalls to avoid

- Don't report gains on all 9 datasets for any person-level or
  calibration-type input without the 124-subject or dataset-control check.
  Study identity leaks intensity.
- Don't join labels on raw `epoch`; use the positional join in section 2.
- Use within-person Spearman rho as the offset-immune metric. Cross-trial r
  can be inflated by between-person and between-study differences.
- `stage6_standardized_score.py` prints its % reduction against a
  hard-coded Stage 4 slope variance (0.02202). Recompute it for any new score.
- Stage 5's ridge r = 0.33 on residuals is partly mechanical: a trial's
  baseline is used both in the feature and in the target.
- Scratch-only analyses from this session, re-derivable but not saved as
  stage scripts:
  - the normalization-vs-spread check
  - the k-averaging and rated-calibration checks in Stage 19
  - the nested-CV Stage 6 diagnostic
  Their numbers are in this file and in `RA/README.md`.
