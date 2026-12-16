# Non-laser EEG pain-score formula validation and heteroscedasticity audit

**Analysis date:** 16 December 2026  
**Primary dataset:** Gozzi et al., *Unravelling the physiological and psychosocial signatures of pain by machine learning* (Zenodo 10.5281/zenodo.12570277)  
**Target:** observed reported pain intensity, NRS 0–10  
**Primary evaluation:** held-out participants; 92 development participants and 24 test participants; 11,121 retained pain-event observations after the source audit.

## Executive conclusion

The current EEG-only formulas do **not** provide a reliable general-purpose continuous pain score on this non-laser dataset. Ridge and a nonlinear MLP perform only marginally better than a training-mean baseline. Both compress predictions into a narrow interval around 3–4, while the observed ratings span the 0–10 scale. The result is severe regression-to-the-mean: low pain is overestimated and high pain is substantially underestimated.

Residual variance is not constant. Naive row-level Breusch–Pagan-style tests and Brown–Forsythe tests flag heterogeneity by pain level. However, participant-cluster bootstrap gives an important nuance: the high/low residual-variance ratio confidence interval crosses 1.0, while a within-person slope of squared residuals against NRS is modestly positive. Thus the evidence supports **pain-level-related residual structure**, but not a simple population rule that variance always increases monotonically with pain. The variance pattern is high at the floor, lowest in the middle, and rises again at the upper end.

The clearest major error is not a small variance misspecification: it is inadequate signal-to-rating calibration and poor dynamic range. A variance correction alone cannot repair that point-prediction failure.

## 1. Source and data audit

The Zenodo dataset record describes 118 participants: 81 people across CRPS, low-back-pain and spinal-cord-injury neuropathic-pain cohorts, plus 37 healthy participants. It describes 4,697 experimentally induced pain trials and physiological EDA/EEG data. The associated paper is Gozzi et al. (2024), DOI 10.1016/j.medj.2024.07.016.

The source feature release used by the project contains `Trials.pkl`, `Subjects.csv` and `SubjectAreas.csv`. The analysis audit found:

| Audit item | Result |
|---|---:|
| Rows in supplied `Trials.pkl` | 22,428 |
| Participant IDs in supplied table | 117 |
| Unique `(id, Area, B, iTrial)` keys | 11,214 |
| Duplicate rows per key | two rows per key; paired event/baseline physiology |
| Participant quarantined | `CRPP_128` (duplicated physiological vectors across trials) |
| Retained pain-event observations | 11,121 |
| Retained participants | 116 |
| Development split | 8,901 observations / 92 participants |
| Held-out test split | 2,220 observations / 24 participants |

**Label handling:** `pain=1` rows are event observations. The paired `pain=0` rows are baseline physiology; they are not extra independent trials and must not be assigned zero pain. The model joins event and baseline observations using the participant/area/block/trial keys. The old 342-formula run aggregated two rows per key; the later Gozzi pipeline explicitly quarantined the duplicate-feature participant and treated event/baseline rows separately. These are distinct runs and their results should not be pooled as though they were one identical split.

**Target limitation:** this release has observed NRS ratings but no numeric physical stimulus intensity column in the supplied data. It therefore tests EEG-to-reported-pain scoring, not EEG-to-stimulus-dose decoding. NRS is subjective experience and may differ from the physical stimulus dose.

**Feature limitation:** the fitted EEG-only models use precomputed summary EEG features (event band powers, relative band powers, peak-frequency and entropy/statistical descriptors). The present run did not reprocess raw EEG waveforms. Exact channel, band boundaries, units, filters and event windows have not been harmonized against other source datasets. The original paper's wider EDA/EEG and psychosocial analyses do not imply that an EEG-only continuous NRS regression model should achieve the paper's reported pain-classification accuracy.

## 2. Formula/model performance on held-out participants

The test set contains 2,220 event observations from 24 entirely held-out participants. The same held-out rows are used for the comparisons below.

| Model / feature view | MAE (NRS) | RMSE | R² | Pearson r | Prediction SD |
|---|---:|---:|---:|---:|---:|
| Training-mean baseline | 2.283 | 2.633 | -0.017 | not defined (constant) | 0.000 |
| EEG-only Ridge | 2.243 | 2.594 | 0.012 | 0.153 | 0.307 |
| EEG-only MLP | 2.233 | 2.588 | 0.017 | 0.158 | 0.298 |
| Paired-baseline EEG Ridge | 2.244 | 2.599 | 0.009 | 0.133 | 0.402 |
| Paired-baseline EEG spline + Ridge | 2.247 | 2.600 | 0.008 | 0.134 | 0.360 |
| Multimodal Ridge (EEG + EDA/physiology) | 2.263 | 2.635 | -0.018 | 0.162 | 0.946 |
| Multimodal spline + Ridge | 2.269 | 2.634 | -0.018 | 0.166 | 0.956 |

The EEG-only MLP reduces MAE by only about 0.050 NRS points versus the training-mean baseline. Its R² is approximately 0.017. The Ridge model reduces MAE by about 0.040 points and gives R² around 0.012. These differences are too small to support a useful score, particularly given the weak correlation and compressed predictions.

The EEG-only prediction ranges are also narrow:

| Model | Minimum prediction | Maximum prediction | Observed NRS SD | Prediction SD |
|---|---:|---:|---:|---:|
| EEG-only Ridge | 2.410 | 4.790 | 2.611 | 0.307 |
| EEG-only MLP | 2.687 | 4.548 | 2.611 | 0.298 |

Neither output uses the available 0–10 rating range. The models largely predict an average pain value regardless of whether the participant reported little or substantial pain.

## 3. Pain-level calibration and major score errors

The held-out data were grouped by observed NRS. The table reports mean observed rating, mean model prediction and signed error (`observed NRS − predicted NRS`). Positive signed error means underprediction; negative means overprediction.

| Observed NRS band | Test n | Mean observed NRS | Mean Ridge prediction | Signed error | Ridge MAE | Ridge residual variance |
|---|---:|---:|---:|---:|---:|---:|
| 0–2 | 1,055 | 0.809 | 3.363 | -2.555 | 2.555 | 0.720 |
| 3–4 | 487 | 3.479 | 3.323 | +0.157 | 0.513 | 0.345 |
| 5–6 | 373 | 5.462 | 3.401 | +2.062 | 2.062 | 0.288 |
| 7–10 | 305 | 7.662 | 3.512 | +4.150 | 4.150 | 0.564 |

The MLP shows essentially the same pattern: signed errors are approximately -2.499, +0.204, +2.115 and +4.206 across the same bands. This is a serious calibration defect, not merely a poor choice of nonlinear function.

**Observed failure modes:**

1. **Floor overestimation:** ratings around 0–2 are scored near 3.3–3.4.
2. **Upper-range underestimation:** ratings around 7–10 are scored near 3.5.
3. **Weak discrimination:** held-out Pearson correlations are only about 0.15–0.16.
4. **Dynamic-range collapse:** prediction SD is roughly 0.30 against observed NRS SD of 2.61.
5. **Nonlinear expansion did not solve the problem:** MLP, spline Ridge and the earlier large formula screen did not recover the missing dynamic range.

## 4. Heteroscedasticity analysis

Residuals are defined as `e = observed NRS − predicted NRS`. Heteroscedasticity tests were applied to held-out residuals for EEG-only Ridge and MLP.

### 4.1 Row-level diagnostic tests (nominal p-values)

| Model | Test | Statistic | p-value | Interpretation |
|---|---|---:|---:|---|
| Ridge | BP-style `e² ~ observed NRS` | LM = 144.47; R² = 0.065 | 2.81×10⁻³³ | Squared error varies with NRS |
| Ridge | BP-style `e² ~ prediction` | LM = 58.72; R² = 0.026 | 1.81×10⁻¹⁴ | Squared error varies with fitted score |
| Ridge | Brown–Forsythe across four NRS bands | F(3,2216) = 60.06 | 2.52×10⁻³⁷ | Residual spread differs by pain band |
| MLP | BP-style `e² ~ observed NRS` | LM = 194.49; R² = 0.088 | 3.33×10⁻⁴⁴ | Squared error varies with NRS |
| MLP | BP-style `e² ~ prediction` | LM = 57.10; R² = 0.026 | 4.14×10⁻¹⁴ | Squared error varies with fitted score |
| MLP | Brown–Forsythe across four NRS bands | F(3,2216) = 62.02 | 1.68×10⁻³⁸ | Residual spread differs by pain band |

**Important inference limitation:** these standard row-level p-values treat trials as independent. Trials are clustered within 24 people, so the displayed p-values are diagnostic flags, not cluster-adjusted population inference. The following participant bootstrap is more appropriate for assessing the uncertainty in the variance pattern.

### 4.2 Participant-cluster bootstrap

A nonparametric bootstrap resampled the 24 held-out participants with replacement (2,000 replicates), keeping all trials from a sampled participant together. Two diagnostics were calculated:

- Ratio of residual variance in NRS 7–10 to residual variance in NRS 0–2.
- Pooled within-participant slope of squared residuals against observed NRS, after demeaning NRS and squared residuals within each participant.

| Model | High/low residual variance ratio | 95% participant-bootstrap CI | Within-person slope of `e²` vs NRS | 95% participant-bootstrap CI |
|---|---:|---:|---:|---:|
| EEG-only Ridge | 0.783 | [0.577, 1.091] | 1.140 | [0.023, 2.308] |
| EEG-only MLP | 0.786 | [0.578, 1.102] | 1.241 | [0.148, 2.476] |

The high/low variance ratio point estimate is below 1, but its confidence interval crosses 1. The data do not establish that the upper pain band is more variable than the floor band. By contrast, the pooled within-person squared-error slope is positive and its cluster-bootstrap interval is just above zero for both models. Taken together, this suggests a modest within-person increase in squared error as pain increases, combined with a non-monotonic population pattern driven partly by floor/ceiling and between-person differences.

### 4.3 Interpretation of variance by pain level

| NRS band | Ridge residual variance | MLP residual variance |
|---|---:|---:|
| 0–2 | 0.720 | 0.716 |
| 3–4 | 0.345 | 0.337 |
| 5–6 | 0.288 | 0.287 |
| 7–10 | 0.564 | 0.563 |

The pattern is U-shaped: the largest residual variance occurs at the low-pain floor, variance is lowest in the mid-range, and it rises again at high ratings. There is therefore no defensible basis for a simple linear variance correction that just scales uncertainty upward with NRS. A training-fold-only variance model would need to allow nonlinear variance over the fitted/observed score range and account for subject clustering.

## 5. Earlier 342-formula search

A separate earlier run on the supplied `Trials.pkl` tested 342 EEG-only coefficient-formula specifications (band subsets and log-linear, polynomial, exponential, sigmoid/saturation, signed fractional-power, reciprocal, spline and related transforms). It used participant-grouped nested cross-validation on 11,214 unique participant/area/block/trial keys from 117 participants. In that run:

| Metric | Mean baseline | Full nested 342-formula selector |
|---|---:|---:|
| MAE | 2.2101 | 2.2023 |
| RMSE | 2.6342 | 2.6343 |
| R² | -0.0114 | -0.0115 |
| Pearson r | — | 0.0173 |
| Prediction SD | 0.0936 | 0.3298 |

The participant-cluster bootstrap for the MAE difference was [-0.0290, 0.0191], spanning zero. This broad formula search did not validate a reliable EEG-only continuous pain score. The 342-formula run predates the later `CRPP_128` quarantine and used a different aggregation/split, so it is reported as corroborating evidence, not merged with the newer held-out result table.

## 6. Does adding data sources help?

An approximate Zhao + Gozzi joint analysis used five centered-log-ratio band-power features. It did not improve performance on either target dataset:

| Test target | Target-only R² | Joint Zhao + Gozzi R² |
|---|---:|---:|
| Gozzi | -0.017 | -0.186 |
| Zhao | 0.103 | 0.040 |

The joint feature alignment is approximate because channels, band definitions and extraction windows were not harmonized. These figures show that this particular pooling strategy was harmful; they do not rule out transfer after raw-signal harmonization.

## 7. Major data / modelling errors to address

1. **Do not count paired baseline rows as extra independent zero-pain trials.** `pain=0` is a baseline indicator, not a pain rating.
2. **Do not use the physical stimulus as a substitute for reported pain.** This Gozzi feature release has no physical intensity field. It answers EEG → subjective NRS, not EEG → stimulus dose.
3. **Quarantine duplicated participant/trial feature vectors.** `CRPP_128` was quarantined rather than letting duplicated physiological vectors inflate validation.
4. **Do not mix feature schemas across studies and call them harmonized.** Channel, reference, band edges, units and windows must be identical before a frozen cross-dataset score is tested.
5. **Do not use trial rows as independent inferential units.** Cluster by participant for uncertainty and statistical tests.
6. **Do not use a variance correction as if it fixed the score.** Heteroscedasticity scaling standardizes uncertainty; it does not remove the observed floor/ceiling bias.
7. **Do not report calibrated multimodal results as zero-shot EEG-only performance.** The separate personalized model uses a calibration phase and additional physiological variables; it is a different deployment task.
8. **Do not claim raw-EEG validation.** This run used precomputed feature tables and saved predictions. Raw waveforms were not reprocessed in this execution.
9. **Reconcile trial-count definitions.** The publisher record says 4,697 pain trials, while the supplied pickle yields 11,214 unique participant-area-block-trial keys before quarantine. The unit mapping and meaning of `Area`, `B` and `iTrial` should be documented before publication.

## 8. Recommended formula redesign

The current pure-EEG models should not be used as an absolute clinical pain score. The most defensible next modelling sequence is:

1. Establish a stable label unit and dataset audit, including event/baseline row semantics, exact trial keys, NRS distribution, participant/area structure and repeated-session effects.
2. Recompute comparable features from raw signals with a common channel montage, reference, units, filtering, windows and band edges. Preserve baseline/event pairs explicitly.
3. Separate **within-person** pain changes from **between-person** rating-scale differences. Evaluate both participant-held-out zero-shot scoring and a separately specified few-trial calibration use case.
4. Fit location and scale jointly. For continuous NRS approximations, consider a heteroscedastic mixed-effects or distributional regression model with a nonlinear variance function; for integer 0–10 ratings, compare ordinal mixed-effects models. Estimate all transformations and variance functions only in each training fold.
5. Use participant-cluster bootstrap or cluster-robust inference. Report calibration intercept/slope, prediction spread, residual spread by pain level, subgroup performance, and uncertainty intervals—not just pooled MAE.
6. Freeze the EEG-only feature families and test on independent non-laser cohorts such as secondary hyperalgesia, thermal pain and PhysioPain only after their raw/processed feature and NRS time alignment has been inspected.

A variance model should be estimated as `log Var(e | X) = g(predicted pain, baseline state, cohort/area)` or through an appropriate location-scale mixed model, with `g` flexible enough to capture the observed U-shape. This is a model of uncertainty around pain predictions, not a replacement pain score.

## 9. What was not run

The other non-laser sources recently inventoried (including NEMAR `nm001197`, NEMAR `on008349`, OpenNeuro `ds006897`, PhysioPain and neonatal heel-lance data) were not downloaded and fitted in this execution. Some contain participant-level labels or class labels rather than trial-level continuous NRS. This report therefore contains one actual non-laser feature-table validation plus a separate prior 342-formula run; it is not a pooled validation over every dataset in the inventory.

## 10. Reproducibility and source links

- Dataset: https://zenodo.org/records/12570277
- Dataset DOI: https://doi.org/10.5281/zenodo.12570277
- Publication: https://doi.org/10.1016/j.medj.2024.07.016
- Project results and audit: https://github.com/AmDeep/EEG-Analysis-Review/blob/main/Hrishi/pain-regression/README.md
- Model code: https://github.com/AmDeep/EEG-Analysis-Review/blob/main/Hrishi/pain-regression/model.py
- Results JSON: https://github.com/AmDeep/EEG-Analysis-Review/blob/main/Hrishi/pain-regression/results.json
- Held-out prediction rows: https://github.com/AmDeep/EEG-Analysis-Review/blob/main/Hrishi/pain-regression/external_predictions.csv.gz
- Previous nonlinear formula search: https://github.com/AmDeep/EEG-Analysis-Review/blob/main/Amar/Formulaic_Tests/NonLinearTests/EEG_Nonlinear_Formula_Expansion_and_Validation.md

## Bottom line

The data show a real but weak within-person residual-variance increase with NRS, alongside a non-monotonic population residual-variance pattern. The current EEG-only scores are not accurate enough for pain-intensity scoring: they collapse the 0–10 scale toward its mean, overestimate low pain and markedly underestimate high pain. The next improvement should target label alignment, raw-signal comparability, within-person calibration and distributional modelling—not simply expand the formula catalogue or apply a monotonic variance correction.
