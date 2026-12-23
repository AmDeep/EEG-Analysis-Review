# Stage 34 | High pain, calibration burden and transfer

Keep Stage 29 unchanged. Use the five-rating linear model as a low-burden research comparator. Ten ratings give a small further improvement. Do not ship an automatic high-pain alarm from these results.

## Study holdouts

296 people and 4,641 five-event readings. Hold out one entire study at a time for calibration and test it on the unseen study. Average absolute errors first within participant, then within study, then equally across the four studies. Error rates average study-specific reading rates. High means observed mean above 6, low means at most 3. These are analysis cutoffs.

| Earlier personal ratings | MAE without EEG | MAE with EEG | High underestimated by at least 2 | Low overestimated by at least 2 |
|---|---:|---:|---:|---:|
| 0 | 2.211 | 2.122 | 93.7% | 40.0% |
| 1 | 1.857 | 1.756 | 76.8% | 23.7% |
| 5 | 1.552 | 1.402 | 63.2% | 18.9% |
| 10 | 1.498 | 1.345 | 61.7% | 18.8% |
| 10 with double training weight above 6 | — | 1.341 | 49.1% | 24.2% |

Without ratings the control is the training mean. Otherwise it uses earlier ratings only. All EEG models in this comparison use the mean of ten earlier unlabeled EEG predictions, even with one or five ratings. The unrated model also uses their SD. All models reserve the same ten eligible events. A no-rating model that selected nearly no high readings is unsuitable for inferring low pain.

| Test study | People | Readings | High readings | Ten-rating MAE | Improvement over ratings alone, 95% interval |
|---|---:|---:|---:|---:|---:|
| Munich | 161 | 2,069 | 154 | 1.526 | 0.245 (0.197 to 0.294) |
| Nickel | 48 | 1,196 | 67 | 1.016 | 0.348 (0.265 to 0.431) |
| Tiemann | 48 | 355 | 80 | 1.124 | 0.033 (−0.045 to 0.115) |
| Coll | 39 | 1,021 | 309 | 1.716 | −0.016 (−0.055 to 0.019) |

The tested boosted trees averaged MAE 1.442 with ten ratings, compared with 1.345 for linear calibration. Double weighting improved error in Coll and Tiemann and worsened it in Munich and Nickel. Fourfold weighting pushed low overestimates to 29.0%.

## Separate flag with ten ratings

| Flag rule | High readings detected | False positives among readings at or below 6 | Alerts among readings at or below 3 |
|---|---:|---:|---:|
| Linear score above 6 | 21.5% | 2.3% | 1.2% |
| Linear score above 5 | 52.3% | 8.8% | 3.8% |
| Logistic output above 0.30 | 57.6% | 11.0% | 4.8% |

These thresholds leave the numerical score intact. The linear flag above 5 fired 683 times, including 290 true highs across the pooled sample. Study-specific detection ranged from 35.8% to 77.5%. Mean within-study AUC was 0.858. Thresholds are exploratory and require fresh validation. No threshold here reliably excludes high pain.

## Clinical analysis

The clinical datasets lack the matched evoked features needed for Stage 29. Separate leave-one-person-out ridge models tested alpha and beta variability. Baseline-only controls use the training mean. Follow-up controls use the baseline rating. EEG follow-up models use change in log variance through the follow-up recording, so they estimate pain at that visit. Treatment and time may confound results.

- Among the same 32 Heitmann patients, five-second resting windows reduced follow-up MAE from 1.405 to 1.193. Ten-second windows increased it to 1.477. Baseline differences were inconclusive.
- In 80 patients from the fixed-heat study, Area 1 between-trial log-power variance reduced four-week average pain MAE from 1.659 to 1.509. Current pain MAE changed from 1.864 to 1.854. These recordings were collected during an experiment.
- These exploratory comparisons reuse previously analyzed cohorts and features. No multiple-testing adjustment. They do not establish a clinical score.

## Reproduction

Run from response_analysis using the repository data and trusted Stage 29 Zhao bundle.

~~~powershell
python -B stage34_transfer.py
python -B stage34_flags.py
~~~

Use increasing epoch order and expanding baseline normalization with five pre-event windows minimum. Exclude QC failures and Nickel catch trials. Munich uses visit 1 history and visit 2 outcomes. Other studies use later same-session outcomes. Group five nonoverlapping eligible events at the same intensity, so condition is required for grouping but excluded from regression. Require complete historical ratings for the matched comparison, including the unrated arm. This differs from Stage 33 eligibility. Annotation scales follow Stage 29. Upstream EEG preprocessing remains retrospective.

Training weights equalize studies and participants. Within-study models use five participant-separated folds. Checks verify participant and study separation, history separation, prediction completeness and replication of the linear MAEs. Intervals resample participants 5,000 times using fixed predictions, excluding model refit and selection uncertainty. The Stage 29 estimator was saved under scikit-learn 1.9.1 and read under 1.8.0 with a warning. No new production bundle was trained.

[Per-study results](by_study.csv) · [Study averages](study_means.csv) · [Nonlinear comparisons and EEG gains](nonlinear.csv) · [Thresholds](flags.csv) · [Clinical results](clinical.csv)
