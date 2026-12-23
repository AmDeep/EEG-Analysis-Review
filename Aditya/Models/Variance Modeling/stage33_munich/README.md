# Stage 33 | Do individual EEG differences persist and improve pain prediction?

**Decision.** Keep the simple local EEG calibration as the baseline when ratings are unavailable. Use ten prior rated observations as a research benchmark when ratings are available. Adding five-event score variability or personal slope interactions gave no clear overall improvement. The system misses many high ratings. Keep the production model unchanged.

## What repeats

162 Munich participants completed two visits. At each visit, average each measure separately at four shared laser energies. Across participants, correlate visit 1 and visit 2. For the overall error use equal dose weights and the frozen Zhao model's prediction minus reported rating. See [stability.csv](stability.csv).

| Measure | Cross-visit Pearson r | 95% bootstrap interval |
|---|---:|---:|
| Average signed prediction error | .714 | .599 to .814 |
| High minus low signed error | .735 | .634 to .817 |
| High minus low Nurovo ridge response | .561 | .432 to .675 |
| High minus low normalized N2–P2 | .607 | .482 to .713 |
| High minus low rating | .690 | .578 to .785 |

The ridge response SD across people grew from 1.64 to 9.31 on visit 1 and 1.70 to 8.26 on visit 2. Subtracting each person's low response cancels any constant offset. The remaining contrast repeats across visits, consistent with individual differences in responsiveness. That contrast also reflects thresholds, measurement scale and nonlinearities. Correlations measure ranking, not absolute agreement or causal contributions.

## Predicting visit 2

The primary analysis uses 2,088 nonoverlapping five-event readings from 162 people. Each reading averages five successive eligible events of the same dose within a visit, potentially separated by other doses. Knowing the dose is necessary for grouping. Only models labeled dose use it as a predictor. Ratings were divided by ten. The target is average experimental pain on the study scale.

| Inputs | Participant-averaged absolute error | Within one point |
|---|---:|---:|
| Frozen Zhao model | 2.826 | 13.0% |
| Munich training mean | 1.728 | 29.2% |
| Locally recalibrated EEG | 1.441 | 42.9% |
| Five prior ratings alone | 1.579 | 37.2% |
| EEG plus five prior paired observations | 1.263 | 51.0% |
| EEG plus ten prior paired observations | 1.209 | 53.8% |
| EEG plus twenty prior paired observations | 1.190 | 54.4% |

For personalization, fit a linear regression on the current five-event mean prediction, earlier mean prediction and earlier mean rating. Earlier observations are the first eligible visit 1 trials in epoch order. The first four baseline windows per visit serve as warm-up in past mode. The 80 condition uses up to 80 eligible events. Clip estimates to 0–10. Fit on visit 2 outcomes of other participants only, using five participant-separated folds. Local calibration requires labeled data from comparable participants.

Adding five paired observations reduced error by .178 points (95% interval .099 to .253). Adding the SD of the five current predictions changed error by less than .001 points. When dose and five prior ratings were available, adding EEG reduced error by .074 (.027 to .120). The gain models let the current coefficient depend on earlier mean EEG predictions and ratings. All three overall improvement intervals include zero. These tests cover specific features and models only.

## Where the score fails

Of 161 readings above 6 from 61 people, 72.7% were underestimated by at least two points with ten prior observations. The observed mean was 7.62 and the predicted mean was 4.70. Adding slope interactions raised the predicted mean to 4.96 but left 65.2% underestimated by at least two. The low end dominates the sample, with 1,532 readings at or below 3. Overall mean bias hides these misses. Selecting by observed outcome also induces regression toward the mean. These are descriptive error slices, not calibration curves.

## Reproduce from response_analysis

~~~powershell
python -B stage33_munich.py
python -B stage33_gain_check.py
~~~

- [validation.csv](validation.csv) compares random same-dose groups with full-session baselines, ordered groups with full-session baselines, and ordered groups with expanding baselines (past). Past uses only baseline windows through the current event for normalization. Upstream preprocessing remains retrospective. Sample counts differ. The random comparison reproduces earlier five-observation MAE 1.226.
- [gain_and_ranges.csv](gain_and_ranges.csv) reports participant-weighted MAE and reading-weighted means and underestimation rates. Improvements are reference MAE minus candidate MAE. Intervals resample participants 5,000 times with fixed out-of-fold predictions. They omit model refitting uncertainty and multiple-comparison correction.
- predictions_*.csv contains participant-level research data. Keep local. The follow-up checks fold isolation, past-feature prefix consistency and two earlier benchmark results.
- The saved Stage 29 estimator was created under scikit-learn 1.9.1 and loaded under 1.8.0 with a version warning. Match the training environment before release.
- Exploratory single-cohort analysis. No independent confirmation of the chosen calibration size, real-time performance, clinical pain prediction or transfer to other modalities. The next validation should explicitly measure high-rating misses and low-rating false alarms on held-out studies before selecting any high-pain adjustment.
