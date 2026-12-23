# Stage 39 | Resting EEG timing and independent neuropathic pain scores

**Decision.** Keep the current research benchmarks. The extra temporal features did not consistently improve pain estimates. Alpha and beta variance ranked participants more consistently across recording segments than the new features, but reliable EEG differences do not establish accurate pain prediction.

## Independent cohort

[Zolezzi et al., Mendeley Data v4](https://data.mendeley.com/datasets/yj52xrfgtz/4) provides eyes-open and eyes-closed EEG and questionnaire data from 36 people with chronic neuropathic pain. See the [dataset paper](https://www.sciencedirect.com/science/article/pii/S2352340923001786). Both ID15 entries had the same file hash. Each person was counted once. We checked all GDF files and the workbook against the publisher's SHA-256 hashes and matched all 36 IDs. We used column B, the current Brief Pain Inventory rating. This differs from the four-week average used to train on the [Heitmann cohort](https://osf.io/a8bpx/). There is one recording per participant in the external cohort, so no independent test of between-visit change is possible here.

We trained standardized ridge regressions with fixed penalty 10 on 41 Heitmann baseline recordings. The external labels did not enter training, standardization or threshold selection. The control predicts the training mean. The primary external test used the first 80 seconds after a ten-second eyes-closed guard. Four people had insufficient clean data, leaving 32.

| Model | MAE on 0–10 scale | Improvement over control, 95% interval | Within one point |
|---|---:|---:|---:|
| Training mean | 2.162 | — | 25% |
| Variance | 2.069 | 0.093 (−0.033 to 0.214) | 25% |
| Timing and coupling | 2.124 | 0.038 (−0.131 to 0.180) | 25% |
| Combined | 2.042 | 0.120 (−0.043 to 0.279) | 25% |

The combined model's advantage over variance alone was 0.027 points (−0.124 to 0.157). Among the same 32 people, combined MAE was 2.042, 2.084 and 2.132 in successive 80-second segments and 2.130 over 280 seconds. The matched 10-second-window comparison retained only 17 people. These repeated analyses share participants.

A separate exploratory leave-one-person-out analysis fitted models to the Mexican cohort's own current-pain labels. First-segment errors were 2.238 for the local training mean, 2.212 for variance and 2.458 combined. Local calibration did not rescue the richer model.

## What repeated

Spearman correlations comparing first-segment values with the second and third segments were 0.592 and 0.697 for alpha variance, 0.538 and 0.746 for beta variance. The five new measurements ranged from −0.243 to 0.292. These compare people during a single recording. They do not measure day-to-day reliability.

## Follow-up pain

Longitudinal regressions included the prior rating and changes in features between visits. In the original 35 patients, leave-one-out MAE was 1.398 with prior rating alone, 1.217 with variance and 1.331 combined. In the six previously recovered cases, MAE was 1.890, 2.469 and 2.428 respectively. Those six were excluded from longitudinal fitting but had already been studied in Stage 38. The combined model detected two of four decreases and missed the single increase of at least one point. This sample cannot establish clinical performance.

## Methods and reproduction

Use C3, Cz and C4. Marker 33025 identifies the transition to closed eyes. Nonoverlapping 5- or 10-second windows pass if every scalp channel stays within 150 µV of its window median. Power uses a Hann taper and mean channel log10 band power for alpha (8–13 Hz) and beta (13–30 Hz). Variance features are log sample variances. Timing features are mean squared consecutive changes after standardization, linear drift in each band, and same-window alpha–beta correlation. Differences skip gaps. Require eight 5-second or five 10-second windows and at least three adjacent transitions. Intervals resample participants 5,000 times with fixed predictions. They exclude training and feature-selection uncertainty. Equipment, referencing, medication, diagnosis and rating timeframe may affect transfer.

Run from response_analysis with the Stage 38 recordings available.

~~~powershell
python -B stage39_extract.py
python -B stage39_temporal.py
~~~

The extractor uses MNE, NumPy, pandas, public network access and a temporary archive cache. Reuse the derived CSVs to rerun only the second command. Keep participant-level files local. No production model was changed.

[Prediction results](validation.csv) · [Feature repeatability](repeatability.csv)
