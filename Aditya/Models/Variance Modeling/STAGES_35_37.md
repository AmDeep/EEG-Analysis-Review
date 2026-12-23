# Nurovo | Can EEG track a change in reported pain?

## Decision

Keep the five-rating linear model and raw N2–P2 amplitude as research benchmarks. A separate detector can sometimes identify which of two matched laser events hurt more without personal ratings. The evidence does not support an automatic high-pain alert, a universal 0–10 score, or transfer to ongoing pain. No production weights changed.

## 1. Does EEG add information at the same dose?

[Stage 35 matched pairs](stage35_matched/pairs.csv) uses disjoint pairs ordered within participant, visit, dose and a 40-epoch window or recorded block/run. It also matches expectation cues in Nickel and Li and flicker in Coll. Among pairs rated at least one point apart, the frozen Zhao model chose the higher-rated event as follows. These gaps are retrospective filters. A device would not know them.

| Study | People | Pairs | Direction accuracy, 95% interval | Pre-event N2–P2 comparator |
|---|---:|---:|---:|---:|
| Munich | 158 | 5,291 | 60.5% (58.4–62.5) | 50.8% |
| Nickel | 48 | 1,550 | 67.7% (64.8–70.5) | 51.7% |
| Tiemann | 51 | 813 | 58.0% (54.9–61.2) | 47.7% |
| Coll | 39 | 1,667 | 50.5% (48.1–52.9) | 51.1% |

Li low-frequency evoked power achieved 62.9% across 72 people. Fixed-temperature patient heat data gave 53–54% for individual post-event bands with intervals near or including chance. These cohorts have different features. Scores represent participant averages. Matching cannot separate pain from attention, movement, timing or other state changes.

## 2. How much do five personal ratings buy?

[Stage 35 transfer](stage35_matched/transfer.csv) and [Stage 36 consecutive events](stage36_no_dose/consecutive.csv) hold out one entire study at a time. Calibration uses the first five eligible ratings and ten earlier EEG predictions. Use visit 1 to predict visit 2 in Munich and later same-session events elsewhere. The same 296 people qualify. The original Zhao model stays frozen. Equal weight goes to each participant within a study and then to each study. Earlier ten-event complete labels are required for fair comparisons. Even zero-rating results come from that subset.

| Target | Five earlier ratings | Ratings plus EEG | Ratings plus setting | Ratings plus setting and EEG |
|---|---:|---:|---:|---:|
| Five events grouped by setting | 1.552 | 1.402 | 1.247 | 1.195 |
| Five consecutive eligible events | 1.236 | 1.177 | — | — |

Values are absolute error on a 0–10 scale. The two rows predict different averages. Consecutive events can mix doses and smooth extremes. In the first row, setting means the difference between current and earlier average ordinal dose scaled to 0–1 plus its interaction with prior rating. The EEG addition includes current minus early paired prediction, early paired mean and ten-event history. Retrospective selection of five ratings spread across available doses further lowered combined error to 1.177 but requires knowledge of the calibration sequence. In Coll, adding EEG to that balanced setting model worsened MAE by 0.121. The setting-aware models are diagnostic controls.

The second row uses no dose or cue to form readings or score them. Replacing later outcomes and deleting settings left features unchanged. EEG improved error by 0.072 in Munich and 0.150 in Nickel. Tiemann and Coll gains were inconclusive. Ten prior ratings alone achieved 1.181. A five-rating EEG score above 5 flagged 56.9% of readings above 6 with 8.4% false positives among remaining readings. The five-rating model still undershot 54.2% of high readings by at least two points. With no prior ratings that figure was 96.5%. These are study averages of reading rates.

## 3. Can a detector choose when to answer without seeing ratings?

[Stage 36 selection](stage36_no_dose/selectivity.csv) first tested EEG differences alone on the external studies. For the reverse direction, [Stage 37](stage37_change/replication.csv) fits a separate ridge regression on 16,235 within-person matched differences from 264 Munich, Nickel and Tiemann participants. The model uses no Zhao-trained estimator. It tests all nine Zhao datasets, with 28,452 valid ratings matched by dataset, person, epoch and physical energy. The remaining 1,063 feature rows have no matching valid outcome. Their baseline windows can inform later normalization. The nine datasets have been explored before, so this is a retrospective test on a held-out dataset family.

Each event uses 26 features standardized using pre-event windows through that event, with a minimum of five windows per session. Compute later minus earlier, clip each difference to ±8 and apply fixed weights without an intercept. The direction changes sign when order reverses. The training distribution supplies thresholds. The 85th percentile was the initial cutoff and the wider sweep is exploratory. No personal ratings enter this detector. Physical dose is needed to match events for this test.

| Training percentile | Test pairs scored | People scored | Correct | Wrong | Equal ratings |
|---|---:|---:|---:|---:|---:|
| All | 12,283 (100%) | 677 | 46.5% | 30.7% | 22.8% |
| 70 | 5,046 (41.1%) | 659 | 53.2% | 25.6% | 21.2% |
| 85 | 3,089 (25.1%) | 617 | 56.8% | 23.0% | 20.2% |
| 95 | 1,317 (10.7%) | 445 | 61.9% | 20.3% | 17.8% |

Coverage is the fraction of pairs, while outcome percentages average participant rates among those selected. The 85th-percentile rule gave a correct-minus-wrong margin of 33.8 percentage points (95% interval 29.5–37.9). Higher predicted events averaged 0.83 rating points higher. With equal ratings assigned half credit the result is 66.9%, compared with 51.2% for a pre-event model and 48.5% for always choosing the later event. Half credit is not a correct prediction. Dataset ds005293 was weak at 52.2% with half credit (48.2–56.1), even though the rating join matched laser energy. Retain it in the results.

[Simple comparators](stage37_change/selection.csv) show raw N2–P2 with its own 85th-percentile threshold covered 21.0%, with 56.6% correct and 23.0% wrong. On the multifeature detector's exact selected pairs the half-credit advantage over raw amplitude was just 0.4 percentage points (interval −0.4 to 1.2). Most useful directional information in these comparisons is already available in a simple measure. There is no established advantage for the larger model at equal coverage.

## Reproduce

Run from response_analysis with the existing local input tables and trusted Stage 29 bundle.

~~~powershell
python -B stage35_matched.py
python -B stage36_no_dose.py
python -B stage37_change.py
python -B stage37_selection.py
~~~

The Stage 35 script checks the Stage 34 five-rating baseline. Stage 36 checks isolation of labels and settings. Stage 37 verifies joins, subject separation, reversal symmetry and threshold reproduction. The earlier bundle emits a scikit-learn version warning (saved 1.9.1, loaded 1.8.0). Stage 37 fits its own weights and does not deserialize the bundle. A mixed-type warning concerns an unused Munich medication field. Intervals resample participants 5,000 times holding fits fixed. They omit model search, repeated testing and site uncertainty. Upstream EEG preprocessing remains retrospective.

For research scoring use compare_changes in stage37_selection.py with matched, finite arrays in the column order of the local weights generated by [Stage 37](stage37_change.py) in `stage37_change/change_weights.csv`, loading the weight column as an indexed Series and the [threshold](stage37_change/design.csv) as a scalar. Positive means later rated higher is predicted, negative means earlier, and zero means abstain. Neither the internal difference nor the threshold is a calibrated pain rating. Keep participant-level predictions local.
