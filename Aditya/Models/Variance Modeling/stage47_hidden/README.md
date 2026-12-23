# Stage 47 • Can surrounding EEG recover a hidden baseline?

**Decision** — Keep a directly measured baseline as the benchmark. A simultaneous reference was sensitive to stimulation and unreliable across cohorts. These healthy volunteer data cannot tell us the pain-free EEG of someone who arrives already in pain.

We used 29,515 events from 678 [Zhao](https://www.nature.com/articles/s41597-025-05900-1) participants and 2,950 from 51 [Tiemann](https://doi.org/10.1038/s41467-018-06875-x) participants. No chronic pain cohorts entered training or testing. Each column below tests a model trained on the other cohort.

| Cz broadband voltage SD | Zhao | Tiemann |
|---|---:|---:|
| Median absolute baseline error from simultaneous controls | 22.4% | 12.2% |
| Median predicted shift from before to after stimulation | +45.9% | +2.9% |
| Both error and shift within 5% | 0.4% | 3.9% |
| Repeat direct pre-stimulus measurement error | 6.1% | 6.9% |
| Rating MAE using the training mean | 2.18 | 2.64 |
| Rating MAE with simultaneous block estimate | 2.26 | 2.64 |
| Rating MAE with measured early baseline | 2.03 | 2.44 |

[Recovery](recovery.csv) and [ratings](ratings.csv) cover all eligible people. Even direct repeats have sampling error. The exploratory 5% threshold is demanding. Median drift can hide opposing individual changes. The mean high versus low dose change in predicted post/pre ratio was +38.8% and +1.9% respectively for Cz SD. This unadjusted contrast cannot separate pain, stimulus processing and other state changes.

## Short calibration

[Equal-eligibility comparison](short.csv) required at least ten early events, leaving 606 and 51 people. Five direct windows reduced MAE versus simultaneous controls by 0.267 points (95% interval 0.246–0.287) and 0.231 (0.134–0.326). Against the training mean the gains were 0.182 and 0.233. Three windows gave the lowest observed MAE (1.92 and 2.39). Timing and count were explored together. These are separate half-second windows before repeated stimuli, with possible anticipation and carryover. No continuous rest duration was tested.

## Alternatives

- [Sensitivity](sensitivity.csv) uses five participant folds within each cohort. Using the lower quartile of predicted activity with a training offset left SD drift of 20.6% and 7.7%. Learning directly from post-stimulus controls to predict earlier Cz SD reduced median error to 10.0% and 11.5%, with only 11.5% and 3.9% passing both checks. Direct rows use the later pre-stimulus mean as the comparison and eligibility varies by count.
- [Transfer](transfer.csv) uses out-of-fold training baseline predictions for the rating model. Beta-only, broadband and multiband post-stimulus predictors failed to beat the mean consistently. Direct rows use the measured target by definition. Frontal estimates in ratings.csv showed no consistent advantage. F3/Fz/F4 are scalp sites, with no source localization.
- [Gain proxy](gain.csv) adds the early mean log SD response on zero-rated laser trials and its interaction with baseline-corrected SD. Only 81 and 8 people qualified. Cz MAE fell by 0.024 and 0.013. This requires ratings and cannot establish gain from an independent innocuous stimulus. Threshold was not identified.

## Methods and reproduction

Run python on stage47_hidden.py, stage47_evaluate.py, stage47_check.py, stage47_transfer.py and stage47_short.py in order from the Stage 45 working directory with its local inputs. Keep *.local.* private. Run python -m pytest test_stage47_hidden.py after generating reports.

The first floor-half of trials defines each person's baseline as mean log feature. The remaining trials provide separate pre and post estimates. Stage 45 applies offline zero-phase 1–30 Hz filtering across onset, so temporal leakage is possible. Windows span −700 to −200 and +100 to +600 ms. Signals are relative to the mean of 22 controls excluding C3/Cz/C4 and F3/Fz/F4. Control features cannot see those six electrodes. Shared control noise can still contribute to associations. Outer removes FC and CP features after referencing. Theta, alpha and beta use Hann-windowed RMS-like spectral magnitudes at 4–6, 8–12 and 14–28 Hz bins. Percent differences exponentiate log differences. Recovery MSE reduction compares with the training mean in log units. Calibrated subtracts the training cohort mean predicted shift.

Standardized ridge uses a penalty of 0.1 times training row count. Main spatial models learn early pre features only and apply to the entire later post block offline. Instant uses one event. Personal uses the measured early target, paired uses the same trial pre target. Rating models fit rated later trials, without dose or cues, to predict 0–10 ratings. MAE averages within person then across people. Ratings improvement is versus raw. Bias variance is across people's mean signed errors. Direction compares nonoverlapping later pairs within person, period, cue and energy with half credit for ties. A constant baseline cannot change within-person rankings by subtraction alone. Fitted slope signs can flip. Intervals resample test participants 3,000 times with fixed models and no multiplicity adjustment.

Next test a locked estimator in healthy volunteers with genuine rest, sustained experimental stimulation, recovery and a separate innocuous calibration task. Hide rest during inference. Compare with measured rest, include stimulus-only and mean comparators, and test generalization to new people and visits before interpreting residuals as pain.
