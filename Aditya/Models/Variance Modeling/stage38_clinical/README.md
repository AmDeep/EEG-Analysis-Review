# Stage 38 | Clinical follow-up and direction of change

**Decision.** Keep both resting EEG outputs experimental. The previous estimate of benefit weakened when the missing recordings were included. Neither the point estimate nor the indicator of worsening is reliable enough for patient decisions.

## What changed

Nine missing recordings were retrieved from the public [Heitmann archive](https://osf.io/a8bpx/) using the existing Stage 31 extractor. Only derived windows were retained in new_windows. These completed six patient pairs. The original 73 recordings and earlier outputs remain untouched. The same cohort now has 41 complete pairs and 82 recordings. This is a small additional holdout from the same study. Ratings already existed, but the six new EEG pairs were never used for fitting.

The target is reported average pain over four weeks at follow-up. The estimator needs both recordings. This is a concurrent estimate, not a forecast or an estimate of pain at the instant of recording. The visits bracket treatment. These results are separate from the matched laser-event detector.

## Follow-up score

| Group | People | Baseline rating model MAE | Add EEG MAE | Patients helped |
|---|---:|---:|---:|---:|
| Earlier leave-one-out | 35 | 1.398 | 1.217 | 19 |
| Newly completed pairs | 6 | 1.890 | 2.469 | 1 |
| All evaluated patients | 41 | 1.470 | 1.400 | 20 |

The pooled error reduction was 0.071 points, with a 95% participant bootstrap interval of −0.108 to 0.254. Carrying forward the earlier rating unchanged gave 1.500 MAE. The EEG model was within one point for 21 of 41 patients, including zero of the six new patients. In 37 matched patients, switching from five- to ten-second windows changed EEG MAE from 1.369 to 1.542 against 1.461 for the rating-only control.

Nominal 90% intervals used the finite-sample 90th percentile of absolute leave-one-out residuals from training participants only and clipping to 0–10. EEG intervals averaged about 5.6 points wide, covering 31/35 original and 3/6 recovered ratings. Only one of 41 intervals excluded the earlier rating. This residual approach has no guaranteed coverage under population shifts.

## Direction

Among 24 decreases and 9 increases of at least one point, the paired model identified 21 decreases and 5 increases. Always calling a decrease would identify 24 changes. Eight additional patients changed less than one point. The forced direction model called a change in all eight. A one-point dead zone reduced those false calls to three but missed all nine increases. The one-point cutoff is an exploratory analysis choice.

Without ratings the inverse change in average log alpha and beta variance got 21 of 33 directions right, including zero of five in the recovered group. Early and late halves agreed for 61% of patients. Requiring both halves and the full recording to agree left 24 calls, comprising 16 correct changes, four opposite directions and four calls on small changes. No reliable abstention rule emerged.

## Limitations

The recovered group included one chronic back pain patient out of six versus 25 out of 35 originally. The groups averaged 31.2 and 30.8 retained five-second windows per person across visits. The difference in case mix may matter, but six people cannot establish why the estimate changed. Treatment, elapsed time and medication can also influence the measures. The earlier feature choices used the original cohort. Bootstrap intervals condition on fitted predictions and omit feature selection uncertainty.

## Reproduce

Run `python -B stage38_clinical.py` from response_analysis. The script checks for duplicated windows, verifies the earlier Stage 34 result and excludes recovered patients from all training and interval calibration. Both regressions standardize on the training patients and use ridge penalty 10. The paired regression adds the log ratios of follow-up to baseline variance of sensorimotor log alpha and beta power. The main analysis requires eight clean five-second windows per visit at 150 µV. Ten-second analyses require five per visit. The split halves require four five-second windows each.

[Score errors](absolute.csv) · [Direction](direction.csv) · [Intervals](intervals.csv) · [Repeatability](agreement.csv) · [Abstention](abstention.csv)
