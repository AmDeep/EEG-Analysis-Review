# Stages 43 and 44 | Do personal EEG peak times improve pain tracking?

**Keep amplitude and voltage spread as the benchmark.** Averaging more events improved the repeatability of peak timing. Using personal peak times did not consistently improve the ability to identify which matched laser event hurt more. The results do not justify a longer calibration session for this purpose.

## Stage 43. Waveform comparisons

The baseline is the Stage 41 amplitude plus voltage SD model. Direction earns one point for correct, zero for wrong and half for ties, averaged first within participants. Gains are percentage points against the baseline on the same pairs. Error refers to absolute error in the difference between two reported pain ratings.

First we added two fixed mean voltages to the baseline for all 28,518 pairs from 941 people. In the nine Zhao studies, training on Munich, Nickel and Tiemann gave a change of -0.02 percentage points (95% refit interval -0.65 to +0.49). In reverse it was +0.13 (-0.36 to +0.33). Fixed-window means alone add little to these existing predictors.

Raw waveforms were available for Zhao and Tiemann. The following comparison uses 12,283 pairs from 677 people in Zhao and 1,293 pairs from 51 in Tiemann, with each group used to train the model tested on the other. The training samples differ from the initial fixed-window check.

| Added feature | Tested on Tiemann, gain in pp | Tested on Zhao, gain in pp |
|---|---:|---:|
| Peak latencies | +0.41 | -0.98 |
| Personal template | +1.20 | -0.17 |
| Normalized waveform shape | +0.94 | -1.87 |
| Mean voltage in ten time bins | +0.71 | -2.69 |

With the personal template, direction scores reached 57.09% in Tiemann and 58.21% in Zhao. Both gain intervals include zero (-0.84 to +3.01 and -1.12 to +1.03 pp). The template reduced mean absolute error by 0.0148 rating points in Tiemann (0.0051 to 0.0245) and 0.0045 in Zhao (-0.0127 to 0.0100). Adding time bins increased error in Zhao. This is a retrospective test of these particular features, not a general limit on EEG decoding.

[All model comparisons](comparisons.csv) and [per-study results](by_study.csv).

## Stage 44. Timing reliability and personal versus shared templates

We estimated each peak in two consecutive, nonoverlapping groups of k events. The table gives median absolute differences in milliseconds. It uses the same people with at least 40 events at every value of k. This measures within-recording repeatability. Event intensity and order can differ between groups.

| Cohort | Peak | 5 events per group | 10 | 20 |
|---|---|---:|---:|---:|
| Zhao, 153 people | N2 | 32 | 16 | 16 |
| Zhao, 153 people | P2 | 44 | 36 | 24 |
| Tiemann, 50 people | N2 | 16 | 12 | 10 |
| Tiemann, 50 people | P2 | 32 | 20 | 14 |

With at least 20 prior events, personal templates gained 1.10 pp against a shared training template in Tiemann (-1.38 to +4.12) and 0.91 pp in Zhao (-0.78 to +2.84). Against the simpler baseline, gains were +1.69 and -0.73 pp. That restriction selects later trials and people with longer recordings. It is not a randomized comparison of calibration lengths. Across all eligible trials, personal templates beat shared ones in Zhao by 1.43 pp but did not beat the amplitude plus SD baseline there.

[Timing repeatability](repeatability.csv) and [template comparisons](template_specificity.csv).

## Methods and reproduction

Stage 37 defines pairs within person, visit, dose and time block, matching cues when available. Stage 43 verifies pair identity, dose and ordering. We filter Cz at 1-30 Hz, subtract the pre-event mean and sample at 250 Hz. Fixed N2 and P2 means span 224-256 ms and 360-392 ms using the Stage 25 convention. Munich and Nickel use their saved 500 Hz means. Raw feature comparisons search for the minimum at 152-296 ms and maximum at 300-496 ms. Shape features use ten 40 ms bins starting at 120 ms.

Each personal template averages only earlier available EEG epochs from the same person before the first event in a pair. Both events use identical peak centers and waveform reference. Features include 32 ms peak-window means and a projection onto the template. The shared template averages training participants equally. Stage 41 ridge fits use 3,000 paired participant resamples per direction within studies. The shared template stays fixed across refits. Intervals exclude study selection and multiple-testing uncertainty. The two transfer directions reuse the same cohorts. None of these tests establish performance on ongoing clinical pain.

Run from the variance study folder with the Stage 41 inputs, the local Stage 18 source archive nurovo_epochs_baseline_all.npz and the Stage 23 archive stage23_bsv86/epochs_all.npz. Use trusted local archives only. The synthetic checks need no participant files.

~~~powershell
python -B stage43_waveform.py
python -B stage44_templates.py
python -B -m pytest -q test_stage43_waveform.py
~~~
