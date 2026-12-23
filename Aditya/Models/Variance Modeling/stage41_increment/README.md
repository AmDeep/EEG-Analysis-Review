# Stages 41 and 42 | What does EEG add beyond N2-P2 amplitude?

**Keep N2-P2 amplitude as the reference.** Voltage spread during a single response is the strongest additional candidate in the Zhao evaluation. Its advantage did not repeat when training and testing were reversed. These results do not support a universal rule for combining the two measurements.

We compared 28,518 disjoint pairs from 941 participants in 12 laser datasets. Each pair matches person, visit, dose and time block, plus cue when available. All models use the same events. Scores give one point for the correct direction, zero for the opposite direction and half for ties, then average within each participant and across people. Chance is 50%. These scores measure relative direction. They cannot establish an absolute clinical pain level.

## Stage 41 | Train in each direction

| Test set | Amplitude model | Add voltage SD | Add all features | Gain from voltage SD, 95% interval |
|---|---:|---:|---:|---:|
| Nine Zhao studies, 677 people | 56.38% | 58.09% | 57.81% | +1.72 pp (+0.81 to +2.41) |
| Munich, Nickel and Tiemann, 264 people | 55.75% | 56.02% | 56.58% | +0.27 pp (-0.37 to +1.07) |

Percentage-point gains use unrounded scores. The amplitude model includes scaled raw and tanh-transformed amplitude differences and both Stage 37 normalized amplitude measurements. The added SD features describe log voltage standard deviation at the vertex within each event, normalized two ways. They are distinct from variance across trials or people. Both may reflect the same underlying waveform. Adding band powers alone changed direction scores by about one tenth of a percentage point or less.

Adding voltage SD reduced mean absolute error in predicted rating change by 0.012 points in Zhao but increased it by 0.024 in the reverse test. When amplitude differed by at most 5 microvolts, the full feature set gained 3.26 percentage points in Zhao and 2.19 in reverse. Only the first interval excluded zero. This exploratory subgroup does not justify a deployment cutoff.

Each fit uses the Stage 37 ridge penalty and weighting. The model has no intercept, so swapping the order reverses the prediction. The 3,000 paired bootstrap replicates resample training and test participants within each study and refit all models on identical draws. Intervals are exploratory, without multiple-comparison adjustment. Reversing the split reuses cohorts. It tests portability without providing a new prospective replication.

[All refit results](results.csv) and [study breakdown](by_study.csv).

## Stage 42 | Check the raw signals without training

| Test set | Raw amplitude | Raw voltage SD | Pre-event SD | SD minus amplitude, 95% interval |
|---|---:|---:|---:|---:|
| Zhao | 56.57% | 58.42% | 50.38% | +1.85 pp (+0.68 to +2.94) |
| Three other laser studies | 55.93% | 55.56% | 50.17% | -0.37 pp (-1.19 to +0.47) |

When the two measures disagreed, SD scored 52.45% in Zhao and 49.48% in the other three studies. For immediately adjacent conflicting events neither group had a clear winner.

### Does requiring agreement earn its cost?

We kept only pairs where both changes had the same sign. For each person, we then retained the same number of pairs ranked by absolute change in just one measure. This is a retrospective comparison because ranking needs the full sequence. No pain ratings enter selection.

| Test set | Pairs retained | Agreement | Strongest amplitude changes | Strongest voltage SD changes |
|---|---:|---:|---:|---:|
| Zhao | 8,453 of 12,283 | 60.38% | 58.91% | 60.79% |
| Three other laser studies | 11,534 of 16,235 | 58.08% | 58.02% | 57.34% |

One Zhao participant had no agreeing pairs and drops out of the equal-count comparison. Agreement does not reliably improve on the stronger single measure across cohorts. It also discards about 30% of observations. Raw contrasts use 5,000 participant resamples stratified by study. See the [raw signals](../stage42_raw/raw_comparison.csv) and [equal-count tables](../stage42_raw/equal_coverage.csv).

## Reproduction

From the variance study directory, use the same local laser inputs as [Stage 40](../stage40_refit/README.md). No clinical data or Stage 29 bundle is needed. The scripts check the exact Stage 37 pair counts and identity, original fitted coefficients and equal-count comparisons. Synthetic tests require no recordings.

~~~powershell
python -B stage41_increment.py
python -B stage42_raw.py
python -B stage42_coverage.py
python -B -m pytest -q test_stage41_increment.py
~~~
