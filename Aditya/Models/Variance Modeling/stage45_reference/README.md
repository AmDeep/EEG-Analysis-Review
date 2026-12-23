# Stages 45 and 46 | Can a nearby electrode provide a personal baseline?

**No single shared electrode met both screening criteria in both cohorts.** A blend of eight nearby channels came closer at C3 and C4. Its average voltage spread changed little after the event, but the blend still contained an event-related waveform. Keep the original channels and the person's own prestimulus measurements.

![Prestimulus correlation and poststimulus change across scalp sites](reference_screen.png)

Blue points summarize all eligible participants. Diamonds show the strict filter on later events in the smaller calibration sample. This is a descriptive screen. The two plotted populations differ.

## What was tested

We used nine [Zhao laser datasets](https://www.nature.com/articles/s41597-025-05900-1) and the [Tiemann laser study](https://doi.org/10.1038/s41467-018-06875-x). The primary montage subtracts the mean across 28 shared scalp channels. Each central target (C3, Cz and C4) has 27 alternative electrodes. These measure mixtures of electrical fields. A scalp position cannot identify a cortical region unaffected by pain. See [Yao et al. on EEG referencing](https://doi.org/10.1007/s10548-019-00707-x) and [Mouraux and Iannetti on laser-evoked responses](https://doi.org/10.1152/jn.91181.2008).

The local Zhao epochs contain processed channels. Original nose or CPz reference voltages are unavailable as independent channels. Stage 23 restored Tiemann's FCz before average referencing. We did not treat that reconstructed channel as an independent measurement. This study compares offline scalp controls. It cannot establish that a hardware reference or a brain region is pain-free.

For a practical screen we chose a prestimulus waveform correlation of at least 0.60 with the target and at most 5% change in voltage SD after stimulation. These exploratory cutoffs are not clinical standards. We also checked for a repeatable time-locked response, which can occur even when SD stays flat.

## Stage 45. Individual electrodes

We filtered 1-30 Hz, used 250 Hz samples and compared -700 to -200 ms with +100 to +600 ms. We averaged each person's median trial correlation and geometrically averaged their median post/pre SD ratios. We also tested trial-level log SD correlation and repeated the screen with the original stored voltages. The screened sample contained 677 Zhao and 51 Tiemann participants with matched comparisons.

| Target | Closest match in Zhao | Baseline correlation | Change in candidate SD |
|---|---|---:|---:|
| C3 | CP1 | 0.625 | +32.0% |
| Cz | FC2 | 0.720 | +43.6% |
| C4 | CP2 | 0.627 | +35.0% |

In Zhao, even the smallest average SD change was +7.46% at CP5, whose correlation with Cz was -0.19. No single site passed both cutoffs in Zhao under either montage. Tiemann had several matches. FC1 correlated 0.70 with Cz and changed +2.71%, yet its normalized time-locked response was 47% of Cz's. A low SD change alone is insufficient.

For a downstream check we compared 13,576 pairs matched on person, dose and timing as in Stage 37. Higher post-event voltage SD or N2-P2 amplitude predicted the higher rating, with half credit for ties and equal participant weights. In Zhao, fitting FC2 to Cz in each prestimulus window and subtracting it reduced baseline SD by 32%. Direction scores using voltage SD fell from 58.4% to 55.6%. Direct subtraction scored 54.2%. Quieting a channel can remove useful information.

[Screen and uncertainty](screen.csv) | [All single-electrode comparisons](utility.csv)

## Stage 46. Personal references

Fit the filters separately for each person on the first half of their available epochs. Evaluate only later matched pairs, with at least 16 epochs per participant. This left 622 Zhao participants (6,513 pairs) and 51 Tiemann participants (638 pairs). No ratings enter filter fitting. The strict blend uses earlier stimulated trials, so it needs more than an unstimulated rest recording.

The individual match and stability models choose one electrode. Local ridge regression combines eight neighboring channels to estimate background EEG. The protected version penalizes projection onto the average response. The constrained and strict versions penalize both that projection and directions of increased post-event covariance. The strict setting uses penalty 15. The target is excluded from the predictors, although common average referencing mixes all channels, including the target. Results are specific to this montage.

| Target and cohort | Strict blend pre-event correlation | Blend SD change | Participants passing both | Normalized time-locked response relative to target | Direction score gain after subtraction |
|---|---:|---:|---:|---:|---:|
| C3 Zhao | 0.745 | +3.80% | 28.8% | 30.7% | +0.92 pp |
| C3 Tiemann | 0.866 | -2.81% | 45.1% | 46.6% | +0.94 pp |
| C4 Zhao | 0.725 | +4.94% | 27.0% | 29.3% | +1.11 pp |
| C4 Tiemann | 0.861 | -1.44% | 43.1% | 42.1% | +2.58 pp |
| Cz Zhao | 0.543 | +8.04% | 13.0% | 22.9% | -0.20 pp |
| Cz Tiemann | 0.765 | -2.04% | 37.3% | 28.2% | +0.48 pp |

The last column uses post-event voltage SD. C3 and C4 gains in Zhao were modest. Both Tiemann gain intervals included zero. In Zhao the resulting C3 and C4 direction scores (54.9%, 56.8%) remained below unmodified Cz (58.1%). These are exploratory comparisons after testing many filters, without multiplicity correction. They do not measure absolute 0-10 pain accuracy.

The normalized response measures waveform energy shared across different trials, after temporal centering and scaling by the channel's own pre-event SD. We average off-diagonal trial inner products within a person, average across people and take the square root of the nonnegative energy ratio relative to the target. This is neither a percentage of pain nor an estimate of how much pain signal subtraction removes. Eye movements, attention and other responses can also contribute. The analysis is retrospective with whole-epoch filtering. Results do not validate chronic pain monitoring.

[Held-out participant summaries and gain intervals](personalized.csv)

## Reproduction

Use the Stage 43 local Zhao and Tiemann epoch archives, Stage 18 features and scored ratings, and Stage 23 one-second scored trials. From the variance study directory run the following commands. The plot needs only the published tables and matplotlib.

~~~powershell
python -B stage45_reference.py
python -B stage46_personal_reference.py
python -B stage45_plot.py
python -B -m pytest -q test_stage45_reference.py
~~~
