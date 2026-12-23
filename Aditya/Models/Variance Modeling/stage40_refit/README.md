# Stage 40 | What held up when we refit the models?

**EEG tracked the direction of a change in reported pain during matched laser events. The evidence does not establish a reliable absolute clinical pain score.** These tasks used separate models and cohorts.

## Same person, same laser energy

We trained on 264 participants from Munich, Nickel and Tiemann. We tested on 12,283 nonoverlapping pairs from 677 people in nine Zhao datasets. Pairs matched the person, visit, energy and time block. When available, the training pairs also matched expectation cues. No Zhao ratings were used for fitting.

| Direction measure | Estimate | 95% refit interval |
|---|---:|---:|
| All comparisons, equal participant weight | 57.91% | 56.43?58.70% |
| Only consecutive epochs within the matched pairs | 59.16% | 57.22?60.23% |
| Equal weight per test study | 58.95% | 56.79?60.18% |
| Advantage over raw N2?P2 amplitude | 1.34 percentage points | ?0.01 to 2.00 |

A correct direction earns one point, an incorrect direction earns zero and a tie earns half a point. Chance is 50%. With all pairs included, participant averages were 46.5% correct, 30.7% wrong and 22.8% tied. The result varied by study. In ds005293 the detector was near chance. Contact heat also performed near chance in the separate [Stage 35 analysis](../STAGES_35_37.md).

The test supports a modest association under matched experimental conditions. It cannot establish pain specificity, reliable individual decisions or a benefit from extra model complexity. Retain raw N2?P2 as a benchmark. Stage 37 selection results address a different question because the detector can decline comparisons.

## Resting EEG and pain ratings

We fit on 41 Heitmann baseline recordings and tested on 32 eligible participants from the Mexican neuropathic pain cohort. Four-week average pain in training and current pain in testing represent different targets. See [Stage 39](../stage39_temporal/README.md) for the measurement protocol.

| Metric on a 0?10 scale | Estimate | 95% refit interval |
|---|---:|---:|
| Mean absolute error with variance and temporal features | 2.042 | 1.605 to 2.687 |
| Error reduction versus training mean | 0.120 | ?0.306 to 0.335 |
| Error reduction versus variance alone | 0.027 | ?0.348 to 0.214 |

Both improvement intervals cross zero. Keep the resting EEG approach experimental. The data leave room for small benefits or worse performance. This external cohort has one visit per person and cannot test clinical change over time.

## Reproduction and interpretation

Run `python -B stage40_refit.py` from the variance study folder after preparing the local inputs in the [study guide](../README.md). The script writes [results.csv](results.csv). It checks the original estimates against the Stage 37 and 39 implementations before reporting uncertainty.

Each of 3,000 bootstrap replicates independently resamples training and test participants with replacement inside each study. All observations from one person stay together. We refit the ridge models, including clinical scaling and the training mean. Percentile intervals capture participant sampling and refitting within these studies. They exclude study selection, new sites, repeated analyses and model design choices. This is a retrospective sensitivity analysis on previously examined datasets.
