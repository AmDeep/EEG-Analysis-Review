# Independent laser EEG variance analysis

The independent Li et al. cohort shows that EEG variance can increase with administered laser dose. In this cohort, low-frequency laser-evoked power increased in variance by about 1.9× both between and within people. The larger between-person increase observed for the Nurovo score in Munich and Nickel did not establish a general pattern across these EEG features.

## Data and methods

The [published trial table](https://doi.org/10.5281/zenodo.18503056) contains 11,324 selected trials from 72 paired participants. All participants received the same lower and higher laser energies, 3.25 J and 3.75 J. Each participant had 15 to 60 trials per dose and expectation cue in the export. The analysis uses [the authors’ extracted features](https://doi.org/10.1371/journal.pbio.3003675), including low-frequency laser-evoked power at 1–10 Hz and 100–400 ms. The time-domain LEP amplitude is the exported `lepamp` column. The export lacks the full feature panel needed to reconstruct the Nurovo score.

For the primary comparison, each participant and dose receives equal weight from the two expectation cues. Between-person variance is the sample variance of those cue-balanced participant means. Within-person variance is the average of the two within-cue trial variances at each dose. The within-person result is the geometric mean of participants’ high-to-low ratios. Each confidence interval uses 4,999 paired participant bootstrap draws. The intervals are exploratory and unadjusted for the number of features. Pooling the cues is a sensitivity check.

## Results

Ratios compare variance at 3.75 J with variance at 3.25 J. Parentheses show 95% bootstrap intervals.

| Measure | Between-person ratio | Within-person ratio |
|---|---:|---:|
| Low-frequency laser-evoked power | 1.85 (1.26–2.96) | 1.87 (1.57–2.23) |
| Exported time-domain LEP amplitude | 1.39 (0.997–2.05) | 1.09 (0.96–1.23) |
| Poststimulus alpha power | 1.28 (0.41–3.90) | 0.77 (0.63–0.95) |
| Poststimulus gamma power | 3.17 (0.52–14.24) | 1.43 (1.03–1.97) |
| Reported pain intensity | 1.28 (0.95–1.73) | 1.36 (1.16–1.62) |

Low-frequency power also responded to dose in its mean, with a median within-person standardized high-minus-low difference of 0.58. The between-person increase divided by the within-person increase was 0.99 (95% CI 0.67–1.57). When cues were pooled, the separate ratios were 1.89 and 1.92, respectively.

## Relation to prior work

The [Stage 28 results](../stage28_comparison/results_explained.txt) showed especially large between-person increases for the held-out Nurovo score in Munich and Nickel. Li et al. provide an independent check with different EEG outcomes. The results support dose-related variance growth for some features, with the relative size of the two variance changes depending on the measure.

The earlier [Coll contact-heat analysis](../stage27_coll/dataset_and_results_explained.txt) used individually calibrated temperatures. Ratings clearly separated the levels, while the held-out Nurovo score showed little dose separation and neither variance interval excluded 1. This is existing non-laser evidence. A new non-laser replication with a dose-responsive EEG measure remains open.

Run `python stage30_public_variance/analyze_li.py` from the workspace to reproduce the full results (`variance_ratios.csv`).
