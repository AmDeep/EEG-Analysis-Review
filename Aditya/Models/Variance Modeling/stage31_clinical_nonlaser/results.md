# EEG variance in clinical pain and non-laser stimulation

The direction of EEG variance change depended on what the pain rating described. In the fixed-temperature contact-heat cohort, trial-to-trial variance increased in several EEG bands on trials rated more painful. In the individually calibrated contact-heat cohort, increasing the administered temperature produced no consistent variance increase. Resting EEG linked to clinical pain ratings is a separate comparison because the ratings summarize the patient's recent pain rather than what happened in each EEG window.

## Cohorts and comparisons

| Cohort | EEG windows and pain measure | Variance comparisons |
|---|---|---|
| Heitmann longitudinal chronic pain | 5-second nonoverlapping eyes-closed windows from seconds 10–90. Sensitivity checks use 10 seconds and 100 versus 150 µV. One 0–10 NRS rating per visit for average pain over the preceding four weeks. | Paired higher versus lower NRS visits with gaps of at least 1 or 2 points, baseline NRS below 6 versus at least 6, and signed visit-to-visit changes in NRS and log window variance. |
| Coll contact heat, OpenNeuro ds006897 | EEG features from the first second after thermode onset and the preceding baseline. Two individually calibrated temperatures and a 0–10 NRS after each stimulus. Prior results also cover 3 seconds. | Higher versus lower administered temperature, and trials rated 5–10 versus 0–3 at each temperature. Pooled, flicker-balanced, and no-flicker results at 150 and 100 µV. |
| Unraveling the physiological and psychosocial signatures of pain, Zenodo 12570277 | Published Cz band powers from 0–1 second after fixed 52°C contact heat and separate 1-second intertrial baseline epochs. NRS after each trial plus clinical current and four-week pain ratings. | Baseline versus heat, high versus low trial ratings at the same delivered temperature, and intertrial baseline variability by clinical NRS. Results include log and original band powers and a block balancing check. |

Between-person variance compares the spread of participant means. Within-person variance compares repeated windows or trials using the geometric mean of person-level ratios. The cross-sectional clinical analyses instead compare within-recording variance between independent NRS groups. Confidence intervals use 4,999 participant bootstrap draws. The paired tables also report a test on median-centered absolute deviations and a test on paired log variance ratios, with Benjamini–Hochberg adjustment across features within each comparison. The tables show point estimates only for paired contrasts with 2–9 eligible participants.

## Clinical resting EEG results

I extracted 73 eyes-closed recordings from the 41-patient paired source cohort. OSF rate-limited the nine remaining recordings after retries. At 5 seconds and 150 µV, 35 people had sufficient recordings at both visits, and 28 of those had a pain rating that differed by at least one point across visits. The paired high-to-low comparison showed lower within-recording variance at the higher-NRS visit for sensorimotor alpha and beta.

| Resting EEG feature | Between-person higher/lower NRS ratio | Within-person higher/lower NRS ratio | Within-person q |
|---|---:|---:|---:|
| Sensorimotor log alpha power | 1.19 (0.86–1.59) | 0.66 (0.47–0.88) | 0.044 |
| Sensorimotor log beta power | 1.13 (0.78–1.72) | 0.68 (0.54–0.84) | 0.008 |

Both differences held after tightening the 5-second amplitude cutoff to 100 µV. The corresponding 10-second results were less precise and did not pass feature correction. The baseline-only comparison of 19 patients below NRS 6 and 19 at or above NRS 6 showed no feature differences passing correction. The signed change in beta variance and NRS was inversely associated for the 5-second windows (Spearman ρ = −0.47, bootstrap CI −0.74 to −0.15) and less clear at 10 seconds (ρ = −0.19, CI −0.49 to 0.16). The visits bracketed multimodal therapy, so treatment, time, medication, and the shorter excerpts can affect the estimated association. The cohort was predominantly chronic back pain. [Study](https://doi.org/10.1097/j.pain.0000000000002565) · [OSF dataset](https://osf.io/a8bpx/) · Paired ratios (`heitmann_paired_variance.csv`) · Signed changes (`heitmann_nrs_change.csv`) · Baseline groups (`heitmann_baseline_groups.csv`)

## Non-laser results

### Coll calibrated contact heat

The reanalysis read 6,410 trials from 41 participants. At 150 µV, 39 people had enough trials at both temperatures. None of the five EEG feature variance tests passed the within-comparison correction for either between-person or within-person variance. The selected features were sensorimotor alpha and beta, Cz theta and gamma, and N2–P2. Higher and lower ratings at the same temperature used a minimum of eight trials per person and rating group. At the lower temperature 20 people qualified with all flicker conditions pooled, and at the higher temperature only seven qualified.

The [earlier held-out score analysis](../stage27_coll/dataset_and_results_explained.txt) also had wide between-person intervals. At 1 second, the Nurovo ratio was 1.76 (0.95–2.96) between people and 0.94 (0.87–1.01) within people. At 3 seconds, the ratios were 1.85 (0.94–3.32) and 1.00 (0.91–1.08). The held-out score barely separated the temperatures, while ratings did. [OpenNeuro dataset](https://openneuro.org/datasets/ds006897) · New dose and rating comparisons (`coll_dose_and_rating_variance.csv`)

### Fixed-temperature contact heat in chronic pain patients

The selected body area is each patient's most painful site or the corresponding comparison site in controls. The published export contained 4,697 trials with a matched evoked and intertrial baseline window, from 81 chronic-pain patients and 36 controls. Chronic-pain groups included low back pain, complex regional pain syndrome, and spinal cord injury with neuropathic pain. The trial rating contrast conditions on the same 52°C stimulus and includes 20 patients who rated at least eight trials in each of the 0–3 and 5–10 groups.

| Cz feature | Between-person high/low ratio | Within-person high/low ratio | Within-person q |
|---|---:|---:|---:|
| Log alpha power | 1.48 (0.79–2.94) | **1.70 (1.32–2.24)** | 0.003 |
| Log beta power | 1.44 (0.78–2.83) | **1.96 (1.50–2.61)** | 0.001 |
| Log gamma power | 1.28 (0.84–2.46) | **1.70 (1.19–2.45)** | 0.019 |

The within-person pattern also appeared on the original power scale, with larger and less precise ratios. Requiring both rating groups separately in both experimental blocks reduced coverage to eight patients, with alpha, beta and gamma point estimates still above 1. Delta and theta did not pass correction on the log scale. The difference describes higher versus lower **perceived pain at the same stimulus temperature**. In the separate heat-versus-intertrial-baseline contrast across 81 patients, within-person log beta and gamma variance increased by 1.48× and 1.30×, respectively. The intertrial baselines are windows from a heat experiment, so they complement the clinical analysis without replacing a dedicated resting recording. [Dataset](https://doi.org/10.5281/zenodo.12570277) · [Study methods](https://www.research-collection.ethz.ch/server/api/core/bitstreams/bbcec42c-6d44-44f5-a45e-a7832059e7d2/content#page=19) · All fixed-temperature results (`fixed_heat_2024_variance.csv`)

## Autoimmune cohort availability

- **Set_Seattle** includes resting EEG from 45 people with chronic pain secondary to multiple sclerosis in the final mega-analysis. Its EEG and metadata were not publicly deposited under the source data-sharing agreements. [Cohort and access statement](https://pmc.ncbi.nlm.nih.gov/articles/PMC12517086/)
- **Krupina et al.** studied resting EEG in people with multiple sclerosis with and without central neuropathic pain. The accessible paper provides group summaries. I could not verify a downloadable patient-level EEG-to-pain-rating table suitable for this analysis. [Study and availability statement](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2019.01380/full)
- **RheumaPain** includes rheumatic disease diagnoses and rest/exercise pain ratings. Its physiological signals are wrist measurements and provide no scalp EEG for this question. [Dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13487592/)

## Reproduce

Use Python with NumPy and SciPy. Run `extract_heitmann.py` to recreate the patient window tables from OSF, then run `analyze_heitmann.py`, `analyze_contact_heat.py`, and `analyze_fixed_heat.py`. The input for the Coll reanalysis is the repository's existing `stage27_coll/features_combined_1s.csv`. The fixed-temperature inputs are local CSV exports of the published trial and subject files, restricted to the columns needed for the reanalysis.
