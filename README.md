# False-positive rates of PHQ-9 responder rules: analysis code and results


When a patient's score on the nine-item depression questionnaire PHQ-9 falls by 5 points, many studies count the patient as a responder. We asked how often that happens when nothing about the patient has changed. Across eleven statistical models, for every person in the central 99% of US adults and with steady severity, this false-positive rate has a certified upper limit of 12.3% to 20.7% for a 5-point drop and 0.67% to 4.2% for a 10-point drop, depending on the model. For a confirmed 5-point drop (both of two follow-up scores at least 5 points below the average of two new baselines) the limit is 1.7% to 4.9% if repeated scores are otherwise independent.

The analysis uses public NHANES data, 2005 to 2018 and 2021 to 2023 (41,714 adults with nine answers). All rates come from models fitted to answers from one visit; repeated scores of the same people were not observed.

**Not included:** the software that calculated the certified limits. It is separate and is available to reviewers on request. The limits themselves are in `out/`, and `code/check_limits.R` verifies 44 of them (step 12).

## Citation

Kao M-C. Treatment Response or Measurement Error? Certified False-Positive Limits for PHQ-9 Responder Criteria. medRxiv 2026. doi: [10.64898/2026.12.27.26371553](https://doi.org/10.64898/2026.12.27.26371553)

This folder belongs to version 2 of the preprint. Address: <https://github.com/measured-research/phq9-false-positive-rates>

## Contents

| Folder | Holds | License |
| --- | --- | --- |
| `code/` | data preparation, model fitting, average rates, detection of true improvement, checks in R | MIT |
| `out/` | results behind every table and figure | CC BY 4.0 |
| `numbers/` | `SEEDS.csv`: every fixed random seed, by file and line | CC BY 4.0 |
| `data/` | empty; the NHANES files go here and are not redistributed | - |

## Which file is behind which table or figure

`MODEL` stands for one of the codes in the next section. Columns named "certified" or "bound" are limits; "largest found" is the highest rate found by search.

| In the paper | Files in `out/` |
| --- | --- |
| Figure 1, Section S6 | `coverage_by_score.csv` (colors; steps with fewer than 20 people are not drawn), `coverage_averages.csv` (numbers), `coverage_all_interval_ends.csv` (the 28 intervals of each kind) |
| Figure 3 | `multi_limits_PHQ-9_MODEL.csv`, `repeated_MODEL.csv`, `half_repeated_MODEL.csv`, `enrolled_PHQ-9_MODEL.csv`, `stable_habits_summary.csv` |
| Table 1 | `repeated_MODEL.csv` for A, F2, TL, RS, H, HZ and MZ (rows `1 baseline, 1 follow-up`, `largest, certified bound`, `central 99%`); `multi_limits_PHQ-9_MODEL.csv` for BF, RT, RB and HS, whose `repeated_MODEL.csv` has single drops only for expected scores of 10 or more. Where both files have a limit, both are valid upper bounds and can differ in the last printed digit. Verified again: `check_limits.csv` |
| Figure 2, Table 2, Table S6 | `by_score_PHQ-9_A.csv`, `by_score_PHQ-9_HZ.csv` (the other models: same names). A limit for one group of expected scores is not printed above the limit of the same drop for everyone in Table 1, which holds for the group too |
| Figure 4, Section S6 | `wang_PHQ-9.csv` |
| Section 3.3, 50% rule among enrolled adults | `half_repeated_MODEL.csv`, `half_limits_MODEL.csv`, `enrolled_PHQ-9_MODEL.csv` |
| Table S1 | `sample_characteristics.csv`; numbers left out and why: `sample_flow.csv` |
| Table S2 | `multi_PHQ-9.csv`, `multi_heldout_PHQ-9.csv`; item values with standard errors: `mirt_items_MODEL.csv`; first threshold fixed: `first_threshold/` |
| Table S4, part A | `ladder_figure.csv` |
| Tables S3 and S4, part B | `repeated_MODEL.csv`, `multi_limits_PHQ-9_MODEL.csv`, `half_repeated_MODEL.csv`; entry score as a baseline: `entry_score_fluctuation_gaps_MODEL.csv` |
| Table S5 | `robust_fits.csv` (for the bifactor and the best-fitting model, the self-administered cycle was fitted with slopes and loadings capped: rows with `slopes at most 3, loadings within -2 to 2`; no finite estimate was found without the caps), `robust_region.csv`, `robust_severe.csv` |
| Section S4 | `entry_score_fluctuation_gaps_MODEL.csv`, `wide_gaps_check.txt`, `redrawn_PHQ-9.csv` |
| Table S7, Section S5 | `enrolled_PHQ-9_MODEL.csv`, `fresh_baseline_dependence.txt`, `fresh_baseline_dependence_confirmed.csv` |
| Table S8, Section S7 | `stable_habits_summary.csv`, `any_person.csv`, `agreement_between_visits.csv` |
| Section S9 | `mirt_starts_MODEL.csv`, `mirt_standard_starts_MODEL.csv`, `mirt_points.csv`, `mirt_against_python.csv`, and the files with `second` or `checks` in the name |

Table S9 is a list of models and has no data file.

## The eleven models

| Code | Model |
| --- | --- |
| A | one trait |
| F2 | two traits, somatic and cognitive-affective |
| TL | one trait, somatic factor |
| BF | one trait, somatic and cognitive-affective factors |
| RS | one trait, answering style |
| RT | one trait, answering style, somatic factor |
| RB | one trait, answering style, somatic and cognitive-affective factors (best fitting) |
| H | hurdle: having a symptom, then how often |
| HZ | hurdle, with a group that always scores 0 |
| HS | hurdle, somatic factor |
| MZ | zero-inflated, two traits |

Some files also contain ER, a model with the same fit as RS that is not used in the paper. RSL, RTL and RBL are RS, RT and RB with the first threshold held fixed instead of the middle one (Section S2).

## What can be rerun

Requirements: R 4.6 with `mirt` (1.46) and `haven` or `foreign`; Python 3 with NumPy, SciPy, Numba and PyTorch. Run everything from this folder. The programs write into `out/` and replace the stored files of the same name, so **work on a copy** and compare it with the original. Programs that take `MODEL...` write only the models named.

| Step | Command | Result |
| --- | --- | --- |
| 1. Data | `bash code/fetch_nhanes.sh --check`, `Rscript code/prepare_data.R`, `Rscript code/adjusted_weights.R`, `Rscript code/sample_table.R` | downloads the files from the CDC, checks them by SHA-256, writes `data/nhanes.csv`; Table S1 |
| 2. Fits | `Rscript code/mirt_fit.R MODEL COARSE FINE STARTS`, for example `A 61 61 1` or `RS 21 31 3` (quadrature points used: `out/mirt_starts_*.csv`) | item values with standard errors. Seconds for A; hours for the larger models |
| 3. Refits | `Rscript code/mirt_refit.R MODEL SET` | fits on parts of the data; needs step 2 for that model |
| 3b. Second fitting program (Python) | `python3 code/fit_middle.py RS RT RB` | the answering-style models fitted by a separately written program, `out/*_python.csv`. `multi_fit.py PHQ-9`, then `multi_extra.py PHQ-9`, fit the others and **replace the item values in `out/`** |
| 4. Averages, detection | `python3 code/item_values.py`, `python3 code/change_rules.py MODEL...` | `out/averages_*.csv`, compared with `out/repeated_*.csv` |
| 5. Stable answer habits | `python3 code/stable_habits.py MODEL...`, `python3 code/habits_below.py MODEL...`, `Rscript code/habits_second.R MODEL...`, then `python3 code/habits_summary.py` | `out/stable_habits_*.csv`, `out/habits_second_*.csv` (check in R); `out/stable_habits_summary.csv` holds the largest value of all three searches |
| 6. Changing symptom mix; MDC95 | `python3 code/redrawn.py PHQ-9 [MODEL]`, `python3 code/wang.py PHQ-9` | `out/redrawn_PHQ-9*.csv` (chance that a rule is met when the symptom mix changes and severity does not; these are not false positives), `out/wang_PHQ-9.csv` |
| 6b. Intervals for one score | `python3 code/interval_coverage.py MODEL...`, `Rscript code/coverage_second.R` | `out/coverage_recomputed_*.csv`, compared with `out/coverage_by_score.csv` and `out/coverage_averages.csv`; the check in R also calculates the ends of the intervals. `SEM`: score plus or minus 1.96 standard errors; `EAP`: model-based; `exact`: exact |
| 7. Checks in R | `Rscript code/repeated_second.R`, `Rscript code/by_score_second.R PHQ-9`, `Rscript code/enrolled_second.R PHQ-9 MODEL...`, `Rscript code/half_second.R MODEL...`, `Rscript code/multi_second.R PHQ-9`, `Rscript code/two_trait_checks.R` | average rates, enrolled adults, 50% rules and detection, computed again by a separately written program |
| 8. Search for people above a limit | `Rscript code/limits_second.R [MODEL...]` | for each limit in `out/`, a search for a person with a higher rate. Finding none does not prove the limit |
| 9. Refits and other ranges of people, checks in R | `Rscript code/fits_second.R [MODEL...]`, `Rscript code/robust_second.R [MODEL...]`, `Rscript code/first_threshold_second.R` | the same search for the limits in Table S5 and for the three limits with the first threshold fixed. The files `*_planted.csv` show that limits set too low are found |
| 10. Every possible person | `python3 code/any_person.py make 300`, `python3 code/any_person.py check` | `out/any_person.csv`: highest rates over all people whose nine answers are independent (Section S7); found by search, not certified |
| 11. Prediction of left-out cycles | `python3 code/heldout_mirt.py`, then `Rscript code/two_trait_checks.R heldout` | `out/multi_heldout_PHQ-9.csv` from the stored refits, and its check in R |
| 12. Verification of 44 certified limits | `Rscript code/check_limits.R [MODEL...]`, `Rscript code/check_limits_test.R` | `out/check_limits.csv`; see the next section |

Steps 4 to 12 use the item values in `out/` and do not need steps 2, 3 and 3b. Steps 6, 7, 9 and 11 need step 1. Python programs need `item_values.py` of step 4 once. Further checks, described in the first lines of each file: `mirt_recovery.R`, `optimum_second.R`, `refits.py`, `multi_resid.py` and `reference_formulas.R`. The last compares our answer formulas with published code by other authors, which is not redistributed; the file names the sources.

## Verifying the certified limits

`Rscript code/check_limits.R` checks 44 printed limits: single drops of 5, 8 and 10 points (Table 1) and the confirmed 5-point drop (Figure 3, Table S3), under all eleven models. It needs only the item values in `out/mirt_items_MODEL.csv`, R with `Rcpp`, and a C++ compiler; no survey data. It takes about 3 minutes on one core of an Apple M4 Pro. With model codes, for example `A RB`, it checks only those models and writes nothing. `Rscript code/check_limits_test.R` (also needs `mirt`, `code/mirt_models.R` and `out/multi_limits_PHQ-9_MODEL.csv`; about 1.5 minutes) shows that errors planted on purpose are caught.

PASS means that no person in the central 99% of adults, at any expected score, has a false-positive rate above the printed limit, given the model and its item values, in ordinary floating-point arithmetic with a safety margin that exceeds a derived bound on the rounding error. It does not show that a model is right, that its item values are free of sampling error, or that repeated answers are independent.

The other certified limits are not covered: other drop sizes, the 50% rule, the other plans, the refits, limits by expected score, and rules with a reused entry score.

## What was rerun before release

Before release, the commands below were run on clean copies of this folder, with the NHANES files downloaded again from the CDC (Apple M4 Pro, macOS), and the results were compared with the stored files. All of them agreed: the files were identical (apart from running times), the numbers agreed within the tolerance that the program states, or, for step 3b, the item values agreed to within 0.00005.

| Step | Rerun | Not rerun |
| --- | --- | --- |
| 1 | all four programs | - |
| 2 | `mirt_fit.R` with `A 61 61 1` and `RS 21 31 3` | the other models |
| 3 | - | `mirt_refit.R` |
| 3b | `fit_middle.py` for RS | `fit_middle.py` for RT and RB; `multi_fit.py`; `multi_extra.py` |
| 4 | `item_values.py`; `change_rules.py` for A and RB | `change_rules.py` for the other models |
| 5 | `stable_habits.py` for A; `habits_below.py` and `habits_second.R` for A and RS | the other models; `habits_summary.py` |
| 6 | `redrawn.py` for TL and RT; `wang.py` | `redrawn.py` for the other models |
| 6b | both programs, all eleven models | - |
| 7 | `repeated_second.R`, `multi_second.R` and `two_trait_checks.R` in full; `by_score_second.R`, `enrolled_second.R` and `half_second.R` for A and RB | the last three for the other models |
| 8 | `limits_second.R` for A and RB | the other models |
| 9 | `fits_second.R` for A and BF; `robust_second.R` for A and RB; `first_threshold_second.R` | the first two for the other models |
| 10 | both commands | - |
| 11 | both commands | - |
| 12 | both programs, all eleven models | - |
| Further checks | - | `mirt_recovery.R`, `optimum_second.R`, `refits.py`, `multi_resid.py`, `reference_formulas.R` |

`multi_second.R` writes 133 rows here, and the stored `multi_second_PHQ-9.csv` has 135. The two further rows compare the TL and BF fits with older fits that are not in this folder. `coverage_second.R` draws other random people than the stored run, so its values differ slightly and are compared within its stated tolerance. Fits with other settings differ slightly too: with 61 instead of 31 final quadrature points for RS, the item values changed by at most 0.0016.

## What cannot be rerun from this folder

**The calculation of the certified limits.** 44 of them can be verified (previous section), but none can be calculated anew here. They were written by the programs below, which use the separate software. Comments in the code refer to some of these programs by name.

| Program left out | Files in `out/` | What can be recomputed here |
| --- | --- | --- |
| `multi_limits.py` | `multi_limits_PHQ-9_*.csv` | averages: step 4; largest rates found: step 8; limits of 5, 8 and 10 points: verified in step 12 |
| `repeated.py` and helpers | `repeated_*.csv`, `ladder_figure.csv`, `first_threshold/repeated_*.csv` | averages and detection: steps 4 and 7; largest rates found: steps 8 and 9; limits of the confirmed 5-point drop, and of single drops of 5, 8 and 10 points: verified in step 12 |
| `by_score.py` | `by_score_*.csv` | averages and largest rates found: step 7 |
| `enrolled.py` | `enrolled_PHQ-9_*.csv` | averages: step 7 |
| `half_limits.py`, `half_repeated.py` | `half_limits_*.csv`, `half_repeated_*.csv` | averages, detection and largest rates found: steps 7 and 8 |
| `reviewer.py` | `robust_*.csv` | largest rates found: step 9 |

**Results given without their code:** the entry score as one of two baselines, severity that fluctuates, and two baselines that differ widely, with or without a third (`entry_score_fluctuation_gaps_*.csv`, `wide_gaps_check.txt`); a fresh baseline that depends on the entry score (`fresh_baseline_dependence*`); the correlation between two visits (`agreement_between_visits.csv`); average rates at the same expected score (`same_severity_*.csv`, checked by `two_trait_checks.R`); the counts of people left out (`sample_flow.csv`); and the fits with the first threshold fixed (`first_threshold/`, `middle_heldout_python.csv`).

## License

Copyright (c) 2026 Ming-Chih Kao.

- Code (`code/`, and this README): MIT License, `LICENSE-code.txt`.
- Result files (`out/`, `numbers/`): Creative Commons Attribution 4.0 International (CC BY 4.0), `LICENSE-results.txt`. Please cite the paper when you use them.
- The software that calculated the certified limits is separate. It is not in this repository and these licenses do not cover it.
- No code or data of others is included. The NHANES files are public and come straight from the CDC (step 1). R and Python packages, such as `mirt` (GPL 3 or later), are installed by the user under their own licenses.
