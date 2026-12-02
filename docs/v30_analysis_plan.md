# Release 18.0.0: dated analysis plan for the DMKD revision

Committed before any analysis below was run. Known when written: every result up to release 17.0.0. These analyses
respond to an internal pre-submission review; none changes a candidate, a dataset or an earlier result file.

## A. Selection-level error with Monte Carlo intervals (tabulation of results/v24/coverage)
Per number of learners (1,000 / 3,000 / 10,000), per construction (transition / co-practice) and pooled, per selector,
learner-and-concept bootstrap, both defaults: selections, switches, switches harmful on the criterion (same-pairs gain
<= 0) and on the true score (< 0). Two-sided 95% Clopper-Pearson intervals for the share of selections with a
criterion-harmful switch and with a true-score-harmful switch. The reason for 152 rather than 160 selections at 1,000
learners is recorded (one world with fewer than 50 defined pairs).

## B. Sensitivity of the learner-and-concept bootstrap (ASSISTments 2009 transition and co-practice, ASSISTments 2015 transition)
Same split, halves, pairs and seeds as results/v26/blocks.json. (i) Number of learner blocks G in {50, 100, 200, 500}
with B = 1,000; (ii) B in {1,000, 2,000, 5,000} with G = 200. Reported: median bootstrap SD of the gain over the graded
default, certified choices (Bonferroni, step-down, StepM) against both defaults, and whether they equal those of
G = 200, B = 1,000.

## C. Minimum group size in Eq. (1) (Junyi transition)
Minimum number of learners in each of P and N: 20 and 50 (main analysis: 30), same halves and seeds as
results/v24/selection.json. Reported per fold: number of defined pairs, argmax, certified choices against both defaults
(learner-and-concept bootstrap, G = 200, B = 1,000) and their gain on the evaluation half.

## Code change
`beta_blocks` in scripts/v24_common.py gains an optional `min_group` argument with default 30, so earlier results are
unchanged.

## Deviations
(none at the time of commit)
