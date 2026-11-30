# Release 10.0.0: dated analysis plan for the third revision

Committed on 30 November 2026 before any `scripts/v24_*.py` script was run. It answers the review of the V3
manuscript. Known when it was written: every result of releases up to 9.0.0 (results/v23), in particular that BCV on
Junyi transition chose tau_E = 0.05, lambda = 0.7, that this choice is -0.011 (-0.039 to +0.011) against the graded
default on the crowd scores, and that the coverage study found per-candidate violations above nominal at 1,000 to 3,000
learners without harmful switches. The coverage study is therefore not new data for the author either; its rerun only
changes the bootstrap and adds a selector.

## A. Bootstrap that resamples learners (review M3)
Learners of the selection half are assigned to G = 200 blocks by a hash of their identifier. For every sampled pair
and block, the counts and sums of Eq. (1) are stored, so that a replicate draws multinomial weights over blocks
(learner bootstrap) and over concepts (two-way vertex bootstrap of pairs) at the same time, recomputes beta for every
pair from the weighted sums, re-ranks beta, and computes the weighted Spearman correlation of every candidate.
B = 1,000. Called the learner-and-concept bootstrap; the concept-only bootstrap of release 9.0.0 is kept for comparison.

## B. Selectors (review M4)
The six selectors of release 9.0.0 plus StepM: Romano-Wolf studentised max-t step-down on the same replicates
(t_r = gain_r / sd_r; replicate t*_r = (gain*_r - gain_r) / sd_r; at each step the critical value is the 1 - alpha
quantile of max over the remaining hypotheses of t*; reject all remaining with t_r above it; repeat until no new
rejection), then the best estimate among the rejected. All selectors on both bootstraps. Reported also: harm among
switches, and the never-switch reference.

## C. Coverage rerun (review M3, M2)
The 60 worlds of release 9.0.0 with the same seeds, both bootstraps, seven selectors, same estimands.

## D. Validity of beta on the real graphs (review M5)
(1) Forward beta on exactly the pairs where reversed beta is defined. (2) Leave-one-out centring: z_u(b) centred on
the learner's mean first-response correctness without b. (3) N restricted to learners who attempted a after b.
(4) Junyi transition with beta computed only from attempts the platform did not suggest (graph unchanged). For each
variant: the BCV argmax and the step-down choice against both defaults, per fold.

## E. Uncertainty of the agreement (review M6)
On Junyi, intervals for the Spearman agreement over the 40 candidates between behavioural quality and crowd quality:
behavioural replicates from bootstrap A, crowd replicates from the concept bootstrap of the crowd pairs (exercises),
paired by replicate index; 95% percentile interval. The n = 5 threshold-level figure is dropped.

## F. Prerequisite recommendation
StepM added; losses among harmful switches reported as median and interquartile range.

## G. Two more logs (added 30 November 2026, 17:35 +0700, before any v24 script was run)
ASSISTments 2012-13 (skill level, original problems) and Eedi, NeurIPS 2020 Education Challenge tasks 1-2 (KC = level-3
subject of a question; order = time answered), both constructions, same preprocessing, split, halves, pair sample and
minimum group size as the other logs; Sections A, B and D(1)-(3) applied to them. No crowd or expert judgements exist
for them; they test BCV and certified selection on held-out behaviour only.

## Deviations
(none at the time of commit)
