# Analysis log, release 22.0.0

Written while the analyses ran (2 December 2026, Asia/Ho_Chi_Minh), after every result up to release 21.0.0 was
known. Two items, requested in the fourth review round.

## A. Alignment of proxy and truth over the candidates (stored results only)

* `scripts/v34_alignment.py` → `results/v34/alignment.json`. For every world of `results/v24/coverage` (60) and
  `results/v32/misspec` (100) and each construction: Spearman correlation over the 40 candidates between `Qpop`
  (population beta of 20,000 fresh learners, all pairs) and `Qtrue`; whether the `Qpop`-best candidate is the
  `Qtrue`-best, and whether its true quality is within 0.01 of the best; threshold and path score of the `Qtrue`-best.
* Fixed before computing: these three quantities, with no other summary.
* Results as they came out (Table 3 worlds, 118 graph-construction cells): median correlation 0.19 / 0.31 / 0.36 at
  1,000 / 3,000 / 10,000 learners (transition 0.40 / 0.63 / 0.65, co-practice -0.06 / 0.14 / -0.11); beta-best =
  truth-best in 22 of 118, within 0.01 in 33. True optimum on transition graphs at tau 0.3 in 53 of 59 (0.2 in six);
  on co-practice graphs at tau 0 in 51 of 59, mostly with max-min. Misspecified worlds: reference 0.36 / 0.40, topic
  ability -0.47 (beta-best never truth-best), strong skipping 0.61 / 0.54; curriculum order: unpruned transition
  graph optimal in 13 of 20 worlds.

## B. Pilot of sparser worlds

* Aim: a world in which weak links carry the prerequisite signal, so that the strongest reach-preserving pruning is
  not optimal. `scripts/v34_pilot_sparse.py` runs the misspecified-world pipeline unchanged at 10,000 learners, seed 0,
  with A (one parent, within-community probability 0.5), B (one parent, 0.85), C (up to three parents, 0.2).
  A fourth variant (E: 0.3 with five communities per learner) was stopped after 15 minutes without a result.
* Rule fixed before running: if the truth-optimal transition candidate of a variant had tau below 0.2, run that
  variant on the full grid (two sizes, ten seeds) with the reach-target baseline.
* Result: truth-optimal transition candidate 0.3|maxmin (A, B) and 0.2|maxmin (C). No variant met the rule, so the full
  grid was not run. Reported in Online Resource 1, Section S9, and as a limitation (Section 6.4).
