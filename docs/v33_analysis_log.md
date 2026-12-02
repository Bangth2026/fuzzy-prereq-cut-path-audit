# Analysis log, release 21.0.0

Written while the analysis ran (2 December 2026, Asia/Ho_Chi_Minh), after every result of releases up to 20.0.0 was
known. One item, requested in the third review round: the reach-target baseline of the manuscript (Section 4.4) in the
simulated and misspecified worlds.

## Item: reach-target baseline in simulation

* Rule (as on the real graphs, release 20.0.0): keep the largest threshold of the grid {0, 0.05, 0.1, 0.2, 0.3} at
  which at least 95% of the beta pairs of the selection half are reachable by a path in the training graph; keep the
  path score of the default it is compared with (`tau*|product` against the graded default `0.0|product`,
  `tau*|hop` against the crisp default `0.2|hop`). No criterion value is read. If the rule picks the default itself,
  it does not switch.
* Fixed before any result: the rule, the 95% target, the two defaults, and the outcome measures of Tables 3, 4, 5,
  S19 and S20 (switches; not better on the criterion, same pairs and all pairs; not better on the true score with the
  conventions of each table: `< 0` in Tables 3/S19 as in `scripts/v24_tables.py`, `<= 0` in Table 5/S20 as in
  `scripts/v32_misspec_summary.py`; truly better `> 0`; power by bin of the largest available all-pairs gain).
* `scripts/v33_reach_sim.py` regenerates each world of `results/v24/coverage` (60) and `results/v32/misspec` (100)
  with the stored code and seeds (learners, split, training graph, beta pairs of both halves) and asserts that the
  number of beta pairs of every fold equals `n_pairs` of the stored file (all 160 worlds passed). Quality on all pairs
  and on the true score is read from the stored `Qpop` and `Qtrue`; on the selection pairs from the stored `Qsame`
  (misspecified worlds only).
* Deviation, after the first seven worlds: the first version also simulated the 20,000-learner population cohort for
  the same-pairs criterion of the 60 release-10.0.0 worlds, which made each world slow. It was split off into
  `scripts/v33_reach_same.py` (same cohort and seeds as `scripts/v24_coverage.py`), run after the main script. No
  result had been summarised when this was changed.
* Check: wherever the baseline's choice equals a choice stored for another selector in the same fold and default
  (25 cases), the recomputed same-pairs gain equals the stored one exactly (largest difference 0).
* `scripts/v33_reach_summary.py` → `results/v33/reach_summary.json`.

## Results as they came out

* Dense simulated graphs: the 95% target held at the largest threshold, 0.3, in 456 of 472 selections; the baseline
  switched in 156/160, 160/160 and 152/152 selections at 10,000, 3,000 and 1,000 learners.
* True score: harmful (gain < 0) in 4, 2, 2 selections; truly better in 95%, 98%, 97%; mean gain +0.046, +0.033,
  +0.010 (StepM +0.014, +0.004, +0.002; argmax +0.028, -0.015, -0.013). The gain is on transition graphs (+0.091 at
  10,000 learners); co-practice +0.001 to +0.003.
* Criterion, same pairs: not better in 47, 60, 107 selections.
* Misspecified worlds: truly better in 66 to 80 of 80 per condition and size; not better on the true score in at most
  4; mean gain +0.006 to +0.013, above StepM except under strong skipping at 3,000 learners.
* Reading recorded in the manuscript: in these simulated worlds the strongest pruning that keeps reach is nearly
  always better than both defaults, so a criterion-free structural rule beats every beta-based selector on the true
  score; on Junyi co-practice the same rule (tau 0.3, product) is below the BCV choice on the crowd scores (0.286 vs
  0.328). This is stated as a limitation of the simulation design.
