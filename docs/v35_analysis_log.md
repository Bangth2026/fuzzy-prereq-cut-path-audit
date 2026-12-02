# Analysis log, release 23.0.0

Written while the analyses of docs/v35_analysis_plan.md (commit 7551292) ran, 2 December 2026.

## Runs

* `scripts/v35_sim.py` → `results/v35/sim/` (125 worlds: six conditions x {3,000, 10,000} x ten seeds, and the
  reference condition at 30,000 learners with five seeds). No world failed; no change to the code after the plan.
* `scripts/v35_real.py` → `results/v35/real.json` (twelve graphs; ASSISTments 2009/2015/2017 first, then Junyi, Eedi
  and ASSISTments 2012). No change to the code after the plan.
* Summaries: `scripts/v35_summary.py` (outcomes 1-5), `scripts/v35_extra.py` (truth decomposition, StepM power),
  `scripts/v35_tables.py` (manuscript tables).

## Results against the decision rule of the plan

* The two-stage selector is worse than stage 1 alone and than the reach target on beta pairs on mean regret in the
  reference worlds at 10,000 learners (0.091 against 0.076 and 0.087). By the rule fixed in the plan it is reported as
  an unsuccessful method. Stage 2 never switched to a candidate worse than the anchor on its own criterion (0 of 196
  stage-2 switches in 1,000 selections), but it lowered the true score relative to stage 1, most under topic-specific
  ability.
* Stage 1 alone had the lowest mean regret in the reference worlds at 10,000 and 30,000 learners and no switch that
  lowered the true score in the reference, topic, mild-skipping and strong-skipping conditions. Its one-sided bound
  never failed the check of the plan (0 of 500 folds below target on the other half).
* Weak-link worlds: no rule beat the declared default; stage 1 and both reach rules lowered the true score in 28 to 46
  of 80 selections.
* Real logs: at the 95% target, stage 1 kept the unpruned threshold on five of six transition graphs (it pruned ASSISTments 2015 transition to 0.2, which lowered beta on the evaluation half); on co-practice
  graphs it pruned to 0.5 or 0.6, which lowered beta on the evaluation half on five of six graphs and the crowd
  correlation on Junyi (-0.155).

## Post-hoc rule, labelled as such

* Saturation check, defined after seeing the real co-practice results and the weak-link results: when the lower
  coverage bound at the largest threshold of the grid is at least the target, coverage does not discriminate between
  thresholds, and the declared default is kept. Evaluated retrospectively on the stored results only
  (`scripts/v35_tables.py`, rule `stage1_sat`). It removes every harmful switch in the weak-link worlds and on four of
  six real co-practice graphs (not Eedi and ASSISTments 2017, whose bound falls below the target at 0.6), and it gives
  up part of the gain on simulated co-practice graphs. It was not part of the plan and is not tested out of sample.
