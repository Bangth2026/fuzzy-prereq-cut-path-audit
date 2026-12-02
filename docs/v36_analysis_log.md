# Analysis log, release 24.0.0

Written while the analyses of docs/v36_analysis_plan.md (commit 597f67d) ran, 2 December 2026.

* `scripts/v36_sim.py` → `results/v36/sim/` (125 fresh worlds, seeds 10-19 and 10-14). No change to the code after the plan.
* `scripts/v36_real.py` → `results/v36/real.json`. The analysis machine restarted during the first run, after the
  Junyi transition graph had been written; the run was restarted unchanged and resumed from the next graph.
* `scripts/v36_tables.py` → `results/v36/tables.json`.

## Decision rule of the plan

1. Reference worlds, regret of answer preservation (eps 0.10) at most that of stage 1 + 0.005: not met
   (0.109 / 0.118 / 0.110 against 0.091 / 0.101 / 0.089 at 3,000 / 10,000 / 30,000 learners).
2. Weak-link worlds, fewer switches not better on the truth than stage 1: not met (24 and 36 against 24 and 32).
3. Real co-practice graphs, fewer graphs with lower held-out beta in both halves: met (0 against 4).

Answer preservation therefore does not replace stage 1. It is reported as a variant that failed the rule.

## Other results as they came out

* Stage 1 on fresh worlds: lowest mean regret of all rules in the reference worlds at every size; no switch not better
  on the truth in the reference, topic-ability and strong-skipping worlds; 4 of 80 under mild skipping at 10,000
  learners; 4 of 80 under curriculum order at each size; 24 and 32 of 80 in the weak-link worlds.
* Saturation check (post hoc in release 23.0.0, first tested here on unseen worlds): no switch not better on the truth
  in any fresh condition except curriculum order (4 of 80 at each size), including 0 of 160 in the weak-link worlds.
* Preservation bound: 0 of 500 folds below target on the other half.
* Weak-link worlds: the preserved share at tau 0.6 stayed at 0.98-0.99 on transition graphs, because the query events
  follow the curriculum and are answered through strong curriculum links.
* Real graphs: answer preservation lowered held-out beta against the graded default by more than 0.002 on none of the twelve graphs (largest loss
  0.001, ASSISTments 2015 transition); it kept the unpruned threshold on five transition graphs and chose 0.3 to 0.4 on
  co-practice graphs.
