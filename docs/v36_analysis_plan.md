# Analysis plan, release 24.0.0: certified answer preservation

Committed before any result of the analyses below exists (a smoke test on one world with seed 99, outside the grid,
checked only that the code runs). Date: 2 December 2026 (Asia/Ho_Chi_Minh). Known when it was written: every result of
release 23.0.0 (docs/v35_analysis_log.md), in particular that certified query coverage (stage 1) prunes too far on
dense co-practice graphs and in the weak-link worlds, where every threshold keeps every query reachable, and that the
post-hoc saturation check repairs only part of that. The rule below was designed with that knowledge. To keep the
evaluation honest it is tested on fresh simulated worlds (seeds 10-19, never run before); the real logs are not fresh.

## Rule under test (scripts/v36_sim.py, v36_real.py)

Certified answer preservation. Same query events, bootstrap and fixed-sequence test as stage 1 (scripts/v35_common.py),
but a query event (a, b) counts at threshold tau only if the graph pruned at tau still answers it nearly as the unpruned
graph does: S_tau(a, b) >= (1 - eps) S_0(a, b) > 0, with S the product best-path score. Cutting links cannot raise a
best-path product, so the share of preserved events does not increase with tau, and the fixed-sequence guarantee of
Lemma 1 holds unchanged for "at least c of the query events keep an answer within a factor (1 - eps)". Primary:
eps = 0.10, c = 0.95; eps = 0.05 and 0.25 reported. The path score of the declared default is kept, as in stage 1.

## Worlds and comparators

The six conditions of docs/v35_analysis_plan.md at 3,000 and 10,000 learners with seeds 10-19, and the reference
condition at 30,000 learners with seeds 10-14 (125 fresh worlds). Comparators as in release 23.0.0: declared defaults,
reach target on beta pairs, stage 1, stage 1 with the saturation check, argmax, step-down, StepM, two-stage. Real logs:
the twelve graphs, as scripts/v35_real.py.

## Outcomes and decision rule (fixed now)

Outcomes as in docs/v35_analysis_plan.md (switches, not better on the truth with Clopper-Pearson intervals, mean gain,
mean regret; check of the bound on the other half).

Answer preservation (eps = 0.10) replaces stage 1 as the method of the paper only if all three hold:
1. reference worlds, fresh seeds, every size: its mean regret is at most that of stage 1 plus 0.005;
2. weak-link worlds: it has fewer switches not better on the truth than stage 1, at both sizes;
3. real co-practice graphs: it lowers held-out beta (both halves, against the graded default) on fewer graphs than stage 1.
Otherwise stage 1 stays the method and answer preservation is reported as a variant that failed.
