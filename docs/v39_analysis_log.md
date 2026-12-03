# Analysis log, release 27.0.0 (plan: docs/v39_analysis_plan.md, commit d73b40c)

3 December 2026 (Asia/Ho_Chi_Minh). Runs: scripts/v39_runloop.sh (parts E, I, F, PA, P), scripts/v39_real.py,
scripts/v39_validity.py; summaries scripts/v39_tables.py -> results/v39/tables.json; Fig. 3 scripts/v39_figures.py.
Unit tests: tests/test_definitions.py (6 tests, all pass).

## Deviations and additions

1. Memory. Running the tier-3 script beside two world processes exceeded the 6 GB limit; processes were killed and
   restarted (all scripts are resumable, every world and graph is written once, from fixed seeds). No result depends
   on a restart.
2. Added after the validity results were seen (exploratory, not in the plan): first-attempt failure rates of the
   generated worlds (results/v39/fail_rates.json): stylised C0 and C1 0.80, EdNet under IRT-BKT 0.73; under the
   tier-2 logistic model 0.79 (Algebra), 0.88 (EdNet), 0.91 (MatMat); real logs 0.27, 0.43, 0.16. The Algebra
   IRT-BKT rate was not computed (killed for memory).
3. StARS was run as planned (instability over all ordered pairs, beta = 0.05). Because the graphs are sparse, the
   mean instability is below 0.05 at every threshold on most graphs, and StARS keeps the densest graph (tau = 0):
   it returns the graded default and moves the crisp default to tau = 0. This is a property of the planned
   normalisation, reported as such; no other normalisation was tried.

## Results against the reading rules of the plan

* A (factorial): the sequence effect at 120 concepts is +0.016 (Algebra, community DAG), -0.029 (Algebra, global
  DAG), +0.062 (EdNet, community DAG) and +0.004 (-0.001, +0.010; EdNet, global DAG). The rule (interval above zero
  in both logs) is not met for the global DAG, so the gap is not attributed to the sequence source "at matched size".
  Size matters where it changes much (Algebra, 400 to 120 concepts: +0.034 stylised, +0.025 and +0.033 real).
* C (dose): gain rises with p on Algebra (-0.001 to +0.018) and peaks at p = 0.75 on EdNet (+0.011). The Junyi
  excess (13 points) maps to p = 0.37 (Algebra) and 0.38 (EdNet).
* E (published selectors): no selector shows the coverage pattern; IITA-diff, StARS and the scale-free fit do not
  gain in C0 (-0.012, -0.010, -0.013) and gain +0.006, +0.002, +0.002 in tier 2. Under the positive-pair Spearman
  truth coverage gains +0.097 in C0 and -0.025 in tier 2; IITA-diff gains in both (+0.056, +0.050).
* F (tier 3): with intervals, answer preservation lowered no held-out beta and AUC on one graph (MatMat co-practice)
  against the graded default, and raised neither on any graph; median half-width of the beta-gain interval 0.011.
