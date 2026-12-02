# Release 19.0.0: analysis log (written while the analyses ran)

This file is a dated **log**, not a plan. Unlike docs/v22_preregistration.md to docs/v30_analysis_plan.md, it was not
committed before the analyses it describes; it records what was run, in which order, and every decision taken after a
result was seen. Date: 2 December 2026 (Asia/Ho_Chi_Minh). Known when it was written: every result of the earlier
releases.

## A. Power, true positives, all-pairs estimand, kind of violated bounds

* Script `scripts/v31_power.py` → `results/v31/power.json`. No new simulation: tabulates `results/v24/coverage/`
  (60 worlds x 2 constructions x 2 folds x 2 defaults; learner-and-concept bootstrap).
* Power = share of selections that end on a candidate better than the default, on the true score and on the
  criterion (all pairs); also by the largest available gain on each, in the bins (0, 0.02], (0.02, 0.05],
  (0.05, 0.10], > 0.10. The bins were fixed before the tabulation was printed.
* Kind of violated bounds: from `false_certification_same` / `false_certification` of the coverage files.

## B. Misspecified worlds

* Simulator `fuzzykg/semisynthetic_misspec.py` (the simulator of `fuzzykg/semisynthetic.py` is unchanged); script
  `scripts/v31_misspec.py` → `results/v31/misspec/`; summary `scripts/v31_misspec_summary.py` →
  `results/v31/misspec_summary.json`.
* Conditions at 10,000 learners, suggestions 0.2, five seeds: none; topic ability (sd 0.8); topic ability (sd 0.5)
  with skipping up to 0.25; topic ability (sd 0.8) with skipping up to 0.5; curriculum order (0.5) with unequal
  community sizes.
* Variants of Algorithm 2 on the same selections: alpha/(K - 1); s(r) from B = 4,000; percentile bound from B = 4,000.
* Order of events and decisions taken after results were seen:
  1. The first world (strong skipping, seed 0) was run alone to time the script (43 s).
  2. The conditions "none" and "skip_mild" were then added and the grid was widened to 3,000 and 10,000 learners
     with ten seeds. After six worlds of the reference condition at 3,000 learners the run was too slow to finish in
     the time available and was stopped. Those six files are in `results/v31/misspec_partial/` and are not used.
  3. The grid was fixed at 10,000 learners and five seeds per condition (25 worlds) and run to the end. The file of
     step 1 was produced by the same code and seeds and is kept.

## C. Coverage and order on Junyi

* Script `scripts/v31_decomp.py` → `results/v31/decomp.json`.
* The raw Junyi log (`junyi.rar`, 1,295,551,222 bytes, from the EduData mirror) was downloaded again; the problem
  log was extracted with 7-Zip. The released loader reads the `correct` column as strings and did not fit in the
  memory available (killed by the out-of-memory handler twice); the script reads the log in chunks with `correct`
  as a category. The output is the same table; as a check, the agreement of behavioural and crowd quality over the 40
  candidates reproduces the values of `results/v24/selection.json` (0.84 and 0.83 on the transition graph).
* Added before the run: crowd differences with two-way cluster-bootstrap intervals (seed 41, B = 1,000) for the
  choices made under the narrow comparison group.

## D. Narrow comparison group as the primary beta

* Script `scripts/v31_narrow.py` → `results/v31/narrow.json`. No new computation: tabulates the variant `n_later`
  of `results/v24/selection.json`.

## E. Figures

* `scripts/v31_figures.py` → `docs/v31_figure{1,2,3,4}.{pdf,png}`. Manuscript order: Fig. 1 = v31_figure1,
  Fig. 2 = v31_figure2, Fig. 3 = v31_figure4 (power), Fig. 4 = v31_figure3 (Junyi).
