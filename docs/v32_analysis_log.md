# Release 20.0.0: analysis log (written while the analyses ran)

A dated **log**, not a plan: it was written while the analyses ran, after every result of releases 8.0.0 to 19.0.0
was known, including the Junyi decomposition of release 19.0.0. Date: 2 December 2026 (Asia/Ho_Chi_Minh).

## B. Misspecified worlds on the full grid, with diagnostics

* `scripts/v32_misspec.py` → `results/v32/misspec/`; `scripts/v32_misspec_summary.py` → `results/v32/misspec_summary.json`.
* Same simulator and conditions as release 19.0.0 (`fuzzykg/semisynthetic_misspec.py`), at 3,000 and 10,000 learners,
  ten seeds (100 worlds). Seeds 0-4 at 10,000 learners reproduce the choices of `results/v31/misspec/` exactly.
* Added per fold: the reversed-pair placebo on the evaluation half (forward and reversed beta on the same pairs, every
  candidate) and the choices of Bonferroni, step-down and StepM under the narrow comparison group on the selection half.
* Summary: Clopper-Pearson intervals for every count; a certified switch is flagged by G6 when its candidate correlates
  with reversed beta at least as much as with beta, and by G5 when the narrow-group choice differs (or the narrow beta is
  defined on fewer than 50 pairs). The flag rules were fixed before the summary was first printed.

## C. Coverage and order on all twelve graphs; reach-target baseline; sign check

* `scripts/v32_decomp.py` → `results/v32/decomp.json`; `scripts/v32_decomp_summary.py` → `results/v32/decomp_summary.json`.
* Raw logs downloaded again from the EduData mirror (ASSISTments 2009 corrected skill builder, 2012-13, 2015, 2017;
  Eedi public data; Junyi). For every graph and half, Q of every candidate reproduces `select_q` of
  `results/v24/selection.json` exactly (difference 0), which also confirms that the corrected ASSISTments 2009 file is the
  one used throughout.
* Reach-target baseline: largest threshold with at least 95% of the beta pairs of the selection half reachable (also
  90% and 99%), with product and hop distance; evaluated on the evaluation half (and on the crowd scores on Junyi).
* Sign check on the common support of Junyi transition: correlation of the product score with beta, |P|, |N| and the
  share of N.
