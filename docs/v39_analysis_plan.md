# Analysis plan, release 27.0.0: separating sequence from size, the alignment dose, the validity of regenerated correctness, published label-free selectors, and tier-3 uncertainty

Committed before any of the analyses below was run. Date: 3 December 2026 (Asia/Ho_Chi_Minh).
Known when it was written: every result up to release 26.0.0 (docs/v38_analysis_log.md) and the fourth review of the
manuscript (points M1-M9, minor points, questions 1-5). Nothing below has been run. Generators, rules, defaults,
truth functionals and the world-level bootstrap are those of docs/v38_analysis_plan.md unless stated.

## A. Sequence source x size, a factorial within each log (review M1, question 1)

New cells, aligned structure, logistic tier-2 correctness model unless stated, both constructions, halves and defaults:

* R120c, R120g: real sequences of Algebra 2008-09 and of EdNet restricted to their 120 most practised KCs (rows of
  other KCs removed; learners keep their order), community DAG (as C3) and global-order DAG (as C4). Seeds 0-9 per log.
* S400g: stylised sequences, K = 400, global-order DAG (the size partner of C2 for Algebra). Seeds 20-29.
* S144c, S144g: stylised sequences, K = 144 (8 communities of 18; the nearest size to EdNet's 142 that the simulator's
  equal communities allow), community and global-order DAG. Seeds 20-29.

Per log and DAG type this gives a 2 x 2 design: sequence (stylised, real) x size (120, full: 400 for Algebra,
142/144 for EdNet). Cells already run: C1, C2 (stylised 120), C5 (stylised 400 community), C3 and C4 (real, full).
Effects per log and DAG type, with world-bootstrap 95% intervals: sequence at 120 = stylised120 - real120; sequence at
full size = stylisedFull - realFull; size within stylised = stylised120 - stylisedFull; size within real = real120 -
realFull; interaction = difference of the two sequence effects. Reading fixed now: the gap is attributed to the
sequence source "at matched size" only if the sequence effect at 120 has a 95% interval above zero in both logs.
C3 and C4 are also reported per log.

## B. Correctness model on stylised and real sequences (review M2)

* S120i: stylised sequences (C1's), community DAG, IRT-BKT model of docs/v38_analysis_plan.md B with b_k fitted to the
  first-attempt success of the world's own simulated log. Seeds 20-29.
* Real sequences under IRT-BKT with the global DAG are the aligned worlds of part B of release 26.0.0 (seeds 0-7).
Reported: correctness effect on stylised sequences (S120i - C1) and on real sequences (IRT aligned - T2 aligned,
seeds 0-7, per log).

## C. Alignment dose (review M3, question 2)

The global DAG is laid on a partly aligned order: start from the median first-attempt order; a random subset of
round((1 - p) K) concepts has its positions permuted among themselves. p = 0 is a random order (as shuffled), p = 1 the
aligned order. New worlds: p in {0.25, 0.5, 0.75}, Algebra and EdNet, seeds 0-7 (48 worlds); p = 0 and p = 1 are the
shuffled and aligned worlds of release 26.0.0 (seeds 0-7). Reported: coverage gain against p per log, with intervals.
Alignment statistic of every world: share of DAG edges (parent, child) whose parent has the smaller median
first-attempt position, and the same share for 2,000 random concept pairs with no ancestor relation; their difference
is compared with Junyi's crowd-rated pairs (release 26.0.0: 65% of prerequisite pairs vs 52% of other rated pairs,
difference 13 points) to locate Junyi on the p axis. This calibration is approximate: Junyi's comparison pairs are
rated pairs, not random pairs.

Also from existing worlds: equivalence results (90% intervals against +/- 0.02, 0.01, 0.005) per log and condition;
the share of default regret recovered (mean gain / mean default regret).

## D. Validity of regenerated correctness on real sequences (review M5, question 5)

* Adaptivity of real sequences: for each log (Algebra 2008-09, EdNet, MatMat, Bridge 2006-07, Junyi), consecutive new
  concepts (c_t, c_t+1) in a learner's first-attempt order; mean change of median-order rank after a failed vs a
  correct first attempt on c_t, with a learner bootstrap interval. A strong negative difference after failure would
  show that real sequences react to correctness (remediation).
* Query events on real vs regenerated correctness: on the same real sequences (aligned seed 0 of each log), the share
  of first attempts that fail, the distribution of the gap (positions in the first-attempt order between a and b) of
  the query events, and the overlap of the failed (learner, concept) sets under real and regenerated correctness.
Query events read only the order of first attempts and the first-attempt outcome (Section 3 of the manuscript), so a
"first attempts only" sensitivity analysis would not change them; it is not run.

## E. Published label-free selectors and two more truth functionals (review M6, M7, M9, question 4)

Worlds: C0 seeds 20-39 (the stylised reference; C0 reproduces the tier-1 gain, 0.037) and tier-2 worlds of all three
logs, both conditions, seeds 0-7 (48 worlds), regenerated with the release 26.0.0 random streams. Per construction,
half and default, three selectors of the threshold (path score kept at the default's), computed on the same held-out
half as coverage:
* IITA-diff (adapted from Sargin and Uenlue 2009, corrected IITA): binary first-attempt outcome per learner and
  concept (missing if not attempted); the quasi-order of candidate tau is reachability in the pruned graph (a
  prerequisite of b); counterexamples b_ab = learners failing a and solving b; expected counts by the corrected
  IITA formulas with pairwise-available learners; choose the tau of minimum diff (ties: larger tau).
* StARS (adapted from Liu, Roeder and Wasserman 2010): 8 subsamples of b = min(10 sqrt(N), N/2) training learners;
  the unpruned graph is built on each; edge presence at tau is mu >= tau; instability D(tau) = mean over ordered
  pairs of 2 theta (1 - theta); monotonised D_bar(tau) = max over tau' >= tau; choose the smallest tau with D_bar <= 0.05.
* Scale-free fit (adapted from Zhang and Horvath 2005): total degree of the pruned graph, log-binned frequency vs
  degree, signed R^2 = -sign(slope) R^2; choose the smallest tau with signed R^2 >= 0.8, else the tau of the largest.
Coverage (stage1) is recomputed in the same worlds. Truth functionals: Spearman (as before), Kendall tau-b over all
ordered pairs, and Spearman over the pairs with a positive true score or positive reach in the unpruned graph.
Reported: mean gains with world-bootstrap intervals, stylised vs tier 2, per condition. Reading fixed now: a published
selector "shows the same pattern" if its gain has a 95% interval above zero in C0 and its tier-2 gain is within
+/- 0.02 (90% interval) or below zero.

## F. Tier 3 with uncertainty (review M8, question 3)

On the 20 real graphs, for each rule of Table 8 and the graded default: learner-block bootstrap (200 blocks of the
evaluation half, B = 1000) of the gain on held-out beta (boot_lc of release 24.0.0 with the chosen and the default
candidate) and on AUC (bootstrap of learner blocks over per-response predictions). Harm = 95% interval of the gain
below zero on both halves; benefit = above zero on both halves. Also: coverage of the unpruned graph cov(0) per graph
and half, and, for answer preservation, the share of edges of the unpruned graph removed at the chosen threshold.

## G. Unit tests (review appendix)

tests/test_definitions.py: hand-computed toy logs for the query events (first-attempt order, failure condition,
window and learner weighting) and for beta (groups P and N, centring, the 30-learner minimum).

## Deviations

Any change after a run starts is logged in docs/v39_analysis_log.md with its reason.
