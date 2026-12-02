# Analysis plan, release 23.0.0: coverage-order factorised certified selection

Committed before any result of the analyses below exists (a smoke test on one world with a seed outside the grid,
seed 99, checked only that the code runs). Date: 2 December 2026 (Asia/Ho_Chi_Minh). Every result of releases up to
22.0.0 was known when this plan was written, including that the reach-target rule on the beta pairs beat every
beta-based selector on the simulated truth (release 21.0.0) and that population beta and the truth are weakly aligned
over the candidates (release 22.0.0). The plan responds to that knowledge; it is not a pre-registration.

## Method under test (scripts/v35_common.py)

Two-stage selection. Stage 1 (coverage, no criterion value, independent of where beta is defined): query events are
first-attempt failures of held-out learners on b preceded by a response to a; coverage of tau is the share of query
events whose pair is reachable at tau; fixed-sequence testing over increasing tau with a one-sided 95% percentile bound
(learner-block bootstrap, 50 blocks, B = 1,000) gives tau* for target c = 0.95 (0.90 and 0.99 reported). Anchor:
tau*|path score of the declared default. Stage 2 (order): admissible candidates are all tau <= tau* with every path
score; criterion is Spearman correlation with beta on U, the beta pairs of the selection half reached by the anchor;
StepM against the anchor (learner-and-concept bootstrap, B = 1,000, alpha 0.05); reversed-pair gate on the selection
half; anchor kept if |U| < 50 or nothing certified.

## Grid

Thresholds {0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6} x 8 path scores = 64 candidates (max-min included).

## Simulations (scripts/v35_sim.py)

Conditions of release 20.0.0 (none, topic, skip_mild, skip, curriculum) plus weaklink (curriculum sequencing with
probability 0.9, equal communities). 3,000 and 10,000 learners, ten seeds; none also at 30,000 learners, five seeds.
Rules against both defaults: reach target on beta pairs (95%), stage 1 alone, argmax, step-down, StepM, two-stage.

Outcomes, fixed now:
1. Per rule and cell: switches; not better on the true score (gain <= 0); mean gain and mean regret on the true score
   (regret = best true quality in the grid minus that of the choice); Clopper-Pearson intervals for counts.
2. Error control of each stage on its own criterion: stage 1, share of folds in which the realised query coverage of
   tau* on the population is below c is not computable without a population query sample, so we report the
   share of folds in which the held-out estimate of the other half falls below c (check of the bound); stage 2, switches
   not better than the anchor on population beta restricted to U.
3. Truth decomposition per candidate: Q, coverage of ancestor pairs, share of reached pairs that are ancestors, order on
   the common support (pairs reached at tau = 0.6) and on own reach; for each rule, how much of its true-score gain
   coincides with a coverage change.
4. Position of the truth-optimal threshold in the extended grid.
5. Per-candidate Bonferroni bound violations on the selection-pairs estimand (all 64 candidates, both defaults).

Primary comparison: two-stage versus stage 1 alone, reach on beta pairs, StepM and the defaults on mean regret and on
switches not better on the true score, per condition and size; the weak-link condition is the arm in which order
information could matter. Decision rule for the paper: the two-stage selector is presented as the method only if it
is not worse than both reach rules on mean regret in the reference worlds and better than StepM; otherwise the paper
reports it as an unsuccessful method and states this in the abstract.

## Real logs (scripts/v35_real.py)

Twelve graphs of Table 2 with the extended grid; select on one held-out half, evaluate on the other (beta) and on the
crowd scores (Junyi); rules as above plus the reach target computed on the 1,954 crowd pairs (Junyi) and stage 1 with
targets 0.90, 0.95, 0.99.
