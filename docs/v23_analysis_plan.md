# Release 9.0.0: dated analysis plan for the second revision

Written and committed on 30 November 2026, before any `scripts/v23_*.py` script was run. It answers the review
of the V2 manuscript (comments M1 to M11). The commit time of this file in the repository is the record; it is a
self-controlled repository, not a third-party registry, and the manuscript says so.

## What was known when this plan was written

Everything in results/ up to release 8.0.0, in particular: on Junyi the crowd-optimal pruning threshold for hop
distance is 0.05 (first submission); behavioural cross-validation chose tau_E = 0.05 with the hop-penalised score at
lambda = 0.7 on the Junyi transition graph (release 8.0.0); certified selection switched in all 200 halvings against the
crisp default and in 1 against the graded default. The plan of release 8.0.0 (`docs/v22_preregistration.md`,
commit 142eee66 of 30 November 2026, 13:44 +0700) was written after the first-submission Junyi results were known,
and its candidate grid contains tau_E = 0.05.

## A. Selectors (M4) and defaults (M2)

Candidates: the 40 representations of release 8.0.0. Defaults: crisp (tau_E = 0.2, hop) and graded (tau_E = 0,
product); every result is reported per default, graded first. Selectors, all on the same selection data and the
same 1,000 cluster-bootstrap replicates:
1. argmax;
2. certified, Bonferroni (release 8.0.0): switch to the argmax if est - z_{1-alpha/K} sd > 0;
3. certified, step-down (new): one-sided normal bootstrap p-value of every candidate against the default, Holm at
   alpha = 0.05 over the K - 1 comparisons, choose the best estimate among the rejected candidates; it controls the
   family-wise error of the comparisons and therefore the probability of choosing a candidate not better than the default;
4. one-standard-error rule: switch to the argmax if its gain exceeds one bootstrap SE of the gain;
5. bootstrap sign test with Holm: p = (1 + #{replicate gain <= 0}) / (B + 1), Holm at 0.05, best rejected;
6. stability: the most frequent argmax over the bootstrap replicates.
Harmful switch: evaluation-set gain below -0.001, and (second tolerance) below -1 SE of the evaluation-set gain
(cluster bootstrap, 200 replicates).

## B. Coverage on semi-synthetic worlds (M3)

Worlds of the simulator of release 5.0.0 (K = 120, 8 communities, noise 0.2, p_comm 0.85) with N in {1,000, 3,000,
10,000} learners x interleave {0, 0.3} x suggest {0, 0.2} x seeds 0-4 (60 worlds), both constructions, both folds.
Population quality: Spearman with beta computed on a fresh cohort of 20,000 learners of the same world (same DAG,
new learner seed); truth quality: Spearman with the true prerequisite score (strongest product of DAG strengths).
Report per N and selector: switch rate, harmful-switch rate against the population and against the truth, mean gain,
coverage of the lower bound at the argmax, and the share of the K per-candidate bounds that exceed the population gain.

## C. Reach (M1) and validity of beta (M5), real graphs

On the eight graphs of release 8.0.0 with enough pairs (beta recomputed with the same split and seeds):
reach-only candidates (1 if reachable at tau_E, else 0; five more candidates); on Junyi with the crowd criterion:
agreement of behavioural and crowd quality within each threshold (n = 8 scores), at the threshold level (n = 5, best
score per threshold) and on the pairs reached by every candidate; the BCV choice when selection is restricted to
pairs reached at tau_E = 0.3. Placebos: Spearman of every candidate with beta of the reversed pair (b, a), and the mean
beta of pairs whose exercises lie in different Junyi areas against pairs in the same topic. Matched beta: the
difference P - N computed within five strata of the number of distinct concepts the learner had met before f(b)
(quintiles over all first responses) and averaged with weights proportional to min(|P_s|, |N_s|).

## D. A second platform with expert labels (M6)

MOOCCubeX: exercise records (relations/user-problem.json, streamed and filtered to problems linked to computer-science
and mathematics concepts), concept = linked concept of a problem, expert labels = prerequisites/cs.json and math.json
(ground_truth = 1 positive, -1 negative). If at least 50 labelled pairs with a positive label have both concepts in the
graph, Algorithm 1 is run and every candidate is scored by the AUC of its score for positive against negative labelled
pairs. Otherwise the reason is reported.

## E. Next-concept (effectiveness)

A fusion of the bigram with the hop-penalised score (row-normalised ranks, weight chosen on validation learners) was
prototyped on four graphs before this plan; it lowered test MRR at every weight. It is reported in the supplement as a
negative result and not pursued.

## Deviations

(none at the time of commit)

1. Section B, decided after 24 of the 60 worlds had been simulated and before any summary of them was computed (30 November 2026): population quality on all pairs of the graph is not the estimand of the selection-sample bootstrap, so quality on the pairs of the selection sample (beta of the 20,000-learner cohort on the same pairs) was added and the 60 worlds were simulated again with both estimands. The first-run files are kept in results/v23/coverage_v0.
