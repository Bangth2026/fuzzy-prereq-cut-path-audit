# Analysis plan, release 25.0.0: out-of-sample confirmation on fresh logs and real-exposure semi-synthetic worlds

Committed before any of the data below was downloaded and before any analysis code was run on it.
Date: 2 December 2026 (Asia/Ho_Chi_Minh). Known when it was written: every result of releases up to 24.0.0, including
that the saturation check (defined after release 23.0.0 results) held on fresh simulated worlds, that certified answer
preservation lowered held-out beta on none of the twelve development graphs, and that the simulated worlds differ from
real graphs (coverage at tau 0.6 is 0.5-0.97 on simulated transition graphs and below 0.03 on real ones).

Purpose: (1) test the saturation check and answer preservation on real logs that were not used to define them;
(2) replace the post-hoc link "co-practice -> answer preservation" by a choice made on evidence with a known truth
under real exposure patterns; (3) decide the recommended configuration by a rule fixed now.

## Fresh logs (never analysed in this project)

L1 KDD Cup 2010 Bridge to Algebra 2006-07; L2 KDD Cup 2010 Algebra 2008-09; L3 EdNet KT1, learners with
md5("ednet" + user id) mod 16 = 0; L4 MatMat 2016-10. All from the EduData mirror (base.ustc.edu.cn).
KC: KDD Cup, the first KC of "KC(SubSkills)" (rows without a KC dropped), order by row number within student,
correct = "Correct First Attempt"; EdNet, the first tag of the question (EdNet-Contents questions.csv), order by
timestamp, correct = answer equals the correct answer; MatMat, the skill of the item, order by time, correct as
recorded. Each log is restricted to its 400 most frequent KCs before graphs are built; the standard preprocessing
(learners with at least 15 interactions) and the 70/30 learner split by hash apply. The author may have used KDD Cup
2010 or EdNet in another manuscript on knowledge tracing; they were not used for prerequisite-graph selection.
A log is reported as insufficient if either held-out half defines beta on fewer than 50 pairs (as before).

## Rules

Declared defaults (graded 0|product, crisp 0.2|hop); R_cov: stage 1 (query coverage, c = 0.95); R_sat: stage 1 with
the saturation check; R_pres: certified answer preservation (eps = 0.10, c = 0.95); comparators: reach target on beta
pairs, argmax, StepM, two-stage. Grid: 8 thresholds x 8 path scores (scripts/v35_common.py).

## Evaluation on fresh logs (no labels)

Select on one held-out half, evaluate on the other: (a) Spearman correlation with beta of the evaluation half;
(b) predictive validity: for every first attempt of an evaluation-half learner on b, the predictor is the largest
score S_r(a, b) over concepts a that the learner answered correctly before that attempt (0 if none); criterion = AUC
of the predictor for a correct first attempt. Harm: a loss larger than 0.002 in both halves against the graded default.

## Semi-synthetic worlds with real exposure

Base sequences: L2 and L3 (order of practice and KCs kept, correctness regenerated). DAG over the 400 KCs: a global
order pi, each KC gets 1-3 parents among KCs earlier in pi, strengths U(0.3, 1). Conditions: aligned (pi = order of
the median first-attempt position in the log) and shuffled (pi random). Correctness: learner ability theta ~ N(0, 1);
on an attempt at k with unmastered-prerequisite penalty pen = sum of w_p over unmastered parents,
P(correct) = sigmoid(theta + 2 m_k - 1 - 1.5 pen); after the attempt an unmastered k becomes mastered with
probability 0.35 exp(-pen). Truth: strongest product of DAG strengths over paths. Seeds 0-4 per condition and log:
20 worlds, both constructions, both halves, both defaults (160 selections). Outcomes: switches, not better on the
truth, mean gain and regret, as in docs/v35_analysis_plan.md.

## Decision rule (fixed now)

Among R_cov, R_sat and R_pres, the recommended configuration is the rule with the lowest mean regret over the
semi-synthetic worlds among those that (i) switch to a candidate not better on the truth in at most 10% of
semi-synthetic selections and (ii) harm held-out beta on at most one of the fresh real graphs. If no rule qualifies,
the paper recommends keeping the declared default and reports the three rules as diagnostics. The co-practice ->
answer-preservation link of release 24.0.0 is dropped either way; whichever rule is recommended is applied to every
graph.
