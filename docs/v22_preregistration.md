# Release 8.0.0: analysis plan fixed before the new analyses were run

Committed on 30 November 2026, before any script of `scripts/v22_*.py` was run on real data. The
commit time of this file is the record. Every constant below is fixed here; a change made after a
result was seen is listed at the end of this file under "Deviations", with its reason.

The plan answers the first review of the IPM manuscript (comments M1 to M9). It adds two selection
procedures that need no expert criterion to choose a representation, or that abstain to a declared
default when the evidence does not separate the candidates, and it tests them on data that were not
used to design them.

## A. Splits

* Learners are split 70 / 10 / 20 into train / validation / test by the hash of the learner id used
  since release 4 (`scripts/heldout_transitions.py`, `split_id`). Graphs are built on training learners.
* Junyi crowd pairs: the 1,954 annotated pairs are never used by the behavioural selection (E1). They are
  used only to evaluate its choice.

## B. E1. Behavioural cross-validation (label-free selection)

* Graphs: the eleven graphs with raw logs in the held-out study (ASSISTments 2009 item co-practice,
  2009 KC co-practice and transition, 2015 KC co-practice and transition, 2017 item co-practice and
  transition, 2017 KC co-practice and transition, Junyi co-practice and transition). Constructions and
  their settings as in the manuscript (support 20, horizon 10), built with tau_E = 0 and then cut.
* Behavioural prerequisite score on a set L of learners, for an ordered pair (a, b):
  f_u(x) time of the first response of u on x, y_u(x) its correctness, m_u(x) time of the first correct
  response, ybar_u the mean of y_u over the KCs u responded to, z_u(b) = y_u(b) - ybar_u.
  P = {u in L: m_u(a) < f_u(b)}, N = {u in L: u has no response on a before f_u(b)};
  beta_L(a, b) = mean_{P} z_u(b) - mean_{N} z_u(b), defined when |P| >= 30 and |N| >= 30.
* Pair set: ordered pairs of distinct graph nodes on which beta is defined, at most 20,000 drawn with
  seed 2026; computed separately on validation and on test learners.
* Candidates: tau_E in {0, 0.05, 0.1, 0.2, 0.3} x score in {direct link, hop distance, product best path,
  max-min, hop-penalised lambda in {0.1, 0.3, 0.5, 0.7}}: 40 candidates. Unreachable pairs score below all
  reachable ones; pairs whose nodes are absent from a cut graph count as unreachable.
* Quality: Spearman rho between the score of (a, b) and beta(a, b).
* Selectors: argmax on validation (BCV); certified selection (E2) against the crisp default
  (tau_E = 0.2, hop distance).
* Read: test rho of each choice, of the default and of the best candidate on test (regret); on Junyi in
  addition rho with the crowd scores (1,954 pairs) and nDCG@3 of prerequisite recommendation (351
  targets) for the representation chosen without them.

## C. E2. Certified selection with abstention

* Input: candidate scores on a selection set with a cluster structure (KCs or learners), a declared
  default d, level alpha = 0.05, B = 1,000 cluster-bootstrap resamples.
* Rule: c* = argmax of the selection-set quality. Switch to c* only if the one-sided lower (1 - alpha/K)
  bootstrap bound of Q(c*) - Q(d) is above 0, with K the number of candidates; otherwise keep d.
* Applied to: E1 (clusters: KCs); prerequisite recommendation on Junyi (clusters: targets, 200 halvings,
  defaults: crisp default and graded unpruned); next-concept recommendation (clusters: validation
  learners); Wikispeedia (E10).
* Read: held-out quality, regret, and the harmful-switch rate (share of selections whose held-out
  quality is below that of the default by more than 0.001).

## D. Next-concept recommendation (M2)

* The eleven graphs and candidates of release 6.1.0, plus a bigram of training transitions.
* Absolute test MRR of every candidate, of the bigram and of every policy; regret with 95% bootstrap
  intervals over test learners (1,000 resamples, paired); both tie rules (expected reciprocal rank over
  tied positions, which is the random tie-break; reciprocal of the average tied rank).

## E. Cut audit against simple rules (M6)

* Graphs: the ten graphs with an informative grouping; cuts q in {0.25, 0.50, 0.75}; 20 Leiden seeds.
* Rules: (a) never cut; (b) lower-quartile cut on dense graphs (reciprocity >= 0.5), never on sparse ones;
  (c) the audit's robust decision (Algorithm 1 with kappa0 = 2) as reported; (d) disparity filter
  (Serrano et al., 2009) and (e) noise-corrected backbone (Coscia & Neffke, 2017), each at the density of
  the q-cut, as alternative cuts.
* Loss: ARI with the grouping at least 0.02 below the reference with a 95% seed interval excluding 0,
  against the support partition and against the graded partition. Read: balanced accuracy of (a), (b), (c).
* Semi-synthetic: rules (a) and (b) on the stored per-cut true losses of release 5.2.0 (192 graphs).

## F. kappa (M7)

* Share of decisions whose kappa* >= kappa for kappa in [1, 20], by construction, on the 69 real cuts and
  on the semi-synthetic cuts (stored kappa*). Bisection tolerance and vertex-versus-refined agreement read
  from the stored search output.

## G. Decomposition (M9)

* Nulls: global, row (keeps out-strengths), column (keeps in-strengths). Components under both orders
  (global -> row and global -> column) and their Shapley average over the two refinements. Draws: 200 for
  edges and paths, 50 for partitions (best of three Leiden seeds per draw). Monte Carlo standard errors for
  every null term.
* Graphs: Junyi transition and co-practice (edge, path), the ten graphs with a grouping (partition).

## H. Grouping objective (M8)

* Leiden with the constant Potts model at resolution equal to the graph's link density, and Infomap
  (two-level, directed, 10 trials), on the graded graph and on its support, for the ten graphs with a
  grouping. Read: partition value (ARI difference) under each objective.
* EdNet co-practice: the share of tag pairs that appear in a common question bundle; Spearman of mu with
  that share; partition value after removing every link between tags that share a bundle.

## I. Junyi criterion (M4)

* Reliability of the crowd prerequisite score from the per-rater ratings: one-way ICC(1) and ICC(1,k) for
  unequal k, and split-half reliability (raters of a pair split at random, Spearman-Brown, 200 splits);
  implied ceiling sqrt(reliability).
* Platform sequencing: the transition graph rebuilt without suggested attempts at tau_E in
  {0, 0.05, 0.1, 0.2, 0.3}; Table 3 and prerequisite recommendation (Table 8a) repeated on it.

## J. E10. A non-educational log with external tasks (scope)

* Wikispeedia (West & Leskovec, 2012; SNAP): finished and unfinished navigation games. Player = hashed IP.
  Players are split 70 / 10 / 20 by the same hash rule. Backtracking clicks are removed: a move is a click
  from the current article to a new one.
* Construction: the transition construction, minimum support = the smallest value in {5, 10, 20} for
  which the training graph has at least 500 nodes (decided on the training graph alone), tau_E grid as in E1.
* Tasks on test players: (i) next-click recommendation, MRR, with the bigram as reference; (ii) path level:
  for every article x on a finished test path with target t, the remaining number of human clicks from x to t;
  criterion: the mean over occurrences of (x, t), on pairs with at least 3 occurrences; quality: Spearman of
  the score of (x, t) with minus that mean; (iii) the players' difficulty rating of finished games (1 to 5)
  against the score of (source, target); (iv) partition: ARI with the top-level category.
* Selection: argmax on validation players and certified selection against (tau_E = 0.2, hop).

## Deviations

1. E1, decided after counting defined pairs and before any quality value was computed (30 November
   2026): on the ASSISTments 2009 KC graph the validation learners (10%) define beta on only 24 pairs at
   the minimum group size of 30. E1 therefore cross-fits over the 30% held-out learners (validation and
   test pooled), split into two halves by a second hash (md5 of "h2" + learner id): select on one half,
   evaluate on the other, and swap; reported per fold and as the mean of the two folds. The graph is still
   built on the 70% training learners only. The minimum group size stays 30.
2. Certified selection: the one-sided bound is the normal bound est - z_{1-alpha/K} sd_boot, with the
   standard deviation taken over the cluster-bootstrap replicates; with K = 40 candidates a percentile at
   alpha/K = 0.00125 is not estimable from 1,000 replicates. Decided before any selection was run.
3. E1, decided when the first graph (ASSISTments 2009 item co-practice) defined beta on no pair, before any
   quality value existed: a graph is reported as insufficient for E1 when either half defines beta on fewer
   than 50 pairs (three item-level graphs: ASSISTments 2009 item co-practice, 2017 item co-practice and
   transition).
4. E10: the Wikispeedia construction counts clicks within a game, so the learner filter of the
   manuscript (at least 15 interactions) does not apply; every game is kept.
5. Section D, decided after the first run: the first run chose the selection, Algorithm 2 and certified
   policies on validation MRR under the random tie rule and evaluated them under both rules. A policy has to
   be chosen under the rule on which it is evaluated, so every policy is now chosen on validation learners
   under the same tie rule as its test evaluation. Under the random tie rule the two runs agree (the output of the first run is kept as
   results/v22/nextconcept_firstrun.json); the change affects only the average-rank columns.

