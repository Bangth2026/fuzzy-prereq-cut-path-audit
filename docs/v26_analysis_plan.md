# Release 12.0.0: dated analysis plan for the fifth revision

Committed on 1 December 2026 before any `scripts/v26_*.py` script was run. It answers the review of the V5 manuscript.
Known when it was written: every result up to release 11.0.0, including the MovieLens-1M result of release 11.0.0
(every selector chose tau_E = 0 with lambda = 0.7; +0.020 and +0.022 nDCG@10 over the graded default).

## A. MovieLens-1M metrics that do not share the proxy's construction (review M1)
Same split, graph, seeds, targets and candidates as release 11.0.0. Graph nodes only: movies outside the graph are
dropped from seeds and targets (reported: counts). Proxies: (P1) AUC of targets against the 100 sampled negatives
(release 11.0.0); (P2) AUC of targets against every graph movie the user never rated. Judgements: (J1) nDCG@10 over
targets and sampled negatives (release 11.0.0); (J2) nDCG@10 within the targets only, gain 2^r - 1; (J3) Kendall tau-b
between score and rating within the targets; (J4) nDCG@10 of the full ranking of targets and every unrated graph movie,
gain 2^r - 1 for r >= 3 and 0 for r <= 2. Selection on P2 (main) and P1, seven selectors, both defaults, evaluation on
J2-J4 with harm at 0.001 and one SE. Ordering of the 40 candidates under P1 against P2 and J1 against J4 (Spearman).
(c) Rating order: the graph rebuilt after dropping every rating entered in the same second as the user's previous
rating, and E5 repeated. (Q4) Small selection samples: 200 random draws of 50 users from the selection half; on each,
argmax and the certified selectors choose with a user bootstrap (B = 500) against the graded default; the choice is
judged on J2 over the full evaluation half; harmful switches counted per selector.

## B. Junyi transition, pairs with and without reversed beta (review M2)
Same halves and pair samples. On the evaluation half: Q of every candidate on (i) pairs with reversed beta defined and
(ii) the other pairs. BCV (learner-and-concept bootstrap, seven selectors, both defaults) restricted to subset (i) of the
selection half. Also: rank correlation of the 40 candidates' nDCG@3 in prerequisite recommendation between the graph
from all learners and the graph from training learners.

## C. Violation shares per selection (review M3)
From results/v24/coverage: the per-selection share of the 40 candidates whose bound exceeds the population gain on the
same pairs; mean, median, 90th and 99th percentiles and maximum, per learner count and bootstrap.

## D. Learner blocks (review minor 3)
ASSISTments 2009 (both graphs) and ASSISTments 2012 transition: the learner-and-concept bootstrap with 200 hash blocks
against one block per learner; per-candidate standard deviations of the gain and the choices of the certified selectors.

## Deviations
(none at the time of commit)

1. Section D, decided before the script was run (1 December 2026): one block per learner on ASSISTments 2012 transition
   (20,000 pairs x about 3,000 learners per half, six arrays) exceeds the 8 GB of the machine; ASSISTments 2015 transition
   (3,599 held-out learners) is used in its place.
