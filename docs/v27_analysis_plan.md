# Release 13.0.0: dated analysis plan for the sixth revision

Committed before any of the analyses below was run. Known when it was written: every result of releases 8.0.0 to
12.0.0, in particular Table S15 (on J2 and J3 the best MovieLens candidates are hop distance at tau_E <= 0.1, and the
crisp default 0.2|hop is close to them) and Table S16 (50-user selections against the graded default, B = 500).

## A. Small selection samples against both defaults (review C1c, C1d)
MovieLens-1M, main graph of release 12.0.0. For each fold, 200 draws of 50 users from the selection half; proxy P2;
user bootstrap with B = 1,000 (the value of every other analysis; with B = 500 the sign test with Holm cannot reject).
Every selector of the paper against the graded default (0.0|product) and against the crisp default (0.2|hop). Each
choice is judged on the whole evaluation half by J2 (within-target nDCG@10) and J3 (within-target Kendall tau-b).
A switch is harmful on a judgement if the chosen candidate is lower than the default by more than 0.001.
Reported: switches, harmful switches per judgement, mean gain per judgement, per selector and default.

## B. Same-second bursts kept as unordered sets (review C1b)
MovieLens-1M. Instead of removing ratings entered in the same second as the previous one, the order of the ratings
within each same-second burst of a user is randomised (fixed seeds 0 and 1), so that transitions inside a burst carry
no direction in expectation while the graph keeps its size; transitions between bursts keep the time order. Tasks,
proxy, judgements and selection as in release 12.0.0. Reported: graph size, users with a task, agreement (Spearman over
the 40 candidates) of P2 with J2, J3 and J4 per fold, choices of the selectors and their gains over both defaults.

## C. Learner blocks on ASSISTments 2017 (review C2.6)
The comparison of 200 hash blocks with one block per learner (release 12.0.0, Section D) is repeated on the two
ASSISTments 2017 KC graphs.

## Deviations
(none at the time of commit)
