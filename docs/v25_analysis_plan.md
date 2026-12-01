# Release 11.0.0: dated analysis plan for an information-retrieval task with relevance judgements

Committed on 1 December 2026 before `scripts/v25_movielens.py` was run. It answers comment M8 of the review of the
V3 manuscript: one task in which selection without labels is evaluated against real relevance judgements.
MovieLens-1M (GroupLens; ml-1m.zip, MD5 c4d9eecfca2ab87c1945afe126590906) had not been analysed by the author before.

## Data and graph
Ratings (user, movie, rating 1-5, timestamp). A user's sequence is ordered by timestamp, ties by file order.
Users split by the same hash rule as the learner logs: 70% build the graph, the other 30% are held out and split into
two halves by the second hash. The transition construction of the paper (minimum support 20) is applied to the movie
sequences of the training users. Correctness is not used by this construction. The 40 candidate representations and
the two defaults (graded: tau_E = 0, product; crisp: tau_E = 0.2, hop) are those of the paper.

## Task: item-to-item recommendation from a user's recent history
For a held-out user, seeds S = the last 20 movies of the first half of the user's timeline; targets L = the first 100
movies of the second half; negatives = 100 movies the user never rated, drawn uniformly with a seed derived from the user
identifier. A candidate representation scores a movie m by max over s in S of its path score from s to m.
- Label-free proxy (held-out interactions only): per-user AUC of the score for L against the negatives (ties count 1/2).
- Relevance judgements (explicit ratings): per-user nDCG@10 of the ranking of L and the negatives by the score, with gain
  2^r - 1 for a movie rated r and 0 for negatives; ties broken by a seeded random order.
Users with fewer than 10 movies in either half are skipped.

## Selection and evaluation
Selection on one half of the held-out users with the proxy (mean over users), user bootstrap (B = 1,000) and the seven
selectors of release 10.0.0 against both defaults; evaluation on the other half with the relevance judgements (and the
proxy), both folds. Harm: evaluation-half nDCG@10 below the default's by more than 0.001, and by more than one standard
error over users. Agreement of proxy and judgement quality over the 40 candidates (Spearman), with a percentile interval
from a paired user bootstrap. Reported also: the best of the 40 on the judgements and the regret of every choice.

## Deviations
(none at the time of commit)
