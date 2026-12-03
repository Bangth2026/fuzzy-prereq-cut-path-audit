# Analysis plan, release 28.0.0: calibrated failure rates and a non-degenerate StARS

Committed before any of the analyses below was run. Date: 3 December 2026 (Asia/Ho_Chi_Minh).
Known when it was written: every result up to release 27.0.0 (docs/v39_analysis_log.md), in particular that both
generators fail 73-91% of first attempts against 16-43% in the real logs, and that StARS with instability averaged
over all ordered pairs kept the densest graph on most graphs.

## A. Generators calibrated to the real first-attempt failure rate

The tier-2 logistic model gets an intercept shift c: P(correct) = sigmoid(theta + 2 m - 1 - 1.5 pen + c); everything
else is unchanged. For each world, c is found by bisection on [-3, 8] (20 steps, the world's own random streams) so
that the share of failed first attempts equals the real log's (Algebra 2008-09 0.272, EdNet 0.429, MatMat 0.156).
Worlds: the three logs, aligned and shuffled, seeds 0-7 (48 worlds), random streams of release 26.0.0.
Stylised counterpart: cell C1 (stylised sequences, the simulator's community DAG, 120 concepts) with c calibrated to
0.29, the mean of the three real rates (seeds 20-29, 10 worlds); and C0 is unchanged (the stylised simulator's own
correctness cannot be shifted without changing its learning dynamics).
Outcomes: coverage and answer preservation gains on the Spearman truth, default regret, world-level intervals.
Reading fixed now: the conclusion "stylised success does not carry over to real sequences" survives calibration if
the calibrated tier-2 gain of coverage has a 90% interval inside +/- 0.02 and the calibrated stylised gain has a 95%
interval above the calibrated tier-2 gain's upper bound.

## B. StARS with instability over observed links

Instability is averaged only over the ordered pairs that carry a link in at least one subsample graph (the normalisation
of Liu et al. restricted to candidate edges), threshold 0.05 as before; otherwise as in release 27.0.0. Worlds: C0
seeds 20-29 and tier-2 worlds of the three logs, both conditions, seeds 0-3 (24). Reported beside the planned
normalisation; the planned version stays the comparator of record.

## Deviations

Any change after a run starts is logged in docs/v40_analysis_log.md.
