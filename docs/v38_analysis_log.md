# Analysis log, release 26.0.0 (docs/v38_analysis_plan.md)

Written while the analyses ran (3 December 2026).

1. Correction of the third plan. docs/v37_analysis_plan.md described the four added logs as never analysed in this
   project. Bridge to Algebra 2006-07 and EdNet KT1 had been: graphs built from them appear in results/v4 (next-concept
   recommendation with a held-out choice of path operator, at the default threshold) and results/v22 (grouping), and both
   logs are among the ten corpora of the author's knowledge-tracing manuscript (kt-null-graph-controls). Algebra 2008-09
   and MatMat had not been loaded. No analysis changes; the manuscript describes the logs as fresh for threshold selection
   only. Found while checking the reviewer's question about these logs, before any v38 result was looked at.
2. Machine memory (6 GB for all processes). Two world processes and the real-graph run were killed by the out-of-memory
   killer; the scripts are resumable and were restarted with unchanged code, with at most two world processes at a time.
3. Tier-2 worlds on MatMat (decided after the first MatMat world returned "insufficient" for both constructions, before
   any truth result of a MatMat world was computed): MatMat learners attempt each KC about 1.3 times, so under the
   tier-2 correctness model few learners master a before meeting b and beta is defined on about 30 pairs per half,
   below the minimum of 50. The plan's rule reports such a world as insufficient for beta. Because the query criteria
   do not use beta, every world now records the query-criterion rules even when beta is insufficient; the proxy-based
   rules (reach on proxy pairs, argmax, StepM, certified order stage) are then not available. The code change
   (scripts/v38_worlds.py) does not alter worlds where beta is defined; the two worlds computed before the change
   (Algebra aligned seeds 0-3, all with beta defined) were checked against v37 and kept.
4. Speed: split assignment in scripts/v37_loaders.py is computed once per learner instead of once per row (identical
   values); thread pools limited to one thread per process.
