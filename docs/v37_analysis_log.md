# Analysis log, release 25.0.0

Written while the analyses of docs/v37_analysis_plan.md (commit c808a22) ran, 2 December 2026.

* Data downloaded after the plan was committed: KDD Cup 2010 Bridge to Algebra 2006-07 and Algebra 2008-09, MatMat
  2016-10, EdNet KT1 and EdNet-Contents (base.ustc.edu.cn). After restriction to the 400 most frequent KCs and
  preprocessing: Bridge 1,125 learners; Algebra 3,133; MatMat 7,030 (316-400 KCs in the graphs); EdNet sample 22,329
  learners, 142 tags (the sample has fewer than 400 tags).
* Deviation (computing time), recorded before the real-log run: the AUC criterion uses at most 3,000 learners of the
  evaluation half, selected by hash (scripts/v37_real.py).
* Semi-synthetic run: the first run with two worker processes lost eight Algebra worlds (workers died, the pool hung);
  they were rerun with one process and unchanged code. No world was dropped.

## Decision rule of the plan

No rule qualified. Semi-synthetic worlds (160 selections): share of switches not better on the truth 0.40 (stage 1),
0.26 (stage 1 with saturation check), 0.45 (answer preservation), all above 0.10. Fresh real graphs, harm on held-out
beta in both halves: stage 1 and stage 1 with saturation check on MatMat and EdNet co-practice; answer preservation on
none. By the rule fixed in the plan the recommended configuration is the declared default, and the three rules are
reported as diagnostics.

## Other results as they came out

* Semi-synthetic worlds: mean regret of the declared defaults 0.048; stage 1 0.045, with saturation check 0.043, answer
  preservation 0.047, StepM 0.050, argmax 0.050. Stage 1 helped in the aligned Algebra worlds (+0.019) and hurt in the
  shuffled ones (-0.004); in EdNet worlds all rules were near zero or negative.
* True optimum in the semi-synthetic worlds: low thresholds on transition graphs (0 to 0.2 in 19 of 20) and spread
  over 0 to 0.6 on co-practice graphs; coverage at 0.6 below 0.05 on transition graphs and 0.3 to 1.0 on co-practice
  graphs, as on the real logs and unlike the stylised simulator.
* Fresh real graphs: stage 1 kept the unpruned threshold on all four transition graphs; answer preservation lowered
  held-out beta on none of the eight graphs and AUC on none; no rule lowered AUC in both halves except argmax and the
  reach target on beta pairs.
