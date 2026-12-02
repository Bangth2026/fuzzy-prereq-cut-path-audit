#!/usr/bin/env python3
"""Release 20.0.0 (docs/v32_analysis_log.md, item C). Table of results/v32/decomp.json over the twelve graphs:
coverage of the beta pairs at each threshold, correlation of Q with coverage over the 40 candidates, the threshold kept
by the reach-target baseline (95%) and BCV's choices, with their evaluation-half correlation with beta.
Writes results/v32/decomp_summary.json."""
import json
D = json.load(open("results/v32/decomp.json"))
ORDER = ["junyi_transition", "junyi_copractice", "eedi12_transition", "eedi12_copractice", "assist2012_transition", "assist2012_copractice",
         "2017_kc_copractice", "2017_kc_transition", "2015_kc_copractice", "2015_kc_transition", "2009_kc_copractice", "2009_kc_transition"]
out = {}
for g in ORDER:
    r = D[g]; rows = []
    for h in r["halves"]:
        rt = h["reach_target"]["0.95|product"]
        rows.append({"coverage": h["reach_coverage"], "Q_vs_coverage": h["Q_vs_coverage"], "reach_tau": rt["tau"],
                     "reach_eval_q": rt["eval_q"], "bcv": h["bcv"], "bcv_eval_q": h["bcv_eval_q"],
                     "graded_eval_q": None})
    out[g] = rows
    print(g, [(x["reach_tau"], round(x["reach_eval_q"], 3), x["bcv"]["argmax"], round(x["bcv_eval_q"]["argmax"], 3), x["bcv"]["stepm_graded"], round(x["bcv_eval_q"]["stepm_graded"], 3), None if x["Q_vs_coverage"] is None else round(x["Q_vs_coverage"], 2)) for x in rows])
json.dump(out, open("results/v32/decomp_summary.json", "w"), indent=1)
