#!/usr/bin/env python3
"""Release 28.0.0 (docs/v40_analysis_plan.md): summaries with world-level bootstrap intervals -> results/v40/tables.json."""
import glob, json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from v39_tables import gains, cell, world_regret, ci

W = "results/v40/worlds"
load = lambda pat: [json.load(open(p)) for p in sorted(glob.glob(f"{W}/{pat}"))]
T = {"A": {}, "B": {}}
A = load("A_*")
groups = {"stylised_C1cal": [r for r in A if r["cell"] == "C1cal"],
          "tier2cal_all": [r for r in A if r["cell"] == "T2cal"],
          "tier2cal_aligned": [r for r in A if r["cell"] == "T2cal" and r["condition"] == "aligned"],
          "tier2cal_shuffled": [r for r in A if r["cell"] == "T2cal" and r["condition"] == "shuffled"]}
for lg in ("algebra08", "ednet", "matmat"):
    for c in ("aligned", "shuffled"):
        groups[f"tier2cal|{lg}|{c}"] = [r for r in A if r["cell"] == "T2cal" and r["log"] == lg and r["condition"] == c]
for g, recs in groups.items():
    if not recs:
        continue
    o = {"n": len(recs), "regret": float(np.mean([world_regret(r) for r in recs])),
         "fail_calibrated": float(np.mean([r["calibration"]["fail_calibrated"] for r in recs])),
         "fail_uncalibrated": float(np.mean([r["calibration"]["fail_uncalibrated"] for r in recs])),
         "c": float(np.mean([r["calibration"]["c"] for r in recs]))}
    for rule in ("stage1", "preserve10"):
        o[rule] = cell(gains(recs, rule=rule))
    o["events_per_learner_median"] = float(np.median([f["events"]["median"] for r in recs for c in r["constructions"].values() for f in c["folds"]]))
    T["A"][g] = o
s1 = T["A"].get("stylised_C1cal", {}).get("stage1"); t2 = T["A"].get("tier2cal_all", {}).get("stage1")
if s1 and t2:
    T["A"]["reading"] = {"tier2_within_0.02_90": bool(t2["ci90"][0] > -0.02 and t2["ci90"][1] < 0.02),
                         "stylised_above_tier2": bool(s1["ci95"][0] > t2["ci95"][1])}
B = load("B_*")
for g, recs in {"stylised_C0": [r for r in B if r["cell"] == "C0"], "tier2_aligned": [r for r in B if r["cell"] == "T2" and r["condition"] == "aligned"],
                "tier2_shuffled": [r for r in B if r["cell"] == "T2" and r["condition"] == "shuffled"]}.items():
    if recs:
        taus = [c["tau"] for r in recs for c in r["constructions"].values()]
        T["B"][g] = {"stars_edges": cell(gains(recs, rule="stars_edges")), "n": len(recs),
                     "tau_counts": {str(t): taus.count(t) for t in sorted(set(taus))}}
os.makedirs("results/v40", exist_ok=True)
json.dump(T, open("results/v40/tables.json", "w"), indent=1)
print(json.dumps(T, indent=1)[:4000])
