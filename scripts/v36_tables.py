#!/usr/bin/env python3
"""Release 24.0.0. Summaries of results/v36 (fresh seeds) for docs/v36_analysis_plan.md: per cell and rule, switches,
switches not better on the truth (Clopper-Pearson), mean gain and regret on the truth; check of the preservation bound
on the other half; decision rule. Real logs: results/v36/real.json. Writes results/v36/tables.json."""
import glob, json, collections, os
import numpy as np
from scipy.stats import beta as Bd

def cp(k, n):
    return [0.0 if k == 0 else float(Bd.ppf(0.025, k, n - k + 1)), 1.0 if k == n else float(Bd.ppf(0.975, k + 1, n - k))]

RULES = ["reach_beta95", "stage1", "stage1_sat", "preserve05", "preserve10", "preserve25", "argmax", "cert_stepdown", "stepm", "two_stage"]
acc = collections.defaultdict(lambda: collections.defaultdict(list)); chk = collections.Counter(); taus = collections.defaultdict(collections.Counter)
for f in sorted(glob.glob("results/v36/sim/*.json")):
    r = json.load(open(f)); cell = f"{r['condition']}|{r['N']}"
    for con, c in r["constructions"].items():
        if "folds" not in c:
            continue
        best = max(c["Qtrue"].values())
        for k, fo in enumerate(c["folds"]):
            o = c["folds"][1 - k]
            ts = fo["preservation"]["0.1"]["tau_star"]["0.95"]
            chk["folds"] += 1; chk["below"] += int(o["preservation"]["0.1"]["coverage"][str(ts)] < 0.95)
            taus[f"{cell}|{con}"][str(ts)] += 1
            for dn, dv in (("graded", "0.0|product"), ("crisp", "0.2|hop")):
                acc[cell]["default"].append((False, 0.0, best - c["Qtrue"][dv], con))
                for m in RULES:
                    ch = fo["selectors"][f"{dn}|{m}"]["choice"]; g = c["Qtrue"][ch] - c["Qtrue"][dv]
                    acc[cell][m].append((ch != dv, g, best - c["Qtrue"][ch], con))
out = {"check_preserve10": dict(chk), "tau_preserve10": {k: dict(v) for k, v in taus.items()}, "cells": {}}
for cell, d in sorted(acc.items()):
    o = {}
    for m, rows in d.items():
        a = np.array([(sw, g, rg) for sw, g, rg, _ in rows], float); n = len(a); nb = int(((a[:, 0] == 1) & (a[:, 1] <= 0)).sum())
        o[m] = {"n": n, "switches": int(a[:, 0].sum()), "not_better_true": nb, "ci": cp(nb, n), "gain": float(a[:, 1].mean()), "regret": float(a[:, 2].mean()),
                "gain_tr": float(np.mean([g for sw, g, rg, cn in rows if cn == "transition"])), "gain_co": float(np.mean([g for sw, g, rg, cn in rows if cn == "copractice"]))}
    out["cells"][cell] = o
if os.path.exists("results/v36/real.json"):
    R = json.load(open("results/v36/real.json")); real = {}
    for tag, r in R.items():
        if r.get("insufficient"):
            continue
        real[tag] = {"halves": [{"tau_pres": {e: h["preservation"][e]["tau_star"]["0.95"] for e in h["preservation"]}, "tau_cov": h["coverage"]["tau_star"],
                                 "lower_pres10": h["preservation"]["0.1"]["lower"],
                                 "selectors": {k: {kk: v[kk] for kk in ("choice", "eval_gain", "crowd_gain") if kk in v} for k, v in h["selectors"].items()}} for h in r["halves"]]}
    out["real"] = real
    co = [t for t in real if "copractice" in t]
    def lowered(m):
        return [t for t in co if all(h["selectors"][f"graded|{m}"]["eval_gain"] < -0.001 for h in real[t]["halves"])]
    out["decision_real"] = {"stage1": lowered("stage1_0.95"), "preserve10": lowered("preserve10")}
C = out["cells"]
dec = {"1_regret": {cell: [C[cell]["preserve10"]["regret"], C[cell]["stage1"]["regret"]] for cell in C if cell.startswith("none|")},
       "2_weaklink": {cell: [C[cell]["preserve10"]["not_better_true"], C[cell]["stage1"]["not_better_true"]] for cell in C if cell.startswith("weaklink|")}}
dec["1_ok"] = all(p <= s + 0.005 for p, s in dec["1_regret"].values()); dec["2_ok"] = all(p < s for p, s in dec["2_weaklink"].values())
if "decision_real" in out:
    dec["3_ok"] = len(out["decision_real"]["preserve10"]) < len(out["decision_real"]["stage1"])
out["decision"] = dec
json.dump(out, open("results/v36/tables.json", "w"), indent=1)
print(json.dumps(dec)); print(out.get("decision_real")); print(out["check_preserve10"])
for cell, o in C.items():
    print(cell, " ".join(f"{m}:{o[m]['switches']}/{o[m]['not_better_true']}/{o[m]['gain']:+.3f}/{o[m]['regret']:.3f}" for m in ["default", "stage1", "stage1_sat", "preserve10", "preserve05", "preserve25", "reach_beta95", "stepm", "two_stage", "argmax"]))
