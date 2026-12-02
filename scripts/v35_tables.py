#!/usr/bin/env python3
"""Release 23.0.0. Tables of the manuscript from results/v35 (sim, real). Adds the post-hoc saturation check
(docs/v35_analysis_log.md): when the lower coverage bound at the largest threshold of the grid is at least the target,
coverage does not discriminate between thresholds and the declared default is kept. Writes results/v35/tables.json
and results/v35/tables.md."""
import glob, json, collections
import numpy as np
from scipy.stats import beta as Bd

def cp(k, n):
    return (0.0 if k == 0 else Bd.ppf(0.025, k, n - k + 1), 1.0 if k == n else Bd.ppf(0.975, k + 1, n - k))

RULES = ["reach_beta95", "stage1", "stage1_sat", "argmax", "cert_stepdown", "stepm", "two_stage"]
acc = collections.defaultdict(lambda: collections.defaultdict(list)); s2 = collections.Counter(); s1chk = collections.Counter()
for f in sorted(glob.glob("results/v35/sim/*.json")):
    r = json.load(open(f)); cell = (r["condition"], r["N"])
    for con, c in r["constructions"].items():
        if "folds" not in c:
            continue
        best = max(c["Qtrue"].values())
        for k, fo in enumerate(c["folds"]):
            sat = fo["coverage"]["lower"]["0.6"] >= 0.95
            s1chk["folds"] += 1; s1chk["below"] += int(c["folds"][1 - k]["coverage"]["coverage"][str(fo["coverage"]["tau_star"]["0.95"])] < 0.95)
            for dn, dv in (("graded", "0.0|product"), ("crisp", "0.2|hop")):
                for m in RULES:
                    if m == "stage1_sat":
                        x = fo["selectors"][f"{dn}|stage1"]; ch = dv if sat else x["choice"]
                    else:
                        x = fo["selectors"][f"{dn}|{m}"]; ch = x["choice"]
                    g = c["Qtrue"][ch] - c["Qtrue"][dv]
                    acc[cell][m].append((ch != dv, g, best - c["Qtrue"][ch], con))
                acc[cell]["default"].append((False, 0.0, best - c["Qtrue"][dv], con))
                t = fo["selectors"][f"{dn}|two_stage"]
                if t["choice"] != t["stage2"]["anchor"]:
                    s2["switches"] += 1; s2["not_better"] += int(t["gain_order_pop_vs_anchor"] <= 0)
                s2["selections"] += 1
out = {"stage2": dict(s2), "stage1_check": dict(s1chk), "cells": {}}
for cell, d in sorted(acc.items()):
    o = {}
    for m, rows in d.items():
        a = np.array([(sw, g, rg) for sw, g, rg, _ in rows], float); n = len(a)
        nb = int(((a[:, 0] == 1) & (a[:, 1] <= 0)).sum()); lo, hi = cp(nb, n)
        o[m] = {"n": n, "switches": int(a[:, 0].sum()), "not_better_true": nb, "ci": [lo, hi], "gain": float(a[:, 1].mean()),
                "regret": float(a[:, 2].mean()),
                "gain_tr": float(np.mean([g for sw, g, rg, cn in rows if cn == "transition"])),
                "gain_co": float(np.mean([g for sw, g, rg, cn in rows if cn == "copractice"]))}
    out["cells"][f"{cell[0]}|{cell[1]}"] = o
# real
R = json.load(open("results/v35/real.json")); real = {}
for tag, r in R.items():
    if r.get("insufficient"):
        continue
    hs = []
    for h in r["halves"]:
        sat = h["coverage"]["lower"]["0.6"] >= 0.95; s = h["selectors"]
        e = {"tau_star": h["coverage"]["tau_star"], "tau_beta": h["tau_beta95"], "saturated": sat, "lower_06": h["coverage"]["lower"]["0.6"]}
        for dn, dv in (("graded", "0.0|product"), ("crisp", "0.2|hop")):
            for m in ("reach_beta95", "stage1_0.95", "stage1_0.9", "argmax", "stepm", "two_stage", "reach_crowd95"):
                if f"{dn}|{m}" in s:
                    e[f"{dn}|{m}"] = s[f"{dn}|{m}"]
            x = s[f"{dn}|stage1_0.95"]
            e[f"{dn}|stage1_sat"] = {"choice": dv if sat else x["choice"], "eval_gain": 0.0 if sat else x["eval_gain"],
                                     **({"crowd_gain": 0.0 if sat else x["crowd_gain"]} if "crowd_gain" in x else {})}
        hs.append(e)
    real[tag] = {"halves": hs, **({"tau_crowd95": r["tau_crowd95"]} if "tau_crowd95" in r else {})}
out["real"] = real
json.dump(out, open("results/v35/tables.json", "w"), indent=1)
print(out["stage2"], out["stage1_check"])
for cell, o in out["cells"].items():
    print(cell, " ".join(f"{m}:{o[m]['switches']}/{o[m]['not_better_true']}/{o[m]['gain']:+.3f}/{o[m]['regret']:.3f}" for m in ["default"] + RULES))
