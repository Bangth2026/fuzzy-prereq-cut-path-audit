#!/usr/bin/env python3
"""Release 18.0.0, Section A of docs/v30_analysis_plan.md: selection-level error of every selector in the coverage
study with Clopper-Pearson intervals, per construction and pooled. Writes results/v30/calibration.json."""
import glob, json, collections
from scipy.stats import beta as B
SEL = ["argmax", "stability", "one_se", "sign_holm", "cert_bonf", "cert_stepdown", "stepm"]
def cp(k, n):
    lo = 0.0 if k == 0 else B.ppf(0.025, k, n - k + 1); hi = 1.0 if k == n else B.ppf(0.975, k + 1, n - k)
    return [round(float(lo), 4), round(float(hi), 4)]
acc = collections.defaultdict(lambda: [0, 0, 0, 0]); skipped = []
for f in sorted(glob.glob("results/v24/coverage/*.json")):
    r = json.load(open(f)); N = r["N"]
    for con, c in r["constructions"].items():
        if "folds" not in c:
            skipped.append({"file": f.split("/")[-1], "construction": con, "reason": "fewer than 50 defined pairs", "defined": c.get("insufficient")}); continue
        for fo in c["folds"]:
            for dn in ("graded", "crisp"):
                for m in SEL:
                    s = fo["selectors"][f"learner_concept|{dn}|{m}"]
                    for key in (f"{N}|{con}|{m}", f"{N}|pooled|{m}"):
                        a = acc[key]; a[0] += 1; a[1] += int(s["switched"])
                        a[2] += int(s["switched"] and s["gain_same"] <= 0); a[3] += int(s["switched"] and s["gain_true"] < 0)
out = {"skipped": skipped, "cells": {}}
for k, (n, sw, hc, ht) in sorted(acc.items()):
    out["cells"][k] = {"selections": n, "switches": sw, "harm_criterion": hc, "harm_criterion_ci": cp(hc, n), "harm_true": ht, "harm_true_ci": cp(ht, n)}
json.dump(out, open("results/v30/calibration.json", "w"), indent=1)
for k, v in out["cells"].items():
    if "pooled" in k or "cert" in k or "stepm" in k: print(k, v)
print(skipped)
