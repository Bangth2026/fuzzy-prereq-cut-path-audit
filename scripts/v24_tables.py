#!/usr/bin/env python3
"""Release 10.0.0: pooled tables of the coverage rerun and the real-graph selections (results/v24/tables.json)."""
import glob, json, collections
import numpy as np
from v24_common import SELECTORS
acc = collections.defaultdict(list); viol = collections.defaultdict(list); fc = collections.defaultdict(lambda: [0, 0])
for f in sorted(glob.glob("results/v24/coverage/*.json")):
    r = json.load(open(f)); N = r["N"]
    for con, c in r["constructions"].items():
        if "folds" not in c:
            continue
        for fo in c["folds"]:
            for bs in ("concept", "learner_concept"):
                for dn in ("graded", "crisp"):
                    key = f"{bs}|{dn}"
                    viol[(N, bs)].append(fo["per_candidate_violation_same"][key])
                    fc[(N, bs)][0] += fo["false_certification_same"][key]["certified"]; fc[(N, bs)][1] += fo["false_certification_same"][key]["non_improving"]
                    for m in SELECTORS:
                        s = fo["selectors"][f"{bs}|{dn}|{m}"]
                        acc[(N, bs, m)].append((s["switched"], s["gain_same"], s["gain_pop"], s["gain_true"]))
cov = {}
for (N, bs, m), v in acc.items():
    a = np.array(v, float); sw = a[:, 0] == 1; ns = sw.sum()
    hs = (sw & (a[:, 1] <= 0)); ht = (sw & (a[:, 3] < 0))
    cov[f"{N}|{bs}|{m}"] = {"n": len(a), "switch": float(sw.mean()), "harm_same": float(hs.mean()), "harm_pop": float((sw & (a[:, 2] <= 0)).mean()),
                            "harm_true": float(ht.mean()), "harm_same_given_switch": (float(hs.sum() / ns) if ns else None),
                            "harm_true_given_switch": (float(ht.sum() / ns) if ns else None), "n_switch": int(ns),
                            "gain_same": float(a[:, 1].mean()), "gain_true": float(a[:, 3].mean())}
out = {"coverage": cov, "violation": {f"{N}|{bs}": [float(np.mean(v)), float(np.max(v))] for (N, bs), v in viol.items()},
       "false_cert_same": {f"{N}|{bs}": v for (N, bs), v in fc.items()}}
json.dump(out, open("results/v24/tables.json", "w"), indent=1)
for N in (1000, 3000, 10000):
    for bs in ("concept", "learner_concept"):
        print(N, bs, out["violation"][f"{N}|{bs}"], out["false_cert_same"][f"{N}|{bs}"])
        for m in SELECTORS:
            c = cov[f"{N}|{bs}|{m}"]
            print("   ", m, c["n"], round(c["switch"], 3), round(c["harm_same"], 3), round(c["harm_true"], 3), c["harm_same_given_switch"] and round(c["harm_same_given_switch"], 3), c["harm_true_given_switch"] and round(c["harm_true_given_switch"], 3), round(c["gain_true"], 4))
