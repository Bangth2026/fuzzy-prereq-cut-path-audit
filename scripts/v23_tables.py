#!/usr/bin/env python3
"""Release 9.0.0: pooled tables of the coverage study and the real-graph selections (results/v23/tables.json)."""
import glob, json, collections
import numpy as np
from v23_common import SELECTORS
out = {}
# coverage pooled over constructions, by N and default
acc = collections.defaultdict(list)
for f in sorted(glob.glob("results/v23/coverage/*.json")):
    r = json.load(open(f)); N = r["N"]
    for con, c in r["constructions"].items():
        if "folds" not in c:
            continue
        for fo in c["folds"]:
            for dn in ("graded", "crisp"):
                for m in SELECTORS:
                    s = fo["selectors"][f"{dn}|{m}"]
                    acc[(N, dn, m)].append((s["switched"], s["gain_same"], s["gain_pop"], s["gain_true"]))
                    acc[(N, "both", m)].append((s["switched"], s["gain_same"], s["gain_pop"], s["gain_true"]))
cov = {}
for (N, dn, m), v in acc.items():
    a = np.array(v, float); sw = a[:, 0] == 1
    cov[f"{N}|{dn}|{m}"] = {"n": len(a), "switch": float(sw.mean()), "harm_same": float((sw & (a[:, 1] <= 0)).mean()),
                            "harm_pop": float((sw & (a[:, 2] <= 0)).mean()), "harm_true": float((sw & (a[:, 3] < 0)).mean()),
                            "gain_same": float(a[:, 1].mean()), "gain_pop": float(a[:, 2].mean()), "gain_true": float(a[:, 3].mean())}
out["coverage"] = cov
# real graphs, E1
sel = json.load(open("results/v23/selection.json"))
real = collections.defaultdict(lambda: collections.Counter())
gains = collections.defaultdict(list)
for g, v in sel.items():
    for f in v["folds"]:
        for k, s in f["selectors"].items():
            real[k]["folds"] += 1; real[k]["switch"] += s["switched"]; real[k]["harm_0.001"] += s["harm_0.001"]; real[k]["harm_1se"] += s["harm_1se"]
            gains[k].append(s["eval_gain"])
out["e1"] = {k: dict(v, mean_gain=float(np.mean(gains[k]))) for k, v in real.items()}
json.dump(out, open("results/v23/tables.json", "w"), indent=1)
for N in (1000, 3000, 10000):
    print(N, " ".join(f"{m}:{cov[f'{N}|both|{m}']['switch']:.2f}/{cov[f'{N}|both|{m}']['harm_same']:.2f}/{cov[f'{N}|both|{m}']['harm_pop']:.2f}/{cov[f'{N}|both|{m}']['harm_true']:.2f}/{cov[f'{N}|both|{m}']['gain_true']:+.3f}" for m in SELECTORS))
for k, v in sorted(out["e1"].items()):
    print(k, dict(v))
