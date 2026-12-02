#!/usr/bin/env python3
"""Release 22.0.0 (docs/v34_analysis_log.md). Proxy-truth alignment at the level where selection operates, from stored
results only: for every simulated world (results/v24/coverage, 60 worlds) and misspecified world (results/v32/misspec,
100 worlds, plus results/v34/sparse when present) and construction,
(i) Spearman correlation over the 40 candidates between population-beta quality on all pairs (Qpop) and true quality (Qtrue);
(ii) whether the Qpop-best candidate is the Qtrue-best, and whether its true quality is within 0.01 of the best;
(iii) the threshold of the Qtrue-best candidate, and whether it is the largest threshold of the grid.
Writes results/v34/alignment.json."""
import glob, json, collections
import numpy as np
from scipy.stats import spearmanr

acc = collections.defaultdict(list)
for st, pat in (("v24", "results/v24/coverage/*.json"), ("v32", "results/v32/misspec/*.json"), ("v34", "results/v34/sparse/*.json")):
    for f in sorted(glob.glob(pat)):
        r = json.load(open(f)); w = f.split("/")[-1][:-5]
        key = w.split("_")[0][1:] if st == "v24" else "|".join(w.rsplit("_", 2)[:2]).replace("|N", "|")
        for con, c in r["constructions"].items():
            if "Qpop" not in c:
                continue
            n = list(c["Qpop"]); qp = np.array([c["Qpop"][k] for k in n]); qt = np.array([c["Qtrue"][k] for k in n])
            ib, it = int(qp.argmax()), int(qt.argmax())
            acc[(st, key, con)].append({"rho": float(spearmanr(qp, qt).statistic), "same_best": ib == it,
                                        "within_001": bool(qt[it] - qt[ib] <= 0.01), "true_best": n[it],
                                        "true_best_tau": float(n[it].split("|")[0])})
out = {}
for (st, key, con), v in sorted(acc.items()):
    rho = np.array([x["rho"] for x in v]); taus = collections.Counter(str(x["true_best_tau"]) for x in v)
    out[f"{st}|{key}|{con}"] = {"worlds": len(v), "rho_median": float(np.median(rho)), "rho_q25": float(np.percentile(rho, 25)),
                                "rho_q75": float(np.percentile(rho, 75)), "rho_min": float(rho.min()), "rho_max": float(rho.max()),
                                "same_best": sum(x["same_best"] for x in v), "within_001": sum(x["within_001"] for x in v),
                                "true_best_tau": dict(sorted(taus.items())), "per_world": v}
json.dump(out, open("results/v34/alignment.json", "w"), indent=1)
for k, o in out.items():
    print(k, o["worlds"], f"rho {o['rho_median']:.2f} [{o['rho_q25']:.2f}, {o['rho_q75']:.2f}]", "same", o["same_best"], "w.01", o["within_001"], o["true_best_tau"])
