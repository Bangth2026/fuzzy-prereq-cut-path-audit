#!/usr/bin/env python3
"""Release 12.0.0, Section C of docs/v26_analysis_plan.md: distribution of the per-selection violation share
(share of the 40 candidates whose lower bound exceeds the population gain on the same pairs), from results/v24/coverage.
Unit: one selection = one world x construction x fold x default. Writes results/v26/violation.json."""
import glob, json, collections
import numpy as np
v = collections.defaultdict(list)
for f in sorted(glob.glob("results/v24/coverage/*.json")):
    r = json.load(open(f)); N = r["N"]
    for con, c in r["constructions"].items():
        if "folds" not in c:
            continue
        for fo in c["folds"]:
            for key, x in fo["per_candidate_violation_same"].items():
                bs = key.split("|")[0]; v[(N, bs)].append(x)
out = {}
for (N, bs), x in sorted(v.items()):
    a = np.array(x)
    out[f"{N}|{bs}"] = {"selections": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
                        "p99": float(np.percentile(a, 99)), "max": float(a.max()), "share_with_any": float((a > 0).mean()),
                        "share_over_0.1": float((a > 0.1).mean())}
json.dump(out, open("results/v26/violation.json", "w"), indent=1)
for k, o in out.items():
    print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in o.items()})
