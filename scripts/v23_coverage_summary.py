#!/usr/bin/env python3
"""Summarise results/v23/coverage/*.json into results/v23/coverage_summary.json."""
import glob, json, collections
import numpy as np
from v23_common import SELECTORS
rows = collections.defaultdict(lambda: collections.defaultdict(list)); viol = collections.defaultdict(list); fc = collections.defaultdict(lambda: [0, 0]); fcs = collections.defaultdict(lambda: [0, 0]); viols = collections.defaultdict(list)
nw = collections.Counter()
for f in sorted(glob.glob("results/v23/coverage/*.json")):
    r = json.load(open(f)); N = r["N"]
    for con, c in r["constructions"].items():
        if "folds" not in c:
            continue
        nw[(N, con)] += 1
        for fo in c["folds"]:
            for dn in ("graded", "crisp"):
                viol[(N, con, dn)].append(fo["per_candidate_violation"][dn])
                fc[(N, con, dn)][0] += fo["false_certification"][dn]["certified"]; fc[(N, con, dn)][1] += fo["false_certification"][dn]["non_improving"]
                fcs[(N, con, dn)][0] += fo["false_certification_same"][dn]["certified"]; fcs[(N, con, dn)][1] += fo["false_certification_same"][dn]["non_improving"]
                viols[(N, con, dn)].append(fo["per_candidate_violation_same"][dn])
                for m in SELECTORS:
                    s = fo["selectors"][f"{dn}|{m}"]
                    rows[(N, con, dn)][m].append((s["switched"], s["gain_pop"], s["gain_true"], s["gain_same"]))
out = {}
for key, d in sorted(rows.items()):
    N, con, dn = key
    o = {"folds": len(d["argmax"]), "per_candidate_violation_mean": float(np.mean(viol[key])),
         "false_cert": fc[key], "false_cert_same": fcs[key], "per_candidate_violation_same_mean": float(np.mean(viols[key]))}
    for m, v in d.items():
        a = np.array(v, dtype=float)
        o[m] = {"switch_rate": float(a[:, 0].mean()),
                "harm_pop": float(((a[:, 0] == 1) & (a[:, 1] <= 0)).mean()),
                "harm_true": float(((a[:, 0] == 1) & (a[:, 2] < 0)).mean()),
                "harm_same": float(((a[:, 0] == 1) & (a[:, 3] <= 0)).mean()), "mean_gain_same": float(a[:, 3].mean()),
                "mean_gain_pop": float(a[:, 1].mean()), "mean_gain_true": float(a[:, 2].mean())}
    out[f"{N}|{con}|{dn}"] = o
json.dump(out, open("results/v23/coverage_summary.json", "w"), indent=1)
for k, o in out.items():
    print(k, o["folds"], round(o["per_candidate_violation_same_mean"], 4), o["false_cert_same"], round(o["per_candidate_violation_mean"], 3), o["false_cert"], " ".join(f"{m}:{o[m]['switch_rate']:.2f}/{o[m]['harm_same']:.2f}/{o[m]['harm_pop']:.2f}/{o[m]['harm_true']:.2f}/{o[m]['mean_gain_true']:+.3f}" for m in SELECTORS))
