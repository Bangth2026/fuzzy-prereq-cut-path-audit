#!/usr/bin/env python3
"""Release 9.0.0: crowd-score differences between the representations chosen on Junyi and the two defaults, on the
graphs built from the training learners, with two-way cluster-bootstrap intervals over exercises (1,000 replicates,
seed 31). Writes results/v23/crowd_diff.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import load_log, build_graph, cut, score_matrix, spearman_boot  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402
_, ann = load_junyi_expert()
A = ann.Exercise_A.astype(str).to_numpy(); Bn = ann.Exercise_B.astype(str).to_numpy(); y = ann.Prerequisite_avg.to_numpy()
d = load_log("junyi", "kc"); out = {}
comps = {"transition": ["0.05|hp0.7", "0.05|hp0.1", "0.05|product", "0.05|hop", "0.0|product", "0.2|hop", "0.0|hp0.3"],
         "copractice": ["0.3|hp0.5", "0.0|product", "0.2|hop", "0.0|direct"]}
for con, names in comps.items():
    G0, _ = build_graph(d[d.split == "train"], con); idx = {l: i for i, l in enumerate(G0.labels)}
    ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)]); ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in Bn])
    X = []
    for n in names:
        t, s = n.split("|"); X.append(np.where(ok, score_matrix(cut(G0, float(t)), s)[ib, ia], 0.0))
    est, boot = spearman_boot(np.vstack(X), y, A, Bn, B=1000, seed=31)
    res = {"rho": dict(zip(names, map(float, est)))}
    for i, n in enumerate(names[1:], 1):
        dlt = boot[:, 0] - boot[:, i]
        res[f"{names[0]} - {n}"] = [float(est[0] - est[i]), float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))]
    out[con] = res; print(con, json.dumps(res, indent=0))
json.dump(out, open("results/v23/crowd_diff.json", "w"), indent=1)
