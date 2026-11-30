#!/usr/bin/env python3
"""Release 9.0.0 (review minor 6): sensitivity of the Junyi co-practice graph (training learners) to the OWA weights
of the co-practice construction. For weights (0.5, 0.3) [default], (0.6, 0.2), (0.4, 0.4) and (0.5, 0.5) (plain mean of
precedence and gain), the crowd correlation of the 40 candidates. Writes results/v23/copractice_sens.json."""
import json, os, sys
from dataclasses import replace
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.construction import ConstructionConfig, build_fuzzy_graph  # noqa: E402
from v22_common import TAUS, SCORES, load_log, cut, score_matrix  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402

d = load_log("junyi", "kc"); tr = d[d.split == "train"].drop(columns=["split"])
_, ann = load_junyi_expert()
A = ann.Exercise_A.astype(str).to_numpy(); Bn = ann.Exercise_B.astype(str).to_numpy(); y = ann.Prerequisite_avg.to_numpy()
out = {}
for w in [(0.5, 0.3, 0.2), (0.6, 0.2, 0.2), (0.4, 0.4, 0.2), (0.5, 0.5, 0.0)]:
    G0, _ = build_fuzzy_graph(tr, replace(ConstructionConfig(), tau_E=0.0, owa_weights=w), preprocessed=True)
    idx = {l: i for i, l in enumerate(G0.labels)}
    ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)]); ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in Bn])
    q = {}
    for t in TAUS:
        Gt = cut(G0, t)
        for s in SCORES:
            q[f"{t}|{s}"] = float(spearmanr(np.where(ok, score_matrix(Gt, s)[ib, ia], 0.0), y).statistic)
    best = max(q, key=q.get)
    out[str(w[:2])] = {"links": int(G0.m), "best": best, "best_rho": q[best], "crisp_default": q["0.2|hop"], "graded_default": q["0.0|product"], "all": q}
    print(w, G0.m, best, round(q[best], 3), round(q["0.2|hop"], 3), round(q["0.0|product"], 3), flush=True)
json.dump(out, open("results/v23/copractice_sens.json", "w"), indent=1)
