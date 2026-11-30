#!/usr/bin/env python3
"""Release 8.0.0 (review comment, minor 14): share of the 351 Junyi targets of prerequisite recommendation whose top
three candidates contain a tie (a tie within the top three, or a tie block that crosses rank 3), for the crisp default
and for the two graded choices of Table 6a. Writes results/v22/ties.json."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import cut, score_matrix  # noqa: E402
from fuzzykg import FuzzyGraph  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402
e = pd.read_csv("data/graphs/junyi_transition_tau0_edges.csv"); nd = pd.read_csv("data/graphs/junyi_transition_tau0_nodes.csv")
G0 = FuzzyGraph(len(nd), e.src.to_numpy(), e.dst.to_numpy(), e.mu.to_numpy(), nd.label.astype(str).tolist()); idx = {l: i for i, l in enumerate(G0.labels)}
_, ann = load_junyi_expert(); A = ann.Exercise_A.astype(str).to_numpy(); B = ann.Exercise_B.astype(str).to_numpy()
ok = np.array([a in idx and b in idx for a, b in zip(A, B)]); ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in B])
groups = [np.array(v) for v in pd.Series(range(len(B))).groupby(B).apply(list) if len(v) >= 2]
out = {}
for t, s in ((0.2, "hop"), (0.0, "product"), (0.0, "hp0.3")):
    x = np.where(ok, score_matrix(cut(G0, t), s)[ib, ia], 0.0); n = 0
    for g in groups:
        v = np.sort(x[g])[::-1]; top, rest = v[:3], v[3:]
        n += int(len(set(top)) < len(top) or (len(rest) > 0 and top[-1] in rest))
    out[f"{t}|{s}"] = {"targets_with_tie_in_top3": n, "targets": len(groups), "share": n / len(groups)}
json.dump(out, open("results/v22/ties.json", "w"), indent=1); print(out)
