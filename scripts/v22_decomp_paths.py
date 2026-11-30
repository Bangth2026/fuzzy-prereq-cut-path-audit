#!/usr/bin/env python3
"""Release 8.0.0, Section G of docs/v22_preregistration.md (review comment M9), edge and path levels.

Junyi graphs with the crowd criterion (1,954 pairs, a pair outside the graph scores 0): the transition graph at
the default threshold (tau_E = 0.2) and unpruned (tau_E = 0), and the co-practice graph. Quality: Spearman rho
with the crowd prerequisite score. Representations: edge level, the direct link (support: link indicator);
path level, the product best-path score (support: hop distance 1 / (1 + d)).
Nulls on the fixed topology, 200 draws each: global, row (keeps out-strengths), column (keeps in-strengths).
Components under the order global -> row and global -> column and their average; Monte Carlo standard errors.
Writes results/v22/decomp_paths.json.
"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg import FuzzyGraph  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402
from v22_common import score_matrix  # noqa: E402
from v22_partition import perm_within  # noqa: E402

OUT = "results/v22/decomp_paths.json"
DRAWS = 200
GRAPHS = {"junyi_transition_tau0.2": "junyi_transition_tau0.2", "junyi_transition_tau0": "junyi_transition_tau0",
          "junyi_copractice": "junyi_copractice"}


def load(name):
    e = pd.read_csv(f"data/graphs/{name}_edges.csv"); nd = pd.read_csv(f"data/graphs/{name}_nodes.csv")
    return FuzzyGraph(len(nd), e.src.to_numpy(), e.dst.to_numpy(), e.mu.to_numpy(), nd.label.astype(str).tolist())


def main():
    _, ann = load_junyi_expert()
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    rng = np.random.default_rng(2209)
    for key, name in GRAPHS.items():
        if key in res:
            continue
        G = load(name); idx = {l: i for i, l in enumerate(G.labels)}
        A = ann.Exercise_A.astype(str); Bn = ann.Exercise_B.astype(str); y = ann.Prerequisite_avg.to_numpy()
        ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)])
        ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in Bn])
        q = lambda S: float(spearmanr(np.where(ok, S[ib, ia], 0.0), y).statistic)
        rec = {}
        for level, kind, sup in (("edge", "direct", "direct_support"), ("path", "product", "hop")):
            Gs = FuzzyGraph(G.n, G.src, G.dst, np.ones(G.m))
            sF = q(score_matrix(G, kind)); sS = q(score_matrix(Gs, "direct")) if level == "edge" else q(score_matrix(G, "hop"))
            nulls = {"global": [], "row": [], "col": []}
            for d in range(DRAWS):
                nulls["global"].append(q(score_matrix(FuzzyGraph(G.n, G.src, G.dst, G.mu[rng.permutation(G.m)]), kind)))
                nulls["row"].append(q(score_matrix(perm_within(G, G.src, rng), kind)))
                nulls["col"].append(q(score_matrix(perm_within(G, G.dst, rng), kind)))
            m = {k: float(np.mean(v)) for k, v in nulls.items()}; se = {k: float(np.std(v, ddof=1) / np.sqrt(DRAWS)) for k, v in nulls.items()}
            rec[level] = {"S_F": sF, "S_support": sS, "V": sF - sS, "null_mean": m, "null_mc_se": se,
                          "order_row": {"V_marg": m["global"] - sS, "V_str": m["row"] - m["global"], "V_res": sF - m["row"]},
                          "order_col": {"V_marg": m["global"] - sS, "V_str": m["col"] - m["global"], "V_res": sF - m["col"]},
                          "average": {"V_marg": m["global"] - sS, "V_str": 0.5 * (m["row"] + m["col"]) - m["global"],
                                      "V_res": sF - 0.5 * (m["row"] + m["col"])},
                          "p_row": float((1 + sum(x >= sF for x in nulls["row"])) / (1 + DRAWS)),
                          "p_col": float((1 + sum(x >= sF for x in nulls["col"])) / (1 + DRAWS))}
            print(key, level, round(sF - sS, 3), {k: round(v, 3) for k, v in m.items()}, {k: round(v, 4) for k, v in se.items()}, flush=True)
        res[key] = rec
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
