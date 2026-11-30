#!/usr/bin/env python3
"""Release 8.0.0, Section C of docs/v22_preregistration.md: certified selection on Junyi prerequisite
recommendation (review comment M1).

Graph: the released Junyi transition graph without pruning (data/graphs/junyi_transition_tau0_*), cut at the five
thresholds; the 40 candidates of E1. Targets: the 351 exercises with at least two annotated candidates; gain =
crowd score; nDCG@3, P@1 and the share of non-prerequisites in the top 3 per target (20 random tie-breaks, seed
5403, as in release 6.1.0). Over the same 200 halvings of the targets (seed 5403): argmax of the mean nDCG@3 on
one half, and certified selection against each of two defaults (crisp default: tau_E = 0.2, hop; graded fixed:
tau_E = 0, product) with clusters = targets (1,000 bootstrap resamples of the selection half); every choice is
evaluated on the other half. Also the two fixed policies and the rule of the first submission (row D7: hop or
product, threshold chosen on the selection half).
Writes results/v22/prereq_csa.json.
"""
from __future__ import annotations
import json, os, sys
from collections import Counter
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from data.loaders import load_junyi_expert  # noqa: E402
from fuzzykg import FuzzyGraph  # noqa: E402
from v22_common import TAUS, SCORES, cut, score_matrix, certified_select  # noqa: E402
from v19_kbs import ndcg_parts  # noqa: E402

OUT = "results/v22/prereq_csa.json"


def main():
    e = pd.read_csv("data/graphs/junyi_transition_tau0_edges.csv"); nd = pd.read_csv("data/graphs/junyi_transition_tau0_nodes.csv")
    G0 = FuzzyGraph(len(nd), e.src.to_numpy(), e.dst.to_numpy(), e.mu.to_numpy(), nd.label.astype(str).tolist())
    idx = {l: i for i, l in enumerate(G0.labels)}
    _, ann = load_junyi_expert()
    A = ann.Exercise_A.astype(str).to_numpy(); Bn = ann.Exercise_B.astype(str).to_numpy(); y = ann.Prerequisite_avg.to_numpy()
    ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)])
    ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in Bn])
    tg = pd.Series(range(len(Bn))).groupby(Bn).apply(list)
    groups = {g: np.array(v) for g, v in tg.items() if len(v) >= 2}; keys = sorted(groups)
    names, per, links = [], {}, {}
    for t in TAUS:
        Gt = cut(G0, t); links[str(t)] = int(Gt.m)
        for s in SCORES:
            n = f"{t}|{s}"; names.append(n)
            x = np.where(ok, score_matrix(Gt, s)[ib, ia], 0.0)
            p = ndcg_parts(x, y, groups, np.random.default_rng(5403))
            per[n] = np.array([p[g] for g in keys])          # targets x (ndcg, p1, unnecessary)
    K = len(names); P = np.stack([per[n] for n in names])   # K x targets x 3
    rs = np.random.default_rng(5403); rb = np.random.default_rng(5404)
    defaults = {"crisp_default": "0.2|hop", "graded_fixed": "0.0|product"}
    rows = {k: [] for k in ("crisp_default", "graded_fixed", "argmax", "certified_vs_crisp", "certified_vs_graded", "rule_D7")}
    sw = {k: Counter() for k in rows}; harm = Counter(); switched = Counter()
    for _ in range(200):
        h = rs.random(len(keys)) < 0.5; ia_, ib_ = np.flatnonzero(h), np.flatnonzero(~h)
        est = P[:, ia_, 0].mean(1)
        I = rb.integers(0, ia_.size, (1000, ia_.size)); boot = np.stack([P[:, ia_[i], 0].mean(1) for i in I])
        ev = lambda n: P[names.index(n), ib_, :].mean(0)
        choice = {"crisp_default": defaults["crisp_default"], "graded_fixed": defaults["graded_fixed"], "argmax": names[int(np.argmax(est))]}
        for lab, d in (("certified_vs_crisp", "crisp_default"), ("certified_vs_graded", "graded_fixed")):
            c, info = certified_select(est, boot, names, defaults[d]); choice[lab] = c
            if info["switched"]:
                switched[lab] += 1
                if ev(c)[0] < ev(defaults[d])[0] - 0.001:
                    harm[lab] += 1
        for d in ("crisp_default", "graded_fixed"):
            if choice["argmax"] != defaults[d] and ev(choice["argmax"])[0] < ev(defaults[d])[0] - 0.001:
                harm["argmax_vs_" + d] += 1
        hop = [f"{t}|hop" for t in TAUS]; prod = [f"{t}|product" for t in TAUS]
        bh = max(hop, key=lambda n: est[names.index(n)]); bp = max(prod, key=lambda n: est[names.index(n)])
        choice["rule_D7"] = bp if est[names.index(bp)] > est[names.index(bh)] else bh
        for k, c in choice.items():
            rows[k].append(ev(c)); sw[k][c] += 1
    out = {"links": links, "n_targets": len(keys), "candidates": K,
           "full_ndcg3": {n: float(per[n][:, 0].mean()) for n in names},
           "heldout": {k: {"nDCG@3": float(np.mean([r[0] for r in v])), "P@1": float(np.mean([r[1] for r in v])),
                           "unnecessary@3": float(np.mean([r[2] for r in v])),
                           "ndcg_pct": [float(np.percentile([r[0] for r in v], 2.5)), float(np.percentile([r[0] for r in v], 97.5))],
                           "links_stored_mean": float(sum(links[c.split('|')[0] if c.split('|')[0] in links else str(float(c.split('|')[0]))] * m for c, m in sw[k].items()) / 200),
                           "choices": dict(sw[k].most_common(5))} for k, v in rows.items()},
           "switched_of_200": dict(switched), "harmful_switches_of_200": dict(harm)}
    for k in ("argmax", "certified_vs_crisp", "certified_vs_graded", "rule_D7"):
        a = np.array([r[0] for r in rows[k]]); g = np.array([r[0] for r in rows["graded_fixed"]]); c = np.array([r[0] for r in rows["crisp_default"]])
        out["heldout"][k]["minus_graded_fixed"] = [float((a - g).mean()), float(np.percentile(a - g, 2.5)), float(np.percentile(a - g, 97.5))]
        out["heldout"][k]["minus_crisp_default"] = [float((a - c).mean()), float(np.percentile(a - c, 2.5)), float(np.percentile(a - c, 97.5))]
    os.makedirs("results/v22", exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k: {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a in ("nDCG@3", "P@1", "unnecessary@3", "links_stored_mean", "minus_graded_fixed", "choices")} for k, v in out["heldout"].items()}, indent=1))
    print(out["switched_of_200"], out["harmful_switches_of_200"])


if __name__ == "__main__":
    main()
