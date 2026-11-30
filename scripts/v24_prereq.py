#!/usr/bin/env python3
"""Release 10.0.0 (adds StepM and the losses among harmful switches); otherwise as release 9.0.0, Section A of docs/v23_analysis_plan.md on Junyi prerequisite recommendation: the six selectors of
v23_common against both defaults (graded first), same graph, candidates, targets, tie-breaks, halvings and bootstrap
seeds as scripts/v22_prereq_csa.py. Harmful switch at two tolerances: 0.001 nDCG@3 and one standard error of the
evaluation-half difference (SD over evaluation targets / sqrt(n)). Writes results/v23/prereq.json."""
from __future__ import annotations
import json, os, sys
from collections import Counter
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from data.loaders import load_junyi_expert  # noqa: E402
from fuzzykg import FuzzyGraph  # noqa: E402
from v22_common import TAUS, SCORES, cut, score_matrix  # noqa: E402
from v24_common import SELECTORS, select  # noqa: E402
from v19_kbs import ndcg_parts  # noqa: E402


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
    names, per = [], {}
    for t in TAUS:
        Gt = cut(G0, t)
        for s in SCORES:
            n = f"{t}|{s}"; names.append(n)
            x = np.where(ok, score_matrix(Gt, s)[ib, ia], 0.0)
            p = ndcg_parts(x, y, groups, np.random.default_rng(5403))
            per[n] = np.array([p[g] for g in keys])[:, 0]
    P = np.stack([per[n] for n in names])
    rs = np.random.default_rng(5403); rb = np.random.default_rng(5404)
    defaults = {"graded": "0.0|product", "crisp": "0.2|hop"}
    res = {f"{d}|{m}": {"switch": 0, "harm_0.001": 0, "harm_1se": 0, "gain": [], "loss": [], "choices": Counter()} for d in defaults for m in SELECTORS}
    for _ in range(200):
        h = rs.random(len(keys)) < 0.5; sa, ev = np.flatnonzero(h), np.flatnonzero(~h)
        est = P[:, sa].mean(1)
        I = rb.integers(0, sa.size, (1000, sa.size)); boot = np.stack([P[:, sa[i]].mean(1) for i in I])
        for dn, dv in defaults.items():
            di = names.index(dv)
            for m in SELECTORS:
                ch, info = select(m, est, boot, names, dv); ci = names.index(ch)
                diff = P[ci, ev] - P[di, ev]; g = float(diff.mean()); se = float(diff.std(ddof=1) / np.sqrt(ev.size)) if ch != dv else 0.0
                r = res[f"{dn}|{m}"]; r["gain"].append(g); r["choices"][ch] += 1
                if info["switched"]:
                    r["switch"] += 1; r["harm_0.001"] += int(g < -0.001); r["harm_1se"] += int(g < -se)
                    if g < -0.001:
                        r["loss"].append(-g)
    out = {}
    for k, r in res.items():
        g = np.array(r["gain"])
        out[k] = {"switch": r["switch"], "harm_0.001": r["harm_0.001"], "harm_1se": r["harm_1se"], "mean_gain": float(g.mean()),
                  "gain_pct": [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
                  "loss_median_iqr": ([float(np.median(r["loss"])), float(np.percentile(r["loss"], 25)), float(np.percentile(r["loss"], 75))] if r["loss"] else None), "choices": dict(r["choices"].most_common(4))}
    os.makedirs("results/v24", exist_ok=True); json.dump(out, open("results/v24/prereq.json", "w"), indent=1)
    for k, v in out.items():
        print(k, v["switch"], v["harm_0.001"], v["harm_1se"], round(v["mean_gain"], 4), [round(x, 4) for x in v["gain_pct"]])


if __name__ == "__main__":
    main()
