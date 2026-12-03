#!/usr/bin/env python3
"""Release 27.0.0 (docs/v39_analysis_plan.md, F). Tier 3 with uncertainty: for the rules of Table 9 (choices of
results/v38/real.json), learner-block bootstrap intervals of the gain on held-out beta and on AUC, per graph and half;
cov(0); the share of edges answer preservation removes. Writes results/v39/real_ci.json (resumable)."""
from __future__ import annotations
import hashlib, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import cut, score_matrix, behavioural_scores, tag_of, build_graph  # noqa: E402
from v24_common import load_log, beta_blocks, boot_lc  # noqa: E402
from v31_decomp import load_junyi_lean  # noqa: E402
from v32_decomp import GRAPHS, half  # noqa: E402
from v37_loaders import load_fresh  # noqa: E402

OUT = "results/v39/real_ci.json"
FRESH = [(n, c) for n in ("bridge06", "algebra08", "ednet", "matmat") for c in ("transition", "copractice")]
RULES = {"stage1_0.95": "coverage", "stage1_sat": "coverage+check", "preserve10": "preservation",
         "stage1_k10": "coverage_k10", "stage1_lw": "coverage_lw", "reach_beta95": "reach_proxy", "stepm": "stepm",
         "argmax": "argmax", "two_stage": "order_stage"}
B = 1000; G = 200


def responses(d, idx, users, cap=3000):
    """First-attempt responses of the evaluation learners (as v37_real.auc_all): for each, the concept, the learner's
    mastered set at that time, the outcome and the learner block."""
    us = sorted(users, key=lambda u: hashlib.md5(("auc" + str(u)).encode()).hexdigest())[:cap]
    sub = d[d.user_id.isin(set(us))]
    sub = sub.assign(node=sub["kc"].astype(str).map(idx)).dropna(subset=["node"])
    rows = []
    for uid, g in sub.groupby("user_id", sort=False):
        blk = int(hashlib.md5(("blk" + str(uid)).encode()).hexdigest()[:8], 16) % G
        seen = set(); mastered = []
        for xi, yi in zip(g.node.to_numpy().astype(int), g.correct.to_numpy()):
            if xi in seen:
                if yi == 1 and xi not in mastered:
                    mastered.append(xi)
                continue
            seen.add(xi); rows.append((xi, tuple(mastered), int(yi), blk))
            if yi == 1:
                mastered.append(xi)
    return rows


def auc_boot(rows, mats_needed, seed):
    y = np.array([r[2] for r in rows]); blk = np.array([r[3] for r in rows])
    P = {n: np.array([M[list(m), x].max() if m else 0.0 for x, m, _, _ in rows]) for n, M in mats_needed.items()}
    W = np.random.default_rng(seed).multinomial(G, np.full(G, 1 / G), size=B).astype(float)[:, blk]   # B x R
    W = np.vstack([np.ones(y.size), W])
    out = {}
    for n, s in P.items():
        lev, inv = np.unique(s, return_inverse=True)
        res = []
        for w in W:
            pos = np.bincount(inv, weights=w * y, minlength=lev.size); neg = np.bincount(inv, weights=w * (1 - y), minlength=lev.size)
            below = np.cumsum(neg) - neg
            den = pos.sum() * neg.sum()
            res.append(float((pos * (below + 0.5 * neg)).sum() / den) if den > 0 else 0.5)
        out[n] = np.array(res)
    return out                                                   # [0] = point estimate, [1:] = replicates


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    prev = json.load(open("results/v38/real.json"))
    todo = [(tag_of(r, l, c) if r not in ("eedi12", "assist2012") else f"{r}_{c}", r, l, c) for r, l, c in GRAPHS]
    todo += [(f"{r}_{c}", r, None, c) for r, c in FRESH]
    only = sys.argv[1:]
    for tag, rel, lev, con in todo:
        if tag in res or (only and tag not in only):
            continue
        t0 = time.time()
        d = load_fresh(rel) if lev is None else (load_junyi_lean() if rel == "junyi" else load_log(rel, lev))
        G0, _ = build_graph(d[d.split == "train"], con)
        idx = {l: i for i, l in enumerate(G0.labels)}
        held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
        rec = {"n_edges_G0": int(G0.m), "halves": []}
        for k in (0, 1):
            ph = prev[tag]["halves"][k]
            choices = {f"{dn}|{m}": ph["selectors"][f"{dn}|{m}"]["choice"] for dn in ("graded", "crisp") for m in RULES
                       if f"{dn}|{m}" in ph["selectors"]}
            need = sorted(set(choices.values()) | {"0.0|product", "0.2|hop"})
            mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in need}
            ev = behavioural_scores(d, idx, H[1 - k]); ea, eb = ev.a.to_numpy(), ev.b.to_numpy()
            blk = beta_blocks(d, idx, H[1 - k], np.c_[ea, eb])
            X = np.vstack([mats[n][ea, eb] for n in need])
            est, boot = boot_lc(X, blk, ea, eb, B=B, seed=17 + k)
            col = {n: i for i, n in enumerate(need)}
            A = auc_boot(responses(d, idx, H[1 - k]), mats, seed=23 + k)
            h = {"cov0": ph["cov"]["0.0"], "selectors": {}}
            pres_tau = float(choices["graded|preserve10"].split("|")[0])
            h["preserve10_edges_removed"] = float(1 - cut(G0, pres_tau).m / max(G0.m, 1))
            for key, c in choices.items():
                dv = "0.0|product" if key.startswith("graded") else "0.2|hop"
                gb = boot[:, col[c]] - boot[:, col[dv]]; ga = A[c][1:] - A[dv][1:]
                h["selectors"][key] = {"choice": c, "beta_gain": float(est[col[c]] - est[col[dv]]),
                                       "beta_ci95": [float(x) for x in np.quantile(gb, [0.025, 0.975])],
                                       "auc_gain": float(A[c][0] - A[dv][0]),
                                       "auc_ci95": [float(x) for x in np.quantile(ga, [0.025, 0.975])]}
            rec["halves"].append(h)
        rec["seconds"] = round(time.time() - t0)
        res[tag] = rec
        json.dump(res, open(OUT, "w"), indent=1)
        print(tag, rec["seconds"], flush=True)
        del d


if __name__ == "__main__":
    main()
