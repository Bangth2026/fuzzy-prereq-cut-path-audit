#!/usr/bin/env python3
"""Release 8.0.0, E1 and E2 of docs/v22_preregistration.md: behavioural cross-validation (BCV), a
label-free choice of the pruning threshold and the path score, and certified selection with abstention.

For each of the eleven graphs with raw logs:
  1. build the graph on the training learners (70%) with tau_E = 0;
  2. split the held-out learners (30%) into halves H1, H2 by a second hash; on each half compute the
     behavioural prerequisite score beta(a, b) (v22_common.behavioural_scores);
  3. for each fold (select on H1 / evaluate on H2, and the reverse): Spearman of the 40 candidates with
     beta on the selection half (with a two-way cluster bootstrap over KCs), choose by argmax (BCV) and by
     certified selection against the crisp default (tau_E = 0.2, hop); evaluate every candidate on the other
     half.
  4. Junyi only: correlation of every candidate with the 1,954 crowd prerequisite scores and nDCG@3 of
     prerequisite recommendation (351 targets), so that the label-free choice can be read against the crowd.
Writes results/v22/bcv.json.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from v22_common import (GRAPHS, TAUS, SCORES, DEFAULT, tag_of, load_log, build_graph, candidate_scores,  # noqa: E402
                        behavioural_scores, spearman_boot, certified_select)
from data.loaders import load_junyi_expert  # noqa: E402
from v19_kbs import ndcg_parts  # noqa: E402

OUT = "results/v22/bcv.json"
NAMES = [(t, s) for t in TAUS for s in SCORES]


def half(uid):
    return int(hashlib.md5(("h2" + str(uid)).encode()).hexdigest()[:8], 16) % 2


def crowd_eval(G0, cand_iter_fn):
    _, ann = load_junyi_expert()
    idx = {l: i for i, l in enumerate(G0.labels)}
    A = ann.Exercise_A.astype(str).to_numpy(); Bn = ann.Exercise_B.astype(str).to_numpy(); y = ann.Prerequisite_avg.to_numpy()
    ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)])
    ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in Bn])
    tg = pd.Series(range(len(Bn))).groupby(Bn).apply(list)
    groups = {g: np.array(v) for g, v in tg.items() if len(v) >= 2}
    out = {}
    for name, S in cand_iter_fn():
        x = np.where(ok, S[ib, ia], 0.0)
        per = ndcg_parts(x, y, groups, np.random.default_rng(5403))
        out[f"{name[0]}|{name[1]}"] = {"rho": float(spearmanr(x, y).statistic),
                                       "ndcg3": float(np.mean([v[0] for v in per.values()]))}
    return out


def run(rel, lev, con):
    d = load_log(rel, lev)
    t0 = time.time()
    G0, _ = build_graph(d[d.split == "train"], con)
    idx = {l: i for i, l in enumerate(G0.labels)}
    held = d[d.split != "train"].user_id.unique()
    hh = np.array([half(u) for u in held])
    H = [held[hh == 0], held[hh == 1]]
    beta = [behavioural_scores(d, idx, H[k]) for k in (0, 1)]
    if min(len(b) for b in beta) < 50:
        return {"n_nodes": int(G0.n), "held_learners": int(held.size), "insufficient": True,
                "n_pairs": [int(len(b)) for b in beta]}
    # candidate values on the pairs of each half
    vals = [np.zeros((len(NAMES), len(b))) for b in beta]
    for j, (name, S) in enumerate(candidate_scores(G0)):
        for k in (0, 1):
            vals[k][j] = S[beta[k].a.to_numpy(), beta[k].b.to_numpy()]
    names = [f"{t}|{s}" for t, s in NAMES]; dname = f"{DEFAULT[0]}|{DEFAULT[1]}"
    folds = []
    for k in (0, 1):
        sel, ev = beta[k], beta[1 - k]
        est, boot = spearman_boot(vals[k], sel.beta.to_numpy(), sel.a.to_numpy(), sel.b.to_numpy(), B=1000, seed=7 + k)
        test = np.array([spearmanr(v, ev.beta).statistic if np.std(v) > 0 else 0.0 for v in vals[1 - k]])
        bcv = names[int(np.argmax(est))]
        csa, info = certified_select(est, boot, names, dname)
        best = names[int(np.argmax(test))]
        di = names.index(dname)
        folds.append({"n_pairs_select": int(len(sel)), "n_pairs_eval": int(len(ev)),
                      "select_rho": dict(zip(names, map(float, est))), "eval_rho": dict(zip(names, map(float, test))),
                      "bcv": bcv, "csa": csa, "csa_info": info, "best_on_eval": best,
                      "eval": {"default": float(test[di]), "bcv": float(test[names.index(bcv)]),
                               "csa": float(test[names.index(csa)]), "best": float(test.max())}})
    r = {"n_nodes": int(G0.n), "n_edges_unpruned": int(G0.m), "held_learners": int(held.size),
         "edges_by_tau": {str(t): int((G0.mu >= t - 1e-12).sum()) for t in TAUS}, "folds": folds,
         "build_s": round(time.time() - t0, 1)}
    if rel == "junyi":
        r["crowd"] = crowd_eval(G0, lambda: candidate_scores(G0))
    return r


def main():
    os.makedirs("results/v22", exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    only = sys.argv[1:]
    for g in GRAPHS:
        tag = tag_of(*g)
        if tag in res or (only and tag not in only):
            continue
        t0 = time.time(); r = run(*g); res[tag] = r
        if r.get("insufficient"):
            print(tag, "insufficient", r["n_pairs"], flush=True); json.dump(res, open(OUT, "w"), indent=1); continue
        f = r["folds"]
        print(tag, f"{time.time()-t0:.0f}s pairs={[x['n_pairs_select'] for x in f]}",
              [(x["bcv"], x["csa"], {k: round(v, 3) for k, v in x["eval"].items()}) for x in f], flush=True)
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
