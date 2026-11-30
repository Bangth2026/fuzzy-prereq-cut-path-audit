#!/usr/bin/env python3
"""Release 8.0.0, Section D of docs/v22_preregistration.md (review comment M2): next-concept recommendation
reported in absolute terms, with a bigram reference, intervals and both tie rules.

Same eleven graphs, split, construction and thirteen candidates as scripts/v20_nextconcept.py (hop distance,
direct link, hop-penalised score at the lambda chosen on validation learners, ten t-norm scores), plus the
bigram of training transitions. For every candidate the per-learner mean reciprocal rank is stored under two
tie rules: expected reciprocal rank over the tied positions (random tie-break; the rule of release 6.1.0) and the
reciprocal of the average tied rank. Policies: crisp (hop), graded (product), selection on validation learners
(argmax over the thirteen), Algorithm 2 of the first submission (steps 1 and 6), and certified selection with
abstention against hop count (clusters = validation learners). Regret = test MRR of the best of the thirteen
candidates (fixed on the full test set) minus that of the policy, with a paired 95% bootstrap interval over test
learners (1,000 resamples).
Writes results/v22/nextconcept.json.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_fuzzy_graph, build_transition_graph, preprocess  # noqa: E402
from fuzzykg.pathscore import hop_penalised, score_from_length, connectivity_level  # noqa: E402
from heldout_transitions import OPERATORS, split_id, strength_matrix, rank_stats, transitions_of  # noqa: E402
from v20_nextconcept import GRAPHS, LAMBDAS, tag_of  # noqa: E402
from v22_common import load_log, certified_select  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.sparse.csgraph import shortest_path  # noqa: E402

OUT = "results/v22/nextconcept.json"


def per_learner(S, tr):
    src, tgt, uid = tr
    rr, _ = rank_stats(S, src, tgt); rra, _ = rank_stats.last
    df = pd.DataFrame({"u": uid, "rr": rr, "rra": rra}).groupby("u", sort=True).mean()
    return df.rr.to_numpy(), df.rra.to_numpy()


def run(rel, lev, con):
    old = json.load(open(f"results/heldout_{tag_of(rel, lev, con)}.json"))
    cfg = ConstructionConfig(); cfg.horizon = old["horizon"]; cfg.min_support = old["min_support"]
    d = load_log(rel, lev)
    train = d[d.split == "train"].drop(columns=["split"])
    G, _ = (build_fuzzy_graph(train, cfg, preprocessed=True) if con == "copractice"
            else build_transition_graph(train, TransitionConfig(), preprocessed=True))
    node_index = {lab: i for i, lab in enumerate(G.labels)}
    val_tr, _ = transitions_of(d, node_index, sorted(d[d.split == "val"].user_id.unique()))
    test_tr, _ = transitions_of(d, node_index, sorted(d[d.split == "test"].user_id.unique())[:2000])
    V, VA, T, TA = {}, {}, {}, {}

    def add(name, S):
        v, va = per_learner(S, val_tr); t, ta = per_learner(S, test_tr)
        V[name], VA[name], T[name], TA[name] = v, va, t, ta
    for k, (nm, p) in OPERATORS.items():
        S, _ = strength_matrix(G, nm, p); add(k, S)
    A = G.adjacency().toarray(); np.fill_diagonal(A, -1.0); add("direct_edge", A)
    Ah = csr_matrix((np.ones(G.m), (G.src, G.dst)), shape=(G.n, G.n)); Dh = shortest_path(Ah, directed=True, unweighted=True)
    Hs = np.where(np.isfinite(Dh), 1.0 / (1.0 + Dh), 0.0); np.fill_diagonal(Hs, -1.0); add("hop", Hs)
    for lam in LAMBDAS:
        S = score_from_length(hop_penalised(G, lam)); np.fill_diagonal(S, S.min() - 1.0); add(f"hp{lam}", S)
    # bigram of training transitions
    tr_tr, _ = transitions_of(d, node_index, sorted(d[d.split == "train"].user_id.unique()))
    Bg = np.zeros((G.n, G.n)); np.add.at(Bg, (tr_tr[0], tr_tr[1]), 1.0); np.fill_diagonal(Bg, -1.0); add("bigram", Bg)
    u = connectivity_level(G)["usable_share"]
    cands = list(OPERATORS) + ["direct_edge", "hop", "hop_penalised"]
    out = {"n_nodes": int(G.n), "n_edges": int(G.m), "u": float(u), "n_test_learners": int(T["hop"].size), "n_val_learners": int(V["hop"].size)}
    ni = T["hop"].size; Ib = np.random.default_rng(23).integers(0, ni, (1000, ni))
    for rule, VV, M in (("random_tie", V, T), ("average_rank_tie", VA, TA)):
        # the rule is applied on validation learners as on test learners
        curve = {lam: VV[f"hp{lam}"].mean() for lam in LAMBDAS}
        lam_all = max(curve, key=curve.get); lam_pos = max([l for l in curve if 0 < l < 1], key=curve.get)
        VV = dict(VV); M = dict(M); VV["hop_penalised"] = VV[f"hp{lam_all}"]; M["hop_penalised"] = M[f"hp{lam_all}"]
        est = np.array([VV[c].mean() for c in cands]); rng = np.random.default_rng(22)
        nv = VV["hop"].size; I = rng.integers(0, nv, (1000, nv)); boot = np.stack([np.array([VV[c][i].mean() for c in cands]) for i in I])
        csa, info = certified_select(est, boot, cands, "hop")
        opts = {"direct_edge": "direct_edge", "hop_penalised": f"hp{lam_pos}"} if u < 0.1 else {"hop": "hop", "product": "product", "hop_penalised": f"hp{lam_all}"}
        alg2 = max(opts, key=lambda k: VV[opts[k]].mean())
        policies = {"crisp": "hop", "graded": "product", "selection": cands[int(np.argmax(est))], "algorithm2": opts[alg2], "certified": csa}
        mrr = {c: float(M[c].mean()) for c in M}
        best = max(cands, key=lambda c: mrr[c])
        reg = {}
        for p, c in policies.items():
            dlt = M[best] - M[c]; bs = dlt[Ib].mean(1)
            reg[p] = {"choice": c, "test_mrr": mrr[c], "regret": float(dlt.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        db = M["bigram"] - M[best]; bb = db[Ib].mean(1)
        out[rule] = {"lambda_val": lam_all, "mrr": mrr, "best": best, "policies": reg, "certified_info": info,
                     "bigram_minus_best": [float(db.mean()), float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]}
    return out


def main():
    os.makedirs("results/v22", exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"graphs": {}}
    for g in GRAPHS:
        tag = tag_of(*g)
        if tag in res["graphs"]:
            continue
        t0 = time.time(); r = run(*g); res["graphs"][tag] = r
        print(tag, f"{time.time()-t0:.0f}s u={r['u']:.3f}", {rule: (r[rule]["best"], round(r[rule]["mrr"]["bigram"], 3),
              {p: (v["choice"], round(v["test_mrr"], 4), round(v["regret"], 4)) for p, v in r[rule]["policies"].items()}) for rule in ("random_tie", "average_rank_tie")}, flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    G = res["graphs"]
    res["summary"] = {rule: {p: {"mean_regret": float(np.mean([g[rule]["policies"][p]["regret"] for g in G.values()])),
                                 "max_regret": float(np.max([g[rule]["policies"][p]["regret"] for g in G.values()])),
                                 "within_0.001": int(sum(g[rule]["policies"][p]["regret"] <= 0.001 for g in G.values()))}
                             for p in ("crisp", "graded", "selection", "algorithm2", "certified")} for rule in ("random_tie", "average_rank_tie")}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
