#!/usr/bin/env python3
"""Release 7.0.0 (IPM manuscript): ablation of the two constructions on the Junyi crowd criterion.

Transition construction (needs the Junyi problem log): the moves T(a -> b) between consecutive runs
are counted once; then every combination of
  minimum support  s in {5, 10, 20 (default), 50},
  membership       min(asym, pref) (default), asym only, pref only, asym * pref, (asym + pref)/2,
  pruning          tau_E in {0, 0.05, 0.1, 0.2 (default), 0.3}
is rebuilt and scored on the fixed 1,954 annotated pairs (a pair outside the graph scores 0):
Spearman rho of the direct edge, the hop distance and the product best-path score with the crowd
score, the share of pairs reached, and nDCG@3 of prerequisite recommendation (351 targets, gain =
crowd score, ranking by hop distance or product; ties broken at random, 20 draws).
Co-practice construction (from data/graphs/junyi_copractice_signals.csv, no log needed): the
aggregation of the precedence share and the mastery gain is replaced by precedence only, gain only,
their mean, max and min, and the default 0.5 max + 0.3 min.  Writes results/v21/ablation.json."""
import json, os, sys, time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.graph import FuzzyGraph  # noqa: E402
from fuzzykg.construction import ConstructionConfig, preprocess  # noqa: E402
from fuzzykg.fastcount import encode  # noqa: E402
from fuzzykg.paths_fast import strengths  # noqa: E402
from data.loaders import load_junyi, load_junyi_expert  # noqa: E402
from v19_kbs import ndcg_parts  # noqa: E402

SUPPORTS = [5, 10, 20, 50]
TAUS = [0.0, 0.05, 0.1, 0.2, 0.3]
COMBOS = {"min": lambda a, p: np.minimum(a, p), "asym": lambda a, p: a, "pref": lambda a, p: p,
          "product": lambda a, p: a * p, "mean": lambda a, p: (a + p) / 2}


def scores(src, dst, mu, labels, A, Bn, y, groups):
    lab = {l: i for i, l in enumerate(labels)}
    used = sorted(set(src) | set(dst)); n = len(labels)
    G = FuzzyGraph(n, np.array([lab[s] for s in src], dtype=np.int64), np.array([lab[d] for d in dst], dtype=np.int64), np.asarray(mu, float))
    ok = np.array([a in lab and b in lab for a, b in zip(A, Bn)])
    ia = np.array([lab.get(a, 0) for a in A]); ib = np.array([lab.get(b, 0) for b in Bn])
    Dm = np.zeros((n, n)); Dm[G.src, G.dst] = G.mu
    H = dijkstra(csr_matrix((np.ones(G.m), (G.src, G.dst)), shape=(n, n)), directed=True)
    hop = np.where(np.isfinite(H), 1.0 / (1.0 + H), 0.0)
    Sp, _ = strengths(G, "product"); Sp = np.maximum(Sp, 0.0)
    x_dir = np.where(ok, Dm[ib, ia], 0.0); x_hop = np.where(ok, hop[ib, ia], 0.0); x_prod = np.where(ok, Sp[ib, ia], 0.0)
    rng = np.random.default_rng(5403)
    nd = {k: float(np.mean([v[0] for v in ndcg_parts(x, y, groups, rng).values()])) for k, x in (("hop", x_hop), ("product", x_prod))}
    rho = lambda x: float(spearmanr(x, y).statistic)
    return {"edges": int(G.m), "reached": float(np.mean(x_hop > 0)), "rho_direct": rho(x_dir), "rho_hop": rho(x_hop),
            "rho_product": rho(x_prod), "ndcg3_hop": nd["hop"], "ndcg3_product": nd["product"]}


def main():
    _, ann = load_junyi_expert()
    A = ann.Exercise_A.astype(str).to_numpy(); Bn = ann.Exercise_B.astype(str).to_numpy(); y = ann.Prerequisite_avg.to_numpy()
    tg = pd.Series(range(len(Bn))).groupby(Bn).apply(list)
    groups = {g: np.array(v) for g, v in tg.items() if len(v) >= 2}
    res = {"n_targets": len(groups), "transition": {}, "copractice": {}}
    # --- co-practice aggregation (signals file) ---
    sig = pd.read_csv("data/graphs/junyi_copractice_signals.csv")
    nodes = pd.read_csv("data/graphs/junyi_copractice_nodes.csv").label.astype(str).tolist()
    p, g = sig.precedence.to_numpy(), sig.gain.to_numpy()
    aggs = {"default 0.5 max + 0.3 min": sig.mu.to_numpy(), "precedence only": p, "gain only": g,
            "mean": (p + g) / 2, "max": np.maximum(p, g), "min": np.minimum(p, g)}
    for k, mu in aggs.items():
        mu = np.clip(mu, 1e-9, 1.0); keep = mu > 0
        res["copractice"][k] = scores(sig.src.astype(str).to_numpy()[keep], sig.dst.astype(str).to_numpy()[keep], mu[keep], nodes, A, Bn, y, groups)
        print("copractice", k, json.dumps(res["copractice"][k]), flush=True)
    # --- transition construction from the log ---
    t0 = time.perf_counter()
    d = preprocess(load_junyi(), ConstructionConfig())
    ptr, kc, _, labels = encode(d); K = len(labels)
    users = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
    new_run = np.ones(kc.size, dtype=bool); new_run[1:] = (kc[1:] != kc[:-1]) | (users[1:] != users[:-1])
    rk, ru = kc[new_run], users[new_run]; same = ru[1:] == ru[:-1]
    code = rk[:-1][same].astype(np.int64) * K + rk[1:][same]
    uniq, cnt = np.unique(code, return_counts=True)
    Tab = dict(zip(uniq.tolist(), cnt.tolist()))
    a_all, b_all = uniq // K, uniq % K
    rowmax = np.zeros(K); np.maximum.at(rowmax, a_all, cnt)
    back = np.array([Tab.get(int(b) * K + int(a), 0) for a, b in zip(a_all, b_all)], dtype=float)
    fwd = cnt.astype(float); tot = fwd + back
    res["log"] = {"learners": int(ptr.size - 1), "interactions": int(kc.size), "seconds": round(time.perf_counter() - t0, 1)}
    print(res["log"], flush=True)
    del d
    for s in SUPPORTS:
        keep = (tot >= s) & (fwd > back)
        Ak, Bk = a_all[keep], b_all[keep]
        asym = 2.0 * fwd[keep] / tot[keep] - 1.0; pref = fwd[keep] / rowmax[Ak]
        for cname, f in COMBOS.items():
            mu_all = f(asym, pref)
            for tau in TAUS:
                m = (mu_all >= tau) & (mu_all > 0)
                key = f"s={s}|{cname}|tau={tau}"
                res["transition"][key] = scores(labels[Ak[m]], labels[Bk[m]], mu_all[m], list(labels), A, Bn, y, groups)
                print(key, json.dumps(res["transition"][key]), flush=True)
    os.makedirs("results/v21", exist_ok=True)
    json.dump(res, open("results/v21/ablation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
