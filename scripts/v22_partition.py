#!/usr/bin/env python3
"""Release 8.0.0, Sections G and H of docs/v22_preregistration.md (review comments M8, M9), partition level.

For the ten graphs with an informative grouping:
  G. value of grades at the partition level with three nulls on the fixed topology, 50 draws each, best of
     three Leiden seeds (modularity, gamma = 1) per draw: global (strengths permuted over all links), row
     (within the out-links of each node; keeps out-strengths), column (within the in-links; keeps
     in-strengths). Components under the order global -> row and global -> column and their average;
     Monte Carlo standard errors of every null mean.
  H. the same comparison of graded and support partitions under two other grouping objectives: Leiden with
     the constant Potts model (CPM) at a resolution equal to the graph's link density (weighted density
     W / (n (n - 1)) on the graded graph, m / (n (n - 1)) on the support), best of three seeds by the CPM
     quality; Infomap (two-level, directed, 10 trials) on the graded graph and on its support.
  EdNet co-practice: tag pairs that occur in a common question bundle (EdNet-Contents questions.csv, KC =
     first tag); the share of links and of strength between such pairs; Spearman of mu with the number of
     shared bundles; the partition value after every link between co-bundled tags is removed.
Writes results/v22/partition.json.
"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score as ari
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg import FuzzyGraph, fuzzy_modularity  # noqa: E402
from fuzzykg.audit import _leiden  # noqa: E402
from v15_partitions import load  # noqa: E402
from v15_simplex_real import groups_for  # noqa: E402

OUT = "results/v22/partition.json"
DRAWS = 50


def perm_within(G, key, rng):
    mu = G.mu.copy(); order = np.argsort(key, kind="stable"); k = key[order]
    for blk in np.split(order, np.flatnonzero(np.diff(k)) + 1):
        if blk.size > 1:
            mu[blk] = mu[rng.permutation(blk)]
    return FuzzyGraph(G.n, G.src, G.dst, mu)


def best3(H):
    return max([_leiden(H, s) for s in range(3)], key=lambda p: fuzzy_modularity(H, p))


def cpm(H, res, seed):
    import igraph as ig, leidenalg as la
    g = ig.Graph(n=H.n, edges=list(zip(H.src.tolist(), H.dst.tolist())), directed=True); g.es["weight"] = H.mu.tolist()
    p = la.CPMVertexPartition(g, weights="weight", resolution_parameter=float(res))
    o = la.Optimiser(); o.set_rng_seed(int(seed)); o.optimise_partition(p, n_iterations=-1)
    return np.asarray(p.membership), p.quality()


def infomap_part(H):
    from infomap import Infomap
    im = Infomap("--two-level --directed --num-trials 10 --seed 2026 --silent")
    for s, t, w in zip(H.src.tolist(), H.dst.tolist(), H.mu.tolist()):
        im.add_link(int(s), int(t), float(w))
    for v in range(H.n):
        im.add_node(v)
    im.run()
    m = np.zeros(H.n, dtype=int)
    for node, mod in im.get_modules().items():
        m[node] = mod
    return m


def value(G, gl, has, rng):
    Gs = FuzzyGraph(G.n, G.src, G.dst, np.ones(G.m))
    a = lambda p: float(ari(gl, p[has]))
    aF, aS = a(best3(G)), a(best3(Gs))
    nulls = {"global": [], "row": [], "col": []}
    for d in range(DRAWS):
        nulls["global"].append(a(best3(FuzzyGraph(G.n, G.src, G.dst, G.mu[rng.permutation(G.m)]))))
        nulls["row"].append(a(best3(perm_within(G, G.src, rng))))
        nulls["col"].append(a(best3(perm_within(G, G.dst, rng))))
    m = {k: float(np.mean(v)) for k, v in nulls.items()}; se = {k: float(np.std(v, ddof=1) / np.sqrt(DRAWS)) for k, v in nulls.items()}
    V = aF - aS
    comp = {"V": V, "ari_F": aF, "ari_support": aS, "null_mean": m, "null_mc_se": se,
            "order_row": {"V_marg": m["global"] - aS, "V_str": m["row"] - m["global"], "V_res": aF - m["row"]},
            "order_col": {"V_marg": m["global"] - aS, "V_str": m["col"] - m["global"], "V_res": aF - m["col"]},
            "average": {"V_marg": m["global"] - aS, "V_str": 0.5 * (m["row"] + m["col"]) - m["global"], "V_res": aF - 0.5 * (m["row"] + m["col"])},
            "p_row": float((1 + sum(x >= aF for x in nulls["row"])) / (1 + DRAWS)),
            "p_col": float((1 + sum(x >= aF for x in nulls["col"])) / (1 + DRAWS))}
    return comp


def objectives(G, gl, has):
    Gs = FuzzyGraph(G.n, G.src, G.dst, np.ones(G.m)); n = G.n
    out = {}
    pf = max([cpm(G, G.mu.sum() / (n * (n - 1)), s) for s in range(3)], key=lambda x: x[1])[0]
    ps = max([cpm(Gs, G.m / (n * (n - 1)), s) for s in range(3)], key=lambda x: x[1])[0]
    out["cpm_density"] = {"ari_F": float(ari(gl, pf[has])), "ari_support": float(ari(gl, ps[has])),
                          "V": float(ari(gl, pf[has]) - ari(gl, ps[has])), "k_F": int(len(set(pf))), "k_support": int(len(set(ps)))}
    pf = infomap_part(G); ps = infomap_part(Gs)
    out["infomap"] = {"ari_F": float(ari(gl, pf[has])), "ari_support": float(ari(gl, ps[has])),
                      "V": float(ari(gl, pf[has]) - ari(gl, ps[has])), "k_F": int(len(set(pf))), "k_support": int(len(set(ps)))}
    return out


def ednet_bundles(G, gl, has, rng):
    q = pd.read_csv("data/raw/ednet/contents/questions.csv")
    q["kc"] = q.tags.astype(str).str.split(";").str[0]
    lab = pd.read_csv("data/graphs/ednet_copractice_nodes.csv").label.astype(str).tolist(); idx = {l: i for i, l in enumerate(lab)}
    tb = q.groupby("bundle_id").kc.apply(lambda s: sorted(set(s)))
    shared = {}
    for tags in tb:
        t = [idx[x] for x in tags if x in idx]
        for i in t:
            for j in t:
                if i != j:
                    shared[(i, j)] = shared.get((i, j), 0) + 1
    c = np.array([shared.get((int(s), int(t)), 0) for s, t in zip(G.src, G.dst)])
    co = c > 0
    keep = ~co
    H = FuzzyGraph(G.n, G.src[keep], G.dst[keep], G.mu[keep])
    rec = {"links": int(G.m), "links_cobundled": int(co.sum()), "share_links_cobundled": float(co.mean()),
           "share_strength_cobundled": float(G.mu[co].sum() / G.mu.sum()),
           "mean_mu_cobundled": float(G.mu[co].mean()) if co.any() else None, "mean_mu_other": float(G.mu[~co].mean()),
           "spearman_mu_shared_bundles": float(spearmanr(G.mu, c).statistic),
           "bundles": int(tb.size), "questions": int(len(q))}
    rec["after_removing_cobundled_links"] = value(H, gl, has, rng)
    return rec


def main():
    R16 = json.load(open("results/v16/real.json"))["graphs"]
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    names = [n for n, r in R16.items() if "grouping" in r and r["grouping"]["symmetric_max_best3"] >= 0.1]
    rng = np.random.default_rng(2208)
    for name in names:
        if name in res:
            continue
        G = load(name); gr = groups_for(name); has = np.array([x is not None for x in gr])
        gl = pd.factorize(pd.Series(gr[has]).astype(str))[0]
        rec = {"decomposition": value(G, gl, has, rng), "objectives": objectives(G, gl, has)}
        if name == "ednet_copractice":
            rec["bundles"] = ednet_bundles(G, gl, has, rng)
        res[name] = rec
        dd = rec["decomposition"]
        print(name, round(dd["V"], 3), {k: {a: round(b, 3) for a, b in v.items()} for k, v in dd.items() if k.startswith(("order", "average"))},
              {k: round(v["V"], 3) for k, v in rec["objectives"].items()}, flush=True)
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
