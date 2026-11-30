#!/usr/bin/env python3
"""Release 7.0.0 (IPM manuscript): hybrid bottleneck/compensatory path scores on the Junyi crowd criterion.

Two hybrids between the bottleneck reading (min) and a compensatory reading (OWA) of a path:
  path-level  H_path(b, a; beta) = beta * min_e mu(e) + (1 - beta) * OWA_w(mu(e)) along the best
              product path from b to a; OWA_w with uniform weights (the arithmetic mean, orness 0.5)
              and with weights linearly decreasing towards the smallest grade (orness 0.25);
  score-level H_score(b, a; beta) = beta * S_maxmin(b, a) + (1 - beta) * S_product(b, a), a blend of
              the two exact best-path scores.
beta = 1 is the bottleneck of the product path (path-level) or max-min (score-level); beta = 0 the
mean grade of the product path or the product score.  Pairs outside a graph or unreachable score 0
(the convention of Tables 3 and 4), on the fixed 1,954 annotated pairs.  beta is cross-fitted on 200
random halvings of the exercises (chosen on pairs inside one half, evaluated on pairs inside the other)
and the held-out gain over the product score and over hop count is reported, with a two-way cluster
bootstrap (500) of the full-sample difference at the cross-fitted median beta.
Needs the Junyi annotations in data/raw/junyi/junyi/.  Writes results/v21/hybrid.json."""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fuzzykg.graph import FuzzyGraph  # noqa: E402
from fuzzykg.paths_fast import strengths  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402

GRAPHS = {"junyi_transition": "Junyi transition, tau_E = 0.2 (default)",
          "junyi_transition_tau0.05": "Junyi transition, tau_E = 0.05",
          "junyi_transition_tau0": "Junyi transition, unpruned",
          "junyi_copractice": "Junyi co-practice"}
BETAS = np.round(np.linspace(0, 1, 11), 2)


def load(name):
    e = pd.read_csv(f"data/graphs/{name}_edges.csv"); nd = pd.read_csv(f"data/graphs/{name}_nodes.csv")
    return FuzzyGraph.from_edges(zip(e.src, e.dst, e.mu), n=len(nd)), nd.label.astype(str).tolist()


def owa(v, kind):
    v = np.sort(v)[::-1]                       # descending: weight w_1 on the largest grade
    if kind == "mean":
        return float(v.mean())
    k = v.size; w = np.arange(1, k + 1, dtype=float); w /= w.sum()   # more weight on smaller grades
    return float(np.dot(w, v))


def path_features(G, ib, ia):
    """min, OWA(mean), OWA(0.25) and hop count along the best product path from ib to ia."""
    K = G.n
    A = csr_matrix((-np.log(G.mu) + 1e-300, (G.src, G.dst)), shape=(K, K))
    src = np.unique(ib)
    dist, pred = dijkstra(A, directed=True, indices=src, return_predecessors=True)
    row = {s: i for i, s in enumerate(src)}
    W = {(int(u), int(v)): float(m) for u, v, m in zip(G.src, G.dst, G.mu)}
    out = np.zeros((len(ib), 4))
    for t, (b, a) in enumerate(zip(ib, ia)):
        if b < 0 or a < 0 or b == a:
            continue
        r = row[b]
        if not np.isfinite(dist[r, a]):
            continue
        mus, v = [], a
        while v != b:
            u = pred[r, v]; mus.append(W[(int(u), int(v))]); v = u
        mus = np.array(mus)
        out[t] = [mus.min(), owa(mus, "mean"), owa(mus, "low"), mus.size]
    return out


def main():
    _, ann = load_junyi_expert()
    y = ann.Prerequisite_avg.to_numpy()
    rng = np.random.default_rng(2026)
    exs = pd.unique(pd.concat([ann.Exercise_A, ann.Exercise_B]).astype(str))
    pos = {e: i for i, e in enumerate(exs)}
    pa = ann.Exercise_A.astype(str).map(pos).to_numpy(); pb = ann.Exercise_B.astype(str).map(pos).to_numpy()
    halvings = [rng.random(exs.size) < 0.5 for _ in range(200)]
    boots = [rng.multinomial(exs.size, np.full(exs.size, 1.0 / exs.size)) for _ in range(500)]
    res = {}
    for name, label in GRAPHS.items():
        G, labels = load(name); idx = {l: i for i, l in enumerate(labels)}
        ia = ann.Exercise_A.astype(str).map(idx).fillna(-1).astype(int).to_numpy()
        ib = ann.Exercise_B.astype(str).map(idx).fillna(-1).astype(int).to_numpy()
        ok = (ia >= 0) & (ib >= 0)
        Smin, _ = strengths(G, "min"); Sp, H = strengths(G, "product")
        smin = np.where(ok, np.maximum(Smin[np.maximum(ib, 0), np.maximum(ia, 0)], 0), 0.0)
        sp = np.where(ok, np.maximum(Sp[np.maximum(ib, 0), np.maximum(ia, 0)], 0), 0.0)
        Kk = G.n
        sup = FuzzyGraph(Kk, G.src, G.dst, np.ones(G.m))
        D = dijkstra(csr_matrix((np.ones(G.m), (G.src, G.dst)), shape=(Kk, Kk)), directed=True)
        hop = np.where(ok, 1.0 / (1.0 + D[np.maximum(ib, 0), np.maximum(ia, 0)]), 0.0); hop = np.where(np.isfinite(hop), hop, 0.0)
        F = path_features(G, np.where(ok, ib, -1), np.where(ok, ia, -1))
        fam = {"path_mean": {b: b * F[:, 0] + (1 - b) * F[:, 1] for b in BETAS},
               "path_owa025": {b: b * F[:, 0] + (1 - b) * F[:, 2] for b in BETAS},
               "score": {b: b * smin + (1 - b) * sp for b in BETAS}}
        rho = lambda x, m=None: float(spearmanr(x if m is None else x[m], y if m is None else y[m]).statistic)
        R = {"label": label, "pairs_in_graph": int(ok.sum()), "rho_product": rho(sp), "rho_maxmin": rho(smin),
             "rho_hop": rho(hop)}
        for fname, S in fam.items():
            curve = {f"{b:.1f}": rho(S[b]) for b in BETAS}
            sel, g_prod, g_hop = [], [], []
            for half in halvings:
                inA = half[pa] & half[pb]; inB = ~half[pa] & ~half[pb]
                bs = BETAS[int(np.nanargmax([rho(S[b], inA) for b in BETAS]))]; sel.append(float(bs))
                g_prod.append(rho(S[bs], inB) - rho(sp, inB)); g_hop.append(rho(S[bs], inB) - rho(hop, inB))
            bmed = float(BETAS[np.argmin(np.abs(BETAS - np.median(sel)))])
            diff = []
            for m in boots:
                w = m[pa] * m[pb]; k = w > 0
                xs = np.repeat(S[bmed][k], w[k]); ps = np.repeat(sp[k], w[k]); ys = np.repeat(y[k], w[k])
                diff.append(spearmanr(xs, ys).statistic - spearmanr(ps, ys).statistic)
            R[fname] = {"rho_by_beta": curve, "beta_median": float(np.median(sel)),
                        "beta_share_0": float(np.mean(np.isclose(sel, 0))), "beta_share_1": float(np.mean(np.isclose(sel, 1))),
                        "heldout_gain_over_product": [float(np.mean(g_prod)), float(np.percentile(g_prod, 2.5)), float(np.percentile(g_prod, 97.5))],
                        "heldout_gain_over_hop": [float(np.mean(g_hop)), float(np.percentile(g_hop, 2.5)), float(np.percentile(g_hop, 97.5))],
                        "full_minus_product_at_median_beta": [rho(S[bmed]) - rho(sp), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
        res[name] = R
        print(name, json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("beta_median", "heldout_gain_over_product", "heldout_gain_over_hop")}) for k, v in R.items()}), flush=True)
    os.makedirs("results/v21", exist_ok=True)
    json.dump(res, open("results/v21/hybrid.json", "w"), indent=1)


if __name__ == "__main__":
    main()
