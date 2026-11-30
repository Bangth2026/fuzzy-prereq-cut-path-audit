#!/usr/bin/env python3
"""Release 8.0.0. Shared code of the v22 analyses (docs/v22_preregistration.md).

* ``load_log``: a preprocessed log with the learner split of release 4 (70/10/20 by hash).
* ``build_graph``: co-practice or transition graph on a set of learners, unpruned (tau_E = 0), with the
  construction settings of the manuscript; ``cut`` applies a pruning threshold tau_E and keeps the node set.
* ``candidate_scores``: the 40 candidate representations of E1 (5 thresholds x 8 scores) as n x n score
  matrices, higher = stronger prerequisite of the column node by the row node; unreachable pairs score
  below every reachable pair.
* ``behavioural_scores``: the label-free behavioural prerequisite score beta_L(a, b) (Section B of the plan).
* ``certified_select``: certified selection with abstention (Section C of the plan).
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.stats import rankdata, norm

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
from data.loaders import load_assistments, load_junyi  # noqa: E402
from fuzzykg.construction import (ConstructionConfig, TransitionConfig, build_fuzzy_graph,  # noqa: E402
                                  build_transition_graph, preprocess)
from fuzzykg.graph import FuzzyGraph  # noqa: E402
from fuzzykg.paths_fast import strengths  # noqa: E402
from fuzzykg.pathscore import hop_penalised, score_from_length  # noqa: E402
from heldout_transitions import split_id  # noqa: E402

TAUS = [0.0, 0.05, 0.1, 0.2, 0.3]
SCORES = ["direct", "hop", "product", "maxmin", "hp0.1", "hp0.3", "hp0.5", "hp0.7"]
DEFAULT = (0.2, "hop")
GRAPHS = [("2009", "item", "copractice"), ("2009", "kc", "copractice"), ("2009", "kc", "transition"),
          ("2015", "kc", "copractice"), ("2015", "kc", "transition"), ("2017", "item", "copractice"),
          ("2017", "item", "transition"), ("2017", "kc", "copractice"), ("2017", "kc", "transition"),
          ("junyi", "kc", "copractice"), ("junyi", "kc", "transition")]


def tag_of(rel, lev, con):
    t = f"{rel}_{lev}" if rel != "junyi" else "junyi"
    return t + ("_transition" if con == "transition" else "_copractice")


_CACHE = {}


def load_log(rel, lev):
    key = (rel, lev)
    if key not in _CACHE:
        _CACHE.clear()
        raw = load_junyi() if rel == "junyi" else load_assistments(rel, lev)
        d = preprocess(raw, ConstructionConfig())
        d["split"] = d["user_id"].map(split_id)
        _CACHE[key] = d
    return _CACHE[key]


def build_graph(d, con):
    """Unpruned graph (tau_E = 0) on the learners of d; same settings as the manuscript otherwise."""
    d = d.drop(columns=[c for c in ("split",) if c in d.columns])
    if con == "copractice":
        G, tab = build_fuzzy_graph(d, replace(ConstructionConfig(), tau_E=0.0), preprocessed=True)
    else:
        G, tab = build_transition_graph(d, replace(TransitionConfig(), tau_E=0.0), preprocessed=True)
    return G, tab


def cut(G, tau):
    """Graded graph pruned at tau (mu >= tau kept with its strength), same node set."""
    keep = G.mu >= tau - 1e-12
    return FuzzyGraph(G.n, G.src[keep], G.dst[keep], G.mu[keep], G.labels)


def score_matrix(G, kind):
    n = G.n
    if G.m == 0:
        return np.zeros((n, n))
    if kind == "direct":
        S = np.zeros((n, n)); S[G.src, G.dst] = G.mu
    elif kind == "hop":
        A = sp.csr_matrix((np.ones(G.m), (G.src, G.dst)), shape=(n, n))
        D = shortest_path(A, directed=True, unweighted=True)
        S = np.where(np.isfinite(D), 1.0 / (1.0 + D), 0.0)
    elif kind == "product":
        S, _ = strengths(G, "product"); S = np.maximum(S, 0.0)
    elif kind == "maxmin":
        S, _ = strengths(G, "min"); S = np.maximum(S, 0.0)
    elif kind.startswith("hp"):
        lam = float(kind[2:])
        L = hop_penalised(G, lam)
        S = score_from_length(L)
        fin = np.isfinite(L)
        # rescale to (0, 1] for reachable pairs and 0 for unreachable ones, order unchanged
        if fin.any():
            v = -L[fin]; lo, hi = v.min(), v.max()
            S = np.where(fin, 0.05 + 0.95 * (-L - lo) / max(hi - lo, 1e-12), 0.0)
    else:
        raise ValueError(kind)
    np.fill_diagonal(S, 0.0)
    return S


def candidate_scores(G0, taus=TAUS, scores=SCORES):
    """Yield ((tau, score), matrix) for the candidate set; G0 is the unpruned graph."""
    for t in taus:
        Gt = cut(G0, t)
        for s in scores:
            yield (t, s), score_matrix(Gt, s)


# --------------------------------------------------------------------------- behavioural score
def behavioural_scores(d, node_index, users, min_group=30, max_pairs=20000, seed=2026, pairs=None):
    """beta_L(a, b) for ordered pairs of graph nodes on the learners ``users`` (plan, Section B).
    Returns DataFrame a, b (node ids), beta, nP, nN. If ``pairs`` (array k x 2) is given, the score
    is returned for those pairs (NaN where undefined) instead of a sample."""
    sub = d[d.user_id.isin(set(users))]
    kc = sub["kc"].astype(str).map(node_index)
    sub = sub.assign(node=kc).dropna(subset=["node"])
    sub = sub.assign(node=sub.node.astype(np.int64))
    n = len(node_index)
    u = sub.user_id.to_numpy(); x = sub.node.to_numpy(); y = sub.correct.to_numpy().astype(float)
    # position within learner as time
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size]
    C1 = np.zeros(n * n); S1 = np.zeros(n * n)       # f(a) < f(b): count, sum z_b
    C2 = np.zeros(n * n); S2 = np.zeros(n * n)       # m(a) < f(b)
    Cb = np.zeros(n); Sb = np.zeros(n)               # learners with b: count, sum z_b
    buf1, bz1, buf2, bz2 = [], [], [], []

    def flush():
        if buf1:
            c = np.concatenate(buf1); w = np.concatenate(bz1)
            C1[:] += np.bincount(c, minlength=n * n); S1[:] += np.bincount(c, weights=w, minlength=n * n)
        if buf2:
            c = np.concatenate(buf2); w = np.concatenate(bz2)
            C2[:] += np.bincount(c, minlength=n * n); S2[:] += np.bincount(c, weights=w, minlength=n * n)
        buf1.clear(); bz1.clear(); buf2.clear(); bz2.clear()
    pending = 0
    for i in range(starts.size - 1):
        s, e = starts[i], starts[i + 1]
        xs, ys = x[s:e], y[s:e]
        t = np.arange(e - s)
        order = np.lexsort((t, xs))
        xs_o = xs[order]
        first_mask = np.r_[True, xs_o[1:] != xs_o[:-1]]
        nodes = xs_o[first_mask]; f = t[order][first_mask]; yf = ys[order][first_mask]
        # first correct response per node (inf if none)
        tc = np.where(ys == 1, t, np.inf)
        mfirst = np.full(n, np.inf)
        np.minimum.at(mfirst, xs, tc)
        m = mfirst[nodes]
        z = yf - yf.mean()
        Cb[nodes] += 1; Sb[nodes] += z
        k = nodes.size
        if k < 2:
            continue
        A = np.repeat(nodes, k); B = np.tile(nodes, k)
        fa = np.repeat(f, k); fb = np.tile(f, k); ma = np.repeat(m, k); zb = np.tile(z, k)
        off = A != B
        code = A * n + B
        w1 = off & (fa < fb); w2 = off & (ma < fb)
        buf1.append(code[w1]); bz1.append(zb[w1]); buf2.append(code[w2]); bz2.append(zb[w2])
        pending += int(w1.sum())
        if pending > 20_000_000:
            flush(); pending = 0
    flush()
    a_all = np.repeat(np.arange(n), n); b_all = np.tile(np.arange(n), n)
    nP = C2; sP = S2
    nN = Cb[b_all] - C1; sN = Sb[b_all] - S1
    ok = (nP >= min_group) & (nN >= min_group) & (a_all != b_all)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = sP / nP - sN / nN
    if pairs is not None:
        code = pairs[:, 0] * n + pairs[:, 1]
        return pd.DataFrame({"a": pairs[:, 0], "b": pairs[:, 1], "beta": np.where(ok[code], beta[code], np.nan),
                             "nP": nP[code], "nN": nN[code]})
    idx = np.flatnonzero(ok)
    if idx.size > max_pairs:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_pairs, replace=False))
    return pd.DataFrame({"a": a_all[idx], "b": b_all[idx], "beta": beta[idx], "nP": nP[idx], "nN": nN[idx]})


# --------------------------------------------------------------------------- selection
def _wcorr(Rx, ry, W):
    """Weighted Pearson of fixed rank vectors: Rx (k x p) candidates, ry (p,), W (B x p) weights.
    Returns (B x k)."""
    sw = W.sum(1, keepdims=True)
    mx = (W @ Rx.T) / sw; my = (W @ ry)[:, None] / sw
    exy = (W @ (Rx * ry).T) / sw; exx = (W @ (Rx ** 2).T) / sw; eyy = (W @ ry ** 2)[:, None] / sw
    return (exy - mx * my) / np.sqrt(np.maximum(exx - mx ** 2, 1e-15) * np.maximum(eyy - my ** 2, 1e-15))


def cluster_weights(ca, cb, B, rng):
    """Two-way cluster bootstrap weights over clusters (pair weight = product of endpoint multiplicities)."""
    cl = np.unique(np.r_[ca, cb]); pos = {c: i for i, c in enumerate(cl)}
    ia = np.array([pos[c] for c in ca]); ib = np.array([pos[c] for c in cb])
    M = rng.multinomial(cl.size, np.full(cl.size, 1.0 / cl.size), size=B).astype(float)
    return M[:, ia] * M[:, ib]


def spearman_boot(X, y, ca, cb, B=1000, seed=0):
    """Spearman of every row of X (k x p) with y, and B two-way cluster-bootstrap replicates
    (fixed ranks, weighted). Returns (est (k,), boot (B x k))."""
    R = np.vstack([rankdata(x) for x in X]); ry = rankdata(y)
    est = np.array([np.corrcoef(r, ry)[0, 1] if np.std(r) > 0 else 0.0 for r in R])
    W = cluster_weights(ca, cb, B, np.random.default_rng(seed))
    out = []
    for i in range(0, B, 100):
        out.append(_wcorr(R, ry, W[i:i + 100]))
    bt = np.vstack(out)
    bt = np.nan_to_num(bt)
    return est, bt


def certified_select(est, boot, names, default, alpha=0.05):
    """Certified selection with abstention. est (k,), boot (B x k) of the selection-set quality;
    switch to argmax only if est[c*] - est[d] - z_{1-alpha/K} * sd_boot(c* - d) > 0."""
    K = len(names); d = names.index(default); c = int(np.argmax(est))
    if c == d:
        return names[d], {"switched": False, "lcb": 0.0, "argmax": names[c]}
    diff = boot[:, c] - boot[:, d]
    lcb = (est[c] - est[d]) - norm.ppf(1 - alpha / K) * diff.std(ddof=1)
    ch = names[c] if lcb > 0 else names[d]
    return ch, {"switched": bool(lcb > 0), "lcb": float(lcb), "argmax": names[c], "gain_sel": float(est[c] - est[d])}
