#!/usr/bin/env python3
"""Release 8.0.0, E10 of docs/v22_preregistration.md: a non-educational navigation log with external tasks.

Data: Wikispeedia (West & Leskovec, 2012), SNAP release wikispeedia_paths-and-graph.tar.gz, files
paths_finished.tsv, paths_unfinished.tsv, categories.tsv, expected in data/raw/wikispeedia/.
A player is a hashed IP address; players are split 70/10/20 by the hash rule of release 4.

Construction: the transition construction of the manuscript applied to clicks. A path is resolved with
its back-clicks ('<'): a move is a click from the current article to a new article; back-clicks are not
moves. T(a -> b) counts moves; asym and pref as in the manuscript; mu = min(asym, pref); a pair is kept
when T(a->b) + T(b->a) >= support and T(a->b) > T(b->a). Support = the smallest value in {5, 10, 20} for
which the training graph has at least 500 nodes (training graph only).

Tasks on test players (selection on validation players):
  next   next-click recommendation: candidates ranked by the score from the current article; MRR
         (expected reciprocal rank under random ties), with the training bigram as a reference;
  path   for every article x on a finished path with target t, the number of clicks the player still
         made until t; criterion = minus its mean over occurrences of (x, t), pairs with >= 3 occurrences;
         quality = Spearman of the score of (x, t) with the criterion;
  rating the difficulty rating (1-5) players gave to finished games, against the score of (source, target);
  group  ARI of the Leiden partition (graded graph vs its support, best of 3 seeds) with the top-level
         category of the article.
Writes results/v22/wikispeedia.json.
"""
from __future__ import annotations
import json, os, sys, urllib.parse
from collections import defaultdict
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score as ari
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from v22_common import TAUS, SCORES, DEFAULT, cut, score_matrix, spearman_boot, certified_select  # noqa: E402
from heldout_transitions import split_id, rank_stats  # noqa: E402
from fuzzykg.graph import FuzzyGraph  # noqa: E402
from fuzzykg.audit import _leiden  # noqa: E402
from fuzzykg import fuzzy_modularity  # noqa: E402

RAW = "data/raw/wikispeedia"
OUT = "results/v22/wikispeedia.json"


def read_paths():
    rows = []
    for fn, fin in (("paths_finished.tsv", True), ("paths_unfinished.tsv", False)):
        with open(os.path.join(RAW, fn), encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                p = line.rstrip("\n").split("\t")
                if fin:
                    ip, ts, dur, path, rating = p[0], p[1], p[2], p[3], p[4]
                    target = None
                else:
                    ip, ts, dur, path, target = p[0], p[1], p[2], p[3], p[4]
                    rating = "NULL"
                toks = [urllib.parse.unquote(t) for t in path.split(";")]
                rows.append({"ip": ip, "ts": int(ts), "finished": fin, "toks": toks,
                             "rating": None if rating == "NULL" else int(rating), "target": urllib.parse.unquote(target) if target else toks[-1]})
    return rows


def moves_of(toks):
    """(from, to) forward clicks and the resolved sequence of visited articles with click indices."""
    stack, mv, visits = [], [], []
    for i, t in enumerate(toks):
        if t == "<":
            if len(stack) > 1:
                stack.pop()
            visits.append((stack[-1], i))
            continue
        if stack:
            mv.append((stack[-1], t))
        stack.append(t); visits.append((t, i))
    return mv, visits


def build(moves, support):
    T = defaultdict(int)
    for a, b in moves:
        if a != b:
            T[(a, b)] += 1
    rowmax = defaultdict(int)
    for (a, b), c in T.items():
        rowmax[a] = max(rowmax[a], c)
    rows = []
    for (a, b), f in T.items():
        bk = T.get((b, a), 0)
        if f + bk >= support and f > bk:
            asym = 2 * f / (f + bk) - 1; pref = f / rowmax[a]
            rows.append((a, b, min(asym, pref)))
    labels = sorted({x for r in rows for x in r[:2]}); idx = {l: i for i, l in enumerate(labels)}
    src = np.array([idx[r[0]] for r in rows]); dst = np.array([idx[r[1]] for r in rows]); mu = np.array([r[2] for r in rows])
    return FuzzyGraph(len(labels), src, dst, mu, labels), idx, T


def main():
    rows = read_paths()
    for r in rows:
        r["split"] = split_id(r["ip"])
    train_moves = [m for r in rows if r["split"] == "train" for m in moves_of(r["toks"])[0]]
    support = None
    # the smallest support with >= 500 nodes (tried in increasing order)
    for s in (5, 10, 20):
        G, idx, T = build(train_moves, s)
        if G.n >= 500:
            support = s; break
    res = {"support": support, "n_nodes": int(G.n), "n_edges_unpruned": int(G.m),
           "edges_by_tau": {str(t): int((G.mu >= t - 1e-12).sum()) for t in TAUS},
           "players": {k: int(len({r['ip'] for r in rows if r['split'] == k})) for k in ("train", "val", "test")},
           "games": {k: int(sum(r["split"] == k for r in rows)) for k in ("train", "val", "test")}}
    names = [f"{t}|{s}" for t in TAUS for s in SCORES]; dname = f"{DEFAULT[0]}|{DEFAULT[1]}"
    def all_mats():
        for t in TAUS:
            Gt = cut(G, t)
            for s in SCORES:
                yield f"{t}|{s}", score_matrix(Gt, s)
    # bigram on training moves restricted to graph nodes
    Bg = np.zeros((G.n, G.n), np.float32)
    for (a, b), c in T.items():
        if a in idx and b in idx and a != b:
            Bg[idx[a], idx[b]] = c

    def path_pairs(split):
        acc = defaultdict(list)
        for r in rows:
            if r["split"] != split or not r["finished"]:
                continue
            _, visits = moves_of(r["toks"]); t = r["toks"][-1]; L = len(r["toks"]) - 1
            for x, i in visits:
                if x != t and x in idx and t in idx:
                    acc[(idx[x], idx[t])].append(L - i)
        k = [(a, b, -np.mean(v)) for (a, b), v in acc.items() if len(v) >= 3]
        return np.array([x[0] for x in k]), np.array([x[1] for x in k]), np.array([x[2] for x in k])

    def next_trans(split):
        s, t, u = [], [], []
        for r in rows:
            if r["split"] != split:
                continue
            for a, b in moves_of(r["toks"])[0]:
                if a in idx and b in idx and a != b:
                    s.append(idx[a]); t.append(idx[b]); u.append(r["ip"])
        return np.array(s), np.array(t), np.array(u)

    def rating_pairs(split):
        k = [(idx[r["toks"][0]], idx[r["toks"][-1]], -r["rating"]) for r in rows
             if r["split"] == split and r["finished"] and r["rating"] is not None and r["toks"][0] in idx and r["toks"][-1] in idx and r["toks"][0] != r["toks"][-1]]
        return np.array([x[0] for x in k]), np.array([x[1] for x in k]), np.array([x[2] for x in k], float)

    # ---- task data
    TK = {task: (fn("val"), fn("test")) for task, fn in (("path", path_pairs), ("rating", rating_pairs))}
    vs, vt, vu = next_trans("val"); ts_, tt, tu = next_trans("test")

    def per_learner_rr(S, s, t, u):
        rr, _ = rank_stats(S, s, t)
        df = pd.DataFrame({"u": u, "rr": rr}); return df.groupby("u", sort=True).rr.mean()
    X = {task: ([], []) for task in TK}; val_per, test_mrr = {}, {}
    for n, S in all_mats():
        for task, ((va, vb, _), (ta, tb, _)) in TK.items():
            X[task][0].append(S[va, vb]); X[task][1].append(S[ta, tb])
        S = S.copy(); np.fill_diagonal(S, -1.0)
        val_per[n] = per_learner_rr(S, vs, vt, vu); test_mrr[n] = float(per_learner_rr(S, ts_, tt, tu).mean())
        print(n, end=" ", flush=True)
    np.fill_diagonal(Bg, -1.0)
    test_mrr["bigram"] = float(per_learner_rr(Bg, ts_, tt, tu).mean())
    val_bigram = float(per_learner_rr(Bg, vs, vt, vu).mean())
    print()
    for task, ((va, vb, vy), (ta, tb, ty)) in TK.items():
        Xv = np.vstack(X[task][0]); Xt = np.vstack(X[task][1])
        est, boot = spearman_boot(Xv, vy, va, vb, B=1000, seed=11)
        test = np.array([spearmanr(x, ty).statistic if np.std(x) > 0 else 0.0 for x in Xt])
        bcv = names[int(np.argmax(est))]; csa, info = certified_select(est, boot, names, dname)
        res[task] = {"n_val": int(vy.size), "n_test": int(ty.size), "val_rho": dict(zip(names, map(float, est))),
                     "test_rho": dict(zip(names, map(float, test))), "argmax": bcv, "csa": csa, "csa_info": info,
                     "best_on_test": names[int(np.argmax(test))],
                     "test": {"default": float(test[names.index(dname)]), "argmax": float(test[names.index(bcv)]),
                              "csa": float(test[names.index(csa)]), "best": float(test.max()),
                              "graded_unpruned_product": float(test[names.index("0.0|product")])}}
        print(task, res[task]["n_val"], res[task]["n_test"], bcv, csa, {k: round(v, 3) for k, v in res[task]["test"].items()}, flush=True)
    # ---- next-click
    V = np.vstack([val_per[n].to_numpy() for n in names])  # candidates x val players
    est = V.mean(1); rng = np.random.default_rng(12)
    I = rng.integers(0, V.shape[1], (1000, V.shape[1])); boot = np.stack([V[:, i].mean(1) for i in I])
    bcv = names[int(np.argmax(est))]; csa, info = certified_select(est, boot, names, dname)
    tv = np.array([test_mrr[n] for n in names])
    res["next"] = {"val_mrr": dict(zip(names, map(float, est))), "val_bigram": val_bigram, "test_mrr": test_mrr, "argmax": bcv, "csa": csa, "csa_info": info,
                   "best_on_test": names[int(np.argmax(tv))],
                   "test": {"default": test_mrr[dname], "argmax": test_mrr[bcv], "csa": test_mrr[csa], "best": float(tv.max()),
                            "graded_unpruned_product": test_mrr["0.0|product"], "bigram": test_mrr["bigram"]},
                   "n_val_transitions": int(vs.size), "n_test_transitions": int(ts_.size)}
    print("next", bcv, csa, {k: round(v, 4) for k, v in res["next"]["test"].items()}, flush=True)
    # ---- grouping
    cat = {}
    with open(os.path.join(RAW, "categories.tsv"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            a, c = line.rstrip("\n").split("\t")
            a = urllib.parse.unquote(a)
            cat.setdefault(a, c.split(".")[1] if c.count(".") >= 1 else c)
    gl = np.array([cat.get(l) for l in G.labels], dtype=object); has = np.array([x is not None for x in gl])
    codes = pd.factorize(pd.Series(gl[has]).astype(str))[0]
    grp = {}
    for t in (0.0, 0.2):
        Gt = cut(G, t); Gs = FuzzyGraph(Gt.n, Gt.src, Gt.dst, np.ones(Gt.m))
        pF = max([_leiden(Gt, s) for s in range(3)], key=lambda p: fuzzy_modularity(Gt, p))
        pS = max([_leiden(Gs, s) for s in range(3)], key=lambda p: fuzzy_modularity(Gs, p))
        rng = np.random.default_rng(13); row = []
        for d in range(10):
            mu = Gt.mu.copy(); order = np.argsort(Gt.src, kind="stable")
            for blk in np.split(order, np.flatnonzero(np.diff(Gt.src[order])) + 1):
                if blk.size > 1:
                    mu[blk] = mu[rng.permutation(blk)]
            Hr = FuzzyGraph(Gt.n, Gt.src, Gt.dst, mu)
            pr = max([_leiden(Hr, s) for s in range(3)], key=lambda p: fuzzy_modularity(Hr, p))
            row.append(ari(codes, pr[has]))
        grp[str(t)] = {"ari_graded": float(ari(codes, pF[has])), "ari_support": float(ari(codes, pS[has])),
                       "V": float(ari(codes, pF[has]) - ari(codes, pS[has])), "ari_row_null_mean": float(np.mean(row)),
                       "V_res": float(ari(codes, pF[has]) - np.mean(row)), "row_null_sd": float(np.std(row, ddof=1)),
                       "categories": int(len(set(codes)))}
    res["group"] = grp
    print("group", grp, flush=True)
    os.makedirs("results/v22", exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
