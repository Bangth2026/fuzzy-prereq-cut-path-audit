#!/usr/bin/env python3
"""Release 11.0.0 (docs/v25_analysis_plan.md): selection without labels evaluated against relevance judgements on
MovieLens-1M. Proxy = held-out interactions (AUC of consumed vs never-rated movies); judgements = explicit ratings
(nDCG@10 with gain 2^r - 1). Writes results/v25/movielens.json."""
from __future__ import annotations
import hashlib, json, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.construction import ConstructionConfig, preprocess  # noqa: E402
from heldout_transitions import split_id  # noqa: E402
from v22_common import TAUS, SCORES, build_graph, cut, score_matrix  # noqa: E402
from v24_common import SELECTORS, select  # noqa: E402

RAW = "data/raw/ml1m/ratings.dat"
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}


def half(uid):
    return int(hashlib.md5(("h2" + str(uid)).encode()).hexdigest()[:8], 16) % 2


def useed(uid):
    return int(hashlib.md5(("neg" + str(uid)).encode()).hexdigest()[:8], 16)


def load():
    r = pd.read_csv(RAW, sep="::", engine="python", names=["user_id", "movie", "rating", "ts"])
    r["row"] = np.arange(len(r))
    r = r.sort_values(["user_id", "ts", "row"])
    log = pd.DataFrame({"user_id": r.user_id.to_numpy(), "kc": r.movie.astype(str).to_numpy(),
                        "correct": (r.rating >= 4).astype(int).to_numpy(), "order": np.arange(len(r))})
    d = preprocess(log, ConstructionConfig()); d["kc"] = d["kc"].astype(str)
    d["split"] = d.user_id.map(split_id)
    return d, r


def tasks(r, users, idx):
    """Per held-out user: seed node ids, target node ids, ratings, negative node ids."""
    allnodes = np.arange(len(idx)); out = []
    for u, g in r[r.user_id.isin(set(users))].groupby("user_id", sort=True):
        m = g.movie.astype(str).to_numpy(); rt = g.rating.to_numpy()
        k = m.size // 2
        first, second, rsec = m[:k], m[k:], rt[k:]
        s = np.array([idx[x] for x in first[-20:] if x in idx])
        keep = [(idx[x], y) for x, y in zip(second[:100], rsec[:100]) if x in idx]
        if s.size < 10 or len(keep) < 10:
            continue
        L = np.array([a for a, _ in keep]); R = np.array([b for _, b in keep])
        seen = set(idx[x] for x in m if x in idx)
        pool = np.array([v for v in allnodes if v not in seen])
        neg = np.random.default_rng(useed(u)).choice(pool, size=min(100, pool.size), replace=False)
        out.append((u, s, L, R, neg))
    return out


def per_user(M, T):
    """Proxy AUC and nDCG@10 per user for one score matrix."""
    auc = np.empty(len(T)); ndcg = np.empty(len(T))
    for i, (u, s, L, R, neg) in enumerate(T):
        sc_L = M[np.ix_(s, L)].max(0); sc_N = M[np.ix_(s, neg)].max(0)
        gt = (sc_L[:, None] > sc_N[None, :]).mean(); eq = (sc_L[:, None] == sc_N[None, :]).mean()
        auc[i] = gt + 0.5 * eq
        sc = np.r_[sc_L, sc_N]; gain = np.r_[2.0 ** R - 1, np.zeros(neg.size)]
        jit = np.random.default_rng(useed(u) + 1).random(sc.size)
        order = np.lexsort((jit, -sc))[:10]
        dcg = (gain[order] / np.log2(np.arange(2, 12))).sum()
        ideal = np.sort(gain)[::-1][:10]; idcg = (ideal / np.log2(np.arange(2, 12))).sum()
        ndcg[i] = dcg / idcg
    return auc, ndcg


def user_boot(P, B=1000, seed=0):
    rng = np.random.default_rng(seed); n = P.shape[1]
    I = rng.integers(0, n, (B, n))
    return np.stack([P[:, i].mean(1) for i in I])


def main():
    t0 = time.time(); os.makedirs("results/v25", exist_ok=True)
    d, r = load()
    G0, _ = build_graph(d[d.split == "train"], "transition")
    idx = {l: i for i, l in enumerate(G0.labels)}
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    T = [tasks(r, held[hh == k], idx) for k in (0, 1)]
    AUC = [np.zeros((40, len(T[k]))) for k in (0, 1)]; ND = [np.zeros((40, len(T[k]))) for k in (0, 1)]
    for j, n in enumerate(NAMES):
        t, s = n.split("|"); M = score_matrix(cut(G0, float(t)), s).astype(np.float32)
        for k in (0, 1):
            AUC[k][j], ND[k][j] = per_user(M, T[k])
        print(n, round(AUC[0][j].mean(), 4), round(ND[0][j].mean(), 4), flush=True)
    rec = {"n_users": int(d.user_id.nunique()), "n_movies_graph": int(G0.n), "n_links": int(G0.m), "links_0.2": int(cut(G0, 0.2).m),
           "held_users": [int((hh == k).sum()) for k in (0, 1)], "task_users": [len(T[0]), len(T[1])],
           "proxy": [dict(zip(NAMES, map(float, AUC[k].mean(1)))) for k in (0, 1)],
           "judgement": [dict(zip(NAMES, map(float, ND[k].mean(1)))) for k in (0, 1)], "folds": []}
    for k in (0, 1):
        sk, ek = k, 1 - k
        est = AUC[sk].mean(1); boot = user_boot(AUC[sk], seed=7 + k)
        ev = ND[ek].mean(1); evp = AUC[ek].mean(1)
        bp = user_boot(AUC[ek], seed=17 + k); bj = user_boot(ND[ek], seed=17 + k)
        ag = [spearmanr(bp[i], bj[i]).statistic for i in range(1000)]
        f = {"agreement": float(spearmanr(evp, ev).statistic), "agreement_ci": [float(np.nanpercentile(ag, 2.5)), float(np.nanpercentile(ag, 97.5))],
             "best_judgement": NAMES[int(np.argmax(ev))], "best_judgement_value": float(ev.max()), "selectors": {}}
        for dn, dv in DEFAULTS.items():
            di = NAMES.index(dv)
            for m in SELECTORS:
                ch, info = select(m, est, boot, NAMES, dv); ci = NAMES.index(ch)
                diff = ND[ek][ci] - ND[ek][di]; g = float(diff.mean()); se = float(diff.std(ddof=1) / np.sqrt(diff.size)) if ch != dv else 0.0
                f["selectors"][f"{dn}|{m}"] = {"choice": ch, "switched": info["switched"], "judgement_gain": g, "se": se,
                                               "proxy_gain": float(evp[ci] - evp[di]), "regret": float(ev.max() - ev[ci]),
                                               "harm_0.001": bool(info["switched"] and g < -0.001), "harm_1se": bool(info["switched"] and g < -se)}
        rec["folds"].append(f)
    rec["seconds"] = round(time.time() - t0)
    json.dump(rec, open("results/v25/movielens.json", "w"), indent=1)
    for k, f in enumerate(rec["folds"]):
        print("fold", k, round(f["agreement"], 3), f["agreement_ci"], f["best_judgement"], round(f["best_judgement_value"], 4))
        for key, s in f["selectors"].items():
            print("  ", key, s["choice"], s["switched"], round(s["judgement_gain"], 4), round(s["se"], 4), s["harm_0.001"], s["harm_1se"])


if __name__ == "__main__":
    main()
