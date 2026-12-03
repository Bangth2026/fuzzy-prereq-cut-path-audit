"""Release 26.0.0 (docs/v38_analysis_plan.md). Shared code: query-event variants (recency window, learner weighting),
the extended threshold grid, two further truth functionals and the world generators of the ablation."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from numba import njit
from v22_common import SCORES
from v24_common import block_of

TAUS_X = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
NAMES_X = [f"{t}|{s}" for t in TAUS_X for s in SCORES]


def query_events_v(d, node_index, users, G=50, window=None, learner_weight=False):
    """As v35_common.query_events, with two variants: `window` keeps a query (a, b) only if a is among the `window`
    concepts first attempted most recently before the first attempt on b; `learner_weight` gives each learner's
    events a total weight of 1. Also returns the number of events per learner (unweighted)."""
    sub = d[d.user_id.isin(set(users))]
    sub = sub.assign(node=sub["kc"].astype(str).map(node_index)).dropna(subset=["node"])
    u = sub.user_id.to_numpy(); x = sub.node.to_numpy().astype(np.int64); y = sub.correct.to_numpy()
    n = len(node_index)
    acc = np.zeros(n * n * G, np.float64)
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size]
    counts = []
    buf, wbuf, pend = [], [], 0
    for i in range(starts.size - 1):
        s, e = starts[i], starts[i + 1]; g = block_of(u[s], G)
        xs, ys = x[s:e], y[s:e]; t = np.arange(e - s)
        order = np.lexsort((t, xs)); xo = xs[order]; fm = np.r_[True, xo[1:] != xo[:-1]]
        nodes = xo[fm]; f = t[order][fm]; yf = ys[order][fm]
        o2 = np.argsort(f, kind="stable"); nodes, f, yf = nodes[o2], f[o2], yf[o2]       # by first-attempt time
        if nodes.size < 2 or not (yf == 0).any():
            counts.append(0); continue
        fpos = np.flatnonzero(yf == 0)
        if window is None:
            A = np.concatenate([nodes[:p] for p in fpos]); Bn = np.repeat(nodes[fpos], fpos)
        else:
            A = np.concatenate([nodes[max(0, p - window):p] for p in fpos])
            Bn = np.repeat(nodes[fpos], np.minimum(fpos, window))
        m = A.size; counts.append(m)
        if m == 0:
            continue
        buf.append((A * n + Bn) * G + g); wbuf.append(np.full(m, 1.0 / m if learner_weight else 1.0)); pend += m
        if pend > 20_000_000:
            acc += np.bincount(np.concatenate(buf), weights=np.concatenate(wbuf), minlength=acc.size); buf, wbuf, pend = [], [], 0
    if buf:
        acc += np.bincount(np.concatenate(buf), weights=np.concatenate(wbuf), minlength=acc.size)
    c = np.array(counts); cpos = np.sort(c[c > 0])[::-1]
    stats = {"learners_with_events": int(cpos.size), "median": float(np.median(cpos)) if cpos.size else 0.0,
             "p90": float(np.quantile(cpos, 0.9)) if cpos.size else 0.0,
             "share_top10": float(cpos[:max(1, int(np.ceil(0.1 * cpos.size)))].sum() / cpos.sum()) if cpos.size else 0.0}
    return sp.csr_matrix(acc.reshape(n * n, G)), stats


def truth_extra(mats, tt, allp, n):
    """Q_auc (ancestor vs other ordered pairs) and Q_p3 (precision at 3 per concept b with an ancestor)."""
    anc = tt > 0
    T = np.zeros((n, n), bool); T[allp[anc, 0], allp[anc, 1]] = True
    cols = np.flatnonzero(T.any(axis=0))
    out = {}
    for nm, M in mats.items():
        x = M[allp[:, 0], allp[:, 1]]
        qa = float(roc_auc_score(anc, x)) if anc.any() and (~anc).any() and np.std(x) > 0 else 0.5
        Mm = M.copy(); np.fill_diagonal(Mm, 0.0)
        sub = Mm[:, cols]
        top = np.argpartition(-sub, 2, axis=0)[:3]                        # 3 x |cols|
        val = np.take_along_axis(sub, top, axis=0)
        hit = T[:, cols][top, np.arange(cols.size)[None, :]] & (val > 0)
        out[nm] = {"Q_auc": qa, "Q_p3": float(hit.sum(axis=0).mean() / 3.0) if cols.size else 0.0}
    return out


def spearman_truth(mats, tt, allp):
    out = {}
    for nm, M in mats.items():
        x = M[allp[:, 0], allp[:, 1]]
        out[nm] = float(spearmanr(x, tt).statistic) if np.std(x) > 0 else 0.0
    return out


# ---------------------------------------------------------------- correctness models and DAG generators

@njit(cache=True)
def regen_logistic(kc, starts, pptr, pidx, pw, K, theta, rnd1, rnd2):
    """Tier-2 model (docs/v37_analysis_plan.md)."""
    y = np.zeros(kc.size, np.int8)
    for s in range(starts.size - 1):
        mastered = np.zeros(K, np.bool_)
        th = theta[s]
        for t in range(starts[s], starts[s + 1]):
            k = kc[t]; pen = 0.0
            for j in range(pptr[k], pptr[k + 1]):
                if not mastered[pidx[j]]:
                    pen += pw[j]
            z = th + 2.0 * mastered[k] - 1.0 - 1.5 * pen
            y[t] = 1 if rnd1[t] < 1.0 / (1.0 + np.exp(-z)) else 0
            if not mastered[k] and rnd2[t] < 0.35 * np.exp(-pen):
                mastered[k] = True
    return y


@njit(cache=True)
def regen_irtbkt(kc, starts, pptr, pidx, pw, K, theta, bk, rnd1, rnd2):
    """Second model (docs/v38_analysis_plan.md, B): fitted KC difficulty, BKT-style transition."""
    y = np.zeros(kc.size, np.int8)
    for s in range(starts.size - 1):
        mastered = np.zeros(K, np.bool_)
        th = theta[s]
        for t in range(starts[s], starts[s + 1]):
            k = kc[t]; pen = 0.0
            for j in range(pptr[k], pptr[k + 1]):
                if not mastered[pidx[j]]:
                    pen += pw[j]
            z = th - bk[k] + 1.5 * mastered[k] - 1.5 * pen
            y[t] = 1 if rnd1[t] < 1.0 / (1.0 + np.exp(-z)) else 0
            if not mastered[k] and rnd2[t] < 0.2 * np.exp(-pen):
                mastered[k] = True
    return y


def median_first_order(base, kc, K, rng):
    pos = base.groupby("user_id", sort=False).cumcount().to_numpy()
    first = base.assign(p=pos, k=kc).groupby(["user_id", "k"]).p.min().reset_index()
    med = first.groupby("k").p.median().reindex(range(K)).fillna(first.p.max()).to_numpy()
    return np.argsort(med + 1e-6 * rng.random(K))


def dag_global(order, rng):
    K = order.size; rank = np.empty(K, int); rank[order] = np.arange(K)
    src, dst, w = [], [], []
    for c in range(K):
        earlier = order[:rank[c]]
        if earlier.size == 0:
            continue
        for p in set(rng.choice(earlier, size=min(earlier.size, rng.integers(1, 4)), replace=False).tolist()):
            src.append(p); dst.append(c); w.append(float(rng.uniform(0.3, 1.0)))
    return np.array(src, int), np.array(dst, int), np.array(w), rank


def dag_community(order, rng, B=8, p_comm=0.85):
    """Community DAG of the stylised simulator, laid on the given order: contiguous blocks of `order` are the
    communities; parents inside the community (earlier in the order) with probability p_comm, otherwise among the last
    3K/B concepts of earlier communities."""
    K = order.size; rank = np.empty(K, int); rank[order] = np.arange(K)
    comm_r = np.minimum((np.arange(K) * B) // K, B - 1)              # community of each rank
    src, dst, w = [], [], []
    for r in range(K):
        pos_in = np.flatnonzero((comm_r == comm_r[r]) & (np.arange(K) < r))
        pos_out = np.flatnonzero(comm_r < comm_r[r])
        chosen = set()
        for _ in range(rng.integers(1, 4)):
            if pos_in.size and (rng.random() < p_comm or pos_out.size == 0):
                chosen.add(int(rng.choice(pos_in)))
            elif pos_out.size:
                chosen.add(int(rng.choice(pos_out[-3 * (K // B):])))
        for p in chosen:
            src.append(order[p]); dst.append(order[r]); w.append(float(rng.uniform(0.3, 1.0)))
    return np.array(src, int), np.array(dst, int), np.array(w), rank


def csr_parents(src, dst, w, K):
    o = np.argsort(dst, kind="stable"); pidx = src[o]; pw = w[o]
    pptr = np.zeros(K + 1, np.int64); np.add.at(pptr, dst + 1, 1); pptr = np.cumsum(pptr)
    return pptr, pidx, pw
