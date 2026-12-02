"""Release 23.0.0 (docs/v35_analysis_plan.md). Coverage-order factorised certified selection.

Stage 1 (coverage, no criterion value): query events are the first-attempt failures of the held-out learners of the
selection half; each failure on b by a learner who responded to a earlier gives one query event (a, b), the pair a
tutor would consider when it walks back from the failed b. The coverage of a threshold tau is the share of query events
whose pair is reachable by a path in the graph pruned at tau. Coverage does not increase with tau, so the hypotheses
H_tau: coverage(tau) < c are tested in increasing order of tau at level alpha each (fixed-sequence testing, family-wise
error alpha) with a one-sided percentile bound from a learner-block bootstrap; tau* is the largest threshold whose
hypothesis is rejected. The anchor is tau*|s_d, where s_d is the path score of the declared default.

Stage 2 (order): candidates are all thresholds tau <= tau* with every path score. The criterion is the Spearman
correlation with beta over U, the beta pairs of the selection half that the anchor reaches; every admissible
candidate reaches U at least through a path. StepM (Romano-Wolf) with the learner-and-concept bootstrap tests every
admissible candidate against the anchor. A certified winner must also pass a reversed-pair gate on the selection half
(its correlation with beta of the reversed pairs on U must be below its correlation with beta); otherwise, or when
|U| < 50, the anchor is kept.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from v22_common import SCORES, cut, score_matrix, behavioural_scores
from v24_common import beta_blocks, boot_lc, select, block_of

TAUS_EXT = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
NAMES_EXT = [f"{t}|{s}" for t in TAUS_EXT for s in SCORES]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}
TARGETS = (0.90, 0.95, 0.99)
ALPHA = 0.05


def query_events(d, node_index, users, G=50):
    """Sparse (n*n) x G matrix of query-event counts per learner block (G blocks by learner hash)."""
    sub = d[d.user_id.isin(set(users))]
    sub = sub.assign(node=sub["kc"].astype(str).map(node_index)).dropna(subset=["node"])
    u = sub.user_id.to_numpy(); x = sub.node.to_numpy().astype(np.int64); y = sub.correct.to_numpy()
    n = len(node_index)
    acc = np.zeros(n * n * G, np.int32)
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size]
    buf, pend = [], 0
    for i in range(starts.size - 1):
        s, e = starts[i], starts[i + 1]; g = block_of(u[s], G)
        xs, ys = x[s:e], y[s:e]; t = np.arange(e - s)
        order = np.lexsort((t, xs)); xo = xs[order]; fm = np.r_[True, xo[1:] != xo[:-1]]
        nodes = xo[fm]; f = t[order][fm]; yf = ys[order][fm]
        fl = yf == 0
        if not fl.any() or nodes.size < 2:
            continue
        fail = nodes[fl]; ff = f[fl]
        A = np.repeat(nodes, fail.size); fa = np.repeat(f, fail.size)
        Bn = np.tile(fail, nodes.size); fb = np.tile(ff, nodes.size)
        k = fa < fb
        if k.any():
            buf.append((A[k] * n + Bn[k]) * G + g); pend += int(k.sum())
        if pend > 20_000_000:
            acc += np.bincount(np.concatenate(buf), minlength=acc.size).astype(np.int32); buf, pend = [], 0
    if buf:
        acc += np.bincount(np.concatenate(buf), minlength=acc.size).astype(np.int32)
    return sp.csr_matrix(acc.reshape(n * n, G).astype(float))


def reach_matrices(G0, taus=TAUS_EXT):
    return {t: score_matrix(cut(G0, t), "hop") > 0 for t in taus}


def coverage_stage(M, reach, B=1000, seed=11, targets=TARGETS, alpha=ALPHA):
    """Coverage of every threshold on the query events, its one-sided (1 - alpha) lower bound from a learner-block
    bootstrap, and tau* for each target by fixed-sequence testing."""
    rng = np.random.default_rng(seed)
    G = M.shape[1]
    tot = np.asarray(M.sum(axis=0)).ravel()                     # events per block
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=B).astype(float)
    out = {"n_events": int(tot.sum()), "coverage": {}, "lower": {}, "tau_star": {}}
    covb = {}
    for t, R in reach.items():
        hit = np.asarray(M.T @ R.ravel().astype(float)).ravel()   # covered events per block
        out["coverage"][str(t)] = float(hit.sum() / max(tot.sum(), 1))
        rep = (W @ hit) / np.maximum(W @ tot, 1)
        lb = float(np.quantile(rep, alpha))
        out["lower"][str(t)] = lb; covb[t] = lb
    for c in targets:
        ts = None
        for t in sorted(reach):                                  # fixed sequence, increasing tau
            if covb[t] >= c:
                ts = t
            else:
                break
        out["tau_star"][str(c)] = ts if ts is not None else min(reach)
    return out


def order_stage(d, idx, users, sel, mats, reach, tau_star, default, seed=0, B=1000):
    """Stage 2 on the selection half. sel: DataFrame of beta pairs (a, b, beta). Returns choice and diagnostics."""
    sc = default.split("|")[1]
    anchor = f"{tau_star}|{sc}"
    a, b = sel.a.to_numpy(), sel.b.to_numpy()
    U = reach[tau_star][a, b]
    info = {"anchor": anchor, "n_U": int(U.sum()), "certified": [], "gate": None}
    if U.sum() < 50:
        info["reason"] = "U < 50"
        return anchor, info
    adm = [n for n in NAMES_EXT if float(n.split("|")[0]) <= tau_star + 1e-12]
    prs = np.c_[a[U], b[U]]
    X = np.vstack([mats[n][prs[:, 0], prs[:, 1]] for n in adm])
    blk = beta_blocks(d, idx, users, prs)
    ok = blk["ok"]
    if ok.sum() < 50:
        info["reason"] = "defined < 50"
        return anchor, info
    blk = {k: (v[ok] if hasattr(v, "shape") and v.shape[0] == len(ok) else v) for k, v in blk.items()}
    X = X[:, ok]; prs = prs[ok]
    est, boot = boot_lc(X, blk, prs[:, 0], prs[:, 1], B=B, seed=31 + seed)
    ch, si = select("stepm", est, boot, adm, anchor)
    info.update({"n_certified": si["n_certified"], "argmax": si["argmax"], "est": dict(zip(adm, map(float, est)))})
    if ch == anchor:
        return anchor, info
    rev = behavioural_scores(d, idx, users, pairs=np.c_[prs[:, 1], prs[:, 0]]).beta.to_numpy()
    okr = np.isfinite(rev)
    x = mats[ch][prs[okr, 0], prs[okr, 1]]
    fwd = float(spearmanr(x, blk["beta"][okr]).statistic) if np.std(x) > 0 else 0.0
    bwd = float(spearmanr(x, rev[okr]).statistic) if np.std(x) > 0 else 0.0
    info["gate"] = {"forward": fwd, "reversed": bwd, "n": int(okr.sum())}
    if okr.sum() >= 50 and bwd >= fwd:
        info["reason"] = "gate"
        return anchor, info
    return ch, info


def truth_components(mats, S_true_pairs, allp, reach_hop_min):
    """Per candidate: true quality Q, coverage of ancestor pairs, share of reached pairs that are ancestors, order on
    the pairs reached by the most pruned threshold (common support) and on its own reach."""
    tt = S_true_pairs; anc = tt > 0
    cs = reach_hop_min[allp[:, 0], allp[:, 1]]
    out = {}
    for n, M in mats.items():
        x = M[allp[:, 0], allp[:, 1]]; r = x > 0
        q = float(spearmanr(x, tt).statistic) if np.std(x) > 0 else 0.0
        oc = float(spearmanr(x[cs], tt[cs]).statistic) if cs.sum() > 10 and np.std(x[cs]) > 0 and np.std(tt[cs]) > 0 else None
        oo = float(spearmanr(x[r], tt[r]).statistic) if r.sum() > 10 and np.std(x[r]) > 0 and np.std(tt[r]) > 0 else None
        out[n] = {"Q": q, "cov_anc": float(r[anc].mean()) if anc.any() else None,
                  "prec": float(anc[r].mean()) if r.any() else None, "order_common": oc, "order_own": oo,
                  "reach_share": float(r.mean())}
    return out
