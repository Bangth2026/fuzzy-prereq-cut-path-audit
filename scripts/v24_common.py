#!/usr/bin/env python3
"""Release 10.0.0 (docs/v24_analysis_plan.md): learner-and-concept bootstrap, StepM selector, beta variants,
and loaders for two more logs (ASSISTments 2012, Eedi tasks 1-2)."""
from __future__ import annotations
import hashlib, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.construction import ConstructionConfig, preprocess  # noqa: E402
from heldout_transitions import split_id  # noqa: E402
import v22_common as V  # noqa: E402
from v23_common import select as select23, SELECTORS as SEL23  # noqa: E402

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"
SELECTORS = SEL23 + ["stepm"]


# ----------------------------------------------------------------------------- loaders
def _load_eedi12():
    """Eedi, NeurIPS 2020 Education Challenge tasks 1-2: KC = level-3 subject of a question, order = time answered
    (ties by AnswerId). Read in chunks with compact types."""
    import ast
    root = RAW / "eedi"
    q = pd.read_csv(root / "metadata" / "question_metadata_task_1_2.csv")
    s = pd.read_csv(root / "metadata" / "subject_metadata.csv", encoding="utf-8-sig")
    lvl = dict(zip(s.SubjectId, s.Level))
    def leaf(lst):
        l3 = [x for x in ast.literal_eval(lst) if lvl.get(x) == 3]
        return l3[0] if l3 else -1
    qk = np.full(int(q.QuestionId.max()) + 1, -1, np.int32); qk[q.QuestionId.to_numpy()] = q.SubjectId.map(leaf).to_numpy()
    ts = None
    for c in pd.read_csv(root / "metadata" / "answer_metadata_task_1_2.csv", usecols=["AnswerId", "DateAnswered"], chunksize=2_000_000):
        c = c.dropna(); aid = c.AnswerId.to_numpy().astype(np.int64)
        t = (pd.to_datetime(c.DateAnswered).astype("int64") // 10**9).to_numpy()
        if ts is None or aid.max() >= ts.size:
            new = np.full(max(aid.max() + 1, 0 if ts is None else ts.size), -1, np.int64)
            if ts is not None:
                new[:ts.size] = ts
            ts = new
        ts[aid] = t
    parts = []
    for c in pd.read_csv(root / "train_data" / "train_task_1_2.csv", usecols=["QuestionId", "UserId", "AnswerId", "IsCorrect"],
                         dtype={"QuestionId": np.int32, "UserId": np.int32, "AnswerId": np.int64, "IsCorrect": np.int8}, chunksize=2_000_000):
        k = qk[c.QuestionId.to_numpy()]; aid = c.AnswerId.to_numpy()
        t = np.where(aid < ts.size, ts[np.minimum(aid, ts.size - 1)], -1)
        ok = (k >= 0) & (t >= 0)
        parts.append(pd.DataFrame({"user_id": c.UserId.to_numpy()[ok].astype(np.int64), "kc": k[ok].astype(np.int32),
                                   "correct": c.IsCorrect.to_numpy()[ok], "order": t[ok] * 10**8 + aid[ok] % 10**8}))
    out = pd.concat(parts, ignore_index=True); del parts
    out["kc"] = out.kc.astype(str).astype("category")
    return out.sort_values(["user_id", "order"]).reset_index(drop=True)


def load_log(rel, lev="kc"):
    """As v22_common.load_log, plus 'assist2012' and 'eedi12' (cached as parquet after preprocessing)."""
    if rel not in ("assist2012", "eedi12"):
        return V.load_log(rel, lev)
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{rel}_pre.parquet"
    if p.exists():
        d = pd.read_parquet(p)
    else:
        if rel == "assist2012":
            from data.loaders import load_assist2012
            raw = load_assist2012()
        else:
            raw = _load_eedi12()
        d = preprocess(raw, ConstructionConfig())
        d["kc"] = d["kc"].astype(str)
        d.to_parquet(p)
    d["split"] = d["user_id"].map(split_id)
    return d


# ----------------------------------------------------------------------------- beta by learner block
def block_of(uid, G):
    return int(hashlib.md5(("blk" + str(uid)).encode()).hexdigest()[:8], 16) % G


def beta_blocks(d, node_index, users, pairs, G=200, centring="mean", nset="all", min_group=30):
    """Per pair and learner block: nP, sP, nN, sN of Eq. (1) on the learners ``users``.
    centring: 'mean' (learner mean first-response correctness, b included) or 'loo' (b excluded).
    nset: 'all' (no response on a before f(b)) or 'later' (responded to a after f(b)).
    Returns arrays (P x G) and the plain beta of the pooled sums with its definedness (>= 30 in both groups)."""
    sub = d[d.user_id.isin(set(users))]
    sub = sub.assign(node=sub["kc"].astype(str).map(node_index)).dropna(subset=["node"])
    u = sub.user_id.to_numpy(); x = sub.node.to_numpy().astype(np.int64); y = sub.correct.to_numpy().astype(float)
    n = len(node_index); P = len(pairs)
    look = np.full(n * n, -1, np.int64); look[pairs[:, 0] * n + pairs[:, 1]] = np.arange(P)
    bpairs = {}
    for j, b in enumerate(pairs[:, 1]):
        bpairs.setdefault(int(b), []).append(j)
    nP = np.zeros(P * G); sP = np.zeros(P * G); nA = np.zeros(P * G); sA = np.zeros(P * G)   # A: a responded before b
    nL = np.zeros(P * G); sL = np.zeros(P * G)                                               # L: a responded after b
    nB = np.zeros(n * G); sB = np.zeros(n * G)                                               # learners with b
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size]
    bufs = {k: ([], []) for k in ("P", "A", "L")}

    def flush():
        for k, (cs, ws) in bufs.items():
            if cs:
                c = np.concatenate(cs); w = np.concatenate(ws)
                tgt = {"P": (nP, sP), "A": (nA, sA), "L": (nL, sL)}[k]
                tgt[0][:] += np.bincount(c, minlength=P * G); tgt[1][:] += np.bincount(c, weights=w, minlength=P * G)
                cs.clear(); ws.clear()
    pend = 0
    for i in range(starts.size - 1):
        s, e = starts[i], starts[i + 1]; g = block_of(u[s], G)
        xs, ys = x[s:e], y[s:e]; t = np.arange(e - s)
        order = np.lexsort((t, xs)); xo = xs[order]; fm = np.r_[True, xo[1:] != xo[:-1]]
        nodes = xo[fm]; f = t[order][fm]; yf = ys[order][fm]
        tc = np.where(ys == 1, t, np.inf); mf = np.full(n, np.inf); np.minimum.at(mf, xs, tc); m = mf[nodes]
        k = nodes.size
        if centring == "loo" and k > 1:
            z = yf - (yf.sum() - yf) / (k - 1)
        else:
            z = yf - yf.mean()
        nB[nodes * G + g] += 1; sB[nodes * G + g] += z
        if k < 2:
            continue
        A = np.repeat(nodes, k); B = np.tile(nodes, k)
        j = look[A * n + B]; keep = j >= 0
        if not keep.any():
            continue
        A, B, j = A[keep], B[keep], j[keep]
        ia = np.repeat(np.arange(k), k)[keep]; ib = np.tile(np.arange(k), k)[keep]
        fa, fb, ma, zb = f[ia], f[ib], m[ia], z[ib]
        code = j * G + g
        for key, msk in (("P", ma < fb), ("A", fa < fb), ("L", fa > fb)):
            bufs[key][0].append(code[msk]); bufs[key][1].append(zb[msk])
        pend += keep.sum()
        if pend > 20_000_000:
            flush(); pend = 0
    flush()
    nP, sP, nA, sA, nL, sL = (v.reshape(P, G) for v in (nP, sP, nA, sA, nL, sL))
    nB, sB = nB.reshape(n, G)[pairs[:, 1]], sB.reshape(n, G)[pairs[:, 1]]
    if nset == "all":
        nN, sN = nB - nA, sB - sA
    else:
        nN, sN = nL, sL
    NP, NN = nP.sum(1), nN.sum(1)
    ok = (NP >= min_group) & (NN >= min_group)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = sP.sum(1) / NP - sN.sum(1) / NN
    return {"nP": nP, "sP": sP, "nN": nN, "sN": sN, "beta": np.where(ok, beta, np.nan), "ok": ok}


def boot_lc(X, blk, ca, cb, B=1000, seed=0, chunk=50):
    """Learner-and-concept bootstrap. X: K x P candidate scores; blk: dict of beta_blocks on the same P pairs (all
    defined); ca, cb: concept ids. Replicate: multinomial weights over the G learner blocks recompute beta per pair;
    beta is re-ranked; pairs weighted by the product of concept multiplicities; weighted Pearson of fixed candidate
    ranks with the replicate beta ranks. Returns est (K,), boot (B x K)."""
    rng = np.random.default_rng(seed)
    R = np.vstack([rankdata(x) for x in X]); beta0 = blk["beta"]
    est = np.array([np.corrcoef(r, rankdata(beta0))[0, 1] if np.std(r) > 0 else 0.0 for r in R])
    G = blk["nP"].shape[1]
    Wc = V.cluster_weights(ca, cb, B, rng)                      # B x P
    out = []
    for i0 in range(0, B, chunk):
        Wl = rng.multinomial(G, np.full(G, 1.0 / G), size=min(chunk, B - i0)).astype(float)   # b x G
        nP = Wl @ blk["nP"].T; sP = Wl @ blk["sP"].T; nN = Wl @ blk["nN"].T; sN = Wl @ blk["sN"].T
        with np.errstate(invalid="ignore", divide="ignore"):
            bt = sP / nP - sN / nN
        bt = np.where(np.isfinite(bt), bt, beta0[None, :])
        for r in range(bt.shape[0]):
            ry = rankdata(bt[r]); w = Wc[i0 + r]
            sw = w.sum(); mx = (R @ w) / sw; my = (ry @ w) / sw
            cov = (R * ry) @ w / sw - mx * my
            vx = (R ** 2) @ w / sw - mx ** 2; vy = (ry ** 2) @ w / sw - my ** 2
            out.append(cov / np.sqrt(np.maximum(vx, 1e-15) * max(vy, 1e-15)))
    return est, np.nan_to_num(np.vstack(out))


# ----------------------------------------------------------------------------- selectors
def select(method, est, boot, names, default, alpha=0.05):
    if method != "stepm":
        return select23(method, est, boot, names, default, alpha)
    K = len(names); d = names.index(default)
    diff = boot - boot[:, [d]]; gain = est - est[d]; sd = diff.std(axis=0, ddof=1)
    idx = np.array([k for k in range(K) if k != d and sd[k] > 0])
    t = gain[idx] / sd[idx]
    tstar = (diff[:, idx] - gain[idx][None, :]) / sd[idx][None, :]
    active = np.ones(idx.size, bool); rej = np.zeros(idx.size, bool)
    while active.any():
        c = np.quantile(tstar[:, active].max(axis=1), 1 - alpha)
        new = active & (t > c)
        if not new.any():
            break
        rej |= new; active &= ~new
    C = idx[rej]
    ch = int(C[np.argmax(est[C])]) if C.size else d
    return names[ch], {"switched": ch != d, "argmax": names[int(np.argmax(est))], "n_certified": int(C.size)}
