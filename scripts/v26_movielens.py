#!/usr/bin/env python3
"""Release 12.0.0, Section A of docs/v26_analysis_plan.md: MovieLens-1M with judgement metrics that do not share the
proxy's construction, full-ranking proxy and judgement, a graph without same-second ratings, and small selection samples.
Writes results/v26/movielens.json."""
from __future__ import annotations
import json, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import TAUS, SCORES, build_graph, cut, score_matrix  # noqa: E402
from v24_common import SELECTORS, select  # noqa: E402
from v25_movielens import load, half, useed, user_boot, NAMES, DEFAULTS  # noqa: E402
from fuzzykg.construction import ConstructionConfig, preprocess  # noqa: E402
from heldout_transitions import split_id  # noqa: E402

DISC = 1 / np.log2(np.arange(2, 12))


def tasks(r, users, idx):
    allnodes = np.arange(len(idx)); out = []; stats = {"users": 0, "targets_all": 0, "targets_in_graph": 0, "skipped": 0}
    for u, g in r[r.user_id.isin(set(users))].groupby("user_id", sort=True):
        stats["users"] += 1
        m = g.movie.astype(str).to_numpy(); rt = g.rating.to_numpy(); k = m.size // 2
        first, second, rsec = m[:k], m[k:], rt[k:]
        s = np.array([idx[x] for x in first[-20:] if x in idx])
        keep = [(idx[x], y) for x, y in zip(second[:100], rsec[:100]) if x in idx]
        stats["targets_all"] += min(100, second.size); stats["targets_in_graph"] += len(keep)
        if s.size < 10 or len(keep) < 10:
            stats["skipped"] += 1; continue
        L = np.array([a for a, _ in keep]); R = np.array([b for _, b in keep])
        seen = np.zeros(len(idx), bool); seen[[idx[x] for x in m if x in idx]] = True
        unr = allnodes[~seen]
        neg = np.random.default_rng(useed(u)).choice(unr, size=min(100, unr.size), replace=False)
        out.append((u, s, L, R, neg, unr))
    return out, stats


def ndcg(sc, gain, u):
    jit = np.random.default_rng(useed(u) + 1).random(sc.size)
    o = np.lexsort((jit, -sc))[:10]
    idcg = (np.sort(gain)[::-1][:10] * DISC[:min(10, gain.size)]).sum()
    return (gain[o] * DISC[:o.size]).sum() / idcg if idcg > 0 else np.nan


def auc(a, b):
    b = np.sort(b)
    lo = np.searchsorted(b, a, "left"); hi = np.searchsorted(b, a, "right")
    return ((lo + 0.5 * (hi - lo)) / b.size).mean()


def per_user(M, T):
    out = np.full((6, len(T)), np.nan)
    for i, (u, s, L, R, neg, unr) in enumerate(T):
        sc_all = M[s].max(0)
        sL, sN, sU = sc_all[L], sc_all[neg], sc_all[unr]
        g = 2.0 ** R - 1
        out[0, i] = auc(sL, sN)                                           # P1
        out[1, i] = auc(sL, sU)                                           # P2
        out[2, i] = ndcg(np.r_[sL, sN], np.r_[g, np.zeros(sN.size)], u)   # J1
        out[3, i] = ndcg(sL, g, u)                                         # J2
        out[4, i] = kendalltau(sL, R).statistic if np.std(sL) > 0 and np.std(R) > 0 else 0.0   # J3
        g4 = np.where(R >= 3, g, 0.0)
        out[5, i] = ndcg(np.r_[sL, sU], np.r_[g4, np.zeros(sU.size)], u) if g4.sum() > 0 else np.nan  # J4
    return out


def evaluate(r, d, label):
    G0, _ = build_graph(d[d.split == "train"], "transition")
    idx = {l: i for i, l in enumerate(G0.labels)}
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    TT = [tasks(r, held[hh == k], idx) for k in (0, 1)]
    T = [t[0] for t in TT]
    V = [np.zeros((40, 6, len(T[k]))) for k in (0, 1)]
    for j, n in enumerate(NAMES):
        t, s = n.split("|"); M = score_matrix(cut(G0, float(t)), s).astype(np.float32)
        for k in (0, 1):
            V[k][j] = per_user(M, T[k])
    MET = ["P1", "P2", "J1", "J2", "J3", "J4"]
    rec = {"label": label, "n_movies_graph": int(G0.n), "n_links": int(G0.m), "task_stats": [TT[k][1] for k in (0, 1)],
           "task_users": [len(T[0]), len(T[1])],
           "means": [{m: dict(zip(NAMES, map(float, np.nanmean(V[k][:, i, :], 1)))) for i, m in enumerate(MET)} for k in (0, 1)],
           "folds": []}
    for k in (0, 1):
        ek = 1 - k; f = {"selection": {}}
        for pname, pi in (("P2", 1), ("P1", 0)):
            P = V[k][:, pi, :]; est = P.mean(1); boot = user_boot(P, seed=7 + k)
            for dn, dv in DEFAULTS.items():
                di = NAMES.index(dv)
                for m in SELECTORS:
                    ch, info = select(m, est, boot, NAMES, dv); ci = NAMES.index(ch)
                    row = {"choice": ch, "switched": info["switched"]}
                    for jn, ji in (("J2", 3), ("J3", 4), ("J4", 5), ("J1", 2)):
                        x = V[ek][ci, ji, :] - V[ek][di, ji, :]; x = x[np.isfinite(x)]
                        g = float(x.mean()); se = float(x.std(ddof=1) / np.sqrt(x.size)) if ch != dv else 0.0
                        ev = np.nanmean(V[ek][:, ji, :], 1)
                        row[jn] = {"gain": g, "se": se, "regret": float(ev.max() - ev[ci]), "best": NAMES[int(np.argmax(ev))],
                                   "harm_0.001": bool(info["switched"] and g < -0.001), "harm_1se": bool(info["switched"] and g < -se)}
                    f["selection"][f"{pname}|{dn}|{m}"] = row
        mk = rec["means"]
        f["ordering"] = {"P1_vs_P2": float(spearmanr(list(mk[ek]["P1"].values()), list(mk[ek]["P2"].values())).statistic),
                         "J1_vs_J4": float(spearmanr(list(mk[ek]["J1"].values()), list(mk[ek]["J4"].values())).statistic),
                         "P2_vs_J2": float(spearmanr(list(mk[ek]["P2"].values()), list(mk[ek]["J2"].values())).statistic),
                         "P2_vs_J3": float(spearmanr(list(mk[ek]["P2"].values()), list(mk[ek]["J3"].values())).statistic),
                         "P2_vs_J4": float(spearmanr(list(mk[ek]["P2"].values()), list(mk[ek]["J4"].values())).statistic)}
        rec["folds"].append(f)
    return rec, V


def small_samples(V, n=50, draws=200, B=500):
    """Q4: selection on 50 users of the selection half, judged on J2 over the whole evaluation half."""
    out = {}
    for k in (0, 1):
        ek = 1 - k; P = V[k][:, 1, :]; J = np.nanmean(V[ek][:, 3, :], 1)
        rng = np.random.default_rng(100 + k); dv = DEFAULTS["graded"]; di = NAMES.index(dv)
        for m in SELECTORS:
            sw = harm = 0; gains = []
            for _ in range(draws):
                ix = rng.choice(P.shape[1], size=n, replace=False); Ps = P[:, ix]
                est = Ps.mean(1); boot = user_boot(Ps, B=B, seed=int(rng.integers(1 << 30)))
                ch, info = select(m, est, boot, NAMES, dv); g = float(J[NAMES.index(ch)] - J[di])
                sw += info["switched"]; harm += int(info["switched"] and g < -0.001); gains.append(g)
            o = out.setdefault(m, {"switch": 0, "harm": 0, "gains": []}); o["switch"] += sw; o["harm"] += harm; o["gains"] += gains
    return {m: {"switch": v["switch"], "harm": v["harm"], "selections": 2 * draws, "mean_gain": float(np.mean(v["gains"]))} for m, v in out.items()}


def main():
    t0 = time.time(); os.makedirs("results/v26", exist_ok=True)
    d, r = load()
    res = {}
    res["main"], V = evaluate(r, d, "all ratings")
    res["small_samples"] = small_samples(V)
    # graph without same-second ratings (ratings sequence for the graph only; tasks unchanged)
    rr = r.copy(); same = rr.groupby("user_id").ts.diff().eq(0)
    keep = rr[~same.to_numpy()]
    log = pd.DataFrame({"user_id": keep.user_id.to_numpy(), "kc": keep.movie.astype(str).to_numpy(),
                        "correct": (keep.rating >= 4).astype(int).to_numpy(), "order": np.arange(len(keep))})
    d2 = preprocess(log, ConstructionConfig()); d2["kc"] = d2["kc"].astype(str); d2["split"] = d2.user_id.map(split_id)
    res["no_same_second"], _ = evaluate(r, d2, "graph without ratings entered in the same second as the previous one")
    res["no_same_second"]["dropped_ratings"] = int(same.sum())
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open("results/v26/movielens.json", "w"), indent=1)
    for key in ("main", "no_same_second"):
        x = res[key]; print(key, x["n_movies_graph"], x["n_links"], x["task_users"], x["task_stats"])
        for k, f in enumerate(x["folds"]):
            print(" fold", k, {a: round(b, 3) for a, b in f["ordering"].items()})
            for sk in ("P2|graded|cert_stepdown", "P2|graded|argmax", "P2|crisp|cert_stepdown", "P1|graded|cert_stepdown"):
                s = f["selection"][sk]; print("   ", sk, s["choice"], {j: (round(s[j]["gain"], 4), round(s[j]["se"], 4), round(s[j]["regret"], 4)) for j in ("J2", "J3", "J4")})
    print(res["small_samples"]); print(res.get("seconds"))


if __name__ == "__main__":
    main()
