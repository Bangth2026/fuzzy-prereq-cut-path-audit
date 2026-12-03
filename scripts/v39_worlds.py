#!/usr/bin/env python3
"""Release 27.0.0 (docs/v39_analysis_plan.md). Parts:
  F  sequence x size factorial cells (R120c, R120g on Algebra 2008-09 and EdNet; S400g, S144c, S144g stylised)
  I  stylised sequences under the IRT-BKT correctness model (S120i)
  P  alignment dose p in {0.25, 0.5, 0.75} (Algebra, EdNet, seeds 0-7), and the alignment statistic of the p = 0 and
     p = 1 worlds of release 26.0.0
  E  published label-free selectors (IITA-diff, StARS, scale-free fit) and two more truth functionals, on C0 seeds
     20-39 and tier-2 worlds (three logs, two conditions, seeds 0-7)
Writes results/v39/worlds/<part>_<cell>_<log>_<cond>_seed<seed>.json.  Usage: v39_worlds.py <part> [keys...]"""
from __future__ import annotations
import json, os, sys, time
from dataclasses import replace
import numpy as np
from scipy.stats import spearmanr, kendalltau, linregress
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.semisynthetic import true_prereq_score  # noqa: E402
from fuzzykg.semisynthetic_misspec import MisWorld, simulate_mis  # noqa: E402
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_fuzzy_graph, build_transition_graph, preprocess  # noqa: E402
from v22_common import cut, score_matrix  # noqa: E402
from v32_misspec import half  # noqa: E402
from heldout_transitions import split_id  # noqa: E402
from v35_common import TAUS_EXT, NAMES_EXT, DEFAULTS, reach_matrices, coverage_stage  # noqa: E402
from v37_loaders import load_fresh  # noqa: E402
from v38_common import query_events_v, regen_logistic, regen_irtbkt, median_first_order, dag_global, dag_community, csr_parents  # noqa: E402
from v38_worlds import real_world as real_world_v38, starts_of, truth_from_rank_dag  # noqa: E402

OUT = "results/v39/worlds"
EPS = 0.10


# ------------------------------------------------------------------ world generators

def partial_order(order, p, rng):
    """Aligned order with round((1-p)K) concepts' positions permuted among themselves."""
    K = order.size; m = int(round((1 - p) * K))
    if m < 2:
        return order.copy()
    pos = rng.choice(K, size=m, replace=False)
    out = order.copy(); out[pos] = order[rng.permutation(pos)]
    return out


def align_stat(base_kc_first_med, src, dst, ancestors, rng, n_rand=2000):
    """Share of DAG edges whose parent has the smaller median first-attempt position, and the same share for random
    pairs without an ancestor relation (ties excluded)."""
    m = base_kc_first_med
    e = m[src] != m[dst]
    edge_share = float((m[src][e] < m[dst][e]).mean()) if e.any() else float("nan")
    K = m.size; a = rng.integers(0, K, n_rand * 3); b = rng.integers(0, K, n_rand * 3)
    ok = (a != b) & ~ancestors[a, b] & ~ancestors[b, a] & (m[a] != m[b])
    a, b = a[ok][:n_rand], b[ok][:n_rand]
    return {"edge_first": edge_share, "random_first": float((m[a] < m[b]).mean()),
            "excess": edge_share - float((m[a] < m[b]).mean())}


def ancestors_of(src, dst, K):
    A = np.zeros((K, K), bool); A[src, dst] = True
    R = A.copy()
    while True:
        R2 = R | ((R.astype(np.int32) @ A.astype(np.int32)) > 0)
        if (R2 == R).all():
            return R
        R = R2


def median_first(base, kc, K):
    pos = base.groupby("user_id", sort=False).cumcount().to_numpy()
    first = base.assign(p=pos, k=kc).groupby(["user_id", "k"]).p.min().reset_index()
    return first.groupby("k").p.median().reindex(range(K)).fillna(first.p.max()).to_numpy()


def real_world(logname, seed, dag="global", model="logistic", topk=None, p=1.0, stream=1000):
    base = load_fresh(logname)
    if topk is not None:
        keep = base.kc.value_counts().index[:topk]
        base = base[base.kc.isin(set(keep))].reset_index(drop=True)
    rng = np.random.default_rng(stream + seed + int(round(1000 * p)))
    kcs = np.array(sorted(base.kc.unique())); K = kcs.size; kpos = {k: i for i, k in enumerate(kcs)}
    kc = base.kc.map(kpos).to_numpy().astype(np.int64)
    order = median_first_order(base, kc, K, rng)
    if p < 1.0:
        order = partial_order(order, p, rng)
    src, dst, w, rank = (dag_global if dag == "global" else dag_community)(order, rng)
    pptr, pidx, pw = csr_parents(src, dst, w, K)
    st = starts_of(base.user_id.to_numpy())
    theta = rng.normal(size=st.size - 1)
    if model == "logistic":
        y = regen_logistic(kc, st, pptr, pidx, pw, K, theta, rng.random(kc.size), rng.random(kc.size))
    else:
        fa = base.assign(k=kc).groupby(["user_id", "k"], sort=False).correct.first().groupby("k").mean()
        rate = np.clip(fa.reindex(range(K)).fillna(0.5).to_numpy(), 0.05, 0.95)
        y = regen_irtbkt(kc, st, pptr, pidx, pw, K, theta, -np.log(rate / (1 - rate)), rng.random(kc.size), rng.random(kc.size))
    d = base[["user_id", "kc", "order", "split"]].copy(); d["correct"] = y.astype(int)
    S = truth_from_rank_dag(src, dst, w, rank, K)
    al = align_stat(median_first(base, kc, K), src, dst, ancestors_of(src, dst, K), np.random.default_rng(seed))
    return d, S, (lambda lab: kpos[str(lab)]), al


def synth_world(K, dag, model, seed):
    w = MisWorld(N=10_000, seed=seed, K=K)
    log, truth = simulate_mis(w, seed, w.N)
    d = preprocess(log, ConstructionConfig()); d["split"] = d.user_id.map(split_id)
    rng = np.random.default_rng(5000 + seed + (100 if dag == "global" else 0))
    kc = d.kc.to_numpy().astype(np.int64)
    if dag == "global":
        order = median_first_order(d, kc, K, rng)
        src, dst, ww, rank = dag_global(order, rng)
        S = truth_from_rank_dag(src, dst, ww, rank, K)
    else:
        src, dst, ww = np.asarray(truth["dag_src"]), np.asarray(truth["dag_dst"]), np.asarray(truth["dag_w"])
        S = true_prereq_score(truth, K)
    pptr, pidx, pw = csr_parents(src, dst, ww, K)
    st = starts_of(d.user_id.to_numpy())
    theta = rng.normal(size=st.size - 1)
    if model == "logistic":
        y = regen_logistic(kc, st, pptr, pidx, pw, K, theta, rng.random(kc.size), rng.random(kc.size))
    else:
        fa = d.groupby(["user_id", "kc"], sort=False).correct.first().groupby("kc").mean()
        rate = np.clip(fa.reindex(range(K)).fillna(0.5).to_numpy(), 0.05, 0.95)
        y = regen_irtbkt(kc, st, pptr, pidx, pw, K, theta, -np.log(rate / (1 - rate)), rng.random(kc.size), rng.random(kc.size))
    d = d.copy(); d["correct"] = y.astype(int)
    return d, S, int


def c0_world(seed):
    w = MisWorld(N=10_000, seed=seed, K=120)
    log, truth = simulate_mis(w, seed, w.N)
    d = preprocess(log, ConstructionConfig()); d["split"] = d.user_id.map(split_id)
    return d, true_prereq_score(truth, 120), int


# ------------------------------------------------------------------ shared pieces

def build0(tr, con, tau=0.0):
    return (build_transition_graph(tr, replace(TransitionConfig(), tau_E=tau), preprocessed=True)[0] if con == "transition"
            else build_fuzzy_graph(tr, replace(ConstructionConfig(), tau_E=tau), preprocessed=True)[0])


def setup(d, S_true, labf, con):
    tr = d[d.split == "train"].drop(columns=["split"])
    G0 = build0(tr, con)
    idx = {l: i for i, l in enumerate(G0.labels)}; lab = np.array([labf(l) for l in G0.labels])
    mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES_EXT}
    reach = reach_matrices(G0, TAUS_EXT)
    allp = np.array([(a, b) for a in range(G0.n) for b in range(G0.n) if a != b])
    tt = S_true[lab[allp[:, 0]], lab[allp[:, 1]]]
    return tr, G0, idx, mats, reach, allp, tt


def spear(x, y):
    return float(spearmanr(x, y).statistic) if np.std(x) > 0 and np.std(y) > 0 else 0.0


def analyse_cov(d, S_true, labf):
    """Coverage and answer preservation only (parts F, I, P): gains on the Spearman truth."""
    rec = {}
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    for con in ("transition", "copractice"):
        tr, G0, idx, mats, reach, allp, tt = setup(d, S_true, labf, con)
        Q = {n: spear(mats[n][allp[:, 0], allp[:, 1]], tt) for n in NAMES_EXT}
        S0 = mats["0.0|product"]
        P = {t: (S0 > 0) & (mats[f"{t}|product"] >= (1 - EPS) * S0 - 1e-12) for t in TAUS_EXT}
        folds = []
        for k in (0, 1):
            M, ev = query_events_v(d, idx, held[hh == k])
            cov = coverage_stage(M, reach, seed=11 + k); pres = coverage_stage(M, P, seed=11 + k)
            f = {"events": ev, "cov0": cov["coverage"]["0.0"], "selectors": {}}
            for dn, dv in DEFAULTS.items():
                sc = dv.split("|")[1]
                for m, c in {"stage1": f"{cov['tau_star']['0.95']}|{sc}", "preserve10": f"{pres['tau_star']['0.95']}|{sc}"}.items():
                    f["selectors"][f"{dn}|{m}"] = {"choice": c, "Q": Q[c] - Q[dv]}
            folds.append(f)
        rec[con] = {"truth": {"Q": Q}, "best64": max(NAMES_EXT, key=Q.get), "folds": folds}
    return rec


# ------------------------------------------------------------------ published label-free selectors (part E)

def first_attempt_matrix(d, idx, users):
    sub = d[d.user_id.isin(set(users))]
    sub = sub.assign(node=sub["kc"].astype(str).map(idx)).dropna(subset=["node"])
    f = sub.sort_values(["user_id", "order"], kind="stable").drop_duplicates(["user_id", "node"])
    uu = {u: i for i, u in enumerate(f.user_id.unique())}
    L, n = len(uu), len(idx)
    O = np.zeros((L, n), np.float32); Y1 = np.zeros((L, n), np.float32)
    r = f.user_id.map(uu).to_numpy(); c = f.node.to_numpy().astype(int)
    O[r, c] = 1.0; Y1[r, c] = f.correct.to_numpy().astype(np.float32)
    return O, Y1


def iita_diff(O, Y1, reach):
    """Corrected IITA diff (Sargin and Uenlue 2009) with pairwise-available learners. reach[a, b]: a prerequisite of
    b (b surmises a). Returns {tau: diff}."""
    Y0 = O - Y1
    nab = (O.T @ O).astype(np.float64)
    b = (Y0.T @ Y1).astype(np.float64)                         # a failed, b solved: counterexample to a <= b
    with np.errstate(invalid="ignore", divide="ignore"):
        pb = (O.T @ Y1) / nab                                  # P(b solved) among learners with both
        pa = (Y1.T @ O) / nab                                  # P(a solved)
    n = O.shape[1]; off = ~np.eye(n, dtype=bool); ok = off & (nab > 0)
    out = {}
    for t, R in reach.items():
        L = R & off
        den = pb * nab
        sel = L & ok & (den > 0)
        gam = float(np.sum(b[sel] / den[sel]) / sel.sum()) if sel.any() else 0.0
        rev = L.T & ~L
        exp = np.where(L, gam * pb * nab, np.where(rev, (pb - pa + gam * pa) * nab, (1 - pa) * pb * nab))
        out[t] = float(np.nanmean((b[ok] - exp[ok]) ** 2))
    return out


def stars_tau(tr, con, G0, rng, S=8, beta=0.05):
    users = tr.user_id.unique(); N = users.size
    bsz = int(min(10 * np.sqrt(N), N // 2))
    idx = {l: i for i, l in enumerate(G0.labels)}; n = G0.n
    cnt = {t: np.zeros((n, n)) for t in TAUS_EXT}
    for s in range(S):
        us = set(rng.choice(users, size=bsz, replace=False).tolist())
        Gs = build0(tr[tr.user_id.isin(us)], con)
        m = np.array([idx.get(l, -1) for l in Gs.labels])
        a, b, mu = m[Gs.src], m[Gs.dst], Gs.mu
        ok = (a >= 0) & (b >= 0)
        for t in TAUS_EXT:
            k = ok & (mu >= t - 1e-12)
            cnt[t][a[k], b[k]] += 1
    D = {}
    off = ~np.eye(n, dtype=bool)
    for t in TAUS_EXT:
        th = cnt[t] / S
        D[t] = float((2 * th * (1 - th))[off].mean())
    Dbar = {t: max(D[u] for u in TAUS_EXT if u >= t) for t in TAUS_EXT}
    okt = [t for t in TAUS_EXT if Dbar[t] <= beta]
    return (min(okt) if okt else max(TAUS_EXT)), D


def scalefree_tau(G0, thr=0.8):
    r2 = {}
    for t in TAUS_EXT:
        G = cut(G0, t)
        deg = np.bincount(G.src, minlength=G0.n) + np.bincount(G.dst, minlength=G0.n)
        k = deg[deg > 0]
        if np.unique(k).size < 3:
            continue
        edges = np.logspace(np.log10(k.min()), np.log10(k.max() + 1e-9), 11)
        h, _ = np.histogram(k, bins=edges); mid = np.sqrt(edges[:-1] * edges[1:])
        okb = h > 0
        if okb.sum() < 3:
            continue
        lr = linregress(np.log10(mid[okb]), np.log10(h[okb] / h.sum()))
        r2[t] = float(-np.sign(lr.slope) * lr.rvalue ** 2)
    okt = [t for t in TAUS_EXT if r2.get(t, -9) >= thr]
    if okt:
        return min(okt), r2
    return (max(r2, key=r2.get) if r2 else 0.0), r2


def analyse_sel(d, S_true, labf, seed):
    rec = {}
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    for con in ("transition", "copractice"):
        tr, G0, idx, mats, reach, allp, tt = setup(d, S_true, labf, con)
        X = {n: mats[n][allp[:, 0], allp[:, 1]] for n in NAMES_EXT}
        pos = (tt > 0) | reach[0.0][allp[:, 0], allp[:, 1]]
        Qs = {"Q": {n: spear(X[n], tt) for n in NAMES_EXT},
              "Q_kendall": {n: (float(kendalltau(X[n], tt).statistic) if np.std(X[n]) > 0 else 0.0) for n in NAMES_EXT},
              "Q_pos": {n: spear(X[n][pos], tt[pos]) for n in NAMES_EXT}}
        st_tau, D = stars_tau(tr, con, G0, np.random.default_rng(31 + seed))
        sf_tau, r2 = scalefree_tau(G0)
        folds = []
        for k in (0, 1):
            HK = held[hh == k]
            M, ev = query_events_v(d, idx, HK)
            cov = coverage_stage(M, reach, seed=11 + k)
            O, Y1 = first_attempt_matrix(d, idx, HK)
            dif = iita_diff(O, Y1, reach)
            it_tau = max(t for t in TAUS_EXT if dif[t] <= min(dif.values()) + 1e-12)
            f = {"cov0": cov["coverage"]["0.0"], "iita_diff": dif, "selectors": {}}
            for dn, dv in DEFAULTS.items():
                sc = dv.split("|")[1]
                rules = {"stage1": f"{cov['tau_star']['0.95']}|{sc}", "iita": f"{it_tau}|{sc}",
                         "stars": f"{st_tau}|{sc}", "scalefree": f"{sf_tau}|{sc}"}
                for m, c in rules.items():
                    f["selectors"][f"{dn}|{m}"] = {"choice": c, **{q: Qs[q][c] - Qs[q][dv] for q in Qs}}
            folds.append(f)
        rec[con] = {"truth": Qs, "best64": {q: max(NAMES_EXT, key=Qs[q].get) for q in Qs}, "folds": folds,
                    "stars_D": D, "scalefree_r2": r2, "n_pos_pairs": int(pos.sum()), "n_pairs": int(pos.size)}
    return rec


# ------------------------------------------------------------------ jobs

def jobs(part):
    L2 = ("algebra08", "ednet")
    if part == "F":
        return ([("F", c, lg, "aligned", s) for c in ("R120c", "R120g") for lg in L2 for s in range(10)]
                + [("F", c, "synth", "aligned", s) for c in ("S400g", "S144c", "S144g") for s in range(20, 30)])
    if part == "I":
        return [("I", "S120i", "synth", "aligned", s) for s in range(20, 30)]
    if part == "P":
        return [("P", f"p{p}", lg, "aligned", s) for p in ("0.25", "0.5", "0.75") for lg in L2 for s in range(8)]
    if part == "PA":                                   # alignment statistic of the p = 0 and p = 1 worlds of v38
        return [("PA", "T2", lg, c, s) for lg in L2 for c in ("aligned", "shuffled") for s in range(8)]
    if part == "E":
        return ([("E", "C0", "synth", "aligned", s) for s in range(20, 40)]
                + [("E", "T2", lg, c, s) for lg in ("algebra08", "ednet", "matmat") for c in ("aligned", "shuffled") for s in range(8)])
    raise SystemExit(part)


def run(job):
    part, cell, lg, cond, seed = job
    key = f"{part}_{cell}_{lg}_{cond}_seed{seed}"; path = f"{OUT}/{key}.json"
    if os.path.exists(path):
        return key
    t0 = time.time(); rec = {"world": key, "part": part, "cell": cell, "log": lg, "condition": cond, "seed": seed}
    if part == "F":
        if lg == "synth":
            K = 400 if cell == "S400g" else 144
            d, S, labf = synth_world(K, "global" if cell.endswith("g") else "community", "logistic", seed)
        else:
            d, S, labf, rec["align"] = real_world(lg, seed, dag="global" if cell == "R120g" else "community", topk=120,
                                                  stream=1000 if cell == "R120g" else 7000)
        rec["constructions"] = analyse_cov(d, S, labf)
    elif part == "I":
        d, S, labf = synth_world(120, "community", "irt", seed)
        rec["constructions"] = analyse_cov(d, S, labf)
    elif part == "P":
        d, S, labf, rec["align"] = real_world(lg, seed, p=float(cell[1:]), stream=9000)
        rec["constructions"] = analyse_cov(d, S, labf)
    elif part == "PA":
        base = load_fresh(lg)
        rng = np.random.default_rng(1000 + seed + (0 if cond == "aligned" else 500))
        kcs = np.array(sorted(base.kc.unique())); K = kcs.size; kpos = {k: i for i, k in enumerate(kcs)}
        kc = base.kc.map(kpos).to_numpy().astype(np.int64)
        order = median_first_order(base, kc, K, rng) if cond == "aligned" else rng.permutation(K)
        src, dst, w, rank = dag_global(order, rng)
        rec["align"] = align_stat(median_first(base, kc, K), src, dst, ancestors_of(src, dst, K), np.random.default_rng(seed))
    elif part == "E":
        if cell == "C0":
            d, S, labf = c0_world(seed)
        else:
            d, S, labf = real_world_v38(lg, cond, seed)
        rec["constructions"] = analyse_sel(d, S, labf, seed)
    rec["seconds"] = round(time.time() - t0)
    json.dump(rec, open(path, "w"), indent=1)
    return key


def main():
    os.makedirs(OUT, exist_ok=True)
    part = sys.argv[1]; keys = set(sys.argv[2:])
    for j in jobs(part):
        key = f"{j[0]}_{j[1]}_{j[2]}_{j[3]}_seed{j[4]}"
        if keys and key not in keys and j[2] not in keys and j[1] not in keys:
            continue
        print(run(j), flush=True)


if __name__ == "__main__":
    main()
