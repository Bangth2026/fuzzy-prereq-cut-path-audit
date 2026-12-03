#!/usr/bin/env python3
"""Release 28.0.0 (docs/v40_analysis_plan.md). Part A: tier-2 and stylised (C1) worlds with the logistic model's
intercept calibrated to the real first-attempt failure rate. Part B: StARS with instability over observed links.
Writes results/v40/worlds/<part>_<cell>_<log>_<cond>_seed<seed>.json.  Usage: v40_worlds.py <A|B> [keys...]"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.semisynthetic import true_prereq_score  # noqa: E402
from fuzzykg.semisynthetic_misspec import MisWorld, simulate_mis  # noqa: E402
from fuzzykg.construction import ConstructionConfig, preprocess  # noqa: E402
from heldout_transitions import split_id  # noqa: E402
from v35_common import TAUS_EXT  # noqa: E402
from v37_loaders import load_fresh  # noqa: E402
from v38_common import median_first_order, dag_global, csr_parents  # noqa: E402
from v38_worlds import real_world as real_world_v38, starts_of, truth_from_rank_dag  # noqa: E402
import v39_worlds as V39  # noqa: E402

OUT = "results/v40/worlds"
REAL_FAIL = {"algebra08": 0.272, "ednet": 0.429, "matmat": 0.156}
STYL_FAIL = 0.29


@njit(cache=True)
def regen_c(kc, starts, pptr, pidx, pw, K, theta, rnd1, rnd2, c):
    y = np.zeros(kc.size, np.int8); nfirst = 0; nfail = 0
    for s in range(starts.size - 1):
        mastered = np.zeros(K, np.bool_); seen = np.zeros(K, np.bool_)
        th = theta[s]
        for t in range(starts[s], starts[s + 1]):
            k = kc[t]; pen = 0.0
            for j in range(pptr[k], pptr[k + 1]):
                if not mastered[pidx[j]]:
                    pen += pw[j]
            z = th + 2.0 * mastered[k] - 1.0 - 1.5 * pen + c
            y[t] = 1 if rnd1[t] < 1.0 / (1.0 + np.exp(-z)) else 0
            if not seen[k]:
                seen[k] = True; nfirst += 1; nfail += 1 - y[t]
            if not mastered[k] and rnd2[t] < 0.35 * np.exp(-pen):
                mastered[k] = True
    return y, nfail / max(nfirst, 1)


def calibrate(args, target):
    lo, hi = -3.0, 8.0
    for _ in range(20):
        mid = (lo + hi) / 2
        _, f = regen_c(*args, mid)
        if f > target:
            lo = mid
        else:
            hi = mid
    c = (lo + hi) / 2
    y, f = regen_c(*args, c)
    return y, f, c


def real_world_cal(logname, cond, seed):
    """As v38 real_world (same random streams), logistic model with calibrated intercept."""
    base = load_fresh(logname)
    rng = np.random.default_rng(1000 + seed + (0 if cond == "aligned" else 500))
    kcs = np.array(sorted(base.kc.unique())); K = kcs.size; kpos = {k: i for i, k in enumerate(kcs)}
    kc = base.kc.map(kpos).to_numpy().astype(np.int64)
    order = median_first_order(base, kc, K, rng) if cond == "aligned" else rng.permutation(K)
    src, dst, w, rank = dag_global(order, rng)
    pptr, pidx, pw = csr_parents(src, dst, w, K)
    st = starts_of(base.user_id.to_numpy())
    theta = rng.normal(size=st.size - 1)
    args = (kc, st, pptr, pidx, pw, K, theta, rng.random(kc.size), rng.random(kc.size))
    _, f0 = regen_c(*args, 0.0)
    y, f, c = calibrate(args, REAL_FAIL[logname])
    d = base[["user_id", "kc", "order", "split"]].copy(); d["correct"] = y.astype(int)
    S = truth_from_rank_dag(src, dst, w, rank, K)
    return d, S, (lambda lab: kpos[str(lab)]), {"c": c, "fail_uncalibrated": f0, "fail_calibrated": f, "target": REAL_FAIL[logname]}


def c1_world_cal(seed):
    K = 120
    w = MisWorld(N=10_000, seed=seed, K=K)
    log, truth = simulate_mis(w, seed, w.N)
    d = preprocess(log, ConstructionConfig()); d["split"] = d.user_id.map(split_id)
    rng = np.random.default_rng(5000 + seed)                     # stream of C1 (release 26.0.0)
    kc = d.kc.to_numpy().astype(np.int64)
    src, dst, ww = np.asarray(truth["dag_src"]), np.asarray(truth["dag_dst"]), np.asarray(truth["dag_w"])
    pptr, pidx, pw = csr_parents(src, dst, ww, K)
    st = starts_of(d.user_id.to_numpy())
    args = (kc, st, pptr, pidx, pw, K, rng.normal(size=st.size - 1), rng.random(kc.size), rng.random(kc.size))
    _, f0 = regen_c(*args, 0.0)
    y, f, c = calibrate(args, STYL_FAIL)
    d = d.copy(); d["correct"] = y.astype(int)
    return d, true_prereq_score(truth, K), int, {"c": c, "fail_uncalibrated": f0, "fail_calibrated": f, "target": STYL_FAIL}


def stars_edges(tr, con, G0, rng, S=8, beta=0.05):
    """StARS with instability averaged over ordered pairs linked in at least one subsample graph."""
    users = tr.user_id.unique(); N = users.size; bsz = int(min(10 * np.sqrt(N), N // 2))
    idx = {l: i for i, l in enumerate(G0.labels)}; n = G0.n
    cnt = {t: np.zeros((n, n)) for t in TAUS_EXT}; anyl = np.zeros((n, n), bool)
    for _ in range(S):
        us = set(rng.choice(users, size=bsz, replace=False).tolist())
        Gs = V39.build0(tr[tr.user_id.isin(us)], con)
        m = np.array([idx.get(l, -1) for l in Gs.labels]); a, b, mu = m[Gs.src], m[Gs.dst], Gs.mu
        ok = (a >= 0) & (b >= 0); anyl[a[ok], b[ok]] = True
        for t in TAUS_EXT:
            k = ok & (mu >= t - 1e-12); cnt[t][a[k], b[k]] += 1
    D = {}
    for t in TAUS_EXT:
        th = cnt[t][anyl] / S
        D[t] = float((2 * th * (1 - th)).mean()) if th.size else 0.0
    Dbar = {t: max(D[u] for u in TAUS_EXT if u >= t) for t in TAUS_EXT}
    okt = [t for t in TAUS_EXT if Dbar[t] <= beta]
    return (min(okt) if okt else max(TAUS_EXT)), D


def analyse_stars(d, S_true, labf, seed):
    from v35_common import DEFAULTS, NAMES_EXT
    rec = {}
    for con in ("transition", "copractice"):
        tr, G0, idx, mats, reach, allp, tt = V39.setup(d, S_true, labf, con)
        Q = {n: V39.spear(mats[n][allp[:, 0], allp[:, 1]], tt) for n in NAMES_EXT}
        tau, D = stars_edges(tr, con, G0, np.random.default_rng(31 + seed))
        sel = {}
        for dn, dv in DEFAULTS.items():
            c = f"{tau}|{dv.split('|')[1]}"; sel[f"{dn}|stars_edges"] = {"choice": c, "Q": Q[c] - Q[dv]}
        rec[con] = {"truth": {"Q": Q}, "stars_edges_D": D, "tau": tau, "folds": [{"selectors": sel}]}
    return rec


def jobs(part):
    if part == "A":
        return ([("A", "C1cal", "synth", "aligned", s) for s in range(20, 30)]
                + [("A", "T2cal", lg, c, s) for lg in ("algebra08", "ednet", "matmat") for c in ("aligned", "shuffled") for s in range(8)])
    return ([("B", "C0", "synth", "aligned", s) for s in range(20, 30)]
            + [("B", "T2", lg, c, s) for lg in ("algebra08", "ednet", "matmat") for c in ("aligned", "shuffled") for s in range(4)])


def run(job):
    part, cell, lg, cond, seed = job
    key = f"{part}_{cell}_{lg}_{cond}_seed{seed}"; path = f"{OUT}/{key}.json"
    if os.path.exists(path):
        return key
    t0 = time.time(); rec = {"world": key, "part": part, "cell": cell, "log": lg, "condition": cond, "seed": seed}
    if part == "A":
        d, S, labf, rec["calibration"] = c1_world_cal(seed) if cell == "C1cal" else real_world_cal(lg, cond, seed)
        rec["constructions"] = V39.analyse_cov(d, S, labf)
    else:
        d, S, labf = V39.c0_world(seed) if cell == "C0" else real_world_v38(lg, cond, seed)
        rec["constructions"] = analyse_stars(d, S, labf, seed)
    rec["seconds"] = round(time.time() - t0)
    json.dump(rec, open(path, "w"), indent=1)
    return key


def main():
    os.makedirs(OUT, exist_ok=True)
    part = sys.argv[1]; keys = set(sys.argv[2:])
    for j in jobs(part):
        key = f"{j[0]}_{j[1]}_{j[2]}_{j[3]}_seed{j[4]}"
        if keys and key not in keys and j[2] not in keys:
            continue
        print(run(j), flush=True)


if __name__ == "__main__":
    main()
