#!/usr/bin/env python3
"""Release 25.0.0 (docs/v37_analysis_plan.md). Semi-synthetic worlds with real exposure: the practice sequences of a
fresh log (KCs and their order per learner) are kept, and correctness is regenerated from a known prerequisite DAG
over the log's KCs. Conditions: aligned (DAG order = order of the median first-attempt position in the log) and
shuffled (random order). Rules and outcomes as in scripts/v36_sim.py, without the population cohort (truth only).
Writes results/v37/semisyn/<log>_<condition>_seed<seed>.json."""
from __future__ import annotations
import itertools, json, os, sys, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.semisynthetic import true_prereq_score  # noqa: E402
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_fuzzy_graph, build_transition_graph  # noqa: E402
from v22_common import cut, score_matrix, behavioural_scores  # noqa: E402
from v24_common import select, beta_blocks, boot_lc  # noqa: E402
from v32_misspec import half  # noqa: E402
from v35_common import TAUS_EXT, NAMES_EXT, DEFAULTS, query_events, reach_matrices, coverage_stage, order_stage, truth_components  # noqa: E402
from v37_loaders import load_fresh  # noqa: E402

OUT = "results/v37/semisyn"
LOGS = ("algebra08", "ednet")
CONDS = ("aligned", "shuffled")
SEEDS = range(5)
EPS = 0.10


@njit(cache=True)
def _regen(uidx, kc, starts, pptr, pidx, pw, K, theta, rnd1, rnd2):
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
            p = 1.0 / (1.0 + np.exp(-z))
            y[t] = 1 if rnd1[t] < p else 0
            if not mastered[k] and rnd2[t] < 0.35 * np.exp(-pen):
                mastered[k] = True
    return y


def make_world(base, cond, seed):
    rng = np.random.default_rng(1000 + seed + (0 if cond == "aligned" else 500))
    kcs = np.array(sorted(base.kc.unique())); K = kcs.size; kpos = {k: i for i, k in enumerate(kcs)}
    kc = base.kc.map(kpos).to_numpy().astype(np.int64)
    if cond == "aligned":
        pos = base.groupby("user_id", sort=False).cumcount().to_numpy()
        first = base.assign(p=pos, k=kc).groupby(["user_id", "k"]).p.min().reset_index()
        med = first.groupby("k").p.median().reindex(range(K)).fillna(first.p.max()).to_numpy()
        order = np.argsort(med + 1e-6 * rng.random(K))
    else:
        order = rng.permutation(K)
    rank = np.empty(K, int); rank[order] = np.arange(K)
    src, dst, w = [], [], []
    for c in range(K):
        earlier = order[:rank[c]]
        if earlier.size == 0:
            continue
        for p in set(rng.choice(earlier, size=min(earlier.size, rng.integers(1, 4)), replace=False).tolist()):
            src.append(p); dst.append(c); w.append(float(rng.uniform(0.3, 1.0)))
    src, dst, w = np.array(src), np.array(dst), np.array(w)
    o = np.argsort(dst, kind="stable"); pidx = src[o]; pw = w[o]
    pptr = np.zeros(K + 1, np.int64); np.add.at(pptr, dst + 1, 1); pptr = np.cumsum(pptr)
    u = base.user_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size].astype(np.int64)
    theta = rng.normal(size=starts.size - 1)
    y = _regen(np.zeros(1, np.int64), kc, starts, pptr, pidx, pw, K, theta, rng.random(kc.size), rng.random(kc.size))
    d = base[["user_id", "kc", "order", "split"]].copy(); d["correct"] = y.astype(int)
    # DAG in the index order of the topological rank, as true_prereq_score expects (parents before children)
    truth = {"dag_src": rank[src], "dag_dst": rank[dst], "dag_w": w}
    S_rank = true_prereq_score(truth, K)
    S = S_rank[np.ix_(rank, rank)]                     # back to KC index order
    return d, S, kcs


def run_world(args):
    logname, cond, seed = args
    key = f"{logname}_{cond}_seed{seed}"; path = f"{OUT}/{key}.json"
    if os.path.exists(path):
        return key
    t0 = time.time()
    base = load_fresh(logname)
    d, S_true, kcs = make_world(base, cond, seed)
    kpos = {k: i for i, k in enumerate(kcs)}
    rec = {"world": key, "log": logname, "condition": cond, "seed": seed, "constructions": {}}
    tr = d[d.split == "train"].drop(columns=["split"])
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    for con in ("transition", "copractice"):
        G0, _ = (build_transition_graph(tr, replace(TransitionConfig(), tau_E=0.0), preprocessed=True) if con == "transition"
                 else build_fuzzy_graph(tr, replace(ConstructionConfig(), tau_E=0.0), preprocessed=True))
        idx = {l: i for i, l in enumerate(G0.labels)}; lab = np.array([kpos[str(l)] for l in G0.labels])
        beta = [behavioural_scores(d, idx, held[hh == k]) for k in (0, 1)]
        if min(len(b) for b in beta) < 50:
            rec["constructions"][con] = {"insufficient": [int(len(b)) for b in beta]}; continue
        mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES_EXT}
        reach = reach_matrices(G0)
        allp = np.array([(a, b) for a in range(G0.n) for b in range(G0.n) if a != b])
        tt = S_true[lab[allp[:, 0]], lab[allp[:, 1]]]
        comp = truth_components(mats, tt, allp, reach[max(TAUS_EXT)])
        Qtrue = {n: comp[n]["Q"] for n in mats}
        S0 = mats["0.0|product"]
        P = {t: (S0 > 0) & (mats[f"{t}|product"] >= (1 - EPS) * S0 - 1e-12) for t in TAUS_EXT}
        folds = []
        for k in (0, 1):
            sel = beta[k]; HK = held[hh == k]; a, b = sel.a.to_numpy(), sel.b.to_numpy(); prs = np.c_[a, b]
            X = np.vstack([mats[n][a, b] for n in NAMES_EXT])
            blk = beta_blocks(d, idx, HK, prs)
            est, boot = boot_lc(X, blk, a, b, B=1000, seed=7 + k)
            M = query_events(d, idx, HK)
            cov = coverage_stage(M, reach, seed=11 + k); pres = coverage_stage(M, P, seed=11 + k)
            okb = [t for t in TAUS_EXT if reach[t][a, b].mean() >= 0.95]; tau_beta = max(okb) if okb else 0.0
            f = {"n_pairs": int(len(sel)), "coverage": cov, "preservation": pres, "tau_beta95": tau_beta, "selectors": {}}
            for dn, dv in DEFAULTS.items():
                sc = dv.split("|")[1]
                rules = {"reach_beta95": f"{tau_beta}|{sc}", "stage1": f"{cov['tau_star']['0.95']}|{sc}",
                         "stage1_sat": dv if cov["lower"]["0.6"] >= 0.95 else f"{cov['tau_star']['0.95']}|{sc}",
                         "preserve10": f"{pres['tau_star']['0.95']}|{sc}"}
                for m in ("argmax", "cert_stepdown", "stepm"):
                    rules[m] = select(m, est, boot, NAMES_EXT, dv)[0]
                rules["two_stage"] = order_stage(d, idx, HK, sel, mats, reach, cov["tau_star"]["0.95"], dv, seed=k)[0]
                for m, c in rules.items():
                    f["selectors"][f"{dn}|{m}"] = {"choice": c, "switched": c != dv, "gain_true": Qtrue[c] - Qtrue[dv]}
            folds.append(f)
        rec["constructions"][con] = {"Qtrue": Qtrue, "truth_components": comp, "folds": folds, "best_true": max(Qtrue, key=Qtrue.get)}
    rec["seconds"] = round(time.time() - t0)
    json.dump(rec, open(path, "w"), indent=1)
    return key


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = list(itertools.product(LOGS, CONDS, SEEDS))
    if len(sys.argv) > 1:
        grid = [g for g in grid if f"{g[0]}_{g[1]}_seed{g[2]}" in sys.argv[1:]]
    with Pool(int(os.environ.get("NPROC", 2))) as pool:
        for k in pool.imap_unordered(run_world, grid):
            print(k, flush=True)


if __name__ == "__main__":
    main()
