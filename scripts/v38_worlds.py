#!/usr/bin/env python3
"""Release 26.0.0 (docs/v38_analysis_plan.md). Worlds of parts A (tier 2, three logs, seeds 0-14), B (second correctness
model) and C (ablation C0-C5, C4 = aligned worlds of A). Every world records, per construction and fold, the choices of
the rules against both defaults and their gains on three truth functionals (Spearman, Q_auc, Q_p3), the query-event
variants, and the extended grid. Writes results/v38/worlds/<cell>_<log>_<cond>_seed<seed>.json.
Usage: v38_worlds.py <part> [keys...]; part in {A, B, C}."""
from __future__ import annotations
import itertools, json, os, sys, time
from dataclasses import replace
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.semisynthetic import true_prereq_score  # noqa: E402
from fuzzykg.semisynthetic_misspec import MisWorld, simulate_mis  # noqa: E402
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_fuzzy_graph, build_transition_graph, preprocess  # noqa: E402
from v22_common import cut, score_matrix, behavioural_scores  # noqa: E402
from v24_common import select, beta_blocks, boot_lc  # noqa: E402
from v32_misspec import half  # noqa: E402
from heldout_transitions import split_id  # noqa: E402
from v35_common import TAUS_EXT, NAMES_EXT, DEFAULTS, reach_matrices, coverage_stage, order_stage  # noqa: E402
from v37_loaders import load_fresh  # noqa: E402
from v38_common import (TAUS_X, NAMES_X, query_events_v, truth_extra, spearman_truth, regen_logistic, regen_irtbkt,  # noqa: E402
                        median_first_order, dag_global, dag_community, csr_parents)

OUT = "results/v38/worlds"
EPS = 0.10


def starts_of(u):
    return np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size].astype(np.int64)


def truth_from_rank_dag(src, dst, w, rank, K):
    S_rank = true_prereq_score({"dag_src": rank[src], "dag_dst": rank[dst], "dag_w": w}, K)
    return S_rank[np.ix_(rank, rank)]


def real_world(logname, cond, seed, dag="global", model="logistic"):
    base = load_fresh(logname)
    rng = np.random.default_rng((1000 if dag == "global" else 7000) + seed + (0 if cond == "aligned" else 500))
    kcs = np.array(sorted(base.kc.unique())); K = kcs.size; kpos = {k: i for i, k in enumerate(kcs)}
    kc = base.kc.map(kpos).to_numpy().astype(np.int64)
    order = median_first_order(base, kc, K, rng) if cond == "aligned" else rng.permutation(K)
    src, dst, w, rank = (dag_global if dag == "global" else dag_community)(order, rng)
    pptr, pidx, pw = csr_parents(src, dst, w, K)
    st = starts_of(base.user_id.to_numpy())
    theta = rng.normal(size=st.size - 1)
    if model == "logistic":
        y = regen_logistic(kc, st, pptr, pidx, pw, K, theta, rng.random(kc.size), rng.random(kc.size))
    else:
        fa = base.assign(k=kc).groupby(["user_id", "k"], sort=False).correct.first().groupby("k").mean()
        rate = np.clip(fa.reindex(range(K)).fillna(0.5).to_numpy(), 0.05, 0.95)
        bk = -np.log(rate / (1 - rate))
        y = regen_irtbkt(kc, st, pptr, pidx, pw, K, theta, bk, rng.random(kc.size), rng.random(kc.size))
    d = base[["user_id", "kc", "order", "split"]].copy(); d["correct"] = y.astype(int)
    S = truth_from_rank_dag(src, dst, w, rank, K)
    return d, S, (lambda lab: kpos[str(lab)])


def synth_world(cell, seed):
    K = 400 if cell == "C5" else 120
    w = MisWorld(N=10_000, seed=seed, K=K)
    log, truth = simulate_mis(w, seed, w.N)
    d = preprocess(log, ConstructionConfig()); d["split"] = d.user_id.map(split_id)
    if cell == "C0":
        return d, true_prereq_score(truth, K), int
    rng = np.random.default_rng(5000 + seed + (100 if cell == "C2" else 0))
    kc = d.kc.to_numpy().astype(np.int64)
    if cell == "C2":
        order = median_first_order(d, kc, K, rng)
        src, dst, ww, rank = dag_global(order, rng)
        S = truth_from_rank_dag(src, dst, ww, rank, K)
    else:                                                         # C1, C5: the simulator's own DAG
        src, dst, ww = truth["dag_src"], truth["dag_dst"], truth["dag_w"]
        S = true_prereq_score(truth, K)
    pptr, pidx, pw = csr_parents(np.asarray(src), np.asarray(dst), np.asarray(ww), K)
    st = starts_of(d.user_id.to_numpy())
    y = regen_logistic(kc, st, pptr, pidx, pw, K, rng.normal(size=st.size - 1), rng.random(kc.size), rng.random(kc.size))
    d = d.copy(); d["correct"] = y.astype(int)
    return d, S, int


def analyse(d, S_true, labf, proxy_full=True):
    rec = {}
    tr = d[d.split == "train"].drop(columns=["split"])
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    for con in ("transition", "copractice"):
        G0, _ = (build_transition_graph(tr, replace(TransitionConfig(), tau_E=0.0), preprocessed=True) if con == "transition"
                 else build_fuzzy_graph(tr, replace(ConstructionConfig(), tau_E=0.0), preprocessed=True))
        idx = {l: i for i, l in enumerate(G0.labels)}; lab = np.array([labf(l) for l in G0.labels])
        beta = [behavioural_scores(d, idx, held[hh == k]) for k in (0, 1)]
        no_beta = min(len(b) for b in beta) < 50     # deviation (docs/v38_analysis_log.md): query criteria still evaluated
        mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES_X}
        reach = reach_matrices(G0, TAUS_X)
        allp = np.array([(a, b) for a in range(G0.n) for b in range(G0.n) if a != b])
        tt = S_true[lab[allp[:, 0]], lab[allp[:, 1]]]
        Q = spearman_truth(mats, tt, allp); X2 = truth_extra(mats, tt, allp, G0.n)
        Qs = {"Q": Q, "Q_auc": {n: X2[n]["Q_auc"] for n in mats}, "Q_p3": {n: X2[n]["Q_p3"] for n in mats}}
        S0 = mats["0.0|product"]
        P = {t: (S0 > 0) & (mats[f"{t}|product"] >= (1 - EPS) * S0 - 1e-12) for t in TAUS_X}
        r64 = {t: reach[t] for t in TAUS_EXT}; P64 = {t: P[t] for t in TAUS_EXT}
        folds = []
        for k in (0, 1):
            sel = beta[k]; HK = held[hh == k]; a, b = sel.a.to_numpy(), sel.b.to_numpy(); prs = np.c_[a, b]
            if not no_beta:
                Xm = np.vstack([mats[n][a, b] for n in NAMES_EXT])
                blk = beta_blocks(d, idx, HK, prs)
                est, boot = boot_lc(Xm, blk, a, b, B=1000, seed=7 + k)
            M, ev = query_events_v(d, idx, HK)
            Mw, _ = query_events_v(d, idx, HK, window=10)
            Ml, _ = query_events_v(d, idx, HK, learner_weight=True)
            cov = coverage_stage(M, r64, seed=11 + k); covx = coverage_stage(M, reach, seed=11 + k)
            pres = coverage_stage(M, P64, seed=11 + k); presx = coverage_stage(M, P, seed=11 + k)
            covw = coverage_stage(Mw, r64, seed=11 + k); covl = coverage_stage(Ml, r64, seed=11 + k)
            okb = [t for t in TAUS_EXT if len(a) and reach[t][a, b].mean() >= 0.95]; tau_beta = max(okb) if okb else 0.0
            f = {"n_pairs": int(len(sel)), "events": ev, "coverage": cov, "coverage_x": covx, "coverage_k10": covw,
                 "coverage_lw": covl, "preservation": pres, "preservation_x": presx, "tau_beta95": tau_beta, "selectors": {}}
            for dn, dv in DEFAULTS.items():
                sc = dv.split("|")[1]
                ts = lambda c: f"{c['tau_star']['0.95']}|{sc}"
                rules = {"stage1": ts(cov),
                         "stage1_sat": dv if cov["lower"]["0.6"] >= 0.95 else ts(cov),
                         "preserve10": ts(pres), "stage1_k10": ts(covw), "stage1_lw": ts(covl),
                         "stage1_x": ts(covx), "preserve10_x": ts(presx)}
                if not no_beta:
                    rules.update({"reach_beta95": f"{tau_beta}|{sc}", "argmax": NAMES_EXT[int(np.argmax(est))],
                                  "stepm": select("stepm", est, boot, NAMES_EXT, dv)[0]})
                if proxy_full and not no_beta:
                    rules["two_stage"] = order_stage(d, idx, HK, sel, {n: mats[n] for n in NAMES_EXT}, r64, cov["tau_star"]["0.95"], dv, seed=k)[0]
                for m, c in rules.items():
                    f["selectors"][f"{dn}|{m}"] = {"choice": c, **{q: Qs[q][c] - Qs[q][dv] for q in Qs}}
            folds.append(f)
        best = {q: max(NAMES_EXT, key=Qs[q].get) for q in Qs}
        best_x = {q: max(NAMES_X, key=Qs[q].get) for q in Qs}
        rec[con] = {"truth": Qs, "best64": best, "best80": best_x, "folds": folds, "beta_insufficient": bool(no_beta),
                    "n_beta_pairs": [int(len(b)) for b in beta]}
    return rec


def jobs(part):
    if part == "A":
        return [("T2", lg, c, s) for lg in ("algebra08", "ednet", "matmat") for c in ("aligned", "shuffled") for s in range(15)]
    if part == "B":
        return [("IRT", lg, c, s) for lg in ("algebra08", "ednet") for c in ("aligned", "shuffled") for s in range(8)]
    return ([(c, "synth", "aligned", s) for c in ("C0", "C1", "C2", "C5") for s in range(20, 30)]
            + [("C3", lg, "aligned", s) for lg in ("algebra08", "ednet") for s in range(10)])


def run(job):
    cell, lg, cond, seed = job
    key = f"{cell}_{lg}_{cond}_seed{seed}"; path = f"{OUT}/{key}.json"
    if os.path.exists(path):
        return key
    t0 = time.time()
    if lg == "synth":
        d, S, labf = synth_world(cell, seed)
    else:
        d, S, labf = real_world(lg, cond, seed, dag="community" if cell == "C3" else "global",
                                model="irt" if cell == "IRT" else "logistic")
    rec = {"world": key, "cell": cell, "log": lg, "condition": cond, "seed": seed,
           "constructions": analyse(d, S, labf, proxy_full=(cell == "T2"))}
    rec["seconds"] = round(time.time() - t0)
    json.dump(rec, open(path, "w"), indent=1)
    return key


def main():
    os.makedirs(OUT, exist_ok=True)
    part = sys.argv[1]; keys = set(sys.argv[2:])
    for j in jobs(part):
        if keys and f"{j[0]}_{j[1]}_{j[2]}_seed{j[3]}" not in keys and j[1] not in keys:
            continue
        print(run(j), flush=True)


if __name__ == "__main__":
    main()
