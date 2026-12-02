#!/usr/bin/env python3
"""Release 24.0.0 (docs/v36_analysis_plan.md). Certified answer preservation on fresh seeds (10-19), with the rules of
scripts/v35_sim.py as comparators. Coverage-order factorised selection on simulated worlds with the
extended threshold grid {0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6} x 8 path scores (64 candidates).

Worlds: the five conditions of scripts/v32_misspec.py and a weak-link condition (curriculum sequencing with
probability 0.9, equal communities), in which the order of practice is driven by a curriculum unrelated to the DAG, so
that strong transitions are curriculum and true prerequisites sit on weaker links. 3,000 and 10,000 learners, ten seeds; the reference condition also at 30,000 learners with five seeds (power).

Rules, each against both declared defaults (graded 0.0|product, crisp 0.2|hop): reach target on the beta pairs (95%),
stage 1 alone (certified query coverage, 95%), BCV argmax, step-down (Algorithm 3), StepM, and the two-stage selector.
Recorded per fold: choice and gains on the true score, on population beta (all pairs, selection pairs) and, for the
two-stage selector, on population beta restricted to U (its own order criterion); per-candidate Bonferroni bound
violations on the selection-pairs estimand; per candidate, the coverage and order components of the true quality.
Writes results/v35/sim/<condition>_N<N>_seed<seed>.json."""
from __future__ import annotations
import itertools, json, os, sys, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr, norm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.semisynthetic_misspec import MisWorld, simulate_mis  # noqa: E402
from fuzzykg.semisynthetic import true_prereq_score  # noqa: E402
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_fuzzy_graph, build_transition_graph, preprocess  # noqa: E402
from v22_common import cut, score_matrix, behavioural_scores  # noqa: E402
from v24_common import select, beta_blocks, boot_lc  # noqa: E402
from v32_misspec import half  # noqa: E402
from heldout_transitions import split_id  # noqa: E402
from v35_common import (TAUS_EXT, NAMES_EXT, DEFAULTS, ALPHA, query_events, reach_matrices, coverage_stage,  # noqa: E402
                        order_stage, truth_components)

OUT = "results/v36/sim"
EPS = (0.05, 0.10, 0.25)
CONDITIONS = {"none": dict(), "topic": dict(sd_topic=0.8), "skip_mild": dict(sd_topic=0.5, skip=0.25),
              "skip": dict(sd_topic=0.8, skip=0.5), "curriculum": dict(curr=0.5, uneven=True),
              "weaklink": dict(curr=0.9)}
NS = (3000, 10000)
SEEDS = range(10, 20)


def gains(ch, dv, Q):
    return {k: Q[k][ch] - Q[k][dv] for k in Q}


def run_world(args):
    cond, N, seed = args
    key = f"{cond}_N{N}_seed{seed}"; path = f"{OUT}/{key}.json"
    if os.path.exists(path):
        return key
    t0 = time.time()
    w = MisWorld(N=N, seed=seed, **CONDITIONS[cond])
    log, truth = simulate_mis(w, seed, w.N)
    K = truth["community"].size; S_true = true_prereq_score(truth, K)
    d = preprocess(log, ConstructionConfig()); d["split"] = d.user_id.map(split_id)
    pop, _ = simulate_mis(w, 10_000 + seed, 20_000); pop = preprocess(pop, ConstructionConfig())
    rec = {"world": key, "condition": cond, "params": CONDITIONS[cond], "N": N, "seed": seed, "constructions": {}}
    tr = d[d.split == "train"].drop(columns=["split"])
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    for con in ("transition", "copractice"):
        G0, _ = (build_transition_graph(tr, replace(TransitionConfig(), tau_E=0.0), preprocessed=True) if con == "transition"
                 else build_fuzzy_graph(tr, replace(ConstructionConfig(), tau_E=0.0), preprocessed=True))
        idx = {l: i for i, l in enumerate(G0.labels)}; lab = np.array([int(l) for l in G0.labels])
        beta = [behavioural_scores(d, idx, held[hh == k]) for k in (0, 1)]
        if min(len(b) for b in beta) < 50:
            rec["constructions"][con] = {"insufficient": [int(len(b)) for b in beta]}; continue
        mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES_EXT}
        reach = reach_matrices(G0)
        allp = np.array([(a, b) for a in range(G0.n) for b in range(G0.n) if a != b])
        bp = behavioural_scores(pop, idx, pop.user_id.unique(), pairs=allp); okp = np.isfinite(bp.beta.to_numpy())
        pa, pb, pbeta = allp[okp, 0], allp[okp, 1], bp.beta.to_numpy()[okp]
        Qpop = {n: float(spearmanr(M[pa, pb], pbeta).statistic) if np.std(M[pa, pb]) > 0 else 0.0 for n, M in mats.items()}
        tt = S_true[lab[allp[:, 0]], lab[allp[:, 1]]]
        comp = truth_components(mats, tt, allp, reach[max(TAUS_EXT)])
        Qtrue = {n: comp[n]["Q"] for n in mats}
        folds = []
        for k in (0, 1):
            sel = beta[k]; HK = held[hh == k]; a, b = sel.a.to_numpy(), sel.b.to_numpy(); prs = np.c_[a, b]
            X = np.vstack([mats[n][a, b] for n in NAMES_EXT])
            blk = beta_blocks(d, idx, HK, prs)
            est, boot = boot_lc(X, blk, a, b, B=1000, seed=7 + k)
            yb = behavioural_scores(pop, idx, pop.user_id.unique(), pairs=prs).beta.to_numpy(); oks = np.isfinite(yb)
            Qsame = {n: float(spearmanr(X[j][oks], yb[oks]).statistic) if np.std(X[j][oks]) > 0 else 0.0 for j, n in enumerate(NAMES_EXT)}
            Q = {"true": Qtrue, "pop": Qpop, "same": Qsame}
            # coverage stage
            M = query_events(d, idx, HK)
            cov = coverage_stage(M, reach, seed=11 + k)
            S0 = mats["0.0|product"]
            pres = {}
            for eps in EPS:
                P = {t: (S0 > 0) & (mats[f"{t}|product"] >= (1 - eps) * S0 - 1e-12) for t in TAUS_EXT}
                pres[str(eps)] = coverage_stage(M, P, seed=11 + k)
            cov["beta_pairs"] = {str(t): float(reach[t][a, b].mean()) for t in TAUS_EXT}
            okb = [t for t in TAUS_EXT if reach[t][a, b].mean() >= 0.95]
            tau_beta = max(okb) if okb else 0.0
            # per-candidate Bonferroni bound violations (selection-pairs estimand), both defaults
            viol = {}
            for dn, dv in DEFAULTS.items():
                j = NAMES_EXT.index(dv); g = est - est[j]; s = (boot - boot[:, [j]]).std(axis=0, ddof=1)
                lcb = g - norm.ppf(1 - ALPHA / len(NAMES_EXT)) * s
                pg = np.array([Qsame[n] - Qsame[dv] for n in NAMES_EXT])
                m = np.arange(len(NAMES_EXT)) != j
                viol[dn] = {"exceed": int((lcb[m] > pg[m]).sum()), "false_positive": int(((lcb[m] > 0) & (pg[m] <= 0)).sum())}
            f = {"n_pairs": int(len(sel)), "coverage": cov, "preservation": pres, "tau_beta95": tau_beta, "violations": viol, "selectors": {}}
            for dn, dv in DEFAULTS.items():
                sc = dv.split("|")[1]
                rules = {"reach_beta95": f"{tau_beta}|{sc}", "stage1": f"{cov['tau_star']['0.95']}|{sc}",
                         "stage1_sat": dv if cov["lower"]["0.6"] >= 0.95 else f"{cov['tau_star']['0.95']}|{sc}"}
                for eps in EPS:
                    rules[f"preserve{int(round(eps * 100)):02d}"] = f"{pres[str(eps)]['tau_star']['0.95']}|{sc}"
                for m in ("argmax", "cert_stepdown", "stepm"):
                    rules[m] = select(m, est, boot, NAMES_EXT, dv)[0]
                ch, oi = order_stage(d, idx, HK, sel, mats, reach, cov["tau_star"]["0.95"], dv, seed=k)
                rules["two_stage"] = ch
                for m, c in rules.items():
                    f["selectors"][f"{dn}|{m}"] = {"choice": c, "switched": c != dv, **{f"gain_{q}": v for q, v in gains(c, dv, Q).items()}}
                # two-stage against its own order criterion: population beta on U
                U = reach[cov["tau_star"]["0.95"]][a, b] & oks
                def qU(n):
                    x = mats[n][a[U], b[U]]
                    return float(spearmanr(x, yb[U]).statistic) if U.sum() > 10 and np.std(x) > 0 else 0.0
                f["selectors"][f"{dn}|two_stage"]["gain_order_pop_vs_anchor"] = qU(ch) - qU(oi["anchor"])
                f["selectors"][f"{dn}|two_stage"]["stage2"] = {kk: vv for kk, vv in oi.items() if kk != "est"}
            folds.append(f)
        rec["constructions"][con] = {"Qtrue": Qtrue, "Qpop": Qpop, "truth_components": comp, "folds": folds,
                                     "best_true": max(Qtrue, key=Qtrue.get), "best_pop": max(Qpop, key=Qpop.get)}
    rec["seconds"] = round(time.time() - t0)
    json.dump(rec, open(path, "w"), indent=1)
    return key


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = list(itertools.product(CONDITIONS, NS, SEEDS)) + [("none", 30000, s) for s in range(10, 15)]
    if len(sys.argv) > 1:
        sel = sys.argv[1:]
        grid = [g for g in grid if f"{g[0]}_N{g[1]}_seed{g[2]}" in sel]
    with Pool(int(os.environ.get("NPROC", 2))) as pool:
        for k in pool.imap_unordered(run_world, grid):
            print(k, flush=True)


if __name__ == "__main__":
    main()
