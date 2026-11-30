#!/usr/bin/env python3
"""Release 9.0.0, Section B of docs/v23_analysis_plan.md: does certified selection keep its promise where the answer
is known? Semi-synthetic worlds (fuzzykg.semisynthetic), both constructions, both folds of behavioural
cross-validation; every selector of v23_common against both defaults; gains judged against a population criterion
(beta on a fresh cohort of 20,000 learners of the same world) and against the true prerequisite score.
Writes results/v23/coverage/<world>.json (one file per world, resumable)."""
from __future__ import annotations
import hashlib, json, os, sys, itertools
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.semisynthetic import World, make_dag, _simulate  # noqa: E402
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_fuzzy_graph, build_transition_graph, preprocess  # noqa: E402
from fuzzykg.semisynthetic import true_prereq_score  # noqa: E402
from v22_common import TAUS, SCORES, cut, score_matrix, behavioural_scores, spearman_boot  # noqa: E402
from v23_common import per_candidate_lcb  # noqa: E402
from v24_common import SELECTORS, select, beta_blocks, boot_lc  # noqa: E402
from heldout_transitions import split_id  # noqa: E402

OUT = "results/v24/coverage"
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}


def cohort(w: World, learner_seed: int, N: int):
    rng = np.random.default_rng(w.seed)
    comm, ps, pd_, pw = make_dag(w, rng)
    K = comm.size
    o = np.argsort(pd_, kind="stable"); pptr = np.zeros(K + 1, np.int64); np.add.at(pptr, pd_ + 1, 1); pptr = np.cumsum(pptr)
    o2 = np.argsort(ps, kind="stable"); cptr = np.zeros(K + 1, np.int64); np.add.at(cptr, ps + 1, 1); cptr = np.cumsum(cptr)
    U, C, Y = _simulate(K, comm, w.B, w.span, pptr, ps[o], pw[o], cptr, pd_[o2], N, w.noise, w.suggest, w.interleave, w.learn, w.max_tries, learner_seed)
    log = pd.DataFrame({"user_id": U.astype(str), "kc": C, "correct": Y.astype(int), "order": np.arange(U.size)})
    truth = {"community": comm, "dag_src": ps, "dag_dst": pd_, "dag_w": pw}
    return log, truth


def half(uid):
    return int(hashlib.md5(("h2" + str(uid)).encode()).hexdigest()[:8], 16) % 2


def run_world(args):
    N, inter, sug, seed = args
    key = f"N{N}_i{inter}_s{sug}_seed{seed}"
    path = f"{OUT}/{key}.json"
    if os.path.exists(path):
        return key
    w = World(N=N, interleave=inter, suggest=sug, seed=seed, noise=0.2, p_comm=0.85)
    log, truth = cohort(w, seed, N)
    K = truth["community"].size
    S_true = true_prereq_score(truth, K)
    d = preprocess(log, ConstructionConfig()); d["split"] = d.user_id.map(split_id)
    pop, _ = cohort(w, 10_000 + seed, 20_000); pop = preprocess(pop, ConstructionConfig())
    rec = {"world": key, "N": N, "constructions": {}}
    for con in ("transition", "copractice"):
        tr = d[d.split == "train"].drop(columns=["split"])
        G0, _ = (build_transition_graph(tr, replace(TransitionConfig(), tau_E=0.0), preprocessed=True) if con == "transition"
                 else build_fuzzy_graph(tr, replace(ConstructionConfig(), tau_E=0.0), preprocessed=True))
        # node ids of the graph are labels (concept ids as strings); work on all K concepts
        idx = {l: i for i, l in enumerate(G0.labels)}
        lab_to_k = np.array([int(l) for l in G0.labels])
        held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
        beta = [behavioural_scores(d, idx, held[hh == k]) for k in (0, 1)]
        if min(len(b) for b in beta) < 50:
            rec["constructions"][con] = {"insufficient": [int(len(b)) for b in beta]}
            continue
        mats = {}
        for t in TAUS:
            Gt = cut(G0, t)
            for s in SCORES:
                mats[f"{t}|{s}"] = score_matrix(Gt, s)
        # population and truth on all ordered pairs of graph nodes with beta defined in the population
        allp = np.array([(a, b) for a in range(G0.n) for b in range(G0.n) if a != b])
        bp = behavioural_scores(pop.assign(), idx, pop.user_id.unique(), pairs=allp)
        okp = np.isfinite(bp.beta.to_numpy())
        pa, pb, pbeta = allp[okp, 0], allp[okp, 1], bp.beta.to_numpy()[okp]
        Qpop = {n: float(spearmanr(M[pa, pb], pbeta).statistic) if np.std(M[pa, pb]) > 0 else 0.0 for n, M in mats.items()}
        ta, tb = lab_to_k[allp[:, 0]], lab_to_k[allp[:, 1]]
        tt = S_true[ta, tb]
        Qtrue = {n: float(spearmanr(M[allp[:, 0], allp[:, 1]], tt).statistic) if np.std(M[allp[:, 0], allp[:, 1]]) > 0 else 0.0 for n, M in mats.items()}
        folds = []
        for k in (0, 1):
            sel = beta[k]
            X = np.vstack([mats[n][sel.a.to_numpy(), sel.b.to_numpy()] for n in NAMES])
            est_c, boot_c = spearman_boot(X, sel.beta.to_numpy(), sel.a.to_numpy(), sel.b.to_numpy(), B=1000, seed=7 + k)
            HK = held[hh == k]; prs = np.c_[sel.a.to_numpy(), sel.b.to_numpy()]
            blk = beta_blocks(d, idx, HK, prs)
            est_l, boot_l = boot_lc(X, blk, prs[:, 0], prs[:, 1], B=1000, seed=7 + k)
            f = {"n_pairs": int(len(sel)), "selectors": {}}
            # estimand on the same pairs: population beta (20,000 learners) on the pairs of this selection sample
            bs = behavioural_scores(pop, idx, pop.user_id.unique(), pairs=np.c_[sel.a.to_numpy(), sel.b.to_numpy()])
            yb = bs.beta.to_numpy(); oks = np.isfinite(yb)
            Qsame = {n: float(spearmanr(X[j][oks], yb[oks]).statistic) if np.std(X[j][oks]) > 0 else 0.0 for j, n in enumerate(NAMES)}
            f["n_same_defined"] = int(oks.sum())
            for bname, est, boot in (("concept", est_c, boot_c), ("learner_concept", est_l, boot_l)):
             for dn, dv in DEFAULTS.items():
                lcb_all = per_candidate_lcb(est, boot, NAMES, dv)
                gp = np.array([Qpop[n] - Qpop[dv] for n in NAMES])
                gs = np.array([Qsame[n] - Qsame[dv] for n in NAMES])
                f.setdefault("per_candidate_violation_same", {})[f"{bname}|{dn}"] = float(np.mean(lcb_all > gs))
                f.setdefault("false_certification_same", {})[f"{bname}|{dn}"] = {"non_improving": int((gs <= 0).sum()), "certified": int((lcb_all[gs <= 0] > 0).sum())}
                f.setdefault("per_candidate_violation", {})[f"{bname}|{dn}"] = float(np.mean(lcb_all > gp))
                nonimp = gp <= 0
                f.setdefault("false_certification", {})[f"{bname}|{dn}"] = {"non_improving": int(nonimp.sum()),
                                                                "certified": int((lcb_all[nonimp] > 0).sum())}
                for m in SELECTORS:
                    ch, info = select(m, est, boot, NAMES, dv)
                    f["selectors"][f"{bname}|{dn}|{m}"] = {"choice": ch, "switched": info["switched"], "lcb": info.get("lcb"),
                                                   "gain_pop": Qpop[ch] - Qpop[dv], "gain_true": Qtrue[ch] - Qtrue[dv], "gain_same": Qsame[ch] - Qsame[dv]}
            folds.append(f)
        rec["constructions"][con] = {"n_pairs_pop": int(okp.sum()), "Qpop": Qpop, "Qtrue": Qtrue, "folds": folds,
                                     "best_pop": max(Qpop, key=Qpop.get), "best_true": max(Qtrue, key=Qtrue.get)}
    json.dump(rec, open(path, "w"), indent=1)
    return key


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = list(itertools.product((1000, 3000, 10000), (0.0, 0.3), (0.0, 0.2), range(5)))
    only = sys.argv[1:]
    if only:
        grid = grid[:int(only[0])]
    with Pool(2) as pool:
        for k in pool.imap_unordered(run_world, grid):
            print(k, flush=True)


if __name__ == "__main__":
    main()
