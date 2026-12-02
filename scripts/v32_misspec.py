#!/usr/bin/env python3
"""Release 20.0.0 (docs/v32_analysis_log.md, item B): the misspecified-world study of release 19.0.0 on the full grid
(3,000 and 10,000 learners, ten seeds per condition), with two diagnostics recorded per selection:
    placebo    reversed-pair placebo on the evaluation half (as in scripts/v24_selection.py): Spearman of the chosen
               candidate with beta of the pairs and with beta of the reversed pairs, on the same pairs
    narrow     the certified selectors rerun with the narrow comparison group (N = learners who answered a after b)
               on the selection half; G5 of the manuscript keeps the default when the two groups disagree
Text of release 19.0.0 follows.

Release 19.0.0 (docs/v31_analysis_log.md, item B). Does the selection-level error control survive worlds in which
the behavioural score is biased or the platform orders concepts without prerequisite effect?

Worlds of fuzzykg.semisynthetic_misspec at 10,000 learners (where the certified selectors act in Table 3), platform
suggestions 0.2, no interleaving, five seeds per condition:
    none        no departure (the simulator of Section 4.3 with the random stream of this module): reference
    topic       topic-specific ability (sd 0.8) without skipping
    skip_mild   topic-specific ability (sd 0.5) and ability-dependent skipping (skip 0.25)
    skip        topic-specific ability (sd 0.8) and ability-dependent skipping (skip 0.5)
    curriculum  curriculum sequencing without prerequisite effect (curr 0.5) and unequal community sizes
(The first world, skip at 10,000 learners, seed 0, was run alone to time the script; two conditions, none and
skip_mild, were then added. A wider grid with 3,000 learners and ten seeds was started and stopped after six worlds
for lack of time; those files are kept in results/v31/misspec_partial/ and not used. Recorded in
docs/v31_analysis_log.md.)
Everything else (split, constructions, beta, 40 candidates, both bootstraps' learner-and-concept version, population
beta from 20,000 fresh learners, true score) is as in scripts/v24_coverage.py.

Added checks of the certificate on the same worlds:
    cert_bonf_k1   Algorithm 2 with alpha / (K - 1) instead of alpha / K
    cert_bonf_b4k  Algorithm 2 with s(r) from B = 4,000 replicates (seed + 100)
    cert_bonf_pct  Algorithm 2 with the percentile bound: the alpha/K quantile of the B = 4,000 replicate gains
Writes results/v31/misspec/<world>.json."""
from __future__ import annotations
import hashlib, itertools, json, os, sys, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr, norm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.semisynthetic_misspec import MisWorld, simulate_mis  # noqa: E402
from fuzzykg.semisynthetic import true_prereq_score  # noqa: E402
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_fuzzy_graph, build_transition_graph, preprocess  # noqa: E402
from v22_common import TAUS, SCORES, cut, score_matrix, behavioural_scores  # noqa: E402
from v24_common import SELECTORS, select, beta_blocks, boot_lc  # noqa: E402
from heldout_transitions import split_id  # noqa: E402

OUT = "results/v32/misspec"
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}
CONDITIONS = {"none": dict(), "topic": dict(sd_topic=0.8), "skip_mild": dict(sd_topic=0.5, skip=0.25),
              "skip": dict(sd_topic=0.8, skip=0.5), "curriculum": dict(curr=0.5, uneven=True)}
NS = (3000, 10000)
SEEDS = range(10)
ALPHA = 0.05


def half(uid):
    return int(hashlib.md5(("h2" + str(uid)).encode()).hexdigest()[:8], 16) % 2


def extra_selectors(est, boot, boot4k, dv):
    K = len(NAMES); d = NAMES.index(dv); c = int(np.argmax(est)); g = est - est[d]
    out = {}
    s1 = (boot[:, c] - boot[:, d]).std(ddof=1); s4 = (boot4k[:, c] - boot4k[:, d]).std(ddof=1)
    for name, lcb in (("cert_bonf_k1", g[c] - norm.ppf(1 - ALPHA / (K - 1)) * s1),
                      ("cert_bonf_b4k", g[c] - norm.ppf(1 - ALPHA / K) * s4),
                      ("cert_bonf_pct", np.quantile(boot4k[:, c] - boot4k[:, d], ALPHA / K))):
        sw = bool(c != d and lcb > 0)
        out[name] = (NAMES[c] if sw else dv, sw, float(lcb))
    return out


def run_world(args):
    cond, N, seed = args
    key = f"{cond}_N{N}_seed{seed}"
    path = f"{OUT}/{key}.json"
    if os.path.exists(path):
        return key
    t0 = time.time()
    w = MisWorld(N=N, seed=seed, **CONDITIONS[cond])
    log, truth = simulate_mis(w, seed, w.N)
    K = truth["community"].size
    S_true = true_prereq_score(truth, K)
    d = preprocess(log, ConstructionConfig()); d["split"] = d.user_id.map(split_id)
    pop, _ = simulate_mis(w, 10_000 + seed, 20_000); pop = preprocess(pop, ConstructionConfig())
    rec = {"world": key, "condition": cond, "params": CONDITIONS[cond], "N": w.N, "seed": seed,
           "community_sizes": np.bincount(truth["community"]).tolist(), "constructions": {}}
    for con in ("transition", "copractice"):
        tr = d[d.split == "train"].drop(columns=["split"])
        G0, _ = (build_transition_graph(tr, replace(TransitionConfig(), tau_E=0.0), preprocessed=True) if con == "transition"
                 else build_fuzzy_graph(tr, replace(ConstructionConfig(), tau_E=0.0), preprocessed=True))
        idx = {l: i for i, l in enumerate(G0.labels)}
        lab_to_k = np.array([int(l) for l in G0.labels])
        held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
        beta = [behavioural_scores(d, idx, held[hh == k]) for k in (0, 1)]
        if min(len(b) for b in beta) < 50:
            rec["constructions"][con] = {"insufficient": [int(len(b)) for b in beta]}
            continue
        mats = {f"{t}|{s}": score_matrix(cut(G0, t), s) for t in TAUS for s in SCORES}
        allp = np.array([(a, b) for a in range(G0.n) for b in range(G0.n) if a != b])
        bp = behavioural_scores(pop, idx, pop.user_id.unique(), pairs=allp)
        okp = np.isfinite(bp.beta.to_numpy())
        pa, pb, pbeta = allp[okp, 0], allp[okp, 1], bp.beta.to_numpy()[okp]
        Qpop = {n: float(spearmanr(M[pa, pb], pbeta).statistic) if np.std(M[pa, pb]) > 0 else 0.0 for n, M in mats.items()}
        tt = S_true[lab_to_k[allp[:, 0]], lab_to_k[allp[:, 1]]]
        Qtrue = {n: float(spearmanr(M[allp[:, 0], allp[:, 1]], tt).statistic) if np.std(M[allp[:, 0], allp[:, 1]]) > 0 else 0.0
                 for n, M in mats.items()}
        # validity of the proxy in this world: correlation of population beta with the true score over pairs
        beta_truth = float(spearmanr(pbeta, S_true[lab_to_k[pa], lab_to_k[pb]]).statistic)
        folds = []
        for k in (0, 1):
            sel = beta[k]
            X = np.vstack([mats[n][sel.a.to_numpy(), sel.b.to_numpy()] for n in NAMES])
            HK = held[hh == k]; prs = np.c_[sel.a.to_numpy(), sel.b.to_numpy()]
            blk = beta_blocks(d, idx, HK, prs)
            est, boot = boot_lc(X, blk, prs[:, 0], prs[:, 1], B=1000, seed=7 + k)
            _, boot4k = boot_lc(X, blk, prs[:, 0], prs[:, 1], B=4000, seed=107 + k)
            bs = behavioural_scores(pop, idx, pop.user_id.unique(), pairs=prs)
            yb = bs.beta.to_numpy(); oks = np.isfinite(yb)
            Qsame = {n: float(spearmanr(X[j][oks], yb[oks]).statistic) if np.std(X[j][oks]) > 0 else 0.0 for j, n in enumerate(NAMES)}
            f = {"n_pairs": int(len(sel)), "n_same_defined": int(oks.sum()), "Qsame": Qsame, "selectors": {}}
            # diagnostics: narrow comparison group on the selection half; reversed-pair placebo on the evaluation half
            bv = beta_blocks(d, idx, HK, prs, nset="later"); okn = bv["ok"]
            narrow = {}
            if okn.sum() >= 50:
                sub = {kk: (vv[okn] if hasattr(vv, "shape") and vv.shape[0] == len(okn) else vv) for kk, vv in bv.items()}
                en, bn = boot_lc(X[:, okn], sub, prs[okn, 0], prs[okn, 1], B=1000, seed=17 + k)
                for dn, dv in DEFAULTS.items():
                    for m in ("cert_bonf", "cert_stepdown", "stepm"):
                        narrow[f"{dn}|{m}"] = select(m, en, bn, NAMES, dv)[0]
            f_n_narrow = int(okn.sum())
            ev = beta[1 - k]; ea, eb, ey = ev.a.to_numpy(), ev.b.to_numpy(), ev.beta.to_numpy()
            Xe = np.vstack([mats[n][ea, eb] for n in NAMES])
            rev = behavioural_scores(d, idx, held[hh == 1 - k], pairs=np.c_[eb, ea]).beta.to_numpy(); okr = np.isfinite(rev)
            fwd_q = {n: (float(spearmanr(Xe[j][okr], ey[okr]).statistic) if np.std(Xe[j][okr]) > 0 else 0.0) for j, n in enumerate(NAMES)}
            rev_q = {n: (float(spearmanr(Xe[j][okr], rev[okr]).statistic) if np.std(Xe[j][okr]) > 0 else 0.0) for j, n in enumerate(NAMES)}
            for dn, dv in DEFAULTS.items():
                for m in SELECTORS:
                    ch, info = select(m, est, boot, NAMES, dv)
                    f["selectors"][f"{dn}|{m}"] = {"choice": ch, "switched": info["switched"],
                                                   "gain_same": Qsame[ch] - Qsame[dv], "gain_pop": Qpop[ch] - Qpop[dv],
                                                   "gain_true": Qtrue[ch] - Qtrue[dv]}
                for m, (ch, sw, lcb) in extra_selectors(est, boot, boot4k, dv).items():
                    f["selectors"][f"{dn}|{m}"] = {"choice": ch, "switched": sw, "lcb": lcb,
                                                   "gain_same": Qsame[ch] - Qsame[dv], "gain_pop": Qpop[ch] - Qpop[dv],
                                                   "gain_true": Qtrue[ch] - Qtrue[dv]}
            f.update({"n_narrow_defined": f_n_narrow, "narrow": narrow, "placebo_n_pairs": int(okr.sum()),
                      "placebo_forward": fwd_q, "placebo_reversed": rev_q})
            folds.append(f)
        rec["constructions"][con] = {"n_pairs_pop": int(okp.sum()), "beta_truth_spearman": beta_truth,
                                     "Qpop": Qpop, "Qtrue": Qtrue, "folds": folds}
    rec["seconds"] = round(time.time() - t0)
    json.dump(rec, open(path, "w"), indent=1)
    return key


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = list(itertools.product(CONDITIONS, NS, SEEDS))
    if len(sys.argv) > 1:
        grid = grid[:int(sys.argv[1])]
    with Pool(int(os.environ.get("NPROC", 2))) as pool:
        for k in pool.imap_unordered(run_world, grid):
            print(k, flush=True)


if __name__ == "__main__":
    main()
