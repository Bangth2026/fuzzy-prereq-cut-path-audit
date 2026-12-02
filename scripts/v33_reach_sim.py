#!/usr/bin/env python3
"""Release 21.0.0 (docs/v33_analysis_log.md). The reach-target baseline of Section 4.4 on the simulated graphs (results/v24/
coverage, 60 worlds) and on the misspecified worlds (results/v32/misspec, 100 worlds).

The baseline keeps the largest threshold in the grid at which at least 95% of the beta pairs of the selection half are
reachable by a path, and keeps the path score of the declared default: tau*|product against the graded default
(0.0|product), tau*|hop against the crisp default (0.2|hop). It uses no criterion value.

Each world is regenerated with the code and seeds of scripts/v24_coverage.py or scripts/v32_misspec.py: learners, split,
graph and beta pairs of both halves (the population cohort is not needed).
Check: the number of beta pairs of each fold must equal n_pairs of the stored file. The quality of the chosen candidate
on all pairs and on the true score is read from the stored file (Qpop, Qtrue); on the selection pairs (Qsame) it is
available only for the misspecified worlds, whose files store it.
Writes results/v33/reach_sim/<study>__<world>.json."""
from __future__ import annotations
import glob, json, os, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.semisynthetic import World  # noqa: E402
from fuzzykg.semisynthetic_misspec import MisWorld, simulate_mis  # noqa: E402
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_fuzzy_graph, build_transition_graph, preprocess  # noqa: E402
from v22_common import TAUS, SCORES, cut, score_matrix, behavioural_scores  # noqa: E402
from v24_coverage import cohort, half  # noqa: E402
from heldout_transitions import split_id  # noqa: E402

OUT = "results/v33/reach_sim"
TARGET = 0.95
DEF = {"graded": ("0.0|product", "product"), "crisp": ("0.2|hop", "hop")}
CONDITIONS = {"none": dict(), "topic": dict(sd_topic=0.8), "skip_mild": dict(sd_topic=0.5, skip=0.25),
              "skip": dict(sd_topic=0.8, skip=0.5), "curriculum": dict(curr=0.5, uneven=True)}


def logs(study, rec):
    if study == "v24":
        N, i, s, seed = rec["_spec"]
        w = World(N=N, interleave=i, suggest=s, seed=seed, noise=0.2, p_comm=0.85)
        log, _ = cohort(w, seed, N)
    else:
        w = MisWorld(N=rec["N"], seed=rec["seed"], **CONDITIONS[rec["condition"]])
        log, _ = simulate_mis(w, rec["seed"], w.N)
    return log


def run(path):
    study = "v24" if "/v24/" in path else "v32"
    name = os.path.basename(path)[:-5]
    out = f"{OUT}/{study}__{name}.json"
    if os.path.exists(out):
        return out
    rec = json.load(open(path))
    if study == "v24":
        p = name.split("_")       # N10000_i0.0_s0.0_seed0
        rec["_spec"] = (int(p[0][1:]), float(p[1][1:]), float(p[2][1:]), int(p[3][4:]))
    log = logs(study, rec)
    d = preprocess(log, ConstructionConfig()); d["split"] = d.user_id.map(split_id)
    res = {"study": study, "world": name, "constructions": {}}
    for con, c in rec["constructions"].items():
        if "folds" not in c:
            continue
        tr = d[d.split == "train"].drop(columns=["split"])
        G0, _ = (build_transition_graph(tr, replace(TransitionConfig(), tau_E=0.0), preprocessed=True) if con == "transition"
                 else build_fuzzy_graph(tr, replace(ConstructionConfig(), tau_E=0.0), preprocessed=True))
        idx = {l: i for i, l in enumerate(G0.labels)}
        held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
        reach = {t: score_matrix(cut(G0, t), "hop") > 0 for t in TAUS}
        folds = []
        for k in (0, 1):
            sel = behavioural_scores(d, idx, held[hh == k])
            a, b = sel.a.to_numpy(), sel.b.to_numpy()
            assert len(sel) == c["folds"][k]["n_pairs"], (name, con, k, len(sel), c["folds"][k]["n_pairs"])
            cov = {str(t): float(reach[t][a, b].mean()) for t in TAUS}
            ok = [t for t in TAUS if reach[t][a, b].mean() >= TARGET]
            tstar = max(ok) if ok else min(TAUS)
            Qsame = c["folds"][k].get("Qsame")
            f = {"coverage": cov, "tau": tstar, "selectors": {}}
            for dn, (dv, sc) in DEF.items():
                ch = f"{tstar}|{sc}"
                gs = (Qsame[ch] - Qsame[dv]) if Qsame is not None else None
                f["selectors"][f"{dn}|reach95"] = {"choice": ch, "switched": ch != dv, "gain_same": gs,
                                                   "gain_pop": c["Qpop"][ch] - c["Qpop"][dv], "gain_true": c["Qtrue"][ch] - c["Qtrue"][dv]}
            folds.append(f)
        res["constructions"][con] = {"folds": folds}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    return out


def main():
    files = sorted(glob.glob("results/v24/coverage/*.json")) + sorted(glob.glob("results/v32/misspec/*.json"))
    if len(sys.argv) > 1:
        files = [f for f in files if any(s in f for s in sys.argv[1:])]
    with Pool(int(os.environ.get("NPROC", 2))) as pool:
        for o in pool.imap_unordered(run, files):
            print(o, flush=True)


if __name__ == "__main__":
    main()
