#!/usr/bin/env python3
"""Release 21.0.0. Adds the criterion on the selection pairs (gain_same) to the reach-target baseline of the 60 worlds of
results/v24/coverage, whose files do not store Qsame per candidate. As in scripts/v24_coverage.py, the criterion is
beta of a fresh population cohort of 20,000 learners (seed 10,000 + seed) on the pairs of the selection half.
Reads and rewrites results/v33/reach_sim/v24__<world>.json (adds gain_same to each reach95 selector)."""
from __future__ import annotations
import glob, json, os, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.semisynthetic import World  # noqa: E402
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_fuzzy_graph, build_transition_graph, preprocess  # noqa: E402
from v22_common import cut, score_matrix, behavioural_scores  # noqa: E402
from v24_coverage import cohort, half  # noqa: E402
from heldout_transitions import split_id  # noqa: E402
from v33_reach_sim import DEF  # noqa: E402


def run(out):
    r = json.load(open(out))
    if all(x.get("gain_same") is not None for c in r["constructions"].values() for f in c["folds"] for x in f["selectors"].values()):
        return out
    p = r["world"].split("_"); N, i, s, seed = int(p[0][1:]), float(p[1][1:]), float(p[2][1:]), int(p[3][4:])
    w = World(N=N, interleave=i, suggest=s, seed=seed, noise=0.2, p_comm=0.85)
    log, _ = cohort(w, seed, N); pop, _ = cohort(w, 10_000 + seed, 20_000); pop = preprocess(pop, ConstructionConfig())
    d = preprocess(log, ConstructionConfig()); d["split"] = d.user_id.map(split_id)
    tr = d[d.split == "train"].drop(columns=["split"])
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    for con, c in r["constructions"].items():
        G0, _ = (build_transition_graph(tr, replace(TransitionConfig(), tau_E=0.0), preprocessed=True) if con == "transition"
                 else build_fuzzy_graph(tr, replace(ConstructionConfig(), tau_E=0.0), preprocessed=True))
        idx = {l: j for j, l in enumerate(G0.labels)}
        for k, f in enumerate(c["folds"]):
            sel = behavioural_scores(d, idx, held[hh == k]); a, b = sel.a.to_numpy(), sel.b.to_numpy()
            yb = behavioural_scores(pop, idx, pop.user_id.unique(), pairs=np.c_[a, b]).beta.to_numpy(); oks = np.isfinite(yb)
            def q(n):
                t, sc = n.split("|"); x = score_matrix(cut(G0, float(t)), sc)[a, b][oks]
                return float(spearmanr(x, yb[oks]).statistic) if np.std(x) > 0 else 0.0
            for dn, (dv, _) in DEF.items():
                x = f["selectors"][f"{dn}|reach95"]
                x["gain_same"] = q(x["choice"]) - q(dv) if x["switched"] else 0.0
    json.dump(r, open(out, "w"), indent=1)
    return out


if __name__ == "__main__":
    files = sorted(glob.glob("results/v33/reach_sim/v24__*.json"))
    with Pool(int(os.environ.get("NPROC", 3))) as pool:
        for o in pool.imap_unordered(run, files):
            print(o, flush=True)
