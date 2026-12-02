#!/usr/bin/env python3
"""Release 18.0.0, Section B of docs/v30_analysis_plan.md: number of learner blocks G and of bootstrap replicates B in
the learner-and-concept bootstrap. Writes results/v30/bootstrap_sensitivity.json."""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import v24_common as W
from v22_common import TAUS, SCORES, build_graph, cut, score_matrix, behavioural_scores
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}
half = lambda u: int(hashlib.md5(("h2" + str(u)).encode()).hexdigest()[:8], 16) % 2
GD = NAMES.index("0.0|product"); out = {}
for rel, con in (("2009", "transition"), ("2009", "copractice"), ("2015", "transition")):
    d = W.load_log(rel, "kc"); G0, _ = build_graph(d[d.split == "train"], con); idx = {l: i for i, l in enumerate(G0.labels)}
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES}
    rec = []
    for k in (0, 1):
        Hk = held[hh == k]; b = behavioural_scores(d, idx, Hk); prs = np.c_[b.a.to_numpy(), b.b.to_numpy()]
        X = np.vstack([mats[n][prs[:, 0], prs[:, 1]] for n in NAMES]); r = {}
        for G, Bn in ((50, 1000), (100, 1000), (200, 1000), (500, 1000), (200, 2000), (200, 5000)):
            blk = W.beta_blocks(d, idx, Hk, prs, G=G)
            est, boot = W.boot_lc(X, blk, prs[:, 0], prs[:, 1], B=Bn, seed=7 + k)
            sd = (boot - boot[:, [GD]]).std(0, ddof=1)
            r[f"G{G}_B{Bn}"] = {"sd_gain_median": float(np.median(np.delete(sd, GD))),
                                "choices": {f"{dn}|{m}": W.select(m, est, boot, NAMES, dv)[0] for dn, dv in DEFAULTS.items() for m in ("cert_bonf", "cert_stepdown", "stepm")}}
        ref = r["G200_B1000"]["choices"]
        for key in r:
            r[key]["same_as_G200_B1000"] = r[key]["choices"] == ref
        rec.append(r)
        print(rel, con, k, {key: (round(v["sd_gain_median"], 4), v["same_as_G200_B1000"]) for key, v in r.items()}, flush=True)
    out[f"{rel}_{con}"] = rec
json.dump(out, open("results/v30/bootstrap_sensitivity.json", "w"), indent=1)
