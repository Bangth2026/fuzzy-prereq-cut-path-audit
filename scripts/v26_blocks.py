#!/usr/bin/env python3
"""Release 12.0.0, Section D of docs/v26_analysis_plan.md: 200 hash blocks against one block per learner in the
learner-and-concept bootstrap. Graphs: ASSISTments 2009 (both) and, by the deviation recorded in the plan,
ASSISTments 2015 transition in place of ASSISTments 2012 transition (one block per learner on 20,000 pairs x 3,000
learners exceeds the memory of the machine). Writes results/v26/blocks.json."""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import v24_common as W
from v22_common import TAUS, SCORES, build_graph, cut, score_matrix, behavioural_scores
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}
half = lambda u: int(hashlib.md5(("h2" + str(u)).encode()).hexdigest()[:8], 16) % 2
out = {}
orig = W.block_of
for rel, con in (("2009", "transition"), ("2009", "copractice"), ("2015", "transition")):
    d = W.load_log(rel, "kc"); G0, _ = build_graph(d[d.split == "train"], con); idx = {l: i for i, l in enumerate(G0.labels)}
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held])
    mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES}
    rec = []
    for k in (0, 1):
        Hk = held[hh == k]; b = behavioural_scores(d, idx, Hk); prs = np.c_[b.a.to_numpy(), b.b.to_numpy()]
        X = np.vstack([mats[n][prs[:, 0], prs[:, 1]] for n in NAMES]); r = {}
        for mode in ("hash200", "per_learner"):
            if mode == "hash200":
                W.block_of = orig; G = 200
            else:
                pos = {u: i for i, u in enumerate(Hk)}; W.block_of = lambda u, G, pos=pos: pos[u]; G = len(Hk)
            blk = W.beta_blocks(d, idx, Hk, prs, G=G)
            est, boot = W.boot_lc(X, blk, prs[:, 0], prs[:, 1], B=1000, seed=7 + k)
            sd = (boot - boot[:, [NAMES.index("0.0|product")]]).std(0, ddof=1)
            r[mode] = {"G": G, "sd_gain_median": float(np.median(np.delete(sd, NAMES.index("0.0|product")))),
                       "choices": {f"{dn}|{m}": W.select(m, est, boot, NAMES, dv)[0] for dn, dv in DEFAULTS.items() for m in ("cert_bonf", "cert_stepdown", "stepm")}}
        W.block_of = orig
        r["same_choices"] = r["hash200"]["choices"] == r["per_learner"]["choices"]
        rec.append(r)
        print(rel, con, k, len(Hk), round(r["hash200"]["sd_gain_median"], 4), round(r["per_learner"]["sd_gain_median"], 4), r["same_choices"], flush=True)
    out[f"{rel}_{con}"] = rec
json.dump(out, open("results/v26/blocks.json", "w"), indent=1)
