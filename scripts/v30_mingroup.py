#!/usr/bin/env python3
"""Release 18.0.0, Section C of docs/v30_analysis_plan.md: minimum group size 20 and 50 in Eq. (1) on Junyi transition.
Same halves, pair sampling and seeds as results/v24/selection.json. Writes results/v30/mingroup.json."""
import hashlib, json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import v24_common as W
from v22_common import TAUS, SCORES, build_graph, cut, score_matrix, behavioural_scores
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}
half = lambda u: int(hashlib.md5(("h2" + str(u)).encode()).hexdigest()[:8], 16) % 2
d = W.load_log("junyi", "kc"); G0, _ = build_graph(d[d.split == "train"], "transition"); idx = {l: i for i, l in enumerate(G0.labels)}
held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES}
out = {}
for mg in (20, 50):
    beta = [behavioural_scores(d, idx, H[k], min_group=mg) for k in (0, 1)]
    folds = []
    for k in (0, 1):
        sel, ev = beta[k], beta[1 - k]
        sa, sb = sel.a.to_numpy(), sel.b.to_numpy(); ea, eb, ey = ev.a.to_numpy(), ev.b.to_numpy(), ev.beta.to_numpy()
        Xs = np.vstack([mats[n][sa, sb] for n in NAMES]); Xe = np.vstack([mats[n][ea, eb] for n in NAMES])
        test = np.array([spearmanr(x, ey).statistic if np.std(x) > 0 else 0.0 for x in Xe])
        blk = W.beta_blocks(d, idx, H[k], np.c_[sa, sb], min_group=mg)
        keep = blk["ok"]
        est, boot = W.boot_lc(Xs[:, keep], {kk: (v[keep] if hasattr(v, "shape") and v.shape[0] == len(keep) else v) for kk, v in blk.items()}, sa[keep], sb[keep], B=1000, seed=7 + k)
        f = {"n_select": int(keep.sum()), "n_eval": int(len(ev)), "argmax": NAMES[int(np.argmax(est))], "selectors": {}}
        for dn, dv in DEFAULTS.items():
            di = NAMES.index(dv)
            for m in ("cert_bonf", "cert_stepdown", "stepm"):
                ch = W.select(m, est, boot, NAMES, dv)[0]
                f["selectors"][f"{dn}|{m}"] = {"choice": ch, "eval_gain": float(test[NAMES.index(ch)] - test[di])}
        folds.append(f); print(mg, k, f, flush=True)
    out[str(mg)] = folds
json.dump(out, open("results/v30/mingroup.json", "w"), indent=1)
