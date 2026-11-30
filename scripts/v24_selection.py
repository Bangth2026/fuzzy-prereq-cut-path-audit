#!/usr/bin/env python3
"""Release 10.0.0, Sections A, B, D, E and G of docs/v24_analysis_plan.md on the real graphs.

Per graph (same split, halves, pair samples and seeds as scripts/v23_selection.py): the 40 candidates; both bootstraps
(concept only; learner and concept); seven selectors against both defaults, evaluated on the other half with harm at
0.001 and one SE; reversed-pair placebo with forward beta on the same pairs; beta variants on the selection half
(leave-one-out centring; N = learners who answered a after b; on Junyi transition also beta from unsuggested attempts):
argmax and certified choices. On Junyi: percentile interval of the agreement between behavioural and crowd quality.
Writes results/v24/selection.json (resumable by graph)."""
from __future__ import annotations
import hashlib, json, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import TAUS, SCORES, tag_of, build_graph, cut, score_matrix, behavioural_scores, spearman_boot  # noqa: E402
from v23_selection import eval_se  # noqa: E402
from v24_common import SELECTORS, select, beta_blocks, boot_lc, load_log  # noqa: E402
from data.loaders import load_junyi_expert, load_junyi_with_suggested  # noqa: E402
from fuzzykg.construction import ConstructionConfig, preprocess  # noqa: E402
from heldout_transitions import split_id  # noqa: E402

OUT = "results/v24/selection.json"
GRAPHS = [("junyi", "kc", "transition"), ("junyi", "kc", "copractice"), ("eedi12", "kc", "transition"), ("eedi12", "kc", "copractice"),
          ("assist2012", "kc", "transition"), ("assist2012", "kc", "copractice"),
          ("2017", "kc", "copractice"), ("2017", "kc", "transition"), ("2015", "kc", "copractice"), ("2015", "kc", "transition"),
          ("2009", "kc", "copractice"), ("2009", "kc", "transition")]
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}
CERT = ("cert_stepdown", "stepm", "cert_bonf")


def half(uid):
    return int(hashlib.md5(("h2" + str(uid)).encode()).hexdigest()[:8], 16) % 2


def choices(est, boot):
    out = {"argmax": NAMES[int(np.argmax(est))]}
    for dn, dv in DEFAULTS.items():
        for m in CERT:
            out[f"{dn}|{m}"] = select(m, est, boot, NAMES, dv)[0]
    return out


def run(rel, lev, con, crowd):
    tag = tag_of(rel, lev, con) if rel not in ("eedi12", "assist2012") else f"{rel}_{con}"
    t0 = time.time()
    d = load_log(rel, lev)
    G0, _ = build_graph(d[d.split == "train"], con)
    idx = {l: i for i, l in enumerate(G0.labels)}
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
    beta = [behavioural_scores(d, idx, H[k]) for k in (0, 1)]
    rec = {"n_nodes": int(G0.n), "n_links": int(G0.m), "links_0.2": int(cut(G0, 0.2).m), "held_learners": int(held.size),
           "held_halves": [int(len(h)) for h in H], "n_pairs": [int(len(b)) for b in beta], "folds": []}
    if min(len(b) for b in beta) < 50:
        rec["insufficient"] = True
        return tag, rec
    mats = {}
    for t in TAUS:
        Gt = cut(G0, t)
        for s in SCORES:
            mats[f"{t}|{s}"] = score_matrix(Gt, s)
    uns = None
    if rel == "junyi" and con == "transition":
        raw = load_junyi_with_suggested(); raw = raw[~raw.suggested].drop(columns=["suggested"])
        uns = preprocess(raw, ConstructionConfig()); uns["split"] = uns.user_id.map(split_id)
    for k in (0, 1):
        sel, ev = beta[k], beta[1 - k]
        sa, sb, sy = sel.a.to_numpy(), sel.b.to_numpy(), sel.beta.to_numpy()
        ea, eb, ey = ev.a.to_numpy(), ev.b.to_numpy(), ev.beta.to_numpy()
        Xs = np.vstack([mats[n][sa, sb] for n in NAMES]); Xe = np.vstack([mats[n][ea, eb] for n in NAMES])
        test = np.array([spearmanr(x, ey).statistic if np.std(x) > 0 else 0.0 for x in Xe])
        bc = spearman_boot(Xs, sy, sa, sb, B=1000, seed=7 + k)
        prs = np.c_[sa, sb]; blk = beta_blocks(d, idx, H[k], prs)
        bl = boot_lc(Xs, blk, sa, sb, B=1000, seed=7 + k)
        f = {"n_select": int(len(sel)), "n_eval": int(len(ev)), "select_q": dict(zip(NAMES, map(float, bc[0]))),
             "eval_q": dict(zip(NAMES, map(float, test))), "selectors": {}}
        for bname, (est, boot) in (("concept", bc), ("learner_concept", bl)):
            f[f"sd_{bname}"] = dict(zip(NAMES, map(float, (boot - boot[:, [NAMES.index("0.0|product")]]).std(0, ddof=1))))
            for dn, dv in DEFAULTS.items():
                di = NAMES.index(dv)
                for m in SELECTORS:
                    ch, info = select(m, est, boot, NAMES, dv); ci = NAMES.index(ch)
                    g = float(test[ci] - test[di]); se = eval_se(Xe[ci], Xe[di], ey, ea, eb) if ch != dv else 0.0
                    f["selectors"][f"{bname}|{dn}|{m}"] = {"choice": ch, "switched": info["switched"], "eval_gain": g, "eval_se": se,
                                                          "harm_0.001": bool(info["switched"] and g < -0.001), "harm_1se": bool(info["switched"] and g < -se)}
        # placebo: reversed beta and forward beta on the same pairs (evaluation half)
        rev = behavioural_scores(d, idx, H[1 - k], pairs=np.c_[eb, ea]).beta.to_numpy(); okr = np.isfinite(rev)
        f["placebo"] = {"n_pairs": int(okr.sum()),
                        "reversed": {n: float(spearmanr(Xe[j][okr], rev[okr]).statistic) if np.std(Xe[j][okr]) > 0 else 0.0 for j, n in enumerate(NAMES)},
                        "forward_same_pairs": {n: float(spearmanr(Xe[j][okr], ey[okr]).statistic) if np.std(Xe[j][okr]) > 0 else 0.0 for j, n in enumerate(NAMES)}}
        # beta variants on the selection half (learner-and-concept bootstrap)
        var = {}
        for vname, kw in (("loo", {"centring": "loo"}), ("n_later", {"nset": "later"})):
            bv = beta_blocks(d, idx, H[k], prs, **kw); ok = bv["ok"]
            if ok.sum() < 50:
                var[vname] = {"n_defined": int(ok.sum())}; continue
            sub = {kk: (vv[ok] if hasattr(vv, "shape") and vv.shape[0] == len(ok) else vv) for kk, vv in bv.items()}
            e2, b2 = boot_lc(Xs[:, ok], sub, sa[ok], sb[ok], B=1000, seed=17 + k)
            var[vname] = {"n_defined": int(ok.sum()), "corr_with_beta": float(spearmanr(sub["beta"], sy[ok]).statistic), **choices(e2, b2)}
        if uns is not None:
            bu = beta_blocks(uns, idx, H[k], prs); ok = bu["ok"]
            sub = {kk: (vv[ok] if hasattr(vv, "shape") and vv.shape[0] == len(ok) else vv) for kk, vv in bu.items()}
            e2, b2 = boot_lc(Xs[:, ok], sub, sa[ok], sb[ok], B=1000, seed=27 + k)
            var["unsuggested"] = {"n_defined": int(ok.sum()), "corr_with_beta": float(spearmanr(sub["beta"], sy[ok]).statistic), **choices(e2, b2),
                                  "select_q": dict(zip(NAMES, map(float, e2)))}
        f["variants"] = var
        if crowd is not None:
            A, Bn, y = crowd
            ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)]); ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in Bn])
            Xc = np.vstack([np.where(ok, mats[n][ib, ia], 0.0) for n in NAMES])
            ce, cb = spearman_boot(Xc, y, A, Bn, B=1000, seed=41)
            est_l, boot_l = bl
            ag = np.array([spearmanr(boot_l[i], cb[i]).statistic for i in range(1000)])
            f["crowd"] = {"crowd_q": dict(zip(NAMES, map(float, ce))), "agreement": float(spearmanr(est_l, ce).statistic),
                          "agreement_ci": [float(np.nanpercentile(ag, 2.5)), float(np.nanpercentile(ag, 97.5))]}
            if "unsuggested" in var:
                f["crowd"]["agreement_unsuggested"] = float(spearmanr(list(var["unsuggested"]["select_q"].values()), ce).statistic)
        rec["folds"].append(f)
    rec["seconds"] = round(time.time() - t0)
    return tag, rec


def main():
    os.makedirs("results/v24", exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    _, ann = load_junyi_expert()
    crowd = (ann.Exercise_A.astype(str).to_numpy(), ann.Exercise_B.astype(str).to_numpy(), ann.Prerequisite_avg.to_numpy())
    only = sys.argv[1:]
    for g in GRAPHS:
        tag = tag_of(*g) if g[0] not in ("eedi12", "assist2012") else f"{g[0]}_{g[2]}"
        if tag in res or (only and tag not in only):
            continue
        tag, r = run(*g, crowd if g[0] == "junyi" else None); res[tag] = r
        print(tag, r.get("seconds"), r["held_learners"], r["n_pairs"], {k: v["choice"] for k, v in r["folds"][0]["selectors"].items() if v["switched"] and "learner" in k} if r.get("folds") else "insufficient", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
