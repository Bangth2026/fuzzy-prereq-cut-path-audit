#!/usr/bin/env python3
"""Release 9.0.0, Sections A and C of docs/v23_analysis_plan.md, on the eight real graphs of release 8.0.0.

For every graph (same split, halves, pair samples and bootstrap seeds as scripts/v22_bcv.py):
  * the 40 candidates plus five reach-only candidates (1 if reachable at tau_E, else 0);
  * every selector of v23_common against both defaults (graded first), with the harmful-switch rate at two tolerances
    (0.001; one bootstrap SE of the evaluation-half gain, 200 cluster-bootstrap replicates);
  * placebo: Spearman of every candidate with beta of the reversed pair (b, a) on the evaluation half;
  * matched beta: P - N within five strata of the number of distinct concepts met before f(b), weighted by
    min(|P_s|, |N_s|); BCV with the matched beta.
On Junyi in addition (crowd scores of the 1,954 pairs on the training-learner graph):
  * agreement of behavioural and crowd quality within each threshold (n = 8), at the threshold level (n = 5, best score
    per threshold), over all 40 and over the 45 candidates with the reach-only ones;
  * the pairs reached by every candidate (reached at tau_E = 0.3 by hop distance): behavioural and crowd quality of the
    40 candidates on that subset and the BCV choice made on it;
  * mean beta of pairs in the same topic against pairs in different areas (Junyi exercise table).
Writes results/v23/selection.json and results/v23/beta_cache/<graph>.npz.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import TAUS, SCORES, tag_of, load_log, build_graph, cut, score_matrix, behavioural_scores, spearman_boot, cluster_weights  # noqa: E402
from v23_common import SELECTORS, select  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402

OUT = "results/v23/selection.json"
GRAPHS = [("junyi", "kc", "transition"), ("junyi", "kc", "copractice"), ("2017", "kc", "copractice"), ("2017", "kc", "transition"),
          ("2015", "kc", "copractice"), ("2015", "kc", "transition"), ("2009", "kc", "copractice"), ("2009", "kc", "transition")]
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
REACH = [f"{t}|reach" for t in TAUS]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}


def half(uid):
    return int(hashlib.md5(("h2" + str(uid)).encode()).hexdigest()[:8], 16) % 2


def matched_beta(d, node_index, users, pairs, strata=5, min_group=30, min_cell=5):
    """beta of Eq. 2 computed within strata of the position of b's first response among the learner's distinct concepts."""
    sub = d[d.user_id.isin(set(users))]
    sub = sub.assign(node=sub["kc"].astype(str).map(node_index)).dropna(subset=["node"])
    u = sub.user_id.to_numpy(); x = sub.node.to_numpy().astype(np.int64); y = sub.correct.to_numpy().astype(float)
    n = len(node_index)
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size]
    recs = []
    for i in range(starts.size - 1):
        s, e = starts[i], starts[i + 1]; xs, ys = x[s:e], y[s:e]; t = np.arange(e - s)
        order = np.lexsort((t, xs)); xo = xs[order]; fm = np.r_[True, xo[1:] != xo[:-1]]
        nodes = xo[fm]; f = t[order][fm]; yf = ys[order][fm]
        tc = np.where(ys == 1, t, np.inf); mf = np.full(n, np.inf); np.minimum.at(mf, xs, tc)
        pos = np.argsort(np.argsort(f))
        recs.append((nodes, f, yf - yf.mean(), mf[nodes], pos))
    allpos = np.concatenate([r[4] for r in recs])
    edges = np.quantile(allpos, np.linspace(0, 1, strata + 1)[1:-1])
    want = {(int(a), int(b)): j for j, (a, b) in enumerate(pairs)}
    P = len(pairs)
    cP = np.zeros((P, strata)); sP = np.zeros((P, strata)); cN = np.zeros((P, strata)); sN = np.zeros((P, strata))
    A = pairs[:, 0]; Bv = pairs[:, 1]
    byb = {}
    for j, b in enumerate(Bv):
        byb.setdefault(int(b), []).append(j)
    for nodes, f, z, m, pos in recs:
        loc = {int(v): k for k, v in enumerate(nodes)}
        st = np.searchsorted(edges, pos, side="right")
        for b, jl in byb.items():
            kb = loc.get(b)
            if kb is None:
                continue
            fb, zb, sb = f[kb], z[kb], st[kb]
            for j in jl:
                ka = loc.get(int(A[j]))
                if ka is not None and m[ka] < fb:
                    cP[j, sb] += 1; sP[j, sb] += zb
                elif ka is None or f[ka] > fb:
                    cN[j, sb] += 1; sN[j, sb] += zb
    ok_cell = (cP >= min_cell) & (cN >= min_cell)
    w = np.where(ok_cell, np.minimum(cP, cN), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = np.where(ok_cell, sP / np.maximum(cP, 1) - sN / np.maximum(cN, 1), 0.0)
        mb = (w * diff).sum(1) / w.sum(1)
    defined = (cP.sum(1) >= min_group) & (cN.sum(1) >= min_group) & (w.sum(1) > 0)
    return np.where(defined, mb, np.nan)


def eval_se(x_c, x_d, y, a, b, B=200, seed=3):
    W = cluster_weights(a, b, B, np.random.default_rng(seed))
    from scipy.stats import rankdata
    rc, rd, ry = rankdata(x_c), rankdata(x_d), rankdata(y)
    def wc(r):
        sw = W.sum(1); mx = (W @ r) / sw; my = (W @ ry) / sw
        return ((W @ (r * ry)) / sw - mx * my) / np.sqrt(np.maximum((W @ r ** 2) / sw - mx ** 2, 1e-15) * np.maximum((W @ ry ** 2) / sw - my ** 2, 1e-15))
    return float(np.std(wc(rc) - wc(rd), ddof=1))


def run(rel, lev, con, crowd):
    tag = tag_of(rel, lev, con)
    d = load_log(rel, lev)
    G0, _ = build_graph(d[d.split == "train"], con)
    idx = {l: i for i, l in enumerate(G0.labels)}
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
    beta = [behavioural_scores(d, idx, H[k]) for k in (0, 1)]
    mats = {}
    for t in TAUS:
        Gt = cut(G0, t)
        for s in SCORES:
            mats[f"{t}|{s}"] = score_matrix(Gt, s)
        mats[f"{t}|reach"] = (score_matrix(Gt, "hop") > 0).astype(float)
    allnames = NAMES + REACH
    rec = {"n_nodes": int(G0.n), "held_learners": int(held.size), "held_halves": [int(len(h)) for h in H], "folds": []}
    os.makedirs("results/v23/beta_cache", exist_ok=True)
    for k in (0, 1):
        sel, ev = beta[k], beta[1 - k]
        sa, sb, sy = sel.a.to_numpy(), sel.b.to_numpy(), sel.beta.to_numpy()
        ea, eb, ey = ev.a.to_numpy(), ev.b.to_numpy(), ev.beta.to_numpy()
        Xs = np.vstack([mats[n][sa, sb] for n in allnames]); Xe = np.vstack([mats[n][ea, eb] for n in allnames])
        est, boot = spearman_boot(Xs, sy, sa, sb, B=1000, seed=7 + k)
        test = np.array([spearmanr(x, ey).statistic if np.std(x) > 0 else 0.0 for x in Xe])
        rev = behavioural_scores(d, idx, H[1 - k], pairs=np.c_[eb, ea])
        rvy = rev.beta.to_numpy(); okr = np.isfinite(rvy)
        placebo = {n: float(spearmanr(Xe[j][okr], rvy[okr]).statistic) if np.std(Xe[j][okr]) > 0 else 0.0 for j, n in enumerate(allnames)}
        f = {"n_select": int(len(sel)), "n_eval": int(len(ev)), "select_q": dict(zip(allnames, map(float, est))),
             "eval_q": dict(zip(allnames, map(float, test))), "placebo_reversed_eval": placebo, "n_reversed_defined": int(okr.sum()),
             "selectors": {}}
        e40, b40 = est[:40], boot[:, :40]
        for dn, dv in DEFAULTS.items():
            di = NAMES.index(dv)
            for m in SELECTORS:
                ch, info = select(m, e40, b40, NAMES, dv)
                ci = NAMES.index(ch)
                g = float(test[ci] - test[di])
                se = eval_se(Xe[ci], Xe[di], ey, ea, eb) if ch != dv else 0.0
                f["selectors"][f"{dn}|{m}"] = {"choice": ch, "switched": info["switched"], "eval_gain": g, "eval_se": se,
                                               "harm_0.001": bool(info["switched"] and g < -0.001), "harm_1se": bool(info["switched"] and g < -se)}
        # matched beta on the selection half (BCV with it, evaluated on plain beta of the other half)
        mbeta = matched_beta(d, idx, H[k], np.c_[sa, sb]); okm = np.isfinite(mbeta)
        em, bm = spearman_boot(Xs[:40][:, okm], mbeta[okm], sa[okm], sb[okm], B=1000, seed=17 + k)
        f["matched"] = {"n_defined": int(okm.sum()), "corr_with_plain_beta": float(spearmanr(mbeta[okm], sy[okm]).statistic),
                        "select_q": dict(zip(NAMES, map(float, em))), "argmax": NAMES[int(np.argmax(em))]}
        for dn, dv in DEFAULTS.items():
            ch, info = select("cert_stepdown", em, bm, NAMES, dv)
            f["matched"][f"cert_stepdown|{dn}"] = ch
        rec["folds"].append(f)
        np.savez_compressed(f"results/v23/beta_cache/{tag}_half{k}.npz", a=sa, b=sb, beta=sy)
    if crowd is not None:
        A, Bn, y = crowd
        ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)]); ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in Bn])
        cq = {n: float(spearmanr(np.where(ok, mats[n][ib, ia], 0.0), y).statistic) for n in allnames}
        reached_all = ok & (mats["0.3|reach"][ib, ia] > 0)
        cq_sub = {n: float(spearmanr(mats[n][ib, ia][reached_all], y[reached_all]).statistic) if np.std(mats[n][ib, ia][reached_all]) > 0 else 0.0 for n in NAMES}
        cr = {"crowd_q": cq, "n_reached_all": int(reached_all.sum()), "crowd_q_reached_all": cq_sub, "agreement": []}
        ex, _ = load_junyi_expert()
        topic = dict(zip(ex["name"].astype(str), ex["topic"].astype(str))); area = dict(zip(ex["name"].astype(str), ex["area"].astype(str)))
        lab = np.array(G0.labels)
        for k, f in enumerate(rec["folds"]):
            sq = f["select_q"]
            ag = {"all40": float(spearmanr([sq[n] for n in NAMES], [cq[n] for n in NAMES]).statistic),
                  "all45": float(spearmanr([sq[n] for n in allnames], [cq[n] for n in allnames]).statistic),
                  "within_tau": {str(t): float(spearmanr([sq[f'{t}|{s}'] for s in SCORES], [cq[f'{t}|{s}'] for s in SCORES]).statistic) for t in TAUS},
                  "threshold_level_n5": float(spearmanr([max(sq[f'{t}|{s}'] for s in SCORES) for t in TAUS], [max(cq[f'{t}|{s}'] for s in SCORES) for t in TAUS]).statistic)}
            # selection restricted to pairs reached at 0.3 by hop distance
            sel = beta[k]; sa, sb, sy = sel.a.to_numpy(), sel.b.to_numpy(), sel.beta.to_numpy()
            rs = mats["0.3|reach"][sa, sb] > 0
            Xr = np.vstack([mats[n][sa[rs], sb[rs]] for n in NAMES])
            er, br = spearman_boot(Xr, sy[rs], sa[rs], sb[rs], B=1000, seed=27 + k)
            ag["reached_all_pairs_selected"] = int(rs.sum())
            ag["reached_all_beta_vs_crowd_agreement"] = float(spearmanr(er, [cq_sub[n] for n in NAMES]).statistic)
            ag["reached_all_argmax"] = NAMES[int(np.argmax(er))]
            ag["reached_all_cert_stepdown_vs_graded"] = select("cert_stepdown", er, br, NAMES, DEFAULTS["graded"])[0]
            ag["reached_all_cert_stepdown_vs_crisp"] = select("cert_stepdown", er, br, NAMES, DEFAULTS["crisp"])[0]
            # topic placebo on the selection half
            st = np.array([topic.get(lab[a]) == topic.get(lab[b]) for a, b in zip(sa, sb)])
            da = np.array([area.get(lab[a]) != area.get(lab[b]) for a, b in zip(sa, sb)])
            ag["beta_same_topic_mean"] = float(np.nanmean(sy[st])) if st.any() else None
            ag["beta_diff_area_mean"] = float(np.nanmean(sy[da])) if da.any() else None
            ag["n_same_topic"] = int(st.sum()); ag["n_diff_area"] = int(da.sum())
            cr["agreement"].append(ag)
        rec["crowd"] = cr
    return tag, rec


def main():
    os.makedirs("results/v23", exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    _, ann = load_junyi_expert()
    crowd = (ann.Exercise_A.astype(str).to_numpy(), ann.Exercise_B.astype(str).to_numpy(), ann.Prerequisite_avg.to_numpy())
    only = sys.argv[1:]
    for g in GRAPHS:
        tag = tag_of(*g)
        if tag in res or (only and tag not in only):
            continue
        t0 = time.time(); tag, r = run(*g, crowd if g[0] == "junyi" else None); res[tag] = r
        print(tag, f"{time.time()-t0:.0f}s", {k: (v["choice"], round(v["eval_gain"], 3)) for k, v in r["folds"][0]["selectors"].items()}, flush=True)
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
