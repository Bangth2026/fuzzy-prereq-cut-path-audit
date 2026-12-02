#!/usr/bin/env python3
"""Release 25.0.0 (docs/v37_analysis_plan.md). The rules of scripts/v36_real.py on the eight graphs of the four fresh logs
(scripts/v37_loaders.py), evaluated on the other held-out half by beta and by predictive validity (AUC of the largest
score from a concept answered correctly before the first attempt on b). Deviation from the plan, for computing time:
the AUC uses at most 3,000 learners of the evaluation half (hash-selected). Writes results/v37/real.json."""
from __future__ import annotations
import json, os, sys, time
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import cut, score_matrix, behavioural_scores, tag_of, build_graph  # noqa: E402
from v24_common import select, beta_blocks, boot_lc  # noqa: E402
from v32_decomp import half  # noqa: E402
from v37_loaders import load_fresh  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import hashlib  # noqa: E402
GRAPHS = [(n, c) for n in ('bridge06', 'algebra08', 'ednet', 'matmat') for c in ('transition', 'copractice')]
from v35_common import TAUS_EXT, NAMES_EXT, DEFAULTS, query_events, reach_matrices, coverage_stage, order_stage  # noqa: E402

OUT = "results/v37/real.json"
EPS = (0.05, 0.10, 0.25)


def rho(x, y):
    return float(spearmanr(x, y).statistic) if (len(x) > 2 and np.std(x) > 0 and np.std(y) > 0) else 0.0


def auc_all(d, idx, users, mats, cap=3000):
    """Predictive validity of every candidate on the learners `users` (at most `cap`, by hash)."""
    us = sorted(users, key=lambda u: hashlib.md5(("auc" + str(u)).encode()).hexdigest())[:cap]
    sub = d[d.user_id.isin(set(us))]
    sub = sub.assign(node=sub["kc"].astype(str).map(idx)).dropna(subset=["node"])
    S = np.stack([mats[n] for n in NAMES_EXT])               # K x n x n
    preds, ys = [], []
    for _, g in sub.groupby("user_id", sort=False):
        x = g.node.to_numpy().astype(int); y = g.correct.to_numpy()
        seen = set(); mastered = []
        for xi, yi in zip(x, y):
            if xi in seen:
                if yi == 1 and xi not in mastered:
                    mastered.append(xi)
                continue
            seen.add(xi)
            preds.append(S[:, mastered, xi].max(axis=1) if mastered else np.zeros(len(NAMES_EXT))); ys.append(yi)
            if yi == 1:
                mastered.append(xi)
    P = np.array(preds); Y = np.array(ys)
    return {n: float(roc_auc_score(Y, P[:, j])) if len(set(Y)) == 2 and np.std(P[:, j]) > 0 else 0.5 for j, n in enumerate(NAMES_EXT)}


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    only = sys.argv[1:]
    for rel, con in GRAPHS:
        tag = f"{rel}_{con}"
        if tag in res or (only and tag not in only):
            continue
        t0 = time.time()
        d = load_fresh(rel)
        G0, _ = build_graph(d[d.split == "train"], con)
        idx = {l: i for i, l in enumerate(G0.labels)}
        held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
        mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES_EXT}
        reach = reach_matrices(G0)
        beta = [behavioural_scores(d, idx, H[k]) for k in (0, 1)]
        rec = {"n_learners": int(d.user_id.nunique()), "n_held": [int(len(H[0])), int(len(H[1]))], "n_nodes": int(G0.n), "n_pairs": [int(len(b)) for b in beta], "halves": []}
        if min(rec["n_pairs"]) < 50:
            rec["insufficient"] = True; res[tag] = rec; json.dump(res, open(OUT, "w"), indent=1); continue
        crowd_q = None
        if rel == "junyi":
            _, ann = load_junyi_expert()
            A = ann.Exercise_A.astype(str).to_numpy(); Bn = ann.Exercise_B.astype(str).to_numpy(); yc = ann.Prerequisite_avg.to_numpy()
            ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)])
            ca = np.array([idx.get(b, 0) for b in Bn]); cb = np.array([idx.get(a, 0) for a in A])
            crowd_q = {n: rho(np.where(ok, mats[n][ca, cb], 0.0), yc) for n in NAMES_EXT}
            # crowd-pair reach target: pairs (b -> a) as scored above, only pairs present in the graph
            ccov = {str(t): float(reach[t][ca[ok], cb[ok]].mean()) for t in TAUS_EXT}
            okc = [t for t in TAUS_EXT if reach[t][ca[ok], cb[ok]].mean() >= 0.95]
            rec["crowd_q"] = crowd_q; rec["crowd_coverage"] = ccov; rec["tau_crowd95"] = max(okc) if okc else 0.0
        for k in (0, 1):
            sel, ev = beta[k], beta[1 - k]
            a, b = sel.a.to_numpy(), sel.b.to_numpy(); prs = np.c_[a, b]
            ea, eb, ey = ev.a.to_numpy(), ev.b.to_numpy(), ev.beta.to_numpy()
            eval_q = {n: rho(mats[n][ea, eb], ey) for n in NAMES_EXT}
            eval_auc = auc_all(d, idx, H[1 - k], mats)
            X = np.vstack([mats[n][a, b] for n in NAMES_EXT])
            blk = beta_blocks(d, idx, H[k], prs)
            est, boot = boot_lc(X, blk, a, b, B=1000, seed=7 + k)
            M = query_events(d, idx, H[k])
            cov = coverage_stage(M, reach, seed=11 + k)
            S0 = mats["0.0|product"]; pres = {}
            for eps in EPS:
                P = {t: (S0 > 0) & (mats[f"{t}|product"] >= (1 - eps) * S0 - 1e-12) for t in TAUS_EXT}
                pres[str(eps)] = coverage_stage(M, P, seed=11 + k)
            cov["beta_pairs"] = {str(t): float(reach[t][a, b].mean()) for t in TAUS_EXT}
            okb = [t for t in TAUS_EXT if reach[t][a, b].mean() >= 0.95]
            tau_beta = max(okb) if okb else 0.0
            h = {"coverage": cov, "preservation": pres, "tau_beta95": tau_beta, "select_q": dict(zip(NAMES_EXT, map(float, est))), "eval_q": eval_q, "selectors": {}}
            for dn, dv in DEFAULTS.items():
                sc = dv.split("|")[1]
                rules = {"reach_beta95": f"{tau_beta}|{sc}", "stage1_sat": dv if cov["lower"]["0.6"] >= 0.95 else f"{cov['tau_star']['0.95']}|{sc}"}
                for eps in EPS:
                    rules[f"preserve{int(round(eps * 100)):02d}"] = f"{pres[str(eps)]['tau_star']['0.95']}|{sc}"
                for tg in ("0.9", "0.95", "0.99"):
                    rules[f"stage1_{tg}"] = f"{cov['tau_star'][tg]}|{sc}"
                if crowd_q is not None:
                    rules["reach_crowd95"] = f"{rec['tau_crowd95']}|{sc}"
                rules["argmax"] = NAMES_EXT[int(np.argmax(est))]
                rules["stepm"] = select("stepm", est, boot, NAMES_EXT, dv)[0]
                ch, oi = order_stage(d, idx, H[k], sel, mats, reach, cov["tau_star"]["0.95"], dv, seed=k)
                rules["two_stage"] = ch
                for m, c in rules.items():
                    e = {"choice": c, "switched": c != dv, "eval_gain": eval_q[c] - eval_q[dv], "auc_gain": eval_auc[c] - eval_auc[dv]}
                    if crowd_q is not None:
                        e["crowd_gain"] = crowd_q[c] - crowd_q[dv]
                    h["selectors"][f"{dn}|{m}"] = e
                h["selectors"][f"{dn}|two_stage"]["stage2"] = {kk: vv for kk, vv in oi.items() if kk != "est"}
            rec["halves"].append(h)
            print(tag, k, "tau*", cov["tau_star"], "tau_beta", tau_beta, {m: v["choice"] for m, v in h["selectors"].items() if m.startswith("graded")}, flush=True)
        rec["seconds"] = round(time.time() - t0)
        res[tag] = rec
        json.dump(res, open(OUT, "w"), indent=1)
        del d


if __name__ == "__main__":
    main()
