#!/usr/bin/env python3
"""Release 24.0.0 (docs/v36_analysis_plan.md). As scripts/v35_real.py, adding certified answer preservation. Coverage-order factorised selection on the twelve learner-log graphs of
Table 2 with the extended grid (64 candidates). Logs, graphs, held-out halves and beta samples are those of
scripts/v32_decomp.py (Junyi through the chunked loader). For each half k: select on half k, evaluate on half 1 - k
(Spearman correlation with beta of the evaluation half) and, on Junyi, on the crowd scores.
Rules, against both declared defaults: reach target on the beta pairs (95%), reach target on the crowd pairs (Junyi,
95%, no log), stage 1 (certified query coverage, targets 0.90 / 0.95 / 0.99), argmax, StepM, two-stage.
Writes results/v35/real.json (one entry per graph, resumable)."""
from __future__ import annotations
import json, os, sys, time
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import cut, score_matrix, behavioural_scores, tag_of, build_graph  # noqa: E402
from v24_common import load_log, select, beta_blocks, boot_lc  # noqa: E402
from v31_decomp import load_junyi_lean  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402
from v32_decomp import GRAPHS, half  # noqa: E402
from v35_common import TAUS_EXT, NAMES_EXT, DEFAULTS, query_events, reach_matrices, coverage_stage, order_stage  # noqa: E402

OUT = "results/v36/real.json"
EPS = (0.05, 0.10, 0.25)


def rho(x, y):
    return float(spearmanr(x, y).statistic) if (len(x) > 2 and np.std(x) > 0 and np.std(y) > 0) else 0.0


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    only = sys.argv[1:]
    for rel, lev, con in GRAPHS:
        tag = tag_of(rel, lev, con) if rel not in ("eedi12", "assist2012") else f"{rel}_{con}"
        if tag in res or (only and tag not in only):
            continue
        t0 = time.time()
        d = load_junyi_lean() if rel == "junyi" else load_log(rel, lev)
        G0, _ = build_graph(d[d.split == "train"], con)
        idx = {l: i for i, l in enumerate(G0.labels)}
        held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
        mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES_EXT}
        reach = reach_matrices(G0)
        beta = [behavioural_scores(d, idx, H[k]) for k in (0, 1)]
        rec = {"n_nodes": int(G0.n), "n_pairs": [int(len(b)) for b in beta], "halves": []}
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
                    e = {"choice": c, "switched": c != dv, "eval_gain": eval_q[c] - eval_q[dv]}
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
