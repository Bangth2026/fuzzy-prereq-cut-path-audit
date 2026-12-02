#!/usr/bin/env python3
"""Release 20.0.0 (docs/v32_analysis_log.md, items C and D). Coverage and order of the behavioural criterion on all
twelve graphs of Table 2, a reach-target baseline, and a check of the sign of the common-support order on Junyi.

Per graph (same split, halves, pair samples and graph as scripts/v24_selection.py; Junyi read with the chunked loader of
scripts/v31_decomp.py, the other logs with scripts/v24_common.load_log) and per held-out half, for each of the 40
candidates: coverage (share of the beta pairs reached), Q (Spearman with beta over all pairs, unreachable pairs 0),
order on the candidate's own reachable pairs, and order on the common support (pairs reachable by a path at
tau_E = 0.3). Check: Q must equal select_q of results/v24/selection.json (same graph, same pairs).

Reach-target baseline (no criterion beyond reachability): on the selection half, the largest tau_E in the grid whose
hop-distance reachability of the beta pairs is at least 0.95 (also 0.90 and 0.99), stored with the product and with
hop distance; evaluated by beta on the evaluation half, and on Junyi also by the crowd scores (graph from the training
learners, as Table 7).

Sign check on Junyi transition (common support): Spearman correlation, over the common-support pairs, of the product
score with beta, with the share of the comparison group N among the learners who met b, and with |P| and |N|.
Writes results/v32/decomp.json (resumable by graph)."""
from __future__ import annotations
import hashlib, json, os, sys, time
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import TAUS, SCORES, tag_of, build_graph, cut, score_matrix, behavioural_scores  # noqa: E402
from v24_common import load_log  # noqa: E402
from v31_decomp import load_junyi_lean  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402

OUT = "results/v32/decomp.json"
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
GRAPHS = [("junyi", "kc", "transition"), ("junyi", "kc", "copractice"), ("eedi12", "kc", "transition"), ("eedi12", "kc", "copractice"),
          ("assist2012", "kc", "transition"), ("assist2012", "kc", "copractice"),
          ("2017", "kc", "copractice"), ("2017", "kc", "transition"), ("2015", "kc", "copractice"), ("2015", "kc", "transition"),
          ("2009", "kc", "copractice"), ("2009", "kc", "transition")]
TARGETS = (0.90, 0.95, 0.99)


def half(uid):
    return int(hashlib.md5(("h2" + str(uid)).encode()).hexdigest()[:8], 16) % 2


def rho(x, y):
    return float(spearmanr(x, y).statistic) if (len(x) > 2 and np.std(x) > 0 and np.std(y) > 0) else None


def components(mats, a, b, y, common):
    out = {}
    for n in NAMES:
        s = mats[n][a, b]; reach = s > 0
        out[n] = {"coverage": float(reach.mean()), "Q": rho(s, y), "Q_order": rho(s[reach], y[reach]),
                  "Q_common": rho(s[common], y[common]), "n_reach": int(reach.sum())}
    return out


def agree(c1, c2, key):
    xs = [c1[n][key] for n in NAMES]; ys = [c2[n][key] for n in NAMES]
    ok = [i for i in range(len(NAMES)) if xs[i] is not None and ys[i] is not None]
    return rho(np.array(xs)[ok], np.array(ys)[ok])


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    S = json.load(open("results/v24/selection.json"))
    only = sys.argv[1:]
    crowd = None
    for rel, lev, con in GRAPHS:
        tag = tag_of(rel, lev, con) if rel not in ("eedi12", "assist2012") else f"{rel}_{con}"
        if tag in res or (only and tag not in only):
            continue
        t0 = time.time()
        d = load_junyi_lean() if rel == "junyi" else load_log(rel, lev)
        G0, _ = build_graph(d[d.split == "train"], con)
        idx = {l: i for i, l in enumerate(G0.labels)}
        held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
        mats = {f"{t}|{s}": score_matrix(cut(G0, t), s) for t in TAUS for s in SCORES}
        reach = {t: score_matrix(cut(G0, t), "hop") > 0 for t in TAUS}
        beta = [behavioural_scores(d, idx, H[k]) for k in (0, 1)]
        rec = {"n_pairs": [int(len(b)) for b in beta], "halves": []}
        if rel == "junyi":
            if crowd is None:
                _, ann = load_junyi_expert(); crowd = ann
            A = crowd.Exercise_A.astype(str).to_numpy(); Bn = crowd.Exercise_B.astype(str).to_numpy(); yc = crowd.Prerequisite_avg.to_numpy()
            ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)])
            ca = np.array([idx.get(b, 0) for b in Bn]); cb_ = np.array([idx.get(a, 0) for a in A])
            crowd_q = {}
            for n in NAMES:
                s = np.where(ok, mats[n][ca, cb_], 0.0); crowd_q[n] = rho(s, yc)
            rec["crowd_q"] = crowd_q
        for k in (0, 1):
            sel, ev = beta[k], beta[1 - k]
            a, b, y = sel.a.to_numpy(), sel.b.to_numpy(), sel.beta.to_numpy()
            ea, eb, ey = ev.a.to_numpy(), ev.b.to_numpy(), ev.beta.to_numpy()
            comp = components(mats, a, b, y, reach[0.3][a, b])
            fold = S[tag]["folds"][k]
            check = max(abs(comp[n]["Q"] - fold["select_q"][n]) for n in NAMES if comp[n]["Q"] is not None)
            Qs = np.array([comp[n]["Q"] if comp[n]["Q"] is not None else np.nan for n in NAMES])
            Cs = np.array([comp[n]["coverage"] for n in NAMES])
            okq = np.isfinite(Qs)
            h = {"components": comp, "max_abs_diff_vs_v24_select_q": float(check), "Q_vs_coverage": rho(Qs[okq], Cs[okq])}
            # reach-target baseline
            cov = {t: float(reach[t][a, b].mean()) for t in TAUS}
            h["reach_coverage"] = cov
            base = {}
            for tg in TARGETS:
                ts = [t for t in TAUS if cov[t] >= tg]
                tstar = max(ts) if ts else min(TAUS)
                for sc in ("product", "hop"):
                    n = f"{tstar}|{sc}"
                    e = {"tau": tstar, "eval_q": fold["eval_q"][n]}
                    if rel == "junyi":
                        e["crowd_q"] = rec["crowd_q"][n]
                    base[f"{tg}|{sc}"] = e
            h["reach_target"] = base
            h["bcv"] = {"argmax": fold["selectors"]["learner_concept|graded|argmax"]["choice"],
                        "stepm_graded": fold["selectors"]["learner_concept|graded|stepm"]["choice"],
                        "stepm_crisp": fold["selectors"]["learner_concept|crisp|stepm"]["choice"]}
            h["bcv_eval_q"] = {kk: fold["eval_q"][v] for kk, v in h["bcv"].items()}
            if rel == "junyi":
                h["bcv_crowd_q"] = {kk: rec["crowd_q"][v] for kk, v in h["bcv"].items()}
                h["agreement"] = {key: agree(comp, {n: {"coverage": None, "Q": rec["crowd_q"][n], "Q_order": None, "Q_common": None} for n in NAMES}, key)
                                  for key in ("Q",)}
                if con == "transition":
                    cm = reach[0.3][a, b]; prod = mats["0.0|product"][a, b]
                    nP, nN = sel.nP.to_numpy(), sel.nN.to_numpy()
                    h["sign_check"] = {"n_common": int(cm.sum()),
                                       "product_vs_beta": rho(prod[cm], y[cm]),
                                       "product_vs_share_N": rho(prod[cm], (nN / (nP + nN))[cm]),
                                       "beta_vs_share_N": rho(y[cm], (nN / (nP + nN))[cm]),
                                       "product_vs_nP": rho(prod[cm], nP[cm]), "product_vs_nN": rho(prod[cm], nN[cm]),
                                       "median_share_N_common": float(np.median((nN / (nP + nN))[cm])),
                                       "median_share_N_other": float(np.median((nN / (nP + nN))[~cm]))}
            rec["halves"].append(h)
            print(tag, k, "check", round(check, 6), "cov", {t: round(v, 3) for t, v in cov.items()}, "bcv", h["bcv"], flush=True)
        rec["seconds"] = round(time.time() - t0)
        res[tag] = rec
        json.dump(res, open(OUT, "w"), indent=1)
        del d


if __name__ == "__main__":
    main()
