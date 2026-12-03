#!/usr/bin/env python3
"""Release 26.0.0 (docs/v38_analysis_plan.md, D, E and G). On the 20 real graphs (twelve development graphs of
scripts/v36_real.py, eight fresh graphs of scripts/v37_real.py), per held-out half: the query-event variants (recency
window of ten, learner weighting) and their thresholds, the event distribution, coverage on the extended grid, and the
evaluation of every rule's choice (choices of releases 24.0.0 and 25.0.0 and the new variants) on the other half by
held-out beta and by predictive validity (AUC, at most 3,000 learners). Junyi: alignment of crowd prerequisites with
practice order. Writes results/v38/real.json (resumable)."""
from __future__ import annotations
import json, os, sys, time
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import cut, score_matrix, behavioural_scores, tag_of, build_graph  # noqa: E402
from v24_common import load_log  # noqa: E402
from v31_decomp import load_junyi_lean  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402
from v32_decomp import GRAPHS, half  # noqa: E402
from v35_common import TAUS_EXT, DEFAULTS, reach_matrices, coverage_stage  # noqa: E402
from v37_loaders import load_fresh  # noqa: E402
from v37_real import auc_all  # noqa: E402
import v37_real  # noqa: E402
from v38_common import TAUS_X, NAMES_X, query_events_v  # noqa: E402

OUT = "results/v38/real.json"
FRESH = [(n, c) for n in ("bridge06", "algebra08", "ednet", "matmat") for c in ("transition", "copractice")]


def rho(x, y):
    return float(spearmanr(x, y).statistic) if (len(x) > 2 and np.std(x) > 0 and np.std(y) > 0) else 0.0


def junyi_alignment(d, ann):
    pos = d.groupby("user_id", sort=False).cumcount().to_numpy()
    first = d.assign(p=pos).groupby(["user_id", "kc"]).p.min().reset_index()
    med = first.groupby("kc").p.median()
    A = ann.Exercise_A.astype(str); Bn = ann.Exercise_B.astype(str); y = ann.Prerequisite_avg.to_numpy()
    ok = A.isin(med.index).to_numpy() & Bn.isin(med.index).to_numpy()
    ma = med.reindex(A[ok]).to_numpy(); mb = med.reindex(Bn[ok]).to_numpy(); yy = y[ok]
    pos_pairs = yy > 5.0                                            # A rated a prerequisite of B (1-9 scale)
    ties = ma == mb
    return {"n_pairs": int(ok.sum()), "n_prereq": int(pos_pairs.sum()),
            "share_prereq_first": float(((ma < mb) & pos_pairs).sum() / max(1, (pos_pairs & ~ties).sum())),
            "share_nonprereq_first": float(((ma < mb) & ~pos_pairs).sum() / max(1, (~pos_pairs & ~ties).sum())),
            "rho_rating_orderdiff": rho(yy, mb - ma)}


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    prev36 = json.load(open("results/v36/real.json")); prev37 = json.load(open("results/v37/real.json"))
    todo = [(tag_of(r, l, c) if r not in ("eedi12", "assist2012") else f"{r}_{c}", r, l, c, prev36) for r, l, c in GRAPHS]
    todo += [(f"{r}_{c}", r, None, c, prev37) for r, c in FRESH]
    only = sys.argv[1:]
    for tag, rel, lev, con, prev in todo:
        if tag in res or (only and tag not in only):
            continue
        t0 = time.time()
        d = load_fresh(rel) if lev is None else (load_junyi_lean() if rel == "junyi" else load_log(rel, lev))
        G0, _ = build_graph(d[d.split == "train"], con)
        idx = {l: i for i, l in enumerate(G0.labels)}
        held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
        mats = {n: score_matrix(cut(G0, float(n.split("|")[0])), n.split("|")[1]) for n in NAMES_X}
        reach = reach_matrices(G0, TAUS_X); r64 = {t: reach[t] for t in TAUS_EXT}
        beta = [behavioural_scores(d, idx, H[k]) for k in (0, 1)]
        rec = {"halves": []}
        if rel == "junyi" and con == "transition":
            rec["alignment"] = junyi_alignment(d, load_junyi_expert()[1])
        v37_real.NAMES_EXT = NAMES_X                                  # auc_all over the 80 candidates
        for k in (0, 1):
            ev = beta[1 - k]; ea, eb, ey = ev.a.to_numpy(), ev.b.to_numpy(), ev.beta.to_numpy()
            eval_q = {n: rho(mats[n][ea, eb], ey) for n in NAMES_X}
            eval_auc = auc_all(d, idx, H[1 - k], mats)
            M, evs = query_events_v(d, idx, H[k])
            Mw, _ = query_events_v(d, idx, H[k], window=10)
            Ml, _ = query_events_v(d, idx, H[k], learner_weight=True)
            cov = coverage_stage(M, r64, seed=11 + k); covx = coverage_stage(M, reach, seed=11 + k)
            covw = coverage_stage(Mw, r64, seed=11 + k); covl = coverage_stage(Ml, r64, seed=11 + k)
            h = {"events": evs, "tau_cov": cov["tau_star"], "tau_cov_x": covx["tau_star"], "tau_k10": covw["tau_star"],
                 "tau_lw": covl["tau_star"], "cov_k10": covw["coverage"], "cov_lw": covl["coverage"], "cov": cov["coverage"],
                 "best_eval_q": max(NAMES_X, key=eval_q.get), "best_eval_auc": max(NAMES_X, key=eval_auc.get), "selectors": {}}
            old = prev[tag]["halves"][k]["selectors"]
            for dn, dv in DEFAULTS.items():
                sc = dv.split("|")[1]
                rules = {m.split("|", 1)[1]: v["choice"] for m, v in old.items() if m.startswith(dn + "|")}
                rules.update({"stage1_k10": f"{covw['tau_star']['0.95']}|{sc}", "stage1_lw": f"{covl['tau_star']['0.95']}|{sc}",
                              "stage1_x": f"{covx['tau_star']['0.95']}|{sc}"})
                for m, c in rules.items():
                    h["selectors"][f"{dn}|{m}"] = {"choice": c, "eval_gain": eval_q[c] - eval_q[dv], "auc_gain": eval_auc[c] - eval_auc[dv]}
            rec["halves"].append(h)
        rec["seconds"] = round(time.time() - t0)
        res[tag] = rec
        json.dump(res, open(OUT, "w"), indent=1)
        print(tag, rec["seconds"], [h["tau_k10"]["0.95"] for h in rec["halves"]], [h["tau_lw"]["0.95"] for h in rec["halves"]], flush=True)
        del d


if __name__ == "__main__":
    main()
