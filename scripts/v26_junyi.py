#!/usr/bin/env python3
"""Release 12.0.0, Section B of docs/v26_analysis_plan.md: Junyi transition, quality on pairs with and without reversed
beta, BCV restricted to pairs with reversed beta, and the ordering of the 40 candidates in prerequisite recommendation on
the graph from all learners against the graph from training learners. Writes results/v26/junyi.json."""
from __future__ import annotations
import hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import TAUS, SCORES, build_graph, cut, score_matrix, behavioural_scores  # noqa: E402
from v24_common import SELECTORS, select, beta_blocks, boot_lc, load_log  # noqa: E402
from data.loaders import load_junyi_expert  # noqa: E402
from fuzzykg import FuzzyGraph  # noqa: E402
from v19_kbs import ndcg_parts  # noqa: E402

NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]
DEFAULTS = {"graded": "0.0|product", "crisp": "0.2|hop"}


def half(uid):
    return int(hashlib.md5(("h2" + str(uid)).encode()).hexdigest()[:8], 16) % 2


def q(X, y, mask):
    return {n: (float(spearmanr(X[j][mask], y[mask]).statistic) if np.std(X[j][mask]) > 0 else 0.0) for j, n in enumerate(NAMES)}


def e2_scores(G0, ann):
    idx = {l: i for i, l in enumerate(G0.labels)}
    A = ann.Exercise_A.astype(str).to_numpy(); Bn = ann.Exercise_B.astype(str).to_numpy(); y = ann.Prerequisite_avg.to_numpy()
    ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)]); ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in Bn])
    tg = pd.Series(range(len(Bn))).groupby(Bn).apply(list)
    groups = {g: np.array(v) for g, v in tg.items() if len(v) >= 2}; keys = sorted(groups)
    out = {}
    for t in TAUS:
        Gt = cut(G0, t)
        for s in SCORES:
            x = np.where(ok, score_matrix(Gt, s)[ib, ia], 0.0)
            p = ndcg_parts(x, y, groups, np.random.default_rng(5403))
            out[f"{t}|{s}"] = float(np.mean([p[g][0] for g in keys]))
    return out


def main():
    os.makedirs("results/v26", exist_ok=True)
    d = load_log("junyi", "kc")
    G0, _ = build_graph(d[d.split == "train"], "transition")
    idx = {l: i for i, l in enumerate(G0.labels)}
    held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
    beta = [behavioural_scores(d, idx, H[k]) for k in (0, 1)]
    mats = {f"{t}|{s}": score_matrix(cut(G0, t), s) for t in TAUS for s in SCORES}
    rec = {"folds": []}
    for k in (0, 1):
        sel, ev = beta[k], beta[1 - k]
        sa, sb, sy = sel.a.to_numpy(), sel.b.to_numpy(), sel.beta.to_numpy()
        ea, eb, ey = ev.a.to_numpy(), ev.b.to_numpy(), ev.beta.to_numpy()
        Xe = np.vstack([mats[n][ea, eb] for n in NAMES]); Xs = np.vstack([mats[n][sa, sb] for n in NAMES])
        rev_e = np.isfinite(behavioural_scores(d, idx, H[1 - k], pairs=np.c_[eb, ea]).beta.to_numpy())
        rev_s = np.isfinite(behavioural_scores(d, idx, H[k], pairs=np.c_[sb, sa]).beta.to_numpy())
        f = {"n_eval": int(ey.size), "n_eval_rev": int(rev_e.sum()), "n_sel_rev": int(rev_s.sum()),
             "q_eval_all": q(Xe, ey, np.ones(ey.size, bool)), "q_eval_rev": q(Xe, ey, rev_e), "q_eval_norev": q(Xe, ey, ~rev_e)}
        # BCV restricted to selection pairs with reversed beta defined
        prs = np.c_[sa[rev_s], sb[rev_s]]
        blk = beta_blocks(d, idx, H[k], prs)
        est, boot = boot_lc(Xs[:, rev_s], blk, prs[:, 0], prs[:, 1], B=1000, seed=7 + k)
        ev_rev = f["q_eval_rev"]
        f["bcv_rev"] = {"argmax": NAMES[int(np.argmax(est))], "select_q": dict(zip(NAMES, map(float, est)))}
        for dn, dv in DEFAULTS.items():
            for m in SELECTORS:
                ch, info = select(m, est, boot, NAMES, dv)
                f["bcv_rev"][f"{dn}|{m}"] = {"choice": ch, "switched": info["switched"], "eval_gain_rev": ev_rev[ch] - ev_rev[dv]}
        rec["folds"].append(f)
        print("fold", k, f["n_eval"], f["n_eval_rev"], {c: (round(f["q_eval_rev"][c], 3), round(f["q_eval_norev"][c], 3)) for c in ("0.0|product", "0.2|hop", "0.05|hp0.7")},
              f["bcv_rev"]["argmax"], {kk: v["choice"] for kk, v in f["bcv_rev"].items() if isinstance(v, dict) and "graded" in kk}, flush=True)
    # E2 ordering: all-learner graph against training-learner graph
    _, ann = load_junyi_expert()
    e = pd.read_csv("data/graphs/junyi_transition_tau0_edges.csv"); nd = pd.read_csv("data/graphs/junyi_transition_tau0_nodes.csv")
    Gall = FuzzyGraph(len(nd), e.src.to_numpy(), e.dst.to_numpy(), e.mu.to_numpy(), nd.label.astype(str).tolist())
    s_all, s_tr = e2_scores(Gall, ann), e2_scores(G0, ann)
    rec["e2_ordering"] = {"spearman": float(spearmanr([s_all[n] for n in NAMES], [s_tr[n] for n in NAMES]).statistic),
                          "best_all": max(s_all, key=s_all.get), "best_train": max(s_tr, key=s_tr.get),
                          "graded_all": s_all["0.0|product"], "graded_train": s_tr["0.0|product"]}
    print(rec["e2_ordering"])
    json.dump(rec, open("results/v26/junyi.json", "w"), indent=1)


if __name__ == "__main__":
    main()
