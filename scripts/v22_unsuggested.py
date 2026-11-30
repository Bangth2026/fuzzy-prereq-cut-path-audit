#!/usr/bin/env python3
"""Release 8.0.0, Section I of docs/v22_preregistration.md (review comment M4): platform sequencing on Junyi.

The transition graph is rebuilt from the Junyi log twice, with all attempts (a check that the released graphs are
reproduced) and without the attempts the platform suggested (column `suggested` of the log), unpruned, and cut at
tau_E in {0, 0.05, 0.1, 0.2, 0.3}. For every threshold, on the fixed 1,954 crowd pairs (a pair outside the graph
scores 0): share of pairs reached, AUC of reach, Spearman rho of hop distance and of the product best-path score
over all pairs and over the reached pairs (Table 3 of the manuscript). Prerequisite recommendation (Table 8a):
the four policies of release 6.1.0 over the same 200 halvings of the 351 targets.
Writes results/v22/unsuggested.json.
"""
from __future__ import annotations
import json, os, sys
from collections import Counter
from dataclasses import replace
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from data.loaders import load_junyi_expert, RAW  # noqa: E402
from fuzzykg.construction import ConstructionConfig, TransitionConfig, build_transition_graph, preprocess  # noqa: E402
from v22_common import cut, score_matrix, TAUS  # noqa: E402
from v19_kbs import ndcg_parts  # noqa: E402
from v18_reach import auc  # noqa: E402

OUT = "results/v22/unsuggested.json"


def load(drop_suggested):
    p = RAW / "junyi" / "junyi" / "junyi_ProblemLog_original.csv"
    df = pd.read_csv(p, usecols=["user_id", "exercise", "time_done", "correct", "suggested"],
                     dtype={"user_id": "int64", "exercise": "category", "time_done": "int64", "correct": "string", "suggested": "string"})
    if drop_suggested:
        df = df[df.suggested.str.lower() != "true"]
    df["correct"] = (df["correct"].str.lower() == "true").astype("int8")
    kc = df["exercise"].cat.remove_unused_categories(); kc = kc.cat.reorder_categories(sorted(kc.cat.categories.astype(str)))
    out = pd.DataFrame({"user_id": df["user_id"].astype("int64"), "kc": kc, "correct": df["correct"], "order": df["time_done"]})
    return out.drop_duplicates(subset=["user_id", "order", "kc"], keep="first").reset_index(drop=True)


def analyse(G0, ann):
    idx = {l: i for i, l in enumerate(G0.labels)}
    A = ann.Exercise_A.astype(str).to_numpy(); Bn = ann.Exercise_B.astype(str).to_numpy(); y = ann.Prerequisite_avg.to_numpy()
    ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)])
    ia = np.array([idx.get(a, 0) for a in A]); ib = np.array([idx.get(b, 0) for b in Bn])
    tab, X, E = {}, {}, {}
    for t in TAUS:
        Gt = cut(G0, t); E[str(t)] = int(Gt.m)
        H = np.where(ok, score_matrix(Gt, "hop")[ib, ia], 0.0); P = np.where(ok, score_matrix(Gt, "product")[ib, ia], 0.0)
        X[("hop", str(t))] = H; X[("product", str(t))] = P
        r = H > 0
        tab[str(t)] = {"links": int(Gt.m), "reached": float(r.mean()), "auc": float(auc(y, r)),
                       "rho_hop_all": float(spearmanr(H, y).statistic), "rho_product_all": float(spearmanr(P, y).statistic),
                       "rho_hop_reached": float(spearmanr(H[r], y[r]).statistic), "rho_product_reached": float(spearmanr(P[r], y[r]).statistic)}
    # prerequisite recommendation, as scripts/v20_kbs.py part A
    tg = pd.Series(range(len(Bn))).groupby(Bn).apply(list)
    groups = {g: np.array(v) for g, v in tg.items() if len(v) >= 2}; keys = sorted(groups)
    rng = np.random.default_rng(5403)
    per = {kt: ndcg_parts(X[kt], y, groups, rng) for kt in X}
    mean = lambda kt, sub, j=0: float(np.mean([per[kt][g][j] for g in sub]))
    T = [str(t) for t in TAUS]; rs = np.random.default_rng(5403); rows, choices = [], Counter()
    for _ in range(200):
        h = rs.random(len(keys)) < 0.5; hA = [g for g, b in zip(keys, h) if b]; hB = [g for g, b in zip(keys, h) if not b]
        tc = max(T, key=lambda t: mean(("hop", t), hA)); tgd = max(T, key=lambda t: mean(("product", t), hA))
        pick = ("product", tgd) if mean(("product", tgd), hA) > mean(("hop", tc), hA) else ("hop", tc)
        choices[f"{pick[0]}|{pick[1]}"] += 1
        rows.append([[mean(kt, hB, j) for j in range(3)] for kt in (("hop", "0.2"), ("product", "0.0"), ("hop", tc), pick)])
    arr = np.array(rows); names = ["nDCG@3", "P@1", "unnecessary@3"]
    pols = ["crisp-default", "graded-fixed", "crisp-crossfit", "guide"]
    rec = {"heldout": {p: {names[j]: float(arr[:, i, j].mean()) for j in range(3)} for i, p in enumerate(pols)},
           "guide_minus_graded_fixed_ndcg": [float(np.mean(arr[:, 3, 0] - arr[:, 1, 0])), float(np.percentile(arr[:, 3, 0] - arr[:, 1, 0], 2.5)),
                                             float(np.percentile(arr[:, 3, 0] - arr[:, 1, 0], 97.5))],
           "guide_choices": dict(choices)}
    return {"table3": tab, "recommendation": rec, "edges": E, "pairs_in_graph": int(ok.sum())}


def main():
    _, ann = load_junyi_expert()
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for key, drop in (("all_attempts", False), ("without_suggested", True)):
        if key in res:
            continue
        d = preprocess(load(drop), ConstructionConfig())
        G0, _ = build_transition_graph(d, replace(TransitionConfig(), tau_E=0.0), preprocessed=True)
        res[key] = {"learners": int(d.user_id.nunique()), "attempts": int(len(d)), **analyse(G0, ann)}
        print(key, res[key]["learners"], res[key]["attempts"], res[key]["edges"],
              {t: (round(v["reached"], 3), round(v["rho_hop_all"], 3), round(v["rho_product_all"], 3)) for t, v in res[key]["table3"].items()},
              {p: round(v["nDCG@3"], 3) for p, v in res[key]["recommendation"]["heldout"].items()}, flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
        del d


if __name__ == "__main__":
    main()
