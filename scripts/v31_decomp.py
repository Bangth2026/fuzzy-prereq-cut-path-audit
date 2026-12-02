#!/usr/bin/env python3
"""Release 19.0.0 (docs/v31_analysis_log.md, item C). Coverage and order: decomposing the quality functional on Junyi.

Q(r) is the Spearman correlation of a candidate's scores with beta over the sampled pairs, with every unreachable pair
scored 0. It therefore mixes two things: which pairs the representation can answer at all (coverage) and how it
orders the pairs it can answer (order). Per Junyi graph (same split, halves, pair samples and graph as
scripts/v24_selection.py) and per held-out half, for every one of the 40 candidates:
    coverage      share of the beta pairs that the candidate scores above 0 (reachable; adjacent for the direct link)
    Q             Spearman with beta over all beta pairs (the quality of the paper)
    Q_order       Spearman with beta over the pairs the candidate itself reaches
    Q_common      Spearman with beta over the pairs reachable by a path at tau_E = 0.3 (common support)
and the same three on the 1,954 crowd pairs (crowd score as criterion). Also: how many crowd pairs have beta defined
in each held-out half, and how many of them fall in the sample of at most 20,000 pairs used by BCV,
and the agreement over the 40 candidates between the beta and crowd versions of each component.
Writes results/v31/decomp.json."""
from __future__ import annotations
import hashlib, json, os, sys, time
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v22_common import TAUS, SCORES, build_graph, cut, score_matrix, behavioural_scores, spearman_boot  # noqa: E402
from data.loaders import load_junyi_expert, RAW  # noqa: E402
from fuzzykg.construction import ConstructionConfig, preprocess  # noqa: E402
from heldout_transitions import split_id  # noqa: E402
import pandas as pd  # noqa: E402


def load_junyi_lean():
    """Same output as data.loaders.load_junyi followed by preprocess and the split of v22_common.load_log, read in
    chunks with 'correct' as a category so that it fits in 6 GB of memory (the released loader reads it as strings)."""
    parts = []
    for ch in pd.read_csv(RAW / "junyi" / "junyi" / "junyi_ProblemLog_original.csv", usecols=["user_id", "exercise", "time_done", "correct"],
                          dtype={"user_id": "int64", "exercise": "category", "time_done": "int64", "correct": "category"}, chunksize=2_000_000):
        parts.append(pd.DataFrame({"user_id": ch["user_id"], "kc": ch["exercise"].astype(str),
                                   "correct": (ch["correct"].astype(str).str.lower() == "true").astype("int8"), "order": ch["time_done"]}))
    df = pd.concat(parts, ignore_index=True); del parts
    cats = sorted(df["kc"].unique())
    df["kc"] = pd.Categorical(df["kc"], categories=cats)
    df = df.drop_duplicates(subset=["user_id", "order", "kc"], keep="first").reset_index(drop=True)
    d = preprocess(df, ConstructionConfig()); del df
    d["split"] = d["user_id"].map(split_id)
    return d

OUT = "results/v31/decomp.json"
NAMES = [f"{t}|{s}" for t in TAUS for s in SCORES]


def half(uid):
    return int(hashlib.md5(("h2" + str(uid)).encode()).hexdigest()[:8], 16) % 2


def rho(x, y):
    return float(spearmanr(x, y).statistic) if (len(x) > 2 and np.std(x) > 0 and np.std(y) > 0) else None


def components(mats, a, b, y, common):
    out = {}
    for n in NAMES:
        s = mats[n][a, b]; reach = s > 0
        out[n] = {"coverage": float(reach.mean()), "Q": rho(s, y),
                  "Q_order": rho(s[reach], y[reach]), "n_reach": int(reach.sum()),
                  "Q_common": rho(s[common], y[common])}
    return out


def agreement(cb, cc, key):
    xs = [cb[n][key] for n in NAMES]; ys = [cc[n][key] for n in NAMES]
    ok = [i for i in range(len(NAMES)) if xs[i] is not None and ys[i] is not None]
    return rho(np.array(xs)[ok], np.array(ys)[ok])


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res = {}
    _, ann = load_junyi_expert()
    A = ann.Exercise_A.astype(str).to_numpy(); Bn = ann.Exercise_B.astype(str).to_numpy(); yc = ann.Prerequisite_avg.to_numpy()
    d = load_junyi_lean()
    for con in ("transition", "copractice"):
        t0 = time.time()
        G0, _ = build_graph(d[d.split == "train"], con)
        idx = {l: i for i, l in enumerate(G0.labels)}
        held = d[d.split != "train"].user_id.unique(); hh = np.array([half(u) for u in held]); H = [held[hh == 0], held[hh == 1]]
        mats = {f"{t}|{s}": score_matrix(cut(G0, t), s) for t in TAUS for s in SCORES}
        reach03 = score_matrix(cut(G0, 0.3), "hop") > 0
        ok = np.array([a in idx and b in idx for a, b in zip(A, Bn)])
        # crowd pair (A, B): B is rated as a prerequisite of A; the graph pair is (B, A)
        ca = np.array([idx[b] for b, o in zip(Bn, ok) if o]); cb_ = np.array([idx[a] for a, o in zip(A, ok) if o]); ycr = yc[ok]
        rec = {"crowd_pairs": int(len(A)), "crowd_pairs_in_graph": int(ok.sum()), "halves": []}
        crowd_full = {}
        for n in NAMES:   # pairs outside the graph score 0, as in Table 5
            s = np.zeros(len(A)); s[ok] = mats[n][ca, cb_]; reach = s > 0
            crowd_full[n] = {"coverage": float(reach.mean()), "Q": rho(s, yc), "Q_order": rho(s[reach], yc[reach]),
                             "n_reach": int(reach.sum())}
            common = np.zeros(len(A), bool); common[ok] = reach03[ca, cb_]
            crowd_full[n]["Q_common"] = rho(s[common], yc[common])
        rec["crowd"] = crowd_full
        # crowd differences with two-way cluster-bootstrap intervals (as Table 5; seed 41), for the choices made under
        # the narrow comparison group against the main choice and the graded default
        Xc = np.vstack([np.where(ok, mats[n][np.array([idx.get(b, 0) for b in Bn]), np.array([idx.get(a, 0) for a in A])], 0.0) for n in NAMES])
        ce, cbt = spearman_boot(Xc, yc, A, Bn, B=1000, seed=41)
        pairs = [("0.2|product", "0.05|hp0.7"), ("0.2|maxmin", "0.05|hp0.7"), ("0.2|product", "0.0|product"), ("0.2|maxmin", "0.0|product"),
                 ("0.0|maxmin", "0.2|hop"), ("0.0|maxmin", "0.0|product"), ("0.3|hp0.5", "0.0|product")]
        rec["crowd_diff"] = {}
        for x, y in pairs:
            i, j = NAMES.index(x), NAMES.index(y); dd = cbt[:, i] - cbt[:, j]
            rec["crowd_diff"][f"{x} - {y}"] = {"diff": float(ce[i] - ce[j]), "ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}
        print(con, rec["crowd_diff"], flush=True)
        for k in (0, 1):
            beta = behavioural_scores(d, idx, H[k])
            a, b, y = beta.a.to_numpy(), beta.b.to_numpy(), beta.beta.to_numpy()
            comp = components(mats, a, b, y, reach03[a, b])
            # crowd pairs with beta defined in this half
            bc = behavioural_scores(d, idx, H[k], pairs=np.c_[ca, cb_]).beta.to_numpy()
            defined = np.isfinite(bc)
            sampled = set(zip(a.tolist(), b.tolist()))
            in_sample = sum((int(x), int(z)) in sampled for x, z, df in zip(ca, cb_, defined) if df)
            hrec = {"n_pairs": int(len(beta)), "beta": comp,
                    "crowd_pairs_beta_defined": int(defined.sum()), "crowd_pairs_in_bcv_sample": int(in_sample),
                    "beta_vs_crowd_on_defined_crowd_pairs": rho(bc[defined], ycr[defined]),
                    "agreement": {key: agreement(comp, crowd_full, key) for key in ("coverage", "Q", "Q_order", "Q_common")}}
            # how much of Q is coverage: correlation over candidates between Q and coverage, and between Q and Q_order
            Qs = np.array([comp[n]["Q"] for n in NAMES]); Cs = np.array([comp[n]["coverage"] for n in NAMES])
            Os = np.array([comp[n]["Q_order"] if comp[n]["Q_order"] is not None else np.nan for n in NAMES])
            okO = np.isfinite(Os)
            hrec["Q_vs_coverage"] = rho(Qs, Cs); hrec["Q_vs_order"] = rho(Qs[okO], Os[okO])
            rec["halves"].append(hrec)
            print(con, k, len(beta), int(defined.sum()), in_sample, hrec["agreement"], hrec["Q_vs_coverage"], hrec["Q_vs_order"], flush=True)
        rec["seconds"] = round(time.time() - t0)
        res[f"junyi_{con}"] = rec
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
