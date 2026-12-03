#!/usr/bin/env python3
"""Release 27.0.0 (docs/v39_analysis_plan.md, D). Does the real first-attempt order react to correctness, and where do
query events fall under real vs regenerated correctness? Writes results/v39/validity.json."""
from __future__ import annotations
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v37_loaders import load_fresh  # noqa: E402
from v38_worlds import real_world  # noqa: E402
from v39_worlds import median_first  # noqa: E402

OUT = "results/v39/validity.json"


def first_attempts(d):
    """Per learner: concept index and first-attempt outcome, in first-attempt order."""
    kcs = np.array(sorted(d.kc.astype(str).unique())); kpos = {k: i for i, k in enumerate(kcs)}
    d = d.assign(k=d.kc.astype(str).map(kpos)).sort_values(["user_id", "order"], kind="stable")
    f = d.drop_duplicates(["user_id", "k"])
    return f, kcs.size


def adaptivity(d, B=1000, G=200, seed=0):
    f, K = first_attempts(d)
    ds = d.sort_values(["user_id", "order"], kind="stable").reset_index(drop=True)
    med = median_first(ds, ds.kc.astype(str).map({k: i for i, k in enumerate(sorted(d.kc.astype(str).unique()))}).to_numpy(), K)
    rank = np.empty(K); rank[np.argsort(med, kind="stable")] = np.arange(K); rank /= max(K - 1, 1)
    u = f.user_id.to_numpy(); k = f.k.to_numpy(); y = f.correct.to_numpy()
    same = u[1:] == u[:-1]
    dr = (rank[k[1:]] - rank[k[:-1]])[same]; yc = y[:-1][same]; uu = u[:-1][same]
    blk = (pd.util.hash_array(uu.astype(str)) % G).astype(int)
    sf = np.bincount(blk, weights=dr * (yc == 0), minlength=G); nf = np.bincount(blk, weights=(yc == 0) * 1.0, minlength=G)
    sp_ = np.bincount(blk, weights=dr * (yc == 1), minlength=G); npp = np.bincount(blk, weights=(yc == 1) * 1.0, minlength=G)
    earlier_f = np.bincount(blk, weights=((dr < 0) & (yc == 0)) * 1.0, minlength=G)
    earlier_p = np.bincount(blk, weights=((dr < 0) & (yc == 1)) * 1.0, minlength=G)
    est = sf.sum() / nf.sum() - sp_.sum() / npp.sum()
    rng = np.random.default_rng(seed); W = rng.multinomial(G, np.full(G, 1 / G), size=B)
    rep = (W @ sf) / (W @ nf) - (W @ sp_) / (W @ npp)
    rep_e = (W @ earlier_f) / (W @ nf) - (W @ earlier_p) / (W @ npp)
    return {"K": int(K), "n_transitions": int(dr.size), "fail_share": float(nf.sum() / (nf.sum() + npp.sum())),
            "mean_rank_step_after_fail": float(sf.sum() / nf.sum()), "mean_rank_step_after_pass": float(sp_.sum() / npp.sum()),
            "diff": float(est), "diff_ci95": [float(x) for x in np.quantile(rep, [0.025, 0.975])],
            "p_earlier_after_fail": float(earlier_f.sum() / nf.sum()), "p_earlier_after_pass": float(earlier_p.sum() / npp.sum()),
            "diff_earlier_ci95": [float(x) for x in np.quantile(rep_e, [0.025, 0.975])]}


def event_profile(f):
    """Query events of every learner (all learners): a = every concept first-attempted before a failed first attempt b."""
    u = f.user_id.to_numpy(); y = f.correct.to_numpy()
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size]
    pos = np.arange(u.size) - np.repeat(starts[:-1], np.diff(starts))
    fail = y == 0; p = pos[fail].astype(float)
    tot = p.sum()
    return {"fail_rate": float(fail.mean()), "events": int(tot), "mean_gap": float((p * (p + 1) / 2).sum() / max(tot, 1)),
            "share_gap_le10": float(np.minimum(p, 10).sum() / max(tot, 1)),
            "mean_position_of_failure": float(p.mean()) if p.size else 0.0}


def regenerated_vs_real(log):
    base = load_fresh(log)
    d, _, _ = real_world(log, "aligned", 0)
    fr, _ = first_attempts(base); fg, _ = first_attempts(d)
    a = set(zip(fr.user_id[fr.correct == 0], fr.k[fr.correct == 0])); b = set(zip(fg.user_id[fg.correct == 0], fg.k[fg.correct == 0]))
    rr = fr.groupby("k").correct.mean(); rg = fg.groupby("k").correct.mean()
    return {"real": event_profile(fr), "regenerated": event_profile(fg),
            "jaccard_failed_first_attempts": float(len(a & b) / max(1, len(a | b))),
            "kc_success_corr": float(np.corrcoef(rr.reindex(rg.index), rg)[0, 1])}


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for log in ("algebra08", "ednet", "matmat", "bridge06"):
        if log in res:
            continue
        d = load_fresh(log)
        res[log] = {"adaptivity": adaptivity(d)}
        if log != "bridge06":
            res[log]["events"] = regenerated_vs_real(log)
        json.dump(res, open(OUT, "w"), indent=1); print(log, json.dumps(res[log])[:600], flush=True)
        del d


if __name__ == "__main__":
    main()
