#!/usr/bin/env python3
"""Release 13.0.0, Sections A and B of docs/v27_analysis_plan.md: 50-user selections against both defaults with
B = 1,000, judged by J2 and J3; graph with the order inside same-second bursts randomised. Writes results/v27/movielens.json."""
from __future__ import annotations
import json, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v24_common import SELECTORS, select  # noqa: E402
from v25_movielens import load, user_boot, NAMES, DEFAULTS  # noqa: E402
from v26_movielens import evaluate  # noqa: E402
from fuzzykg.construction import ConstructionConfig, preprocess  # noqa: E402
from heldout_transitions import split_id  # noqa: E402


def small_samples(V, n=50, draws=200, B=1000):
    out = {}
    for k in (0, 1):
        ek = 1 - k; P = V[k][:, 1, :]
        J = {"J2": np.nanmean(V[ek][:, 3, :], 1), "J3": np.nanmean(V[ek][:, 4, :], 1)}
        rng = np.random.default_rng(200 + k)
        draws_ix = [rng.choice(P.shape[1], size=n, replace=False) for _ in range(draws)]
        seeds = [int(rng.integers(1 << 30)) for _ in range(draws)]
        for dn, dv in DEFAULTS.items():
            di = NAMES.index(dv)
            for ix, sd in zip(draws_ix, seeds):
                Ps = P[:, ix]; est = Ps.mean(1); boot = user_boot(Ps, B=B, seed=sd)
                for m in SELECTORS:
                    ch, info = select(m, est, boot, NAMES, dv); ci = NAMES.index(ch)
                    o = out.setdefault(f"{dn}|{m}", {"switch": 0, "selections": 0, "harm": {"J2": 0, "J3": 0}, "gains": {"J2": [], "J3": []}, "choices": {}})
                    o["selections"] += 1; o["switch"] += int(info["switched"]); o["choices"][ch] = o["choices"].get(ch, 0) + 1
                    for j in ("J2", "J3"):
                        g = float(J[j][ci] - J[j][di]); o["gains"][j].append(g); o["harm"][j] += int(info["switched"] and g < -0.001)
    for o in out.values():
        o["mean_gain"] = {j: float(np.mean(v)) for j, v in o["gains"].items()}; del o["gains"]
        o["choices"] = dict(sorted(o["choices"].items(), key=lambda x: -x[1])[:4])
    return out


def burst_graph(r, seed):
    rr = r.copy(); rng = np.random.default_rng(seed)
    rr["u"] = rng.random(len(rr))
    rr = rr.sort_values(["user_id", "ts", "u"])
    log = pd.DataFrame({"user_id": rr.user_id.to_numpy(), "kc": rr.movie.astype(str).to_numpy(),
                        "correct": (rr.rating >= 4).astype(int).to_numpy(), "order": np.arange(len(rr))})
    d2 = preprocess(log, ConstructionConfig()); d2["kc"] = d2["kc"].astype(str); d2["split"] = d2.user_id.map(split_id)
    return d2


def summary(rec):
    out = {"n_movies_graph": rec["n_movies_graph"], "n_links": rec["n_links"], "task_users": rec["task_users"], "folds": []}
    for f in rec["folds"]:
        s = {k: {"choice": v["choice"], **{j: round(v[j]["gain"], 4) for j in ("J2", "J3", "J4")}, **{j + "_se": round(v[j]["se"], 4) for j in ("J2", "J3")}}
             for k, v in f["selection"].items() if k.startswith("P2|") and k.split("|")[2] in ("argmax", "cert_stepdown", "stepm")}
        out["folds"].append({"ordering": f["ordering"], "selection": s})
    out["means"] = rec["means"]
    return out


def main():
    t0 = time.time(); os.makedirs("results/v27", exist_ok=True)
    d, r = load(); res = {}
    main_rec, V = evaluate(r, d, "all ratings")
    res["small_samples"] = small_samples(V)
    for key, v in res["small_samples"].items():
        print(key, v["switch"], v["harm"], {j: round(g, 4) for j, g in v["mean_gain"].items()}, flush=True)
    res["burst_unordered"] = {}
    for seed in (0, 1):
        rec, _ = evaluate(r, burst_graph(r, seed), f"order inside same-second bursts randomised, seed {seed}")
        res["burst_unordered"][str(seed)] = summary(rec)
        print("burst", seed, rec["n_movies_graph"], rec["n_links"], rec["task_users"], [f["ordering"] for f in rec["folds"]], flush=True)
        for f in res["burst_unordered"][str(seed)]["folds"]:
            print("  ", {k: v for k, v in f["selection"].items() if "stepdown" in k or "argmax" in k})
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open("results/v27/movielens.json", "w"), indent=1)


if __name__ == "__main__":
    main()
