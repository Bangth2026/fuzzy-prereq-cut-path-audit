#!/usr/bin/env python3
"""Release 14.0.0: the 50-user selections of results/v27/movielens.json (same draws and bootstrap seeds) counted
also at the one-standard-error harm tolerance of Section 3.3 (SE of the per-user difference between the choice and
the default on the evaluation half); and the choice of the Bonferroni selector on the graphs with the order inside
same-second bursts randomised. No new data or candidate. Writes results/v28/movielens.json."""
from __future__ import annotations
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from v24_common import SELECTORS, select  # noqa: E402
from v25_movielens import load, user_boot, NAMES, DEFAULTS  # noqa: E402
from v26_movielens import evaluate  # noqa: E402
from v27_movielens import burst_graph  # noqa: E402


def small_samples(V, n=50, draws=200, B=1000):
    out = {}
    for k in (0, 1):
        ek = 1 - k; P = V[k][:, 1, :]
        U = {"J2": V[ek][:, 3, :], "J3": V[ek][:, 4, :]}
        rng = np.random.default_rng(200 + k)
        draws_ix = [rng.choice(P.shape[1], size=n, replace=False) for _ in range(draws)]
        seeds = [int(rng.integers(1 << 30)) for _ in range(draws)]
        for dn, dv in DEFAULTS.items():
            di = NAMES.index(dv)
            for ix, sd in zip(draws_ix, seeds):
                Ps = P[:, ix]; est = Ps.mean(1); boot = user_boot(Ps, B=B, seed=sd)
                for m in SELECTORS:
                    ch, info = select(m, est, boot, NAMES, dv); ci = NAMES.index(ch)
                    o = out.setdefault(f"{dn}|{m}", {"switch": 0, "selections": 0, "harm_0.001": {"J2": 0, "J3": 0}, "harm_1se": {"J2": 0, "J3": 0}})
                    o["selections"] += 1; o["switch"] += int(info["switched"])
                    if not info["switched"]:
                        continue
                    for j in ("J2", "J3"):
                        x = U[j][ci] - U[j][di]; x = x[np.isfinite(x)]
                        g = x.mean(); se = x.std(ddof=1) / np.sqrt(x.size)
                        o["harm_0.001"][j] += int(g < -0.001); o["harm_1se"][j] += int(g < -se)
    return out


def main():
    os.makedirs("results/v28", exist_ok=True)
    d, r = load(); res = {}
    _, V = evaluate(r, d, "all ratings")
    res["small_samples"] = small_samples(V)
    for kk, v in res["small_samples"].items():
        print(kk, v, flush=True)
    res["burst_bonferroni"] = {}
    for seed in (0, 1):
        rec, _ = evaluate(r, burst_graph(r, seed), f"seed {seed}")
        res["burst_bonferroni"][str(seed)] = [{f"{dn}": f["selection"][f"P2|{dn}|cert_bonf"]["choice"] for dn in DEFAULTS} for f in rec["folds"]]
        res["burst_all"] = res.get("burst_all", {}); res["burst_all"][str(seed)] = [{k: v["choice"] for k, v in f["selection"].items() if k.startswith("P2|")} for f in rec["folds"]]
        print("burst", seed, res["burst_bonferroni"][str(seed)], flush=True)
    json.dump(res, open("results/v28/movielens.json", "w"), indent=1)


if __name__ == "__main__":
    main()
