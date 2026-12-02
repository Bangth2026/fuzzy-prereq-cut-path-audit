#!/usr/bin/env python3
"""Release 21.0.0. Summarises results/v33/reach_sim into results/v33/reach_summary.json: the reach-target baseline on the
simulated graphs (rows of Tables 3 and 4) and on the misspecified worlds (rows of Table 5), pooled and by construction.
Not better: switched and gain <= 0 (criterion, same pairs and all pairs); harmful on the true score: switched and
gain_true < 0 for Table 3 (as in scripts/v24_tables.py) and <= 0 for Table 5 (as in scripts/v32_misspec_summary.py).
Also checks gain_same against the stored selector gains wherever the baseline choice equals a stored selector choice."""
import glob, json, collections
import numpy as np
from scipy.stats import beta as B

def cp(k, n):
    lo = 0.0 if k == 0 else B.ppf(0.025, k, n - k + 1); hi = 1.0 if k == n else B.ppf(0.975, k + 1, n - k)
    return [float(lo), float(hi)]

acc = collections.defaultdict(list); check = []
for f in sorted(glob.glob("results/v33/reach_sim/*.json")):
    r = json.load(open(f)); st = r["study"]; w = r["world"]
    if st == "v24":
        s = json.load(open(f"results/v24/coverage/{w}.json")); key = w.split("_")[0][1:]
    else:
        s = json.load(open(f"results/v32/misspec/{w}.json")); p = w.rsplit("_", 2); key = f"{p[0]}|{p[1][1:]}"
    for con, c in r["constructions"].items():
        sc = s["constructions"][con]
        for k, fo in enumerate(c["folds"]):
            for dn in ("graded", "crisp"):
                x = fo["selectors"][f"{dn}|reach95"]; dv = "0.0|product" if dn == "graded" else "0.2|hop"
                gmax = max(sc["Qpop"].values()) - sc["Qpop"][dv]
                acc[(st, key, con)].append((x["switched"], x["gain_same"], x["gain_pop"], x["gain_true"], gmax, fo["tau"]))
                if st == "v24" and x["switched"]:
                    for kk, v in sc["folds"][k]["selectors"].items():
                        if f"|{dn}|" in kk and v["choice"] == x["choice"]:
                            check.append(abs(v["gain_same"] - x["gain_same"])); break

def summ(rows, strict_true):
    a = np.array(rows, float); n = len(a); sw = a[:, 0] == 1; ns = int(sw.sum())
    hs = int((sw & (a[:, 1] <= 0)).sum()); hp = int((sw & (a[:, 2] <= 0)).sum())
    ht = int((sw & ((a[:, 3] < 0) if strict_true else (a[:, 3] <= 0))).sum()); tb = int((sw & (a[:, 3] > 0)).sum())
    bins = {}
    for lo, hi in ((0, .02), (.02, .05), (.05, .10), (.10, 9)):
        m = (a[:, 4] > lo) & (a[:, 4] <= hi) if lo == 0 else (a[:, 4] > lo) & (a[:, 4] <= hi)
        bins[f"{lo}-{hi}"] = [int((m & sw & (a[:, 2] > 0)).sum()), int(m.sum())]
    return {"n": n, "switches": ns, "not_better_same": hs, "not_better_same_ci": cp(hs, n), "not_better_all": hp,
            "harm_true": ht, "harm_true_ci": cp(ht, n), "truly_better": tb, "power_true": tb / n, "power_true_ci": cp(tb, n),
            "gain_true_mean": float(a[:, 3].mean()), "gain_same_mean": float(a[:, 1].mean()), "bins_all_pairs": bins,
            "tau_counts": {str(t): int((a[:, 5] == t).sum()) for t in sorted(set(a[:, 5]))}}

out = {"check_gain_same_max_abs_diff": max(check) if check else None, "check_n": len(check), "v24": {}, "v32": {}}
for st in ("v24", "v32"):
    keys = sorted({k for (s_, k, _) in acc if s_ == st})
    for k in keys:
        rows = {con: acc[(st, k, con)] for con in ("transition", "copractice") if (st, k, con) in acc}
        o = {"pooled": summ(sum(rows.values(), []), st == "v24")}
        for con, rr in rows.items():
            o[con] = summ(rr, st == "v24")
        out[st][k] = o
json.dump(out, open("results/v33/reach_summary.json", "w"), indent=1)
print("check", out["check_n"], out["check_gain_same_max_abs_diff"])
for st in ("v24", "v32"):
    for k, o in out[st].items():
        for g in ("pooled", "transition", "copractice"):
            x = o[g]
            print(st, k, g, x["n"], "sw", x["switches"], "nbS", x["not_better_same"], "nbA", x["not_better_all"], "hT", x["harm_true"],
                  "TB", x["truly_better"], f"pow {x['power_true']:.2f}", f"g {x['gain_true_mean']:+.3f}", x["tau_counts"], x["bins_all_pairs"] if g == "pooled" else "")
