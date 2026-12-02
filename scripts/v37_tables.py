#!/usr/bin/env python3
"""Release 25.0.0. Summaries for docs/v37_analysis_plan.md: semi-synthetic worlds (results/v37/semisyn) and fresh
real graphs (results/v37/real.json); decision rule. Writes results/v37/tables.json."""
import glob, json, collections
import numpy as np
from scipy.stats import beta as Bd

def cp(k, n):
    return [0.0 if k == 0 else float(Bd.ppf(0.025, k, n - k + 1)), 1.0 if k == n else float(Bd.ppf(0.975, k + 1, n - k))]

RULES = ["stage1", "stage1_sat", "preserve10", "reach_beta95", "argmax", "cert_stepdown", "stepm", "two_stage"]
acc = collections.defaultdict(lambda: collections.defaultdict(list)); opt = collections.defaultdict(collections.Counter); cov06 = collections.defaultdict(list)
for f in sorted(glob.glob("results/v37/semisyn/*.json")):
    r = json.load(open(f)); cell = f"{r['log']}|{r['condition']}"
    for con, c in r["constructions"].items():
        if "folds" not in c:
            acc[cell]["_insufficient"].append(con); continue
        best = max(c["Qtrue"].values()); opt[f"{cell}|{con}"][c["best_true"].split("|")[0]] += 1
        for fo in c["folds"]:
            cov06[f"{cell}|{con}"].append(fo["coverage"]["coverage"]["0.6"])
            for dn, dv in (("graded", "0.0|product"), ("crisp", "0.2|hop")):
                acc[cell]["default"].append((False, 0.0, best - c["Qtrue"][dv], con))
                acc["ALL"]["default"].append((False, 0.0, best - c["Qtrue"][dv], con))
                for m in RULES:
                    ch = fo["selectors"][f"{dn}|{m}"]["choice"]; g = c["Qtrue"][ch] - c["Qtrue"][dv]
                    for cl in (cell, "ALL"):
                        acc[cl][m].append((ch != dv, g, best - c["Qtrue"][ch], con))
out = {"semisyn": {}, "opt_tau": {k: dict(v) for k, v in opt.items()}, "cov06": {k: float(np.median(v)) for k, v in cov06.items()}}
for cell, d in sorted(acc.items()):
    o = {}
    for m, rows in d.items():
        if m.startswith("_"):
            o[m] = rows; continue
        a = np.array([(sw, g, rg) for sw, g, rg, _ in rows], float); n = len(a); nb = int(((a[:, 0] == 1) & (a[:, 1] <= 0)).sum())
        o[m] = {"n": n, "switches": int(a[:, 0].sum()), "not_better_true": nb, "ci": cp(nb, n), "gain": float(a[:, 1].mean()), "regret": float(a[:, 2].mean()),
                "gain_tr": float(np.mean([g for *_, g, rg, cn in [(0, g, rg, cn) for sw, g, rg, cn in rows] if cn == "transition"] or [0])),
                "gain_co": float(np.mean([g for sw, g, rg, cn in rows if cn == "copractice"] or [0]))}
    out["semisyn"][cell] = o
R = json.load(open("results/v37/real.json")); real = {}
for tag, r in R.items():
    if r.get("insufficient"):
        real[tag] = {"insufficient": r["n_pairs"]}; continue
    real[tag] = {"n_learners": r.get("n_learners"), "n_held": r.get("n_held"), "n_nodes": r["n_nodes"], "halves": [
        {"tau_cov": h["coverage"]["tau_star"], "cov06": h["coverage"]["coverage"]["0.6"], "tau_pres": h["preservation"]["0.1"]["tau_star"]["0.95"],
         "selectors": {k: v for k, v in h["selectors"].items() if k.startswith("graded|")}} for h in r["halves"]]}
out["real"] = real
def harmed(m, key="eval_gain"):
    return [t for t, r in real.items() if "halves" in r and all(h["selectors"][f"graded|{m}"][key] < -0.002 for h in r["halves"])]
out["real_harm_beta"] = {m: harmed(m) for m in ("stage1_0.95", "stage1_sat", "preserve10", "reach_beta95", "argmax", "stepm", "two_stage")}
out["real_harm_auc"] = {m: harmed(m, "auc_gain") for m in ("stage1_0.95", "stage1_sat", "preserve10", "reach_beta95", "argmax", "stepm", "two_stage")}
A = out["semisyn"]["ALL"]; cand = {}
for m, rm in (("stage1", "stage1_0.95"), ("stage1_sat", "stage1_sat"), ("preserve10", "preserve10")):
    ok = A[m]["not_better_true"] / A[m]["n"] <= 0.10 and len(out["real_harm_beta"][rm]) <= 1
    cand[m] = {"regret": A[m]["regret"], "nb_share": A[m]["not_better_true"] / A[m]["n"], "real_harm": out["real_harm_beta"][rm], "qualifies": ok}
q = [m for m in cand if cand[m]["qualifies"]]
out["decision"] = {"candidates": cand, "recommended": min(q, key=lambda m: cand[m]["regret"]) if q else "declared default"}
json.dump(out, open("results/v37/tables.json", "w"), indent=1)
print(json.dumps(out["decision"], indent=1)); print("harm beta", out["real_harm_beta"]); print("harm auc", out["real_harm_auc"])
print("opt", out["opt_tau"]); print("cov06", {k: round(v, 3) for k, v in out["cov06"].items()})
for cell, o in out["semisyn"].items():
    print(cell, o.get("_insufficient", ""), " ".join(f"{m}:{o[m]['switches']}/{o[m]['not_better_true']}/{o[m]['gain']:+.3f}/{o[m]['regret']:.3f}" for m in ["default"] + RULES if m in o))
