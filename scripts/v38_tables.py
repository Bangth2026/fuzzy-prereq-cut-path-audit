#!/usr/bin/env python3
"""Release 26.0.0 (docs/v38_analysis_plan.md, F). Summaries with world-level bootstrap intervals.
Writes results/v38/tables.json."""
from __future__ import annotations
import glob, json, os, sys
from collections import defaultdict
import numpy as np

W = "results/v38/worlds"
RULES = ["stage1", "stage1_sat", "preserve10", "stage1_k10", "stage1_lw", "stage1_x", "preserve10_x",
         "reach_beta95", "stepm", "argmax", "two_stage"]
QS = ("Q", "Q_auc", "Q_p3")
B = 2000


def world_rows(rec, q="Q"):
    """Selections of a world: list of dicts (rule -> gain), plus default regret."""
    out = []
    for con, c in rec["constructions"].items():
        if "folds" not in c:
            continue
        T = c["truth"][q]; best = max(v for k, v in T.items() if k.split("|")[0] in
                                      ("0.0", "0.05", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6"))
        for f in c["folds"]:
            for dn, dv in (("graded", "0.0|product"), ("crisp", "0.2|hop")):
                r = {"con": con, "default": dn, "regret_default": best - T[dv]}
                for m in RULES:
                    s = f["selectors"].get(f"{dn}|{m}")
                    if s is not None:
                        r[m] = s[q]; r[m + "_switch"] = s["choice"] != dv
                out.append(r)
    return out


def boot_ci(groups, stat, B=B, seed=0, level=0.95):
    """groups: dict stratum -> list of per-world values (or arrays); stat: function of the concatenated list."""
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(B):
        sample = []
        for g in groups.values():
            idx = rng.integers(0, len(g), len(g)); sample += [g[i] for i in idx]
        reps.append(stat(sample))
    lo, hi = np.quantile(reps, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def summarise(recs, q="Q", strata_key=lambda r: (r["log"], r["condition"])):
    worlds = defaultdict(list)
    for r in recs:
        rows = world_rows(r, q)
        if rows:
            worlds[strata_key(r)].append(rows)
    allw = [w for g in worlds.values() for w in g]
    n_sel = sum(len(w) for w in allw)
    out = {"n_worlds": len(allw), "n_selections": n_sel, "rules": {}}
    mean_world = lambda key: (lambda ws: float(np.mean([np.mean([s[key] for s in w if key in s]) for w in ws
                                                        if any(key in s for s in w)])))
    out["regret_default"] = {"mean": mean_world("regret_default")(allw), "ci95": boot_ci(worlds, mean_world("regret_default"))}
    for m in RULES:
        if not any(m in s for w in allw for s in w):
            continue
        g = mean_world(m)(allw)
        ci95 = boot_ci(worlds, mean_world(m), seed=1); ci90 = boot_ci(worlds, mean_world(m), seed=1, level=0.90)
        sels = [s for w in allw for s in w if m in s]
        wk = [w for w in allw if any(m in s for s in w)]
        e = {"gain": g, "ci95": ci95, "ci90": ci90, "regret": mean_world("regret_default")(wk) - g, "n_worlds": len(wk),
             "switches": int(sum(s[m + "_switch"] for s in sels)), "n": len(sels)}
        for dlt in (0.0, 0.005, 0.01):
            e[f"not_better_{dlt}"] = int(sum(s[m + "_switch"] and s[m] <= dlt for s in sels))
            e[f"worse_{dlt}"] = int(sum(s[m] < -dlt for s in sels))
        out["rules"][m] = e
    return out


def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(f"{W}/{pattern}"))]


def tier1_cis():
    """World-level intervals for the tier-1 reference rows (v35 and v36 results)."""
    res = {}
    for rel, pat in (("v35", "results/v35/sim/{c}_N{n}_seed*.json"), ("v36", "results/v36/sim/{c}_N{n}_seed*.json")):
        for c in ("none", "topic", "skip_mild", "skip", "curriculum", "weaklink"):
            for n in (3000, 10000, 30000):
                fs = sorted(glob.glob(pat.format(c=c, n=n)))
                if not fs:
                    continue
                per = {}
                for m in ("stage1", "stage1_sat", "preserve10", "stepm", "argmax", "reach_beta95", "two_stage"):
                    vals = []
                    for fp in fs:
                        r = json.load(open(fp)); gs = []
                        for con in r["constructions"].values():
                            for f in con.get("folds", []):
                                for dn in ("graded", "crisp"):
                                    s = f["selectors"].get(f"{dn}|{m}")
                                    if s is not None:
                                        gs.append(s["gain_true"])
                        if gs:
                            vals.append(float(np.mean(gs)))
                    if vals:
                        per[m] = {"mean": float(np.mean(vals)), "ci95": boot_ci({0: vals}, lambda v: float(np.mean(v))), "n_worlds": len(vals)}
                res[f"{rel}|{c}|{n}"] = per
    return res


def ablation(recs):
    """Plan C: effects with world-bootstrap intervals (coverage gain, Spearman truth)."""
    cells = defaultdict(list)
    for r in recs:
        rows = world_rows(r, "Q")
        if rows:
            cells[r["cell"]].append(float(np.mean([s["stage1"] for s in rows])))
    if not all(k in cells for k in ("C0", "C1", "C2", "C3", "C4", "C5")):
        return {"cells": {k: float(np.mean(v)) for k, v in cells.items()}}
    eff = {"sequence": lambda c: (np.mean(c["C1"]) + np.mean(c["C2"])) / 2 - (np.mean(c["C3"]) + np.mean(c["C4"])) / 2,
           "dag": lambda c: (np.mean(c["C1"]) + np.mean(c["C3"])) / 2 - (np.mean(c["C2"]) + np.mean(c["C4"])) / 2,
           "size": lambda c: np.mean(c["C5"]) - np.mean(c["C1"]),
           "correctness": lambda c: np.mean(c["C0"]) - np.mean(c["C1"])}
    rng = np.random.default_rng(5); reps = defaultdict(list)
    for _ in range(B):
        cs = {k: [v[i] for i in rng.integers(0, len(v), len(v))] for k, v in cells.items()}
        for e, f in eff.items():
            reps[e].append(f(cs))
    out = {"cells": {k: {"mean": float(np.mean(v)), "n": len(v),
                         "ci95": [float(x) for x in np.quantile([np.mean([v[i] for i in rng.integers(0, len(v), len(v))]) for _ in range(B)], [0.025, 0.975])]}
                     for k, v in cells.items()},
           "effects": {e: {"est": float(f(cells)), "ci95": [float(x) for x in np.quantile(reps[e], [0.025, 0.975])]} for e, f in eff.items()}}
    return out


def decision_sensitivity(A, fresh_harm):
    out = {}
    for thr in (0.10, 0.15, 0.20):
        for dlt in (0.0, 0.005, 0.01):
            q = [m for m in ("stage1", "stage1_sat", "preserve10", "stage1_k10", "stage1_lw")
                 if m in A["rules"] and A["rules"][m][f"not_better_{dlt}"] <= thr * A["rules"][m]["n"] and fresh_harm.get(m, 9) <= 1]
            out[f"{thr}|{dlt}"] = sorted(q, key=lambda m: A["rules"][m]["regret"])
    return out


def main():
    T = {}
    A = load("T2_*")
    T["A_all"] = {q: summarise(A, q) for q in QS}
    for lg in ("algebra08", "ednet", "matmat"):
        for c in ("aligned", "shuffled"):
            sub = [r for r in A if r["log"] == lg and r["condition"] == c]
            if sub:
                T[f"A|{lg}|{c}"] = summarise(sub, "Q")
    for c in ("aligned", "shuffled"):
        T[f"A|{c}"] = summarise([r for r in A if r["condition"] == c], "Q")
    for lg in ("algebra08", "ednet", "matmat"):
        sub = [r for r in A if r["log"] == lg]
        if sub:
            T[f"A|{lg}"] = {q: summarise(sub, q) for q in QS}
    Bm = load("IRT_*")
    if Bm:
        T["B_all"] = {q: summarise(Bm, q) for q in QS}
        for c in ("aligned", "shuffled"):
            T[f"B|{c}"] = summarise([r for r in Bm if r["condition"] == c], "Q")
        for lg in ("algebra08", "ednet"):
            for c in ("aligned", "shuffled"):
                sub = [r for r in Bm if r["condition"] == c and r["log"] == lg]
                if sub:
                    T[f"B|{lg}|{c}"] = summarise(sub, "Q")
    C = load("C*") + [dict(r, cell="C4") for r in A if r["condition"] == "aligned" and r["log"] in ("algebra08", "ednet") and r["seed"] < 10]
    T["C"] = ablation(C)
    for cell in ("C0", "C1", "C2", "C3", "C4", "C5"):
        sub = [r for r in C if r["cell"] == cell]
        if sub:
            T[f"C|{cell}"] = summarise(sub, "Q", strata_key=lambda r: r["log"])
    # true optimum on the extended grid
    loc = defaultdict(lambda: defaultdict(int))
    for r in A + C:
        for con, c in r["constructions"].items():
            if "best80" in c:
                loc[f"{r['cell']}|{con}"][c["best80"]["Q"].split("|")[0]] += 1
    T["best80_location"] = {k: dict(v) for k, v in loc.items()}
    ev = defaultdict(list)
    for r in A:
        for con, c in r["constructions"].items():
            for f in c.get("folds", []):
                ev[r["log"]].append(f["events"]["share_top10"])
    T["events_share_top10"] = {k: [float(np.min(v)), float(np.median(v)), float(np.max(v))] for k, v in ev.items()}
    ins = defaultdict(lambda: [0, 0])
    for r in A + Bm:
        for con, c in r["constructions"].items():
            ins[f"{r['cell']}|{r['log']}"][0] += int(c.get("beta_insufficient", False)); ins[f"{r['cell']}|{r['log']}"][1] += 1
    T["beta_insufficient"] = {k: v for k, v in ins.items()}
    T["tier1_ci"] = tier1_cis()
    if os.path.exists("results/v38/real.json"):
        R = json.load(open("results/v38/real.json"))
        harm = defaultdict(int)
        fresh = [t for t in R if t.split("_")[0] in ("bridge06", "algebra08", "ednet", "matmat")]
        for t in fresh:
            for m in ("stage1_0.95", "stage1_sat", "preserve10", "stage1_k10", "stage1_lw"):
                hs = R[t]["halves"]
                if all(h["selectors"][f"graded|{m}"]["eval_gain"] < -0.002 for h in hs):
                    harm[{"stage1_0.95": "stage1"}.get(m, m)] += 1
        T["fresh_beta_harm"] = dict(harm)
        T["decision_sensitivity"] = decision_sensitivity(T["A_all"]["Q"], dict(harm))
    os.makedirs("results/v38", exist_ok=True)
    json.dump(T, open("results/v38/tables.json", "w"), indent=1)
    print(json.dumps({k: T[k] for k in ("C",) if k in T}, indent=1)[:2000])


if __name__ == "__main__":
    main()
