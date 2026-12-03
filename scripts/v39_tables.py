#!/usr/bin/env python3
"""Release 27.0.0 (docs/v39_analysis_plan.md). Summaries of parts A-F with world-level bootstrap intervals.
Writes results/v39/tables.json."""
from __future__ import annotations
import glob, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import v38_tables as T38  # noqa: E402

W38, W39 = "results/v38/worlds", "results/v39/worlds"
B = 2000
GRID64 = ("0.0", "0.05", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6")


def load(d, pat):
    return [json.load(open(p)) for p in sorted(glob.glob(f"{d}/{pat}"))]


def world_gain(rec, rule="stage1", q="Q"):
    g = [f["selectors"][f"{dn}|{rule}"][q] for c in rec["constructions"].values() for f in c["folds"]
         for dn in ("graded", "crisp") if f"{dn}|{rule}" in f["selectors"]]
    return float(np.mean(g)) if g else None


def world_regret(rec, q="Q", grid=GRID64):
    out = []
    for c in rec["constructions"].values():
        T = c["truth"][q]; best = max(v for k, v in T.items() if k.split("|")[0] in grid)
        out += [best - T["0.0|product"], best - T["0.2|hop"]]
    return float(np.mean(out))


def ci(vals, level=0.95, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(vals)
    reps = [v[rng.integers(0, v.size, v.size)].mean() for _ in range(B)]
    return [float(x) for x in np.quantile(reps, [(1 - level) / 2, 1 - (1 - level) / 2])]


def cell(vals):
    return {"mean": float(np.mean(vals)), "n": len(vals), "ci95": ci(vals), "ci90": ci(vals, 0.90)}


def diff(a, b, seed=3):
    rng = np.random.default_rng(seed); a, b = np.asarray(a), np.asarray(b)
    reps = [a[rng.integers(0, a.size, a.size)].mean() - b[rng.integers(0, b.size, b.size)].mean() for _ in range(B)]
    return {"est": float(a.mean() - b.mean()), "ci95": [float(x) for x in np.quantile(reps, [0.025, 0.975])]}


def did(a, b, c, d, seed=4):
    """(a - b) - (c - d) with independent resampling of the four cells."""
    rng = np.random.default_rng(seed); A = [np.asarray(x) for x in (a, b, c, d)]
    r = lambda x: x[rng.integers(0, x.size, x.size)].mean()
    reps = [(r(A[0]) - r(A[1])) - (r(A[2]) - r(A[3])) for _ in range(B)]
    est = (A[0].mean() - A[1].mean()) - (A[2].mean() - A[3].mean())
    return {"est": float(est), "ci95": [float(x) for x in np.quantile(reps, [0.025, 0.975])]}


def gains(recs, **kw):
    return [g for g in (world_gain(r, **kw) for r in recs) if g is not None]


def part_A_factorial(C38, T2):
    out = {}
    stylised = {"community": {"120": gains([r for r in C38 if r["cell"] == "C1"])},
                "global": {"120": gains([r for r in C38 if r["cell"] == "C2"])}}
    F = load(W39, "F_*")
    full_sty = {("algebra08", "community"): gains([r for r in C38 if r["cell"] == "C5"]),
                ("algebra08", "global"): gains([r for r in F if r["cell"] == "S400g"]),
                ("ednet", "community"): gains([r for r in F if r["cell"] == "S144c"]),
                ("ednet", "global"): gains([r for r in F if r["cell"] == "S144g"])}
    for lg in ("algebra08", "ednet"):
        for dag, c120, cfull in (("community", "R120c", "C3"), ("global", "R120g", "C4")):
            r120 = gains([r for r in F if r["cell"] == c120 and r["log"] == lg])
            rfull = (gains([r for r in C38 if r["cell"] == "C3" and r["log"] == lg]) if cfull == "C3"
                     else gains([r for r in T2 if r["log"] == lg and r["condition"] == "aligned" and r["seed"] < 10]))
            s120 = stylised[dag]["120"]; sfull = full_sty[(lg, dag)]
            if not (r120 and rfull and s120 and sfull):
                continue
            out[f"{lg}|{dag}"] = {"cells": {"stylised_120": cell(s120), "stylised_full": cell(sfull), "real_120": cell(r120),
                                            "real_full": cell(rfull)},
                                  "sequence_at_120": diff(s120, r120), "sequence_at_full": diff(sfull, rfull),
                                  "size_in_stylised": diff(s120, sfull), "size_in_real": diff(r120, rfull),
                                  "interaction": did(s120, r120, sfull, rfull)}
    return out


def part_B(C38, T2, IRT):
    I = load(W39, "I_*")
    out = {"stylised": {"logistic_C1": cell(gains([r for r in C38 if r["cell"] == "C1"])), "irt_S120i": cell(gains(I))}}
    out["stylised"]["effect_irt_minus_logistic"] = diff(gains(I), gains([r for r in C38 if r["cell"] == "C1"]))
    for lg in ("algebra08", "ednet"):
        irt = {r["seed"]: world_gain(r) for r in IRT if r["log"] == lg and r["condition"] == "aligned"}
        lo = {r["seed"]: world_gain(r) for r in T2 if r["log"] == lg and r["condition"] == "aligned" and r["seed"] in irt}
        s = sorted(irt); dd = np.array([irt[k] - lo[k] for k in s])
        out[f"real|{lg}"] = {"logistic": cell([lo[k] for k in s]), "irt": cell([irt[k] for k in s]),
                             "paired_effect": {"est": float(dd.mean()), "ci95": ci(dd)}}
    return out


def part_C(T2):
    P = load(W39, "P_*"); PA = load(W39, "PA_*")
    out = {}
    for lg in ("algebra08", "ednet"):
        rows = {}
        for p, recs, al in (("0", [r for r in T2 if r["log"] == lg and r["condition"] == "shuffled" and r["seed"] < 8],
                             [r for r in PA if r["log"] == lg and r["condition"] == "shuffled"]),
                            ("0.25", [r for r in P if r["log"] == lg and r["cell"] == "p0.25"], None),
                            ("0.5", [r for r in P if r["log"] == lg and r["cell"] == "p0.5"], None),
                            ("0.75", [r for r in P if r["log"] == lg and r["cell"] == "p0.75"], None),
                            ("1", [r for r in T2 if r["log"] == lg and r["condition"] == "aligned" and r["seed"] < 8],
                             [r for r in PA if r["log"] == lg and r["condition"] == "aligned"])):
            g = gains(recs)
            if not g:
                continue
            src = al if al is not None else recs
            ex = [r["align"]["excess"] for r in src if "align" in r]
            ef = [r["align"]["edge_first"] for r in src if "align" in r]
            rows[p] = {**cell(g), "regret": float(np.mean([world_regret(r) for r in recs])),
                       "align_excess": float(np.mean(ex)) if ex else None, "edge_first": float(np.mean(ef)) if ef else None}
        out[lg] = rows
    out["junyi_excess"] = 0.65 - 0.52
    for lg in ("algebra08", "ednet"):
        pts = sorted((v["align_excess"], float(p)) for p, v in out[lg].items() if v.get("align_excess") is not None)
        if len(pts) >= 2:
            xs, ps = zip(*pts)
            out[lg + "_junyi_p"] = float(np.interp(out["junyi_excess"], xs, ps))
    return out


def existing(T38tab, T2, C38):
    out = {"equivalence": {}, "recovered": {}}
    for key in [k for k in T38tab if k.startswith("A|")] + ["A_all"]:
        e = T38tab[key]["Q"] if key in ("A_all",) or key.count("|") == 1 and key.split("|")[1] in ("algebra08", "ednet", "matmat") else T38tab[key]
        if "rules" not in e or "stage1" not in e["rules"]:
            continue
        r = e["rules"]["stage1"]; lo, hi = r["ci90"]
        out["equivalence"][key] = {"gain": r["gain"], "ci90": r["ci90"],
                                   **{f"within_{m}": bool(lo > -m and hi < m) for m in (0.02, 0.01, 0.005)},
                                   "regret_default": e["regret_default"]["mean"],
                                   "recovered": r["gain"] / e["regret_default"]["mean"] if e["regret_default"]["mean"] > 0 else None}
    # regret against the 64-candidate and the 80-candidate optimum
    out["regret_64_vs_80"] = {lg: {"64": float(np.mean([world_regret(r) for r in T2 if r["log"] == lg])),
                                   "80": float(np.mean([world_regret(r, grid=GRID64 + ("0.7", "0.8")) for r in T2 if r["log"] == lg]))}
                              for lg in ("algebra08", "ednet", "matmat")}
    # operational reading of 0.02 Spearman: within-world slopes of Q_auc and Q_p3 on Q across the 64 candidates
    sl = defaultdict(list)
    for r in T2:
        for c in r["constructions"].values():
            names = [n for n in c["truth"]["Q"] if n.split("|")[0] in GRID64]
            q = np.array([c["truth"]["Q"][n] for n in names])
            if np.std(q) == 0:
                continue
            for o in ("Q_auc", "Q_p3"):
                y = np.array([c["truth"][o][n] for n in names])
                sl[o].append(float(np.polyfit(q, y, 1)[0]))
    out["per_0.02_spearman"] = {o: {"median_slope_x0.02": float(np.median(v) * 0.02), "iqr_x0.02": [float(np.quantile(v, 0.25) * 0.02), float(np.quantile(v, 0.75) * 0.02)]} for o, v in sl.items()}
    # C3 and C4 per log
    out["C3_C4_per_log"] = {f"{c}|{lg}": cell(gains([r for r in C38 if r["cell"] == "C3" and r["log"] == lg]) if c == "C3"
                                               else gains([r for r in T2 if r["log"] == lg and r["condition"] == "aligned" and r["seed"] < 10]))
                            for c in ("C3", "C4") for lg in ("algebra08", "ednet")}
    return out


def part_E():
    E = load(W39, "E_*")
    out = {}
    groups = {"stylised_C0": [r for r in E if r["cell"] == "C0"],
              "tier2_aligned": [r for r in E if r["cell"] == "T2" and r["condition"] == "aligned"],
              "tier2_shuffled": [r for r in E if r["cell"] == "T2" and r["condition"] == "shuffled"],
              "tier2_all": [r for r in E if r["cell"] == "T2"]}
    for lg in ("algebra08", "ednet", "matmat"):
        groups[f"tier2|{lg}"] = [r for r in E if r["cell"] == "T2" and r["log"] == lg]
    for gname, recs in groups.items():
        if not recs:
            continue
        o = {"n_worlds": len(recs)}
        for rule in ("stage1", "iita", "stars", "scalefree"):
            for q in ("Q", "Q_kendall", "Q_pos"):
                o[f"{rule}|{q}"] = cell(gains(recs, rule=rule, q=q))
            sw = [f["selectors"][f"{dn}|{rule}"]["choice"] != dv for r in recs for c in r["constructions"].values()
                  for f in c["folds"] for dn, dv in (("graded", "0.0|product"), ("crisp", "0.2|hop"))]
            o[f"{rule}|switches"] = [int(np.sum(sw)), len(sw)]
        o["regret_default"] = {q: float(np.mean([world_regret(r, q=q) for r in recs])) for q in ("Q", "Q_kendall", "Q_pos")}
        o["pos_pair_share"] = float(np.mean([c["n_pos_pairs"] / c["n_pairs"] for r in recs for c in r["constructions"].values()]))
        out[gname] = o
    return out


def part_F():
    p = "results/v39/real_ci.json"
    if not os.path.exists(p):
        return {}
    R = json.load(open(p)); out = {"graphs": len(R)}
    rules = sorted({k.split("|", 1)[1] for t in R.values() for h in t["halves"] for k in h["selectors"]})
    for dn in ("graded", "crisp"):
        for m in rules:
            key = f"{dn}|{m}"; c = {"beta_harm": 0, "beta_benefit": 0, "auc_harm": 0, "auc_benefit": 0, "switched": 0, "n": 0}
            for t in R.values():
                hs = [h["selectors"].get(key) for h in t["halves"]]
                if any(h is None for h in hs):
                    continue
                c["n"] += 1
                dv = "0.0|product" if dn == "graded" else "0.2|hop"
                c["switched"] += int(any(h["choice"] != dv for h in hs))
                for crit in ("beta", "auc"):
                    c[f"{crit}_harm"] += int(all(h[f"{crit}_ci95"][1] < 0 for h in hs))
                    c[f"{crit}_benefit"] += int(all(h[f"{crit}_ci95"][0] > 0 for h in hs))
            out[key] = c
    out["cov0_below_0.95"] = sorted(t for t, v in R.items() if any(h["cov0"] < 0.95 for h in v["halves"]))
    out["cov0"] = {t: [round(h["cov0"], 3) for h in v["halves"]] for t, v in R.items()}
    out["preserve10_edges_removed"] = {t: [round(h["preserve10_edges_removed"], 4) for h in v["halves"]] for t, v in R.items()}
    out["beta_ci_halfwidth_median"] = float(np.median([(h["selectors"]["graded|stage1_0.95"]["beta_ci95"][1] - h["selectors"]["graded|stage1_0.95"]["beta_ci95"][0]) / 2
                                                      for v in R.values() for h in v["halves"]]))
    return out


def main():
    T38tab = json.load(open("results/v38/tables.json"))
    T2 = load(W38, "T2_*"); C38 = load(W38, "C*"); IRT = load(W38, "IRT_*")
    T = {"A_factorial": part_A_factorial(C38, T2), "B_correctness": part_B(C38, T2, IRT), "C_alignment": part_C(T2),
         "existing": existing(T38tab, T2, C38), "E_selectors": part_E(), "F_tier3": part_F()}
    if os.path.exists("results/v39/validity.json"):
        T["D_validity"] = json.load(open("results/v39/validity.json"))
    json.dump(T, open("results/v39/tables.json", "w"), indent=1)
    print(json.dumps(T, indent=1)[:3000])


if __name__ == "__main__":
    main()
