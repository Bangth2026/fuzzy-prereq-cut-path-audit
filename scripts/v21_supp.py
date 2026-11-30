#!/usr/bin/env python3
"""Release 7.0.0: Section S14 of the Supplementary Material (IPM manuscript) as Markdown, from results/v21/.
Also prints the summary numbers used in Section 5.4 of the manuscript. Usage: python scripts/v21_supp.py OUT.md"""
import glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v21_nulls import GRAPHS  # noqa: E402

LABEL = {"algebra2005_copractice": "Algebra 2005, co-practice", "algebra2005_transition": "Algebra 2005, transition",
         "assist2009_item": "ASSISTments 2009 item, co-practice", "assist2009_kc": "ASSISTments 2009 KC, co-practice",
         "assist2009_kc_transition": "ASSISTments 2009 KC, transition", "assist2012_copractice": "ASSISTments 2012, co-practice",
         "assist2012_transition": "ASSISTments 2012, transition", "assist2015_kc": "ASSISTments 2015 KC, co-practice",
         "assist2015_kc_transition": "ASSISTments 2015 KC, transition", "assist2017_item": "ASSISTments 2017 item, co-practice",
         "assist2017_item_transition": "ASSISTments 2017 item, transition", "assist2017_kc": "ASSISTments 2017 KC, co-practice",
         "assist2017_kc_transition": "ASSISTments 2017 KC, transition", "bridge2006_copractice": "Bridge to Algebra, co-practice",
         "bridge2006_transition": "Bridge to Algebra, transition", "ednet_copractice": "EdNet, co-practice",
         "ednet_transition": "EdNet, transition", "eedi_copractice": "Eedi, co-practice", "eedi_transition": "Eedi, transition",
         "junyi_copractice": "Junyi, co-practice", "junyi_transition": "Junyi, transition",
         "mooccubex_cs": "MOOCCubeX CS, assessed concepts", "mooccubex_cs_full": "MOOCCubeX CS, full"}


def bh(p):
    p = np.asarray(p, float); n = p.size; o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def nulls():
    R = {}
    for f in glob.glob("results/v21/nulls/*.json"):
        r = json.load(open(f)); R[(r["graph"], r["null"])] = r
    return R


def main(out):
    R = nulls()
    L = ["# S14 Analyses added for the IPM manuscript (release 7.0.0)", "",
         "Scripts `scripts/v21_nulls.py`, `scripts/v21_hybrid.py`, `scripts/v21_ablation.py`; results in `results/v21/`. "
         "Table S14a repeats, for reference, the full value-of-grades decomposition that the main text summarises in Sections 5.2 to 5.4 (release 5.0.0 to 6.1.0 results; no number changes).", ""]
    # S14a: decomposition (copied from the KBS main text, Table 3)
    L += ["## S14.1 The value of grades on the real graphs with a criterion", "",
          "**Table S14a** Value of grades (3) on the real graphs with a criterion. Edge and path: Spearman ρ with the Junyi crowd prerequisite score on 1,954 annotated pairs (a pair outside the graph scores 0), two-way cluster-bootstrap 95% intervals over exercises (500 resamples), null draws fixed (20 per null); PPI5k: ρ with the confidence of 6,642 held-out pairs (five draws per null). Partition: ARI with the grouping, best of three Leiden seeds, ten draws per null, seeds 0–2; then the median of V over six disjoint seed triples with its range (Table S4e for V_res per triple). Source: `results/v15/value_paths.json`, `results/v16/junyi_pruning_value.json`, `results/v18/`, `results/v20/`.", "",
          "| Graph | Level | 𝒮 support | 𝒮 graded | V_marg | V_str | V_res | V (total) |", "|---|---|---|---|---|---|---|---|",
          "| Junyi transition (τ_E = 0.2, default) | edge | 0.364 | 0.365 | −0.001 [−0.002, −0.000] | +0.000 [−0.003, 0.003] | +0.002 [−0.001, 0.005] | +0.001 [−0.003, 0.005] |",
          "| Junyi transition (τ_E = 0.2, default) | path | 0.425 | 0.426 | −0.004 [−0.006, −0.002] | −0.001 [−0.007, 0.005] | +0.005 [0.001, 0.011] | +0.001 [−0.006, 0.008] |",
          "| Junyi transition, unpruned (τ_E = 0) | edge | 0.404 | 0.461 | −0.018 [−0.025, −0.012] | +0.002 [−0.019, 0.021] | +0.073 [0.051, 0.096] | +0.057 [0.033, 0.080] |",
          "| Junyi transition, unpruned (τ_E = 0) | path | 0.458 | 0.606 | −0.206 [−0.251, −0.162] | +0.101 [0.032, 0.170] | +0.252 [0.198, 0.304] | +0.147 [0.089, 0.202] |",
          "| Junyi transition, τ_E = 0.05 | edge | 0.416 | 0.432 | −0.005 [−0.008, −0.002] | +0.006 [0.002, 0.012] | +0.015 [0.007, 0.024] | +0.016 [0.008, 0.026] |",
          "| Junyi transition, τ_E = 0.05 | path | 0.567 | 0.596 | −0.046 [−0.058, −0.034] | +0.036 [0.017, 0.054] | +0.039 [0.017, 0.064] | +0.030 [0.005, 0.058] |",
          "| Junyi transition: best crisp (hop, τ_E = 0.05) vs best graded (product, τ_E = 0) | path | 0.567 | 0.606 | | | | +0.039 [0.010, 0.074]; cross-fitted +0.042 (+0.000 to +0.091) |",
          "| Junyi co-practice | edge | 0.260 | 0.310 | −0.167 [−0.197, −0.127] | −0.033 [−0.066, 0.004] | +0.250 [0.181, 0.326] | +0.050 [−0.021, 0.133] |",
          "| Junyi co-practice | path | 0.263 | 0.294 | −0.206 [−0.258, −0.153] | −0.048 [−0.097, 0.001] | +0.286 [0.211, 0.365] | +0.031 [−0.053, 0.123] |",
          "| PPI5k | path | 0.160 | 0.695 | −0.089 | +0.369 | +0.255 | +0.535 |",
          "| CN15k | path | −0.042 | 0.006 | −0.089 | +0.043 | +0.094 | +0.048 |",
          "| Junyi transition | partition | 0.576 | 0.685 | +0.007 | +0.021 | +0.081 | +0.109; median +0.036 [+0.002, +0.109] |",
          "| EdNet co-practice | partition | 0.181 | 0.467 | −0.027 | +0.027 | +0.286 | +0.286; median +0.253 [+0.109, +0.286] |",
          "| Other 8 graphs with a grouping, median [range] | partition | 0.428 | 0.428 | −0.002 [−0.030, +0.007] | 0.000 [−0.071, +0.010] | −0.003 [−0.017, +0.004] | −0.001 [−0.085, 0.000] |", ""]
    # S14b nulls
    rows, ps = [], {"swap": [], "stub": []}
    for g in GRAPHS:
        for nl in ("swap", "stub"):
            if (g, nl) in R:
                ps[nl].append(R[(g, nl)]["p"])
    q = {nl: dict(zip([g for g in GRAPHS if (g, nl) in R], bh(ps[nl]) if ps[nl] else [])) for nl in ps}
    L += ["## S14.2 Is the partition structure at all? Topology nulls with 999 draws", "",
          "**Table S14b** Best Q_F of three Leiden seeds (γ = 1) on each educational graph against two topology nulls, memberships permuted over the new links in both. Swap: directed double-edge swaps (10 m attempts), simple graph, every in- and out-degree kept. Stub: stub-matching configuration model, same degree sequences, self-loops and multiple links allowed. Null: mean [2.5, 97.5 percentiles]; z = (observed − null mean)/null SD; p = (1 + #{null ≥ observed})/(1 + draws); q: Benjamini–Hochberg over the graphs. Draws: 999, except Junyi co-practice (299). Script `scripts/v21_nulls.py`.", "",
          "| Graph | Links | Q_F observed | Swap null | z | p (q) | Stub null | z | p (q) |", "|---|---|---|---|---|---|---|---|---|"]
    for g in GRAPHS:
        a, b = R.get((g, "swap")), R.get((g, "stub"))
        if a is None and b is None:
            continue
        def cell(r, nl):
            if r is None:
                return "–", "–", "–"
            return (f"{r['null_mean']:.4f} [{r['null_q025']:.4f}, {r['null_q975']:.4f}]", f"{r['z']:.1f}" if r['z'] is not None else "–",
                    f"{r['p']:.3f} ({q[nl][g]:.3f})" + ("" if r["draws"] == 999 else f", {r['draws']} draws"))
        r0 = a or b
        L.append(f"| {LABEL[g]} | {r0['m']:,} | {r0['Q_F_obs']:.4f} | " + " | ".join(cell(a, "swap")) + " | " + " | ".join(cell(b, "stub")) + " |")
    L.append("")
    # S14c hybrid
    H = json.load(open("results/v21/hybrid.json"))
    L += ["## S14.3 Hybrid weakest-link/average path scores", "",
          "**Table S14c** Spearman ρ with the crowd prerequisite score on the fixed 1,954 pairs against the blend weight β. Path-level: β·min + (1 − β)·OWA of the strengths along the best product path, OWA as the mean (orness 0.5) or with weights rising towards the smallest strength (orness 0.25); score-level: β·max-min + (1 − β)·product best-path score. β = 1 is the weakest link of the product path (path-level) or max-min (score-level). Script `scripts/v21_hybrid.py`.", "",
          "| Graph | Family | " + " | ".join(f"β = {b}" for b in ("0", "0.2", "0.4", "0.6", "0.8", "1")) + " |", "|---|---|" + "---|" * 6]
    names = {"path_mean": "path-level, OWA mean", "path_owa025": "path-level, OWA orness 0.25", "score": "score-level"}
    for g, r in H.items():
        for f in ("path_mean", "path_owa025", "score"):
            c = r[f]["rho_by_beta"]
            L.append(f"| {r['label'].replace('tau_E', 'τ_E')} | {names[f]} | " + " | ".join(f"{c[k]:.3f}" for k in ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0")) + " |")
    L.append("")
    # S14d ablation
    A = json.load(open("results/v21/ablation.json"))
    L += ["## S14.4 Ablation of the two constructions on the Junyi criterion", "",
          f"**Table S14d** Transition construction rebuilt from the Junyi log ({A['log']['learners']:,} learners, {A['log']['interactions']:,} attempts after preprocessing) for every minimum support, membership and pruning threshold. Links; reached: share of the 1,954 annotated pairs with a path; ρ: Spearman correlation with the crowd score of the direct link, hop distance and product best-path score (pairs outside the graph score 0); nDCG@3 of prerequisite recommendation on {A['n_targets']} targets ranked by hop distance and by the product score (full sample, 20 random tie-breaking draws). The row support 20, min, τ_E = 0.2 is the default graph and reproduces Tables 3 and 8a of the main text. Script `scripts/v21_ablation.py`.", "",
          "| Support | Membership | τ_E | Links | Reached | ρ direct | ρ hop | ρ product | nDCG@3 hop | nDCG@3 product |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in A["transition"].items():
        s, c, t = k.split("|")
        L.append(f"| {s[2:]} | {c} | {t[4:]} | {v['edges']:,} | {v['reached']:.3f} | {v['rho_direct']:.3f} | {v['rho_hop']:.3f} | {v['rho_product']:.3f} | {v['ndcg3_hop']:.3f} | {v['ndcg3_product']:.3f} |")
    L += ["", "**Table S14e** Co-practice construction on Junyi with the aggregation of the precedence share and the mastery gain replaced (links and topology unchanged: 191,962 links, every pair reached).", "",
          "| Aggregation | ρ direct | ρ hop | ρ product | nDCG@3 hop | nDCG@3 product |", "|---|---|---|---|---|---|"]
    for k, v in A["copractice"].items():
        L.append(f"| {k} | {v['rho_direct']:.3f} | {v['rho_hop']:.3f} | {v['rho_product']:.3f} | {v['ndcg3_hop']:.3f} | {v['ndcg3_product']:.3f} |")
    open(out, "w").write("\n".join(L) + "\n")
    # summary
    for nl in ("swap", "stub"):
        rs = [R[(g, nl)] for g in GRAPHS if (g, nl) in R]
        print(nl, len(rs), "graphs; max q", max(q[nl].values()) if q[nl] else None,
              "; z range", min(r["z"] for r in rs), max(r["z"] for r in rs),
              "; dQ range", min(r["delta_Q"] for r in rs), max(r["delta_Q"] for r in rs),
              "; p>0.05:", [r["graph"] for r in rs if r["p"] > 0.05], "; q>0.05:", [g for g, v in q[nl].items() if v > 0.05])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/v21/S14.md")
