#!/usr/bin/env python3
"""Release 23.0.0. Summarises results/v35/sim into results/v35/sim_summary.json (outcomes 1-5 of
docs/v35_analysis_plan.md) and results/v35/real.json into results/v35/real_summary.json."""
import glob, json, collections, os
import numpy as np
from scipy.stats import beta as Bd, spearmanr

RULES = ["default", "reach_beta95", "stage1", "argmax", "cert_stepdown", "stepm", "two_stage"]


def cp(k, n):
    return [0.0 if k == 0 else float(Bd.ppf(0.025, k, n - k + 1)), 1.0 if k == n else float(Bd.ppf(0.975, k + 1, n - k))]


def sim():
    acc = collections.defaultdict(lambda: collections.defaultdict(list)); extra = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in sorted(glob.glob("results/v35/sim/*.json")):
        r = json.load(open(f)); cell = f"{r['condition']}|{r['N']}"
        for con, c in r["constructions"].items():
            if "folds" not in c:
                continue
            Qt = c["Qtrue"]; best = max(Qt.values()); comp = c["truth_components"]; names = list(Qt)
            qp = np.array([c["Qpop"][n] for n in names]); qt = np.array([Qt[n] for n in names])
            e = extra[cell]
            e["align_rho"].append(float(spearmanr(qp, qt).statistic)); e["align_same"].append(int(qp.argmax() == qt.argmax()))
            e["opt_tau"].append(float(c["best_true"].split("|")[0])); e["opt_score"].append(c["best_true"].split("|")[1])
            e["opt_tau_" + con].append(float(c["best_true"].split("|")[0]))
            for k, fo in enumerate(c["folds"]):
                other = c["folds"][1 - k]["coverage"]["coverage"]
                ts = fo["coverage"]["tau_star"]["0.95"]
                e["stage1_check_below"].append(int(other[str(ts)] < 0.95))
                e["tau_star"].append(ts); e["tau_beta"].append(fo["tau_beta95"])
                for dn in ("graded", "crisp"):
                    e["viol_exceed"].append(fo["violations"][dn]["exceed"]); e["viol_fp"].append(fo["violations"][dn]["false_positive"])
                    dv = "0.0|product" if dn == "graded" else "0.2|hop"
                    for m in RULES:
                        if m == "default":
                            ch, sw, g = dv, False, 0.0
                            x = {"gain_true": 0.0, "gain_pop": 0.0, "gain_same": 0.0}
                        else:
                            x = fo["selectors"][f"{dn}|{m}"]; ch, sw, g = x["choice"], x["switched"], x["gain_true"]
                        row = {"sw": sw, "g": g, "regret": best - Qt[ch], "gs": x["gain_same"], "gp": x["gain_pop"],
                               "dcov": (comp[ch]["cov_anc"] or 0) - (comp[dv]["cov_anc"] or 0),
                               "dord": ((comp[ch]["order_common"] or 0) - (comp[dv]["order_common"] or 0)),
                               "dprec": (comp[ch]["prec"] or 0) - (comp[dv]["prec"] or 0), "dreach": comp[ch]["reach_share"] - comp[dv]["reach_share"], "con": con}
                        if m == "two_stage":
                            st = x["stage2"]; row["s2_switch"] = ch != st["anchor"]; row["s2_gain_order"] = x["gain_order_pop_vs_anchor"]
                        acc[cell][m].append(row)
    out = {}
    for cell, rules in sorted(acc.items()):
        o = {}
        for m, rows in rules.items():
            n = len(rows); sw = sum(r["sw"] for r in rows); hb = sum(r["sw"] and r["g"] <= 0 for r in rows)
            o[m] = {"n": n, "switches": sw, "not_better_true": hb, "not_better_true_ci": cp(hb, n),
                    "truly_better": sum(r["sw"] and r["g"] > 0 for r in rows),
                    "not_better_same": sum(r["sw"] and r["gs"] <= 0 for r in rows), "not_better_pop": sum(r["sw"] and r["gp"] <= 0 for r in rows),
                    "gain_true": float(np.mean([r["g"] for r in rows])), "regret": float(np.mean([r["regret"] for r in rows])),
                    "dcov": float(np.mean([r["dcov"] for r in rows])), "dord": float(np.mean([r["dord"] for r in rows])),
                    "dprec": float(np.mean([r["dprec"] for r in rows])), "dreach": float(np.mean([r["dreach"] for r in rows])),
                    "by_con": {cn: {"gain_true": float(np.mean([r["g"] for r in rows if r["con"] == cn])),
                                    "regret": float(np.mean([r["regret"] for r in rows if r["con"] == cn]))}
                               for cn in ("transition", "copractice") if any(r["con"] == cn for r in rows)}}
            if m == "two_stage":
                s2 = [r for r in rows if r["s2_switch"]]
                o[m]["stage2_switches"] = len(s2); o[m]["stage2_not_better_order"] = sum(r["s2_gain_order"] <= 0 for r in s2)
        e = extra[cell]
        o["_cell"] = {"align_rho_median": float(np.median(e["align_rho"])), "align_same": int(sum(e["align_same"])), "graphs": len(e["align_same"]),
                      "opt_tau": dict(collections.Counter(map(str, e["opt_tau"]))), "opt_tau_transition": dict(collections.Counter(map(str, e["opt_tau_transition"]))),
                      "opt_tau_copractice": dict(collections.Counter(map(str, e["opt_tau_copractice"]))), "opt_score": dict(collections.Counter(e["opt_score"])),
                      "stage1_check_below": int(sum(e["stage1_check_below"])), "folds": len(e["stage1_check_below"]),
                      "tau_star": dict(collections.Counter(map(str, e["tau_star"]))), "tau_beta": dict(collections.Counter(map(str, e["tau_beta"]))),
                      "viol_exceed_mean": float(np.mean(e["viol_exceed"])), "viol_fp_total": int(sum(e["viol_fp"])), "viol_selections": len(e["viol_fp"])}
        out[cell] = o
    json.dump(out, open("results/v35/sim_summary.json", "w"), indent=1)
    for cell, o in out.items():
        c = o["_cell"]
        print(f"== {cell} graphs {c['graphs']} align {c['align_rho_median']:.2f} same {c['align_same']} opt_tr {c['opt_tau_transition']} opt_co {c['opt_tau_copractice']} tau* {c['tau_star']} tau_b {c['tau_beta']} s1chk {c['stage1_check_below']}/{c['folds']} viol {c['viol_exceed_mean']:.2f} fp {c['viol_fp_total']}")
        for m in RULES:
            x = o[m]; s2 = f" s2 {x['stage2_switches']}/{x['stage2_not_better_order']}" if m == "two_stage" else ""
            print(f"   {m:14s} n {x['n']} sw {x['switches']:3d} nbT {x['not_better_true']:3d} nbS {x['not_better_same']:3d} g {x['gain_true']:+.3f} reg {x['regret']:.3f} dcov {x['dcov']:+.3f} dord {x['dord']:+.3f} dprec {x['dprec']:+.3f} dreach {x['dreach']:+.3f} tr {x['by_con'].get('transition',{}).get('gain_true',0):+.3f} co {x['by_con'].get('copractice',{}).get('gain_true',0):+.3f}{s2}")


def real():
    if not os.path.exists("results/v35/real.json"):
        return
    R = json.load(open("results/v35/real.json")); out = {}
    for tag, r in R.items():
        if r.get("insufficient"):
            out[tag] = {"insufficient": True}; continue
        o = {"halves": []}
        for h in r["halves"]:
            o["halves"].append({"tau_star": h["coverage"]["tau_star"], "tau_beta95": h["tau_beta95"],
                                "selectors": {k: {kk: v[kk] for kk in ("choice", "eval_gain", "crowd_gain") if kk in v} for k, v in h["selectors"].items()}})
        if "tau_crowd95" in r:
            o["tau_crowd95"] = r["tau_crowd95"]; o["crowd_q_best"] = max(r["crowd_q"], key=r["crowd_q"].get)
        out[tag] = o
    json.dump(out, open("results/v35/real_summary.json", "w"), indent=1)


if __name__ == "__main__":
    sim(); real()
