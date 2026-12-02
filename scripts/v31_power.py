#!/usr/bin/env python3
"""Release 19.0.0 (docs/v31_analysis_log.md, item A). Tabulation of the existing coverage study
(results/v24/coverage, 60 worlds x 2 constructions x 2 folds x 2 defaults; learner-and-concept bootstrap).
No new simulation: every number below is read from the per-world files written by scripts/v24_coverage.py.

For every selection the file stores, for each of the 40 candidates, the population quality on all pairs (Qpop),
the true quality (Qtrue) and, for the chosen candidate, its gain over the default on the same pairs (gain_same),
on all pairs (gain_pop) and on the true score (gain_true).

Outputs (results/v31/power.json):
  * power: share of selections in which the selector switches to a candidate that is better than the default,
    on the true score (gain_true > 0) and on the criterion, all-pairs version (gain_pop > 0), by number of learners;
  * true-positive share: among switches, the share that improve the true score;
  * power by the attainable true gain g* = max_r Qtrue(r) - Qtrue(d), binned;
  * harm on the all-pairs estimand (gain_pop <= 0) next to the same-pairs estimand of Table 3;
  * clustering of per-candidate violations: share of selections with any violated bound, and whether any of the
    violated bounds belonged to a non-improving candidate (false_certification_same)."""
from __future__ import annotations
import glob, json, os
import numpy as np
from scipy.stats import beta as betad

SRC = "results/v24/coverage"
OUT = "results/v31/power.json"
SEL = ["argmax", "stability", "one_se", "sign_holm", "cert_bonf", "cert_stepdown", "stepm"]
DEF = {"graded": "0.0|product", "crisp": "0.2|hop"}
BINS = [(-1, 0.0), (0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 9)]


def cp(k, n):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else betad.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else betad.ppf(0.975, k + 1, n - k)
    return [float(lo), float(hi)]


def rows():
    for f in sorted(glob.glob(f"{SRC}/*.json")):
        w = json.load(open(f))
        for con, c in w["constructions"].items():
            if "folds" not in c:
                continue
            for k, fold in enumerate(c["folds"]):
                for dn, dv in DEF.items():
                    gstar_true = max(c["Qtrue"].values()) - c["Qtrue"][dv]
                    gstar_pop = max(c["Qpop"].values()) - c["Qpop"][dv]
                    key = f"learner_concept|{dn}"
                    fc = fold["false_certification_same"][key]
                    for m in SEL:
                        s = fold["selectors"][f"learner_concept|{dn}|{m}"]
                        yield {"world": w["world"], "N": w["N"], "con": con, "fold": k, "default": dn, "sel": m,
                               "switched": s["switched"], "gt": s["gain_true"], "gp": s["gain_pop"], "gs": s["gain_same"],
                               "gstar_true": gstar_true, "gstar_pop": gstar_pop,
                               "viol_same": fold["per_candidate_violation_same"][key],
                               "viol_pop": fold["per_candidate_violation"][key],
                               "false_cert_same": fc["certified"], "false_cert_pop": fold["false_certification"][key]["certified"]}


def main():
    R = list(rows())
    out = {"n_rows": len(R), "by_N": {}, "by_gstar": {}, "violations": {}}
    for N in (1000, 3000, 10000):
        out["by_N"][N] = {}
        for m in SEL:
            r = [x for x in R if x["N"] == N and x["sel"] == m]
            n = len(r); sw = [x for x in r if x["switched"]]
            tp_true = sum(x["gt"] > 0 for x in sw); tp_pop = sum(x["gp"] > 0 for x in sw); tp_same = sum(x["gs"] > 0 for x in sw)
            harm_pop = sum(x["gp"] <= 0 for x in sw)
            can_true = sum(x["gstar_true"] > 0 for x in r)
            out["by_N"][N][m] = {
                "selections": n, "switches": len(sw),
                "power_true": tp_true / n, "power_true_ci": cp(tp_true, n), "tp_true": tp_true,
                "power_criterion_allpairs": tp_pop / n, "tp_criterion_allpairs": tp_pop,
                "tp_criterion_samepairs": tp_same,
                "true_positive_share_of_switches": (tp_true / len(sw)) if sw else None,
                "selections_with_true_improvement_available": can_true,
                "power_true_given_available": tp_true / can_true if can_true else None,
                "harm_allpairs": harm_pop, "harm_allpairs_ci": cp(harm_pop, n),
                "mean_gain_true": float(np.mean([x["gt"] for x in r])),
            }
    for N in (1000, 3000, 10000):
        out["by_gstar"][N] = {}
        for lo, hi in BINS:
            lab = f"({lo},{hi}]" if lo >= 0 else "<=0"
            out["by_gstar"][N][lab] = {}
            for m in SEL:
                r = [x for x in R if x["N"] == N and x["sel"] == m and lo < x["gstar_true"] <= hi]
                tp = sum(x["switched"] and x["gt"] > 0 for x in r)
                out["by_gstar"][N][lab][m] = {"selections": len(r), "true_improving_switches": tp,
                                             "power": tp / len(r) if r else None, "ci": cp(tp, len(r))}
    out["by_gstar_criterion"] = {}
    for N in (1000, 3000, 10000):
        out["by_gstar_criterion"][N] = {}
        for lo, hi in BINS:
            lab = f"({lo},{hi}]" if lo >= 0 else "<=0"
            out["by_gstar_criterion"][N][lab] = {}
            for m in SEL:
                r = [x for x in R if x["N"] == N and x["sel"] == m and lo < x["gstar_pop"] <= hi]
                tp = sum(x["switched"] and x["gp"] > 0 for x in r)
                out["by_gstar_criterion"][N][lab][m] = {"selections": len(r), "criterion_improving_switches": tp,
                                                       "power": tp / len(r) if r else None, "ci": cp(tp, len(r))}
    for N in (1000, 3000, 10000):
        r = [x for x in R if x["N"] == N and x["sel"] == "argmax"]   # one row per selection
        anyv = [x for x in r if x["viol_same"] > 0]
        out["violations"][N] = {
            "selections": len(r), "with_any_violated_bound_same": len(anyv),
            "max_violated_share_same": max([x["viol_same"] for x in r] + [0]),
            "selections_with_a_positive_bound_on_a_non_improving_candidate_same": sum(x["false_cert_same"] > 0 for x in r),
            "with_any_violated_bound_allpairs": sum(x["viol_pop"] > 0 for x in r),
            "selections_with_a_positive_bound_on_a_non_improving_candidate_allpairs": sum(x["false_cert_pop"] > 0 for x in r),
            "positive_bounds_on_non_improving_candidates_allpairs": sum(x["false_cert_pop"] for x in r),
        }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    for N in (1000, 3000, 10000):
        print(N)
        for m in SEL:
            d = out["by_N"][N][m]
            print(f"  {m:14s} sw {d['switches']:3d}/{d['selections']} tp_true {d['tp_true']:3d} power_true {d['power_true']:.3f} "
                  f"tp/sw {d['true_positive_share_of_switches'] if d['true_positive_share_of_switches'] is None else round(d['true_positive_share_of_switches'],3)} "
                  f"avail {d['selections_with_true_improvement_available']} harm_all {d['harm_allpairs']} tp_crit_all {d['tp_criterion_allpairs']} tp_same {d['tp_criterion_samepairs']}")
    for N in (1000, 3000, 10000):
        print(N, {lab: {m: (v[m]['true_improving_switches'], v[m]['selections']) for m in ('argmax', 'cert_stepdown', 'stepm')} for lab, v in out["by_gstar"][N].items()})
    for N in (1000, 3000, 10000):
        print("crit", N, {lab: {m: (v[m]['criterion_improving_switches'], v[m]['selections']) for m in ('argmax', 'cert_bonf', 'cert_stepdown', 'stepm')} for lab, v in out["by_gstar_criterion"][N].items()})
    print(json.dumps(out["violations"], indent=1))


if __name__ == "__main__":
    main()
