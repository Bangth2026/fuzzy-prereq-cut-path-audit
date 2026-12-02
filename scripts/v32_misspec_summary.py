#!/usr/bin/env python3
"""Release 20.0.0 (docs/v32_analysis_log.md, item B). Summary of results/v32/misspec/*.json by condition and number of
learners, with two-sided 95% Clopper-Pearson intervals for every count of selections.

Per selector: switches, switches not better on the criterion (selection pairs; all pairs), switches not better on the
true score, power on the true score. Variants of Algorithm 2: agreement with Algorithm 2.
Diagnostics (computable without the truth):
  placebo (G6)  the switch is flagged when the chosen candidate correlates with beta of the reversed pairs at least as
                much as with beta of the pairs, on the evaluation half (same pairs);
  narrow (G5)   the switch is flagged when the same selector, run with the narrow comparison group, makes a different
                choice (or the narrow beta is defined on fewer than 50 pairs).
A switch "survives" when neither diagnostic flags it. Fold-level rates: share of folds in which the placebo fails for
the argmax candidate, and share of selections in which StepM's broad and narrow choices differ.
Writes results/v32/misspec_summary.json."""
from __future__ import annotations
import glob, json
import numpy as np
from scipy.stats import beta as betad

SEL = ["argmax", "stability", "one_se", "cert_bonf", "cert_stepdown", "stepm", "cert_bonf_k1", "cert_bonf_b4k", "cert_bonf_pct"]
CERT = ["cert_bonf", "cert_stepdown", "stepm"]
COND = ["none", "topic", "skip_mild", "skip", "curriculum"]
DEF = {"graded": "0.0|product", "crisp": "0.2|hop"}


def cp(k, n):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else betad.ppf(0.025, k, n - k + 1); hi = 1.0 if k == n else betad.ppf(0.975, k + 1, n - k)
    return [float(lo), float(hi)]


def main():
    out = {}
    for cond in COND:
        for N in (3000, 10000):
            files = sorted(glob.glob(f"results/v32/misspec/{cond}_N{N}_seed*.json"))
            if not files:
                continue
            rows = []; vb = []; folds = []
            for f in files:
                w = json.load(open(f))
                for con, c in w["constructions"].items():
                    if "folds" not in c:
                        continue
                    vb.append(c["beta_truth_spearman"])
                    for fold in c["folds"]:
                        am = fold["selectors"]["graded|argmax"]["choice"]
                        folds.append({"placebo_fail_argmax": fold["placebo_reversed"][am] >= fold["placebo_forward"][am]})
                        for dn, dv in DEF.items():
                            for m in SEL:
                                s = fold["selectors"][f"{dn}|{m}"]
                                r = {"default": dn, "sel": m, **{k: s[k] for k in ("choice", "switched", "gain_same", "gain_pop", "gain_true")}}
                                if m in CERT:
                                    nc = fold["narrow"].get(f"{dn}|{m}")
                                    r["g5_flag"] = (nc is None) or (nc != s["choice"])
                                    r["g6_flag"] = fold["placebo_reversed"][s["choice"]] >= fold["placebo_forward"][s["choice"]]
                                    r["narrow_differs"] = (nc is not None) and (nc != s["choice"])
                                rows.append(r)
            n = len([r for r in rows if r["sel"] == "argmax"])
            rec = {"worlds": len(files), "selections": n, "folds": len(folds),
                   "beta_truth_spearman": [float(np.min(vb)), float(np.median(vb)), float(np.max(vb))],
                   "placebo_fail_argmax_folds": int(sum(x["placebo_fail_argmax"] for x in folds)), "selectors": {}}
            for m in SEL:
                r = [x for x in rows if x["sel"] == m]; sw = [x for x in r if x["switched"]]
                hs = sum(x["gain_same"] <= 0 for x in sw); hp = sum(x["gain_pop"] <= 0 for x in sw); ht = sum(x["gain_true"] <= 0 for x in sw)
                d = {"switches": len(sw), "switches_ci": cp(len(sw), n), "harm_same": hs, "harm_same_ci": cp(hs, n),
                     "harm_pop": hp, "harm_pop_ci": cp(hp, n), "harm_true": ht, "harm_true_ci": cp(ht, n),
                     "power_true": (len(sw) - ht) / n, "power_true_ci": cp(len(sw) - ht, n),
                     "mean_gain_true": float(np.mean([x["gain_true"] for x in r]))}
                if m in CERT:
                    surv = [x for x in sw if not x["g5_flag"] and not x["g6_flag"]]
                    d.update({"flag_g5": sum(x["g5_flag"] for x in sw), "flag_g6": sum(x["g6_flag"] for x in sw),
                              "flag_g5_among_true_harm": sum(x["g5_flag"] for x in sw if x["gain_true"] <= 0),
                              "flag_g6_among_true_harm": sum(x["g6_flag"] for x in sw if x["gain_true"] <= 0),
                              "survive": len(surv), "survive_true_harm": sum(x["gain_true"] <= 0 for x in surv),
                              "narrow_differs_all_selections": sum(x["narrow_differs"] for x in r)})
                rec["selectors"][m] = d
            a2 = [x for x in rows if x["sel"] == "cert_bonf"]
            for m in ("cert_bonf_k1", "cert_bonf_b4k", "cert_bonf_pct"):
                v = [x for x in rows if x["sel"] == m]
                rec["selectors"][m]["same_choice_as_alg2"] = sum(p["choice"] == q["choice"] for p, q in zip(a2, v))
            out[f"{cond}|{N}"] = rec
    json.dump(out, open("results/v32/misspec_summary.json", "w"), indent=1)
    for k, rec in out.items():
        print(k, rec["worlds"], rec["selections"], "beta~truth", [round(x, 3) for x in rec["beta_truth_spearman"]],
              "placebo fails (argmax) in", rec["placebo_fail_argmax_folds"], "of", rec["folds"], "folds")
        for m in SEL:
            d = rec["selectors"][m]
            extra = (f" G5 {d['flag_g5']} G6 {d['flag_g6']} | true-harm flagged G5 {d['flag_g5_among_true_harm']} G6 {d['flag_g6_among_true_harm']} | survive {d['survive']} (true harm {d['survive_true_harm']}) narrow-differs {d['narrow_differs_all_selections']}"
                     if "flag_g5" in d else "") + (f" same_as_alg2 {d['same_choice_as_alg2']}" if "same_choice_as_alg2" in d else "")
            print(f"   {m:14s} sw {d['switches']:3d} harm_same {d['harm_same']:2d} harm_pop {d['harm_pop']:2d} harm_true {d['harm_true']:3d} power {d['power_true']:.2f}{extra}")


if __name__ == "__main__":
    main()
