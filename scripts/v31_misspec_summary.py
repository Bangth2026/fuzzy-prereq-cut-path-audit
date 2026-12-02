#!/usr/bin/env python3
"""Release 19.0.0 (docs/v31_analysis_log.md, item B). Summary of results/v31/misspec/*.json by condition:
validity of population beta (Spearman with the true score over all pairs), and per selector the switches, switches
not better on the criterion (same pairs and all pairs), switches not better on the true score, power on the true score
and mean true gain; the extra Bonferroni variants (alpha/(K-1), B = 4,000, percentile bound) are compared with
Algorithm 2 choice by choice. Writes results/v31/misspec_summary.json."""
from __future__ import annotations
import glob, json
import numpy as np
from scipy.stats import beta as betad

SEL = ["argmax", "stability", "one_se", "cert_bonf", "cert_stepdown", "stepm", "cert_bonf_k1", "cert_bonf_b4k", "cert_bonf_pct"]
COND = ["none", "topic", "skip_mild", "skip", "curriculum"]


def cp(k, n):
    lo = 0.0 if k == 0 else betad.ppf(0.025, k, n - k + 1); hi = 1.0 if k == n else betad.ppf(0.975, k + 1, n - k)
    return [float(lo), float(hi)]


def main():
    out = {}
    for cond in COND:
        files = sorted(glob.glob(f"results/v31/misspec/{cond}_N10000_seed*.json"))
        if not files:
            continue
        rows = []; vb = []
        for f in files:
            w = json.load(open(f))
            for con, c in w["constructions"].items():
                if "folds" not in c:
                    continue
                vb.append(c["beta_truth_spearman"])
                for fold in c["folds"]:
                    for dn in ("graded", "crisp"):
                        for m in SEL:
                            s = fold["selectors"][f"{dn}|{m}"]
                            rows.append({"con": con, "default": dn, "sel": m, "choice": s["choice"], **{k: s[k] for k in ("switched", "gain_same", "gain_pop", "gain_true")}})
        n = len([r for r in rows if r["sel"] == "argmax"])
        rec = {"worlds": len(files), "selections": n, "beta_truth_spearman": [float(np.min(vb)), float(np.median(vb)), float(np.max(vb))], "selectors": {}}
        for m in SEL:
            r = [x for x in rows if x["sel"] == m]; sw = [x for x in r if x["switched"]]
            hs = sum(x["gain_same"] <= 0 for x in sw); hp = sum(x["gain_pop"] <= 0 for x in sw); ht = sum(x["gain_true"] <= 0 for x in sw)
            rec["selectors"][m] = {"switches": len(sw), "harm_same": hs, "harm_same_ci": cp(hs, n), "harm_pop": hp, "harm_true": ht,
                                   "harm_true_ci": cp(ht, n), "power_true": (len(sw) - ht) / n, "mean_gain_true": float(np.mean([x["gain_true"] for x in r]))}
        a2 = [x for x in rows if x["sel"] == "cert_bonf"]
        for m in ("cert_bonf_k1", "cert_bonf_b4k", "cert_bonf_pct"):
            v = [x for x in rows if x["sel"] == m]
            rec["selectors"][m]["same_choice_as_alg2"] = sum(p["choice"] == q["choice"] for p, q in zip(a2, v))
        out[cond] = rec
    json.dump(out, open("results/v31/misspec_summary.json", "w"), indent=1)
    for cond, rec in out.items():
        print(cond, rec["worlds"], rec["selections"], "beta~truth", [round(x, 3) for x in rec["beta_truth_spearman"]])
        for m, d in rec["selectors"].items():
            print(f"   {m:14s} sw {d['switches']:3d} harm_same {d['harm_same']:3d} harm_pop {d['harm_pop']:3d} harm_true {d['harm_true']:3d} power_true {d['power_true']:.2f} gain_true {d['mean_gain_true']:+.3f}"
                  + (f" same_as_alg2 {d['same_choice_as_alg2']}" if "same_choice_as_alg2" in d else ""))


if __name__ == "__main__":
    main()
