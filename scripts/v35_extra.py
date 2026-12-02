#!/usr/bin/env python3
"""Release 23.0.0. Extra summaries of results/v35/sim: (a) how much of the true quality over the 64 candidates is
coverage (Spearman over candidates of Q_true with the share of pairs reached and with the coverage of ancestor pairs;
of Q_true with the order on the common support); (b) StepM power against the largest available criterion gain (all
pairs) by number of learners, for the reference condition. Writes results/v35/sim_extra.json."""
import glob, json, collections
import numpy as np
from scipy.stats import spearmanr
acc = collections.defaultdict(lambda: collections.defaultdict(list)); pw = collections.defaultdict(list)
for f in sorted(glob.glob("results/v35/sim/*.json")):
    r = json.load(open(f)); cell = f"{r['condition']}|{r['N']}"
    for con, c in r["constructions"].items():
        if "folds" not in c:
            continue
        comp = c["truth_components"]; n = list(comp)
        q = np.array([comp[x]["Q"] for x in n]); rs = np.array([comp[x]["reach_share"] for x in n])
        ca = np.array([comp[x]["cov_anc"] if comp[x]["cov_anc"] is not None else np.nan for x in n])
        oc = np.array([comp[x]["order_common"] if comp[x]["order_common"] is not None else np.nan for x in n])
        ok = np.isfinite(oc)
        acc[(cell, con)]["Q_vs_reach"].append(spearmanr(q, rs).statistic)
        acc[(cell, con)]["Q_vs_covanc"].append(spearmanr(q[np.isfinite(ca)], ca[np.isfinite(ca)]).statistic)
        acc[(cell, con)]["Q_vs_order_common"].append(spearmanr(q[ok], oc[ok]).statistic if ok.sum() > 3 else np.nan)
        if r["condition"] == "none":
            for fo in c["folds"]:
                for dn, dv in (("graded", "0.0|product"), ("crisp", "0.2|hop")):
                    gmax = max(c["Qpop"].values()) - c["Qpop"][dv]; x = fo["selectors"][f"{dn}|stepm"]
                    pw[r["N"]].append((gmax, x["switched"] and x["gain_pop"] > 0))
out = {"decomposition": {f"{k[0]}|{k[1]}": {m: float(np.nanmedian(v)) for m, v in d.items()} for k, d in sorted(acc.items())}, "power": {}}
for N, v in sorted(pw.items()):
    a = np.array(v, float); o = {}
    for lo, hi in ((0, .02), (.02, .05), (.05, .10), (.10, 9)):
        m = (a[:, 0] > lo) & (a[:, 0] <= hi); o[f"{lo}-{hi}"] = [int(a[m, 1].sum()), int(m.sum())]
    out["power"][str(N)] = o
json.dump(out, open("results/v35/sim_extra.json", "w"), indent=1)
for k, v in out["decomposition"].items():
    print(k, {m: round(x, 2) for m, x in v.items()})
print(out["power"])
