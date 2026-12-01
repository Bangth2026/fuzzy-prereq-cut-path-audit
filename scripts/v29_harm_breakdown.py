#!/usr/bin/env python3
"""Release 15.0.0: descriptive breakdown of the switches of the certified selectors that were harmful on the true
prerequisite score in the coverage study (results/v24/coverage, learner-and-concept bootstrap), by construction and by
the path score of the chosen candidate; and how often the true score's best candidate is a product candidate.
No new simulation. Writes results/v29/harm_breakdown.json."""
import glob, json, collections, os
out = collections.defaultdict(lambda: {"switch": 0, "harm_true": 0, "chosen_family": collections.Counter(), "harm_family": collections.Counter(), "default": collections.Counter()})
best_true = collections.defaultdict(collections.Counter)
fam = lambda c: c.split("|")[1]
for f in sorted(glob.glob("results/v24/coverage/*.json")):
    r = json.load(open(f)); N = r["N"]
    for con, c in r["constructions"].items():
        if "folds" not in c:
            continue
        best_true[f"{N}|{con}"][fam(c["best_true"])] += 1
        for fo in c["folds"]:
            for dn in ("graded", "crisp"):
                for m in ("cert_bonf", "cert_stepdown", "stepm"):
                    s = fo["selectors"][f"learner_concept|{dn}|{m}"]
                    if not s["switched"]:
                        continue
                    o = out[f"{N}|{con}|{m}"]; o["switch"] += 1; o["chosen_family"][fam(s["choice"])] += 1
                    if s["gain_true"] < 0:
                        o["harm_true"] += 1; o["harm_family"][fam(s["choice"])] += 1; o["default"][dn] += 1
os.makedirs("results/v29", exist_ok=True)
res = {"selectors": {k: {a: (dict(b) if isinstance(b, collections.Counter) else b) for a, b in v.items()} for k, v in out.items()},
       "best_true_family": {k: dict(v) for k, v in best_true.items()}}
json.dump(res, open("results/v29/harm_breakdown.json", "w"), indent=1)
for k in sorted(res["selectors"]):
    print(k, res["selectors"][k])
print(res["best_true_family"])
