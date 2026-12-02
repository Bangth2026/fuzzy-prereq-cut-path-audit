#!/usr/bin/env python3
"""Release 19.0.0 (docs/v31_analysis_log.md, item D). What would the BCV and crowd tables (main Tables 6 and 7) look like with the
narrow comparison group (N = learners who answered a after b) as the primary beta?

No new computation of beta: results/v24/selection.json already holds, for every graph and fold, the choices of argmax
and of the three certified selectors (learner-and-concept bootstrap, both defaults) under the variant 'n_later', and
for Junyi the crowd quality of every candidate on the training-learner graph. This script tabulates them next to the
main choices. Writes results/v31/narrow.json."""
from __future__ import annotations
import json, os

SRC = "results/v24/selection.json"
OUT = "results/v31/narrow.json"
CERT = ("cert_bonf", "cert_stepdown", "stepm")


def main():
    S = json.load(open(SRC))
    out = {}
    for g, r in S.items():
        if "folds" not in r or not r["folds"]:
            continue
        rows = []
        for k, f in enumerate(r["folds"]):
            v = f["variants"].get("n_later", {})
            row = {"fold": k + 1, "n_defined": v.get("n_defined"), "n_select": f["n_select"],
                   "narrow": {kk: v.get(kk) for kk in ["argmax"] + [f"{dn}|{m}" for dn in ("graded", "crisp") for m in CERT]},
                   "main": {"argmax": f["selectors"]["learner_concept|graded|argmax"]["choice"],
                            **{f"{dn}|{m}": f["selectors"][f"learner_concept|{dn}|{m}"]["choice"] for dn in ("graded", "crisp") for m in CERT}}}
            if "crowd" in f:
                cq = f["crowd"]["crowd_q"]
                row["crowd_q"] = {kk: (cq.get(c) if c else None) for kk, c in row["narrow"].items()}
                row["crowd_q_main"] = {kk: cq.get(c) for kk, c in row["main"].items()}
                row["crowd_graded_default"] = cq["0.0|product"]; row["crowd_crisp_default"] = cq["0.2|hop"]
            rows.append(row)
        # switches away from each default under the narrow group
        sw = {f"{dn}|{m}": sum(1 for x in rows if x["narrow"].get(f"{dn}|{m}") not in (None, {"graded": "0.0|product", "crisp": "0.2|hop"}[dn]))
              for dn in ("graded", "crisp") for m in CERT}
        out[g] = {"folds": rows, "narrow_switches": sw}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    for g, r in out.items():
        print(g, [(x["n_defined"], x["narrow"]["argmax"], x["narrow"]["graded|stepm"], x["narrow"]["crisp|stepm"]) for x in r["folds"]], r["narrow_switches"])
        if "crowd_q" in r["folds"][0]:
            for x in r["folds"]:
                print("   crowd", {k: (round(v, 3) if v is not None else None) for k, v in x["crowd_q"].items()}, "graded", round(x["crowd_graded_default"], 3), "crisp", round(x["crowd_crisp_default"], 3))


if __name__ == "__main__":
    main()
