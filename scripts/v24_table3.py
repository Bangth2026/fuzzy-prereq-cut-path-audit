#!/usr/bin/env python3
"""Release 10.0.0: Table 3 of the manuscript (results/v24/table3.json and markdown)."""
import json
import numpy as np
r = json.load(open("results/v24/selection.json"))
ORDER = [("junyi_transition", "Junyi transition"), ("junyi_copractice", "Junyi co-practice"), ("eedi12_transition", "Eedi transition"),
         ("eedi12_copractice", "Eedi co-practice"), ("assist2012_transition", "ASSIST 2012 transition"), ("assist2012_copractice", "ASSIST 2012 co-practice"),
         ("2017_kc_copractice", "ASSIST 2017 co-practice"), ("2017_kc_transition", "ASSIST 2017 transition"), ("2015_kc_copractice", "ASSIST 2015 co-practice"),
         ("2015_kc_transition", "ASSIST 2015 transition"), ("2009_kc_copractice", "ASSIST 2009 co-practice"), ("2009_kc_transition", "ASSIST 2009 transition")]
f3 = lambda x: f"{x:.3f}".replace("-", "−")
rows = ["| Graph | Held-out learners | Graded default | Crisp default | Argmax | Step-down | StepM | Best of 40 | Argmax: harmful (graded / crisp) | Step-down: switches (harmful) | StepM: switches (harmful) |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
tot = {k: [] for k in ("g", "c", "a", "sd", "sm", "b")}; cnt = {k: 0 for k in ("ag", "ac", "sds", "sdh", "sms", "smh", "sdcs", "sdch", "smcs", "smch", "bfs", "bfh")}
summary = {}
for tag, lab in ORDER:
    v = r[tag]; F = v["folds"]
    ev = lambda n: np.mean([f["eval_q"][n] for f in F])
    ch = lambda key: np.mean([f["eval_q"][f["selectors"][key]["choice"]] for f in F])
    g, c, a = ev("0.0|product"), ev("0.2|hop"), ch("learner_concept|graded|argmax")
    sd, sm = ch("learner_concept|graded|cert_stepdown"), ch("learner_concept|graded|stepm")
    b = np.mean([max(f["eval_q"].values()) for f in F])
    cs = lambda key: (sum(f["selectors"][key]["switched"] for f in F), sum(f["selectors"][key]["harm_0.001"] for f in F))
    ag, ac = cs("learner_concept|graded|argmax")[1], cs("learner_concept|crisp|argmax")[1]
    sds, sdh = cs("learner_concept|graded|cert_stepdown"); sms, smh = cs("learner_concept|graded|stepm")
    sdcs, sdch = cs("learner_concept|crisp|cert_stepdown"); smcs, smch = cs("learner_concept|crisp|stepm"); bfs, bfh = cs("learner_concept|graded|cert_bonf")
    for k, x in zip(("g", "c", "a", "sd", "sm", "b"), (g, c, a, sd, sm, b)):
        tot[k].append(x)
    for k, x in zip(cnt, (ag, ac, sds, sdh, sms, smh, sdcs, sdch, smcs, smch, bfs, bfh)):
        cnt[k] += x
    rows.append(f"| {lab} | {v['held_learners']:,} | {f3(g)} | {f3(c)} | {f3(a)} | {f3(sd)} | {f3(sm)} | {f3(b)} | {ag} / {ac} | {sds} ({sdh}) | {sms} ({smh}) |")
    summary[tag] = {"held": v["held_learners"], "pairs": v["n_pairs"], "nodes": v["n_nodes"], "links": v["n_links"], "links02": v["links_0.2"],
                    "graded": g, "crisp": c, "argmax": a, "stepdown": sd, "stepm": sm, "best": b,
                    "choices": {k: [f["selectors"][f"learner_concept|graded|{k}"]["choice"] for f in F] for k in ("argmax", "cert_stepdown", "stepm", "cert_bonf")},
                    "choices_crisp": {k: [f["selectors"][f"learner_concept|crisp|{k}"]["choice"] for f in F] for k in ("cert_stepdown", "stepm")},
                    "gains": {k: [f["selectors"][f"learner_concept|graded|{k}"]["eval_gain"] for f in F] for k in ("argmax", "cert_stepdown", "stepm")},
                    "ses": {k: [f["selectors"][f"learner_concept|graded|{k}"]["eval_se"] for f in F] for k in ("argmax", "stepm")},
                    "placebo": [(f["placebo"]["n_pairs"], max(f["placebo"]["forward_same_pairs"].values()), max(f["placebo"]["reversed"].values()),
                                 f["placebo"]["forward_same_pairs"]["0.0|product"], f["placebo"]["reversed"]["0.0|product"]) for f in F],
                    "variants": [{k: {kk: vv for kk, vv in x.items() if kk != "select_q"} for k, x in f["variants"].items()} for f in F]}
rows.append(f"| All 24 folds (mean) | | {f3(np.mean(tot['g']))} | {f3(np.mean(tot['c']))} | {f3(np.mean(tot['a']))} | {f3(np.mean(tot['sd']))} | {f3(np.mean(tot['sm']))} | {f3(np.mean(tot['b']))} | {cnt['ag']} / {cnt['ac']} | {cnt['sds']} ({cnt['sdh']}) | {cnt['sms']} ({cnt['smh']}) |")
summary["_counts"] = cnt
json.dump(summary, open("results/v24/table3.json", "w"), indent=1)
open("results/v24/table3.md", "w").write("\n".join(rows))
print("\n".join(rows)); print(cnt)
for t in ("eedi12_transition", "eedi12_copractice", "assist2012_transition", "assist2012_copractice"):
    s = summary[t]; print(t, s["nodes"], s["links"], s["links02"], s["pairs"], s["choices"], s["choices_crisp"], [round(x, 3) for x in s["gains"]["stepm"]], s["placebo"])
    for vv in s["variants"]: print("   ", vv)
