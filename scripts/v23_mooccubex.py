#!/usr/bin/env python3
"""Release 9.0.0, Section D of docs/v23_analysis_plan.md: can beta (Eq. 1) be computed on MOOCCubeX?
Inputs (public MOOCCubeX release): prerequisites/cs.json and math.json (JSON lines: c1, c2, ground_truth),
relations/concept-problem.txt (concept id K_<name>_<field>, problem id) and the exercise records
relations/user-problem.json, streamed and filtered to the problems linked to a labelled-domain concept
(user_problem_cs_math.jsonl). Counts learners, records, concepts with records, labelled pairs with both concepts
answered, and the group sizes |P| and |N| of Eq. (1) per labelled pair. Writes results/v23/mooccubex.json."""
import json, sys, collections
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/rawdl/mcx"
labels = []
for dom in ("cs", "math"):
    for line in open(f"{D}/{dom}.json", encoding="utf-8"):
        r = json.loads(line); labels.append((dom, r["c1"], r["c2"], int(r["ground_truth"])))
names = {c for _, a, b, _ in labels for c in (a, b)}
p2c = collections.defaultdict(set)
for line in open(f"{D}/concept-problem.txt", encoding="utf-8"):
    k, p = line.rstrip("\n").split("\t")
    nm = k[2:].rsplit("_", 1)[0] if k.startswith("K_") else k
    if nm in names:
        p2c[p].add(nm)
recs = collections.defaultdict(list); nrec = 0
for line in open(f"{D}/user_problem_cs_math.jsonl", encoding="utf-8"):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    if r["problem_id"] not in p2c:
        continue
    nrec += 1
    recs[r["user_id"]].append((r["submit_time"], r["problem_id"], int(r["is_correct"])))
first = {}; mastered = {}
for u, L in recs.items():
    L.sort(); f = {}; m = {}
    for t, (_, p, y) in enumerate(L):
        for c in p2c[p]:
            f.setdefault(c, (t, y))
            if y == 1:
                m.setdefault(c, t)
    first[u] = f; mastered[u] = m
conc_users = collections.Counter(c for f in first.values() for c in f)
rows = []
for dom, a, b, g in labels:
    if conc_users[a] == 0 or conc_users[b] == 0:
        continue
    P = N = 0
    for u, f in first.items():
        if b not in f:
            continue
        fb = f[b][0]
        if mastered[u].get(a, 10**9) < fb:
            P += 1
        elif a not in f or f[a][0] > fb:
            N += 1
    rows.append((dom, g, P, N))
R = np.array([(r[1], r[2], r[3]) for r in rows]) if rows else np.zeros((0, 3))
out = {"labelled_pairs": len(labels), "labelled_positive": int(sum(l[3] == 1 for l in labels)),
       "labelled_concepts": len(names), "problems_linked": len(p2c), "records": nrec, "learners": len(recs),
       "concepts_with_records": int(sum(1 for c in conc_users if c in names)),
       "median_learners_per_concept": float(np.median(list(conc_users.values()))) if conc_users else 0,
       "pairs_both_answered": len(rows), "positive_pairs_both_answered": int((R[:, 0] == 1).sum()) if len(R) else 0,
       "max_P": int(R[:, 1].max()) if len(R) else 0, "max_N": int(R[:, 2].max()) if len(R) else 0,
       "pairs_P_N_ge_30": int(((R[:, 1] >= 30) & (R[:, 2] >= 30)).sum()) if len(R) else 0,
       "pairs_P_N_ge_5": int(((R[:, 1] >= 5) & (R[:, 2] >= 5)).sum()) if len(R) else 0}
json.dump(out, open("results/v23/mooccubex.json", "w"), indent=1); print(out)
