#!/usr/bin/env python3
"""Release 22.0.0 (docs/v34_analysis_log.md). Pilot of sparser simulated worlds in which weak links might carry true
prerequisite signal, run with the misspecified-world pipeline of scripts/v32_misspec.py (10,000 learners, seed 0):
A: one parent per concept, within-community probability 0.5; B: one parent, 0.85; C: up to three parents, 0.2;
E: within-community probability 0.3 with five communities per learner (stopped after 15 minutes, not completed).
The question is only where the true-score optimum lies (results/v34/pilot/<cond>_N10000_seed0.json, Qtrue)."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import v32_misspec as m
from multiprocessing import Pool
m.OUT = "results/v34/pilot"
m.CONDITIONS = {"A": dict(parents_max=1, p_comm=0.5), "B": dict(parents_max=1, p_comm=0.85), "C": dict(p_comm=0.2),
                "E": dict(p_comm=0.3, span=5)}
if __name__ == "__main__":
    os.makedirs(m.OUT, exist_ok=True)
    conds = sys.argv[1:] or ["A", "B", "C"]
    with Pool(2) as p:
        for o in p.imap_unordered(m.run_world, [(c, 10000, 0) for c in conds]):
            print(o, flush=True)
