#!/usr/bin/env python3
"""Release 7.0.0 (IPM manuscript): structural nulls with 999 draws on the 23 educational graphs.

Two topology nulls, memberships permuted over the edges in both:
  swap : directed double-edge swaps (10 m attempts), simple graph, every in- and out-degree kept
         exactly (the simple-graph configuration model; `fuzzykg.nulltest.degree_rewire`);
  stub : stub-matching configuration model (igraph Degree_Sequence, method "configuration"):
         same degree sequences, multi-edges and self-loops allowed, i.e. the null behind the
         expected-degree term of modularity.
For each graph and null: observed best Q_F over seeds 0-2, null mean, SD, 2.5/97.5 percentiles,
z, empirical p = (1 + #{null >= obs})/(1 + draws), and the Benjamini-Hochberg q over the 23
graphs. Usage: python scripts/v21_nulls.py [--draws 999] [--null swap|stub|both] NAME ...
Writes results/v21/nulls/<null>_<NAME>.json (one file per graph so that runs can be split)."""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fuzzykg.graph import FuzzyGraph  # noqa: E402
from fuzzykg.nulltest import best_qf, degree_rewire  # noqa: E402

GRAPHS = ["algebra2005_copractice", "algebra2005_transition", "assist2009_item", "assist2009_kc",
          "assist2009_kc_transition", "assist2012_copractice", "assist2012_transition", "assist2015_kc",
          "assist2015_kc_transition", "assist2017_item", "assist2017_item_transition", "assist2017_kc",
          "assist2017_kc_transition", "bridge2006_copractice", "bridge2006_transition", "ednet_copractice",
          "ednet_transition", "eedi_copractice", "eedi_transition", "junyi_copractice", "junyi_transition",
          "mooccubex_cs", "mooccubex_cs_full"]


def load(name):
    df = pd.read_csv(f"data/graphs/{name}_edges.csv")
    return FuzzyGraph.from_edges(zip(df.src, df.dst, df.mu))


def stub_null(G, rng):
    import igraph as ig
    out = np.bincount(G.src, minlength=G.n).tolist(); inn = np.bincount(G.dst, minlength=G.n).tolist()
    import random; ig.set_random_number_generator(random.Random(int(rng.integers(2**31 - 1))))
    g = ig.Graph.Degree_Sequence(out, inn, method="configuration")
    e = np.array(g.get_edgelist(), dtype=np.int64)
    return FuzzyGraph(G.n, e[:, 0], e[:, 1], rng.permutation(G.mu))


def run(name, null, draws, seeds=(0, 1, 2)):
    G = load(name); t0 = time.perf_counter()
    obs = best_qf(G, 1.0, seeds).Q_F
    rng = np.random.default_rng(2026)
    f = degree_rewire if null == "swap" else stub_null
    vals = np.array([best_qf(f(G, rng), 1.0, seeds).Q_F for _ in range(draws)])
    sd = float(vals.std(ddof=1))
    return {"graph": name, "null": null, "n": int(G.n), "m": int(G.m), "Q_F_obs": float(obs),
            "null_mean": float(vals.mean()), "null_sd": sd,
            "null_q025": float(np.percentile(vals, 2.5)), "null_q975": float(np.percentile(vals, 97.5)),
            "null_max": float(vals.max()), "delta_Q": float(obs - vals.mean()),
            "z": float((obs - vals.mean()) / sd) if sd > 0 else None,
            "p": float((1 + np.sum(vals >= obs)) / (1 + draws)), "draws": draws, "seeds": list(seeds),
            "seconds": round(time.perf_counter() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="*")
    ap.add_argument("--draws", type=int, default=999); ap.add_argument("--null", default="both")
    a = ap.parse_args()
    os.makedirs("results/v21/nulls", exist_ok=True)
    nulls = ["swap", "stub"] if a.null == "both" else [a.null]
    for name in (a.names or GRAPHS):
        for nl in nulls:
            out = f"results/v21/nulls/{nl}_{name}.json"
            if os.path.exists(out):
                continue
            r = run(name, nl, a.draws)
            json.dump(r, open(out, "w"), indent=1)
            print(json.dumps({k: r[k] for k in ("graph", "null", "Q_F_obs", "null_mean", "z", "p", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
