#!/usr/bin/env python3
"""Release 8.0.0, Sections E and F of docs/v22_preregistration.md.

E. The cut audit against simple rules (review comment M6).
   Real graphs: the ten graphs with an informative grouping (ARI >= 0.1 of the support or graded partition).
   For every quantile cut q in {0.25, 0.50, 0.75}:
     loss of the cut against the support and against the graded partition (cached partitions of release 5.0.0,
     20 seeds; the rule of the manuscript);
     two alternative cuts at the same number of links: the disparity filter (Serrano et al., 2009; links ranked
     by the smaller of the two p-values) and the noise-corrected backbone (Coscia & Neffke, 2017; links ranked
     by score / sd), each partitioned by Leiden on unit weights with 20 seeds, and their losses.
   Decision rules: (a) never cut; (b) lower-quartile cut on dense graphs only; (c) the audit's robust decision
   (stored, results/v16/real.json; undecided where kappa* < 2). Balanced accuracy against both losses.
   Semi-synthetic graphs: rules (a), (b) and (c) on the stored per-cut true losses (results/v15/semisynthetic.json).
F. kappa: share of decisions whose kappa* is at least kappa, kappa in [1, 20], by construction, on the 69 real
   cuts and on the semi-synthetic cuts; agreement of vertex and refined search (results/v17/refined.json).
Writes results/v22/cuts.json.
"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score as ari
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg import FuzzyGraph  # noqa: E402
from fuzzykg.audit import _leiden  # noqa: E402
from fuzzykg.backbone import disparity_pvalues  # noqa: E402
from v15_partitions import GRAPHS, load  # noqa: E402
from v15_simplex_real import groups_for, group  # noqa: E402
from v16_semisynthetic import loss_rule  # noqa: E402
import v16_summarise as S16  # noqa: E402

OUT = "results/v22/cuts.json"
CUTS = ("q0.25", "q0.50", "q0.75")


def noise_corrected_scores(G, w):
    """Noise-corrected backbone of Coscia and Neffke (2017) on weights w (counts); returns score / sd."""
    ni = np.bincount(G.src, weights=w, minlength=G.n)[G.src]; nj = np.bincount(G.dst, weights=w, minlength=G.n)[G.dst]
    n = w.sum(); nij = w
    mean_prior = (ni * nj) / n ** 2
    kappa = n / (ni * nj)
    score = (kappa * nij - 1) / (kappa * nij + 1)
    var_prior = (1 / n ** 2) * (ni * nj * (n - ni) * (n - nj)) / (n ** 2 * (n - 1))
    var_prior = np.maximum(var_prior, 1e-300)
    a_pr = (mean_prior ** 2 / var_prior) * (1 - mean_prior) - mean_prior
    b_pr = (mean_prior / var_prior) * (1 - mean_prior ** 2) - (1 - mean_prior)
    a_po = a_pr + nij; b_po = n - nij + b_pr
    p = a_po / (a_po + b_po)
    var_nij = p * (1 - p) * n
    dd = (1 / (ni * nj)) - (n * ((ni + nj) / ((ni * nj) ** 2)))
    var_cij = var_nij * (((2 * (kappa + nij * dd)) / ((kappa * nij + 1) ** 2)) ** 2)
    return score / np.sqrt(np.maximum(var_cij, 1e-300))


def top_mask(score, m):
    order = np.argsort(-score, kind="stable"); keep = np.zeros(score.size, bool); keep[order[:m]] = True
    return keep


def counts_for(name, G):
    """Counts for the noise-corrected backbone: forward moves on transition graphs, mu x 100 otherwise."""
    if name.endswith("transition"):
        sig = pd.read_csv(f"data/graphs/{name}_signals.csv")
        lab = pd.read_csv(f"data/graphs/{name}_nodes.csv").label.astype(str).tolist(); idx = {l: i for i, l in enumerate(lab)}
        mv = {(idx[str(a)], idx[str(b)]): m for a, b, m in zip(sig.src, sig.dst, sig.moves)}
        w = np.array([mv.get((int(s), int(t)), np.nan) for s, t in zip(G.src, G.dst)], float)
        if np.isfinite(w).all():
            return w, "moves"
    return G.mu * 100.0, "mu_x100"


def real():
    R16 = json.load(open("results/v16/real.json"))["graphs"]
    out = {}
    for name in GRAPHS:
        rec = R16.get(name, {})
        if "grouping" not in rec or rec["grouping"]["symmetric_max_best3"] < 0.1:
            continue
        G = load(name); store = dict(np.load(f"results/v15/partitions/{name}.npz"))
        gr = groups_for(name); has = np.array([x is not None for x in gr]); gl = pd.factorize(pd.Series(gr[has]).astype(str))[0]
        A = {w: np.array([ari(gl, store[f"{w}|1|{s}"][has]) for s in range(20)]) for w in ("support", *CUTS, "F")}
        p_s, p_d = disparity_pvalues(G); disp = -np.minimum(p_s, p_d)
        w, wkind = counts_for(name, G); nc = noise_corrected_scores(G, w)
        dense = group(name) == "co-practice"
        g = {"class": "dense" if dense else "sparse", "nc_weights": wkind, "ari_mean": {k: float(v.mean()) for k, v in A.items()}, "cuts": {}}
        for c in CUTS:
            alpha = float(np.quantile(G.mu, float(c[1:]))); m = int((G.mu >= alpha).sum())
            cc = {"links_kept": m, "links_total": int(G.m)}
            ls, ds = loss_rule(A["support"], A[c]); lf, df = loss_rule(A["F"], A[c])
            cc.update({"quantile": {"loss_vs_support": ls, "value_vs_support": ds, "loss_vs_F": lf, "value_vs_F": df}})
            for bname, sc in (("disparity", disp), ("noise_corrected", nc)):
                keep = top_mask(sc, m); H = FuzzyGraph(G.n, G.src[keep], G.dst[keep], np.ones(m))
                a = np.array([ari(gl, _leiden(H, s)[has]) for s in range(20)])
                ls2, ds2 = loss_rule(A["support"], a); lf2, df2 = loss_rule(A["F"], a)
                cc[bname] = {"ari_mean": float(a.mean()), "loss_vs_support": ls2, "value_vs_support": ds2, "loss_vs_F": lf2, "value_vs_F": df2,
                             "overlap_with_quantile_cut": float((keep & (G.mu >= alpha)).sum() / m)}
            k = rec["cuts"][c]["kappa_star"]
            cc["audit_decision"] = rec["cuts"][c]["decision_mu"] if k >= 2 else "undecided"
            cc["kappa_star"] = float(k)
            cc["rule_b"] = "cut" if (dense and c == "q0.25") else "flagged"
            g["cuts"][c] = cc
        out[name] = g
        print(name, {c: (v["quantile"]["value_vs_support"].__round__(3), v["disparity"]["value_vs_support"].__round__(3),
                         v["noise_corrected"]["value_vs_support"].__round__(3), v["audit_decision"]) for c, v in g["cuts"].items()}, flush=True)
    return out


def ba(rows, rule, lab):
    r = [x for x in rows if x[rule] != "undecided"]
    y = np.array([x[lab] for x in r], bool); p = np.array([x[rule] == "flagged" for x in r], bool)
    sens = float(p[y].mean()) if y.any() else float("nan"); spec = float((~p[~y]).mean()) if (~y).any() else float("nan")
    return {"n": len(r), "losses": int(y.sum()), "sens": sens, "spec": spec, "ba": float(np.nanmean([sens, spec])),
            "cut_decisions": int((~p).sum()), "cut_right": int((~p & ~y).sum())}


def rules_real(G):
    rows = []
    for name, g in G.items():
        for c, v in g["cuts"].items():
            rows.append({"graph": name, "cut": c, "never": "flagged", "rule_b": v["rule_b"], "audit": v["audit_decision"],
                         "loss": v["quantile"]["loss_vs_support"], "lossF": v["quantile"]["loss_vs_F"]})
    out = {}
    for lab in ("loss", "lossF"):
        out[lab] = {r: ba(rows, r, lab) for r in ("never", "rule_b", "audit")}
        dec = [x for x in rows if x["audit"] != "undecided"]
        out[lab + "_on_audit_decided"] = {r: ba(dec, r, lab) for r in ("never", "rule_b", "audit")}
    # backbones as alternative cuts: how often does the backbone lose less than the quantile cut?
    comp = {}
    for b in ("disparity", "noise_corrected"):
        d = [g["cuts"][c][b]["value_vs_support"] - g["cuts"][c]["quantile"]["value_vs_support"] for g in G.values() for c in CUTS]
        dF = [g["cuts"][c][b]["value_vs_F"] - g["cuts"][c]["quantile"]["value_vs_F"] for g in G.values() for c in CUTS]
        comp[b] = {"mean_extra_loss_vs_support": float(np.mean(d)), "backbone_loses_less_count": int(sum(x < -0.02 for x in d)),
                   "backbone_loses_more_count": int(sum(x > 0.02 for x in d)), "mean_extra_loss_vs_F": float(np.mean(dF)),
                   "losses_vs_support": int(sum(g["cuts"][c][b]["loss_vs_support"] for g in G.values() for c in CUTS)),
                   "losses_vs_F": int(sum(g["cuts"][c][b]["loss_vs_F"] for g in G.values() for c in CUTS))}
    comp["quantile"] = {"losses_vs_support": int(sum(g["cuts"][c]["quantile"]["loss_vs_support"] for g in G.values() for c in CUTS)),
                        "losses_vs_F": int(sum(g["cuts"][c]["quantile"]["loss_vs_F"] for g in G.values() for c in CUTS))}
    out["backbones_vs_quantile"] = comp
    return out


def rules_semisynthetic():
    R = json.load(open("results/v15/semisynthetic.json"))["worlds"]
    out = {}
    for con, cls in (("transition", "sparse"), ("co-practice", "dense")):
        rows = S16.ss_rows(R, con, cls, dkey=f"{S16.DSEL[cls]:g}" if f"{S16.DSEL[cls]:g}" in next(iter(R.values()))[con]["cuts"]["q0.25"]["by_delta"] else str(S16.DSEL[cls]))
        for r in rows:
            r["never"] = "flagged"; r["rule_b"] = "cut" if (cls == "dense" and r["cut"] == "q0.25") else "flagged"
        out[con] = {lab: {rule: ba(rows, rule, lab) for rule in ("never", "rule_b", "robust", "mu")} for lab in ("loss", "lossF")}
        ks = np.array([min(r["kappa"], 1e3) for r in rows])
        out[con]["kappa_curve"] = {f"{k:g}": float(np.mean(ks >= k)) for k in np.r_[1, 1.25, 1.5, 2, 3, 4, 5, 7, 10, 15, 20]}
        out[con]["kappa_curve_ba"] = {f"{k:g}": ba([dict(r, rr=(r["mu"] if r["kappa"] >= k else "undecided")) for r in rows], "rr", "loss")["ba"]
                                      for k in (1, 1.5, 2, 3, 4, 5, 10, 20)}
    return out


def kappa_real():
    rf = json.load(open("results/v17/refined.json"))
    rows = [(n, c, v["kappa"], v["kappa_refined"], v["decision"]) for n, g in rf["cuts"].items() for c, v in g.items()]
    out = {}
    for con in ("co-practice", "transition", "expert"):
        ks = np.array([min(r[2], 1e3) for r in rows if group(r[0]) == con])
        out[con] = {"n": int(ks.size), "curve": {f"{k:g}": float(np.mean(ks >= k)) for k in np.r_[1, 1.25, 1.5, 2, 3, 4, 5, 7, 10, 15, 20]}}
    diff = [abs(np.log(min(r[2], 1e3)) - np.log(min(r[3], 1e3))) for r in rows]
    out["vertex_vs_refined"] = {"max_abs_log_kappa_diff": float(max(diff)), "decisions_changed_at_kappa0_2": int(sum((r[2] >= 2) != (r[3] >= 2) for r in rows)),
                                "robust_changed": rf["robust_changed"], "nesting_violations": rf["nesting_violations"]}
    return out


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if "real" not in res:
        res["real"] = real(); json.dump(res, open(OUT, "w"), indent=1, default=float)
    res["rules_real"] = rules_real(res["real"])
    res["rules_semisynthetic"] = rules_semisynthetic()
    res["kappa_real"] = kappa_real()
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("rules_real", "rules_semisynthetic", "kappa_real")}, indent=1, default=float))


if __name__ == "__main__":
    main()
