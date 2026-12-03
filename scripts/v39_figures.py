#!/usr/bin/env python3
"""Release 27.0.0: Fig. 3. (a) Coverage gain against the alignment dose p (Algebra 2008-09, EdNet), with the
Junyi-calibrated p marked; (b) the sequence x size factorial per log and DAG generator. Writes docs/v39_figure3.*"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
C = {"algebra08": "#257de0", "ednet": "#f47230"}
NAME = {"algebra08": "Algebra 2008-09", "ednet": "EdNet"}
INK, GRID = "#333333", "#d9d9d9"
T = json.load(open("results/v39/tables.json"))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
for k, (lg, mk) in enumerate((("algebra08", "o"), ("ednet", "s"))):
    rows = T["C_alignment"][lg]; ps = sorted(rows, key=float); x = np.array([float(p) for p in ps]) + (k - 0.5) * 0.012
    m = np.array([rows[p]["mean"] for p in ps]); lo = np.array([rows[p]["ci95"][0] for p in ps]); hi = np.array([rows[p]["ci95"][1] for p in ps])
    a.errorbar(x, m, yerr=[m - lo, hi - m], color=C[lg], marker=mk, ms=4.5, lw=1.6, capsize=2, label=NAME[lg])
pj = np.mean([T["C_alignment"]["algebra08_junyi_p"], T["C_alignment"]["ednet_junyi_p"]])
a.axhspan(-0.02, 0.02, color="#f2f2f2", zorder=0); a.axhline(0, color=GRID, lw=0.8)
a.axvline(pj, color=INK, lw=0.8, ls="--"); a.text(pj + 0.02, -0.006, "Junyi-like\nalignment", fontsize=6.5, color=INK, va="top")
a.set_xlabel("alignment dose p (share of the practice order kept)"); a.set_ylabel("change in true quality (Spearman)")
a.set_title("(a) Coverage gain against alignment", fontsize=8, loc="left"); a.legend(frameon=False, fontsize=7, loc="upper left")
a.set_ylim(-0.025, 0.03); a.text(0.98, -0.018, "equivalence margin", fontsize=6, color="#7f7f7f", ha="right")
labels, xs = [], 0
for key in ("algebra08|community", "algebra08|global", "ednet|community", "ednet|global"):
    v = T["A_factorial"][key]["cells"]; lg = key.split("|")[0]
    for j, (cn, mk) in enumerate((("stylised_120", "o"), ("stylised_full", "o"), ("real_120", "s"), ("real_full", "s"))):
        c = v[cn]; fill = C[lg] if cn.startswith("real") else "white"
        b.errorbar(xs + j * 0.18, c["mean"], yerr=[[c["mean"] - c["ci95"][0]], [c["ci95"][1] - c["mean"]]], fmt=mk, ms=4.5,
                   mfc=fill, mec=C[lg], color=C[lg], capsize=1.5, lw=1)
    labels.append((xs + 0.27, f"{NAME[lg]}\n{key.split('|')[1]} DAG")); xs += 1
b.axhline(0, color=GRID, lw=0.8)
b.set_xticks([p for p, _ in labels]); b.set_xticklabels([t for _, t in labels], fontsize=6.5)
b.set_ylabel("change in true quality (Spearman)")
b.set_title("(b) Per group: stylised 120, stylised full, real 120, real full", fontsize=8, loc="left")
b.plot([], [], "o", mfc="white", mec=INK, label="stylised sequences"); b.plot([], [], "s", mfc=INK, mec=INK, label="real sequences")
b.legend(frameon=False, fontsize=6.5, loc="upper right")
fig.tight_layout()
for ext in ("pdf", "eps"):
    fig.savefig(f"docs/v39_figure3.{ext}")
fig.savefig("docs/v39_figure3.png", dpi=600)
