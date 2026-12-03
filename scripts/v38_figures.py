#!/usr/bin/env python3
"""Release 26.0.0: Fig. 1 (design) and Fig. 3 (mean change in true quality of the query criteria by cell, with 95%
world-bootstrap intervals: tier 1, the ablation cells and tier 2 by log and condition). Writes docs/v38_figure{1,3}.*"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN, PURPLE = "#2a6fbb", "#d9822b", "#7f7f7f", "#3a8d5c", "#7b4fa0"
SHADE = "#eef3f9"


def save(fig, n):
    for ext in ("pdf", "eps"):
        fig.savefig(f"docs/v38_figure{n}.{ext}")
    fig.savefig(f"docs/v38_figure{n}.png", dpi=600); plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 47); ax.axis("off")
    def box(x, y, w, h, title, body, col, oos):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=SHADE if oos else "white", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8, fontweight="bold", color=col)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.4, linespacing=1.35)
    box(1, 24, 18, 21, "Learner log", "learners split by hash:\n70% build the graph,\n30% held out\n(two halves)", GREY, False)
    box(23, 24, 23, 21, "Candidates", "threshold $\\tau_E$ in\n{0, .05, .1, .2, .3, .4, .5, .6}\nx 8 path scores\n(64 representations)", BLUE, False)
    box(50, 24, 23, 21, "Query criteria", "query events: held-out\nfailures on b after a;\ncoverage, answer preservation,\nrecency and learner variants\n(fixed-sequence test, 95%)", GREEN, True)
    box(77, 24, 22, 21, "Comparators", "declared defaults;\nbehavioural proxy:\nargmax, StepM,\ncertified order stage;\nreach on proxy pairs", ORANGE, True)
    box(1, 1, 31, 19, "Tier 1: stylised simulation", "250 worlds (125 + 125 fresh):\nsynthetic sequences and DAG,\nreference, biased proxies,\nweak links; truth known", PURPLE, True)
    box(36, 1, 31, 19, "Tier 2: real exposure", "122 worlds: real sequences of\nthree fresh logs, correctness\nregenerated (two models);\nablation of tiers 1-2 (60 worlds)", PURPLE, True)
    box(71, 1, 28, 19, "Tier 3: real logs", "12 development graphs\n(Junyi crowd scores) and\n8 graphs from 4 added logs;\nheld-out beta and AUC", ORANGE, True)
    for x0, x1 in ((19.8, 22.4), (46.8, 49.4), (73.8, 76.4)):
        ax.annotate("", xy=(x1, 34.5), xytext=(x0, 34.5), arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    fig.tight_layout(); save(fig, 1)


def fig3():
    T = json.load(open("results/v38/tables.json"))
    cells = [("C|C0", "C0 tier 1\nas published"), ("C|C1", "C1 synthetic\nseq., own DAG"), ("C|C2", "C2 synthetic\nseq., global DAG"),
             ("C|C5", "C5 as C1,\n400 concepts"), ("C|C3", "C3 real seq.,\ncommunity DAG"), ("C|C4", "C4 real seq.,\nglobal DAG"),
             ("A|shuffled", "Tier 2\nshuffled")]
    rules = [("stage1", "Coverage", BLUE), ("stage1_sat", "Coverage + identifiability check", GREEN), ("preserve10", "Answer preservation", ORANGE)]
    fig, ax = plt.subplots(figsize=(7.0, 3.0)); x = np.arange(len(cells)); w = 0.26
    for i, (m, lab, col) in enumerate(rules):
        v, lo, hi = [], [], []
        for k, _ in cells:
            e = T[k]["rules"][m] if k in T and m in T[k]["rules"] else None
            v.append(e["gain"] if e else np.nan); lo.append(e["gain"] - e["ci95"][0] if e else 0); hi.append(e["ci95"][1] - e["gain"] if e else 0)
        ax.bar(x + (i - 1) * w, v, w, color=col, label=lab, yerr=[lo, hi], capsize=1.5, error_kw={"lw": 0.6})
    ax.axhline(0, color="black", lw=0.6); ax.set_xticks(x); ax.set_xticklabels([c for _, c in cells], fontsize=6.6)
    ax.set_ylabel("Mean change in true quality\n(vs declared default)")
    ax.legend(frameon=False, fontsize=6.8, ncol=3, loc="upper right")
    fig.tight_layout(); save(fig, 3)


if __name__ == "__main__":
    fig1(); fig3()
