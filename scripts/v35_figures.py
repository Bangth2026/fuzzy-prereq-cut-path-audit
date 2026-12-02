#!/usr/bin/env python3
"""Release 23.0.0: Fig. 1 (design of the two-stage selector and the evaluation) and Fig. 2 (simulated worlds: mean
change in the true score and selections that do not improve it, per rule and condition; results/v35/tables.json).
Writes docs/v35_figure{1,2}.{pdf,png,eps}."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN, RED, PURPLE = "#2a6fbb", "#d9822b", "#7f7f7f", "#3a8d5c", "#c0392b", "#7b4fa0"
SHADE = "#eef3f9"


def save(fig, n):
    for ext in ("pdf", "eps"):
        fig.savefig(f"docs/v35_figure{n}.{ext}")
    fig.savefig(f"docs/v35_figure{n}.png", dpi=600); plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
    def box(x, y, w, h, title, body, col, oos):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=SHADE if oos else "white", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8, fontweight="bold", color=col)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.5, linespacing=1.35)
    box(1, 23, 18, 21, "Learner log", "learners split by hash:\n70% build the graph,\n30% held out\n(two halves)", GREY, False)
    box(23, 23, 23, 21, "Candidates", "threshold $\\tau_E$ in\n{0, .05, .1, .2, .3, .4, .5, .6}\nx 8 path scores\n(64 representations)", BLUE, False)
    box(50, 23, 23, 21, "Stage 1: coverage", "query events: held-out\nfailures on b after a;\nlargest $\\tau_E$ whose coverage\nbound stays >= 95%\n(fixed-sequence test)", GREEN, True)
    box(77, 23, 22, 21, "Stage 2: order", "behavioural proxy (BCV)\non pairs the anchor\nreaches; StepM against\nthe anchor; placebo gate;\notherwise keep anchor", ORANGE, True)
    box(1, 1, 31, 18, "Simulated worlds (truth known)", "125 worlds: reference, four biased\nproxies, weak-link world; 3,000 to\n30,000 learners; truth split into\ncoverage and order", PURPLE, True)
    box(36, 1, 31, 18, "Real logs", "12 graphs from 6 learner logs;\nevaluation on the other held-out half;\nJunyi: crowd prerequisite scores", ORANGE, True)
    box(71, 1, 28, 18, "Compared rules", "declared defaults; reach target\non proxy pairs; argmax, step-down\nand StepM over all candidates;\nstage 1 alone; both stages", GREY, False)
    for x0, x1 in ((19.8, 22.4), (46.8, 49.4), (73.8, 76.4)):
        ax.annotate("", xy=(x1, 33.5), xytext=(x0, 33.5), arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    fig.tight_layout(); save(fig, 1)


def fig2():
    T = json.load(open("results/v35/tables.json"))["cells"]
    cells = [("none", 3000), ("none", 10000), ("none", 30000), ("topic", 10000), ("skip_mild", 10000), ("skip", 10000), ("curriculum", 10000), ("weaklink", 10000)]
    lab = ["Reference\n3,000", "Reference\n10,000", "Reference\n30,000", "Topic\nability", "Mild\nskipping", "Strong\nskipping", "Curriculum\norder", "Weak\nlinks"]
    rules = [("stage1", "Stage 1 (query coverage)", GREEN), ("stage1_sat", "Stage 1 with saturation check (post hoc)", "#8cc5a2"),
             ("two_stage", "Two-stage", ORANGE), ("reach_beta95", "Reach target on proxy pairs", BLUE), ("stepm", "StepM, all candidates", PURPLE), ("argmax", "Argmax (BCV)", RED)]
    fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True)
    x = np.arange(len(cells)); w = 0.13
    for i, (m, name, col) in enumerate(rules):
        g = [T[f"{c}|{n}"][m]["gain"] for c, n in cells]
        nb = [T[f"{c}|{n}"][m]["not_better_true"] / T[f"{c}|{n}"][m]["n"] for c, n in cells]
        axs[0].bar(x + (i - 2.5) * w, g, w, color=col, label=name)
        axs[1].bar(x + (i - 2.5) * w, nb, w, color=col)
    axs[0].axhline(0, color="black", lw=0.6); axs[0].set_ylabel("Mean change in true quality\n(Spearman, vs declared default)")
    axs[1].set_ylabel("Share of selections that switch\nwithout improving the true score")
    axs[1].set_xticks(x); axs[1].set_xticklabels(lab, fontsize=7)
    axs[0].set_title("(a) Mean change in the true score", loc="left", fontsize=8)
    axs[1].set_title("(b) Switches that do not improve the true score", loc="left", fontsize=8)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=6.8)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, 2)


if __name__ == "__main__":
    fig1(); fig2()
