#!/usr/bin/env python3
"""Release 25.0.0: Fig. 1 (design with the three evaluation tiers) and Fig. 4 (mean change in true quality by rule in
the stylised reference worlds, the stylised fresh reference worlds and the real-exposure semi-synthetic worlds).
Writes docs/v37_figure{1,4}.{pdf,png,eps}."""
import json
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
        fig.savefig(f"docs/v37_figure{n}.{ext}")
    fig.savefig(f"docs/v37_figure{n}.png", dpi=600); plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 47); ax.axis("off")
    def box(x, y, w, h, title, body, col, oos):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=SHADE if oos else "white", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8, fontweight="bold", color=col)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.4, linespacing=1.35)
    box(1, 24, 18, 21, "Learner log", "learners split by hash:\n70% build the graph,\n30% held out\n(two halves)", GREY, False)
    box(23, 24, 23, 21, "Candidates", "threshold $\\tau_E$ in\n{0, .05, .1, .2, .3, .4, .5, .6}\nx 8 path scores\n(64 representations)", BLUE, False)
    box(50, 24, 23, 21, "Certified query criteria", "query events: held-out\nfailures on b after a;\ncoverage or answer\npreservation >= 95%\n(fixed-sequence test)", GREEN, True)
    box(77, 24, 22, 21, "Comparators", "declared defaults;\nbehavioural proxy (BCV):\nargmax, StepM,\ncertified order stage;\nreach on proxy pairs", ORANGE, True)
    box(1, 1, 31, 19, "Tier 1: stylised simulation", "250 worlds (125 + 125 fresh):\nsynthetic sequences and DAG,\nreference, biased proxies,\nweak links; truth known", PURPLE, True)
    box(36, 1, 31, 19, "Tier 2: real exposure", "20 semi-synthetic worlds:\nreal practice sequences of two\nfresh logs, correctness regenerated\nfrom a known DAG; truth known", PURPLE, True)
    box(71, 1, 28, 19, "Tier 3: real logs", "12 development graphs\n(Junyi crowd scores) and\n8 graphs from 4 fresh logs;\nheld-out learners", ORANGE, True)
    for x0, x1 in ((19.8, 22.4), (46.8, 49.4), (73.8, 76.4)):
        ax.annotate("", xy=(x1, 34.5), xytext=(x0, 34.5), arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    fig.tight_layout(); save(fig, 1)


def fig4():
    A = json.load(open("results/v35/tables.json"))["cells"]["none|10000"]
    B = json.load(open("results/v36/tables.json"))["cells"]["none|10000"]
    S = json.load(open("results/v37/tables.json"))["semisyn"]
    rules = [("stage1", "Coverage"), ("stage1_sat", "Coverage +\nidentifiability check"), ("preserve10", "Answer\npreservation"),
             ("reach_beta95", "Reach on\nproxy pairs"), ("stepm", "StepM\n(proxy)"), ("argmax", "Argmax\n(proxy)")]
    tiers = [("Stylised, reference, 10,000 learners", lambda m: A[m]["gain"] if m in A else (A["stage1"]["gain"] if m == "preserve10" else np.nan), "#9ab7d9"),
             ("Stylised, fresh worlds", lambda m: B[m]["gain"], BLUE),
             ("Real exposure, aligned DAG", lambda m: np.mean([S[f"{l}|aligned"][m]["gain"] for l in ("algebra08", "ednet")]), GREEN),
             ("Real exposure, shuffled DAG", lambda m: np.mean([S[f"{l}|shuffled"][m]["gain"] for l in ("algebra08", "ednet")]), ORANGE)]
    fig, ax = plt.subplots(figsize=(7.0, 3.0)); x = np.arange(len(rules)); w = 0.2
    for i, (name, f, col) in enumerate(tiers):
        vals = [f(m) for m, _ in rules]
        if i == 0:
            vals = [A[m]["gain"] if m in A else np.nan for m, _ in rules]
        ax.bar(x + (i - 1.5) * w, vals, w, color=col, label=name)
    ax.axhline(0, color="black", lw=0.6); ax.set_xticks(x); ax.set_xticklabels([r for _, r in rules], fontsize=7)
    ax.set_ylabel("Mean change in true quality\n(vs declared default)")
    ax.legend(frameon=False, fontsize=6.8, ncol=2, loc="upper right")
    fig.tight_layout(); save(fig, 4)


if __name__ == "__main__":
    fig1(); fig4()
