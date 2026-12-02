#!/usr/bin/env python3
"""Release 19.0.0: figures of the revised DMKD manuscript (adapted from scripts/v26_figures.py).
Changes: Fig. 1 mentions the misspecified worlds; every panel of Fig. 2 has its own y-axis label; in Fig. 3 the
step-down choice is drawn as an open star so that the graded-default square stays visible when they coincide; new
Fig. 4: power of the selectors (results/v31/power.json).
Original docstring (release 12.0.0; Fig. 1 generalised to item graphs; release 9.0.0: figures of the second IPM revision):
Fig. 1: design (shaded: evaluated out of sample under the analysis plans). Fig. 2: simulated graphs, by number of
learners: switch rate, harmful-switch rate against the criterion (same pairs) and against the true prerequisite
score, and mean gain on the true score, per selector (results/v23/tables.json). Fig. 3: Junyi, behavioural against
crowd quality of the 40 candidates and the five reach-only candidates, marked by threshold (results/v23/selection.json).
Writes docs/v12_figure{1,2,3}.{pdf,png} (release 10.0.0: Fig. 2 from the learner-and-concept bootstrap with StepM)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("docs", exist_ok=True)
BLUE, ORANGE, GREY, GREEN, RED, PURPLE = "#2a6fbb", "#d9822b", "#7f7f7f", "#3a8d5c", "#c0392b", "#7b4fa0"
SHADE = "#eef3f9"


def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
    def box(x, y, w, h, title, body, col, oos):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=SHADE if oos else "white", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8, fontweight="bold", color=col)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.6, linespacing=1.35)
    box(1, 22, 18, 20, "Learner or user log", "learners or users split\nby hash: 70% build\nthe graph, 30% held\nout (two halves)", GREY, False)
    box(23, 22, 22, 20, "Candidate representations", "pruning threshold\n$\\tau_E$ in {0, .05, .1, .2, .3}\n x path score in {direct,\nhop, product, max-min, hop-\npenalised lambda}: 40", BLUE, False)
    box(49, 22, 23, 20, "Criterion", "no labels: behavioural\nscore (Alg. 1, BCV) or\ninteraction proxy (items)\non held-out data; crowd or\nratings for evaluation only", ORANGE, True)
    box(76, 22, 23, 20, "Certified selection", "keep the declared default\nunless a gain is certified\n(Bonferroni, step-down;\nStepM as baseline);\notherwise abstain", GREEN, True)
    box(1, 1, 31, 17, "Simulated graphs (known answer)", "120 graphs, 1,000 to 10,000 learners,\nand 25 misspecified worlds: error and\npower against criterion and truth", PURPLE, True)
    box(36, 1, 31, 17, "Held-out tasks", "BCV on 12 graphs from 6 logs;\nprerequisite recommendation (Junyi);\nMovieLens-1M judged by ratings;\nWikispeedia rating and next click", ORANGE, True)
    box(71, 1, 28, 17, "Output", "stored threshold and path score,\nthe default it replaced or kept,\nand the certified margin", GREEN, False)
    for x0, x1 in ((19.8, 22.4), (45.8, 48.4), (72.8, 75.4)):
        ax.annotate("", xy=(x1, 32), xytext=(x0, 32), arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    ax.annotate("", xy=(85, 18.6), xytext=(87.5, 21.4), arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    fig.tight_layout(); fig.savefig("docs/v31_figure1.pdf"); fig.savefig("docs/v31_figure1.png", dpi=600); plt.close(fig)


def fig2():
    t = json.load(open("results/v24/tables.json"))["coverage"]
    Ns = [1000, 3000, 10000]
    sty = {"argmax": (RED, "o", "argmax"), "stability": (ORANGE, "v", "stability"), "one_se": (GREY, "s", "one-SE rule"),
           "sign_holm": (PURPLE, "D", "sign test + Holm"), "cert_bonf": (BLUE, "^", "certified, Bonferroni (Alg. 2)"),
           "cert_stepdown": (GREEN, "*", "certified, step-down (Alg. 3)"), "stepm": ("#000000", "P", "StepM (Romano-Wolf)")}
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax, key, title in zip(axs, ("switch", "harm_same", "harm_true", "gain_true"),
                              ("(a) Switch rate", "(b) Harmful: criterion", "(c) Harmful: true structure", "(d) Mean gain, true structure")):
        for m, (c, mk, lab) in sty.items():
            ax.plot(Ns, [t[f"{N}|learner_concept|{m}"][key] for N in Ns], "-", marker=mk, ms=4, color=c, label=lab, lw=1)
        ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels(["1k", "3k", "10k"]); ax.set_title(title, fontsize=7.5, loc="left")
        ax.set_xlabel("Learners", fontsize=7)
        if key == "gain_true":
            ax.axhline(0, color="black", lw=0.5)
    for ax, yl in zip(axs, ("Share of selections", "Share of selections", "Share of selections", "Mean change in Spearman")):
        ax.set_ylabel(yl, fontsize=7)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig("docs/v31_figure2.pdf"); fig.savefig("docs/v31_figure2.png", dpi=600); plt.close(fig)


def fig3():
    s = json.load(open("results/v23/selection.json"))
    cols = {"0.0": BLUE, "0.05": GREEN, "0.1": ORANGE, "0.2": RED, "0.3": PURPLE}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, tag, lab in zip(axs, ("junyi_transition", "junyi_copractice"), ("(a) Junyi transition", "(b) Junyi co-practice")):
        g = s[tag]; f = g["folds"][0]; cq = g["crowd"]["crowd_q"]
        for k, v in f["select_q"].items():
            t, sc = k.split("|")
            mk = "x" if sc == "reach" else "o"
            ax.scatter(v, cq[k], s=22 if sc == "reach" else 13, c=cols[t], marker=mk, alpha=0.85, lw=1 if sc == "reach" else 0)
        ax.scatter([f["select_q"]["0.2|hop"]], [cq["0.2|hop"]], s=48, facecolors="none", edgecolors="black", lw=0.9)
        ax.scatter([f["select_q"]["0.0|product"]], [cq["0.0|product"]], s=48, marker="s", facecolors="none", edgecolors="black", lw=0.9)
        ch = f["selectors"]["graded|cert_stepdown"]["choice"]
        ax.scatter([f["select_q"][ch]], [cq[ch]], s=90, marker="*", facecolors="none", edgecolors="black", lw=0.8)
        a = g["crowd"]["agreement"][0]
        txt = (f"Spearman over the 40: {a['all40']:.2f}\nthreshold level (n = 5): {a['threshold_level_n5']:.2f}" if tag == "junyi_transition"
               else f"Spearman over the 40: {a['all40']:.2f}\nthresholds 0 to 0.2 keep\n>99.9% of the links")
        ax.text(0.55 if tag == "junyi_transition" else 0.03, 0.45 if tag == "junyi_transition" else 0.70, txt, transform=ax.transAxes, fontsize=6.3, va="top")
        ax.set_title(lab, fontsize=8, loc="left"); ax.set_xlabel("Behavioural quality, selection half (Spearman)")
    axs[0].set_ylabel("Crowd quality (Spearman)")
    for t, c in cols.items():
        axs[1].scatter([], [], c=c, s=13, label=f"tau_E = {t}")
    axs[1].scatter([], [], c=GREY, marker="x", s=22, label="reach-only")
    axs[1].scatter([], [], facecolors="none", edgecolors="black", s=48, label="crisp default")
    axs[1].scatter([], [], marker="s", facecolors="none", edgecolors="black", s=48, label="graded default")
    axs[1].scatter([], [], marker="*", facecolors="none", edgecolors="black", s=90, lw=0.8, label="step-down choice")
    axs[1].legend(frameon=False, fontsize=6.2, loc="lower right", ncol=2)
    fig.tight_layout(); fig.savefig("docs/v31_figure3.pdf"); fig.savefig("docs/v31_figure3.png", dpi=600); plt.close(fig)


def fig4():
    P = json.load(open("results/v31/power.json"))
    bins = ["(0.0,0.02]", "(0.02,0.05]", "(0.05,0.1]", "(0.1,9]"]; xl = ["0-0.02", "0.02-0.05", "0.05-0.10", ">0.10"]
    sty = {"argmax": (RED, "o", "argmax"), "one_se": (GREY, "s", "one-SE rule"), "cert_bonf": (BLUE, "^", "certified, Bonferroni (Alg. 2)"),
           "cert_stepdown": (GREEN, "*", "certified, step-down (Alg. 3)"), "stepm": ("#000000", "P", "StepM (Romano-Wolf)")}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, N in zip(axs[:2], ("3000", "10000")):
        g = P["by_gstar_criterion"][N]
        for m, (c, mk, lab) in sty.items():
            ax.plot(range(4), [g[b][m]["power"] for b in bins], "-", marker=mk, ms=4, color=c, lw=1, label=lab)
        ax.set_xticks(range(4)); ax.set_xticklabels(xl, fontsize=6.5); ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Largest gain on offer (criterion, all pairs)", fontsize=7); ax.set_ylabel("Share of selections", fontsize=7)
        ax.set_title(f"({'a' if N == '3000' else 'b'}) Power on the criterion, {int(N):,} learners", fontsize=7.5, loc="left")
    Ns = ["1000", "3000", "10000"]
    for m, (c, mk, lab) in sty.items():
        axs[2].plot([1000, 3000, 10000], [P["by_N"][N][m]["power_true"] for N in Ns], "-", marker=mk, ms=4, color=c, lw=1)
    axs[2].set_xscale("log"); axs[2].set_xticks([1000, 3000, 10000]); axs[2].set_xticklabels(["1k", "3k", "10k"])
    axs[2].set_xlabel("Learners", fontsize=7); axs[2].set_ylabel("Share of selections", fontsize=7); axs[2].set_ylim(-0.03, 1.03)
    axs[2].set_title("(c) Power on the true score", fontsize=7.5, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("docs/v31_figure4.pdf"); fig.savefig("docs/v31_figure4.png", dpi=600); plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
