#!/usr/bin/env python3
"""Release 8.0.0: Figures 1 and 4 of the revised IPM manuscript (Figures 2 and 3 are those of release 7.0.0).
Fig. 1: design of the study. Fig. 4: (a) behavioural against crowd quality of the 40 candidate representations
on the two Junyi graphs (results/v22/bcv.json); (b) share of real cut decisions with kappa* >= kappa, by
construction, and balanced accuracy on the semi-synthetic graphs when decisions need kappa* >= kappa0
(results/v22/cuts.json). Liberation Sans, TrueType fonts embedded. Writes docs/v8_figure{1,4}.{pdf,png}."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("docs", exist_ok=True)
BLUE, ORANGE, GREY, GREEN = "#2a6fbb", "#d9822b", "#7f7f7f", "#3a8d5c"


def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
    def box(x, y, w, h, title, body, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8, fontweight="bold", color=col)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.6, linespacing=1.35)
    box(1, 22, 18, 20, "Learner log", "learners split by hash:\n70% build the graph\n30% held out\n(two halves)", GREY)
    box(23, 22, 22, 20, "Candidate representations", "pruning threshold\n$\\tau_E$ in {0, .05, .1, .2, .3}\n x path score in {direct,\nhop, product, max-min, hop-\npenalised lambda}: 40", BLUE)
    box(49, 22, 23, 20, "Criterion", "none: behavioural score\nfrom held-out learners\n(Algorithm 1, BCV)\nexpert: crowd scores\n(Junyi, evaluation only)", ORANGE)
    box(76, 22, 23, 20, "Certified selection", "switch from the declared\ndefault only if the lower\nbound of the gain is > 0\n(Algorithm 2); otherwise\nabstain", GREEN)
    box(1, 1, 31, 17, "Diagnostics", "value of grades with global, row\nand column nulls; usable share;\nunit-robust cut audit (Algorithm 3)", GREY)
    box(36, 1, 31, 17, "Evaluation, pre-registered", "prerequisite and next-concept\nrecommendation; 11 log graphs;\nsemi-synthetic worlds; Wikispeedia", ORANGE)
    box(71, 1, 28, 17, "Output (Algorithm 4)", "per use: stored threshold, path\nscore, cut or no cut, each with\nits held-out margin over the default", GREEN)
    for x0, x1 in ((19.8, 22.4), (45.8, 48.4), (72.8, 75.4)):
        ax.annotate("", xy=(x1, 32), xytext=(x0, 32), arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    ax.annotate("", xy=(85, 18.6), xytext=(87.5, 21.4), arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    fig.tight_layout(); fig.savefig("docs/v8_figure1.pdf"); fig.savefig("docs/v8_figure1.png", dpi=600); plt.close(fig)


def fig4():
    b = json.load(open("results/v22/bcv.json")); c = json.load(open("results/v22/cuts.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axs[0]
    for tag, col, mk, lab in (("junyi_transition", BLUE, "o", "Junyi transition"), ("junyi_copractice", ORANGE, "s", "Junyi co-practice")):
        g = b[tag]; f = g["folds"][0]; ks = list(f["select_rho"])
        x = [f["select_rho"][k] for k in ks]; y = [g["crowd"][k]["rho"] for k in ks]
        r = spearmanr(x, y).statistic
        ax.scatter(x, y, s=12, c=col, marker=mk, alpha=0.75, label=f"{lab} (Spearman {r:.2f})", lw=0)
        d = "0.2|hop"; ax.scatter([f["select_rho"][d]], [g["crowd"][d]["rho"]], s=40, facecolors="none", edgecolors="black", lw=0.9)
        ch = f["bcv"]; ax.scatter([f["select_rho"][ch]], [g["crowd"][ch]["rho"]], s=46, marker="*", c="black")
    ax.set_xlabel("Behavioural quality on held-out learners (Spearman rho)"); ax.set_ylabel("Crowd quality (Spearman rho)")
    ax.set_title("(a) 40 candidates, selection half of fold 1", fontsize=8, loc="left")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right"); ax.text(0.02, 0.97, "circle: crisp default; star: BCV choice", transform=ax.transAxes, fontsize=6.3, va="top")
    ax = axs[1]
    kr = c["kappa_real"]; ks = [1, 1.25, 1.5, 2, 3, 4, 5, 7, 10, 15, 20]
    for con, col, lab in (("co-practice", ORANGE, "real co-practice (33 cuts)"), ("transition", BLUE, "real transition (30 cuts)")):
        ax.plot(ks, [kr[con]["curve"][f"{k:g}"] for k in ks], "-o", ms=3, color=col, label=lab)
    ss = c["rules_semisynthetic"]; kk = [1, 1.5, 2, 3, 4, 5, 10, 20]
    for con, col, lab in (("co-practice", ORANGE, "semi-synthetic dense: BA"), ("transition", BLUE, "semi-synthetic sparse: BA")):
        ax.plot(kk, [ss[con]["kappa_curve_ba"][f"{k:g}"] for k in kk], "--", color=col, label=lab, lw=1)
    ax.axvline(2, color=GREY, lw=0.6, ls=":"); ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_xlabel("kappa"); ax.set_ylabel("Share of cuts (solid); BA (dashed)"); ax.set_ylim(0.2, 1.02)
    ax.set_title("(b) Share of decisions with kappa* >= kappa", fontsize=8, loc="left"); ax.legend(frameon=False, fontsize=6.3, loc="lower left")
    fig.tight_layout(); fig.savefig("docs/v8_figure4.pdf"); fig.savefig("docs/v8_figure4.png", dpi=600); plt.close(fig)


if __name__ == "__main__":
    fig1(); fig4()
