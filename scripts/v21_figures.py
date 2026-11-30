#!/usr/bin/env python3
"""Release 7.0.0 (IPM manuscript). Figures of the IPM manuscript, docs/v7_figure{1..5}.{pdf,png}.

Fig. 1 (new): design of the study, drawn for an educational-technology reader.
Fig. 2: semi-synthetic audit (was KBS Fig. 2, scripts/v16_figures.py fig2).
Fig. 3: value of grades of the Junyi transition graph against tau_E (was KBS Fig. 3, v16 fig4).
Fig. 4: usable share and the hop-penalised score (was KBS Fig. 4, v15 fig3).
Fig. 5 (new): threshold effect across minimum supports, from results/v21/ablation.json.
All text in Liberation Sans (metric-compatible with Arial), TrueType (Type 42) fonts embedded,
subscripts typeset; no number in Figs. 2-4 changes."""
from __future__ import annotations
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import v15_figures as F  # noqa: E402
import v16_figures as G  # noqa: E402
from v15_figures import plt, FancyBboxPatch, BLUE, ORANGE, AQUA, YELLOW, INK, INK2, GRID  # noqa: E402

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
SUBS = [(r"μ_E", r"$\mu_E$"), (r"τ_E", r"$\tau_E$"), (r"Q_F", r"$Q_F$"), (r"V_res", r"$V_{\rm res}$"),
        (r"V_marg", r"$V_{\rm marg}$"), (r"V_str", r"$V_{\rm str}$"), (r"α_c", r"$\alpha_c$"), (r"κ\*", r"$\kappa^*$"),
        (r"G_F", r"$G_F$"), (r"Π_F", r"$\Pi_F$")]
NAMES = {"figure2": "figure2", "figure4": "figure3", "figure3": "figure4"}


def _fix_text(fig):
    for t in fig.findobj(matplotlib.text.Text):
        s = t.get_text()
        if not s or "$" in s:
            continue
        for a, b in SUBS:
            s = re.sub(a, lambda m: b, s)
        t.set_text(s)


def save(fig, name):
    _fix_text(fig)
    out = NAMES.get(name, name)
    fig.savefig(f"docs/v7_{out}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"docs/v7_{out}.pdf", bbox_inches="tight")
    plt.close(fig)


F.save = save; G.save = save


def fig1():
    fig, ax = plt.subplots(figsize=(7.48, 3.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

    def box(x, y, w, h, title, lines, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=col, lw=1.3))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.4, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.0, "\n".join(lines), ha="center", va="top", fontsize=6.5, color=INK2, linespacing=1.4)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK2, mutation_scale=9))

    box(0.8, 12, 15.5, 26, "Learner log", ["ordered attempts", "on exercises or skills", "", "co-practice", "construction (dense)", "", "transition construction", "(sparse, pruned", "at $\\tau_E$)"], INK2)
    box(21, 27, 23, 21, "Graded prerequisite graph", ["edge $a \\to b$ with strength", "$\\mu_E(a,b)$ in (0, 1]", "", "value of grades:", "score on the graded graph", "minus score on its support"], BLUE)
    box(21, 1.5, 23, 21, "Uses in a learning system", ["prerequisite lookup", "(edge and path level)", "next-step recommendation", "(path level)", "curriculum grouping", "(partition level)"], AQUA)
    box(49, 27, 23, 21, "Decisions audited", ["where to threshold:", "pruning threshold, quantile", "cuts, radius $\\kappa^*$ over units", "how to compose a path:", "max-min, product, hop count,", "hop-penalised score"], ORANGE)
    box(49, 1.5, 23, 21, "Evidence", ["192 semi-synthetic graphs", "with a known answer", "23 graphs: 9 learner logs,", "1 curated repository", "crowd prerequisite scores,", "held-out learners"], YELLOW)
    box(77, 8, 22.2, 34, "Pre-deployment audit", ["per use: keep the grades,", "drop them, or keep", "them unmodified", "", "per cut: cut, keep the", "graded graph, or undecided", "", "per query type: path score", "and its held-out margin", "over hop count"], INK2)
    arrow(16.6, 30, 20.6, 36); arrow(16.6, 20, 20.6, 13); arrow(32.5, 26.6, 32.5, 23.0)
    arrow(44.4, 37.5, 48.6, 37.5); arrow(44.4, 12, 48.6, 12); arrow(60.5, 26.6, 60.5, 23.0)
    arrow(72.4, 37.5, 76.6, 33); arrow(72.4, 12, 76.6, 17)
    save(fig, "figure1")


def fig5():
    A = json.load(open("results/v21/ablation.json"))["transition"]
    taus = [0.0, 0.05, 0.1, 0.2, 0.3]; x = np.arange(len(taus))
    fig, axs = plt.subplots(1, 2, figsize=(7.48, 2.4), sharey=True)
    cols = {5: YELLOW, 10: AQUA, 20: BLUE, 50: ORANGE}; mks = {5: "v", 10: "s", 20: "o", 50: "D"}
    for ax, key, title in ((axs[0], "rho_hop", "(a) hop count"), (axs[1], "rho_product", "(b) product t-norm")):
        for s in (5, 10, 20, 50):
            y = [A[f"s={s}|min|tau={t}"][key] for t in taus]
            ax.plot(x, y, color=cols[s], marker=mks[s], ms=3.5, lw=1.2, label=f"support {s}" + (" (default)" if s == 20 else ""))
        ax.set_xticks(x, ["none", "0.05", "0.1", "0.2\n(default)", "0.3"]); ax.set_xlabel("pruning threshold $\\tau_E$")
        ax.set_title(title, fontsize=8, loc="left"); ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True)
    axs[0].set_ylabel("Spearman $\\rho$ with crowd score\n(1,954 annotated pairs)"); axs[1].legend(fontsize=6.8, loc="lower left")
    fig.tight_layout(w_pad=1.2); save(fig, "figure5")


if __name__ == "__main__":
    fig1(); G.fig2(); G.fig4(); F.fig3(); fig5()
    print("figures written")
