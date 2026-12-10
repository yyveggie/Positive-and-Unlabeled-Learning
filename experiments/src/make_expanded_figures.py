"""Figures for the expanded deployable benchmark.

Reads the outputs of summarize_expanded.py and writes, in figures/ under PU_PAPER_SOURCE (else experiments/figures/):
  fig_cd_expanded.pdf  average ranks of the 12 deployable methods over 21
                       datasets; bars join methods that the pre-specified
                       exact Wilcoxon--Holm procedure does not separate.
  fig3_prior.pdf       prior misspecification on 21 datasets: (a) balanced
                       accuracy, (b) AUC, (c) the balanced-accuracy change at
                       1.5 alpha* against alpha*, where the cost-ratio identity
                       predicts a change of sign at alpha* = 0.4.

Needs matplotlib (not in the project .venv):
    <python with matplotlib and pandas> experiments/src/make_expanded_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
# Figures go to figures/ in the folder named by PU_PAPER_SOURCE (the manuscript
# sources); without that variable they go to experiments/figures.
OUT = os.path.join(os.environ.get("PU_PAPER_SOURCE") or HERE, "figures")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
PLUM, GOLD = "#8a5fa8", "#b07820"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#9a9892"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8.5, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2, "legend.frameon": False,
    "grid.color": "#e4e3df", "grid.linewidth": 0.5,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

LABEL = {
    "uasn": r"$U$-as-negative", "wce": "Weighted CE", "en": "Elkan–Noto",
    "bpu_sig": "Balanced P-vs-U (sigmoid)", "bbe_upu": r"BBE$\rightarrow$uPU",
    "bbe_nnpu": r"BBE$\rightarrow$nnPU", "bbe_imbpu": r"BBE$\rightarrow$ImbPU",
    "bbe_cvir": r"BBE$\rightarrow$CVIR", "bbe_dcpu": r"BBE$\rightarrow$DC-PU",
    "vpu_off": "VPU", "holistic_off": "HolisticPU",
    "bbe_distpu_off": r"BBE$\rightarrow$Dist-PU",
}
STYLE = [("upu", "uPU", ORANGE, "s", "-"), ("nnpu", "nnPU", BLUE, "o", "-"),
         ("cvir", "CVIR", AQUA, "^", "--"), ("dcpu", "DC-PU", PLUM, "D", "--"),
         ("imbpu", "ImbPU", GOLD, "v", ":")]


def fig_cd():
    s = json.load(open(os.path.join(R, "expanded_summary.json")))
    ranks = pd.Series(s["friedman"]["avg_rank"]).sort_values()
    k = len(ranks)
    pos = {m: i for i, m in enumerate(ranks.index)}
    cliques = sorted((sorted(pos[m] for m in c) for c in s["cliques"]),
                     key=lambda c: (c[0], c[-1]))
    lo, hi = np.floor(ranks.min()) - 0.1, np.ceil(ranks.max()) + 0.1
    half = (k + 1) // 2
    row_h, first_row = 0.105, -0.13 - 0.032 * max(1, len(cliques))
    pad = 3.6

    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(first_row - half * row_h - 0.10, 0.30)
    ax.axis("off")
    ax.plot([lo, hi], [0, 0], color=INK, lw=0.9, solid_capstyle="butt")
    for t in np.arange(np.ceil(lo), np.floor(hi) + 0.01, 1.0):
        ax.plot([t, t], [0, 0.04], color=INK, lw=0.8)
        ax.text(t, 0.06, f"{t:.0f}", ha="center", va="bottom", color=INK2, fontsize=7.5)
    ax.text((lo + hi) / 2, 0.19, "average rank over 21 datasets (lower is better)",
            ha="center", va="bottom", color=INK2, fontsize=7.5)
    for depth, c in enumerate(cliques):
        y = -0.04 - depth * 0.032
        a, b = ranks.iloc[c[0]], ranks.iloc[c[-1]]
        ax.plot([a - 0.04, b + 0.04], [y, y], color=ORANGE, lw=2.4,
                solid_capstyle="round", zorder=2)
    for i, m in enumerate(ranks.index):
        r = ranks[m]
        left = i < half
        row = i if left else (k - 1 - i)
        y = first_row - row * row_h
        edge = lo - 0.12 if left else hi + 0.12
        ax.plot([r, r], [0, y], color=INK, lw=0.7, zorder=1)
        ax.plot([r, edge], [y, y], color=INK, lw=0.7, zorder=1)
        txt = f"{LABEL[m]}  ({r:.2f})" if left else f"({r:.2f})  {LABEL[m]}"
        ax.text(edge - 0.08 if left else edge + 0.08, y, txt,
                ha="right" if left else "left", va="center", color=INK, fontsize=7.5)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig_cd_expanded.pdf"))
    plt.close(fig)
    print(f"fig_cd_expanded.pdf  k={k}  cliques={s['cliques']}")


def fig_prior():
    pm = pd.read_csv(os.path.join(R, "expanded_prior_summary.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    fig.subplots_adjust(wspace=0.42)
    curve = pm.groupby(["obj", "factor"])[["bacc", "auc"]].mean().reset_index()
    panels = [("bacc", "test balanced accuracy", "(a) threshold-dependent"),
              ("auc", "test AUC", "(b) threshold-free")]
    lo = min(curve.bacc.min(), curve.auc.min())
    hi = max(curve.bacc.max(), curve.auc.max())
    for ax, (metric, ylabel, title) in zip(axes[:2], panels):
        piv = curve.pivot(index="obj", columns="factor", values=metric)
        for base, lab, color, mk, ls in STYLE:
            g = piv.loc[base]
            ax.plot(g.index, g.values, color=color, marker=mk, ls=ls, lw=1.5, ms=4,
                    mec="white", mew=0.7, zorder=3, label=lab)
        ax.set_ylim(np.floor(lo * 20) / 20, np.ceil(hi * 20) / 20)
        ax.axvline(1.0, color=MUTED, lw=0.6, ls=":", zorder=1)  # the true prior
        ax.set_xlabel(r"prior supplied, $k\alpha^{\ast}$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", color=INK2)
        ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5])
        ax.set_xticklabels(["0.5", "", "1", "", "1.5"])
    axes[1].sharey(axes[0])
    axes[0].legend(loc="lower right", handlelength=2.0, borderpad=0.25, labelspacing=0.3)

    ax = axes[2]
    piv = pm.pivot_table(index=["obj", "dataset"], columns="factor", values="bacc")
    a = pm.groupby("dataset").alpha_true.mean()
    for base, lab, color, mk in [("upu", "uPU", ORANGE, "s"), ("nnpu", "nnPU", BLUE, "o")]:
        gain = (piv.loc[base][1.5] - piv.loc[base][1.0]).reindex(a.index)
        ax.scatter(a, gain, s=16, color=color, marker=mk, edgecolor="white",
                   linewidth=0.5, zorder=3, label=lab)
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    ax.axvline(0.4, color=MUTED, lw=0.6, ls=":", zorder=1)
    ax.annotate("predicted sign\nchange", (0.4, ax.get_ylim()[1]), color=MUTED,
                fontsize=6.8, xytext=(3, -14), textcoords="offset points")
    ax.set_xlabel(r"true prior $\alpha^{\ast}$")
    ax.set_ylabel(r"change in balanced accuracy")
    ax.set_title(r"(c) $1.5\alpha^{\ast}$ minus $\alpha^{\ast}$, per dataset", loc="left", color=INK2)
    ax.legend(loc="lower left", handletextpad=0.2, borderpad=0.2)
    for ax in axes:
        ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.savefig(os.path.join(OUT, "fig3_prior.pdf"))
    plt.close(fig)
    print("fig3_prior.pdf rebuilt from the 21-dataset prior track")


if __name__ == "__main__":
    fig_cd()
    fig_prior()
