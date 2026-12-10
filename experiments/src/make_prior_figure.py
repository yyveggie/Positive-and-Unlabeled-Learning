from __future__ import annotations

import os
import matplotlib as mpl
import matplotlib.pyplot as plt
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

STYLE = [("upu", "uPU", ORANGE, "s", "-"), ("nnpu", "nnPU", BLUE, "o", "-"),
         ("cvir", "CVIR", AQUA, "^", "--"), ("dcpu", "DC-PU", PLUM, "D", "--"),
         ("imbpu", "ImbPU", GOLD, "v", ":")]


def pick(df, key):
    return df.loc[df.groupby(key)["crit_leeliu"].idxmax()]


def load():
    old = pd.read_csv(os.path.join(R, "e3_results.csv"))
    old["base"] = old.method.str.rsplit("_x", n=1).str[0]
    old["factor"] = old.method.str.rsplit("_x", n=1).str[1].astype(float)
    old = pick(old, ["dataset", "seed", "method"])
    new = pick(pd.read_csv(os.path.join(R, "gap_prior_results.csv")),
               ["dataset", "seed", "method"])
    cols = ["base", "factor", "bacc", "auc"]
    return pd.concat([old[cols], new[cols]], ignore_index=True)


def main():
    # Balanced accuracy depends on the decision threshold, AUC does not; plotting
    # both separates a threshold shift from a change in ranking. The panels share
    # one vertical scale (both metrics run from chance 0.5 to 1) so that equal
    # heights mean equal changes.
    d = load()
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), sharey=True)
    fig.subplots_adjust(wspace=0.22)
    panels = [("bacc", "test balanced accuracy", "(a) threshold-dependent"),
              ("auc", "test AUC", "(b) threshold-free")]

    for ax, (metric, ylabel, title) in zip(axes, panels):
        piv = d.pivot_table(index="base", columns="factor", values=metric,
                            aggfunc="mean")
        for base, lab, color, mk, ls in STYLE:
            g = piv.loc[base]
            ax.plot(g.index, g.values, color=color, marker=mk, ls=ls, lw=1.5,
                    ms=4, mec="white", mew=0.7, zorder=3, label=lab)
        ax.set_ylim(0.55, 0.96)
        ax.axvline(1.0, color=MUTED, lw=0.6, ls=":", zorder=1)
        ax.annotate("true prior", (1.0, ax.get_ylim()[0]), color=MUTED,
                    fontsize=6.8, xytext=(3, 4), textcoords="offset points")
        ax.set_xlabel(r"prior supplied to the method, $k\alpha$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", color=INK2)
        ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5])
        ax.tick_params(axis="y", labelleft=True)
        ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(loc="lower right", handlelength=2.0, borderpad=0.25,
                   labelspacing=0.3)

    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig3_prior.pdf"))
    plt.close(fig)
    print("fig3_prior.pdf rebuilt: balanced accuracy and AUC for five objectives")


if __name__ == "__main__":
    main()
