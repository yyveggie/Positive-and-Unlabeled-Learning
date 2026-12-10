"""LaTeX tables for the expanded deployable benchmark.

Reads the outputs of summarize_expanded.py. Writes the main-text table to
experiments/results/expanded_main_table.tex and splices the supplementary
tables into the paper's supplementary.tex (PU_PAPER_SOURCE) between GENERATED markers
(tools/splice_generated.py):

  expanded-datasets   the 21 tasks, their sources, sizes and priors
  expanded-bacc       balanced accuracy per dataset and method
  expanded-auc        AUC per dataset and method
  expanded-pairwise   mean differences among deployable methods, Holm marks
  expanded-tests      equivalence tests, theory tests, selection sensitivity

    .venv/bin/python experiments/src/make_expanded_tables.py [--no-splice]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from expanded_data import DATASETS, SOURCES  # noqa: E402
from summarize_expanded import DEPLOYABLE, ORACLE, PAIRS  # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")
CACHE = os.path.join(ROOT, "experiments", "features", "expanded_cache")
SCRIPT = "experiments/src/make_expanded_tables.py"

NAME = {"uasn": r"$U$-as-negative", "wce": "Weighted CE", "en": "Elkan--Noto",
        "bpu_sig": r"Balanced $P$-vs-$U$ (sigmoid)", "bbe_upu": r"BBE$\to$uPU",
        "bbe_nnpu": r"BBE$\to$nnPU", "bbe_imbpu": r"BBE$\to$ImbPU",
        "bbe_cvir": r"BBE$\to$CVIR", "bbe_dcpu": r"BBE$\to$DC-PU",
        "vpu_off": "VPU (official)", "holistic_off": "HolisticPU (official)",
        "bbe_distpu_off": r"BBE$\to$Dist-PU (official)",
        "upu": "uPU", "nnpu": "nnPU", "imbpu": "ImbPU", "cvir": "CVIR",
        "dcpu": "DC-PU", "distpu_off": "Dist-PU (official)"}
SHORT = {"uasn": "UN", "wce": "WCE", "en": "EN", "bpu_sig": "BPS", "bbe_upu": "B-uPU",
         "bbe_nnpu": "B-nn", "bbe_imbpu": "B-Imb", "bbe_cvir": "B-CV", "bbe_dcpu": "B-DC",
         "vpu_off": "VPU", "holistic_off": "Hol", "bbe_distpu_off": "B-Dist",
         "upu": "uPU", "nnpu": "nnPU", "imbpu": "Imb", "cvir": "CVIR", "dcpu": "DC",
         "distpu_off": "Dist"}
DNAME = {"breast": "Breast", "spambase": "Spambase", "mushroom": "Mushroom", "adult": "Adult",
         "bank": "Bank", "mnist": "MNIST", "cifar10": "CIFAR-10", "news20": "20 Newsgroups",
         "covertype": "Cover Type", "segment": "Image Segm.", "splice": "Splice",
         "pageblocks": "Page Blocks", "grid": "Grid Stability", "avila": "Avila",
         "fmnist": "Fashion-MNIST", "landsat": "Landsat", "shuttle": "Shuttle",
         "wine": "Wine", "concrete": "Concrete", "usps": "USPS", "letter": "Letter"}
CITE = {"original study": "--", "Kiryo 2017": r"\cite{kiryo2017nnpu}",
        "Bekker 2019": r"\cite{bekker2019sarem}", "Chen 2020": r"\cite{chen2020vpu}",
        "Ivanov 2020": r"\cite{ivanov2020dedpul}", "Garg 2021": r"\cite{garg2021bbe}",
        "Wang 2026": r"\cite{wang2026bench}"}


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def pfmt(p):
    return f"{p:.3f}" if p >= 0.001 else "$<0.001$"


def main_table(s):
    per = pd.DataFrame(s["per_method"]).set_index("method")
    dep = per.loc[DEPLOYABLE].sort_values("bacc", ascending=False)
    orc = per.loc[ORACLE].sort_values("bacc", ascending=False)
    best = {c: dep[c].max() for c in ("bacc", "worst_bacc", "auc", "auprc")}
    best_rank = dep.avg_rank.min()

    def row(m, r, oracle=False):
        cells = []
        for c in ("bacc", "avg_rank", "worst_bacc", "auc", "auprc"):
            if c == "avg_rank":
                v = "--" if oracle else f"{r[c]:.2f}"
                if not oracle and np.isclose(r[c], best_rank):
                    v = rf"\textbf{{{v}}}"
            else:
                v = f3(r[c])
                if not oracle and np.isclose(r[c], best[c]):
                    v = rf"\textbf{{{v}}}"
            cells.append(v)
        return f"{NAME[m]:32s} & " + " & ".join(cells) + r" \\"

    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Method & BA & Rank & Worst BA & AUC & AP \\", r"\midrule",
             r"\multicolumn{6}{@{}l}{\emph{Deployable}} \\"]
    lines += [row(m, r) for m, r in dep.iterrows()]
    lines += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Reference: true prior $\alpha^{\ast}$ supplied}} \\"]
    lines += [row(m, r, oracle=True) for m, r in orc.iterrows()]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def datasets_table(s):
    cells = pd.read_csv(os.path.join(RES, "expanded_cells.csv"))
    cells = cells[cells.track == "main"]
    prior = cells.groupby("dataset")[["alpha_true", "alpha_hat"]].mean()
    out = [r"\begin{table}[htbp]", r"\centering",
           r"\caption{The 21 tasks of the expanded benchmark. $n$ and $d$ are the rows used "
           r"(at most 8000, subsampled per seed) and the number of features; $\alpha^{\ast}$ is "
           r"the mean training prior and $\hat\alpha$ the mean BBE estimate over the 20 cells of "
           r"each dataset. Sources name a published PU benchmark that used the dataset; their "
           r"binarization is used where they state one.}",
           r"\label{tab:supp-expanded-datasets}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{@{}llp{0.33\textwidth}rrrr@{}}", r"\toprule",
           r"Dataset & Source & Positive class & $n$ & $d$ & $\alpha^{\ast}$ & $\hat\alpha$ \\",
           r"\midrule"]
    for ds in DATASETS:
        src, pos = SOURCES[ds]
        cite = "; ".join(CITE[p.strip()] for p in src.split(";"))
        d = np.load(os.path.join(CACHE, f"{ds}_s0.npz"))
        pos = pos.replace("2-7", "2--7")
        out.append(f"{DNAME[ds]} & {cite} & {pos} & {len(d['y'])} & {d['X'].shape[1]} & "
                   f"{prior.alpha_true[ds]:.3f} & {prior.alpha_hat[ds]:.3f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def per_dataset_table(s, metric, label, what):
    dm = pd.read_csv(os.path.join(RES, "expanded_dataset_means.csv"))
    piv = dm.pivot(index="dataset", columns="method", values=metric)
    cols = DEPLOYABLE + ORACLE
    head = " & ".join(SHORT[m] for m in cols)
    out = [r"\begin{landscape}", r"\begin{table}[p]", r"\centering",
           rf"\caption{{{what} per dataset after Lee--Liu selection from 24 configurations, "
           r"averaged over $c_{\mathrm{nom}}\in\{0.1,0.3,0.5,0.7\}$ and five seeds. The first "
           r"twelve columns are deployable; the last six receive the true prior. Boldface marks "
           r"the best deployable value per row. Abbreviations: UN $U$-as-negative, WCE weighted "
           r"CE, EN Elkan--Noto, BPS balanced $P$-vs-$U$ (sigmoid), B- BBE prior, Hol "
           r"HolisticPU, Imb ImbPU, DC DC-PU, Dist Dist-PU.}",
           rf"\label{{{label}}}", r"\scriptsize", r"\setlength{\tabcolsep}{1.7pt}",
           r"\begin{tabular}{@{}l" + "c" * len(DEPLOYABLE) + "|" + "c" * len(ORACLE) + "@{}}",
           r"\toprule", f"Dataset & {head} \\\\", r"\midrule"]
    for ds in DATASETS:
        best = piv.loc[ds, DEPLOYABLE].max()
        vals = []
        for m in cols:
            v = f3(piv.loc[ds, m])
            if m in DEPLOYABLE and np.isclose(piv.loc[ds, m], best):
                v = rf"\textbf{{{v}}}"
            vals.append(v)
        out.append(f"{DNAME[ds]} & " + " & ".join(vals) + r" \\")
    out.append(r"\midrule")
    out.append("Mean & " + " & ".join(f3(piv[m].mean()) for m in cols) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\end{landscape}"]
    return "\n".join(out)


def pairwise_table(s):
    pw = pd.read_csv(os.path.join(RES, "expanded_pairwise.csv"))
    order = s["rank_order"]
    d = {}
    for r in pw.itertuples():
        d[(r.a, r.b)] = (r.mean_diff, r.p_holm)
        d[(r.b, r.a)] = (-r.mean_diff, r.p_holm)
    head = " & ".join(SHORT[m] for m in order[:-1])
    out = [r"\begin{table}[htbp]", r"\centering",
           r"\caption{Pairwise contrasts among the twelve deployable methods, in average-rank "
           r"order: mean balanced-accuracy difference (row minus column, $\times100$) over the "
           r"21 dataset means. Boldface marks contrasts that survive Holm correction of the 66 "
           r"exact two-sided Wilcoxon signed-rank tests at $0.05$. Abbreviations as in "
           r"Table~\ref{tab:supp-expanded-bacc}.}",
           r"\label{tab:supp-expanded-pairwise}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{@{}l" + "r" * (len(order) - 1) + "@{}}", r"\toprule",
           f" & {head} \\\\", r"\midrule"]
    for i, a in enumerate(order):
        if i == 0:
            continue
        vals = []
        for j, b in enumerate(order[:-1]):
            if j >= i:
                vals.append("")
                continue
            diff, p = d[(a, b)]
            v = f"{100 * diff:+.1f}"
            vals.append(rf"$\mathbf{{{v}}}$" if p < 0.05 else f"${v}$")
        out.append(f"{SHORT[a]} & " + " & ".join(vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def tests_table(s):
    rows = []
    for k, v in s["equivalence"].items():
        a, b = k.split(" ", 1)[1].split(" vs ")
        nm = lambda m: SHORT[m] if m == "bpu_sig" else NAME[m]  # keeps the table within the text width
        rows.append((rf"{k.split()[0]}: {nm(a)} $-$ {nm(b)}",
                     f"${v['mean']:+.4f}$", f"$[{v['ci90'][0]:+.4f}, {v['ci90'][1]:+.4f}]$",
                     pfmt(v["p_holm"]), "equivalent" if v["equivalent"] else "not shown"))
    for k, v in s.get("T3", {}).items():
        rows.append((rf"T3: ImbPU at ${k}\alpha^{{\ast}}$ $-$ at $\alpha^{{\ast}}$",
                     f"${v['mean']:+.4f}$", f"$[{v['ci90'][0]:+.4f}, {v['ci90'][1]:+.4f}]$",
                     pfmt(v["p_holm"]), "equivalent" if v["equivalent"] else "not shown"))
    out = [r"\begin{table}[htbp]", r"\centering",
           r"\caption{Pre-specified equivalence and theory tests. Equivalence: two one-sided "
           r"paired $t$ tests on the 21 dataset-level differences in balanced accuracy, margin "
           r"$\pm0.01$, Holm-corrected within each family; the interval is the 90\% interval of "
           r"the mean difference. T1 and T2: one-sided Spearman tests across datasets, "
           r"Holm-corrected over uPU and nnPU. Abbreviations as in Table~\ref{tab:supp-expanded-bacc}.}",
           r"\label{tab:supp-expanded-tests}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{@{}lrlll@{}}", r"\toprule",
           r"Contrast & Mean & 90\% interval & Holm $p$ & Conclusion \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\midrule", r"Prediction & \multicolumn{2}{l}{Spearman $\rho$} & Holm $p$ & \\", r"\midrule"]
    for o in ("upu", "nnpu"):
        v = s["T1"][o]
        out.append(rf"T1 ({NAME[o]}): BBE gain rises as $\hat\alpha\to1/2$ & "
                   rf"\multicolumn{{2}}{{l}}{{${v['spearman']:+.2f}$}} & {pfmt(v['p_holm'])} & \\")
    for o in ("upu", "nnpu"):
        if "T2" in s:
            v = s["T2"][o]
            out.append(rf"T2 ({NAME[o]}): gain at $1.5\alpha^{{\ast}}$ falls with $\alpha^{{\ast}}$ & "
                       rf"\multicolumn{{2}}{{l}}{{${v['spearman']:+.2f}$}} & {pfmt(v['p_holm'])} & \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def _sgn(x):
    return "$0.000$" if abs(x) < 5e-4 else f"${x:+.3f}$".replace("+", "+").replace("-", "-")


def prior_sensitivity_table():
    pm = pd.read_csv(os.path.join(RES, "expanded_prior_summary.csv"))
    ba = pm.groupby(["obj", "factor"]).bacc.mean().unstack()
    auc = pm.groupby(["obj", "factor"]).auc.mean().unstack()
    n = pm.dataset.nunique()
    out = [r"\begin{table}[htbp]", r"\centering",
           rf"\caption{{Prior misspecification across five objectives. Each cell is the mean "
           rf"test balanced accuracy over {n} datasets and five seeds at "
           r"$c_{\mathrm{nom}}=0.5$ after PU-only model selection, with the objective given "
           r"$k\alpha$ in place of the true prior. The $\Delta$ columns give the change "
           r"relative to the true-prior condition in balanced accuracy and in test AUC.}",
           r"\label{tab:supp-prior-sensitivity}", r"\small", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{5}{c}{Balanced accuracy at} & \multicolumn{2}{c}{$\Delta$ bacc} & \multicolumn{2}{c}{$\Delta$ AUC} \\",
           r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
           r"Objective & $0.5\alpha$ & $0.75\alpha$ & $\alpha$ & $1.25\alpha$ & $1.5\alpha$ & $0.5\alpha$ & $1.5\alpha$ & $0.5\alpha$ & $1.5\alpha$ \\",
           r"\midrule"]
    for o, lab in [("upu", "uPU"), ("nnpu", "nnPU"), ("cvir", "CVIR"), ("dcpu", "DC-PU"), ("imbpu", "ImbPU")]:
        b, a = ba.loc[o], auc.loc[o]
        out.append(f"{lab} & " + " & ".join(f"{b[k]:.3f}" for k in (0.5, 0.75, 1.0, 1.25, 1.5))
                   + f" & {_sgn(b[0.5] - b[1.0])} & {_sgn(b[1.5] - b[1.0])}"
                   + f" & {_sgn(a[0.5] - a[1.0])} & {_sgn(a[1.5] - a[1.0])} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def prior_by_dataset_table():
    pm = pd.read_csv(os.path.join(RES, "expanded_prior_summary.csv"))
    ba = pm.pivot_table(index=["obj", "dataset"], columns="factor", values="bacc")
    auc = pm.pivot_table(index=["obj", "dataset"], columns="factor", values="auc")
    a = pm.groupby("dataset").alpha_true.mean().sort_values()
    out = [r"\begin{table}[htbp]", r"\centering",
           r"\caption{Change from the true-prior condition, by dataset in order of the true "
           r"prior (same runs as Table~\ref{tab:supp-prior-sensitivity}): uPU and nnPU at "
           r"$1.5\alpha$, and ImbPU at $0.5\alpha$. The cost-ratio identity predicts a "
           r"balanced-accuracy gain at $1.5\alpha$ for $\alpha<0.4$ and a loss above.}",
           r"\label{tab:supp-prior-by-dataset}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{@{}lcrrrrr@{}}", r"\toprule",
           r" & & \multicolumn{2}{c}{nnPU, $1.5\alpha$} & \multicolumn{2}{c}{uPU, $1.5\alpha$} & ImbPU, $0.5\alpha$ \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-7}",
           r"Dataset & $\alpha$ & $\Delta$ bacc & $\Delta$ AUC & $\Delta$ bacc & $\Delta$ AUC & $\Delta$ bacc \\",
           r"\midrule"]
    for ds, al in a.items():
        cells = []
        for o, k in (("nnpu", 1.5), ("upu", 1.5)):
            cells += [_sgn(ba.loc[(o, ds), k] - ba.loc[(o, ds), 1.0]),
                      _sgn(auc.loc[(o, ds), k] - auc.loc[(o, ds), 1.0])]
        cells.append(_sgn(ba.loc[("imbpu", ds), 0.5] - ba.loc[("imbpu", ds), 1.0]))
        out.append(f"{DNAME[ds]} & {al:.2f} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-splice", action="store_true")
    args = ap.parse_args()
    parts = {}
    if os.path.exists(os.path.join(RES, "expanded_prior_summary.csv")):
        parts["prior-sensitivity"] = prior_sensitivity_table()
        parts["prior-by-dataset"] = prior_by_dataset_table()
    summary = os.path.join(RES, "expanded_summary.json")
    if os.path.exists(summary):
        s = json.load(open(summary))
        with open(os.path.join(RES, "expanded_main_table.tex"), "w") as f:
            f.write(main_table(s) + "\n")
        parts.update({"expanded-datasets": datasets_table(s),
                      "expanded-bacc": per_dataset_table(s, "bacc", "tab:supp-expanded-bacc",
                                                         "Test balanced accuracy"),
                      "expanded-auc": per_dataset_table(s, "auc", "tab:supp-expanded-auc", "Test AUC"),
                      "expanded-pairwise": pairwise_table(s),
                      "expanded-tests": tests_table(s)})
    out = os.path.join(RES, "expanded_supp_tables.tex")
    with open(out, "w") as f:
        for k, v in parts.items():
            f.write(f"% ---- {k}\n{v}\n\n")
    print(f"wrote {os.path.basename(out)}: {', '.join(parts)}")
    if not args.no_splice:
        from splice_generated import splice
        for k, v in parts.items():
            splice(k, v, SCRIPT)
        print("spliced into supplementary.tex")


if __name__ == "__main__":
    main()
