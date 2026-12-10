"""Pre-specified analysis of the expanded deployable benchmark.

Implements "Expanded deployable benchmark" in experiments/statistical_analysis_plan.md:
PU-only selection (Lee--Liu), dataset-level means, Friedman/Iman--Davenport,
exact Wilcoxon signed-rank contrasts with Holm correction, a paired
hierarchical bootstrap, TOST equivalence tests E1--E3, and theory tests T1--T3
on the prior-misspecification track.

    .venv/bin/python experiments/src/summarize_expanded.py

Writes experiments/results/expanded_{selected,dataset_means,pairwise,
prior_summary}.csv and expanded_summary.json, and prints the main numbers.
"""
from __future__ import annotations

import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "reproducibility"))
from pu_only_selection import select_configurations  # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")
MAIN, PRIOR = os.path.join(RES, "expanded_results.csv"), os.path.join(RES, "expanded_prior_results.csv")
DEPLOYABLE = ["uasn", "wce", "en", "bpu_sig", "bbe_upu", "bbe_nnpu", "bbe_imbpu",
              "bbe_cvir", "bbe_dcpu", "vpu_off", "holistic_off", "bbe_distpu_off"]
ORACLE = ["upu", "nnpu", "imbpu", "cvir", "dcpu", "distpu_off"]
PAIRS = {"upu": "bbe_upu", "nnpu": "bbe_nnpu", "imbpu": "bbe_imbpu",
         "cvir": "bbe_cvir", "dcpu": "bbe_dcpu", "distpu_off": "bbe_distpu_off"}
LABEL = {"uasn": "U-as-negative", "wce": "Weighted CE", "en": "Elkan--Noto",
         "bpu_sig": "Balanced P-vs-U (sigmoid)", "bbe_upu": "BBE->uPU",
         "bbe_nnpu": "BBE->nnPU", "bbe_imbpu": "BBE->ImbPU", "bbe_cvir": "BBE->CVIR",
         "bbe_dcpu": "BBE->DC-PU", "vpu_off": "VPU (official)",
         "holistic_off": "HolisticPU (official)", "bbe_distpu_off": "BBE->Dist-PU (official)",
         "upu": "uPU", "nnpu": "nnPU", "imbpu": "ImbPU", "cvir": "CVIR", "dcpu": "DC-PU",
         "distpu_off": "Dist-PU (official)"}
CELL = ["dataset", "c", "seed", "method"]
MARGIN, B, RNG_SEED = 0.01, 10_000, 20261208


# ---------------------------------------------------------------- selection
def select(df, criterion="crit_leeliu"):
    rows = df.astype(str).to_dict("records")
    keep = select_configurations(rows, CELL, criterion)
    out = pd.DataFrame(keep)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


# ------------------------------------------------------------------ tests
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[j]))
        adj[j] = running
    return adj


def wilcoxon_exact(d):
    """Two-sided exact signed-rank test; zeros dropped, ties by mid-ranks.
    The null distribution is enumerated over all sign assignments (by
    dynamic programming on doubled ranks), so it is exact with ties."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return dict(n=0, w_plus=0.0, p=1.0)
    r2 = (2 * stats.rankdata(np.abs(d))).astype(int)  # doubled mid-ranks
    w2 = int(r2[d > 0].sum())
    total = int(r2.sum())
    dist = np.zeros(total + 1)
    dist[0] = 1.0
    for r in r2:  # each rank enters the positive sum at most once
        shifted = np.zeros_like(dist)
        shifted[r:] = dist[:-r]
        dist = dist + shifted
    dist /= dist.sum()
    mean = total / 2
    dev = abs(w2 - mean)
    sums = np.arange(total + 1)
    p = float(dist[np.abs(sums - mean) >= dev - 1e-9].sum())
    return dict(n=n, w_plus=w2 / 2, p=min(1.0, p))


def tost(d, margin=MARGIN):
    d = np.asarray(d, float)
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    t_lo, t_hi = (m + margin) / se, (m - margin) / se
    p = max(1 - stats.t.cdf(t_lo, n - 1), stats.t.cdf(t_hi, n - 1))
    half = stats.t.ppf(0.95, n - 1) * se
    return dict(n=n, mean=m, ci90=[m - half, m + half], p=float(p))


def friedman(mat):
    """mat: datasets x methods (higher is better)."""
    n, k = mat.shape
    chi2, p = stats.friedmanchisquare(*mat.T)
    ff = (n - 1) * chi2 / (n * (k - 1) - chi2)
    p_ff = 1 - stats.f.cdf(ff, k - 1, (k - 1) * (n - 1))
    ranks = stats.rankdata(-mat, axis=1).mean(0)
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    return dict(n_datasets=n, k=k, chi2=chi2, p=p, iman_davenport_F=ff,
                df=[k - 1, (k - 1) * (n - 1)], p_F=p_ff,
                avg_rank=dict(zip(range(k), ranks)), nemenyi_cd=cd)


def cliques(order, separated):
    """Maximal runs of consecutive methods (in rank order) with no separated pair."""
    out = []
    for i in range(len(order)):
        j = i
        while j + 1 < len(order) and all(
                (order[a], order[j + 1]) not in separated for a in range(i, j + 1)):
            j += 1
        if j > i and not any(i >= s and j <= e for s, e in out):
            out.append((i, j))
    return [[order[a] for a in range(s, e + 1)] for s, e in out]


# -------------------------------------------------------------- bootstrap
def hier_boot(sel, methods, metric="bacc", reps=B, seed=RNG_SEED):
    """Paired three-level bootstrap of the equally weighted dataset mean:
    datasets, then c_nom within dataset, then seeds within (dataset, c_nom)."""
    ds = sorted(sel.dataset.unique()); cs = sorted(sel.c.unique()); ss = sorted(sel.seed.unique())
    arr = np.full((len(methods), len(ds), len(cs), len(ss)), np.nan)
    idx = {m: i for i, m in enumerate(methods)}
    for r in sel[sel.method.isin(methods)].itertuples():
        arr[idx[r.method], ds.index(r.dataset), cs.index(r.c), ss.index(r.seed)] = getattr(r, metric)
    rng = np.random.default_rng(seed)
    D, C, S = len(ds), len(cs), len(ss)
    out = np.empty((reps, len(methods)))
    for b in range(reps):
        di = rng.integers(0, D, D)
        ci = rng.integers(0, C, (D, C))
        si = rng.integers(0, S, (D, C, S))
        vals = arr[:, di[:, None, None], ci[:, :, None], si]
        out[b] = np.nanmean(vals.reshape(len(methods), -1), axis=1)
    return out


# ------------------------------------------------------------- prior track
def analyze_prior():
    """Track B: prior misspecification on the 21 datasets (tests T2 and T3)."""
    out = {}
    pr = select(pd.read_csv(PRIOR))
    pr["obj"] = pr.method.str.rsplit("_x", n=1).str[0]
    pm = pr.groupby(["obj", "factor", "dataset"])[["bacc", "auc", "alpha_true"]].mean().reset_index()
    pm.to_csv(os.path.join(RES, "expanded_prior_summary.csv"), index=False)
    piv = pm.pivot_table(index=["obj", "dataset"], columns="factor", values="bacc")
    a_true = pm.groupby("dataset").alpha_true.mean()
    t2 = {}
    for o in ("upu", "nnpu"):
        gain = (piv.loc[o][1.5] - piv.loc[o][1.0]).reindex(a_true.index)
        r, p = stats.spearmanr(a_true, gain, alternative="less")
        low = gain[a_true < 0.4]; high = gain[a_true >= 0.4]
        t2[o] = dict(spearman=float(r), p=float(p),
                     mean_gain_alpha_below_0_4=float(low.mean()), n_below=int(len(low)),
                     positive_below=int((low > 0).sum()),
                     mean_gain_alpha_at_least_0_4=float(high.mean()), n_at_least=int(len(high)),
                     negative_at_least=int((high < 0).sum()),
                     loss_at_half_prior=int(((piv.loc[o][0.5] - piv.loc[o][1.0]) < 0).sum()),
                     n=int(len(gain)))
    for k, ph in zip(t2, holm([v["p"] for v in t2.values()])):
        t2[k]["p_holm"] = float(ph)
    out["T2"] = t2
    t3 = {}
    for k in (0.5, 0.75):
        t3[str(k)] = tost((piv.loc["imbpu"][k] - piv.loc["imbpu"][1.0]).to_numpy())
    for k, ph in zip(t3, holm([v["p"] for v in t3.values()])):
        t3[k]["p_holm"] = float(ph); t3[k]["equivalent"] = bool(ph < 0.05)
    out["T3"] = t3
    out["prior_curve"] = (pm.groupby(["obj", "factor"])[["bacc", "auc"]].mean()
                              .round(4).reset_index().to_dict("records"))
    for o in ("upu", "nnpu"):
        out["T2"][o]["mean_gain"] = float((piv.loc[o][1.5] - piv.loc[o][1.0]).mean())
        auc = pm.pivot_table(index=["obj", "dataset"], columns="factor", values="auc")
        out["T2"][o]["mean_auc_change"] = float((auc.loc[o][1.5] - auc.loc[o][1.0]).mean())
    return out


# ------------------------------------------------------------------- main
def main():
    raw = pd.read_csv(MAIN)
    n_cells = raw.groupby(["dataset", "c", "seed"]).ngroups
    sel = select(raw)
    sel.to_csv(os.path.join(RES, "expanded_selected.csv"), index=False)
    metrics = ["bacc", "auc", "auprc", "f1", "ece"]
    dmean = sel.groupby(["method", "dataset"])[metrics].mean().reset_index()
    dmean.to_csv(os.path.join(RES, "expanded_dataset_means.csv"), index=False)
    summary = dict(cells=n_cells, rows=len(raw))

    # --- primary family
    wide = dmean.pivot(index="dataset", columns="method", values="bacc")
    complete = wide[DEPLOYABLE].dropna()
    summary["complete_datasets"] = len(complete)
    fr = friedman(complete.to_numpy())
    fr["avg_rank"] = {DEPLOYABLE[i]: r for i, r in fr["avg_rank"].items()}
    summary["friedman"] = fr

    boot = hier_boot(sel, DEPLOYABLE)
    means = complete.mean()
    leader = means.idxmax()
    rows = []
    for a, b in combinations(DEPLOYABLE, 2):
        d = (complete[a] - complete[b]).to_numpy()
        w = wilcoxon_exact(d)
        bd = boot[:, DEPLOYABLE.index(a)] - boot[:, DEPLOYABLE.index(b)]
        rows.append(dict(a=a, b=b, mean_diff=d.mean(), wins_a=int((d > 0).sum()),
                         wins_b=int((d < 0).sum()), n=w["n"], w_plus=w["w_plus"], p=w["p"],
                         boot_lo=np.percentile(bd, 2.5), boot_hi=np.percentile(bd, 97.5)))
    pw = pd.DataFrame(rows)
    pw["p_holm"] = holm(pw.p)
    pw.to_csv(os.path.join(RES, "expanded_pairwise.csv"), index=False)
    separated = {(r.a, r.b) for r in pw.itertuples() if r.p_holm < 0.05}
    separated |= {(b, a) for a, b in separated}
    order = sorted(DEPLOYABLE, key=lambda m: fr["avg_rank"][m])
    summary["rank_order"] = order
    summary["cliques"] = cliques(order, separated)
    summary["n_separated_pairs"] = len(separated) // 2
    summary["leader"] = dict(method=leader, mean=means[leader],
                             separated_from_all=all((leader, m) in separated
                                                    for m in DEPLOYABLE if m != leader))
    li = DEPLOYABLE.index(leader)
    summary["vs_leader"] = {m: dict(diff=float(means[m] - means[leader]),
                                    ci=[float(np.percentile(boot[:, DEPLOYABLE.index(m)] - boot[:, li], q))
                                        for q in (2.5, 97.5)])
                            for m in DEPLOYABLE if m != leader}

    # --- per-method summary (deployable and oracle)
    allm = DEPLOYABLE + ORACLE
    per = []
    for m in allm:
        sub = dmean[dmean.method == m]
        per.append(dict(method=m, label=LABEL[m], tier="deployable" if m in DEPLOYABLE else "oracle",
                        bacc=sub.bacc.mean(), auc=sub.auc.mean(), auprc=sub.auprc.mean(),
                        f1=sub.f1.mean(), ece=sub.ece.mean(),
                        worst_bacc=sub.bacc.min(), worst_dataset=sub.loc[sub.bacc.idxmin(), "dataset"],
                        avg_rank=fr["avg_rank"].get(m, np.nan),
                        n_datasets=len(sub)))
    summary["per_method"] = per

    # --- cost of estimating the prior (BBE minus true prior), per objective
    boot_all = hier_boot(sel, list(PAIRS) + list(PAIRS.values()))
    names = list(PAIRS) + list(PAIRS.values())
    cost = {}
    for o, dpl in PAIRS.items():
        diff = wide[dpl] - wide[o]
        bd = boot_all[:, names.index(dpl)] - boot_all[:, names.index(o)]
        auc = dmean.pivot(index="dataset", columns="method", values="auc")
        cost[o] = dict(bacc=float(diff.mean()), ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                       auc=float((auc[dpl] - auc[o]).mean()),
                       datasets_bbe_better=int((diff > 0).sum()))
    summary["bbe_minus_true_prior"] = cost

    # --- equivalence family E1--E3 (Holm)
    fam = {"E1 bpu_sig vs bbe_imbpu": ("bpu_sig", "bbe_imbpu"),
           "E2 bbe_imbpu vs imbpu": ("bbe_imbpu", "imbpu"),
           "E3 bpu_sig vs imbpu": ("bpu_sig", "imbpu")}
    eq = {k: tost((wide[a] - wide[b]).dropna().to_numpy()) for k, (a, b) in fam.items()}
    for k, ph in zip(eq, holm([v["p"] for v in eq.values()])):
        eq[k]["p_holm"] = float(ph); eq[k]["equivalent"] = bool(ph < 0.05)
    summary["equivalence"] = eq

    # --- T1: BBE-minus-true difference vs movement toward one half
    cells = sel.drop_duplicates(["dataset", "c", "seed"])[["dataset", "c", "seed", "alpha_true", "alpha_hat"]].copy()
    cells["toward_half"] = (cells.alpha_true - 0.5).abs() - (cells.alpha_hat - 0.5).abs()
    dm = cells.groupby("dataset")[["toward_half", "alpha_true", "alpha_hat"]].mean()
    t1 = {}
    for o in ("upu", "nnpu"):
        y = (wide[PAIRS[o]] - wide[o]).reindex(dm.index)
        r, p = stats.spearmanr(dm.toward_half, y, alternative="greater")
        ya = (dmean.pivot(index="dataset", columns="method", values="auc")[PAIRS[o]]
              - dmean.pivot(index="dataset", columns="method", values="auc")[o]).reindex(dm.index)
        t1[o] = dict(spearman=float(r), p=float(p), mean_abs_dbacc=float(y.abs().mean()),
                     mean_abs_dauc=float(ya.abs().mean()))
    for k, ph in zip(t1, holm([v["p"] for v in t1.values()])):
        t1[k]["p_holm"] = float(ph)
    summary["T1"] = t1
    summary["bbe_by_dataset"] = dm.round(4).reset_index().to_dict("records")

    # --- selection-criterion sensitivity
    sens = {}
    for crit in ("crit_nnpurisk", "crit_puauc"):
        s2 = select(raw, crit)
        m2 = s2.groupby(["method", "dataset"]).bacc.mean().unstack(0)[DEPLOYABLE].mean()
        sens[crit] = dict(leader=m2.idxmax(), spearman_with_leeliu=float(stats.spearmanr(m2, means[DEPLOYABLE])[0]),
                          means={k: float(v) for k, v in m2.items()})
    summary["selection_sensitivity"] = sens

    if os.path.exists(PRIOR):
        summary.update(analyze_prior())

    with open(os.path.join(RES, "expanded_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    report(summary, pw)


def report(s, pw):
    print(f"cells {s['cells']}, rows {s['rows']}, complete datasets {s['complete_datasets']}")
    fr = s["friedman"]
    print(f"Friedman chi2={fr['chi2']:.2f} p={fr['p']:.2e}; Iman-Davenport F={fr['iman_davenport_F']:.2f}"
          f" df={fr['df']} p={fr['p_F']:.2e}; Nemenyi CD={fr['nemenyi_cd']:.2f}")
    print("\nmethod                         tier        BA     AUC    AP     rank  worst")
    for r in s["per_method"]:
        print(f"{r['label']:30s} {r['tier']:10s} {r['bacc']:.3f}  {r['auc']:.3f}  {r['auprc']:.3f}"
              f"  {r['avg_rank']:5.2f} {r['worst_bacc']:.3f} ({r['worst_dataset']})")
    print(f"\nleader {s['leader']}; separated pairs {s['n_separated_pairs']}/66")
    print("cliques:", s["cliques"])
    print("\nBBE minus true prior:", json.dumps(s["bbe_minus_true_prior"], indent=None, default=float))
    print("equivalence:", json.dumps(s["equivalence"], default=float))
    print("T1:", json.dumps(s["T1"], default=float))
    if "T2" in s:
        print("T2:", json.dumps(s["T2"], default=float))
        print("T3:", json.dumps(s["T3"], default=float))
    print("selection sensitivity:", {k: v["leader"] for k, v in s["selection_sensitivity"].items()})
    print("\nsmallest Holm p:")
    print(pw.sort_values("p_holm").head(12).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--prior-only"]:
        res = analyze_prior()
        print(json.dumps({k: res[k] for k in ("T2", "T3")}, indent=1, default=float))
    else:
        main()
