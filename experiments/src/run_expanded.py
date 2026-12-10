"""Expanded deployable benchmark: 21 datasets, 24 configurations per method.

Design, hypotheses and analysis are fixed in experiments/statistical_analysis_plan.md
("Expanded deployable benchmark"). Two tracks:

  main   21 datasets x c_nom {0.1, 0.3, 0.5, 0.7} x 5 seeds; 12 deployable
         methods and 6 true-prior references; 24 configurations each.
  prior  21 datasets x 5 seeds at c_nom = 0.5; uPU, nnPU, ImbPU, CVIR, DC-PU
         given k * alpha for k in {0.5, 0.75, 1, 1.25, 1.5}; the earlier
         four-point grid.

Every row is one trained configuration with its PU-only validation criteria,
labelled-validation diagnostics, and test metrics. Selection happens later,
in summarize_expanded.py. Cells run in parallel and the run resumes: a cell
is skipped when experiments/results/expanded_cells.csv marks it done.

    .venv/bin/python experiments/src/run_expanded.py --workers 6
    .venv/bin/python experiments/src/run_expanded.py --smoke
"""
from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing as mp
import os
import sys
import time
import traceback
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "methods"))

RESULTS = os.path.join(ROOT, "experiments", "results")
CACHE = os.path.join(ROOT, "experiments", "features", "expanded_cache")
OUT = {"main": os.path.join(RESULTS, "expanded_results.csv"),
       "prior": os.path.join(RESULTS, "expanded_prior_results.csv")}
CELLS = os.path.join(RESULTS, "expanded_cells.csv")
FAILS = os.path.join(RESULTS, "expanded_failures.csv")
LOG = os.path.join(RESULTS, "expanded_run.log")

CS = (0.1, 0.3, 0.5, 0.7)
SEEDS = (0, 1, 2, 3, 4)
FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5)
SELF_GRID = [(lr, wd) for lr in (1e-2, 1e-3) for wd in (0.0, 1e-4)]
SELF_WIDTHS, SELF_EPOCHS = (32, 128), (10, 25, 50)
VPU_WIDTHS, VPU_EPOCHS = (150, 600), (10, 25, 50)
DIST_WIDTHS, DIST_EPOCHS = (32, 128), (12, 30, 60)
HOL_WIDTHS, HOL_EPOCHS = (0.5, 2.0), (6, 15, 30)

# name, tier, base objective, prior supplied ("bbe", "true" or None)
MAIN_METHODS = [
    ("uasn", "deployable", "uasn", None),
    ("wce", "deployable", "wce", None),
    ("en", "deployable", "en", None),
    ("bpu_sig", "deployable", "bpu_sig", None),
    ("bbe_upu", "deployable", "upu", "bbe"),
    ("bbe_nnpu", "deployable", "nnpu", "bbe"),
    ("bbe_imbpu", "deployable", "imbpu", "bbe"),
    ("bbe_cvir", "deployable", "cvir", "bbe"),
    ("bbe_dcpu", "deployable", "dcpu", "bbe"),
    ("vpu_off", "deployable", "vpu", None),
    ("holistic_off", "deployable", "holistic", None),
    ("bbe_distpu_off", "deployable", "distpu", "bbe"),
    ("upu", "oracle", "upu", "true"),
    ("nnpu", "oracle", "nnpu", "true"),
    ("imbpu", "oracle", "imbpu", "true"),
    ("cvir", "oracle", "cvir", "true"),
    ("dcpu", "oracle", "dcpu", "true"),
    ("distpu_off", "oracle", "distpu", "true"),
]
PRIOR_METHODS = ("upu", "nnpu", "imbpu", "cvir", "dcpu")
ROWS_PER_CELL = {"main": 24 * len(MAIN_METHODS),
                 "prior": len(SELF_GRID) * len(FACTORS) * len(PRIOR_METHODS)}

FIELDS = ["track", "dataset", "c", "seed", "method", "tier", "base", "factor",
          "lr", "wd", "hidden", "epoch", "cfg", "alpha_true", "alpha_hat",
          "alpha_used", "thr", "crit_leeliu", "crit_puauc", "crit_nnpurisk",
          "crit_f1hat", "val_f1", "val_bacc", "bacc", "f1", "auc", "auprc",
          "f1_bestthr", "thr_best", "precision", "recall", "fnr", "fpr", "gap",
          "pred_rate", "ece", "brier", "secs"]
CELL_FIELDS = ["track", "dataset", "c", "seed", "rows", "failures", "alpha_true",
               "alpha_hat", "secs"]
FAIL_FIELDS = ["track", "dataset", "c", "seed", "method", "config", "error"]

# Most expensive first, so the slowest cells do not form the tail.
COST_ORDER = ["fmnist", "mnist", "cifar10", "news20", "usps", "splice", "adult",
              "mushroom", "covertype", "bank", "letter", "grid", "avila",
              "shuttle", "landsat", "spambase", "wine", "pageblocks", "segment",
              "concrete", "breast"]


def cache_path(ds, seed):
    return os.path.join(CACHE, f"{ds}_s{seed}.npz")


def build_cache(datasets, seeds):
    from expanded_data import load_expanded
    os.makedirs(CACHE, exist_ok=True)
    for ds, seed in itertools.product(datasets, seeds):
        path = cache_path(ds, seed)
        if not os.path.exists(path):
            X, y = load_expanded(ds, 8000, seed)
            np.savez_compressed(path, X=X, y=y)


def prepare(ds, c, seed):
    """The shared protocol of run_ext.prepare, on the cached subsample."""
    from sklearn.model_selection import train_test_split
    from pu_lib import PUData, make_pu
    d = np.load(cache_path(ds, seed))
    X, y = d["X"], d["y"]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4,
                                                stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5,
                                              stratify=y_tmp, random_state=seed)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-9
    X_tr, X_va, X_te = (X_tr - mu) / sd, (X_va - mu) / sd, (X_te - mu) / sd
    pu_tr = make_pu(X_tr, y_tr, c, "scar", seed)
    pu_va = make_pu(X_va, y_va, c, "scar", seed + 1000)
    n_hold = max(1, len(pu_tr.X_p) // 5)
    pu_fit = PUData(pu_tr.X_p[:-n_hold], pu_tr.X_u, pu_tr.y_u,
                    pu_tr.alpha_true, pu_tr.c)
    return pu_tr, pu_fit, pu_tr.X_p[-n_hold:], pu_va, (X_va, y_va), (X_te, y_te)


def score_row(pred, method, a_hat, Xp_hold, pu_va, val, test):
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from pu_lib import criteria_from_scores, metrics_from_scores
    thr = 0.5
    if method == "en":
        thr = 0.5 * float(np.clip(np.asarray(pred.proba(Xp_hold)).mean(), 1e-3, 1.0))
    (X_va, y_va), (X_te, y_te) = val, test
    crit = criteria_from_scores(pred.proba(pu_va.X_p), pred.proba(pu_va.X_u),
                                alpha=a_hat, threshold=thr)
    p_va = np.asarray(pred.proba(X_va))
    row = dict(thr=thr, **crit,
               val_f1=f1_score(y_va, p_va > thr, zero_division=0),
               val_bacc=balanced_accuracy_score(y_va, p_va > thr),
               **metrics_from_scores(np.asarray(pred.proba(X_te)), y_te, thr,
                                     extended=True))
    return {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v)
            for k, v in row.items()}


def configs(base, alpha, a_hat, ctx):
    """Yield (config fields, predictor, secs) for the method's 24 configurations."""
    import pu_expanded as px
    pu_fit, pu_va, seed = ctx["pu_fit"], ctx["pu_va"], ctx["seed"]
    if base == "vpu":
        from official_adapters import OFFICIAL_GRID
        for cfg, h in itertools.product(OFFICIAL_GRID["vpu_off"], VPU_WIDTHS):
            t0 = time.time()
            preds = px.train_vpu(pu_fit, pu_va, seed, cfg["lr"], cfg["lam"], h, VPU_EPOCHS)
            secs = (time.time() - t0) / len(preds)
            for ep, pred in preds.items():
                yield dict(lr=cfg["lr"], hidden=h, epoch=ep, cfg=f"lam{cfg['lam']}"), pred, secs
    elif base == "distpu":
        from official_adapters import OFFICIAL_GRID
        for cfg, h, ep in itertools.product(OFFICIAL_GRID["distpu_off"], DIST_WIDTHS, DIST_EPOCHS):
            t0 = time.time()
            pred = px.train_distpu(pu_fit, alpha, seed, cfg["warm_lr"], cfg["co_mixup"], h, ep)
            yield (dict(lr=cfg["warm_lr"], hidden=h, epoch=ep, cfg=f"co_mixup{cfg['co_mixup']}"),
                   pred, time.time() - t0)
    elif base == "holistic":
        from official_adapters import OFFICIAL_GRID
        for cfg, w in itertools.product(OFFICIAL_GRID["holistic_off"], HOL_WIDTHS):
            t0 = time.time()
            preds = px.train_holistic(pu_fit, seed, cfg["lr"], cfg["warm_epochs"], w, HOL_EPOCHS)
            secs = (time.time() - t0) / len(preds)
            for ep, pred in preds.items():
                yield (dict(lr=cfg["lr"], hidden=f"x{w}", epoch=ep,
                            cfg=f"warm{cfg['warm_epochs']}"), pred, secs)
    else:
        widths, epochs = ctx.get("widths", SELF_WIDTHS), ctx.get("epochs", SELF_EPOCHS)
        for (lr, wd), h in itertools.product(SELF_GRID, widths):
            t0 = time.time()
            snaps = px.train_self(pu_fit, base, alpha, lr, wd, seed, h, epochs)
            secs = (time.time() - t0) / len(snaps)
            for ep, pred in snaps.items():
                yield dict(lr=lr, wd=wd, hidden=h, epoch=ep), pred, secs


def run_cell(task):
    track, ds, c, seed = task
    import torch
    from pu_lib import bbe_alpha
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    t_cell = time.time()
    pu_tr, pu_fit, Xp_hold, pu_va, val, test = prepare(ds, c, seed)
    a_true = float(pu_tr.alpha_true)
    a_hat = float(bbe_alpha(pu_fit, seed))
    ctx = dict(pu_fit=pu_fit, pu_va=pu_va, seed=seed)
    common = dict(track=track, dataset=ds, c=c, seed=seed,
                  alpha_true=round(a_true, 5), alpha_hat=round(a_hat, 5))
    if track == "main":
        jobs = [(name, tier, base, {"bbe": a_hat, "true": a_true}.get(src), "")
                for name, tier, base, src in MAIN_METHODS]
    else:
        ctx.update(widths=(64,), epochs=(50,))
        jobs = [(f"{base}_x{k}", "oracle", base, min(0.999, k * a_true), k)
                for base, k in itertools.product(PRIOR_METHODS, FACTORS)]
    rows, fails = [], []
    for name, tier, base, alpha, factor in jobs:
        try:
            for cfg, pred, secs in configs(base, alpha if alpha is not None else 0.0,
                                           a_hat, ctx):
                row = dict(common, method=name, tier=tier, base=base, factor=factor,
                           alpha_used="" if alpha is None else round(alpha, 5),
                           secs=round(secs, 2), **cfg)
                row.update(score_row(pred, base, a_hat, Xp_hold, pu_va, val, test))
                rows.append(row)
        except Exception as e:  # keep the cell; record what failed
            fails.append(dict(track=track, dataset=ds, c=c, seed=seed, method=name,
                              config="", error=f"{type(e).__name__}: {e} | "
                              + traceback.format_exc(limit=2).replace("\n", " ")))
    cell = dict(common, rows=len(rows), failures=len(fails),
                secs=round(time.time() - t_cell, 1))
    return task, rows, fails, cell


def _read_done():
    if not os.path.exists(CELLS):
        return set()
    with open(CELLS, newline="") as f:
        return {(r["track"], r["dataset"], float(r["c"]), int(r["seed"]))
                for r in csv.DictReader(f)}


def _drop_unfinished(done):
    """Remove rows of cells that were written but never marked done."""
    for track, path in OUT.items():
        if not os.path.exists(path):
            continue
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        keep = [r for r in rows
                if (r["track"], r["dataset"], float(r["c"]), int(r["seed"])) in done]
        if len(keep) != len(rows):
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader(); w.writerows(keep)
            print(f"dropped {len(rows) - len(keep)} rows of unfinished cells from {path}")


def _writer(path, fields):
    new = not os.path.exists(path)
    fh = open(path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    return fh, w


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tracks", nargs="*", default=["prior", "main"], choices=["prior", "main"])
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true",
                    help="one cell per track on breast, written to the scratch file given by --smoke-out")
    ap.add_argument("--smoke-out", default=None)
    args = ap.parse_args()

    from expanded_data import DATASETS
    datasets = args.datasets or sorted(DATASETS, key=COST_ORDER.index)
    if args.smoke:
        global OUT, CELLS, FAILS, LOG
        base = args.smoke_out or os.path.join(RESULTS, "expanded_smoke")
        OUT = {t: f"{base}_{t}.csv" for t in OUT}
        CELLS, FAILS, LOG = f"{base}_cells.csv", f"{base}_failures.csv", f"{base}.log"
        datasets, args.seeds = ["breast"], [0]

    build_cache(datasets, args.seeds)
    done = _read_done()
    _drop_unfinished(done)
    tasks = []
    for track in args.tracks:
        cs = (0.5,) if track == "prior" or args.smoke else CS
        for ds, c, seed in itertools.product(datasets, cs, args.seeds):
            if (track, ds, float(c), seed) not in done:
                tasks.append((track, ds, c, seed))
    print(f"{len(tasks)} cells to run with {args.workers} workers", flush=True)

    files = {t: _writer(p, FIELDS) for t, p in OUT.items()}
    cells_fh, cells_w = _writer(CELLS, CELL_FIELDS)
    fails_fh, fails_w = _writer(FAILS, FAIL_FIELDS)
    log = open(LOG, "a")
    t0, n = time.time(), 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=4) as pool:
        for task, rows, fails, cell in pool.imap_unordered(run_cell, tasks):
            fh, w = files[task[0]]
            w.writerows(rows); fh.flush()
            fails_w.writerows(fails); fails_fh.flush()
            cells_w.writerow(cell); cells_fh.flush()
            n += 1
            el = time.time() - t0
            msg = (f"[{time.strftime('%H:%M:%S')}] {n}/{len(tasks)} {task} rows={len(rows)}"
                   f" fails={len(fails)} cell={cell['secs']}s elapsed={el / 60:.1f}m"
                   f" eta={el / n * (len(tasks) - n) / 60:.1f}m")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            if len(rows) != ROWS_PER_CELL[task[0]]:
                print(f"  WARNING expected {ROWS_PER_CELL[task[0]]} rows", flush=True)
    for fh, _ in files.values():
        fh.close()
    cells_fh.close(); fails_fh.close(); log.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
