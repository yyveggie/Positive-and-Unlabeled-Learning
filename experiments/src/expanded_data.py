"""Datasets of the expanded deployable benchmark (21 binary tasks).

The inclusion rule and each task's source are fixed in
experiments/statistical_analysis_plan.md ("Expanded deployable benchmark").
The five datasets of the original study and MNIST are loaded through
methods/pu_lib.load_dataset, so their rows and subsamples are unchanged.
Every loader returns float features and a 0/1 label; subsampling to max_rows
uses the same rule as pu_lib (numpy default_rng(seed).choice).
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "methods"))
from pu_lib import _one_hot, load_dataset  # noqa: E402

FEATURES = os.path.join(ROOT, "experiments", "features")
VPU_DATA = os.path.join(ROOT, "experiments", "external", "vpu", "data")

# name -> (source of the task, positive class)
SOURCES = {
    "breast": ("original study", "malignant"),
    "spambase": ("original study", "spam"),
    "mushroom": ("original study", "poisonous"),
    "adult": ("original study", "income >50K"),
    "bank": ("original study", "subscribed"),
    "mnist": ("Kiryo 2017", "even digits"),
    "cifar10": ("Kiryo 2017; Chen 2020", "airplane, automobile, ship, truck"),
    "news20": ("Kiryo 2017", "alt., comp., misc., rec."),
    "covertype": ("Bekker 2019", "Lodgepole Pine"),
    "segment": ("Bekker 2019", "sky, grass, foliage"),
    "splice": ("Bekker 2019", "EI or IE junction"),
    "pageblocks": ("Chen 2020; Ivanov 2020; Garg 2021", "non-text"),
    "grid": ("Chen 2020", "stable"),
    "avila": ("Chen 2020", "class A"),
    "fmnist": ("Chen 2020", "trouser, coat, sneaker"),
    "landsat": ("Ivanov 2020; Garg 2021", "classes 4, 5, 7"),
    "shuttle": ("Ivanov 2020; Garg 2021", "classes 2-7"),
    "wine": ("Ivanov 2020; Garg 2021", "red"),
    "concrete": ("Ivanov 2020; Garg 2021", "strength above mean"),
    "usps": ("Wang 2026", "digits 4, 5, 7, 8, 9"),
    "letter": ("Wang 2026", "B C H I J K L O R S V W Z"),
}
DATASETS = list(SOURCES)
ORIGINAL = ["breast", "spambase", "mushroom", "adult", "bank"]


def _openml(name=None, data_id=None):
    from sklearn.datasets import fetch_openml
    kw = dict(data_id=data_id) if data_id else dict(name=name, version=1)
    return fetch_openml(as_frame=True, parser="auto", **kw).frame


def _split_target(df, target):
    return df.drop(columns=[target]), df[target]


def _raw(name):
    """Full dataset before subsampling: (X, y)."""
    if name == "cifar10":
        d = np.load(os.path.join(FEATURES, "cifar_clip.npz"))
        return d["X"].astype(np.float64), d["y"]
    if name == "news20":
        from sklearn.datasets import fetch_20newsgroups
        d = np.load(os.path.join(FEATURES, "news_minilm.npz"))
        meta = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
        groups = np.array(meta.target_names)[meta.target].astype(str)
        # The stored labels are comp.* vs rest in the same document order;
        # check that order before relabelling with Kiryo et al.'s split.
        if not np.array_equal(np.char.startswith(groups, "comp.").astype(int), d["y"]):
            raise RuntimeError("20 Newsgroups order differs from news_minilm.npz")
        top = np.array([g.split(".")[0] for g in groups])
        return d["X"].astype(np.float64), np.isin(top, ["alt", "comp", "misc", "rec"]).astype(int)
    if name == "covertype":
        from sklearn.datasets import fetch_covtype
        d = fetch_covtype()
        return d.data.astype(np.float64), (d.target == 2).astype(int)
    if name == "segment":
        X, t = _split_target(_openml(data_id=40984), "class")
        return _one_hot(X), t.astype(str).isin(["sky", "grass", "foliage"]).to_numpy().astype(int)
    if name == "splice":
        X, t = _split_target(_openml(data_id=46), "Class")
        X = X.drop(columns=[c for c in X.columns if c.lower() in ("instance_name", "instance")])
        return _one_hot(X), t.astype(str).isin(["EI", "IE"]).to_numpy().astype(int)
    if name == "pageblocks":
        X, t = _split_target(_openml(data_id=30), "class")
        return _one_hot(X), (t.astype(int) > 1).to_numpy().astype(int)
    if name == "grid":
        a = np.loadtxt(os.path.join(VPU_DATA, "stable_.csv"), delimiter=",")
        return a[:, :12], a[:, 13].astype(int)  # column 12 is `stab`, which determines the label
    if name == "avila":
        import pandas as pd
        parts = [pd.read_csv(os.path.join(VPU_DATA, f), header=None)
                 for f in ("avila-tr.txt", "avila-ts.txt")]
        df = pd.concat(parts, ignore_index=True)
        return df.iloc[:, :-1].to_numpy(np.float64), (df.iloc[:, -1].str.strip() == "A").to_numpy().astype(int)
    if name == "fmnist":
        X, t = _split_target(_openml(data_id=40996), "class")
        return X.to_numpy(np.float64) / 255.0, t.astype(int).isin([1, 4, 7]).to_numpy().astype(int)
    if name == "landsat":
        X, t = _split_target(_openml(data_id=182), "class")
        cls = t.astype(str).str.rstrip(".").astype(int)
        return X.to_numpy(np.float64), (cls > cls.median()).to_numpy().astype(int)
    if name == "shuttle":
        X, t = _split_target(_openml(data_id=40685), "class")
        return X.to_numpy(np.float64), (t.astype(int) > 1).to_numpy().astype(int)
    if name == "wine":
        red, white = _openml(data_id=40691), _openml(data_id=40498)
        Xr = red.drop(columns=[red.columns[-1]]).to_numpy(np.float64)
        Xw = white.drop(columns=[white.columns[-1]]).to_numpy(np.float64)
        return np.vstack([Xr, Xw]), np.r_[np.ones(len(Xr), int), np.zeros(len(Xw), int)]
    if name == "concrete":
        df = _openml(data_id=4353)
        target = [c for c in df.columns if "strength" in c.lower()][0]
        X, t = _split_target(df, target)
        t = t.astype(float)
        return X.to_numpy(np.float64), (t > t.mean()).to_numpy().astype(int)
    if name == "usps":
        # Active version 2 (id 41082); its features and labels equal the
        # deactivated version 1 (id 41070) exactly.
        X, t = _split_target(_openml(data_id=41082), "int0")
        digit = t.astype(int) - 1  # OpenML stores digit d as label d + 1
        return X.to_numpy(np.float64), digit.isin([4, 5, 7, 8, 9]).to_numpy().astype(int)
    if name == "letter":
        X, t = _split_target(_openml(data_id=6), "class")
        pos = list("BCHIJKLORSVWZ")
        return X.to_numpy(np.float64), t.astype(str).isin(pos).to_numpy().astype(int)
    raise ValueError(name)


def load_expanded(name: str, max_rows: int = 8000, seed: int = 0):
    if name in ORIGINAL:
        return load_dataset(name, max_rows=max_rows, seed=seed)
    if name == "mnist":
        return load_dataset("mnist20k", max_rows=max_rows, seed=seed)
    X, y = _raw(name)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    if len(y) > max_rows:
        idx = np.random.default_rng(seed).choice(len(y), max_rows, replace=False)
        X, y = X[idx], y[idx]
    return X, y
