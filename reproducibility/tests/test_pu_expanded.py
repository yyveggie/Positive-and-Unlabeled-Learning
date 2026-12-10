#!/usr/bin/env python3
"""The expanded benchmark's training routines reproduce the frozen ones.

Run from the repository root:
    .venv/bin/python -m unittest reproducibility/tests/test_pu_expanded.py
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "methods"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "src"))

import official_adapters as oa  # noqa: E402
import pu_expanded as px  # noqa: E402
from pu_lib import scores, train_model_v2  # noqa: E402
from run_official_grid import prepare  # noqa: E402

torch.set_num_threads(1)


class ExpandedRoutinesReproduceFrozenOnes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pu_tr, cls.pu_fit, cls.pu_va, _, (cls.X_te, _) = prepare("breast", 0.5, 0, 8000)
        cls.alpha = cls.pu_tr.alpha_true

    def assertSameScores(self, a, b):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_self_implemented_methods(self):
        for method in ("uasn", "wce", "nnpu", "upu", "imbpu", "cvir", "dcpu"):
            with self.subTest(method=method):
                old = train_model_v2(self.pu_fit, method, self.alpha, 1e-3, 1e-4, 50, 0, hidden=64)
                new = px.train_self(self.pu_fit, method, self.alpha, 1e-3, 1e-4, 0, hidden=64)
                self.assertSameScores(scores(old, self.X_te), new[50].proba(self.X_te))

    def test_self_checkpoint_equals_shorter_run(self):
        full = px.train_self(self.pu_fit, "cvir", self.alpha, 1e-2, 0.0, 0, hidden=32)
        short = px.train_self(self.pu_fit, "cvir", self.alpha, 1e-2, 0.0, 0, hidden=32, ckpts=(10,))
        self.assertSameScores(full[10].proba(self.X_te), short[10].proba(self.X_te))

    def test_vpu(self):
        old = oa.train_vpu_official(self.pu_fit, self.pu_va, 0, lr=1e-4, lam=0.03)
        new = px.train_vpu(self.pu_fit, self.pu_va, 0, lr=1e-4, lam=0.03, hidden=300)
        self.assertSameScores(old.proba(self.X_te), new[50].proba(self.X_te))
        short = px.train_vpu(self.pu_fit, self.pu_va, 0, lr=1e-4, lam=0.03, hidden=300, budgets=(10,))
        self.assertSameScores(short[10].proba(self.X_te), new[10].proba(self.X_te))

    def test_holistic(self):
        old = oa.train_holistic_official(self.pu_fit, 0, warm_epochs=10, ft_epochs=30, lr=1e-3)
        new = px.train_holistic(self.pu_fit, 0, lr=1e-3, warm_epochs=10, width=1.0)
        self.assertSameScores(old.proba(self.X_te), new[30].proba(self.X_te))
        short = px.train_holistic(self.pu_fit, 0, lr=1e-3, warm_epochs=10, width=1.0, budgets=(6,))
        self.assertSameScores(short[6].proba(self.X_te), new[6].proba(self.X_te))

    def test_distpu(self):
        old = oa.train_distpu_official(self.pu_fit, self.alpha, 0, warm_epochs=12, pu_epochs=12,
                                       hidden=32, warm_lr=1e-3, co_mixup=2.0)
        new = px.train_distpu(self.pu_fit, self.alpha, 0, warm_lr=1e-3, co_mixup=2.0,
                              hidden=32, epochs=12)
        self.assertSameScores(old.proba(self.X_te), new.proba(self.X_te))


if __name__ == "__main__":
    unittest.main()
