"""Training routines for the expanded deployable benchmark.

Each routine returns one predictor per training length, so a 24-point search
costs eight trainings. pu_lib.py and official_adapters.py are left unchanged;
the routines here reproduce them exactly at their earlier settings (see
reproducibility/tests/test_pu_expanded.py):

- train_self(...)[50] with hidden=64 equals pu_lib.train_model_v2(..., 50).
- train_vpu(...)[50] with hidden=300 equals official_adapters.train_vpu_official.
- train_holistic(...)[30] with width=1 equals train_holistic_official.

Snapshots are valid shortened runs because the self-implemented methods use
Adam with a constant step size, HolisticPU uses constant-rate SGD, and VPU's
step-size halving depends only on the epoch index. Dist-PU's cosine schedules
depend on the run length, so it is retrained for each length.
"""
from __future__ import annotations

import contextlib
import copy
import io
import math

import numpy as np
import torch
import torch.nn as nn

from pu_lib import MLP, PUData, _pu_loss, _sigmoid_loss
import official_adapters as oa
from official_adapters import NetworkPhi, _Predictor, _jenks_break_2


class _Net:
    """Wraps a model so every method exposes proba(X) on numpy input."""

    def __init__(self, model):
        self.model = model.eval()

    def proba(self, X):
        with torch.no_grad():
            z = self.model(torch.tensor(X, dtype=torch.float32))
        return torch.sigmoid(z).numpy()


def train_self(pu: PUData, method: str, alpha, lr: float, wd: float, seed: int,
               hidden: int = 64, ckpts=(10, 25, 50)) -> dict:
    """uasn, wce, en, upu, nnpu, imbpu, cvir, dcpu, and bpu_sig (balanced
    P-vs-U with the sigmoid loss, no prior). Mirrors pu_lib.train_model_v2."""
    torch.manual_seed(seed)
    Xp = torch.tensor(pu.X_p, dtype=torch.float32)
    Xu = torch.tensor(pu.X_u, dtype=torch.float32)
    model = MLP(Xp.shape[1], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    n_p, n_u = len(Xp), len(Xu)
    batch = 512
    dc_omega, dc_theta = 0.0, 0.0
    dc_beta, dc_tau, dc_gamma = 0.45, 2e-3, 0.0
    snaps = {}
    for epoch in range(1, max(ckpts) + 1):
        if method == "cvir":
            with torch.no_grad():
                su = model(Xu)
            k = max(1, int((1 - alpha) * n_u))
            keep = torch.argsort(su)[:k]
            pool = keep[torch.randperm(len(keep))]
        else:
            pool = torch.randperm(n_u)
        for start in range(0, len(pool), batch):
            iu = pool[start:start + batch]
            ip = torch.randint(0, n_p, (min(batch, n_p),))
            zp, zu = model(Xp[ip]), model(Xu[iu])
            if method == "cvir":
                loss = (nn.functional.softplus(-zp).mean()
                        + nn.functional.softplus(zu).mean())
            elif method == "dcpu":
                r_p_pos = _sigmoid_loss(zp).mean()
                r_p_neg = _sigmoid_loss(-zp).mean()
                r_u_neg = _sigmoid_loss(-zu).mean()
                neg = r_u_neg - alpha * r_p_neg
                dc_omega = (dc_beta * dc_omega
                            + (1 - dc_beta) * (1 - alpha) * float(r_p_pos.detach()))
                resid = r_p_pos - neg / max(1 - alpha, 1e-3)
                if float(neg.detach()) >= dc_omega - dc_gamma:
                    loss = (alpha * r_p_pos + torch.clamp(neg, min=dc_omega)
                            + 0.5 * dc_tau * (resid + dc_theta / dc_tau) ** 2)
                else:
                    loss = -neg
                dc_theta = dc_theta + dc_tau * float(resid.detach())
            elif method == "bpu_sig":
                loss = 0.5 * _sigmoid_loss(zp).mean() + 0.5 * _sigmoid_loss(-zu).mean()
            else:
                loss = _pu_loss(method, alpha, zp, zu, n_p, n_u)
            opt.zero_grad(); loss.backward(); opt.step()
        if epoch in ckpts:
            snaps[epoch] = _Net(copy.deepcopy(model))
    return snaps


def train_vpu(pu_fit: PUData, pu_va: PUData, seed: int, lr: float, lam: float,
              hidden: int = 300, budgets=(10, 25, 50), val_iterations=30,
              batch=500, mix_alpha=0.3) -> dict:
    """Official VPU loop; for each epoch budget, the best epoch so far by
    validation variational loss, as the release selects it."""
    torch.manual_seed(seed)
    Xp = torch.tensor(pu_fit.X_p, dtype=torch.float32)
    Xu = torch.tensor(pu_fit.X_u, dtype=torch.float32)
    Xp_va = torch.tensor(pu_va.X_p, dtype=torch.float32)
    Xu_va = torch.tensor(pu_va.X_u, dtype=torch.float32)
    model = NetworkPhi(input_size=Xp.shape[1], hidden_size=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.5, 0.99))
    m = torch.distributions.beta.Beta(mix_alpha, mix_alpha)
    lowest_val_var, best_state, out = math.inf, None, {}
    for epoch in range(max(budgets)):
        if epoch % 20 == 19:
            lr /= 2
            opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.5, 0.99))
        model.train()
        for _ in range(val_iterations):
            ix = torch.randint(0, len(Xu), (min(batch, len(Xu)),))
            ip = torch.randint(0, len(Xp), (len(ix),))
            data_p, data_x = Xp[ip], Xu[ix]
            out_all = model(torch.cat((data_p, data_x)))
            log_phi_p = out_all[:len(data_p), 1]
            log_phi_x = out_all[len(data_p):, 1]
            var_loss = (torch.logsumexp(log_phi_x, dim=0)
                        - math.log(len(log_phi_x)) - torch.mean(log_phi_p))
            target_x = log_phi_x.exp()
            target_p = torch.ones(len(data_p))
            perm = torch.randperm(data_p.size(0))
            lam_mix = m.sample()
            data = lam_mix * data_x + (1 - lam_mix) * data_p[perm]
            target = lam_mix * target_x + (1 - lam_mix) * target_p[perm]
            reg = ((torch.log(target) - model(data)[:, 1]) ** 2).mean()
            loss = var_loss + lam * reg
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lp = model(Xp_va)[:, 1]
            lx = model(Xu_va)[:, 1]
            val_var = (torch.logsumexp(lx, dim=0) - math.log(len(lx))
                       - torch.mean(lp)).item()
        if val_var < lowest_val_var:
            lowest_val_var = val_var
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch + 1 in budgets:
            out[epoch + 1] = _vpu_predictor(model, best_state, Xu)
    return out


def _vpu_predictor(model, state, Xu):
    # Copy rather than construct: building a new network would draw from the
    # torch RNG and change the rest of the run.
    net = copy.deepcopy(model)
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        log_max_phi = net(Xu)[:, 1].max()

    def proba(X):
        return (net(X)[:, 1] - log_max_phi).exp().clamp(0.0, 1.0)

    return _Predictor(proba)


def train_distpu(pu_fit: PUData, alpha: float, seed: int, warm_lr: float,
                 co_mixup: float, hidden: int, epochs: int) -> _Predictor:
    """Official Dist-PU adapter with both phases set to `epochs`."""
    with contextlib.redirect_stdout(io.StringIO()):
        return oa.train_distpu_official(pu_fit, alpha, seed, warm_epochs=epochs,
                                        pu_epochs=epochs, hidden=hidden,
                                        warm_lr=warm_lr, co_mixup=co_mixup)


class _HolisticMLPw(nn.Module):
    """The released 16-18-20-24 network with every width scaled by `width`."""

    def __init__(self, d_in, width=1.0):
        super().__init__()
        w = [max(1, int(round(k * width))) for k in (16, 18, 20, 24)]
        self.fc = nn.ModuleList([nn.Linear(d_in, w[0]), nn.Linear(w[0], w[1]),
                                 nn.Linear(w[1], w[2]), nn.Linear(w[2], w[3]),
                                 nn.Linear(w[3], 2)])

    def forward(self, x):
        x = torch.relu(self.fc[0](x))
        x = torch.relu(self.fc[1](x))
        x = nn.functional.dropout(x, p=0.25, training=self.training)
        x = torch.relu(self.fc[2](x))
        x = torch.relu(self.fc[3](x))
        return self.fc[4](x)


def _holistic_phase(Xp, Xu, targets_u, epochs, lr, batch, seed, width,
                    record=False, snap_at=()):
    torch.manual_seed(seed)
    model = _HolisticMLPw(Xp.shape[1], width)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)
    n_u = len(Xu)
    seq, snaps = [], {}
    for epoch in range(epochs):
        model.train()
        for start in range(0, n_u, batch):
            iu = torch.arange(start, min(start + batch, n_u))
            ip = torch.randint(0, len(Xp), (len(iu),))
            zp, zu = model(Xp[ip]), model(Xu[iu])
            loss = (nn.functional.cross_entropy(zp, torch.zeros(len(ip), dtype=torch.long))
                    + nn.functional.cross_entropy(zu, targets_u[iu]))
            opt.zero_grad(); loss.backward(); opt.step()
        if record:
            model.eval()
            with torch.no_grad():
                seq.append(torch.softmax(model(Xu), 1)[:, 0].numpy())
        if epoch + 1 in snap_at:
            snaps[epoch + 1] = copy.deepcopy(model).eval()
    return model, np.asarray(seq), snaps


def train_holistic(pu_fit: PUData, seed: int, lr: float, warm_epochs: int,
                   width: float = 1.0, budgets=(6, 15, 30), batch=50) -> dict:
    """Released HolisticPU procedure; one predictor per fine-tuning length."""
    Xp = torch.tensor(pu_fit.X_p, dtype=torch.float32)
    Xu = torch.tensor(pu_fit.X_u, dtype=torch.float32)
    all_neg = torch.ones(len(Xu), dtype=torch.long)
    _, seq, _ = _holistic_phase(Xp, Xu, all_neg, warm_epochs, lr, batch, seed,
                                width, record=True)
    d = np.diff(seq, axis=0)
    trends = np.log1p(d + 0.5 * d ** 2).mean(axis=0)
    pseudo = torch.tensor(np.where(trends > _jenks_break_2(trends), 0, 1),
                          dtype=torch.long)
    _, _, snaps = _holistic_phase(Xp, Xu, pseudo, max(budgets), lr, batch,
                                  seed + 1, width, snap_at=budgets)
    out = {}
    for b, net in snaps.items():
        out[b] = _Predictor(lambda Xq, net=net: torch.softmax(net(Xq), 1)[:, 0])
    return out
