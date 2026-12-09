"""MLP on the information sets. The only module that imports torch.

On macOS, torch's OpenMP runtime deadlocks if LightGBM, XGBoost or CatBoost were loaded in the
same process, so this module runs in its own process:

    OMP_NUM_THREADS=8 python -m src.nets mlp --sets C B A

Model: inputs are the set's features on the model scale plus stock_rvbar, standardized on the
training rows (stock_clu is left out: it is a label, for trees only). Hidden layers 256-128-64,
each Linear -> LayerNorm -> SiLU -> Dropout(0.1); one linear output for log y (MSE).
Training: Adam (lr 1e-3, weight decay 1e-5), cosine decay over 100 epochs, batch 2048. Early
stopping with patience 10 on the inner fold; then the D4 refit on the 4 outer-train folds for
round(1.2 x best epoch) epochs on the same schedule. CPU only; 3 seeds, averaged.
"""

import os
import time

from src.params import MLP_PARAMS, REFIT_FACTOR, MODEL_DIR

os.environ.setdefault("OMP_NUM_THREADS", str(MLP_PARAMS["threads"]))

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import models, stats

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))


class MLP(nn.Module):
    def __init__(self, p, hidden=MLP_PARAMS["hidden"], dropout=MLP_PARAMS["dropout"]):
        super().__init__()
        layers, d = [], p
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _tensor(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32))


def train(Xt, yt, seed, epochs=None, Xv=None, yv=None):
    """Train one network. With (Xv, yv): early stopping, returns (model at best epoch, best epoch,
    validation curve). With epochs: a fixed number of epochs, returns (model, epochs, None)."""
    P = MLP_PARAMS
    torch.manual_seed(seed)
    Xt, yt = _tensor(Xt), _tensor(yt)
    net = MLP(Xt.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=P["max_epochs"])
    gen = torch.Generator().manual_seed(seed)
    n_epochs = epochs or P["max_epochs"]
    best, best_state, best_epoch, wait, curve = np.inf, None, 0, 0, []
    for epoch in range(1, n_epochs + 1):
        net.train()
        for idx in torch.randperm(len(Xt), generator=gen).split(P["batch"]):
            opt.zero_grad()
            loss = torch.mean((net(Xt[idx]) - yt[idx]) ** 2)
            loss.backward()
            opt.step()
        sched.step()
        if Xv is None:
            continue
        v = float(np.mean((predict(net, Xv) - np.asarray(yv)) ** 2))
        curve.append(v)
        if v < best:
            best, best_epoch, wait = v, epoch, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= P["patience"]:
                break
    if Xv is None:
        return net, n_epochs, None
    net.load_state_dict(best_state)
    return net, best_epoch, curve


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return net(_tensor(X)).numpy().astype(float)


def fit_mlp(tr, va, inner, set_name):
    """Inner fit per seed (early stopping, s2), then the refit on 4 folds; seeds averaged."""
    cols = models.set_columns(set_name, tr, linear=True)
    it, iv = tr[~inner], tr[inner]
    p_in = models.Prep(cols, standardize=True).fit(it)
    p_out = models.Prep(cols, standardize=True).fit(tr)
    Xi, Xv, Xo, Xva = p_in(it).to_numpy(), p_in(iv).to_numpy(), p_out(tr).to_numpy(), p_out(va).to_numpy()
    yi, yo = np.log(it["y"].to_numpy()), np.log(tr["y"].to_numpy())
    ci, co = yi.mean(), yo.mean()                     # target centered with the training mean
    yv = np.log(iv["y"].to_numpy())
    mu_iv, mu_va, states, info = [], [], [], {"seeds": [], "n_features": Xi.shape[1]}
    for seed in MLP_PARAMS["seeds"]:
        t0 = time.time()
        net, best, curve = train(Xi, yi - ci, seed, Xv=Xv, yv=yv - ci)
        mu_iv.append(predict(net, Xv) + ci)
        n = max(1, int(round(REFIT_FACTOR * best)))
        t1 = time.time()
        net, _, _ = train(Xo, yo - co, seed, epochs=n)
        mu_va.append(predict(net, Xva) + co)
        states.append(net.state_dict())
        info["seeds"].append({"seed": seed, "best_epoch": best, "refit_epochs": n, "inner_seconds": round(t1 - t0, 1),
                              "refit_seconds": round(time.time() - t1, 1), "curve": curve})
    s2 = models.stock_s2(yv, np.mean(mu_iv, axis=0), iv["stock_id"])
    info["n_parameters"] = int(sum(p.numel() for p in net.parameters()))
    save = {"states": states, "center": co, "n_features": Xi.shape[1]}
    return {"mu": np.mean(mu_va, axis=0), "s2": models.s2_for(s2, va["stock_id"]), "info": info,
            "save": lambda path: torch.save(save, str(path) + ".pt")}


def load_mlp(model, set_name, k):
    """The refit networks of fold k (one per seed) and the target center, saved by cv_run."""
    saved = torch.load(str(MODEL_DIR / f"{model}__{set_name}__fold{k}") + ".pt")
    nets = []
    for state in saved["states"]:
        net = MLP(saved["n_features"])
        net.load_state_dict(state)
        nets.append(net)
    return nets, saved["center"]


models.MODELS["mlp"] = fit_mlp


if __name__ == "__main__":
    # python -m src.nets mlp [mlp_tuned ...] --sets C B A [--force]
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--sets", nargs="+", default=["C", "B", "A"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for name in a.models:
        for s in a.sets:
            t = time.time()
            oof = models.fit_cv(name, s, force=a.force)
            print(f"done {name} {s}: {stats.scores(oof)}, {(time.time() - t) / 60:.1f} min", flush=True)
