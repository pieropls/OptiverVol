"""MLP on the information sets, and a GRU on the window paths. The only module that imports torch.

On macOS, torch's OpenMP runtime deadlocks if LightGBM, XGBoost or CatBoost were loaded in the
same process, so this module runs in its own process:

    OMP_NUM_THREADS=8 python -m src.nets mlp --sets C B A

Model: inputs are the set's features on the model scale plus stock_rvbar, standardized on the
training rows (stock_clu is left out: it is a label, for trees only). Hidden layers 256-128-64,
each Linear -> LayerNorm -> SiLU -> Dropout(0.1); one linear output for log y (MSE).
Training: Adam (lr 1e-3, weight decay 1e-5), cosine decay over 100 epochs, batch 2048. Early
stopping with patience 10 on the inner fold; then the D4 refit on the 4 outer-train folds for
round(1.2 x best epoch) epochs on the same schedule. CPU only; 3 seeds, averaged.

GRU (models/neural/gru): the window path on 5-second bins (120 steps x 7 channels, features.build_paths),
standardized per channel on the training rows, into a 2-layer GRU with 64 units; the last hidden state and
the standardized stock_rvbar go to a linear head for log y. Same protocol as the MLP with one seed:

    OMP_NUM_THREADS=8 python -m src.nets gru --sets P
"""

import os
import time

from src.params import MLP_PARAMS, GRU_PARAMS, REFIT_FACTOR, MODEL_DIR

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


def config(params=None):
    """MLP_PARAMS updated by a tuning configuration (lr, weight_decay, dropout, width, depth, batch)."""
    P = dict(MLP_PARAMS)
    if params:
        P.update({k: params[k] for k in ("lr", "weight_decay", "dropout", "batch") if k in params})
        if "width" in params:
            P["hidden"] = (int(params["width"]),) * int(params["depth"])
    return P


def train(Xt, yt, seed, epochs=None, Xv=None, yv=None, P=None):
    """Train one network. With (Xv, yv): early stopping, returns (model at best epoch, best epoch,
    validation curve). With epochs: a fixed number of epochs, returns (model, epochs, None)."""
    P = MLP_PARAMS if P is None else P
    torch.manual_seed(seed)
    Xt, yt = _tensor(Xt), _tensor(yt)
    net = MLP(Xt.shape[1], hidden=P["hidden"], dropout=P["dropout"])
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


def fit_mlp(tr, va, inner, set_name, params=None, seeds=None):
    """Inner fit per seed (early stopping, s2), then the refit on 4 folds; seeds averaged.
    `params` is a tuning configuration (mlp_tuned); `seeds` defaults to MLP_PARAMS["seeds"]."""
    P = config(params)
    cols = models.set_columns(set_name, tr, linear=True)
    it, iv = tr[~inner], tr[inner]
    p_in = models.Prep(cols, standardize=True).fit(it)
    p_out = models.Prep(cols, standardize=True).fit(tr)
    Xi, Xv, Xo, Xva = p_in(it).to_numpy(), p_in(iv).to_numpy(), p_out(tr).to_numpy(), p_out(va).to_numpy()
    yi, yo = np.log(it["y"].to_numpy()), np.log(tr["y"].to_numpy())
    ci, co = yi.mean(), yo.mean()                     # target centered with the training mean
    yv = np.log(iv["y"].to_numpy())
    mu_iv, mu_va, states, info = [], [], [], {"seeds": [], "n_features": Xi.shape[1]}
    for seed in (seeds or MLP_PARAMS["seeds"]):
        t0 = time.time()
        net, best, curve = train(Xi, yi - ci, seed, Xv=Xv, yv=yv - ci, P=P)
        mu_iv.append(predict(net, Xv) + ci)
        n = max(1, int(round(REFIT_FACTOR * best)))
        t1 = time.time()
        net, _, _ = train(Xo, yo - co, seed, epochs=n, P=P)
        mu_va.append(predict(net, Xva) + co)
        states.append(net.state_dict())
        info["seeds"].append({"seed": seed, "best_epoch": best, "refit_epochs": n, "inner_seconds": round(t1 - t0, 1),
                              "refit_seconds": round(time.time() - t1, 1), "curve": curve})
    s2 = models.stock_s2(yv, np.mean(mu_iv, axis=0), iv["stock_id"])
    info["n_parameters"] = int(sum(p.numel() for p in net.parameters()))
    save = {"states": states, "center": co, "n_features": Xi.shape[1], "hidden": P["hidden"], "dropout": P["dropout"]}
    return {"mu": np.mean(mu_va, axis=0), "s2": models.s2_for(s2, va["stock_id"]), "info": info,
            "save": lambda path: torch.save(save, str(path) + ".pt")}


def load_mlp(model, set_name, k):
    """The refit networks of fold k (one per seed) and the target center, saved by cv_run."""
    saved = torch.load(str(MODEL_DIR / f"{model}__{set_name}__fold{k}") + ".pt", weights_only=False)   # our own cache
    nets = []
    for state in saved["states"]:
        net = MLP(saved["n_features"], hidden=saved.get("hidden", MLP_PARAMS["hidden"]),       # default MLP files
                  dropout=saved.get("dropout", MLP_PARAMS["dropout"]))                      # predate these keys
        net.load_state_dict(state)
        nets.append(net)
    return nets, saved["center"]


models.MODELS["mlp"] = fit_mlp


def mlp_predictor(set_name, k, tr, va, model="mlp"):
    """(design matrix of va, predict(design, stock_id) -> mu) from the saved fold-k networks."""
    nets_, center = load_mlp(model, set_name, k)
    p = models.Prep(models.set_columns(set_name, tr, linear=True), standardize=True).fit(tr)

    def f(D, sid):
        return np.mean([predict(n, D.to_numpy()) for n in nets_], axis=0) + center
    return p(va), f


def seed_scores(set_name, model="mlp"):
    """Out-of-fold RMSPE and QLIKE of each seed's network alone and of their average (the model),
    all with the model's s2. Checks that the saved networks reproduce the cached OOF mu."""
    oof = models.load_oof(model, set_name)
    mus = {}
    for k in range(models.N_FOLDS):
        tr, va, _ = models.fold_frames(k, set_name)
        nets_, center = load_mlp(model, set_name, k)
        X = models.Prep(models.set_columns(set_name, tr, linear=True), standardize=True).fit(tr)(va).to_numpy()
        for j, n in enumerate(nets_):
            mus.setdefault(j, []).append(predict(n, X) + center)
    mus = {j: np.concatenate(v) for j, v in mus.items()}
    assert np.allclose(np.mean(list(mus.values()), axis=0), oof["mu"].to_numpy(), atol=1e-6)
    rows = {}
    for j, mu in mus.items():
        o = oof.assign(yhat_rmspe=models.back_transform(mu, oof["s2"], "rmspe"),
                       yhat_qlike=models.back_transform(mu, oof["s2"], "qlike"))
        rows[f"seed {MLP_PARAMS['seeds'][j]} alone"] = stats.scores(o)
    rows["average of the seeds (the model)"] = stats.scores(oof)
    return pd.DataFrame(rows).T


def fit_mlp_tuned(tr, va, inner, set_name):
    from src import evaluation
    return fit_mlp(tr, va, inner, set_name, params=evaluation.tuned_params("mlp"))


models.MODELS["mlp_tuned"] = fit_mlp_tuned


def fit_mlp1(tr, va, inner, set_name):
    """The MLP with its first seed only (split stability, evaluation/robustness)."""
    return fit_mlp(tr, va, inner, set_name, seeds=MLP_PARAMS["seeds"][:1])


models.MODELS["mlp1"] = fit_mlp1


class MLPObjective:
    """One network (seed 1) on the nested tuning split: params -> (objective, best epoch)."""

    def __init__(self):
        from src import evaluation
        fit, self.stop, self.va = evaluation.tuning_frames()
        p = models.Prep(models.set_columns("C", fit, linear=True), standardize=True).fit(fit)
        self.X = p(fit).to_numpy(), p(self.stop).to_numpy(), p(self.va).to_numpy()
        self.y = np.log(fit["y"].to_numpy()), np.log(self.stop["y"].to_numpy())
        self.c = self.y[0].mean()

    def __call__(self, params):
        from src import evaluation
        Xf, Xs, Xv = self.X
        net, best, _ = train(Xf, self.y[0] - self.c, 1, Xv=Xs, yv=self.y[1] - self.c, P=config(params))
        return evaluation.tuning_objective(self.stop, self.va, predict(net, Xs) + self.c, predict(net, Xv) + self.c), int(best)


def tune_mlp():
    """Default configuration, then random search with MLP_TUNE_TRIALS trials."""
    from src import evaluation
    from src.params import MLP_TUNE_TRIALS, TUNE_SPACE
    objective = MLPObjective()
    evaluation.run_study("mlp", objective, "default", 1, None)
    evaluation.run_study("mlp", objective, "random", MLP_TUNE_TRIALS, TUNE_SPACE["mlp"])


# ----------------------------------------------------------------------------------------------
# GRU on the window paths (models/neural/gru)
# ----------------------------------------------------------------------------------------------
class GRUNet(nn.Module):
    """2-layer GRU over the 120 steps of a window; the last hidden state and stock_rvbar go to a linear head."""

    def __init__(self, n_channels, hidden=GRU_PARAMS["hidden"], layers=GRU_PARAMS["layers"]):
        super().__init__()
        self.gru = nn.GRU(n_channels, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden + 1, 1)

    def forward(self, x, s):
        _, h = self.gru(x)                           # h: (layers, batch, hidden)
        return self.head(torch.cat([h[-1], s[:, None]], dim=1)).squeeze(-1)


class PathScaler:
    """Per-channel standardization of the paths, with statistics from the training rows."""

    def fit(self, X):
        self.m = X.mean(axis=(0, 1), dtype=np.float64)
        self.sd = X.std(axis=(0, 1), dtype=np.float64) + 1e-8
        return self

    def __call__(self, X):
        return ((X - self.m) / self.sd).astype(np.float32)


def train_gru(X, s, y, epochs=None, Xv=None, sv=None, yv=None, P=None):
    """Same loop as train() for the MLP: early stopping on (Xv, sv, yv), or a fixed number of epochs."""
    P = GRU_PARAMS if P is None else P
    torch.manual_seed(P["seed"])
    X, s, y = torch.as_tensor(X), torch.as_tensor(s), _tensor(y)
    net = GRUNet(X.shape[2], P["hidden"], P["layers"])
    opt = torch.optim.Adam(net.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=P["max_epochs"])
    gen = torch.Generator().manual_seed(P["seed"])
    n_epochs = epochs or P["max_epochs"]
    best, best_state, best_epoch, wait, curve = np.inf, None, 0, 0, []
    for epoch in range(1, n_epochs + 1):
        net.train()
        t0 = time.time()
        for idx in torch.randperm(len(X), generator=gen).split(P["batch"]):
            opt.zero_grad()
            loss = torch.mean((net(X[idx], s[idx]) - y[idx]) ** 2)
            loss.backward()
            opt.step()
        sched.step()
        if Xv is None:
            print(f"  gru refit epoch {epoch}/{n_epochs} ({time.time() - t0:.0f} s)", flush=True)
            continue
        v = float(np.mean((predict_gru(net, Xv, sv) - np.asarray(yv)) ** 2))
        curve.append(v)
        print(f"  gru epoch {epoch}: inner MSE {v:.5f} ({time.time() - t0:.0f} s)", flush=True)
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


def predict_gru(net, X, s, batch=8192):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(net(torch.as_tensor(X[i:i + batch]), torch.as_tensor(s[i:i + batch])).numpy())
    return np.concatenate(out).astype(float)


def fit_gru(tr, va, inner, set_name, P=None):
    """Protocol D4-D5 with one seed: inner fit with early stopping (and s2 on the inner fold), then the refit on the
    4 outer-train folds for round(1.2 x best epoch) epochs. Inputs: the window path (standardized per channel on the
    training rows) and stock_rvbar (standardized)."""
    from src import features
    assert set_name == "P", "the GRU reads the window paths (set P)"
    P = GRU_PARAMS if P is None else P
    it, iv = tr[~inner].reset_index(drop=True), tr[inner].reset_index(drop=True)
    Xtr = features.load_paths(tr)
    Xi, Xv = Xtr[~inner], Xtr[inner]
    level_in = models.Prep([], standardize=True).fit(it)
    level_out = models.Prep([], standardize=True).fit(tr)
    sc_in, sc_out = PathScaler().fit(Xi), PathScaler().fit(Xtr)

    def level(prep, rows):
        return prep(rows)["stock_rvbar"].to_numpy(np.float32)

    yi, yo, yv = (np.log(d["y"].to_numpy()) for d in (it, tr, iv))
    ci, co = yi.mean(), yo.mean()
    t0 = time.time()
    xv, sv = sc_in(Xv), level(level_in, iv)
    net, best, curve = train_gru(sc_in(Xi), level(level_in, it), yi - ci, Xv=xv, sv=sv, yv=yv - ci, P=P)
    s2 = models.stock_s2(yv, predict_gru(net, xv, sv) + ci, iv["stock_id"])
    del Xi, Xv, xv
    n = max(1, int(round(REFIT_FACTOR * best)))
    t1 = time.time()
    net, _, _ = train_gru(sc_out(Xtr), level(level_out, tr), yo - co, epochs=n, P=P)
    mu_va = predict_gru(net, sc_out(features.load_paths(va)), level(level_out, va)) + co
    info = {"best_epoch": best, "refit_epochs": n, "inner_seconds": round(t1 - t0, 1),
            "refit_seconds": round(time.time() - t1, 1), "curve": curve,
            "n_parameters": int(sum(p.numel() for p in net.parameters()))}
    save = {"state": net.state_dict(), "center": co, "n_channels": Xtr.shape[2], "path_mean": sc_out.m,
            "path_sd": sc_out.sd, "hidden": P["hidden"], "layers": P["layers"]}
    return {"mu": mu_va, "s2": models.s2_for(s2, va["stock_id"]), "info": info,
            "save": lambda path: torch.save(save, str(path) + ".pt")}


models.MODELS["gru"] = fit_gru


if __name__ == "__main__":
    # python -m src.nets mlp [mlp_tuned ...] --sets C B A [--force]  |  python -m src.nets tune
    import argparse
    import sys
    if sys.argv[1] == "tune":
        tune_mlp()
        sys.exit()
    if sys.argv[1] == "permutation":         # permutation importance by group, set C
        from src import evaluation
        evaluation.save_permutation(evaluation.permutation_groups("mlp", mlp_predictor))
        sys.exit()
    if sys.argv[1] == "stability":           # split stability: the 1-seed MLP on C, main partition and PARTITION_SEEDS
        from src.params import PARTITION_SEEDS
        for scheme in ["random"] + [f"part{p}" for p in PARTITION_SEEDS]:
            models.fit_cv("mlp1", "C", scheme=scheme)
            print(f"stability: mlp1 C {scheme} done", flush=True)
        sys.exit()
    if sys.argv[1] == "size":                # training size, set C
        from src import evaluation
        from src.params import TRAIN_FRACTIONS
        for frac in TRAIN_FRACTIONS:
            evaluation.size_run("mlp", frac)
        sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--sets", nargs="+", default=["C", "B", "A"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scheme", default="random")
    a = ap.parse_args()
    for name in a.models:
        for s in a.sets:
            t = time.time()
            oof = models.fit_cv(name, s, force=a.force, scheme=a.scheme)
            print(f"done {name} {s}: {stats.scores(oof)}, {(time.time() - t) / 60:.1f} min", flush=True)
