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
the standardized stock_rvbar go to a linear head for log y. Recipe v2b (params.GRU_PARAMS): Adam with lr 5e-4,
linear warm-up over the first epoch then cosine to 0 (per batch) over 40 epochs, all of them run (no early stopping;
the network of the epoch with the lowest inner MSE is kept), gradient norm clipped at 1; the refit runs
round(1.2 x best epoch) epochs with its own warm-up and cosine over exactly those epochs; GRU_SEEDS seeds averaged as
for the MLP. One job per (outer fold, seed), then the combination:

    OMP_NUM_THREADS=<t> python -m src.nets gru_job <fold> <seed> [cpu|mps]     # 5 x GRU_SEEDS jobs
    python -m src.nets gru_combine                                             # cache/oof/gru__P.parquet

Final fit (evaluation.FINAL_RULES): python -m src.nets test [dry] [--device mps] [--force] refits the MLP, the tuned MLP
and the GRU on the CV windows and predicts the test windows (dry: folds 0-3 and fold 4; the GRU there is a smoke test).
"""

import json
import os
import time

from src.params import MLP_PARAMS, GRU_PARAMS, GRU_SEEDS, REFIT_FACTOR, MODEL_DIR, CACHE_DIR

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


def gru_lr_factor(n_epochs, steps_per_epoch, warmup_epochs=GRU_PARAMS["warmup_epochs"]):
    """Learning-rate factor of optimizer step i (0-based) of a run of n_epochs epochs: linear warm-up over the first
    warmup_epochs, then a cosine from 1 down to exactly 0 at the last step of epoch n_epochs."""
    W = max(1, int(round(warmup_epochs * steps_per_epoch)))
    T = n_epochs * steps_per_epoch

    def f(i):
        if i < W:
            return (i + 1) / W
        return 0.5 * (1 + np.cos(np.pi * min(i + 1 - W, T - W) / max(T - W, 1)))
    return f


def train_gru(X, s, y, seed, epochs=None, Xv=None, sv=None, yv=None, P=None, device="cpu", max_batches=None):
    """One network. With (Xv, sv, yv): the inner fit, warm-up and cosine over P["max_epochs"] epochs, with early
    stopping after P["patience"] epochs without improvement if patience is set (v2b: None, every epoch runs); returns
    (network at its best epoch by inner MSE, best epoch, log). With epochs: the refit, with its
    warm-up and cosine over exactly `epochs` epochs; returns (network, epochs, log). Every step clips the gradients to
    global norm P["clip"]. The log has, per epoch, the inner MSE ("curve", inner fit only), the mean training loss, the
    share of clipped steps and the seconds, and the learning-rate factor of the last step taken. max_batches stops
    after that many steps (benchmarks only)."""
    P = GRU_PARAMS if P is None else P
    dev = torch.device(device)
    torch.manual_seed(seed)
    net = GRUNet(X.shape[2], P["hidden"], P["layers"]).to(dev)
    X, s, y = torch.as_tensor(X).to(dev), torch.as_tensor(s).to(dev), _tensor(y).to(dev)
    n_epochs = epochs or P["max_epochs"]
    steps = -(-len(X) // P["batch"])
    factor = gru_lr_factor(n_epochs, steps, P["warmup_epochs"])
    opt = torch.optim.Adam(net.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, wait, done = np.inf, None, 0, 0, 0
    log = {"curve": [], "train_loss": [], "clipped_share": [], "epoch_seconds": []}
    for epoch in range(1, n_epochs + 1):
        net.train()
        t0 = time.time()
        tot, clipped, n_steps = torch.zeros((), device=dev), torch.zeros((), device=dev), 0
        for idx in torch.randperm(len(X), generator=gen).split(P["batch"]):
            idx = idx.to(dev)
            opt.zero_grad()
            loss = torch.mean((net(X[idx], s[idx]) - y[idx]) ** 2)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), P["clip"])
            opt.step()
            sched.step()
            tot += loss.detach()
            clipped += (norm > P["clip"]).float()
            n_steps += 1
            done += 1
            if max_batches and done >= max_batches:
                break
        log["train_loss"].append(float(tot) / n_steps)
        log["clipped_share"].append(float(clipped) / n_steps)
        if max_batches and done >= max_batches:
            log["epoch_seconds"].append(time.time() - t0)
            break
        if Xv is not None:
            v = float(np.mean((predict_gru(net, Xv, sv) - np.asarray(yv)) ** 2))
            log["curve"].append(v)
        log["epoch_seconds"].append(round(time.time() - t0, 1))
        if Xv is None:
            print(f"  gru refit epoch {epoch}/{n_epochs}: train loss {log['train_loss'][-1]:.5f} "
                  f"({log['epoch_seconds'][-1]:.0f} s)", flush=True)
            continue
        print(f"  gru epoch {epoch}: inner MSE {v:.5f}, train loss {log['train_loss'][-1]:.5f}, clipped "
              f"{log['clipped_share'][-1]:.3f} ({log['epoch_seconds'][-1]:.0f} s)", flush=True)
        if v < best:
            best, best_epoch, wait = v, epoch, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if P.get("patience") and wait >= P["patience"]:
                break
    log["lr_factor_last_step"] = float(factor(done - 1))
    if Xv is None or max_batches:
        return net, n_epochs, log
    net.load_state_dict(best_state)
    return net, best_epoch, log


def predict_gru(net, X, s, batch=8192):
    dev = next(net.parameters()).device
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb, sb = torch.as_tensor(X[i:i + batch]).to(dev), torch.as_tensor(s[i:i + batch]).to(dev)
            out.append(net(xb, sb).cpu().numpy())
    return np.concatenate(out).astype(float)


def _level(prep, rows):
    return prep(rows)["stock_rvbar"].to_numpy(np.float32)


def gru_seed(tr, va, inner, seed, P=None, device="cpu"):
    """One seed of protocol D4-D5 on one outer fold: the inner fit on the 3 inner-train folds (train_gru: the network
    of the epoch with the lowest inner-fold MSE), its predictions on the inner fold (for s2), then the refit on the 4
    outer-train folds for round(1.2 x best epoch) epochs and its predictions on the validation rows. Inputs: the window
    path (standardized per channel on the training rows) and stock_rvbar (standardized)."""
    from src import features
    P = GRU_PARAMS if P is None else P
    it, iv = tr[~inner].reset_index(drop=True), tr[inner].reset_index(drop=True)
    Xtr = features.load_paths(tr)
    sc_in, sc_out = PathScaler().fit(Xtr[~inner]), PathScaler().fit(Xtr)
    level_in = models.Prep([], standardize=True).fit(it)
    level_out = models.Prep([], standardize=True).fit(tr)
    yi, yo, yv = (np.log(d["y"].to_numpy()) for d in (it, tr, iv))
    ci, co = yi.mean(), yo.mean()
    t0 = time.time()
    xv, sv = sc_in(Xtr[inner]), _level(level_in, iv)
    net, best, log_in = train_gru(sc_in(Xtr[~inner]), _level(level_in, it), yi - ci, seed, Xv=xv, sv=sv, yv=yv - ci,
                                  P=P, device=device)
    mu_iv = predict_gru(net, xv, sv) + ci
    del xv
    n = max(1, int(round(REFIT_FACTOR * best)))
    t1 = time.time()
    net, _, log_out = train_gru(sc_out(Xtr), _level(level_out, tr), yo - co, seed, epochs=n, P=P, device=device)
    del Xtr
    mu_va = predict_gru(net, sc_out(features.load_paths(va)), _level(level_out, va)) + co
    info = {"seed": seed, "device": device, "threads": torch.get_num_threads(), "best_epoch": best,
            "inner_epochs_run": len(log_in["curve"]), "refit_epochs": n, "inner_seconds": round(t1 - t0, 1),
            "refit_seconds": round(time.time() - t1, 1), "curve": log_in["curve"], "inner_log": log_in,
            "refit_log": log_out, "n_parameters": int(sum(p.numel() for p in net.parameters()))}
    state = {"state": {k: v.cpu() for k, v in net.state_dict().items()}, "center": co, "path_mean": sc_out.m,
             "path_sd": sc_out.sd, "level_mean": level_out.m_, "level_sd": level_out.s_}
    return {"mu_iv": mu_iv, "mu_va": mu_va, "info": info, "state": state}


def gru_average(iv, va, runs):
    """The seeds of one fold combined as in fit_mlp: mu = mean over seeds; s2 per stock from the mean of the seeds'
    inner-fold predictions."""
    s2 = models.stock_s2(np.log(iv["y"].to_numpy()), np.mean([r["mu_iv"] for r in runs], axis=0), iv["stock_id"])
    return np.mean([r["mu_va"] for r in runs], axis=0), models.s2_for(s2, va["stock_id"])


def _gru_save(states, P):
    return {"states": states, "hidden": P["hidden"], "layers": P["layers"], "n_channels": 7}


def fit_gru(tr, va, inner, set_name, P=None, seeds=None, device=None):
    """The GRU in one process, seed after seed (models.fit_cv). The cross-validation of task 05 runs the same
    gru_seed as separate jobs (gru_job) and combines them with gru_combine."""
    assert set_name == "P", "the GRU reads the window paths (set P)"
    P = GRU_PARAMS if P is None else P
    seeds = seeds or P["seeds"][:GRU_SEEDS]
    runs = [gru_seed(tr, va, inner, s, P=P, device=device or P["device"]) for s in seeds]
    mu, s2 = gru_average(tr[inner], va, runs)
    info = {"seeds": [r["info"] for r in runs], "n_parameters": runs[0]["info"]["n_parameters"]}
    save = _gru_save([r["state"] for r in runs], P)
    return {"mu": mu, "s2": s2, "info": info, "save": lambda path: torch.save(save, str(path) + ".pt")}


models.MODELS["gru"] = fit_gru

GRU_JOB_DIR = CACHE_DIR / "gru_jobs"                # one result per (outer fold, seed), gitignored


def gru_job(k, seed, P=None, device=None):
    """One job of the GRU's cross-validation, (outer fold k, seed): gru_seed, saved to cache/gru_jobs/fold<k>_seed<s>
    (.npz: predictions with their keys, .json: info, .pt: the refit network)."""
    P = GRU_PARAMS if P is None else P
    tr, va, inner = models.fold_frames(k, "P")
    t0 = time.time()
    r = gru_seed(tr, va, inner, seed, P=P, device=device or P["device"])
    r["info"].update(fold=k, seconds=round(time.time() - t0, 1))
    GRU_JOB_DIR.mkdir(parents=True, exist_ok=True)
    base = GRU_JOB_DIR / f"fold{k}_seed{seed}"
    iv = tr[inner]
    np.savez(base.with_suffix(".npz"), mu_iv=r["mu_iv"], mu_va=r["mu_va"], iv_stock=iv["stock_id"].to_numpy(),
             iv_time=iv["time_id"].to_numpy(), va_stock=va["stock_id"].to_numpy(), va_time=va["time_id"].to_numpy())
    torch.save(r["state"], str(base) + ".pt")
    base.with_suffix(".json").write_text(json.dumps(r["info"], indent=1, default=float))
    short = {a: b for a, b in r["info"].items() if a not in ("curve", "inner_log", "refit_log")}
    print(f"gru job fold {k} seed {seed} done: {short}", flush=True)
    return r


def gru_combine(seeds=None, P=None, folds=None):
    """Combine the jobs of every fold whose seeds are all done (gru_average). Writes cache/oof/gru__P.parquet and
    .json (one entry per fold, with the seeds' infos) and the folds' networks once all `folds` (default: the 5) are
    done. Returns the folds still missing."""
    P = GRU_PARAMS if P is None else P
    seeds = seeds or P["seeds"][:GRU_SEEDS]
    parts, info, missing = [], [], []
    for k in (range(models.N_FOLDS) if folds is None else folds):
        bases = [GRU_JOB_DIR / f"fold{k}_seed{s}" for s in seeds]
        if not all(b.with_suffix(".json").exists() for b in bases):
            missing.append(k)
            continue
        tr, va, inner = models.fold_frames(k, "P")
        iv = tr[inner]
        runs = []
        for b in bases:
            z = np.load(b.with_suffix(".npz"))
            assert (z["iv_stock"] == iv["stock_id"].to_numpy()).all() and (z["iv_time"] == iv["time_id"].to_numpy()).all()
            assert (z["va_stock"] == va["stock_id"].to_numpy()).all() and (z["va_time"] == va["time_id"].to_numpy()).all()
            runs.append({"mu_iv": z["mu_iv"], "mu_va": z["mu_va"], "info": json.loads(b.with_suffix(".json").read_text())})
        mu, s2 = gru_average(iv, va, runs)
        parts.append(models.make_oof(va, mu, s2))
        info.append({"fold": k, "seconds": round(sum(r["info"]["seconds"] for r in runs), 1),
                     "seeds": [r["info"] for r in runs], "n_parameters": runs[0]["info"]["n_parameters"]})
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(_gru_save([torch.load(str(b) + ".pt", weights_only=False) for b in bases], P),
                   str(MODEL_DIR / f"gru__P__fold{k}") + ".pt")
    if not missing:
        path = models.oof_path("gru", "P")
        oof = pd.concat(parts, ignore_index=True)
        oof.to_parquet(path, index=False)
        path.with_suffix(".json").write_text(json.dumps(info, indent=1, default=float))
        print(f"gru combined: {stats.scores(oof)}", flush=True)
    return missing


# ----------------------------------------------------------------------------------------------
# Final fit of the networks (evaluation.FINAL_RULES, rule 5): evaluation.final_run(..., fit=final_fit_net)
# ----------------------------------------------------------------------------------------------
def final_fit_net(model, set_name, tr, te, cfg, device=None):
    """The MLP, the tuned MLP or the GRU refitted on the training rows tr, one network per seed of cfg["epochs"]
    ({seed: epochs}, evaluation.final_config) on the refit schedule of CV; mu for the scoring rows te (no target),
    averaged over the seeds. Scalers, the stock level and the target center come from tr."""
    from src import evaluation
    mus, y = [], np.log(tr["y"].to_numpy())
    c = y.mean()
    if model == "gru":
        from src import features
        P = GRU_PARAMS
        X = features.load_paths(tr)
        sc, level = PathScaler().fit(X), models.Prep([], standardize=True).fit(tr)
        X = sc(X)
        Xte, ste = sc(features.load_paths(te)), _level(level, te)
        for seed, n in cfg["epochs"].items():
            net, _, _ = train_gru(X, _level(level, tr), y - c, int(seed), epochs=int(n), P=P, device=device or P["device"])
            mus.append(predict_gru(net, Xte, ste) + c)
        return {"mu": np.mean(mus, axis=0)}
    P = config(evaluation.tuned_params("mlp") if model == "mlp_tuned" else None)
    p = models.Prep(models.set_columns(set_name, tr, linear=True), standardize=True).fit(tr)
    X, Xte = p(tr).to_numpy(), p(te).to_numpy()
    for seed, n in cfg["epochs"].items():
        net, _, _ = train(X, y - c, int(seed), epochs=int(n), P=P)
        mus.append(predict(net, Xte) + c)
    return {"mu": np.mean(mus, axis=0)}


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
    if sys.argv[1] == "gru_job":             # one (fold, seed) of the GRU's CV: gru_job <fold> <seed> [cpu|mps]
        gru_job(int(sys.argv[2]), int(sys.argv[3]), device=sys.argv[4] if len(sys.argv) > 4 else None)
        sys.exit()
    if sys.argv[1] == "gru_combine":         # average the seeds of every finished fold; the OOF file once all are done
        print("folds missing:", gru_combine(), flush=True)
        sys.exit()
    if sys.argv[1] == "test":                # final fit: test [dry] [--device mps] [--force]
        from functools import partial
        from src import evaluation, features
        split, force = ("dry" if "dry" in sys.argv else "test"), "--force" in sys.argv
        device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else None
        fit = partial(final_fit_net, device=device)
        for m, s in [c for c in evaluation.final_cells(torch=True) if c[0] != "gru"]:
            evaluation.final_run(m, s, split, force=force, fit=fit)
        if split == "dry":                   # the GRU of the dry run: a smoke test, 1 seed for 2 epochs
            evaluation.final_run("gru", "P", "dry", force=force, fit=fit, cfg={"epochs": {GRU_PARAMS["seeds"][0]: 2}})
            print(evaluation.dry_run_table().round(4).to_string())
        else:
            if not features.SEQ_TEST_PATH.exists():
                features.build_paths(split="test")
            evaluation.final_run("gru", "P", "test", force=force, fit=fit)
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
