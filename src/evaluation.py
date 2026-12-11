"""Evaluation studies: training size, tuning, interpretability (SHAP, permutation importance),
time order and robustness, and the guarded submission writer.

Like models.py, this module imports GBM libraries inside functions only and never imports torch;
the network parts of each study live in nets.py and call the helpers here.
"""

import numpy as np
import pandas as pd

from src import data
from src.params import CACHE_DIR, TEST_OPEN

TEST_DIR = CACHE_DIR / "test"             # test-set predictions, written only by the test task


# ----------------------------------------------------------------------------------------------
# Submission (written only by the test task)
# ----------------------------------------------------------------------------------------------

def write_submission(model, set_name, folder):
    """Write <folder>/submission.csv (Kaggle format row_id,target with row_id = "<stock_id>-<time_id>")
    from the test-set predictions of the test task (cache/test/<model>__<set>.parquet)."""
    assert TEST_OPEN, "the test set is closed (params.TEST_OPEN = False)"
    pred = pd.read_parquet(TEST_DIR / f"{model}__{set_name}.parquet")
    sub = pd.DataFrame({"row_id": pred["stock_id"].astype(str) + "-" + pred["time_id"].astype(str),
                        "target": pred["yhat_rmspe"].to_numpy()})
    sub.to_csv(f"{folder}/submission.csv", index=False)
    return sub


# ----------------------------------------------------------------------------------------------
# Set C ablation (features/C)
# ----------------------------------------------------------------------------------------------
ABLATION = [("B", "B"), ("B_means", "B + market means"), ("B_clusters", "B + clusters"),
            ("B_pca", "B + PCA"), ("B_knn", "B + KNN"), ("C", "B + all (= C)")]


def ablation_c(model_names=("ols", "lgb")):
    """Each set C tool added to B on its own, then all of them: scores and DM t vs B (both metrics).
    Writes results/ablation_C.csv. OOF files: python -m src.models ols lgb --sets B B_means ... C."""
    from src import models, stats
    from src.params import RESULTS_DIR
    rows = []
    for m in model_names:
        base = models.fit_cv(m, "B")
        for s, label in ABLATION:
            oof = models.fit_cv(m, s)
            sc = stats.scores(oof)
            r = {"model": m, "set": s, "line": label, "rmspe": sc["rmspe"], "qlike": sc["qlike"]}
            for metric in stats.METRICS:
                r[f"dm_t_vs_B_{metric}"] = np.nan if s == "B" else stats.dm(oof, base, metric)["t"]
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "ablation_C.csv", index=False)
    return out


# ----------------------------------------------------------------------------------------------
# Tuning (evaluation/tuning)
# ----------------------------------------------------------------------------------------------
# Nested split on set C, so that no fold plays two roles inside tuning: fit on folds 0-2, early
# stopping on fold 3 (and s2 from its residuals), objective = back-transformed RMSPE on fold 4.
# Set C is the one fitted on folds 0-3 (outer fold 4's training time_ids), which never sees fold 4.
TUNE_DIR = CACHE_DIR / "tuning"
METHODS = ("grid", "random", "tpe")


def tuning_frames():
    """(fit rows: folds 0-2, stop rows: fold 3, objective rows: fold 4), set C."""
    from src import models
    tr, va, _ = models.fold_frames(4, "C")
    fit = tr[tr["fold"].isin([0, 1, 2])].reset_index(drop=True)
    stop = tr[tr["fold"] == 3].reset_index(drop=True)
    return fit, stop, va


def tuning_objective(stop, va, mu_stop, mu_va):
    """RMSPE on the objective fold of exp(mu - 1.5 s2), s2 per stock from the stop fold."""
    from src import models, stats
    s2 = models.stock_s2(np.log(stop["y"]), mu_stop, stop["stock_id"])
    return stats.rmspe(va["y"], models.back_transform(mu_va, models.s2_for(s2, va["stock_id"]), "rmspe"))


def suggest(trial, space):
    """Draw one configuration from a TUNE_SPACE entry with an Optuna trial."""
    out = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "choice":
            out[name] = trial.suggest_categorical(name, list(spec[1]))
        elif kind in ("int", "int_log"):
            out[name] = trial.suggest_int(name, spec[1], spec[2], log=kind == "int_log")
        else:
            out[name] = trial.suggest_float(name, spec[1], spec[2], log=kind == "log")
    return out


class BoostObjective:
    """One booster on the nested split: params -> (objective, best iteration)."""

    def __init__(self, lib):
        from src import models
        self.lib = lib
        fit, self.stop, self.va = tuning_frames()
        p = models.Prep(models.set_columns("C", fit)).fit(fit)
        self.X = p(fit), p(self.stop), p(self.va)
        self.y = np.log(fit["y"].to_numpy()), np.log(self.stop["y"].to_numpy())

    def __call__(self, params):
        from src import models
        Xf, Xs, Xv = self.X
        m, best, _ = models._boost(self.lib, Xf, self.y[0], Xs, self.y[1], params=params)
        mu_s, mu_v = (models._predict(self.lib, m, X, best) for X in (Xs, Xv))
        return tuning_objective(self.stop, self.va, mu_s, mu_v), int(best)


def run_study(name, objective, method, n_trials, space, grid=None, defaults=None):
    """Run one search (grid / random / tpe) and log every trial to cache/tuning/<name>__<method>.csv.

    objective(params) -> (value, best iteration or epoch). A finished log is reused.
    """
    import json
    import time
    import optuna
    from src.params import TUNE_SEED
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    path = TUNE_DIR / f"{name}__{method}.csv"
    if path.exists() and len(pd.read_csv(path)) >= n_trials:
        return pd.read_csv(path)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []
    if method == "default":
        t0 = time.time()
        value, best = objective({})
        rows.append({"trial": 0, "objective": value, "best_iter": best, "seconds": time.time() - t0, "params": json.dumps(defaults or {})})
        pd.DataFrame(rows).assign(model=name, method=method).to_csv(path, index=False)
        return pd.read_csv(path)
    sampler = {"grid": lambda: optuna.samplers.GridSampler({k: list(v) for k, v in grid.items()}, seed=TUNE_SEED),
               "random": lambda: optuna.samplers.RandomSampler(seed=TUNE_SEED),
               "tpe": lambda: optuna.samplers.TPESampler(seed=TUNE_SEED)}[method]()
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def f(trial):
        params = ({k: trial.suggest_categorical(k, list(v)) for k, v in grid.items()} if method == "grid"
                  else suggest(trial, space))
        t0 = time.time()
        value, best = objective(params)
        rows.append({"trial": trial.number, "objective": value, "best_iter": best, "seconds": time.time() - t0,
                     "params": json.dumps(params)})
        pd.DataFrame(rows).assign(model=name, method=method).to_csv(path, index=False)
        print(f"{name} {method} trial {trial.number}: {value:.5f} ({rows[-1]['seconds']:.0f} s, best {best}) {params}", flush=True)
        return value
    study.optimize(f, n_trials=n_trials)
    return pd.read_csv(path)


def tune_booster(lib, methods=METHODS):
    """Default configuration, then grid, random and TPE at TUNE_TRIALS trials each, on the nested split."""
    from src.params import TUNE_TRIALS, TUNE_SPACE, TUNE_GRID
    objective = BoostObjective(lib)
    run_study(lib, objective, "default", 1, None)
    for method in methods:
        run_study(lib, objective, method, TUNE_TRIALS, TUNE_SPACE[lib], TUNE_GRID.get(lib))


def tuning_summary():
    """results/tuning_trials.csv (every trial) and results/tuning_best.csv (best per model and method,
    with total wall-clock). Returns (trials, best)."""
    from src.params import RESULTS_DIR
    trials = pd.concat([pd.read_csv(p) for p in sorted(TUNE_DIR.glob("*.csv"))], ignore_index=True)
    # retimed: trial timed again alone because system sleep inflated its first wall-clock (objective unchanged)
    trials["retimed"] = trials["retimed"].fillna(False).astype(bool) if "retimed" in trials else False
    trials = trials[["model", "method", "trial", "objective", "best_iter", "seconds", "retimed", "params"]]
    trials.to_csv(RESULTS_DIR / "tuning_trials.csv", index=False)
    g = trials.groupby(["model", "method"])
    best = trials.loc[g["objective"].idxmin()].set_index(["model", "method"])
    best = best.assign(trials=g.size(), wall_clock_min=g["seconds"].sum() / 60).reset_index()
    best = best[["model", "method", "trials", "objective", "trial", "best_iter", "wall_clock_min", "params"]]
    best.to_csv(RESULTS_DIR / "tuning_best.csv", index=False)
    return trials, best


TUNE_MAX_ROUNDS = 5000          # the boosting cap when the searches ran; MAX_ROUNDS was raised to 10,000 afterwards


def cap_rerun():
    """results/tuning_cap_rerun.csv: every booster trial of the searches that stopped within EARLY_STOP rounds of the
    searches' cap (TUNE_MAX_ROUNDS), and so possibly by the cap, rerun with the current MAX_ROUNDS. The logged trials
    stay as they are; a rerun that beat the chosen configuration (the best non-default search) would change the tuned
    model."""
    import json
    import time
    from src.params import RESULTS_DIR, MAX_ROUNDS, EARLY_STOP
    trials = pd.read_csv(RESULTS_DIR / "tuning_trials.csv")
    hit = trials[(trials["model"] != "mlp") & (trials["best_iter"] > TUNE_MAX_ROUNDS - EARLY_STOP)]
    best = pd.read_csv(RESULTS_DIR / "tuning_best.csv")
    rows = []
    for lib, g in hit.groupby("model"):
        objective = BoostObjective(lib)
        chosen = best.loc[(best["model"] == lib) & (best["method"] != "default"), "objective"].min()
        for r in g.itertuples():
            t0 = time.time()
            value, n = objective(json.loads(r.params))
            rows.append({"model": lib, "method": r.method, "trial": r.trial, "params": r.params,
                         "objective_searched": r.objective, "best_iter_searched": r.best_iter, "objective_rerun": value,
                         "best_iter_rerun": n, "cap_rerun": MAX_ROUNDS, "chosen_objective": chosen,
                         "beats_chosen": bool(value < chosen), "seconds": round(time.time() - t0, 1)})
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "tuning_cap_rerun.csv", index=False)
    return out


def tuned_params(model):
    """Best configuration of `model` over the search methods (results/tuning_best.csv)."""
    import json
    from src.params import RESULTS_DIR
    best = pd.read_csv(RESULTS_DIR / "tuning_best.csv")
    best = best[(best["model"] == model) & (best["method"] != "default")]
    return json.loads(best.loc[best["objective"].idxmin(), "params"])


def tuning_importance(model, seed=0):
    """fANOVA importance of each parameter, from the random and TPE trials of `model`."""
    import json
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
    from src.params import TUNE_SPACE
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dist = {}
    for k, spec in TUNE_SPACE[model].items():
        if spec[0] == "choice":
            dist[k] = CategoricalDistribution(list(spec[1]))
        elif spec[0] in ("int", "int_log"):
            dist[k] = IntDistribution(spec[1], spec[2], log=spec[0] == "int_log")
        else:
            dist[k] = FloatDistribution(spec[1], spec[2], log=spec[0] == "log")
    trials = pd.read_csv(TUNE_DIR / f"{model}__random.csv")
    tpe = TUNE_DIR / f"{model}__tpe.csv"
    if tpe.exists():
        trials = pd.concat([trials, pd.read_csv(tpe)])
    study = optuna.create_study(direction="minimize")
    for _, t in trials.iterrows():
        study.add_trial(optuna.trial.create_trial(params=json.loads(t["params"]), distributions=dist, value=t["objective"]))
    ev = optuna.importance.FanovaImportanceEvaluator(seed=seed)
    return pd.Series(optuna.importance.get_param_importances(study, evaluator=ev)).rename("fANOVA importance")


# ----------------------------------------------------------------------------------------------
# Training size (evaluation/training_size)
# ----------------------------------------------------------------------------------------------
# Set C. Each outer fold's training time_ids are subsampled fold by fold (so the inner fold shrinks
# in the same proportion) with one fixed permutation of the time_ids: smaller samples are subsets of
# larger ones. Penalties, early stopping and s2 are chosen inside the subsample; scores use the full
# validation fold. Set C itself is fitted on all outer-train windows (it uses no target).
SIZE_DIR = CACHE_DIR / "oof" / "size"
SIZE_MODELS = ("ols", "ridge", "lasso", "enet", "lgb", "mlp")


def subsample(tr, inner, frac, seed=None):
    """Keep round(frac x n) time_ids of each training fold (at least 1); if a stock is then missing
    from a fold, add that fold's next time_ids (same permutation) until every stock appears.
    Returns (rows, inner mask)."""
    from src.params import SEED
    if frac >= 1:
        return tr, inner
    ids = np.sort(tr["time_id"].unique())
    rank = pd.Series(np.random.default_rng(SEED if seed is None else seed).permutation(len(ids)), index=ids)
    stocks = set(tr["stock_id"])
    keep = []
    for f, g in tr.groupby("fold"):
        order = rank.reindex(g["time_id"].unique()).sort_values().index.to_numpy()
        n = max(1, int(round(frac * len(order))))
        chosen = list(order[:n])
        have = set(g.loc[g["time_id"].isin(chosen), "stock_id"])
        for t in order[n:]:
            if have >= stocks:
                break
            new = set(g.loc[g["time_id"] == t, "stock_id"])
            if new - have:
                chosen.append(t)
                have |= new
        keep += chosen
    m = tr["time_id"].isin(keep).to_numpy()
    return tr[m].reset_index(drop=True), inner[m]


def size_path(model, frac):
    return SIZE_DIR / f"{model}__C__{frac:g}.parquet"


def size_run(model, frac, force=False):
    """Out-of-fold predictions of `model` on set C trained on a share `frac` of each fold's training windows."""
    import json
    import time
    from src import models
    path = size_path(model, frac)
    if path.exists() and not force:
        return pd.read_parquet(path)
    fit = models._fit_function(model)
    parts, info = [], []
    for k in range(models.N_FOLDS):
        tr, va, inner = models.fold_frames(k, "C")
        tr, inner = subsample(tr, inner, frac)
        t0 = time.time()
        out = fit(tr, va, inner, "C")
        parts.append(models.make_oof(va, out.get("mu"), out.get("s2"), out.get("yhat")))
        short = {a: b for a, b in out.get("info", {}).items() if a not in ("curve", "seeds")}
        if "seeds" in out.get("info", {}):
            short["best_epochs"] = [x["best_epoch"] for x in out["info"]["seeds"]]
        info.append({"fold": k, "seconds": round(time.time() - t0, 2), "train_time_ids": int(tr["time_id"].nunique()),
                     "train_rows": len(tr), "inner_time_ids": int(tr.loc[inner, "time_id"].nunique()), **short})
        print(f"size {model} {frac:g} fold {k}: {info[-1]}", flush=True)
    SIZE_DIR.mkdir(parents=True, exist_ok=True)
    oof = pd.concat(parts, ignore_index=True)
    oof.to_parquet(path, index=False)
    path.with_suffix(".json").write_text(json.dumps(info, default=float))
    return oof


def training_size_table():
    """results/training_size.csv: one row per (model, fraction) with the pooled scores, the mean number
    of training windows and time_ids per fold, and the DM t against OLS at the same fraction."""
    import json
    from src import stats
    from src.params import TRAIN_FRACTIONS, RESULTS_DIR
    rows = []
    for frac in TRAIN_FRACTIONS:
        if not size_path("ols", frac).exists():
            continue
        ols = pd.read_parquet(size_path("ols", frac))
        for m in SIZE_MODELS:
            if not size_path(m, frac).exists():
                continue
            oof = pd.read_parquet(size_path(m, frac))
            info = json.loads(size_path(m, frac).with_suffix(".json").read_text())
            r = {"model": m, "fraction": frac, "train_time_ids": np.mean([i["train_time_ids"] for i in info]),
                 "train_rows": np.mean([i["train_rows"] for i in info]), **stats.scores(oof),
                 "seconds_per_fold": np.mean([i["seconds"] for i in info])}
            for metric in stats.METRICS:
                r[f"dm_t_vs_ols_{metric}"] = np.nan if m == "ols" else stats.dm(oof, ols, metric)["t"]
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "training_size.csv", index=False)
    return out


# ----------------------------------------------------------------------------------------------
# Interpretability (evaluation/interpretability)
# ----------------------------------------------------------------------------------------------
# TreeSHAP on the boosters refit in each fold (cache/models/), on validation rows; permutation
# importance by group for OLS, LightGBM and the MLP on C (RMSPE increase, s2 fixed at the model's).
SHAP_GROUPS = ("A", "vol_other", "book_L1", "L2", "trade", "mkt", "stock", "stock level")


def feature_group(col):
    from src import models
    return "stock level" if col == "stock_rvbar" else models.group_of(col)


def shap_fold(model, set_name, k, n_rows=10_000, n_inter=1_000, seed=0):
    """SHAP values of the fold-k booster on n_rows validation rows (DataFrame, one column per feature),
    the design matrix, and the mean |interaction| matrix on the first n_inter of those rows."""
    from src import models
    tr, va, _ = models.fold_frames(k, set_name)
    p = models.Prep(models.set_columns(set_name, tr)).fit(tr)
    X = p(va).sample(n_rows, random_state=seed + k)
    m = models.load_booster(model, set_name, k)
    if model.startswith("lgb"):
        import shap
        phi = m.predict(X, pred_contrib=True)[:, :-1]
        inter = shap.TreeExplainer(m).shap_interaction_values(X.iloc[:n_inter])
    else:
        from catboost import Pool
        phi = m.get_feature_importance(Pool(X), type="ShapValues")[:, :-1]
        inter = m.get_feature_importance(Pool(X.iloc[:n_inter]), type="ShapInteractionValues")[:, :-1, :-1]
    return pd.DataFrame(phi, columns=X.columns, index=X.index), X, np.abs(inter).mean(axis=0)


def shap_study(runs=(("lgb", "B"), ("lgb", "C"), ("cat", "B"), ("cat", "C")), n_rows=10_000, n_inter=1_000):
    """results/shap_importance.csv (mean |SHAP| by feature and by group, pooled over folds) and
    results/shap_interactions.csv (share of the mean |SHAP interaction| off the diagonal); the per-row
    SHAP values of vol_rv_* are cached for the dependence plots (cache/shap/)."""
    from src import models
    from src.params import RESULTS_DIR, N_FOLDS
    out_dir = CACHE_DIR / "shap"
    out_dir.mkdir(parents=True, exist_ok=True)
    imp, inter_rows = [], []
    for model, s in runs:
        phis, Xs, inters = [], [], []
        for k in range(N_FOLDS):
            phi, X, inter = shap_fold(model, s, k, n_rows, n_inter)
            phis.append(phi)
            Xs.append(X)
            inters.append(inter)
            print(f"shap {model} {s} fold {k}", flush=True)
        phi, X = pd.concat(phis), pd.concat(Xs)
        groups = pd.Series({c: feature_group(c) for c in phi.columns})
        for c in phi.columns:
            imp.append({"model": model, "set": s, "level": "feature", "name": c, "group": groups[c],
                        "mean_abs_shap": float(phi[c].abs().mean())})
        for g in dict.fromkeys(groups):
            imp.append({"model": model, "set": s, "level": "group", "name": g, "group": g,
                        "mean_abs_shap": float(phi[groups.index[groups == g]].sum(axis=1).abs().mean())})
        I = np.mean(inters, axis=0)
        inter_rows.append({"model": model, "set": s, "interaction_share": float((I.sum() - np.trace(I)) / I.sum()),
                           "rows": n_inter * N_FOLDS})
        pd.concat([phi[[c for c in phi.columns if c.startswith("vol_rv_")]].add_prefix("shap_"),
                   X[[c for c in X.columns if c.startswith("vol_rv_")]]], axis=1).to_parquet(out_dir / f"{model}__{s}.parquet")
        pd.DataFrame(I, index=phi.columns, columns=phi.columns).to_parquet(out_dir / f"{model}__{s}__interactions.parquet")
    imp = pd.DataFrame(imp)
    imp.to_csv(RESULTS_DIR / "shap_importance.csv", index=False)
    pd.DataFrame(inter_rows).to_csv(RESULTS_DIR / "shap_interactions.csv", index=False)
    return imp


def linear_slopes(set_name, k=None):
    """OLS (stock fixed effects) slopes of log y on log RV(h), in log units, per fold (fold k's training rows)."""
    from src import models
    from src.params import N_FOLDS
    rows = []
    for f in range(N_FOLDS) if k is None else [k]:
        tr, _, _ = models.fold_frames(f, set_name)
        m = models.LinearFit("ols", models.set_columns(set_name, tr, linear=True)).fit(tr)
        b = pd.Series(m.path_[0][1] / m.within_.sd_, index=m.cols)
        rows.append(b[[c for c in m.cols if c.startswith("vol_rv_")]].rename(f))
    return pd.DataFrame(rows)


def ols_predictor(set_name, k, tr, va):
    """(design matrix of va, predict(design, stock_id) -> mu) for OLS refit on fold k's training rows."""
    from src import models
    m = models.LinearFit("ols", models.set_columns(set_name, tr, linear=True)).fit(tr)
    b = m.path_[0][1]
    return m.prep_(va), lambda D, sid: m.within_.predict(m.within_.z(D.to_numpy(), sid), b, sid)


def booster_predictor(model):
    def make(set_name, k, tr, va):
        from src import models
        p = models.Prep(models.set_columns(set_name, tr)).fit(tr)
        m = models.load_booster(model, set_name, k)
        lib = model.split("_")[0]
        return p(va), lambda D, sid: models._predict(lib, m, D, None) if lib != "lgb" else m.predict(D)
    return make


def permutation_groups(model, predictor, set_name="C", repeats=3, seed=0):
    """RMSPE increase when the columns of one group are permuted jointly across the validation rows
    (pooled over folds, mean over `repeats` permutations); s2 is the model's out-of-fold s2. The stock
    level is the fixed effect (OLS: the stock ids of the intercepts are permuted) or stock_rvbar."""
    from src import models, stats
    from src.params import N_FOLDS
    oof = models.load_oof(model, set_name)
    rng = np.random.default_rng(seed)
    se = {}
    base_se = []
    for k in range(N_FOLDS):
        tr, va, _ = models.fold_frames(k, set_name)
        D, predict = predictor(set_name, k, tr, va)
        o = oof[oof["fold"] == k]
        assert (o["time_id"].to_numpy() == va["time_id"].to_numpy()).all()
        s2, y, sid = o["s2"].to_numpy(), va["y"].to_numpy(), va["stock_id"].to_numpy()

        def sq(mu):
            return stats.losses(y, models.back_transform(mu, s2, "rmspe"), "rmspe")
        mu0 = predict(D, sid)
        assert np.allclose(mu0, o["mu"].to_numpy(), atol=1e-6), "predictor does not reproduce the OOF mu"
        base_se.append(sq(mu0))
        groups = pd.Series({c: feature_group(c) for c in D.columns})
        for g in list(dict.fromkeys(groups)) + (["stock level"] if "stock_rvbar" not in D.columns else []):
            for r in range(repeats):
                perm = rng.permutation(len(D))
                if g == "stock level" and "stock_rvbar" not in D.columns:
                    mu = predict(D, sid[perm])
                else:
                    Dp = D.copy()
                    cols = groups.index[groups == g]
                    Dp[cols] = D[cols].to_numpy()[perm]
                    mu = predict(Dp, sid)
                se.setdefault((g, r), []).append(sq(mu))
    base = float(np.sqrt(np.concatenate(base_se).mean()))
    rows = {}
    for (g, r), parts in se.items():
        rows.setdefault(g, []).append(float(np.sqrt(np.concatenate(parts).mean())) - base)
    return pd.DataFrame([{"model": model, "set": set_name, "group": g, "rmspe_base": base,
                          "rmspe_increase": np.mean(v), "rmspe_increase_sd": np.std(v)} for g, v in rows.items()])


def save_permutation(table):
    """Merge one model's rows into results/permutation_groups.csv."""
    from src.params import RESULTS_DIR
    path = RESULTS_DIR / "permutation_groups.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=table.columns)
    old = old[~old["model"].isin(table["model"].unique())]
    out = pd.concat([old, table], ignore_index=True)
    out.to_csv(path, index=False)
    return out


# ----------------------------------------------------------------------------------------------
# Time order and robustness (evaluation/robustness)
# ----------------------------------------------------------------------------------------------
# The windows are shuffled, but prices are not: the real price level of a stock moves slowly, so
# windows with similar real prices across the 112 stocks are close in calendar time. The recovered
# order is used for evaluation only (blocked folds, neighbor exclusion), never as a feature, and it
# is computed from the cross-validation windows only.
ORDER_PATH = CACHE_DIR / "time_order.parquet"
PRICES_PATH = CACHE_DIR / "real_prices.parquet"


def real_prices(n_jobs=8):
    """CV windows x stocks matrix of real prices R = 0.01 / smallest price gap (data.tick_scale)."""
    from joblib import Parallel, delayed
    if PRICES_PATH.exists():
        return pd.read_parquet(PRICES_PATH)
    w = data.load_windows()
    cv_ids = np.sort(w.loc[w["fold"] >= 0, "time_id"].unique())

    def one(s):
        book = data.load_book(s)
        return data.tick_scale(book[book["time_id"].isin(cv_ids)]).rename(s)
    cols = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(one)(s) for s in data.stock_ids())
    P = pd.concat(cols, axis=1).reindex(cv_ids)
    P.columns = P.columns.astype(str)
    P.to_parquet(PRICES_PATH)
    return P


def price_matrix():
    """Standardized log real prices (CV windows x stocks), missing = 0."""
    L = np.log(real_prices())
    return ((L - L.mean()) / L.std(ddof=0)).fillna(0.0)


ORDER_NEIGHBORS = (10, 15, 20, 25, 30, 40, 50)


def time_order():
    """time_id -> position: the windows sorted by a 1-D spectral embedding of the price matrix (the
    Fiedler vector of the symmetrized k-nearest-neighbor graph, which follows the slow drift of prices).
    k is the smallest in ORDER_NEIGHBORS whose graph is connected (no target, no score involved)."""
    from scipy.sparse.csgraph import connected_components
    from sklearn.manifold import SpectralEmbedding
    from sklearn.neighbors import kneighbors_graph
    if ORDER_PATH.exists():
        return pd.read_parquet(ORDER_PATH).set_index("time_id")
    Z = price_matrix()
    X = Z.to_numpy()
    k = next(k for k in ORDER_NEIGHBORS if connected_components(kneighbors_graph(X, k) + kneighbors_graph(X, k).T)[0] == 1)
    emb = SpectralEmbedding(n_components=1, affinity="nearest_neighbors", n_neighbors=k, random_state=0).fit_transform(X)[:, 0]
    pos = np.empty(len(emb), dtype=int)
    pos[np.argsort(emb)] = np.arange(len(emb))
    out = pd.DataFrame({"time_id": Z.index.to_numpy(), "position": pos, "embedding": emb, "n_neighbors": k})
    out.to_parquet(ORDER_PATH, index=False)
    return out.set_index("time_id")


def order_checks(n_random=200, seed=0):
    """Mean distance between consecutive windows (price matrix) and autocorrelation of the market RV
    (mean log RV(600) over stocks) along the recovered order, against random orders."""
    Z = price_matrix()
    order = time_order()["position"].sort_values().index
    feats = data.cv_frame()
    mkt = np.log(feats["vol_rv_600"]).groupby(feats["time_id"]).mean()

    def step(ids):
        X = Z.loc[ids].to_numpy()
        return float(np.linalg.norm(np.diff(X, axis=0), axis=1).mean())

    def acf(ids, lag):
        x = mkt.loc[ids].to_numpy()
        return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])
    rng = np.random.default_rng(seed)
    rand = [rng.permutation(order) for _ in range(n_random)]
    rows = {"mean step in prices": (step(order), np.mean([step(r) for r in rand]), np.min([step(r) for r in rand]))}
    for lag in (1, 5, 20, 100):
        r = [acf(o, lag) for o in rand]
        rows[f"ACF of market RV, lag {lag}"] = (acf(order, lag), np.mean(r), np.max(r))
    return pd.DataFrame(rows, index=["recovered order", "random orders (mean)", "random orders (best)"]).T


def blocks():
    """time_id -> block 0..4: contiguous fifths of the recovered order."""
    order = time_order()["position"].sort_values()
    block = np.concatenate([np.full(len(c), b) for b, c in enumerate(np.array_split(np.arange(len(order)), 5))])
    return pd.Series(block, index=order.index, name="block")


def purged(k):
    """time_ids dropped from training in blocked fold k: the PURGE windows on each side of the validation
    block k and of the inner block (k+1) mod 5. The windows of the inner block next to block k are dropped
    too (the refit trains on the inner block); the windows of block k itself never are (they are validated on)."""
    from src.params import PURGE, N_FOLDS
    order = time_order()["position"]
    b = blocks()
    pos_of = order.reindex(b.index)
    inner = (k + 1) % N_FOLDS
    drop = set()
    for blk, keep in ((k, (k,)), (inner, (k, inner))):
        p = pos_of[b == blk]
        lo, hi = p.min(), p.max()
        near = order[((order >= lo - PURGE) & (order < lo)) | ((order > hi) & (order <= hi + PURGE))].index
        drop |= {t for t in near if b[t] not in keep}
    return drop


def blocked_frame(k):
    """CV frame with fold = block of the recovered order, minus the windows purged for fold k."""
    from src import models
    df = models.cv_data().copy()
    df["fold"] = blocks().reindex(df["time_id"]).to_numpy()
    return df[~df["time_id"].isin(purged(k))].reset_index(drop=True)


def partition_frame(seed):
    """CV frame with the folds of data.make_cv_partition(seed) (split stability)."""
    from src import models
    df = models.cv_data().copy()
    df["fold"] = data.make_cv_partition(seed).set_index("time_id")["fold"].reindex(df["time_id"]).to_numpy()
    assert df["fold"].notna().all()
    return data.assert_closed(df)


# Split stability (task 02b): the same runs on the main partition and on PARTITION_SEEDS. The MLP runs with one seed
# ("mlp1", src.nets) in its own process, on the main partition too, so that all six partitions compare like with like.
STABILITY_RUNS = [("har", "A"), ("ols", "A"), ("ols", "B"), ("ols", "C"), ("lgb", "C"), ("cat", "C")]
STABILITY_PAIRS = [("mlp1", "C", "ols", "C"), ("cat", "C", "ols", "C"), ("lgb", "C", "ols", "C"),
                   ("ols", "C", "ols", "B"), ("ols", "B", "ols", "A"), ("ols", "A", "har", "A")]


def stability_runs(models_=None):
    """STABILITY_RUNS on every partition of PARTITION_SEEDS (the main partition is already cached). OLS first, which
    also builds set C for every partition and fold, then the boosters."""
    from src import models
    from src.params import PARTITION_SEEDS
    runs = [r for r in STABILITY_RUNS if models_ is None or r[0] in models_]
    for m, s in sorted(runs, key=lambda r: r[0] in ("lgb", "cat")):
        for p in PARTITION_SEEDS:
            models.fit_cv(m, s, scheme=f"part{p}")
            print(f"stability: {m} {s} part{p} done", flush=True)


BLOCKED_RUNS = [("har", "A"), ("har_fe", "A"), ("ols", "A"), ("ols", "B"), ("ols", "C"), ("lgb", "A"),
                ("lgb", "B"), ("lgb", "C"), ("cat", "C"), ("mlp", "C")]
KNNX_RUNS = [("ols", "C"), ("lgb", "C")]


def robustness_table():
    """results/robustness.csv: (a) random vs blocked CV for BLOCKED_RUNS; (b) set C with neighbors within
    h positions excluded, for KNNX_RUNS. DM t on RMSPE and QLIKE within each scheme."""
    from src import models, stats
    from src.params import RESULTS_DIR, KNN_EXCLUDE
    rows = []
    for scheme in ("random", "blocked"):
        oofs = {k: models.load_oof(*k, scheme=scheme) for k in BLOCKED_RUNS if models.oof_path(*k, scheme).exists()}
        for (m, s), o in oofs.items():
            r = {"experiment": "blocked CV", "scheme": scheme, "model": m, "set": s, **stats.scores(o)}
            for metric in stats.METRICS:
                for name, ref in (("har", ("har", "A")), ("previous", (m, stats.PREVIOUS.get(s))), ("ols", ("ols", s))):
                    if ref in oofs and ref != (m, s):
                        r[f"dm_t_vs_{name}_{metric}"] = stats.dm(o, oofs[ref], metric)["t"]
            rows.append(r)
    for m, s in KNNX_RUNS:
        full, base = models.load_oof(m, "C"), models.load_oof(m, "B")
        for h in (0,) + tuple(KNN_EXCLUDE):
            scheme = "random" if h == 0 else f"knnx{h}"
            if not models.oof_path(m, s, scheme).exists():
                continue
            o = models.load_oof(m, s, scheme=scheme)
            sc = stats.scores(o)
            r = {"experiment": "KNN exclusion", "scheme": scheme, "model": m, "set": s, "h": h, **sc,
                 "gain_vs_B_retained": (stats.scores(base)["rmspe"] - sc["rmspe"]) / (stats.scores(base)["rmspe"] - stats.scores(full)["rmspe"])}
            for metric in stats.METRICS:
                r[f"dm_t_vs_B_{metric}"] = stats.dm(o, base, metric)["t"]
                if h:
                    r[f"dm_t_vs_C_{metric}"] = stats.dm(o, full, metric)["t"]
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "robustness.csv", index=False)
    return out


# ----------------------------------------------------------------------------------------------
# Seeds of the tree ensembles (evaluation/robustness, section d)
# ----------------------------------------------------------------------------------------------
SEED_DIR = CACHE_DIR / "oof" / "seeds"
# On set C. XGBoost with its defaults has no randomness (no row or column subsampling), so it has no seed to vary;
# the tuned XGBoost subsamples rows and columns, so it is included.
SEED_MODELS = ("rf", "lgb", "cat", "lgb_tuned", "xgb_tuned", "cat_tuned")
SEED_OFFSETS = (0, 1, 2)                     # seeds SEED + j; j = 0 is the run of the grid (frozen, single seed)
SEED_PARAM = {"rf": "random_state", "lgb": "seed", "xgb": "seed", "cat": "random_seed"}


def seed_path(model, j):
    return SEED_DIR / f"{model}__C__seed{j}.parquet"


def seed_run(model, j, force=False):
    """`model` on set C with seed SEED + j, same protocol as the grid: the out-of-fold frame
    (cache/oof/seeds/<model>__C__seed<j>.parquet) and the predictions behind its s2 (.npz, per fold: the inner-fold
    predictions of the early-stopped booster, or the out-of-bag predictions of the random forest on the outer-train
    rows), so that seeds can be averaged as for the MLP (stats.seeds_table)."""
    import json
    import time
    from src import models
    from src.params import SEED
    path = seed_path(model, j)
    if path.exists() and not force:
        return pd.read_parquet(path)
    lib = model.removesuffix("_tuned")
    params = {**(tuned_params(lib) if model.endswith("_tuned") else {}), SEED_PARAM[lib]: SEED + j}
    parts, info, pred = [], [], {}
    for k in range(models.N_FOLDS):
        tr, va, inner = models.fold_frames(k, "C")
        t0 = time.time()
        if lib == "rf":
            out = models.fit_rf(tr, va, inner, "C", params=params)
        else:
            out = models.fit_boost(tr, va, inner, "C", lib=lib, params=params)
        parts.append(models.make_oof(va, out["mu"], out["s2"]))
        pred[f"fold{k}"] = out["mu_oob" if lib == "rf" else "mu_inner"]
        info.append({"fold": k, "seed": SEED + j, "seconds": round(time.time() - t0, 2),
                     **{a: b for a, b in out["info"].items() if a != "curve"}})
        print(f"seeds {model} seed {SEED + j} fold {k}: {info[-1]}", flush=True)
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    oof = pd.concat(parts, ignore_index=True)
    oof.to_parquet(path, index=False)
    np.savez(path.with_suffix(".npz"), **pred)
    path.with_suffix(".json").write_text(json.dumps(info, default=float))
    return oof


# ----------------------------------------------------------------------------------------------
# Final fit and test (evaluation/test). Written, and dry-run on fold 4, before the freeze.
# ----------------------------------------------------------------------------------------------
FINAL_RULES = """Final-fit rules, decided before any test score (the Method of evaluation/test):
1. Training data. Every cell is refitted on all 3,064 CV windows (343,146 rows). The stock level, the scalers and set C
   (market means, PCA, clusters, neighbor pool) are fitted on these windows. The test windows' set C is built with the
   tools fitted on the CV windows, and their neighbors are CV windows.
2. Penalties and depth. Ridge, lasso and group lasso: the median over the 5 outer folds of the chosen lambda. The tree:
   the median depth.
3. Elastic net. The most frequent mix alpha over the 5 folds; if there is a tie, the alpha with the lower mean (over
   the 5 folds) of the best inner loss at that alpha. Then the median lambda among the folds that chose it.
4. Boosters. The median over the 5 folds of the CV refit rounds (round(1.2 x best)), with no further scaling.
5. MLP and GRU. Per seed, the median over the 5 folds of that seed's CV refit epochs. The MLP keeps its CV schedule
   (cosine over 100 epochs); the GRU uses its v2 refit schedule (warm-up, then cosine to 0) over exactly that many
   epochs. mu is averaged over the seeds, as in CV.
6. Random forest. Same configuration; s2 from its out-of-bag errors.
7. s2 for the test set. Per stock, the uncentered mean of the squared log out-of-fold residuals, log y - mu, of that
   cell's CV predictions (for multi-seed cells, the averaged predictions), over the training windows. Same
   back-transforms as CV: exp(mu - 1.5 s2) for RMSPE and exp(mu + s2) for QLIKE.
8. Tuned cells. Their tuned configuration (results/tuning_best.csv), under the same rules.
9. WLS. Fitted in levels on all CV windows, forecasts floored at 1e-5 (as every level model).
Cells without hyperparameters (naive, HAR, HAR-log, HAR-FE, OLS) are fitted as in CV. The scoring rows reach the fits
without their target; it is merged in only to score (load_final).
"""
FINAL_DIR = {"dry": CACHE_DIR / "dry", "test": TEST_DIR}
TORCH_MODELS = ("mlp", "mlp_tuned", "gru")


def final_frames(set_name, split):
    """(training rows, scoring rows without the target) of the final fit.

    split "test": all CV windows, and the test windows (TEST_OPEN only; set C from final_setc).
    split "dry": folds 0-3 as the CV windows and fold 4 as a stand-in test set; set C is then the cached set C of
    outer fold 4, whose tools were fitted on folds 0-3 and whose neighbors are windows of folds 0-3."""
    from src import models
    if split == "dry":
        tr, te, _ = models.fold_frames(4, set_name)
    else:
        assert split == "test" and TEST_OPEN, "the test set is closed (params.TEST_OPEN = False)"
        tr, te = data.cv_frame(), data.test_frame()
        if models.uses_setc(set_name):
            setc = final_setc()
            tr = tr.merge(setc, on=["stock_id", "time_id"], how="left", validate="one_to_one")
            te = te.merge(setc, on=["stock_id", "time_id"], how="left", validate="one_to_one")
    return tr.reset_index(drop=True), te.drop(columns=["y"]).reset_index(drop=True)


def final_setc():
    """Set C of the final fit (rule 1): cross.CrossSection fitted on all CV time_ids and applied to the CV and the test
    windows (cache/setc/final.parquet). TEST_OPEN only."""
    import json
    from src import cross
    from src.params import SETC_DIR
    assert TEST_OPEN, "the test set is closed (params.TEST_OPEN = False)"
    path = SETC_DIR / "final.parquet"
    if not path.exists():
        cv = data.cv_frame()
        df = pd.concat([cv, data.test_frame().drop(columns=["y"])], ignore_index=True)     # set C reads no target
        cs = cross.CrossSection().fit(df, cv["time_id"].unique())
        cs.transform(df).to_parquet(path, index=False)
        path.with_suffix(".json").write_text(json.dumps(cs.summary(), default=float))
    return pd.read_parquet(path)


def final_config(model, set_name):
    """Hyperparameters of the final fit of one cell, from its CV info file (rules 2 to 5 and 8)."""
    from src import models
    base = model.removesuffix("_tuned")
    info = models.load_info(model, set_name)
    if base in ("ridge", "lasso", "glasso"):
        return {"lambda": float(np.median([i["lambda"] for i in info])), **({"l1_ratio": 1.0} if base == "lasso" else {})}
    if base == "enet":
        counts = pd.Series([i["l1_ratio"] for i in info]).value_counts()
        top = sorted(counts[counts == counts.max()].index)
        if len(top) > 1:
            loss = {r: float(np.mean([i["inner_loss_by_l1_ratio"][str(r)] for i in info])) for r in top}
            top = [min(loss, key=loss.get)]
        r = float(top[0])
        return {"l1_ratio": r, "lambda": float(np.median([i["lambda"] for i in info if i["l1_ratio"] == r]))}
    if base == "tree":
        return {"depth": int(np.median([i["depth"] for i in info]))}
    if base in ("lgb", "xgb", "cat"):
        return {"rounds": int(np.median([i["refit_rounds"] for i in info]))}
    if base in ("mlp", "gru"):
        seeds = [s["seed"] for s in info[0]["seeds"]]
        assert all([s["seed"] for s in i["seeds"]] == seeds for i in info)
        return {"epochs": {int(s): int(np.median([i["seeds"][j]["refit_epochs"] for i in info])) for j, s in enumerate(seeds)}}
    return {}


def final_s2(model, set_name, tr):
    """Rule 7: per stock, the mean of (log y - mu)^2 over the cell's CV out-of-fold rows of the training windows."""
    from src import models
    oof = models.load_oof(model, set_name)
    oof = oof[oof["time_id"].isin(tr["time_id"].unique())]
    assert len(oof) == len(tr), "the training windows do not match the out-of-fold rows"
    return models.stock_s2(np.log(oof["y"].to_numpy()), oof["mu"].to_numpy(), oof["stock_id"])


def final_fit(model, set_name, tr, te, cfg):
    """One non-torch cell fitted on the training rows tr with the configuration cfg (final_config): mu (log models) or
    yhat (level models) for the scoring rows te, which carry no target; the random forest also returns its s2 from the
    out-of-bag errors (rule 6)."""
    from src import models
    from src.params import RF_PARAMS, DT_MIN_LEAF
    base = model.removesuffix("_tuned")
    if base == "naive":
        return {"yhat": te["vol_rv_600"].to_numpy()}
    if base == "har":
        return {"yhat": models.har_fp(tr, te)}
    if base == "har_log":
        return {"mu": models.har_log_fp(tr, te)}
    if base == "har_fe":
        return {"mu": models.har_fe_fp(tr, te)}
    if base in models.LINEAR:
        m = models.LinearFit(base, models.set_columns(set_name, tr, linear=True)).fit(tr, cfg or None)
        pred = m.predict(te, m.path_[0][1])
        return {"yhat": pred} if m.level else {"mu": pred}
    p = models.Prep(models.set_columns(set_name, tr)).fit(tr)
    X, Xte, logy = p(tr).to_numpy(), p(te).to_numpy(), np.log(tr["y"].to_numpy())
    if base == "tree":
        from sklearn.tree import DecisionTreeRegressor
        m = DecisionTreeRegressor(max_depth=cfg["depth"], min_samples_leaf=DT_MIN_LEAF, random_state=0).fit(X, logy)
        return {"mu": m.predict(Xte)}
    if base == "rf":
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(**RF_PARAMS).fit(X, logy)
        return {"mu": m.predict(Xte), "s2_stock": models.stock_s2(logy, m.oob_prediction_, tr["stock_id"])}
    params = tuned_params(base) if model.endswith("_tuned") else None
    m, n, _ = models._boost(base, p(tr), logy, rounds=cfg["rounds"], params=params)
    return {"mu": models._predict(base, m, p(te), n)}


def final_path(model, set_name, split):
    return FINAL_DIR[split] / f"{model}__{set_name}.parquet"


def final_run(model, set_name, split, force=False, fit=None, cfg=None):
    """Final fit of one cell on `split` ("dry" or "test"): predictions for the scoring rows (stock_id, time_id, fold,
    mu, s2, yhat_rmspe, yhat_qlike; no target) in cache/<split>/<model>__<set>.parquet, and the configuration, sizes
    and seconds in .json. `fit` is final_fit, or nets.final_fit_net for the networks; `cfg` overrides final_config
    (the GRU smoke test of the dry run)."""
    import json
    import time
    from src import models
    from src.params import VOL_FLOOR
    path = final_path(model, set_name, split)
    if path.exists() and not force:
        return pd.read_parquet(path)
    tr, te = final_frames(set_name, split)
    cfg = final_config(model, set_name) if cfg is None else cfg
    t0 = time.time()
    out = (fit or final_fit)(model, set_name, tr, te, cfg)
    pred = te[["stock_id", "time_id", "fold"]].copy()
    if "yhat" in out:
        yhat = np.maximum(np.asarray(out["yhat"], float), VOL_FLOOR)
        pred["mu"], pred["s2"], pred["yhat_rmspe"], pred["yhat_qlike"] = np.log(yhat), np.nan, yhat, yhat
    else:
        s2 = models.s2_for(out["s2_stock"] if "s2_stock" in out else final_s2(model, set_name, tr), te["stock_id"])
        pred["mu"], pred["s2"] = np.asarray(out["mu"], float), s2
        pred["yhat_rmspe"] = models.back_transform(pred["mu"], s2, "rmspe")
        pred["yhat_qlike"] = models.back_transform(pred["mu"], s2, "qlike")
    assert np.isfinite(pred[["mu", "yhat_rmspe", "yhat_qlike"]].to_numpy()).all() and (pred["yhat_rmspe"] > 0).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(path, index=False)
    path.with_suffix(".json").write_text(json.dumps(
        {"model": model, "set": set_name, "split": split, "config": cfg, "seconds": round(time.time() - t0, 2),
         "train_rows": len(tr), "train_time_ids": int(tr["time_id"].nunique()), "rows": len(te),
         "s2": "out of bag" if "s2_stock" in out else ("none (level model)" if "yhat" in out else "rule 7")},
        indent=1, default=float))
    print(f"final {split} {model} {set_name}: {time.time() - t0:.1f} s, config {cfg}", flush=True)
    return pred


def load_final(model, set_name, split):
    """Final-fit predictions of one cell with the target merged in, for scoring only (after every fit)."""
    from src import models
    pred = pd.read_parquet(final_path(model, set_name, split))
    y = (models.cv_data() if split == "dry" else data.test_frame())[["stock_id", "time_id", "y"]]
    return pred.merge(y, on=["stock_id", "time_id"], how="left", validate="one_to_one")[models.OOF_COLS]


def final_cells(torch=False):
    """The cells of the freeze list (stats.grid_keys), without (torch=False) or with only (True) the networks."""
    from src import stats
    return [(m, s) for m, s in stats.grid_keys() if (m in TORCH_MODELS) == torch]


def dry_run_table():
    """results/dry_run.csv: each cell fitted on folds 0-3 under the final-fit rules and scored on fold 4 (its stand-in
    score), against its CV score on fold 4 (the fold-4 rows of its out-of-fold file); gap in %, and a flag when either
    metric is more than 2% apart. The GRU of the dry run is a smoke test (1 seed, 2 epochs), not comparable."""
    from src import models, stats
    rows = []
    for m, s in stats.grid_keys():
        if not final_path(m, s, "dry").exists():
            continue
        a = stats.scores(load_final(m, s, "dry"))
        o = models.load_oof(m, s)
        b = stats.scores(o[o["fold"] == 4])
        r = {"model": m, "set": s}
        for metric in ("rmspe", "qlike"):
            r[f"{metric}_stand_in"], r[f"{metric}_cv_fold4"] = a[metric], b[metric]
            r[f"{metric}_gap_pct"] = 100 * (a[metric] / b[metric] - 1)
        r["smoke"] = m == "gru"
        r["flag"] = (not r["smoke"]) and max(abs(r["rmspe_gap_pct"]), abs(r["qlike_gap_pct"])) > 2
        rows.append(r)
    out = pd.DataFrame(rows)
    from src.params import RESULTS_DIR
    out.to_csv(RESULTS_DIR / "dry_run.csv", index=False)
    return out

# ----------------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------------
if __name__ == "__main__":
    # python -m src.evaluation tune lgb xgb | ablation | ...
    import sys
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "tune":
        for lib in args:
            tune_booster(lib)
        tuning_summary()
    elif cmd == "cap_rerun":                # the search trials stopped by the old 5,000-round cap, rerun with MAX_ROUNDS
        print(cap_rerun())
    elif cmd == "ablation":
        print(ablation_c())
    elif cmd == "shap":
        shap_study()
    elif cmd == "permutation":              # python -m src.evaluation permutation ols lgb
        for m in args:
            save_permutation(permutation_groups(m, ols_predictor if m == "ols" else booster_predictor(m)))
    elif cmd == "robustness":
        print(robustness_table())
    elif cmd == "stability":                # python -m src.evaluation stability [ols har lgb cat]
        stability_runs(args or None)
    elif cmd == "size":                     # python -m src.evaluation size ols ridge lasso enet lgb
        from src.params import TRAIN_FRACTIONS
        for frac in TRAIN_FRACTIONS:
            for m in args:
                size_run(m, frac)
        training_size_table()
    elif cmd == "test":                     # python -m src.evaluation test [dry] [--force]: every non-torch cell
        split = "dry" if "dry" in args else "test"
        for m, s in final_cells():
            final_run(m, s, split, force="--force" in args)
        if split == "dry":
            print(dry_run_table().round(4).to_string())
        if all(final_path(m, s, split).exists() for m, s in final_cells() + final_cells(torch=True)):
            from src import stats
            print(stats.write_split_results(split))
    elif cmd == "seeds":                    # python -m src.evaluation seeds [rf lgb ...] (seed runs, results/seeds.csv)
        from src import stats
        for m in args or SEED_MODELS:
            for j in SEED_OFFSETS:
                seed_run(m, j)
        if all(seed_path(m, j).exists() for m in SEED_MODELS for j in SEED_OFFSETS):
            print(stats.seeds_table())
    else:
        raise SystemExit(f"unknown command {cmd}")
