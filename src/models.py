"""Model transforms, benchmarks, linear family, trees, the cross-validation driver and the back-transform.

Protocol (README, "Evaluation protocol")
- Outer fold k is the validation fold; the other 4 folds are the outer-train rows.
- The inner fold is (k+1) mod 5, inside the outer-train rows. It is used to early-stop flexible
  models, to choose penalties, and to estimate s2.
- Log models forecast mu = E[log y | x] (MSE on log y). s2 is per stock: the mean squared log
  residual on the inner fold of a model fitted on the other 3 folds (cross-fitted). Point forecasts
  exp(mu - 1.5 s2) for RMSPE and exp(mu + s2) for QLIKE are the optima if log y | x ~ N(mu, s2).
- Flexible models are then refit on all 4 outer-train folds with round(1.2 x best iteration).
- Level models forecast y directly (floored at 1e-5) and use it for both metrics.
- Stock level: linear models get stock fixed effects (within-stock demeaning on the training rows);
  every other model gets stock_rvbar, the stock's mean log y on its training rows.

Entry point: fit_cv(name, sets) returns the cached out-of-fold predictions (cache/oof/) if they exist,
and fits them otherwise. Heavy runs: python -m src.models <name> ... --sets A B C.

GBM libraries are imported inside their fit functions only (torch must never share a process with
them on macOS; torch lives in nets.py).
"""

import json
import sys
import time

import numpy as np
import pandas as pd

from src import data
from src.params import (VOL_FLOOR, LOG_COLS, LOG_CENTER_COLS, LOG1P_COLS, RAW_COLS, GROUPS, SETS,
                        SETC_TOOLS, WINDOW_GROUPS, GRID_SETS, N_FOLDS, OOF_DIR, MODEL_DIR, SPLIT_SEED,
                        ENET_L1_RATIOS, N_LAMBDAS, LGB_PARAMS, XGB_PARAMS, CAT_PARAMS, RF_PARAMS,
                        DT_DEPTHS, DT_MIN_LEAF, MAX_ROUNDS, EARLY_STOP, REFIT_FACTOR, CD_MAX_ITER, CD_TOL)

OOF_COLS = ["stock_id", "time_id", "fold", "y", "mu", "s2", "yhat_rmspe", "yhat_qlike"]

# ----------------------------------------------------------------------------------------------
# Model transforms
# ----------------------------------------------------------------------------------------------
# - vol_*: log, floored at 1e-5 (a few windows have no return in the last 150 s);
# - book_spread, book_gap: log (both are > 0 in every window);
# - book_depth1, book_depth12, trade_vol: log, then centered per stock with training means
#   (trade_vol is 0 in windows without trades; it is floored at 1 share, the smallest trade);
# - trade_n, trade_size: log1p;
# - book_imb*, trade_sgn: raw (bounded in [0, 1]);
# - set C columns (mkt_*, stock_*) are built on the model scale in cross.py and pass through.
# Level models (WLS, lasso in levels) keep the vol_* features in levels (volatility units).


def transform(df, cols=None, vol_levels=False):
    """Features `cols` on the model scale (before the per-stock centering)."""
    cols = list(df.columns.intersection(LOG_COLS + LOG_CENTER_COLS + LOG1P_COLS + RAW_COLS)) if cols is None else cols
    out = {}
    for c in cols:
        x = df[c].to_numpy(float)
        if c.startswith("vol_"):
            out[c] = x if vol_levels else np.log(np.maximum(x, VOL_FLOOR))
        elif c in LOG_COLS:
            out[c] = np.log(x)
        elif c in LOG_CENTER_COLS:
            out[c] = np.log(np.maximum(x, 1.0))
        elif c in LOG1P_COLS:
            out[c] = np.log1p(x)
        else:                                   # RAW_COLS and set C
            out[c] = x
    out = pd.DataFrame(out, index=df.index)
    assert np.isfinite(out.to_numpy()).all(), "non-finite transformed feature"
    return out


def stock_means(X, stock_id, cols=LOG_CENTER_COLS):
    """Per-stock means of `cols` (computed on training rows)."""
    return X[list(cols)].groupby(np.asarray(stock_id)).mean()


def center(X, stock_id, means, cols=LOG_CENTER_COLS):
    """Subtract the per-stock training means from `cols`."""
    X = X.copy()
    cols = list(cols)
    X[cols] = X[cols].to_numpy() - means.reindex(np.asarray(stock_id))[cols].to_numpy()
    return X


def uses_setc(set_name):
    """True if the set contains set C columns (fitted per fold in cross.py)."""
    return any(t in SETC_TOOLS for t in SETS[set_name])


def set_columns(set_name, frame, linear=False):
    """Feature columns of an information set present in `frame` (stock level not included).

    Window groups first (params.WINDOW_GROUPS order), then the mkt_* columns of the set's set C
    tools in the frame's order, then stock_load* (PCA) and stock_clu (clusters; a label, for trees only).
    """
    groups = SETS[set_name]
    cols = [c for g in groups if g in WINDOW_GROUPS for c in GROUPS[g]]
    tools = [t for t in groups if t in SETC_TOOLS]
    if tools:
        prefixes = tuple(p for t in tools for p in SETC_TOOLS[t] if p.startswith("mkt_"))
        cols += [c for c in frame.columns if c.startswith(prefixes)]
        if "pca" in tools:
            cols += [c for c in frame.columns if c.startswith("stock_load")]
        if "clusters" in tools and not linear and "stock_clu" in frame.columns:
            cols.append("stock_clu")
    return cols


def group_of(col):
    """Group of a feature column (GROUPS for window features; mkt / stock for set C)."""
    for g in WINDOW_GROUPS:
        if col in GROUPS[g]:
            return g
    if col.startswith("mkt_"):
        return "mkt"
    if col.startswith("stock_"):
        return "stock"
    raise KeyError(col)


class Prep:
    """Design matrix of one fit, with every statistic taken from that fit's training rows.

    Per-stock centering of log depth and log volume; stock_rvbar (mean log y of the stock) unless
    rvbar=False; optional standardization (mean 0, std 1).
    """

    def __init__(self, cols, rvbar=True, standardize=False, vol_levels=False):
        self.cols, self.rvbar, self.standardize, self.vol_levels = list(cols), rvbar, standardize, vol_levels
        self.center_cols = [c for c in LOG_CENTER_COLS if c in self.cols]

    def fit(self, df):
        X = transform(df, self.cols, self.vol_levels)
        if self.center_cols:
            self.means_ = stock_means(X, df["stock_id"], self.center_cols)
            X = center(X, df["stock_id"], self.means_, self.center_cols)
        if self.rvbar:
            self.rvbar_ = np.log(df["y"]).groupby(df["stock_id"].to_numpy()).mean()
            X["stock_rvbar"] = self.rvbar_.reindex(df["stock_id"]).to_numpy()
        if self.standardize:
            self.m_, self.s_ = X.mean(), X.std(ddof=0).replace(0, 1.0)
        return self

    def __call__(self, df):
        X = transform(df, self.cols, self.vol_levels)
        if self.center_cols:
            X = center(X, df["stock_id"], self.means_, self.center_cols)
        if self.rvbar:
            X["stock_rvbar"] = self.rvbar_.reindex(df["stock_id"]).to_numpy()
            assert X["stock_rvbar"].notna().all(), "stock without training rows"
        if self.standardize:
            X = (X - self.m_) / self.s_
        return X


# ----------------------------------------------------------------------------------------------
# Back-transform, s2, out-of-fold frames
# ----------------------------------------------------------------------------------------------

def back_transform(mu, s2, metric):
    """exp(mu - 1.5 s2) for RMSPE, exp(mu + s2) for QLIKE."""
    k = {"rmspe": -1.5, "qlike": 1.0}[metric]
    return np.exp(np.asarray(mu, float) + k * np.asarray(s2, float))


def stock_s2(logy, mu, stock_id):
    """Per-stock mean squared log residual (a Series indexed by stock_id)."""
    r2 = (np.asarray(logy, float) - np.asarray(mu, float)) ** 2
    return pd.Series(r2).groupby(np.asarray(stock_id)).mean()


def s2_for(s2_stock, stock_id):
    out = s2_stock.reindex(np.asarray(stock_id)).to_numpy()
    assert np.isfinite(out).all(), "stock without an s2"
    return out


def make_oof(va, mu=None, s2=None, yhat=None):
    """Out-of-fold frame of one validation fold (OOF_COLS)."""
    out = va[["stock_id", "time_id", "fold", "y"]].reset_index(drop=True)
    if yhat is not None:
        yhat = np.maximum(np.asarray(yhat, float), VOL_FLOOR)
        out["mu"], out["s2"] = np.log(yhat), np.nan
        out["yhat_rmspe"] = out["yhat_qlike"] = yhat
    else:
        out["mu"], out["s2"] = np.asarray(mu, float), np.asarray(s2, float)
        out["yhat_rmspe"] = back_transform(mu, s2, "rmspe")
        out["yhat_qlike"] = back_transform(mu, s2, "qlike")
    return out[OOF_COLS]


def oof_path(model, set_name, scheme="random"):
    """cache/oof/<model>__<set>.parquet (CV folds) or cache/oof/<scheme>/... (robustness schemes)."""
    return (OOF_DIR if scheme == "random" else OOF_DIR / scheme) / f"{model}__{set_name}.parquet"


def load_oof(model, set_name, scheme="random"):
    return data.assert_closed(pd.read_parquet(oof_path(model, set_name, scheme)))


def load_info(model, set_name, scheme="random"):
    return json.loads(oof_path(model, set_name, scheme).with_suffix(".json").read_text())


# ----------------------------------------------------------------------------------------------
# Folds and the cross-validation driver
# ----------------------------------------------------------------------------------------------

_FRAME = {}


def cv_data(seed=SPLIT_SEED):
    """Cross-validation windows (test windows dropped), cached in memory."""
    if seed not in _FRAME:
        _FRAME[seed] = data.cv_frame(seed)
    return _FRAME[seed]


def fold_frames(k, set_name, seed=SPLIT_SEED, scheme="random"):
    """(outer-train rows, validation rows, inner mask) of outer fold k.

    inner is a boolean array over the outer-train rows: True on the inner fold (k+1) mod 5.
    For set C, the mkt_* and stock_* columns fitted on the outer-train time_ids are merged in.
    scheme "blocked" replaces the folds by contiguous blocks of the recovered time order (purged);
    "knnx<h>" keeps the folds and excludes neighbors within h positions; "part<s>" uses the partition
    data.make_cv_partition(s) of the same CV windows (evaluation/robustness).
    """
    if scheme == "blocked":
        from src import evaluation
        df = evaluation.blocked_frame(k)
    elif scheme.startswith("part"):
        from src import evaluation
        df = evaluation.partition_frame(int(scheme[4:]))
    else:
        df = cv_data(seed)
    if uses_setc(set_name):
        from src import cross
        df = df.merge(cross.fold_features(k, seed, scheme), on=["stock_id", "time_id"], how="left", validate="one_to_one")
    tr = data.assert_closed(df[df["fold"] != k].reset_index(drop=True))
    va = data.assert_closed(df[df["fold"] == k].reset_index(drop=True))
    inner = (tr["fold"] == (k + 1) % N_FOLDS).to_numpy()
    return tr, va, inner


def _fit_function(model):
    """MODELS[model]; the networks register themselves when src.nets is imported, which is only
    allowed in a process without LightGBM, XGBoost or CatBoost (macOS deadlock)."""
    if model not in MODELS:
        gbm = [m for m in ("lightgbm", "xgboost", "catboost") if m in sys.modules]
        assert not gbm, f"{model} needs torch, which cannot share a process with {gbm}: run python -m src.nets"
        import src.nets  # noqa: F401  (registers the networks in MODELS)
    return MODELS[model]


def cv_run(model, set_name, force=False, seed=SPLIT_SEED, verbose=True, scheme="random", **kw):
    """Out-of-fold predictions of `model` on `set_name`, cached in cache/oof/<model>__<set>.parquet.

    The fit function MODELS[model](tr, va, inner, set_name, **kw) returns a dict with either
    mu and s2 (log models) or yhat (level models), an info dict (penalty, iterations, ...) and,
    for boosters and networks, the refit model (saved to cache/models/ for interpretability).
    """
    path = oof_path(model, set_name, scheme)
    if path.exists() and not force:
        return data.assert_closed(pd.read_parquet(path))
    fit = _fit_function(model)
    parts, info = [], []
    for k in range(N_FOLDS):
        tr, va, inner = fold_frames(k, set_name, seed, scheme)
        t0 = time.time()
        out = fit(tr, va, inner, set_name, **kw)
        sec = time.time() - t0
        parts.append(make_oof(va, out.get("mu"), out.get("s2"), out.get("yhat")))
        info.append({"fold": k, "seconds": round(sec, 2), **out.get("info", {})})
        if "save" in out and scheme == "random":
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            out["save"](MODEL_DIR / f"{model}__{set_name}__fold{k}")
        if verbose:
            short = {a: b for a, b in out.get("info", {}).items() if a not in ("curve", "seeds")}
            print(f"{model} {set_name} fold {k}: {sec:.1f} s {short}", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(path, index=False)
    path.with_suffix(".json").write_text(json.dumps(info, indent=1, default=float))
    return oof


def fit_cv(name, sets=GRID_SETS, force=False, seed=SPLIT_SEED, **kw):
    """Out-of-fold predictions of model `name` on each set: the cached file if present, else a fit.

    `sets` is one set name (returns a frame) or a sequence of names (returns {set: frame}).
    """
    if isinstance(sets, str):
        return cv_run(name, sets, force=force, seed=seed, **kw)
    return {s: cv_run(name, s, force=force, seed=seed, **kw) for s in sets}


def cross_fit_s2(fit_predict, tr, inner):
    """s2 per stock: fit on the inner-train rows, mean squared log residual on the inner fold.

    fit_predict(train_rows, predict_rows) -> mu for predict_rows.
    """
    it, iv = tr[~inner], tr[inner]
    return stock_s2(np.log(iv["y"]), fit_predict(it, iv), iv["stock_id"])


# ----------------------------------------------------------------------------------------------
# Benchmarks
# ----------------------------------------------------------------------------------------------
HAR_COLS = GROUPS["A"]                      # vol_rv_600, vol_rv_300, vol_rv_150


def ols(X, y):
    """Least squares with an intercept; returns a predict function."""
    X1 = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(X1, y, rcond=None)[0]

    def predict(Z):
        return b[0] + np.asarray(Z, float) @ b[1:]
    predict.coef = b
    return predict


def log_har(d):
    return np.log(np.maximum(d[HAR_COLS].to_numpy(float), VOL_FLOOR))


def fit_naive(tr, va, inner, set_name):
    """Persistence: y_hat = RV(600) of the observed window."""
    return {"yhat": va["vol_rv_600"].to_numpy()}


def har_fp(a, b):
    """HAR in levels fitted on rows a, forecast y for rows b."""
    return ols(a[HAR_COLS].to_numpy(float), a["y"].to_numpy())(b[HAR_COLS].to_numpy(float))


def har_log_fp(a, b):
    """Log HAR fitted on rows a, mu for rows b."""
    return ols(log_har(a), np.log(a["y"]))(log_har(b))


def har_fe_fp(a, b):
    """Log HAR with stock dummies fitted on rows a (the stocks of a), mu for rows b."""
    stocks = np.sort(a["stock_id"].unique())

    def design(d):
        D = (d["stock_id"].to_numpy()[:, None] == stocks[None, :]).astype(float)
        return np.column_stack([D, log_har(d)])
    beta = np.linalg.lstsq(design(a), np.log(a["y"].to_numpy()), rcond=None)[0]
    return design(b) @ beta


def fit_har(tr, va, inner, set_name):
    """HAR in levels (Corsi, 2009, inside the window): pooled OLS of y on RV(600), RV(300), RV(150)."""
    return {"yhat": har_fp(tr, va)}


def fit_har_log(tr, va, inner, set_name):
    """Log HAR, pooled: OLS of log y on the log RVs; back-transformed with the cross-fitted s2."""
    s2 = cross_fit_s2(har_log_fp, tr, inner)
    return {"mu": har_log_fp(tr, va), "s2": s2_for(s2, va["stock_id"])}


def fit_har_fe(tr, va, inner, set_name):
    """Log HAR with stock fixed effects: OLS on the log RVs and one dummy per stock (no FWL)."""
    s2 = cross_fit_s2(har_fe_fp, tr, inner)
    return {"mu": har_fe_fp(tr, va), "s2": s2_for(s2, va["stock_id"])}


# ----------------------------------------------------------------------------------------------
# Linear family
# ----------------------------------------------------------------------------------------------
# One weighted objective (proposal, section 4), on features standardized with the training rows:
#     min_b  1/n sum_i w_i (t_i - z_i'b)^2 + penalty(b),
# with t = log y and w = 1 (log models), or t = y and w = 1/y^2 (level models: the loss is then
# RMSPE^2, so the fit targets the metric directly). Stock fixed effects enter by Frisch-Waugh-
# Lovell: t and z are demeaned within each stock with (weighted) training means, so the per-stock
# intercepts are unpenalized and restored at prediction. Penalties are chosen on the inner fold.


class Within:
    """Within-stock (weighted) demeaning of X and t, then standardization of X (FWL)."""

    def fit(self, X, t, stock_id, w):
        stock_id = np.asarray(stock_id)
        w = np.asarray(w, float) / np.mean(w)
        sw = pd.Series(w).groupby(stock_id).sum()
        self.xbar_ = pd.DataFrame(X * w[:, None]).groupby(stock_id).sum().div(sw, axis=0)
        self.tbar_ = pd.Series(t * w).groupby(stock_id).sum() / sw
        Xd = X - self.xbar_.reindex(stock_id).to_numpy()
        sd = np.sqrt((w[:, None] * Xd ** 2).sum(axis=0) / w.sum())
        Xc = X - (w[:, None] * X).sum(axis=0) / w.sum()
        raw = np.sqrt((w[:, None] * Xc ** 2).sum(axis=0) / w.sum())
        # a column constant within every stock would be rounding noise after demeaning
        assert ((sd > 1e-8 * raw) | (raw == 0)).all(), "column absorbed by the stock fixed effects"
        self.sd_ = np.where(sd > 0, sd, 1.0)
        return Xd / self.sd_, t - self.tbar_.reindex(stock_id).to_numpy(), w

    def z(self, X, stock_id):
        xbar = self.xbar_.reindex(np.asarray(stock_id)).to_numpy()
        assert np.isfinite(xbar).all(), "stock without training rows"
        return (X - xbar) / self.sd_

    def predict(self, Z, b, stock_id):
        return self.tbar_.reindex(np.asarray(stock_id)).to_numpy() + Z @ b


def group_lasso(G, c, groups, lam, b0=None, tol=1e-9, max_iter=50_000):
    """Group lasso by proximal gradient (FISTA) on the Gram form of the least squares loss.

    Minimizes  1/2 b'Gb - c'b + lam sum_g sqrt(p_g) ||b_g||_2,  which equals
    1/(2n) ||t - Zb||^2 + penalty up to a constant when G = Z'Z/n and c = Z't/n.
    Each step is a gradient step on the smooth part with step 1/L (L = largest eigenvalue of G),
    then the proximal map of the penalty, which is block soft-thresholding:
        b_g <- max(0, 1 - step lam sqrt(p_g) / ||v_g||) v_g.
    A group is either zero as a whole or active as a whole. FISTA adds Nesterov momentum.
    """
    groups = np.asarray(groups)
    labels = list(dict.fromkeys(groups))
    idx = [np.flatnonzero(groups == g) for g in labels]
    step = 1.0 / np.linalg.eigvalsh(G).max()
    thr = step * lam * np.sqrt([len(i) for i in idx])
    b = np.zeros(len(c)) if b0 is None else b0.copy()
    z, theta = b.copy(), 1.0
    for _ in range(max_iter):
        v = z - step * (G @ z - c)
        b_new = np.zeros_like(v)
        for i, th in zip(idx, thr):
            nv = np.linalg.norm(v[i])
            if nv > th:
                b_new[i] = (1 - th / nv) * v[i]
        theta_new = (1 + np.sqrt(1 + 4 * theta ** 2)) / 2
        z = b_new + (theta - 1) / theta_new * (b_new - b)
        done = np.linalg.norm(b_new - b) <= tol * max(1.0, np.linalg.norm(b))
        b, theta = b_new, theta_new
        if done:
            break
    return b


def group_lambda_max(c, groups):
    """Smallest lam with b = 0: max over groups of ||c_g|| / sqrt(p_g)."""
    groups = np.asarray(groups)
    return max(np.linalg.norm(c[groups == g]) / np.sqrt((groups == g).sum()) for g in dict.fromkeys(groups))


def linear_path(kind, Z, t, w, groups, params=None):
    """Coefficients of one linear model on standardized, within-demeaned (Z, t) with weights w.

    Returns a list of (params, b): the whole penalty path, or the single fit at `params`.
    """
    from sklearn.linear_model import enet_path
    n = len(t)
    sw = np.sqrt(w)
    Zw, tw = Z * sw[:, None], t * sw
    if kind in ("ols", "wls"):
        return [({}, np.linalg.lstsq(Zw, tw, rcond=None)[0])]
    G, c = Zw.T @ Zw / n, Zw.T @ tw / n
    if kind == "ridge":
        ev, Q = np.linalg.eigh(G)
        lams = [params["lambda"]] if params else np.logspace(-8, 2, N_LAMBDAS)
        return [({"lambda": float(l)}, Q @ ((Q.T @ c) / (ev + l))) for l in lams]
    if kind in ("lasso", "lasso_lev", "enet"):
        # Coordinate descent (warm starts along the path). On set C the market features are nearly collinear (Gram
        # condition number ~1e7), so the smallest penalties need many sweeps to reach the duality-gap tolerance
        # CD_TOL; CD_MAX_ITER is set so that they do. Each fit whose gap stays above the tolerance is flagged
        # cd_not_converged = 1 (the solver's own test: gap > tol * ||t||^2; one ConvergenceWarning per such fit).
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        ratios = [params["l1_ratio"]] if params else ((1.0,) if kind != "enet" else ENET_L1_RATIOS)
        out = []
        for r in ratios:
            kw = {"alphas": [params["lambda"]]} if params else {"alphas": N_LAMBDAS, "eps": 1e-6}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                alphas, coefs, gaps = enet_path(Zw, tw, l1_ratio=r, precompute=G * n, Xy=c * n, max_iter=CD_MAX_ITER,
                                                tol=CD_TOL, **kw)
            bad = np.asarray(gaps) * n > CD_TOL * float(tw @ tw)        # per fit (dual gaps are returned / n)
            assert bad.sum() == sum(issubclass(x.category, ConvergenceWarning) for x in caught)
            out += [({"lambda": float(a), "l1_ratio": r, "cd_not_converged": int(bad[j])}, coefs[:, j])
                    for j, a in enumerate(alphas)]
        return out
    if kind == "glasso":
        if params:
            return [(params, group_lasso(G, c, groups, params["lambda"]))]
        lams = group_lambda_max(c, groups) * np.logspace(0, -6, N_LAMBDAS)
        out, b = [], None
        for l in lams:
            b = group_lasso(G, c, groups, l, b0=b)
            out.append(({"lambda": float(l)}, b))
        return out
    raise ValueError(kind)


LINEAR = {                                     # kind -> target space
    "ols": "log", "ridge": "log", "lasso": "log", "enet": "log", "glasso": "log",
    "wls": "level", "lasso_lev": "level",
}


ABSORBED = ("stock_load1", "stock_load2")     # constant per stock within a fold: the fixed effects absorb them


class LinearFit:
    """A linear model with stock fixed effects, fitted on one set of rows."""

    def __init__(self, kind, cols):
        cols = [c for c in cols if c not in ABSORBED]
        self.kind, self.cols, self.level = kind, cols, LINEAR[kind] == "level"
        self.groups = [group_of(c) for c in cols]

    def _xtw(self, d):
        y = d["y"].to_numpy(float)
        X = self.prep_(d).to_numpy()
        return X, (y if self.level else np.log(y)), (1 / y ** 2 if self.level else np.ones(len(y)))

    def fit(self, d, params=None):
        self.prep_ = Prep(self.cols, rvbar=False, vol_levels=self.level).fit(d)
        X, t, w = self._xtw(d)
        self.within_ = Within()
        Z, td, w = self.within_.fit(X, t, d["stock_id"], w)
        self.path_ = linear_path(self.kind, Z, td, w, self.groups, params)
        return self

    def predict(self, d, b):
        """Fitted target (log y, or y for level models) at coefficients b."""
        Z = self.within_.z(self.prep_(d).to_numpy(), d["stock_id"])
        return self.within_.predict(Z, b, d["stock_id"])

    def val_loss(self, d, b):
        """Inner-fold loss: MSE of log y (log models) or RMSPE^2 (level models)."""
        f, y = self.predict(d, b), d["y"].to_numpy(float)
        if self.level:
            return float(np.mean(((y - np.maximum(f, VOL_FLOOR)) / y) ** 2))
        return float(np.mean((np.log(y) - f) ** 2))


def fit_linear(tr, va, inner, set_name, kind="ols"):
    """Penalty and s2 from the inner fold; refit on the 4 outer-train folds."""
    cols = set_columns(set_name, tr, linear=True)
    it, iv = tr[~inner], tr[inner]
    m = LinearFit(kind, cols).fit(it)
    loss = [m.val_loss(iv, b) for _, b in m.path_]
    j = int(np.argmin(loss))
    params, b_in = m.path_[j]
    params = {k: v for k, v in params.items() if k != "cd_not_converged"}
    full = LinearFit(kind, cols).fit(tr, params or None)
    b = full.path_[0][1]
    pred = full.predict(va, b)
    block = [i for i, (p, _) in enumerate(m.path_) if p.get("l1_ratio") == params.get("l1_ratio")]
    info = {**params, "cd_not_converged": int(sum(p.get("cd_not_converged", 0) for p, _ in m.path_ + full.path_)),
            "nonzero": int((np.abs(b) > 0).sum()), "n_coef": len(b),
            "edge": len(block) > 1 and j in (block[0], block[-1]), "inner_loss": loss[j]}
    if kind == "enet":                       # best inner loss of each mix (the final fit's tie rule, evaluation)
        info["inner_loss_by_l1_ratio"] = {str(r): min(x for (p, _), x in zip(m.path_, loss) if p["l1_ratio"] == r)
                                          for r in ENET_L1_RATIOS}
    if kind == "glasso":
        info["groups"] = sorted({g for g, x in zip(full.groups, b) if x != 0})
    if full.level:
        return {"yhat": pred, "info": info}
    s2 = stock_s2(np.log(iv["y"]), m.predict(iv, b_in), iv["stock_id"])
    return {"mu": pred, "s2": s2_for(s2, va["stock_id"]), "info": info}


def penalty_path(kind, set_name, k=0):
    """Whole penalty path of fold k's inner fit (for plots): (coefficients, params, inner-fold loss)."""
    tr, va, inner = fold_frames(k, set_name)
    m = LinearFit(kind, set_columns(set_name, tr, linear=True)).fit(tr[~inner])
    coef = pd.DataFrame([b for _, b in m.path_], columns=m.cols)
    params = pd.DataFrame([p for p, _ in m.path_])
    params["inner_loss"] = [m.val_loss(tr[inner], b) for _, b in m.path_]
    return coef, params, dict(zip(m.cols, m.groups))


# ----------------------------------------------------------------------------------------------
# Trees
# ----------------------------------------------------------------------------------------------
# Boosting (LightGBM, XGBoost, CatBoost): fit log y with MSE on the 3 inner-train folds with early
# stopping on the inner fold (s2 from its residuals there), then refit on the 4 outer-train folds
# with round(1.2 x best iteration) rounds. Random forest: fit once on the 4 outer-train folds;
# s2 from the out-of-bag predictions. Inputs: the set's features on the model scale plus
# stock_rvbar; stock_clu enters as a numeric code.


BOOST_PARAMS = {"lgb": LGB_PARAMS, "xgb": XGB_PARAMS, "cat": CAT_PARAMS}


def _boost(lib, Xt, yt, Xv=None, yv=None, rounds=None, params=None):
    """Fit one booster with BOOST_PARAMS[lib] updated by `params`. With a validation set: early
    stopping, returns (model, best_iter, curve). With rounds: a fixed number of rounds, returns
    (model, rounds, None)."""
    P = {**BOOST_PARAMS[lib], **(params or {})}
    if lib == "lgb":
        import lightgbm as lgb
        dt = lgb.Dataset(Xt, yt, free_raw_data=False)
        if rounds:
            return lgb.train(P, dt, num_boost_round=rounds), rounds, None
        ev = {}
        m = lgb.train(P, dt, num_boost_round=MAX_ROUNDS, valid_sets=[lgb.Dataset(Xv, yv, reference=dt)],
                      valid_names=["inner"], callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.record_evaluation(ev)])
        return m, m.best_iteration, ev["inner"]["l2"]
    if lib == "xgb":
        import xgboost as xgb
        dt = xgb.DMatrix(Xt, yt)
        if rounds:
            return xgb.train(P, dt, num_boost_round=rounds), rounds, None
        ev = {}
        m = xgb.train({**P, "eval_metric": "rmse"}, dt, num_boost_round=MAX_ROUNDS, evals=[(xgb.DMatrix(Xv, yv), "inner")],
                      early_stopping_rounds=EARLY_STOP, evals_result=ev, verbose_eval=False)
        return m, m.best_iteration + 1, [r ** 2 for r in ev["inner"]["rmse"]]
    if lib == "cat":
        from catboost import CatBoostRegressor
        if rounds:
            return CatBoostRegressor(iterations=rounds, **P).fit(Xt, yt), rounds, None
        m = CatBoostRegressor(iterations=MAX_ROUNDS, od_type="Iter", od_wait=EARLY_STOP, use_best_model=True, **P)
        m.fit(Xt, yt, eval_set=(Xv, yv))
        return m, m.get_best_iteration() + 1, [r ** 2 for r in m.get_evals_result()["validation"]["RMSE"]]
    raise ValueError(lib)


def _predict(lib, m, X, n):
    if lib == "lgb":
        return m.predict(X, num_iteration=n)
    if lib == "xgb":
        import xgboost as xgb
        return m.predict(xgb.DMatrix(X), iteration_range=(0, n))
    return m.predict(X)


def fit_boost(tr, va, inner, set_name, lib="lgb", params=None):
    """Early stopping on the inner fold (s2 from its residuals), then the refit on the 4 outer-train
    folds with round(1.2 x best iteration) rounds. `params` updates the library defaults (tuned models)."""
    cols = set_columns(set_name, tr)
    it, iv = tr[~inner], tr[inner]
    t0 = time.time()
    p_in = Prep(cols).fit(it)
    m, best, curve = _boost(lib, p_in(it), np.log(it["y"].to_numpy()), p_in(iv), np.log(iv["y"].to_numpy()), params=params)
    mu_inner = _predict(lib, m, p_in(iv), best)
    s2 = stock_s2(np.log(iv["y"]), mu_inner, iv["stock_id"])
    t1 = time.time()
    n = max(1, int(round(REFIT_FACTOR * best)))
    p_out = Prep(cols).fit(tr)
    m, _, _ = _boost(lib, p_out(tr), np.log(tr["y"].to_numpy()), rounds=n, params=params)
    mu = _predict(lib, m, p_out(va), n)
    info = {"best_iter": int(best), "refit_rounds": n, "inner_seconds": round(t1 - t0, 2),
            "refit_seconds": round(time.time() - t1, 2), "n_features": len(cols) + 1, "curve": [float(c) for c in curve]}
    return {"mu": mu, "s2": s2_for(s2, va["stock_id"]), "info": info, "save": lambda path: save_booster(lib, m, path),
            "mu_inner": mu_inner}


BOOSTER_EXT = {"lgb": ".txt", "xgb": ".json", "cat": ".cbm"}


def save_booster(lib, m, path):
    """Save the refit booster of one fold (cache/models/<model>__<set>__fold<k>.<ext>)."""
    m.save_model(str(path) + BOOSTER_EXT[lib])


def load_booster(model, set_name, k, lib=None):
    """The refit booster of fold k, saved by cv_run."""
    lib = lib or model.split("_")[0]
    path = str(MODEL_DIR / f"{model}__{set_name}__fold{k}") + BOOSTER_EXT[lib]
    if lib == "lgb":
        import lightgbm as lgb
        return lgb.Booster(model_file=path)
    if lib == "xgb":
        import xgboost as xgb
        m = xgb.Booster()
        m.load_model(path)
        return m
    from catboost import CatBoostRegressor
    return CatBoostRegressor().load_model(path)


def fit_tree(tr, va, inner, set_name):
    """CART regression tree on log y: max_depth chosen on the inner fold (DT_DEPTHS), s2 from the
    inner fold at that depth, then the refit on the 4 outer-train folds."""
    from sklearn.tree import DecisionTreeRegressor
    cols = set_columns(set_name, tr)
    it, iv = tr[~inner], tr[inner]
    p_in = Prep(cols).fit(it)
    Xi, Xv = p_in(it).to_numpy(), p_in(iv).to_numpy()
    yi, yv = np.log(it["y"].to_numpy()), np.log(iv["y"].to_numpy())
    loss, mu_iv = {}, {}
    for d in DT_DEPTHS:
        m = DecisionTreeRegressor(max_depth=d, min_samples_leaf=DT_MIN_LEAF, random_state=0).fit(Xi, yi)
        mu_iv[d] = m.predict(Xv)
        loss[d] = float(np.mean((yv - mu_iv[d]) ** 2))
    best = min(loss, key=loss.get)
    s2 = stock_s2(yv, mu_iv[best], iv["stock_id"])
    p_out = Prep(cols).fit(tr)
    m = DecisionTreeRegressor(max_depth=best, min_samples_leaf=DT_MIN_LEAF, random_state=0).fit(
        p_out(tr).to_numpy(), np.log(tr["y"].to_numpy()))
    info = {"depth": best, "inner_loss": loss, "leaves": int(m.get_n_leaves()), "n_features": len(cols) + 1}
    return {"mu": m.predict(p_out(va).to_numpy()), "s2": s2_for(s2, va["stock_id"]), "info": info}


def fit_rf(tr, va, inner, set_name, params=None):
    """Random forest on the 4 outer-train folds; s2 from its out-of-bag predictions. `params` updates RF_PARAMS
    (the seed, in evaluation.seed_run)."""
    from sklearn.ensemble import RandomForestRegressor
    cols = set_columns(set_name, tr)
    p = Prep(cols).fit(tr)
    logy = np.log(tr["y"].to_numpy())
    m = RandomForestRegressor(**{**RF_PARAMS, **(params or {})}).fit(p(tr).to_numpy(), logy)
    s2 = stock_s2(logy, m.oob_prediction_, tr["stock_id"])
    return {"mu": m.predict(p(va).to_numpy()), "s2": s2_for(s2, va["stock_id"]),
            "info": {"n_features": len(cols) + 1, "oob_r2": float(m.oob_score_)}, "mu_oob": m.oob_prediction_}


MODELS = {
    "naive": fit_naive,
    "har": fit_har,
    "har_log": fit_har_log,
    "har_fe": fit_har_fe,
    **{k: (lambda tr, va, inner, set_name, _k=k: fit_linear(tr, va, inner, set_name, kind=_k)) for k in LINEAR},
    "tree": fit_tree,
    "rf": fit_rf,
    **{k: (lambda tr, va, inner, set_name, _k=k: fit_boost(tr, va, inner, set_name, lib=_k)) for k in ("lgb", "xgb", "cat")},
}


def _fit_tuned(lib):
    """<lib>_tuned: fit_boost with the best configuration of evaluation/tuning."""
    def fit(tr, va, inner, set_name):
        from src import evaluation
        return fit_boost(tr, va, inner, set_name, lib=lib, params=evaluation.tuned_params(lib))
    return fit


MODELS.update({f"{k}_tuned": _fit_tuned(k) for k in ("lgb", "xgb", "cat")})


# ----------------------------------------------------------------------------------------------
# Diagnostics for the model notebooks: refits on one fold's training rows (cached when slow)
# ----------------------------------------------------------------------------------------------
DIAG_DIR = MODEL_DIR.parent / "diag"


def har_coefficients():
    """HAR in levels: the coefficients of each fold's fit (intercept, RV(600), RV(300), RV(150))."""
    rows = []
    for k in range(N_FOLDS):
        tr, _, _ = fold_frames(k, "A")
        b = ols(tr[HAR_COLS].to_numpy(float), tr["y"].to_numpy()).coef
        rows.append(pd.Series(b, index=["intercept"] + HAR_COLS, name=k))
    return pd.DataFrame(rows).rename_axis("fold")


def har_fe_fit(k=0):
    """HAR-FE on fold k's training rows: (stock intercepts alpha_i, slopes on the log RVs)."""
    tr, _, _ = fold_frames(k, "A")
    stocks = np.sort(tr["stock_id"].unique())
    D = (tr["stock_id"].to_numpy()[:, None] == stocks[None, :]).astype(float)
    beta = np.linalg.lstsq(np.column_stack([D, log_har(tr)]), np.log(tr["y"].to_numpy()), rcond=None)[0]
    return pd.Series(beta[:len(stocks)], index=pd.Index(stocks, name="stock_id"), name="alpha"), \
        pd.Series(beta[len(stocks):], index=HAR_COLS, name="slope")


def ols_inference(set_name, k=0):
    """OLS with stock fixed effects on fold k's training rows: standardized coefficients (per one
    within-stock standard deviation of the feature), standard errors clustered by time_id and
    i.i.d. ones, and the condition number of the standardized within design."""
    tr, _, _ = fold_frames(k, set_name)
    m = LinearFit("ols", set_columns(set_name, tr, linear=True)).fit(tr)
    sid = tr["stock_id"].to_numpy()
    Z = m.within_.z(m.prep_(tr).to_numpy(), sid)
    t = np.log(tr["y"].to_numpy()) - m.within_.tbar_.reindex(sid).to_numpy()
    b = m.path_[0][1]
    e = t - Z @ b
    n, p, g = len(t), len(b) + len(np.unique(sid)), tr["time_id"].nunique()
    A = np.linalg.inv(Z.T @ Z)
    U = pd.DataFrame(Z * e[:, None]).groupby(tr["time_id"].to_numpy()).sum().to_numpy()
    V = g / (g - 1) * (n - 1) / (n - p) * A @ (U.T @ U) @ A
    se_iid = np.sqrt(np.diag(A) * (e @ e) / (n - p))
    se = np.sqrt(np.diag(V))
    out = pd.DataFrame({"group": m.groups, "coef": b, "se_clustered": se, "t_clustered": b / se,
                        "se_iid": se_iid, "se_ratio": se / se_iid}, index=pd.Index(m.cols, name="feature"))
    return out, float(np.linalg.cond(Z))


def tree_refit(set_name, k=0):
    """The fold-k decision tree at the depth chosen in CV, refit on fold k's training rows: (tree, columns)."""
    from sklearn.tree import DecisionTreeRegressor
    tr, _, _ = fold_frames(k, set_name)
    p = Prep(set_columns(set_name, tr)).fit(tr)
    X = p(tr)
    depth = load_info("tree", set_name)[k]["depth"]
    m = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=DT_MIN_LEAF, random_state=0).fit(
        X.to_numpy(), np.log(tr["y"].to_numpy()))
    return m, list(X.columns)


def rf_diagnostics(set_name, k=0):
    """The fold-k random forest refit as in fit_rf: out-of-bag MSE of log y after each tree, impurity
    importance, and the total number of leaves. Cached in cache/diag/."""
    path = DIAG_DIR / f"rf__{set_name}__fold{k}.json"
    if path.exists():
        d = json.loads(path.read_text())
        return pd.DataFrame(d["curve"]), pd.Series(d["importance"]), d["leaves"]
    from sklearn.ensemble import RandomForestRegressor
    tr, _, _ = fold_frames(k, set_name)
    p = Prep(set_columns(set_name, tr)).fit(tr)
    X, logy = p(tr), np.log(tr["y"].to_numpy())
    m = RandomForestRegressor(**RF_PARAMS).fit(X.to_numpy(), logy)
    Xa = X.to_numpy(np.float32)
    n = len(Xa)
    s, c, curve = np.zeros(n), np.zeros(n), []
    for j, (est, inbag) in enumerate(zip(m.estimators_, m.estimators_samples_)):
        oob = np.ones(n, bool)
        oob[inbag] = False
        s[oob] += est.predict(Xa[oob])
        c[oob] += 1
        have = c > 0
        curve.append({"trees": j + 1, "oob_mse": float(np.mean((logy[have] - s[have] / c[have]) ** 2)),
                      "covered": float(have.mean())})
    imp = pd.Series(m.feature_importances_, index=X.columns)
    leaves = int(sum(e.get_n_leaves() for e in m.estimators_))
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"curve": curve, "importance": imp.to_dict(), "leaves": leaves}))
    return pd.DataFrame(curve), imp, leaves


def booster_size(model, set_name, k=0):
    """(trees, leaves) of the fold-k refit booster."""
    lib = model.split("_")[0]
    m = load_booster(model, set_name, k, lib)
    if lib == "lgb":
        t = m.dump_model()["tree_info"]
        return len(t), int(sum(x["num_leaves"] for x in t))
    if lib == "xgb":
        d = m.trees_to_dataframe()
        return int(d["Tree"].nunique()), int((d["Feature"] == "Leaf").sum())
    return int(m.tree_count_), int(m.tree_count_ * 2 ** int(m.get_all_params()["depth"]))


def lgb_depths(model, set_name, k=0):
    """Leaves and depth of every tree of the fold-k LightGBM refit (leaf-wise growth)."""
    m = load_booster(model, set_name, k, "lgb")

    def depth(node):
        return 0 if "leaf_index" in node else 1 + max(depth(node["left_child"]), depth(node["right_child"]))
    t = m.dump_model()["tree_info"]
    return pd.DataFrame({"leaves": [x["num_leaves"] for x in t], "depth": [depth(x["tree_structure"]) for x in t]})


def n_parameters(model, set_name, k=0):
    """Number of fitted values of the mean forecast in fold k: coefficients and stock intercepts
    (linear), leaf values (trees), weights and biases (MLP, all seeds). The per-stock s2 is not counted."""
    info = load_info(model, set_name)[k]
    n_stocks = int(load_oof(model, set_name)["stock_id"].nunique())
    base = model.replace("_tuned", "")
    if base == "naive":
        return 0
    if base in ("har", "har_log"):
        return 1 + len(HAR_COLS)
    if base == "har_fe":
        return n_stocks + len(HAR_COLS)
    if base in LINEAR:
        return int(info["nonzero"]) + n_stocks
    if base == "tree":
        return int(info["leaves"])
    if base == "rf":
        return rf_diagnostics(set_name, k)[2]
    if base in BOOST_PARAMS:
        return booster_size(model, set_name, k)[1]
    if base == "mlp":
        return int(info["n_parameters"]) * len(info["seeds"])
    raise ValueError(model)


def data_table(model, sets=None):
    """Data section of a model notebook: per set, the inputs the model sees, its target, the stock level
    and the rows of outer fold 0 (outer-train, inner fit, inner fold, validation)."""
    from src.params import BENCHMARKS
    base = model.replace("_tuned", "")
    sets = sets or (("A",) if base in BENCHMARKS else GRID_SETS)
    rows = {}
    for s in sets:
        tr, va, inner = fold_frames(0, s)
        if base in BENCHMARKS:
            n = 1 if base == "naive" else len(HAR_COLS)
            level = "fixed effects" if base == "har_fe" else "none"
        elif base in LINEAR:
            n = len([c for c in set_columns(s, tr, linear=True) if c not in ABSORBED])
            level = "fixed effects (within)"
        else:
            n = len(set_columns(s, tr, linear=base == "mlp")) + 1
            level = "stock_rvbar (1 input)"
        target = {"naive": "none (no fit)", "har": "y", "wls": "y, weights 1/y^2"}.get(base, "log y")
        rows[s] = {"inputs": n, "target": target, "stock level": level, "outer-train rows": len(tr),
                   "inner-fit rows": int((~inner).sum()), "inner-fold rows": int(inner.sum()), "validation rows": len(va)}
    return pd.DataFrame(rows).T


def cost_table(model, sets=GRID_SETS):
    """Cost section: fit time per fold (seconds, mean and max over the 5 folds), iterations or
    epochs (mean over folds), and the number of fitted values in fold 0."""
    rows = {}
    for s in sets:
        if not oof_path(model, s).exists():
            continue
        info = load_info(model, s)
        r = {"seconds per fold (mean)": round(float(np.mean([i["seconds"] for i in info])), 1),
             "seconds per fold (max)": round(float(np.max([i["seconds"] for i in info])), 1)}
        if "best_iter" in info[0]:
            r["inner best iteration"] = round(float(np.mean([i["best_iter"] for i in info])))
            r["refit rounds"] = round(float(np.mean([i["refit_rounds"] for i in info])))
        if "seeds" in info[0]:
            r["inner best epoch"] = round(float(np.mean([x["best_epoch"] for i in info for x in i["seeds"]])), 1)
            r["refit epochs"] = round(float(np.mean([x["refit_epochs"] for i in info for x in i["seeds"]])), 1)
        if "depth" in info[0]:
            r["depth"] = "/".join(str(i["depth"]) for i in info)
        if "lambda" in info[0]:
            r["lambdas on the path"] = N_LAMBDAS * (len(ENET_L1_RATIOS) if model == "enet" else 1)
        r["fitted values (fold 0)"] = n_parameters(model, s)
        rows[s if not model.endswith("_tuned") else f"{s}, tuned"] = r
    out = pd.DataFrame(rows).T
    for c in out.columns:
        if c != "depth":
            out[c] = pd.to_numeric(out[c])
            if (out[c] % 1 == 0).all():
                out[c] = out[c].astype(int)
    return out



if __name__ == "__main__":
    # python -m src.models <model> [<model> ...] --sets A B C [--force]
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scheme", default="random")
    a = ap.parse_args()
    for s in a.sets:
        for name in a.models:
            t = time.time()
            fit_cv(name, s, force=a.force, scheme=a.scheme)
            print(f"done {name} {s} in {time.time() - t:.0f} s", flush=True)
