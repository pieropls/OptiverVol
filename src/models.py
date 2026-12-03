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

GBM libraries are imported inside their fit functions only (torch must never share a process with
them on macOS; torch lives in nets.py).
"""

import json
import time

import numpy as np
import pandas as pd

from src import data
from src.params import (VOL_FLOOR, LOG_COLS, LOG_CENTER_COLS, LOG1P_COLS, RAW_COLS, GROUPS, SETS,
                        N_FOLDS, OOF_DIR, SPLIT_SEED)

OOF_COLS = ["stock_id", "time_id", "fold", "y", "mu", "s2", "yhat_rmspe", "yhat_qlike"]
WINDOW_GROUPS = ("A", "vol_other", "book_L1", "L2", "trade")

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


def set_columns(set_name, frame, linear=False):
    """Feature columns of an information set present in `frame` (stock level not included).

    Set C adds every mkt_* column and stock_load*; stock_clu (a cluster label) only for trees.
    """
    cols = [c for g in SETS[set_name] if g in WINDOW_GROUPS for c in GROUPS[g]]
    if "mkt" in SETS[set_name]:
        cols += [c for c in frame.columns if c.startswith("mkt_")]
    if "stock" in SETS[set_name]:
        cols += [c for c in frame.columns if c.startswith("stock_load")]
        if not linear and "stock_clu" in frame.columns:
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


def oof_path(model, set_name):
    return OOF_DIR / f"{model}__{set_name}.parquet"


def load_oof(model, set_name):
    return pd.read_parquet(oof_path(model, set_name))


def load_info(model, set_name):
    return json.loads(oof_path(model, set_name).with_suffix(".json").read_text())


# ----------------------------------------------------------------------------------------------
# Folds and the cross-validation driver
# ----------------------------------------------------------------------------------------------

_FRAME = {}


def cv_data(seed=SPLIT_SEED):
    """Cross-validation windows (test windows dropped), cached in memory."""
    if seed not in _FRAME:
        _FRAME[seed] = data.cv_frame(seed)
    return _FRAME[seed]


def fold_frames(k, set_name, seed=SPLIT_SEED):
    """(outer-train rows, validation rows, inner mask) of outer fold k.

    inner is a boolean array over the outer-train rows: True on the inner fold (k+1) mod 5.
    For set C, the mkt_* and stock_* columns fitted on the outer-train time_ids are merged in.
    """
    df = cv_data(seed)
    if "mkt" in SETS[set_name]:
        from src import cross
        df = df.merge(cross.fold_features(k, seed), on=["stock_id", "time_id"], how="left", validate="one_to_one")
    tr = df[df["fold"] != k].reset_index(drop=True)
    va = df[df["fold"] == k].reset_index(drop=True)
    inner = (tr["fold"] == (k + 1) % N_FOLDS).to_numpy()
    return tr, va, inner


def cv_run(model, set_name, force=False, seed=SPLIT_SEED, verbose=True, **kw):
    """Out-of-fold predictions of `model` on `set_name`, cached in cache/oof/<model>__<set>.parquet.

    The fit function MODELS[model](tr, va, inner, set_name, **kw) returns a dict with either
    mu and s2 (log models) or yhat (level models), and an info dict (penalty, iterations, ...).
    """
    path = oof_path(model, set_name)
    if path.exists() and not force:
        return pd.read_parquet(path)
    fit = MODELS[model]
    parts, info = [], []
    for k in range(N_FOLDS):
        tr, va, inner = fold_frames(k, set_name, seed)
        t0 = time.time()
        out = fit(tr, va, inner, set_name, **kw)
        sec = time.time() - t0
        parts.append(make_oof(va, out.get("mu"), out.get("s2"), out.get("yhat")))
        info.append({"fold": k, "seconds": round(sec, 2), **out.get("info", {})})
        if verbose:
            print(f"{model} {set_name} fold {k}: {sec:.1f} s {out.get('info', {})}", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(path, index=False)
    path.with_suffix(".json").write_text(json.dumps(info, indent=1, default=float))
    return oof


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


def fit_har(tr, va, inner, set_name):
    """HAR in levels (Corsi, 2009, inside the window): pooled OLS of y on RV(600), RV(300), RV(150)."""
    f = ols(tr[HAR_COLS].to_numpy(float), tr["y"].to_numpy())
    return {"yhat": f(va[HAR_COLS].to_numpy(float))}


def fit_har_log(tr, va, inner, set_name):
    """Log HAR, pooled: OLS of log y on the log RVs; back-transformed with the cross-fitted s2."""
    def fp(a, b):
        return ols(log_har(a), np.log(a["y"]))(log_har(b))
    s2 = cross_fit_s2(fp, tr, inner)
    return {"mu": fp(tr, va), "s2": s2_for(s2, va["stock_id"])}


def fit_har_fe(tr, va, inner, set_name):
    """Log HAR with stock fixed effects: OLS on the log RVs and one dummy per stock (no FWL)."""
    stocks = np.sort(tr["stock_id"].unique())

    def design(d):
        D = (d["stock_id"].to_numpy()[:, None] == stocks[None, :]).astype(float)
        return np.column_stack([D, log_har(d)])

    def fp(a, b):
        beta = np.linalg.lstsq(design(a), np.log(a["y"].to_numpy()), rcond=None)[0]
        return design(b) @ beta
    s2 = cross_fit_s2(fp, tr, inner)
    return {"mu": fp(tr, va), "s2": s2_for(s2, va["stock_id"])}


MODELS = {
    "naive": fit_naive,
    "har": fit_har,
    "har_log": fit_har_log,
    "har_fe": fit_har_fe,
}
