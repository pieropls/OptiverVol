"""Model transforms, benchmarks, linear family, trees, the cross-validation driver and the back-transform.

Every model forecasts mu = E[log y | x] and a per-stock scale s2 (mean squared log residual on the
inner fold, cross-fitted). Point forecasts: exp(mu - 1.5 s2) for RMSPE and exp(mu + s2) for QLIKE,
the exact optima if log y | x ~ N(mu, s2). Level models forecast y directly and use it for both.
"""

import numpy as np
import pandas as pd

from src.params import VOL_FLOOR, LOG_COLS, LOG_CENTER_COLS, LOG1P_COLS, RAW_COLS

# ----------------------------------------------------------------------------------------------
# Model transforms
# ----------------------------------------------------------------------------------------------
# - vol_*: log, floored at 1e-5 (a few windows have no return in the last 150 s);
# - book_spread, book_gap: log (both are > 0 in every window);
# - book_depth1, book_depth12, trade_vol: log, then centered per stock with training means
#   (trade_vol is 0 in windows without trades; it is floored at 1 share, the smallest trade);
# - trade_n, trade_size: log1p;
# - book_imb*, trade_sgn: raw (bounded in [0, 1]).


def transform(df):
    """Window features on the model scale (before the per-stock centering)."""
    out = {}
    for c in LOG_COLS:
        x = df[c].to_numpy(float)
        out[c] = np.log(np.maximum(x, VOL_FLOOR) if c.startswith("vol_") else x)
    for c in LOG_CENTER_COLS:
        out[c] = np.log(np.maximum(df[c].to_numpy(float), 1.0))
    for c in LOG1P_COLS:
        out[c] = np.log1p(df[c].to_numpy(float))
    for c in RAW_COLS:
        out[c] = df[c].to_numpy(float)
    out = pd.DataFrame(out, index=df.index)
    assert np.isfinite(out.to_numpy()).all(), "non-finite transformed feature"
    return out


def stock_means(X, stock_id, cols=LOG_CENTER_COLS):
    """Per-stock means of `cols` (computed on training rows)."""
    return X[list(cols)].groupby(np.asarray(stock_id)).mean()


def center(X, stock_id, means, cols=LOG_CENTER_COLS):
    """Subtract the per-stock training means from `cols`."""
    X = X.copy()
    m = means.reindex(np.asarray(stock_id))[list(cols)].to_numpy()
    X[list(cols)] = X[list(cols)].to_numpy() - m
    return X
