"""Losses, scores, Diebold-Mariano tests and the model confidence set.

All functions take out-of-fold frames with columns stock_id, time_id, fold, y, mu, s2,
yhat_rmspe, yhat_qlike. Scores are pooled over the out-of-fold rows.
"""

from math import erfc, sqrt

import numpy as np
import pandas as pd

from src.params import SEED

METRICS = ("rmspe", "qlike")
FORECAST = {"rmspe": "yhat_rmspe", "qlike": "yhat_qlike"}


def losses(y, yhat, metric):
    """Row losses. rmspe: ((y - yhat) / y)^2. qlike: y^2/yhat^2 - log(y^2/yhat^2) - 1 (Patton, 2011)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    if metric == "rmspe":
        return ((y - yhat) / y) ** 2
    if metric == "qlike":
        q = (y / yhat) ** 2
        return q - np.log(q) - 1
    raise ValueError(metric)


def rmspe(y, yhat):
    return float(np.sqrt(np.mean(losses(y, yhat, "rmspe"))))


def qlike(y, yhat):
    return float(np.mean(losses(y, yhat, "qlike")))


def oof_losses(oof, metric):
    """Row losses of an out-of-fold frame, each metric scored with its own point forecast."""
    return losses(oof["y"], oof[FORECAST[metric]], metric)


def scores(oof):
    """Pooled RMSPE and QLIKE over all out-of-fold rows."""
    return {"rmspe": float(np.sqrt(oof_losses(oof, "rmspe").mean())), "qlike": float(oof_losses(oof, "qlike").mean())}


def fold_mean_scores(oof):
    """Mean over folds of the fold RMSPE and fold QLIKE (the first version's definition)."""
    out = {}
    for m in METRICS:
        per_fold = pd.Series(oof_losses(oof, m)).groupby(oof["fold"].to_numpy()).mean()
        out[m] = float((np.sqrt(per_fold) if m == "rmspe" else per_fold).mean())
    return out


def time_losses(oof, metric):
    """Mean row loss per time_id (the unit of the DM test and the MCS)."""
    return pd.Series(oof_losses(oof, metric)).groupby(oof["time_id"].to_numpy()).mean()


def dm(oof_a, oof_b, metric):
    """Diebold-Mariano test of model a against model b.

    d = loss_a - loss_b per row, averaged within each time_id (stocks of one window share a
    market state), then t = mean(D) / (sd(D) / sqrt(G)) across the G time_ids; two-sided normal
    p-value. Negative t: a has the lower loss.
    """
    a = oof_a.sort_values(["stock_id", "time_id"]).reset_index(drop=True)
    b = oof_b.sort_values(["stock_id", "time_id"]).reset_index(drop=True)
    assert (a[["stock_id", "time_id"]].to_numpy() == b[["stock_id", "time_id"]].to_numpy()).all()
    D = time_losses(a, metric) - time_losses(b, metric)
    t = D.mean() / (D.std(ddof=1) / np.sqrt(len(D)))
    return {"mean_diff": float(D.mean()), "t": float(t), "p": float(erfc(abs(t) / sqrt(2))), "n_time_ids": len(D)}


def mcs(oofs, metric, size=0.10, reps=5000, block_size=1, seed=SEED):
    """Model confidence set (Hansen, Lunde and Nason, 2011) with arch, on per-time_id losses.

    oofs: {name: out-of-fold frame}. Returns one row per model: MCS p-value and membership.
    """
    from arch.bootstrap import MCS
    L = pd.DataFrame({name: time_losses(o, metric) for name, o in oofs.items()})
    m = MCS(L, size=size, reps=reps, block_size=block_size, method="r", seed=seed)
    m.compute()
    out = m.pvalues.rename(columns={"Pvalue": "mcs_p"})
    out["in_mcs"] = out.index.isin(m.included)
    return out.reindex(L.columns)
