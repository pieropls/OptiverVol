"""Set C: cross-sectional features from unsupervised learning, fitted per outer fold on the
training time_ids only. No target is used anywhere in this module.

Matrix M: training time_ids x 112 stocks of log vol_rv_600, standardized per stock with the
training mean and std; missing (stock, time_id) entries are 0 (the stock's mean). Any other window
is standardized with the same training statistics.

Features (one row per window):
- mkt_rv_h, mkt_rvs_h: mean over the stocks of the window of log vol_rv_h / log vol_rvs_h.
- Clusters of stocks: hierarchical clustering with average linkage on 1 - rho (rho = correlation
  of two columns of M), K in 3..10 chosen by silhouette. mkt_clu_rv_h: leave-one-out mean of
  log vol_rv_h over the other stocks of the same cluster in the window (the leave-one-out market
  mean if the cluster has no other stock in the window). stock_clu: the label (trees only).
  k-means on the PCA loadings with the same K is fitted for comparison only.
- PCA of M: the smallest k explaining >= 90% of the variance (at most 10). mkt_pc1..k: projection
  of the window's standardized cross-section; stock_load1, stock_load2: the stock's loadings.
- Nearest neighbors: the K = 10 nearest training windows (Euclidean, rows of M), never the window
  itself. mkt_nn_rv_600, mkt_nn_rv_150: mean over the neighbors of this stock's log RV in the
  neighbor windows (neighbors where the stock is missing are skipped); mkt_nn_dist: mean distance.
  Neighbors average features of other windows, never their targets.
"""

import json

import numpy as np
import pandas as pd

from src.params import (SETC_DIR, SPLIT_SEED, VOL_FLOOR, HORIZONS, K_NEIGHBORS, PCA_VAR, PCA_MAX,
                        CLUSTER_K, SEED)


def log_matrix(df, col):
    """time_id x stock_id matrix of log(col), NaN where the window is missing."""
    return np.log(np.maximum(df.pivot(index="time_id", columns="stock_id", values=col), VOL_FLOOR))


class CrossSection:
    """All set C structures of one outer fold, fitted on the training time_ids."""

    def __init__(self, exclude=None):
        """exclude: optional (positions, h): a Series time_id -> position in the recovered time order;
        neighbors within h positions of the window are excluded (evaluation/robustness only)."""
        self.exclude = exclude

    def fit(self, df, train_ids):
        self.train_ids_ = np.sort(np.asarray(train_ids))
        L = log_matrix(df[df["time_id"].isin(self.train_ids_)], "vol_rv_600")
        self.stocks_ = L.columns.to_numpy()
        self.mean_, self.std_ = L.mean(), L.std(ddof=0)
        M = self.standardize(L).to_numpy()
        self.M_ = M
        self._fit_pca(M)
        self._fit_clusters(M)
        self._fit_knn(df)
        return self

    def standardize(self, L):
        L = L.reindex(columns=self.stocks_)
        return ((L - self.mean_) / self.std_).fillna(0.0)

    def _fit_pca(self, M):
        ev, V = np.linalg.eigh(M.T @ M / len(M))
        ev, V = ev[::-1], V[:, ::-1]
        V = V * np.sign(V.sum(axis=0))                  # sign: positive mean loading
        self.explained_ = ev / ev.sum()
        self.k_pca_ = int(min(np.searchsorted(np.cumsum(self.explained_), PCA_VAR) + 1, PCA_MAX))
        self.loadings_ = V[:, :PCA_MAX]

    def _fit_clusters(self, M):
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score, adjusted_rand_score
        rho = np.corrcoef(M.T)
        D = np.clip(1 - rho, 0, None)
        np.fill_diagonal(D, 0)
        self.linkage_ = linkage(squareform(D, checks=False), method="average")
        self.silhouette_ = {}
        labels = {}
        for K in CLUSTER_K:
            lab = fcluster(self.linkage_, t=K, criterion="maxclust")
            labels[K] = lab
            n = len(np.unique(lab))
            self.silhouette_[K] = float(silhouette_score(D, lab, metric="precomputed")) if 1 < n < len(lab) else np.nan
        self.K_ = max(self.silhouette_, key=lambda k: np.nan_to_num(self.silhouette_[k], nan=-1))
        self.clusters_ = pd.Series(labels[self.K_], index=self.stocks_)
        km = KMeans(n_clusters=self.K_, n_init=20, random_state=SEED).fit(self.loadings_[:, :self.k_pca_])
        self.kmeans_ = pd.Series(km.labels_, index=self.stocks_)
        self.ari_ = float(adjusted_rand_score(self.clusters_, self.kmeans_))

    def _fit_knn(self, df):
        from sklearn.neighbors import NearestNeighbors
        self.nn_ = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1).fit(self.M_)
        tr = df[df["time_id"].isin(self.train_ids_)]
        self.nn_values_ = {h: log_matrix(tr, f"vol_rv_{h}").reindex(index=self.train_ids_, columns=self.stocks_).to_numpy()
                           for h in (600, 150)}
        self.rv_mean_ = {h: np.nanmean(v, axis=0) for h, v in self.nn_values_.items()}

    def neighbors(self, time_ids, Mq):
        """(indices into the training time_ids, distances): K nearest, never the window itself (nor,
        with `exclude`, a window within h positions of it in the recovered time order)."""
        if self.exclude is None:
            dist, idx = self.nn_.kneighbors(Mq)
            own = self.train_ids_[idx] == np.asarray(time_ids)[:, None]
        else:
            pos, h = self.exclude
            n = min(K_NEIGHBORS + 2 * h + 2, len(self.train_ids_))
            dist, idx = self.nn_.kneighbors(Mq, n_neighbors=n)
            pq = pos.reindex(np.asarray(time_ids)).to_numpy()
            pc = pos.reindex(self.train_ids_[idx].ravel()).to_numpy().reshape(idx.shape)
            own = np.abs(pc - pq[:, None]) <= h                 # includes the window itself (distance 0)
        keep = np.zeros_like(own)
        for i in range(len(idx)):                        # first K entries that are not the window itself
            ok = np.flatnonzero(~own[i])[:K_NEIGHBORS]
            keep[i, ok] = True
        idx = idx[keep].reshape(len(idx), K_NEIGHBORS)
        dist = dist[keep].reshape(len(idx), K_NEIGHBORS)
        return idx, dist

    def transform(self, df):
        """Set C features of every window in df (long format: stock_id, time_id, mkt_*, stock_*)."""
        time_ids = np.sort(df["time_id"].unique())
        out = {}
        logs = {}
        for h in HORIZONS:
            for name, col in (("rv", f"vol_rv_{h}"), ("rvs", f"vol_rvs_{h}")):
                logs[(name, h)] = log_matrix(df, col).reindex(index=time_ids, columns=self.stocks_)
                out[f"mkt_{name}_{h}"] = np.repeat(logs[(name, h)].mean(axis=1).to_numpy()[:, None], len(self.stocks_), axis=1)
        for h in HORIZONS:                               # leave-one-out cluster means
            X = logs[("rv", h)].to_numpy()
            obs = ~np.isnan(X)
            Xz = np.where(obs, X, 0.0)
            loo_all = (Xz.sum(1, keepdims=True) - Xz) / (obs.sum(1, keepdims=True) - 1)
            res = np.empty_like(Xz)
            for c in np.unique(self.clusters_):
                cols = (self.clusters_.to_numpy() == c)
                s = Xz[:, cols].sum(1, keepdims=True) - Xz[:, cols]
                n = obs[:, cols].sum(1, keepdims=True) - obs[:, cols]
                res[:, cols] = np.where(n > 0, s / np.maximum(n, 1), loo_all[:, cols])
            out[f"mkt_clu_rv_{h}"] = res
        Mq = self.standardize(logs[("rv", 600)]).to_numpy()
        scores = Mq @ self.loadings_[:, :self.k_pca_]
        for j in range(self.k_pca_):
            out[f"mkt_pc{j + 1}"] = np.repeat(scores[:, [j]], len(self.stocks_), axis=1)
        idx, dist = self.neighbors(time_ids, Mq)
        self.last_neighbors_ = pd.DataFrame(self.train_ids_[idx], index=time_ids)
        for h in (600, 150):
            v = np.nanmean(self.nn_values_[h][idx], axis=1)            # (windows, stocks)
            out[f"mkt_nn_rv_{h}"] = np.where(np.isnan(v), self.rv_mean_[h][None, :], v)
        out["mkt_nn_dist"] = np.repeat(dist.mean(axis=1, keepdims=True), len(self.stocks_), axis=1)
        out["stock_load1"] = np.repeat(self.loadings_[None, :, 0], len(time_ids), axis=0)
        out["stock_load2"] = np.repeat(self.loadings_[None, :, 1], len(time_ids), axis=0)
        out["stock_clu"] = np.repeat(self.clusters_.to_numpy()[None, :].astype(float), len(time_ids), axis=0)
        wide = pd.DataFrame({k: v.ravel() for k, v in out.items()})
        wide.insert(0, "stock_id", np.tile(self.stocks_, len(time_ids)))
        wide.insert(1, "time_id", np.repeat(time_ids, len(self.stocks_)))
        res = df[["stock_id", "time_id"]].merge(wide, on=["stock_id", "time_id"], how="left", validate="one_to_one")
        assert np.isfinite(res.drop(columns=["stock_id", "time_id"]).to_numpy()).all(), "non-finite set C feature"
        return res

    def summary(self):
        return {"train_time_ids": len(self.train_ids_), "K": int(self.K_), "silhouette": self.silhouette_,
                "cluster_sizes": self.clusters_.value_counts().sort_index().tolist(), "k_pca": self.k_pca_,
                "explained": self.explained_[:20].tolist(), "ari_kmeans": self.ari_,
                "clusters": self.clusters_.tolist(), "kmeans": self.kmeans_.tolist()}


def fit_fold(df, k, exclude=None):
    """Fit set C on the training time_ids of outer fold k (folds != k) and transform every window of df."""
    train_ids = df.loc[(df["fold"] != k) & (df["fold"] >= 0), "time_id"].unique()
    cs = CrossSection(exclude).fit(df, train_ids)
    return cs, cs.transform(df)


def fold_features(k, seed=SPLIT_SEED, scheme="random"):
    """Cached set C features of fold k for all CV windows of the scheme (cache/setc/).

    scheme "random": the CV folds (fold<k>_<seed>.parquet). "blocked": contiguous blocks of the
    recovered time order with purged boundaries; "knnx<h>": the CV folds with neighbors within h
    positions excluded; "part<s>": the folds of data.make_cv_partition(s) (evaluation/robustness)."""
    name = f"fold{k}_{seed}" if scheme == "random" else f"{scheme}_fold{k}"
    path = SETC_DIR / f"{name}.parquet"
    if not path.exists():
        from src import data, evaluation
        SETC_DIR.mkdir(parents=True, exist_ok=True)
        exclude = None
        if scheme == "blocked":
            df = evaluation.blocked_frame(k)
        elif scheme.startswith("part"):
            df = evaluation.partition_frame(int(scheme[4:]))
        else:
            df = data.cv_frame(seed)
            if scheme.startswith("knnx"):
                exclude = (evaluation.time_order()["position"], int(scheme[4:]))
        cs, feats = fit_fold(df, k, exclude)
        feats.to_parquet(path, index=False)
        path.with_suffix(".json").write_text(json.dumps(cs.summary(), default=float))
    return pd.read_parquet(path)


def fold_summary(k, seed=SPLIT_SEED):
    fold_features(k, seed)
    return json.loads((SETC_DIR / f"fold{k}_{seed}.json").read_text())


def leakage_probes(df, k, seed=0):
    """Assertions for fold k; returns a dict of results.

    1. Perturbing the validation targets changes no set C feature (the module never reads y).
    2. No validation or test time_id enters any fit (matrix, PCA, clusters, neighbor index).
    3. A window is never its own neighbor.
    """
    from src.data import load_splits
    rng = np.random.default_rng(seed)
    cs, base = fit_fold(df, k)
    pert = df.copy()
    v = pert["fold"] == k
    pert.loc[v, "y"] = pert.loc[v, "y"] * rng.uniform(0.2, 5.0, v.sum())
    _, again = fit_fold(pert, k)
    max_change = float(np.max(np.abs(base.drop(columns=["stock_id", "time_id"]).to_numpy()
                                     - again.drop(columns=["stock_id", "time_id"]).to_numpy())))
    splits = load_splits()
    held_out = set(df.loc[df["fold"] == k, "time_id"]) | set(splits.loc[splits["fold"] == -1, "time_id"])
    fit_ids = set(cs.train_ids_)
    nbrs = cs.last_neighbors_
    self_nbr = int((nbrs.to_numpy() == nbrs.index.to_numpy()[:, None]).sum())
    nbr_held_out = int(np.isin(nbrs.to_numpy(), list(held_out)).sum())
    out = {"max |change| after perturbing validation y": max_change,
           "held-out time_ids in the fit": len(fit_ids & held_out),
           "held-out time_ids among neighbors": nbr_held_out,
           "windows that are their own neighbor": self_nbr}
    assert max_change == 0 and not (fit_ids & held_out) and nbr_held_out == 0 and self_nbr == 0, out
    return out
