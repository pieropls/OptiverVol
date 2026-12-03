"""Paths, seeds, horizons, hyperparameters and feature groups. Every other module reads from here.

DATA_DIR holds the raw Optiver files (train.csv, book_train.parquet/, trade_train.parquet/).
It defaults to ../data next to the repo and can be overridden with the environment variable
OPTIVER_DATA.
"""

import os
from pathlib import Path

# ----------------------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------------------
REPO_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("OPTIVER_DATA", REPO_DIR.parent / "data")).resolve()
BOOK_DIR = DATA_DIR / "book_train.parquet"
TRADE_DIR = DATA_DIR / "trade_train.parquet"
TRAIN_CSV = DATA_DIR / "train.csv"

CACHE_DIR = REPO_DIR / "cache"            # gitignored: features, splits, out-of-fold predictions
OOF_DIR = CACHE_DIR / "oof"
FEATURES_PATH = CACHE_DIR / "features.parquet"
RESULTS_DIR = REPO_DIR / "results"        # committed: small CSV summaries and figures
FIG_DIR = RESULTS_DIR / "figures"
ASSETS_DIR = REPO_DIR / "assets"
LOG_DIR = REPO_DIR / "logs"

# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
N_SECONDS = 600
HORIZONS = (600, 300, 150)                # last h seconds of the window: seconds >= 600 - h
VOL_FLOOR = 1e-5                          # floor before the log of a volatility measure

# ----------------------------------------------------------------------------------------------
# Splits and seeds
# ----------------------------------------------------------------------------------------------
SPLIT_SEED = 20261203                     # the split used everywhere
REPRO_SEED = 230                          # first version's split, used once for the reproduction check
TEST_SHARE = 0.2
N_FOLDS = 5
SEED = 20261203                           # model seeds

# ----------------------------------------------------------------------------------------------
# Hyperparameters (first-version defaults; no tuning yet)
# ----------------------------------------------------------------------------------------------
THREADS = int(os.environ.get("OPTIVER_THREADS", 8))   # per process
MAX_ROUNDS = 5000
EARLY_STOP = 100
REFIT_FACTOR = 1.2                        # refit on 4 folds with round(1.2 * best iteration)

LGB_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, deterministic=True,
                  force_row_wise=True, seed=SEED, verbosity=-1, num_threads=THREADS)
XGB_PARAMS = dict(objective="reg:squarederror", tree_method="hist", max_depth=6, eta=0.05,
                  seed=SEED, nthread=THREADS)
CAT_PARAMS = dict(loss_function="RMSE", depth=6, learning_rate=0.05, random_seed=SEED,
                  thread_count=THREADS, verbose=False, allow_writing_files=False)
RF_PARAMS = dict(n_estimators=300, max_samples=0.2, min_samples_leaf=50, max_features=1.0,
                 oob_score=True, random_state=SEED, n_jobs=THREADS)

MLP_PARAMS = dict(hidden=(256, 128, 64), dropout=0.1, lr=1e-3, weight_decay=1e-5, batch=2048,
                  max_epochs=100, patience=10, seeds=(1, 2, 3), threads=4)

# Linear family: penalty grids (features standardized on the training rows)
N_LAMBDAS = 40
ENET_L1_RATIOS = (0.1, 0.5, 0.9)
K_NEIGHBORS = 10
PCA_VAR = 0.90
PCA_MAX = 10
CLUSTER_K = range(3, 11)

# ----------------------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------------------
VOL_FEATS = ("rv", "rvs", "bv", "rq")
BOOK_FEATS = ("spread", "depth1", "depth12", "imb1", "imb12", "gap")
TRADE_FEATS = ("n", "vol", "size", "sgn")


def names(family, feats, horizons=HORIZONS):
    return [f"{family}_{f}_{h}" for f in feats for h in horizons]


GROUPS = {
    "A": names("vol", ["rv"]),
    "vol_other": names("vol", ["bv", "rq"]),
    "book_L1": names("book", ["spread", "depth1", "imb1"]),
    "L2": names("vol", ["rvs"]) + names("book", ["depth12", "imb12", "gap"]),
    "trade": names("trade", TRADE_FEATS),
    # set C: the columns depend on the fold (number of principal components); cross.py fills them
    "mkt": [],
    "stock": [],
}
WINDOW_FEATURES = [c for g in ("A", "vol_other", "book_L1", "L2", "trade") for c in GROUPS[g]]

SETS = {
    "A": ["A"],
    "B": ["A", "vol_other", "book_L1", "L2", "trade"],
    "C": ["A", "vol_other", "book_L1", "L2", "trade", "mkt", "stock"],
}

# Model transforms (applied in models.py)
LOG_COLS = names("vol", VOL_FEATS) + names("book", ["spread", "gap"])
LOG_CENTER_COLS = names("book", ["depth1", "depth12"]) + names("trade", ["vol"])   # log, then centered per stock
LOG1P_COLS = names("trade", ["n", "size"])
RAW_COLS = names("book", ["imb1", "imb12"]) + names("trade", ["sgn"])
