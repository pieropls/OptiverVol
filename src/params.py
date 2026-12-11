"""Paths, seeds, horizons, hyperparameters, feature groups, search spaces and TEST_OPEN.
Every other module reads from here.

RAW_DIR holds the Kaggle files (train.csv, book_train.parquet/, trade_train.parquet/). It is
data/raw/ in the repo (symlinks to the downloaded files) and can be overridden with the environment
variable OPTIVER_DATA. data.build_clean() writes the checked, typed and sorted tables to data/clean/.
"""

import os
from pathlib import Path

# ----------------------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------------------
REPO_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("OPTIVER_DATA", REPO_DIR / "data" / "raw")).resolve()
RAW_BOOK_DIR = RAW_DIR / "book_train.parquet"
RAW_TRADE_DIR = RAW_DIR / "trade_train.parquet"
RAW_TRAIN_CSV = RAW_DIR / "train.csv"

CLEAN_DIR = REPO_DIR / "data" / "clean"   # gitignored: book/, trade/ (one file per stock), windows.parquet
CLEAN_BOOK_DIR = CLEAN_DIR / "book"
CLEAN_TRADE_DIR = CLEAN_DIR / "trade"
WINDOWS_PATH = CLEAN_DIR / "windows.parquet"

CACHE_DIR = REPO_DIR / "cache"            # gitignored: features, set C per fold, OOF predictions, models
FEATURES_PATH = CACHE_DIR / "features.parquet"
SETC_DIR = CACHE_DIR / "setc"
OOF_DIR = CACHE_DIR / "oof"
MODEL_DIR = CACHE_DIR / "models"
RESULTS_DIR = REPO_DIR / "results"        # committed: CSV summaries and figures/
FIG_DIR = RESULTS_DIR / "figures"
ASSETS_DIR = REPO_DIR / "assets"
LOG_DIR = REPO_DIR / "logs"

# ----------------------------------------------------------------------------------------------
# Test set
# ----------------------------------------------------------------------------------------------
# The 20% test windows (fold -1) are opened once, by the test task, from a tagged commit. Until then
# every function that could fit on, score, plot or summarize them asserts TEST_OPEN.
TEST_OPEN = False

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
# Hyperparameters (first-version defaults; tuned variants come from evaluation/tuning)
# ----------------------------------------------------------------------------------------------
THREADS = int(os.environ.get("OPTIVER_THREADS", 8))   # per process
MAX_ROUNDS = 10000                        # boosting cap (task 05; was 5,000, reached once: CatBoost on B, fold 2)
EARLY_STOP = 100
REFIT_FACTOR = 1.2                        # refit on 4 folds with round(1.2 * best iteration)
CD_TOL = 1e-6                             # lasso / elastic net: duality-gap tolerance of coordinate descent
CD_MAX_ITER = 10_000_000                  # sweeps per fit: every fit converges (task 05; was 100,000, too few on set C)

LGB_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, deterministic=True,
                  force_row_wise=True, seed=SEED, verbosity=-1, num_threads=THREADS)
XGB_PARAMS = dict(objective="reg:squarederror", tree_method="hist", max_depth=6, eta=0.05,
                  seed=SEED, nthread=THREADS)
CAT_PARAMS = dict(loss_function="RMSE", depth=6, learning_rate=0.05, random_seed=SEED,
                  thread_count=THREADS, verbose=False, allow_writing_files=False)
RF_PARAMS = dict(n_estimators=300, max_samples=0.2, min_samples_leaf=50, max_features=1.0,
                 oob_score=True, random_state=SEED, n_jobs=THREADS)
DT_DEPTHS = (4, 6, 8, 10, 12, 16)         # decision tree: max_depth chosen on the inner fold
DT_MIN_LEAF = 100

MLP_PARAMS = dict(hidden=(256, 128, 64), dropout=0.1, lr=1e-3, weight_decay=1e-5, batch=2048,
                  max_epochs=100, patience=10, seeds=(1, 2, 3), threads=4)

# ----------------------------------------------------------------------------------------------
# Tuning (evaluation/tuning): set C, fit on folds 0-2, early stopping on fold 3, objective = RMSPE
# (back-transformed, s2 from fold 3) on fold 4. Equal budget of 40 trials per method for the boosters
# (grid, random, TPE); 20 random trials for the MLP. Spaces: (kind, low, high) with kind float,
# log (log-uniform), int, int_log, or ("choice", values).
# ----------------------------------------------------------------------------------------------
TUNE_TRIALS = 40
MLP_TUNE_TRIALS = 20

# GRU on the window paths (models/neural/gru): 120 steps of 5 seconds, 7 channels, plus stock_rvbar. Same protocol
# as the MLP: best epoch on the inner fold, refit for round(1.2 x best epoch) epochs, mu averaged over seeds.
# v2 (task 05) changes the training recipe of v1 (R13) for training reasons, none chosen on a validation score:
SEQ_BIN = 5
GRU_PARAMS = dict(
    hidden=64, layers=2,        # as v1: 2 x GRU(64), head with stock_rvbar (keeps the comparison with set B)
    lr=5e-4,                    # v1 1e-3: v1's inner curves jump (fold 0, epoch 6: MSE 0.095 after 0.061)
    warmup_epochs=1,            # new: linear warm-up over the first epoch, for the same instability
    clip=1.0,                   # new: global gradient-norm clipping, the standard fix for exploding RNN gradients
    max_epochs=40,              # v1 30 (the cap bound in folds 1-4, best epoch 27-29). Warm-up, then cosine to 0
                                # over 40 epochs (per batch); the inner fit runs all of them
    patience=None,              # no early stopping (v2b): the network of the epoch with the lowest inner MSE is kept.
                                # v2a (60 epochs, patience 8) was stopped after 2 of 15 jobs: on a noisy inner curve,
                                # early stopping fired while the learning rate was still high (best epochs 9 and 16 of
                                # 60, stopped at epochs 17 and 24 with the learning rate at 0.83 and 0.67 of its peak),
                                # and the best inner MSE was worse than v1's in the same folds (0.06046 against 0.05956,
                                # 0.05693 against 0.05523). Clipping was rarely active (one step in ~200 in most epochs).
                                # A fixed cosine to 0 reaches the low learning rates where the curve settles.
    weight_decay=1e-5, batch=1024,   # as v1
    seeds=(1, 2, 3),            # v1 one seed: mu averaged over seeds, s2 from the averaged inner predictions (as
                                # the MLP); the number used, S, is set by GRU_SEEDS below
    threads=8, device="cpu")
# The refit runs round(1.2 x best epoch) epochs with its own warm-up and cosine over exactly that many epochs, so it
# never runs past its schedule (v1's refits ran 2 to 5 epochs past the 30-epoch cosine and climbed back to 4% of lr).
GRU_SEEDS = 3                   # S: the most seeds whose 5 x S jobs fit the time budget (CPU and Apple-GPU benchmark)
GRU_V1 = dict(hidden=64, layers=2, lr=1e-3, weight_decay=1e-5, batch=1024, max_epochs=30, patience=5, seed=1)
TUNE_SEED = 20261209
TUNE_SPACE = {
    "lgb": {"learning_rate": ("log", 0.02, 0.3), "num_leaves": ("int_log", 7, 255),
            "min_data_in_leaf": ("int_log", 10, 1000), "feature_fraction": ("float", 0.4, 1.0),
            "bagging_fraction": ("float", 0.4, 1.0), "lambda_l2": ("log", 1e-3, 100.0)},
    "xgb": {"eta": ("log", 0.02, 0.3), "max_depth": ("int", 3, 10), "min_child_weight": ("log", 0.1, 1000.0),
            "subsample": ("float", 0.4, 1.0), "colsample_bytree": ("float", 0.4, 1.0), "lambda": ("log", 1e-3, 100.0)},
    "cat": {"learning_rate": ("log", 0.02, 0.3), "depth": ("int", 4, 8), "l2_leaf_reg": ("log", 0.1, 100.0),
            "random_strength": ("log", 0.01, 10.0)},
    "mlp": {"lr": ("log", 1e-4, 3e-3), "weight_decay": ("log", 1e-7, 1e-3), "dropout": ("float", 0.0, 0.3),
            "width": ("choice", (64, 128, 256, 512)), "depth": ("int", 1, 4), "batch": ("choice", (512, 1024, 2048, 4096))},
}
# Grids: exactly 40 points over the three parameters that usually matter most (step size, tree size,
# leaf regularization); the other parameters stay at their defaults.
TUNE_GRID = {
    "lgb": {"learning_rate": (0.02, 0.05, 0.1, 0.2), "num_leaves": (15, 31, 63, 127, 255), "min_data_in_leaf": (30, 300)},
    "xgb": {"eta": (0.02, 0.05, 0.1, 0.2), "max_depth": (3, 4, 6, 8, 10), "min_child_weight": (1.0, 100.0)},
    "cat": {"learning_rate": (0.02, 0.05, 0.1, 0.2), "depth": (4, 5, 6, 7, 8), "l2_leaf_reg": (1.0, 10.0)},
}

# Training size (evaluation/training_size): share of each outer fold's training time_ids
TRAIN_FRACTIONS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)

# Robustness (evaluation/robustness): purge at the block boundaries, KNN exclusion radii
PURGE = 10
KNN_EXCLUDE = (10, 50, 200)
# Stability across splits (evaluation/robustness, task 02b): 5 more partitions of the CV time_ids into 5 folds,
# and 1,000 random subsets of as many windows as the test set has (766) to see what a test of that size can resolve.
PARTITION_SEEDS = (1, 2, 3, 4, 5)
SUBSET_DRAWS = 1000
SUBSET_SIZE = 766
SUBSET_SEED = 20261209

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
    # set C: the columns depend on the fold (number of principal components); cross.py builds them
    "mkt": [],
    "stock": [],
}
WINDOW_GROUPS = ("A", "vol_other", "book_L1", "L2", "trade")
WINDOW_FEATURES = [c for g in WINDOW_GROUPS for c in GROUPS[g]]

# Set C by unsupervised tool (column-name prefixes), for the ablation in features/C
SETC_TOOLS = {
    "means": ("mkt_rv_", "mkt_rvs_"),
    "clusters": ("mkt_clu_rv_", "stock_clu"),
    "pca": ("mkt_pc", "stock_load"),
    "knn": ("mkt_nn_",),
}

# Information sets: window groups and set C tools. A, B, C are the grid; the others are diagnostics.
_B = list(WINDOW_GROUPS)
SETS = {
    "A": ["A"],
    "B": _B,
    "C": _B + list(SETC_TOOLS),
    "S": [],                                               # the stock level alone (features/A)
    "P": [],                                               # window paths, no tabular features (models/neural/gru)
    "B_noL2": [g for g in _B if g != "L2"],                # features/B
    **{f"B_{t}": _B + [t] for t in SETC_TOOLS},            # features/C ablation
}
GRID_SETS = ("A", "B", "C")

# Models of the comparison grid: key -> (display name, family, notebook folder). Benchmarks are fitted
# on A only; every other model on A, B and C; "<key>_tuned" (evaluation/tuning) on C only.
MODEL_LIST = {
    "naive": ("Naive", "benchmark", "models/naive"),
    "har": ("HAR", "benchmark", "models/har/levels"),
    "har_log": ("HAR-log", "benchmark", "models/har/log_backtransform"),
    "har_fe": ("HAR-FE", "benchmark", "models/har/fe"),
    "ols": ("OLS", "linear", "models/ols"),
    "wls": ("WLS (levels)", "linear", "models/wls"),
    "ridge": ("Ridge", "linear", "models/regularization/ridge"),
    "lasso": ("Lasso", "linear", "models/regularization/lasso"),
    "enet": ("Elastic net", "linear", "models/regularization/elastic_net"),
    "glasso": ("Group lasso", "linear", "models/regularization/group_lasso"),
    "tree": ("Decision tree", "trees", "models/trees/decision_tree"),
    "rf": ("Random forest", "trees", "models/trees/random_forest"),
    "xgb": ("XGBoost", "trees", "models/trees/xgboost"),
    "lgb": ("LightGBM", "trees", "models/trees/lightgbm"),
    "cat": ("CatBoost", "trees", "models/trees/catboost"),
    "mlp": ("MLP", "neural", "models/neural/mlp"),
}
BENCHMARKS = ("naive", "har", "har_log", "har_fe")
TUNED = ("lgb", "xgb", "cat", "mlp")                     # tuned on C in evaluation/tuning
# Models on their own input instead of the sets A, B, C: key -> (display name, family, notebook folder). They join
# the grid as untuned cells on PATH_SET (results/*_cv.csv, evaluation/comparison) once their OOF file exists.
PATH_MODELS = {"gru": ("GRU", "neural", "models/neural/gru")}
PATH_SET = "P"                                           # the window paths (features.build_paths)

# Model transforms (applied in models.py)
LOG_COLS = names("vol", VOL_FEATS) + names("book", ["spread", "gap"])
LOG_CENTER_COLS = names("book", ["depth1", "depth12"]) + names("trade", ["vol"])   # log, then centered per stock
LOG1P_COLS = names("trade", ["n", "size"])
RAW_COLS = names("book", ["imb1", "imb12"]) + names("trade", ["sgn"])
