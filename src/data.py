"""Raw to clean, data checks, splits and the test-set guard.

Raw: the Kaggle files in data/raw/ (book and trades partitioned by stock, train.csv).
Clean: data/clean/book/stock_<id>.parquet and data/clean/trade/stock_<id>.parquet, typed and sorted
by (time_id, second), with flagged rows dropped (there are none: clean = raw, typed and sorted), and
data/clean/windows.parquet with one row per window: stock_id, time_id, target, fold.

A window is one (stock_id, time_id): 600 seconds of book and trades. The target is the realized
volatility of the next 600 seconds. Folds: -1 is the test set, 0..4 the cross-validation folds.
"""

import hashlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.params import (RAW_BOOK_DIR, RAW_TRADE_DIR, RAW_TRAIN_CSV, CLEAN_BOOK_DIR, CLEAN_TRADE_DIR,
                        WINDOWS_PATH, CACHE_DIR, FEATURES_PATH, SPLIT_SEED, TEST_SHARE, N_FOLDS,
                        TEST_OPEN)

KEYS = ["stock_id", "time_id"]
PRICE_COLS = ["bid_price1", "ask_price1", "bid_price2", "ask_price2"]
SIZE_COLS = ["bid_size1", "ask_size1", "bid_size2", "ask_size2"]
BOOK_TYPES = {"time_id": "int16", "seconds_in_bucket": "int16", **{c: "float32" for c in PRICE_COLS},
              **{c: "int32" for c in SIZE_COLS}}
TRADE_TYPES = {"time_id": "int16", "seconds_in_bucket": "int16", "price": "float32", "size": "int32",
               "order_count": "int16"}


# ----------------------------------------------------------------------------------------------
# Test-set guard
# ----------------------------------------------------------------------------------------------

def assert_closed(df):
    """Every row of df is a cross-validation window (fold >= 0), unless the test set is open."""
    assert TEST_OPEN or (np.asarray(df["fold"]) >= 0).all(), "the test set is closed (params.TEST_OPEN = False)"
    return df


# ----------------------------------------------------------------------------------------------
# Raw files
# ----------------------------------------------------------------------------------------------

def load_raw_train():
    """train.csv: stock_id, time_id, target."""
    return pd.read_csv(RAW_TRAIN_CSV)


def raw_stock_ids():
    return sorted(int(p.name.split("=")[1]) for p in RAW_BOOK_DIR.glob("stock_id=*"))


def load_raw_book(stock_id):
    return pd.read_parquet(RAW_BOOK_DIR / f"stock_id={stock_id}")


def load_raw_trades(stock_id):
    return pd.read_parquet(RAW_TRADE_DIR / f"stock_id={stock_id}")


# ----------------------------------------------------------------------------------------------
# Data checks
# ----------------------------------------------------------------------------------------------

def book_flags(book):
    """One boolean column per anomaly type, one row per book row."""
    bp1, ap1 = book["bid_price1"], book["ask_price1"]
    bp2, ap2 = book["bid_price2"], book["ask_price2"]
    return pd.DataFrame({
        "duplicate": book.duplicated(["time_id", "seconds_in_bucket"]),
        "crossed_or_locked": bp1 >= ap1,
        "inverted_levels": (bp2 > bp1) | (ap2 < ap1),
        "equal_levels": (bp2 == bp1) | (ap2 == ap1),
        "nonpositive_size": (book[SIZE_COLS] <= 0).any(axis=1),
        "nan": book.isna().any(axis=1),
    })


def trade_flags(trades):
    return pd.DataFrame({
        "duplicate": trades.duplicated(["time_id", "seconds_in_bucket"]),
        "nonpositive": (trades[["price", "size", "order_count"]] <= 0).any(axis=1),
        "nan": trades.isna().any(axis=1),
    })


def check_stock(stock_id, book=None, trades=None):
    """Anomaly counts and per-window row counts for one stock (raw files unless given)."""
    book = load_raw_book(stock_id) if book is None else book
    trades = load_raw_trades(stock_id) if trades is None else trades
    counts = {"stock_id": stock_id, "book_rows": len(book), "trade_rows": len(trades)}
    counts.update({f"book_{k}": int(v) for k, v in book_flags(book).sum().items()})
    counts.update({f"trade_{k}": int(v) for k, v in trade_flags(trades).sum().items()})
    g = book.groupby("time_id")["seconds_in_bucket"]
    windows = pd.DataFrame({"first_second": g.min(), "book_rows": g.size()})
    windows["trade_rows"] = trades.groupby("time_id").size().reindex(windows.index).fillna(0).astype(int)
    windows = windows.reset_index()
    windows.insert(0, "stock_id", stock_id)
    return counts, windows


def run_checks(n_jobs=8):
    """check_stock on every stock: (anomaly counts per stock, one row per window)."""
    out = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(check_stock)(s) for s in raw_stock_ids())
    return pd.DataFrame([c for c, _ in out]), pd.concat([w for _, w in out], ignore_index=True)


# ----------------------------------------------------------------------------------------------
# Raw to clean
# ----------------------------------------------------------------------------------------------

def clean_table(df, types, flags):
    """Drop flagged rows, cast to the declared types (values must not change), sort by (time_id, second)."""
    df = df.loc[~flags.any(axis=1), list(types)]
    out = df.astype(types)
    assert all((out[c].to_numpy() == df[c].to_numpy()).all() for c in types), "casting changed a value"
    return out.sort_values(["time_id", "seconds_in_bucket"], kind="stable", ignore_index=True)


def clean_stock(stock_id):
    book, trades = load_raw_book(stock_id), load_raw_trades(stock_id)
    cb = clean_table(book, BOOK_TYPES, book_flags(book))
    ct = clean_table(trades, TRADE_TYPES, trade_flags(trades))
    cb.to_parquet(CLEAN_BOOK_DIR / f"stock_{stock_id}.parquet", index=False)
    ct.to_parquet(CLEAN_TRADE_DIR / f"stock_{stock_id}.parquet", index=False)
    return {"stock_id": stock_id, "book_raw": len(book), "book_clean": len(cb),
            "trade_raw": len(trades), "trade_clean": len(ct)}


def build_clean(n_jobs=8):
    """Write data/clean/ from data/raw/; returns the row counts per stock (raw vs clean)."""
    CLEAN_BOOK_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_TRADE_DIR.mkdir(parents=True, exist_ok=True)
    counts = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(clean_stock)(s) for s in raw_stock_ids())
    windows = load_raw_train().merge(load_splits(), on="time_id", how="left", validate="many_to_one")
    assert windows["fold"].notna().all()
    windows.to_parquet(WINDOWS_PATH, index=False)
    return pd.DataFrame(counts)


def stock_ids():
    """Stock ids of the clean tables."""
    return sorted(int(p.stem.split("_")[1]) for p in CLEAN_BOOK_DIR.glob("stock_*.parquet"))


def load_book(stock_id):
    """Clean book of one stock, sorted by (time_id, second)."""
    return pd.read_parquet(CLEAN_BOOK_DIR / f"stock_{stock_id}.parquet")


def load_trades(stock_id):
    """Clean trades of one stock (one row per second with trades), sorted by (time_id, second)."""
    return pd.read_parquet(CLEAN_TRADE_DIR / f"stock_{stock_id}.parquet")


def load_windows():
    """One row per window: stock_id, time_id, target, fold (test windows included, fold -1)."""
    return pd.read_parquet(WINDOWS_PATH)


def missing_pairs(windows):
    """(stock_id, time_id) pairs absent from train.csv."""
    full = pd.MultiIndex.from_product([np.sort(windows["stock_id"].unique()),
                                       np.sort(windows["time_id"].unique())], names=KEYS)
    have = pd.MultiIndex.from_frame(windows[KEYS])
    return full.difference(have).to_frame(index=False)


# ----------------------------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------------------------

def make_splits(seed=SPLIT_SEED):
    """Permute the time_ids with the seed: the first 20% are test (fold -1), the rest are dealt
    round-robin into folds 0..4. One row per time_id, sorted by time_id."""
    time_ids = np.sort(load_raw_train()["time_id"].unique())
    perm = np.random.default_rng(seed).permutation(time_ids)
    n_test = int(round(TEST_SHARE * len(perm)))
    fold = np.r_[np.full(n_test, -1), np.arange(len(perm) - n_test) % N_FOLDS]
    return pd.DataFrame({"time_id": perm, "fold": fold}).sort_values("time_id", ignore_index=True)


def split_sha256(splits):
    """sha256 of the split as CSV text (time_id,fold sorted by time_id): independent of file formats."""
    text = splits[["time_id", "fold"]].sort_values("time_id").to_csv(index=False)
    return hashlib.sha256(text.encode()).hexdigest()


def make_cv_partition(seed):
    """Another partition of the CV time_ids into folds 0..4 (evaluation/robustness, split stability): the CV time_ids
    of the main split are permuted with `seed` and dealt round-robin, as in make_splits. The test time_ids keep
    fold -1 and are not part of it. One row per CV time_id, sorted by time_id."""
    cv_ids = np.sort(load_splits().query("fold >= 0")["time_id"].to_numpy())
    perm = np.random.default_rng(seed).permutation(cv_ids)
    return pd.DataFrame({"time_id": perm, "fold": np.arange(len(perm)) % N_FOLDS}).sort_values("time_id", ignore_index=True)


def load_splits(seed=SPLIT_SEED):
    """Cached split (cache/splits_<seed>.parquet), created on first use."""
    path = CACHE_DIR / f"splits_{seed}.parquet"
    if not path.exists():
        CACHE_DIR.mkdir(exist_ok=True)
        make_splits(seed).to_parquet(path, index=False)
    return pd.read_parquet(path)


def cv_frame(seed=SPLIT_SEED, features=None):
    """Features of the cross-validation windows only (folds 0..4); the test windows are dropped."""
    feats = pd.read_parquet(FEATURES_PATH) if features is None else features
    df = feats.merge(load_splits(seed), on="time_id", how="left", validate="many_to_one")
    assert df["fold"].notna().all()
    return assert_closed(df[df["fold"] >= 0].reset_index(drop=True))


def test_frame(seed=SPLIT_SEED):
    """Features of the test windows (fold -1). Only the test task calls this, with TEST_OPEN = True."""
    assert TEST_OPEN, "the test set is closed (params.TEST_OPEN = False)"
    df = pd.read_parquet(FEATURES_PATH).merge(load_splits(seed), on="time_id", how="left", validate="many_to_one")
    return df[df["fold"] == -1].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Tick size and real prices (data notebook, evaluation/robustness)
# ----------------------------------------------------------------------------------------------

def tick_scale(book):
    """R = 0.01 / smallest gap between distinct normalized book prices, per time_id.

    Prices are divided by an unknown reference price R per window; real prices move on a
    0.01 tick, so the smallest gap between distinct normalized prices is about 0.01 / R.
    """
    p = pd.DataFrame({"time_id": np.repeat(book["time_id"].to_numpy(), 4),
                      "price": book[PRICE_COLS].to_numpy(np.float64).ravel()})
    p = p.drop_duplicates().sort_values(["time_id", "price"])
    gap = p.groupby("time_id")["price"].diff()
    return 0.01 / gap[gap > 1e-6].groupby(p["time_id"]).min()
