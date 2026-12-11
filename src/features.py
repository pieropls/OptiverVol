"""Sets A and B: WAP, returns and the window features (vol_, book_, trade_), from data/clean/.

Conventions
- Returns are log differences between consecutive book rows of the same window (event time).
  A return belongs to horizon h if its end row has second >= 600 - h.
- Book state features are time-weighted: the book is forward-filled on the 1-second grid and
  averaged over the seconds of the horizon.
- Trade features are sums over the trades of the horizon.
Set A is vol_rv_{600,300,150}; set B adds the other vol_, book_ and trade_ features (params.GROUPS).
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import data
from src.data import KEYS, PRICE_COLS, SIZE_COLS
from src.params import CACHE_DIR, FEATURES_PATH, N_SECONDS, HORIZONS, WINDOW_FEATURES, TEST_OPEN

PRICE_TOL = 2e-7          # prices are float32 near 1: equal within a few float32 ulps


# ----------------------------------------------------------------------------------------------
# Prices and returns
# ----------------------------------------------------------------------------------------------

def wap(book, level=1):
    """WAP_k = (P^b_k S^a_k + P^a_k S^b_k) / (S^b_k + S^a_k), in float64."""
    bp, ap = (book[f"{s}_price{level}"].to_numpy(np.float64) for s in ("bid", "ask"))
    bs, as_ = (book[f"{s}_size{level}"].to_numpy(np.float64) for s in ("bid", "ask"))
    return (bp * as_ + ap * bs) / (bs + as_)


def wap_star(book):
    """WAP* = (D1 WAP1 + D2 WAP2) / (D1 + D2), with D_k = S^b_k + S^a_k."""
    d1 = book["bid_size1"].to_numpy(np.float64) + book["ask_size1"].to_numpy(np.float64)
    d2 = book["bid_size2"].to_numpy(np.float64) + book["ask_size2"].to_numpy(np.float64)
    return (d1 * wap(book, 1) + d2 * wap(book, 2)) / (d1 + d2)


def window_index(book):
    """(time_ids, row): sorted unique time_ids, and the window index of each book row."""
    return np.unique(book["time_id"].to_numpy(), return_inverse=True)


def event_returns(price, row):
    """r_j = log p_j - log p_{j-1} between consecutive book rows of the same window.

    The first row of each window has no return (NaN).
    """
    logp = np.log(price)
    r = np.full(len(logp), np.nan)
    same = row[1:] == row[:-1]
    r[1:] = np.where(same, np.diff(logp), np.nan)
    return r


def grid_positions(row, sec, n_windows):
    """(n_windows, 600) array: index of the last book row at or before each second, -1 if none.

    Used to forward-fill any per-row quantity on the 1-second grid. If a second has several
    rows, the last one is the book state at the end of that second.
    """
    pos = np.full((n_windows, N_SECONDS), -1, dtype=np.int64)
    pos[row, sec] = np.arange(len(row))
    return np.maximum.accumulate(pos, axis=1)


def on_grid(values, pos):
    """Forward-filled grid of one per-row quantity (NaN before the first row of a window)."""
    return np.where(pos >= 0, values[pos], np.nan)


def grid_rv(book, h=600):
    """RV on the forward-filled 1-second grid of WAP1 (used to check the event-time RV)."""
    time_ids, row = window_index(book)
    pos = grid_positions(row, book["seconds_in_bucket"].to_numpy(), len(time_ids))
    logp = on_grid(np.log(wap(book, 1)), pos)
    r = np.diff(logp, axis=1)                         # r[:, s-1] is the return ending at second s
    return time_ids, np.sqrt(np.nansum(r[:, max(N_SECONDS - h - 1, 0):] ** 2, axis=1))


# ----------------------------------------------------------------------------------------------
# Window features
# ----------------------------------------------------------------------------------------------

def vol_features(r, row, sec, n_windows):
    """rv, bv, rq for each horizon from event-time returns r (one per book row, NaN if none).

    rv = sqrt(sum r^2); bv = sqrt(pi/2 sum |r_j||r_{j-1}|) with both returns in the horizon;
    rq = (n/3 sum r^4)^(1/4), n = number of returns in the horizon. All in volatility units.
    """
    out = {}
    for h in HORIZONS:
        inh = (sec >= N_SECONDS - h) & ~np.isnan(r)
        rr = np.where(inh, r, 0.0)
        n = np.bincount(row, weights=inh.astype(float), minlength=n_windows)
        out[f"rv_{h}"] = np.sqrt(np.bincount(row, weights=rr ** 2, minlength=n_windows))
        pair = np.r_[False, inh[1:] & inh[:-1]]          # r_j and r_{j-1} both in the horizon
        prod = np.where(pair, np.abs(rr) * np.abs(np.r_[0.0, rr[:-1]]), 0.0)
        out[f"bv_{h}"] = np.sqrt(np.pi / 2 * np.bincount(row, weights=prod, minlength=n_windows))
        out[f"rq_{h}"] = (n / 3 * np.bincount(row, weights=rr ** 4, minlength=n_windows)) ** 0.25
    return out


def book_features(book, pos):
    """Time-weighted means of the book state over each horizon (1-second grid)."""
    f = {c: book[c].to_numpy(np.float64) for c in PRICE_COLS + SIZE_COLS}
    d1 = f["bid_size1"] + f["ask_size1"]
    d2 = f["bid_size2"] + f["ask_size2"]
    mid = (f["bid_price1"] + f["ask_price1"]) / 2
    per_row = {
        "spread": (f["ask_price1"] - f["bid_price1"]) / mid,
        "depth1": d1,
        "depth12": d1 + d2,
        "imb1": np.abs(f["bid_size1"] - f["ask_size1"]) / d1,
        "imb12": np.abs(f["bid_size1"] + f["bid_size2"] - f["ask_size1"] - f["ask_size2"]) / (d1 + d2),
        "gap": ((f["bid_price1"] - f["bid_price2"]) + (f["ask_price2"] - f["ask_price1"])) / 2,
    }
    out = {}
    for name, v in per_row.items():
        g = on_grid(v, pos)
        for h in HORIZONS:
            out[f"{name}_{h}"] = np.nanmean(g[:, N_SECONDS - h:], axis=1)
    return out


def trade_signs(book, trades, time_ids):
    """Lee-Ready sign of each trade row (+1 buy, -1 sell, 0 undetermined) and the rule used.

    Quote rule: compare the trade price with the mid of the last book row strictly before the
    trade's second (the row at the same second if there is none). Above the mid is +1, below -1.
    At the mid: tick test against the previous trade of the window (0 if none or equal price).
    """
    brow = np.searchsorted(time_ids, book["time_id"].to_numpy()).astype(np.int64)
    bkey = brow * N_SECONDS + book["seconds_in_bucket"].to_numpy(np.int64)
    trow = np.searchsorted(time_ids, trades["time_id"].to_numpy()).astype(np.int64)
    assert (time_ids[trow] == trades["time_id"].to_numpy()).all(), "trade window without a book"
    tkey = trow * N_SECONDS + trades["seconds_in_bucket"].to_numpy(np.int64)
    mid = (book["bid_price1"].to_numpy(np.float64) + book["ask_price1"].to_numpy(np.float64)) / 2

    before = np.searchsorted(bkey, tkey, side="left") - 1          # last row strictly before
    ok = (before >= 0) & (brow[np.maximum(before, 0)] == trow)
    same = np.searchsorted(bkey, tkey, side="left")                 # row at the same second
    same = np.minimum(same, len(bkey) - 1)
    use = np.where(ok, before, np.where(bkey[same] == tkey, same, -1))
    m = np.where(use >= 0, mid[np.maximum(use, 0)], np.nan)

    price = trades["price"].to_numpy(np.float64)
    d = price - m
    quote = np.where(d > PRICE_TOL, 1, np.where(d < -PRICE_TOL, -1, 0))
    prev_same = np.r_[False, trow[1:] == trow[:-1]]
    dp = np.r_[0.0, np.diff(price)]
    tick = np.where(prev_same & (dp > PRICE_TOL), 1, np.where(prev_same & (dp < -PRICE_TOL), -1, 0))
    sign = np.where(quote != 0, quote, tick)
    rule = np.where(quote != 0, "quote", np.where(tick != 0, "tick", "none"))
    return sign, rule, trow


def trade_features(book, trades, time_ids):
    """n (seconds with trades), vol (sum of size), size (sum size / sum order_count),
    sgn (|sum sign * size| / sum size) per horizon. size and sgn are 0 without trades."""
    n_windows = len(time_ids)
    sign, rule, trow = trade_signs(book, trades, time_ids)
    sec = trades["seconds_in_bucket"].to_numpy()
    size = trades["size"].to_numpy(np.float64)
    orders = trades["order_count"].to_numpy(np.float64)
    out = {}
    for h in HORIZONS:
        inh = (sec >= N_SECONDS - h).astype(float)
        n = np.bincount(trow, weights=inh, minlength=n_windows)
        vol = np.bincount(trow, weights=inh * size, minlength=n_windows)
        cnt = np.bincount(trow, weights=inh * orders, minlength=n_windows)
        signed = np.bincount(trow, weights=inh * sign * size, minlength=n_windows)
        out[f"n_{h}"] = n
        out[f"vol_{h}"] = vol
        out[f"size_{h}"] = np.divide(vol, cnt, out=np.zeros(n_windows), where=cnt > 0)
        out[f"sgn_{h}"] = np.divide(np.abs(signed), vol, out=np.zeros(n_windows), where=vol > 0)
    shares = pd.Series(rule).value_counts().to_dict()
    shares.update({f"sign_{k}": int(v) for k, v in pd.Series(sign).value_counts().items()})
    return out, shares


def stock_features(stock_id):
    """All window features of one stock: (frame with stock_id, time_id + WINDOW_FEATURES, sign counts)."""
    book, trades = data.load_book(stock_id), data.load_trades(stock_id)
    time_ids, row = window_index(book)
    sec = book["seconds_in_bucket"].to_numpy()
    n = len(time_ids)
    pos = grid_positions(row, sec, n)
    cols = {}
    for name, price in (("", wap(book, 1)), ("s", wap_star(book))):
        v = vol_features(event_returns(price, row), row, sec, n)
        if name == "":
            cols.update({f"vol_{k}": x for k, x in v.items()})
        else:                                           # WAP*: only rv is kept (vol_rvs_h)
            cols.update({f"vol_rvs_{h}": v[f"rv_{h}"] for h in HORIZONS})
    cols.update({f"book_{k}": x for k, x in book_features(book, pos).items()})
    t, shares = trade_features(book, trades, time_ids)
    cols.update({f"trade_{k}": x for k, x in t.items()})
    out = pd.DataFrame({"stock_id": stock_id, "time_id": time_ids, **cols})
    return out[KEYS + WINDOW_FEATURES], {"stock_id": stock_id, **shares}


def build_features(n_jobs=8):
    """Features of every window from data/clean/, merged on the windows (target renamed y);
    cached to cache/features.parquet. Returns (features, Lee-Ready counts per stock)."""
    out = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(stock_features)(s) for s in data.stock_ids())
    feats = pd.concat([f for f, _ in out], ignore_index=True)
    signs = pd.DataFrame([s for _, s in out]).fillna(0)
    windows = data.load_windows()[KEYS + ["target"]].rename(columns={"target": "y"})
    df = windows.merge(feats, on=KEYS, how="left", validate="one_to_one")
    assert df[WINDOW_FEATURES[0]].notna().all(), "a window has no book"
    CACHE_DIR.mkdir(exist_ok=True)
    df.to_parquet(FEATURES_PATH, index=False)
    return df, signs


def load_features():
    """cache/features.parquet: stock_id, time_id, y, WINDOW_FEATURES (all windows, test included).
    Use data.cv_frame() for anything that is fitted, scored or shown."""
    return pd.read_parquet(FEATURES_PATH)


# ----------------------------------------------------------------------------------------------
# Checks and the walk-through (data notebook)
# ----------------------------------------------------------------------------------------------

def check_event_vs_grid(n_jobs=8):
    """Largest |event-time RV - grid RV| over all windows, per horizon."""
    def one(s):
        book = data.load_book(s)
        time_ids, row = window_index(book)
        v = vol_features(event_returns(wap(book, 1), row), row,
                         book["seconds_in_bucket"].to_numpy(), len(time_ids))
        return {h: float(np.max(np.abs(grid_rv(book, h)[1] - v[f"rv_{h}"]))) for h in HORIZONS}
    out = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(one)(s) for s in data.stock_ids())
    return pd.DataFrame(out).max().to_dict()


def window_rows(stock_id, time_id):
    """Every book row of one window with WAP1, WAP* and their event-time returns."""
    book = data.load_book(stock_id)
    book = book[book["time_id"] == time_id].reset_index(drop=True)
    _, row = window_index(book)
    out = book.assign(wap1=wap(book, 1), wap_star=wap_star(book))
    out["r_wap1"] = event_returns(out["wap1"].to_numpy(), row)
    out["r_wap_star"] = event_returns(out["wap_star"].to_numpy(), row)
    return out


# ----------------------------------------------------------------------------------------------
# Feature dictionary and Lee-Ready counts (features/A, features/B)
# ----------------------------------------------------------------------------------------------

FEATURE_DOC = {
    "vol_rv": "sqrt(sum r^2), r = event-time log returns of WAP1",
    "vol_rvs": "same as rv, on WAP* (depth-weighted WAP of levels 1 and 2)",
    "vol_bv": "sqrt(pi/2 sum |r_j||r_{j-1}|), both returns in the horizon",
    "vol_rq": "(n/3 sum r^4)^(1/4), n = returns in the horizon",
    "book_spread": "(P^a_1 - P^b_1) / mid, time-weighted",
    "book_depth1": "D1 = S^b_1 + S^a_1, time-weighted",
    "book_depth12": "D1 + D2, time-weighted",
    "book_imb1": "|S^b_1 - S^a_1| / D1, time-weighted",
    "book_imb12": "|(S^b_1 + S^b_2) - (S^a_1 + S^a_2)| / (D1 + D2), time-weighted",
    "book_gap": "((P^b_1 - P^b_2) + (P^a_2 - P^a_1)) / 2, time-weighted",
    "trade_n": "seconds with trades",
    "trade_vol": "sum of size",
    "trade_size": "sum size / sum order_count (0 without trades)",
    "trade_sgn": "|sum sign * size| / sum size, Lee-Ready sign (0 without trades)",
}


def dictionary(groups=None):
    """One row per base feature: name pattern, group, definition, model transform."""
    from src.params import GROUPS, LOG_COLS, LOG_CENTER_COLS, LOG1P_COLS
    rows = []
    for base, doc in FEATURE_DOC.items():
        c = f"{base}_600"
        group = next(g for g, cols in GROUPS.items() if c in cols)
        if groups is not None and group not in groups:
            continue
        how = ("log, floored at 1e-5" if base.startswith("vol_") else "log" if c in LOG_COLS
               else "log, centered per stock" if c in LOG_CENTER_COLS else "log1p" if c in LOG1P_COLS else "raw")
        rows.append({"feature": f"{base}_{{600,300,150}}", "group": group, "definition": doc, "model transform": how})
    return pd.DataFrame(rows)


def sign_counts(n_jobs=8):
    """Lee-Ready counts over all trade rows: rule used (quote / tick / none) and sign."""
    def one(s):
        book, trades = data.load_book(s), data.load_trades(s)
        sign, rule, _ = trade_signs(book, trades, window_index(book)[0])
        return pd.Series(rule).value_counts().add(pd.Series(sign).value_counts().rename(
            {1: "sign +1", -1: "sign -1", 0: "sign 0"}), fill_value=0)
    out = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(one)(s) for s in data.stock_ids())
    return pd.concat(out, axis=1).sum(axis=1)


# ----------------------------------------------------------------------------------------------
# Window paths on 5-second bins (models/neural/gru)
# ----------------------------------------------------------------------------------------------
SEQ_CHANNELS = ("r_wap1", "r_wap_star", "spread", "log_depth1", "imb1", "trade_size", "trade_count")
SEQ_PATH = CACHE_DIR / "seq" / "paths.npy"         # float32 (n_windows, 120, 7), CV windows only
SEQ_INDEX = CACHE_DIR / "seq" / "index.parquet"    # stock_id, time_id of each row of paths.npy
SEQ_TEST_PATH = CACHE_DIR / "seq" / "test_paths.npy"           # the test windows (final fit only, TEST_OPEN)
SEQ_TEST_INDEX = CACHE_DIR / "seq" / "test_index.parquet"


def stock_paths(stock_id, keep):
    """(time_ids, float32 array (n, 120, 7)) of one stock's windows whose time_id is in `keep` (the CV time_ids).

    Only the rows of those windows are read. Per 5-second bin: the log return of WAP1 and of WAP* from the end of the
    previous bin (second 0 for the first bin) to the end of this one; the time-weighted spread, log depth1 and imb1 over
    the bin's seconds; log(1 + size) and log(1 + order count) of the bin's trades. The book state is forward-filled on
    the 1-second grid, and back-filled from the first row before it.
    """
    from src.params import SEQ_BIN, CLEAN_BOOK_DIR, CLEAN_TRADE_DIR
    flt = [("time_id", "in", sorted(int(t) for t in keep))]
    book = pd.read_parquet(CLEAN_BOOK_DIR / f"stock_{stock_id}.parquet", filters=flt)
    trades = pd.read_parquet(CLEAN_TRADE_DIR / f"stock_{stock_id}.parquet", filters=flt)
    time_ids, row = window_index(book)
    n, steps = len(time_ids), N_SECONDS // SEQ_BIN
    pos = grid_positions(row, book["seconds_in_bucket"].to_numpy(), n)
    first = pos[np.arange(n), np.argmax(pos >= 0, axis=1)]         # first book row of each window
    pos = np.where(pos >= 0, pos, first[:, None])
    f = {c: book[c].to_numpy(np.float64) for c in PRICE_COLS + SIZE_COLS}
    d1 = f["bid_size1"] + f["ask_size1"]
    mid = (f["bid_price1"] + f["ask_price1"]) / 2
    out = np.zeros((n, steps, len(SEQ_CHANNELS)), dtype=np.float32)
    for j, price in enumerate((wap(book, 1), wap_star(book))):
        logp = on_grid(np.log(price), pos)
        ends = logp[:, SEQ_BIN - 1::SEQ_BIN]
        out[:, :, j] = ends - np.concatenate([logp[:, :1], ends[:, :-1]], axis=1)
    for j, v in ((2, (f["ask_price1"] - f["bid_price1"]) / mid), (3, d1), (4, np.abs(f["bid_size1"] - f["ask_size1"]) / d1)):
        g = on_grid(v, pos).reshape(n, steps, SEQ_BIN).mean(axis=2)
        out[:, :, j] = np.log(g) if j == 3 else g
    trow = np.searchsorted(time_ids, trades["time_id"].to_numpy())
    assert np.isin(trades["time_id"].to_numpy(), time_ids).all(), f"trades without book, stock {stock_id}"
    tbin = trades["seconds_in_bucket"].to_numpy() // SEQ_BIN
    for j, c in ((5, "size"), (6, "order_count")):
        s = np.zeros((n, steps))
        np.add.at(s, (trow, tbin), trades[c].to_numpy(np.float64))
        out[:, :, j] = np.log1p(s)
    assert np.isfinite(out).all(), f"non-finite path value, stock {stock_id}"
    return time_ids, out


def build_paths(n_jobs=8, split="cv"):
    """cache/seq/paths.npy and index.parquet for the CV windows (split "cv"; test windows are never read), or
    test_paths.npy and test_index.parquet for the test windows (split "test": the final fit of the GRU, only once the
    test set is open). Reads the book and the trades of those windows only, never a target."""
    if split == "test":
        assert TEST_OPEN, "the test set is closed (params.TEST_OPEN = False)"
        win, out, out_idx = data.test_frame()[KEYS + ["fold"]], SEQ_TEST_PATH, SEQ_TEST_INDEX
    else:
        win, out, out_idx = data.cv_frame()[KEYS + ["fold"]], SEQ_PATH, SEQ_INDEX
    keep = set(win["time_id"].unique())
    stocks = data.stock_ids()
    res = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(stock_paths)(s, keep) for s in stocks)
    idx = pd.concat([pd.DataFrame({"stock_id": s, "time_id": t}) for s, (t, _) in zip(stocks, res)], ignore_index=True)
    arr = np.concatenate([a for _, a in res])
    assert len(idx) == len(win) and len(idx.merge(win, on=KEYS)) == len(win), "paths do not match the windows"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    idx.merge(win, on=KEYS).to_parquet(out_idx, index=False)
    return idx, arr


def load_paths(frame):
    """Rows of the window paths in the order of `frame` (stock_id, time_id): paths.npy for a frame of CV windows,
    test_paths.npy for a frame of test windows (built by build_paths(split="test") once the test set is open)."""
    idx = pd.read_parquet(SEQ_INDEX, columns=KEYS).reset_index().rename(columns={"index": "row"})
    rows = frame[KEYS].merge(idx, on=KEYS, how="left", validate="one_to_one")["row"]
    if rows.notna().all():
        return np.load(SEQ_PATH, mmap_mode="r")[rows.to_numpy(np.int64)]
    assert TEST_OPEN and rows.isna().all() and SEQ_TEST_PATH.exists(), "window without a path"
    idx = pd.read_parquet(SEQ_TEST_INDEX, columns=KEYS).reset_index().rename(columns={"index": "row"})
    rows = frame[KEYS].merge(idx, on=KEYS, how="left", validate="one_to_one")["row"]
    assert rows.notna().all(), "test window without a path"
    return np.load(SEQ_TEST_PATH, mmap_mode="r")[rows.to_numpy(np.int64)]
