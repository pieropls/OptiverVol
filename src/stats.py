"""Losses, scores, Diebold-Mariano tests and the model confidence set.

All functions take out-of-fold frames with columns stock_id, time_id, fold, y, mu, s2,
yhat_rmspe, yhat_qlike. Scores are pooled over the out-of-fold rows.
"""

from math import erfc, sqrt

import numpy as np
import pandas as pd

from src.data import assert_closed
from src.params import SEED, MODEL_LIST, BENCHMARKS, TUNED, GRID_SETS, RESULTS_DIR, PATH_MODELS, PATH_SET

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
    assert_closed(oof)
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
    p-value. Negative t: a has the lower loss. Forecasts equal up to rounding (every |D| < 1e-12, e.g.
    HAR-FE and OLS on A, which coincide by Frisch-Waugh-Lovell) give t = 0 and p = 1.
    """
    a = oof_a.sort_values(["stock_id", "time_id"]).reset_index(drop=True)
    b = oof_b.sort_values(["stock_id", "time_id"]).reset_index(drop=True)
    assert (a[["stock_id", "time_id"]].to_numpy() == b[["stock_id", "time_id"]].to_numpy()).all()
    D = time_losses(a, metric) - time_losses(b, metric)
    if D.abs().max() < 1e-12:
        return {"mean_diff": float(D.mean()), "t": 0.0, "p": 1.0, "n_time_ids": len(D)}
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


# ----------------------------------------------------------------------------------------------
# Comparison grid (results/*_cv.csv, model notebooks, evaluation/comparison)
# ----------------------------------------------------------------------------------------------
NAMES = {k: v[0] for k, v in MODEL_LIST.items()}
NAMES.update({f"{k}_tuned": f"{NAMES[k]}, tuned" for k in TUNED})
NAMES["lasso_lev"] = "Lasso (levels)"
NAMES.update({k: v[0] for k, v in PATH_MODELS.items()})
FAMILY = {k: v[1] for k, v in {**MODEL_LIST, **PATH_MODELS}.items()}
PREVIOUS = {"B": "A", "C": "B"}


def grid_keys(tuned=True):
    """(model, set) cells of the grid: benchmarks on A, the other models on A, B, C, tuned models on C, and the
    path models (untuned) on PATH_SET."""
    from src.models import oof_path
    keys = [(m, s) for m in MODEL_LIST for s in (("A",) if m in BENCHMARKS else GRID_SETS)]
    if tuned:
        keys += [(f"{m}_tuned", "C") for m in TUNED if oof_path(f"{m}_tuned", "C").exists()]
    keys += [(m, PATH_SET) for m in PATH_MODELS if oof_path(m, PATH_SET).exists()]
    return keys


def grid_oofs(tuned=True, split="cv"):
    """{(model, set): frame} for every cell of the grid: the cached CV out-of-fold predictions (split "cv"), or the
    final fits' predictions with their target (split "dry": fold 4 as a stand-in test set; "test": the test windows;
    evaluation.load_final)."""
    from src.models import load_oof
    if split == "cv":
        return {k: load_oof(*k) for k in grid_keys(tuned)}
    from src.evaluation import load_final
    return {k: load_final(*k, split=split) for k in grid_keys(tuned)}


def score_grid(oofs):
    """One row per (model, set): pooled RMSPE and QLIKE, the number of OOF rows and the family."""
    rows = [{"model": m, "set": s, **scores(o), "rows": len(o),
             "family": FAMILY[m.removesuffix("_tuned")]} for (m, s), o in oofs.items()]
    return pd.DataFrame(rows)


def _dm_cols(r, name, a, b, metric):
    d = dm(a, b, metric)
    r.update({f"vs_{name}_diff": d["mean_diff"], f"vs_{name}_t": d["t"], f"vs_{name}_p": d["p"]})


def dm_table(oofs, benchmark=("har", "A"), linear="ols"):
    """DM tests of every (model, set), both metrics, against: HAR in levels on A; the same model on the
    previous set (B vs A, C vs B; a tuned model vs its default version on C); OLS on the same set."""
    rows = []
    for (m, s), o in oofs.items():
        for metric in METRICS:
            r = {"model": m, "set": s, "metric": metric}
            if (m, s) != benchmark:
                _dm_cols(r, "har", o, oofs[benchmark], metric)
            prev = (m.removesuffix("_tuned"), s) if m.endswith("_tuned") else (m, PREVIOUS.get(s))
            if prev in oofs:
                _dm_cols(r, "previous", o, oofs[prev], metric)
            if m != linear and (linear, s) in oofs:
                _dm_cols(r, "ols", o, oofs[(linear, s)], metric)
            rows.append(r)
    return pd.DataFrame(rows)


def mcs_table(oofs, reps=5000):
    """90% MCS on the CV per-time_id losses over the whole grid, both metrics; one row per (model, set)."""
    keyed = {f"{m}__{s}": o for (m, s), o in oofs.items()}
    out = []
    for metric in METRICS:
        t = mcs(keyed, metric, reps=reps)
        t.index = pd.MultiIndex.from_tuples([tuple(k.split("__")) for k in t.index], names=["model", "set"])
        out.append(t.rename(columns={"mcs_p": f"{metric}_mcs_p", "in_mcs": f"{metric}_in_mcs"}))
    return pd.concat(out, axis=1).reset_index()


def shapley_split(grid, simple, flexible, metric="rmspe", low="A", high="C"):
    """Two-player Shapley split of the gain from (simple, low) to (flexible, high) into the value of
    information (low -> high set) and the value of the model (simple -> flexible), each averaged
    over the two orders."""
    g = grid.set_index(["model", "set"])[metric]
    s_lo, s_hi, f_lo, f_hi = g[(simple, low)], g[(simple, high)], g[(flexible, low)], g[(flexible, high)]
    info = 0.5 * ((s_hi - s_lo) + (f_hi - f_lo))
    model = 0.5 * ((f_lo - s_lo) + (f_hi - s_hi))
    return {"total": f_hi - s_lo, "information": info, "model_class": model,
            "information_share": info / (info + model) if info + model != 0 else np.nan}


def shapley_table(grid, simple="ols", flexible=("tree", "rf", "xgb", "lgb", "cat", "mlp")):
    """Shapley split from (OLS, A) to (model, C) for each flexible model, both metrics."""
    rows = []
    for f in flexible:
        for metric in METRICS:
            rows.append({"model": f, "metric": metric, **shapley_split(grid, simple, f, metric)})
    return pd.DataFrame(rows)


def _write_results(oofs, paths, reps):
    """Scores, DM tests and the 90% MCS (all cells, and *_untuned: without the tuned rows) of a grid of predictions;
    paths: (scores, dm, mcs) files."""
    grid = score_grid(oofs)
    grid.to_csv(paths[0], index=False)
    dm_table(oofs).to_csv(paths[1], index=False)
    # MCS over the whole grid, and over the untuned cells only (the tuned CV scores are mildly optimistic)
    mc = mcs_table(oofs, reps=reps)
    untuned = mcs_table({k: o for k, o in oofs.items() if not k[0].endswith("_tuned")}, reps=reps)
    untuned = untuned.rename(columns={c: f"{c}_untuned" for c in untuned.columns if c not in ("model", "set")})
    mc.merge(untuned, on=["model", "set"], how="left").to_csv(paths[2], index=False)
    return grid


def write_cv_results(reps=5000):
    """Write results/cv_scores.csv, dm_cv.csv, mcs_cv.csv (whole grid, and *_untuned: without the tuned rows)
    and shapley_cv.csv from the cached OOF files."""
    grid = _write_results(grid_oofs(), [RESULTS_DIR / f for f in ("cv_scores.csv", "dm_cv.csv", "mcs_cv.csv")], reps)
    shapley_table(grid).to_csv(RESULTS_DIR / "shapley_cv.csv", index=False)
    return grid


def write_split_results(split, reps=5000):
    """The same tables for the final fits (evaluation.final_run), with the code of the CV tables: scores, DM against
    HAR, OLS on the same set and the previous set, and the 90% MCS over all cells and over the untuned ones.
    split "test": results/test_scores.csv, test_dm.csv, test_mcs.csv; "dry" (fold 4 as a stand-in test set):
    cache/dry/dry_scores.csv, dry_dm.csv, dry_mcs.csv."""
    from src.evaluation import FINAL_DIR
    if split == "test":                     # load_final reads the test targets only with TEST_OPEN
        paths = [RESULTS_DIR / f for f in ("test_scores.csv", "test_dm.csv", "test_mcs.csv")]
    else:
        paths = [FINAL_DIR[split] / f for f in (f"{split}_scores.csv", f"{split}_dm.csv", f"{split}_mcs.csv")]
    return _write_results(grid_oofs(split=split), paths, reps)


STABILITY_LABELS = {"har": "HAR", "ols": "OLS", "lgb": "LightGBM", "cat": "CatBoost", "mlp1": "MLP (1 seed)"}


def split_stability():
    """Split stability (evaluation/robustness): results/split_stability.csv.

    Partitions: "main" (the CV folds) and "part<s>" (data.make_cv_partition(s), s in PARTITION_SEEDS), same windows.
    Rows with table == "model": pooled RMSPE and QLIKE of each run (evaluation.STABILITY_RUNS and the 1-seed MLP on C)
    and its rank among the set-C models. Rows with table == "pair": the paired difference a - b of the pooled metric
    and the DM t on per-time_id losses; then, over SUBSET_DRAWS random subsets of SUBSET_SIZE CV time_ids (as many as
    the test set has), the share where the difference keeps its full-sample sign, the share with |DM t| > 1.96, and
    the share with |DM t| > 1.96 and the full-sample sign. Uses the cached predictions only."""
    from src import models
    from src.evaluation import STABILITY_RUNS, STABILITY_PAIRS
    from src.params import PARTITION_SEEDS, SUBSET_DRAWS, SUBSET_SIZE, SUBSET_SEED
    runs = STABILITY_RUNS + [("mlp1", "C")]
    parts = [("main", "random")] + [(f"part{s}", f"part{s}") for s in PARTITION_SEEDS]
    rows = []
    for part, scheme in parts:
        oofs = {k: models.load_oof(*k, scheme=scheme).sort_values(["stock_id", "time_id"]).reset_index(drop=True)
                for k in runs}
        sc = {k: scores(o) for k, o in oofs.items()}
        c_runs = [k for k in runs if k[1] == "C"]
        for k in runs:
            r = {"table": "model", "name": f"{STABILITY_LABELS[k[0]]} {k[1]}", "model": k[0], "set": k[1],
                 "partition": part, "rmspe": sc[k]["rmspe"], "qlike": sc[k]["qlike"]}
            for m in METRICS:
                if k in c_runs:
                    r[f"rank_c_{m}"] = 1 + sum(sc[j][m] < sc[k][m] for j in c_runs)
            rows.append(r)
        _, inv = np.unique(oofs[runs[0]]["time_id"].to_numpy(), return_inverse=True)
        n = np.bincount(inv)
        S = {(k, m): np.bincount(inv, weights=oof_losses(o, m)) for k, o in oofs.items() for m in METRICS}
        rng = np.random.default_rng(SUBSET_SEED)
        idx = np.array([rng.choice(len(n), SUBSET_SIZE, replace=False) for _ in range(SUBSET_DRAWS)])
        for a, sa, b, sb in STABILITY_PAIRS:
            r = {"table": "pair", "name": f"{STABILITY_LABELS[a]} {sa} − {STABILITY_LABELS[b]} {sb}", "partition": part}
            for m in METRICS:
                full = sc[(a, sa)][m] - sc[(b, sb)][m]
                la, lb = S[((a, sa), m)], S[((b, sb), m)]
                r[f"diff_{m}"] = full
                r[f"dm_t_{m}"] = dm(oofs[(a, sa)], oofs[(b, sb)], m)["t"]
                sign = np.sign((la - lb)[idx].sum(axis=1))            # sign of the pooled difference on each subset
                D = (la / n - lb / n)[idx]                            # per-time_id mean loss differences
                tt = D.mean(axis=1) / (D.std(axis=1, ddof=1) / np.sqrt(SUBSET_SIZE))
                r[f"sign_kept_{m}"] = float(np.mean(sign == np.sign(full)))
                r[f"significant_{m}"] = float(np.mean(np.abs(tt) > 1.96))
                r[f"significant_same_sign_{m}"] = float(np.mean((np.abs(tt) > 1.96) & (np.sign(tt) == np.sign(full))))
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "split_stability.csv", index=False)
    return out


def split_stability_tables():
    """(per model, per pair) summaries over the partitions of results/split_stability.csv."""
    d = pd.read_csv(RESULTS_DIR / "split_stability.csv")
    m, p = d[d["table"] == "model"], d[d["table"] == "pair"]
    t1 = m.groupby("name", sort=False).agg(**{f"{x} {f}": (x, f) for x in ("rmspe", "qlike") for f in ("mean", "std", "min", "max")})
    t1.columns = [c.replace("rmspe", "RMSPE").replace("qlike", "QLIKE").replace("std", "sd") for c in t1.columns]
    for x in ("rmspe", "qlike"):
        ranks = m.dropna(subset=[f"rank_c_{x}"]).groupby("name", sort=False)[f"rank_c_{x}"].apply(
            lambda r: " ".join(str(int(v)) for v in r))
        t1[f"rank on C by partition ({x.upper()})"] = ranks.reindex(t1.index).fillna("")
    agg = {}
    for x in ("rmspe", "qlike"):
        X = x.upper()
        agg.update({f"{X} diff mean": (f"diff_{x}", "mean"), f"{X} diff sd": (f"diff_{x}", "std"),
                    f"{X} DM t min": (f"dm_t_{x}", "min"), f"{X} DM t max": (f"dm_t_{x}", "max"),
                    f"{X} 766: sign kept": (f"sign_kept_{x}", "mean"), f"{X} 766: |t| > 1.96": (f"significant_{x}", "mean"),
                    f"{X} 766: significant, same sign": (f"significant_same_sign_{x}", "mean")})
    t2 = p.groupby("name", sort=False).agg(**agg)
    return t1, t2


def write_gru_results():
    """results/gru_cv.csv: the GRU on the window paths (set P, models/neural/gru) against the grid, one row per metric:
    score; relative gap (%) and DM t against HAR, OLS on B, the MLP on B and the best other untuned cell; the 90% MCS
    p-value and membership over the untuned cells and over the whole grid (from mcs_cv.csv, where the GRU is a cell).
    Set B is the reference: the paths carry window information only, like B, and no cross-section. Run after
    write_cv_results."""
    from src.models import load_oof
    key = ("gru", PATH_SET)
    grid = pd.read_csv(RESULTS_DIR / "cv_scores.csv").set_index(["model", "set"])
    mc = pd.read_csv(RESULTS_DIR / "mcs_cv.csv").set_index(["model", "set"])
    assert key in grid.index and key in mc.index, "run write_cv_results after the GRU"
    gru = load_oof(*key)
    others = grid[~grid.index.get_level_values("model").str.endswith("_tuned")].drop(index=key)
    rows = []
    for metric in METRICS:
        refs = {"har": ("har", "A"), "ols_B": ("ols", "B"), "mlp_B": ("mlp", "B"), "best_untuned": others[metric].idxmin()}
        r = {"model": key[0], "set": key[1], "metric": metric, "score": grid.loc[key, metric],
             "best_untuned": "{} {}".format(*refs["best_untuned"])}
        for name, ref in refs.items():
            r[f"vs_{name}_pct"] = 100 * (grid.loc[key, metric] / grid.loc[ref, metric] - 1)
            r[f"vs_{name}_t"] = dm(gru, load_oof(*ref), metric)["t"]
        r["mcs_p"] = float(mc.loc[key, f"{metric}_mcs_p_untuned"])
        r["in_mcs"] = bool(mc.loc[key, f"{metric}_in_mcs_untuned"])
        r["mcs_p_all"] = float(mc.loc[key, f"{metric}_mcs_p"])
        r["in_mcs_all"] = bool(mc.loc[key, f"{metric}_in_mcs"])
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "gru_cv.csv", index=False)
    return out


def seeds_table():
    """results/seeds.csv (evaluation/robustness, section d): each tree ensemble of evaluation.SEED_MODELS on set C with
    three seeds. Rows: each seed alone (its own s2; seed SEED is the grid's run), the spread over the three (max - min),
    and their average: mu averaged over the seeds, s2 per stock from the averaged inner-fold predictions (random forest:
    out-of-bag), as for the MLP. DM t on per-time_id losses: the row against OLS on C, and the MLP on C against the row
    (negative: the first has the lower loss)."""
    from src import models
    from src.evaluation import SEED_MODELS, SEED_OFFSETS, seed_path
    from src.params import SEED
    ols, mlp = models.load_oof("ols", "C"), models.load_oof("mlp", "C")
    folds = [models.fold_frames(k, "C") for k in range(models.N_FOLDS)]
    rows = []

    def row(m, label, o):
        r = {"model": m, "row": label, **scores(o)}
        for metric in METRICS:
            r[f"{metric}_dm_t_vs_ols"] = dm(o, ols, metric)["t"]
            r[f"{metric}_dm_t_mlp_vs"] = dm(mlp, o, metric)["t"]
        return r

    for m in SEED_MODELS:
        oofs = [pd.read_parquet(seed_path(m, j)) for j in SEED_OFFSETS]
        pred = [np.load(seed_path(m, j).with_suffix(".npz")) for j in SEED_OFFSETS]
        single = [row(m, f"seed {SEED + j}", o) for j, o in zip(SEED_OFFSETS, oofs)]
        rows += single
        rows.append({"model": m, "row": "max - min", **{c: max(r[c] for r in single) - min(r[c] for r in single)
                                                         for c in METRICS}})
        parts = []
        for k, (tr, va, inner) in enumerate(folds):
            fold = [o[o["fold"] == k] for o in oofs]
            for f in fold:
                assert (f[["stock_id", "time_id"]].to_numpy() == va[["stock_id", "time_id"]].to_numpy()).all()
            fit_rows = tr if m == "rf" else tr[inner]
            s2 = models.stock_s2(np.log(fit_rows["y"].to_numpy()), np.mean([p[f"fold{k}"] for p in pred], axis=0),
                                 fit_rows["stock_id"])
            parts.append(models.make_oof(va, np.mean([f["mu"].to_numpy() for f in fold], axis=0),
                                         models.s2_for(s2, va["stock_id"])))
        rows.append(row(m, "average of the 3 seeds", pd.concat(parts, ignore_index=True)))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "seeds.csv", index=False)
    return out


def model_table(model):
    """Results section of a model notebook: rows A, B, C (and "C, tuned"), from results/*_cv.csv.
    DM t-statistics are on RMSPE (negative: this row has the lower loss)."""
    grid = pd.read_csv(RESULTS_DIR / "cv_scores.csv").set_index(["model", "set"])
    dmt = pd.read_csv(RESULTS_DIR / "dm_cv.csv")
    dmt = dmt[dmt["metric"] == "rmspe"].set_index(["model", "set"])
    mc = pd.read_csv(RESULTS_DIR / "mcs_cv.csv").set_index(["model", "set"])
    rows = {}
    cells = [(model, s, s) for s in GRID_SETS] + [(f"{model}_tuned", "C", "C, tuned")]
    for m, s, label in cells:
        if (m, s) not in grid.index:
            continue
        d = dmt.loc[(m, s)]

        def t(col):
            return f"{float(d[col]):.2f}" if col in d and pd.notna(d[col]) else "—"
        member = "/".join("in" if mc.loc[(m, s), f"{x}_in_mcs"] else "out" for x in METRICS)
        rows[label] = {"CV RMSPE": f"{grid.loc[(m, s), 'rmspe']:.4f}", "CV QLIKE": f"{grid.loc[(m, s), 'qlike']:.4f}",
                       "DM t vs HAR": t("vs_har_t"), "DM t vs previous set": t("vs_previous_t"),
                       "DM t vs OLS (same set)": t("vs_ols_t"), "90% MCS (RMSPE/QLIKE)": member,
                       "Test RMSPE": "—", "Test QLIKE": "—"}
    return pd.DataFrame(rows).T


def set_gain(pairs):
    """What a set adds: for each (model, base set, new set), the scores on both sets and the DM t of
    new vs base (negative: the new set has the lower loss)."""
    from src.models import load_oof
    rows = []
    for m, base, new in pairs:
        a, b = load_oof(m, base), load_oof(m, new)
        sa, sb = scores(a), scores(b)
        rows.append({"model": NAMES[m], "from": base, "to": new,
                     "RMSPE from": round(sa["rmspe"], 4), "RMSPE to": round(sb["rmspe"], 4),
                     "DM t (RMSPE)": round(dm(b, a, "rmspe")["t"], 2),
                     "QLIKE from": round(sa["qlike"], 4), "QLIKE to": round(sb["qlike"], 4),
                     "DM t (QLIKE)": round(dm(b, a, "qlike")["t"], 2)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Diagnostics for the model notebooks
# ----------------------------------------------------------------------------------------------

def error_by_decile(oofs, q=10):
    """For each decile of y (CV windows): mean relative error (y - yhat)/y and RMSPE of each model's
    RMSPE forecast, and the decile's share of the model's total squared percentage error.
    oofs: {label: OOF frame} with identical rows."""
    first = next(iter(oofs.values()))
    dec = pd.qcut(first["y"].rank(method="first"), q, labels=False) + 1
    out = {}
    for label, o in oofs.items():
        rel = (o["y"] - o["yhat_rmspe"]) / o["y"]
        g = pd.DataFrame({"rel": rel, "sq": rel ** 2, "dec": dec.to_numpy()}).groupby("dec")
        out[(label, "bias")] = g["rel"].mean()
        out[(label, "RMSPE")] = np.sqrt(g["sq"].mean())
        out[(label, "share of error")] = g["sq"].sum() / (rel ** 2).sum()
    tab = pd.DataFrame(out)
    tab.index = [f"{i} ({first['y'][dec == i].min():.4f}-{first['y'][dec == i].max():.4f})" for i in tab.index]
    tab.index.name = "y decile (range)"
    return tab


def backtransform_table(oof):
    """RMSPE and QLIKE of exp(mu), exp(mu - 1.5 s2) and exp(mu + s2) for a log model."""
    from src.models import back_transform
    rules = {"exp(mu)": np.exp(oof["mu"]), "exp(mu - 1.5 s2)": back_transform(oof["mu"], oof["s2"], "rmspe"),
             "exp(mu + s2)": back_transform(oof["mu"], oof["s2"], "qlike")}
    return pd.DataFrame({r: {"RMSPE": rmspe(oof["y"], f), "QLIKE": qlike(oof["y"], f)} for r, f in rules.items()}).T


def by_stock(oofs, metric="rmspe"):
    """Per-stock score of each model (pooled over the stock's CV windows)."""
    out = {}
    for label, o in oofs.items():
        L = pd.Series(oof_losses(o, metric)).groupby(o["stock_id"].to_numpy()).mean()
        out[label] = np.sqrt(L) if metric == "rmspe" else L
    return pd.DataFrame(out)


def versus(model):
    """Why it wins or loses: the model's CV RMSPE and QLIKE on each set, and the relative gap (%) to HAR,
    HAR-FE, OLS on the same set and the best untuned cell of the grid (negative: this model is better). The reference is
    untuned because the tuned CV scores are mildly optimistic."""
    grid = pd.read_csv(RESULTS_DIR / "cv_scores.csv").set_index(["model", "set"])
    sets = ("A",) if model in BENCHMARKS else GRID_SETS
    cells = [(model, s, s) for s in sets] + [(f"{model}_tuned", "C", "C, tuned")]
    untuned = grid[~grid.index.get_level_values("model").str.endswith("_tuned")]
    best = {m: untuned[m].idxmin() for m in METRICS}
    rows = {}
    for m, s, label in cells:
        if (m, s) not in grid.index:
            continue
        r = {}
        for metric in METRICS:
            v = grid.loc[(m, s), metric]
            r[f"{metric.upper()}"] = round(v, 4)
            for name, ref in (("HAR", ("har", "A")), ("HAR-FE", ("har_fe", "A")), ("OLS same set", ("ols", s)),
                              ("best untuned", best[metric])):
                r[f"{metric.upper()} vs {name} (%)"] = round(100 * (v / grid.loc[ref, metric] - 1), 2) + 0.0
        rows[label] = r
    for metric in METRICS:
        m, s = best[metric]
        print(f"best untuned cell on {metric.upper()}: {NAMES[m]} on {s} ({grid.loc[(m, s), metric]:.4f})")
    return pd.DataFrame(rows).T


def gain_by_side(oof, ref, metric):
    """Where `oof` gains on `ref`: the sum of row-loss differences (oof - ref, negative = gain) over rows
    where ref's forecast is below y and over rows where it is above, with the share of rows below."""
    a = oof.sort_values(["stock_id", "time_id"]).reset_index(drop=True)
    b = ref.sort_values(["stock_id", "time_id"]).reset_index(drop=True)
    assert (a[["stock_id", "time_id"]].to_numpy() == b[["stock_id", "time_id"]].to_numpy()).all()
    d = np.asarray(oof_losses(a, metric)) - np.asarray(oof_losses(b, metric))
    low = b[FORECAST[metric]].to_numpy() < b["y"].to_numpy()
    return {"rows with ref below y": float(low.mean()), "gain where ref is below y": float(d[low].sum()),
            "gain where ref is above y": float(d[~low].sum()), "total gain": float(d.sum()),
            "share of the gain where ref is below y": float(d[low].sum() / d.sum())}


def gain_over_ols():
    """Every non-benchmark model against OLS on the same set: relative gap (%) and DM t, both metrics
    (negative: the model beats OLS). Tuned rows are labelled "C, tuned"."""
    grid = pd.read_csv(RESULTS_DIR / "cv_scores.csv").set_index(["model", "set"])
    dmt = pd.read_csv(RESULTS_DIR / "dm_cv.csv").set_index(["model", "set", "metric"])
    rows = []
    for (m, s), r in grid.iterrows():
        if m in BENCHMARKS or m == "ols" or m in PATH_MODELS:
            continue
        for metric in METRICS:
            rows.append({"family": MODEL_LIST[m.removesuffix("_tuned")][1], "model": NAMES[m.removesuffix("_tuned")],
                         "set": "C, tuned" if m.endswith("_tuned") else s, "metric": metric,
                         "gap_pct": 100 * (r[metric] / grid.loc[("ols", s), metric] - 1),
                         "dm_t": dmt.loc[(m, s, metric), "vs_ols_t"]})
    return pd.DataFrame(rows)


def gain_path(steps):
    """Where the gain over HAR comes from: steps [(model, set, label), ...] from HAR to the best model;
    for each step its scores, the change from the previous step, the share of the total RMSPE change
    and the DM t of the step against the previous one."""
    from src.models import load_oof
    oofs = [load_oof(m, s) for m, s, _ in steps]
    sc = [scores(o) for o in oofs]
    total = sc[-1]["rmspe"] - sc[0]["rmspe"]
    rows = []
    for i, (m, s, label) in enumerate(steps):
        r = {"step": label, "model": NAMES[m], "set": s, "RMSPE": sc[i]["rmspe"], "QLIKE": sc[i]["qlike"]}
        if i:
            r["RMSPE change"] = sc[i]["rmspe"] - sc[i - 1]["rmspe"]
            r["share of total RMSPE gain"] = r["RMSPE change"] / total
            r["DM t vs previous step (RMSPE)"] = dm(oofs[i], oofs[i - 1], "rmspe")["t"]
            r["QLIKE change"] = sc[i]["qlike"] - sc[i - 1]["qlike"]
            r["DM t vs previous step (QLIKE)"] = dm(oofs[i], oofs[i - 1], "qlike")["t"]
        rows.append(r)
    return pd.DataFrame(rows).set_index("step")


def _row_order():
    keys = [(m, s) for m in MODEL_LIST for s in (("A",) if m in BENCHMARKS else GRID_SETS)]
    names = list(dict.fromkeys(NAMES[m] for m, _ in keys))
    return names + [NAMES[f"{m}_tuned"] for m in TUNED] + [NAMES[m] for m in PATH_MODELS]


def grid_table(values=("rmspe", "qlike"), source="cv_scores"):
    """The comparison grid from results/: one row per model (tuned variants as their own rows), one
    column per (metric, set)."""
    g = pd.read_csv(RESULTS_DIR / f"{source}.csv")
    g["name"] = g["model"].map(NAMES)
    t = g.pivot_table(index="name", columns="set", values=list(values))
    t = t.reindex([n for n in _row_order() if n in t.index])
    t.columns = pd.MultiIndex.from_tuples([(v.upper(), s) for v, s in t.columns])
    return t[[(v.upper(), s) for v in values for s in GRID_SETS + (PATH_SET,) if (v.upper(), s) in t.columns]]


def dm_grid(column, metric="rmspe"):
    """DM t-statistics of results/dm_cv.csv as a model x set table (column: vs_har_t, vs_previous_t, vs_ols_t)."""
    d = pd.read_csv(RESULTS_DIR / "dm_cv.csv")
    d = d[d["metric"] == metric].copy()
    d["name"] = d["model"].map(NAMES)
    t = d.pivot_table(index="name", columns="set", values=column)
    return t.reindex([n for n in _row_order() if n in t.index])


def mcs_grid():
    """MCS p-values (RMSPE, QLIKE) as a model x set table; a cell is in the 90% MCS when p > 0.10."""
    m = pd.read_csv(RESULTS_DIR / "mcs_cv.csv")
    m["name"] = m["model"].map(NAMES)
    t = m.pivot_table(index="name", columns="set", values=["rmspe_mcs_p", "qlike_mcs_p"])
    t = t.reindex([n for n in _row_order() if n in t.index])
    t.columns = pd.MultiIndex.from_tuples([(v.split("_")[0].upper(), s) for v, s in t.columns])
    return t[[(v, s) for v in ("RMSPE", "QLIKE") for s in GRID_SETS + (PATH_SET,) if (v, s) in t.columns]]
