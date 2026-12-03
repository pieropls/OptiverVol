<div align="center">

<h1>Optiver Realized Volatility Prediction</h1>

<em>Supervised and unsupervised models for 10-minute volatility, each measured against HAR</em>
<br>
<sub>MFE 230P (Un)supervised Learning · Prof. Ali Kakhbod · UC Berkeley · Oct – Dec 2026</sub>

<br><br>
<img src="assets/optiver.png" alt="Optiver" height="40">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<img src="assets/kaggle.png" alt="Kaggle" height="40">
<br><br>
<a href="https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/overview"><img src="https://img.shields.io/badge/data-Optiver_%C2%B7_112_stocks_%C2%B7_3%2C830_windows-7399C6?style=flat-square&labelColor=003262" alt="data"></a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<a href="results/split_sha256.txt"><img src="https://img.shields.io/badge/evaluation-5--fold_CV_%C2%B7_test_not_opened-7399C6?style=flat-square&labelColor=003262" alt="evaluation"></a>

</div>

---

## Overview

In 2021 Optiver released one second of order book and trades at a time for 112 stocks and asked for the realized volatility of the next ten minutes, given the previous ten. Short-horizon volatility is predictable, and the question is where the predictability comes from.

This repository fits a broad set of models to that problem on equal terms: the same features, the same folds and the same loss. Each model is measured against the HAR model of Corsi (2009). The features come in three nested information sets: past volatility (A), the order book and trades (B), and the cross-section of stocks from unsupervised learning (C). Every family is fitted on A, B and C, so each gain can be traced to its source: a more flexible model, or more information.

## Team

<div align="center">

| Team | Course |
|:--|:--|
| Piero Pelosi · Romain Almeida · Isabella Lai | MFE 230P (Un)supervised Learning · Prof. Ali Kakhbod · UC Berkeley |

</div>

## The problem

| | |
|:--|:--|
| **Data** | Optiver training data only: 3,830 ten-minute windows (`time_id`) for 112 anonymized stocks, 428,932 (stock, window) pairs (28 missing). Book: the two best bid and ask levels (prices, sizes) at every change, 167 M rows. Trades: price, size and number of orders per second with trades, 38 M rows. Windows are shuffled in time and prices are normalized per window. |
| **Target** | $y$ = realized volatility of the next 600 seconds: $\big(\sum_t r_t^2\big)^{1/2}$, $r_t$ = log returns of $\text{WAP}_1=\frac{P^b_1S^a_1+P^a_1S^b_1}{S^b_1+S^a_1}$. |
| **Metric** | $\text{RMSPE}=\big(\frac1n\sum_i((y_i-\hat y_i)/y_i)^2\big)^{1/2}$, a weighted least squares loss with $w_i=1/y_i^2$: the calmest 10% of windows carry 46% of the weight. We also report QLIKE, $y^2/\hat y^2-\log(y^2/\hat y^2)-1$, which ranks forecasts correctly under a noisy volatility proxy (Patton, 2011). |

## Features

Every feature is computed from one window. Names are `{family}_{feature}_{h}`, with $h\in\{600,300,150\}$ the last $h$ seconds of the window (seconds $\ge 600-h$). Code: [`src/data.py`](src/data.py); checks: [`01_data`](notebooks/01_data.ipynb), [`02_features`](notebooks/02_features.ipynb).

**Prices and returns.** $\text{WAP}_2$ is the same formula on level 2, and $\text{WAP}^*=\frac{D_1\text{WAP}_1+D_2\text{WAP}_2}{D_1+D_2}$ with $D_k=S^b_k+S^a_k$. Returns are log differences between consecutive book rows of the window (event time); a return belongs to horizon $h$ if its end row has second $\ge 600-h$. Event-time RV equals RV on the forward-filled 1-second grid to $4\times10^{-17}$.

| Family | Feature | Definition |
|:--|:--|:--|
| `vol_` (event time) | `rv` | $\sqrt{\sum r^2}$ on $\text{WAP}_1$ |
| | `rvs` | same, on $\text{WAP}^*$ |
| | `bv` | $\sqrt{\frac{\pi}{2}\sum\lvert r_j\rvert\lvert r_{j-1}\rvert}$, both returns in the horizon |
| | `rq` | $\left(\frac{n}{3}\sum r^4\right)^{1/4}$, $n$ = returns in the horizon |
| `book_` (time-weighted on the 1-s grid) | `spread` | $(P^a_1-P^b_1)/\text{mid}$ |
| | `depth1`, `depth12` | $D_1$; $D_1+D_2$ |
| | `imb1` | $\lvert S^b_1-S^a_1\rvert/D_1$ |
| | `imb12` | $\lvert(S^b_1+S^b_2)-(S^a_1+S^a_2)\rvert/(D_1+D_2)$ |
| | `gap` | $\frac{(P^b_1-P^b_2)+(P^a_2-P^a_1)}{2}$ |
| `trade_` (trades in the horizon) | `n` | seconds with trades |
| | `vol` | $\sum$ size |
| | `size` | $\sum$ size / $\sum$ order count (0 without trades) |
| | `sgn` | $\lvert\sum\text{sign}\cdot\text{size}\rvert/\sum\text{size}$ (0 without trades) |

- **Trade sign (Lee and Ready, 1991):** the trade price against the mid of the last book row strictly before the trade's second (the same second if there is none); at the mid, the tick test against the previous trade. 96.6% of trade rows are signed by the quote rule, 2.1% by the tick test, 1.2% stay unsigned.
- **Direction-free magnitudes:** imbalances and signed volume enter as absolute values, because volatility does not depend on direction.
- **Model scale:** logs of the `vol_` features (floored at $10^{-5}$), of spread and gap; logs of depth and trade volume, centered per stock with training means; $\log(1+x)$ of `trade_n` and `trade_size`; imbalances and `sgn` raw.
- **Set C** ([`src/cross.py`](src/cross.py), [`05_cross_section`](notebooks/05_cross_section.ipynb)) is fitted per fold on the training windows only and never reads a target. On the matrix of standardized $\log\text{RV}^{(600)}$ (training windows × stocks): `mkt_rv_h`, `mkt_rvs_h` (mean log RV of the window); hierarchical clusters of stocks (average linkage on $1-\rho$, $K$ by silhouette) and `mkt_clu_rv_h`, the leave-one-out cluster mean; PCA scores `mkt_pc1..k` ($k$ = smallest with 90% of the variance, at most 10) and loadings `stock_load1`, `stock_load2`; the 10 nearest training windows in market state, whose **features** (this stock's log RV) are averaged into `mkt_nn_rv_600`, `mkt_nn_rv_150`, with `mkt_nn_dist`.

| Group | Features | | Information set | Groups |
|:--|:--|:-:|:--|:--|
| `A` | `vol_rv_*` | | **A** | A + stock level |
| `vol_other` | `vol_bv_*`, `vol_rq_*` | | **B** | A + vol_other + book_L1 + L2 + trade |
| `book_L1` | spread, depth1, imb1 | | **C** | B + mkt + stock |
| `L2` | `vol_rvs_*`, depth12, imb12, gap (level 2: is it worth keeping?) | | | |
| `trade` | all `trade_*` | | | |
| `mkt`, `stock` | set C | | | |

**Stock level, in every set.** Linear models get stock fixed effects (an unpenalized intercept per stock, by within-stock demeaning on the training rows); these absorb `stock_load1`, `stock_load2`, which are constant per stock, so linear models leave them out. Every other model gets `stock_rvbar`, the stock's mean $\log y$ on its training rows.

## Evaluation protocol

**Validation.** On the first version's split (seed 230) and with its fold-mean score, this code reproduces the first version's benchmarks to 4 decimals: naive 0.3426 / 0.1801, HAR in levels 0.3379 / 0.1645, log HAR 0.2593 (RMSPE / QLIKE).

| | |
|:--|:--|
| **Split** | The 3,830 time_ids are permuted with seed `20261203`: the first 20% (766) are the test set, the rest are dealt round-robin into folds 0–4 (612–613 time_ids each). All stocks of a window are on the same side. sha256 in [`results/split_sha256.txt`](results/split_sha256.txt). |
| **Primary evaluation** | 5-fold cross-validation grouped by time_id, on the 3,064 non-test windows (343,146 rows). Windows are shuffled in time, so held-out windows are unseen market states, not later dates. The time order that can be recovered from tick sizes is not used. |
| **Inner fold** | For outer fold $k$, fold $(k+1)\bmod 5$ inside the training rows. It early-stops flexible models, chooses penalties, and estimates $s^2$. |
| **Refit** | Flexible models are refit on all 4 training folds with $\text{round}(1.2\times\text{best iteration})$ rounds or epochs. Linear models train on the same 4 folds. |
| **Log models** | Fit $\log y$ with squared error; $\mu$ is the forecast of $\log y$. RMSPE forecast $e^{\mu-1.5s^2}$, QLIKE forecast $e^{\mu+s^2}$: the optima of each loss if $\log y\mid x\sim N(\mu,s^2)$. $s^2$ is per stock and cross-fitted for every family: the mean squared log residual on the inner fold (random forest: out-of-bag). |
| **Scores and tests** | RMSPE and QLIKE pooled over all out-of-fold rows. Diebold–Mariano tests on loss differentials averaged per time_id, $t$ across time_ids. Model confidence set (Hansen, Lunde and Nason, 2011), 90%, 5,000 bootstrap replications on per-time_id losses. |
| **Test set** | **Not opened.** It will be scored once, from a tagged commit, after the model list is frozen. |

## Models

| Family | Models | Fit | Code |
|:--|:--|:--|:--|
| **Benchmarks** | Naive ($\hat y=\text{RV}^{(600)}$); **HAR** (levels, pooled OLS on $\text{RV}^{(600)},\text{RV}^{(300)},\text{RV}^{(150)}$, the named benchmark); HAR-log (pooled, back-transformed); HAR-FE (HAR-log with stock fixed effects) | closed form | [`models.py`](src/models.py), [`03`](notebooks/03_benchmarks.ipynb) |
| **Linear** | OLS, ridge, lasso, elastic net ($\alpha\in\{0.1,0.5,0.9\}$), group lasso on the groups above, all on $\log y$; WLS and lasso on $y$ with $w=1/y^2$ (the RMSPE loss) | one objective $\frac1n\sum w_i(t_i-z_i^\top\beta)^2+\lambda(\alpha\lVert\beta\rVert_1+\frac{1-\alpha}{2}\lVert\beta\rVert_2^2)$, $\lambda$ on the inner fold; group lasso by our own proximal gradient (block soft-thresholding) | [`models.py`](src/models.py), [`04`](notebooks/04_linear.ipynb) |
| **Trees** | Random forest, XGBoost, LightGBM, CatBoost on $\log y$ | first-version defaults, no tuning; early stopping then refit | [`models.py`](src/models.py), [`06`](notebooks/06_trees.ipynb) |
| **Neural** | MLP 256-128-64 (LayerNorm, SiLU, dropout 0.1), Adam with cosine decay, 3 seeds | early stopping then refit; own process (torch) | [`nets.py`](src/nets.py), [`07`](notebooks/07_neural.ipynb) |

## Results

Cross-validation only: 343,146 out-of-fold rows from 3,064 windows. **The 20% test set has not been opened.** Bold: best in the column. †: in the 90% model confidence set over the whole grid. Full tables: [`cv_scores.csv`](results/cv_scores.csv), [`dm.csv`](results/dm.csv), [`mcs.csv`](results/mcs.csv); notebook [`08_comparison`](notebooks/08_comparison.ipynb).

| Model | RMSPE A | RMSPE B | RMSPE C | QLIKE A | QLIKE B | QLIKE C |
|:--|--:|--:|--:|--:|--:|--:|
| Naive | 0.3411 |  |  | 0.1827 |  |  |
| HAR | 0.3331 |  |  | 0.1668 |  |  |
| HAR-log | 0.2549 |  |  | 0.1537 |  |  |
| HAR-FE | 0.2502 |  |  | 0.1479 |  |  |
| OLS | 0.2502 | 0.2419 | 0.2246† | 0.1479 | 0.1358 | 0.1146 |
| Ridge | 0.2502 | 0.2419 | 0.2245† | 0.1479 | 0.1358 | 0.1147 |
| Lasso | 0.2503 | 0.2420 | 0.2245† | 0.1477 | 0.1357 | 0.1148 |
| Elastic net | 0.2503 | 0.2420 | 0.2245† | 0.1477 | 0.1357 | 0.1148 |
| Group lasso | 0.2502 | 0.2419 | 0.2245† | 0.1479 | 0.1357 | 0.1147 |
| WLS (levels) | 0.2524 | 0.2426 | 0.2337 | 5.9196 | 1.1885 | 1.4833 |
| Lasso (levels) | 0.2525 | 0.2426 | 0.2337 | 5.7513 | 1.2069 | 1.4509 |
| Random forest | 0.2471 | 0.2421 | 0.2268 | 0.1423 | 0.1335 | 0.1184 |
| XGBoost | 0.2465 | 0.2358 | 0.2250 | 0.1418 | 0.1246 | 0.1135 |
| LightGBM | 0.2461 | 0.2354 | 0.2243† | **0.1415** | 0.1242 | 0.1133 |
| CatBoost | **0.2459** | 0.2348 | 0.2232† | 0.1415 | **0.1237** | 0.1125 |
| MLP | 0.2461 | **0.2347** | **0.2229**† | 0.1424 | 0.1241 | **0.1096**† |

<p align="center"><img src="assets/value_of_information.png" width="100%" alt="RMSPE by information set, and the Shapley split of the gain over HAR-FE into information and model"></p>

- **In set A, logs and the stock level do most of the work.** HAR in levels scores 0.3331. The same three RVs in logs, back-transformed with a per-stock $s^2$ and with a fixed effect per stock (HAR-FE), score 0.2502.
- **Every information set helps every model** (RMSPE, DM $\lvert t\rvert\ge 8.6$ against the previous set): OLS goes 0.2502 → 0.2419 → 0.2246, the MLP 0.2461 → 0.2347 → 0.2229.
- **Flexibility helps on A and B, much less on C.** Boosting and the MLP beat OLS by about 0.004 on A and 0.006–0.007 on B. On C the MLP (0.2229) and CatBoost (0.2232) are 0.0014–0.0017 below OLS, not significant in RMSPE (DM $t=-1.2$ for both), and the 90% RMSPE confidence set keeps the MLP, CatBoost, LightGBM and the five log-linear models. QLIKE separates them: the MLP on C is alone in the QLIKE confidence set (DM against OLS $t=-5.7$).
- **The gain over HAR-FE is mostly information.** In the Shapley split from OLS on A to a flexible model on C, information accounts for 89% (MLP, CatBoost) to 98% (random forest) of the RMSPE gain.
- **Regularization does not matter at this sample size.** With 200,000 training rows and at most 64 features, ridge, lasso, elastic net and group lasso choose $\lambda$ near zero and match OLS. Group lasso keeps every group in every fold; level 2 (`L2`) enters together with level 1.
- **Targeting RMSPE directly loses to the back-transform.** WLS with $w=1/y^2$ minimizes RMSPE² in sample but scores worse than OLS on $\log y$ (0.2426 vs 0.2419 on B, 0.2337 vs 0.2246 on C), and a few non-positive forecasts make its QLIKE unusable.
- **Cost.** Per fold: OLS ≤ 2 s, the other linear models ≤ 16 s, boosting 1–75 s, random forest 10–78 s, the MLP 1–5 min (3 seeds, CPU). The MLP's early stopping picks a median of 12 epochs on C, 25 on A and 35 on B ([`07_neural`](notebooks/07_neural.ipynb)).
- These numbers are not comparable with the first version's (e.g. linear on A+B+C, 0.2211 in CV): those used the neighbors' targets and another split.

## Repository structure and how to run

```
OptiverRVP/
├── src/
│   ├── params.py      paths (DATA_DIR = ../data, or $OPTIVER_DATA), seeds, horizons, hyperparameters, feature groups
│   ├── data.py        loading, data checks, WAP, returns, window features, splits
│   ├── cross.py       set C, fitted per fold on the training windows
│   ├── models.py      transforms, benchmarks, linear family, trees, CV driver, back-transform
│   ├── nets.py        MLP (the only module that imports torch)
│   ├── stats.py       RMSPE, QLIKE, DM, MCS, comparison grid
│   └── plots.py       one plotting style
├── notebooks/         01_data … 08_comparison, executed with outputs
├── results/           CSV summaries and figures
├── assets/            logos and README figures
└── cache/             features, splits, set C, out-of-fold predictions (not in git)
```

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m ipykernel install --user --name optiverrvp       # the notebooks' kernel
export OPTIVER_DATA=/path/to/optiver/data                 # optional; default ../data

python -c "from src import data; data.build_features()"                 # 13 s
python -m src.models naive har har_log har_fe --sets A
python -m src.models ols ridge lasso enet glasso wls lasso_lev lgb xgb cat rf --sets A B C
OMP_NUM_THREADS=4 python -m src.nets --sets C B A                       # separate process
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Every run is cached in `cache/oof/<model>__<set>.parquet` (stock_id, time_id, fold, y, mu, s2, yhat_rmspe, yhat_qlike), and the notebooks read those files.

## Changes from the first version

This repository rebuilds [beat-the-har](https://github.com/Romain-Alm/beat-the-har) by Romain Almeida from scratch, following the proposal where the two differ. The first version's split, metrics and benchmarks are reproduced exactly (see Validation); the intentional differences are:

| Change | First version | Now |
|:--|:--|:--|
| Nearest neighbors | averaged the neighbors' **targets** (close-in-time realized volatility) | average the neighbors' **features**, as in the proposal; no target enters set C |
| Set C choices | method, $K$, number of PCs and neighbors chosen by CV RMSPE on the reported folds | chosen without targets: silhouette, 90% variance, $K=10$ neighbors fixed |
| Flexible models in CV | trained on 3 folds, no refit (linear models on 4) | early stopping on the inner fold, then refit on all 4 folds |
| $s^2$ | in-sample for linear models, inner fold for the others | cross-fitted on the inner fold for every family |
| Linear family | OLS and WLS | adds ridge, lasso, elastic net and group lasso |
| Level 2 of the book | inside the book features | its own group (`L2`, incl. RV on $\text{WAP}^*$), tested by group lasso |
| Trees | random forest, XGBoost, CatBoost on one set | all four on A, B and C |
| Realized measures | quarticity on the 1-s grid, bipower in event time | all in event time; trade signs (Lee–Ready) and direction-free magnitudes |
| Split | seed 230 | seed 20261203; the test set is not opened |
| Scores | mean of fold RMSPEs | RMSPE pooled over all out-of-fold rows |
| Benchmark | log HAR with fixed effects called "HAR" | HAR = the proposal's HAR in levels; HAR-FE named separately |

## References

- Audrino, F. and Chassot, J. (2024). HARd to beat: the overlooked impact of rolling windows in the era of machine learning. arXiv.
- Bergstra, J. and Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR* 13.
- Christensen, K., Siggaard, M. and Veliyev, B. (2023). A machine learning approach to volatility forecasting. *Journal of Financial Econometrics* 21(5).
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics* 7(2).
- Hansen, P., Lunde, A. and Nason, J. (2011). The model confidence set. *Econometrica* 79(2).
- Lee, C. and Ready, M. (1991). Inferring trade direction from intraday data. *Journal of Finance* 46(2).
- Optiver (2021). [Optiver Realized Volatility Prediction](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/overview). Kaggle competition.
- Patton, A. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics* 160(1).
- Zhang, C., Zhang, Y., Cucuringu, M. and Qian, Z. (2024). Volatility forecasting with machine learning and intraday commonality. *Journal of Financial Econometrics* 22(2).
- Zhang, L., Mykland, P. and Aït-Sahalia, Y. (2005). A tale of two time scales. *JASA* 100(472).
