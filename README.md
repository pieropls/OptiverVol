<div align="center">

<h1>Optiver Realized Volatility Prediction</h1>

<em>Why some models beat others on 10-minute volatility, and by how much over HAR</em>
<br>
<sub>MFE 230P (Un)supervised Learning · Prof. Ali Kakhbod · UC Berkeley · Oct – Dec 2026</sub>

<br><br>
<img src="assets/optiver.png" alt="Optiver" height="40">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<img src="assets/kaggle.png" alt="Kaggle" height="40">
<br><br>
<a href="https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/overview"><img src="https://img.shields.io/badge/data-Optiver_%C2%B7_112_stocks_%C2%B7_3%2C830_windows-7399C6?style=flat-square&labelColor=003262" alt="data"></a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<a href="results/split_sha256.txt"><img src="https://img.shields.io/badge/evaluation-5--fold_CV_%C2%B7_test_scored_once-7399C6?style=flat-square&labelColor=003262" alt="evaluation"></a>

</div>

---

## Goal

In 2021 Optiver released one second of order book and trades at a time for 112 stocks and asked for the realized volatility of the next ten minutes, given the previous ten. Short-horizon volatility is predictable. The question here is **why some models predict it better than others, and by how much they beat HAR** (Corsi, 2009), the standard volatility benchmark.

Every model is fitted on equal terms: the same features, folds, inner fold, back-transform and loss. The features come in three nested information sets: past volatility (A), the order book and trades (B), and the cross-section of stocks built with unsupervised learning (C). Every learned model is fitted on A, B and C, so each gain can be traced to its source: more information, or a more flexible model.

## Team

<div align="center">

| Team | Course |
|:--|:--|
| Piero Pelosi · Romain Almeida · Isabella Lai | MFE 230P (Un)supervised Learning · Prof. Ali Kakhbod · UC Berkeley |

</div>

## Data

| | |
|:--|:--|
| **Source** | Optiver training data only ([`data/data.ipynb`](data/data.ipynb)): 3,830 ten-minute windows (`time_id`) for 112 anonymized stocks, 428,932 (stock, window) pairs (28 missing). Book: the two best bid and ask levels (prices, sizes) at every change, 167,253,289 rows. Trades: price, size and number of orders per second with trades, 38,382,741 rows. Windows are shuffled in time and prices are normalized to 1 at the start of each window. |
| **Raw to clean** | The Kaggle files go in `data/raw/` (or `$OPTIVER_DATA`). The checks (duplicated rows, crossed or locked quotes, inverted or equal levels, non-positive sizes or prices, missing values) flag no row, so `data/clean/` is the raw data typed and sorted, one file per stock, plus `windows.parquet` (stock_id, time_id, target, fold). |
| **Target** | $y$ = realized volatility of the next 600 seconds: $\big(\sum_t r_t^2\big)^{1/2}$, $r_t$ = log returns of $\text{WAP}_1=\frac{P^b_1S^a_1+P^a_1S^b_1}{S^b_1+S^a_1}$. Right-skewed (skewness 2.72; 0.21 in logs). |
| **Metric** | $\text{RMSPE}=\big(\frac1n\sum_i((y_i-\hat y_i)/y_i)^2\big)^{1/2}$, a weighted least squares loss with $w_i=1/y_i^2$: the calmest 10% of windows carry 45.9% of the weight. We also report QLIKE, $y^2/\hat y^2-\log(y^2/\hat y^2)-1$, which ranks forecasts correctly under a noisy volatility proxy (Patton, 2011). |

## Features

Every feature is computed from one window ([`src/features.py`](src/features.py); notebooks [`features/A`](features/A/A.ipynb), [`features/B`](features/B/B.ipynb), [`features/C`](features/C/C.ipynb)). Names are `{family}_{feature}_{h}`, with $h\in\{600,300,150\}$ the last $h$ seconds of the window (seconds $\ge 600-h$).

**Prices and returns.** $\text{WAP}_2$ is the same formula on level 2, and $\text{WAP}^*=\frac{D_1\text{WAP}_1+D_2\text{WAP}_2}{D_1+D_2}$ with $D_k=S^b_k+S^a_k$. Returns are log differences between consecutive book rows of the window (event time); a return belongs to horizon $h$ if its end row has second $\ge 600-h$.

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
| | `sgn` | $\lvert\sum\text{sign}\cdot\text{size}\rvert/\sum\text{size}$, Lee–Ready signs (0 without trades) |

- **Direction-free magnitudes:** imbalances and signed volume enter as absolute values, because volatility does not depend on direction.
- **Model scale:** logs of the `vol_` features (floored at $10^{-5}$), of spread and gap; logs of depth and trade volume, centered per stock with training means; $\log(1+x)$ of `trade_n` and `trade_size`; imbalances and `sgn` raw.
- **Set C** ([`src/cross.py`](src/cross.py)) is fitted per fold on the training windows only and never reads a target. On the matrix of standardized $\log\text{RV}^{(600)}$ (training windows × stocks): market means `mkt_rv_h`, `mkt_rvs_h`; hierarchical clusters of stocks (average linkage on $1-\rho$, $K$ by silhouette) and the leave-one-out cluster mean `mkt_clu_rv_h`; PCA scores `mkt_pc1..k` ($k$ = smallest with 90% of the variance, at most 10) and loadings `stock_load1`, `stock_load2`; the 10 nearest training windows in market state, whose **features** (this stock's log RV) are averaged into `mkt_nn_rv_600`, `mkt_nn_rv_150`, with `mkt_nn_dist`.

| Group | Features | | Information set | Groups |
|:--|:--|:-:|:--|:--|
| `A` | `vol_rv_*` | | **A** | A + stock level |
| `vol_other` | `vol_bv_*`, `vol_rq_*` | | **B** | A + vol_other + book_L1 + L2 + trade |
| `book_L1` | spread, depth1, imb1 | | **C** | B + mkt + stock |
| `L2` | `vol_rvs_*`, depth12, imb12, gap | | | |
| `trade` | all `trade_*` | | | |
| `mkt`, `stock` | set C | | | |

**Stock level, in every set.** Linear models get stock fixed effects (an unpenalized intercept per stock, by within-stock demeaning on the training rows); these absorb `stock_load1`, `stock_load2`, which are constant per stock. Every other model gets `stock_rvbar`, the stock's mean $\log y$ on its training rows.

## Protocol

| | |
|:--|:--|
| **Split** | The 3,830 time_ids are permuted with seed `20261203`: the first 20% (766) are the test set, the rest are dealt round-robin into folds 0–4 (612–613 time_ids each). All stocks of a window are on the same side. sha256 in [`results/split_sha256.txt`](results/split_sha256.txt). |
| **Cross-validation** | 5-fold, grouped by time_id, on the 3,064 non-test windows (343,146 rows). Windows are shuffled in time, so held-out windows are unseen market states, not later dates ([`evaluation/robustness`](evaluation/robustness/robustness.ipynb) checks contiguous blocks instead). |
| **Inner fold** | For outer fold $k$, fold $(k+1)\bmod 5$ inside the training rows. It early-stops flexible models, chooses penalties and tree depth, and estimates $s^2$. |
| **Refit** | Flexible models are refit on all 4 training folds with $\text{round}(1.2\times\text{best iteration})$ rounds or epochs. Linear models train on the same 4 folds. |
| **Log models** | Fit $\log y$ with squared error; $\mu$ is the forecast of $\log y$. RMSPE forecast $e^{\mu-1.5s^2}$, QLIKE forecast $e^{\mu+s^2}$: the optima of each loss if $\log y\mid x\sim N(\mu,s^2)$ ([derivation](models/har/log_backtransform/har_log_backtransform.ipynb)). $s^2$ is per stock and cross-fitted: the mean squared log residual on the inner fold (random forest: out-of-bag). |
| **Scores and tests** | RMSPE and QLIKE pooled over all out-of-fold rows. Diebold–Mariano tests on loss differentials averaged per time_id, $t$ across time_ids. Model confidence set (Hansen, Lunde and Nason, 2011), 90%, 5,000 bootstrap replications on per-time_id losses. |
| **Test set** | **Scored once, after the freeze.** The 45 cells and the final-fit rules were tagged (`freeze-v1`, [`results/freeze.json`](results/freeze.json)) and checked by an independent session before the test set was opened. Every cell is then refitted on all 3,064 CV windows and scored on the 766 test windows (85,786 rows); nothing is refitted after ([`evaluation/test`](evaluation/test/test.ipynb)). |

## How to read this repo

```
OptiverRVP/
├── data/data.ipynb                 raw to clean, a walkthrough of one window, target, split
├── features/{A,B,C}/               one notebook per information set; C holds the unsupervised tools and the ablation
├── models/                         one folder and one notebook per model (17)
│   ├── naive/  har/{levels,log_backtransform,fe}/  ols/  wls/
│   ├── regularization/{ridge,lasso,elastic_net,group_lasso}/
│   ├── trees/{decision_tree,random_forest,xgboost,lightgbm,catboost}/
│   └── neural/{mlp,gru}/
├── evaluation/
│   ├── comparison/                 the whole grid: where the gain over HAR comes from, which family wins on which set
│   ├── training_size/              learning curves on C: when regularization and flexibility pay
│   ├── tuning/                     grid, random and Bayesian search for the boosters and the MLP
│   ├── interpretability/           TreeSHAP and permutation importance
│   ├── robustness/                 recovered time order, blocked CV, neighbor exclusion, other splits
│   └── test/                       one look at the held-out 20%: test scores, DM, MCS, CV against test
├── src/                            all the code; notebooks only call it
│   ├── params.py  data.py  features.py  cross.py  models.py  nets.py  evaluation.py  stats.py  plots.py
├── results/                        every CSV summary, and figures/
└── assets/                         logos and README figures
```

**Every model notebook has the same 10 sections**, in this order: Imports · The model (definition and math) · Why it could work here · Data · Fit · Results (A, B, C, and C tuned where it exists, with DM $t$ against HAR, the previous set and OLS, and MCS membership) · Diagnostics · Cost · Why it wins or loses (the mechanism, with this notebook's numbers) · Submission (written only by the test task). Feature notebooks share their own nine sections and evaluation notebooks six (Question · Method · Run · Results · Takeaways after the imports). Notebooks are thin: heavy runs are launched from `python -m src.…` commands shown in each Fit or Run section, and the notebooks read the cached results.

## Models

| Model | Family | Sets | Notebook |
|:--|:--|:--|:--|
| Naive | benchmark | A | [`models/naive/naive.ipynb`](models/naive/naive.ipynb) |
| HAR | benchmark | A | [`models/har/levels/har_levels.ipynb`](models/har/levels/har_levels.ipynb) |
| HAR-log | benchmark | A | [`models/har/log_backtransform/har_log_backtransform.ipynb`](models/har/log_backtransform/har_log_backtransform.ipynb) |
| HAR-FE | benchmark | A | [`models/har/fe/har_fe.ipynb`](models/har/fe/har_fe.ipynb) |
| OLS | linear | A, B, C | [`models/ols/ols.ipynb`](models/ols/ols.ipynb) |
| WLS (levels) | linear | A, B, C | [`models/wls/wls.ipynb`](models/wls/wls.ipynb) |
| Ridge | linear | A, B, C | [`models/regularization/ridge/ridge.ipynb`](models/regularization/ridge/ridge.ipynb) |
| Lasso | linear | A, B, C | [`models/regularization/lasso/lasso.ipynb`](models/regularization/lasso/lasso.ipynb) |
| Elastic net | linear | A, B, C | [`models/regularization/elastic_net/elastic_net.ipynb`](models/regularization/elastic_net/elastic_net.ipynb) |
| Group lasso | linear | A, B, C | [`models/regularization/group_lasso/group_lasso.ipynb`](models/regularization/group_lasso/group_lasso.ipynb) |
| Decision tree | trees | A, B, C | [`models/trees/decision_tree/decision_tree.ipynb`](models/trees/decision_tree/decision_tree.ipynb) |
| Random forest | trees | A, B, C | [`models/trees/random_forest/random_forest.ipynb`](models/trees/random_forest/random_forest.ipynb) |
| XGBoost | trees | A, B, C + tuned on C | [`models/trees/xgboost/xgboost.ipynb`](models/trees/xgboost/xgboost.ipynb) |
| LightGBM | trees | A, B, C + tuned on C | [`models/trees/lightgbm/lightgbm.ipynb`](models/trees/lightgbm/lightgbm.ipynb) |
| CatBoost | trees | A, B, C + tuned on C | [`models/trees/catboost/catboost.ipynb`](models/trees/catboost/catboost.ipynb) |
| MLP | neural | A, B, C + tuned on C | [`models/neural/mlp/mlp.ipynb`](models/neural/mlp/mlp.ipynb) |
| GRU | neural | P (window paths) | [`models/neural/gru/gru.ipynb`](models/neural/gru/gru.ipynb) |

All learned models fit $\log y$ and use the back-transform above, except WLS, which fits $y$ with weights $1/y^2$ (the RMSPE loss in sample). Linear models: closed form or coordinate descent, penalties on the inner fold; group lasso by our own proximal gradient (FISTA, block soft-thresholding). Trees: library defaults from the first version, early stopping on the inner fold, then refit; tuned variants in [`evaluation/tuning`](evaluation/tuning/tuning.ipynb). MLP: 256-128-64, LayerNorm, SiLU, dropout 0.1, Adam with cosine decay, 3 seeds averaged, in its own process (torch). GRU: 2 layers of 64 units over the 120 five-second steps of the window (log returns of the two WAPs, spread, depth, imbalance, trade size and count), then a linear head with the stock level; Adam with a one-epoch warm-up and a cosine schedule to zero over 40 epochs, gradient clipping, the best epoch on the inner fold, 3 seeds averaged, untuned.

## Results

**Cross-validation**: 343,146 out-of-fold rows from 3,064 windows. Bold: best in the column. †: in the 90% model confidence set of the 41 cells with default settings; ‡: in the 90% model confidence set of all 45 cells, tuned ones included (the marks of the paper). Tuned rows: configuration chosen on folds 3 and 4 of a nested split, so their CV scores are mildly optimistic. Full tables: [`cv_scores.csv`](results/cv_scores.csv), [`dm_cv.csv`](results/dm_cv.csv), [`mcs_cv.csv`](results/mcs_cv.csv), [`shapley_cv.csv`](results/shapley_cv.csv), [`gru_cv.csv`](results/gru_cv.csv); notebook [`evaluation/comparison`](evaluation/comparison/comparison.ipynb).

<!-- cv-table -->
| Model | RMSPE A | RMSPE B | RMSPE C | RMSPE P | QLIKE A | QLIKE B | QLIKE C | QLIKE P |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [Naive](models/naive/naive.ipynb) | 0.3411 |  |  |  | 0.1827 |  |  |  |
| [HAR](models/har/levels/har_levels.ipynb) | 0.3331 |  |  |  | 0.1668 |  |  |  |
| [HAR-log](models/har/log_backtransform/har_log_backtransform.ipynb) | 0.2549 |  |  |  | 0.1537 |  |  |  |
| [HAR-FE](models/har/fe/har_fe.ipynb) | 0.2502 |  |  |  | 0.1479 |  |  |  |
| [OLS](models/ols/ols.ipynb) | 0.2502 | 0.2419 | 0.2246† |  | 0.1479 | 0.1358 | 0.1146 |  |
| [WLS (levels)](models/wls/wls.ipynb) | 0.2524 | 0.2426 | 0.2337 |  | 5.9196 | 1.1885 | 1.4833 |  |
| [Ridge](models/regularization/ridge/ridge.ipynb) | 0.2502 | 0.2419 | 0.2245† |  | 0.1479 | 0.1358 | 0.1147 |  |
| [Lasso](models/regularization/lasso/lasso.ipynb) | 0.2503 | 0.2420 | 0.2245† |  | 0.1477 | 0.1357 | 0.1148 |  |
| [Elastic net](models/regularization/elastic_net/elastic_net.ipynb) | 0.2503 | 0.2420 | 0.2245† |  | 0.1477 | 0.1357 | 0.1148 |  |
| [Group lasso](models/regularization/group_lasso/group_lasso.ipynb) | 0.2502 | 0.2419 | 0.2245† |  | 0.1479 | 0.1357 | 0.1147 |  |
| [Decision tree](models/trees/decision_tree/decision_tree.ipynb) | 0.2493 | 0.2499 | 0.2369 |  | 0.1442 | 0.1410 | 0.1267 |  |
| [Random forest](models/trees/random_forest/random_forest.ipynb) | 0.2471 | 0.2421 | 0.2268 |  | 0.1423 | 0.1335 | 0.1184 |  |
| [XGBoost](models/trees/xgboost/xgboost.ipynb) | 0.2465 | 0.2358 | 0.2250 |  | 0.1418 | 0.1246 | 0.1135 |  |
| [LightGBM](models/trees/lightgbm/lightgbm.ipynb) | 0.2461 | 0.2354 | 0.2243† |  | **0.1415** | 0.1242 | 0.1133 |  |
| [CatBoost](models/trees/catboost/catboost.ipynb) | **0.2459** | 0.2348 | 0.2232† |  | 0.1415 | **0.1237** | 0.1125 |  |
| [MLP](models/neural/mlp/mlp.ipynb) | 0.2461 | **0.2347** | 0.2229† |  | 0.1424 | 0.1241 | 0.1096† |  |
| [LightGBM, tuned](models/trees/lightgbm/lightgbm.ipynb) |  |  | 0.2239 |  |  |  | 0.1133 |  |
| [XGBoost, tuned](models/trees/xgboost/xgboost.ipynb) |  |  | 0.2226 |  |  |  | 0.1118 |  |
| [CatBoost, tuned](models/trees/catboost/catboost.ipynb) |  |  | 0.2221‡ |  |  |  | 0.1117 |  |
| [MLP, tuned](models/neural/mlp/mlp.ipynb) |  |  | **0.2204**‡ |  |  |  | **0.1086**‡ |  |
| [GRU](models/neural/gru/gru.ipynb) |  |  |  | 0.2392 |  |  |  | 0.1294 |
<!-- /cv-table -->

**Test set**: 85,786 rows from the 766 held-out windows, scored once after the freeze (tag `freeze-v1`, [`freeze.json`](results/freeze.json)). Every cell is refitted on all 3,064 CV windows under the frozen final-fit rules; nothing is refitted after. Bold, † and ‡ as above, from the confidence sets on test. Full tables: [`test_scores.csv`](results/test_scores.csv), [`test_dm.csv`](results/test_dm.csv), [`test_mcs.csv`](results/test_mcs.csv); notebook [`evaluation/test`](evaluation/test/test.ipynb).

<!-- test-table -->
| Model | RMSPE A | RMSPE B | RMSPE C | RMSPE P | QLIKE A | QLIKE B | QLIKE C | QLIKE P |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [Naive](models/naive/naive.ipynb) | 0.3422 |  |  |  | 0.1823 |  |  |  |
| [HAR](models/har/levels/har_levels.ipynb) | 0.3466 |  |  |  | 0.1581 |  |  |  |
| [HAR-log](models/har/log_backtransform/har_log_backtransform.ipynb) | 0.2583 |  |  |  | 0.1494 |  |  |  |
| [HAR-FE](models/har/fe/har_fe.ipynb) | 0.2541 |  |  |  | 0.1413 |  |  |  |
| [OLS](models/ols/ols.ipynb) | 0.2541 | 0.2441 | 0.2255 |  | 0.1413 | 0.1284 | 0.1064 |  |
| [WLS (levels)](models/wls/wls.ipynb) | 0.2529 | 0.2423 | 0.2323 |  | 2.7645 | 1.0339†‡ | 1.4625†‡ |  |
| [Ridge](models/regularization/ridge/ridge.ipynb) | 0.2541 | 0.2441 | 0.2255 |  | 0.1413 | 0.1283 | 0.1063 |  |
| [Lasso](models/regularization/lasso/lasso.ipynb) | 0.2541 | 0.2441 | 0.2255 |  | 0.1411 | 0.1283 | 0.1063 |  |
| [Elastic net](models/regularization/elastic_net/elastic_net.ipynb) | 0.2542 | 0.2441 | 0.2255 |  | 0.1411 | 0.1283 | 0.1063 |  |
| [Group lasso](models/regularization/group_lasso/group_lasso.ipynb) | 0.2541 | 0.2441 | 0.2255 |  | 0.1413 | 0.1283 | 0.1063 |  |
| [Decision tree](models/trees/decision_tree/decision_tree.ipynb) | 0.2516 | 0.2507 | 0.2379 |  | 0.1352 | 0.1312 | 0.1174 |  |
| [Random forest](models/trees/random_forest/random_forest.ipynb) | 0.2499 | 0.2451 | 0.2298 |  | 0.1336 | 0.1245 | 0.1086 |  |
| [XGBoost](models/trees/xgboost/xgboost.ipynb) | **0.2470** | 0.2374 | 0.2254 |  | 0.1333 | 0.1165 | 0.1050 |  |
| [LightGBM](models/trees/lightgbm/lightgbm.ipynb) | 0.2478 | 0.2398 | 0.2210†‡ |  | **0.1329** | 0.1160 | 0.1044 |  |
| [CatBoost](models/trees/catboost/catboost.ipynb) | 0.2476 | 0.2362 | 0.2225‡ |  | 0.1333 | 0.1156 | 0.1052 |  |
| [MLP](models/neural/mlp/mlp.ipynb) | 0.2480 | **0.2359** | 0.2212† |  | 0.1340 | **0.1150** | 0.0986†‡ |  |
| [LightGBM, tuned](models/trees/lightgbm/lightgbm.ipynb) |  |  | 0.2211‡ |  |  |  | 0.1040 |  |
| [XGBoost, tuned](models/trees/xgboost/xgboost.ipynb) |  |  | 0.2208‡ |  |  |  | 0.1035 |  |
| [CatBoost, tuned](models/trees/catboost/catboost.ipynb) |  |  | 0.2223‡ |  |  |  | 0.1049 |  |
| [MLP, tuned](models/neural/mlp/mlp.ipynb) |  |  | **0.2193**‡ |  |  |  | **0.0981**‡ |  |
| [GRU](models/neural/gru/gru.ipynb) |  |  |  | 0.2406 |  |  |  | 0.1209 |
<!-- /test-table -->

<p align="center"><img src="assets/comparison_gain_path.png" width="80%" alt="RMSPE from HAR to the best model, one step at a time"></p>

### Key findings

**Where the gain over HAR comes from** ([`comparison`](evaluation/comparison/comparison.ipynb)). From HAR in levels (0.3331) to the best cell, the tuned MLP on C (0.2204), one step at a time on RMSPE:

| Step | Model, set | RMSPE | Share of the gain | DM $t$ vs previous step |
|:--|:--|--:|--:|--:|
| HAR in levels | HAR, A | 0.3331 |  |  |
| + logs and back-transform | HAR-log, A | 0.2549 | 69.38% | −25.41 |
| + stock level | HAR-FE, A | 0.2502 | 4.22% | −14.57 |
| + book and trades (B) | OLS, B | 0.2419 | 7.35% | −11.86 |
| + cross-section (C) | OLS, C | 0.2246 | 15.40% | −19.94 |
| + flexible model | MLP, C | 0.2229 | 1.48% | −1.18 |
| + tuning | MLP, tuned, C | 0.2204 | 2.18% | −4.84 |

- **Most of it is the loss, not the data or the model.** Fitting logs and forecasting with $e^{\mu-1.5s^2}$ is 69.38% of the gain. The order book and trades (B) add 7.35%, the cross-section (C) 15.40%; the flexible model 1.48% (not significant) and tuning 2.18%.
- **Information beats flexibility.** In the Shapley split of the gain from OLS on A to a flexible model on C, information is 89.48% (CatBoost, MLP) to 98.18% (random forest) of the RMSPE gain.
- **Which family wins on which set.** On A and B the boosters and the MLP beat OLS clearly (B: MLP −3.00%, DM $t$ −9.36; CatBoost −2.95%, $t$ −5.06). On C the best gaps are −0.74% (MLP, $t$ −1.18) and −0.61% (CatBoost, $t$ −1.24): set C supplies linearly most of what the trees found by themselves on A and B. Penalties never move a linear model more than 0.04% from OLS. On QLIKE the MLP keeps a clear edge on C (−4.37%, $t$ −5.71) and is alone in the 90% QLIKE confidence set of the untuned grid.
- **A GRU on the raw window path does not replace the hand-made features** ([`gru`](models/neural/gru/gru.ipynb)). Reading each window as a sequence of five-second steps, with no cross-section, it scores 0.2392 RMSPE: 1.14% better than OLS on B ($t$ −2.97) and 1.91% worse than the MLP on B ($t$ 7.52), and it is outside the confidence set on both metrics. Retrained with a full schedule down to a learning rate of zero, gradient clipping and three seeds, it scores as the first, under-trained run did (0.2392 RMSPE, DM $t$ −0.54): training longer is not what it lacks.
- **Tuning helps a little, and mostly through the learning rate** ([`tuning`](evaluation/tuning/tuning.ipynb)). Grid, random and TPE search (40 trials each; random search with 20 trials for the MLP) on a nested split improve fold-4 RMSPE by 0.72% to 1.86%, and no method wins for every model; the step size carries 0.524 to 0.831 of the objective's variance (fANOVA) for the boosters. In the 5-fold CV the tuned XGBoost (0.2226, DM $t$ −5.96 against its default), MLP (0.2204, −4.84) and CatBoost (0.2221, −2.67) improve, LightGBM not significantly (0.2239, −0.73). The tuned MLP and CatBoost are the only cells left in the 90% RMSPE confidence set. These scores are mildly optimistic: folds 3 and 4 chose the configurations.

<p align="center"><img src="assets/comparison_value_of_information.png" width="90%" alt="RMSPE and QLIKE of each model on sets A, B and C"></p>

**The test set, scored once** ([`test`](evaluation/test/test.ipynb)). The 766 held-out windows, after the freeze.

- **The value of information holds.** From HAR in levels (0.3466) to the tuned MLP on C (0.2193) RMSPE falls by 36.73% (33.83% on CV). Each information step is significant again, with shares close to CV's: logs and the back-transform 69.36% (DM $t$ −7.64), the stock level 3.33% (−6.63), the book and trades 7.86% (−6.80), the cross-section 14.61% (−11.96).
- **The flexible step is larger than on CV.** The MLP over OLS on C is 3.36% of the gain ($t$ −2.99, against −1.18 on CV), and OLS on C leaves the 90% RMSPE confidence set of the untuned cells, which keeps LightGBM and the MLP on C. On QLIKE the MLP stays on top (0.0986; tuned 0.0981). With 766 windows the order of the top cells is noisy, so this confirms the direction CV pointed to, not a ranking.
- **CV ranks the cells as the test does.** Spearman 0.986 on RMSPE and 0.994 on QLIKE over the 45 cells; test RMSPE is within −1.46% to 4.04% of CV (median 0.60%). Of the tuned variants only XGBoost (−2.03% against its default, $t$ −3.58) and the MLP (−0.85%, $t$ −3.68) keep a significant gain. WLS on B and C stays in the QLIKE confidence set with a mean QLIKE above 1 because 8 windows carry 80.71% and 87.58% of its loss, too few for the test to reject it.

**Set C, tool by tool** ([`features/C`](features/C/C.ipynb)). Added to B one at a time (OLS RMSPE, DM $t$ against B): market means 0.2345 ($t$ −10.71), clusters 0.2354 (−11.48), PCA 0.2332 (−13.41), nearest neighbors 0.2292 (−20.38), all of them 0.2246. Beyond the market means, clusters add nothing and PCA little: one market factor explains 81.4% of the variance (PC1 is the market mean, correlation 1.0000), PCs 2–10 are uncorrelated with the target, and the silhouette picks $K=3$ with one cluster of 109 stocks. The neighbors' features carry what is left.

**When regularization and flexibility pay** ([`training_size`](evaluation/training_size/training_size.ipynb)). Learning curves on C with 0.5% to 100% of each fold's training windows (penalties, early stopping and $s^2$ chosen inside the subsample, scored on the full validation fold).

- **Penalties help only where OLS breaks down.** With 12 and 24 training time_ids per fold OLS falls apart (RMSPE 0.4173 and 0.7530) and ridge scores 0.2809 and 0.2673; at 48 ridge and the elastic net still beat OLS (DM $t$ −3.12, −3.30). At 124 the penalized models are worse than OLS ($t$ 4.15 to 5.21), and from 244 on they tie it.
- **Flexible models need all the data.** LightGBM is worse than OLS at every size from 48 to 1,224 time_ids and ties it only at full size (0.2243 against 0.2246). The MLP crosses OLS last: it ties at 1,224 and is the best at full size on RMSPE (0.2229), and on QLIKE it is better from 1,224 on ($t$ −2.22, then −5.71).
- **The flexible curves are still falling.** From 1,224 to 2,451 time_ids OLS moves from 0.2252 to 0.2246, LightGBM from 0.2267 to 0.2243 and the MLP from 0.2289 to 0.2229: the linear model has converged, the flexible ones are limited by the number of windows.

<p align="center"><img src="assets/training_size_curves.png" width="85%" alt="Learning curves on set C"></p>

**What the flexible models learn** ([`interpretability`](evaluation/interpretability/interpretability.ipynb)). TreeSHAP on LightGBM and CatBoost, permutation importance by group for OLS, LightGBM and the MLP.

- **The trees rediscover HAR.** On B the largest mean |SHAP| of both boosters is log RV(600) (0.238 LightGBM, 0.1906 CatBoost). On C the neighbors' log RV(600) moves to the top (0.186, 0.1296), just ahead of the stock's own (0.1685, 0.1162), and the market group takes the largest share of the attribution (0.4005, 0.3779) ahead of A (0.3464, 0.3046).
- **The response to RV is flatter than the linear one and saturates.** The local SHAP slope of log RV(600) on C is 0.2583 in the lower half and 0.2330 in the upper half for LightGBM, against 0.4830 for OLS on C and 0.5806 for HAR-FE: the neighbors take part of the effect, and the response flattens in volatile windows.
- **Same scale for three families.** Permuting a group on C, OLS loses most without A (RMSPE +0.2722), LightGBM and the MLP without the market (+0.2783, +0.2583). The MLP uses the book, level 2 and trades about three times as much as LightGBM (+0.0649, +0.0496, +0.0479 against +0.0229, +0.0150, +0.0145).
- **Interactions.** Off-diagonal SHAP interaction values carry 0.4817 (LightGBM) and 0.4488 (CatBoost) of the absolute attribution on C, mostly between readings of the same volatility level (own and neighbors' RV): the trees average noisy readings of one level, which a linear model does by adding them.

<p align="center"><img src="assets/interpretability_shap_groups.png" width="80%" alt="Mean absolute SHAP by feature group"></p>

**Robustness to time, splits and seeds** ([`robustness`](evaluation/robustness/robustness.ipynb)). The windows are shuffled in time, but the order can be recovered from the price levels (real price $=0.01/\delta$, with $\delta$ the smallest price step in the normalized window, then a 1-D spectral embedding of standardized log prices across stocks). Along it consecutive windows are 0.7627 apart, against 13.5679 for random orders, and the market RV has autocorrelation 0.5599 at lag 1.

- **Blocked folds are harder, the gains over HAR hold.** On 5 contiguous blocks of the recovered order (10 windows purged at each boundary) every model is worse (HAR 0.3331 → 0.3404, OLS C 0.2246 → 0.2432, MLP C 0.2229 → 0.2437), every cell still beats HAR (DM $t$ between −30.02 and −24.95) and the ranking is broadly the same (Spearman 0.850 on RMSPE, 0.983 on QLIKE over the 9 distinct cells).
- **The top changes.** With blocked folds OLS on C is the best RMSPE cell; LightGBM and CatBoost on C are significantly worse than OLS ($t$ 4.04, 3.12) and set C no longer helps LightGBM over B ($t$ 0.23). Part of what the boosters take from set C under random folds is specific to the period they were trained on.
- **The neighbors are market states, not calendar neighbors.** Excluding neighbors within $h$ = 200 positions of the recovered order keeps 65.21% of OLS's gain from B to C and 73.04% of LightGBM's.
- **Other splits move the top, not the ladder.** On 5 more random partitions of the CV windows the steps HAR → OLS on A → B → C keep DM $t$ between −26.69 and −11.11, and a 766-window subset (the size of the test set) finds each of them significant in at least 99.72% of draws. On C no flexible model (LightGBM, CatBoost, a 1-seed MLP) beats OLS significantly on RMSPE in any partition, the first place changes, and a 766-window subset gets the sign of these gaps right in only 62.65% to 72.83% of draws: the test set can confirm the value of the information, not the ranking of the top cells.
- **Seeds of the boosters.** Rerun with two more seeds on C, the boosters' RMSPE moves by 0.0002 to 0.0013 (the default LightGBM most, the random forest not at all). Averaging three seeds helps every booster: on RMSPE the averaged CatBoost then ties the MLP on C ($t$ −0.01) and the averaged tuned XGBoost and CatBoost edge past it, not significantly ($t$ 0.50, 0.95), so part of the MLP's RMSPE lead in the grid is its own three seeds. On QLIKE the MLP still beats every average.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m ipykernel install --user --name optiverrvp            # the notebooks' kernel
ln -s /path/to/kaggle/files/* data/raw/                         # or export OPTIVER_DATA=/path/to/kaggle/files

python -c "from src import data; data.build_clean()"            # data/clean/
python -c "from src import features; features.build_features()" # cache/features.parquet
python -m src.models naive har har_log har_fe --sets A
python -m src.models ols wls ridge lasso enet glasso tree rf xgb lgb cat --sets A B C
OMP_NUM_THREADS=8 python -m src.nets mlp --sets C B A           # separate process: torch never shares one with the boosters
python -c "from src import features; features.build_paths()"   # cache/seq/: 5-second window paths for the GRU
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m src.nets gru_job <fold> <seed> mps   # 5 folds x 3 seeds, on the Apple GPU or cpu
python -m src.nets gru_combine                                  # cache/oof/gru__P.parquet (or all jobs in one process: python -m src.nets gru --sets P)
python -c "from src import stats; stats.write_cv_results(); stats.write_gru_results()"   # results/*_cv.csv

python -m src.evaluation tune lgb xgb cat                       # evaluation/tuning
OMP_NUM_THREADS=8 python -m src.nets tune
python -m src.models lgb_tuned xgb_tuned cat_tuned --sets C
OMP_NUM_THREADS=8 python -m src.nets mlp_tuned --sets C

# the test set, once, after the freeze (tag freeze-v1, then TEST_OPEN = True in src/params.py): evaluation/test
python -c "from src import evaluation, features; evaluation.final_setc(); features.build_paths(split='test')"
OMP_NUM_THREADS=8 python -m src.nets test --device mps           # MLP, tuned MLP, GRU
python -m src.evaluation test                                    # the other cells; results/test_*.csv

jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=optiverrvp \
    data/*.ipynb features/*/*.ipynb models/**/*.ipynb evaluation/*/*.ipynb
```

Set C is built per fold on first use and cached in `cache/setc/`. Every model run is cached in `cache/oof/<model>__<set>.parquet` (stock_id, time_id, fold, y, mu, s2, yhat_rmspe, yhat_qlike) with its fitted models in `cache/models/`; the notebooks read those files and fit only what is missing. The evaluation notebooks' Run sections list their own commands (training size, SHAP, permutation importance, blocked CV, other splits).

## Changes from the first version

This repository rebuilds [beat-the-har](https://github.com/Romain-Alm/beat-the-har) by Romain Almeida from scratch, following the proposal where the two differ. On the first version's split (seed 230) and with its fold-mean score, this code reproduces the first version's benchmarks to 4 decimals: naive 0.3426 / 0.1801, HAR in levels 0.3379 / 0.1645, log HAR 0.2593 (RMSPE / QLIKE). The intentional differences:

| Change | First version | Now |
|:--|:--|:--|
| Nearest neighbors | averaged the neighbors' **targets** (close-in-time realized volatility) | average the neighbors' **features**, as in the proposal; no target enters set C |
| Set C choices | method, $K$, number of PCs and neighbors chosen by CV RMSPE on the reported folds | chosen without targets: silhouette, 90% variance, $K=10$ neighbors fixed; each tool ablated |
| Flexible models in CV | trained on 3 folds, no refit (linear models on 4) | early stopping on the inner fold, then refit on all 4 folds |
| $s^2$ | in-sample for linear models, inner fold for the others | cross-fitted on the inner fold for every family |
| Linear family | OLS and WLS | adds ridge, lasso, elastic net and group lasso |
| Trees | random forest, XGBoost, CatBoost on one set | adds a decision tree and LightGBM; all on A, B and C |
| Sequence model | GRU on 10-second bins (60 steps × 5 channels), folds 0 and 1 only | GRU on 5-second bins (120 steps × 7 channels), all 5 folds, best inner epoch and refit like the MLP, 3 seeds |
| Tuning | none | grid, random and TPE search on a nested split, then 5-fold CV of the best configuration |
| Level 2 of the book | inside the book features | its own group (`L2`, incl. RV on $\text{WAP}^*$), tested on its own |
| Realized measures | quarticity on the 1-s grid, bipower in event time | all in event time; trade signs (Lee–Ready) and direction-free magnitudes |
| Split | seed 230 | seed 20261203; the test set scored once, after the freeze |
| Scores | mean of fold RMSPEs | RMSPE pooled over all out-of-fold rows, with DM tests and the MCS |
| Benchmark | log HAR with fixed effects called "HAR" | HAR = the proposal's HAR in levels; HAR-log and HAR-FE named separately |
| Evaluation | CV scores | adds training-size curves, SHAP and permutation importance, blocked CV on a recovered time order, stability across 6 partitions |

The December 3 version of this repository had the same models and numbers (every CV cell is reproduced exactly) in eight numbered notebooks. It is now one folder per model with a common template, plus the decision tree, the GRU, the ablation of set C, tuning, training size, interpretability and robustness.

## References

- Akiba, T., Sano, S., Yanase, T., Ohta, T. and Koyama, M. (2019). Optuna: a next-generation hyperparameter optimization framework. *KDD*.
- Audrino, F. and Chassot, J. (2024). HARd to beat: the overlooked impact of rolling windows in the era of machine learning. arXiv.
- Bergstra, J., Bardenet, R., Bengio, Y. and Kégl, B. (2011). Algorithms for hyper-parameter optimization. *NeurIPS*.
- Bergstra, J. and Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR* 13.
- Breiman, L. (2001). Random forests. *Machine Learning* 45(1).
- Breiman, L., Friedman, J., Olshen, R. and Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.
- Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD*.
- Christensen, K., Siggaard, M. and Veliyev, B. (2023). A machine learning approach to volatility forecasting. *Journal of Financial Econometrics* 21(5).
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics* 7(2).
- Diebold, F. and Mariano, R. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics* 13(3).
- Hansen, P., Lunde, A. and Nason, J. (2011). The model confidence set. *Econometrica* 79(2).
- Hutter, F., Hoos, H. and Leyton-Brown, K. (2014). An efficient approach for assessing hyperparameter importance. *ICML*.
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*.
- Kingma, D. and Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR*.
- Lee, C. and Ready, M. (1991). Inferring trade direction from intraday data. *Journal of Finance* 46(2).
- Lundberg, S. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Optiver (2021). [Optiver Realized Volatility Prediction](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/overview). Kaggle competition.
- Patton, A. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics* 160(1).
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. and Gulin, A. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *JRSS B* 58(1).
- von Luxburg, U. (2007). A tutorial on spectral clustering. *Statistics and Computing* 17(4).
- Yuan, M. and Lin, Y. (2006). Model selection and estimation in regression with grouped variables. *JRSS B* 68(1).
- Zhang, C., Zhang, Y., Cucuringu, M. and Qian, Z. (2024). Volatility forecasting with machine learning and intraday commonality. *Journal of Financial Econometrics* 22(2).
- Zou, H. and Hastie, T. (2005). Regularization and variable selection via the elastic net. *JRSS B* 67(2).
