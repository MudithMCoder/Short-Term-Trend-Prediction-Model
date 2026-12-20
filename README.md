# BTC/USD Short-Term Trend Prediction with Meta-Learning

This project applies Chang et al., *Short-Term Stock Price-Trend Prediction Using Meta-Learning*, to one year of
daily BTC-USD data. It labels each day with one of four trend classes and trains a small 1-D CNN (FCN) with full
second-order MAML. It then fine-tunes the network month by month in walk-forward order and saves every model.
`main.py` loads the saved models and backtests a long-only trading rule with
[backtesting.py](https://kernc.github.io/backtesting.py/).

The goal is a correct, leakage-free pipeline with clear reasoning, not the highest accuracy. Every number below
comes from a file in [`results/`](results/).

![Out-of-sample equity curves](results/figures/phase9_equity.png)

---

## Contents

- [Quick start](#quick-start)
- [Method](#method)
- [Timeline and leakage control](#timeline-and-leakage-control)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Reproducibility](#reproducibility)
- [Deviations from the paper](#deviations-from-the-paper)
- [Limitations](#limitations)

---

## Quick start

Requires Python 3.14. CPU only (no GPU needed).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact pins; torch comes from the CPU wheel index

pytest -q                          # 87 tests: labels, leakage, shapes, MAML gradients, backtest timing

# One backtest: headline variant, seed 0, out-of-sample period, primary rule
python main.py --variant UNI-CNN --seed 0 --period oos --rule rise_hold

# Every run, benchmark, table and figure of the backtest phase
python main.py --all
```

`main.py` options:

| flag | choices | default |
|---|---|---|
| `--variant` | `IND-CNN`, `META-IND-CNN`, `UNI-CNN`, `META-UNI-CNN` | `UNI-CNN` (headline) |
| `--seed` | `0`, `1`, `2` | `0` |
| `--period` | `oos` (May-Nov 2026), `full` (Dec 2025-Nov 2026) | `oos` |
| `--rule` | `rise_hold` (primary), `rise_any` (sensitivity) | `rise_hold` |
| `--all` | run everything and write `results/backtest_*` and `results/figures/phase9_equity.png` | off |

Example output of the single run above:

```
UNI-CNN seed 0, period oos, rule rise_hold
                                 model  buy_and_hold
return_pct                       3.556       -23.923
sharpe                           0.434        -1.492
max_drawdown_pct                -8.152       -32.105
n_trades                         5.000         1.000
exposure_pct                    15.421        99.065
equity_final_usd             10355.631      7607.701
```

The full pipeline (data, labels, meta-training, fine-tuning and evaluation) is in [`model.ipynb`](model.ipynb),
in numbered phases 1-8. It passes *Restart & Run All*. With `retrain: false` in [`config.yaml`](config.yaml),
it loads the saved models and does not re-run the ~1h45m meta-training search.

`main.py` runs from a fresh clone. It needs only the cached raw CSV, `models/scaler.joblib`,
`models/manifest.json` and the `.pt` files, and all of these are committed.

---

## Method

### Data
- Yahoo Finance `BTC-USD`, daily. Official year **2025-12-01 to 2026-11-30** (365 rows), plus 60 warm-up days
  (2025-10-02 to 2025-11-30) used only as indicator history.
- Downloaded once and cached in [`data/raw/`](data/raw/), with the download time and yfinance version in a
  `.meta.json` file. Every later run reads the cache.
- Raw checks: sorted, no duplicate dates, gap-free daily calendar, OHLC consistency, positive prices, forward-fill
  only.

### Features: OHLC + 5 technical indicators (paper Table II)
Indicators are written in plain pandas in [`src/indicators.py`](src/indicators.py) and use past data only. One
indicator comes from each Table II family:

| family | indicator |
|---|---|
| volatility | ATR14 (Wilder smoothing) |
| trend | EMA20 |
| momentum | MACD line (EMA12 - EMA26) |
| rate of change | ROC10 |
| oscillator | Williams %R 14 |

The choice is backed by a Spearman correlation heatmap of all 11 Table II indicators on meta-training rows
([`results/indicator_corr.csv`](results/indicator_corr.csv)). Most dropped indicators are covered by a kept one
(|rho| >= 0.7). Examples: CCI vs WILLR 0.91, MA10 vs EMA20 0.86, MOM12 vs ROC10 0.83.

![Indicator correlation](results/figures/phase2d_corr.png)

Model input = 9 features per day: Open, High, Low, Close, ATR, EMA20, MACD, ROC10, WILLR. In each 14-day window,
the USD-valued columns are divided by the window's last close, so BTC's price level does not leak into the input.
A `RobustScaler` is then fitted on meta-training rows only and clipped to [-5, 5].

### Labels: slope detection (paper section III-A, Table I), K = 3
For day *d*: `B` = mean of the last K closes, `F` = mean of the next K closes, `delta = F - B`. `mu` and `sigma`
are the mean and standard deviation of those 2K closes.

| id | class | rule |
|---|---|---|
| 0 | `fall_plus` | `C[d] < mu - sigma` and `delta < 0` |
| 1 | `fall` | other `delta < 0` |
| 2 | `rise` | other `delta > 0` |
| 3 | `rise_plus` | `C[d] > mu + sigma` and `delta > 0` |

[`src/labels.py`](src/labels.py) is the only module that looks forward in time. K was checked with
label-quality diagnostics for K in {2, 3, 4, 5} (class balance, flip rate, forward move vs round-trip cost).

### Model: FCN (Wang et al., 2017 layout, scaled down)
`3 x [Conv1d -> BatchNorm1d -> ReLU] -> global average pooling -> dropout -> Linear(4)`.
Chosen architecture: filters 32/64/32, kernels 5/3/3, dropout 0.2, **14,116 parameters**.

### Meta-training: full second-order MAML (paper Algorithm 1, eq. 2-4)
- Tasks are rolling time slices of BTC: 30-day support, 3-day gap, 7-day query, stride 5 days.
- Each outer step samples 8 tasks. The inner loop runs plain SGD steps on the support set through
  `torch.func.functional_call` with `create_graph=True`, so the meta-gradient includes the second-order terms.
  Outer optimiser: Adam + CosineAnnealingLR.
- A finite-difference test in [`tests/test_meta.py`](tests/test_meta.py) checks the meta-gradient. The test also
  shows that this gradient differs from the first-order one.
- Hyperparameters were searched on meta-validation tasks only, in two stages: 8 architectures, then alpha x
  inner steps. Chosen: alpha = 1e-4 (the paper's value), 1 inner step, beta = 1e-4.

### Meta-testing and baselines (paper Algorithms 2-3)
Every test month starts from the meta-learned weights phi (META) or from random weights (baseline). The model is
fine-tuned on past data only and then predicts that month.

| variant | init | fine-tune data |
|---|---|---|
| `IND-CNN` | random | most recent 90 days |
| `META-IND-CNN` | MAML phi | most recent 90 days |
| `UNI-CNN` | random | all labelled history |
| `META-UNI-CNN` | MAML phi | all labelled history |

In the paper, "individual" vs "universal" means one stock vs all stocks. With a single asset, it becomes the
recent window vs all history. 4 variants x 3 seeds x 7 months = **84 saved models**, listed in
[`models/manifest.json`](models/manifest.json).

---

## Timeline and leakage control

![Timeline](results/figures/phase4_timeline.png)

| period | dates | use |
|---|---|---|
| warm-up | 2025-10-02 .. 2025-11-30 | indicator history only, never a target |
| meta-training region | 2025-12-01 .. 2026-04-30 | MAML tasks, scaler fit, hyperparameter search |
| mock month | 2026-04 | choose epochs, window and headline variant |
| test months | 2026-05 .. 2026-11 | touched once, after every choice was frozen in `config.yaml` |

Leakage controls, most of them asserted in [`tests/test_leakage.py`](tests/test_leakage.py):
- **K-day gap at every boundary.** A label at day *d* uses closes up to *d+K*. So a training set before an
  evaluation set starting at *T* only holds targets `d <= T - 1 - K`. This applies to support/query,
  training/validation, fine-tune/test and the mock month.
- **Truncation test.** Features computed on data cut at date *t* equal the full-data features at *t*.
- **Fitted on training rows only.** The scaler and class weights never see evaluation rows.
- **Run A / Run B.** Run A uses targets up to Mar 28 and drives the hyperparameter search and mock-month choices.
  Run B is the final phi and uses all region tasks. This keeps the mock month clean.
- **Purge before meta-validation.** Training tasks that overlap the meta-validation query days are dropped.
- **Backtest timing.** The signal at day *d*'s close fills at the *d+1* open (`trade_on_close=False`). A test
  asserts this.

---

## Results

### Classification, test months May-Nov 2026 (mean ± std over seeds 0, 1, 2)

From [`results/metrics.md`](results/metrics.md). Macro-F1 is the primary metric.

| variant | accuracy | macro-F1 | balanced acc. | weighted F1 | 2-level acc. |
|---|---|---|---|---|---|
| IND-CNN | 0.393 ± 0.029 | 0.261 ± 0.019 | 0.302 ± 0.015 | 0.408 ± 0.028 | 0.562 ± 0.016 |
| META-IND-CNN | 0.428 ± 0.004 | 0.271 ± 0.015 | 0.287 ± 0.014 | 0.425 ± 0.023 | 0.561 ± 0.012 |
| UNI-CNN (headline) | 0.409 ± 0.018 | 0.274 ± 0.001 | 0.353 ± 0.011 | 0.405 ± 0.019 | 0.602 ± 0.008 |
| META-UNI-CNN | 0.453 ± 0.012 | 0.289 ± 0.005 | 0.347 ± 0.013 | 0.434 ± 0.007 | 0.616 ± 0.015 |
| *floor: majority class* | *0.498* | *0.206* | | | *0.550* |
| *floor: always fall* | *0.550* | *0.177* | | | *0.602* |

Notes:
- The headline variant (UNI-CNN) was picked on the April mock month, before any test month was touched.
- Paired day-bootstrap 95% CIs (2000 resamples, [`results/meta_vs_baseline.csv`](results/meta_vs_baseline.csv)):
  META beats its baseline on **accuracy** (UNI +0.044, CI [0.022, 0.068]; IND +0.035, CI [0.002, 0.066]). The
  **macro-F1** difference is not significant for either pair.
- Every variant beats the trivial floors on macro-F1. No variant beats them on plain accuracy, because 55% of test
  days are labelled `fall` (60% are fall-type).

![Confusion matrices](results/figures/phase8_confusion.png)

### Backtest (`main.py`, backtesting.py 0.6.6)

Setup:
- The rule, periods, costs and benchmarks were frozen before any backtest ran.
- Costs: 0.1% commission per fill, 10,000 USD cash, no leverage, fractional BTC sizing (`FractionalBacktest`).
- Primary rule **`rise_hold`** (long-only):
  - Buy on `rise`.
  - Sell on `rise_plus`, or on the 2nd consecutive fall-type prediction.

**Out-of-sample, 2026-05-01 .. 2026-11-30** (mean ± std over 3 seeds, from
[`results/backtest_summary.md`](results/backtest_summary.md)):

| variant | return % | Sharpe | max DD % | trades | exposure % |
|---|---|---|---|---|---|
| IND-CNN | -17.43 ± 3.59 | -1.90 ± 0.55 | -20.78 ± 2.15 | 5.33 ± 0.47 | 31.62 ± 4.85 |
| META-IND-CNN | -16.21 ± 4.43 | -1.96 ± 0.78 | -20.33 ± 2.93 | 7.67 ± 0.47 | 38.63 ± 12.14 |
| UNI-CNN | -0.01 ± 6.45 | -0.01 ± 0.75 | -12.26 ± 4.71 | 6.67 ± 1.25 | 18.85 ± 2.54 |
| META-UNI-CNN | 4.05 ± 9.17 | 0.44 ± 1.00 | -9.95 ± 6.31 | 4.67 ± 2.36 | 16.98 ± 4.86 |
| *buy & hold (same engine, with commission)* | *-23.92* | *-1.49* | *-32.11* | *1* | *99.07* |
| *oracle on true labels (look-ahead, not achievable)* | *119.73* | *2.82* | *-4.47* | *21* | *53.74* |

How to read this:
- BTC fell ~24% over the test period. The models were long only 13-48% of days, so beating buy-and-hold mostly
  reflects **staying out of a falling market**.
- The real skill test is **matched-exposure random timing**
  ([`results/backtest_random_timing.csv`](results/backtest_random_timing.csv)). Each run's own position series is
  circularly shifted, which keeps the same exposure and trade lengths but moves the timing.
  - META-UNI-CNN ranks at the 90th, 43rd and 87th percentile across seeds.
  - UNI-CNN ranks at the 76th, 39th and 83rd.
  - Both IND variants rank below the median.
  - This is suggestive, but not robust evidence of timing skill.
- **Full year** (headline UNI-CNN): +27.97 ± 8.63% vs buy & hold -34.49%. Dec-Apr is **in-sample** because the May
  model trained on those days. Split at Apr 30, it is +27.96% in-sample and -0.01% out-of-sample, so the
  full-year gain comes entirely from the in-sample part.

---

## Repository layout

```
├── config.yaml          # every date, path, hyperparameter, seed and frozen choice
├── model.ipynb          # pipeline phases 1-8: orchestration and plots only
├── main.py              # loads scaler + manifest + models, predicts, backtests (phase 9)
├── src/
│   ├── config.py        # load config.yaml, set_seed() (deterministic torch)
│   ├── data.py          # download/cache Yahoo data, raw checks
│   ├── indicators.py    # ATR, EMA, MACD, ROC, WILLR (+ Table II set for the heatmap)
│   ├── labels.py        # slope-detection labels, label-quality diagnostics
│   ├── features.py      # model table, per-window normalisation, scaler, 14-day windows
│   ├── tasks.py         # timeline, K-day gap rule, MAML tasks, gapped splits
│   ├── model.py         # FCN
│   ├── meta.py          # full second-order MAML
│   ├── finetune.py      # monthly fine-tuning (META and baselines), mock-month selection
│   └── evaluate.py      # metrics, confusion matrices, bootstrap comparisons, tables
├── tests/               # pytest suite (87 tests)
├── data/                # raw cache -> interim -> processed
├── models/              # scaler.joblib, manifest.json, meta/phi_seed{s}.pt, finetuned/{variant}/seed{s}/{YYYY-MM}.pt
├── results/             # metrics, predictions, backtest tables, figures, run configs
└── report/deviations.md # every deviation from the paper, one line each
```

---

## Reproducibility

- `set_seed()` seeds `random`, `numpy` and `torch`, and turns on `torch.use_deterministic_algorithms(True)`.
  Everything runs on CPU. Two full meta-training searches gave identical histories.
- All settings live in [`config.yaml`](config.yaml). Each meta-training run saves a copy of the config in
  `results/runs/{run_id}/`.
- The cached raw CSV is the only data source after the first download (`force_refresh: false`).
- Every manifest entry records the variant, seed, month, model path, fine-tune date range, scaler path and config
  hash.
- `python main.py --all` checks that its out-of-sample predictions equal
  [`results/predictions.csv`](results/predictions.csv).
- [`requirements.txt`](requirements.txt) holds exact pins.

---

## Deviations from the paper

The full list is in [`report/deviations.md`](report/deviations.md). The main ones:

- **Data:** a single asset (BTC) instead of many stocks, so tasks are time slices of BTC.
- **Inputs:** 5 indicators and 9 features instead of 15; a 14-day window instead of 22.
- **Normalisation:** per-window normalisation and a RobustScaler. The paper states neither.
- **Network:** FCN only. The paper gives no layer details, so the network follows the Wang et al. (2017) layout,
  scaled down.
- **Meta-training:** early stopping on meta-validation tasks (max 300 outer steps) instead of a fixed 100 steps.
  Alpha, inner steps and architecture were searched; the paper fixes them.
- **Fine-tuning:** learning rate 1e-3 instead of 1e-4. Epochs and window are chosen on a mock month, with capped
  class weights and BatchNorm recalibration.
- **Trading:** a long-only single-asset rule replaces the paper's weighted multi-stock portfolio.

---

## Limitations

- **Small data.** One asset and ~365 labelled days. The test set is 211 labelled days over 7 months, so the
  confidence intervals are wide.
- **Imbalanced classes.** The plus classes are only ~8% of labels in the meta-training region (7 `rise_plus`, 5
  `fall_plus`).
- **Weak inner-loop adaptation.** The search picked alpha = 1e-4 with 1 inner step, so the inner loop adapts very
  little.
- **Collapse on short windows.** On the mock month, short IND fine-tune windows (30-60 days) collapsed to always
  predicting `fall`.
- **Costs.** Commission only: no spread, slippage or funding costs.
- **Market regime.** The test period is a single falling-market regime, and exposure differences dominate the
  comparison with buy-and-hold.

---

## Reference

Chang, et al. *Short-Term Stock Price-Trend Prediction Using Meta-Learning.*
