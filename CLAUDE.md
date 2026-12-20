# CLAUDE.md: BTC/USD short-term trend prediction with meta-learning

QR intern assessment. Implement Chang et al., *Short-Term Stock Price-Trend Prediction Using Meta-Learning*
on BTC-USD daily data, save the trained models, load them in a backtesting.py script (`main.py`) and backtest.

- Requirements: `docs/QR_Intern_Assessment.pdf`. Method: `docs/Reserch_Paper.pdf`. If this file and the brief
  disagree, the brief wins: tell the user.
- The design in section 4 is **locked** (agreed with the user). Do not change it silently. If part of it turns out
  infeasible, stop, explain why, propose the smallest change and wait for a yes.
- Items marked **PENDING** are not decided yet. Use the stated default, say in your reply that it is a default,
  and do not build extra machinery around it.
- The brief says accuracy is not the goal. Correct, leakage-free structure and clear reasoning are.

## 1. How to work with this user (learning by doing)

The user is learning by building this. Treat every step as a short lesson.

- Before a step: say what you will do and why in 2-4 sentences, and name the paper section/table or brief line it
  implements (e.g. "Table I, slope-detection labels").
- After a step: say what the user should check (a printed shape, a plot, a passing test) and what "good" looks like.
- Work in small steps: one notebook section or one `src/` module per turn. Never write the whole pipeline at once.
- Comments explain *why*, not what, in one line.
- Every deviation from the paper (single asset, 14-day window, 5 indicators, early stopping, smaller grids) gets one
  line in `report/deviations.md` when you make it.
- If the user asks "why", answer before continuing. For PENDING items, ask; do not choose silently.
- Never invent numbers. Every number in the report comes from a file in `results/`.

## 2. Repo layout

```
btc-meta-trend/
├── CLAUDE.md
├── config.yaml              # every date, path, hyperparameter and seed lives here
├── requirements.txt         # exact pins (pip freeze once the env works)
├── .graphifyignore
├── docs/                    # QR_Intern_Assessment.pdf, Reserch_Paper.pdf
├── pipeline.ipynb           # the pipeline, numbered sections 1-9; orchestration + plots only
├── src/                     # all reusable logic (imported by the notebook AND main.py)
│   ├── config.py            # load config.yaml, set_seed()
│   ├── data.py              # download/cache Yahoo data, raw checks
│   ├── indicators.py        # ATR14, EMA20, MACD 12/26, ROC10, WILLR14
│   ├── labels.py            # slope-detection labels + label-quality diagnostics
│   ├── features.py          # relative transforms, scaler, 14-day windows
│   ├── tasks.py             # timeline, task builder, gapped splits
│   ├── model.py             # FCN
│   ├── meta.py              # full (second-order) MAML meta-training
│   ├── finetune.py          # meta-testing / baselines fine-tuning
│   └── evaluate.py          # metrics, confusion matrices, tables
├── tests/                   # pytest: labels, leakage, shapes, backtest timing
├── data/raw/                # cached Yahoo CSV (never silently re-downloaded)
├── data/processed/
├── models/                  # scaler.joblib, manifest.json, meta/phi_seed{s}.pt, finetuned/{variant}/seed{s}/{YYYY-MM}.pt
├── results/                 # tables (csv/md), figures, runs/{run_id}/config.yaml
├── main.py                  # loads manifest + scaler + models, predicts, backtests (no predict.py; no backtest code in the notebook; decided 2026-12-20)
└── report/                  # report.md -> report.pdf, deviations.md, video_outline.md
```

The notebook must pass **Restart & Run All** top to bottom. Use `%load_ext autoreload` / `%autoreload 2`.
Long steps (meta-training, fine-tuning) save to disk and are skipped when `config.yaml` has `retrain: false`.

## 3. Commands

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                          # open pipeline.ipynb
pytest -q                                            # run after every src/ change
python main.py --variant UNI-CNN --seed 0 --period oos --rule rise_hold            # one run + buy-and-hold row
python main.py --all                                 # every run, benchmark, table and figure (4.12)
```

Core packages: pandas, numpy, torch (CPU is enough), scikit-learn, yfinance, `backtesting==0.6.6`
(latest on PyPI, Dec 2026; has `backtesting.lib.FractionalBacktest`), matplotlib, joblib, pyyaml, pytest, jupyterlab.
No TA-Lib: indicators are written in pandas in `src/indicators.py` so they are transparent and testable.

## 4. Locked design

### 4.1 Data
- Yahoo `BTC-USD`, daily. Official year + ~60 extra days before it for warm-up. Defaults in `config.yaml`
  (confirm with the user before the first download):
  - warm-up `2025-10-02 .. 2025-11-30`, official year `2025-12-01 .. 2026-11-30` (365 rows).
- Warm-up rows are used only as indicator history and inside the 14-day lookback of early samples. **No sample's
  target date is ever in the warm-up.**
- Cache the raw CSV in `data/raw/` with download time and yfinance version; load the cache afterwards.
- yfinance gotchas: `yf.download` may return MultiIndex columns even for one ticker (flatten them); drop
  `Dividends`/`Stock Splits` if present; never include today's incomplete bar.
- Raw checks (assert, then print a one-line summary): sorted ascending; no duplicate dates; 365/366 rows in the
  official year and a gap-free daily calendar (crypto trades every day); `High >= max(Open, Close)`,
  `Low <= min(Open, Close)`, prices > 0, `Volume >= 0`; missing values **forward-filled only** (log how many);
  index = UTC dates, tz-naive `DatetimeIndex`; columns exactly `Open, High, Low, Close, Volume` (backtesting.py names).
- Volume is kept only because backtesting.py expects it. It is **not** a model feature (brief: OHLC + 5 indicators).

### 4.2 Indicators (past data only)
- ATR14 (Wilder smoothing, alpha 1/14), EMA20 (`ewm(span=20, adjust=False)`), MACD 12/26 (line = EMA12 - EMA26 only; no signal line or
  histogram, changed 2026-12-18), ROC10 = `100 * (C / C.shift(10) - 1)`, WILLR14 = `-100 * (HH14 - C) / (HH14 - LL14)`.
- No `center=True`, no `bfill`, no negative shifts. After warm-up, assert zero NaN inside the official year.
- Justification (written argument backed by a Spearman heatmap of the 11 Table II indicators, scale-free,
  meta-training rows; heatmap re-added 2026-12-21): one indicator per family from
  Table II: volatility (ATR), trend (EMA20), momentum (MACD), rate of change (ROC10), oscillator (WILLR).
  Phase 2d evidence (Spearman |rho|, scale-free, 151 meta-training rows; covered = |rho| >= 0.7): supported for MA10 vs
  EMA20 (0.86), CCI vs WILLR (0.91), SMI vs WILLR (0.86) and MOM12 vs ROC10 (0.83); only partly for MA5 vs EMA20 (0.66;
  covered by WILLR, 0.72) and MOM6 vs ROC10 (0.68; covered by WILLR, 0.80); weak inside the momentum family (MOM6/MOM12
  vs MACD 0.41/0.62). The five are only partly complementary (EMA20, ROC10, WILLR pairwise 0.84). Kept unchanged:
  one paper family each, locked design.
  Implemented 2026-12-21: Phase 2d in the notebook, results/indicator_corr.csv, results/figures/phase2d_corr.png.

### 4.3 Labels (slope detection, paper section III-A, Table I)
- `B = mean(C[d-K+1..d])`, `F = mean(C[d+1..d+K])`, `delta = F - B`; `mu`, `sigma` = mean and population std of
  the 2K closes `C[d-K+1..d+K]` (equation 1, divide by 2K).
- rise_plus: `C[d] > mu + sigma and delta > 0`; rise: other `delta > 0`; fall_plus: `C[d] < mu - sigma and
  delta < 0`; fall: other `delta < 0`. `delta == 0` (practically never): label fall and count it.
- Class ids, defined once in `src/labels.py`: `0 fall_plus, 1 fall, 2 rise, 3 rise_plus`. Four classes, no binary
  training (2-level accuracy is only reported, like Table VI).
- **K = 3**, validated with label-quality diagnostics on meta-training rows for K in {2, 3, 5}: class balance,
  flip rate (how often the up/down direction changes day to day), average |forward K-day move| per class vs the
  0.2% round-trip cost. Keep K=3 unless the diagnostics clearly break; report the table either way.
- The last K rows of the year have no label (they need prices after the year): keep them with `is_labeled` False
  as window history and for the backtest, but never as targets. Labels are never inside X.
- Note for the report: the paper calls rise_plus "the end of a rising period (peak)", but by construction it still
  has `delta > 0`.

### 4.4 Relative features and scaling
- No new feature columns (brief: OHLC + 5 indicators only). F = 9, in this order (`features.FEATURES` in
  `config.yaml`): Open, High, Low, Close, ATR, EMA20, MACD, ROC10, WILLR. Changed 2026-12-18.
- Per-window normalisation (`src/features.py: normalize_window`): in each 14-day window, the USD-valued columns
  (`features.PRICE_SCALED`: O, H, L, C, ATR, EMA20, MACD) are divided by the window's last Close; ROC10 and
  WILLR14 are already scale-free and stay as-is. Model table: `data/processed/btc_usd_model_table.csv`.
- `RobustScaler` fitted on **meta-training-region rows only**, then clip to [-5, 5]. Save to `models/scaler.joblib`
  and reuse everywhere (notebook and `main.py`).

### 4.5 Windows, timeline and gaps
- Window = **14 days** (paper uses 22; shorter keeps more samples from one year). Sample for target day d uses
  feature rows d-13..d. Tensors `(N, 14, F)`, transposed to `(N, F, 14)` for `Conv1d`.
- **K-day gap at every boundary.** A label at d uses closes up to d+K, so any training set that ends before an
  evaluation set starting at T may only contain targets `d <= T - 1 - K`. Applies to support/query,
  region/test, fine-tune window/test month and mock month.
- Default timeline (in `config.yaml`):
  - Meta-training region: Dec 2025 - Apr 2026 (151 days, top of the 120-150 range, ends on a month boundary so
    every W in 4.7 fits in the mock month; with Dec-Mar, W=90 would not fit). Last usable target Apr 27.
  - Mock month: Apr 2026 (last ~30 days of the region). Evaluate it on targets up to Apr 27 only.
  - Test months: May - Nov 2026, seven monthly blocks. Nov 28-30 have no labels (dropped) but are still traded.

### 4.6 Meta-training (paper Algorithm 1, full second-order MAML; changed 2026-12-18, was FOMAML)
- Tasks = rolling time slices of BTC (paper: "stocks in different periods were defined as different tasks").
  Support = fixed 30 days (no per-class requirement; changed 2026-12-18, was shortest of 30/40/60 days with >= 3
  per class, which gave only 6 tasks); gap K=3; query = 7 days (floor of support/4); stride 5 days. Expected
  counts: Run A 16 tasks built (12 train + 3 meta-validation + 1 dropped by the purge below), Run B 22.
  Target 15-25 tasks: print the count; if it falls outside, tell the user before changing anything.
- Full MAML (eq. 2-4): each outer step samples 8 tasks. For each task, start from phi's parameters (theta_0 = phi,
  still linked to phi in the autograd graph), run n inner SGD steps on the full support batch: theta_{k+1} = theta_k -
  alpha * grad(L_support(theta_k)), computed with torch.autograd.grad(..., create_graph=True) and a functional forward
  pass (torch.func.functional_call), so no copied model or inner optimiser breaks the link to phi (eq. 2). Compute the
  unweighted query loss at theta_n. Meta-loss = mean of the query losses over the 8 tasks (eq. 3; the mean is the
  paper's sum scaled by 1/8). Backpropagate the meta-loss to phi (second-order terms included) and step phi with Adam,
  lr beta (eq. 4) and CosineAnnealingLR (Table IV). Inner steps stay plain SGD as written in eq. (2); validation
  predicts with BN batch statistics and dropout off.
  - BatchNorm in the functional loop: pass per-task copies of the BN buffers to functional_call so inner loops never
    overwrite phi's running statistics. Use batch statistics (train mode) in the inner and query passes, as is
    standard in MAML implementations; running statistics are re-estimated during fine-tuning (4.7). If this proves
    unstable or awkward, stop and propose the GroupNorm fallback already allowed in 4.9. Do not switch silently.
- Tests (tests/test_meta.py): (a) gradient check: on a tiny float64 model (e.g. one Linear layer, 1 inner step), the
  meta-gradient from the code matches a central finite-difference estimate of d L_query(theta(phi)) / d phi for a few
  parameters, and differs from the first-order gradient (proves the second-order terms are present); (b) phi's
  parameters and BN buffers are unchanged after inner loops; only the outer Adam step changes phi. On the first real
  run, print the time per outer step and the estimated total search time, and tell the user before launching the full
  grid.
- Grid: alpha in {1e-4, 1e-3, 1e-2} x inner steps in {1, 3, 5} (1e-4 is the paper's value, included so the paper
  setting competes fairly; changed 2026-12-18); beta starts at 1e-4 with Adam (try 1e-3 only if the validation loss
  barely moves). Paper (Table IV): 5 inner epochs, 100 outer steps, alpha = beta = gamma = 1e-4, Adam +
  CosineAnnealingLR for all models. Note the deviations (early stopping up to 300 steps, searched alpha and inner
  steps; outer CosineAnnealingLR with T_max = 300 (max outer steps) in both Run A and Run B, so Run B follows the same
  lr path up to Run A's best step; decided 2026-12-18) in report/deviations.md when meta.py is written.
- Support loss uses class weights (inverse frequency, normalised to mean 1, capped at 3). Query loss is unweighted
  (natural class mix). Weights are computed per support set over the classes present; a class absent from a
  support set gets weight 0 (it contributes no loss), and the mean-1 normalisation is over present classes only.
- Early stopping: hold out the last 3 tasks (chronological) as meta-validation; drop any Run A training task whose
  last target d > T_val - 1 - K, where T_val is the first query day of the earliest meta-validation task (changed
  2026-12-18: with stride 5 the last training task's query overlapped the validation query; expected 12 training + 3
  validation tasks). Overlap between validation support sets and training data is allowed: support is adaptation data
  from the past, as in meta-testing. Only validation query days must be unseen; track their post-adaptation query
  loss; patience 20 evaluations (one evaluation every 5 outer steps, plus step 0), max 300 outer steps; keep the best
  phi.
- Two runs per seed so the mock month stays clean:
  - **Run A (selection):** tasks with targets <= Mar 28 only. Use it for the hyperparameter search (4.10) and
    for the mock-month choices in 4.7.
  - **Run B (final):** chosen hyperparameters, all region tasks (<= Apr 27), outer steps = best step from Run A.
    `models/meta/phi_seed{s}.pt`. Run B has no meta-validation, so no tasks are dropped.

### 4.7 Meta-testing (paper Algorithms 2 and 3, monthly)
- For each test month t, start from phi and fine-tune with Adam (gamma = 1e-3, paper used 1e-4) +
  `CosineAnnealingLR`, capped class weights, then predict month t. Save one model per variant/seed/month.
  - **META-IND-CNN:** fine-tune on the most recent W days (targets ending at `start_t - 1 - K`).
    W in {30, 45, 60, 90}.
  - **META-UNI-CNN:** fine-tune on all labelled past data (region + earlier test months, same end rule).
- Fine-tune epochs in {10, 30, 50} and W (IND only) are chosen on the **mock month** with Run A's phi, by macro-F1
  averaged over 3 seeds. Never chosen on test months.
- Adaptation note for the report: in the paper "individual" vs "universal" means one stock vs all stocks; with
  one asset it becomes recent window vs all history.
- Fine-tune details (decided 2026-12-20): mini-batches of 32 shuffled within the training set, CosineAnnealingLR
  stepped per epoch (T_max = epochs), class weights from the training labels (cap 3), BN running stats recalibrated
  exactly on the training windows after fine-tuning; Run A phi is rebuilt deterministically for the mock month (best
  steps must match meta.best_steps); headline variant and per-variant epochs/recent_days chosen on the mock month with
  the meta.tie_tol rule.

### 4.8 Baselines
- **IND-CNN** (recent window) and **UNI-CNN** (all past): random init, otherwise identical (same model, data,
  windows, gaps, optimiser, and the same mock-month selection of epochs/W).
- Also print the majority-class accuracy of the training labels as a floor.

### 4.9 Model (FCN style; the paper names FCN but gives no layer details and its refs [9], [11] are not time-series FCN papers; layout follows the standard time-series FCN, Wang et al. 2017, scaled down)
- 3 x [Conv1d -> BatchNorm1d -> ReLU] -> global average pooling -> dropout -> Linear(4). Print the parameter count.
  Convs use bias=False (BatchNorm's shift makes it redundant). Parameter counts: 5300 / 3988 (16/32/16 with 7/5/3 /
  5/3/3), 18788 / 14116 (32/64/32).
- Search: filters 16/32/16 vs 32/64/32; kernels 7/5/3 vs 5/3/3; dropout 0.2 vs 0.4. Target ~10-30k params (the
  16/32/16 options land nearer 4-6k; that is fine, just report the count).
- If BatchNorm is unstable with tiny support sets, switch to GroupNorm, and record it in deviations.md.

### 4.10 Hyperparameter search (meta-training data only)
- Staged to keep it small: (1) architecture grid (8 combos) at alpha=1e-2, 3 inner steps, beta=1e-4;
  (2) alpha x inner steps (9 combos) on the best architecture. Criterion: meta-validation query macro-F1 from Run A,
  mean over 3 seeds; ties go to the lower loss.
- Test months are touched exactly once, after every choice is frozen in `config.yaml`.

### 4.11 Evaluation
- Seeds 0, 1, 2. Report mean ± std of accuracy, macro-F1 (primary), balanced accuracy and weighted F1 (paper
  metrics), plus 2-level accuracy (merge rise/rise_plus and fall/fall_plus, as in Table VI).
- 4x4 confusion matrices per variant (seed 0, plus the seed-summed one) and per-month accuracy plot.
- Results table rows: IND-CNN, META-IND-CNN, UNI-CNN, META-UNI-CNN. Save to `results/metrics.csv` and `.md`.
- **Headline variant** = best on the mock month, decided before looking at test months; written to `config.yaml`.
- Also (decided 2026-12-20): per-class recall, prediction-class distribution with a collapse flag (>= 90% one class),
  floors (majority class, always-fall, majority direction for 2-level), META-vs-baseline paired day-bootstrap 95% CIs
  (2000 resamples, seed 0) with per-month wins, and a mock-vs-test ranking check. Nothing is chosen in Phase 8.

### 4.12 Backtest (`main.py`, backtesting.py)
- **Trading rule (decided 2026-12-20, frozen before any backtest ran):** primary `rise_hold`, decided at day d's
  close, long-only, never short. Flat + rise -> long; flat + rise_plus/fall/fall_plus -> stay flat (only `rise` opens a
  trade). Long + rise -> hold and reset the fall counter; long + rise_plus -> sell (the paper's "end of a rising
  period"); long + fall or fall_plus -> fall counter +1, sell on the 2nd CONSECUTIVE fall-type prediction (fall_plus
  counts as a fall; a rise resets the counter). Sensitivity: `rise_any` (the brief's literal rule: long on rise or
  rise_plus, flat otherwise); report it, never use it to pick anything. `rise_only` removed.
- Signal at day d (uses data up to d's close) fills at **d+1 open**: `trade_on_close=False` (the default). Add a
  test that asserts this.
- Commission 0.1% per fill (`commission=0.001`). Use `FractionalBacktest` (BTC ~ 1e5 USD per coin, whole-unit
  sizing would distort results). `finalize_trades=True` so an open position at the end is counted.
  backtesting.py first calls `next()` on bar 1, so the first possible fill is the period's 3rd day for every strategy,
  buy-and-hold included (checked in the 0.6.6 source, 2026-12-20).
- `FractionalBacktest` multiplies OHLC inside the strategy by `fractional_unit` (default 1e-8). All our features
  are scale-free, but do not compute features from `self.data` prices anyway: read them from the raw CSV (next bullet).
- **Model loading (decided 2026-12-20):** all in `main.py`. Features come from the full raw CSV (warm-up included,
  because the backtest slice alone lacks indicator history) through the src pipeline, then `models/scaler.joblib`
  (loaded, never refit). Each manifest entry's model (`build_model(chosen_arch)`, `strict=True`) predicts its month,
  Nov 28-30 included. The target series is passed with `bt.run(target=...)` and exposed with `self.I(...)`;
  `next()` only reads it. `check_predictions` asserts the OOS predictions equal `results/predictions.csv`
  (run in `--all`). The manifest records variant, seed, month, model path, fine-tune date range, scaler path and config
  hash.
- Periods (decided 2026-12-20): **out-of-sample** = May-Nov 2026 (walk-forward models; the main result). **Full
  year** = Dec 2025-Nov 2026 (the brief's 1-year run); Dec-Apr are predicted with the May model, which trained on
  those days, so that part is labelled **in-sample** everywhere, and each full-year run is split at Apr 30 (Dec-Apr
  vs May-Nov return, an overfitting check). In-sample numbers never enter OOS conclusions.
- Benchmarks (decided 2026-12-20): buy-and-hold on the same engine with the same commission (backtesting.py's built-in
  "Buy & Hold Return" ignores commission; reported, labelled); matched-exposure random timing (every distinct non-zero
  circular shift of a run's own target: same exposure and trade lengths, only the timing moves; percentile of the
  actual return) for every OOS primary run; label oracle (the rule on y_true; look-ahead upper bound, labelled "not
  achievable"). Report return, buy & hold return, Sharpe, max drawdown, number of trades, win rate, exposure time,
  commissions, final equity. Four variants x 3 seeds x 2 rules (mean ± std) for OOS; the headline variant x 3 seeds
  for the full year. Summary in `results/backtest_summary.{csv,md}`, equity figure `results/figures/phase9_equity.png`
  (no HTML plots; removed 2026-12-21).
- **Costs and sizing (decided 2026-12-20):** 0.1% commission per fill, no spread, cash 10,000 USD, `buy()` default
  size (almost all equity), margin 1 (no leverage), `fractional_unit` 1e-8 (satoshis). No spread/slippage is a stated
  limitation.

## 5. Leakage checklist (`tests/test_leakage.py` covers the checkable ones)
1. Truncation test: features computed on data cut at date t equal the full-data features at t.
2. Only `src/labels.py` looks forward (negative shift); X never contains labels or anything derived from them.
3. A window for target d ends at d.
4. K-day gap at every set boundary (support/query, Run A training tasks/meta-validation query, region/test,
   fine-tune/test, mock month): assert it.
   test_leakage.py asserts that every kept Run A training target d <= T_val - 1 - K, and that no training target date
   is a meta-validation query date.
5. Scaler and class weights fit on training rows only; the scaler is fit once on the region and reused.
6. Hyperparameters, W and epochs chosen only on meta-training data / mock month (Run A).
7. No shuffling before splitting; shuffling within a training set is fine.
8. Forward-fill only; no `bfill`, no interpolation.
9. No warm-up date is ever a target; the last K rows of the year are never targets.
10. Backtest fills at the next open; signals for day d use only data up to d.

## 6. Reproducibility
- `set_seed(seed)` seeds `random`, `numpy`, `torch`, sets `torch.use_deterministic_algorithms(True)`; CPU only. If an
  op used by double backward raises under torch.use_deterministic_algorithms(True), stop and tell the user; do not
  turn determinism off silently.
- All settings in `config.yaml`; each run saves a copy to `results/runs/{run_id}/config.yaml`.
- Cached raw CSV is the single data source after the first download. `requirements.txt` holds exact pins.
- Models: `.pt` state dicts + `scaler.joblib` + `manifest.json`. `main.py` must run from a fresh clone with only
  these files and the cached CSV.

## 7. Coding conventions
- Python 3.14, type hints, short docstrings. Functions take and return DataFrames/arrays; no hidden globals.
- Date index everywhere (`pd.Timestamp`); never align by position across frames.
- Constants (class ids, feature names, dates) defined once. No magic numbers in the notebook: read `config.yaml`.
- Prefer library features before hand-written code: `RobustScaler`, `sklearn.metrics`, `FractionalBacktest`.
- Every non-trivial function in `src/` gets a small pytest (labels on a hand-made series, window shapes, gaps).
- Plots: titled, axes labelled, saved to `results/figures/` and shown in the notebook.

## 8. Plugins: when and how to use them

Commands below were checked against each plugin's own docs/package (Dec 2026). If a command fails, run the
plugin's help and use what it lists; do not guess.

### 8.1 Graphify (knowledge graph of code, docs and PDFs)
Builds `graphify-out/` (`graph.json`, `GRAPH_REPORT.md`, `graph.html`). Code is parsed by AST (free); docs and
PDFs are read by Claude (costs tokens). **It does not read `.ipynb`**: logic lives in `src/*.py`, which it can see.
- **Start of project:** `/graphify docs` to graph the paper and brief. Then `/graphify query "<question>"` or
  `/graphify explain "slope detection"` to check paper details across sessions.
- **Once `src/` exists:** `/graphify .` (respects `.graphifyignore`). After that, before grepping or opening files
  for a code question, use: `graphify query "<question>"`, `graphify def NAME`, `graphify callers NAME`,
  `graphify path "<A>" "<B>"`, `graphify explain "<concept>"`, `graphify outline FILE`.
  Read raw files only at the lines these point to.
- **After changing code:** `graphify update .` (AST only, no API cost). After adding docs/PDFs: `/graphify . --update`.
- **Report:** use `graphify path` between paper concepts and code (e.g. "slope detection" -> `make_labels`) to
  build the paper-to-code traceability table.
- Edges are tagged EXTRACTED / INFERRED / AMBIGUOUS: confirm INFERRED ones in the source before relying on them.
  Avoid repeated `--mode deep` runs (token cost).
- Optional one-time setup by the user: `graphify hook install` (rebuild after each git commit) and
  `graphify claude install` (adds a `## graphify` section to this file; keep it if added).
- `.graphifyignore`: `data/`, `models/`, `results/`, `graphify-out/`, `.venv/`, `*.csv` (`.json`/`.yaml` count as
  code to Graphify, so keep the model and results folders out).

### 8.2 ponytail (smallest complete change)
Always-on skill (DietrichGebert/ponytail): reuse what exists, write the least code that fully solves the task,
never cut validation, error handling or security, leave a small test for non-trivial logic, end each reply with
what was skipped and any risk, mark known limits with `shortcut: <limit>, <when to upgrade>` comments.
- **Precedence:** this file's locked design and deliverables are requirements, not bloat. Ponytail must not cut
  `config.yaml`, tests, the four variants, baselines, 3 seeds, label diagnostics, plots, or
  the explanations in section 1. Ponytail decides *how small* each piece is, not *whether* it exists.
- Levels: keep the default `full`. Use `/ponytail lite` when the user wants to see the smaller option and choose.
  Do not use `/ponytail ultra`: it pushes back on the request itself, and the design is locked (raise concerns
  with the user instead).
- `/ponytail-review` after each notebook section / `src` module is done, before moving on.
- `/ponytail-audit` once before submission (whole repo, ranked).
- `/ponytail-debt` before writing the report: list the `shortcut:` comments; relevant ones go in Limitations.
- `/ponytail-task-to-pr` only if the project is on GitHub and the user asks (it opens a PR, never merges).
- `/ponytail band` toggles the cost band; `/ponytail-help` lists commands.

### 8.3 claude-md-management (keep this file current)
- `/revise-claude-md`: at the end of each working session, or right after a gotcha (data quirk, library
  surprise). It proposes one-line additions as diffs and applies only what the user approves. Additions go in
  section 11; personal notes go in `.claude.local.md`.
- `claude-md-improver` skill (say "audit my CLAUDE.md"): at milestones (after data+labels, after meta-training,
  before submission) to check this file still matches the repo: layout, commands, PENDING items.
- Neither tool edits section 4 or section 10 without the user's explicit yes. When a PENDING item is decided,
  move it into section 4 with the date.

## 9. Deliverables and definition of done
- `pipeline.ipynb` (runs clean), `src/`, `tests/` (green), `models/*.pt` + `scaler.joblib` + `manifest.json`,
  `main.py`, `results/` tables and figures.
- `report/report.pdf`, 1-2 pages: data and timeline diagram; indicator choice (one per family, 4.2); labels and K
  diagnostics; model and meta-learning setup; deviations from the paper; results table (4 variants, mean ± std);
  backtest vs buy-and-hold (OOS and full year, in-sample part labelled); limitations (one asset, ~365 rows,
  small test set, costs).
- Video, 3-5 min (`report/video_outline.md`): problem and data (30s), labels and features (45s), meta-learning
  idea and timeline (60s), results (45s), live `python main.py` run and backtest plot (45s), lessons (15s).

## 10. Pending decisions (ask the user; do not decide silently)
- Exact data dates: defaults in 4.1 (confirm before the first download).

## 11. Learnings
<!-- /revise-claude-md appends one-line learnings here -->
- 2026-12-18: plus classes are ~8% of labels with K=3 (meta-training region: 7 rise_plus, 5 fall_plus of 148), so
  any per-class quota on short windows fails; fixed-length tasks + class weights instead.
- 2026-12-18: switched FOMAML -> full second-order MAML; the paper's eq. (4) is second-order, and at our model size
  the cost is small. FOMAML equals MAML only when alpha * curvature is near 0 (paper alpha = 1e-4), not at alpha =
  1e-2.
- 2026-12-18: overlapping rolling tasks leak into meta-validation (stride 5 < task span 40 days); purge Run A training
  tasks within K days of the first validation query day.
- 2026-12-18: 'W' means two things (input window = 14 days; IND fine-tune window = 30/45/60/90 days); code calls the
  second one recent_days.
- 2026-12-18: paper Table IV: Adam + CosineAnnealingLR for ALL models incl. meta-training, so Adam on phi is not a
  deviation; eq. (4) only shows the plain-gradient form.
- 2026-12-18: BN running stats in phi are never updated during meta-training (cloned buffers), so meta-validation must
  use batch statistics; fine-tuning re-estimates running stats.
- 2026-12-20: Phase 6 search: all 51 Run A runs hit the 300-step cap; chosen alpha 1e-4 / 1 inner step (paper's alpha) -> little inner adaptation; check META vs baselines in Phase 7. A second full run gave identical histories (deterministic).
- 2026-12-20: freeze meta.chosen in config.yaml straight after the search; while it is null, Restart & Run All re-runs the ~1h45m search.
- 2026-12-20: after fine-tuning, BN running stats are recalibrated exactly on the training windows (momentum=None, one
  pass), because phi's stats were never updated and short IND trainings barely move them; the Run A phi (mock month)
  is rebuilt deterministically instead of saved, with a hard check that its best steps equal meta.best_steps.
- 2026-12-20: the mock month (April) picked a baseline, UNI-CNN, as headline variant (META-UNI-CNN 0.268 vs 0.289
  macro-F1 on 27 targets); every META-IND setting with recent_days 30-60 (and several IND ones) collapsed to always
  predicting fall on April, so only 90-day IND windows were usable.
- 2026-12-20: the Phase 9 trading rule (rise_hold), periods, costs and benchmarks were frozen before any backtest ran;
  the models are long only 13-48% of OOS days (variant means 17-39%, rise_hold) in a falling market (buy-and-hold
  -23.9%), so matched-exposure random timing, not buy-and-hold, is the skill test.
- 2026-12-21: Phase 2d (Spearman, scale-free, 151 meta-training rows): strongest dropped-vs-kept rho CCI vs WILLR 0.91;
  weakest MOM6 vs MACD 0.41 (momentum family not supported inside the family; MOM6/12 are covered by WILLR/EMA20/ROC10
  instead). The five are only partly complementary: EMA20, ROC10, WILLR pairwise |rho| 0.84.
