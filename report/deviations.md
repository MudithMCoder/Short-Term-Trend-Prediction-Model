# Deviations from the paper (Chang et al.)

One line per deviation, added when it is made.

- Single asset (BTC-USD daily, one year) instead of many stocks; tasks are time slices of BTC (CLAUDE.md 4.6).
- 5 of the 11 Table II indicators (ATR14, EMA20, MACD, ROC10, WILLR14): the brief asks for five.
- MACD is the line only (EMA12 - EMA26); no signal line or histogram, so no extra derived inputs.
- Window of 14 days instead of 22, to keep more samples from one year.
- Normalisation: the paper feeds raw OHLC plus indicators and states no normalisation; here each 14-day window's
  USD-valued columns (O, H, L, C, ATR, EMA20, MACD) are divided by the window's last Close, so BTC's price level
  does not leak into the input. ROC10 and WILLR stay as-is. No new feature columns are created.
- Task support set: fixed 30-day time slices with no per-class quota, instead of the paper's 20 sampled records per
  class per stock; BTC has too few rise_plus/fall_plus days (7 and 5 in the meta-training region) for any per-class
  quota. Imbalance is handled by capped class weights instead.
- Scaling: after per-window normalisation, a RobustScaler (median/IQR) fitted on meta-training-region windows only, clipped to [-5, 5]; the paper states no scaling.
- Task shape: each task is a 30-day support + 3-day gap + 7-day query slice of BTC; the paper uses a one-year support set and a one-month query set per stock.
- Network: only FCN (the paper also tests ResNet and TCN). The paper gives no FCN layer details, so the standard
  time-series FCN layout (Wang et al., 2017) is used, scaled down to 16-64 filters and kernels 7/5/3 or 5/3/3 (about
  4k-19k parameters) for ~360 samples.
- Input: 9 features per day (the paper uses 15); the window length is covered above.
- Meta-training length: early stopping on 3 held-out meta-validation tasks (eval every 5 steps, patience 20, max 300
  outer steps) instead of a fixed 100 steps; the paper has no meta-validation.
- Meta-training hyperparameters searched on meta-validation (alpha in {1e-4, 1e-3, 1e-2} x inner steps in {1, 3, 5},
  8 architectures) instead of the paper's fixed alpha = 1e-4 and 5 inner epochs.
- Each outer step uses 8 randomly sampled tasks (the paper loops over all stocks).
- Inner loop: plain SGD steps as written in eq. (2); Table IV lists Adam for all models, but a differentiable Adam
  inner loop is not used.
- BatchNorm uses batch statistics inside the inner loop and on query/validation batches (standard in MAML); running
  statistics are re-estimated during fine-tuning.
- Fine-tuning lr gamma = 1e-3 (paper 1e-4), and fine-tune epochs chosen from {10, 30, 50} on the mock month (paper: fixed 50).
- Fine-tuning uses mini-batches of 32, capped class weights, and recalibrates BatchNorm running statistics on the training windows after training; the paper states none of these.
- Individual vs universal: the paper means one stock vs all stocks; with one asset, individual = the most recent 30-90 days, universal = all labelled history before the month.
- Primary metric: macro-F1 (the classes are imbalanced); the paper's accuracy, balanced accuracy and weighted F1, plus 2-level accuracy (Table VI), are all reported too.
- Trading: one asset, long-only rule (buy on 'rise'; sell on 'rise_plus' or two consecutive fall predictions; fills at the next open; 0.1% commission per fill); the paper's weighted portfolio over many predicted-rise stocks does not apply to a single asset.
- CCI and SMI periods (CCI 20, SMI 14/3/3) are not given in the paper; common defaults are used, only for the indicator-selection correlation diagram.
