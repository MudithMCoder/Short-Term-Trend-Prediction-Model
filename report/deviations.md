# Deviations from the paper (Chang et al.)

One line per deviation, added when it is made.

- Single asset (BTC-USD daily, one year) instead of many stocks; tasks are time slices of BTC (CLAUDE.md 4.6).
- 5 of the 11 Table II indicators (ATR14, EMA20, MACD, ROC10, WILLR14): the brief asks for five.
- MACD is the line only (EMA12 - EMA26); no signal line or histogram, so no extra derived inputs.
- Window of 14 days instead of 22, to keep more samples from one year.
- Normalisation: the paper feeds raw OHLC plus indicators and states no normalisation; here each 14-day window's
  USD-valued columns (O, H, L, C, ATR, EMA20, MACD) are divided by the window's last Close, so BTC's price level
  does not leak into the input. ROC10 and WILLR stay as-is. No new feature columns are created.
