# Phase 9 backtest (main.py, backtesting.py 0.6.6)

All rules, periods, costs and benchmarks were fixed in config.yaml (CLAUDE.md 4.12, 2026-12-20) before any backtest ran; nothing here was chosen from these results.

Costs: commission 0.1% per fill, spread 0.0, cash 10,000 USD, margin 1.0 (no leverage), fractional unit 1e-08 BTC. Signals at day d's close fill at d+1's open; backtesting.py first calls next() on the period's 2nd bar, so the first possible fill is the 3rd day for every strategy, buy-and-hold included. `bh_return_no_commission_pct` is backtesting.py's built-in Buy & Hold Return (ignores commission).

## Out-of-sample 2026-05-01 .. 2026-11-30, primary rule rise_hold (mean ± std over seeds [0, 1, 2])

| variant | return_pct | bh_return_no_commission_pct | sharpe | max_drawdown_pct | n_trades | win_rate_pct | exposure_pct | commissions_usd | equity_final_usd |
|---|---|---|---|---|---|---|---|---|---|
| IND-CNN | -17.43 ± 3.59 | -23.85 ± 0.00 | -1.90 ± 0.55 | -20.78 ± 2.15 | 5.33 ± 0.47 | 37.78 ± 3.14 | 31.62 ± 4.85 | 101.45 ± 7.07 | 8257.16 ± 358.84 |
| META-IND-CNN | -16.21 ± 4.43 | -23.85 ± 0.00 | -1.96 ± 0.78 | -20.33 ± 2.93 | 7.67 ± 0.47 | 31.55 ± 18.80 | 38.63 ± 12.14 | 146.44 ± 4.54 | 8378.86 ± 443.13 |
| UNI-CNN | -0.01 ± 6.45 | -23.85 ± 0.00 | -0.01 ± 0.75 | -12.26 ± 4.71 | 6.67 ± 1.25 | 35.36 ± 4.91 | 18.85 ± 2.54 | 139.80 ± 27.95 | 9999.43 ± 645.41 |
| META-UNI-CNN | 4.05 ± 9.17 | -23.85 ± 0.00 | 0.44 ± 1.00 | -9.95 ± 6.31 | 4.67 ± 2.36 | 52.78 ± 19.64 | 16.98 ± 4.86 | 97.53 ± 45.18 | 10405.47 ± 917.02 |

## Out-of-sample, sensitivity rule rise_any (reported only; never used to pick anything)

| variant | return_pct | bh_return_no_commission_pct | sharpe | max_drawdown_pct | n_trades | win_rate_pct | exposure_pct | commissions_usd | equity_final_usd |
|---|---|---|---|---|---|---|---|---|---|
| IND-CNN | -7.75 ± 5.97 | -23.85 ± 0.00 | -0.79 ± 0.61 | -15.09 ± 1.96 | 10.67 ± 0.94 | 31.11 ± 1.57 | 38.32 ± 6.51 | 210.33 ± 16.13 | 9224.61 ± 596.82 |
| META-IND-CNN | -0.62 ± 9.06 | -23.85 ± 0.00 | -0.09 ± 0.70 | -14.35 ± 3.66 | 11.00 ± 1.41 | 43.59 ± 9.07 | 42.99 ± 10.95 | 225.69 ± 34.95 | 9937.53 ± 905.76 |
| UNI-CNN | -1.13 ± 3.76 | -23.85 ± 0.00 | -0.10 ± 0.32 | -13.99 ± 4.67 | 14.33 ± 1.25 | 23.47 ± 4.02 | 31.78 ± 1.91 | 289.77 ± 17.56 | 9887.03 ± 375.54 |
| META-UNI-CNN | 3.12 ± 7.23 | -23.85 ± 0.00 | 0.24 ± 0.60 | -13.02 ± 4.83 | 12.67 ± 4.19 | 29.69 ± 10.32 | 28.19 ± 5.04 | 262.53 ± 85.34 | 10311.64 ± 722.72 |

## Full year 2025-12-01 .. 2026-11-30, headline UNI-CNN, rule rise_hold

Dec-Apr (to 2026-04-30) is IN-SAMPLE: predicted by the 2026-05 model, which trained on those days. `in_sample_return_pct` = Dec 1 .. Apr 30; `oos_part_return_pct` = Apr 30 close .. Nov 30.

| variant | return_pct | bh_return_no_commission_pct | sharpe | max_drawdown_pct | n_trades | win_rate_pct | exposure_pct | commissions_usd | equity_final_usd | in_sample_return_pct | oos_part_return_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| UNI-CNN | 27.97 ± 8.63 | -31.03 ± 0.00 | 1.14 ± 0.32 | -15.90 ± 2.25 | 13.00 ± 2.16 | 61.49 ± 2.28 | 29.22 ± 3.23 | 320.08 ± 61.52 | 12796.55 ± 863.17 | 27.96 ± 1.77 | -0.01 ± 6.45 |

## Benchmarks (single deterministic runs)

| period | rule | variant | return_pct | bh_return_no_commission_pct | sharpe | max_drawdown_pct | n_trades | win_rate_pct | exposure_pct | commissions_usd | equity_final_usd | in_sample_return_pct | oos_part_return_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oos | - | buy_and_hold (same engine, with commission) | -23.92 | -23.85 | -1.49 | -32.11 | 1 | 0.00 | 99.07 | 17.61 | 7607.70 |  |  |
| oos | rise_hold | oracle (LOOK-AHEAD: uses future labels; not achievable) | 119.73 | -23.85 | 2.82 | -4.47 | 21 | 85.71 | 53.74 | 659.17 | 21973.24 |  |  |
| full | - | buy_and_hold (same engine, with commission) | -34.49 | -31.03 | -1.15 | -39.59 | 1 | 0.00 | 99.45 | 16.55 | 6550.95 | -16.55 | -21.50 |
| full | rise_hold | oracle (LOOK-AHEAD: uses future labels; not achievable) | 392.56 | -31.03 | 2.92 | -4.47 | 38 | 86.84 | 58.36 | 1972.05 | 49255.90 | 117.24 | 126.73 |

## Random timing, matched exposure (OOS, rule rise_hold)

Every distinct non-zero circular shift of the run's own target series is backtested: same exposure and same trade lengths on the cycle, only the timing moves. percentile = share of shifted returns below the actual return (ties count half).

| variant | seed | exposure_pct | actual_return_pct | n_shifts | percentile | shifted_median_pct | shifted_p5_pct | shifted_p95_pct |
|---|---|---|---|---|---|---|---|---|
| IND-CNN | 0 | 24.77 | -17.69 | 213 | 24.88 | -6.86 | -27.54 | 20.52 |
| IND-CNN | 1 | 35.05 | -21.69 | 213 | 17.37 | -8.26 | -30.79 | 10.17 |
| IND-CNN | 2 | 35.05 | -12.91 | 213 | 36.15 | -7.78 | -31.75 | 13.55 |
| META-IND-CNN | 0 | 21.50 | -16.41 | 213 | 27.23 | -5.65 | -27.78 | 24.58 |
| META-IND-CNN | 1 | 46.26 | -21.54 | 213 | 29.11 | -8.55 | -36.87 | 10.45 |
| META-IND-CNN | 2 | 48.13 | -10.69 | 213 | 47.89 | -9.92 | -34.63 | 10.58 |
| UNI-CNN | 0 | 15.42 | 3.56 | 213 | 75.59 | -5.38 | -19.47 | 14.85 |
| UNI-CNN | 1 | 21.50 | -9.06 | 213 | 38.50 | -6.29 | -26.49 | 17.06 |
| UNI-CNN | 2 | 19.63 | 5.49 | 213 | 82.63 | -6.18 | -20.97 | 15.42 |
| META-UNI-CNN | 0 | 14.02 | 11.24 | 213 | 90.14 | -4.88 | -18.97 | 14.93 |
| META-UNI-CNN | 1 | 23.83 | -8.89 | 213 | 43.19 | -7.15 | -26.82 | 19.01 |
| META-UNI-CNN | 2 | 13.08 | 9.81 | 213 | 87.32 | -4.19 | -18.11 | 16.45 |
