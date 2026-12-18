import numpy as np
import pandas as pd
import pytest

from src.indicators import add_indicators, drop_warmup_nans, willr

CFG = {"indicators": {"atr": 2, "ema": 2, "macd": [2, 3, 2], "roc": 2, "willr": 3}}
REAL_CFG = {"indicators": {"atr": 14, "ema": 20, "macd": [12, 26, 9], "roc": 10, "willr": 14}}


def tiny() -> pd.DataFrame:
    c = [10, 12, 11, 14, 13, 15]
    return pd.DataFrame({"Open": c, "High": [11, 13, 13, 15, 14, 16], "Low": [9, 10, 10, 12, 12, 13],
                         "Close": c, "Volume": 1.0},
                        index=pd.date_range("2026-01-01", periods=6), dtype=float)


def random_walk(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = np.r_[c[0], c[:-1]]
    u = rng.uniform(0, 0.01, (2, n))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * (1 + u[0]), "Low": np.minimum(o, c) * (1 - u[1]),
                         "Close": c, "Volume": 1.0}, index=pd.date_range("2026-01-01", periods=n))


def test_hand_calculated_values():
    out = add_indicators(tiny(), CFG)
    # EMA span 2 (alpha 2/3): 10 -> 10 + 2/3*(12-10) = 34/3 -> 34/3 + 2/3*(11 - 34/3) = 100/9; NaN before 2 obs
    assert np.isnan(out["EMA20"].iloc[0])
    assert out["EMA20"].iloc[2] == pytest.approx(100 / 9)
    # TR = 2, 3, 3, 4 (day 3: |H - prevC| = |15 - 11| = 4); Wilder alpha 1/2: 2 -> 2.5 -> 2.75 -> 3.375
    assert out["ATR"].iloc[3] == pytest.approx(3.375)
    # ROC 2 on day 3: (14 / 12 - 1) * 100
    assert out["ROC10"].iloc[3] == pytest.approx(100 * (14 / 12 - 1))
    # WILLR 3 on day 3: HH = 15, LL = 10, C = 14 -> -100 * (15 - 14) / 5
    assert out["WILLR"].iloc[3] == pytest.approx(-20)
    # MACD 2/3/2 on day 3: EMA2 = 352/27, EMA3 (alpha 1/2: 10, 11, 11, 12.5) = 12.5 -> line 29/54
    # signal (EMA2 of line, starts at day-2 line 1/9): 1/9 + 2/3*(29/54 - 1/9) = 32/81; hist = 29/54 - 32/81
    assert out["MACD"].iloc[3] == pytest.approx(29 / 54)
    assert out["MACD_signal"].iloc[3] == pytest.approx(32 / 81)
    assert out["MACD_hist"].iloc[3] == pytest.approx(29 / 54 - 32 / 81)


def test_input_not_modified():
    df = tiny()
    add_indicators(df, CFG)
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_no_look_ahead():
    df = random_walk()
    full = add_indicators(df, REAL_CFG)
    for t in [30, 45, 60, 79]:
        cut = add_indicators(df.iloc[: t + 1], REAL_CFG)  # data ends at day t
        pd.testing.assert_series_equal(cut.iloc[-1], full.iloc[t])


def test_willr_range_and_flat_guard():
    w = willr(random_walk(), 14).dropna()
    assert len(w) > 0 and w.between(-100, 0).all()
    flat = pd.DataFrame({"High": 5.0, "Low": 5.0, "Close": 5.0}, index=range(5))
    assert willr(flat, 3).isna().all()  # zero range -> NaN, never inf


def test_drop_warmup_nans():
    out = drop_warmup_nans(add_indicators(random_walk(), REAL_CFG))
    assert not out.isna().any().any()
    assert out.index[0] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=33)  # MACD signal: 26 + 9 - 2 rows
    assert (out.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()  # no calendar gaps

    df = add_indicators(random_walk(), REAL_CFG)
    df.iloc[50, df.columns.get_loc("ATR")] = np.nan  # NaN after warm-up
    with pytest.raises(ValueError, match="NaN after warm-up"):
        drop_warmup_nans(df)
