import numpy as np
import pandas as pd

from src.indicators import add_indicators
from src.labels import CLASS_NAMES, add_labels, compute_slope_labels

IND_CFG = {"indicators": {"atr": 14, "ema": 20, "macd": [12, 26, 9], "roc": 10, "willr": 14}, "labels": {"K": 3}}


def ohlc(close: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1.0},
                        index=pd.date_range("2026-01-01", periods=len(close)))


def random_close(n: int = 80, seed: int = 0) -> np.ndarray:
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.02, n)))


def test_hand_worked_12_candles():
    close = pd.Series([100, 101, 100, 102, 120, 110, 111, 112, 90, 100, 101, 102], dtype=float,
                      index=pd.date_range("2026-01-01", periods=12))
    lab = compute_slope_labels(close, 3)
    d5 = lab.iloc[4]  # D5, close 120: B = (100+102+120)/3, F = (110+111+112)/3, mu = mean of both windows
    assert round(d5["B_bar"], 3) == 107.333
    assert round(d5["F_bar"], 3) == 111.000
    assert round(d5["mu"], 3) == 109.167
    assert d5["label_name"] == "rise_plus"           # 120 > mu + sigma (115.81), delta > 0
    assert lab["label_name"].iloc[8] == "fall_plus"  # D9, close 90 < mu - sigma (95.28), delta < 0
    assert set(lab["label"].dropna()) == set(CLASS_NAMES)
    assert lab["label"].iloc[[0, 1, 9, 10, 11]].isna().all()  # D1, D2 (no past window), D10-D12 (no future)
    assert lab["label"].iloc[2:9].notna().all()


def test_future_price_changes_only_labels():
    close = random_close()
    t = 60
    bumped = close.copy()
    bumped[t] *= 1.10
    base, _ = add_labels(add_indicators(ohlc(close), IND_CFG), IND_CFG)
    new, _ = add_labels(add_indicators(ohlc(bumped), IND_CFG), IND_CFG)
    ind_cols = [c for c in base.columns if c not in ("label", "label_name")]
    pd.testing.assert_frame_equal(base[ind_cols].iloc[:t], new[ind_cols].iloc[:t])  # past features untouched
    assert (base["label"].iloc[t - 3:t] != new["label"].iloc[t - 3:t]).any()      # past labels see day t


def test_mu_is_mean_of_b_and_f():
    lab = compute_slope_labels(pd.Series(random_close()), 3).dropna(subset=["label"])
    assert np.allclose(lab["mu"], (lab["B_bar"] + lab["F_bar"]) / 2)


def test_zero_slope_is_fall():
    lab = compute_slope_labels(pd.Series(100.0, index=range(10)), 3).dropna(subset=["label"])
    assert (lab["delta"] == 0).all() and (lab["label_name"] == "fall").all()
