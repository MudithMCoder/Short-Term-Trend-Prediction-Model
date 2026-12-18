import numpy as np
import pandas as pd

from src.features import build_model_table, normalize_window
from src.indicators import add_indicators
from src.labels import add_labels
from tests.test_indicators import random_walk

FEATURES = ["Open", "High", "Low", "Close", "ATR", "EMA20", "MACD", "ROC10", "WILLR"]
CFG = {"indicators": {"atr": 14, "ema": 20, "macd": [12, 26], "roc": 10, "willr": 14}, "labels": {"K": 3},
       "data": {"start": "2026-02-10", "end": "2026-03-21"},  # random_walk: 80 days from 2026-01-01
       "features": {"window": 14, "FEATURES": FEATURES, "PRICE_SCALED": FEATURES[:7]}}


def window(df: pd.DataFrame) -> pd.DataFrame:
    return add_indicators(df, CFG)[FEATURES].iloc[-14:]


def test_scale_invariance():
    df = random_walk()
    big = df.copy()
    big[["Open", "High", "Low", "Close"]] *= 1000
    assert np.allclose(normalize_window(window(df), CFG), normalize_window(window(big), CFG))


def test_last_close_is_one_and_scale_free_cols_unchanged():
    win = window(random_walk())
    x = normalize_window(win, CFG)
    assert x[-1, FEATURES.index("Close")] == 1.0
    assert np.array_equal(x[:, 7:], win[["ROC10", "WILLR"]].to_numpy())


def test_input_not_modified():
    win = window(random_walk())
    before = win.copy()
    normalize_window(win, CFG)
    pd.testing.assert_frame_equal(win, before)


def test_model_table_keeps_last_k_unlabelled():
    labeled, _ = add_labels(add_indicators(random_walk(), CFG), CFG)
    tbl = build_model_table(labeled, CFG)
    assert (~tbl["is_labeled"].iloc[-3:]).all() and tbl["is_labeled"].iloc[:-3].all()
    assert (~tbl["in_main_year"]).sum() == 13  # window - 1 history rows
    assert tbl.index[-1] == pd.Timestamp("2026-03-21")
