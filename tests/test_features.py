import numpy as np
import pandas as pd
import pytest

from src.features import apply_scaler, build_model_table, fit_scaler, make_windows, normalize_window
from src.indicators import add_indicators
from src.labels import add_labels
from tests.test_indicators import random_walk

FEATURES = ["Open", "High", "Low", "Close", "ATR", "EMA20", "MACD", "ROC10", "WILLR"]
CFG = {"indicators": {"atr": 14, "ema": 20, "macd": [12, 26], "roc": 10, "willr": 14}, "labels": {"K": 3},
       "data": {"start": "2026-02-10", "end": "2026-03-21"},  # random_walk: 80 days from 2026-01-01
       "features": {"window": 14, "FEATURES": FEATURES, "PRICE_SCALED": FEATURES[:7]},
       "timeline": {"meta_train_end": "2026-03-01"}}


def model_table(df: pd.DataFrame | None = None) -> pd.DataFrame:
    labeled, _ = add_labels(add_indicators(random_walk() if df is None else df, CFG), CFG)
    return build_model_table(labeled, CFG)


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
    tbl = model_table()
    assert (~tbl["is_labeled"].iloc[-3:]).all() and tbl["is_labeled"].iloc[:-3].all()
    assert (~tbl["in_main_year"]).sum() == 13  # window - 1 history rows
    assert tbl.index[-1] == pd.Timestamp("2026-03-21")


def test_make_windows_shape_dates_and_unlabelled():
    tbl = model_table()
    X, y, dates = make_windows(tbl, CFG)
    main = tbl[tbl["in_main_year"]]
    assert X.shape == (len(main), 14, 9) and y.shape == (len(main),)
    assert dates.equals(main.index)
    assert ((y == -1) == ~main["is_labeled"].to_numpy()).all()


def test_apply_scaler_clips_to_float32_without_touching_input():
    X, _, dates = make_windows(model_table(), CFG)
    before = X.copy()
    out = apply_scaler(X, fit_scaler(X, dates, CFG), 5)
    assert out.dtype == np.float32 and out.min() >= -5 and out.max() <= 5
    assert np.array_equal(X, before)


def test_make_windows_rejects_calendar_gap():
    tbl = model_table()
    with pytest.raises(ValueError, match="gap-free"):
        make_windows(tbl.drop(tbl.index[20]), CFG)
