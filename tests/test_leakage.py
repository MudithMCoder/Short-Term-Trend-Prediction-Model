"""Checkable items of the CLAUDE.md section 5 leakage checklist."""
import numpy as np
import pandas as pd

from src.features import fit_scaler, make_windows, normalize_window
from tests.test_features import CFG, FEATURES, model_table
from tests.test_indicators import random_walk


def test_item3_window_ends_at_target():
    tbl = model_table()
    X, _, dates = make_windows(tbl, CFG)
    for i in [0, 15, len(dates) - 1]:
        d = dates[i]
        expected = normalize_window(tbl.loc[d - pd.Timedelta(days=13):d, FEATURES], CFG)  # by date, not position
        assert np.array_equal(X[i], expected)
        assert X[i, -1, FEATURES.index("Close")] == 1.0


def test_item9_no_warmup_target_and_last_k_unlabelled():
    _, y, dates = make_windows(model_table(), CFG)
    assert dates.min() == pd.Timestamp(CFG["data"]["start"])
    assert (y[-CFG["labels"]["K"]:] == -1).all()


def test_item1_truncation():
    df = random_walk()
    t = 60  # 2026-03-02, inside the synthetic main year
    X_full, _, d_full = make_windows(model_table(df), CFG)
    X_cut, _, d_cut = make_windows(model_table(df.iloc[:t + 1]), CFG)  # data ends at day t
    assert d_cut[-1] == df.index[t]
    assert np.array_equal(X_cut[-1], X_full[d_full.get_loc(df.index[t])])  # X only: labels near t look forward


def test_item5_scaler_ignores_windows_after_region():
    X, _, dates = make_windows(model_table(), CFG)
    after = dates > pd.Timestamp(CFG["timeline"]["meta_train_end"])
    base = fit_scaler(X, dates, CFG)

    X_after = X.copy()
    X_after[after] *= 7
    s = fit_scaler(X_after, dates, CFG)
    assert np.array_equal(s.center_, base.center_) and np.array_equal(s.scale_, base.scale_)

    X_region = X.copy()
    X_region[~after] *= 7
    s = fit_scaler(X_region, dates, CFG)
    assert not np.allclose(s.center_, base.center_)
