import pandas as pd

from src.data import COLUMNS, validate_ohlcv


def test_validate_fixes_duplicate_and_gap_and_flags_bad_high():
    # 2 warm-up days + 6 main days = 8-day calendar, 2026-01-01 .. 2026-01-08
    dates = pd.to_datetime(["2026-01-02", "2026-01-01", "2026-01-03", "2026-01-03",  # unsorted + duplicate
                            "2026-01-04", "2026-01-06", "2026-01-07", "2026-01-08"])  # 01-05 missing
    df = pd.DataFrame({"Open": 100.0, "High": 110.0, "Low": 90.0, "Close": 105.0, "Volume": 1.0},
                      index=dates)[COLUMNS]
    df.index.name = "Date"
    df.iloc[0, df.columns.get_loc("High")] = 101.0  # 01-02: High < Close
    df.iloc[4, df.columns.get_loc("Close")] = 107.0  # 01-04: distinct row to check the ffill

    clean, rep = validate_ohlcv(df, start="2026-01-03", end="2026-01-08", warmup_days=2)

    assert not rep["was_sorted"]
    assert clean.index.is_monotonic_increasing
    assert rep["duplicates_dropped"] == 1
    assert rep["missing_dates"] == ["2026-01-05"]
    assert clean.loc["2026-01-05"].equals(clean.loc["2026-01-04"])  # filled from the past, not the future
    assert rep["high_below_open_close"] == ["2026-01-02"]
    assert rep["nan_after_fill"] == 0 and not clean.isna().any().any()
    assert rep["rows_main_before_fill"] == 5 and rep["rows_main_expected"] == 6
    assert len(clean) == 8 and rep["rows_warmup"] == 2 and rep["rows_main"] == 6
    assert rep["ok"] is False
