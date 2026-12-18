"""Download, cache and validate daily OHLCV data from Yahoo Finance."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]  # backtesting.py column names


def download_ohlcv(ticker: str, interval: str, start, end) -> pd.DataFrame:
    """Download [start, end] (both inclusive) with raw, unadjusted prices."""
    end_excl = pd.Timestamp(end) + pd.Timedelta(days=1)  # yfinance treats end as exclusive
    df = yf.download(ticker, start=pd.Timestamp(start), end=end_excl, interval=interval,
                     auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker} {start}..{end}")
    if isinstance(df.columns, pd.MultiIndex):  # yfinance adds a ticker level even for one ticker
        df.columns = df.columns.get_level_values(0)
    df = df[COLUMNS]
    df.columns.name = None  # drop yfinance's "Price" level name so cache loads look identical
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df.index.name = "Date"
    return df


def load_or_download(path: str, force_refresh: bool, ticker: str, interval: str,
                     start, end, warmup_days: int) -> pd.DataFrame:
    """Load the cached raw CSV, or download (warm-up included) and cache it."""
    path = Path(path)
    if path.exists() and not force_refresh:
        return pd.read_csv(path, index_col="Date", parse_dates=True)
    first = pd.Timestamp(start) - pd.Timedelta(days=warmup_days)
    df = download_ohlcv(ticker, interval, first, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    meta = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "yfinance_version": yf.__version__, "ticker": ticker, "interval": interval,
            "start": str(first.date()), "end": str(pd.Timestamp(end).date())}
    Path(f"{path}.meta.json").write_text(json.dumps(meta, indent=2))
    return df


def validate_ohlcv(df: pd.DataFrame, start, end, warmup_days: int) -> tuple[pd.DataFrame, dict]:
    """Check raw OHLCV; fix only by sorting, de-duplicating and forward-filling missing days.

    Returns (clean_df, report). Never raises: callers decide what to do with report["ok"].
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    calendar = pd.date_range(start - pd.Timedelta(days=warmup_days), end, freq="D", name="Date")
    report = {"rows_in": len(df), "was_sorted": bool(df.index.is_monotonic_increasing)}

    df = df.sort_index()
    dup = df.index.duplicated(keep="first")
    report["duplicates_dropped"] = int(dup.sum())
    df = df[~dup]

    report["rows_main_before_fill"] = int(((df.index >= start) & (df.index <= end)).sum())
    report["rows_main_expected"] = len(pd.date_range(start, end, freq="D"))  # crypto trades daily
    report["missing_dates"] = [str(d.date()) for d in calendar.difference(df.index)]
    report["nan_before_fill"] = int(df.isna().sum().sum())
    # ffill only: bfill would copy a future price into the past (look-ahead leakage)
    df = df.reindex(calendar).ffill()
    report["nan_after_fill"] = int(df.isna().sum().sum())  # >0 only if the very first day is missing

    def bad_dates(mask: pd.Series) -> list[str]:
        return [str(d.date()) for d in df.index[mask]]

    report["high_below_open_close"] = bad_dates(df["High"] < df[["Open", "Close"]].max(axis=1))
    report["low_above_open_close"] = bad_dates(df["Low"] > df[["Open", "Close"]].min(axis=1))
    report["non_positive_price"] = bad_dates((df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1))
    report["negative_volume"] = bad_dates(df["Volume"] < 0)
    report["rows_warmup"] = int((df.index < start).sum())
    report["rows_main"] = int((df.index >= start).sum())

    # missing days are fixed by ffill above, so they do not fail ok; unfixable problems do
    report["ok"] = (report["nan_after_fill"] == 0
                    and not report["high_below_open_close"] and not report["low_above_open_close"]
                    and not report["non_positive_price"] and not report["negative_volume"])
    return df, report
