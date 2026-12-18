"""Technical indicators in plain pandas (paper Table II). Every value uses only the current and past rows."""
import numpy as np
import pandas as pd

MODEL_INDICATORS = ["ATR", "EMA20", "MACD", "ROC10", "WILLR"]  # the 5 model features (CLAUDE.md 4.2)


def ema(s: pd.Series, n: int) -> pd.Series:
    """EMA, span n; NaN until n observations so warm-up length is visible."""
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    """Average True Range with Wilder smoothing (EMA, alpha = 1/n)."""
    prev_c = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_c).abs(), (df["Low"] - prev_c).abs()],
                   axis=1).max(axis=1)  # skipna: first day has no prev close, so TR = H - L
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def macd(close: pd.Series, fast: int, slow: int, signal: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line, histogram."""
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def roc(close: pd.Series, n: int) -> pd.Series:
    """Rate of change in percent over n days."""
    return 100 * (close / close.shift(n) - 1)


def willr(df: pd.DataFrame, n: int) -> pd.Series:
    """Williams %R in [-100, 0]; NaN when the n-day range is flat (no division by zero)."""
    hh, ll = df["High"].rolling(n).max(), df["Low"].rolling(n).min()
    return -100 * (hh - df["Close"]) / (hh - ll).replace(0, np.nan)


def add_indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return a copy of df with the 5 model indicators plus MACD signal/histogram for diagnostics."""
    p = cfg["indicators"]
    out = df.copy()
    out["ATR"] = atr(df, p["atr"])
    out["EMA20"] = ema(df["Close"], p["ema"])
    out["MACD"], out["MACD_signal"], out["MACD_hist"] = macd(df["Close"], *p["macd"])
    out["ROC10"] = roc(df["Close"], p["roc"])
    out["WILLR"] = willr(df, p["willr"])
    return out


def warmup_report(df: pd.DataFrame, cols: list[str], main_start) -> pd.DataFrame:
    """First valid date per column; raise if any column is not fully valid from main_start on."""
    main_start = pd.Timestamp(main_start)
    rep = pd.DataFrame({"first_valid": [df[c].first_valid_index() for c in cols]}, index=cols)
    rep["warmup_rows_before_valid"] = [int((df.index < d).sum()) for d in rep["first_valid"]]
    rep["nan_in_main_year"] = [int(df.loc[main_start:, c].isna().sum()) for c in cols]
    bad = rep[(rep["first_valid"] > main_start) | (rep["nan_in_main_year"] > 0)]
    if not bad.empty:
        raise ValueError(f"Indicators not valid from {main_start.date()}: {list(bad.index)}. "
                         f"Increase data.warmup_days or check the input.\n{bad}")
    return rep


def drop_warmup_nans(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the leading rows where any indicator is still warming up (NaN).

    Raises if a NaN appears after that point: dropping it would leave a gap in the daily calendar.
    """
    first_all_valid = df.apply(pd.Series.first_valid_index).max()
    out = df.loc[first_all_valid:]
    bad = out.index[out.isna().any(axis=1)]
    if len(bad):
        raise ValueError(f"NaN after warm-up on {[str(d.date()) for d in bad]}; not dropping (would leave gaps).")
    return out
