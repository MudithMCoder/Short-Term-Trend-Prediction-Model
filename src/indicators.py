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


def macd(close: pd.Series, fast: int, slow: int) -> pd.Series:
    """MACD line = EMA(fast) - EMA(slow). Signal/histogram are not computed: not model features."""
    return ema(close, fast) - ema(close, slow)


def roc(close: pd.Series, n: int) -> pd.Series:
    """Rate of change in percent over n days."""
    return 100 * (close / close.shift(n) - 1)


def willr(df: pd.DataFrame, n: int) -> pd.Series:
    """Williams %R in [-100, 0]; NaN when the n-day range is flat (no division by zero)."""
    hh, ll = df["High"].rolling(n).max(), df["Low"].rolling(n).min()
    return -100 * (hh - df["Close"]) / (hh - ll).replace(0, np.nan)


def mom(close: pd.Series, n: int) -> pd.Series:
    """Momentum: price change over n days (USD)."""
    return close - close.shift(n)


def sma(s: pd.Series, n: int) -> pd.Series:
    """Simple moving average over the last n rows; NaN until n observations."""
    return s.rolling(n, min_periods=n).mean()


def cci(df: pd.DataFrame, n: int) -> pd.Series:
    """Commodity Channel Index: (TP - SMA_n(TP)) / (0.015 * mean absolute deviation of TP); flat window -> NaN."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    mad = tp.rolling(n, min_periods=n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma(tp, n)) / (0.015 * mad.replace(0, np.nan))


def smi(df: pd.DataFrame, n: int, s1: int, s2: int) -> pd.Series:
    """Stochastic Momentum Index, about [-100, 100]: double-smoothed close-to-midpoint over half the range."""
    hh, ll = df["High"].rolling(n, min_periods=n).max(), df["Low"].rolling(n, min_periods=n).min()
    d, r = df["Close"] - (hh + ll) / 2, hh - ll
    return 100 * ema(ema(d, s1), s2) / (0.5 * ema(ema(r, s1), s2)).replace(0, np.nan)  # zero range -> NaN


def add_indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return a copy of df with the 5 model indicators."""
    p = cfg["indicators"]
    out = df.copy()
    out["ATR"] = atr(df, p["atr"])
    out["EMA20"] = ema(df["Close"], p["ema"])
    out["MACD"] = macd(df["Close"], *p["macd"])
    out["ROC10"] = roc(df["Close"], p["roc"])
    out["WILLR"] = willr(df, p["willr"])
    return out


TABLE2_FAMILIES = {  # paper Table II by family (CLAUDE.md 4.2); the model keeps one per family (MODEL_INDICATORS)
    "volatility": ["ATR"], "trend": ["EMA20", "MA5", "MA10"], "momentum": ["MACD", "MOM6", "MOM12"],
    "rate of change": ["ROC10"], "oscillators": ["WILLR", "CCI", "SMI"]}


def table2_scale_free(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """All 11 Table II indicators in scale-free form (selection diagram only), so BTC's price level cannot drive
    their correlations. USD-valued ones are divided by Close; MAs and EMA become distance from Close."""
    p, q, c = cfg["indicators"], cfg["indicators"]["corr_only"], df["Close"]
    (m1, m2), (a1, a2) = q["mom"], q["ma"]
    return pd.DataFrame({
        "ATR": atr(df, p["atr"]) / c, "EMA20": ema(c, p["ema"]) / c - 1,
        "MOM6": mom(c, m1) / c, "MOM12": mom(c, m2) / c,
        "MA5": sma(c, a1) / c - 1, "MA10": sma(c, a2) / c - 1,
        "CCI": cci(df, q["cci"]), "MACD": macd(c, *p["macd"]) / c, "SMI": smi(df, *q["smi"]),
        "ROC10": roc(c, p["roc"]), "WILLR": willr(df, p["willr"])}, index=df.index)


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
