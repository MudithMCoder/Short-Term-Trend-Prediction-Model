"""Model table (OHLC + 5 indicators, no new columns), per-window normalisation, windows and scaler (CLAUDE.md 4.4-4.5)."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler


def build_model_table(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """FEATURES + label/label_name + is_labeled/in_main_year, from window-1 history rows through the main year."""
    feats, W = cfg["features"]["FEATURES"], cfg["features"]["window"]
    start, end = pd.Timestamp(cfg["data"]["start"]), pd.Timestamp(cfg["data"]["end"])
    history = df.index[df.index < start][-(W - 1):]
    out = df.loc[history.min() if len(history) else start:end, feats + ["label", "label_name"]].copy()

    in_main = (out.index >= start) & (out.index <= end)
    nan_rows = out[feats].isna().any(axis=1)
    if (nan_rows & in_main).any():
        raise ValueError(f"NaN features in the main year: {[str(x.date()) for x in out.index[nan_rows & in_main]]}")
    out = out[~nan_rows]
    in_main = (out.index >= start) & (out.index <= end)
    n_hist = int((~in_main).sum())
    if n_hist != W - 1:  # fewer would leave the first main-year window short
        raise ValueError(f"Need {W - 1} valid history rows before {start.date()}, got {n_hist}.")

    out["label"] = out["label"].astype("Int64")
    out["is_labeled"] = out["label"].notna()
    out["in_main_year"] = in_main
    print(f"history rows: {n_hist}, main-year rows: {int(in_main.sum())}, "
          f"labelled main-year rows: {int((out['is_labeled'] & in_main).sum())}")
    return out


def normalize_window(window, cfg: dict) -> np.ndarray:
    """New array: PRICE_SCALED columns / the window's last Close; ROC10 and WILLR unchanged. Input untouched."""
    feats = cfg["features"]["FEATURES"]
    if isinstance(window, pd.DataFrame) and list(window.columns) != feats:
        raise ValueError(f"Window columns must be FEATURES in order: {feats}")
    x = np.array(window, dtype=float)  # always a copy
    if x.ndim != 2 or x.shape[1] != len(feats):
        raise ValueError(f"Window must be (W, {len(feats)}), got {x.shape}")
    last_close = x[-1, feats.index("Close")]
    if not last_close > 0:  # also catches NaN
        raise ValueError(f"Last Close must be > 0, got {last_close}")
    x[:, [feats.index(c) for c in cfg["features"]["PRICE_SCALED"]]] /= last_close
    return x


def make_windows(tbl: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """One normalised (W, F) window per main-year date d (rows d-W+1..d). y = class id, or -1 if unlabelled."""
    W, feats = cfg["features"]["window"], cfg["features"]["FEATURES"]
    if not (tbl.index.to_series().diff().iloc[1:] == pd.Timedelta(days=1)).all():
        raise ValueError("Table index is not a gap-free daily calendar: positional windows would span wrong dates.")
    pos = np.flatnonzero(tbl["in_main_year"].to_numpy())
    if len(pos) and pos[0] < W - 1:
        raise ValueError(f"First main-year window needs {W - 1} history rows, table has {pos[0]}.")
    vals = tbl[feats].to_numpy(dtype=float)
    X = np.stack([normalize_window(vals[p - W + 1:p + 1], cfg) for p in pos])
    y = tbl["label"].iloc[pos].fillna(-1).astype("int64").to_numpy()  # -1: no future prices yet, traded never trained
    return X, y, tbl.index[pos]


def fit_scaler(X: np.ndarray, dates: pd.DatetimeIndex, cfg: dict) -> RobustScaler:
    """Fit RobustScaler on the cells of windows whose target is in the meta-training region only (no test leakage)."""
    start, end = pd.Timestamp(cfg["data"]["start"]), pd.Timestamp(cfg["timeline"]["meta_train_end"])
    region = (dates >= start) & (dates <= end)
    if not region.any():
        raise ValueError(f"No windows with targets in {start.date()} .. {end.date()}.")
    cells = X[region].reshape(-1, X.shape[2])
    print(f"scaler fit on {int(region.sum())} windows = {len(cells)} cells, "
          f"targets {dates[region][0].date()} .. {dates[region][-1].date()}")
    return RobustScaler().fit(cells)


def apply_scaler(X: np.ndarray, scaler: RobustScaler, clip: float) -> np.ndarray:
    """Scale (N, W, F) per feature, clip to [-clip, clip], return a new float32 array."""
    n, w, f = X.shape
    return np.clip(scaler.transform(X.reshape(-1, f)), -clip, clip).reshape(n, w, f).astype(np.float32)
