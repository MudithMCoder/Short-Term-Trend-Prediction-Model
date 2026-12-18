"""Model table (OHLC + 5 indicators, no new columns) and per-window normalisation (CLAUDE.md 4.4)."""
import numpy as np
import pandas as pd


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
