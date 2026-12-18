"""Slope-detection labels (paper section III-A, Table I). The ONLY module that looks forward in time."""
import numpy as np
import pandas as pd

CLASS_NAMES = {0: "fall_plus", 1: "fall", 2: "rise", 3: "rise_plus"}  # bearish -> bullish (CLAUDE.md 4.3)


def compute_slope_labels(close: pd.Series, K: int) -> pd.DataFrame:
    """Label each day d from the K closes before (incl. d) and the K closes after it.

    TARGETS ONLY: every column here uses future prices (negative shifts). Never use any of them as model features.
    The first K-1 rows (no full past window) and the last K rows (no future window) are left unlabelled (NaN).
    """
    b_bar = close.rolling(K).mean()                       # mean of d-K+1 .. d
    f_bar = b_bar.shift(-K)                               # mean of d+1 .. d+K
    mu = close.rolling(2 * K).mean().shift(-K)            # window d-K+1 .. d+K
    sigma = close.rolling(2 * K).std(ddof=0).shift(-K)    # population std, paper eq. 1
    delta = f_bar - b_bar
    code = np.select([(delta > 0) & (close > mu + sigma), delta > 0, (delta < 0) & (close < mu - sigma)],
                     [3, 2, 0], default=1)                # delta == 0 -> fall: "no up-move" means do not buy
    label = pd.Series(code, index=close.index).where(delta.notna()).astype("Int64")
    return pd.DataFrame({"B_bar": b_bar, "F_bar": f_bar, "delta": delta, "mu": mu, "sigma": sigma,
                         "label": label, "label_name": label.map(CLASS_NAMES)})


def add_labels(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (df + label/label_name, diagnostics). Diagnostics stay separate so they never reach the features."""
    lab = compute_slope_labels(df["Close"], cfg["labels"]["K"])
    out = df.copy()
    out["label"], out["label_name"] = lab["label"], lab["label_name"]
    print(f"delta == 0 (labelled fall): {int((lab['delta'] == 0).sum())} days")
    return out, lab.drop(columns=["label", "label_name"])


def label_quality_report(close: pd.Series, Ks: list[int], start, end) -> pd.DataFrame:
    """Per K: class counts/%, label and direction flip rates, mean |delta|/price %, delta == 0 count, on start..end."""
    rows = {}
    for K in Ks:
        lab = compute_slope_labels(close, K).loc[start:end].dropna(subset=["label"])  # full history keeps early B
        counts = lab["label"].value_counts().reindex(list(CLASS_NAMES), fill_value=0)
        up = lab["label"] >= 2
        row = {"n": len(lab)}
        row |= {f"n_{CLASS_NAMES[c]}": int(n) for c, n in counts.items()}
        row |= {f"pct_{CLASS_NAMES[c]}": round(100 * n / len(lab), 1) for c, n in counts.items()}
        row["flip_rate"] = round((lab["label"] != lab["label"].shift()).iloc[1:].mean(), 3)
        row["dir_flip_rate"] = round((up != up.shift()).iloc[1:].mean(), 3)
        row["mean_abs_delta_pct"] = round(100 * (lab["delta"].abs() / close.loc[lab.index]).mean(), 2)
        row["n_delta_zero"] = int((lab["delta"] == 0).sum())
        rows[K] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("K")
