"""Evaluation of saved test-month predictions (CLAUDE.md 4.11; paper IV-C and Table VI). Trains and chooses nothing."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from src.finetune import VARIANTS, majority_floor
from src.labels import CLASS_NAMES
from src.tasks import DAY, build_timeline, train_eval_split

LABELS = list(CLASS_NAMES)
PAIRS = [("META-UNI-CNN", "UNI-CNN"), ("META-IND-CNN", "IND-CNN")]
COMPARE_METRICS = ["macro_f1", "accuracy", "two_level_acc"]


def labelled(preds: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Drop y_true == -1 rows; they must be exactly the last K days of the year (no labels need post-year closes)."""
    K, end = cfg["labels"]["K"], pd.Timestamp(cfg["data"]["end"])
    dropped = set(pd.to_datetime(preds.loc[preds["y_true"] < 0, "date"]))
    expected = set(pd.date_range(end - (K - 1) * DAY, end))
    assert dropped <= expected and (not dropped or dropped == expected), f"unexpected unlabelled dates: {sorted(dropped)}"
    out = preds[preds["y_true"] >= 0].reset_index(drop=True)
    assert (out["y_true"] >= 0).all()
    return out


def two_level(ids) -> np.ndarray:
    """Table VI merge: fall_plus/fall -> 0 (fall), rise/rise_plus -> 1 (rise); the trading rule buys on rise too."""
    return (np.asarray(ids) >= 2).astype(int)


def metrics(y_true, y_pred) -> dict:
    """Paper metrics + macro-F1 (primary) + 2-level accuracy + per-class recall, over labelled targets only."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if (y_true < 0).any():
        raise ValueError("unlabelled targets (y_true == -1) must never be scored")
    recall = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    present = np.isin(LABELS, y_true)  # balanced accuracy = mean recall over classes present (sklearn's definition)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
            "balanced_accuracy": float(recall[present].mean()),
            "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
            "two_level_acc": float((two_level(y_true) == two_level(y_pred)).mean())} | \
        {f"recall_{CLASS_NAMES[c]}": float(r) for c, r in zip(LABELS, recall)}


def metrics_table(preds: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per variant/seed metrics on all labelled test days pooled, summary mean/std over seeds in VARIANTS order)."""
    per_seed = pd.DataFrame([{"variant": v, "seed": s, **metrics(g["y_true"], g["y_pred"]), "n": len(g)}
                             for (v, s), g in preds.groupby(["variant", "seed"])])
    g = per_seed.drop(columns=["seed", "n"]).groupby("variant")
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).reindex(VARIANTS)
    summary["is_headline"] = summary.index == cfg["finetune"]["headline"]
    return per_seed, summary


def monthly_metrics(preds: pd.DataFrame) -> pd.DataFrame:
    """Accuracy, macro-F1, 2-level accuracy and n per variant, seed and month."""
    keep = ["accuracy", "macro_f1", "two_level_acc"]
    rows = []
    for (v, s, m), g in preds.groupby(["variant", "seed", "month"]):
        r = metrics(g["y_true"], g["y_pred"])
        rows.append({"variant": v, "seed": s, "month": m, **{k: r[k] for k in keep}, "n": len(g)})
    return pd.DataFrame(rows)


def confusion(preds: pd.DataFrame, variant: str, seeds: list[int]) -> np.ndarray:
    """4x4 counts (rows = true class, cols = predicted), summed over seeds."""
    sub = preds[(preds["variant"] == variant) & preds["seed"].isin(seeds)]
    return sum(confusion_matrix(g["y_true"], g["y_pred"], labels=LABELS) for _, g in sub.groupby("seed"))


def pred_distribution(preds: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Share of each predicted class per variant/seed, plus the true shares; collapsed = one class >= collapse_share."""
    share = lambda ids: np.bincount(ids, minlength=len(LABELS)) / len(ids)  # noqa: E731
    rows = []
    for (v, s), g in preds.groupby(["variant", "seed"]):
        p = share(g["y_pred"])
        rows.append({"variant": v, "seed": s, **{CLASS_NAMES[c]: p[c] for c in LABELS},
                     "collapsed": bool(p.max() >= cfg["evaluate"]["collapse_share"])})
    days = preds.drop_duplicates("date")
    t = share(days["y_true"])
    rows.append({"variant": "true labels", "seed": np.nan, **{CLASS_NAMES[c]: t[c] for c in LABELS}, "collapsed": False})
    return pd.DataFrame(rows)


def _macro_f1_counts(cm: np.ndarray) -> np.ndarray:
    """Macro-F1 from (..., 4, 4) confusion counts; 0/0 -> 0, as sklearn with zero_division=0."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = 2 * tp + (cm.sum(-2) - tp) + (cm.sum(-1) - tp)
    return np.divide(2 * tp, denom, out=np.zeros(denom.shape), where=denom > 0).mean(-1)


def _boot_stat(y: np.ndarray, p: np.ndarray, idx: np.ndarray, metric: str) -> np.ndarray:
    """Metric for each seed (rows of p) and each resample (rows of idx) -> (n_seeds, n_resamples)."""
    yb, pb = y[idx], p[:, idx]  # (B, n), (S, B, n)
    if metric == "accuracy":
        return (pb == yb).mean(-1)
    if metric == "two_level_acc":
        return (two_level(pb) == two_level(yb)).mean(-1)
    k = len(LABELS)  # macro_f1: one bincount over all (seed, resample) blocks, vectorised for speed
    S, B, n = pb.shape
    codes = (yb * k + pb) + (k * k) * np.arange(S * B).reshape(S, B, 1)
    return _macro_f1_counts(np.bincount(codes.ravel(), minlength=S * B * k * k).reshape(S, B, k, k))


def meta_vs_baseline(preds: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per pair and metric: seed-averaged META - baseline difference, paired day-bootstrap 95% CI, per-month wins."""
    e = cfg["evaluate"]
    preds = preds.sort_values("date")
    arr = {(v, s): g for (v, s), g in preds.groupby(["variant", "seed"])}
    seeds = sorted(preds["seed"].unique())
    days = arr[next(iter(arr))]["date"].to_numpy()
    assert all(np.array_equal(g["date"].to_numpy(), days) for g in arr.values()), "variants/seeds cover different days"
    y = arr[next(iter(arr))]["y_true"].to_numpy()
    if (y < 0).any():
        raise ValueError("unlabelled targets (y_true == -1) must never be scored")
    P = {v: np.stack([arr[(v, s)]["y_pred"].to_numpy() for s in seeds]) for v in VARIANTS}
    rng = np.random.default_rng(e["boot_seed"])
    idx = rng.integers(0, len(y), size=(e["n_boot"], len(y)))  # same resampled days for META, baseline and all seeds
    full = np.arange(len(y))[None, :]
    monthly = monthly_metrics(preds).groupby(["variant", "month"])[COMPARE_METRICS].mean()
    rows = []
    for meta, base in PAIRS:
        for m in COMPARE_METRICS:
            pm, pb = _boot_stat(y, P[meta], full, m).mean(), _boot_stat(y, P[base], full, m).mean()
            boot = _boot_stat(y, P[meta], idx, m).mean(0) - _boot_stat(y, P[base], idx, m).mean(0)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            mm, mb = monthly.loc[meta, m], monthly.loc[base, m]
            tie = np.isclose(mm, mb)
            rows.append({"meta": meta, "baseline": base, "metric": m,
                         "meta_mean": pm, "baseline_mean": pb, "diff": pm - pb,
                         "ci_low": lo, "ci_high": hi, "months_meta_higher": int(((mm > mb) & ~tie).sum()),
                         "months_equal": int(tie.sum()), "months_meta_lower": int(((mm < mb) & ~tie).sum()),
                         "verdict": "META better" if lo > 0 else "baseline better" if hi < 0 else "no clear difference"})
    return pd.DataFrame(rows)


def floors(preds: pd.DataFrame, cfg: dict, dates: pd.DatetimeIndex, y: np.ndarray) -> pd.DataFrame:
    """Majority-class floor (per test month + pooled), always-fall, and the 2-level majority-direction floor."""
    mf = majority_floor(cfg, dates, y).set_index("block")
    name_to_id = {n: c for c, n in CLASS_NAMES.items()}
    tl = build_timeline(cfg)
    rows, y_all, maj_all, dir_all = [], [], [], []
    for _, b in tl[tl["name"].str.startswith("test ")].iterrows():
        tr, ev = train_eval_split(dates, y, b["eval_start"], b["eval_end"], cfg)
        maj = name_to_id[mf.loc[b["name"], "majority"]]
        direction = int(two_level(y[tr]).mean() >= 0.5)  # majority direction of the UNI training labels
        y_ev = y[ev]
        y_all.append(y_ev)
        maj_all.append(np.full(len(ev), maj))
        dir_all.append(np.full(len(ev), direction))
        m = metrics(y_ev, np.full(len(ev), maj))
        rows.append({"floor": "majority class", "block": b["name"], "accuracy": m["accuracy"],
                     "macro_f1": m["macro_f1"], "two_level_acc": m["two_level_acc"], "n": len(ev)})
        rows.append({"floor": "majority direction (2-level)", "block": b["name"],
                     "two_level_acc": float((two_level(y_ev) == direction).mean()), "n": len(ev)})
    y_all, maj_all, dir_all = (np.concatenate(a) for a in (y_all, maj_all, dir_all))
    m = metrics(y_all, maj_all)
    rows.append({"floor": "majority class", "block": "pooled", "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                 "two_level_acc": m["two_level_acc"], "n": len(y_all)})
    rows.append({"floor": "majority direction (2-level)", "block": "pooled",
                 "two_level_acc": float((two_level(y_all) == dir_all).mean()), "n": len(y_all)})
    test_days = preds.drop_duplicates("date")["y_true"].to_numpy()
    fall = name_to_id["fall"]
    m = metrics(test_days, np.full(len(test_days), fall))
    rows.append({"floor": "always fall", "block": "pooled", "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                 "two_level_acc": m["two_level_acc"], "n": len(test_days)})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, decimals: int = 3) -> str:
    """Markdown pipe table; <m>_mean/<m>_std column pairs become 'a ± b' cells (no tabulate dependency)."""
    fmt = lambda x: "" if pd.isna(x) else f"{x:.{decimals}f}" if isinstance(x, float) else str(x)  # noqa: E731
    cols = {}
    for c in df.columns:
        base = c.removesuffix("_mean")
        if c.endswith("_mean") and f"{base}_std" in df:
            cols[base] = [f"{m:.{decimals}f} ± {s:.{decimals}f}" for m, s in zip(df[c], df[f"{base}_std"])]
        elif not (c.endswith("_std") and f"{c.removesuffix('_std')}_mean" in df):
            cols[c] = [fmt(x) for x in df[c]]
    t = pd.DataFrame(cols)
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in t.astype(str).itertuples(index=False)])
