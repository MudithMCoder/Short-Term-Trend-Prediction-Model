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


# --- item 4 (K-day gap at every boundary), 6 and 7: tasks and splits ---
from src.tasks import build_timeline, last_train_target, make_tasks, split_meta_validation, train_eval_split  # noqa: E402
from tests.test_tasks import CFG as TASK_CFG, DATES, Y  # noqa: E402

K = TASK_CFG["labels"]["K"]
TL = build_timeline(TASK_CFG).set_index("name")
MOCK_START = TL.loc["mock 2026-04", "eval_start"]
FIRST_TEST = TL.loc["test 2026-05", "eval_start"]


def all_targets(t: dict) -> pd.DatetimeIndex:
    return DATES[np.r_[t["support_idx"], t["query_idx"]]]


def test_item4_support_query_gap():
    for t in make_tasks(DATES, Y, last_train_target(FIRST_TEST, K), TASK_CFG):
        assert DATES[t["support_idx"]].max() <= last_train_target(t["query_start"], K)


def test_item4_run_a_train_vs_meta_validation():
    train, val, _ = split_meta_validation(make_tasks(DATES, Y, last_train_target(MOCK_START, K), TASK_CFG), TASK_CFG)
    limit = last_train_target(val[0]["query_start"], K)
    val_query = set(DATES[np.concatenate([t["query_idx"] for t in val])])
    for t in train:
        assert all_targets(t).max() <= limit
        assert not set(all_targets(t)) & val_query


def test_item4_run_a_vs_mock_and_run_b_vs_test():
    for end in (last_train_target(MOCK_START, K), last_train_target(FIRST_TEST, K)):
        assert all(all_targets(t).max() <= end for t in make_tasks(DATES, Y, end, TASK_CFG))
    assert TL.loc["run_a", "train_end"] == last_train_target(MOCK_START, K)
    assert TL.loc["run_b", "train_end"] == last_train_target(FIRST_TEST, K)


def test_item4_finetune_vs_eval_and_mock_labels():
    for _, row in TL.dropna(subset=["eval_start"]).iterrows():
        for recent in (None, 30, 45, 60, 90):
            tr, ev = train_eval_split(DATES, Y, row["eval_start"], row["eval_end"], TASK_CFG, recent)
            assert DATES[tr].max() <= last_train_target(row["eval_start"], K)
            assert not set(tr) & set(ev)
    assert TL.loc["mock 2026-04", "eval_end"] <= last_train_target(FIRST_TEST, K)  # mock labels use no test closes


def test_item7_chronological_order():
    for t in make_tasks(DATES, Y, last_train_target(FIRST_TEST, K), TASK_CFG):
        assert (np.diff(t["support_idx"]) > 0).all() and (np.diff(t["query_idx"]) > 0).all()
    tr, ev = train_eval_split(DATES, Y, FIRST_TEST, TL.loc["test 2026-05", "eval_end"], TASK_CFG, None)
    assert (np.diff(tr) > 0).all() and (np.diff(ev) > 0).all()


# --- items 4-6: fine-tuning (Phase 7) ---
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

import src.finetune as ft  # noqa: E402
from src.config import load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_items4_6_mock_selection_uses_only_pre_test_data_and_run_a_phi(monkeypatch, tmp_path):
    cfg = TASK_CFG | {"seeds": [0, 1], "finetune": {"epochs": [10, 30], "recent_days": [30, 90]},
                      "results": {"mock_path": str(tmp_path / "mock.csv")}}
    Xt = torch.arange(len(DATES), dtype=torch.float32).view(-1, 1, 1)  # each window carries its own index
    seen = []

    def fake_finetune(init_state, X_train, y_train, epochs, cfg, seed):
        seen.append({"init": init_state, "seed": seed, "train": DATES[X_train[:, 0, 0].long().numpy()]})
        return None

    def fake_predict(model, X):
        seen[-1]["eval"] = DATES[X[:, 0, 0].long().numpy()]
        return np.zeros(len(X), dtype=int), np.full((len(X), 4), 0.25)

    def no_run_b(path, *a, **k):
        raise AssertionError(f"mock month must not load {path}")

    monkeypatch.setattr(ft, "finetune", fake_finetune)
    monkeypatch.setattr(ft, "predict", fake_predict)
    monkeypatch.setattr(torch, "load", no_run_b)
    run_a = {s: {"run_a_phi_seed": s} for s in cfg["seeds"]}
    ft.mock_selection(cfg, Xt, torch.tensor(Y), DATES, Y, run_a)

    assert len(seen) == 2 * 2 * 2 * 2 + 2 * 2 * 2  # IND variants x epochs x recent_days x seeds + UNI
    for s in seen:
        assert s["train"].max() <= pd.Timestamp("2026-03-28") and s["eval"].max() <= pd.Timestamp("2026-04-27")
        assert s["init"] is None or s["init"] is run_a[s["seed"]]
    assert sum(s["init"] is not None for s in seen) == len(seen) // 2  # META variants are half of the runs


def test_items4_5_manifest_gaps_and_init():
    path = ROOT / "models/manifest.json"
    if not path.exists():
        pytest.skip("models/manifest.json not built yet (Phase 7 test months)")
    cfg, entries = load_config(ROOT / "config.yaml"), json.loads(path.read_text())
    K = cfg["labels"]["K"]
    assert len(entries) == len(ft.VARIANTS) * len(cfg["seeds"]) * len(cfg["timeline"]["test_months"])
    for e in entries:
        month_start = pd.Timestamp(e["month"])
        assert pd.Timestamp(e["train_end"]) <= last_train_target(month_start, K) < pd.Timestamp(e["eval_start"])
        assert pd.Timestamp(e["eval_start"]) == month_start
        assert e["init"] == (f"run_b_phi_seed{e['seed']}" if ft.is_meta(e["variant"]) else "random")


def test_item9_predictions_unlabelled_rows_never_scored():
    path = ROOT / "results/predictions.csv"
    if not path.exists():
        pytest.skip("results/predictions.csv not built yet (Phase 7 test months)")
    cfg = load_config(ROOT / "config.yaml")
    z = np.load(ROOT / cfg["data"]["windows_path"])
    y_by_date = pd.Series(z["y"], index=pd.DatetimeIndex(z["dates"]))
    pred = pd.read_csv(path, parse_dates=["date"])
    assert (pred["y_true"].to_numpy() == y_by_date.loc[pred["date"]].to_numpy()).all()
    assert (pred["y_true"] == -1).any()  # Nov 28-30 are predicted (for the backtest) ...
    for _, g in pred.groupby(["variant", "seed"]):
        lab = g[g["y_true"] >= 0]
        assert ft.score(g["y_true"], g["y_pred"], g[ft.PROB_COLS].to_numpy()) == \
            ft.score(lab["y_true"], lab["y_pred"], lab[ft.PROB_COLS].to_numpy())  # ... but never scored
