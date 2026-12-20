"""Phase 9 backtest: next-open fills, trading rules, costs, sizing, random-timing shifts, inference (CLAUDE.md 4.12)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import main as m
from src.config import load_config

ROOT = Path(__file__).resolve().parents[1]
FP, F, R, RP = m.FALL_PLUS, m.FALL, m.RISE, m.RISE_PLUS
BT_CFG = {"backtest": {"cash": 10_000, "spread": 0.0, "commission": 0.001, "margin": 1.0,
                       "fractional_unit": 1e-8}}


def ohlcv(opens) -> pd.DataFrame:
    o = np.asarray(opens, dtype=float)
    return pd.DataFrame({"Open": o, "High": o * 1.01, "Low": o * 0.99, "Close": o, "Volume": 1e9},
                        index=pd.date_range("2026-05-01", periods=len(o), freq="D", name="Date"))


def run(opens, target):
    df = ohlcv(opens)
    return m.run_backtest(df, pd.Series(target, index=df.index), BT_CFG)


def test_signal_fills_at_next_open():
    opens = 100_000 + 1_000 * np.arange(8)
    trades = run(opens, [0, 1, 1, 0, 0, 0, 0, 0])["_trades"]
    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["EntryBar"] == 2 and t["EntryPrice"] == pytest.approx(opens[2])  # signal at bar 1 close
    assert t["ExitBar"] == 4 and t["ExitPrice"] == pytest.approx(opens[4])  # exit signal at bar 3 close


@pytest.mark.parametrize("seq, expected_last", [
    ([R], 1), ([R, F], 1), ([R, F, F], 0), ([R, F, R, F], 1), ([R, FP, F], 0), ([R, RP], 0), ([RP], 0), ([F], 0),
])
def test_rise_hold_hand_cases(seq, expected_last):
    assert m.target_positions(seq, "rise_hold")[-1] == expected_last


def test_rise_hold_full_path_and_unlabelled_days():
    assert m.target_positions([F, R, F, -1, F, R], "rise_hold").tolist() == [0, 1, 1, 1, 0, 1]  # -1 keeps the count


def test_rise_any_long_exactly_on_rise_classes():
    y = [FP, F, R, RP, F, RP]
    assert m.target_positions(y, "rise_any").tolist() == [0, 0, 1, 1, 0, 1]


def test_round_trip_commission_on_flat_price():
    st = run([100_000] * 8, [0, 1, 1, 0, 0, 0, 0, 0])
    assert st["# Trades"] == 1
    assert st["Return [%]"] == pytest.approx(-0.2, abs=0.01)  # 2 fills x 0.1%


def test_fractional_size_below_one_btc():
    size = run([100_000] * 8, [0, 1, 1, 1, 1, 1, 1, 1])["_trades"]["Size"].iloc[0]
    assert 0 < size < 1  # 10k USD buys ~0.1 BTC; whole-unit sizing could not trade at all


def test_circular_shift_keeps_exposure_and_entries():
    a = (np.random.default_rng(0).random(60) < 0.3).astype(int)
    entries = lambda x: int(((x == 1) & (np.roll(x, 1) == 0)).sum())  # noqa: E731  0->1 on the cycle
    for k in range(1, len(a)):
        s = np.roll(a, k)
        assert s.sum() == a.sum() and entries(s) == entries(a)


# ---------- integration (real saved files) ----------

def _cfg():
    for p in ("models/manifest.json", "results/predictions.csv", "models/scaler.joblib"):
        if not (ROOT / p).exists():
            pytest.skip(f"{p} not built yet")
    return load_config(ROOT / "config.yaml")


@pytest.fixture(scope="module")
def full_feats():
    return m.load_features(_cfg())


def test_inference_matches_phase7_predictions(full_feats):
    cfg = _cfg()
    got = m.model_predictions(cfg, "META-UNI-CNN", 1, "oos", full_feats)
    ref = pd.read_csv(cfg["results"]["predictions_path"], parse_dates=["date"])
    ref = ref[(ref["variant"] == "META-UNI-CNN") & (ref["seed"] == 1)].sort_values("date")
    assert got["date"].tolist() == ref["date"].tolist()
    assert np.array_equal(got["y_pred"], ref["y_pred"])


def test_no_look_ahead_truncated_csv(full_feats):
    cfg = _cfg()
    cut = pd.Timestamp("2026-06-15")
    raw = pd.read_csv(cfg["data"]["raw_path"], index_col="Date", parse_dates=True)
    short = m.model_predictions(cfg, "UNI-CNN", 0, "oos", m.load_features(cfg, raw.loc[:cut]))
    full = m.model_predictions(cfg, "UNI-CNN", 0, "oos", full_feats)
    june = lambda df: df[(df["date"] >= "2026-06-01") & (df["date"] <= cut)].reset_index(drop=True)  # noqa: E731
    assert short["date"].max() == cut and len(june(short)) == 15
    assert june(short)["y_pred"].tolist() == june(full)["y_pred"].tolist()


def test_full_year_in_sample_part_uses_may_model(full_feats):
    cfg = _cfg()
    fy = m.model_predictions(cfg, "UNI-CNN", 0, "full", full_feats)
    is_end = pd.Timestamp(cfg["backtest"]["in_sample_end"])
    ins = fy[fy["date"] <= is_end]
    assert fy["date"].min() == pd.Timestamp(cfg["backtest"]["periods"]["full"][0])
    assert ins["in_sample"].all() and (ins["month_model"] == "2026-05").all()
    assert not fy.loc[fy["date"] > is_end, "in_sample"].any()
    assert m.model_predictions(cfg, "UNI-CNN", 0, "oos", full_feats)["date"].min() == pd.Timestamp("2026-05-01")
