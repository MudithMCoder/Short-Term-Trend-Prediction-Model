import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from src.evaluate import (_macro_f1_counts, confusion, labelled, md_table, meta_vs_baseline, metrics, two_level)
from src.finetune import VARIANTS

Y = np.array([0, 1, 1, 2, 2, 2, 3, 1])
P = np.array([0, 1, 2, 2, 2, 1, 2, 1])


def test_metrics_hand_computed():
    m = metrics(Y, P)
    assert m["accuracy"] == pytest.approx(5 / 8)
    # per-class F1: fall_plus 1, fall 2/3, rise 4/7, rise_plus 0 (never predicted, one missed)
    assert m["macro_f1"] == pytest.approx((1 + 2 / 3 + 4 / 7 + 0) / 4)
    assert m["two_level_acc"] == pytest.approx(6 / 8)
    assert m["recall_rise_plus"] == 0 and m["recall_fall_plus"] == 1
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(Y, P))
    # rise_plus predicted but absent from y_true: mean recall over the 3 present classes = (1 + 0.5 + 1) / 3
    assert metrics([0, 1, 1, 2], [0, 1, 3, 2])["balanced_accuracy"] == pytest.approx(2.5 / 3)


def test_two_level_mapping():
    assert two_level([0, 1, 2, 3]).tolist() == [0, 0, 1, 1]


def test_labelled_drops_only_unlabelled_and_metrics_refuses_them():
    cfg = {"labels": {"K": 2}, "data": {"end": "2026-01-10"}}
    dates = pd.date_range("2026-01-01", "2026-01-10")
    y = np.r_[np.arange(8) % 4, -1, -1]
    preds = pd.DataFrame({"date": dates, "y_true": y, "y_pred": 1})
    out = labelled(preds, cfg)
    assert len(out) == 8 and (out["y_true"] >= 0).all() and out["date"].max() == pd.Timestamp("2026-01-08")
    with pytest.raises(AssertionError):  # an unlabelled day that is not one of the last K days
        labelled(preds.assign(y_true=np.r_[-1, y[1:]]), cfg)
    with pytest.raises(ValueError):
        metrics(y, np.ones(len(y), dtype=int))


def test_confusion_counts_and_orientation():
    preds = pd.DataFrame({"variant": "UNI-CNN", "seed": np.repeat([0, 1], 8), "y_true": np.tile(Y, 2),
                          "y_pred": np.tile(P, 2)})
    cm = confusion(preds, "UNI-CNN", [0, 1])
    assert cm.sum() == 16
    assert cm[3, 2] == 2  # rows = true (rise_plus), cols = predicted (rise), once per seed
    assert np.array_equal(cm.sum(1), 2 * np.bincount(Y, minlength=4))


def test_fast_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, p = rng.integers(0, 4, 50), rng.integers(0, 3, 50)  # class 3 never predicted: zero_division path
        cm = confusion_matrix(y, p, labels=[0, 1, 2, 3])
        assert _macro_f1_counts(cm) == pytest.approx(f1_score(y, p, labels=[0, 1, 2, 3], average="macro",
                                                              zero_division=0))


def compare_preds(meta_pred, base_pred, y, dates):
    rows = []
    for v in VARIANTS:
        for s in range(3):
            pred = meta_pred(s) if v.startswith("META-") else base_pred(s)
            rows.append(pd.DataFrame({"variant": v, "seed": s, "month": dates.strftime("%Y-%m"), "date": dates,
                                      "y_true": y, "y_pred": pred}))
    return pd.concat(rows, ignore_index=True)


def test_meta_vs_baseline_verdicts_and_determinism():
    cfg = {"evaluate": {"n_boot": 300, "boot_seed": 0}}
    dates = pd.date_range("2026-05-01", "2026-06-29")
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, len(dates))
    noise = {s: rng.integers(0, 4, len(dates)) for s in range(3)}

    same = meta_vs_baseline(compare_preds(lambda s: noise[s], lambda s: noise[s], y, dates), cfg)
    assert (same["diff"] == 0).all() and (same["ci_low"] <= 0).all() and (same["ci_high"] >= 0).all()
    assert (same["verdict"] == "no clear difference").all()

    preds = compare_preds(lambda s: y, lambda s: noise[s], y, dates)
    better = meta_vs_baseline(preds, cfg)
    assert (better["verdict"] == "META better").all()
    assert (better["months_meta_higher"] == 2).all()
    pd.testing.assert_frame_equal(better, meta_vs_baseline(preds, cfg))  # fixed boot_seed -> same CIs


def test_md_table_mean_std_cells():
    df = pd.DataFrame({"variant": ["UNI-CNN"], "acc_mean": [0.41234], "acc_std": [0.01876], "n": [211]})
    md = md_table(df, decimals=2)
    assert "| variant | acc | n |" in md and "| UNI-CNN | 0.41 ± 0.02 | 211 |" in md
