import numpy as np
import pandas as pd
import pytest

from src.tasks import last_train_target, make_tasks, split_meta_validation, train_eval_split

CFG = {"data": {"start": "2025-12-01", "end": "2026-06-30"}, "labels": {"K": 3},
       "timeline": {"meta_train_end": "2026-04-30", "mock_month": "2026-04", "test_months": ["2026-05", "2026-06"]},
       "tasks": {"support_days": 30, "query_days": 7, "stride": 5, "n_val": 3, "target_range": [15, 25]}}
DATES = pd.date_range("2025-12-01", "2026-06-30")
Y = np.random.default_rng(0).integers(0, 4, len(DATES))
Y[-3:] = -1  # last K days unlabelled, as in the real data
END = pd.Timestamp("2026-03-28")


def test_last_train_target():
    assert last_train_target("2026-04-01", 3) == pd.Timestamp("2026-03-28")


def test_make_tasks_shapes_gap_stride():
    tasks = make_tasks(DATES, Y, END, CFG)
    assert len(tasks) > 0
    for t in tasks:
        assert len(t["support_idx"]) == 30 and len(t["query_idx"]) == 7
        assert t["query_start"] - t["support_end"] == pd.Timedelta(days=4)  # 3 blank days in between
        assert t["query_end"] <= END
        assert t["support_counts"].sum() == 30
    starts = pd.DatetimeIndex([t["support_start"] for t in tasks])
    assert (starts.to_series().diff().dropna() == pd.Timedelta(days=5)).all()


def test_make_tasks_rejects_unlabelled_target():
    y = Y.copy()
    y[10] = -1
    with pytest.raises(AssertionError, match="unlabelled"):
        make_tasks(DATES, y, END, CFG)


def test_split_meta_validation_purge():
    tasks = make_tasks(DATES, Y, END, CFG)
    train, val, dropped = split_meta_validation(tasks, CFG)
    assert [t["id"] for t in val] == [t["id"] for t in tasks[-3:]]
    first_val_query = set(val[0]["query_idx"])
    overlapping = {t["id"] for t in tasks[:-3] if set(t["query_idx"]) & first_val_query}
    assert overlapping and overlapping <= {t["id"] for t in dropped}
    assert not {t["id"] for t in dropped} & {t["id"] for t in val}
    assert len(train) + len(val) + len(dropped) == len(tasks)


def test_train_eval_split_rejects_window_before_start():
    with pytest.raises(ValueError, match="before data.start"):
        train_eval_split(DATES, Y, "2026-01-01", "2026-01-31", CFG, recent_days=90)
