"""Timeline, K-day gap rule, meta-learning tasks and gapped train/eval splits (CLAUDE.md 4.5-4.6, paper III-C)."""
import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)


def last_train_target(eval_start, K: int) -> pd.Timestamp:
    """Gap rule: a label at d uses closes up to d+K, so training before eval_start may only use d <= eval_start-1-K."""
    return pd.Timestamp(eval_start) - (1 + K) * DAY


def _month(m: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(m)
    return start, start + pd.offsets.MonthEnd(0)


def build_timeline(cfg: dict) -> pd.DataFrame:
    """One row per block: name, train_end (last allowed training target), eval_start, eval_end."""
    K, tl = cfg["labels"]["K"], cfg["timeline"]
    start, end, meta_end = (pd.Timestamp(x) for x in (cfg["data"]["start"], cfg["data"]["end"], tl["meta_train_end"]))
    mock_s, mock_e = _month(tl["mock_month"])
    tests = [_month(m) for m in tl["test_months"]]
    if not (start <= mock_s and mock_e <= meta_end):
        raise ValueError(f"Mock month {tl['mock_month']} must lie inside {start.date()} .. {meta_end.date()}.")
    if (tests[0][0] != meta_end + DAY or tests[-1][1] != end
            or any(b[0] != a[1] + DAY for a, b in zip(tests, tests[1:]))):
        raise ValueError("Test months must be consecutive, start the day after meta_train_end and end at data.end.")
    first_test = tests[0][0]
    nat = pd.NaT
    rows = [("meta_region", meta_end, nat, nat),
            ("run_a", last_train_target(mock_s, K), nat, nat),
            ("run_b", last_train_target(first_test, K), nat, nat),
            # mock eval stops before labels need test-period closes
            (f"mock {tl['mock_month']}", last_train_target(mock_s, K), mock_s,
             min(mock_e, last_train_target(first_test, K)))]
    rows += [(f"test {m}", last_train_target(s, K), s, e) for m, (s, e) in zip(tl["test_months"], tests)]
    return pd.DataFrame(rows, columns=["name", "train_end", "eval_start", "eval_end"])


def make_tasks(dates: pd.DatetimeIndex, y: np.ndarray, end: pd.Timestamp, cfg: dict) -> list[dict]:
    """Rolling tasks over targets in [data.start, end]: support, K-day gap, query; next task starts stride days later."""
    t, K = cfg["tasks"], cfg["labels"]["K"]
    end, s = pd.Timestamp(end), pd.Timestamp(cfg["data"]["start"])
    tasks = []
    while True:
        sup = pd.date_range(s, periods=t["support_days"])
        qry = pd.date_range(sup[-1] + (K + 1) * DAY, periods=t["query_days"])
        if qry[-1] > end:
            break
        si, qi = dates.get_indexer(sup), dates.get_indexer(qry)  # by date, never by position arithmetic
        assert (si >= 0).all() and (qi >= 0).all(), f"task dates missing from the calendar near {s.date()}"
        assert (y[si] >= 0).all() and (y[qi] >= 0).all(), f"unlabelled target in task starting {s.date()}"
        assert qry[0] - sup[-1] - DAY == K * DAY and not set(si) & set(qi)
        tasks.append({"id": len(tasks), "support_idx": si, "query_idx": qi,
                      "support_start": sup[0], "support_end": sup[-1], "query_start": qry[0], "query_end": qry[-1],
                      "support_counts": np.bincount(y[si], minlength=4)})
        s += t["stride"] * DAY
    return tasks


def split_meta_validation(tasks: list[dict], cfg: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """(train, val, dropped): val = last n_val tasks; drop earlier tasks whose targets reach within K days of T_val."""
    n = cfg["tasks"]["n_val"]
    if len(tasks) <= n:
        raise ValueError(f"Need more than {n} tasks for a meta-validation split, got {len(tasks)}.")
    val, rest = tasks[-n:], tasks[:-n]
    limit = last_train_target(val[0]["query_start"], cfg["labels"]["K"])
    return [t for t in rest if t["query_end"] <= limit], val, [t for t in rest if t["query_end"] > limit]


def train_eval_split(dates: pd.DatetimeIndex, y: np.ndarray, eval_start, eval_end, cfg: dict,
                     recent_days: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(train_idx, eval_idx) over labelled targets. Train ends at the gap rule; recent_days = IND, None = UNI."""
    start = pd.Timestamp(cfg["data"]["start"])
    train_end = last_train_target(eval_start, cfg["labels"]["K"])
    lo = start if recent_days is None else train_end - (recent_days - 1) * DAY
    if lo < start:
        raise ValueError(f"recent_days={recent_days} reaches {lo.date()}, before data.start {start.date()}.")
    labelled = y >= 0
    train = np.flatnonzero(labelled & (dates >= lo) & (dates <= train_end))
    evals = np.flatnonzero(labelled & (dates >= pd.Timestamp(eval_start)) & (dates <= pd.Timestamp(eval_end)))
    return train, evals
