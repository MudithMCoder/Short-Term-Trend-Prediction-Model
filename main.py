"""Phase 9 backtest (CLAUDE.md 4.12): load the saved scaler + walk-forward models, predict, trade, compare.

python main.py --variant UNI-CNN --seed 0 --period oos --rule rise_hold
python main.py --all
"""
import os

os.environ.setdefault("TQDM_DISABLE", "1")  # backtesting.py shows a tqdm bar per run; thousands of runs below

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from backtesting import Strategy
from backtesting.lib import FractionalBacktest

from src.config import load_config
from src.data import validate_ohlcv
from src.evaluate import md_table
from src.features import apply_scaler, build_model_table, make_windows
from src.finetune import VARIANTS, chosen_arch, predict
from src.indicators import add_indicators, drop_warmup_nans
from src.labels import CLASS_NAMES, add_labels
from src.model import build_model, to_conv_input

ID = {name: i for i, name in CLASS_NAMES.items()}
FALL_PLUS, FALL, RISE, RISE_PLUS = ID["fall_plus"], ID["fall"], ID["rise"], ID["rise_plus"]
KEEP = {"Return [%]": "return_pct", "Buy & Hold Return [%]": "bh_return_no_commission_pct",
        "Sharpe Ratio": "sharpe", "Max. Drawdown [%]": "max_drawdown_pct", "# Trades": "n_trades",
        "Win Rate [%]": "win_rate_pct", "Exposure Time [%]": "exposure_pct", "Commissions [$]": "commissions_usd",
        "Equity Final [$]": "equity_final_usd"}
ORACLE = "oracle (LOOK-AHEAD: uses future labels; not achievable)"
BH = "buy_and_hold (same engine, with commission)"


# ---------- a. inference ----------

def load_features(cfg: dict, raw: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Scaled windows (N, W, F), labels (-1 = unlabelled) and target dates, from the full raw CSV (warm-up included)."""
    d = cfg["data"]
    if raw is None:
        raw = pd.read_csv(d["raw_path"], index_col="Date", parse_dates=True)
    end = min(pd.Timestamp(d["end"]), raw.index.max())  # a truncated CSV must not be forward-filled into the future
    with contextlib.redirect_stdout(io.StringIO()):  # the pipeline functions print notebook diagnostics
        clean, report = validate_ohlcv(raw, d["start"], end, d["warmup_days"])
        assert report["ok"], f"raw data failed validation: {report}"
        labeled, _ = add_labels(drop_warmup_nans(add_indicators(clean, cfg)), cfg)  # labels: only y_true / oracle
        X, y, dates = make_windows(build_model_table(labeled, cfg), cfg)
    scaler = joblib.load(cfg["models"]["scaler_path"])  # fitted once on the meta-training region; never refit
    return apply_scaler(X, scaler, cfg["features"]["clip"]), y, dates


def manifest_entries(cfg: dict, variant: str, seed: int) -> list[dict]:
    """Manifest entries of one variant/seed, oldest month first."""
    entries = json.loads(Path(cfg["models"]["manifest_path"]).read_text())
    out = sorted((e for e in entries if e["variant"] == variant and e["seed"] == seed), key=lambda e: e["month"])
    if not out:
        raise ValueError(f"No models in the manifest for {variant} seed {seed}.")
    return out


def load_model(cfg: dict, entry: dict) -> torch.nn.Module:
    """FCN with the frozen architecture and the saved fine-tuned weights (strict)."""
    model = build_model(chosen_arch(cfg), cfg)
    model.load_state_dict(torch.load(entry["model_path"]), strict=True)
    return model.eval()


def model_predictions(cfg: dict, variant: str, seed: int, period: str,
                      feats: tuple | None = None) -> pd.DataFrame:
    """date, y_pred, y_true, month_model, in_sample for every date of the period (unlabelled days included)."""
    X, y, dates = feats if feats is not None else load_features(cfg)
    lo, hi = map(pd.Timestamp, cfg["backtest"]["periods"][period])
    entries = manifest_entries(cfg, variant, seed)
    blocks = [(e, pd.Timestamp(e["eval_start"]), pd.Timestamp(e["eval_end"]), False) for e in entries]
    if period == "full":
        is_end = pd.Timestamp(cfg["backtest"]["in_sample_end"])
        first = entries[0]
        assert pd.Timestamp(first["eval_start"]) == is_end + pd.Timedelta(days=1), "in-sample part needs the May model"
        blocks.insert(0, (first, lo, is_end, True))  # the May model trained on these days: in-sample
    rows = []
    for e, a, b, in_sample in blocks:
        idx = np.flatnonzero((dates >= max(a, lo)) & (dates <= min(b, hi)))
        if len(idx):
            pred, _ = predict(load_model(cfg, e), to_conv_input(X[idx]))
            rows.append(pd.DataFrame({"date": dates[idx], "y_pred": pred, "y_true": y[idx],
                                      "month_model": e["month"], "in_sample": in_sample}))
    out = pd.concat(rows, ignore_index=True)
    expected = pd.date_range(lo, min(hi, dates.max()), freq="D")
    assert out["date"].tolist() == expected.tolist(), "predictions do not cover the period day by day"
    return out


def check_predictions(cfg: dict, feats: tuple) -> dict[tuple[str, int], pd.DataFrame]:
    """Assert OOS predictions equal Phase 7's results/predictions.csv (the loaded models are the evaluated ones)."""
    ref = pd.read_csv(cfg["results"]["predictions_path"], parse_dates=["date"])
    out = {}
    for v in VARIANTS:
        for s in cfg["seeds"]:
            got = model_predictions(cfg, v, s, "oos", feats)
            r = ref[(ref["variant"] == v) & (ref["seed"] == s)].sort_values("date")
            assert got["date"].tolist() == r["date"].tolist(), f"{v} seed {s}: dates differ"
            bad = got["date"][got["y_pred"].to_numpy() != r["y_pred"].to_numpy()]
            assert bad.empty, f"{v} seed {s}: y_pred differs on {[str(x.date()) for x in bad]}"
            assert np.array_equal(got["y_true"], r["y_true"]), f"{v} seed {s}: y_true differs"
            out[(v, s)] = got
    print(f"check_predictions passed: {len(out)} variant/seed series equal {cfg['results']['predictions_path']}")
    return out


# ---------- b. rules ----------

def target_positions(y_pred, rule: str) -> np.ndarray:
    """Daily target position (1 long, 0 flat) decided at day d's close. Class -1 = no new signal (keep state)."""
    y, pos = np.asarray(y_pred), np.zeros(len(y_pred), dtype=int)
    long, falls = 0, 0
    for i, c in enumerate(y):
        if c < 0:
            pass
        elif rule == "rise_any":
            long = int(c in (RISE, RISE_PLUS))
        elif rule != "rise_hold":
            raise ValueError(f"unknown rule {rule!r}")
        elif not long:
            long, falls = int(c == RISE), 0  # only 'rise' opens a trade
        elif c == RISE:
            falls = 0
        elif c == RISE_PLUS:
            long = 0  # paper: end of a rising period
        else:
            falls += 1  # fall or fall_plus
            if falls >= 2:
                long, falls = 0, 0
        pos[i] = long
    return pos


# ---------- c. backtest ----------

class ModelSignalStrategy(Strategy):
    """Long when the precomputed target is 1, flat when 0. Orders fill at the next bar's open."""
    target = None  # pd.Series indexed by date, passed via bt.run(target=...)

    def init(self):
        tgt = self.target.reindex(self.data.index).fillna(0).to_numpy(dtype=float)
        self.pos = self.I(lambda: tgt, name="target position", overlay=False)

    def next(self):
        if self.pos[-1] == 1 and not self.position:
            self.buy()
        elif self.pos[-1] == 0 and self.position:
            self.position.close()


class BuyAndHold(Strategy):
    """Buy on the first next() (same first fill day as the model strategies) and hold."""

    def init(self):
        pass

    def next(self):
        if not self.position:
            self.buy()


def load_ohlcv(cfg: dict, period: str) -> pd.DataFrame:
    """Raw OHLCV slice of the period (raw prices; never used for features)."""
    lo, hi = cfg["backtest"]["periods"][period]
    df = pd.read_csv(cfg["data"]["ohlcv_path"], index_col="Date", parse_dates=True).loc[lo:hi]
    assert len(df) == len(pd.date_range(lo, hi, freq="D")), f"{period}: OHLCV is not a full daily calendar"
    return df


def run_backtest(ohlcv: pd.DataFrame, target: pd.Series | None, cfg: dict,
                 strategy: type[Strategy] = ModelSignalStrategy) -> pd.Series:
    """One FractionalBacktest run; returns backtesting.py's stats."""
    b = cfg["backtest"]
    bt = FractionalBacktest(ohlcv, strategy, cash=b["cash"], spread=b["spread"], commission=b["commission"],
                            margin=b["margin"], trade_on_close=False,  # signal at d's close fills at d+1 open
                            finalize_trades=True, fractional_unit=b["fractional_unit"])
    return bt.run(**({} if target is None else {"target": target}))


def summarize(stats: pd.Series, cfg: dict, period: str) -> dict:
    """Kept stats; full-year runs also get the Dec-Apr (in-sample) vs May-Nov return split."""
    row = {new: stats[old] for old, new in KEEP.items()}
    if period == "full":
        eq = stats["_equity_curve"]["Equity"]
        mid = eq.loc[cfg["backtest"]["in_sample_end"]]
        row["in_sample_return_pct"] = 100 * (mid / cfg["backtest"]["cash"] - 1)
        row["oos_part_return_pct"] = 100 * (eq.iloc[-1] / mid - 1)
    return row


# ---------- d. benchmarks ----------

def random_timing(target: pd.Series, ohlcv: pd.DataFrame, cfg: dict, actual: float) -> dict:
    """Backtest every distinct non-zero circular shift of the target: same exposure and trade lengths, new timing."""
    a = target.to_numpy()
    seen, rets = {a.tobytes()}, []
    for k in range(1, len(a)):
        s = np.roll(a, k)
        if s.tobytes() not in seen:
            seen.add(s.tobytes())
            rets.append(run_backtest(ohlcv, pd.Series(s, index=target.index), cfg)["Return [%]"])
    rets = np.array(rets)
    pct = 100 * ((rets < actual).mean() + 0.5 * (rets == actual).mean()) if len(rets) else np.nan
    return {"actual_return_pct": actual, "n_shifts": len(rets), "percentile": pct,
            "shifted_median_pct": np.median(rets) if len(rets) else np.nan,
            "shifted_p5_pct": np.percentile(rets, 5) if len(rets) else np.nan,
            "shifted_p95_pct": np.percentile(rets, 95) if len(rets) else np.nan}


# ---------- e. runs ----------

def run_all(cfg: dict) -> None:
    """Every run of CLAUDE.md 4.12 / Phase 9; writes the summary csv/md, random timing and the equity figure."""
    t0, b, res = time.time(), cfg["backtest"], cfg["results"]
    head, primary, seeds = cfg["finetune"]["headline"], b["primary_rule"], cfg["seeds"]
    feats = load_features(cfg)
    oos_preds = check_predictions(cfg, feats)
    ohlcv = {p: load_ohlcv(cfg, p) for p in b["periods"]}

    rows, curves, timing, n_runs = [], {}, [], 0
    for v in VARIANTS:
        for s in seeds:
            pr = oos_preds[(v, s)]
            for rule in b["rules"]:
                tgt = pd.Series(target_positions(pr["y_pred"], rule), index=pr["date"])
                st = run_backtest(ohlcv["oos"], tgt, cfg)
                n_runs += 1
                rows.append({"kind": "per_run", "period": "oos", "rule": rule, "variant": v, "seed": s}
                            | summarize(st, cfg, "oos"))
                if rule == primary:
                    timing.append({"variant": v, "seed": s, "exposure_pct": st["Exposure Time [%]"]}
                                  | random_timing(tgt, ohlcv["oos"], cfg, st["Return [%]"]))
                    if v == head:
                        curves[("oos", s)] = st["_equity_curve"]["Equity"]
    for s in seeds:
        pr = model_predictions(cfg, head, s, "full", feats)
        tgt = pd.Series(target_positions(pr["y_pred"], primary), index=pr["date"])
        st = run_backtest(ohlcv["full"], tgt, cfg)
        n_runs += 1
        rows.append({"kind": "per_run", "period": "full", "rule": primary, "variant": head, "seed": s}
                    | summarize(st, cfg, "full"))
        curves[("full", s)] = st["_equity_curve"]["Equity"]

    _, y, dates = feats
    for p, df in ohlcv.items():
        st = run_backtest(df, None, cfg, BuyAndHold)
        rows.append({"kind": "benchmark", "period": p, "rule": "-", "variant": BH} | summarize(st, cfg, p))
        curves[(p, "bh")] = st["_equity_curve"]["Equity"]
        truth = pd.Series(y, index=dates).loc[df.index]
        st = run_backtest(df, pd.Series(target_positions(truth.to_numpy(), primary), index=truth.index), cfg)
        rows.append({"kind": "benchmark", "period": p, "rule": primary, "variant": ORACLE} | summarize(st, cfg, p))

    per_run = pd.DataFrame(rows)
    metrics = [c for c in per_run.columns if c not in ("kind", "period", "rule", "variant", "seed")]
    runs = per_run[per_run["kind"] == "per_run"]
    g = runs.groupby(["period", "rule", "variant"], sort=False)[metrics]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).reset_index()
    summary.insert(0, "kind", "summary")
    pd.concat([per_run, summary], ignore_index=True).to_csv(res["backtest_summary_path"], index=False)
    timing_df = pd.DataFrame(timing)
    timing_df.to_csv(res["random_timing_path"], index=False)
    write_markdown(cfg, summary, per_run[per_run["kind"] == "benchmark"], timing_df)
    equity_figure(cfg, curves)
    print(f"{n_runs} strategy runs + {len(per_run) - len(runs)} benchmark runs + "
          f"{int(timing_df['n_shifts'].sum())} random-timing runs in {(time.time() - t0) / 60:.1f} min")
    print(Path(res["backtest_md_path"]).read_text(encoding="utf-8"))


def write_markdown(cfg: dict, summary: pd.DataFrame, bench: pd.DataFrame, timing: pd.DataFrame) -> None:
    """backtest_summary.md: OOS primary, sensitivity rule, full year with in-sample split, benchmarks, random timing."""
    b, head = cfg["backtest"], cfg["finetune"]["headline"]
    oos, full = b["periods"]["oos"], b["periods"]["full"]
    cols = [f"{m}_{s}" for m in KEEP.values() for s in ("mean", "std")]
    show = lambda df, extra=(): md_table(df[["variant", *[c for c in df.columns if c in cols or c in extra]]], 2)  # noqa: E731
    split = [f"{m}_{s}" for m in ("in_sample_return_pct", "oos_part_return_pct") for s in ("mean", "std")]
    sens = [r for r in b["rules"] if r != b["primary_rule"]]
    parts = [
        "# Phase 9 backtest (main.py, backtesting.py 0.6.6)",
        "All rules, periods, costs and benchmarks were fixed in config.yaml (CLAUDE.md 4.12, 2026-12-20) "
        "before any backtest ran; nothing here was chosen from these results.",
        f"Costs: commission {b['commission']:.1%} per fill, spread {b['spread']}, cash {b['cash']:,} USD, "
        f"margin {b['margin']} (no leverage), fractional unit {b['fractional_unit']} BTC. Signals at day d's close "
        "fill at d+1's open; backtesting.py first calls next() on the period's 2nd bar, so the first possible fill "
        "is the 3rd day for every strategy, buy-and-hold included. "
        "`bh_return_no_commission_pct` is backtesting.py's built-in Buy & Hold Return (ignores commission).",
        f"## Out-of-sample {oos[0]} .. {oos[1]}, primary rule {b['primary_rule']} (mean ± std over seeds "
        f"{cfg['seeds']})",
        show(summary[(summary["period"] == "oos") & (summary["rule"] == b["primary_rule"])]),
    ]
    for r in sens:
        parts += [f"## Out-of-sample, sensitivity rule {r} (reported only; never used to pick anything)",
                  show(summary[(summary["period"] == "oos") & (summary["rule"] == r)])]
    parts += [f"## Full year {full[0]} .. {full[1]}, headline {head}, rule {b['primary_rule']}",
              f"Dec-Apr (to {b['in_sample_end']}) is IN-SAMPLE: predicted by the 2026-05 model, which trained on "
              "those days. `in_sample_return_pct` = Dec 1 .. Apr 30; `oos_part_return_pct` = Apr 30 close .. Nov 30.",
              show(summary[summary["period"] == "full"], split),
              "## Benchmarks (single deterministic runs)",
              md_table(bench[["period", "rule", "variant", *KEEP.values(), "in_sample_return_pct",
                              "oos_part_return_pct"]], 2),
              f"## Random timing, matched exposure (OOS, rule {b['primary_rule']})",
              "Every distinct non-zero circular shift of the run's own target series is backtested: same exposure "
              "and same trade lengths on the cycle, only the timing moves. percentile = share of shifted returns "
              "below the actual return (ties count half).",
              md_table(timing, 2)]
    Path(cfg["results"]["backtest_md_path"]).write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def equity_figure(cfg: dict, curves: dict) -> None:
    """phase9_equity.png: OOS headline seeds + mean vs buy-and-hold; full year with Dec-Apr shaded in-sample."""
    head, seeds, b = cfg["finetune"]["headline"], cfg["seeds"], cfg["backtest"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, p in zip(axes, ("oos", "full")):
        seed_curves = pd.concat({s: curves[(p, s)] for s in seeds}, axis=1)
        for s in seeds:
            ax.plot(seed_curves[s], lw=0.8, alpha=0.6, label=f"{head} seed {s}")
        ax.plot(seed_curves.mean(axis=1), lw=2, color="C3", label=f"{head} mean")
        ax.plot(curves[(p, "bh")], lw=2, color="k", ls="--", label="buy & hold (with commission)")
        if p == "full":
            ax.axvspan(pd.Timestamp(b["periods"]["full"][0]), pd.Timestamp(b["in_sample_end"]), color="grey",
                       alpha=0.2, label="in-sample (Dec-Apr, May model)")
        lo, hi = b["periods"][p]
        ax.set(title=f"{'Out-of-sample' if p == 'oos' else 'Full year'} {lo} .. {hi}, rule {b['primary_rule']}",
               xlabel="date", ylabel="equity (USD)")
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    path = Path("results/figures/phase9_equity.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------- f. CLI ----------

def main() -> None:
    cfg = load_config()
    b = cfg["backtest"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default=cfg["finetune"]["headline"], choices=VARIANTS)
    ap.add_argument("--seed", type=int, default=cfg["seeds"][0], choices=cfg["seeds"])
    ap.add_argument("--period", default="oos", choices=list(b["periods"]))
    ap.add_argument("--rule", default=b["primary_rule"], choices=b["rules"])
    ap.add_argument("--all", action="store_true", help="every run, benchmark, table and figure of Phase 9")
    a = ap.parse_args()
    if a.all:
        return run_all(cfg)

    pr = model_predictions(cfg, a.variant, a.seed, a.period)
    tgt = pd.Series(target_positions(pr["y_pred"], a.rule), index=pr["date"])
    ohlcv = load_ohlcv(cfg, a.period)
    st = run_backtest(ohlcv, tgt, cfg)
    bh = run_backtest(ohlcv, None, cfg, BuyAndHold)
    label = " (Dec-Apr IN-SAMPLE)" if a.period == "full" else ""
    print(f"{a.variant} seed {a.seed}, period {a.period}{label}, rule {a.rule}")
    print(pd.DataFrame({"model": summarize(st, cfg, a.period), "buy_and_hold": summarize(bh, cfg, a.period)})
          .round(3).to_string())


if __name__ == "__main__":
    main()
