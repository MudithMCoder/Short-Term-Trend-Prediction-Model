"""Meta-testing (monthly fine-tuning) and baselines (CLAUDE.md 4.7-4.8; paper Algorithms 2-3, Table IV)."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn

from src.config import set_seed
from src.labels import CLASS_NAMES
from src.meta import N_CLASSES, class_weights, meta_train, pick_best, set_mode
from src.model import build_model
from src.tasks import build_timeline, last_train_target, train_eval_split

VARIANTS = ["IND-CNN", "META-IND-CNN", "UNI-CNN", "META-UNI-CNN"]
PROB_COLS = [f"p_{c}" for c in CLASS_NAMES]


def is_meta(variant: str) -> bool:
    """META variants start from phi; the others from random init."""
    return variant.startswith("META-")


def is_ind(variant: str) -> bool:
    """IND variants train on the most recent recent_days; UNI on all labelled history."""
    return "IND" in variant


def chosen_arch(cfg: dict) -> dict:
    """The frozen Phase 6 architecture (meta.chosen)."""
    return {k: cfg["meta"]["chosen"][k] for k in ("filters", "kernels", "dropout")}


def rebuild_run_a_phi(cfg: dict, Xt: torch.Tensor, yt: torch.Tensor, train_a: list[dict], val_a: list[dict],
                      seed: int) -> dict:
    """Re-run Run A (early stopping) for the chosen config; the best step must equal meta.best_steps."""
    ch = cfg["meta"]["chosen"]
    state, _, best = meta_train(chosen_arch(cfg), ch["alpha"], ch["inner_steps"], train_a, val_a, Xt, yt, cfg, seed)
    expected = cfg["meta"]["best_steps"][cfg["seeds"].index(seed)]
    if best != expected:
        raise RuntimeError(f"Run A rebuild for seed {seed} stopped at step {best}, but meta.best_steps says {expected}: "
                           "training is deterministic, so data, code or config changed since the Phase 6 search.")
    return state


def recalibrate_bn(model: nn.Module, X: torch.Tensor) -> None:
    """Set BN running stats to the exact statistics of X (one cumulative pass), then switch to eval mode."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average: after one pass the running stats equal the batch stats of X
    set_mode(model, bn_train=True, dropout_train=False)
    with torch.no_grad():
        model(X)
    for m, mom in zip(bns, momenta):
        m.momentum = mom
    model.eval()


def init_model(init_state: dict | None, cfg: dict, seed: int) -> nn.Module:
    """Chosen architecture after set_seed(seed); META loads phi (strict), baselines keep the random init."""
    set_seed(seed)
    model = build_model(chosen_arch(cfg), cfg)
    if init_state is not None:
        model.load_state_dict(init_state, strict=True)
    return model


def finetune(init_state: dict | None, X_train: torch.Tensor, y_train: torch.Tensor, epochs: int, cfg: dict,
             seed: int) -> nn.Module:
    """Adam + per-epoch CosineAnnealingLR, capped class weights, shuffled mini-batches; returns the model in eval mode."""
    if (y_train < 0).any():
        raise ValueError("y_train contains unlabelled targets (-1); they must never be training targets.")
    f = cfg["finetune"]
    model = init_model(init_state, cfg, seed)
    opt = torch.optim.Adam(model.parameters(), lr=f["gamma"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    w = class_weights(y_train, N_CLASSES, cfg["meta"]["class_weight_cap"]).float()
    g = torch.Generator().manual_seed(seed)  # shuffles within this training set only (leakage item 7)
    model.train()
    for epoch in range(epochs):
        for idx in torch.randperm(len(y_train), generator=g).split(f["batch_size"]):
            loss = F.cross_entropy(model(X_train[idx]), y_train[idx], weight=w)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite fine-tune loss at epoch {epoch} (seed {seed})")
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    recalibrate_bn(model, X_train)
    return model


def predict(model: nn.Module, X: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(predicted class ids, softmax probabilities (N, 4))."""
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(X), dim=1).numpy()
    return probs.argmax(1), probs


def score(y_true: np.ndarray, pred: np.ndarray, probs: np.ndarray) -> dict:
    """Macro-F1, accuracy, unweighted cross-entropy and n over labelled rows only (y_true == -1 is never scored)."""
    m = np.asarray(y_true) >= 0
    y, p, pr = np.asarray(y_true)[m], np.asarray(pred)[m], np.asarray(probs)[m]
    return {"macro_f1": float(f1_score(y, p, labels=list(range(N_CLASSES)), average="macro", zero_division=0)),
            "acc": float((p == y).mean()),
            "ce_loss": float(-np.log(np.clip(pr[np.arange(len(y)), y], 1e-12, 1.0)).mean()),
            "n": int(m.sum())}


def _block(cfg: dict, name: str) -> pd.Series:
    return build_timeline(cfg).set_index("name").loc[name]


def mock_selection(cfg: dict, Xt: torch.Tensor, yt: torch.Tensor, dates: pd.DatetimeIndex, y: np.ndarray,
                   run_a_phi: dict[int, dict]) -> pd.DataFrame:
    """Score every (variant, epochs, recent_days) on the mock month, 3 seeds each; META starts from Run A phi."""
    b = _block(cfg, f"mock {cfg['timeline']['mock_month']}")
    first_test = pd.Timestamp(cfg["timeline"]["test_months"][0])
    rows = []
    for v in VARIANTS:
        for ep in cfg["finetune"]["epochs"]:
            for rd in cfg["finetune"]["recent_days"] if is_ind(v) else [None]:
                tr, ev = train_eval_split(dates, y, b["eval_start"], b["eval_end"], cfg, rd)
                # no label in either set may need a close from the test period
                assert dates[tr].max() <= b["train_end"] and dates[ev].max() <= b["eval_end"]
                assert dates[ev].max() <= last_train_target(first_test, cfg["labels"]["K"])
                s = pd.DataFrame([score(y[ev], *predict(finetune(run_a_phi[seed] if is_meta(v) else None,
                                                                   Xt[tr], yt[tr], ep, cfg, seed), Xt[ev]))
                                  for seed in cfg["seeds"]])
                rows.append({"variant": v, "epochs": ep, "recent_days": rd,
                             "f1_mean": s["macro_f1"].mean(), "f1_std": s["macro_f1"].std(ddof=0),
                             "loss_mean": s["ce_loss"].mean(), "loss_std": s["ce_loss"].std(ddof=0),
                             "acc_mean": s["acc"].mean(), "n_train": len(tr), "n_eval": len(ev)})
    df = pd.DataFrame(rows)
    Path(cfg["results"]["mock_path"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg["results"]["mock_path"], index=False)
    return df


def choose_settings(mock_df: pd.DataFrame, tie_tol: float) -> tuple[dict, str]:
    """Per variant: pick_best -> {epochs, recent_days}; headline = pick_best over the 4 winners."""
    best = {v: pick_best(mock_df[mock_df["variant"] == v], tie_tol) for v in VARIANTS}
    chosen = {v: {"epochs": int(r["epochs"]),
                  "recent_days": None if pd.isna(r["recent_days"]) else int(r["recent_days"])} for v, r in best.items()}
    return chosen, str(pick_best(pd.DataFrame(list(best.values())), tie_tol)["variant"])


def run_test_months(cfg: dict, Xt: torch.Tensor, yt: torch.Tensor, dates: pd.DatetimeIndex, y: np.ndarray,
                    chosen: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Walk-forward: one fine-tuned model per test month x variant x seed; predicts every date of the month."""
    tl = build_timeline(cfg)
    sha = hashlib.sha256(Path("config.yaml").read_bytes()).hexdigest()
    out, meta_dir = Path(cfg["models"]["finetuned_dir"]), Path(cfg["models"]["meta_dir"])
    preds, manifest = [], []
    for _, b in tl[tl["name"].str.startswith("test ")].iterrows():
        month = b["name"].split()[1]
        month_idx = np.flatnonzero((dates >= b["eval_start"]) & (dates <= b["eval_end"]))  # unlabelled days too
        for v in VARIANTS:
            ep, rd = chosen[v]["epochs"], chosen[v]["recent_days"] if is_ind(v) else None
            tr, ev = train_eval_split(dates, y, b["eval_start"], b["eval_end"], cfg, rd)
            assert dates[tr].max() <= b["train_end"] < dates[ev].min()
            for seed in cfg["seeds"]:
                init = f"run_b_phi_seed{seed}" if is_meta(v) else "random"
                state = torch.load(meta_dir / f"phi_seed{seed}.pt") if is_meta(v) else None
                model = finetune(state, Xt[tr], yt[tr], ep, cfg, seed)
                path = out / v / f"seed{seed}" / f"{month}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), path)
                pred, probs = predict(model, Xt[month_idx])
                preds.append(pd.DataFrame({"variant": v, "seed": seed, "month": month, "date": dates[month_idx],
                                           "y_true": y[month_idx], "y_pred": pred} | dict(zip(PROB_COLS, probs.T))))
                manifest.append({"variant": v, "seed": seed, "month": month, "model_path": path.as_posix(),
                                 "init": init, "epochs": ep, "recent_days": rd,
                                 "train_start": str(dates[tr].min().date()), "train_end": str(dates[tr].max().date()),
                                 "n_train": len(tr), "eval_start": str(b["eval_start"].date()),
                                 "eval_end": str(b["eval_end"].date()), "scaler_path": cfg["models"]["scaler_path"],
                                 "config_sha256": sha})
    return pd.concat(preds, ignore_index=True), manifest


def majority_floor(cfg: dict, dates: pd.DatetimeIndex, y: np.ndarray) -> pd.DataFrame:
    """Mock and test months: always predict the majority class of the UNI training labels (CLAUDE.md 4.8)."""
    tl = build_timeline(cfg).dropna(subset=["eval_start"])
    rows = []
    for _, b in tl.iterrows():
        tr, ev = train_eval_split(dates, y, b["eval_start"], b["eval_end"], cfg)
        maj = int(np.bincount(y[tr], minlength=N_CLASSES).argmax())
        s = score(y[ev], np.full(len(ev), maj), np.eye(N_CLASSES)[np.full(len(ev), maj)])
        rows.append({"block": b["name"], "majority": CLASS_NAMES[maj], "acc": s["acc"], "macro_f1": s["macro_f1"],
                     "n_eval": s["n"]})
    return pd.DataFrame(rows)
