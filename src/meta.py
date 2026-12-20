"""Full second-order MAML meta-training (CLAUDE.md 4.6, 4.10; paper Algorithm 1, eq. 2-4, Table IV)."""
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn
from torch.func import functional_call
from tqdm.auto import tqdm

from src.config import set_seed
from src.labels import CLASS_NAMES
from src.model import build_model

N_CLASSES = len(CLASS_NAMES)


def class_weights(y_support: torch.Tensor, n_classes: int, cap: float) -> torch.Tensor:
    """Inverse-frequency weights, mean 1 over present classes, capped; absent classes get 0 (no loss)."""
    counts = torch.bincount(y_support, minlength=n_classes).double()
    present = counts > 0
    inv = torch.where(present, 1 / counts.clamp(min=1), torch.zeros_like(counts))
    return (inv / inv[present].mean()).clamp(max=cap)


def set_mode(model: nn.Module, bn_train: bool, dropout_train: bool) -> None:
    """Set BatchNorm and Dropout separately: validation wants BN batch stats but dropout off."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.train(bn_train)
        elif isinstance(m, nn.Dropout):
            m.train(dropout_train)


def _ce(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    return F.cross_entropy(logits, y, weight=None if w is None else w.to(logits.dtype))


def inner_adapt(model: nn.Module, params: dict, buffers: dict, x_s: torch.Tensor, y_s: torch.Tensor,
                w_s: torch.Tensor, alpha: float, n_steps: int, create_graph: bool) -> dict:
    """Eq. (2): n plain SGD steps from theta_0 = params, functional so theta stays linked to phi."""
    theta = dict(params)
    for _ in range(n_steps):
        loss = _ce(functional_call(model, (theta, buffers), (x_s,)), y_s, w_s)
        grads = torch.autograd.grad(loss, list(theta.values()), create_graph=create_graph)
        theta = {k: v - alpha * g for (k, v), g in zip(theta.items(), grads)}
    return theta


def _task_tensors(t: dict, Xt: torch.Tensor, yt: torch.Tensor):
    si, qi = torch.as_tensor(t["support_idx"]), torch.as_tensor(t["query_idx"])
    return Xt[si], yt[si], Xt[qi], yt[qi]


def _clone_buffers(model: nn.Module) -> dict:
    return {k: b.clone() for k, b in model.named_buffers()}  # per-task copy: phi's BN running stats never written


def meta_loss(model: nn.Module, tasks: list[dict], Xt: torch.Tensor, yt: torch.Tensor,
              alpha: float, n_steps: int, cap: float) -> torch.Tensor:
    """Eq. (3): mean over tasks of the unweighted query loss at theta_n; .backward() gives the eq. (4) gradient."""
    set_mode(model, bn_train=True, dropout_train=True)
    params = dict(model.named_parameters())
    losses = []
    for t in tasks:
        xs, ys, xq, yq = _task_tensors(t, Xt, yt)
        buffers = _clone_buffers(model)
        theta = inner_adapt(model, params, buffers, xs, ys, class_weights(ys, N_CLASSES, cap), alpha, n_steps, True)
        losses.append(_ce(functional_call(model, (theta, buffers), (xq,)), yq))
    return torch.stack(losses).mean()


def evaluate(model: nn.Module, tasks: list[dict], Xt: torch.Tensor, yt: torch.Tensor,
             alpha: float, n_steps: int, cap: float) -> dict:
    """Meta-validation: adapt each task (first-order), predict its query with BN batch stats and dropout off."""
    rng_state = torch.get_rng_state()  # restored below so evaluating never shifts the training dropout masks
    params = {k: v.detach().requires_grad_() for k, v in model.named_parameters()}  # no graph back to phi
    losses, preds, trues = [], [], []
    for t in tasks:
        xs, ys, xq, yq = _task_tensors(t, Xt, yt)
        buffers = _clone_buffers(model)
        set_mode(model, bn_train=True, dropout_train=True)  # adapt exactly as in meta-training
        theta = inner_adapt(model, params, buffers, xs, ys, class_weights(ys, N_CLASSES, cap), alpha, n_steps, False)
        set_mode(model, bn_train=True, dropout_train=False)
        with torch.no_grad():
            logits = functional_call(model, ({k: v.detach() for k, v in theta.items()}, buffers), (xq,))
        losses.append(_ce(logits, yq).item())
        preds.append(logits.argmax(1))
        trues.append(yq)
    torch.set_rng_state(rng_state)
    p, y = torch.cat(preds).numpy(), torch.cat(trues).numpy()
    return {"loss": float(np.mean(losses)), "acc": float((p == y).mean()),
            "macro_f1": float(f1_score(y, p, labels=list(range(N_CLASSES)), average="macro", zero_division=0))}


def meta_train(arch: dict, alpha: float, n_steps: int, train_tasks: list[dict], val_tasks: list[dict],
               Xt: torch.Tensor, yt: torch.Tensor, cfg: dict, seed: int,
               fixed_steps: int | None = None, progress: bool = False) -> tuple[dict, pd.DataFrame, int]:
    """Outer loop. Run A (fixed_steps None): early stopping on val loss, return the best phi.
    Run B (fixed_steps set): exactly fixed_steps outer steps, no validation."""
    m = cfg["meta"]
    set_seed(seed)
    model = build_model(arch, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=m["beta"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=m["max_outer_steps"]) if m["outer_cosine"] else None
    rng = np.random.default_rng(seed)
    total = m["max_outer_steps"] if fixed_steps is None else fixed_steps
    k = min(m["tasks_per_step"], len(train_tasks))
    hist, best_loss, best_state, best_step, bad = [], np.inf, None, 0, 0
    bar = tqdm(total=total, desc=f"seed {seed}", leave=False, disable=not progress, mininterval=2)  # throttled: keeps saved notebook output small
    for step in range(total + 1):
        row = {"step": step, "lr": opt.param_groups[0]["lr"]}
        if fixed_steps is None and step % m["eval_every"] == 0:
            ev = evaluate(model, val_tasks, Xt, yt, alpha, n_steps, m["class_weight_cap"])
            row |= {"val_loss": ev["loss"], "val_macro_f1": ev["macro_f1"], "val_acc": ev["acc"]}
            if ev["loss"] < best_loss:
                best_loss, best_state, best_step, bad = ev["loss"], copy.deepcopy(model.state_dict()), step, 0
            else:
                bad += 1
            bar.set_postfix(val_loss=f"{ev['loss']:.4f}", best_step=best_step)
            if bad >= m["patience"]:
                hist.append(row)
                break
        if step == total:
            hist.append(row)
            break
        batch = [train_tasks[i] for i in rng.choice(len(train_tasks), size=k, replace=False)]
        loss = meta_loss(model, batch, Xt, yt, alpha, n_steps, m["class_weight_cap"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        hist.append(row | {"meta_loss": loss.item(), "sampled_ids": [t["id"] for t in batch]})
        bar.update()
    bar.close()
    history = pd.DataFrame(hist).reindex(columns=["step", "meta_loss", "val_loss", "val_macro_f1", "val_acc", "lr",
                                                  "sampled_ids"])
    if fixed_steps is not None:
        return copy.deepcopy(model.state_dict()), history, fixed_steps
    return best_state, history, best_step


def search(stage_configs: list[dict], train_tasks: list[dict], val_tasks: list[dict],
           Xt: torch.Tensor, yt: torch.Tensor, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """meta_train for each config {arch, alpha, inner_steps} x seed. Returns (one row per config, all histories)."""
    rows, hists = [], []
    runs = tqdm(total=len(stage_configs) * len(cfg["seeds"]), desc="search runs")
    for i, c in enumerate(stage_configs):
        t0, f1s, losses, steps = time.perf_counter(), [], [], []
        for seed in cfg["seeds"]:
            runs.set_postfix(config=i, alpha=c["alpha"], inner=c["inner_steps"], seed=seed)
            _, h, best = meta_train(c["arch"], c["alpha"], c["inner_steps"], train_tasks, val_tasks, Xt, yt, cfg, seed,
                                    progress=True)
            runs.update()
            at_best = h.loc[h["step"] == best].iloc[0]
            f1s.append(at_best["val_macro_f1"])
            losses.append(at_best["val_loss"])
            steps.append(best)
            hists.append(h.assign(config=i, seed=seed))
        rows.append({"config": i, "filters": c["arch"]["filters"], "kernels": c["arch"]["kernels"],
                     "dropout": c["arch"]["dropout"], "alpha": c["alpha"], "inner_steps": c["inner_steps"],
                     "f1_mean": np.mean(f1s), "f1_std": np.std(f1s), "loss_mean": np.mean(losses),
                     "loss_std": np.std(losses), "best_steps": steps, "seconds": round(time.perf_counter() - t0, 1)})
    runs.close()
    return pd.DataFrame(rows), pd.concat(hists, ignore_index=True)


def pick_best(df: pd.DataFrame, tie_tol: float) -> pd.Series:
    """Highest mean val macro-F1; configs within tie_tol of it are tied and the lowest mean val loss wins."""
    tied = df[df["f1_mean"] >= df["f1_mean"].max() - tie_tol]
    return tied.loc[tied["loss_mean"].idxmin()]
