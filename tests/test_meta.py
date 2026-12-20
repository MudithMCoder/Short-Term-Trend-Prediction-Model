import copy

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.func import functional_call

from src.meta import class_weights, evaluate, inner_adapt, meta_loss, meta_train
from src.model import FCN

FEATURES = ["Open", "High", "Low", "Close", "ATR", "EMA20", "MACD", "ROC10", "WILLR"]
ARCH = {"filters": [4, 4, 4], "kernels": [3, 3, 3], "dropout": 0.2}  # dropout on: RNG handling is exercised


def cfg(**meta) -> dict:
    m = {"tasks_per_step": 2, "max_outer_steps": 3, "eval_every": 1, "patience": 20, "beta": 1e-2,
         "outer_cosine": True, "class_weight_cap": 3} | meta
    return {"features": {"FEATURES": FEATURES}, "model": {"n_classes": 4}, "meta": m}


def tasks(n: int, n_sup: int = 30, n_q: int = 7) -> list[dict]:
    span = n_sup + n_q
    return [{"id": i, "support_idx": np.arange(i * span, i * span + n_sup),
             "query_idx": np.arange(i * span + n_sup, (i + 1) * span)} for i in range(n)]


def data(n_tasks: int, shape: tuple, dtype=torch.float32, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    n = n_tasks * 37
    return torch.randn(n, *shape, generator=g, dtype=dtype), torch.randint(0, 4, (n,), generator=g)


def fd_check(model: nn.Module, Xt, yt, task, names_idx, alpha=0.1):
    """Analytic meta-gradient vs central finite differences; returns (analytic, numeric, first-order) lists."""
    model.zero_grad()
    meta_loss(model, [task], Xt, yt, alpha, 1, 3).backward()
    params = dict(model.named_parameters())
    analytic, numeric = [], []
    for name, idx in names_idx:
        p, eps = params[name], 1e-6
        with torch.no_grad():  # only the in-place nudges; meta_loss itself needs autograd for its inner step
            p[idx] += eps
        up = meta_loss(model, [task], Xt, yt, alpha, 1, 3).item()
        with torch.no_grad():
            p[idx] -= 2 * eps
        down = meta_loss(model, [task], Xt, yt, alpha, 1, 3).item()
        with torch.no_grad():
            p[idx] += eps
        analytic.append(p.grad[idx].item())
        numeric.append((up - down) / (2 * eps))
    # first-order: gradient of the query loss at theta, with theta treated as a leaf (no path back through the inner step)
    si, qi = torch.as_tensor(task["support_idx"]), torch.as_tensor(task["query_idx"])
    buffers = {k: b.clone() for k, b in model.named_buffers()}
    theta = inner_adapt(model, params, buffers, Xt[si], yt[si], class_weights(yt[si], 4, 3), alpha, 1, False)
    theta = {k: v.detach().requires_grad_() for k, v in theta.items()}
    q = nn.functional.cross_entropy(functional_call(model, (theta, buffers), (Xt[qi],)), yt[qi])
    fo_grads = dict(zip(theta, torch.autograd.grad(q, list(theta.values()))))
    first_order = [fo_grads[name][idx].item() for name, idx in names_idx]
    return np.array(analytic), np.array(numeric), np.array(first_order)


def test_second_order_gradient_linear():
    torch.manual_seed(0)
    model = nn.Linear(3, 4).double()
    Xt, yt = data(1, (3,), torch.float64)
    a, n, fo = fd_check(model, Xt, yt, tasks(1)[0], [("weight", (0, 0)), ("weight", (2, 1)), ("bias", (3,))])
    assert np.allclose(a, n, rtol=1e-4, atol=1e-9)
    assert not np.allclose(a, fo, rtol=1e-4, atol=1e-9)  # second-order terms are really there


def test_second_order_gradient_batchnorm_fcn():
    torch.manual_seed(0)
    model = FCN(3, [2, 3, 2], [3, 3, 3], 0.0, 4).double()
    Xt, yt = data(1, (3, 6), torch.float64)
    a, n, fo = fd_check(model, Xt, yt, tasks(1)[0],
                        [("blocks.0.weight", (0, 0, 0)), ("blocks.1.weight", (1,)), ("head.bias", (2,))])
    assert np.allclose(a, n, rtol=1e-4, atol=1e-9)
    assert not np.allclose(a, fo, rtol=1e-4, atol=1e-9)


def test_phi_untouched_by_inner_loops():
    torch.manual_seed(0)
    model = FCN(9, ARCH["filters"], ARCH["kernels"], ARCH["dropout"], 4)
    Xt, yt = data(3, (9, 14))
    before = copy.deepcopy(model.state_dict())
    same = lambda: all(torch.equal(before[k], v) for k, v in model.state_dict().items())  # noqa: E731
    loss = meta_loss(model, tasks(3), Xt, yt, 1e-2, 3, 3)
    evaluate(model, tasks(3), Xt, yt, 1e-2, 3, 3)
    loss.backward()
    assert same()  # params AND BN buffers (incl. num_batches_tracked)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    opt.step()
    after = model.state_dict()
    assert not torch.equal(before["head.weight"], after["head.weight"])
    assert all(torch.equal(before[k], after[k]) for k, _ in model.named_buffers())


def test_class_weights():
    w = class_weights(torch.tensor([1, 1, 2, 2, 2, 2]), 4, 3)
    assert w[0] == 0 and w[3] == 0
    assert torch.isclose(w[[1, 2]].mean(), torch.tensor(1.0, dtype=w.dtype))
    w = class_weights(torch.tensor([0] + [1] * 29 + [2] * 29 + [3] * 29), 4, 3)
    assert w[0] == 3 and (w <= 3).all()


def test_meta_train_is_deterministic():
    Xt, yt = data(6, (9, 14))
    runs = [meta_train(ARCH, 1e-2, 1, tasks(6)[:4], tasks(6)[4:], Xt, yt, cfg(), seed=0) for _ in range(2)]
    assert all(torch.equal(runs[0][0][k], runs[1][0][k]) for k in runs[0][0])
    pd.testing.assert_frame_equal(runs[0][1], runs[1][1])


def test_early_stopping_returns_best_step_state():
    Xt, yt = data(6, (9, 14))
    c = cfg(max_outer_steps=10, eval_every=2, patience=2)
    state, hist, best = meta_train(ARCH, 1e-2, 1, tasks(6)[:4], tasks(6)[4:], Xt, yt, c, seed=0)
    assert best == hist.loc[hist["val_loss"].idxmin(), "step"]
    replay, _, _ = meta_train(ARCH, 1e-2, 1, tasks(6)[:4], [], Xt, yt, c, seed=0, fixed_steps=best)
    assert all(torch.equal(state[k], replay[k]) for k in state)


def test_sampling_never_uses_validation_tasks():
    Xt, yt = data(9, (9, 14))
    all_tasks = tasks(9)
    _, hist, _ = meta_train(ARCH, 1e-2, 1, all_tasks[:6], all_tasks[6:], Xt, yt, cfg(tasks_per_step=4), seed=0)
    sampled = {i for ids in hist["sampled_ids"].dropna() for i in ids}
    assert sampled and sampled <= set(range(6))
