import numpy as np
import pytest
import torch
from torch.func import functional_call

from src.config import set_seed
from src.model import arch_grid, build_model, count_params, receptive_field, to_conv_input

CFG = {"features": {"FEATURES": ["Open", "High", "Low", "Close", "ATR", "EMA20", "MACD", "ROC10", "WILLR"]},
       "model": {"n_classes": 4, "grid": {"filters": [[16, 32, 16], [32, 64, 32]], "kernels": [[7, 5, 3], [5, 3, 3]],
                                          "dropout": [0.2, 0.4]}}}
SMALL = {"filters": [16, 32, 16], "kernels": [7, 5, 3], "dropout": 0.2}


def x(w: int = 14) -> torch.Tensor:
    return torch.randn(8, 9, w, generator=torch.Generator().manual_seed(1))


def test_forward_shape_any_window_length():
    assert len(arch_grid(CFG)) == 8
    for arch in arch_grid(CFG):
        model = build_model(arch, CFG)
        assert model(x(14)).shape == (8, 4) and model(x(22)).shape == (8, 4)


@pytest.mark.parametrize("filters, kernels, n", [([16, 32, 16], [7, 5, 3], 5300), ([16, 32, 16], [5, 3, 3], 3988),
                                                 ([32, 64, 32], [7, 5, 3], 18788), ([32, 64, 32], [5, 3, 3], 14116)])
def test_param_counts(filters, kernels, n):
    for dropout in (0.2, 0.4):
        assert count_params(build_model({"filters": filters, "kernels": kernels, "dropout": dropout}, CFG)) == n


def test_receptive_field():
    assert receptive_field([7, 5, 3]) == 13 and receptive_field([5, 3, 3]) == 9


def test_to_conv_input():
    X = np.random.default_rng(0).normal(size=(5, 14, 9))
    before = X.copy()
    out = to_conv_input(X)
    assert out.dtype == torch.float32 and out.shape == (5, 9, 14)
    assert np.allclose(out.numpy(), X.transpose(0, 2, 1).astype(np.float32))
    assert np.array_equal(X, before)


def test_set_seed_determinism():
    outs, states = [], []
    for _ in range(2):
        set_seed(0)
        m = build_model(SMALL, CFG).train()
        states.append(m.state_dict())
        outs.append(m(x()))  # train mode: dropout active, still identical after the same seed
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
    assert torch.equal(outs[0], outs[1])


def test_eval_mode_is_repeatable():
    m = build_model(SMALL, CFG).eval()
    assert torch.equal(m(x()), m(x()))


def test_functional_call_matches_forward():
    m = build_model(SMALL, CFG).eval()
    params = {**dict(m.named_parameters()), **dict(m.named_buffers())}
    assert torch.allclose(functional_call(m, params, (x(),)), m(x()))
