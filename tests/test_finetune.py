import numpy as np
import pandas as pd
import pytest
import torch

from src.finetune import VARIANTS, choose_settings, finetune, init_model, predict, recalibrate_bn, score
from src.model import build_model

CFG = {"features": {"FEATURES": ["a", "b", "c"]}, "model": {"n_classes": 4},
       "meta": {"chosen": {"filters": [4, 4, 4], "kernels": [3, 3, 3], "dropout": 0.2}, "class_weight_cap": 3},
       "finetune": {"gamma": 1e-2, "batch_size": 8}}


def data(n: int = 20, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 6, generator=g), torch.randint(0, 4, (n,), generator=g)


def same_state(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_finetune_is_deterministic():
    X, y = data()
    m1, m2 = (finetune(None, X, y, 3, CFG, seed=0) for _ in range(2))
    assert same_state(m1.state_dict(), m2.state_dict())
    assert np.array_equal(predict(m1, X)[1], predict(m2, X)[1])


def test_meta_init_loads_phi():
    torch.manual_seed(123)
    phi = build_model(CFG["meta"]["chosen"], CFG).state_dict()
    model = init_model(phi, CFG, seed=0)
    assert same_state(model.state_dict(), phi)
    assert not same_state(init_model(None, CFG, seed=0).state_dict(), phi)  # baseline keeps its random init


def test_recalibrate_bn_matches_batch_stats():
    X, y = data()
    model = finetune(None, X, y, 2, CFG, seed=0)
    bn = model.blocks[1]
    recalibrate_bn(model, X)
    with torch.no_grad():
        conv_out = model.blocks[0](X)  # input of the first BN layer
    assert torch.allclose(bn.running_mean, conv_out.mean(dim=(0, 2)), atol=1e-5)
    assert bn.momentum == 0.1 and not model.training


def test_saved_state_reloads_with_identical_predictions(tmp_path):
    X, y = data()
    model = finetune(None, X, y, 2, CFG, seed=1)
    torch.save(model.state_dict(), tmp_path / "m.pt")
    reloaded = build_model(CFG["meta"]["chosen"], CFG)
    reloaded.load_state_dict(torch.load(tmp_path / "m.pt"), strict=True)
    assert np.array_equal(predict(model, X)[1], predict(reloaded, X)[1])


def test_finetune_refuses_unlabelled_targets():
    X, y = data()
    y[0] = -1
    with pytest.raises(ValueError):
        finetune(None, X, y, 1, CFG, seed=0)


def test_score_ignores_unlabelled_rows():
    y, p = np.array([0, 1, 2, 3]), np.array([0, 1, 1, 3])
    probs = np.full((4, 4), 0.25)
    base = score(y, p, probs)
    with_unlabelled = score(np.r_[y, -1, -1], np.r_[p, 2, 0], np.r_[probs, np.full((2, 4), 0.25)])
    assert base == with_unlabelled and base["n"] == 4


def test_choose_settings_tie_rule():
    offset, loss = [0.0, 0.05, 0.095, 0.10], [1.1, 1.1, 1.0, 1.1]
    rows = []
    for v, o, lo in zip(VARIANTS, offset, loss):
        rd = 30 if "IND" in v else None
        rows += [{"variant": v, "epochs": 10, "recent_days": rd, "f1_mean": 0.30 + o, "loss_mean": 1.2},
                 {"variant": v, "epochs": 50, "recent_days": rd, "f1_mean": 0.295 + o, "loss_mean": lo}]
    chosen, headline = choose_settings(pd.DataFrame(rows), tie_tol=0.01)
    assert all(c["epochs"] == 50 for c in chosen.values())  # within tie_tol of the best F1, the lower loss wins
    assert chosen["IND-CNN"]["recent_days"] == 30 and chosen["UNI-CNN"]["recent_days"] is None
    assert headline == "UNI-CNN"  # tied with META-UNI-CNN (F1 0.390 vs 0.395) but lower loss
