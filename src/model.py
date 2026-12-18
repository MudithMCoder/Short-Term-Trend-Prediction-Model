"""FCN-style 1-D CNN (CLAUDE.md 4.9): standard time-series FCN layout (Wang et al., 2017), scaled down."""
from itertools import product

import numpy as np
import torch
from torch import nn


class FCN(nn.Module):
    """3 x [Conv1d -> BatchNorm1d -> ReLU] -> global average pooling -> dropout -> Linear. Returns logits."""

    def __init__(self, n_features: int, filters: list[int], kernels: list[int], dropout: float, n_classes: int):
        super().__init__()
        layers, c_in = [], n_features
        for c_out, k in zip(filters, kernels):
            # bias=False: BatchNorm's learned shift makes a conv bias redundant
            layers += [nn.Conv1d(c_in, c_out, k, padding="same", bias=False), nn.BatchNorm1d(c_out), nn.ReLU()]
            c_in = c_out
        self.blocks = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(filters[-1], n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, F, W) -> logits (N, n_classes). No softmax: CrossEntropyLoss applies it."""
        h = self.blocks(x).mean(dim=-1)  # global average pooling: window-length independent, few parameters
        return self.head(self.dropout(h))


def to_conv_input(X: np.ndarray) -> torch.Tensor:
    """(N, W, F) numpy -> (N, F, W) float32 tensor: Conv1d slides along the last axis (time)."""
    return torch.tensor(np.ascontiguousarray(X.transpose(0, 2, 1)), dtype=torch.float32)


def count_params(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def receptive_field(kernels: list[int]) -> int:
    """Input days one output position sees (stride 1, no dilation)."""
    return 1 + sum(k - 1 for k in kernels)


def arch_grid(cfg: dict) -> list[dict]:
    """All filters x kernels x dropout combinations from config model.grid, in a fixed order."""
    g = cfg["model"]["grid"]
    return [{"filters": f, "kernels": k, "dropout": d} for f, k, d in product(g["filters"], g["kernels"], g["dropout"])]


def build_model(arch: dict, cfg: dict) -> FCN:
    """FCN for this config's feature count and classes."""
    return FCN(len(cfg["features"]["FEATURES"]), arch["filters"], arch["kernels"], arch["dropout"],
               cfg["model"]["n_classes"])
