"""Temporal Evidence Lineage Encoder (TELE), Section 3.2, Eqs. (1)-(4)."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class SinusoidalTimeEncoding(nn.Module):
    """TE(.): sinusoidal encoding of a continuous time offset in seconds, with periods spaced
    geometrically between ``min_period`` and ``max_period``."""

    def __init__(self, dim: int, min_period: float = 1e-3, max_period: float = 86400.0):
        super().__init__()
        periods = np.geomspace(min_period, max_period, dim // 2)
        self.register_buffer("freq", torch.tensor(2 * math.pi / periods, dtype=torch.float32))
        self.dim = dim

    def forward(self, dt: torch.Tensor) -> torch.Tensor:
        angle = dt.unsqueeze(-1) * self.freq
        enc = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
        if enc.shape[-1] < self.dim:
            enc = torch.nn.functional.pad(enc, (0, self.dim - enc.shape[-1]))
        return enc


def lineage_graph(dt: torch.Tensor, lineage: torch.Tensor, mask: torch.Tensor, lambda_d: float) -> torch.Tensor:
    """Eq. (4): A_ij = 1[t_i < t_j] * l_ij * exp(-lambda_d (t_j - t_i)).

    l_ij = 1 when records i and j share a lineage key (process tree, file, flow, peer or host).
    A[b, i, j] is the weight of the edge from the earlier record i to the later record j.
    """
    same = (lineage.unsqueeze(2) == lineage.unsqueeze(1)) & (lineage.unsqueeze(2) >= 0)
    related = same.any(dim=-1)
    gap = dt.unsqueeze(1) - dt.unsqueeze(2)          # gap[b, i, j] = t_j - t_i
    forward = gap > 0
    valid = mask.unsqueeze(2) & mask.unsqueeze(1)
    edges = related & forward & valid
    return edges.float() * torch.exp(-lambda_d * gap.clamp(min=0.0))


def forward_graph(dt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Graph used when TELE is ablated: every earlier record links to every later one, unweighted."""
    gap = dt.unsqueeze(1) - dt.unsqueeze(2)
    valid = mask.unsqueeze(2) & mask.unsqueeze(1)
    return ((gap > 0) & valid).float()


class TELE(nn.Module):
    """h_i = W_x phi(x_i) + TE(t_i - t_1) + W_m m_i  (1);   z_i = h_i (1 - lambda_h (1 - g_i))  (3).

    phi(x_i) concatenates a learned embedding of the event token with the encoded numeric
    attributes. The integrity flag g_i (2) is computed by the custody layer (ttccv.custody).
    """

    def __init__(self, vocab_size: int, feature_dim: int, d: int, token_dim: int = 32, custody_dim: int = 6,
                 lambda_h: float = 0.5, lambda_d: float = 0.15, periods=(1e-3, 86400.0),
                 enabled: bool = True, static: bool = False):
        super().__init__()
        self.enabled, self.static = enabled, static
        self.lambda_h, self.lambda_d = lambda_h, lambda_d
        self.token = nn.Embedding(vocab_size, token_dim, padding_idx=0)
        self.W_x = nn.Linear(token_dim + feature_dim, d)
        self.use_custody = enabled and not static
        if self.use_custody:
            self.W_m = nn.Linear(custody_dim, d, bias=False)
            self.time = SinusoidalTimeEncoding(d, *periods)

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        mask = batch["mask"]
        phi = torch.cat([self.token(batch["tokens"]), batch["feats"]], dim=-1)
        h = self.W_x(phi)
        if self.use_custody:
            h = h + self.time(batch["dt"]) + self.W_m(batch["custody"])
            z = h * (1.0 - self.lambda_h * (1.0 - batch["g"])).unsqueeze(-1)
            A = lineage_graph(batch["dt"], batch["lineage"], mask, self.lambda_d)
        else:
            z = h
            A = torch.zeros(mask.shape[0], mask.shape[1], mask.shape[1], device=h.device) if self.static \
                else forward_graph(batch["dt"], mask)
        return z * mask.unsqueeze(-1), A
