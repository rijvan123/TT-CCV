"""Admissibility-Constrained Attention Transformer (ACAT), Section 3.3, Eqs. (5)-(7).

The name refers to the constraint that custody violations place on attention; ACAT does not
assess legal admissibility.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def custody_cost(g: torch.Tensor, drift_ratio: torch.Tensor, r: torch.Tensor,
                 weights=(0.5, 0.3, 0.2)) -> tuple[torch.Tensor, torch.Tensor]:
    """Eq. (5): u_i = w_a (1 - g_i) + w_b min(1, |t_acq_i - t_i| / delta) + w_c (1 - r_i);
    C_ij = (u_i + u_j) / 2. ``drift_ratio`` is already min(1, drift / delta)."""
    w_a, w_b, w_c = weights
    u = w_a * (1.0 - g) + w_b * drift_ratio + w_c * (1.0 - r)
    return u, 0.5 * (u.unsqueeze(2) + u.unsqueeze(1))


class CustodyAttention(nn.Module):
    """Multi-head scaled dot-product attention with the additive custody penalty of Eq. (6)."""

    def __init__(self, d: int, n_heads: int, head_dim: int, lambda_c: float, dropout: float = 0.1,
                 penalty: bool = True):
        super().__init__()
        self.h, self.dh = n_heads, head_dim
        self.lambda_c = lambda_c
        self.penalty = penalty
        self.q = nn.Linear(d, n_heads * head_dim)
        self.k = nn.Linear(d, n_heads * head_dim)
        self.v = nn.Linear(d, n_heads * head_dim)
        self.o = nn.Linear(n_heads * head_dim, d)    # W_O of Eq. (7)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, C: torch.Tensor, mask: torch.Tensor):
        B, N, _ = x.shape
        q = self.q(x).view(B, N, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, N, self.h, self.dh).transpose(1, 2)
        v = self.v(x).view(B, N, self.h, self.dh).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if self.penalty:
            logits = logits - self.lambda_c * C.unsqueeze(1)
        logits = logits.masked_fill(~mask[:, None, None, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        att = torch.nan_to_num(att, nan=0.0)          # rows of padding positions
        out = (self.drop(att) @ v).transpose(1, 2).reshape(B, N, self.h * self.dh)
        return self.o(out), att


class ACATBlock(nn.Module):
    def __init__(self, d: int, hidden: int, n_heads: int, head_dim: int, lambda_c: float, dropout: float,
                 penalty: bool):
        super().__init__()
        self.attn = CustodyAttention(d, n_heads, head_dim, lambda_c, dropout, penalty)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, d))
        self.norm2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, C, mask):
        a, att = self.attn(x, C, mask)
        x = self.norm1(x + self.drop(a))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x * mask.unsqueeze(-1), att


class ACAT(nn.Module):
    """Stack of custody-penalised attention blocks. With ``penalty=False`` (ablation
    'Without ACAT') it reduces to ordinary attention."""

    def __init__(self, d: int, hidden: int, n_heads: int, head_dim: int, n_layers: int, lambda_c: float,
                 cost_weights=(0.5, 0.3, 0.2), dropout: float = 0.1, penalty: bool = True):
        super().__init__()
        self.cost_weights = tuple(cost_weights)
        self.penalty = penalty
        self.blocks = nn.ModuleList([ACATBlock(d, hidden, n_heads, head_dim, lambda_c, dropout, penalty)
                                     for _ in range(n_layers)])

    def forward(self, z: torch.Tensor, batch: dict):
        mask = batch["mask"]
        u, C = custody_cost(batch["g"], batch["drift_ratio"], batch["r"], self.cost_weights)
        x, atts = z, []
        for block in self.blocks:
            x, att = block(x, C, mask)
            atts.append(att)
        return x, atts, C
