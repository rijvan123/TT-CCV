"""Causal Forensic Consistency Graph Network (CFC-GN), Section 3.4, Eqs. (8)-(9).

Message passing runs only over the candidate graph of Eq. (4), whose edges point forward in time.
Each of the top-k attention edges is tested by a model-level intervention that removes the edge
and measures the change in the predicted class distribution (Eq. 9). Under the assumptions of
Section 3.4 this measures the dependence of the model's output on an edge, not real-world causation.
"""
from __future__ import annotations

import torch
from torch import nn


class CFCGN(nn.Module):
    """H_i^(l+1) = ReLU( W_0^(l) H_i^(l) + sum_{j: A_ji > 0} A_ji W_1^(l) H_j^(l) )   (8)

    A LayerNorm after each layer keeps the scale of the summed messages stable; it does not
    change which records exchange messages."""

    def __init__(self, d_in: int, hidden: int, n_layers: int = 3, dropout: float = 0.1, layer_norm: bool = True):
        super().__init__()
        dims = [d_in] + [hidden] * n_layers
        self.W0 = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers)])
        self.W1 = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) if layer_norm else nn.Identity() for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, H: torch.Tensor, A: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = H
        At = A.transpose(-1, -2)                      # At[b, i, j] = A[b, j, i]: messages j -> i
        for W0, W1, norm in zip(self.W0, self.W1, self.norms):
            x = torch.relu(W0(x) + At @ W1(x))
            x = self.drop(norm(x)) * mask.unsqueeze(-1)
        return x


def topk_edges(A: torch.Tensor, att: torch.Tensor, k: int, mode: str = "per_target") -> torch.Tensor:
    """Candidate edges (A_ij > 0) ranked by the attention that the later record j places on the
    earlier record i. ``per_target`` keeps the k strongest incoming edges of every record
    (Table 7); ``global`` keeps the k strongest edges of the sequence. Returns (E, 2) [i, j]."""
    cand = A > 0
    score = att.transpose(0, 1).masked_fill(~cand, float("-inf"))   # score[i, j] = att[j, i]
    if mode == "global":
        flat = score.flatten()
        n_cand = int(cand.sum())
        if n_cand == 0:
            return torch.zeros(0, 2, dtype=torch.long, device=A.device)
        idx = flat.topk(min(k, n_cand)).indices
        N = A.shape[0]
        return torch.stack([idx // N, idx % N], dim=1)
    edges = []
    for j in range(A.shape[1]):
        col = score[:, j]
        n_cand = int(cand[:, j].sum())
        if n_cand == 0:
            continue
        top = col.topk(min(k, n_cand)).indices
        edges.append(torch.stack([top, torch.full_like(top, j)], dim=1))
    if not edges:
        return torch.zeros(0, 2, dtype=torch.long, device=A.device)
    return torch.cat(edges, dim=0)


@torch.no_grad()
def intervene(model, H: torch.Tensor, A: torch.Tensor, mask: torch.Tensor, att: torch.Tensor, k: int,
              theta: float, mode: str = "per_target", normalization: str = "max", chunk: int = 256) -> dict:
    """Edge-intervention test of one sequence (Eq. 9, Algorithm 1 lines 8-11).

    H: (N, d) ACAT output, A: (N, N) candidate graph, mask: (N,), att: (N, N) attention of the
    last ACAT layer averaged over heads. Returns the tested edges, Delta_ij, the retained edges
    and the causal score S_c = |E_ret & E_topk| / |E_topk|.

    ``normalization='max'`` divides Delta by its largest value in the sequence before applying
    the threshold theta; ``'none'`` applies theta to Delta as defined in Eq. (9).
    """
    edges = topk_edges(A, att, k, mode)
    if len(edges) == 0:
        return {"edges": edges, "delta": torch.zeros(0), "retained": torch.zeros(0, dtype=torch.bool), "s_c": None}
    p_full = torch.softmax(model.head(model.pool(model.cfcgn(H[None], A[None], mask[None]), mask[None])), -1)[0]
    deltas = []
    for start in range(0, len(edges), chunk):
        e = edges[start:start + chunk]
        A_rep = A.unsqueeze(0).repeat(len(e), 1, 1)
        A_rep[torch.arange(len(e)), e[:, 0], e[:, 1]] = 0.0          # G \ (i -> j)
        m = mask.unsqueeze(0).expand(len(e), -1)
        nodes = model.cfcgn(H.unsqueeze(0).expand(len(e), -1, -1), A_rep, m)
        p = torch.softmax(model.head(model.pool(nodes, m)), -1)
        deltas.append((p - p_full).abs().sum(-1))                       # || p(y|G) - p(y|G\e) ||_1
    delta = torch.cat(deltas)
    score = delta / delta.max() if normalization == "max" and float(delta.max()) > 0 else delta
    retained = score >= theta
    return {"edges": edges, "delta": delta, "retained": retained, "s_c": float(retained.float().mean())}


@torch.no_grad()
def attention_explanation(A: torch.Tensor, att: torch.Tensor, k: int, theta: float, mode: str = "per_target") -> dict:
    """Explanation used when CFC-GN is ablated: the top-k attention edges, retained when their
    attention weight, normalised by the largest one, is at least theta."""
    edges = topk_edges(A, att, k, mode)
    if len(edges) == 0:
        return {"edges": edges, "delta": torch.zeros(0), "retained": torch.zeros(0, dtype=torch.bool), "s_c": None}
    w = att[edges[:, 1], edges[:, 0]]
    score = w / w.max() if float(w.max()) > 0 else w
    retained = score >= theta
    return {"edges": edges, "delta": score, "retained": retained, "s_c": float(retained.float().mean())}
