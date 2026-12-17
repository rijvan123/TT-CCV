"""Legal-Aware Decision Fusion and Audit Layer (LDF-AL), Section 3.6, Eqs. (12)-(13).

"Legal-aware" refers to the evidential practices the layer supports (calibrated confidence,
abstention, an audit record an examiner can review); it does not assess legal admissibility.
The audit record itself is written by ttccv.audit.
"""
from __future__ import annotations

import numpy as np
import torch

ABSTAIN = -1


class TemperatureScaler:
    """Temperature scaling of the class probabilities, fitted on the validation split."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    def fit(self, logits: torch.Tensor, y: torch.Tensor, max_iter: int = 200) -> "TemperatureScaler":
        logits = logits.detach().float()
        y = y.detach().long()
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)
        nll = torch.nn.CrossEntropyLoss()

        def closure():
            opt.zero_grad()
            loss = nll(logits / log_t.exp(), y)
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(log_t.detach().exp().clamp(0.05, 20.0))
        return self


def reliability(confidence: np.ndarray, s_c, p_v, weights=(0.4, 0.3, 0.3)) -> np.ndarray:
    """Eq. (12): R = w1 max_c p_bar_c + w2 S_c + w3 P(V=1|D).

    Where S_c or the custody posterior is not defined (the static EMBER variant has no lineage
    edges or custody metadata), R is computed from the defined components with their weights
    renormalised to sum to one."""
    confidence = np.asarray(confidence, dtype=float)
    parts = [(weights[0], confidence)]
    if s_c is not None:
        parts.append((weights[1], np.asarray(s_c, dtype=float)))
    if p_v is not None:
        parts.append((weights[2], np.asarray(p_v, dtype=float)))
    total = sum(w for w, _ in parts)
    return sum(w * v for w, v in parts) / total


def decide(p_bar: np.ndarray, var: np.ndarray, R: np.ndarray, tau_r: float, tau_sigma: float):
    """Predicted class if R >= tau_R and sigma^2 <= tau_sigma; otherwise abstain and refer the
    sequence to an examiner (Algorithm 1, lines 14-18)."""
    pred = np.asarray(p_bar).argmax(-1)
    accept = (np.asarray(R) >= tau_r) & (np.asarray(var) <= tau_sigma)
    return pred, np.where(accept, pred, ABSTAIN), ~accept


def admissibility_loss(atts: list[torch.Tensor], C: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L_adm = (1/N^2) sum_ij alpha_ij C_ij, averaged over heads, layers and sequences."""
    n = mask.sum(-1).clamp(min=1).float()
    total = 0.0
    for att in atts:
        a = att.mean(1)                                            # average over heads
        total = total + (a * C).sum((-1, -2)) / n ** 2
    return (total / len(atts)).mean()


def causal_loss(atts: list[torch.Tensor], dt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L_causal = (1/N) sum_i sum_{j: t_j > t_i} alpha_ij: attention placed on later events."""
    n = mask.sum(-1).clamp(min=1).float()
    later = (dt.unsqueeze(1) > dt.unsqueeze(2)) & mask.unsqueeze(1) & mask.unsqueeze(2)   # [b, i, j]: t_j > t_i
    total = 0.0
    for att in atts:
        a = att.mean(1)
        total = total + (a * later).sum((-1, -2)) / n
    return (total / len(atts)).mean()
