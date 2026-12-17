"""Probabilistic Chain-of-Custody Verifier (PCCV), Section 3.5, Eqs. (10)-(11)."""
from __future__ import annotations

import numpy as np
import torch


class CustodyPosterior:
    """Eq. (10): P(V=1 | D) = pi prod_k P(d_k|V=1) / [pi prod_k P(d_k|V=1) + (1-pi) prod_k P(d_k|V=0)].

    D are the K = 5 discretised custody indicators of a window (ttccv.custody). The likelihoods
    are frequency counts with Laplace smoothing on the training split; pi is the configured prior.
    """

    def __init__(self, cardinalities: list[int], prior: float = 0.7, alpha: float = 1.0):
        self.card = list(cardinalities)
        self.prior = float(prior)
        self.alpha = float(alpha)
        self.lik1: list[np.ndarray] = []
        self.lik0: list[np.ndarray] = []

    def fit(self, D: np.ndarray, intact: np.ndarray) -> "CustodyPosterior":
        D = np.asarray(D, dtype=np.int64)
        intact = np.asarray(intact, dtype=bool)
        self.lik1, self.lik0 = [], []
        for k, c in enumerate(self.card):
            vals = np.clip(D[:, k], 0, c - 1)
            n1 = np.bincount(vals[intact], minlength=c).astype(float)
            n0 = np.bincount(vals[~intact], minlength=c).astype(float)
            self.lik1.append((n1 + self.alpha) / (n1.sum() + self.alpha * c))
            self.lik0.append((n0 + self.alpha) / (n0.sum() + self.alpha * c))
        return self

    def posterior(self, D: np.ndarray) -> np.ndarray:
        D = np.atleast_2d(np.asarray(D, dtype=np.int64))
        log1 = np.full(len(D), np.log(self.prior))
        log0 = np.full(len(D), np.log(1.0 - self.prior))
        for k, c in enumerate(self.card):
            vals = np.clip(D[:, k], 0, c - 1)
            log1 += np.log(self.lik1[k][vals])
            log0 += np.log(self.lik0[k][vals])
        m = np.maximum(log1, log0)
        return np.exp(log1 - m) / (np.exp(log1 - m) + np.exp(log0 - m))

    def state(self) -> dict:
        return {"card": self.card, "prior": self.prior, "alpha": self.alpha,
                "lik1": [x.tolist() for x in self.lik1], "lik0": [x.tolist() for x in self.lik0]}

    @classmethod
    def from_state(cls, s: dict) -> "CustodyPosterior":
        obj = cls(s["card"], s["prior"], s["alpha"])
        obj.lik1 = [np.asarray(x) for x in s["lik1"]]
        obj.lik0 = [np.asarray(x) for x in s["lik0"]]
        return obj


@torch.no_grad()
def mc_dropout(head: torch.nn.Module, pooled: torch.Tensor, passes: int = 500, temperature: float = 1.0,
               chunk: int = 100) -> dict:
    """Eq. (11): S stochastic forward passes with dropout active.

    Dropout is applied in the classification head over cached CFC-GN representations, so one
    pass costs a single small MLP evaluation. Returns the mean class distribution p_bar, the
    variance sigma^2 of the predicted-class probability (1/S normalisation, as in Eq. 11) and the
    95% interval from the empirical 2.5% and 97.5% quantiles of the S samples.
    """
    was_training = head.training
    head.train()
    samples = []
    for start in range(0, passes, chunk):
        s = min(chunk, passes - start)
        rep = pooled.unsqueeze(0).expand(s, -1, -1).reshape(s * pooled.shape[0], -1)
        logits = head(rep).view(s, pooled.shape[0], -1)
        samples.append(torch.softmax(logits / temperature, dim=-1))
    head.train(was_training)
    p = torch.cat(samples, dim=0)                          # (S, B, C)
    p_bar = p.mean(0)
    pred = p_bar.argmax(-1)
    pc = p.gather(2, pred.view(1, -1, 1).expand(p.shape[0], -1, 1)).squeeze(-1)   # (S, B)
    var = ((pc - pc.mean(0)) ** 2).mean(0)
    lo = torch.quantile(pc, 0.025, dim=0)
    hi = torch.quantile(pc, 0.975, dim=0)
    return {"p_bar": p_bar, "var": var, "lo": lo, "hi": hi}
