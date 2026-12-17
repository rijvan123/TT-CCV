"""Behavioural summaries of a window, the input of B3 and of the gradient-boosted classifiers
(Table 6, Table S4). For the static EMBER variant the raw static PE features are used instead.
Baselines receive the same pseudonymised windows as TT-CCV but no custody metadata."""
from __future__ import annotations

import numpy as np

from ..data.store import Window


def behavioural_summary(w: Window, n_tokens: int = 256) -> np.ndarray:
    if w.static_raw is not None:
        return w.static_raw.astype(np.float32)
    n = max(w.n, 1)
    tok = np.minimum(w.tokens, n_tokens - 1)
    hist = np.bincount(tok, minlength=n_tokens)[:n_tokens] / n
    f = w.feats
    duration = float(w.t.max() - w.t.min()) if w.n else 0.0
    lineage_distinct = [len(set(w.lineage[:, k][w.lineage[:, k] >= 0].tolist())) / n for k in range(w.lineage.shape[1])]
    extra = [np.log1p(duration), np.log1p(n / max(duration, 1e-3)), n, len(set(w.tokens.tolist())) / n,
             len(set(w.source.tolist())) / n] + lineage_distinct
    return np.concatenate([hist, f.mean(0), f.std(0), f.min(0), f.max(0), extra]).astype(np.float32)


def summaries(windows: list[Window], n_tokens: int = 256) -> np.ndarray:
    return np.stack([behavioural_summary(w, n_tokens) for w in windows])
