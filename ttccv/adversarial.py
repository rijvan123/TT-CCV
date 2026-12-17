"""Grey-box adversarial evaluation (Section 4.5).

The attacker knows the feature representation but not the model parameters or the custody keys.
Applied to malicious test sequences: insertion of benign events (up to 5% of the sequence length),
timestamp jitter within +-delta and perturbation of non-functional features within a normalised
bound epsilon. Perturbations happen before acquisition, so inserted events receive valid custody
metadata (hashed, signed and chained together with the genuine records) and cannot be detected
by the integrity checks; a sequence that carried an injected custody violation keeps one of the
same type. For the static EMBER variant only the feature perturbation applies.
"""
from __future__ import annotations

import numpy as np

from . import custody
from .data.store import Window


def benign_pool(windows: list[Window]) -> list[tuple]:
    """Benign records (token, features, lineage row) from benign training windows."""
    pool = []
    for w in windows:
        if w.label == 0:
            for i in range(w.n):
                pool.append((int(w.tokens[i]), w.feats[i].copy(), w.lineage[i].copy()))
    return pool


def perturb(w: Window, pool: list[tuple], rng: np.random.Generator, keys: custody.CustodyKeys | None,
            delta: float, insert_fraction: float = 0.05, jitter: float = 0.002, epsilon: float = 0.02,
            nonfunctional: np.ndarray | None = None, static: bool = False) -> Window:
    out = w.copy()
    dims = np.arange(out.feats.shape[1]) if nonfunctional is None else np.asarray(nonfunctional)
    noise = rng.uniform(-epsilon, epsilon, size=(out.n, len(dims))).astype(np.float32)
    out.feats[:, dims] += noise
    if static or keys is None:
        if out.static_raw is not None:
            out.static_raw = out.static_raw + rng.uniform(-epsilon, epsilon, out.static_raw.shape).astype(np.float32)
        return out
    # benign insertions
    m = int(np.floor(insert_fraction * out.n))
    if m > 0 and pool:
        for c in range(m):
            p = int(rng.integers(1, out.n))
            tok, feat, _lin = pool[int(rng.integers(len(pool)))]
            t_new = rng.uniform(out.t[p - 1], out.t[p]) if out.t[p] > out.t[p - 1] else out.t[p]
            rid = f"{out.seq_id}:ins{c}".encode()
            out.tokens = np.insert(out.tokens, p, tok)
            out.feats = np.insert(out.feats, p, feat, axis=0)
            out.t = np.insert(out.t, p, t_new)
            out.source = np.insert(out.source, p, out.source[p - 1])
            out.lineage = np.insert(out.lineage, p, np.full(out.lineage.shape[1], -1), axis=0)
            out.record_id = np.insert(out.record_id.astype("S64"), p, rid)
    # timestamp jitter within +-delta (records keep their order of capture)
    out.t = out.t + rng.uniform(-jitter, jitter, out.n)
    # re-acquire: the perturbed sequence is captured, hashed, signed and chained as a whole
    vtype = w.vtype
    custody.acquire(out, keys, rng, delta)
    if vtype >= 0:
        custody.inject_violation(out, custody.VIOLATION_TYPES[vtype], keys, rng, delta,
                                 n_records=max(1, len(w.vpos)))
    return out


def perturbed_set(test: list[Window], train: list[Window], n: int, rng: np.random.Generator,
                  keys, delta: float, cfg: dict, static: bool = False) -> list[Window]:
    """Sample ``n`` malicious test sequences and perturb each of them."""
    idx = np.flatnonzero(np.array([w.label for w in test]) == 1)
    idx = rng.choice(idx, size=min(n, len(idx)), replace=False)
    pool = [] if static else benign_pool(train)
    return [perturb(test[i], pool, rng, keys, delta, float(cfg.get("insert_fraction", 0.05)),
                    float(cfg.get("jitter", delta)), float(cfg.get("epsilon", 0.02)), static=static) for i in idx]
