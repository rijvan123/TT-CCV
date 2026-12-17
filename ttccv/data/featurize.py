"""Attribute encoding (Section 4.1): categorical values become event tokens, numeric values are
normalised and projected to a fixed dimension (128 in the paper). Fitted on the training split only."""
from __future__ import annotations

from collections import Counter

import numpy as np

PAD, UNK = 0, 1


class Featurizer:
    def __init__(self, feature_dim: int = 128, max_vocab: int = 4096, seed: int = 0, clip: float = 10.0):
        self.feature_dim = feature_dim
        self.max_vocab = max_vocab
        self.seed = seed
        self.clip = clip
        self.vocab: dict[str, int] = {}
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.proj: np.ndarray | None = None

    # ------------------------------------------------------------------ fitting
    def fit(self, tokens, numeric: np.ndarray) -> "Featurizer":
        counts = Counter(str(t) for t in tokens)
        self.vocab = {tok: i + 2 for i, (tok, _) in enumerate(counts.most_common(self.max_vocab - 2))}
        x = self._signed_log(numeric)
        self.mean = x.mean(axis=0) if len(x) else np.zeros(numeric.shape[1])
        std = x.std(axis=0) if len(x) else np.ones(numeric.shape[1])
        self.std = np.where(std < 1e-8, 1.0, std)
        dim = numeric.shape[1]
        if dim > self.feature_dim:
            rng = np.random.default_rng(self.seed)
            self.proj = (rng.standard_normal((dim, self.feature_dim)) / np.sqrt(self.feature_dim)).astype(np.float64)
        else:
            self.proj = None
        return self

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + 2

    # ------------------------------------------------------------------ transform
    @staticmethod
    def _signed_log(numeric: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(np.asarray(numeric, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.sign(x) * np.log1p(np.abs(x))

    def transform_tokens(self, tokens) -> np.ndarray:
        return np.array([self.vocab.get(str(t), UNK) for t in tokens], dtype=np.int32)

    def transform_numeric(self, numeric: np.ndarray) -> np.ndarray:
        x = (self._signed_log(numeric) - self.mean) / self.std
        x = np.clip(x, -self.clip, self.clip)
        if self.proj is not None:
            x = x @ self.proj
        elif x.shape[1] < self.feature_dim:
            x = np.pad(x, ((0, 0), (0, self.feature_dim - x.shape[1])))
        return x.astype(np.float32)

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict:
        return {"feature_dim": self.feature_dim, "max_vocab": self.max_vocab, "seed": self.seed,
                "clip": self.clip, "vocab": self.vocab,
                "mean": None if self.mean is None else self.mean.tolist(),
                "std": None if self.std is None else self.std.tolist(),
                "has_proj": self.proj is not None}

    @classmethod
    def from_state(cls, s: dict, n_numeric: int | None = None) -> "Featurizer":
        f = cls(s["feature_dim"], s["max_vocab"], s["seed"], s["clip"])
        f.vocab = dict(s["vocab"])
        f.mean = None if s["mean"] is None else np.asarray(s["mean"])
        f.std = None if s["std"] is None else np.asarray(s["std"])
        if s.get("has_proj"):
            dim = len(f.mean) if n_numeric is None else n_numeric
            rng = np.random.default_rng(f.seed)
            f.proj = rng.standard_normal((dim, f.feature_dim)) / np.sqrt(f.feature_dim)
        return f
