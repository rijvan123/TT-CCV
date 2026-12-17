"""B2: training-derived signature rules with a calibrated match score (Table 6).

Signatures are items that occur in malicious training windows: event tokens and ordered token
pairs (event datasets) or quantile-binned static features (EMBER). A rule is kept when its
support (number of malicious training windows containing it) is at least ``min_support`` and its
confidence (share of the windows containing it that are malicious) is at least ``min_confidence``
(the "threshold" of the validation grid). The match score of a window is the highest confidence
among its matching rules, calibrated to a probability with isotonic regression on the validation
split; the decision threshold is 0.50 as for every baseline."""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ..data.store import Window


def event_items(w: Window) -> set[str]:
    order = np.argsort(w.t, kind="stable")
    toks = w.tokens[order].tolist()
    items = {f"u{t}" for t in toks}
    items.update(f"b{a}>{b}" for a, b in zip(toks[:-1], toks[1:]))
    return items


class StaticBinner:
    """Quantile bins of the most variable static features (fitted on training data)."""

    def __init__(self, n_features: int = 512, n_bins: int = 4):
        self.n_features, self.n_bins = n_features, n_bins

    def fit(self, X: np.ndarray) -> "StaticBinner":
        self.idx = np.argsort(X.var(0))[::-1][: self.n_features]
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = np.quantile(X[:, self.idx], qs, axis=0).T
        return self

    def items(self, x: np.ndarray) -> set[str]:
        vals = x[self.idx]
        bins = [int(np.searchsorted(e, v, side="right")) for e, v in zip(self.edges, vals)]
        return {f"f{i}:{b}" for i, b in zip(self.idx.tolist(), bins)}


class SignatureRules:
    def __init__(self, min_support: int = 25, min_confidence: float = 0.5):
        self.min_support = int(min_support)
        self.min_confidence = float(min_confidence)
        self.rules: dict[str, float] = {}
        self.calibrator: IsotonicRegression | None = None

    def fit(self, item_sets: list[set[str]], y: np.ndarray) -> "SignatureRules":
        total, malicious = Counter(), Counter()
        for items, label in zip(item_sets, y):
            total.update(items)
            if label == 1:
                malicious.update(items)
        self.rules = {}
        for item, sup in malicious.items():
            conf = sup / total[item]
            if sup >= self.min_support and conf >= self.min_confidence:
                self.rules[item] = conf
        return self

    def raw_score(self, item_sets: list[set[str]]) -> np.ndarray:
        return np.array([max((self.rules[i] for i in items if i in self.rules), default=0.0) for items in item_sets])

    def calibrate(self, item_sets: list[set[str]], y: np.ndarray) -> "SignatureRules":
        self.calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.calibrator.fit(self.raw_score(item_sets), np.asarray(y, dtype=float))
        return self

    def predict_proba(self, item_sets: list[set[str]]) -> np.ndarray:
        s = self.raw_score(item_sets)
        return self.calibrator.predict(s) if self.calibrator is not None else s
