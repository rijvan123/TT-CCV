"""Statistical protocol of Section 4.6 (Table S1): paired t-tests over seeds with t-distribution
confidence intervals, Holm correction, Cohen's d_z and exact McNemar tests."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_t(a, b, confidence: float = 0.95) -> dict:
    """Paired t-test of a - b over seeds (df = n - 1)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    tcrit = stats.t.ppf(0.5 + confidence / 2, n - 1) if n > 1 else float("nan")
    t = mean / se if se and se > 0 else float("inf") if mean > 0 else float("nan")
    p = float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else 0.0
    return {"diff": mean, "ci_low": mean - tcrit * se, "ci_high": mean + tcrit * se, "sd": sd,
            "t": t, "df": n - 1, "p": p, "dz": mean / sd if sd > 0 else float("inf")}


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact McNemar test on paired predictions: n01 = only A correct, n10 = only B correct."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    n = n01 + n10
    p = float(stats.binomtest(min(n01, n10), n, 0.5).pvalue) if n else 1.0
    return {"only_a": n01, "only_b": n10, "p": p}
