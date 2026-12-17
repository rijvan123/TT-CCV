"""Evaluation metrics of Table 8. All scores are percentages."""
from __future__ import annotations

import numpy as np

FRI_WEIGHTS = {"accuracy": 0.35, "tcs": 0.20, "cucs": 0.15, "ccs": 0.15, "cr": 0.15}


def detection(y: np.ndarray, pred: np.ndarray) -> dict:
    """Accuracy, precision, recall, macro-F1 and false-alarm rate (FAR = FP / (FP + TN)),
    computed before referral on all test sequences."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def safe(a, b):
        return 100.0 * a / b if b else 0.0

    precision, recall = safe(tp, tp + fp), safe(tp, tp + fn)
    f1_pos = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    p_neg, r_neg = safe(tn, tn + fn), safe(tn, tn + fp)
    f1_neg = 2 * p_neg * r_neg / (p_neg + r_neg) if p_neg + r_neg else 0.0
    return {"accuracy": safe(tp + tn, len(y)), "precision": precision, "recall": recall,
            "macro_f1": (f1_pos + f1_neg) / 2, "far": safe(fp, fp + tn), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins on the top-label confidence."""
    probs = np.asarray(probs, dtype=float)
    conf = probs.max(-1)
    correct = (probs.argmax(-1) == np.asarray(y)).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(total)


def confidence_reliability(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """CR = 100 (1 - ECE)."""
    return 100.0 * (1.0 - ece(probs, y, n_bins))


def reachable_pairs(edges: list[tuple[int, int]]) -> set[tuple[int, int]]:
    """All ordered pairs (u, v) joined by a directed path of retained edges."""
    succ: dict[int, set[int]] = {}
    for a, b in edges:
        succ.setdefault(a, set()).add(b)
    pairs = set()
    for start in succ:
        stack, seen = list(succ[start]), set()
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            pairs.add((start, v))
            stack.extend(succ.get(v, ()))
    return pairs


def temporal_consistency(explanations: list[list[tuple[int, int]]], t_acq: list[np.ndarray],
                         pairs: str = "path") -> tuple[float | None, int]:
    """TCS: share of event pairs on the retained causal paths whose order in the explanation
    (earlier -> later by source timestamps) agrees with the order of the trusted acquisition
    timestamps. ``pairs='path'`` uses all pairs joined by a path of retained edges, ``'edge'``
    only the retained edges themselves. Returns (score, number of pairs)."""
    agree = total = 0
    for edges, ta in zip(explanations, t_acq):
        ps = reachable_pairs(edges) if pairs == "path" else set(edges)
        for u, v in ps:
            total += 1
            agree += int(ta[u] < ta[v])
    return (100.0 * agree / total if total else None), total


def custody_compliance(pred_intact: np.ndarray, true_intact: np.ndarray) -> float:
    """CuCS: accuracy of the sequence-level custody decision against the injected violations."""
    return 100.0 * float(np.mean(np.asarray(pred_intact) == np.asarray(true_intact)))


def causal_consistency(retained: list[set], reference: list[set]) -> tuple[float | None, dict]:
    """CCS: edge-level F1 between retained causal edges and the annotated reference edges,
    micro-averaged over the sequences that have reference edges."""
    tp = fp = fn = 0
    for ret, ref in zip(retained, reference):
        if not ref:
            continue
        tp += len(ret & ref)
        fp += len(ret - ref)
        fn += len(ref - ret)
    if tp + fp + fn == 0:
        return None, {"tp": 0, "fp": 0, "fn": 0}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return 100.0 * f1, {"tp": tp, "fp": fp, "fn": fn, "precision": 100 * precision, "recall": 100 * recall}


def fri(accuracy, tcs, cucs, ccs, cr, weights: dict = FRI_WEIGHTS) -> float | None:
    """FRI = 0.35 Acc + 0.20 TCS + 0.15 CuCS + 0.15 CCS + 0.15 CR; defined only where all five are."""
    parts = {"accuracy": accuracy, "tcs": tcs, "cucs": cucs, "ccs": ccs, "cr": cr}
    if any(v is None for v in parts.values()):
        return None
    return float(sum(weights[k] * v for k, v in parts.items()))
