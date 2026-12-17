"""Model selection on the validation split and evaluation of the baselines (Table 6, Table S4).

Every baseline receives the same pseudonymised windows, splits and labels as TT-CCV, and is
evaluated with a decision threshold of 0.50. Baselines produce class probabilities only, so
temporal consistency, custody compliance, causal consistency and the FRI are not defined for them.
Execution time is measured per sequence at batch size 1 from the in-memory window, including the
construction of the method's input (record encoding, rule items or behavioural summary).
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import torch

from .. import metrics
from ..adversarial import perturbed_set
from ..data.dataset import SequenceDataset, collate, to_device
from ..utils import get_logger
from .bilstm import predict_proba, train_bilstm
from .classical import boosted, random_forest
from .signatures import SignatureRules, StaticBinner, event_items
from .summaries import behavioural_summary, summaries

log = get_logger()
BASELINES = ("b1", "b2", "b3", "xgboost", "lightgbm", "catboost")


def grid(space: dict) -> list[dict]:
    keys = list(space)
    values = [space[k] if isinstance(space[k], list) else [space[k]] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def probability_metrics(y: np.ndarray, p1: np.ndarray, n_bins: int = 15) -> dict:
    res = metrics.detection(y, (p1 >= 0.5).astype(int))
    e = metrics.ece(np.stack([1 - p1, p1], 1), y, n_bins)
    res.update(ece=e, cr=100 * (1 - e), abstention=None, tcs=None, cucs=None, ccs=None, fri=None)
    return res


class Baseline:
    """Common interface: ``proba(windows)`` for a list of windows, ``proba_one(window)`` for latency."""

    name = "baseline"
    params: dict = {}

    def proba(self, windows) -> np.ndarray:
        raise NotImplementedError

    def proba_one(self, window) -> float:
        return float(self.proba([window])[0])


class B1(Baseline):
    name = "b1"

    def __init__(self, data, cfg, seed, device):
        c = cfg["b1"]
        self.device, self.template = device, data["test"]
        vocab, fdim = data["meta"]["vocab_size"], data["meta"]["feature_dim"]
        yv = np.array([it["y"] for it in data["val"].items])
        best = None
        for params in (grid(c["grid"]) if c.get("tune", True) else [c["selected"]]):
            model, _ = train_bilstm(data["train"], data["val"], vocab, fdim, params, seed, device,
                                    int(c.get("max_epochs", 50)), int(c.get("patience", 7)), int(c.get("batch_size", 32)))
            f1 = metrics.detection(yv, (predict_proba(model, data["val"], device) >= 0.5).astype(int))["macro_f1"]
            log.info("B1 %s: validation macro-F1 %.2f", params, f1)
            if best is None or f1 > best[0]:
                best = (f1, params, model)
        _, self.params, self.model = best

    def _dataset(self, windows):
        t = self.template
        return SequenceDataset(windows, t.keys, t.delta, t.hash_edges, t.count_clip, t.static)

    def proba(self, windows):
        return predict_proba(self.model, self._dataset(windows), self.device)

    @torch.no_grad()
    def proba_one(self, window):
        item = {**self.template.build(window), "index": 0}
        batch = to_device(collate([item]), self.device)
        self.model.eval()
        return float(torch.softmax(self.model(batch), -1)[0, 1])


class B2(Baseline):
    name = "b2"

    def __init__(self, data, cfg, seed, device):
        c = cfg["b2"]
        train, val = data["train"].windows, data["val"].windows
        self.static = bool(data["meta"].get("static", False))
        if self.static:
            self.binner = StaticBinner(int(c.get("static_features", 512)), int(c.get("static_bins", 4))).fit(
                np.stack([w.static_raw for w in train]))
        items_tr, items_va = [self.items(w) for w in train], [self.items(w) for w in val]
        ytr, yva = np.array([w.label for w in train]), np.array([w.label for w in val])
        best = None
        for params in (grid(c["grid"]) if c.get("tune", True) else [c["selected"]]):
            rules = SignatureRules(params["min_support"], params["min_confidence"]).fit(items_tr, ytr)
            rules.calibrate(items_va, yva)
            f1 = metrics.detection(yva, (rules.predict_proba(items_va) >= 0.5).astype(int))["macro_f1"]
            log.info("B2 %s: %d rules, validation macro-F1 %.2f", params, len(rules.rules), f1)
            if best is None or f1 > best[0]:
                best = (f1, params, rules)
        _, self.params, self.rules = best

    def items(self, w):
        return self.binner.items(w.static_raw) if self.static else event_items(w)

    def proba(self, windows):
        return self.rules.predict_proba([self.items(w) for w in windows])


class Tabular(Baseline):
    """B3 (random forest) and the gradient-boosted classifiers, on behavioural summaries."""

    def __init__(self, name, data, cfg, seed, device):
        self.name = name
        c = cfg[name]
        Xtr, Xva = summaries(data["train"].windows), summaries(data["val"].windows)
        ytr = np.array([w.label for w in data["train"].windows])
        yva = np.array([w.label for w in data["val"].windows])
        make = (lambda p: random_forest(p, seed)) if name == "b3" else (lambda p: boosted(name, p, seed))
        best = None
        for params in (grid(c["grid"]) if c.get("tune", True) else [c.get("selected", {})]):
            model = make(params).fit(Xtr, ytr)
            f1 = metrics.detection(yva, (model.predict_proba(Xva)[:, 1] >= 0.5).astype(int))["macro_f1"]
            log.info("%s %s: validation macro-F1 %.2f", name, params, f1)
            if best is None or f1 > best[0]:
                best = (f1, params, model)
        _, self.params, self.model = best

    def proba(self, windows):
        return self.model.predict_proba(summaries(windows))[:, 1]

    def proba_one(self, window):
        return float(self.model.predict_proba(behavioural_summary(window)[None])[0, 1])

    def single_thread(self):
        for attr in ("n_jobs", "thread_count"):
            if hasattr(self.model, attr):
                try:
                    self.model.set_params(**{attr: 1})
                except Exception:  # noqa: BLE001 - not every estimator exposes the parameter
                    pass


def build(name: str, data: dict, cfg: dict, seed: int, device) -> Baseline:
    if name == "b1":
        return B1(data, cfg, seed, device)
    if name == "b2":
        return B2(data, cfg, seed, device)
    return Tabular(name, data, cfg, seed, device)


def evaluate_baseline(method: Baseline, data: dict, cfg: dict, seed: int, adv_cfg: dict, delta: float,
                      latency_samples: int = 200, adversarial: bool = True) -> tuple[dict, dict]:
    test = data["test"]
    y = np.array([w.label for w in test.windows])
    p1 = method.proba(test.windows)
    result = {"method": method.name, "seed": seed, "params": method.params,
              "clean": probability_metrics(y, p1, int(cfg.get("ece_bins", 15)))}
    if adversarial:
        rng = np.random.default_rng(seed + 101)      # same perturbed sequences as for TT-CCV
        pert = perturbed_set(test.windows, data["train"].windows, int(adv_cfg.get("n_sequences", 2000)), rng,
                             test.keys, delta, adv_cfg, test.static)
        result["robustness"] = 100.0 * float(np.mean(method.proba(pert) >= 0.5))
        result["robustness_n"] = len(pert)
    if latency_samples:
        if isinstance(method, Tabular):
            method.single_thread()
        times = []
        for w in test.windows[:latency_samples]:
            start = time.perf_counter()
            method.proba_one(w)
            times.append(time.perf_counter() - start)
        result.update(latency_s=float(np.mean(times)), latency_sd=float(np.std(times)), n=len(times))
    return result, {"y": y, "p1": p1, "pred": (p1 >= 0.5).astype(int)}
