"""End-to-end runs used by the scripts: load a prepared dataset, train and evaluate TT-CCV or a
baseline for one seed, and write ``results.json`` and ``predictions.npz`` to the run folder."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .data.dataset import load_split
from .evaluate import evaluate_run
from .train import load_trained, train_ttccv
from .utils import get_logger, load_json, save_json

log = get_logger()


def load_data(data_dir: str | Path, cfg: dict) -> dict:
    data_dir = Path(data_dir)
    meta = load_json(data_dir / "meta.json")
    data = {split: load_split(data_dir, split, cfg) for split in ("train", "val", "test")}
    data["meta"] = meta
    log.info("loaded %s: %s", data_dir, {s: len(data[s]) for s in ("train", "val", "test")})
    return data


def run_ttccv(data: dict, cfg: dict, seed: int, out_dir: str | Path, device, ablation: str | None = None,
              adversarial: bool = True, latency: bool = True, audit: bool = False) -> dict:
    out_dir = Path(out_dir)
    static = bool(data["meta"].get("static", False))
    start = time.perf_counter()
    train_ttccv(cfg, data["train"], data["val"], int(data["meta"]["vocab_size"]), int(data["meta"]["feature_dim"]),
                seed, out_dir, device, ablation, static)
    train_time = time.perf_counter() - start
    model, info = load_trained(out_dir, device)
    result = evaluate_run(model, info, data, device, out_dir, adversarial, latency,
                          audit_path=out_dir / "audit_log.jsonl" if audit else None, seed=seed)
    result.update(dataset=data["meta"]["dataset"], split_mode=data["meta"].get("split_mode", "group"),
                  training_time_s=train_time, epochs_trained=info["epochs_trained"],
                  temperature=info["temperature"])
    save_json(result, out_dir / "results.json")
    return result


def run_baseline(name: str, data: dict, bcfg: dict, adv_cfg: dict, delta: float, seed: int,
                 out_dir: str | Path, device, adversarial: bool = True, latency_samples: int = 200) -> dict:
    from .baselines.runner import build, evaluate_baseline
    from .utils import set_seed

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    start = time.perf_counter()
    method = build(name, data, bcfg, seed, device)
    train_time = time.perf_counter() - start
    result, pred = evaluate_baseline(method, data, bcfg, seed, adv_cfg, delta, latency_samples, adversarial)
    result.update(dataset=data["meta"]["dataset"], split_mode=data["meta"].get("split_mode", "group"),
                  training_time_s=train_time)
    np.savez(out_dir / "predictions.npz", y=pred["y"], pred=pred["pred"], p1=pred["p1"])
    save_json(result, out_dir / "results.json")
    return result
