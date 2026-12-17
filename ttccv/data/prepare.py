"""Sequence construction for the event datasets (Section 4.1, Table 5).

Pipeline: logging-noise filter -> windows of 50-120 records formed inside each split unit ->
group-disjoint assignment of split units to train/val/test -> sampling to the sizes of Table 5
(balanced test set) -> attribute encoding fitted on the training split -> synthetic custody
metadata with violations injected independently of the class label.

Windows are formed inside each split unit (host and capture day, host and attack scenario, or
capture scenario), so no window ever spans two splits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .. import custody
from ..privacy import Pseudonymizer
from ..utils import get_logger, save_json
from .featurize import Featurizer
from .store import Window, save_windows

SPLITS = ("test", "val", "train")
REQUIRED_COLUMNS = ("record_id", "t", "source", "token", "label", "group", "stream")
log = get_logger()


@dataclass
class RecordTable:
    """Records of one dataset in a common schema, produced by the dataset loaders.

    meta columns: record_id, t (s), source, token, label (0/1), group (split unit), stream
    (sequence the windows are cut from), one ``lin_<type>`` column per lineage relation
    ('' = none) and optionally ``noise`` (a loader-specific logging-noise score in [0, 1]).
    """
    meta: pd.DataFrame
    numeric: np.ndarray
    numeric_names: list[str]
    lineage_types: list[str]
    ref_edges: Optional[pd.DataFrame] = None   # columns src, dst (record ids), annotated causal edges
    info: dict = field(default_factory=dict)

    def validate(self) -> None:
        missing = [c for c in REQUIRED_COLUMNS if c not in self.meta.columns]
        if missing:
            raise ValueError(f"record table lacks columns {missing}")
        for lt in self.lineage_types:
            if f"lin_{lt}" not in self.meta.columns:
                raise ValueError(f"record table lacks lineage column lin_{lt}")
        if len(self.meta) != len(self.numeric):
            raise ValueError("meta and numeric have different lengths")


# --------------------------------------------------------------------------- filtering
def noise_scores(table: RecordTable) -> np.ndarray:
    """Logging-noise score of each record: share of malformed (non-finite) numeric fields,
    or a loader-provided score when larger."""
    if table.numeric.shape[1]:
        score = (~np.isfinite(table.numeric)).mean(axis=1)
    else:
        score = np.zeros(len(table.meta))
    if "noise" in table.meta.columns:
        score = np.maximum(score, table.meta["noise"].to_numpy(dtype=float))
    return score


def filter_noise(table: RecordTable, threshold: float) -> RecordTable:
    keep = noise_scores(table) <= threshold
    removed = int((~keep).sum())
    if removed:
        log.info("removed %d of %d records with logging-noise score above %.3f", removed, len(keep), threshold)
    meta = table.meta.loc[keep].reset_index(drop=True)
    return RecordTable(meta, table.numeric[keep], table.numeric_names, table.lineage_types,
                       table.ref_edges, {**table.info, "noise_removed": removed})


# --------------------------------------------------------------------------- windows
def make_windows(meta: pd.DataFrame, window_min: int, window_max: int, stride: float | None,
                 rng: np.random.Generator, label_rule: str = "any") -> list[tuple[str, np.ndarray, int]]:
    """Cut each (group, stream) into windows of window_min..window_max records in time order.

    ``stride`` is the step as a fraction of the window length (None = non-overlapping).
    A window is malicious when it contains an attack record (``label_rule='any'``) or when
    most of its records are attack records (``'majority'``).
    """
    labels = meta["label"].to_numpy()
    times = meta["t"].to_numpy()
    out = []
    for (group, _stream), rows in meta.groupby(["group", "stream"], sort=False).indices.items():
        rows = rows[np.argsort(times[rows], kind="stable")]
        pos = 0
        while pos < len(rows):
            length = int(rng.integers(window_min, window_max + 1))
            if pos + length > len(rows):
                length = len(rows) - pos
                if length < window_min:
                    break
            idx = rows[pos:pos + length]
            lab = labels[idx]
            label = int(lab.any()) if label_rule == "any" else int(lab.mean() >= 0.5)
            out.append((str(group), idx, label))
            pos += length if stride is None else max(1, int(round(stride * length)))
    return out


def _targets(sizes: dict, balance: bool, class_ratio: float) -> dict:
    out = {}
    for split in SPLITS:
        n = int(sizes[split])
        n1 = n // 2 if balance else int(round(n * class_ratio))
        out[split] = [n - n1, n1]
    return out


def assign_groups(windows: list, targets: dict, rng: np.random.Generator) -> dict:
    """Group-disjoint assignment: every split unit goes to exactly one split. Units are taken
    in random order and placed where the share of the target filled for their dominant class
    is lowest, so each split receives units of both classes in proportion to its size."""
    counts: dict[str, list[int]] = {}
    for g, _idx, lab in windows:
        counts.setdefault(g, [0, 0])[lab] += 1
    order = list(counts)
    rng.shuffle(order)
    filled = {s: [0, 0] for s in SPLITS}
    assignment = {}
    for g in order:
        c = counts[g]
        cls = 1 if c[1] > c[0] else 0
        best = min(SPLITS, key=lambda s: (filled[s][cls] / max(targets[s][cls], 1), SPLITS.index(s)))
        assignment[g] = best
        filled[best][0] += c[0]
        filled[best][1] += c[1]
    return assignment


def select_windows(windows: list, targets: dict, rng: np.random.Generator, split_mode: str = "group"):
    """Return {split: [window indices]} sampled to the target size of each split and class."""
    labels = np.array([w[2] for w in windows])
    pools: dict[str, list[list[int]]] = {s: [[], []] for s in SPLITS}
    if split_mode == "group":
        assignment = assign_groups(windows, targets, rng)
        for k, (g, _idx, lab) in enumerate(windows):
            pools[assignment[g]][lab].append(k)
    elif split_mode == "random":   # leakage-prone reference split used for Table S3
        for cls in (0, 1):
            idx = rng.permutation(np.flatnonzero(labels == cls)).tolist()
            for s in SPLITS:
                take = targets[s][cls]
                pools[s][cls], idx = idx[:take], idx[take:]
    else:
        raise ValueError(f"unknown split mode {split_mode}")
    chosen, shortfall = {}, {}
    for s in SPLITS:
        picked = []
        for cls in (0, 1):
            pool = np.array(pools[s][cls], dtype=np.int64)
            n = min(targets[s][cls], len(pool))
            if n < targets[s][cls]:
                shortfall[f"{s}_class{cls}"] = int(targets[s][cls] - n)
            picked.extend(rng.choice(pool, size=n, replace=False).tolist() if n else [])
        chosen[s] = sorted(picked)
    if shortfall:
        log.warning("not enough windows for the requested sizes; missing: %s", shortfall)
    return chosen, shortfall


# --------------------------------------------------------------------------- materialise
def _lineage_matrix(meta: pd.DataFrame, rows: np.ndarray, types: list[str], pseudo: Pseudonymizer,
                    cache: dict) -> np.ndarray:
    out = np.full((len(rows), max(1, len(types))), -1, dtype=np.int64)
    for k, lt in enumerate(types):
        col = meta[f"lin_{lt}"].to_numpy()[rows]
        for j, v in enumerate(col):
            if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
                continue
            key = (lt, v)
            if key not in cache:
                cache[key] = pseudo.int64(f"{lt}:{v}")
            out[j, k] = cache[key]
    return out


def materialise(table: RecordTable, windows: list, chosen: dict, featurizer: Featurizer,
                pseudo: Pseudonymizer, name: str) -> dict:
    meta = table.meta
    src_cache: dict = {}
    lin_cache: dict = {}
    ref_map: dict[bytes, list[bytes]] = {}
    if table.ref_edges is not None and len(table.ref_edges):
        for a, b in zip(table.ref_edges["src"].astype(str), table.ref_edges["dst"].astype(str)):
            ref_map.setdefault(a.encode(), []).append(b.encode())
    rid_all = meta["record_id"].astype(str).to_numpy()
    out = {}
    for split, ids in chosen.items():
        ws = []
        for j, k in enumerate(ids):
            group, rows, label = windows[k]
            sources = []
            for s in meta["source"].to_numpy()[rows]:
                if s not in src_cache:
                    src_cache[s] = len(src_cache)
                sources.append(src_cache[s])
            rids = np.array([r.encode() for r in rid_all[rows]])
            rid_set = set(rids.tolist())
            edges = [(a, b) for a in rids.tolist() for b in ref_map.get(a, []) if b in rid_set]
            ws.append(Window(
                seq_id=f"{name}:{split}:{j}", group=pseudo.text(group), label=int(label),
                tokens=featurizer.transform_tokens(meta["token"].to_numpy()[rows]),
                feats=featurizer.transform_numeric(table.numeric[rows]),
                t=meta["t"].to_numpy(dtype=np.float64)[rows].copy(),
                source=np.array(sources, dtype=np.int32),
                lineage=_lineage_matrix(meta, rows, table.lineage_types, pseudo, lin_cache),
                record_id=rids,
                ref_edges=np.array(edges, dtype="S64").reshape(-1, 2),
            ))
        out[split] = ws
    return out


def add_custody(splits: dict, keys: custody.CustodyKeys, cfg: dict, seed: int) -> dict:
    """Synthetic custody metadata and label-independent violations (Section 4.1)."""
    rng = np.random.default_rng(seed + 7919)
    delta = float(cfg.get("delta", 0.002))
    rates = cfg.get("violation_rate", {"train": 0.25, "val": 0.5, "test": 0.5})
    nrec = tuple(cfg.get("records_per_violation", [1, 3]))
    beta = tuple(cfg.get("source_auth_beta", [9.0, 1.0]))
    report = {}
    for split, ws in splits.items():
        for w in ws:
            custody.acquire(w, keys, rng, delta, auth_beta=beta)
        custody.inject_split(ws, float(rates[split]), keys, rng, delta, nrec,
                             timestamp_alteration_prob=float(cfg.get("timestamp_alteration_prob", 0.5)))
        vt = [w.vtype for w in ws if w.violated]
        report[split] = {
            "windows": len(ws),
            "violated": int(sum(w.violated for w in ws)),
            "violated_benign": int(sum(1 for w in ws if w.violated and w.label == 0)),
            "violated_malicious": int(sum(1 for w in ws if w.violated and w.label == 1)),
            "per_type": {t: int(vt.count(i)) for i, t in enumerate(custody.VIOLATION_TYPES)},
        }
    return report


# --------------------------------------------------------------------------- entry point
def prepare_event_dataset(table: RecordTable, out_dir: str | Path, name: str, sizes: dict,
                          window_min: int = 50, window_max: int = 120, stride: float | None = None,
                          split_mode: str = "group", seed: int = 0, feature_dim: int = 128,
                          label_rule: str = "any", noise_threshold: float = 0.02, balance: bool = True,
                          custody_cfg: dict | None = None, max_vocab: int = 4096,
                          pseudonym_key: bytes | str | None = None) -> dict:
    table.validate()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    custody_cfg = dict(custody_cfg or {})
    table = filter_noise(table, noise_threshold)
    windows = make_windows(table.meta, window_min, window_max, stride, rng, label_rule)
    if not windows:
        raise RuntimeError("no windows could be formed; check the window sizes and the input data")
    ratio = float(np.mean([w[2] for w in windows]))
    targets = _targets(sizes, balance, ratio)
    chosen, shortfall = select_windows(windows, targets, rng, split_mode)
    if not chosen["train"]:
        raise RuntimeError("no windows were assigned to the training split; more split units are needed")
    train_rows = np.unique(np.concatenate([windows[k][1] for k in chosen["train"]]))
    featurizer = Featurizer(feature_dim, max_vocab, seed).fit(
        table.meta["token"].to_numpy()[train_rows], table.numeric[train_rows])
    pseudo = Pseudonymizer(pseudonym_key)
    splits = materialise(table, windows, chosen, featurizer, pseudo, name)
    keys = custody.CustodyKeys.from_seed(int(custody_cfg.get("seed", seed)))
    custody_report = add_custody(splits, keys, custody_cfg, seed)
    meta = {
        "dataset": name, "static": False, "lineage_types": table.lineage_types,
        "feature_dim": feature_dim, "vocab_size": featurizer.vocab_size,
        "numeric_names": table.numeric_names, "window": [window_min, window_max], "stride": stride,
        "split_mode": split_mode, "seed": seed, "sizes": sizes, "shortfall": shortfall,
        "custody": {**custody_cfg, "report": custody_report}, "info": table.info,
        "groups": {s: len({w.group for w in splits[s]}) for s in splits},
    }
    for split, ws in splits.items():
        save_windows(ws, out_dir / f"{split}.npz", meta)
    save_json(featurizer.state(), out_dir / "featurizer.json")
    save_json(keys.to_dict(), out_dir / "custody_keys.json")
    save_json(meta, out_dir / "meta.json")
    log.info("wrote %s: %s", out_dir, {s: len(v) for s, v in splits.items()})
    return meta
