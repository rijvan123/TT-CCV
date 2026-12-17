"""EMBER 2018 (feature version 2) as a static variant (Section 4.1).

EMBER provides static PE features and no event timeline. Each file becomes a sequence of its
nine feature groups in fixed schema order; time encoding, lineage edges and custody metadata are
not applied. Input: the vectorised features written by the official ``ember`` package
(``ember.create_vectorized_features(data_dir)``): X_train.dat, y_train.dat, X_test.dat, y_test.dat.
Split: the official temporal split; validation is drawn from the training period.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import get_logger, save_json
from .featurize import Featurizer
from .store import Window, save_windows

# (name, dimension) of the EMBER v2 feature groups, in vector order (total 2381)
GROUPS = [("ByteHistogram", 256), ("ByteEntropyHistogram", 256), ("StringExtractor", 104),
          ("GeneralFileInfo", 10), ("HeaderFileInfo", 62), ("SectionInfo", 255),
          ("ImportsInfo", 1280), ("ExportsInfo", 128), ("DataDirectories", 30)]
N_FEATURES = sum(d for _, d in GROUPS)
log = get_logger()


def read_vectorised(data_dir: str | Path, subset: str):
    data_dir = Path(data_dir)
    y = np.memmap(data_dir / f"y_{subset}.dat", dtype=np.float32, mode="r")
    x = np.memmap(data_dir / f"X_{subset}.dat", dtype=np.float32, mode="r", shape=(len(y), N_FEATURES))
    return x, y


def _sample(labels: np.ndarray, n: int, rng, exclude: np.ndarray | None = None, balance: bool = True):
    idx = np.flatnonzero(labels >= 0)
    if exclude is not None and len(exclude):
        idx = np.setdiff1d(idx, exclude)
    out = []
    for cls in (0, 1):
        pool = idx[labels[idx] == cls]
        take = min(n // 2 if balance else int(round(n * (labels[idx] == cls).mean())), len(pool))
        out.append(rng.choice(pool, size=take, replace=False))
    return np.sort(np.concatenate(out))


def to_windows(x: np.ndarray, y: np.ndarray, idx: np.ndarray, featurizer: Featurizer,
               projections: list, split: str, mean: np.ndarray, std: np.ndarray) -> list[Window]:
    raw = Featurizer._signed_log(np.asarray(x[idx], dtype=np.float64))
    raw = np.clip((raw - mean) / std, -10, 10)
    windows = []
    for j, (row, k) in enumerate(zip(raw, idx)):
        feats, start = [], 0
        for (name, dim), proj in zip(GROUPS, projections):
            g = row[start:start + dim]
            start += dim
            feats.append(g @ proj if proj is not None else np.pad(g, (0, featurizer.feature_dim - dim)))
        n = len(GROUPS)
        windows.append(Window(
            seq_id=f"ember:{split}:{j}", group=f"ember-{split}", label=int(y[k]),
            tokens=np.arange(2, 2 + n, dtype=np.int32), feats=np.asarray(feats, dtype=np.float32),
            t=np.zeros(n), source=np.zeros(n, np.int32), lineage=np.full((n, 1), -1, np.int64),
            record_id=np.array([f"ember:{split}:{k}:{name}".encode() for name, _ in GROUPS]),
            static_raw=row.astype(np.float32),
        ))
    return windows


def prepare(data_dir: str | Path, out_dir: str | Path, sizes: dict, seed: int = 0,
            feature_dim: int = 128, balance: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr = read_vectorised(data_dir, "train")
    x_te, y_te = read_vectorised(data_dir, "test")
    y_tr, y_te = np.asarray(y_tr).astype(int), np.asarray(y_te).astype(int)
    train_idx = _sample(y_tr, int(sizes["train"]), rng, balance=balance)
    val_idx = _sample(y_tr, int(sizes["val"]), rng, exclude=train_idx, balance=balance)  # training period
    test_idx = _sample(y_te, int(sizes["test"]), rng, balance=True)
    fit = Featurizer._signed_log(np.asarray(x_tr[train_idx], dtype=np.float64))
    mean, std = fit.mean(0), fit.std(0)
    std = np.where(std < 1e-8, 1.0, std)
    feat = Featurizer(feature_dim, max_vocab=len(GROUPS) + 2, seed=seed)
    feat.vocab = {name: i + 2 for i, (name, _) in enumerate(GROUPS)}
    prng = np.random.default_rng(seed + 1)
    projections = [(prng.standard_normal((d, feature_dim)) / np.sqrt(feature_dim)) if d > feature_dim else None
                   for _, d in GROUPS]
    splits = {"train": to_windows(x_tr, y_tr, train_idx, feat, projections, "train", mean, std),
              "val": to_windows(x_tr, y_tr, val_idx, feat, projections, "val", mean, std),
              "test": to_windows(x_te, y_te, test_idx, feat, projections, "test", mean, std)}
    meta = {"dataset": "ember", "static": True, "lineage_types": [], "feature_dim": feature_dim,
            "vocab_size": len(GROUPS) + 2, "groups": [g for g, _ in GROUPS], "seed": seed, "sizes": sizes,
            "counts": {s: len(v) for s, v in splits.items()}}
    for split, ws in splits.items():
        save_windows(ws, out_dir / f"{split}.npz", meta)
    save_json(meta, out_dir / "meta.json")
    log.info("wrote %s: %s", out_dir, meta["counts"])
    return meta
