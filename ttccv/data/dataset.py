"""PyTorch dataset: runs the deterministic custody checks once per window and pads batches."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import custody
from ..utils import load_json
from .store import Window, load_meta, load_windows


class SequenceDataset(Dataset):
    """Wraps a list of :class:`Window`.

    For event datasets every record is verified by the custody layer (Eq. 2), giving the
    integrity flag g_i, the custody feature vector m_i used by TELE, the cost inputs of ACAT
    and the discretised window indicators D of PCCV.
    """

    def __init__(self, windows: list[Window], keys: custody.CustodyKeys | None = None, delta: float = 0.002,
                 hash_edges=(0.90, 0.95, 0.99, 1.0), count_clip: int = 3, static: bool = False):
        self.windows = windows
        self.static = static
        self.delta = delta
        self.hash_edges = list(hash_edges)
        self.count_clip = count_clip
        self.keys = keys
        self.items = [self.build(w) for w in windows]

    def build(self, w: Window) -> dict:
        n = w.n
        item = {"tokens": w.tokens.astype(np.int64), "feats": w.feats.astype(np.float32),
                "lineage": w.lineage.astype(np.int64), "y": int(w.label), "intact": int(1 - w.violated)}
        if self.static or w.hash is None:
            item.update(dt=np.zeros(n, np.float32), custody=np.zeros((n, 6), np.float32),
                        g=np.ones(n, np.float32), drift_ratio=np.zeros(n, np.float32),
                        r=np.ones(n, np.float32), indicators=np.zeros(5, np.int64), det_violated=0)
            return item
        flags = custody.verify(w, self.keys, self.delta)
        drift_ratio = np.minimum(1.0, flags["drift"] / self.delta).astype(np.float32)
        item.update(
            dt=(w.t - w.t[0]).astype(np.float32),
            custody=np.stack([flags["content_ok"], flags["link_ok"], flags["sig_ok"], drift_ratio,
                              flags["handler_ok"], w.r], axis=1).astype(np.float32),
            g=flags["g"].astype(np.float32), drift_ratio=drift_ratio, r=w.r.astype(np.float32),
            indicators=custody.discretise_indicators(custody.raw_indicators(flags, self.delta),
                                                     self.hash_edges, self.count_clip),
            det_violated=int(custody.deterministic_verifier(flags, self.delta)),
        )
        return item

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return {**self.items[idx], "index": idx}


def collate(batch: list[dict]) -> dict:
    n = max(len(b["tokens"]) for b in batch)
    B = len(batch)
    F = batch[0]["feats"].shape[1]
    K = batch[0]["lineage"].shape[1]
    out = {
        "tokens": torch.zeros(B, n, dtype=torch.long),
        "feats": torch.zeros(B, n, F),
        "dt": torch.zeros(B, n),
        "custody": torch.zeros(B, n, 6),
        "g": torch.ones(B, n),
        "drift_ratio": torch.zeros(B, n),
        "r": torch.ones(B, n),
        "lineage": torch.full((B, n, K), -1, dtype=torch.long),
        "mask": torch.zeros(B, n, dtype=torch.bool),
    }
    for i, b in enumerate(batch):
        m = len(b["tokens"])
        out["tokens"][i, :m] = torch.from_numpy(b["tokens"])
        out["feats"][i, :m] = torch.from_numpy(b["feats"])
        out["dt"][i, :m] = torch.from_numpy(b["dt"])
        out["custody"][i, :m] = torch.from_numpy(b["custody"])
        out["g"][i, :m] = torch.from_numpy(b["g"])
        out["drift_ratio"][i, :m] = torch.from_numpy(b["drift_ratio"])
        out["r"][i, :m] = torch.from_numpy(b["r"])
        out["lineage"][i, :m] = torch.from_numpy(b["lineage"])
        out["mask"][i, :m] = True
    out["y"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
    out["intact"] = torch.tensor([b["intact"] for b in batch], dtype=torch.long)
    out["indicators"] = torch.from_numpy(np.stack([b["indicators"] for b in batch]))
    out["det_violated"] = torch.tensor([b["det_violated"] for b in batch], dtype=torch.long)
    out["index"] = torch.tensor([b["index"] for b in batch], dtype=torch.long)
    return out


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def load_split(data_dir: str | Path, split: str, cfg: dict) -> SequenceDataset:
    """Load ``<data_dir>/<split>.npz`` with the custody keys and settings of the configuration."""
    data_dir = Path(data_dir)
    path = data_dir / f"{split}.npz"
    meta = load_meta(path)
    keys_path = data_dir / "custody_keys.json"
    keys = custody.CustodyKeys.from_dict(load_json(keys_path)) if keys_path.exists() else None
    ccfg = cfg.get("custody", {})
    return SequenceDataset(load_windows(path), keys=keys, delta=float(cfg["model"]["delta"]),
                           hash_edges=ccfg.get("hash_rate_edges", [0.90, 0.95, 0.99, 1.0]),
                           count_clip=int(ccfg.get("count_clip", 3)), static=bool(meta.get("static", False)))
