"""Evidence sequences (windows) and their on-disk format.

A window is an ordered sequence of evidence records e_i = (x_i, t_i, s_i, m_i) (Section 3.1):
    x_i  event features: a categorical event token and a numeric attribute vector,
    t_i  source (event) timestamp in seconds,
    s_i  pseudonymised source identifier,
    m_i  custody metadata: record hash, hash-chain link, acquisition signature,
         trusted acquisition timestamp, handler identifier and source-authentication score.

Windows are stored as ragged arrays in a single ``.npz`` file (no pickle).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

DIGEST = 32  # bytes of a SHA-256 / HMAC-SHA-256 digest
EMPTY_DIGEST = np.zeros(DIGEST, dtype=np.uint8)


@dataclass
class Window:
    seq_id: str
    group: str
    label: int                       # 0 benign, 1 malicious
    tokens: np.ndarray               # int32 [n]
    feats: np.ndarray                # float32 [n, F]
    t: np.ndarray                    # float64 [n] source timestamps (s)
    source: np.ndarray               # int32 [n] pseudonymised source index
    lineage: np.ndarray              # int64 [n, K] lineage key ids, -1 = none
    record_id: np.ndarray            # bytes [n]
    t_acq: Optional[np.ndarray] = None   # float64 [n] trusted acquisition timestamps
    hash: Optional[np.ndarray] = None    # uint8 [n, 32] stored record hash eta_i
    link: Optional[np.ndarray] = None    # uint8 [n, 32] stored link to the preceding record
    sig: Optional[np.ndarray] = None     # uint8 [n, 32] acquisition signature
    handler: Optional[np.ndarray] = None  # bytes [n]; b"" = missing handler entry
    r: Optional[np.ndarray] = None       # float32 [n] source-authentication score
    genesis: bytes = b"\x00" * DIGEST     # hash of the custody-log entry preceding the window
    violated: int = 0                     # custody ground truth: 1 = violation injected
    vtype: int = -1                       # index into custody.VIOLATION_TYPES, -1 = none
    vpos: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    ref_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype="S64"))
    static_raw: Optional[np.ndarray] = None  # float32 [D] raw static features (EMBER only)

    @property
    def n(self) -> int:
        return int(self.tokens.shape[0])

    def copy(self) -> "Window":
        kwargs = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            kwargs[name] = value.copy() if isinstance(value, np.ndarray) else value
        return Window(**kwargs)

    def take(self, keep: np.ndarray) -> None:
        """Keep only the records at indices ``keep`` (used when records are deleted)."""
        for name in ("tokens", "feats", "t", "source", "lineage", "record_id",
                     "t_acq", "hash", "link", "sig", "handler", "r"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value[keep])
        kept = set(self.record_id.tolist())
        if len(self.ref_edges):
            ok = np.array([a in kept and b in kept for a, b in self.ref_edges], dtype=bool)
            self.ref_edges = self.ref_edges[ok]


_RECORD_FIELDS = {
    "tokens": np.int32, "feats": np.float32, "t": np.float64, "source": np.int32,
    "lineage": np.int64, "record_id": None, "t_acq": np.float64, "hash": np.uint8,
    "link": np.uint8, "sig": np.uint8, "handler": None, "r": np.float32,
}


def save_windows(windows: list[Window], path: str | Path, meta: dict | None = None) -> None:
    """Write windows to ``path`` (.npz) and ``meta`` to the sidecar ``path.json``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.array([w.n for w in windows], dtype=np.int64)
    arrays: dict[str, np.ndarray] = {"offsets": np.concatenate([[0], np.cumsum(lengths)])}
    for name, dtype in _RECORD_FIELDS.items():
        parts = [getattr(w, name) for w in windows]
        if any(p is None for p in parts):
            continue
        cat = np.concatenate(parts, axis=0) if parts else np.zeros(0)
        arrays[name] = cat.astype(dtype) if dtype is not None else cat.astype("S")
    arrays["seq_id"] = np.array([w.seq_id for w in windows], dtype="S")
    arrays["group"] = np.array([w.group for w in windows], dtype="S")
    arrays["label"] = np.array([w.label for w in windows], dtype=np.int8)
    arrays["violated"] = np.array([w.violated for w in windows], dtype=np.int8)
    arrays["vtype"] = np.array([w.vtype for w in windows], dtype=np.int8)
    arrays["genesis"] = np.stack([np.frombuffer(w.genesis, dtype=np.uint8) for w in windows]) \
        if windows else np.zeros((0, DIGEST), np.uint8)
    vlen = np.array([len(w.vpos) for w in windows], dtype=np.int64)
    arrays["vpos_offsets"] = np.concatenate([[0], np.cumsum(vlen)])
    arrays["vpos"] = np.concatenate([w.vpos for w in windows]).astype(np.int32) if windows else np.zeros(0, np.int32)
    elen = np.array([len(w.ref_edges) for w in windows], dtype=np.int64)
    arrays["ref_offsets"] = np.concatenate([[0], np.cumsum(elen)])
    arrays["ref_edges"] = (np.concatenate([w.ref_edges.reshape(-1, 2) for w in windows]).astype("S")
                           if windows else np.zeros((0, 2), "S1"))
    if windows and windows[0].static_raw is not None:
        arrays["static_raw"] = np.stack([w.static_raw for w in windows]).astype(np.float32)
    np.savez(path, **arrays)
    if meta is not None:
        with open(str(path) + ".json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, default=str)


def load_windows(path: str | Path) -> list[Window]:
    """Read windows written by :func:`save_windows`."""
    data = np.load(Path(path), allow_pickle=False)
    off = data["offsets"]
    voff, roff = data["vpos_offsets"], data["ref_offsets"]
    present = {name for name in _RECORD_FIELDS if name in data.files}
    cols = {name: data[name] for name in present}
    static = data["static_raw"] if "static_raw" in data.files else None
    windows = []
    for k in range(len(off) - 1):
        a, b = int(off[k]), int(off[k + 1])
        rec = {name: cols[name][a:b].copy() for name in present}
        windows.append(Window(
            seq_id=data["seq_id"][k].decode(), group=data["group"][k].decode(),
            label=int(data["label"][k]), violated=int(data["violated"][k]), vtype=int(data["vtype"][k]),
            genesis=data["genesis"][k].tobytes(),
            vpos=data["vpos"][voff[k]:voff[k + 1]].copy(),
            ref_edges=data["ref_edges"][roff[k]:roff[k + 1]].copy(),
            static_raw=None if static is None else static[k].copy(),
            **rec,
        ))
    return windows


def load_meta(path: str | Path) -> dict:
    with open(str(path) + ".json", "r", encoding="utf-8") as fh:
        return json.load(fh)
