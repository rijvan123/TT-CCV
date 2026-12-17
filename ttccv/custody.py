"""Custody layer: acquisition, verification and the generator of synthetic custody violations.

Evidence acquisition happens outside the learned model (Section 3.1, Fig. 1). Each record is
hashed with SHA-256 together with the hash of the preceding record (hash chain), signed by the
acquisition host, and stamped by a trusted time source. The public datasets carry no custody
metadata, so this module generates it synthetically and injects the five violation types of
Section 4.1 at known positions.

Signatures are HMAC-SHA-256 under the acquisition key; an asymmetric scheme (e.g. Ed25519) can
be substituted in :func:`sign` without changing anything else.
"""
from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass

import numpy as np

from .data.store import DIGEST, Window

VIOLATION_TYPES = ("hash_mismatch", "broken_link", "invalid_signature", "drift", "missing_handler")
INDICATOR_NAMES = ("hash_match_rate", "chain_link_breaks", "signature_failures",
                   "drift_exceedances", "missing_handler_entries")
HANDLERS = np.array([b"H01", b"H02", b"H03", b"H04", b"H05", b"H06", b"H07", b"H08"])


@dataclass
class CustodyKeys:
    signing_key: bytes   # key of the acquisition host
    forged_key: bytes    # key an adversary uses to produce invalid signatures

    @classmethod
    def from_seed(cls, seed: int) -> "CustodyKeys":
        base = hashlib.sha256(f"ttccv-custody-{seed}".encode()).digest()
        return cls(hashlib.sha256(base + b"sign").digest(), hashlib.sha256(base + b"forge").digest())

    def to_dict(self) -> dict:
        return {"signing_key": self.signing_key.hex(), "forged_key": self.forged_key.hex()}

    @classmethod
    def from_dict(cls, d: dict) -> "CustodyKeys":
        return cls(bytes.fromhex(d["signing_key"]), bytes.fromhex(d["forged_key"]))


# --------------------------------------------------------------------------- primitives
def content_bytes(w: Window, i: int) -> bytes:
    """Canonical byte form of record i (event content; custody fields excluded)."""
    return b"|".join([
        bytes(w.record_id[i]),
        struct.pack("<i", int(w.tokens[i])),
        np.ascontiguousarray(w.feats[i], dtype="<f4").tobytes(),
        struct.pack("<d", float(w.t[i])),
        struct.pack("<i", int(w.source[i])),
    ])


def record_hash(content: bytes, prev: bytes) -> bytes:
    """H(e_i || eta_{i-1}) with H = SHA-256 (Eq. 2)."""
    return hashlib.sha256(content + prev).digest()


def sign(key: bytes, rec_hash: bytes, t_acq: float) -> bytes:
    """Acquisition signature over the record hash and the trusted timestamp."""
    return hmac.new(key, rec_hash + struct.pack("<d", float(t_acq)), hashlib.sha256).digest()


def genesis_for(seq_id: str) -> bytes:
    """Hash of the custody-log entry that precedes the first record of a window."""
    return hashlib.sha256(b"genesis|" + seq_id.encode()).digest()


def _as_bytes(row: np.ndarray) -> bytes:
    return np.ascontiguousarray(row, dtype=np.uint8).tobytes()


def _store_digest(arr: np.ndarray, i: int, value: bytes) -> None:
    arr[i] = np.frombuffer(value, dtype=np.uint8)


# --------------------------------------------------------------------------- acquisition
def acquire(w: Window, keys: CustodyKeys, rng: np.random.Generator, delta: float,
            auth_beta: tuple[float, float] = (9.0, 1.0), sync_fraction: float = 0.4) -> None:
    """Simulate acquisition of an intact window: trusted timestamps within the clock
    tolerance, handler entries, source-authentication scores, hash chain and signatures."""
    n = w.n
    w.t_acq = w.t + rng.uniform(-sync_fraction * delta, sync_fraction * delta, n)
    w.handler = rng.choice(HANDLERS, n)
    w.r = rng.beta(auth_beta[0], auth_beta[1], n).astype(np.float32)
    w.genesis = genesis_for(w.seq_id)
    w.hash = np.zeros((n, DIGEST), np.uint8)
    w.link = np.zeros((n, DIGEST), np.uint8)
    w.sig = np.zeros((n, DIGEST), np.uint8)
    rechain(w, keys, start=0)
    w.violated, w.vtype, w.vpos = 0, -1, np.zeros(0, np.int32)


def rechain(w: Window, keys: CustodyKeys, start: int = 0) -> None:
    """Recompute hashes, links and signatures from record ``start`` on (acquisition only)."""
    prev = w.genesis if start == 0 else _as_bytes(w.hash[start - 1])
    for i in range(start, w.n):
        h = record_hash(content_bytes(w, i), prev)
        _store_digest(w.hash, i, h)
        _store_digest(w.link, i, prev)
        _store_digest(w.sig, i, sign(keys.signing_key, h, w.t_acq[i]))
        prev = h


# --------------------------------------------------------------------------- verification
def verify(w: Window, keys: CustodyKeys, delta: float) -> dict:
    """Deterministic custody checks for every record of a window.

    Returns per-record arrays: ``content_ok`` (stored hash matches the record content and its
    stored link), ``link_ok`` (stored link equals the hash of the preceding record),
    ``sig_ok``, ``drift`` (|t_acq - t|), ``handler_ok`` and the integrity flag ``g`` of Eq. (2):
        g_i = 1[ H(e_i || eta_{i-1}) = eta_i  and  Verify(sig_i)  and  |t_acq_i - t_i| <= delta ].
    """
    n = w.n
    content_ok = np.zeros(n, bool)
    link_ok = np.zeros(n, bool)
    sig_ok = np.zeros(n, bool)
    eq2_hash_ok = np.zeros(n, bool)
    prev = w.genesis
    for i in range(n):
        content = content_bytes(w, i)
        stored = _as_bytes(w.hash[i])
        stored_link = _as_bytes(w.link[i])
        content_ok[i] = record_hash(content, stored_link) == stored
        link_ok[i] = stored_link == prev
        eq2_hash_ok[i] = record_hash(content, prev) == stored
        sig_ok[i] = hmac.compare_digest(sign(keys.signing_key, stored, w.t_acq[i]), _as_bytes(w.sig[i]))
        prev = stored
    drift = np.abs(w.t_acq - w.t)
    handler_ok = np.array([len(h) > 0 for h in w.handler], dtype=bool)
    g = (eq2_hash_ok & sig_ok & (drift <= delta)).astype(np.float32)
    return {"content_ok": content_ok, "link_ok": link_ok, "sig_ok": sig_ok, "drift": drift,
            "handler_ok": handler_ok, "g": g}


def raw_indicators(flags: dict, delta: float) -> np.ndarray:
    """The K = 5 window-level custody indicators D of Section 3.5 (before discretisation)."""
    return np.array([
        flags["content_ok"].mean() if len(flags["content_ok"]) else 1.0,
        float((~flags["link_ok"]).sum()),
        float((~flags["sig_ok"]).sum()),
        float((flags["drift"] > delta).sum()),
        float((~flags["handler_ok"]).sum()),
    ])


def discretise_indicators(raw: np.ndarray, hash_edges: list[float], clip: int) -> np.ndarray:
    """Map raw indicators to categories for the frequency-count likelihoods of PCCV.

    The hash-match rate is binned with ``hash_edges`` (a rate of exactly 1.0 has its own
    category); the four counts are clipped at ``clip``.
    """
    rate = raw[0]
    if rate >= 1.0:
        cat0 = len(hash_edges)
    else:
        cat0 = int(np.searchsorted(np.asarray(hash_edges[:-1]), rate, side="right"))
    counts = np.minimum(raw[1:], clip).astype(np.int64)
    return np.concatenate([[cat0], counts]).astype(np.int64)


def indicator_cardinalities(hash_edges: list[float], clip: int) -> list[int]:
    return [len(hash_edges) + 1] + [clip + 1] * 4


def deterministic_verifier(flags: dict, delta: float) -> bool:
    """Reference verifier: a window is flagged as violated when any record fails any check."""
    return bool((~flags["content_ok"]).any() or (~flags["link_ok"]).any() or (~flags["sig_ok"]).any()
                or (flags["drift"] > delta).any() or (~flags["handler_ok"]).any())


# --------------------------------------------------------------------------- violations
def inject_violation(w: Window, vtype: str, keys: CustodyKeys, rng: np.random.Generator,
                     delta: float, n_records: int = 1, timestamp_alteration_prob: float = 0.5) -> np.ndarray:
    """Inject one violation type at ``n_records`` known positions of an acquired window.

    hash_mismatch     record content altered after acquisition (an attribute value or, with
                      probability ``timestamp_alteration_prob``, the source timestamp);
    broken_link       a record deleted after acquisition, so the next link does not match;
    invalid_signature signature replaced by one made with a key other than the acquisition key;
    drift             trusted and source timestamps differ by more than delta at acquisition;
    missing_handler   the handler entry of the record is missing.
    Returns the positions (after injection) of the records that fail the corresponding check.
    """
    n = w.n
    if vtype == "broken_link":
        k = int(min(n_records, max(1, (n - 1) // 2)))
        # delete non-adjacent records, never the last one (deleting the last record of a
        # window cannot be detected inside that window)
        candidates = np.arange(0, n - 1)
        chosen: list[int] = []
        for p in rng.permutation(candidates):
            if all(abs(int(p) - q) > 1 for q in chosen):
                chosen.append(int(p))
            if len(chosen) == k:
                break
        chosen.sort()
        keep = np.setdiff1d(np.arange(n), chosen)
        w.take(keep)
        positions = np.array([p - i for i, p in enumerate(chosen)], dtype=np.int32)  # next record shifts into p
    else:
        positions = np.sort(rng.choice(n, size=min(n_records, n), replace=False)).astype(np.int32)
        for p in positions:
            if vtype == "hash_mismatch":
                if rng.random() < timestamp_alteration_prob and n > 1:
                    span = max(float(w.t.max() - w.t.min()), 50 * delta)
                    shift = rng.uniform(10 * delta, span) * rng.choice([-1.0, 1.0])
                    w.t[p] = w.t[p] + shift
                else:
                    d = int(rng.integers(w.feats.shape[1]))
                    w.feats[p, d] = w.feats[p, d] + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0))
            elif vtype == "invalid_signature":
                _store_digest(w.sig, p, sign(keys.forged_key, _as_bytes(w.hash[p]), w.t_acq[p]))
            elif vtype == "drift":
                w.t_acq[p] = w.t[p] + rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 10.0) * delta
                _store_digest(w.sig, p, sign(keys.signing_key, _as_bytes(w.hash[p]), w.t_acq[p]))
            elif vtype == "missing_handler":
                w.handler = w.handler.astype("S8")
                w.handler[p] = b""
            else:
                raise ValueError(f"unknown violation type {vtype}")
    w.violated, w.vtype, w.vpos = 1, VIOLATION_TYPES.index(vtype), positions
    return positions


def inject_split(windows: list[Window], rate: float, keys: CustodyKeys, rng: np.random.Generator,
                 delta: float, n_records_range: tuple[int, int] = (1, 3),
                 types: tuple[str, ...] = VIOLATION_TYPES, timestamp_alteration_prob: float = 0.5) -> None:
    """Inject violations into a share ``rate`` of windows, independently of the class label:
    the same share of benign and of malicious windows is violated, and the violation types
    are assigned in equal numbers (Section 4.1)."""
    labels = np.array([w.label for w in windows])
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        n_violate = int(round(rate * len(idx)))
        chosen = rng.choice(idx, size=n_violate, replace=False)
        for j, wi in enumerate(chosen):
            vtype = types[j % len(types)]
            n_rec = int(rng.integers(n_records_range[0], n_records_range[1] + 1))
            inject_violation(windows[wi], vtype, keys, rng, delta, n_rec, timestamp_alteration_prob)
