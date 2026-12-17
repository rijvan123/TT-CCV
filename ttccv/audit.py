"""Append-only, hash-chained audit log of LDF-AL (Section 3.6, Table 11).

Every decision appends one entry that stores the input hash, the model version and the
configuration hash, the decision, R, sigma^2, the custody posterior, the retained causal paths
and the abstention flag. Examiner actions (confirm / challenge / override) are appended as new
entries that reference the decision entry, so nothing is ever rewritten. Entries hold SHA-256
digests and audit metadata only, never raw evidence content (Table 4).
"""
from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

GENESIS = "0" * 64
EXAMINER_ACTIONS = ("confirm", "challenge", "override")


def sequence_digest(window) -> str:
    """SHA-256 over the stored record hashes of a window (the evidence sequence)."""
    h = hashlib.sha256()
    h.update(window.seq_id.encode())
    if window.hash is not None:
        h.update(np.ascontiguousarray(window.hash).tobytes())
    else:
        h.update(np.ascontiguousarray(window.feats, dtype="<f4").tobytes())
    return h.hexdigest()


def model_digest(state_dict) -> str:
    h = hashlib.sha256()
    for name in sorted(state_dict):
        h.update(name.encode())
        h.update(state_dict[name].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _canonical(entry: dict) -> bytes:
    body = {k: v for k, v in entry.items() if k not in ("entry_hash", "signature")}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()


class AuditLog:
    def __init__(self, path: str | Path, key: bytes | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key = key or hashlib.sha256(b"ttccv-audit-key").digest()
        self._last = GENESIS
        self._count = 0
        if self.path.exists():
            for entry in self.entries():
                self._last = entry["entry_hash"]
                self._count += 1

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def _append(self, body: dict) -> dict:
        entry = {"entry_id": self._count, "prev_hash": self._last,
                 "time_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"), **body}
        entry["entry_hash"] = hashlib.sha256(_canonical(entry)).hexdigest()
        entry["signature"] = hmac.new(self.key, entry["entry_hash"].encode(), hashlib.sha256).hexdigest()
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        self._last = entry["entry_hash"]
        self._count += 1
        return entry

    def record_decision(self, *, sequence_id: str, input_hash: str, model_version: str, model_hash: str,
                        config_hash: str, decision: str, reliability: float | None, variance: float,
                        custody_posterior: float | None, interval: tuple[float, float],
                        classification_confidence: float, causal_score: float | None,
                        retained_paths: list[list[str]], abstained: bool) -> dict:
        return self._append({"kind": "decision", "sequence_id": sequence_id, "input_hash": input_hash,
                             "model_version": model_version, "model_hash": model_hash,
                             "config_hash": config_hash, "decision": decision, "reliability": reliability,
                             "variance": variance, "custody_posterior": custody_posterior,
                             "interval": list(interval), "classification_confidence": classification_confidence,
                             "causal_score": causal_score, "retained_paths": retained_paths,
                             "abstained": bool(abstained), "examiner_action": None})

    def record_examiner_action(self, decision_entry_id: int, action: str, examiner_id: str, note: str = "") -> dict:
        if action not in EXAMINER_ACTIONS:
            raise ValueError(f"action must be one of {EXAMINER_ACTIONS}")
        return self._append({"kind": "examiner_action", "refers_to": decision_entry_id, "action": action,
                             "examiner_id": examiner_id, "note": note})

    def verify(self) -> tuple[bool, int | None]:
        """Check the chain and the signatures; returns (ok, index of the first bad entry)."""
        prev = GENESIS
        for i, entry in enumerate(self.entries()):
            expected = hashlib.sha256(_canonical(entry)).hexdigest()
            sig = hmac.new(self.key, expected.encode(), hashlib.sha256).hexdigest()
            if entry.get("prev_hash") != prev or entry.get("entry_hash") != expected or \
                    not hmac.compare_digest(sig, entry.get("signature", "")):
                return False, i
            prev = expected
        return True, None
