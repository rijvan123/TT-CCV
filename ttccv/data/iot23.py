"""IoT-23 loader: labelled Zeek connection logs (``conn.log.labeled``) of the Stratosphere IoT-23 captures.

Split unit: capture scenario. Windows: 50-120 connections per capture (Table 5).
In the original files the last three fields (tunnel_parents, label, detailed-label) are separated
by spaces instead of tabs; both layouts are handled.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..privacy import port_class
from .prepare import RecordTable

NUMERIC = ["duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes",
           "resp_pkts", "resp_ip_bytes"]


def _num(value: str) -> float:
    if value in ("-", "", "(empty)"):
        return 0.0   # absent duration/bytes is normal in Zeek (e.g. unanswered connections)
    try:
        return float(value)
    except ValueError:
        return float("nan")


def read_conn_log(path: str | Path, scenario: str, max_records: int | None = None):
    fields: list[str] = []
    rows, nums = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh):
            line = line.rstrip("\n")
            if line.startswith("#fields"):
                fields = line.split("\t")[1:]
                if len(fields) and " " in fields[-1]:
                    fields = fields[:-1] + fields[-1].split()
                continue
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < len(fields):
                parts = parts[:-1] + parts[-1].split()
            if len(parts) != len(fields):
                rows.append(None)   # malformed line: counted as logging noise
                nums.append([float("nan")] * (len(NUMERIC) + 1))
                continue
            rec = dict(zip(fields, parts))
            try:
                ts = float(rec["ts"])
            except (KeyError, ValueError):
                rows.append(None)
                nums.append([float("nan")] * (len(NUMERIC) + 1))
                continue
            label = rec.get("label", "").strip().lower()
            orig, resp = rec.get("id.orig_h", ""), rec.get("id.resp_h", "")
            rows.append(dict(
                record_id=f"iot23:{scenario}:{line_no}", t=ts, source=orig,
                token=f"{rec.get('proto', '-')}:{rec.get('service', '-')}:{rec.get('conn_state', '-')}:"
                      f"{port_class(rec.get('id.resp_p'))}",
                label=int(label.startswith("malicious")), group=scenario, stream=scenario,
                lin_peer=f"{orig}>{resp}", lin_host=orig, noise=0.0,
            ))
            nums.append([_num(rec.get(c, "-")) for c in NUMERIC] + [float(len(rec.get("history", "-").strip("-")))])
            if max_records and len(rows) >= max_records:
                break
    keep = [i for i, r in enumerate(rows) if r is not None]
    noise = len(rows) - len(keep)
    return [rows[i] for i in keep], np.asarray([nums[i] for i in keep], dtype=np.float64), noise


def load(raw_dir: str | Path, max_records_per_capture: int | None = None) -> RecordTable:
    files = sorted(Path(raw_dir).rglob("conn.log.labeled"))
    if not files:
        raise FileNotFoundError(f"no conn.log.labeled files under {raw_dir}")
    metas, nums, malformed = [], [], 0
    for f in files:
        scenario = f.parent.parent.name if f.parent.name.lower() == "bro" else f.parent.name
        rows, num, bad = read_conn_log(f, scenario, max_records_per_capture)
        malformed += bad
        if rows:
            metas.append(pd.DataFrame(rows))
            nums.append(num)
    meta = pd.concat(metas, ignore_index=True)
    return RecordTable(meta, np.concatenate(nums), NUMERIC + ["history_length"], ["peer", "host"],
                       info={"loader": "iot23", "captures": len(files), "malformed_lines": malformed})
