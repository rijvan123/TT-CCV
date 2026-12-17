"""CICIDS2017 loader: CICFlowMeter flow records with identifiers and timestamps.

Use the labelled flow CSV files that keep the flow identifiers ("GeneratedLabelledFlows" /
"TrafficLabelling" in the CIC distribution); the "MachineLearningCVE" files have no source IP
or timestamp and cannot be windowed per host.
Split unit: source host and capture day. Windows: 50-120 flows per source host (Table 5).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..privacy import port_class
from .prepare import RecordTable

ID_COLUMNS = {"flow id", "source ip", "source port", "destination ip", "destination port",
              "protocol", "timestamp", "label", "src ip", "dst ip", "src port", "dst port"}
PROTO = {6: "tcp", 17: "udp", 1: "icmp", 0: "hopopt"}


def _parse_times(raw: pd.Series, fix_12h: bool) -> pd.Series:
    ts = pd.to_datetime(raw.astype(str).str.strip(), format="mixed", dayfirst=True, errors="coerce")
    if fix_12h:
        # Several CICIDS2017 files record afternoon times on a 12-hour clock without AM/PM.
        # Captures ran from about 08:00 to 18:00, so hours before 08:00 are moved to the afternoon.
        early = ts.dt.hour < 8
        ts = ts.where(~early, ts + pd.Timedelta(hours=12))
    return ts


def load(raw_dir: str | Path, fix_12h: bool = True, max_rows_per_file: int | None = None) -> RecordTable:
    files = sorted(Path(raw_dir).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files under {raw_dir}")
    metas, nums, names_ref = [], [], None
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False, nrows=max_rows_per_file)
        df.columns = [c.strip() for c in df.columns]
        lower = {c.lower(): c for c in df.columns}
        need = ["source ip", "destination ip", "destination port", "protocol", "timestamp", "label"]
        if any(k not in lower for k in need):
            raise ValueError(f"{f.name}: missing identifier columns; use the labelled flow files with IPs and timestamps")
        df = df[df[lower["label"]].astype(str).str.strip().str.lower() != "label"]   # repeated headers
        df = df.dropna(subset=[lower["source ip"], lower["timestamp"]])
        ts = _parse_times(df[lower["timestamp"]], fix_12h)
        df = df.loc[ts.notna()]
        ts = ts.loc[ts.notna()]
        num_cols = [c for c in df.columns if c.lower() not in ID_COLUMNS]
        if names_ref is None:
            names_ref = num_cols
        num = df.reindex(columns=names_ref).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        proto = pd.to_numeric(df[lower["protocol"]], errors="coerce").fillna(-1).astype(int)
        flags = []
        for flag in ("SYN Flag Count", "RST Flag Count", "FIN Flag Count"):
            col = lower.get(flag.lower())
            flags.append((pd.to_numeric(df[col], errors="coerce").fillna(0) > 0).astype(int).astype(str)
                         if col else pd.Series("0", index=df.index))
        token = (proto.map(lambda p: PROTO.get(p, f"p{p}")) + ":" +
                 df[lower["destination port"]].map(port_class) + ":" + flags[0] + flags[1] + flags[2])
        src = df[lower["source ip"]].astype(str).str.strip()
        day = ts.dt.strftime("%Y-%m-%d")
        label = (df[lower["label"]].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
        flow_col = lower.get("flow id")
        metas.append(pd.DataFrame({
            "record_id": [f"cicids2017:{f.stem}:{i}" for i in df.index],
            "t": ts.astype("int64").to_numpy() / 1e9,
            "source": src.to_numpy(),
            "token": token.to_numpy(),
            "label": label.to_numpy(),
            "group": (src + "|" + day).to_numpy(),
            "stream": (src + "|" + day).to_numpy(),
            "lin_flow": df[flow_col].astype(str).to_numpy() if flow_col else "",
            "lin_peer": df[lower["destination ip"]].astype(str).str.strip().to_numpy(),
        }))
        nums.append(num)
    meta = pd.concat(metas, ignore_index=True)
    return RecordTable(meta, np.concatenate(nums), list(names_ref), ["flow", "peer"],
                       info={"loader": "cicids2017", "files": [f.name for f in files]})
