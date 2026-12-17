"""DARPA Transparent Computing Engagement 3 loader: host audit records in CDM18 JSON.

Each event becomes a record. Lineage relations (Eq. 4): same process tree (root ancestor of the
acting subject), same file object, same network-flow object and same host.

The CDM records carry no attack labels. Labels and attack scenarios come from a ground-truth
CSV prepared from the TC E3 ground-truth report, one row per attack scenario:

    host,start,end,scenario,uuids
    <hostId or host name>,<start>,<end>,<scenario name>,<optional ';'-separated malicious UUIDs>

``start``/``end`` are nanoseconds since the epoch or ISO-8601 times. Records of a host inside a
scenario interval form the split unit "host|scenario"; they are malicious when their subject or
object UUID is listed in ``uuids`` (or, when ``uuids`` is empty, when they fall in the interval).
All other records are benign and grouped by host and day.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..privacy import abstract_path, port_class
from .prepare import RecordTable

NS = "com.bbn.tc.schema.avro.cdm18."


def _unwrap(v):
    if isinstance(v, dict) and len(v) == 1:
        return next(iter(v.values()))
    return v


def _iter_datums(files):
    for f in files:
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    datum = json.loads(line)["datum"]
                except (ValueError, KeyError):
                    continue
                for key, rec in datum.items():
                    yield key.replace(NS, ""), rec


def _to_ns(value) -> int:
    s = str(value).strip()
    if s.isdigit():
        return int(s)
    return int(pd.Timestamp(s).value)


def load_ground_truth(path: str | Path) -> list[dict]:
    gt = pd.read_csv(path)
    out = []
    for _, row in gt.iterrows():
        uuids = str(row.get("uuids", "") or "")
        out.append({"host": str(row["host"]), "start": _to_ns(row["start"]), "end": _to_ns(row["end"]),
                    "scenario": str(row["scenario"]),
                    "uuids": {u.strip() for u in uuids.split(";") if u.strip() and u.strip() != "nan"}})
    return out


def load(raw_dir: str | Path, ground_truth: str | Path, max_events: int | None = None,
         event_types: set[str] | None = None) -> RecordTable:
    files = sorted(p for p in Path(raw_dir).rglob("*") if p.is_file() and ".json" in p.name)
    if not files:
        raise FileNotFoundError(f"no CDM JSON files under {raw_dir}")
    scenarios = load_ground_truth(ground_truth)

    # pass 1: entities
    parent, host_names, files_path, flows = {}, {}, {}, {}
    kind = {}
    for typ, rec in _iter_datums(files):
        uid = rec.get("uuid")
        if typ == "Subject":
            parent[uid] = _unwrap(rec.get("parentSubject"))
            kind[uid] = "subject"
        elif typ == "FileObject":
            props = _unwrap((rec.get("baseObject") or {}).get("properties")) or {}
            files_path[uid] = props.get("path") or props.get("filename") or ""
            kind[uid] = "file"
        elif typ == "NetFlowObject":
            flows[uid] = _unwrap(rec.get("remotePort"))
            kind[uid] = "flow"
        elif typ in ("UnnamedPipeObject", "IpcObject"):
            kind[uid] = "pipe"
        elif typ == "MemoryObject":
            kind[uid] = "mem"
        elif typ == "SrcSinkObject":
            kind[uid] = "src"
        elif typ == "Host":
            host_names[uid] = rec.get("hostName", uid)

    root_cache: dict = {}

    def root_of(uid):
        if uid in root_cache:
            return root_cache[uid]
        seen, cur = [], uid
        while cur in parent and parent[cur] and cur not in seen and len(seen) < 64:
            seen.append(cur)
            cur = parent[cur]
        for s in seen:
            root_cache[s] = cur
        root_cache[uid] = cur
        return cur

    # pass 2: events
    rows, nums = [], []
    for typ, rec in _iter_datums(files):
        if typ != "Event":
            continue
        etype = rec.get("type", "EVENT_OTHER")
        if event_types and etype not in event_types:
            continue
        ts = rec.get("timestampNanos")
        if ts is None:
            continue
        host = str(rec.get("hostId", ""))
        subj = _unwrap(rec.get("subject")) or ""
        obj = _unwrap(rec.get("predicateObject")) or ""
        path = _unwrap(rec.get("predicateObjectPath")) or files_path.get(obj, "")
        k = kind.get(obj, "other")
        detail = abstract_path(path) if k == "file" else port_class(flows.get(obj)) if k == "flow" else "-"
        size = _unwrap(rec.get("size")) or 0
        props = _unwrap(rec.get("properties")) or {}
        group, label = None, 0
        for sc in scenarios:
            if sc["host"] in (host, host_names.get(host, "")) and sc["start"] <= ts <= sc["end"]:
                group = f"{host}|{sc['scenario']}"
                label = int(not sc["uuids"] or subj in sc["uuids"] or obj in sc["uuids"])
                break
        if group is None:
            group = f"{host}|benign-{pd.Timestamp(int(ts)).strftime('%Y-%m-%d')}"
        rows.append(dict(record_id=rec.get("uuid"), t=int(ts) / 1e9, source=host,
                         token=f"{etype}:{k}:{detail}", label=label, group=group, stream=group,
                         lin_process_tree=root_of(subj) if subj else "",
                         lin_file=obj if k == "file" else "", lin_flow=obj if k == "flow" else "",
                         lin_host=host))
        nums.append([float(size), float(str(path).count("/") + str(path).count("\\")),
                     float(rec.get("predicateObject2") is not None), float(len(props))])
        if max_events and len(rows) >= max_events:
            break
    meta = pd.DataFrame(rows)
    return RecordTable(meta, np.asarray(nums, dtype=np.float64),
                       ["size", "path_depth", "has_second_object", "n_properties"],
                       ["process_tree", "file", "flow", "host"],
                       info={"loader": "darpa_tc", "files": len(files), "scenarios": len(scenarios)})
