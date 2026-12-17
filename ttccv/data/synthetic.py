"""Synthetic host-event data for the demo and the tests.

The generator produces host event streams in the common record schema, with multi-stage attack
campaigns whose stage-to-stage dependencies are known, so that every metric of the paper
(including causal consistency) can be computed without downloading the public datasets.
It is NOT a substitute for the datasets of the paper: results on it say nothing about the
results reported in the paper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .prepare import RecordTable

BENIGN_TOKENS = [
    "proc:start", "proc:exit", "proc:browser", "proc:office", "proc:service", "proc:shell",
    "file:read.doc", "file:write.doc", "file:read.sys", "file:read.config", "file:write.tmp",
    "file:read.exe", "net:dns", "net:web", "net:mail", "net:file", "net:update",
    "reg:read", "reg:write.user", "mem:map", "ipc:pipe", "proc:script_host", "net:download.script",
]
# A campaign follows these stages in order; each stage depends on the previous one.
ATTACK_STAGES = [
    "net:download.script", "proc:script_host", "file:write.exe", "proc:exec.tmp",
    "reg:write.run", "net:connect.c2", "net:lateral.file", "proc:remote_exec",
]


def generate(n_hosts: int = 32, n_days: int = 3, events_per_day: int = 700, attack_share: float = 0.5,
             campaigns_per_attack_day: int = 16, benign_mimic_rate: float = 0.03, seed: int = 0) -> RecordTable:
    """Return a :class:`RecordTable` of synthetic host events (split unit: host and day).

    ``benign_mimic_rate`` is the share of benign events that use a token of an attack stage
    (administrative activity that looks like an attack step), so that single tokens are weak
    evidence and the order of the stages matters."""
    rng = np.random.default_rng(seed)
    rows, numeric, edges = [], [], []
    base = 1.7e9  # an arbitrary epoch offset
    for h in range(n_hosts):
        host = f"host{h:03d}"
        for d in range(n_days):
            group = f"{host}|day{d}"
            attack_day = rng.random() < attack_share
            t0 = base + d * 86400.0 + 8 * 3600.0
            gaps = rng.exponential(2.0, size=events_per_day)
            times = t0 + np.cumsum(gaps)
            trees = rng.integers(0, 12, size=events_per_day)
            day_rows = []
            for i in range(events_per_day):
                if rng.random() < benign_mimic_rate:
                    tok = ATTACK_STAGES[int(rng.integers(len(ATTACK_STAGES)))]
                else:
                    tok = BENIGN_TOKENS[int(rng.integers(len(BENIGN_TOKENS)))]
                day_rows.append(dict(t=times[i], token=tok, label=0, tree=f"{host}:pt{trees[i]}",
                                     file=f"{host}:f{rng.integers(40)}" if tok.startswith("file") else "",
                                     flow=f"{host}:n{rng.integers(30)}" if tok.startswith("net") else "",
                                     stage=-1, campaign=-1))
            if attack_day:
                for c in range(campaigns_per_attack_day):
                    start = times[int(rng.integers(0, events_per_day - 60))]
                    n_stages = int(rng.integers(5, len(ATTACK_STAGES) + 1))
                    tree = f"{host}:atk{d}-{c}"
                    tt = start
                    for s in range(n_stages):
                        tt = tt + float(rng.uniform(1.0, 8.0))
                        tok = ATTACK_STAGES[s]
                        day_rows.append(dict(t=tt, token=tok, label=1, tree=tree,
                                             file=f"{tree}:payload" if tok.startswith(("file", "proc:exec")) else "",
                                             flow=f"{tree}:c2" if tok.startswith("net") else "",
                                             stage=s, campaign=c))
            day_rows.sort(key=lambda r: r["t"])
            last_stage: dict[int, str] = {}
            for i, r in enumerate(day_rows):
                rid = f"syn:{group}:{i}"
                rows.append(dict(record_id=rid, t=r["t"], source=host, token=r["token"], label=r["label"],
                                 group=group, stream=group, lin_process_tree=r["tree"], lin_file=r["file"],
                                 lin_flow=r["flow"], lin_host=host))
                mal = r["label"] == 1
                numeric.append([
                    rng.lognormal(7.0 + (0.6 if mal else 0.0), 1.0),   # bytes
                    rng.exponential(2.0 + (1.5 if mal else 0.0)),      # duration
                    rng.poisson(3 + (2 if mal else 0)),                # operations
                    rng.uniform(3.0, 8.0) + (0.4 if mal else 0.0),     # entropy
                    rng.integers(0, 5),                                # child processes
                    rng.normal(0.0, 1.0),
                ])
                if r["campaign"] >= 0:
                    if r["stage"] > 0 and r["campaign"] in last_stage:
                        edges.append((last_stage[r["campaign"]], rid))   # stage s-1 -> stage s
                    last_stage[r["campaign"]] = rid
    meta = pd.DataFrame(rows)
    names = ["bytes", "duration", "operations", "entropy", "children", "noise"]
    ref = pd.DataFrame(edges, columns=["src", "dst"])
    return RecordTable(meta, np.asarray(numeric, dtype=np.float64), names,
                       ["process_tree", "file", "flow", "host"], ref, {"generator": "synthetic", "seed": seed})
