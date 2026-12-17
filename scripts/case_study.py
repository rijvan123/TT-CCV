#!/usr/bin/env python
"""Walk one evidence sequence through every module (as in the case study of Section 5.2) and write
its audit record (Table 11), followed by an examiner action.

  python scripts/case_study.py --run results/demo/synthetic/ttccv/seed11 --data data/processed/synthetic

Without --index the script picks the malicious test sequence with the most annotated reference
edges. The values printed are outputs of the trained model on that sequence.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ttccv import metrics  # noqa: E402
from ttccv.audit import AuditLog  # noqa: E402
from ttccv.data.dataset import SequenceDataset, collate, load_split  # noqa: E402
from ttccv.evaluate import infer, longest_paths  # noqa: E402
from ttccv.train import load_trained  # noqa: E402
from ttccv.utils import get_device, save_json  # noqa: E402


def pick(ds: SequenceDataset) -> int:
    malicious = [k for k, w in enumerate(ds.windows) if w.label == 1]
    if not malicious:
        return 0
    # prefer an intact custody chain, then the most annotated reference edges
    return max(malicious, key=lambda k: (1 - ds.windows[k].violated, len(ds.windows[k].ref_edges)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder of a trained TT-CCV model")
    ap.add_argument("--data", required=True, help="prepared dataset folder")
    ap.add_argument("--split", default="test")
    ap.add_argument("--index", type=int)
    ap.add_argument("--examiner-id", default="examiner-01")
    ap.add_argument("--examiner-action", default="confirm", choices=["confirm", "challenge", "override"])
    ap.add_argument("--out", help="default: <run>/case_study")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    device = get_device(args.device)
    model, info = load_trained(args.run, device)
    ds = load_split(args.data, args.split, info["config"])
    k = pick(ds) if args.index is None else args.index
    w = ds.windows[k]
    single = SequenceDataset.__new__(SequenceDataset)
    single.__dict__.update(ds.__dict__)
    single.windows, single.items = [w], [ds.items[k]]

    out_dir = Path(args.out or Path(args.run) / "case_study")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "audit_log.jsonl"
    if log_path.exists():
        log_path.unlink()
    audit = AuditLog(log_path)
    res = infer(model, info, single, device, batch_size=1, audit=audit)
    decision_entry = audit.entries()[-1]
    audit.record_examiner_action(decision_entry["entry_id"], args.examiner_action, args.examiner_id,
                                 note="case-study walkthrough")
    ok, bad = audit.verify()

    item = {**ds.items[k], "index": 0}
    batch = collate([item])
    with torch.no_grad():
        _, enc = model(batch)
    g = batch["g"][0].numpy()
    att = enc["atts"][-1][0].mean(0).numpy()
    # attention mass placed on records that pass the integrity check (the custody penalty acts on
    # the attended record: the query's own cost is the same for every key and cancels in the softmax)
    att_share = float(att[:, g == 1].sum() / max(att.sum(), 1e-12))
    A = enc["A"][0].numpy()
    edges = res["edges"][0]
    ref = {(bytes(a), bytes(b)) for a, b in w.ref_edges}
    ret = {(w.record_id[i], w.record_id[j]) for i, j in edges}
    ccs, _ = metrics.causal_consistency([ret], [ref])
    report = {
        "sequence_id": w.seq_id, "true_label": int(w.label), "custody_violated": int(w.violated),
        "TELE": {"records": w.n, "mean_integrity_flag": float(g.mean()), "mean_source_authentication": float(w.r.mean()),
                 "lineage_edges": int((A > 0).sum())},
        "ACAT": {"attention_on_records_passing_integrity_check": att_share},
        "CFC-GN": {"retained_edges": len(edges), "causal_score_S_c": res["s_c"][0],
                   "causal_consistency_vs_reference": ccs, "reference_edges": len(ref),
                   "retained_paths": [[w.record_id[i].decode() for i in p] for p in longest_paths(edges)]},
        "PCCV": {"custody_posterior": res["p_v"][0], "variance": float(res["var"][0]),
                 "interval_95": [float(res["lo"][0]), float(res["hi"][0])]},
        "LDF-AL": {"classification_confidence": float(res["p_bar"][0].max()),
                   "reliability_R": None if res["R"] is None else float(res["R"][0]),
                   "decision": int(res["decision"][0]), "abstained": bool(res["abstain"][0]),
                   "temperature": info["temperature"]},
        "audit_log": str(log_path), "audit_chain_valid": ok,
    }
    save_json(report, out_dir / "case_study.json")
    print(json.dumps(report, indent=2))
    if not ok:
        raise SystemExit(f"audit chain broken at entry {bad}")
    return report


if __name__ == "__main__":
    main()
