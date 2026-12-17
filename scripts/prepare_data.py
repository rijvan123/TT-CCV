#!/usr/bin/env python
"""Prepare one dataset: records -> logging-noise filter -> windows -> group-disjoint splits ->
attribute encoding -> synthetic custody metadata with injected violations (Section 4.1).

Examples
  python scripts/prepare_data.py --dataset synthetic --out data/processed/synthetic
  python scripts/prepare_data.py --dataset cicids2017 --out data/processed/cicids2017
  python scripts/prepare_data.py --dataset cicids2017 --split-mode random --out data/processed/cicids2017_random
  python scripts/prepare_data.py --dataset darpa_tc --window 300 300 --out data/processed/darpa_tc_w300
  python scripts/prepare_data.py --dataset ember --out data/processed/ember

Set the environment variable TTCCV_PSEUDONYM_KEY to make the pseudonyms reproducible. Keep that
key private and never commit it: anyone holding it can link pseudonyms back to hosts and addresses.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ttccv.config import load_config  # noqa: E402
from ttccv.utils import get_logger  # noqa: E402

log = get_logger()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cicids2017", "darpa_tc", "iot23", "ember", "synthetic"])
    ap.add_argument("--out", required=True, help="output folder (its name is used as the dataset name in results/)")
    ap.add_argument("--raw", help="raw-data folder (default: the path in configs/datasets.yaml)")
    ap.add_argument("--ground-truth", help="DARPA TC ground-truth CSV (see docs/data.md)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "datasets.yaml"))
    ap.add_argument("--sizes", nargs=3, type=int, metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--window", nargs=2, type=int, metavar=("MIN", "MAX"))
    ap.add_argument("--split-mode", choices=["group", "random"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-records", type=int, help="read at most this many records per file (quick tests)")
    ap.add_argument("--reference-edges", help="CSV with columns src,dst (record ids) of annotated causal edges, "
                                              "used for causal consistency (see docs/data.md)")
    args = ap.parse_args(argv)

    dcfg = load_config(args.config)
    spec, common, ccfg = dcfg[args.dataset], dcfg["common"], dcfg["custody"]
    sizes = dict(zip(("train", "val", "test"), args.sizes)) if args.sizes else spec["sizes"]
    window = args.window or spec.get("window", [50, 120])
    split_mode = args.split_mode or common.get("split_mode", "group")
    seed = int(common.get("seed", 0) if args.seed is None else args.seed)
    raw = Path(args.raw) if args.raw else ROOT / spec.get("raw", "")

    if args.dataset == "ember":
        from ttccv.data import ember
        return ember.prepare(raw, args.out, sizes, seed, int(common.get("feature_dim", 128)),
                             bool(common.get("balance", True)))

    if args.dataset == "synthetic":
        from ttccv.data import synthetic
        table = synthetic.generate(seed=seed)
    elif args.dataset == "cicids2017":
        from ttccv.data import cicids2017
        table = cicids2017.load(raw, max_rows_per_file=args.max_records)
    elif args.dataset == "iot23":
        from ttccv.data import iot23
        table = iot23.load(raw, max_records_per_capture=args.max_records)
    else:
        from ttccv.data import darpa_tc
        gt = Path(args.ground_truth) if args.ground_truth else ROOT / spec["ground_truth"]
        table = darpa_tc.load(raw, gt, max_events=args.max_records)

    if args.reference_edges:
        import pandas as pd
        table.ref_edges = pd.read_csv(args.reference_edges, dtype=str)[["src", "dst"]]
        log.info("read %d annotated reference edges", len(table.ref_edges))
    if not os.environ.get("TTCCV_PSEUDONYM_KEY"):
        log.warning("TTCCV_PSEUDONYM_KEY is not set: a random pseudonymisation key is used for this run "
                    "and discarded afterwards")
    from ttccv.data.prepare import prepare_event_dataset
    return prepare_event_dataset(
        table, args.out, args.dataset, sizes, window_min=int(window[0]), window_max=int(window[1]),
        split_mode=split_mode, seed=seed, feature_dim=int(common.get("feature_dim", 128)),
        label_rule=common.get("label_rule", "any"), noise_threshold=float(common.get("noise_threshold", 0.02)),
        balance=bool(common.get("balance", True)), custody_cfg=ccfg)


if __name__ == "__main__":
    main()
