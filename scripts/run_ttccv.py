#!/usr/bin/env python
"""Train and evaluate TT-CCV (or one ablation) on a prepared dataset for one or more seeds.

Results go to <out>/<data folder name>/<method>/seed<k>/ (results.json, predictions.npz,
model.pt, checkpoint.json and, with --audit, audit_log.jsonl).

Examples
  python scripts/run_ttccv.py --data data/processed/cicids2017
  python scripts/run_ttccv.py --data data/processed/darpa_tc --ablation acat --seed 11
  python scripts/run_ttccv.py --data data/processed/darpa_tc_w300 --config configs/config_a.yaml
  python scripts/run_ttccv.py --data data/processed/synthetic --config configs/demo.yaml --set model.top_k=4
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ttccv.config import load_config, parse_overrides  # noqa: E402
from ttccv.pipeline import load_data, run_ttccv  # noqa: E402
from ttccv.utils import get_device  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "config_b.yaml"))
    ap.add_argument("--seed", type=int, nargs="+", help="default: the seeds of the configuration")
    ap.add_argument("--ablation", choices=["tele", "acat", "cfcgn", "pccv", "ldfal"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override configuration values")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-adversarial", action="store_true")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--audit", action="store_true", help="write the audit record of every test decision")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, parse_overrides(args.set))
    device = get_device(args.device)
    data = load_data(args.data, cfg)
    method = "ttccv" if args.ablation is None else f"ttccv_without_{args.ablation}"
    results = []
    for seed in args.seed or cfg["seeds"]:
        out = Path(args.out) / Path(args.data).name / method / f"seed{seed}"
        results.append(run_ttccv(data, cfg, seed, out, device, args.ablation, not args.no_adversarial,
                                 not args.no_latency, args.audit))
    return results


if __name__ == "__main__":
    main()
