#!/usr/bin/env python
"""Train and evaluate the baselines (B1-B3, Table 6) and the gradient-boosted classifiers (Table S4).

Examples
  python scripts/run_baselines.py --data data/processed/cicids2017
  python scripts/run_baselines.py --data data/processed/iot23 --methods b1 b3 --seed 11 23
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ttccv.config import load_config, parse_overrides  # noqa: E402
from ttccv.pipeline import load_data, run_baseline  # noqa: E402
from ttccv.utils import get_device  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--methods", nargs="+", default=["b1", "b2", "b3", "xgboost", "lightgbm", "catboost"],
                    choices=["b1", "b2", "b3", "xgboost", "lightgbm", "catboost"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "config_b.yaml"),
                    help="TT-CCV configuration (seeds, delta, adversarial and latency settings)")
    ap.add_argument("--baselines", default=str(ROOT / "configs" / "baselines.yaml"))
    ap.add_argument("--seed", type=int, nargs="+")
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override baseline settings")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-adversarial", action="store_true")
    ap.add_argument("--no-latency", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    bcfg = load_config(args.baselines, parse_overrides(args.set))
    device = get_device(args.device)
    data = load_data(args.data, cfg)
    latency = 0 if args.no_latency else int(cfg["eval"].get("latency_samples", 200))
    results = []
    for seed in args.seed or cfg["seeds"]:
        for name in args.methods:
            out = Path(args.out) / Path(args.data).name / name / f"seed{seed}"
            results.append(run_baseline(name, data, bcfg, cfg.get("adversarial", {}), float(cfg["model"]["delta"]),
                                        seed, out, device, not args.no_adversarial, latency))
    return results


if __name__ == "__main__":
    main()
