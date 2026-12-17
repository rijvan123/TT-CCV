#!/usr/bin/env python
"""Run the full protocol on prepared datasets: TT-CCV and the baselines for every seed, the module
ablation on one dataset, and the tables.

  python scripts/run_experiments.py --data data/processed/cicids2017 data/processed/darpa_tc \
      data/processed/iot23 data/processed/ember --ablation-on darpa_tc
  # Table S3: also pass the random-split folders, e.g. data/processed/cicids2017_random
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ttccv.config import load_config, parse_overrides  # noqa: E402
from ttccv.pipeline import load_data, run_baseline, run_ttccv  # noqa: E402
from ttccv.tables import build_all  # noqa: E402
from ttccv.utils import get_device, get_logger  # noqa: E402

log = get_logger()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="prepared dataset folders")
    ap.add_argument("--methods", nargs="+", default=["ttccv", "b1", "b2", "b3", "xgboost", "lightgbm", "catboost"])
    ap.add_argument("--ablation-on", nargs="*", default=["darpa_tc"], help="data folder names for the ablation")
    ap.add_argument("--config", default=str(ROOT / "configs" / "config_b.yaml"))
    ap.add_argument("--baselines", default=str(ROOT / "configs" / "baselines.yaml"))
    ap.add_argument("--seed", type=int, nargs="+")
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override TT-CCV settings")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, parse_overrides(args.set))
    bcfg = load_config(args.baselines)
    device = get_device(args.device)
    seeds = args.seed or cfg["seeds"]
    latency = int(cfg["eval"].get("latency_samples", 200))
    for data_dir in args.data:
        name = Path(data_dir).name
        data = load_data(data_dir, cfg)
        robust = not name.endswith("_random")      # the random-split runs are only used for Table S3
        for seed in seeds:
            for method in args.methods:
                out = Path(args.out) / name / method / f"seed{seed}"
                if (out / "results.json").exists():
                    log.info("skipping %s (already done)", out)
                    continue
                if method == "ttccv":
                    run_ttccv(data, cfg, seed, out, device, None, robust, robust, args.audit)
                else:
                    run_baseline(method, data, bcfg, cfg.get("adversarial", {}), float(cfg["model"]["delta"]),
                                 seed, out, device, robust, latency if robust else 0)
            if name in args.ablation_on:
                for ab in ("tele", "acat", "cfcgn", "pccv", "ldfal"):
                    out = Path(args.out) / name / f"ttccv_without_{ab}" / f"seed{seed}"
                    if not (out / "results.json").exists():
                        run_ttccv(data, cfg, seed, out, device, ab, True, True, False)
    build_all(args.out, Path(args.out) / "tables")
    log.info("tables written to %s", Path(args.out) / "tables")


if __name__ == "__main__":
    main()
