#!/usr/bin/env python
"""End-to-end demonstration on synthetic data (a few minutes on a CPU).

Generates synthetic host-event data with known multi-stage attack campaigns, adds synthetic
custody metadata with injected violations, trains TT-CCV and the baselines, runs the module
ablation for the first seed, writes the tables, walks one sequence through every module and
checks the audit log.

The synthetic data only exercise the code. Results on them say nothing about the results
reported in the paper, which were obtained on CICIDS2017, DARPA TC E3, IoT-23 and EMBER 2018.

  python scripts/demo.py
  python scripts/demo.py --skip-ablation --skip-boosting
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ttccv.config import deep_update, load_config  # noqa: E402
from ttccv.pipeline import load_data, run_baseline, run_ttccv  # noqa: E402
from ttccv.tables import build_all  # noqa: E402
from ttccv.utils import get_device, get_logger  # noqa: E402

log = get_logger()
DEMO_BASELINES = {
    "b1": {"tune": False, "max_epochs": 12, "patience": 3},
    "b3": {"tune": False},
    "xgboost": {"selected": {"n_estimators": 200}},
    "lightgbm": {"selected": {"n_estimators": 200}},
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "synthetic"))
    ap.add_argument("--out", default=str(ROOT / "results" / "demo"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "demo.yaml"))
    ap.add_argument("--rebuild", action="store_true", help="regenerate the synthetic data")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--skip-boosting", action="store_true")
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args(argv)

    # synthetic data only: a fixed, public pseudonymisation key keeps the demo reproducible
    os.environ.setdefault("TTCCV_PSEUDONYM_KEY", "public-demo-key-synthetic-data-only")
    import prepare_data
    if args.rebuild or not (Path(args.data) / "meta.json").exists():
        prepare_data.main(["--dataset", "synthetic", "--out", args.data])

    cfg = load_config(args.config)
    bcfg = deep_update(load_config(ROOT / "configs" / "baselines.yaml"), DEMO_BASELINES)
    device = get_device(args.device)
    data = load_data(args.data, cfg)
    name = Path(args.data).name
    methods = ["b1", "b2", "b3"]
    if not args.skip_boosting:
        methods += [m for m in ("xgboost", "lightgbm") if importlib.util.find_spec(m)]
    latency = int(cfg["eval"]["latency_samples"])
    for seed in cfg["seeds"]:
        run_ttccv(data, cfg, seed, Path(args.out) / name / "ttccv" / f"seed{seed}", device, audit=True)
        for m in methods:
            run_baseline(m, data, bcfg, cfg["adversarial"], float(cfg["model"]["delta"]), seed,
                         Path(args.out) / name / m / f"seed{seed}", device, True, latency)
    if not args.skip_ablation:
        seed = cfg["seeds"][0]
        for ab in ("tele", "acat", "cfcgn", "pccv", "ldfal"):
            run_ttccv(data, cfg, seed, Path(args.out) / name / f"ttccv_without_{ab}" / f"seed{seed}", device, ab)
    tables = build_all(args.out, Path(args.out) / "tables")

    import case_study
    run_dir = Path(args.out) / name / "ttccv" / f"seed{cfg['seeds'][0]}"
    case_study.main(["--run", str(run_dir), "--data", args.data])

    from ttccv.audit import AuditLog
    ok, bad = AuditLog(run_dir / "audit_log.jsonl").verify()
    print("\nAudit log of the test decisions:", "chain and signatures valid" if ok else f"broken at entry {bad}")
    print(f"Tables: {Path(args.out) / 'tables' / 'tables.md'}")
    print(json.dumps(tables["table9"], indent=1, default=str)[:2000])


if __name__ == "__main__":
    main()
