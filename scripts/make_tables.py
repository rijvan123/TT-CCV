#!/usr/bin/env python
"""Build Tables 9, 10, 12 and S1-S4 (Markdown and JSON) from the run folders in results/.

  python scripts/make_tables.py --results results --out results/tables
  python scripts/make_tables.py --basis majority     # McNemar tests and confusion matrices from majority votes
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ttccv.tables import build_all  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="default: <results>/tables")
    ap.add_argument("--basis", default="seed", choices=["seed", "majority", "mean"],
                    help="predictions used for McNemar tests (Table S1) and confusion matrices (Table S2); "
                         "'mean' averages the confusion counts over seeds (McNemar then uses majority votes)")
    ap.add_argument("--seed", type=int, default=11, help="seed of the models used with --basis seed")
    args = ap.parse_args(argv)
    out = args.out or str(Path(args.results) / "tables")
    build_all(args.results, out, args.basis, args.seed)
    print(f"wrote {out}/tables.md and {out}/tables.json")


if __name__ == "__main__":
    main()
