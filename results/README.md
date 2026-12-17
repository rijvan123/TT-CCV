# results/

Not tracked by git. Every run writes `results/<data folder>/<method>/seed<k>/`:

- `results.json`: all metrics of the run;
- `predictions.npz`: test labels and predictions;
- `model.pt`, `checkpoint.json` (TT-CCV only);
- `audit_log.jsonl` (with `--audit`).

`scripts/make_tables.py` writes `results/tables/tables.md` and `tables.json`. `<method>` is `ttccv`, `ttccv_without_<module>`
(ablation), `b1`, `b2`, `b3`, `xgboost`, `lightgbm` or `catboost`.
