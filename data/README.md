# data/

Not tracked by git (see `.gitignore`).

- `raw/<dataset>/`: the downloaded datasets, placed as described in [../docs/data.md](../docs/data.md).
- `processed/<name>/`: prepared datasets written by `scripts/prepare_data.py`. The folder name becomes the
  dataset name in `results/`. Each folder contains:
  - `train.npz`, `val.npz`, `test.npz`: windows with features, timestamps, pseudonymised lineage keys and custody metadata;
  - `featurizer.json`: the attribute encoding fitted on the training split;
  - `custody_keys.json`: keys of the synthetic acquisition simulation;
  - `meta.json`: settings, split sizes and the report of injected violations.
