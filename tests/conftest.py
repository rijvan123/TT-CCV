import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ttccv.config import deep_update, load_config  # noqa: E402

TINY = {
    "model": {"embed_dim": 32, "hidden_dim": 64, "n_heads": 2, "head_dim": 16, "graph_layers": 2, "top_k": 4},
    "custody": {"mc_passes": 8},
    "train": {"max_epochs": 2, "patience": 2, "batch_size": 16},
    "eval": {"latency_samples": 2},
    "adversarial": {"n_sequences": 6},
    "seeds": [11],
}


@pytest.fixture(scope="session")
def tiny_cfg():
    return deep_update(load_config(ROOT / "configs" / "config_b.yaml"), TINY)


@pytest.fixture(scope="session")
def tiny_data_dir(tmp_path_factory):
    """A small prepared synthetic dataset (group-disjoint splits, custody metadata, violations)."""
    from ttccv.data import synthetic
    from ttccv.data.prepare import prepare_event_dataset

    out = tmp_path_factory.mktemp("synthetic")
    table = synthetic.generate(n_hosts=10, n_days=2, events_per_day=220, seed=3)
    prepare_event_dataset(table, out, "synthetic", {"train": 60, "val": 24, "test": 40}, window_min=10,
                          window_max=20, seed=3, pseudonym_key="test-key",
                          custody_cfg={"delta": 0.002, "violation_rate": {"train": 0.25, "val": 0.5, "test": 0.5}})
    return out
