import json

import numpy as np
import torch

from ttccv.audit import AuditLog
from ttccv.config import deep_update, load_config
from ttccv.pipeline import load_data, run_baseline, run_ttccv
from ttccv.tables import build_all
from conftest import ROOT


def test_pipeline_end_to_end(tiny_data_dir, tiny_cfg, tmp_path):
    data = load_data(tiny_data_dir, tiny_cfg)
    cpu = torch.device("cpu")
    res = run_ttccv(data, tiny_cfg, 11, tmp_path / "res" / "synthetic" / "ttccv" / "seed11", cpu, audit=True)
    clean = res["clean"]
    for key in ("accuracy", "tcs", "cucs", "ccs", "cr", "fri", "abstention", "cucs_deterministic"):
        assert key in clean
    assert clean["cucs_deterministic"] == 100.0           # every injected violation fails a check
    assert 0 <= clean["accuracy"] <= 100 and res["robustness_n"] == 6 and res["latency_s"] > 0
    ok, _ = AuditLog(tmp_path / "res" / "synthetic" / "ttccv" / "seed11" / "audit_log.jsonl").verify()
    assert ok
    pred = np.load(tmp_path / "res" / "synthetic" / "ttccv" / "seed11" / "predictions.npz")
    assert len(pred["y"]) == len(data["test"])

    ab = run_ttccv(data, tiny_cfg, 11, tmp_path / "res" / "synthetic" / "ttccv_without_pccv" / "seed11", cpu, "pccv",
                   adversarial=False, latency=False)
    assert ab["clean"]["cucs"] is not None

    bcfg = deep_update(load_config(ROOT / "configs" / "baselines.yaml"),
                       {"b2": {"tune": False}, "b3": {"tune": False, "selected": {"n_estimators": 20}}})
    for m in ("b2", "b3"):
        r = run_baseline(m, data, bcfg, tiny_cfg["adversarial"], 0.002, 11,
                         tmp_path / "res" / "synthetic" / m / "seed11", cpu, True, 2)
        assert r["clean"]["tcs"] is None and r["robustness_n"] == 6
    tables = build_all(tmp_path / "res", tmp_path / "res" / "tables")
    assert (tmp_path / "res" / "tables" / "tables.md").exists()
    assert tables["table9"]["accuracy"]["synthetic"]["ttccv"] == clean["accuracy"]
    json.dumps(tables, default=str)
