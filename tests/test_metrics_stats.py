import numpy as np
from scipy import stats as sps

from ttccv import metrics, stats


def test_detection_and_far():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    r = metrics.detection(y, p)
    assert (r["tn"], r["fp"], r["fn"], r["tp"]) == (3, 1, 1, 3)
    assert r["accuracy"] == 75.0 and r["far"] == 25.0 and r["precision"] == 75.0


def test_ece_and_cr():
    probs = np.array([[0.2, 0.8]] * 10)
    y = np.array([1] * 8 + [0] * 2)                 # 80% correct at confidence 0.8
    assert abs(metrics.ece(probs, y)) < 1e-12
    assert abs(metrics.confidence_reliability(probs, y) - 100.0) < 1e-9


def test_tcs_ccs_and_fri():
    t_acq = [np.array([0.0, 1.0, 2.0, 1.5])]
    score, n = metrics.temporal_consistency([[(0, 1), (1, 2)]], t_acq)
    assert (score, n) == (100.0, 3)                 # pairs 0-1, 1-2 and 0-2 along the path
    score, n = metrics.temporal_consistency([[(0, 1), (2, 3)]], t_acq)
    assert (score, n) == (50.0, 2)                  # 2 -> 3 disagrees with the trusted order
    f1, counts = metrics.causal_consistency([{("a", "b"), ("b", "c")}], [{("a", "b"), ("c", "d")}])
    assert counts == {"tp": 1, "fp": 1, "fn": 1, "precision": 50.0, "recall": 50.0} and f1 == 50.0
    assert metrics.fri(100, 100, 100, 100, 100) == 100.0
    assert metrics.fri(100, None, 100, 100, 100) is None


def test_paired_t_matches_scipy():
    a = np.array([97.1, 96.8, 97.5, 97.0, 96.9])
    b = np.array([90.2, 91.0, 90.5, 89.9, 90.8])
    r = stats.paired_t(a, b)
    ref = sps.ttest_rel(a, b)
    assert np.isclose(r["t"], ref.statistic) and np.isclose(r["p"], ref.pvalue) and r["df"] == 4
    assert r["ci_low"] < r["diff"] < r["ci_high"]


def test_holm_and_mcnemar():
    adj = stats.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    a = np.array([True] * 30 + [False] * 5 + [True] * 65)
    b = np.array([False] * 30 + [True] * 5 + [True] * 65)
    r = stats.mcnemar_exact(a, b)
    assert (r["only_a"], r["only_b"]) == (30, 5)
    assert np.isclose(r["p"], sps.binomtest(5, 35, 0.5).pvalue)
