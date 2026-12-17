import numpy as np
import pytest

from ttccv import custody
from ttccv.data.store import Window, load_windows, save_windows

DELTA = 0.002
KEYS = custody.CustodyKeys.from_seed(1)


def make_window(n=30, seed=0, label=0):
    rng = np.random.default_rng(seed)
    w = Window(seq_id=f"w{seed}", group="g", label=label, tokens=rng.integers(2, 20, n).astype(np.int32),
               feats=rng.standard_normal((n, 8)).astype(np.float32), t=np.cumsum(rng.uniform(0.1, 1.0, n)),
               source=np.zeros(n, np.int32), lineage=rng.integers(0, 4, (n, 2)).astype(np.int64),
               record_id=np.array([f"r{seed}-{i}".encode() for i in range(n)]))
    custody.acquire(w, KEYS, rng, DELTA)
    return w


def test_intact_window_passes_every_check():
    w = make_window()
    flags = custody.verify(w, KEYS, DELTA)
    assert flags["g"].min() == 1
    assert not custody.deterministic_verifier(flags, DELTA)
    d = custody.discretise_indicators(custody.raw_indicators(flags, DELTA), [0.9, 0.95, 0.99, 1.0], 3)
    assert d.tolist() == [4, 0, 0, 0, 0]


@pytest.mark.parametrize("vtype", custody.VIOLATION_TYPES)
def test_every_violation_type_is_detected(vtype):
    w = make_window(seed=5)
    n0 = w.n
    rng = np.random.default_rng(1)
    custody.inject_violation(w, vtype, KEYS, rng, DELTA, n_records=2)
    flags = custody.verify(w, KEYS, DELTA)
    assert custody.deterministic_verifier(flags, DELTA)
    assert w.violated == 1 and custody.VIOLATION_TYPES[w.vtype] == vtype
    if vtype == "broken_link":
        assert w.n == n0 - 2 and (~flags["link_ok"]).sum() == 2
    if vtype == "missing_handler":
        assert flags["g"].min() == 1          # the handler entry is not part of Eq. (2)
        assert (~flags["handler_ok"]).sum() == 2
    else:
        assert flags["g"].min() == 0          # caught by the integrity flag of Eq. (2)


def test_violations_are_label_independent_and_balanced():
    ws = [make_window(n=20, seed=i, label=i % 2) for i in range(200)]
    custody.inject_split(ws, 0.5, KEYS, np.random.default_rng(0), DELTA)
    by_class = [sum(w.violated for w in ws if w.label == c) for c in (0, 1)]
    assert by_class == [50, 50]
    types = np.bincount([w.vtype for w in ws if w.violated], minlength=5)
    assert types.tolist() == [20, 20, 20, 20, 20]


def test_store_round_trip_keeps_custody_valid(tmp_path):
    ws = [make_window(seed=i) for i in range(5)]
    custody.inject_violation(ws[2], "drift", KEYS, np.random.default_rng(0), DELTA)
    save_windows(ws, tmp_path / "x.npz", {"dataset": "t"})
    back = load_windows(tmp_path / "x.npz")
    assert [w.seq_id for w in back] == [w.seq_id for w in ws]
    for a, b in zip(ws, back):
        np.testing.assert_array_equal(a.hash, b.hash)
        assert custody.deterministic_verifier(custody.verify(b, KEYS, DELTA), DELTA) == bool(a.violated)
