import json

from ttccv.audit import AuditLog


def _decision(log, k):
    return log.record_decision(sequence_id=f"s{k}", input_hash="ab" * 32, model_version="TT-CCV test",
                               model_hash="cd" * 32, config_hash="ef" * 32, decision="malicious",
                               reliability=0.8, variance=0.01, custody_posterior=0.95, interval=(0.9, 0.99),
                               classification_confidence=0.97, causal_score=0.4, retained_paths=[["r1", "r2"]],
                               abstained=False)


def test_audit_chain_and_examiner_actions(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl", key=b"k" * 32)
    first = _decision(log, 0)
    _decision(log, 1)
    log.record_examiner_action(first["entry_id"], "challenge", "examiner-7", "timestamp looks odd")
    assert log.verify() == (True, None)
    reopened = AuditLog(tmp_path / "audit.jsonl", key=b"k" * 32)   # appending continues the chain
    _decision(reopened, 2)
    assert reopened.verify() == (True, None)
    assert [e["kind"] for e in reopened.entries()] == ["decision", "decision", "examiner_action", "decision"]


def test_tampering_is_detected(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, key=b"k" * 32)
    for k in range(3):
        _decision(log, k)
    lines = path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[1])
    entry["decision"] = "benign"
    lines[1] = json.dumps(entry, sort_keys=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert AuditLog(path, key=b"k" * 32).verify() == (False, 1)
    assert AuditLog(tmp_path / "none.jsonl").verify() == (True, None)
