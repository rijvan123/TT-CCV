import json

import numpy as np
import pytest

from ttccv.data import cicids2017, darpa_tc, ember, iot23
from ttccv.data.prepare import prepare_event_dataset
from ttccv.privacy import Pseudonymizer, abstract_path, port_class

CICIDS_HEADER = ("Flow ID, Source IP, Source Port, Destination IP, Destination Port, Protocol, Timestamp,"
                 " Flow Duration, Total Fwd Packets, SYN Flag Count, RST Flag Count,FIN Flag Count, Label")


def write_cicids(path, n=180):
    rows = [CICIDS_HEADER]
    for i in range(n):
        host = i % 6
        src = f"192.168.10.{5 + host}"
        minute = (i // 6) % 60
        hour = 1 if i % 4 == 0 else 9          # '1:xx' means 13:xx in the original files
        label = "DDoS" if host < 3 and i % 12 < 6 else "BENIGN"
        rows.append(f"{src}-8.8.8.8-{1000 + i}-443-6,{src},{1000 + i},8.8.8.8,443,6,7/7/2017 {hour}:{minute:02d},"
                    f"{100 + i},{i % 7},{i % 2},0,1,{label}")
    path.write_text("\n".join(rows) + "\n", encoding="latin-1")


def test_cicids2017_loader_and_windows(tmp_path):
    write_cicids(tmp_path / "Friday.pcap_ISCX.csv")
    table = cicids2017.load(tmp_path)
    table.validate()
    assert len(table.meta) == 180 and table.meta["label"].sum() == 45
    hours = ((table.meta["t"] % 86400) // 3600).astype(int)
    assert hours.min() >= 8                        # 12-hour times moved to the afternoon
    assert table.meta["token"].str.startswith("tcp:web:").all()
    meta = prepare_event_dataset(table, tmp_path / "out", "cicids2017", {"train": 4, "val": 2, "test": 2},
                                 window_min=5, window_max=8, seed=0, pseudonym_key="k")
    assert meta["custody"]["report"]["train"]["windows"] > 0 and meta["groups"]["train"] >= 1


def test_iot23_space_separated_fields(tmp_path):
    d = tmp_path / "CTU-IoT-Malware-Capture-1-1" / "bro"
    d.mkdir(parents=True)
    fields = ("ts uid id.orig_h id.orig_p id.resp_h id.resp_p proto service duration orig_bytes resp_bytes "
              "conn_state local_orig local_resp missed_bytes history orig_pkts orig_ip_bytes resp_pkts "
              "resp_ip_bytes").split()
    lines = ["#separator \\x09", "#fields\t" + "\t".join(fields) + "\ttunnel_parents   label   detailed-label"]
    for i in range(30):
        label = "Malicious   PartOfAHorizontalPortScan" if i % 3 == 0 else "Benign   -"
        vals = [f"{1525879831.0 + i}", f"C{i}", "192.168.100.103", "51524", "65.127.233.163", "23", "tcp", "-",
                "2.99", "0", "0", "S0", "-", "-", "0", "S", "3", "180", "0", "0"]
        lines.append("\t".join(vals) + "\t-   " + label)
    lines.append("garbage line")
    (d / "conn.log.labeled").write_text("\n".join(lines) + "\n", encoding="utf-8")
    table = iot23.load(tmp_path)
    table.validate()
    assert len(table.meta) == 30 and table.meta["label"].sum() == 10
    assert set(table.meta["group"]) == {"CTU-IoT-Malware-Capture-1-1"}
    assert table.info["malformed_lines"] == 1


def test_darpa_cdm_loader(tmp_path):
    ns = "com.bbn.tc.schema.avro.cdm18."
    uuid = ns + "UUID"
    recs = [{"Host": {"uuid": "H1", "hostName": "ta1-host"}},
            {"Subject": {"uuid": "S1", "parentSubject": None}},
            {"Subject": {"uuid": "S2", "parentSubject": {uuid: "S1"}}},
            {"FileObject": {"uuid": "F1", "baseObject": {"properties": {"map": {"path": "C:\\Users\\a\\x.exe"}}}}},
            {"NetFlowObject": {"uuid": "N1", "remotePort": 443}}]
    t0 = 1523000000000000000
    for i in range(12):
        obj = "F1" if i % 2 == 0 else "N1"
        recs.append({"Event": {"uuid": f"E{i}", "type": "EVENT_WRITE" if obj == "F1" else "EVENT_CONNECT",
                               "timestampNanos": t0 + i * 10**8, "hostId": "H1", "subject": {uuid: "S2"},
                               "predicateObject": {uuid: obj}, "size": {"long": 100 + i}}})
    with open(tmp_path / "ta1.json", "w", encoding="utf-8") as fh:
        for r in recs:
            key, val = next(iter(r.items()))
            fh.write(json.dumps({"datum": {ns + key: val}}) + "\n")
    gt = tmp_path / "gt.csv"
    gt.write_text(f"host,start,end,scenario,uuids\nH1,{t0},{t0 + 5 * 10**8},phishing,F1\n", encoding="utf-8")
    table = darpa_tc.load(tmp_path, gt)
    table.validate()
    assert len(table.meta) == 12
    assert table.meta["lin_process_tree"].eq("S1").all()          # root of the process tree
    assert table.meta["label"].tolist()[:6] == [1, 0, 1, 0, 1, 0]   # malicious object inside the interval
    assert table.meta["group"].iloc[0] == "H1|phishing" and table.meta["group"].iloc[-1].startswith("H1|benign-")
    assert table.meta["token"].iloc[0] == "EVENT_WRITE:file:user.exe"


def test_ember_static_variant(tmp_path):
    rng = np.random.default_rng(0)
    for subset, n, labels in (("train", 60, [-1, 0, 1]), ("test", 30, [0, 1])):
        x = np.memmap(tmp_path / f"X_{subset}.dat", dtype=np.float32, mode="w+", shape=(n, ember.N_FEATURES))
        x[:] = rng.random((n, ember.N_FEATURES)).astype(np.float32)
        x.flush()
        y = np.memmap(tmp_path / f"y_{subset}.dat", dtype=np.float32, mode="w+", shape=(n,))
        y[:] = np.resize(np.array(labels, dtype=np.float32), n)
        y.flush()
        del x, y
    meta = ember.prepare(tmp_path, tmp_path / "out", {"train": 20, "val": 10, "test": 10}, seed=0)
    assert meta["static"] and meta["counts"] == {"train": 20, "val": 10, "test": 10}
    from ttccv.data.store import load_windows
    w = load_windows(tmp_path / "out" / "train.npz")[0]
    assert w.n == 9 and w.feats.shape == (9, 128) and w.static_raw.shape == (ember.N_FEATURES,)
    assert w.hash is None and w.label in (0, 1)


def test_privacy_helpers():
    p = Pseudonymizer("key")
    assert p.text("host-1") == Pseudonymizer("key").text("host-1") != Pseudonymizer("other").text("host-1")
    assert 0 <= p.int64("x") < 2**63
    assert abstract_path("C:\\Windows\\System32\\cmd.exe") == "sys.exe"
    assert abstract_path("/tmp/run.sh") == "tmp.script"
    assert port_class(443) == "web" and port_class(51000) == "ephemeral" and port_class(None) == "none"


@pytest.mark.parametrize("missing", ["record_id", "token"])
def test_record_table_validation(missing):
    from ttccv.data import synthetic
    table = synthetic.generate(n_hosts=1, n_days=1, events_per_day=20, seed=0)
    table.meta = table.meta.drop(columns=[missing])
    with pytest.raises(ValueError):
        table.validate()
