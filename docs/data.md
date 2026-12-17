# Data preparation

The datasets are not redistributed with this repository. Download them from their providers, accept their terms of use, and place them under `data/raw/` as shown below (or pass `--raw <folder>` to `scripts/prepare_data.py`). Set `TTCCV_PSEUDONYM_KEY` before preparing data if the pseudonyms must be reproducible across runs; keep the key private.

`prepare_data.py` runs the same pipeline for every event dataset:

1. Load the records into a common schema (record id, time, source, event token, numeric attributes, label, split unit, lineage keys).
2. Remove records whose logging-noise score exceeds 0.02.
3. Cut windows of 50-120 records in time order inside each split unit.
4. Assign split units whole to train, validation or test (`--split-mode random` gives the leakage-prone reference split of Table S3).
5. Sample the sizes of Table 5 with balanced classes.
6. Fit the attribute encoding on the training split.
7. Pseudonymise identifiers.
8. Generate custody metadata and inject violations: 25% of training windows and 50% of validation and test windows, independently of the class label.

| Dataset | Train | Validation | Test |
|---|---|---|---|
| CICIDS2017 | 34,800 | 6,200 | 10,000 |
| DARPA TC E3 | 41,600 | 7,400 | 10,000 |
| IoT-23 | 38,400 | 6,800 | 10,000 |
| EMBER 2018 v2 | 60,000 | 10,000 | 10,000 |

If a split unit structure cannot supply the requested number of windows of a class, the shortfall is logged and stored in `meta.json`.

## CICIDS2017

- Source: Canadian Institute for Cybersecurity, <https://www.unb.ca/cic/datasets/ids-2017.html>.
- Use the labelled flow files that keep the flow identifiers, source and destination IP addresses and timestamps (`GeneratedLabelledFlows` / `TrafficLabelling`). The `MachineLearningCVE` files lack these columns and cannot be windowed per host.
- Place the CSV files in `data/raw/CICIDS2017/`.
- Several files record afternoon times on a 12-hour clock without AM/PM. Hours before 08:00 are therefore moved to the afternoon (`fix_12h=True` in the loader).
- Event token: protocol, destination-port service class and SYN/RST/FIN flags. Numeric attributes: all CICFlowMeter statistics. Lineage: same flow, same peer.

```bash
python scripts/prepare_data.py --dataset cicids2017 --out data/processed/cicids2017
```

## DARPA Transparent Computing Engagement 3

- Source: DARPA Transparent Computing program, <https://github.com/darpa-i2o/Transparent-Computing> (Engagement 3 data in CDM18 JSON, and the ground-truth report).
- Place the JSON record files (any name containing `.json`) in `data/raw/DARPA_TC_E3/`.
- The ground-truth report is a document, so its attack intervals have to be transcribed once into `data/raw/DARPA_TC_E3/ground_truth.csv`:

```
host,start,end,scenario,uuids
<hostId or host name>,<start>,<end>,<scenario name>,<optional ';'-separated UUIDs of malicious subjects or objects>
```

  `start` and `end` are nanoseconds since the epoch or ISO-8601 times. Records of a host inside a scenario interval form the split unit `host|scenario`. They are malicious when their subject or object UUID is listed, or, when no UUIDs are given, whenever they fall inside the interval. All other records are benign, grouped by host and day.
- Event token: event type, object kind and the abstracted path class or port class. Lineage: process tree (root ancestor of the acting subject), file object, flow object, host.

```bash
python scripts/prepare_data.py --dataset darpa_tc --out data/processed/darpa_tc
python scripts/prepare_data.py --dataset darpa_tc --window 300 300 --out data/processed/darpa_tc_w300   # Configuration A
```

## IoT-23

- Source: Stratosphere Laboratory, <https://www.stratosphereips.org/datasets-iot23>.
- The `conn.log.labeled` Zeek files are enough (the "small" archive without packet captures has them). Keep the capture folder structure, e.g. `data/raw/IoT-23/CTU-IoT-Malware-Capture-1-1/bro/conn.log.labeled`; the capture folder name becomes the split unit.
- The last three fields of these files are separated by spaces instead of tabs; the loader handles both layouts. Malformed lines count as logging noise.
- Event token: protocol, service, connection state and destination-port class. Lineage: same originator-responder pair, same originating host.

```bash
python scripts/prepare_data.py --dataset iot23 --out data/processed/iot23
```

## EMBER 2018 (feature version 2)

- Source: Elastic, <https://github.com/elastic/ember>.
- Download the 2018 feature set (`ember_dataset_2018_2.tar.bz2`) and vectorise it with the official package: `ember.create_vectorized_features("data/raw/ember2018")`. This writes `X_train.dat`, `y_train.dat`, `X_test.dat` and `y_test.dat` (2,381 features).
- EMBER is a static variant. Each file becomes a sequence of its nine feature groups in schema order, and no time encoding, lineage graph or custody metadata is applied. Unlabelled training samples (label -1) are excluded. The validation split is drawn from the training period, and the test split comes from the official test period.

```bash
python scripts/prepare_data.py --dataset ember --out data/processed/ember
```

## Annotated reference edges (causal consistency)

Causal consistency compares the retained causal edges with annotated attack-provenance edges. The public datasets do not contain these annotations. Supply them as a CSV with the columns `src,dst`, holding the record ids of the source and target record of each edge:

```bash
python scripts/prepare_data.py --dataset darpa_tc --reference-edges data/raw/DARPA_TC_E3/reference_edges.csv --out data/processed/darpa_tc
```

Record ids by loader:

| Loader | Record id |
|---|---|
| CICIDS2017 | `cicids2017:<file stem>:<row index>` |
| IoT-23 | `iot23:<capture>:<line number>` |
| DARPA TC | event UUID |

Without reference edges, causal consistency is not defined, and neither is the FRI. The synthetic demo data come with reference edges, which link consecutive stages of each attack campaign.

## Synthetic data

`--dataset synthetic` generates host-event streams with multi-stage attack campaigns and known stage-to-stage edges ([`ttccv/data/synthetic.py`](../ttccv/data/synthetic.py)). It exists to test and demonstrate the code. Results on it are not comparable with results on the datasets above.
