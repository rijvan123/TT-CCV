# TT-CCV

**Temporal Transformer Framework for Forensic Malware Analysis with Probabilistic Chain-of-Custody Verification**

This repository holds the source code of TT-CCV, the baseline implementations, the sequence-construction scripts and the generator of synthetic custody metadata and injected violations that accompany the paper

> N. Nigam, R. Beg, G. Patidar, A. Sahu, C. Devkar, M. S. Khan, P. Saurabh, A. Kumar.
> *Temporal Transformer Framework for Forensic Malware Analysis with Probabilistic Chain-of-Custody Verification.*

TT-CCV classifies ordered sequences of evidence records (host audit events, network flows or static file features) and returns, for every sequence, a class, a reliability score with its uncertainty, an abstention flag, retained causal paths as an explanation, and an entry in a hash-chained audit log. Chain-of-custody integrity is part of the learning process: records that fail integrity checks are down-weighted, attention is penalised by custody-violation costs, and a Bayesian verifier estimates whether the custody chain of a sequence is intact.

TT-CCV is a decision-support tool. It reports *technical* integrity and provenance. Whether evidence is legally admissible is decided by a court, not by this software.

## Modules

| Module | Purpose | Paper | Code |
|---|---|---|---|
| TELE: Temporal Evidence Lineage Encoder | record embedding, time encoding, integrity gate, temporal lineage graph | Eqs. (1)-(4) | [`ttccv/model/tele.py`](ttccv/model/tele.py), integrity checks in [`ttccv/custody.py`](ttccv/custody.py) |
| ACAT: Admissibility-Constrained Attention Transformer | multi-head attention with an additive custody-violation penalty | Eqs. (5)-(7) | [`ttccv/model/acat.py`](ttccv/model/acat.py) |
| CFC-GN: Causal Forensic Consistency Graph Network | message passing on forward-in-time lineage edges; edge-intervention test; causal score | Eqs. (8)-(9) | [`ttccv/model/cfcgn.py`](ttccv/model/cfcgn.py) |
| PCCV: Probabilistic Chain-of-Custody Verifier | naive-Bayes custody posterior; Monte Carlo dropout uncertainty | Eqs. (10)-(11) | [`ttccv/model/pccv.py`](ttccv/model/pccv.py) |
| LDF-AL: Legal-Aware Decision Fusion and Audit Layer | temperature scaling, reliability fusion, abstention, joint loss, audit log | Eqs. (12)-(13), Algorithm 1 | [`ttccv/model/ldfal.py`](ttccv/model/ldfal.py), [`ttccv/evaluate.py`](ttccv/evaluate.py), [`ttccv/audit.py`](ttccv/audit.py) |

The equation-to-code map and every implementation choice that the paper does not fix are listed in [docs/implementation_notes.md](docs/implementation_notes.md).

## Repository layout

```
ttccv/                 Python package
  custody.py           acquisition, verification (Eq. 2), indicators, violation generator
  privacy.py           keyed pseudonymisation and abstraction of paths and ports (Table 4)
  data/                dataset loaders, sequence construction, splits, on-disk format, PyTorch dataset
  model/               TELE, ACAT, CFC-GN, PCCV, LDF-AL and the full network with its ablations
  baselines/           B1 BiLSTM, B2 signature rules, B3 random forest, XGBoost/LightGBM/CatBoost
  train.py evaluate.py training, inference (Algorithm 1) and evaluation
  metrics.py stats.py  metrics of Table 8; statistical protocol (paired t-tests, Holm, McNemar)
  adversarial.py       grey-box perturbations (Section 4.5)
  audit.py             append-only, hash-chained audit log with examiner actions
  tables.py            Tables 9, 10, 12 and S1-S4 from the run folders
configs/               Configuration B (main), Configuration A (sensitivity), datasets, baselines, demo
scripts/               command-line entry points (see below)
tests/                 unit and end-to-end tests (pytest)
docs/                  implementation notes, data preparation, GitHub/Zenodo release steps
data/  results/        empty; prepared data and results are written here and are not tracked by git
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/rijvan123/TT-CCV.git
cd TT-CCV
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install xgboost lightgbm catboost   # optional: the additional classifiers of Table S4
```

`requirements-paper.txt` pins the versions named in the paper (Python 3.10.13, PyTorch 2.2.2, scikit-learn 1.4.2). A CUDA build of PyTorch is used automatically when available (`--device auto`).

## Quick start: synthetic demo

```bash
python scripts/demo.py
```

The demo generates synthetic host-event streams with multi-stage attack campaigns whose stage-to-stage dependencies are known, adds synthetic custody metadata with injected violations, trains TT-CCV and the baselines for two seeds, runs the module ablation for one seed, writes all tables to `results/demo/tables/tables.md`, walks one sequence through every module (`case_study.json`) and verifies the audit log. It runs on a CPU in well under an hour (most of it in the module ablation; add `--skip-ablation` for a shorter run).

The synthetic data only exercise the code. Numbers obtained on them say nothing about the results reported in the paper, which were obtained on the public datasets below.

## Data

| Dataset | Input used | Split unit | Loader |
|---|---|---|---|
| CICIDS2017 | labelled CICFlowMeter flows with flow identifiers and timestamps | source host and capture day | [`cicids2017.py`](ttccv/data/cicids2017.py) |
| DARPA Transparent Computing Engagement 3 | host audit records (CDM18 JSON) and the ground-truth report | host and attack scenario | [`darpa_tc.py`](ttccv/data/darpa_tc.py) |
| IoT-23 | labelled Zeek connection logs | capture scenario | [`iot23.py`](ttccv/data/iot23.py) |
| EMBER 2018 (feature version 2) | vectorised static PE features | official temporal split | [`ember.py`](ttccv/data/ember.py) |

The datasets are not redistributed here. Download them from their providers and follow [docs/data.md](docs/data.md). None of the datasets carries chain-of-custody metadata, so `prepare_data.py` generates it synthetically: SHA-256 hash chains, acquisition signatures, trusted timestamps, handler entries and source-authentication scores, with five violation types (hash mismatch, broken chain link, invalid signature, timestamp drift beyond the tolerance, missing handler entry) injected at known positions and independently of the class label.

## Running the experiments

```bash
# 1. sequence construction: windows, group-disjoint splits, encoding, custody metadata
python scripts/prepare_data.py --dataset cicids2017 --out data/processed/cicids2017
python scripts/prepare_data.py --dataset darpa_tc   --out data/processed/darpa_tc
python scripts/prepare_data.py --dataset iot23      --out data/processed/iot23
python scripts/prepare_data.py --dataset ember      --out data/processed/ember

# 2. TT-CCV, baselines, ablation (on DARPA) and tables for all seeds of Configuration B
python scripts/run_experiments.py --data data/processed/cicids2017 data/processed/darpa_tc \
    data/processed/iot23 data/processed/ember --ablation-on darpa_tc

# single runs
python scripts/run_ttccv.py --data data/processed/darpa_tc --seed 11 --audit
python scripts/run_ttccv.py --data data/processed/darpa_tc --ablation pccv --seed 11
python scripts/run_baselines.py --data data/processed/iot23 --methods b1 b2 b3

# Table S3: random (leakage-prone) splits for comparison with the group-disjoint splits
python scripts/prepare_data.py --dataset cicids2017 --split-mode random --out data/processed/cicids2017_random
python scripts/run_experiments.py --data data/processed/cicids2017_random --ablation-on

# Configuration A (sensitivity analysis on DARPA with 300-event sequences)
python scripts/prepare_data.py --dataset darpa_tc --window 300 300 --out data/processed/darpa_tc_w300
python scripts/run_ttccv.py --data data/processed/darpa_tc_w300 --config configs/config_a.yaml

# tables and case study
python scripts/make_tables.py --results results
python scripts/case_study.py --run results/darpa_tc/ttccv/seed11 --data data/processed/darpa_tc
```

Any configuration value can be overridden on the command line, for example `--set model.top_k=12 custody.mc_passes=200`.

### Outputs

Every run writes to `results/<data folder>/<method>/seed<k>/`:

- `results.json`: accuracy, precision, recall, macro-F1, false-alarm rate, ECE and confidence reliability, abstention rate, temporal consistency, custody compliance, causal consistency, FRI, robustness, latency, parameter count, training time;
- `predictions.npz`: test labels and predictions (used for the McNemar tests and confusion matrices);
- `model.pt` and `checkpoint.json` (TT-CCV): weights, configuration, temperature and PCCV likelihoods;
- `audit_log.jsonl` (with `--audit`): one hash-chained, signed entry per decision.

`make_tables.py` collects all runs into `results/tables/tables.md` and `tables.json`.

## Privacy and data handling

- Host names, user accounts, IP addresses and lineage identifiers are replaced by keyed HMAC-SHA-256 pseudonyms before embedding; ports are reduced to service classes and file paths to location and type classes ([`ttccv/privacy.py`](ttccv/privacy.py)). These steps limit exposure; they are not a formal privacy guarantee.
- Set the pseudonymisation key with the environment variable `TTCCV_PSEUDONYM_KEY`. Keep it private and never commit it. Without it, a random key is used for the run and discarded.
- The model sees time offsets within a sequence only; absolute timestamps stay in the custody layer.
- Audit entries hold SHA-256 digests and audit metadata, never raw evidence content.
- `custody_keys.json` in a prepared data folder holds the keys of the *synthetic* acquisition simulation. They protect nothing real, but prepared data folders contain derived data from the source datasets and should not be committed (`.gitignore` excludes `data/` and `results/`).

## Tests

```bash
pip install pytest
python -m pytest
```

The tests cover the custody checks and every violation type, the module equations, the metrics and statistics, the audit chain and tamper detection, all four dataset loaders (on small synthetic files in their formats) and an end-to-end run.

## Citation

If you use this code, please cite the paper and the archived software release (see [CITATION.cff](CITATION.cff); the DOI is added when the release is archived on Zenodo).

## Contact

Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India. E-mail: [rijvan.b@srmap.edu.in](mailto:rijvan.b@srmap.edu.in)

Questions and bug reports are also welcome as [GitHub issues](https://github.com/rijvan123/TT-CCV/issues).

## License

MIT; see [LICENSE](LICENSE). The datasets keep their own licences and terms of use.
