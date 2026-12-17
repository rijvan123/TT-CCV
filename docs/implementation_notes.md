# Implementation notes

This file maps the equations of the paper to the code and lists every choice that the paper leaves open. Values in `configs/config_b.yaml` marked *implementation choice* are such choices; all other values are those of Table 7.

## Notation

A sequence (window) is an ordered list of evidence records e_i = (x_i, t_i, s_i, m_i). Times are in seconds. In the lineage graph, `A[i, j]` is the weight of the edge from the earlier record i to the later record j. In attention, `alpha[i, j]` is the weight that record i (query) places on record j (key).

## Equation-to-code map

| Paper | Code |
|---|---|
| Eq. (1) h_i = W_x phi(x_i) + TE(t_i - t_1) + W_m m_i | `TELE.forward` in `ttccv/model/tele.py`; phi(x_i) = [token embedding, encoded attributes]; m_i = [content check, link check, signature check, min(1, drift/delta), handler present, r_i] |
| Eq. (2) integrity flag g_i | `custody.verify`: SHA-256 over the record content and the stored hash of the preceding record, signature check, and drift within delta |
| Eq. (3) z_i = h_i (1 - lambda_h (1 - g_i)) | `TELE.forward` |
| Eq. (4) A_ij = 1[t_i < t_j] l_ij exp(-lambda_d (t_j - t_i)) | `tele.lineage_graph`; l_ij = 1 when the records share a lineage key (process tree, file, flow, peer or host, depending on the dataset) |
| Eq. (5) u_i, C_ij | `acat.custody_cost` |
| Eq. (6) penalised attention logits | `acat.CustodyAttention` |
| Eq. (7) multi-head output, feed-forward, layer normalisation | `acat.ACATBlock` |
| Eq. (8) message passing | `cfcgn.CFCGN` |
| Eq. (9) Delta_ij, retention, S_c | `cfcgn.intervene` |
| L_causal | `ldfal.causal_loss` |
| Eq. (10) custody posterior | `pccv.CustodyPosterior` |
| Eq. (11) Monte Carlo dropout | `pccv.mc_dropout` |
| Eq. (12) R and the abstention rule | `ldfal.reliability`, `ldfal.decide` |
| Eq. (13) L = rho1 L_CE + rho2 L_adm + gamma L_causal | `TTCCV.losses`, `ldfal.admissibility_loss` |
| Algorithm 1 | `evaluate.infer` |
| Audit record (Table 11) | `audit.AuditLog`, `evaluate.write_audit` |
| Metrics (Table 8) | `ttccv/metrics.py`, `evaluate.score` |
| Statistical protocol (Section 4.6) | `ttccv/stats.py`, `tables.table_s1` |

## Choices not fixed by the paper

### Custody layer
- Signatures are HMAC-SHA-256 under the acquisition key of the simulation. An asymmetric scheme can be substituted in `custody.sign` without other changes.
- Synthetic acquisition: trusted timestamps within +-0.4 delta of the source timestamp, handler identifiers drawn from eight handlers, source-authentication scores r_i ~ Beta(9, 1).
- Violations: 1-3 records per violated window; a hash mismatch alters an attribute value or, with probability 0.5, the source timestamp by at least 10 delta; a broken link deletes non-adjacent records (never the last record of a window); a drift violation sets |t_acq - t| to 1.5-10 delta and re-signs the record; an invalid signature is made with a different key; a missing handler entry blanks the handler field. Types are assigned in equal numbers, and the same share of benign and malicious windows is violated.
- With this generator every injected violation fails at least one deterministic check and no intact record fails one, so the deterministic reference verifier (`cucs_deterministic` in `results.json`) is correct on every sequence by construction.

### Indicators of PCCV (Eq. 10)
- The five indicators are the hash-match rate, and the counts of chain-link breaks, signature failures, drift exceedances and missing handler entries in the window.
- The hash-match rate is binned at 0.90, 0.95 and 0.99, and a rate of exactly 1.0 has its own category. Counts are clipped at 3. Likelihoods are frequency counts with Laplace smoothing (alpha = 1) on the training split.
- PCCV uses the indicators only. It does not use attention weights, so removing ACAT does not change the custody posterior.
- The custody decision is c_hat = 1[P(V=1 | D) >= 0.5] (`evaluate.score`).

### Network
- Number of ACAT blocks: 2.
- phi(x_i): a 32-dimensional embedding of the event token concatenated with the 128-dimensional encoded attributes.
- TE(.): sinusoidal encoding of the offset from the first record, with periods spaced geometrically between 1 ms and 1 day.
- lambda_d is applied to time differences in seconds.
- CFC-GN: a LayerNorm follows each message-passing layer.
- Classification head: mean- and max-pooled CFC-GN states, then Dropout, Linear(512, 256), ReLU, Dropout, Linear(256, 2).
- Dropout 0.1 in ACAT and CFC-GN, 0.2 in the head.

### Edge-intervention test (Eq. 9)
- Candidate edges are edges of the lineage graph. For every record, the k edges from earlier records with the highest attention (last ACAT block, averaged over heads) are tested (`topk_mode: per_target`; `global` tests the k strongest edges of the whole sequence).
- An edge is removed by setting its weight in A to zero. Delta_ij is the L1 distance between the class distributions (temperature 1) with and without the edge.
- `delta_normalization: max` (default) divides Delta by its largest value in the sequence before comparing it with theta; `none` compares the raw Delta, as written in Eq. (9). Removing a single edge usually changes the class distribution by far less than theta = 0.55. Without normalisation, almost no edge is retained, so S_c, the retained paths, temporal consistency and causal consistency are then mostly empty or zero.
- Retained causal paths in the audit record are the longest chains of retained edges (up to three per sequence).

### Uncertainty (Eq. 11)
- The Monte Carlo passes keep dropout active in the classification head only and reuse the cached CFC-GN representation of the sequence, so a pass costs one evaluation of the head. sigma^2 is the variance (1/S normalisation) of the predicted-class probability over the S passes. The interval is formed by the 2.5% and 97.5% quantiles of those probabilities.

### Fusion and abstention (Eq. 12)
- The temperature is fitted on the validation logits with L-BFGS. The Monte Carlo passes use the fitted temperature. The intervention test uses temperature 1.
- tau_R and tau_sigma are the values of Table 7.
- For the static EMBER variant, S_c and the custody posterior are not defined, and R reduces to the classification confidence (the weights of the defined components are renormalised).
- Behaviour to be aware of: with the weights of Configuration B, a sequence whose custody posterior is close to zero has R <= w1 + w2 = 0.70 < tau_R = 0.72, so it is always referred to the examiner. An intact sequence is accepted only when 0.4 max p + 0.3 S_c + 0.3 P(V=1 | D) >= 0.72.

### Training
- AdamW (weight decay 0.01), gradient clipping at norm 1.0.
- Early stopping on the validation cross-entropy; the weights of the best epoch are kept.

### Ablations (Table 12)
- Without TELE: no time encoding, no custody features and no integrity gate. The graph links every earlier record to every later one, unweighted.
- Without ACAT: lambda_c = 0, and the L_adm term is dropped.
- Without CFC-GN: no message passing, and L_causal is dropped. The explanation consists of the top-k attention edges whose attention, divided by the largest attention among them, is at least theta.
- Without PCCV: no Monte Carlo passes (sigma^2 = 0). The custody estimate comes from the integrity flags, with `custody.no_pccv_rule`:
  - `all` (default): intact only if every record passes Eq. (2);
  - `mean`: the mean flag, thresholded at 0.5.
  Neither rule checks handler entries.
- Without LDF-AL: no temperature scaling and no abstention; the decision is the predicted class.

### Evaluation (Table 8)
- Detection metrics are computed before referral, on all test sequences.
- Temporal consistency: the share of ordered pairs of records joined by a path of retained edges whose trusted acquisition timestamps are in the same order (`eval.tcs_pairs: path`; `edge` uses the retained edges only).
- Causal consistency: micro-averaged edge-level F1 between the retained edges and the annotated reference edges, over the sequences that have reference edges.
- Confidence reliability: CR = 100 (1 - ECE) with 15 equal-width bins on the top-label confidence of the calibrated, Monte Carlo-averaged probabilities.
- Robustness: perturbed copies of malicious test sequences, with three perturbations applied together:
  - benign records inserted (up to 5% of the length) from benign training windows;
  - timestamp jitter within +-delta;
  - uniform noise within epsilon on the encoded attributes.
  The perturbed sequence is then acquired again, so inserted records carry valid custody metadata, and a sequence that carried a violation receives one of the same type. Robustness is the share still classified as malicious.
- Execution time: per sequence at batch size 1, starting from the in-memory window. It includes custody verification, input construction, all modules, the intervention test, the Monte Carlo passes and fusion. For the baselines it includes building each method's input (encoded records, rule items or behavioural summary).
- McNemar tests and confusion matrices use the seed-11 models by default. `make_tables.py --basis majority` uses majority votes over seeds instead, and `--basis mean` (confusion matrices only) uses counts averaged over seeds.

### Baselines
- All baselines receive the same pseudonymised windows, splits and labels as TT-CCV, and no custody metadata.
- B1: two-layer BiLSTM over [token embedding, encoded attributes], mean- and max-pooled. Class-balanced cross-entropy, Adam, early stopping on validation loss.
- B2: rule items are event tokens and ordered token pairs (EMBER: quantile-binned static features). A rule is kept when its support among malicious training windows is at least `min_support` and its confidence is at least `min_confidence`; this confidence is the "threshold" of the validation grid. The score of a window is the highest confidence among its matching rules, calibrated by isotonic regression on the validation split.
- B3 and the boosted classifiers use behavioural summaries of each window: token histogram, per-dimension mean, standard deviation, minimum and maximum of the encoded attributes, duration, rate, length and the number of distinct sources and lineage keys. For EMBER they use the standardised static feature vector.
- Grid points are selected by validation macro-F1. Settings of XGBoost, LightGBM and CatBoost are not reported in the paper; `configs/baselines.yaml` uses library defaults with 500 trees.

### Data preparation
- Windows are cut in time order inside each split unit, so no window spans two splits. A window is malicious when it contains an attack record (`label_rule: any`).
- Split units are assigned whole to train, validation or test (group-disjoint). Windows are then sampled to the sizes of Table 5, with balanced classes in every split (`balance: true`).
- Attribute encoding (signed log, standardisation, seeded random projection when there are more than 128 attributes) is fitted on the training split only.
- Logging-noise filter: records whose share of malformed numeric fields, or whose loader-provided noise score, exceeds 0.02 are removed.
