"""Builds Tables 9, 10 and 12 and Supplementary Tables S1-S4 from the run folders
``<results>/<dataset>/<method>/seed<k>/`` written by the scripts. Output: Markdown and JSON.
The numbers are whatever the runs produced; nothing is copied from the paper."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import stats

DATASET_ORDER = ["cicids2017", "darpa_tc", "iot23", "ember"]
MAIN = ["b1", "b2", "b3", "ttccv"]
BOOSTED = ["xgboost", "lightgbm", "catboost"]
NAMES = {"b1": "B1 BiLSTM", "b2": "B2 signature rules", "b3": "B3 random forest", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "catboost": "CatBoost", "ttccv": "TT-CCV",
         "ttccv_without_tele": "Without TELE", "ttccv_without_acat": "Without ACAT (ordinary attention)",
         "ttccv_without_cfcgn": "Without CFC-GN", "ttccv_without_pccv": "Without PCCV",
         "ttccv_without_ldfal": "Without LDF-AL"}
ABLATION_ROWS = ["ttccv", "ttccv_without_tele", "ttccv_without_acat", "ttccv_without_cfcgn",
                 "ttccv_without_pccv", "ttccv_without_ldfal"]
TOP_LEVEL = ("robustness", "latency_s", "parameters", "training_time_s")


def collect(root: str | Path) -> dict:
    runs: dict = {}
    for f in sorted(Path(root).glob("*/*/seed*/results.json")):
        ds, method, seed = f.parts[-4], f.parts[-3], int(f.parts[-2][4:])
        r = json.loads(f.read_text(encoding="utf-8"))
        r["_dir"] = str(f.parent)
        runs.setdefault(ds, {}).setdefault(method, {})[seed] = r
    return runs


def value(r: dict, key: str):
    return r.get(key) if key in TOP_LEVEL else r["clean"].get(key)


def summary(runs: dict, ds: str, method: str, key: str):
    seeds = runs.get(ds, {}).get(method, {})
    v = [value(r, key) for _, r in sorted(seeds.items())]
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def fmt(x, nd: int = 2) -> str:
    return "--" if x is None else f"{x:.{nd}f}"


def datasets(runs: dict) -> list[str]:
    main = [d for d in DATASET_ORDER if d in runs]
    return main + sorted(d for d in runs if d not in main and not d.endswith("_random"))


def table9(runs: dict) -> tuple[str, dict]:
    rows = [("Classification accuracy (%)", "accuracy", 2), ("Temporal consistency (%)", "tcs", 2),
            ("Custody compliance (%)", "cucs", 2), ("Causal consistency (%)", "ccs", 2),
            ("Confidence reliability (%)", "cr", 2), ("Execution time (s/sequence)", "latency_s", 4),
            ("Adversarial robustness (%)", "robustness", 2), ("Forensic reliability index (%)", "fri", 2)]
    ds_list = datasets(runs)
    out = {}
    lines = ["| Metric | " + " | ".join(ds_list) + " |", "|---" * (len(ds_list) + 1) + "|"]
    for label, key, nd in rows:
        cells = []
        for ds in ds_list:
            vals = [summary(runs, ds, m, key)[0] for m in MAIN]
            out.setdefault(key, {})[ds] = dict(zip(MAIN, vals))
            cells.append(" / ".join(fmt(v, nd) for v in vals))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    head = "Table 9. Mean over seeds; each cell lists B1 / B2 / B3 / TT-CCV (-- = not defined or not run)."
    return head + "\n\n" + "\n".join(lines), out


def table10(runs: dict) -> tuple[str, dict]:
    lines = ["| Dataset | Method | Precision | Recall | Macro-F1 | FAR | ECE | Abstain |", "|---" * 8 + "|"]
    out = {}
    for ds in datasets(runs):
        for m in MAIN:
            if m not in runs[ds]:
                continue
            cells = []
            for key in ("precision", "recall", "macro_f1", "far"):
                mu, sd = summary(runs, ds, m, key)
                cells.append(f"{fmt(mu)} ± {fmt(sd)}")
                out.setdefault(ds, {}).setdefault(m, {})[key] = (mu, sd)
            ece = summary(runs, ds, m, "ece")[0]
            ab = summary(runs, ds, m, "abstention")[0]
            out[ds][m].update(ece=ece, abstention=ab)
            lines.append(f"| {ds} | {NAMES[m]} | " + " | ".join(cells) + f" | {fmt(ece, 3)} | {fmt(ab)} |")
    return "Table 10. Detection and calibration before referral (%, mean ± SD over seeds).\n\n" + "\n".join(lines), out


def table12(runs: dict) -> tuple[str, dict]:
    blocks, out = [], {}
    for ds in datasets(runs):
        if not any(m.startswith("ttccv_without_") for m in runs[ds]):
            continue
        lines = ["| Configuration | Acc | TCS | CuCS | CCS | CR | FRI | Params (M) | Time (s) |", "|---" * 9 + "|"]
        for m in ABLATION_ROWS:
            if m not in runs[ds]:
                continue
            vals = [summary(runs, ds, m, k)[0] for k in ("accuracy", "tcs", "cucs", "ccs", "cr", "fri")]
            params = summary(runs, ds, m, "parameters")[0]
            lat = summary(runs, ds, m, "latency_s")[0]
            out.setdefault(ds, {})[m] = vals + [params, lat]
            lines.append(f"| {NAMES[m]} | " + " | ".join(fmt(v) for v in vals) +
                         f" | {fmt(None if params is None else params / 1e6)} | {fmt(lat, 3)} |")
        blocks.append(f"Table 12 ({ds}). Ablation, mean over seeds.\n\n" + "\n".join(lines))
    return "\n\n".join(blocks) if blocks else "Table 12: no ablation runs found.", out


def _predictions(r: dict):
    data = np.load(Path(r["_dir"]) / "predictions.npz")
    return data["y"], data["pred"]


def _basis_predictions(runs: dict, ds: str, method: str, basis: str, seed: int):
    seeds = runs[ds][method]
    if basis == "seed":
        return _predictions(seeds[seed])
    preds = [_predictions(r) for _, r in sorted(seeds.items())]
    y = preds[0][0]
    votes = np.mean([p for _, p in preds], axis=0)
    return y, (votes >= 0.5).astype(int)          # majority vote of the seed models


def table_s1(runs: dict, basis: str = "seed", seed: int = 11) -> tuple[str, dict]:
    rows = []
    for ds in datasets(runs):
        if "ttccv" not in runs[ds]:
            continue
        for b in ("b1", "b2", "b3"):
            if b not in runs[ds]:
                continue
            common = sorted(set(runs[ds]["ttccv"]) & set(runs[ds][b]))
            if len(common) < 2:
                continue
            a = [runs[ds]["ttccv"][s]["clean"]["accuracy"] for s in common]
            c = [runs[ds][b][s]["clean"]["accuracy"] for s in common]
            t = stats.paired_t(a, c)
            s_use = seed if seed in common else common[0]
            y, p_t = _basis_predictions(runs, ds, "ttccv", basis, s_use)
            _, p_b = _basis_predictions(runs, ds, b, basis, s_use)
            mc = stats.mcnemar_exact(p_t == y, p_b == y)
            rows.append({"dataset": ds, "baseline": b, **t, "seeds": common, "mcnemar": mc})
    if rows:
        adj_t = stats.holm([r["p"] for r in rows])
        adj_m = stats.holm([r["mcnemar"]["p"] for r in rows])
        for r, at, am in zip(rows, adj_t, adj_m):
            r["p_holm"], r["mcnemar"]["p_holm"] = float(at), float(am)
    lines = ["| Dataset | Comparison | Diff (pts) | 95% CI | t (df) | Holm p | d_z | Only TT-CCV correct | Only baseline correct | McNemar Holm p |",
             "|---" * 10 + "|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | TT-CCV vs {NAMES[r['baseline']]} | {fmt(r['diff'])} | "
                     f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | {fmt(r['t'])} ({r['df']}) | {r['p_holm']:.2e} | "
                     f"{fmt(r['dz'])} | {r['mcnemar']['only_a']} | {r['mcnemar']['only_b']} | {r['mcnemar']['p_holm']:.2e} |")
    basis_text = f"seed-{seed} models" if basis == "seed" else "majority vote of the seed models"
    head = (f"Table S1. Accuracy of TT-CCV against each baseline: paired t-tests over seeds and exact McNemar "
            f"tests on paired test predictions ({basis_text}); Holm correction over all comparisons of each test.")
    return head + "\n\n" + "\n".join(lines), {"rows": rows}


def table_s2(runs: dict, basis: str = "seed", seed: int = 11) -> tuple[str, dict]:
    lines = ["| Dataset | Method | TN | FP | FN | TP |", "|---" * 6 + "|"]
    out = {}
    for ds in datasets(runs):
        for m in MAIN + BOOSTED:
            if m not in runs[ds]:
                continue
            if basis == "mean":
                cm = [int(round(np.mean([r["clean"][k] for r in runs[ds][m].values()]))) for k in ("tn", "fp", "fn", "tp")]
            else:
                s_use = seed if seed in runs[ds][m] else sorted(runs[ds][m])[0]
                y, p = _basis_predictions(runs, ds, m, basis, s_use)
                cm = [int(((p == 0) & (y == 0)).sum()), int(((p == 1) & (y == 0)).sum()),
                      int(((p == 0) & (y == 1)).sum()), int(((p == 1) & (y == 1)).sum())]
            out.setdefault(ds, {})[m] = cm
            lines.append(f"| {ds} | {NAMES[m]} | " + " | ".join(str(v) for v in cm) + " |")
    basis_text = {"seed": f"seed-{seed} model", "majority": "majority vote of the seed models",
                  "mean": "mean over seeds, rounded"}[basis]
    return f"Table S2. Confusion matrices before referral ({basis_text}).\n\n" + "\n".join(lines), out


def table_s3(runs: dict) -> tuple[str, dict]:
    lines = ["| Dataset | Method | Random split | Group-disjoint split | Drop (pts) |", "|---" * 5 + "|"]
    out = {}
    for ds in datasets(runs):
        rnd = ds + "_random"
        if rnd not in runs:
            continue
        for m in MAIN + BOOSTED:
            if m in runs[ds] and m in runs[rnd]:
                a_r = summary(runs, rnd, m, "accuracy")[0]
                a_g = summary(runs, ds, m, "accuracy")[0]
                out.setdefault(ds, {})[m] = (a_r, a_g)
                lines.append(f"| {ds} | {NAMES[m]} | {fmt(a_r)} | {fmt(a_g)} | {fmt(a_r - a_g)} |")
    return "Table S3. Accuracy (%) with random and group-disjoint splits (mean over seeds).\n\n" + "\n".join(lines), out


def table_s4(runs: dict) -> tuple[str, dict]:
    ds_list = datasets(runs)
    out = {}
    lines = ["| Method | " + " | ".join(f"{d} clean | {d} perturbed" for d in ds_list) + " |",
             "|---" * (2 * len(ds_list) + 1) + "|"]
    for m in BOOSTED + ["ttccv"]:
        if not any(m in runs[d] for d in ds_list):
            continue
        cells = []
        for d in ds_list:
            mu, sd = summary(runs, d, m, "accuracy")
            rob = summary(runs, d, m, "robustness")[0]
            out.setdefault(d, {})[m] = (mu, sd, rob)
            cells.append(f"{fmt(mu)} ± {fmt(sd)} | {fmt(rob)}")
        lines.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    return "Table S4. Additional classifiers: clean accuracy (mean ± SD) and accuracy under perturbation (%).\n\n" + \
        "\n".join(lines), out


def build_all(root: str | Path, out_dir: str | Path, basis: str = "seed", seed: int = 11) -> dict:
    runs = collect(root)
    parts, data = [], {}
    for name, fn in (("table9", table9), ("table10", table10), ("table12", table12),
                     ("table_s1", lambda r: table_s1(r, basis, seed)), ("table_s2", lambda r: table_s2(r, basis, seed)),
                     ("table_s3", table_s3), ("table_s4", table_s4)):
        text, values = fn(runs)
        parts.append(text)
        data[name] = values
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    (out_dir / "tables.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return data
