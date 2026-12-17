"""Inference (Algorithm 1) and evaluation of a trained TT-CCV run (Tables 8-12)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .adversarial import perturbed_set
from .audit import AuditLog, model_digest, sequence_digest
from .data.dataset import SequenceDataset, collate, to_device
from .model.cfcgn import attention_explanation, intervene
from .model.ldfal import ABSTAIN, decide, reliability
from .model.pccv import CustodyPosterior, mc_dropout
from .train import make_loader
from .utils import get_logger, save_json

log = get_logger()


def longest_paths(edges: list[tuple[int, int]], max_paths: int = 3) -> list[list[int]]:
    """Longest chains of retained edges (the 'retained causal paths' of the audit record)."""
    succ: dict[int, list[int]] = {}
    for a, b in edges:
        succ.setdefault(a, []).append(b)
    memo: dict[int, list[int]] = {}

    def best_from(v: int, depth: int = 0) -> list[int]:
        if v in memo:
            return memo[v]
        if depth > 500:
            return [v]
        path = [v]
        for w in succ.get(v, []):
            cand = [v] + best_from(w, depth + 1)
            if len(cand) > len(path):
                path = cand
        memo[v] = path
        return path

    starts = set(succ) - {b for _, b in edges}
    paths = sorted((best_from(s) for s in starts), key=len, reverse=True)
    return [p for p in paths if len(p) > 1][:max_paths]


def integrity_rule(g: torch.Tensor, mask: torch.Tensor, rule: str = "all") -> np.ndarray:
    """Custody estimate used when PCCV is removed (Table 12, 'Without PCCV').

    ``all``  - 1 when every record passes the integrity check of Eq. (2), else 0;
    ``mean`` - the mean integrity flag of the records (thresholded at 0.5 for the decision).
    Neither rule uses the prior or the indicator likelihoods of Eq. (10); the handler-entry
    check is not part of Eq. (2), so missing-handler violations are not seen by either rule."""
    g = g.masked_fill(~mask, 1.0)
    if rule == "all":
        return g.min(-1).values.cpu().numpy()
    if rule == "mean":
        return ((g * mask).sum(-1) / mask.sum(-1).clamp(min=1)).cpu().numpy()
    raise ValueError(f"unknown no_pccv_rule {rule}")


@torch.no_grad()
def infer(model, info: dict, ds: SequenceDataset, device, batch_size: int = 32, explain: bool = True,
          audit: AuditLog | None = None) -> dict:
    """Run Algorithm 1 on every sequence of ``ds``."""
    cfg = info["config"]
    m, cc, fc = cfg["model"], cfg["custody"], cfg["fusion"]
    ablation, static, T = info["ablation"], info["static"], float(info["temperature"])
    post = CustodyPosterior.from_state(info["pccv"]) if info.get("pccv") else None
    passes = 1 if ablation == "pccv" else int(cc["mc_passes"])
    model.eval()
    out = {k: [] for k in ("p_bar", "var", "lo", "hi", "p_v", "s_c", "edges", "y", "intact", "det_violated")}
    for batch in make_loader(ds, batch_size, False):
        batch = to_device(batch, device)
        logits, enc = model(batch)
        if passes > 1:
            mc = mc_dropout(model.head, enc["pooled"], passes, T)
            p_bar, var, lo, hi = mc["p_bar"], mc["var"], mc["lo"], mc["hi"]
        else:   # no Monte Carlo passes when PCCV is ablated
            p_bar = torch.softmax(logits / T, -1)
            var = torch.zeros(len(p_bar), device=p_bar.device)
            lo = hi = p_bar.max(-1).values
        if static:
            p_v = [None] * len(p_bar)
        elif post is not None:
            p_v = post.posterior(batch["indicators"].cpu().numpy()).tolist()
        else:   # PCCV ablated: custody decision from the integrity flags g_i of Eq. (2)
            p_v = integrity_rule(batch["g"], batch["mask"], cc.get("no_pccv_rule", "all")).tolist()
        mask = batch["mask"]
        for b in range(len(p_bar)):
            n = int(mask[b].sum())
            edges, s_c = [], None
            if explain and not static:
                att = enc["atts"][-1][b, :, :n, :n].mean(0)
                A = enc["A"][b, :n, :n]
                if model.use_graph:
                    res = intervene(model, enc["H"][b, :n], A, mask[b, :n], att, int(m["top_k"]), float(m["theta"]),
                                    m.get("topk_mode", "per_target"), m.get("delta_normalization", "max"))
                else:
                    res = attention_explanation(A, att, int(m["top_k"]), float(m["theta"]), m.get("topk_mode", "per_target"))
                if len(res["edges"]):
                    kept = res["edges"][res["retained"]].cpu().numpy()
                    edges = [(int(i), int(j)) for i, j in kept]
                s_c = 0.0 if res["s_c"] is None else res["s_c"]
            out["edges"].append(edges)
            out["s_c"].append(s_c)
        out["p_bar"].append(p_bar.cpu().numpy())
        out["var"].append(var.cpu().numpy())
        out["lo"].append(lo.cpu().numpy())
        out["hi"].append(hi.cpu().numpy())
        out["p_v"].extend(p_v)
        out["y"].append(batch["y"].cpu().numpy())
        out["intact"].append(batch["intact"].cpu().numpy())
        out["det_violated"].append(batch["det_violated"].cpu().numpy())
    for k in ("p_bar", "var", "lo", "hi", "y", "intact", "det_violated"):
        out[k] = np.concatenate(out[k])
    conf = out["p_bar"].max(-1)
    if ablation == "ldfal":
        out["pred"] = out["p_bar"].argmax(-1)
        out["decision"], out["abstain"], out["R"] = out["pred"].copy(), np.zeros(len(conf), bool), None
    else:
        s_c = None if static or not explain else np.array(out["s_c"], dtype=float)
        p_v = None if static else np.array(out["p_v"], dtype=float)
        out["R"] = reliability(conf, s_c, p_v, tuple(fc["weights"]))
        out["pred"], out["decision"], out["abstain"] = decide(out["p_bar"], out["var"], out["R"],
                                                               float(fc["tau_r"]), float(fc["tau_sigma"]))
    if audit is not None:
        write_audit(audit, model, info, ds, out)
    return out


def write_audit(audit: AuditLog, model, info: dict, ds: SequenceDataset, out: dict, limit: int | None = None) -> None:
    mhash = model_digest(model.state_dict())
    for k, w in enumerate(ds.windows[:limit]):
        paths = [[w.record_id[i].decode() for i in p] for p in longest_paths(out["edges"][k])]
        audit.record_decision(
            sequence_id=w.seq_id, input_hash=sequence_digest(w), model_version=f"TT-CCV {info['version']}",
            model_hash=mhash, config_hash=info["config_hash"],
            decision="ABSTAIN" if out["decision"][k] == ABSTAIN else ("malicious" if out["decision"][k] == 1 else "benign"),
            reliability=None if out["R"] is None else float(out["R"][k]), variance=float(out["var"][k]),
            custody_posterior=None if out["p_v"][k] is None else float(out["p_v"][k]),
            interval=(float(out["lo"][k]), float(out["hi"][k])),
            classification_confidence=float(out["p_bar"][k].max()),
            causal_score=out["s_c"][k], retained_paths=paths, abstained=bool(out["abstain"][k]))


def score(ds: SequenceDataset, out: dict, cfg: dict, static: bool) -> dict:
    """All metrics of Table 8 for one evaluated split."""
    y = out["y"]
    res = metrics.detection(y, out["pred"])
    e = metrics.ece(out["p_bar"], y, int(cfg["eval"].get("ece_bins", 15)))
    res.update(ece=e, cr=100 * (1 - e), abstention=100 * float(np.mean(out["abstain"])))
    if static:
        res.update(tcs=None, cucs=None, ccs=None, fri=None)
        return res
    tcs, n_pairs = metrics.temporal_consistency(out["edges"], [w.t_acq for w in ds.windows],
                                                cfg["eval"].get("tcs_pairs", "path"))
    pred_intact = np.array(out["p_v"], dtype=float) >= 0.5
    cucs = metrics.custody_compliance(pred_intact, out["intact"].astype(bool))
    retained = [{(w.record_id[i], w.record_id[j]) for i, j in edges} for w, edges in zip(ds.windows, out["edges"])]
    reference = [{(bytes(a), bytes(b)) for a, b in w.ref_edges} for w in ds.windows]
    ccs, ccs_counts = metrics.causal_consistency(retained, reference)
    res.update(tcs=tcs, tcs_pairs=n_pairs, cucs=cucs, ccs=ccs, ccs_counts=ccs_counts,
               cucs_deterministic=metrics.custody_compliance(out["det_violated"] == 0, out["intact"].astype(bool)),
               mean_causal_score=float(np.mean(out["s_c"])), mean_custody_posterior=float(np.mean(out["p_v"])))
    res["fri"] = metrics.fri(res["accuracy"], tcs, cucs, ccs, res["cr"])
    return res


def measure_latency(model, info: dict, ds: SequenceDataset, device, n: int = 200,
                    audit: AuditLog | None = None) -> dict:
    """Wall-clock time per sequence at batch size 1, end to end: custody verification of the
    raw window, all modules, the edge-intervention test, the Monte Carlo passes, fusion and the
    audit entry."""
    idx = list(range(min(n, len(ds))))
    times = []
    for k in idx:
        w = ds.windows[k]
        start = time.perf_counter()
        item = ds.build(w)
        single = SequenceDataset.__new__(SequenceDataset)
        single.__dict__.update(ds.__dict__)
        single.windows, single.items = [w], [item]
        infer(model, info, single, device, batch_size=1, audit=audit)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return {"latency_s": float(np.mean(times)), "latency_sd": float(np.std(times)), "n": len(times),
            "throughput_per_s": float(1.0 / np.mean(times))}


def evaluate_run(model, info: dict, data: dict, device, out_dir: str | Path, adversarial: bool = True,
                 latency: bool = True, audit_path: str | Path | None = None, seed: int = 0) -> dict:
    """Evaluate on the test split (clean), on the perturbed malicious sequences and for latency."""
    cfg = info["config"]
    static = info["static"]
    out_dir = Path(out_dir)
    test_ds, train_ds = data["test"], data["train"]
    audit = AuditLog(audit_path) if audit_path else None
    log.info("evaluating %d test sequences", len(test_ds))
    out = infer(model, info, test_ds, device, audit=audit)
    result = {"method": "ttccv" if info["ablation"] is None else f"ttccv_without_{info['ablation']}",
              "seed": info["seed"], "parameters": info["parameters"], "clean": score(test_ds, out, cfg, static)}
    if adversarial:
        ac = cfg.get("adversarial", {})
        rng = np.random.default_rng(seed + 101)
        pert = perturbed_set(test_ds.windows, train_ds.windows, int(ac.get("n_sequences", 2000)), rng,
                             test_ds.keys, test_ds.delta, ac, static)
        pds = SequenceDataset(pert, test_ds.keys, test_ds.delta, test_ds.hash_edges, test_ds.count_clip, static)
        pout = infer(model, info, pds, device, explain=False)
        result["robustness"] = 100.0 * float(np.mean(pout["pred"] == 1))
        result["robustness_n"] = len(pert)
    if latency:
        result.update(measure_latency(model, info, test_ds, device, int(cfg["eval"].get("latency_samples", 200))))
    np.savez(out_dir / "predictions.npz", y=out["y"], pred=out["pred"], p1=out["p_bar"][:, 1],
             decision=out["decision"], abstain=out["abstain"], intact=out["intact"],
             p_v=np.array([np.nan if v is None else v for v in out["p_v"]], dtype=float),
             s_c=np.array([np.nan if v is None else v for v in out["s_c"]], dtype=float),
             var=out["var"], R=np.full(len(out["y"]), np.nan) if out["R"] is None else out["R"])
    save_json(result, out_dir / "results.json")
    return result
