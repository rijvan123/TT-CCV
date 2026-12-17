"""Training of TT-CCV (Eq. 13) with AdamW and early stopping, then fitting of the components
chosen on held-out data: temperature scaling (validation split) and the PCCV likelihoods
(training split)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import __version__, custody
from .config import config_hash
from .data.dataset import SequenceDataset, collate, to_device
from .model import TTCCV, count_parameters
from .model.ldfal import TemperatureScaler
from .model.pccv import CustodyPosterior
from .utils import get_logger, save_json, set_seed

log = get_logger()


def make_loader(ds: SequenceDataset, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=gen)


@torch.no_grad()
def collect_logits(model: TTCCV, ds: SequenceDataset, device, batch_size: int = 64):
    model.eval()
    logits, ys = [], []
    for batch in make_loader(ds, batch_size, False):
        batch = to_device(batch, device)
        out, _ = model(batch)
        logits.append(out.cpu())
        ys.append(batch["y"].cpu())
    return torch.cat(logits), torch.cat(ys)


def train_ttccv(cfg: dict, train_ds: SequenceDataset, val_ds: SequenceDataset, vocab_size: int,
                feature_dim: int, seed: int, out_dir: str | Path, device, ablation: str | None = None,
                static: bool = False) -> dict:
    set_seed(seed)
    tc = cfg["train"]
    model = TTCCV(cfg, vocab_size, feature_dim, static=static, ablation=ablation).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]), weight_decay=float(tc.get("weight_decay", 0.01)))
    train_loader = make_loader(train_ds, int(tc["batch_size"]), True, seed)
    best, best_loss, bad, history = None, float("inf"), 0, []
    for epoch in range(int(tc["max_epochs"])):
        model.train()
        sums = {"total": 0.0, "ce": 0.0, "adm": 0.0, "causal": 0.0}
        for batch in train_loader:
            batch = to_device(batch, device)
            logits, enc = model(batch)
            losses = model.losses(batch, logits, enc)
            opt.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.get("grad_clip", 1.0)))
            opt.step()
            for k in sums:
                sums[k] += losses[k].detach().item() * len(batch["y"])
        val_logits, val_y = collect_logits(model, val_ds, device)
        val_loss = float(torch.nn.functional.cross_entropy(val_logits, val_y))
        val_acc = float((val_logits.argmax(-1) == val_y).float().mean()) * 100
        row = {"epoch": epoch + 1, **{k: v / len(train_ds) for k, v in sums.items()},
               "val_ce": val_loss, "val_acc": val_acc}
        history.append(row)
        log.info("epoch %d  loss %.4f  ce %.4f  adm %.4f  causal %.4f  val_ce %.4f  val_acc %.2f",
                 row["epoch"], row["total"], row["ce"], row["adm"], row["causal"], val_loss, val_acc)
        if val_loss < best_loss - 1e-5:
            best_loss, bad, best = val_loss, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= int(tc["patience"]):
                log.info("early stopping after epoch %d", epoch + 1)
                break
    if best is not None:
        model.load_state_dict(best)

    # temperature scaling on the validation split (LDF-AL); not used when LDF-AL is ablated
    temperature = 1.0
    if ablation != "ldfal":
        val_logits, val_y = collect_logits(model, val_ds, device)
        temperature = TemperatureScaler().fit(val_logits, val_y).temperature

    # PCCV likelihoods from the training split of the custody logs
    pccv_state = None
    if not static and ablation != "pccv":
        cc = cfg["custody"]
        D = np.stack([it["indicators"] for it in train_ds.items])
        intact = np.array([it["intact"] for it in train_ds.items], dtype=bool)
        post = CustodyPosterior(custody.indicator_cardinalities(cc["hash_rate_edges"], int(cc["count_clip"])),
                                float(cc["prior"]), float(cc.get("laplace_alpha", 1.0))).fit(D, intact)
        pccv_state = post.state()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    info = {"version": __version__, "seed": seed, "ablation": ablation, "static": static,
            "vocab_size": vocab_size, "feature_dim": feature_dim, "parameters": count_parameters(model),
            "temperature": temperature, "pccv": pccv_state, "config": cfg, "config_hash": config_hash(cfg),
            "history": history, "epochs_trained": len(history)}
    save_json(info, out_dir / "checkpoint.json")
    log.info("saved %s (%d parameters, T = %.3f)", out_dir, info["parameters"], temperature)
    return info


def load_trained(run_dir: str | Path, device) -> tuple[TTCCV, dict]:
    from .utils import load_json

    run_dir = Path(run_dir)
    info = load_json(run_dir / "checkpoint.json")
    model = TTCCV(info["config"], info["vocab_size"], info["feature_dim"], static=info["static"],
                  ablation=info["ablation"]).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    model.eval()
    return model, info
