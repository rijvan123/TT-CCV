"""The full TT-CCV network and the module ablations of Section 5.3 (Table 12)."""
from __future__ import annotations

import torch
from torch import nn

from .acat import ACAT
from .cfcgn import CFCGN
from .ldfal import admissibility_loss, causal_loss
from .tele import TELE

ABLATIONS = (None, "tele", "acat", "cfcgn", "pccv", "ldfal")


class Head(nn.Module):
    """Classification head over the pooled graph representation. Its two dropout layers are
    the ones kept active for the Monte Carlo passes of PCCV."""

    def __init__(self, d_in: int, hidden: int, dropout: float = 0.2, n_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


class TTCCV(nn.Module):
    def __init__(self, cfg: dict, vocab_size: int, feature_dim: int = 128, static: bool = False,
                 ablation: str | None = None):
        super().__init__()
        if ablation not in ABLATIONS:
            raise ValueError(f"ablation must be one of {ABLATIONS}")
        m = cfg["model"]
        self.cfg, self.static, self.ablation = cfg, static, ablation
        d, hidden = int(m["embed_dim"]), int(m["hidden_dim"])
        self.tele = TELE(vocab_size, feature_dim, d, int(m.get("token_dim", 32)), 6, float(m["lambda_h"]),
                         float(m["lambda_d"]), tuple(m.get("time_periods", [1e-3, 86400.0])),
                         enabled=ablation != "tele", static=static)
        self.acat = ACAT(d, hidden, int(m["n_heads"]), int(m["head_dim"]), int(m.get("acat_layers", 2)),
                         float(m["lambda_c"]), tuple(m["cost_weights"]), float(m.get("dropout", 0.1)),
                         penalty=ablation != "acat" and not static)
        self.use_graph = ablation != "cfcgn"
        node_dim = d
        if self.use_graph:
            self.cfcgn = CFCGN(d, hidden, int(m["graph_layers"]), float(m.get("dropout", 0.1)),
                               bool(m.get("graph_layer_norm", True)))
            node_dim = hidden
        self.head = Head(2 * node_dim, hidden, float(m.get("head_dropout", 0.2)))

    # ------------------------------------------------------------------ building blocks
    @staticmethod
    def pool(nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).float()
        mean = (nodes * m).sum(1) / m.sum(1).clamp(min=1.0)
        mx = nodes.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        mx = torch.nan_to_num(mx, neginf=0.0)
        return torch.cat([mean, mx], dim=-1)

    def encode(self, batch: dict) -> dict:
        """Algorithm 1, lines 1-7: TELE, lineage graph, ACAT and CFC-GN."""
        z, A = self.tele(batch)
        H, atts, C = self.acat(z, batch)
        nodes = self.cfcgn(H, A, batch["mask"]) if self.use_graph else H
        return {"z": z, "A": A, "H": H, "atts": atts, "C": C, "pooled": self.pool(nodes, batch["mask"])}

    def forward(self, batch: dict):
        enc = self.encode(batch)
        return self.head(enc["pooled"]), enc

    def losses(self, batch: dict, logits: torch.Tensor, enc: dict) -> dict:
        """Eq. (13): L = rho1 L_CE + rho2 L_adm + gamma L_causal."""
        lc = self.cfg["loss"]
        ce = nn.functional.cross_entropy(logits, batch["y"])
        mask = batch["mask"]
        use_adm = not self.static and self.ablation != "acat"
        use_causal = not self.static and self.use_graph
        adm = admissibility_loss(enc["atts"], enc["C"], mask) if use_adm else logits.new_zeros(())
        cau = causal_loss(enc["atts"], batch["dt"], mask) if use_causal else logits.new_zeros(())
        total = float(lc["rho1"]) * ce + float(lc["rho2"]) * adm + float(self.cfg["model"]["gamma"]) * cau
        return {"total": total, "ce": ce, "adm": adm, "causal": cau}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
