"""B1: two-layer BiLSTM with a classification head and a class-balanced loss (Table 6).
Input: the ordered records of a window (event token and encoded attributes); for EMBER the
feature groups in fixed schema order. No custody metadata and no time encoding."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..data.dataset import SequenceDataset, to_device
from ..train import make_loader
from ..utils import get_logger, set_seed

log = get_logger()


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, feature_dim: int, width: int = 128, dropout: float = 0.3, token_dim: int = 32):
        super().__init__()
        self.token = nn.Embedding(vocab_size, token_dim, padding_idx=0)
        self.inp = nn.Linear(token_dim + feature_dim, width)
        self.lstm = nn.LSTM(width, width, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * width, 2)

    def forward(self, batch: dict) -> torch.Tensor:
        mask = batch["mask"]
        x = torch.relu(self.inp(torch.cat([self.token(batch["tokens"]), batch["feats"]], -1)))
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        m = mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = torch.nan_to_num(h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values, neginf=0.0)
        return self.out(self.drop(torch.cat([mean, mx], -1)))


@torch.no_grad()
def predict_proba(model: nn.Module, ds: SequenceDataset, device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    probs = []
    for batch in make_loader(ds, batch_size, False):
        batch = to_device(batch, device)
        probs.append(torch.softmax(model(batch), -1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def train_bilstm(train_ds: SequenceDataset, val_ds: SequenceDataset, vocab_size: int, feature_dim: int,
                 params: dict, seed: int, device, max_epochs: int = 50, patience: int = 7,
                 batch_size: int = 32) -> tuple[nn.Module, float]:
    set_seed(seed)
    model = BiLSTMClassifier(vocab_size, feature_dim, int(params["width"]), float(params["dropout"])).to(device)
    y = np.array([it["y"] for it in train_ds.items])
    counts = np.bincount(y, minlength=2).astype(float)
    weights = torch.tensor(len(y) / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=float(params["lr"]))
    best, best_loss, bad = None, float("inf"), 0
    yv = torch.tensor([it["y"] for it in val_ds.items])
    for epoch in range(max_epochs):
        model.train()
        for batch in make_loader(train_ds, batch_size, True, seed + epoch):
            batch = to_device(batch, device)
            loss = loss_fn(model(batch), batch["y"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p = torch.tensor(predict_proba(model, val_ds, device)).clamp(1e-6, 1 - 1e-6)
        val_loss = float(nn.functional.binary_cross_entropy(p, yv.float()))
        if val_loss < best_loss - 1e-5:
            best_loss, bad, best = val_loss, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    return model, best_loss
