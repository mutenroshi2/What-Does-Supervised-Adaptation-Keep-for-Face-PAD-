"""Trainable heads on top of frozen features.

Architectures match the BIOSIG paper:
    linear  d -> 256 -> 1   (no activation)
    mlp1    d -> 256 -> 1   (ReLU)
    mlp2    d -> 512 -> 256 -> 1   (ReLU)
The penultimate activation is the representation that gets probed.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ARCHS = {"linear": ((256,), False), "mlp1": ((256,), True), "mlp2": ((512, 256), True)}
OBJECTIVES = ("detect", "random", "task", "multi")


@dataclass
class TrainConfig:
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 256
    device: str = None

    @property
    def dev(self):
        return self.device or ("cuda" if torch.cuda.is_available() else "cpu")


class Head(nn.Module):
    def __init__(self, dim, widths=(512, 256), act=True, n_aux=0):
        super().__init__()
        layers, d = [], dim
        for w in widths:
            layers.append(nn.Linear(d, w))
            if act:
                layers.append(nn.ReLU())
            d = w
        self.body = nn.Sequential(*layers)
        self.det = nn.Linear(d, 1)
        self.aux = nn.Linear(d, n_aux) if n_aux else None

    def forward(self, x):
        h = self.body(x)
        aux = self.aux(h) if self.aux is not None else None
        return self.det(h).squeeze(-1), aux, h


def untrained(dim, arch, seed, cfg):
    widths, act = ARCHS[arch] if isinstance(arch, str) else arch
    torch.manual_seed(seed)
    return Head(dim, widths, act).to(cfg.dev)


def train_head(X, y, arch, seed, cfg, objective="detect", aux=None):
    """Train a head.

    objective  detect  BCE on y (bona fide vs attack)
               random  BCE on a permutation of y (control: fitting without signal)
               task    CE on aux labels only (attacks with a defined task label)
               multi   detect + task, jointly
    aux        int array, task class per row, -1 where undefined
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    widths, act = ARCHS[arch] if isinstance(arch, str) else arch
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    yy = y.astype(np.float32)
    if objective == "random":
        yy = rng.permutation(yy)
    aa = np.full(len(y), -1, np.int64) if aux is None else aux.astype(np.int64)
    n_aux = int(aa.max()) + 1 if objective in ("task", "multi") else 0
    if objective in ("task", "multi") and n_aux < 2:
        raise ValueError("task/multi objectives need at least 2 task classes")
    keep = np.where(aa >= 0)[0] if objective == "task" else np.arange(len(y))

    m = Head(X.shape[1], widths, act, n_aux).to(cfg.dev)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss(ignore_index=-1)
    ds = TensorDataset(torch.tensor(X[keep]), torch.tensor(yy[keep]), torch.tensor(aa[keep]))
    gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=cfg.batch, shuffle=True, generator=gen,
                    drop_last=len(keep) > cfg.batch)
    for _ in range(cfg.epochs):
        m.train()
        for xb, yb, ab in dl:
            xb, yb, ab = xb.to(cfg.dev), yb.to(cfg.dev), ab.to(cfg.dev)
            logit, aux_logit, _ = m(xb)
            if objective == "task":
                loss = ce(aux_logit, ab)
            else:
                loss = bce(logit, yb)
                if objective == "multi" and (ab >= 0).any():
                    loss = loss + ce(aux_logit, ab)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


def embed(m, X, cfg, batch=4096):
    """Return (penultimate activations, detection logits)."""
    m.eval()
    hs, ls = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logit, _, h = m(torch.tensor(X[i:i + batch]).to(cfg.dev))
            hs.append(h.cpu().numpy())
            ls.append(logit.cpu().numpy())
    return np.concatenate(hs).astype(np.float32), np.concatenate(ls)
