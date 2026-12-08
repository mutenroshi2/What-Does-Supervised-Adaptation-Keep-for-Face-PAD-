#!/usr/bin/env python3
"""
unseen_type_generalization.py — does retaining attack-type information actually
BUY unseen-attack generalization?

The supervision ablation showed multi-task training (PAD + attack type) retains
attack-type information almost fully (.890 vs .276 for binary PAD) at a PAD cost of
.005. That is a representational result. This asks the question a practitioner cares
about: does that retained information improve detection of an attack type never seen
during training?

Protocol — leave-one-attack-type-out:
  for each attack type T:
    train on genuine + all attack types EXCEPT T   (subject-disjoint)
      pad-sup   : binary bona fide vs attack
      multi-sup : binary PAD + multi-class attack-type over the SEEN types
    test on held-out-subject genuine + attacks of type T (never seen)
    report PAD AUC on the unseen type

If multi-sup > pad-sup on unseen types, the finding becomes a recommendation:
supervise attack type as an auxiliary task; it costs almost nothing on seen data and
improves generalization to new attacks.

    python unseen_type_generalization.py --features feats.npz --seeds 5
"""

import argparse
import logging

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("unseen")

CANONICAL = {
    "oulu_print": "print", "casia_print": "print", "msu_print": "print",
    "replay_print": "print", "rmobile_print": "print", "siw_print": "print",
    "oulu_replay": "replay", "msu_replay": "replay", "replay_replay": "replay",
    "rmobile_replay": "replay", "siw_replay": "replay", "casia_screen": "replay",
    "casia_cut": "cut", "deepfakes": "deepfake",
}


def l2(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


class MultiHead(nn.Module):
    def __init__(self, dim, hidden=256, n_types=0):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(),
                                  nn.Linear(512, hidden), nn.ReLU())
        self.pad = nn.Linear(hidden, 1)
        self.typ = nn.Linear(hidden, n_types) if n_types else None

    def forward(self, x):
        h = self.body(x)
        t = self.typ(h) if self.typ is not None else None
        return self.pad(h).squeeze(-1), t, h


def train(X, y, t_lab, n_types, dev, epochs, lr, batch, seed, multi):
    """t_lab: attack-type code, -1 for bona fide. multi=False -> PAD only."""
    torch.manual_seed(seed)
    m = MultiHead(X.shape[1], n_types=n_types if multi else 0).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    dl = DataLoader(TensorDataset(torch.tensor(X),
                                  torch.tensor(y, dtype=torch.float32),
                                  torch.tensor(t_lab, dtype=torch.long)),
                    batch_size=batch, shuffle=True, drop_last=True)
    for _ in range(epochs):
        m.train()
        for xb, yb, tb in dl:
            xb, yb, tb = xb.to(dev), yb.to(dev), tb.to(dev)
            lp, lt, _ = m(xb)
            loss = bce(lp, yb)
            if multi and lt is not None and (tb >= 0).any():
                loss = loss + ce(lt, tb)
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def pad_scores(m, X, dev, batch=4096):
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            lp, _, _ = m(torch.tensor(X[i:i + batch]).to(dev))
            out.append(lp.cpu().numpy())
    return np.concatenate(out)


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) > 2 else (v.min(), v.max()))
    return v.mean(), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--head-frac", type=float, default=0.5)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(args.features, allow_pickle=True)
    X = l2(d["X"].astype(np.float32))
    y = d["y"].astype(int)
    typ = np.array([CANONICAL.get(t, t) for t in d["type"].astype(str)])
    group = d["group"].astype(str)
    all_types = sorted(set(typ[y == 1]))
    log.info(f"{X.shape}  attack types: {all_types}  device={dev}")

    res = {}
    for T in all_types:
        for seed in tqdm(range(args.seeds), desc=f"hold out {T}", unit="seed", leave=False):
            tr_rel, _ = next(GroupShuffleSplit(1, test_size=1 - args.head_frac,
                                               random_state=1337 + seed)
                             .split(np.arange(len(y)), y, groups=group))
            train_subj = set(group[tr_rel])
            held = np.array([i for i in range(len(y)) if group[i] not in train_subj])

            tr = tr_rel[(y[tr_rel] == 0) | (typ[tr_rel] != T)]     # exclude held-out type
            seen = sorted(set(typ[tr][y[tr] == 1]))
            if len(seen) < 2:
                continue
            code = {t: i for i, t in enumerate(seen)}
            t_lab = np.array([code.get(typ[i], -1) if y[i] == 1 else -1 for i in tr])

            te = held[(y[held] == 0) | (typ[held] == T)]
            if len(set(y[te])) < 2:
                continue

            for tag, multi in (("pad-sup", False), ("multi-sup", True)):
                m = train(X[tr], y[tr], t_lab, len(seen), dev, args.epochs,
                          args.lr, args.batch, 1337 + seed, multi)
                auc = roc_auc_score(y[te], pad_scores(m, X[te], dev))
                res.setdefault((T, tag), []).append(auc)

    print(f"\n{'='*76}\nUNSEEN ATTACK-TYPE GENERALIZATION  ({args.seeds} seeds)\n{'='*76}")
    print(f"{'held-out type':<16}{'pad-sup':>12}{'multi-sup':>12}{'gain [95% CI]':>32}")
    print("-" * 76)
    gains_all = []
    for T in all_types:
        p, mlt = res.get((T, "pad-sup")), res.get((T, "multi-sup"))
        if not p or not mlt:
            continue
        n = min(len(p), len(mlt))
        g = np.array(mlt[:n]) - np.array(p[:n])       # paired by seed
        gains_all.extend(g)
        mg, lo, hi = ci(g)
        print(f"{T:<16}{np.mean(p):>12.3f}{np.mean(mlt):>12.3f}"
              f"{f'{mg:+.3f} [{lo:+.3f},{hi:+.3f}]':>32}")
    if gains_all:
        mg, lo, hi = ci(gains_all)
        pos = int(np.sum(np.array(gains_all) > 0))
        print("-" * 76)
        print(f"{'MEAN':<16}{'':>12}{'':>12}"
              f"{f'{mg:+.3f} [{lo:+.3f},{hi:+.3f}]':>32}")
        print(f"\npositive in {pos}/{len(gains_all)} (type, seed) pairs")
    print("\nGain is paired per seed. CI excluding 0 => auxiliary attack-type supervision")
    print("measurably improves detection of attack types never seen in training.")


if __name__ == "__main__":
    main()