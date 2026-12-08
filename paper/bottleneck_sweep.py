#!/usr/bin/env python3
"""
bottleneck_sweep.py — is the corpus/attack-type asymmetry caused by COMPRESSION?

The supervision ablation produced a decisive control result: random-label training
gave almost the same asymmetry as genuine PAD supervision (dataset .706 vs .705,
type .287 vs .276). So the collapse of attack-type information is not caused by the
PAD objective. The remaining hypothesis is COMPRESSION: forcing 768-d features
through a narrow bottleneck preferentially preserves high-variance directions
(capture conditions, corpus identity) over subtler ones (attack type).

This sweeps the bottleneck width for both objectives. If asymmetry falls as width
grows, compression is confirmed as the mechanism.

    python bottleneck_sweep.py --features feats.npz --widths 64,128,256,512,768
"""

import argparse
import itertools
import logging

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("sweep")

DATASET_TOKENS = [
    ("oulu_frames", "OULU"), ("frames_casia", "CASIA"),
    ("frames_replaymobile", "ReplayMobile"), ("frames_replay", "ReplayAttack"),
    ("frames_msu", "MSU"), ("frames_siw", "SiW"), ("frames_ffpp", "FFPP"),
]
CANONICAL = {
    "oulu_print": "print", "casia_print": "print", "msu_print": "print",
    "replay_print": "print", "rmobile_print": "print", "siw_print": "print",
    "oulu_replay": "replay", "msu_replay": "replay", "replay_replay": "replay",
    "rmobile_replay": "replay", "siw_replay": "replay", "casia_screen": "replay",
    "casia_cut": "cut", "deepfakes": "deepfake",
}
TYPES = ("print", "replay")


def derive_dataset(p):
    s = str(p)
    for tok, name in DATASET_TOKENS:
        if tok in s:
            return name
    return "UNKNOWN"


def l2(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


class Bottleneck(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.pad = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pad(h).squeeze(-1), h


def train(X, y, hidden, dev, epochs, lr, batch, seed, randomize):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    yy = y.astype(np.float32).copy()
    if randomize:
        yy = rng.permutation(yy)
    m = Bottleneck(X.shape[1], hidden).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    dl = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(yy)),
                    batch_size=batch, shuffle=True, drop_last=True)
    for _ in range(epochs):
        m.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            logit, _ = m(xb)
            loss = lossf(logit, yb)
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def embed(m, X, dev, batch=4096):
    m.eval()
    hs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            _, h = m(torch.tensor(X[i:i + batch]).to(dev))
            hs.append(h.cpu().numpy())
    return np.concatenate(hs)


def binary_probe(Z, lab, grp, seed):
    if len(set(lab)) != 2:
        return np.nan
    try:
        tr, te = next(GroupShuffleSplit(1, test_size=0.4, random_state=seed)
                      .split(Z, lab, groups=grp))
    except ValueError:
        return np.nan
    if len(set(lab[tr])) < 2 or len(set(lab[te])) < 2:
        return np.nan
    sc = StandardScaler().fit(Z[tr])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(Z[tr]), lab[tr])
    return (balanced_accuracy_score(lab[te], clf.predict(sc.transform(Z[te]))) - 0.5) / 0.5


def dataset_pairwise(Z, ds, grp, seed):
    out = []
    for a, b in itertools.combinations(sorted(set(ds)), 2):
        m = np.isin(ds, [a, b])
        v = binary_probe(Z[m], ds[m], grp[m], seed)
        if not np.isnan(v):
            out.append(v)
    return float(np.mean(out)) if out else np.nan


def crossed_cells(idx, dataset, typ, rng, cell_n=None):
    cells = {}
    for d in sorted(set(dataset[idx])):
        for t in TYPES:
            m = idx[(dataset[idx] == d) & (typ[idx] == t)]
            if len(m):
                cells[(d, t)] = m
    ok = [d for d in sorted({k[0] for k in cells}) if all((d, t) in cells for t in TYPES)]
    cells = {k: v for k, v in cells.items() if k[0] in ok}
    if not cells:
        return np.array([], int), []
    n = cell_n or min(len(v) for v in cells.values())
    sel = [rng.choice(v, n, replace=False) if len(v) > n else v for v in cells.values()]
    return np.concatenate(sel), ok


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) > 2 else (v.min(), v.max()))
    return v.mean(), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--widths", default="64,128,256,512,768")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--head-frac", type=float, default=0.5)
    ap.add_argument("--cell-n", type=int, default=None)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(args.features, allow_pickle=True)
    X = l2(d["X"].astype(np.float32))
    y = d["y"].astype(int)
    typ = np.array([CANONICAL.get(t, t) for t in d["type"].astype(str)])
    group = d["group"].astype(str)
    dataset = np.array([derive_dataset(p) for p in d["paths"].astype(str)])
    widths = [int(w) for w in args.widths.split(",")]
    log.info(f"{X.shape}  widths={widths}  device={dev}")

    acc = {}
    for seed in tqdm(range(args.seeds), desc="seeds", unit="seed"):
        rng = np.random.default_rng(1337 + seed)
        tr_rel, _ = next(GroupShuffleSplit(1, test_size=1 - args.head_frac,
                                           random_state=1337 + seed)
                         .split(np.arange(len(y)), y, groups=group))
        head_tr = tr_rel
        train_subj = set(group[head_tr])
        held = np.array([i for i in range(len(y)) if group[i] not in train_subj])
        atk = held[(y[held] == 1) & np.isin(typ[held], TYPES)]
        pi, ok_ds = crossed_cells(atk, dataset, typ, rng, args.cell_n)
        if len(pi) < 200:
            continue
        for w in widths:
            for obj, rand in (("pad-sup", False), ("random-sup", True)):
                m = train(X[head_tr], y[head_tr], w, dev, args.epochs, args.lr,
                          args.batch, 1337 + seed, rand)
                Z = np.asarray(embed(m, X[pi], dev), np.float32)
                ds = dataset_pairwise(Z, dataset[pi], group[pi], 1337 + seed)
                ty = binary_probe(Z, typ[pi], group[pi], 1337 + seed)
                acc.setdefault((w, obj), []).append((ds, ty, ds - ty))

    print(f"\n{'='*78}\nBOTTLENECK SWEEP  ({args.seeds} seeds)\n{'='*78}")
    print(f"{'width':<8}{'objective':<12}{'dataset':>10}{'attack type':>13}"
          f"{'asymmetry [95% CI]':>30}")
    print("-" * 78)
    for w in widths:
        for obj in ("pad-sup", "random-sup"):
            v = acc.get((w, obj))
            if not v:
                continue
            v = np.array(v, float)
            ds, _, _ = ci(v[:, 0]); ty, _, _ = ci(v[:, 1]); a, lo, hi = ci(v[:, 2])
            print(f"{w:<8}{obj:<12}{ds:>10.3f}{ty:>13.3f}"
                  f"{f'{a:+.3f} [{lo:+.3f},{hi:+.3f}]':>30}")
        print()
    print("Read: if asymmetry FALLS as width grows, compression is the mechanism.")
    print("If it is flat, compression is not the explanation and something else is.")


if __name__ == "__main__":
    main()