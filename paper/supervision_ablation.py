#!/usr/bin/env python3
"""
supervision_ablation.py — is the loss of attack-type information CAUSED by the
binary PAD objective, or inherent to the backbone?

Probing showed that after binary bona-fide-vs-attack supervision, dataset identity
stays recoverable (0.706 above chance) while attack type nearly vanishes (0.250).
That is descriptive. This script makes it causal by holding EVERYTHING fixed
(features, crops, corpora, crossed design, splits, seeds, probes) and varying only
the SUPERVISION OBJECTIVE used to train the head:

  frozen      no head (raw backbone features)
  pad-sup     binary bona fide vs attack            <- the standard PAD objective
  type-sup    print vs replay (attacks only)        <- ceiling: is type learnable?
  multi-sup   PAD + type, multi-task
  random-sup  binary RANDOM labels                  <- control: does ANY supervised
                                                       adaptation cause the effect?

Each representation is then probed identically for PAD, dataset identity and attack
type. If type-sup recovers attack type while pad-sup does not, the collapse is
caused by the objective, not by the representation's capacity.

NOTE (state this in the paper): probing a type-supervised representation FOR type is
circular by construction. It is included as a CEILING, establishing that the
information is available in the features and that binary PAD supervision discards it.

Probes: linear, subject-disjoint from head training, 2-way balanced.
  dataset  = mean over all C(n,2) pairwise corpus discriminations
  type     = print vs replay on an exactly-crossed equal-N design
  pad      = bona fide vs attack, corpus-balanced

Works on any feature cache with the same npz schema, so the same script serves the
cross-backbone comparison (CLIP / DINOv2 / ResNet) once those caches exist.

    python supervision_ablation.py --features feats_all_120726.npz --seeds 5
"""

import argparse
import itertools
import logging

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("superv")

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


class Head(nn.Module):
    """Shared body + PAD head + optional attack-type head (multi-task)."""
    def __init__(self, dim, hidden=256, depth=2):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(dim, 512), nn.ReLU(), nn.Linear(512, hidden), nn.ReLU()
        ) if depth == 2 else nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
        self.pad = nn.Linear(hidden, 1)
        self.typ = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pad(h).squeeze(-1), self.typ(h).squeeze(-1), h


def train_objective(X, y_pad, y_typ, obj, dev, epochs, lr, batch, seed, depth=2):
    """obj in {pad, type, multi, random}. y_typ is -1 where undefined (bona fide)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Head(X.shape[1], depth=depth).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    yp = y_pad.astype(np.float32).copy()
    if obj == "random":
        yp = rng.permutation(yp)                       # break the label-feature link
    if obj == "type":                                   # attacks only
        keep = np.where(y_typ >= 0)[0]
        Xt, yp, yt = X[keep], yp[keep], y_typ[keep].astype(np.float32)
    else:
        Xt, yt = X, np.where(y_typ >= 0, y_typ, 0).astype(np.float32)
    mask_t = (y_typ >= 0).astype(np.float32) if obj != "type" else np.ones(len(yt), np.float32)

    dl = DataLoader(TensorDataset(torch.tensor(Xt), torch.tensor(yp),
                                  torch.tensor(yt), torch.tensor(mask_t)),
                    batch_size=batch, shuffle=True, drop_last=True)
    for _ in range(epochs):
        m.train()
        for xb, pb, tb, mb in dl:
            xb, pb, tb, mb = xb.to(dev), pb.to(dev), tb.to(dev), mb.to(dev)
            lp, lt, _ = m(xb)
            if obj == "type":
                loss = bce(lt, tb)
            elif obj == "multi":
                lt_loss = (nn.functional.binary_cross_entropy_with_logits(lt, tb, reduction="none")
                           * mb).sum() / mb.sum().clamp(min=1)
                loss = bce(lp, pb) + lt_loss
            else:                                       # pad, random
                loss = bce(lp, pb)
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def embed(m, X, dev, batch=4096):
    m.eval()
    hs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            _, _, h = m(torch.tensor(X[i:i + batch]).to(dev))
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
    acc = balanced_accuracy_score(lab[te], clf.predict(sc.transform(Z[te])))
    return (acc - 0.5) / 0.5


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


def pad_probe_set(held, y, dataset, rng, per_corpus=400):
    """corpus-balanced bona fide vs attack set for the PAD probe."""
    sel = []
    for d in sorted(set(dataset[held])):
        for lab in (0, 1):
            m = held[(dataset[held] == d) & (y[held] == lab)]
            if len(m):
                sel.append(rng.choice(m, min(per_corpus, len(m)), replace=False))
    return np.concatenate(sel) if sel else np.array([], int)


def run_seed(X, y, typ, dataset, group, args, seed):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(seed)
    tr_rel, _ = next(GroupShuffleSplit(1, test_size=1 - args.head_frac, random_state=seed)
                     .split(np.arange(len(y)), y, groups=group))
    head_tr = tr_rel
    train_subj = set(group[head_tr])
    held = np.array([i for i in range(len(y)) if group[i] not in train_subj])

    atk = held[(y[held] == 1) & np.isin(typ[held], TYPES)]
    pi, ok_ds = crossed_cells(atk, dataset, typ, rng, args.cell_n)
    ppi = pad_probe_set(held, y, dataset, rng, args.pad_per_corpus)
    if len(pi) < 200 or len(ppi) < 200:
        return None

    # type label: 0 print, 1 replay, -1 undefined (bona fide / other attack)
    y_typ = np.full(len(y), -1)
    y_typ[typ == "print"] = 0
    y_typ[typ == "replay"] = 1

    reps = {"frozen": None}
    for obj in ("pad", "type", "multi", "random"):
        reps[f"{obj}-sup"] = obj

    out = {}
    for tag, obj in reps.items():
        if obj is None:
            Zc, Zp = X[pi], X[ppi]
        else:
            m = train_objective(X[head_tr], y[head_tr], y_typ[head_tr], obj, dev,
                                args.epochs, args.lr, args.batch, seed, args.depth)
            Zc, Zp = embed(m, X[pi], dev), embed(m, X[ppi], dev)
        out[tag] = dict(
            pad=binary_probe(np.asarray(Zp, np.float32), y[ppi], group[ppi], seed),
            ds=dataset_pairwise(np.asarray(Zc, np.float32), dataset[pi], group[pi], seed),
            ty=binary_probe(np.asarray(Zc, np.float32), typ[pi], group[pi], seed),
        )
        out[tag]["asym"] = out[tag]["ds"] - out[tag]["ty"]
    return dict(rows=out, n_ds=len(ok_ds), cell=len(pi) // max(1, 2 * len(ok_ds)))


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
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--head-frac", type=float, default=0.5)
    ap.add_argument("--cell-n", type=int, default=None)
    ap.add_argument("--pad-per-corpus", type=int, default=400)
    ap.add_argument("--tag", default="", help="label for this backbone in the output")
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    X = l2(d["X"].astype(np.float32))
    y = d["y"].astype(int)
    typ = np.array([CANONICAL.get(t, t) for t in d["type"].astype(str)])
    group = d["group"].astype(str)
    dataset = np.array([derive_dataset(p) for p in d["paths"].astype(str)])
    log.info(f"{X.shape}  genuine={(y==0).sum()} attack={(y==1).sum()}  "
             f"backbone={args.tag or d.get('clip','?')}")

    res = []
    for s in tqdm(range(args.seeds), desc="seeds", unit="seed"):
        r = run_seed(X, y, typ, dataset, group, args, 1337 + s)
        if r:
            res.append(r)
    if not res:
        raise SystemExit("no usable runs")

    tags = list(res[0]["rows"])
    print(f"\n{'='*88}\nSUPERVISION ABLATION{(' — ' + args.tag) if args.tag else ''}   "
          f"({len(res)} seeds, {res[0]['n_ds']} corpora, {res[0]['cell']}/cell)\n{'='*88}")
    print(f"{'objective':<12}{'PAD probe':>14}{'dataset':>14}{'attack type':>14}"
          f"{'asymmetry (ds-ty)':>24}")
    print("-" * 88)
    for t in tags:
        p, _, _ = ci([r["rows"][t]["pad"] for r in res])
        ds, _, _ = ci([r["rows"][t]["ds"] for r in res])
        ty, _, _ = ci([r["rows"][t]["ty"] for r in res])
        a, lo, hi = ci([r["rows"][t]["asym"] for r in res])
        print(f"{t:<12}{p:>14.3f}{ds:>14.3f}{ty:>14.3f}"
              f"{f'{a:+.3f} [{lo:+.3f},{hi:+.3f}]':>24}")
    print("\nAll values are above-chance on 2-way balanced probes; probes are linear and")
    print("subject-disjoint from head training. type-sup is a CEILING (circular by design).")
    print("\nRead: type-sup high on attack type while pad-sup low => the collapse is caused")
    print("by the BINARY objective, not by the backbone. random-sup separates 'any supervised")
    print("adaptation' from 'PAD supervision specifically'.")


if __name__ == "__main__":
    main()