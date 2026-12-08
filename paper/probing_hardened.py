#!/usr/bin/env python3
"""
probing_hardened.py — how much DATASET vs ATTACK-TYPE information survives in
attack-supervised representations? (hardened)

Claim tested: "dataset information remains highly recoverable from representations
trained only for bona-fide-vs-attack, despite near-perfect PAD performance."
Deliberately NOT claiming "domain dominates" -- see the balanced design below.

Hardening over the first version:
  * EXACTLY CROSSED, EQUAL-N design. Every (dataset, type) cell is subsampled to the
    same size, so dataset and attack type are statistically independent and priors
    are uniform. Removes "the probe exploits class priors".
  * Held-out PAD AUC only. The earlier version scored AUC on all data including
    head-training subjects; that number was not a generalization estimate.
  * Multi-seed with percentile CIs on every cell.
  * LODO over ALL corpora, not one.
  * Optional domain-adversarial head (gradient reversal) as an INTERVENTION: can
    dataset information be suppressed without losing PAD accuracy?

Representations: frozen | random-mlp (architecture control) | linear-sup | mlp1-sup
                 | mlp2-sup | dann-sup (with --dann)
Probes are subject-disjoint from head training.

    python probing_hardened.py --features feats.npz --seeds 5
    python probing_hardened.py --features feats.npz --seeds 3 --dann
    python probing_hardened.py --features feats.npz --seeds 3 --lodo-all
"""

import argparse
import logging

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, mutual_info_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("probe")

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


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.neg() * ctx.lambd, None


class Head(nn.Module):
    def __init__(self, dim, hidden=256, depth=2, act=True, n_domains=0):
        super().__init__()
        layers, d = [], dim
        for i in range(depth):
            out = 512 if (depth == 2 and i == 0) else hidden
            layers.append(nn.Linear(d, out))
            if act:
                layers.append(nn.ReLU())
            d = out
        self.body = nn.Sequential(*layers)
        self.pad = nn.Linear(d, 1)
        self.dom = nn.Linear(d, n_domains) if n_domains else None

    def forward(self, x, lambd=0.0):
        h = self.body(x)
        dom = self.dom(GradReverse.apply(h, lambd)) if self.dom is not None else None
        return self.pad(h).squeeze(-1), h, dom


def train_head(X, y, dom, dev, depth, act, epochs, lr, batch, seed, n_dom=0, lambd=0.0):
    torch.manual_seed(seed)
    m = Head(X.shape[1], depth=depth, act=act, n_domains=n_dom).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    ds = TensorDataset(torch.tensor(X), torch.tensor(y, dtype=torch.float32),
                       torch.tensor(dom, dtype=torch.long))
    dl = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True)
    for ep in range(epochs):
        m.train()
        lam = lambd * min(1.0, ep / max(1, epochs * 0.3))     # ramp GRL strength
        for xb, yb, db in dl:
            xb, yb, db = xb.to(dev), yb.to(dev), db.to(dev)
            logit, _, dlog = m(xb, lam)
            loss = bce(logit, yb)
            if dlog is not None:
                loss = loss + ce(dlog, db)
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def embed(m, X, dev, batch=4096):
    m.eval()
    hs, ls = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logit, h, _ = m(torch.tensor(X[i:i + batch]).to(dev))
            hs.append(h.cpu().numpy()); ls.append(logit.cpu().numpy())
    return np.concatenate(hs), np.concatenate(ls)


def probe(Z, labels, groups, seed):
    classes = sorted(set(labels))
    if len(classes) < 2:
        return np.nan, np.nan
    tr, te = next(GroupShuffleSplit(1, test_size=0.4, random_state=seed)
                  .split(Z, labels, groups=groups))
    if len(set(labels[tr])) < 2 or len(set(labels[te])) < 2:
        return np.nan, np.nan
    sc = StandardScaler().fit(Z[tr])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(Z[tr]), labels[tr])
    pred = clf.predict(sc.transform(Z[te]))
    acc = balanced_accuracy_score(labels[te], pred)
    chance = 1.0 / len(classes)
    above = (acc - chance) / (1 - chance)
    ent = mutual_info_score(labels[te], labels[te])
    u = mutual_info_score(labels[te], pred) / ent if ent > 0 else np.nan
    return above, u


def balanced_cells(idx, dataset, typ, group, rng, cell_n=None):
    """Exactly-crossed equal-n design over (dataset in ok_ds) x TYPES."""
    cells = {}
    for ds in sorted(set(dataset[idx])):
        for t in TYPES:
            m = idx[(dataset[idx] == ds) & (typ[idx] == t)]
            if len(m):
                cells[(ds, t)] = m
    ok_ds = [ds for ds in sorted(set(d for d, _ in cells))
             if all((ds, t) in cells for t in TYPES)]
    cells = {k: v for k, v in cells.items() if k[0] in ok_ds}
    if not cells:
        return np.array([], int), []
    n = cell_n or min(len(v) for v in cells.values())
    sel = [rng.choice(v, n, replace=False) if len(v) > n else v for v in cells.values()]
    return np.concatenate(sel), ok_ds


def run_once(X, y, typ, dataset, group, args, seed, exclude=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(seed)
    pool = np.arange(len(y))
    if exclude is not None:
        pool = pool[dataset[pool] != exclude]
    tr_rel, _ = next(GroupShuffleSplit(1, test_size=1 - args.head_frac, random_state=seed)
                     .split(pool, y[pool], groups=group[pool]))
    head_tr = pool[tr_rel]
    train_subj = set(group[head_tr])

    held = np.array([i for i in range(len(y)) if group[i] not in train_subj])
    atk_pool = held[(y[held] == 1) & np.isin(typ[held], TYPES)]
    pi, ok_ds = balanced_cells(atk_pool, dataset, typ, group, rng, args.cell_n)
    if len(pi) < 300:
        return None

    dom_codes = {d: i for i, d in enumerate(sorted(set(dataset[head_tr])))}
    dom_tr = np.array([dom_codes[d] for d in dataset[head_tr]])

    reps = {"frozen": X[pi]}
    specs = [("random-mlp", 2, True, False, 0.0), ("linear-sup", 1, False, True, 0.0),
             ("mlp1-sup", 1, True, True, 0.0), ("mlp2-sup", 2, True, True, 0.0)]
    if args.dann:
        specs.append(("dann-sup", 2, True, True, args.dann_lambda))
    aucs = {}
    for tag, depth, act, sup, lam in specs:
        if sup:
            m = train_head(X[head_tr], y[head_tr], dom_tr, dev, depth, act, args.epochs,
                           args.lr, args.batch, seed,
                           n_dom=len(dom_codes) if lam > 0 else 0, lambd=lam)
            _, lg = embed(m, X[held], dev)                     # HELD-OUT subjects only
            aucs[tag] = roc_auc_score(y[held], lg)
        else:
            torch.manual_seed(seed)
            m = Head(X.shape[1], depth=depth, act=act).to(dev)
        reps[tag], _ = embed(m, X[pi], dev)

    out = {}
    for tag, Z in reps.items():
        ab_d, u_d = probe(np.asarray(Z, np.float32), dataset[pi], group[pi], seed)
        ab_t, u_t = probe(np.asarray(Z, np.float32), typ[pi], group[pi], seed)
        out[tag] = dict(ds_above=ab_d, ds_u=u_d, ty_above=ab_t, ty_u=u_t,
                        auc=aucs.get(tag, np.nan))
    return dict(rows=out, n_probe=len(pi), n_ds=len(ok_ds), cell=len(pi) // (2 * len(ok_ds)))


def summarise(title, results, args):
    tags = list(results[0]["rows"])
    print(f"\n{'='*84}\n{title}   ({len(results)} seeds, "
          f"{results[0]['n_ds']} corpora x 2 types, {results[0]['cell']}/cell)\n{'='*84}")
    print(f"{'representation':<13}{'PAD AUC':>10}{'dataset >chance':>24}{'type >chance':>24}")
    print(f"{'':<13}{'(heldout)':>10}{'mean [95% CI]':>24}{'mean [95% CI]':>24}")
    print("-" * 84)
    for tag in tags:
        a = np.array([r["rows"][tag]["auc"] for r in results], float)
        d = np.array([r["rows"][tag]["ds_above"] for r in results], float)
        t = np.array([r["rows"][tag]["ty_above"] for r in results], float)
        def ci(v):
            v = v[~np.isnan(v)]
            if len(v) == 0:
                return "n/a"
            lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) > 2 else (v.min(), v.max()))
            return f"{v.mean():.3f} [{lo:.3f},{hi:.3f}]"
        auc_s = "-" if np.all(np.isnan(a)) else f"{np.nanmean(a):.4f}"
        print(f"{tag:<13}{auc_s:>10}{ci(d):>24}{ci(t):>24}")
    print("\n'>chance' = (bal-acc - chance)/(1 - chance); design is exactly crossed and")
    print("equal-n, so dataset and attack type are independent with uniform priors.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--head-frac", type=float, default=0.5)
    ap.add_argument("--cell-n", type=int, default=None, help="samples per (dataset,type) cell")
    ap.add_argument("--dann", action="store_true", help="add domain-adversarial head")
    ap.add_argument("--dann-lambda", type=float, default=1.0)
    ap.add_argument("--lodo-all", action="store_true", help="loop leave-one-dataset-out")
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    X = l2(d["X"].astype(np.float32))
    y = d["y"].astype(int)
    typ = np.array([CANONICAL.get(t, t) for t in d["type"].astype(str)])
    group = d["group"].astype(str)
    dataset = np.array([derive_dataset(p) for p in d["paths"].astype(str)])
    log.info(f"{X.shape}  genuine={(y==0).sum()} attack={(y==1).sum()}")

    res = []
    for s in tqdm(range(args.seeds), desc="seeds", unit="seed"):
        r = run_once(X, y, typ, dataset, group, args, 1337 + s)
        if r:
            res.append(r)
    if not res:
        raise SystemExit("no usable runs")
    summarise("MAIN (all corpora in head training)", res, args)

    if args.lodo_all:
        for ds in sorted(set(dataset)):
            rr = []
            for s in range(args.seeds):
                r = run_once(X, y, typ, dataset, group, args, 1337 + s, exclude=ds)
                if r:
                    rr.append(r)
            if rr:
                summarise(f"LODO — heads trained WITHOUT {ds}", rr, args)


if __name__ == "__main__":
    main()