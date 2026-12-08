#!/usr/bin/env python3
"""
probing_paired.py — closes the three methodological holes in the probing result.

1. PAIRED statistics. dataset and type probes share seed, probe set and subjects, so
   they are correlated; overlapping MARGINAL CIs say nothing about the difference.
   We compute the per-seed paired difference and CI that directly.

2. LIKE-FOR-LIKE cardinality. A 6-way dataset probe has more label entropy than a
   2-way type probe, so ">chance" alone is not a fair comparison. We add a pairwise
   binary dataset probe: all C(n,2) dataset pairs discriminated 2-way and averaged,
   so BOTH probes are 2-way balanced problems.

3. DANN lambda sweep. A single gradient-reversal strength cannot distinguish "the
   intervention fails" from "lambda was wrong". We sweep it and report the
   PAD-accuracy / dataset-recoverability trade-off curve.

Design is exactly crossed and equal-n over (dataset x {print,replay}), probes are
subject-disjoint from head training, PAD AUC is held-out only.

    python probing_paired.py --features feats.npz --seeds 5
    python probing_paired.py --features feats.npz --seeds 3 --sweep

Per-sample score dump for ISO/IEC 30107-3 metrics (see iso_metrics.py):

    python probing_paired.py --features feats_all_v2_clip.npz --seeds 5 \
        --dump-scores mlp2-sup --tag v2_clip

Writes scores_{tag}_{rep}_s{seed}.npz with scores / labels / species, where
species is the RAW 14-way attack label (the ISO PAI species), not the canonical
4-way type. Scores are head logits with attack as the positive class, so higher
= more attack-like; iso_metrics.py needs no orientation flag.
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
log = logging.getLogger("paired")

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
    dl = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y, dtype=torch.float32),
                                  torch.tensor(dom, dtype=torch.long)),
                    batch_size=batch, shuffle=True, drop_last=True)
    for ep in range(epochs):
        m.train()
        lam = lambd * min(1.0, ep / max(1, epochs * 0.3))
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


def binary_probe(Z, lab, grp, seed):
    """2-way balanced-accuracy probe, subject-disjoint. Returns above-chance."""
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
    """All C(n,2) dataset pairs as 2-way probes -> mean above-chance.
    Type is balanced within each dataset by the crossed design, so it cannot leak."""
    out = []
    for a, b in itertools.combinations(sorted(set(ds)), 2):
        m = np.isin(ds, [a, b])
        v = binary_probe(Z[m], ds[m], grp[m], seed)
        if not np.isnan(v):
            out.append(v)
    return float(np.mean(out)) if out else np.nan


def balanced_cells(idx, dataset, typ, rng, cell_n=None):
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


def run_seed(X, y, typ, typ_raw, dataset, group, args, seed, sweep_lams=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(seed)
    tr_rel, _ = next(GroupShuffleSplit(1, test_size=1 - args.head_frac, random_state=seed)
                     .split(np.arange(len(y)), y, groups=group))
    head_tr = tr_rel
    train_subj = set(group[head_tr])
    held = np.array([i for i in range(len(y)) if group[i] not in train_subj])
    atk = held[(y[held] == 1) & np.isin(typ[held], TYPES)]
    pi, ok_ds = balanced_cells(atk, dataset, typ, rng, args.cell_n)
    if len(pi) < 200:
        return None

    codes = {d: i for i, d in enumerate(sorted(set(dataset[head_tr])))}
    dom_tr = np.array([codes[d] for d in dataset[head_tr]])

    reps, aucs = {"frozen": X[pi]}, {}
    specs = [("linear-sup", 1, False, 0.0), ("mlp1-sup", 1, True, 0.0), ("mlp2-sup", 2, True, 0.0)]
    if sweep_lams:
        specs = [(f"dann-l{lam:g}", 2, True, lam) for lam in sweep_lams]
        reps = {}
    for tag, depth, act, lam in specs:
        m = train_head(X[head_tr], y[head_tr], dom_tr, dev, depth, act, args.epochs,
                       args.lr, args.batch, seed,
                       n_dom=len(codes) if lam > 0 else 0, lambd=lam)
        _, lg = embed(m, X[held], dev)
        aucs[tag] = roc_auc_score(y[held], lg)
        if args.dump_scores and tag == args.dump_scores:
            out = f"scores_{args.tag}_{tag}_s{seed}.npz"
            np.savez(out, scores=lg, labels=y[held], species=typ_raw[held])
            log.info(f"wrote {out}  (n={len(lg)}, "
                     f"{len(set(typ_raw[held][y[held] == 1]))} PAI species)")
        reps[tag], _ = embed(m, X[pi], dev)

    res = {}
    for tag, Z in reps.items():
        Z = np.asarray(Z, np.float32)
        ds_pw = dataset_pairwise(Z, dataset[pi], group[pi], seed)
        ty = binary_probe(Z, typ[pi], group[pi], seed)
        res[tag] = dict(ds=ds_pw, ty=ty, diff=ds_pw - ty, auc=aucs.get(tag, np.nan))
    return dict(rows=res, n=len(pi), n_ds=len(ok_ds), cell=len(pi) // max(1, 2 * len(ok_ds)))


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
    ap.add_argument("--cell-n", type=int, default=None)
    ap.add_argument("--sweep", action="store_true", help="DANN lambda sweep")
    ap.add_argument("--lams", default="0,0.01,0.1,0.5,1,2,5")
    ap.add_argument("--dump-scores", default=None,
                    help="representation tag to dump per-sample held-out scores for, "
                         "e.g. mlp2-sup. One file per seed; feed to iso_metrics.py.")
    ap.add_argument("--tag", default="run", help="filename prefix for score dumps")
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    X = l2(d["X"].astype(np.float32))
    y = d["y"].astype(int)
    typ_raw = d["type"].astype(str)
    typ = np.array([CANONICAL.get(t, t) for t in typ_raw])
    group = d["group"].astype(str)
    dataset = np.array([derive_dataset(p) for p in d["paths"].astype(str)])
    log.info(f"{X.shape}  genuine={(y==0).sum()} attack={(y==1).sum()}")

    lams = [float(v) for v in args.lams.split(",")] if args.sweep else None
    res = []
    for s in tqdm(range(args.seeds), desc="seeds", unit="seed"):
        r = run_seed(X, y, typ, typ_raw, dataset, group, args, 1337 + s, lams)
        if r:
            res.append(r)
    if not res:
        raise SystemExit("no usable runs")

    tags = list(res[0]["rows"])
    title = "DANN lambda sweep" if args.sweep else "PAIRED probing (both probes 2-way)"
    print(f"\n{'='*94}\n{title}   ({len(res)} seeds, {res[0]['n_ds']} corpora, "
          f"{res[0]['cell']}/cell)\n{'='*94}")
    print(f"{'representation':<14}{'PAD AUC':>9}{'dataset(pairwise)':>20}"
          f"{'attack type':>20}{'PAIRED diff':>24}")
    print(f"{'':<14}{'heldout':>9}{'mean':>20}{'mean':>20}{'mean [95% CI]  sign':>24}")
    print("-" * 94)
    for tag in tags:
        a = [r["rows"][tag]["auc"] for r in res]
        ds = [r["rows"][tag]["ds"] for r in res]
        ty = [r["rows"][tag]["ty"] for r in res]
        df = [r["rows"][tag]["diff"] for r in res]
        m_d, _, _ = ci(ds); m_t, _, _ = ci(ty); m_f, lo, hi = ci(df)
        pos = int(np.sum(np.asarray(df, float) > 0))
        auc_s = "-" if np.all(np.isnan(np.asarray(a, float))) else f"{np.nanmean(a):.4f}"
        star = "*" if (lo > 0 or hi < 0) else " "
        print(f"{tag:<14}{auc_s:>9}{m_d:>20.3f}{m_t:>20.3f}"
              f"{f'{m_f:+.3f} [{lo:+.3f},{hi:+.3f}]':>19} {pos}/{len(df)}{star}")
    print("\nBoth probes are 2-way balanced, so above-chance values are directly comparable.")
    print("PAIRED diff = dataset - type computed within each seed (same probe set/subjects).")
    print("* = 95% CI excludes 0.  sign = seeds with dataset > type.")
    if args.sweep:
        print("\nSweep read: does dataset recoverability FALL as lambda rises, and at what")
        print("cost in held-out PAD AUC? Flat/rising dataset => domain info is entangled")
        print("with the PAD signal, not a removable nuisance.")


if __name__ == "__main__":
    main()