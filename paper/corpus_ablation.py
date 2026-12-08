"""Causal test: does corpus information in the representation *cause* poor
cross-corpus transfer?

Correlational result so far: corpus identity is concentrated in high-variance
directions and survives PAD supervision. This script asks whether removing it
helps. If projecting out corpus-predictive directions improves cross-corpus PAD
while matched controls do not, the link is causal rather than incidental.

DESIGN
------
For each held-out corpus (LODO) and each seed:

    baseline   train PAD head on 6 corpora, test on the 7th
    inlp       project out rank-r corpus-predictive subspace, then train+test
    random     project out rank-r RANDOM orthogonal subspace, then train+test
    toppc      project out top-r principal components, then train+test

The two controls are not optional. Removing r directions is itself an
intervention (regularisation, capacity reduction); without matched controls an
improvement under `inlp` cannot be attributed to corpus information.

Ablation is applied to the FROZEN features BEFORE head training -- the causal
question is whether a detector that *cannot* use corpus directions transfers
better, which requires removing them before it learns.

Fit note: projections are fit on TRAIN corpora only and then applied to the
held-out corpus. Fitting on all data would leak the target corpus.

INPUT SCHEMA (matches feats_all_v2_*.npz)
-----------------------------------------
    X       float (N, D)   features
    y       int   (N,)     1 = attack, 0 = bona fide
    type    str   (N,)     'casia_print', 'oulu_replay', ..., 'genuine'
    group   str   (N,)     subject id, corpus-prefixed ('casia_test_release_1')
    split   str   (N,)     train / dev / test / unknown

Corpus is NOT stored directly. It is derived from the `group` prefix, which
works for bona fide rows too (their `type` is just 'genuine' and carries no
corpus). `type` on attack rows is already corpus+instrument, i.e. the ISO PAI
species.
"""

import argparse
import json
import logging

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("ablate")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_pad_npz(path):
    """Return X, y, corpus. Corpus derived from the group prefix."""
    d = np.load(path, allow_pickle=True)
    X = np.asarray(d["X"], dtype=np.float32)
    y = np.asarray(d["y"]).astype(int)
    group = np.asarray(d["group"]).astype(str)
    atype = np.asarray(d["type"]).astype(str)

    corpus = np.array([g.split("_")[0] for g in group])

    # polarity check: 'genuine' rows must be y == 0
    gen = atype == "genuine"
    if gen.sum() and set(np.unique(y[gen])) != {0}:
        raise ValueError(
            f"label polarity: type=='genuine' rows have y={np.unique(y[gen])}, "
            "expected 0. Flip y before proceeding.")

    log.info(f"corpora derived from group prefix: "
             f"{dict(zip(*np.unique(corpus, return_counts=True)))}")
    return X, y, corpus



# ----------------------------------------------------------------- projections

def nullspace_projection(W):
    """Projection onto the nullspace of the row space of W (n_dirs, D)."""
    Q, _ = np.linalg.qr(W.T)                      # (D, n_dirs) orthonormal basis
    return np.eye(W.shape[1]) - Q @ Q.T


def inlp_projection(X, y_corpus, rank, seed):
    """Iteratively remove linearly corpus-predictive directions (INLP).

    One direction set per iteration: fit a multinomial classifier, take its
    weight rows as the directions to remove, project, repeat on projected data.
    """
    D = X.shape[1]
    P = np.eye(D)
    Xw = X.copy()
    dirs = []
    n_class = len(np.unique(y_corpus))
    per_iter = max(1, n_class - 1)
    for _ in range(int(np.ceil(rank / per_iter))):
        clf = LogisticRegression(max_iter=300, random_state=seed, n_jobs=-1)
        clf.fit(Xw, y_corpus)
        W = clf.coef_[:per_iter]
        dirs.append(W)
        step = nullspace_projection(np.vstack(dirs)[:rank])
        Xw = X @ step
        P = step
        if len(np.vstack(dirs)) >= rank:
            break
    return P


def random_projection(D, rank, seed):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((rank, D))
    return nullspace_projection(W)


def toppc_projection(X, rank):
    Xc = X - X.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return nullspace_projection(Vt[:rank])


# ------------------------------------------------------------------- PAD head

class MLP2(nn.Module):
    def __init__(self, d_in, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_eval_pad(Xtr, ytr, Xte, yte, seed, epochs=30, bs=512, lr=1e-3):
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(Xtr)
    Xtr_t = torch.tensor(scaler.transform(Xtr), dtype=torch.float32, device=DEVICE)
    Xte_t = torch.tensor(scaler.transform(Xte), dtype=torch.float32, device=DEVICE)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)

    model = MLP2(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    n = len(Xtr_t)
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        scores = model(Xte_t).cpu().numpy()
    return roc_auc_score(yte, scores)


def corpus_recoverability(X, y_corpus, seed):
    """Manipulation check: how well is corpus still linearly recoverable?
    Reported as above-chance balanced accuracy."""
    clf = LogisticRegression(max_iter=300, random_state=seed, n_jobs=-1)
    n_tr = int(0.7 * len(X))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    tr, te = idx[:n_tr], idx[n_tr:]
    clf.fit(X[tr], y_corpus[tr])
    acc = clf.score(X[te], y_corpus[te])
    chance = 1.0 / len(np.unique(y_corpus))
    return (acc - chance) / (1 - chance)


# ----------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("features", help=".npz -- see input contract")
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 32, 64, 128])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--methods", nargs="+",
                   default=["inlp", "random", "toppc"])
    p.add_argument("--max-per-corpus", type=int, default=4000,
                   help="subsample per corpus to keep projection fitting tractable")
    p.add_argument("--json", help="write results here")
    args = p.parse_args()

    X, y, corpus = load_pad_npz(args.features)
    log.info(f"{X.shape}  bonafide={(y == 0).sum()} attack={(y == 1).sum()}  "
             f"corpora={len(np.unique(corpus))}")

    # subsample per corpus for tractability of the QR/SVD fits
    rng = np.random.default_rng(0)
    keep = np.concatenate([
        rng.choice(np.where(corpus == c)[0],
                   min(args.max_per_corpus, (corpus == c).sum()), replace=False)
        for c in np.unique(corpus)])
    X, y, corpus = X[keep], y[keep], corpus[keep]
    log.info(f"after subsample: {X.shape}")

    corpora = sorted(np.unique(corpus))
    results = []

    total = args.seeds * len(corpora) * (1 + len(args.methods) * len(args.ranks))
    bar = tqdm(total=total, desc="cells")

    for seed in range(args.seeds):
        for held in corpora:
            te = corpus == held
            tr = ~te
            Xtr, ytr = X[tr], y[tr]
            Xte, yte = X[te], y[te]
            ctr = corpus[tr]

            base = train_eval_pad(Xtr, ytr, Xte, yte, seed)
            results.append(dict(seed=seed, held=held, method="baseline",
                                rank=0, auc=base,
                                corpus_rec=corpus_recoverability(Xtr, ctr, seed)))
            bar.update(1)

            for method in args.methods:
                for r in args.ranks:
                    if method == "inlp":
                        P = inlp_projection(Xtr, ctr, r, seed)
                    elif method == "random":
                        P = random_projection(X.shape[1], r, seed)
                    else:
                        P = toppc_projection(Xtr, r)
                    auc = train_eval_pad(Xtr @ P, ytr, Xte @ P, yte, seed)
                    results.append(dict(
                        seed=seed, held=held, method=method, rank=r, auc=auc,
                        corpus_rec=corpus_recoverability(Xtr @ P, ctr, seed)))
                    bar.update(1)
    bar.close()

    # ---------------------------------------------------------------- report
    print("\n" + "=" * 78)
    print("CORPUS-DIRECTION ABLATION -- cross-corpus PAD AUC (LODO)")
    print("=" * 78)
    print(f"{'method':<10}{'rank':>6}{'PAD AUC':>10}{'d vs base':>12}"
          f"{'[95% CI]':>20}{'corpus rec':>12}")
    print("-" * 78)

    def cells(method, rank):
        return {(r["seed"], r["held"]): r for r in results
                if r["method"] == method and r["rank"] == rank}

    base = cells("baseline", 0)
    b_auc = np.mean([v["auc"] for v in base.values()])
    b_rec = np.mean([v["corpus_rec"] for v in base.values()])
    print(f"{'baseline':<10}{0:>6}{b_auc:>10.4f}{'--':>12}{'--':>20}{b_rec:>12.3f}")

    for method in args.methods:
        for r in args.ranks:
            c = cells(method, r)
            keys = sorted(set(c) & set(base))
            diffs = np.array([c[k]["auc"] - base[k]["auc"] for k in keys])
            m = diffs.mean()
            boot = np.array([np.mean(rng.choice(diffs, len(diffs), replace=True))
                             for _ in range(5000)])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rec = np.mean([c[k]["corpus_rec"] for k in keys])
            star = "*" if (lo > 0 or hi < 0) else " "
            print(f"{method:<10}{r:>6}{np.mean([c[k]['auc'] for k in keys]):>10.4f}"
                  f"{m:>+12.4f}{f'[{lo:+.4f},{hi:+.4f}]':>19}{star}{rec:>11.3f}")
        print()

    print("Read: `inlp` improving while `random` and `toppc` do not => corpus")
    print("information causally harms transfer. All three improving => the")
    print("effect is rank reduction, not corpus removal. Nothing improving =>")
    print("corpus recoverability is incidental to transfer.")
    print("corpus rec = above-chance corpus recoverability AFTER ablation")
    print("(manipulation check; inlp drives this toward 0 by construction).")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        log.info(f"wrote {args.json}")


if __name__ == "__main__":
    main()