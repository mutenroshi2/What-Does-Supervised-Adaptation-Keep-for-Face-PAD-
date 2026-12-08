#!/usr/bin/env python3
"""
spectral_analysis.py — WHERE in the feature spectrum do dataset and attack-type
information live?

Two mechanisms have already been tested and rejected:
  * the PAD objective    (random labels give the same asymmetry)
  * dimensional compression (asymmetry is flat across bottleneck widths 64..768)

Remaining hypothesis: the two signals occupy different parts of the variance
spectrum. Capture conditions (sensor, lighting, compression, resolution) perturb
many directions at once, so corpus identity should be encoded REDUNDANTLY across
high-variance components. Attack type is a subtler, more specific distinction, so it
should live in fewer, lower-variance components. Any lossy operation then
preferentially preserves corpus identity -- and this prediction is WIDTH-INDEPENDENT,
which is what the flat bottleneck sweep requires.

Two experiments on frozen (or supervised) features:

  A. cumulative top-k   probe using only the top-k principal components, k swept.
                        If dataset saturates at small k while type keeps improving,
                        dataset is concentrated in high-variance directions.

  B. spectral bands     probe using ONLY components in a band (1-8, 9-32, ...).
                        Shows directly where each signal lives, without the
                        cumulative confound.

PCA is unsupervised and fit on a held-out sample, so it cannot leak either label.
Probes are 2-way balanced and subject-disjoint; dataset = mean over all pairwise
corpus discriminations.

    python spectral_analysis.py --features feats_all_120726.npz
"""

import argparse
import itertools
import logging

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("spectral")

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


def binary_probe(Z, lab, grp, seed):
    if len(set(lab)) != 2 or Z.shape[1] < 1:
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
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ks", default="1,2,4,8,16,32,64,128,256,512,768")
    ap.add_argument("--bands", default="0-8,8-32,32-128,128-384,384-768")
    ap.add_argument("--pca-fit", type=int, default=20000, help="samples to fit PCA on")
    ap.add_argument("--cell-n", type=int, default=None)
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    X = l2(d["X"].astype(np.float32))
    y = d["y"].astype(int)
    typ = np.array([CANONICAL.get(t, t) for t in d["type"].astype(str)])
    group = d["group"].astype(str)
    dataset = np.array([derive_dataset(p) for p in d["paths"].astype(str)])
    ks = [int(v) for v in args.ks.split(",")]
    bands = [tuple(int(x) for x in b.split("-")) for b in args.bands.split(",")]
    log.info(f"{X.shape}  ks={ks}")

    acc_k, acc_b, var_frac = {}, {}, None
    for seed in tqdm(range(args.seeds), desc="seeds", unit="seed"):
        rng = np.random.default_rng(1337 + seed)
        atk = np.where((y == 1) & np.isin(typ, TYPES))[0]
        pi, ok_ds = crossed_cells(atk, dataset, typ, rng, args.cell_n)
        if len(pi) < 200:
            continue

        # PCA fit on a disjoint unsupervised sample (no labels used)
        pool = np.setdiff1d(np.arange(len(y)), pi)
        fit_idx = rng.choice(pool, min(args.pca_fit, len(pool)), replace=False)
        pca = PCA(n_components=min(max(ks), X.shape[1]), random_state=seed).fit(X[fit_idx])
        if var_frac is None:
            var_frac = np.cumsum(pca.explained_variance_ratio_)
        Zfull = pca.transform(X[pi])

        for k in ks:
            Z = Zfull[:, :k]
            acc_k.setdefault(("ds", k), []).append(
                dataset_pairwise(Z, dataset[pi], group[pi], 1337 + seed))
            acc_k.setdefault(("ty", k), []).append(
                binary_probe(Z, typ[pi], group[pi], 1337 + seed))
        for lo_, hi_ in bands:
            Z = Zfull[:, lo_:hi_]
            acc_b.setdefault(("ds", (lo_, hi_)), []).append(
                dataset_pairwise(Z, dataset[pi], group[pi], 1337 + seed))
            acc_b.setdefault(("ty", (lo_, hi_)), []).append(
                binary_probe(Z, typ[pi], group[pi], 1337 + seed))

    print(f"\n{'='*78}\nA. CUMULATIVE TOP-k COMPONENTS  ({args.seeds} seeds)\n{'='*78}")
    print(f"{'k':<8}{'var%':>8}{'dataset':>12}{'attack type':>14}{'asymmetry':>14}")
    print("-" * 78)
    for k in ks:
        ds, _, _ = ci(acc_k.get(("ds", k), []))
        ty, _, _ = ci(acc_k.get(("ty", k), []))
        v = 100 * var_frac[min(k, len(var_frac)) - 1] if var_frac is not None else np.nan
        print(f"{k:<8}{v:>8.1f}{ds:>12.3f}{ty:>14.3f}{ds - ty:>+14.3f}")

    print(f"\n{'='*78}\nB. SPECTRAL BANDS (components lo:hi only)\n{'='*78}")
    print(f"{'band':<14}{'dataset':>12}{'attack type':>14}{'asymmetry':>14}")
    print("-" * 78)
    for b in bands:
        ds, _, _ = ci(acc_b.get(("ds", b), []))
        ty, _, _ = ci(acc_b.get(("ty", b), []))
        print(f"{f'{b[0]}-{b[1]}':<14}{ds:>12.3f}{ty:>14.3f}{ds - ty:>+14.3f}")

    print("\nRead A: if dataset saturates at small k while attack type keeps rising,")
    print("corpus identity is concentrated in high-variance directions -> any lossy")
    print("operation preserves it preferentially. That is the mechanism.")
    print("Read B: which band carries each signal, without the cumulative confound.")
    print("If both signals are spread evenly across bands, the spectral hypothesis fails")
    print("too, and the asymmetry is a property of the representation without a simple")
    print("variance-based explanation.")


if __name__ == "__main__":
    main()