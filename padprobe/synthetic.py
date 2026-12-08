"""Synthetic features with a known answer, for tests and the demo.

The nuisance (corpus) is written into a few high-variance directions, the task
(attack type) into many low-variance ones, and the detection signal into its
own direction. A correct pipeline should therefore find the nuisance concentrated
in the top principal components (spectral analysis) and both labels highly
recoverable from the frozen features.
"""

import numpy as np


def make(corpora=("A", "B", "C", "D"), attacks=("print", "replay", "cut"),
         subjects=30, frames=6, dim=64, seed=0):
    rng = np.random.default_rng(seed)
    mu_c = {c: np.r_[rng.normal(0, 2.0, 6), np.zeros(dim - 6)] for c in corpora}
    mu_t = {t: np.r_[np.zeros(24), rng.normal(0, 0.35, dim - 24)] for t in attacks}
    det = np.zeros(dim)
    det[10] = 2.0
    X, y, group, corpus, attack = [], [], [], [], []
    for c in corpora:
        for s in range(subjects):
            g = f"{c.lower()}_s{s}"
            subj = rng.normal(0, 0.3, dim)
            for lab in ["bonafide", *attacks]:
                for _ in range(frames):
                    v = mu_c[c] + subj + rng.normal(0, 0.5, dim)
                    if lab != "bonafide":
                        v = v + det + mu_t[lab]
                    X.append(v)
                    y.append(int(lab != "bonafide"))
                    group.append(g)
                    corpus.append(c)
                    attack.append(lab)
    return dict(X=np.array(X, np.float32), y=np.array(y), group=np.array(group),
                corpus=np.array(corpus), attack_type=np.array(attack))


def write(path, **kw):
    np.savez(path, **make(**kw))
    return path
