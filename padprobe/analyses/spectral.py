"""Where in the variance spectrum do the two labels live?

PCA is fit (unsupervised) on rows outside the probe set, then:
  top-k   probe using only the k highest-variance components
  bands   probe using only components lo..hi (no cumulative confound)
If the nuisance saturates at small k while the task keeps rising, the nuisance
sits in dominant directions and any lossy transformation keeps it preferentially.
"""

import numpy as np
from sklearn.decomposition import PCA

from ..design import crossed_cells, task_values_for
from ..probes import pairwise_probe
from ..report import fmt, ms, save_json, summarize, table
from .asymmetry import _too_small


def default_ks(n):
    ks, k = [], 1
    while k < n:
        ks.append(k)
        k *= 2
    return ks + [n]


def default_bands(n):
    edges = [e for e in (0, 8, 32, 128, 384) if e < n] + [n]
    return list(zip(edges[:-1], edges[1:]))


def run(data, cfg, ks=None, bands=None, pca_fit=20000):
    tv = task_values_for(data, cfg.task_values)
    acc_k, acc_b, var, n_comp = {}, {}, None, None
    for seed in cfg.seed_list:
        rng = np.random.default_rng(seed)
        atk = np.where((data.y == 1) & np.isin(data.task, tv))[0]
        pi, _ = crossed_cells(atk, data.nuisance, data.task, tv, rng, cfg.cell_n)
        if len(pi) < cfg.min_probe:
            continue
        pool = np.setdiff1d(np.arange(len(data)), pi)
        fit = rng.choice(pool, min(pca_fit, len(pool)), replace=False)
        n_comp = min(data.X.shape[1], len(fit))
        if ks:
            n_comp = min(n_comp, max(ks))
        pca = PCA(n_components=n_comp, random_state=seed).fit(data.X[fit])
        var = np.cumsum(pca.explained_variance_ratio_) if var is None else var
        Z = pca.transform(data.X[pi])
        kk = [k for k in (ks or default_ks(n_comp)) if k <= n_comp]
        bb = [(lo, min(hi, n_comp)) for lo, hi in (bands or default_bands(n_comp)) if lo < n_comp]
        for key, cols, store in [(k, slice(0, k), acc_k) for k in kk] + \
                                [(b, slice(*b), acc_b) for b in bb]:
            rn = pairwise_probe(Z[:, cols], data.nuisance[pi], data.group[pi], seed)
            rt = pairwise_probe(Z[:, cols], data.task[pi], data.group[pi], seed)
            store.setdefault(key, []).append((rn, rt, rn - rt))
    if not acc_k:
        _too_small(data, tv, cfg, 0)

    def summ(store):
        return {k: {n: summarize([v[i] for v in vals])
                    for i, n in enumerate(("nuisance", "task", "delta"))} for k, vals in store.items()}

    sk, sb = summ(acc_k), summ(acc_b)
    nn, tn = data.nuisance_name, data.task_name
    print(table(["top-k", "var %", f"R {nn}", f"R {tn}", "Δ"],
                [[k, fmt(100 * var[k - 1], nd=1), ms(v["nuisance"]), ms(v["task"]),
                  ms(v["delta"], True)] for k, v in sk.items()], "A. CUMULATIVE TOP-k PCs"))
    print()
    print(table(["band (PC)", f"R {nn}", f"R {tn}", "Δ"],
                [[f"{lo + 1}-{hi}", ms(v["nuisance"]), ms(v["task"]), ms(v["delta"], True)]
                 for (lo, hi), v in sb.items()], "B. NON-OVERLAPPING BANDS"))
    out = {"topk": {str(k): v for k, v in sk.items()},
           "bands": {f"{lo + 1}-{hi}": v for (lo, hi), v in sb.items()},
           "cumvar": var, "n_components": n_comp}
    save_json(out, cfg.out, "spectral")
    return out
