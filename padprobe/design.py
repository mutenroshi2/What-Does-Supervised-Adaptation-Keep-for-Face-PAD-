"""Subject-disjoint splits and the exactly-crossed, equal-N probe design."""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def subject_split(data, frac, seed, pool=None):
    """Split subjects: `frac` of the pool trains heads, every row whose subject is
    unseen in head training is held out (rows outside the pool included)."""
    pool = np.arange(len(data)) if pool is None else np.asarray(pool)
    tr, _ = next(GroupShuffleSplit(1, test_size=1 - frac, random_state=seed)
                 .split(pool, data.y[pool], groups=data.group[pool]))
    head = pool[tr]
    held = np.where(~np.isin(data.group, np.unique(data.group[head])))[0]
    return head, held


def task_values_for(data, task_values=None):
    if task_values:
        return list(task_values)
    return sorted(set(data.task[data.y == 1]))


def crossed_cells(idx, nuisance, task, task_values, rng, cell_n=None):
    """Keep nuisance values that have EVERY task value, then subsample each
    (nuisance, task) cell to the same size. Nuisance and task are then
    independent with uniform priors, so neither probe can win via class balance.

    Returns (indices, kept nuisance values). Empty if fewer than 2 nuisance
    values survive.
    """
    idx = np.asarray(idx)
    cells = {}
    for n in sorted(set(nuisance[idx])):
        for t in task_values:
            cells[(n, t)] = idx[(nuisance[idx] == n) & (task[idx] == t)]
    kept = [n for n in sorted({k[0] for k in cells})
            if all(len(cells[(n, t)]) for t in task_values)]
    if len(kept) < 2 or len(task_values) < 2:
        return np.array([], int), kept
    cells = {k: v for k, v in cells.items() if k[0] in kept}
    n = cell_n or min(len(v) for v in cells.values())
    sel = [rng.choice(v, n, replace=False) if len(v) > n else v for v in cells.values()]
    return np.concatenate(sel), kept
