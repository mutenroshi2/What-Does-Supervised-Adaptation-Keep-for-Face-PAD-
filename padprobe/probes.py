"""Linear probes. Every probe is 2-way and balanced, so values are comparable
across labels with different numbers of classes.

Recoverability R = 2 * balanced_accuracy - 1  (0 = chance, 1 = perfect).
"""

import itertools

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


def binary_probe(Z, labels, groups, seed, test_size=0.4):
    """Subject-disjoint l2-regularised logistic probe on a 2-class problem."""
    if len(set(labels)) != 2 or Z.shape[1] < 1:
        return np.nan
    try:
        tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed)
                      .split(Z, labels, groups=groups))
    except ValueError:
        return np.nan
    if len(set(labels[tr])) < 2 or len(set(labels[te])) < 2:
        return np.nan
    sc = StandardScaler().fit(Z[tr])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(Z[tr]), labels[tr])
    ba = balanced_accuracy_score(labels[te], clf.predict(sc.transform(Z[te])))
    return 2 * ba - 1


def pairwise_probe(Z, labels, groups, seed):
    """Mean R over all C(k,2) label pairs. Identical to binary_probe for k = 2."""
    out = []
    for a, b in itertools.combinations(sorted(set(labels)), 2):
        m = np.isin(labels, [a, b])
        v = binary_probe(Z[m], labels[m], groups[m], seed)
        if not np.isnan(v):
            out.append(v)
    return float(np.mean(out)) if out else np.nan
