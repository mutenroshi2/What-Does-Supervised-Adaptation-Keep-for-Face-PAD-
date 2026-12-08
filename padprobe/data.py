"""Feature files and labels.

A features file is an .npz holding at least ``X`` (N, D). Every other per-row
array (target, group, corpus, attack type, ...) can live in the same .npz or in
a row-aligned CSV passed with ``labels=``. Column names are chosen by the
caller, so nothing about face PAD is hard-coded:

    nuisance  the attribute you suspect the model should NOT rely on
              (corpus / dataset, sensor, session, ...)
    task      the attribute you hope the model keeps
              (attack type, PAI species, deepfake method, ...)
    target    binary detection label, 0 = bona fide, 1 = attack
    group     subject (or source-video) id; all splits are disjoint on it
"""

import csv
import json
from dataclasses import dataclass

import numpy as np


@dataclass
class Data:
    X: np.ndarray          # (N, D) float32, L2-normalised by default
    y: np.ndarray          # (N,) int, 0 = bona fide, 1 = attack
    group: np.ndarray      # (N,) str, subject / source id
    nuisance: np.ndarray   # (N,) str
    task: np.ndarray       # (N,) str (ignored where y == 0)
    nuisance_name: str = "nuisance"
    task_name: str = "task"

    def __len__(self):
        return len(self.y)

    def subset(self, idx):
        return Data(self.X[idx], self.y[idx], self.group[idx], self.nuisance[idx],
                    self.task[idx], self.nuisance_name, self.task_name)


def _read_columns(features, labels=None):
    d = np.load(features, allow_pickle=True)
    if "X" not in d.files:
        raise KeyError(f"{features}: no 'X' array (found {d.files})")
    cols = {k: d[k] for k in d.files}
    if labels:
        with open(labels, newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != len(cols["X"]):
            raise ValueError(f"{labels} has {len(rows)} rows but X has {len(cols['X'])}; "
                             "the CSV must be row-aligned with X")
        for k in rows[0]:
            cols[k] = np.array([r[k] for r in rows])
    return cols


def _column(cols, name, what):
    if name not in cols:
        avail = sorted(k for k in cols if k != "X")
        raise KeyError(f"{what} column '{name}' not found; available: {avail}")
    return np.asarray(cols[name])


def _apply_map(values, mapping):
    if mapping is None:
        return values
    if isinstance(mapping, str):
        with open(mapping) as f:
            mapping = json.load(f)
    return np.array([mapping.get(v, v) for v in values])


def load(features, nuisance, task, labels=None, target="y", group="group",
         nuisance_map=None, task_map=None, nuisance_from_group=False, normalize=True):
    """Load a features file into a :class:`Data`.

    nuisance_from_group  derive the nuisance label from the group prefix
                         ('oulu_u12' -> 'oulu'), as in the BIOSIG paper.
    *_map                dict or JSON file mapping raw labels to canonical ones,
                         e.g. {"oulu_print": "print", "casia_screen": "replay"}.
    """
    cols = _read_columns(features, labels)
    X = np.asarray(cols["X"], dtype=np.float32)
    if normalize:
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    y = _column(cols, target, "target").astype(int)
    bad = set(np.unique(y)) - {0, 1}
    if bad:
        raise ValueError(f"target '{target}' must be 0/1 (0 = bona fide); found {sorted(bad)}")
    grp = _column(cols, group, "group").astype(str)
    if nuisance_from_group:
        nu, nu_name = np.array([g.split("_")[0] for g in grp]), "group-prefix"
    else:
        nu, nu_name = _column(cols, nuisance, "nuisance").astype(str), nuisance
    ta = _column(cols, task, "task").astype(str)
    return Data(X, y, grp, _apply_map(nu, nuisance_map), _apply_map(ta, task_map),
                nu_name, task)


def cell_table(data, task_values=None):
    """Attack counts per (nuisance, task) cell, as printable text."""
    atk = data.y == 1
    tv = sorted(set(data.task[atk])) if task_values is None else list(task_values)
    nus = sorted(set(data.nuisance[atk]))
    w = max([len(n) for n in nus] + [len(data.nuisance_name)]) + 2
    lines = [f"{data.nuisance_name:<{w}}" + "".join(f"{t:>12}" for t in tv)]
    for n in nus:
        m = atk & (data.nuisance == n)
        lines.append(f"{n:<{w}}" + "".join(f"{int((m & (data.task == t)).sum()):>12}" for t in tv))
    return "\n".join(lines)
