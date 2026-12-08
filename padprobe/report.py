"""Summaries over seeds, plain-text tables and JSON output."""

import json
import os

import numpy as np


def summarize(values):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return dict(mean=np.nan, std=np.nan, min=np.nan, max=np.nan, n=0)
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                min=float(v.min()), max=float(v.max()), n=int(len(v)))


def bootstrap_ci(values, rng=None, n_boot=5000):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    rng = rng or np.random.default_rng(0)
    boots = rng.choice(v, (n_boot, len(v)), replace=True).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def fmt(x, signed=False, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def ms(s, signed=False):
    """'mean ± std' from a summarize() dict."""
    if s["n"] == 0:
        return "-"
    return f"{fmt(s['mean'], signed)} ± {s['std']:.3f}"


def table(headers, rows, title=None):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) + 2
              for i, h in enumerate(headers)]
    line = "-" * sum(widths)
    out = []
    if title:
        out += ["=" * len(line), title, "=" * len(line)]
    out.append("".join(f"{h:<{widths[0]}}" if i == 0 else f"{h:>{widths[i]}}"
                       for i, h in enumerate(headers)))
    out.append(line)
    for r in rows:
        out.append("".join(f"{str(c):<{widths[0]}}" if i == 0 else f"{str(c):>{widths[i]}}"
                           for i, c in enumerate(r)))
    return "\n".join(out)


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(obj, out_dir, name):
    if not out_dir:
        return None
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)
    return path
