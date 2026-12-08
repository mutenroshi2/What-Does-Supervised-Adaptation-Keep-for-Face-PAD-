"""Core analysis: how linearly recoverable are the nuisance and task labels,
before and after a detection head is trained on top?

Representations:
    frozen       the features as given
    random-init  untrained MLP2 head (controls for the transformation alone)
    linear / mlp1 / mlp2   detection-supervised heads, penultimate activation

Δ = R_nuisance - R_task, paired within each seed. Δ > 0 means the nuisance
is easier to read out than the task.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from ..data import cell_table
from ..design import crossed_cells, subject_split, task_values_for
from ..heads import embed, train_head, untrained
from ..probes import pairwise_probe
from ..report import fmt, ms, save_json, summarize, table

REPS = ("frozen", "random-init", "linear", "mlp1", "mlp2")


def _probe_set(data, idx, tv, rng, cfg):
    atk = idx[(data.y[idx] == 1) & np.isin(data.task[idx], tv)]
    return crossed_cells(atk, data.nuisance, data.task, tv, rng, cfg.cell_n)


def _too_small(data, tv, cfg, n):
    raise SystemExit(
        f"crossed probe set has {n} samples (< min_probe={cfg.min_probe}).\n"
        f"Attack counts per cell:\n{cell_table(data, tv)}\n"
        "Every nuisance value needs every task value. Restrict --task-values, "
        "or lower --min-probe for small datasets.")


def _probe_rows(reps, data, pi, seed):
    rows = {}
    for name, (Z, auc) in reps.items():
        rn = pairwise_probe(Z, data.nuisance[pi], data.group[pi], seed)
        rt = pairwise_probe(Z, data.task[pi], data.group[pi], seed)
        rows[name] = dict(nuisance=rn, task=rt, delta=rn - rt, auc=auc)
    return rows


def run_seed(data, seed, cfg, exclude=None, reps=REPS):
    rng = np.random.default_rng(seed)
    tv = task_values_for(data, cfg.task_values)
    pool = None if exclude is None else np.where(data.nuisance != exclude)[0]
    head, held = subject_split(data, cfg.head_frac, seed, pool)
    pi, kept = _probe_set(data, held, tv, rng, cfg)
    if len(pi) < cfg.min_probe:
        return None

    out = {}
    if "frozen" in reps:
        out["frozen"] = (data.X[pi], np.nan)
    if "random-init" in reps:
        m = untrained(data.X.shape[1], "mlp2", seed, cfg.train)
        out["random-init"] = (embed(m, data.X[pi], cfg.train)[0], np.nan)
    for arch in ("linear", "mlp1", "mlp2"):
        if arch not in reps:
            continue
        m = train_head(data.X[head], data.y[head], arch, seed, cfg.train)
        _, logits = embed(m, data.X[held], cfg.train)
        auc = roc_auc_score(data.y[held], logits) if len(set(data.y[held])) == 2 else np.nan
        out[arch] = (embed(m, data.X[pi], cfg.train)[0], auc)
    return dict(seed=seed, rows=_probe_rows(out, data, pi, seed), n_probe=int(len(pi)),
                kept=kept, cell=int(len(pi) // (len(kept) * len(tv))),
                min_groups=min_groups(data, pi))


def min_groups(data, pi):
    """Fewest distinct subjects behind any nuisance value in the probe set."""
    return int(min(len(set(data.group[pi][data.nuisance[pi] == v])) for v in set(data.nuisance[pi])))


def warn_small(n):
    if n < 10:
        print(f"WARNING: only {n} subjects behind some nuisance value in the probe set. "
              "Subject-disjoint probes are noisy at this size (large sd, values below 0). "
              "Use more subjects, --head-frac 0.3, or read 'padprobe probe' instead.")


def summarise(results):
    reps = list(results[0]["rows"])
    s = {}
    for r in reps:
        get = lambda k: [res["rows"][r][k] for res in results]
        d = np.asarray(get("delta"), float)
        s[r] = dict(nuisance=summarize(get("nuisance")), task=summarize(get("task")),
                    delta=summarize(d), auc=summarize(get("auc")),
                    delta_positive=f"{int((d > 0).sum())}/{int((~np.isnan(d)).sum())}")
    return s


def print_summary(s, results, data, title):
    rows = []
    for r, v in s.items():
        rows.append([r, fmt(v["auc"]["mean"], nd=4), ms(v["nuisance"]), ms(v["task"]),
                     ms(v["delta"], signed=True),
                     f"[{fmt(v['delta']['min'], True)}, {fmt(v['delta']['max'], True)}]",
                     v["delta_positive"]])
    r0 = results[0]
    print(table(["representation", "det AUC", f"R {data.nuisance_name}", f"R {data.task_name}",
                 "Δ mean ± sd", "Δ [min, max]", "Δ>0"], rows,
                f"{title}   ({len(results)} seeds, {len(r0['kept'])} {data.nuisance_name} "
                f"values, {r0['cell']}/cell, >= {min(r['min_groups'] for r in results)} "
                f"subjects/value)"))
    warn_small(min(r["min_groups"] for r in results))


def run(data, cfg, lodo=False):
    tv = task_values_for(data, cfg.task_values)
    print(f"crossed design: {data.nuisance_name} x {data.task_name} {tv}")
    res = [r for r in (run_seed(data, s, cfg) for s in cfg.seed_list) if r]
    if not res:
        _too_small(data, tv, cfg, 0)
    out = {"main": summarise(res), "kept": res[0]["kept"], "task_values": tv}
    print_summary(out["main"], res, data, "ASYMMETRY  (heads trained on all nuisance values)")
    if lodo:
        out["lodo"] = {}
        for v in sorted(set(data.nuisance)):
            rr = [r for r in (run_seed(data, s, cfg, exclude=v) for s in cfg.seed_list) if r]
            if rr:
                out["lodo"][v] = summarise(rr)
                print_summary(out["lodo"][v], rr, data, f"LODO  heads trained WITHOUT {v}")
    print("\nR = 2*balanced_acc - 1 on 2-way balanced, subject-disjoint linear probes.")
    print("Δ = R_nuisance - R_task, paired per seed. det AUC is on held-out subjects.")
    save_json(out, cfg.out, "asymmetry")
    return out


def probe_only(datasets, cfg, names=None):
    """Probe several feature files (e.g. pretrained vs fine-tuned) without
    training anything. The probe set is the crossed design over ALL attacks."""
    names = names or [f"features{i}" for i in range(len(datasets))]
    rows, out = [], {}
    for name, data in zip(names, datasets):
        tv = task_values_for(data, cfg.task_values)
        per = []
        for seed in cfg.seed_list:
            rng = np.random.default_rng(seed)
            pi, _ = _probe_set(data, np.arange(len(data)), tv, rng, cfg)
            if len(pi) < cfg.min_probe:
                continue
            per.append(_probe_rows({"x": (data.X[pi], np.nan)}, data, pi, seed)["x"])
            ming = min_groups(data, pi)
        if not per:
            _too_small(data, tv, cfg, 0)
        warn_small(ming)
        s = {k: summarize([p[k] for p in per]) for k in ("nuisance", "task", "delta")}
        out[name] = s
        rows.append([name, ms(s["nuisance"]), ms(s["task"]), ms(s["delta"], signed=True)])
    d0 = datasets[0]
    print(table(["features", f"R {d0.nuisance_name}", f"R {d0.task_name}", "Δ"], rows,
                f"PROBE  ({cfg.seeds} seeds, no heads trained)"))
    save_json(out, cfg.out, "probe")
    return out
