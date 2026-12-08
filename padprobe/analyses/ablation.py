"""What causes the asymmetry: the objective, or the transformation itself?

supervision  holds data, splits and probes fixed and varies only the head's
             training objective (detect / task / multi / random labels).
bottleneck   varies the head width at fixed objective (detect and random).
"""

import numpy as np

from ..design import subject_split, task_values_for
from ..heads import embed, train_head, untrained
from ..probes import binary_probe, pairwise_probe
from ..report import ms, save_json, summarize, table
from .asymmetry import _probe_set, _too_small

OBJECTIVES = ("frozen", "random-init", "detect", "task", "multi", "random")


def _detect_probe_set(data, held, rng, per_value=400):
    """Bona fide vs attack, balanced per nuisance value."""
    sel = []
    for v in sorted(set(data.nuisance[held])):
        for lab in (0, 1):
            m = held[(data.nuisance[held] == v) & (data.y[held] == lab)]
            if len(m):
                sel.append(rng.choice(m, min(per_value, len(m)), replace=False))
    return np.concatenate(sel) if sel else np.array([], int)


def _aux(data, tv):
    code = {t: i for i, t in enumerate(tv)}
    return np.array([code.get(t, -1) if y == 1 else -1 for t, y in zip(data.task, data.y)])


def supervision(data, cfg, arch="mlp2"):
    tv = task_values_for(data, cfg.task_values)
    aux = _aux(data, tv)
    per = []
    for seed in cfg.seed_list:
        rng = np.random.default_rng(seed)
        head, held = subject_split(data, cfg.head_frac, seed)
        pi, _ = _probe_set(data, held, tv, rng, cfg)
        ppi = _detect_probe_set(data, held, rng)
        if len(pi) < cfg.min_probe:
            continue
        rows = {}
        for obj in OBJECTIVES:
            if obj == "frozen":
                Zc, Zp = data.X[pi], data.X[ppi]
            else:
                m = (untrained(data.X.shape[1], arch, seed, cfg.train) if obj == "random-init"
                     else train_head(data.X[head], data.y[head], arch, seed, cfg.train,
                                     objective=obj, aux=aux[head]))
                Zc, Zp = embed(m, data.X[pi], cfg.train)[0], embed(m, data.X[ppi], cfg.train)[0]
            rn = pairwise_probe(Zc, data.nuisance[pi], data.group[pi], seed)
            rt = pairwise_probe(Zc, data.task[pi], data.group[pi], seed)
            rd = binary_probe(Zp, data.y[ppi], data.group[ppi], seed)
            rows[obj] = dict(detect=rd, nuisance=rn, task=rt, delta=rn - rt)
        per.append(rows)
    if not per:
        _too_small(data, tv, cfg, 0)
    s = {o: {k: summarize([p[o][k] for p in per]) for k in ("detect", "nuisance", "task", "delta")}
         for o in OBJECTIVES}
    print(table(["objective", "R detect", f"R {data.nuisance_name}", f"R {data.task_name}", "Δ"],
                [[o + ("" if o in ("frozen", "random-init") else "-sup"), ms(v["detect"]),
                  ms(v["nuisance"]), ms(v["task"]), ms(v["delta"], True)] for o, v in s.items()],
                f"SUPERVISION ABLATION ({arch}, {len(per)} seeds)"))
    print("\ntask-sup is a ceiling (probing a task-trained head for task is circular).")
    print("random-sup ~ detect-sup  => fitting itself, not the detection objective, drives Δ.")
    save_json(s, cfg.out, "supervision")
    return s


def bottleneck(data, cfg, widths=(64, 128, 256, 512, 768)):
    """Head d -> w -> w (ReLU), trained on detect and on random labels."""
    tv = task_values_for(data, cfg.task_values)
    acc = {}
    for seed in cfg.seed_list:
        rng = np.random.default_rng(seed)
        head, held = subject_split(data, cfg.head_frac, seed)
        pi, _ = _probe_set(data, held, tv, rng, cfg)
        if len(pi) < cfg.min_probe:
            continue
        for w in widths:
            for obj in ("detect", "random"):
                m = train_head(data.X[head], data.y[head], ((w, w), True), seed, cfg.train,
                               objective=obj)
                Z = embed(m, data.X[pi], cfg.train)[0]
                rn = pairwise_probe(Z, data.nuisance[pi], data.group[pi], seed)
                rt = pairwise_probe(Z, data.task[pi], data.group[pi], seed)
                acc.setdefault(f"{w}/{obj}", []).append((rn, rt, rn - rt))
    if not acc:
        _too_small(data, tv, cfg, 0)
    s = {k: {n: summarize([v[i] for v in vals]) for i, n in enumerate(("nuisance", "task", "delta"))}
         for k, vals in acc.items()}
    print(table(["width/objective", f"R {data.nuisance_name}", f"R {data.task_name}", "Δ"],
                [[k, ms(v["nuisance"]), ms(v["task"]), ms(v["delta"], True)] for k, v in s.items()],
                "BOTTLENECK SWEEP"))
    print("\nΔ falling as width grows => compression drives it. Flat => it does not.")
    save_json(s, cfg.out, "bottleneck")
    return s
