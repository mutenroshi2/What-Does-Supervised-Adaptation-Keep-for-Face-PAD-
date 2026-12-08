"""padprobe command line.

    padprobe extract    --manifest m.csv --model hf:facebook/dinov2-large --out f.npz
    padprobe probe      f_pretrained.npz f_finetuned.npz   --nuisance corpus --task attack_type
    padprobe asymmetry  f.npz --nuisance corpus --task attack_type [--lodo]
    padprobe supervision | bottleneck | spectral | inlp | unseen   f.npz ...
    padprobe all        f.npz ...        (everything except extract/probe)
    padprobe demo       --out demo.npz   (synthetic data with a known answer)
"""

import argparse
import sys

from . import data as D
from .analyses import ablation, asymmetry, interventions, spectral
from .config import Config
from .heads import TrainConfig

ANALYSES = ("asymmetry", "supervision", "bottleneck", "spectral", "inlp", "unseen")


def _ints(s):
    return [int(v) for v in s.split(",")] if s else None


def _label_args(p):
    g = p.add_argument_group("labels")
    g.add_argument("--nuisance", default="corpus",
                   help="column you suspect the model should NOT rely on (default: corpus)")
    g.add_argument("--task", default="attack_type",
                   help="column you hope the model keeps (default: attack_type)")
    g.add_argument("--target", default="y", help="binary column, 0 = bona fide (default: y)")
    g.add_argument("--group", default="group", help="subject / source id column (default: group)")
    g.add_argument("--labels", help="row-aligned CSV with label columns, if not in the .npz")
    g.add_argument("--task-map", help="JSON mapping raw task labels to canonical ones")
    g.add_argument("--nuisance-map", help="JSON mapping raw nuisance labels to canonical ones")
    g.add_argument("--nuisance-from-group", action="store_true",
                   help="nuisance = group prefix before the first '_' (paper convention)")
    g.add_argument("--task-values", help="comma list of task values in the crossed design, "
                   "e.g. print,replay (default: all)")


def _run_args(p):
    g = p.add_argument_group("run")
    g.add_argument("--seeds", type=int, default=5)
    g.add_argument("--epochs", type=int, default=40)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--batch", type=int, default=256)
    g.add_argument("--head-frac", type=float, default=0.5)
    g.add_argument("--cell-n", type=int, default=None)
    g.add_argument("--min-probe", type=int, default=200)
    g.add_argument("--device", default=None)
    g.add_argument("--out", default="results", help="directory for JSON results")
    g.add_argument("--lodo", action="store_true", help="asymmetry: also leave each nuisance value out")
    g.add_argument("--widths", default="64,128,256,512,768", help="bottleneck widths")
    g.add_argument("--ranks", default="8,32,64,128", help="inlp ranks")
    g.add_argument("--ks", default=None, help="spectral top-k list (default: powers of 2)")


def _load(path, a):
    return D.load(path, a.nuisance, a.task, labels=a.labels, target=a.target, group=a.group,
                  nuisance_map=a.nuisance_map, task_map=a.task_map,
                  nuisance_from_group=a.nuisance_from_group)


def _cfg(a):
    return Config(seeds=a.seeds, head_frac=a.head_frac, cell_n=a.cell_n,
                  task_values=a.task_values.split(",") if a.task_values else None,
                  min_probe=a.min_probe, out=a.out,
                  train=TrainConfig(epochs=a.epochs, lr=a.lr, batch=a.batch, device=a.device))


def _dispatch(name, data, cfg, a):
    if name == "asymmetry":
        return asymmetry.run(data, cfg, lodo=a.lodo)
    if name == "supervision":
        return ablation.supervision(data, cfg)
    if name == "bottleneck":
        return ablation.bottleneck(data, cfg, widths=_ints(a.widths))
    if name == "spectral":
        return spectral.run(data, cfg, ks=_ints(a.ks))
    if name == "inlp":
        return interventions.inlp(data, cfg, ranks=_ints(a.ranks))
    if name == "unseen":
        return interventions.unseen(data, cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="padprobe", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="images -> features file")
    e.add_argument("--manifest", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--root", default=None, help="prefix for relative paths in the manifest")
    e.add_argument("--batch", type=int, default=64)
    e.add_argument("--device", default=None)

    pr = sub.add_parser("probe", help="probe one or more feature files, no heads trained")
    pr.add_argument("features", nargs="+")
    _label_args(pr)
    _run_args(pr)

    for name in (*ANALYSES, "all"):
        p = sub.add_parser(name)
        p.add_argument("features")
        _label_args(p)
        _run_args(p)

    dm = sub.add_parser("demo", help="write synthetic features with a known answer")
    dm.add_argument("--out", default="demo.npz")

    a = ap.parse_args(argv)
    if a.cmd == "extract":
        from .extract import extract
        extract(a.manifest, a.model, a.out, a.root, a.batch, a.device)
    elif a.cmd == "demo":
        from .synthetic import write
        print(f"wrote {write(a.out)}  (nuisance=corpus, task=attack_type)")
    elif a.cmd == "probe":
        asymmetry.probe_only([_load(f, a) for f in a.features], _cfg(a), names=a.features)
    else:
        data, cfg = _load(a.features, a), _cfg(a)
        print(f"{a.features}: X={data.X.shape}  bona fide={(data.y == 0).sum()}  "
              f"attack={(data.y == 1).sum()}  device={cfg.train.dev}")
        print(D.cell_table(data, cfg.task_values), "\n")
        for name in (ANALYSES if a.cmd == "all" else [a.cmd]):
            _dispatch(name, data, cfg, a)
            print()
        if cfg.out:
            print(f"JSON results in {cfg.out}/")


if __name__ == "__main__":
    sys.exit(main())
