"""Fast end-to-end checks on synthetic data (CPU, < 1 minute)."""

import csv
import json

import numpy as np
import pytest

from padprobe import Config, TrainConfig, load
from padprobe.analyses import ablation, asymmetry, interventions, spectral
from padprobe.cli import main
from padprobe.synthetic import make

TV = ["print", "replay"]


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "f.npz"
    np.savez(p, **make(subjects=16, frames=4))
    return str(p)


@pytest.fixture
def cfg(tmp_path):
    return Config(seeds=1, task_values=TV, min_probe=20, out=str(tmp_path),
                  train=TrainConfig(epochs=2, device="cpu"))


def test_load_and_maps(feats, tmp_path):
    m = tmp_path / "map.json"
    m.write_text(json.dumps({"print": "PRINT"}))
    d = load(feats, "corpus", "attack_type", task_map=str(m))
    assert d.X.shape[0] == len(d.y) and "PRINT" in set(d.task)
    assert np.allclose(np.linalg.norm(d.X, axis=1), 1, atol=1e-4)
    d2 = load(feats, None, "attack_type", nuisance_from_group=True)
    assert set(d2.nuisance) == {"a", "b", "c", "d"}


def test_labels_csv(feats, tmp_path):
    raw = np.load(feats)
    np.savez(tmp_path / "x.npz", X=raw["X"])
    with open(tmp_path / "l.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "group", "sensor", "pai"])
        w.writerows(zip(raw["y"], raw["group"], raw["corpus"], raw["attack_type"]))
    d = load(tmp_path / "x.npz", "sensor", "pai", labels=tmp_path / "l.csv")
    assert set(d.nuisance) == {"A", "B", "C", "D"}


def test_bad_target(tmp_path):
    np.savez(tmp_path / "b.npz", X=np.zeros((3, 2)), y=[0, 2, 1], group=list("abc"),
             corpus=list("aab"), attack_type=list("xyz"))
    with pytest.raises(ValueError):
        load(tmp_path / "b.npz", "corpus", "attack_type")


def test_asymmetry(feats, cfg):
    out = asymmetry.run(load(feats, "corpus", "attack_type"), cfg)
    assert set(out["main"]) == set(asymmetry.REPS)
    assert out["main"]["mlp2"]["auc"]["mean"] > 0.5


def test_probe_only(feats, cfg):
    d = load(feats, "corpus", "attack_type")
    out = asymmetry.probe_only([d, d], cfg, names=["a", "b"])
    assert out["a"]["nuisance"]["mean"] > 0.8


def test_spectral_finds_nuisance_in_top_pcs(feats, cfg):
    out = spectral.run(load(feats, "corpus", "attack_type"), cfg)
    top8 = out["topk"]["8"]
    assert top8["nuisance"]["mean"] > top8["task"]["mean"]


def test_ablations(feats, cfg):
    d = load(feats, "corpus", "attack_type")
    s = ablation.supervision(d, cfg)
    assert set(s) == set(ablation.OBJECTIVES)
    b = ablation.bottleneck(d, cfg, widths=(16, 32))
    assert "16/detect" in b and "32/random" in b


def test_interventions(feats, cfg):
    d = load(feats, "corpus", "attack_type")
    s = interventions.inlp(d, cfg, ranks=(3,), max_per_value=200, rec_n=300)
    assert {"baseline", "inlp/3", "random/3", "toppc/3"} <= set(s)
    u = interventions.unseen(d, cfg)
    assert "mean" in u


def test_inlp_removes_nuisance():
    rng = np.random.default_rng(0)
    lab = np.repeat(["a", "b"], 200)
    X = rng.normal(size=(400, 20))
    X[lab == "b", 0] += 3
    P = interventions.inlp_projection(X, lab, 1, 0)
    assert abs((X @ P)[:, 0][lab == "a"].mean() - (X @ P)[:, 0][lab == "b"].mean()) < 0.3


def test_cli_and_py_extract(tmp_path, monkeypatch):
    PIL = pytest.importorskip("PIL.Image")
    monkeypatch.chdir(tmp_path)
    rows = []
    for i in range(6):
        PIL.fromarray(np.full((8, 8, 3), i * 40, np.uint8)).save(tmp_path / f"{i}.png")
        rows.append(dict(path=f"{i}.png", y=i % 2, group=f"s{i}", corpus="A", attack_type="print"))
    with open("m.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "model.py").write_text(
        "import torch\n"
        "def build(device):\n"
        "    pre = lambda im: torch.tensor(__import__('numpy').asarray(im), dtype=torch.float32)"
        ".permute(2,0,1)/255\n"
        "    return pre, lambda x: x.mean((2, 3))\n")
    main(["extract", "--manifest", "m.csv", "--model", "py:model.py:build", "--out", "f.npz",
          "--device", "cpu"])
    z = np.load("f.npz")
    assert z["X"].shape == (6, 3) and list(z["corpus"]) == ["A"] * 6
    main(["demo", "--out", "demo.npz"])
    assert np.load("demo.npz")["X"].shape[1] == 64
