# padprobe

**What does your detector's representation encode besides the thing it was trained to detect?**

`padprobe` measures how linearly recoverable two labels are from a model's features:

- the **nuisance**, something you suspect the model picks up on, such as the dataset or corpus, the sensor or the session
- the **task**, something you hope it keeps, such as the attack type, the PAI species or the deepfake method

It does this for the features as given, and again after detection heads are trained on top of them. The headline number is

```
Δ = R_nuisance − R_task        R = 2 · balanced accuracy − 1   (0 = chance, 1 = perfect)
```

Δ > 0 means the representation tells you *which dataset an image came from* more easily than *which attack it is*.

This repository accompanies the BIOSIG 2026 paper *What Does Supervised Adaptation Keep for Face PAD?* The scripts that produced the paper's numbers are in [`paper/`](paper/README.md).

## Install

```bash
pip install -e .                 # core: numpy, scikit-learn, torch
pip install -e ".[extract]"      # + image feature extraction (transformers, timm, open_clip, torchvision)
```

## Quick start

```bash
padprobe demo --out demo.npz                       # synthetic data with a known answer
padprobe all demo.npz --task-values print,replay   # every analysis, about 4 min on CPU
```

On your own data:

```bash
# 1. images -> features (any model)
padprobe extract --manifest manifest.csv --model hf:facebook/dinov2-large --out feats.npz

# 2. analyses
padprobe asymmetry feats.npz --nuisance corpus --task attack_type --task-values print,replay
```

## Input

**Features file:** an `.npz` with `X` (N × D) plus one array per label. Labels can also come from a row-aligned CSV via `--labels labels.csv`.

| Column | Flag (default) | Meaning |
|---|---|---|
| target | `--target y` | 0 = bona fide, 1 = attack |
| group | `--group group` | subject or source-video id. All splits are disjoint on it. |
| nuisance | `--nuisance corpus` | the label you suspect |
| task | `--task attack_type` | the label you want kept. It is only read where target = 1. |

Useful options:

- `--task-values print,replay` restricts the crossed design to these task values.
- `--task-map map.json` and `--nuisance-map map.json` map raw labels to canonical ones. See [`examples/face_pad_task_map.json`](examples/face_pad_task_map.json).
- `--nuisance-from-group` takes the nuisance from the group prefix, so `oulu_u12` becomes `oulu`.

**Manifest for `extract`:** a CSV with a `path` column plus any label columns. All columns are copied into the `.npz`. See [`examples/manifest_example.csv`](examples/manifest_example.csv).

**Model specs for `extract`:**

| Spec | Example |
|---|---|
| `hf:<repo>` | `hf:facebook/dinov2-large` |
| `timm:<name>` | `timm:vit_base_patch16_224` |
| `open_clip:<arch>/<tag>` | `open_clip:ViT-L-14/openai` |
| `torchvision:<name>` | `torchvision:resnet50`, `torchvision:efficientnet_b4` |
| `py:<file>:<function>` | your own model, e.g. `py:examples/my_model.py:build` |

Images are used as given, so crop faces first if your model expects face crops.

**Other label pairs work the same way**, for example:

- sensor vs attack type
- deepfake generator vs source dataset
- session vs PAI species

## The crossed design (important)

Both probes are run on the same attack samples, under an **exactly crossed, equal-N** design. Every nuisance value must contain every task value, and every cell is subsampled to the same size. This makes the two labels statistically independent, so neither probe can win because of class imbalance.

`padprobe` prints the attack count per cell before it runs. If a value is missing a cell (for example, deepfakes exist in only one dataset), that nuisance value is dropped from the probe set. Use `--task-values` to choose task values that occur in several datasets.

Probes are linear and subject-disjoint. With fewer than about 10 subjects per nuisance value they get noisy and can even go below 0; `padprobe` warns when that happens.

## Auditing a trained model

To see what a fine-tuned detector has learned, extract its penultimate features with a `py:` adapter (template: [`examples/my_model.py`](examples/my_model.py)). Then compare against the pretrained backbone it started from:

```bash
padprobe probe feats_pretrained.npz feats_finetuned.npz --nuisance corpus --task attack_type \
    --task-values print,replay
```

`probe` trains nothing. It reports R_nuisance, R_task and Δ for each file side by side.

- If Δ grows after fine-tuning, the model has kept dataset identity and dropped attack-type structure.
- Run `asymmetry` on the fine-tuned features to see what further PAD heads do on top of it.

## Analyses

| Command | Question | How to read it |
|---|---|---|
| `probe` | What do these features encode? | Look at R and Δ per file. |
| `asymmetry` | Does a detection head shift the balance? | Rows run frozen → random-init → linear → mlp1 → mlp2. If Δ rises with depth, supervision drops task information first. Add `--lodo` to repeat with each nuisance value held out of head training. |
| `supervision` | Is the objective the cause? | The same head is trained on detect, task, multi or random labels. If random-sup ≈ detect-sup, fitting itself drives Δ, not the PAD objective. task-sup is a ceiling. |
| `bottleneck` | Is it compression? | Head width is varied. If Δ falls as width grows, compression is the cause; if it stays flat, it is not. |
| `spectral` | Where in the variance spectrum do the labels live? | Top-k PCs and PC bands. If the nuisance saturates at small k, it sits in the dominant directions. |
| `inlp` | Does the nuisance matter for generalisation? | Leave-one-nuisance-value-out detection, after removing nuisance directions (INLP) vs random or top-PC directions. If INLP hurts and random does not, those directions carry detection signal. |
| `unseen` | Does auxiliary task supervision help on unseen attacks? | Leave-one-task-value-out, comparing a detect-only head with a detect + task head. |
| `all` | Everything except `probe` and `extract`. | |

Defaults follow the paper:

- 5 seeds and a 50/50 subject split
- probes trained and tested on a 60/40 split
- AdamW with lr 1e-3, weight decay 1e-4, 40 epochs, batch 256
- MLP2 head = d→512→256→1

Each command prints mean ± sd over seeds and writes JSON to `--out` (default `results/`).

## Python API

```python
from padprobe import Config, TrainConfig, load
from padprobe.analyses import asymmetry, spectral

data = load("feats.npz", nuisance="corpus", task="attack_type")
cfg = Config(seeds=5, task_values=["print", "replay"], train=TrainConfig(epochs=40))
res = asymmetry.run(data, cfg)
res["main"]["mlp2"]["delta"]          # {'mean': ..., 'std': ..., 'min': ..., 'max': ..., 'n': 5}
```

## Tests

```bash
pip install -e ".[test]" && pytest -q      # about 10 s on CPU, synthetic data
```

## Citation

```bibtex
@inproceedings{mudgalgundurao2026padprobe,
  title     = {What Does Supervised Adaptation Keep for Face {PAD}?},
  author    = {Mudgalgundurao, Raghavendra and Bours, Patrick and Schuch, Patrick and
               Ramachandra, Raghavendra and Raja, Kiran},
  booktitle = {Proceedings of the International Conference of the Biometrics Special Interest Group (BIOSIG)},
  series    = {Lecture Notes in Informatics},
  publisher = {Gesellschaft f{\"u}r Informatik},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
