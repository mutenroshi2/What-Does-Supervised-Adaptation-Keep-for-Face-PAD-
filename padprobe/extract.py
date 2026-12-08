"""Turn images into a features file with any model.

Manifest: a CSV with a `path` column plus any label columns (y, group, corpus,
attack_type, ...). Every column is copied into the output .npz unchanged.

Model specs:
    hf:<repo>                 transformers AutoModel (pooler output, else CLS)
    timm:<name>               timm model, classifier removed (pip install timm)
    open_clip:<arch>/<tag>    e.g. open_clip:ViT-L-14/openai
    torchvision:<name>        resnet50 | efficientnet_b4 (ImageNet weights)
    py:<file.py>:<function>   your own model; function(device) must return
                              (preprocess, forward): preprocess maps a PIL image
                              to a CHW tensor, forward maps a batch to (N, D)

Images are used as given: crop faces beforehand if your model expects crops
(the paper used MTCNN with a 0.2 margin, see paper/extract_features.py).
"""

import csv
import importlib.util
import os

import numpy as np


def _hf(name, dev):
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(name)
    m = AutoModel.from_pretrained(name).eval().to(dev)

    def fwd(x):
        out = m(pixel_values=x)
        p = getattr(out, "pooler_output", None)
        return p if p is not None else out.last_hidden_state[:, 0]
    return (lambda im: proc(images=im, return_tensors="pt")["pixel_values"][0]), fwd


def _timm(name, dev):
    import timm
    m = timm.create_model(name, pretrained=True, num_classes=0).eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=m)
    return timm.data.create_transform(**cfg), m


def _open_clip(name, dev):
    import open_clip
    arch, _, tag = name.partition("/")
    m, _, pre = open_clip.create_model_and_transforms(arch, pretrained=tag or "openai")
    m.eval().to(dev)
    return pre, m.encode_image


def _torchvision(name, dev):
    import torch
    from torchvision import models
    if name == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2
        net = models.resnet50(weights=w)
        net.fc = torch.nn.Identity()
    elif name == "efficientnet_b4":
        w = models.EfficientNet_B4_Weights.IMAGENET1K_V1
        net = models.efficientnet_b4(weights=w)
        net.classifier = torch.nn.Identity()
    else:
        raise SystemExit(f"torchvision:{name} not supported (resnet50 | efficientnet_b4)")
    return w.transforms(), net.eval().to(dev)


def _py(spec, dev):
    path, _, fn = spec.rpartition(":")
    if not path or not fn:
        raise SystemExit("py spec must be py:<file.py>:<function>")
    s = importlib.util.spec_from_file_location("padprobe_user_model", path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return getattr(mod, fn)(dev)


ADAPTERS = {"hf": _hf, "timm": _timm, "open_clip": _open_clip,
            "torchvision": _torchvision, "py": _py}


def build(spec, dev):
    kind, _, name = spec.partition(":")
    if kind not in ADAPTERS:
        raise SystemExit(f"unknown model spec '{spec}'; use one of {sorted(ADAPTERS)}")
    return ADAPTERS[kind](name, dev)


def extract(manifest, model, out, root=None, batch=64, device=None):
    import torch
    from PIL import Image

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "path" not in rows[0]:
        raise SystemExit(f"{manifest}: needs a 'path' column")
    preprocess, forward = build(model, dev)

    feats, ok = [], []
    for i in range(0, len(rows), batch):
        xs = []
        for r in rows[i:i + batch]:
            p = os.path.join(root, r["path"]) if root else r["path"]
            try:
                xs.append(preprocess(Image.open(p).convert("RGB")))
                ok.append(True)
            except Exception as e:  # keep going, report at the end
                print(f"[skip] {p}: {e}")
                ok.append(False)
        if xs:
            with torch.no_grad():
                feats.append(forward(torch.stack(xs).to(dev)).float().cpu().numpy())
        print(f"[extract] {min(i + batch, len(rows))}/{len(rows)}")
    ok = np.array(ok)
    X = np.concatenate(feats).reshape(int(ok.sum()), -1)
    cols = {k: np.array([r[k] for r, good in zip(rows, ok) if good]) for k in rows[0]}
    np.savez_compressed(out, X=X.astype(np.float32), model=model, **cols)
    print(f"[save] X={X.shape} -> {out}  (skipped {int((~ok).sum())})")
    return out
