#!/usr/bin/env python3
"""
extract_features.py — extract frozen backbone features ONCE (with face-crop +
attack-type labels) and cache to .npz. All downstream experiments (probing,
spectral analysis, supervision ablations) read this cache and run in seconds.
Decouples the expensive crop+encode pass from cheap experimentation.

Attack TYPE labels are required for leave-one-attack-type-out protocols. Types are
given explicitly so nothing is guessed from folder structure.

Backbones: clip | dinov2 | resnet | efficientnet
  clip          open_clip, --clip-model e.g. ViT-L-14, --clip-pretrained openai
  dinov2        HF transformers (or torch.hub), --clip-model e.g. dinov2_vitl14
  resnet        torchvision ResNet-50 IMAGENET1K_V2   -> 2048-d, 224px
  efficientnet  torchvision EfficientNet-B4 IMAGENET1K_V1 -> 1792-d, 380px
(--clip-model / --clip-pretrained are ignored for the torchvision backbones.)

NOTE on cross-backbone comparability: feature dimensionality differs
(768 / 1024 / 1792 / 2048) and so does native input resolution. Compare at matched
VARIANCE-EXPLAINED rather than matched component count, and state the resolution
difference as a limitation.

Usage:
    python extract_features.py --face-crop --output feats.npz \
      --genuine-physical <bonafide frames> \
      --genuine-digital  <FF++ original frames> \
      --attack print:physical:<print frames> \
      --attack deepfakes:digital:<FF++ Deepfakes frames>

Requires: numpy, pillow, torch, torchvision, open_clip_torch, facenet-pytorch
          (transformers for dinov2)
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# OULU-NPU frames: Phone_Session_User_File(_fNN).png -> 3rd field = subject.
# CASIA-FASD frames live under .../test_release_N/<video>/ -> test_release_N is
# the subject/session (the 3 videos inside are the same person). Group by that
# so genuine train/test are subject-disjoint. Everything else falls back to
# parent-dir grouping (per-video), fine for FF++.
_OULU_RE = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)(?:_|\.|$)")
_CASIA_RE = re.compile(r"((?:train|test)_release_\d+)", re.IGNORECASE)
# FF++ frames: original {id}_fNN.png, fake {target}_{source}_fNN.png. Group by
# the FIRST id (target/original identity) so a real video and every deepfake
# derived from it stay on the same split side (no identity leakage).
_FFPP_RE = re.compile(r"^(\d{3})(?:_\d{3})?_f\d+", re.IGNORECASE)
# SiW frames: NNN-S-T-M-Sess(_fNN).png -> leading NNN is the subject. The dash
# pattern distinguishes it from FF++ (underscore) same-width numeric ids.
_SIW_RE = re.compile(r"^(\d+)-\d+-\d+-\d+-\d+")
# Both MSU and Replay-Attack use clientNNN, so key them by dataset-specific
# tokens to avoid merging different people who share a client number.
#   MSU frames:   ..._android_SD_... (or printed_photo / ipad_video / iphone_video)
#   Replay frames: ..._session01_webcam_... / ..._highdef_/_mobile_/_enroll_
_CLIENT_RE = re.compile(r"(client\d+)", re.IGNORECASE)
_MSU_TOKENS = ("android_sd", "printed_photo", "ipad_video", "iphone_video")
_RMOBILE_TOKENS = ("mattescreen", "authenticate", "matteprint", "lighton", "lightoff")
_REPLAY_TOKENS = ("webcam", "highdef", "enroll", "adverse", "controlled")


def derive_group(path: Path) -> str:
    m = _OULU_RE.match(path.name)
    if m:
        return f"oulu_u{m.group(3)}"          # OULU subject
    c = _CASIA_RE.search(str(path))
    if c:
        return f"casia_{c.group(1).lower()}"  # CASIA subject/session
    sw = _SIW_RE.match(path.name)
    if sw:
        return f"siw_{sw.group(1)}"           # SiW subject (dash pattern)
    f = _FFPP_RE.match(path.name)
    if f:
        return f"ffpp_{f.group(1)}"           # FF++ target identity
    cl = _CLIENT_RE.search(path.name)
    if cl:
        low = path.name.lower()
        cid = cl.group(1).lower()
        if any(t in low for t in _MSU_TOKENS):
            return f"msu_{cid}"
        if any(t in low for t in _RMOBILE_TOKENS):
            return f"rmobile_{cid}"
        if any(t in low for t in _REPLAY_TOKENS):
            return f"replay_{cid}"
        return f"client_{cid}"                # unknown clientNNN source
    return str(path.parent)


# Native protocol split (train/dev/test/val) from the path, for benchmark
# comparability. Extractors write frames under <output>/<split>/... via --split.
_SPLIT_MAP = {"train": "train", "dev": "dev", "devel": "dev",
              "test": "test", "val": "val", "validation": "val"}


def derive_split(path: Path) -> str:
    s = str(path).lower()
    # CASIA: split is embedded in train_release_N / test_release_N
    if "train_release" in s:
        return "train"
    if "test_release" in s:
        return "test"
    for part in path.parts:
        sp = _SPLIT_MAP.get(part.lower())
        if sp:
            return sp
    return "unknown"


def list_images(root: Path):
    return [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]


def load_rgb(path: Path):
    from PIL import Image
    return Image.open(path).convert("RGB")


_MTCNN = {}


def _get_mtcnn():
    if "m" not in _MTCNN:
        import torch
        from facenet_pytorch import MTCNN
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _MTCNN["m"] = MTCNN(keep_all=False, select_largest=True,
                            post_process=False, device=dev)
        print(f"[mtcnn] loaded on {dev}")
    return _MTCNN["m"]


def face_crop(pil_img, margin: float):
    boxes, _ = _get_mtcnn().detect(pil_img)
    if boxes is None or len(boxes) == 0:
        return None
    x1, y1, x2, y2 = boxes[0]
    w, h = x2 - x1, y2 - y1
    mx, my = w * margin, h * margin
    W, H = pil_img.size
    box = (max(0, int(x1 - mx)), max(0, int(y1 - my)),
           min(W, int(x2 + mx)), min(H, int(y2 + my)))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return pil_img.crop(box)


_ENC = {}


def _build_encoder(backbone, model_name, pretrained):
    """Return (embed_fn, preprocess, device). embed_fn: batched tensor -> (N,D) L2-normed."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if backbone == "clip":
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained)
        model.eval().to(dev)
        print(f"[clip] {model_name}/{pretrained} on {dev}")

        def embed(x):
            e = model.encode_image(x)
            return e / e.norm(dim=-1, keepdim=True)
        return embed, preprocess, dev

    elif backbone == "dinov2":
        from torchvision import transforms
        # Prefer HF transformers (uses HF_HOME cache, no live GitHub hit); fall
        # back to torch.hub. Fail LOUDLY if neither works — never silently.
        model = None
        hf_map = {"dinov2_vits14": "facebook/dinov2-small",
                  "dinov2_vitb14": "facebook/dinov2-base",
                  "dinov2_vitl14": "facebook/dinov2-large",
                  "dinov2_vitg14": "facebook/dinov2-giant"}
        try:
            from transformers import AutoModel
            hf_name = hf_map.get(model_name, model_name)
            hf = AutoModel.from_pretrained(hf_name)
            hf.eval().to(dev)
            print(f"[dinov2] {hf_name} via transformers (CLS token) on {dev}")

            def embed(x):
                out = hf(pixel_values=x)
                e = out.pooler_output if out.pooler_output is not None \
                    else out.last_hidden_state[:, 0]  # CLS
                return e / e.norm(dim=-1, keepdim=True)
            model = hf
        except Exception as e_hf:
            try:
                import os
                local = os.environ.get("DINOV2_SRC")  # path to a local dinov2 clone
                if local:
                    model = torch.hub.load(local, model_name, source="local",
                                           trust_repo=True)
                    print(f"[dinov2] {model_name} via local clone {local} on {dev}")
                else:
                    model = torch.hub.load("facebookresearch/dinov2", model_name,
                                           trust_repo=True)
                    print(f"[dinov2] {model_name} via torch.hub (CLS token) on {dev}")
                model.eval().to(dev)

                def embed(x):
                    e = model(x)
                    return e / e.norm(dim=-1, keepdim=True)
            except Exception as e_hub:
                raise SystemExit(
                    f"DINOv2 load FAILED both ways.\n"
                    f"  transformers: {type(e_hf).__name__}: {e_hf}\n"
                    f"  torch.hub:    {type(e_hub).__name__}: {e_hub}\n"
                    f"Fix: pip install transformers, and pre-download "
                    f"'{hf_map.get(model_name, model_name)}' (set HF_HOME to your cache).")

        preprocess = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        return embed, preprocess, dev

    elif backbone in ("resnet", "efficientnet"):
        from torchvision import models
        # Pooled penultimate activations, L2-normed to match the clip/dinov2 path.
        # Each model uses its OWN torchvision transform (the practitioner-correct
        # choice), so input resolution differs across backbones — note as a
        # limitation when comparing.
        if backbone == "resnet":
            w = models.ResNet50_Weights.IMAGENET1K_V2
            net = models.resnet50(weights=w)
            net.fc = torch.nn.Identity()           # -> 2048-d
        else:
            w = models.EfficientNet_B4_Weights.IMAGENET1K_V1
            net = models.efficientnet_b4(weights=w)
            net.classifier = torch.nn.Identity()   # -> 1792-d
        net.eval().to(dev)
        preprocess = w.transforms()
        print(f"[{backbone}] {w} on {dev}")

        def embed(x):
            e = net(x)
            if e.ndim > 2:                          # safety if pooling is absent
                e = torch.flatten(torch.nn.functional.adaptive_avg_pool2d(e, 1), 1)
            return e / e.norm(dim=-1, keepdim=True)
        return embed, preprocess, dev

    raise SystemExit(f"unknown backbone '{backbone}' "
                     f"(choose clip|dinov2|resnet|efficientnet)")


def extract_features(paths, backbone, model_name, pretrained, batch=64,
                     do_crop=False, margin=0.2):
    import torch
    if "embed" not in _ENC:
        embed, preprocess, dev = _build_encoder(backbone, model_name, pretrained)
        _ENC.update(embed=embed, preprocess=preprocess, dev=dev)
    embed, preprocess, dev = _ENC["embed"], _ENC["preprocess"], _ENC["dev"]
    feats, ok = [], []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs, valid = [], []
            for p in paths[i:i + batch]:
                try:
                    raw = load_rgb(p)
                    if do_crop:
                        raw = face_crop(raw, margin)
                        if raw is None:
                            valid.append(False)
                            continue
                    imgs.append(preprocess(raw))
                    valid.append(True)
                except Exception:
                    valid.append(False)
            ok.extend(valid)
            if imgs:
                x = torch.stack(imgs).to(dev)
                feats.append(embed(x).cpu().numpy())
            if (i // batch) % 20 == 0:
                print(f"[{backbone}] {min(i + batch, len(paths))}/{len(paths)}")
    X = np.concatenate(feats).astype(np.float32) if feats else np.empty((0, 0), np.float32)
    return X, np.array(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genuine-physical", action="append", default=[], type=Path,
                    help="repeatable — pool genuine physical across datasets")
    ap.add_argument("--genuine-digital", action="append", default=[], type=Path,
                    help="repeatable — pool genuine digital across datasets")
    ap.add_argument("--attack", action="append", default=[],
                    help="repeatable  name:family:DIR  (family = physical|digital)")
    ap.add_argument("--face-crop", action="store_true")
    ap.add_argument("--crop-margin", type=float, default=0.2)
    ap.add_argument("--backbone", default="clip",
                    choices=["clip", "dinov2", "resnet", "efficientnet"])
    ap.add_argument("--clip-model", default="ViT-B-32-quickgelu",
                    help="clip: open_clip name (e.g. ViT-L-14) | dinov2: hub name "
                         "(e.g. dinov2_vitl14) | ignored for resnet/efficientnet")
    ap.add_argument("--clip-pretrained", default="openai",
                    help="clip only; ignored for dinov2/resnet/efficientnet")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap images per directory (smoke-testing only)")
    ap.add_argument("--output", default="feats.npz", type=Path)
    args = ap.parse_args()

    # build (path, label, family, type, group, split)
    recs = []
    def add(root, label, family, typ):
        if root is None:
            return
        root = Path(root)
        if not root.is_dir():
            sys.exit(f"not a directory: {root}")
        imgs = list_images(root)
        if not imgs:
            sys.exit(f"no images under {root}")
        if args.limit:
            imgs = imgs[:args.limit]
        for p in imgs:
            recs.append((p, label, family, typ, derive_group(p), derive_split(p)))
        print(f"[data] {typ:<10} {family:<9} {len(imgs):>6}  {root}")

    for gp in args.genuine_physical:
        add(gp, 0, "physical", "genuine")
    for gd in args.genuine_digital:
        add(gd, 0, "digital", "genuine")
    for spec in args.attack:
        try:
            name, family, d = spec.split(":", 2)
        except ValueError:
            sys.exit(f"bad --attack '{spec}', expected name:family:DIR")
        if family not in ("physical", "digital"):
            sys.exit(f"family must be physical|digital, got '{family}'")
        add(Path(d), 1, family, name)

    if not recs:
        sys.exit("no data given")

    paths = [r[0] for r in recs]
    X, ok = extract_features(paths, args.backbone, args.clip_model, args.clip_pretrained,
                             do_crop=args.face_crop, margin=args.crop_margin)
    recs = [r for r, k in zip(recs, ok) if k]
    if len(recs) == 0:
        sys.exit("FATAL: 0 usable images — the encoder or face-crop dropped ALL "
                 "inputs. This is almost never 'no faces'; check the backbone "
                 "loaded (look for the [clip]/[dinov2]/[resnet]/[efficientnet] line "
                 "above) and that --face-crop isn't failing on every image.")
    if len(recs) != len(X):
        sys.exit("feature/record mismatch")
    if len(recs) < 0.5 * len(paths):
        print(f"[warn] dropped >50% of inputs ({len(paths)-len(recs)}/{len(paths)}) "
              "— check backbone/crop before trusting this cache")

    from collections import Counter
    dropped = len(paths) - len(recs)
    print(f"[data] usable {len(recs)}  (dropped {dropped} unreadable/no-face)")
    print(f"[data] types: {dict(Counter(r[3] for r in recs))}")
    n_oulu_subj = len({r[4] for r in recs if r[4].startswith("oulu_u")})
    n_casia_subj = len({r[4] for r in recs if r[4].startswith("casia_")})
    if n_oulu_subj:
        print(f"[group] OULU grouped by subject: {n_oulu_subj} distinct users")
    if n_casia_subj:
        print(f"[group] CASIA grouped by subject: {n_casia_subj} distinct sessions")
    if n_oulu_subj or n_casia_subj:
        print("[group] subject-disjoint splits enforced")
    split_dist = dict(Counter(r[5] for r in recs))
    print(f"[split] native protocol splits: {split_dist}")
    if split_dist.get("unknown", 0) > 0:
        print(f"[split] WARNING: {split_dist['unknown']} frames have no train/dev/test "
              "in their path — extract them with --split to preserve protocol comparability")

    np.savez_compressed(
        args.output,
        X=X,
        y=np.array([r[1] for r in recs], dtype=np.int64),
        family=np.array([r[2] for r in recs]),
        type=np.array([r[3] for r in recs]),
        group=np.array([r[4] for r in recs]),
        split=np.array([r[5] for r in recs]),
        paths=np.array([str(r[0]) for r in recs]),
        clip=f"{args.backbone}:{args.clip_model}/{args.clip_pretrained}",
    )
    print(f"[save] {X.shape} features -> {args.output}")


if __name__ == "__main__":
    main()