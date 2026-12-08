"""
Extract FLIP (flip_mcl, CLIP ViT-B/16, FAS-adapted) features on YOUR crossed
dataset, dumped in your feats_*.npz format so your probing pipeline runs
unchanged. This lets you compare a PAD-SPECIALISED CLIP (FLIP) against your
generic-adapted CLIP.

Run from INSIDE the FLIP repo (needs their fas.py, clip, utils on the path):

    python extract_flip.py \
        --cache /path/feats_all_v2_clip.npz \
        --ckpt  /path/flip_mcl_OULU_0shot.pth \
        --img-root / \
        --out    feats_flip_mcl_oulu.npz

Reads image paths + labels from your existing cache (so selection/labels match
your analysis exactly), forward-passes each image through FLIP's CLIP encoder,
and saves X (512-d features), y, type, group, paths.

IMPORTANT -- preprocessing must match FLIP's training transform. This script
uses CLIP's own preprocess (224, CLIP mean/std) which is what flip_mcl's
clip.load returns. If FLIP's dataset.py uses a DIFFERENT transform (different
crop/resize), replace `preprocess` below with theirs, or features won't be
comparable. Verify against utils/dataset.py.
"""
import argparse, numpy as np, torch
from PIL import Image

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",required=True,help="your feats_*.npz for paths+labels")
    ap.add_argument("--ckpt",required=True,help="FLIP mcl checkpoint .pth")
    ap.add_argument("--img-root",default="/")
    ap.add_argument("--out",required=True)
    ap.add_argument("--method",default="flip_mcl",choices=["flip_mcl","flip_v"])
    ap.add_argument("--batch",type=int,default=64)
    a=ap.parse_args()
    dev="cuda" if torch.cuda.is_available() else "cpu"

    # --- build FLIP model exactly as their infer script does ---
    from fas import flip_mcl, flip_v
    import clip
    net = (flip_mcl() if a.method=="flip_mcl" else flip_v()).to(dev)
    ckpt=torch.load(a.ckpt, map_location=dev)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    net.load_state_dict(state)
    net.eval()
    print(f"loaded {a.method} from {a.ckpt} (epoch {ckpt.get('epoch','?')})")

    # FLIP's eval transform (utils/dataset.py): ImageNet norm, NO CLIP norm.
    # Their images are pre-cropped to 224 via MTCNN; we resize yours to 224 to match.
    import torchvision.transforms as T
    preprocess = T.Compose([
        T.Resize((224,224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    # --- read your cache for paths + labels ---
    d=np.load(a.cache,allow_pickle=True)
    paths=d["paths"].astype(str)
    y=d["y"].astype(int); typ=d["type"].astype(str); grp=d["group"].astype(str)

    def encode(imgs):
        x=torch.stack([preprocess(im) for im in imgs]).to(dev)
        with torch.no_grad():
            # flip_mcl / flip_v both wrap clip in self.model; encode_image is the
            # representation FLIP uses (line 434/233 in fas.py), L2-normalised.
            feats=net.model.encode_image(x)
            feats=feats/feats.norm(dim=-1,keepdim=True)
        return feats.float().cpu().numpy()

    X=np.zeros((len(paths),512),dtype=np.float32)
    buf=[]; idxs=[]
    def flush():
        if not buf: return
        X[idxs]=encode(buf); buf.clear(); idxs.clear()
    for i,p in enumerate(paths):
        path=(a.img_root.rstrip('/')+'/'+p.lstrip('/')) if a.img_root!='/' else p
        buf.append(Image.open(path).convert('RGB')); idxs.append(i)
        if len(buf)>=a.batch: flush()
        if i%5000==0: print(f"  {i}/{len(paths)}")
    flush()

    np.savez(a.out, X=X, y=y, type=typ, group=grp, paths=paths)
    print(f"wrote {a.out}  X={X.shape}  (FLIP {a.method} features)")

if __name__=="__main__": main()