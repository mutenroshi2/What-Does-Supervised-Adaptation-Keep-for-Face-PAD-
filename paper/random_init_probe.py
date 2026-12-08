"""
Point-2 control: does an UNTRAINED random-init MLP2 already produce the
corpus-attack asymmetry? If yes, the asymmetry is an architectural artifact of
the nonlinear projection. If ~0, the asymmetry needs supervision (fitting),
which rescues the "supervision-induced" framing against the Random-sup objection.

This trains NOTHING -- it's a forward pass through a randomly initialised head,
then the same paired probing you run everywhere. Reuses the exact Head/embed/
binary_probe/dataset_pairwise logic from probing_paired.py.

    python random_init_probe.py --features feats_all_v2_clip.npz --seeds 5

Compares three rows:
  frozen            (no head)
  random-init-mlp2  (untrained MLP2, random weights)   <-- the new control
  [for reference, your trained mlp2-sup is +0.507]
"""
import argparse, itertools, numpy as np, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import balanced_accuracy_score

CANON={"oulu_print":"print","casia_print":"print","msu_print":"print",
 "replay_print":"print","rmobile_print":"print","siw_print":"print",
 "oulu_replay":"replay","msu_replay":"replay","replay_replay":"replay",
 "rmobile_replay":"replay","siw_replay":"replay","casia_screen":"replay",
 "casia_cut":"cut","deepfakes":"deepfake"}
TYPES=("print","replay")

def l2(X): return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)

class Head(nn.Module):  # identical to probing_paired.py
    def __init__(self, dim, hidden=256, depth=2, act=True):
        super().__init__()
        layers,d=[],dim
        for i in range(depth):
            out=512 if (depth==2 and i==0) else hidden
            layers.append(nn.Linear(d,out))
            if act: layers.append(nn.ReLU())
            d=out
        self.body=nn.Sequential(*layers); self.pad=nn.Linear(d,1)
    def forward(self,x): return self.pad(self.body(x)).squeeze(-1), self.body(x)

def embed(m,X,dev,batch=4096):
    m.eval(); hs=[]
    with torch.no_grad():
        for i in range(0,len(X),batch):
            _,h=m(torch.tensor(X[i:i+batch]).to(dev)); hs.append(h.cpu().numpy())
    return np.concatenate(hs)

def binary_probe(Z,lab,grp,seed):
    if len(set(lab))<2: return np.nan
    try: tr,te=next(GroupShuffleSplit(1,test_size=0.4,random_state=seed).split(Z,lab,groups=grp))
    except ValueError: return np.nan
    if len(set(lab[tr]))<2 or len(set(lab[te]))<2: return np.nan
    sc=StandardScaler().fit(Z[tr])
    clf=LogisticRegression(max_iter=2000,class_weight="balanced").fit(sc.transform(Z[tr]),lab[tr])
    return (balanced_accuracy_score(lab[te],clf.predict(sc.transform(Z[te])))-0.5)/0.5

def dataset_pairwise(Z,ds,grp,seed):
    vals=[]
    for a,b in itertools.combinations(sorted(set(ds)),2):
        m=np.isin(ds,[a,b]); v=binary_probe(Z[m],ds[m],grp[m],seed)
        if not np.isnan(v): vals.append(v)
    return float(np.mean(vals)) if vals else np.nan

def balanced_cells(idx,dataset,typ,rng,cell_n=None):
    cells={}
    for d in sorted(set(dataset[idx])):
        for t in TYPES:
            m=idx[(dataset[idx]==d)&(typ[idx]==t)]
            if len(m): cells[(d,t)]=m
    ok=[d for d in sorted({k[0] for k in cells}) if all((d,t) in cells for t in TYPES)]
    cells={k:v for k,v in cells.items() if k[0] in ok}
    if not cells: return np.array([],int),[]
    n=cell_n or min(len(v) for v in cells.values())
    sel=[rng.choice(v,n,replace=False) if len(v)>n else v for v in cells.values()]
    return np.concatenate(sel),ok

def derive_dataset(g): return g.split("_")[0]

def run_seed(X,y,typ,dataset,group,seed,head_frac=0.5):
    dev="cuda" if torch.cuda.is_available() else "cpu"
    rng=np.random.default_rng(seed)
    tr_rel,_=next(GroupShuffleSplit(1,test_size=1-head_frac,random_state=seed).split(np.arange(len(y)),y,groups=group))
    train_subj=set(group[tr_rel])
    held=np.array([i for i in range(len(y)) if group[i] not in train_subj])
    atk=held[(y[held]==1)&np.isin(typ[held],TYPES)]
    pi,ok=balanced_cells(atk,dataset,typ,rng)
    if len(pi)<200: return None
    rows={}
    # frozen
    rows["frozen"]=probe_rep(X[pi],dataset[pi],typ[pi],group[pi],seed)
    # UNTRAINED random-init MLP2
    torch.manual_seed(seed)
    m=Head(X.shape[1],depth=2,act=True).to(dev)   # random weights, NO training
    Z=embed(m,X[pi],dev)
    rows["random-init-mlp2"]=probe_rep(Z,dataset[pi],typ[pi],group[pi],seed)
    return rows

def probe_rep(Z,ds,typ,grp,seed):
    Z=np.asarray(Z,np.float32)
    d=dataset_pairwise(Z,ds,grp,seed); t=binary_probe(Z,typ,grp,seed)
    return dict(ds=d,ty=t,diff=d-t)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--features",required=True); ap.add_argument("--seeds",type=int,default=5)
    a=ap.parse_args()
    d=np.load(a.features,allow_pickle=True)
    X=l2(d["X"].astype(np.float32)); y=d["y"].astype(int)
    typ=np.array([CANON.get(t,t) for t in d["type"].astype(str)])
    group=d["group"].astype(str)
    dataset=np.array([derive_dataset(g) for g in group])
    allrows={}
    for s in range(a.seeds):
        r=run_seed(X,y,typ,dataset,group,1337+s)
        if r:
            for k,v in r.items(): allrows.setdefault(k,[]).append(v)
    print(f"\n{'representation':<20}{'corpus':>10}{'attack':>10}{'Δ (asym)':>12}")
    print("-"*52)
    for k,vs in allrows.items():
        ds=np.mean([v["ds"] for v in vs]); ty=np.mean([v["ty"] for v in vs]); df=np.mean([v["diff"] for v in vs])
        print(f"{k:<20}{ds:>10.3f}{ty:>10.3f}{df:>+12.3f}")
    print("\nINTERPRETATION:")
    print("  If random-init-mlp2 Δ ≈ 0      -> asymmetry needs supervision (fitting). Controls survive.")
    print("  If random-init-mlp2 Δ ≈ +0.4   -> asymmetry is an architectural artifact. Reframe §5.2.")
    print("  (trained mlp2-sup Δ = +0.507 for reference)")

if __name__=="__main__": main()