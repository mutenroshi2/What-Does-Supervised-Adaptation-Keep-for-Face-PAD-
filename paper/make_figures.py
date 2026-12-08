"""
Generate Figure 2(a) adaptation trajectory, 2(b) spectral localisation, and
Figure 3 nullspace intervention -- in one self-contained script (no _style import).

    python make_figures.py

Data sources:
  2(a), 2(b)  -> parsed_data.py  (run parse_logs.py first if absent)
  Fig 3       -> ablation_clip.json if present in this folder, else a fallback
                 (INLP + random are real; top-PC firms up with the json)

Writes six files: fig2a_trajectory.{pdf,png}, fig2b_spectral.{pdf,png},
fig3_nullspace.{pdf,png}
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----- style (self-contained) -----
BLUE="#0072B2"; ORANGE="#E69F00"; GREY="#999999"; BLACK="#111111"
CORPUS=BLUE; ATTACK=ORANGE
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.linewidth":0.8,
    "xtick.direction":"in","ytick.direction":"in",
    "xtick.major.size":3,"ytick.major.size":3,"legend.frameon":False})

def save(fig,name):
    fig.savefig(f"{name}.pdf",bbox_inches="tight")
    fig.savefig(f"{name}.png",dpi=200,bbox_inches="tight")
    print("saved",name)

# ----- data -----
try:
    from parsed_data import PAIRED_PAIRWISE, SPECTRAL_CUM
except ImportError:
    raise SystemExit("parsed_data.py not found -- run: python parse_logs.py")

BACKBONE="CLIP"

# ============================================================ FIG 2(a)
def fig2a():
    d=PAIRED_PAIRWISE[BACKBONE]
    REPS=["frozen","linear","mlp1","mlp2"]
    LAB={"frozen":"Frozen","linear":"Linear","mlp1":"MLP1","mlp2":"MLP2"}
    xs=[d[r]["ty"] for r in REPS]; ys=[d[r]["ds"] for r in REPS]
    fig,ax=plt.subplots(figsize=(4.3,4.0))
    for i in range(len(REPS)-1):
        ax.annotate("",xy=(xs[i+1],ys[i+1]),xytext=(xs[i],ys[i]),
                    arrowprops=dict(arrowstyle="-|>",color=GREY,lw=1.4,shrinkA=7,shrinkB=7))
    ax.plot(xs,ys,"o",ms=9,color=CORPUS,zorder=5,mec="white",mew=1.2)
    OFF={"frozen":(0.010,0.010,"left"),"linear":(-0.010,0.014,"right"),
         "mlp1":(0.012,0.010,"left"),"mlp2":(0.012,0.006,"left")}
    for i,r in enumerate(REPS):
        dx,dy,ha=OFF[r]
        ax.annotate(LAB[r],(xs[i],ys[i]),xytext=(xs[i]+dx,ys[i]+dy),
                    fontsize=8.5,ha=ha,fontweight="bold")
    ax.set_xlabel("Attack-type recoverability")
    ax.set_ylabel("Corpus recoverability")
    ax.set_xlim(0.2,1.0); ax.set_ylim(0.72,0.98)
    ax.set_title(f"Adaptation trajectory -- {BACKBONE}",fontsize=9)
    fig.tight_layout(); save(fig,"fig2a_trajectory")

# ============================================================ FIG 2(b)
def fig2b():
    d=SPECTRAL_CUM[BACKBONE]
    fig,ax=plt.subplots(figsize=(4.4,3.8))
    ax.plot(d["var"],d["cor"],"-o",color=CORPUS,lw=2,ms=4,label="Corpus identity")
    ax.plot(d["var"],d["typ"],"-s",color=ATTACK,lw=2,ms=4,label="Attack type")
    ax.axvline(45.5,color=GREY,ls=":",lw=.8); ax.text(46,.05,"top 8 PCs",fontsize=7,color=GREY)
    ax.set_xlabel("Cumulative variance explained (%)")
    ax.set_ylabel("Recoverability (above chance)")
    ax.set_ylim(-.03,1.02); ax.legend(fontsize=8,loc="center right")
    ax.set_title(f"Spectral localisation -- {BACKBONE}",fontsize=9)
    fig.tight_layout(); save(fig,"fig2b_spectral")

# ============================================================ FIG 3
def fig3():
    RANKS=[8,32,64,128]; BASE=0.9226   # real, mean over 7 folds x 3 seeds
    INLP =[0.9060,0.8795,0.8069,0.7590]
    RAND =[0.9210,0.9221,0.9219,0.9208]
    TOPPC=[0.8657,0.8030,0.7828,0.7236]
    RESID=[0.666,0.140,0.025,0.010]
    if os.path.exists("ablation_clip.json"):
        r=json.load(open("ablation_clip.json"))
        col=lambda m,k:[float(np.mean([x[k] for x in r if x["method"]==m and x["rank"]==rk])) for rk in RANKS]
        try:
            BASE=float(np.mean([x["auc"] for x in r if x["method"]=="baseline"]))
            INLP=col("inlp","auc"); RAND=col("random","auc")
            TOPPC=col("toppc","auc"); RESID=col("inlp","corpus_rec")
            print("fig3: loaded ablation_clip.json")
        except Exception as e: print("fig3: json parse failed, fallback:",e)
    else: print("fig3: no ablation_clip.json - fallback (verify top-PC line)")

    fig,ax=plt.subplots(figsize=(4.6,3.6))
    ax.axhline(BASE,ls=":",lw=.9,color=GREY); ax.text(8,BASE+.004,"baseline",fontsize=7,color=GREY,va="bottom")
    ax.plot(RANKS,INLP,"-o",color=CORPUS,lw=1.8,ms=5)
    ax.plot(RANKS,TOPPC,"-s",color=ATTACK,lw=1.5,ms=4.5)
    ax.plot(RANKS,RAND,"-^",color=GREY,lw=1.5,ms=4.5)
    ax.set_xlabel("Projection rank $r$"); ax.set_ylabel("Cross-corpus PAD AUC")
    ax.set_xticks(RANKS); ax.set_ylim(.70,.94)
    ax2=ax.twinx(); ax2.plot(RANKS,RESID,"--D",color=BLACK,lw=1.2,ms=4,mfc="white")
    ax2.set_ylabel("Residual corpus recoverability"); ax2.set_ylim(-.03,1)
    h=[Line2D([],[],color=CORPUS,marker="o",lw=1.8,label="INLP (corpus dirs)"),
       Line2D([],[],color=ATTACK,marker="s",lw=1.5,label="Top PCs (control)"),
       Line2D([],[],color=GREY,marker="^",lw=1.5,label="Random (control)"),
       Line2D([],[],color=BLACK,marker="D",ls="--",mfc="white",label="Corpus recov. (right)")]
    ax.legend(handles=h,fontsize=6.4,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
    fig.tight_layout(); save(fig,"fig3_nullspace")

if __name__=="__main__":
    fig2a(); fig2b(); fig3()
    print("done -- 3 figures (6 files)")