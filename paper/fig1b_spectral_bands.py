"""
Fig 2(b) spectral asymmetry, LARGER fonts for axis labels, ticks, and bar labels.
    python fig2b_spectral_bigfont.py            # asymmetry curve
    python fig2b_spectral_bigfont.py --style bars
"""
import argparse, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE="#0072B2"; ORANGE="#E69F00"; GREY="#999999"
# bigger base font sizes across the board
plt.rcParams.update({"font.family":"serif","axes.linewidth":1.0,
    "xtick.direction":"in","ytick.direction":"in","legend.frameon":False,
    "font.size":14,"axes.labelsize":16,"axes.titlesize":16,
    "xtick.labelsize":14,"ytick.labelsize":14,"legend.fontsize":14})

BANDS=["1–8","9–32","33–128","129–384","385–768"]
COR=[0.862,0.675,0.836,0.595,0.429]; ATT=[0.140,0.484,0.650,0.464,0.371]
ASYM=[c-a for c,a in zip(COR,ATT)]

ap=argparse.ArgumentParser(); ap.add_argument("--style",choices=["asym","bars"],default="asym")
a=ap.parse_args()

if a.style=="asym":
    fig,ax=plt.subplots(figsize=(5.6,4.2))
    x=np.arange(len(BANDS))
    ax.plot(x,ASYM,"-o",color=BLUE,lw=2.5,ms=9)
    ax.fill_between(x,ASYM,0,alpha=0.12,color=BLUE)
    ax.axhline(0,color=GREY,lw=0.9)
    for i,dd in enumerate(ASYM): ax.text(i,dd+0.03,f"{dd:+.2f}",ha="center",fontsize=13,fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(BANDS)
    ax.set_xlabel("PCA component band (high $\\to$ low variance)")
    ax.set_ylabel("Corpus $-$ attack asymmetry")
    ax.set_ylim(0,0.85); ax.set_title("Spectral localisation — CLIP")
    out="fig2b_spectral"
else:
    fig,ax=plt.subplots(figsize=(6.4,4.4))
    x=np.arange(len(BANDS)); w=0.38
    ax.bar(x-w/2,COR,w,color=BLUE,label="Corpus identity")
    ax.bar(x+w/2,ATT,w,color=ORANGE,label="Attack type")
    for i,dd in enumerate(ASYM):
        ax.text(i,max(COR[i],ATT[i])+0.03,f"$\\Delta${dd:+.2f}",ha="center",fontsize=12,color="#333")
    ax.set_xticks(x); ax.set_xticklabels(BANDS)
    ax.set_xlabel("PCA component band (high $\\to$ low variance)")
    ax.set_ylabel("Recoverability (above chance)")
    ax.set_ylim(0,1.08); ax.legend(loc="upper right")
    ax.set_title("Spectral localisation — CLIP")
    out="fig2b_spectral"
fig.tight_layout()
fig.savefig(f"{out}.pdf",bbox_inches="tight"); fig.savefig(f"{out}.png",dpi=300,bbox_inches="tight")
print("saved",out)