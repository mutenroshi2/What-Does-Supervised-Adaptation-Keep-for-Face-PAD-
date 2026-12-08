"""Shared Okabe-Ito style. Import into every plot script."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE="#0072B2"; ORANGE="#E69F00"; GREEN="#009E73"; PINK="#CC79A7"
SKY="#56B4E9"; VERM="#D55E00"; YELLOW="#F0E442"; GREY="#999999"; BLACK="#111111"
CORPUS=BLUE          # corpus is ALWAYS blue
ATTACK=ORANGE        # attack type is ALWAYS orange

def apply():
    plt.rcParams.update({
        "font.family":"serif","font.size":9,"axes.linewidth":0.8,
        "xtick.direction":"in","ytick.direction":"in",
        "xtick.major.size":3,"ytick.major.size":3,"legend.frameon":False})

def save(fig,name,outdir="."):
    import os; os.makedirs(outdir,exist_ok=True)
    fig.savefig(f"{outdir}/{name}.pdf",bbox_inches="tight")
    fig.savefig(f"{outdir}/{name}.png",dpi=200,bbox_inches="tight")
    print(f"saved {outdir}/{name}.pdf and .png")