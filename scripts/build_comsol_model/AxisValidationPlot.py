"""Plot an independent validation of one actual COMSOL refill stage."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[2]


def main():
    raw=ROOT/"results/raw_data";proc=ROOT/"results/processed_data"
    stage="axis_refill_base"
    fv=stage+"_fv_dt0p025"
    data=np.load(proc/(fv+"_fields.npz")); ids=np.where(np.isclose(data["t"],1))[0]
    j=ids[0];p=data["rz"][j]*1e3;tri=data["tri"];c=data["c"][j]
    sf=pd.read_csv(raw/(stage+"_fields.csv"))
    f=sf[np.isclose(sf.time_s,1)].sort_values("node")
    cmap=LinearSegmentedColormap.from_list("new_old",["#174f9d","#8db8d1","#f6f1dd","#d88163","#9c2a31"])
    fig,axes=plt.subplots(1,3,figsize=(11.4,3.4),gridspec_kw={"width_ratios":[1,1,1.04]},
                          layout="constrained")
    for ax,is_fv,title in zip(axes[:2],[False,True],["A   COMSOL FEM, 1 s","B   Bounded finite volume, 1 s"]):
        for sign in [-1,1]:
            if is_fv:
                im=ax.tripcolor(p[:,0]*sign,p[:,1],tri,facecolors=c,vmin=0,vmax=1,cmap=cmap,rasterized=True)
            else:
                im=ax.tripcolor(p[:,0]*sign,p[:,1],tri,f.c.to_numpy(),vmin=0,vmax=1,cmap=cmap,
                                shading="gouraud",rasterized=True)
        ax.set_aspect("equal");ax.set_xlabel("Meridional distance (mm)")
        ax.set_title(title,loc="left",fontsize=10,fontweight="bold")
        ax.set_ylabel("Height (mm)");ax.set_xticks([-50,-25,0,25,50]);ax.set_ylim(0,35)
    fig.colorbar(im,ax=axes[:2].tolist(),orientation="horizontal",shrink=.66,
                 label="Initial-water fraction",pad=.1)
    ax=axes[-1];integ=pd.read_csv(raw/(stage+"_integrals.csv"));control=pd.read_csv(proc/(fv+".csv"))
    ax.plot(integ.time_s,integ.old_m3*1e6,"o-",lw=1.5,ms=3,color="#923344",label="COMSOL FEM")
    ax.plot(control.time_s,control.old_ml,lw=2,color="#24558c",label="Bounded FV")
    if (raw/"axis_refill_cons3_integrals.csv").exists():
        con=pd.read_csv(raw/"axis_refill_cons3_integrals.csv")
        ax.plot(con.time_s,con.old_m3*1e6,".--",lw=1.3,color="#398472",label="COMSOL conservative")
    ax.set_title("C   Original-water balance",loc="left",fontsize=10,fontweight="bold")
    ax.set_xlabel("Refill time (s)");ax.set_ylabel("Equivalent old water (mL)")
    ax.grid(axis="y",alpha=.25);ax.yaxis.set_major_locator(MaxNLocator(5));ax.legend(frameon=False,fontsize=8)
    for a in axes:
        a.spines[["top","right"]].set_visible(False)
    dest=ROOT/"results/figures";dest.mkdir(exist_ok=True,parents=True)
    fig.savefig(dest/"axis_single_refill_check.png",dpi=220)
    plt.close(fig)


if __name__=="__main__":
    main()
