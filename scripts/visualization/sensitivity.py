"""Conditional parameter study and direct-iteration versus mode comparison."""
import matplotlib.pyplot as plt
import numpy as np
from residence_figures import DATA, FIG, RED, BLUE, records, col, save
import json
import csv


def scans():
    rows=records(DATA/"transport_sweep.csv")
    grid=[r for r in rows if r["design"]=="joint"]
    x=sorted({float(r["value"]) for r in grid})
    y=sorted({float(r["value2"]) for r in grid})
    fig,axs=plt.subplots(1,2,figsize=(8.7,3.6),layout="constrained")
    for ax,key,title in zip(axs,["tau_hours","tau_cycles"],["E-folding time (h)","E-folding time (cycles)"]):
        values=np.array([[next(float(r[key]) for r in grid if float(r["value"])==xx and float(r["value2"])==yy)
                          for xx in x] for yy in y])
        im=ax.imshow(values,origin="lower",aspect="auto",cmap="viridis")
        for i in range(len(y)):
            for j in range(len(x)):
                ax.text(j,i,f"{values[i,j]:.2f}",ha="center",va="center",
                        color="white" if im.norm(values[i,j])<.50 else "#18252b")
        ax.set(xticks=range(len(x)),xticklabels=[f"{xx:g}" for xx in x],
               yticks=range(len(y)),yticklabels=[f"{yy/3600:.2g}" for yy in y],
               xlabel="Water left (mL)",ylabel="Sip start interval (h)",title=title)
        fig.colorbar(im,ax=ax,shrink=.8)
    save(fig,"parameter_heatmap")
    summary=json.loads((DATA/"transport_summary.json").read_text("utf-8"))
    direct=records(DATA/"transport_cycles.csv")
    n=col(direct,"cycle").astype(int)
    s=col(direct,"S")
    lam=summary["eigenvalue"]
    # Set the amplitude with one direct observation, thereafter only the eigenvalue is used.
    anchor=3
    pred=s[anchor]*lam**(n-anchor)
    with (DATA/"transport_mode_prediction.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["cycle","S_direct","S_mode_anchored_at_cycle3","relative_error"])
        w.writerows((k,s[k],pred[k],pred[k]/s[k]-1) for k in n if k>=anchor and s[k]>0)
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.4),layout="constrained")
    early=n<=8
    axs[0].semilogy(n[early],s[early],"o",ms=5,color=RED,label="Direct integration")
    keep=(n>=anchor)&early
    axs[0].semilogy(n[keep],pred[keep],color=BLUE,label="Mode, amplitude fixed at cycle 3")
    axs[0].set(xlabel="Completed cycles",ylabel="Original-water fraction S",title="Discrete transport operator")
    axs[0].legend(fontsize=8)
    axs[1].semilogy(n[1:9],s[1:9]/s[:8],"o-",color=RED)
    axs[1].axhline(lam,color=BLUE,ls="--",label=f"Eigenvalue  {lam:.3g}")
    axs[1].set(xlabel="Completed cycles",ylabel="Successive survival ratio",title="Approach to the dominant mode")
    axs[1].legend()
    for ax in axs: ax.grid(alpha=.22)
    save(fig,"direct_vs_eigenmode")


if __name__=="__main__":
    scans()
