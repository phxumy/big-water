"""Render results from completed solver exports. Axial sections display physical coordinates."""
import csv
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.animation import PillowWriter
from matplotlib.collections import LineCollection
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"results/processed_data"
RAW=ROOT/"results/raw_data"
FIG=ROOT/"results/figures"
RED="#af2c32"
BLUE="#215b93"
CMAP=colors.LinearSegmentedColormap.from_list("new_to_original",["#245bb3","#876bab","#d34437"])
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                     "axes.titlesize":11,"axes.labelsize":9,"font.size":9,"legend.frameon":False,
                     "savefig.dpi":220,"figure.facecolor":"white","axes.facecolor":"white"})


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def col(rows,key):
    return np.array([float(r[key]) for r in rows])


def save(fig,name):
    fig.savefig(FIG/(name+".png"),bbox_inches="tight")
    fig.savefig(FIG/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)


def decay():
    fig,axs=plt.subplots(1,3,figsize=(12.2,3.8),layout="constrained")
    for prefix,label,color in [("ideal","Perfect mixing",BLUE),("transport","Prescribed flow (FV)",RED),
                               ("transport_calibrated","CFD-calibrated flow","#775395")]:
        if not (DATA/(prefix+"_cycles.csv")).exists():
            continue
        rows=records(DATA/(prefix+"_cycles.csv"))
        n=col(rows,"cycle")
        axs[1].plot(n,col(rows,"S"),color=color,label=label,lw=1.85)
        axs[2].plot(n,col(rows,"V_old_ml"),"o-",color=color,ms=3,lw=1.3,label=label)
        hist=records(DATA/(prefix+"_history.csv"))
        t=col(hist,"time_s")/3600
        keep=t<=50.01
        axs[0].plot(t[keep],col(hist,"S")[keep],color=color,lw=1.6,label=label)
    for ax in axs:
        ax.set_yscale("log")
        ax.grid(which="major",alpha=.21)
    axs[0].set(xlabel="Elapsed time (h)",ylabel="Original-water fraction S",title="During drinking and rest")
    axs[1].set(xlabel="Completed cycles",ylabel="Original-water fraction S",title="100-cycle numerical trajectory")
    axs[2].set(xlim=(-.1,5.12),ylim=(1e-10,1e4),xlabel="Completed cycles",ylabel="Original water (mL)",
               title="Equivalent volume in early cycles")
    axs[0].legend(fontsize=8)
    save(fig,"residence_decay")


def field(ax,d,k,values,norm,cmap=CMAP,mirror=False):
    r,z=d["r_edges_m"][k]*1000,d["z_edges_m"][k]*1000
    artist=ax.pcolormesh(r,z,values,cmap=cmap,norm=norm,shading="flat",rasterized=True)
    if mirror:
        ax.pcolormesh(-r,z,values,cmap=cmap,norm=norm,shading="flat",rasterized=True)
    ax.set_aspect("equal")
    return artist


def configure_ax(ax,full=False,zmax=302,rmax=51):
    ax.set(xlim=(-rmax,rmax) if full else (0,rmax),ylim=(-1,zmax),xlabel="Radius (mm)",ylabel="Height (mm)")


def spatial(d,p,prefix="transport"):
    n=d["cycle"]
    stages=d["stage"].astype(str)
    idx=[0]+[int(np.where((n==k)&(stages=="cycle_end"))[0][-1]) for k in (1,2,3) if np.any((n==k)&(stages=="cycle_end"))]
    fig,axs=plt.subplots(1,len(idx),figsize=(2.35*len(idx),4.7),layout="constrained")
    for ax,k in zip(np.atleast_1d(axs),idx):
        artist=field(ax,d,k,d["c"][k],colors.Normalize(0,1),mirror=True)
        configure_ax(ax,True,p["height_mm"]*1.015,p["diameter_mm"]*.52)
        ax.set_title("Initial fill" if k==0 else f"Cycle {n[k]}")
        ax.set_xlabel("Diameter section (mm)")
    fig.colorbar(artist,ax=axs,label="Original-water fraction",shrink=.72)
    save(fig,prefix+"_sections")
    mode=d["mode"].reshape(d["c"][0].shape)
    mode=mode/mode.max()
    selection=idx[1] if len(idx)>1 else 0
    fig,axs=plt.subplots(1,3,figsize=(10.4,4.4),layout="constrained",gridspec_kw={"width_ratios":[1,1.7,1.7]})
    artist=field(axs[0],d,0,mode,colors.Normalize(0,1),"magma",mirror=True)
    configure_ax(axs[0],True,p["height_mm"]*.90,p["diameter_mm"]*.52)
    axs[0].set(xlabel="Diameter section (mm)",title="Dominant mode")
    bottom=field(axs[1],d,0,mode,colors.Normalize(0,1),"magma")
    configure_ax(axs[1],False,18,p["diameter_mm"]*.508)
    axs[1].set_title("Mode near the bottom")
    fig.colorbar(bottom,ax=axs[:2],label="Mode / peak",shrink=.55)
    artist=field(axs[2],d,selection,d["c"][selection],colors.Normalize(0,1))
    configure_ax(axs[2],False,18,p["diameter_mm"]*.508)
    axs[2].set_title(f"Original water after cycle {n[selection]}")
    fig.colorbar(artist,ax=axs[2],label="Original fraction",shrink=.55)
    save(fig,prefix+"_mode_bottom")


def animate(d,p,prefix="transport",filename="drink_refill.gif"):
    n=d["cycle"]
    stages=d["stage"].astype(str)
    chosen=[0]
    for cyc in (1,2,3):
        for label in (["sip_1","sip_3","sip_5","sip_7","sip_9","sip_10"] if cyc==1 else ["sip_3","sip_7","sip_10"]):
            ix=np.flatnonzero((n==cyc)&(stages==label))
            if ix.size: chosen.append(int(ix[-1]))
        fills=np.flatnonzero((n==cyc)&np.char.startswith(stages,"refill"))
        if fills.size:
            chosen.extend(fills[np.unique(np.linspace(0,fills.size-1,min(10,fills.size),dtype=int))])
        after=np.flatnonzero((n==cyc)&(stages=="cycle_end"))
        if after.size: chosen.append(int(after[-1]))
    # Display stage snapshots with equal screen time, with physical time printed on each frame.
    fig,(ax,chart)=plt.subplots(1,2,figsize=(7,4.65),gridspec_kw={"width_ratios":[1,1.35]},layout="constrained")
    history=records(DATA/(prefix+"_history.csv"))
    times=col(history,"time_s")/3600
    survival=col(history,"S")
    chart.set(xlabel="Elapsed time (h)",ylabel="Original-water fraction S",yscale="log",
              xlim=(0,d["time_s"][chosen[-1]]/3600+.15))
    chart.grid(alpha=.25)
    chart.plot(times,survival,color="#d4dbe2",lw=1)
    sel=times<=d["time_s"][chosen[-1]]/3600+1e-6
    chart.set_ylim(max(1e-20,float(min(survival[sel]))*.65),1.5)
    trace,=chart.plot([],[],color=RED,lw=2)
    pt,=chart.plot([],[],"o",color=RED)
    from matplotlib.cm import ScalarMappable
    fig.colorbar(ScalarMappable(norm=colors.Normalize(0,1),cmap=CMAP),ax=ax,
                 orientation="horizontal",label="New water (0)      Original water (1)",ticks=[0,.5,1],pad=.06)
    writer=PillowWriter(fps=3)
    with writer.saving(fig,str(ROOT/"results/animations"/filename),dpi=108):
        for k in chosen:
            ax.clear()
            field(ax,d,k,d["c"][k],colors.Normalize(0,1),mirror=True)
            configure_ax(ax,True,p["height_mm"]*1.015,p["diameter_mm"]*.53)
            ax.set_xlabel("Diameter section (mm)")
            rr=np.array([p["diameter_mm"]/2]*2+[p["neck_mm"]/2]*2)
            heights=p["height_mm"]*np.array([0,.83,.95,1.])
            for sign in (-1,1):
                ax.plot(sign*rr,heights,color="#657381",lw=1)
            t=d["time_s"][k]/3600
            keep=times<=t+1e-9
            trace.set_data(times[keep],survival[keep])
            pt.set_data([times[keep][-1]],[survival[keep][-1]])
            ax.set_title(f"Water volume  {d['water_ml'][k]:,.0f} mL")
            stage=stages[k].split("_")[0]
            chart.set_title(f"Cycle {n[k]}  |  {stage}  |  {t:.3f} h")
            writer.grab_frame()
    plt.close(fig)


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    decay()
    for prefix,filename in [("transport","drink_refill.gif"),("transport_calibrated","calibrated_drink_refill.gif")]:
        if not (RAW/(prefix+"_fields.npz")).exists(): continue
        p=json.loads((ROOT/"config/parameters.yaml").read_text("utf-8"))
        with np.load(RAW/(prefix+"_fields.npz"),allow_pickle=False) as d:
            spatial(d,p,prefix)
            animate(d,p,prefix,filename)


if __name__=="__main__":
    main()
