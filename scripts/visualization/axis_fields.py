"""COMSOL fitted-mesh plots and independent, exact P1 axisymmetric volume quadrature."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.colors import LogNorm
from residence_figures import ROOT, DATA, RAW, save


def load(stage):
    stem=RAW/f"axis_{stage}_base"
    values=np.genfromtxt(str(stem)+"_fields.csv",delimiter=",",names=True,encoding="utf-8-sig")
    tri=np.loadtxt(str(stem)+"_triangles.csv",delimiter=",",skiprows=1,dtype=int,ndmin=2)
    return values,tri


def frame(values,tri,t):
    times=values["time_s"][values["node"]==0]
    chosen=times[np.argmin(abs(times-t))]
    v=np.sort(values[np.isclose(values["time_s"],chosen,rtol=1e-12,atol=1e-14)],order="node")
    pts=np.column_stack([v["r_m"],v["z_m"]])
    face=pts[tri]
    cross=(face[:,1,0]-face[:,0,0])*(face[:,2,1]-face[:,0,1])-(face[:,1,1]-face[:,0,1])*(face[:,2,0]-face[:,0,0])
    good=abs(cross)>1e-19
    it=tri[good].copy()
    flipped=cross[good]<0
    it[flipped]=it[flipped,::-1]
    tm=mtri.Triangulation(pts[:,0]*1000,pts[:,1]*1000,it)
    return chosen,v,abs(cross[good])/2,tm


def audit(stage,values,tri):
    rows=[]
    for t in values["time_s"][values["node"]==0]:
        _,v,area,tm=frame(values,tri,t)
        r=v["r_m"][tm.triangles]; c=v["c"][tm.triangles]
        water=2*np.pi*(area*r.mean(axis=1)).sum()*1e6
        old=(2*np.pi/12)*sum(area*(r.sum(axis=1)*c.sum(axis=1)+(r*c).sum(axis=1)))*1e6
        rows.append([t,water,old,c.min(),c.max(),len(area)])
    with (DATA/f"axis_{stage}_triangle_audit.csv").open("w",newline="") as out:
        w=csv.writer(out);w.writerow(["time_s","water_ml","old_ml","min_c","max_c","plot_triangles"]);w.writerows(rows)


def render(stage):
    values,tri=load(stage)
    audit(stage,values,tri)
    # Early refill reveals the impinging jet and its return in the remaining pool.
    t,v,a,tm=frame(values,tri,1.e5 if stage=="drink" else .7)
    ur=v["u_r_m_s"]; uz=v["u_z_m_s"]; speed=np.hypot(ur,uz)
    fig,axs=plt.subplots(1,3,figsize=(9.3,4.4),layout="constrained")
    axs[0].triplot(tm,color="#4c626d",lw=.21)
    axs[0].set_title("Solved mesh section")
    norm=LogNorm(max(1e-6,speed.max()*1e-4),max(1e-5,speed.max()))
    artist=axs[1].tripcolor(tm,np.maximum(speed,norm.vmin),shading="gouraud",norm=norm,cmap="viridis",rasterized=True)
    axs[1].set_title("Liquid speed")
    fig.colorbar(artist,ax=axs[1],label="Speed (m/s)",shrink=.66)
    x=np.linspace(tm.x.min(),tm.x.max(),180); z=np.linspace(tm.y.min(),tm.y.max(),230)
    X,Z=np.meshgrid(x,z)
    U=mtri.LinearTriInterpolator(tm,ur)(X,Z); W=mtri.LinearTriInterpolator(tm,uz)(X,Z)
    axs[2].tripcolor(tm,np.maximum(speed,norm.vmin),shading="gouraud",cmap="viridis",norm=norm,rasterized=True)
    axs[2].streamplot(x,z,U,W,density=(1.05,1.2),linewidth=.62,arrowsize=.62,color="white",maxlength=3)
    axs[2].set_title("Instantaneous streamlines")
    for ax in axs:
        ax.set_aspect("equal")
        ax.set(xlabel="Radius (mm)",ylabel="Height (mm)",xlim=(0,tm.x.max()),ylim=(max(0,tm.y.min()),tm.y.max()))
    if stage=="drink":
        axs[2].set_ylim(tm.y.max()-45,tm.y.max())
    fig.suptitle(f"COMSOL  |  {'Upright withdrawal' if stage=='drink' else 'Refill'} at {t:g} s")
    save(fig,"axis_"+stage+"_flow")


if __name__=="__main__":
    for stage in ("drink","refill"):
        if (RAW/f"axis_{stage}_base_fields.csv").is_file(): render(stage)
