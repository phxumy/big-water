"""Render geometry, actual mesh, 3D controls and convergence evidence from solver exports."""
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.integrate import quad
from scipy.special import erf

from bottle_geometry import ROOT,RAW,DATA,KINDS,surface_triangles,write_table

FIG=ROOT/"results"/"figures"
NAMES=["Flat floor","Central dome","Five-petal floor"]
COLS=["#295d8b","#177b71","#bb5639"]
PARAMS=json.loads((ROOT/"config"/"parameters.yaml").read_text(encoding="utf-8-sig"))
plt.rcParams.update({"font.size":9,"axes.titlesize":11,"axes.labelsize":9,"axes.spines.top":False,
                    "axes.spines.right":False,"legend.frameon":False,"savefig.dpi":220})


def save(fig,name):
    for ext in ("png","pdf"): fig.savefig(FIG/f"geo3_{name}.{ext}",bbox_inches="tight")
    plt.close(fig)


def outline(ax,P,ring,n,color,alpha):
    X=P.reshape(-1,n,3)[:,np.r_[ring,ring[0]]]
    ax.plot_surface(X[:,:,0],X[:,:,1],X[:,:,2],color=color,alpha=alpha,linewidth=0,
                    rstride=1,cstride=1,shade=False,antialiased=False)
    for layer in [0,-1]:
        ax.plot(*X[layer].T,color=color,lw=.8)


def geometries():
    fig=plt.figure(figsize=(10.2,6.3),layout="constrained")
    for i,kind in enumerate(KINDS):
        d=np.load(RAW/f"geo3_{kind}.npz")
        P=d["points"]*1000.; xy=d["xy"]; n=len(xy)
        ring=np.where(np.linalg.norm(xy,axis=1)>.99999)[0]
        ax=fig.add_subplot(2,3,i+1,projection="3d")
        outline(ax,P,ring,n,"#5790aa",.19)
        profile=P.reshape(-1,n,3)[:,ring,:]
        for j in [0,len(ring)//4,len(ring)//2,3*len(ring)//4]:
            ax.plot(*profile[:,j,:].T,color="#31617e",lw=.65)
        for z in [d["initial_level"]*1e3,d["residual_level"]*1e3]:
            layer=np.argmin(np.abs(d["levels"]*1e3-z))
            circle=P.reshape(-1,n,3)[layer,np.r_[ring,ring[0]],:]
            ax.plot(*circle.T,color="#155d97" if z>100 else "#bb5639",lw=1.4)
        ax.set_title(f"{NAMES[i]}\n{PARAMS['volume_ml']/1000:g} L at {float(d['initial_level'])*1000:.1f} mm")
        ax.set_box_aspect((100,100,300)); ax.view_init(elev=10,azim=-62)
        ax.set_zticks([0,100,200,300]); ax.set_yticks([]); ax.set_xticks([]); ax.set_zlabel("Height (mm)")
        bx=fig.add_subplot(2,3,4+i,projection="3d")
        b=P[:n]
        bx.plot_trisurf(*b.T,triangles=d["tri"],cmap="viridis",vmin=0,vmax=5,linewidth=.19,edgecolor="#36565a",shade=False)
        bx.set(xlim=(-50,50),ylim=(-50,50),zlim=(0,6),xticks=[-50,0,50],yticks=[-50,0,50],zticks=[0,5],
               xlabel="x (mm)",ylabel="y (mm)",zlabel="z (mm)")
        bx.set_box_aspect((1,1,.28)); bx.view_init(elev=29,azim=-58)
    fig.suptitle("Parametric bottle interiors and magnified floor topography",fontsize=14)
    save(fig,"geometries")


def mesh_plot():
    d=np.load(RAW/"geo3_petal.npz"); pts=d["points"]*1000; t=d["tets"]
    centres=pts[t].mean(axis=1)
    fig=plt.figure(figsize=(9.8,4.4),layout="constrained")
    for i,(top,title) in enumerate([(float(d["initial_level"])*1000,"Calibrated liquid domain"),
                                     (24.,"Lower 24 mm")]):
        ax=fig.add_subplot(1,2,i+1,projection="3d")
        T=t[(centres[:,1]>=0)&(np.max(pts[t,2],axis=1)<=top+1e-6)]
        boundary=surface_triangles(T)
        obj=Poly3DCollection(pts[boundary],facecolors="#c1dbe4",edgecolors="#305367",
                             linewidths=.095 if i==0 else .20,rasterized=True)
        ax.add_collection3d(obj)
        ax.set(xlim=(-50,50),ylim=(-5,50),zlim=(0,top),xlabel="x (mm)",ylabel="y (mm)",zlabel="z (mm)")
        ax.set_box_aspect((100,55,top if i==0 else 40)); ax.set_title(title)
        ax.view_init(elev=17 if i==0 else 28,azim=-75 if i==0 else -58)
        ax.set_xticks([-50,0,50]); ax.set_yticks([0,50] if i else [])
        if i==0: ax.set_ylabel("")
    fig.suptitle("Five-petal bottle · boundary of a cut through the tetrahedral mesh",fontsize=13)
    save(fig,"mesh")


def readcsv(path):
    with path.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))


def hydro():
    rows=readcsv(DATA/"geo3_static_tilt.csv"); fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for i,k in enumerate(KINDS):
        a=[r for r in rows if r["geometry"]==k and r["stable_with_open_mouth"]=="True"]
        ax[0].plot([float(r["tilt_deg"]) for r in a],[float(r["in_upright_residual_region_ml"]) for r in a],
                   "o-",ms=4,color=COLS[i],label=NAMES[i])
        d=np.load(RAW/f"geo3_slosh_{k}.npz"); edge=d["xy"][:,0].argmax()
        ax[1].plot(d["time"],d["eta"][:,edge]*1e3,color=COLS[i],lw=1.2,label=NAMES[i])
    ax[0].set(xlabel="Tilt from upright (degrees)",ylabel="Liquid in original lower region (mL)",
              title=f"{PARAMS['residual_ml']:g} mL held at hydrostatic equilibrium",xticks=[0,45,60,90])
    ax[1].set(xlabel="Time after release (s)",ylabel="Free surface displacement at rim (mm)",
              title="Release from a one-degree plane tilt",xlim=(0,1.05))
    for a in ax:a.grid(alpha=.17);a.legend(fontsize=8)
    save(fig,"tilt_slosh")


def diffusion():
    fig,ax=plt.subplots(figsize=(6.4,3.6),layout="constrained"); audits=[]
    p=json.loads((ROOT/"config"/"parameters.yaml").read_text())
    for i,kind in enumerate(KINDS):
        rows=readcsv(RAW/f"geo3_{kind}_comsol.csv")
        tt=np.array([float(r["time_s"]) for r in rows]); old=np.array([float(r["old_ml"]) for r in rows])
        bottom=np.array([float(r["old_in_upright_residual_ml"]) for r in rows]); mins=[float(r["cmin"]) for r in rows]
        ax.plot(tt/60,bottom,marker="o",markersize=2,lw=1.,color=COLS[i],label=NAMES[i])
        audit=dict(geometry=kind,initial_ml=old[0],old_in_residual_0_ml=bottom[0],old_in_residual_end_ml=bottom[-1],
                   relative_mass_drift=max(abs(old-old[0]))/old[0],min_sample_c=min(mins),
                   max_sample_c=max(float(r["cmax"]) for r in rows),flat_1d_max_abs_ml="")
        if kind=="flat":
            d=np.load(RAW/f"geo3_{kind}.npz"); h=float(d["residual_level"]); A=p["residual_ml"]*1e-6/h
            width=float([x for x in (ROOT/"models/3D/flat_physics.properties").read_text().splitlines() if x.startswith("width=")][0].split("=")[1])
            ci=lambda z:.5*(1.-np.tanh((z-h)/width))
            def ref(t):
                if t==0.: return 1e6*A*quad(ci,0.,h)[0]
                s=np.sqrt(4*p["diffusivity_m2_s"]*t)
                return 1e6*A*quad(lambda z:ci(z)*.5*(erf((h-z)/s)+erf((h+z)/s)),0.,h+max(20*width,12*s),points=[h])[0]
            exact=np.array([ref(t) for t in tt])
            audit["flat_1d_max_abs_ml"]=max(abs(bottom-exact))
            ax.plot(tt/60,exact,color="#161922",ls="--",lw=1.1,label="Flat · half-space heat kernel")
        audits.append(audit)
    write_table("geo3_comsol_audit.csv",audits)
    ax.set(xlabel="Time during quiescent rest (min)",ylabel=f"Old water inside lower {p['residual_ml']:g} mL (mL)",
           title="Molecular diffusion after a stratified refill · COMSOL 3D")
    ax.grid(alpha=.15); ax.legend(fontsize=8); save(fig,"comsol_diffusion")


def cycles():
    fig,ax=plt.subplots(1,2,figsize=(10.2,4),layout="constrained")
    loc=[]; last=None
    for i,k in enumerate(KINDS):
        rows=readcsv(DATA/f"geo3_stratified_{k}_cycles.csv"); c=np.array([float(r["S"]) for r in rows])
        summary=json.loads((DATA/f"geo3_stratified_{k}_summary.json").read_text()); n=np.arange(len(c))
        ax[0].semilogy(n,c,color=COLS[i],label=NAMES[i],lw=1.4)
        if i==2: ax[0].semilogy(n[3:],c[3]*summary["lambda_dominant"]**(n[3:]-3),ls=":",color="#191919",lw=1.6,label="Petal · modal prediction")
        d=np.load(RAW/f"geo3_stratified_{k}_mode.npz"); P=d["points"]; phi=d["mode"]; tet=d["tets"]
        x=P[phi.argmax()]*1000
        nbase=np.flatnonzero(np.linalg.norm(P[1:,:2],axis=1)<1e-8)[0]+1
        wall=np.linalg.norm(P[:nbase,:2],axis=1)>.98*PARAMS["diameter_mm"]*.0005
        loc.append(dict(geometry=k,peak_x_mm=x[0],peak_y_mm=x[1],peak_height_mm=x[2],
                        floor_center_over_peak=phi[0],floor_rim_mean_over_peak=phi[:nbase][wall].mean(),
                        floor_min_over_peak=phi[:nbase].min()))
        if k=="petal":last=d
    ax[0].semilogy(n,(PARAMS["residual_ml"]/PARAMS["volume_ml"])**n,"--",color="#878b91",label="Perfect mixing")
    ax[0].set(xlim=(0,32),ylim=(1e-9,1.1),xlabel="Completed cycles",ylabel="Fraction of initial water",
              title="Upright top-withdrawal control")
    ax[0].grid(alpha=.18); ax[0].legend(fontsize=8)
    d=last; pts=d["points"]*1000.; phi=d["mode"]
    n=np.flatnonzero(np.hypot(pts[1:,0],pts[1:,1])<1e-8)[0]+1
    X=pts.reshape(-1,n,3); q=phi.reshape(-1,n)
    xq=np.linspace(-48.,48.,180); yq=np.zeros_like(xq)
    triang=mtri.Triangulation(X[0,:,0],X[0,:,1])
    zz=[]; cc=[]
    for P,c in zip(X,q):
        if np.min(P[:,2])>41: break
        zz.append(mtri.LinearTriInterpolator(triang,P[:,2])(xq,yq)); cc.append(mtri.LinearTriInterpolator(triang,c)(xq,yq))
    # Explicit vertices allow pcolormesh-free plotting on sloping bottom layers.
    cont=ax[1].contourf(np.broadcast_to(xq,np.shape(zz)),np.array(zz),np.array(cc),levels=np.linspace(0,1,21),cmap="RdBu_r",extend="neither")
    ax[1].plot(xq,zz[0],c="#393c43",lw=1)
    ax[1].set(xlabel="x at y = 0 (mm)",ylabel="Height (mm)",ylim=(0,40),title="Petal · slow tracer mode after refill and rest")
    fig.colorbar(cont,ax=ax[1],label="Mode / maximum")
    write_table("geo3_mode_peak.csv",loc)
    save(fig,"stratified_cycles")


if __name__=="__main__":
    geometries(); mesh_plot(); hydro(); diffusion(); cycles()
