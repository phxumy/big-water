"""Analytic modal projection, refinement statistics and COMSOL-field animation."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import PillowWriter
from matplotlib.colors import Normalize
import numpy as np
from scipy.integrate import quad,solve_ivp
from scipy.optimize import minimize_scalar
from scipy.spatial import Delaunay
from scipy.special import j1

from bottle_geometry import ROOT,RAW,DATA,write_table


def compare():
    p=json.loads((ROOT/"config/parameters.yaml").read_text())
    R=p["diameter_mm"]*.0005; H=p["residual_ml"]*1e-6/(np.pi*R**2); g=9.80665
    k=1.841183781/R; om=np.sqrt(g*k*np.tanh(k*H))
    b=quad(lambda r:r**2*j1(k*r),0,R)[0]/quad(lambda r:r*j1(k*r)**2,0,R)[0]
    def ode(t,y,force):return [y[1],om**2*(b*np.tan(np.deg2rad(1.))*np.sin(4*np.pi*t)*force-y[0])]
    forced=solve_ivp(lambda t,y:ode(t,y,1),(0,.5),(0,0),rtol=1e-11,atol=1e-14,dense_output=True)
    free=solve_ivp(lambda t,y:ode(t,y,0),(.5,1.5),forced.y[:,-1],rtol=1e-11,atol=1e-14,dense_output=True)
    rows=[];plots={}
    cases=["base","timefine","fine"]
    if (RAW/"wave3d_joint.csv").exists(): cases.append("joint")
    for case in cases:
        arr=np.genfromtxt(RAW/f"wave3d_{case}.csv",names=True,delimiter=",")
        t=arr["time_s"];c=arr["first_mode_mm"];mask=t>.5
        theory=np.empty(len(t))
        theory[~mask]=forced.sol(t[~mask])[0]*1000; theory[mask]=free.sol(t[mask])[0]*1000
        e=arr["energy_per_density_m5_s2"];use=t>=.52
        yy=c[use];tt=t[use]-.5
        def cost(w):
            B=np.c_[np.cos(w*tt),np.sin(w*tt),np.ones(len(tt))]
            return np.linalg.norm(B@np.linalg.lstsq(B,yy,rcond=None)[0]-yy)
        fit=minimize_scalar(cost,bounds=(.9*om,1.1*om),method="bounded")
        rows.append(dict(case=case,analytic_period_s=2*np.pi/om,fitted_free_period_s=2*np.pi/fit.x,
                         period_relative_error_pct=100*(om/fit.x-1),projection_rel_L2_error_pct=100*np.linalg.norm(c-theory)/np.linalg.norm(theory),
                         peak_equivalent_rim_mm=max(abs(arr["equivalent_rim_mm"])),max_abs_volume_offset_ml=max(abs(arr["net_displacement_ml"])),
                         mean_liquid_ml=arr["liquid_ml"].mean(),free_energy_change_pct=100*(e[-1]/e[use][0]-1)))
        plots[case]=(t,c,theory,arr["equivalent_rim_mm"])
    write_table("wave3d_validation.csv",rows)
    return plots,rows,H


def draw(plots,rows,depth):
    t,c,theory,rim=plots["fine"]; fig,axes=plt.subplots(1,2,figsize=(9.6,3.4),layout="constrained")
    colors={"base":"#798892","timefine":"#ae672e","fine":"#225f84","joint":"#284f39"}
    for case,(times,val,ref,_) in plots.items():
        axes[0].plot(times,val,label=case,color=colors[case],lw=1.2)
        axes[1].plot(times,val-ref,label=case,color=colors[case],lw=1.2)
    axes[0].plot(t,theory,"--",color="#272729",label="Cylinder solution",lw=1.1)
    for a in axes:
        a.axvline(.5,ls=":",color="#555",lw=.9);a.set_xlabel("Time (s)");a.grid(alpha=.15);a.legend(fontsize=8)
    axes[0].set_ylabel("First transverse mode amplitude (mm)");axes[0].set_title("One forcing period, then free motion")
    axes[1].set_ylabel("COMSOL minus analytic mode (mm)");axes[1].set_title("Projected displacement error")
    for ext in ("png","pdf"): fig.savefig(ROOT/f"results/figures/wave3d_response.{ext}",dpi=210,bbox_inches="tight")
    plt.close(fig)
    data=np.genfromtxt(RAW/"wave3d_surface.csv",delimiter=",",names=True)
    if not np.all(np.isfinite(data["eta_mm"])): raise ValueError("Missing COMSOL surface interpolation")
    nodes=int(data["node"].max())+1
    x=data["x_mm"][:nodes];y=data["y_mm"][:nodes];tri=Delaunay(np.c_[x,y]).simplices
    E=data["eta_mm"].reshape(-1,nodes); lim=float(max(1,np.ceil(abs(E).max()*2)/2))
    fig=plt.figure(figsize=(9.2,3.65),layout="constrained")
    fig.get_layout_engine().set(wspace=.13)
    ax=fig.add_subplot(121,projection="3d"); bx=fig.add_subplot(122)
    norm=Normalize(-lim,lim);cmap=plt.get_cmap("RdBu_r")
    patch=Poly3DCollection([],linewidths=.12,edgecolors=(.15,.22,.28,.15))
    ax.add_collection3d(patch); m=max(abs(x))
    ax.set(xlim=(-m,m),ylim=(-m,m),zlim=(-lim,lim),xlabel="x (mm)",ylabel="y (mm)",zlabel="Rise (mm)")
    ax.set_box_aspect((1,1,.35));ax.view_init(26,-67)
    bx.plot(t,rim,color="#a8bac5",lw=1.4);bx.axvline(.5,color="#666",ls=":",lw=1)
    bx.set(xlim=(0,1.5),ylim=(-lim*1.2,lim*1.2),xlabel="Time (s)",ylabel="Equivalent rim rise (mm)")
    bx.set_title("1° lateral forcing ends at 0.50 s",fontsize=10);bx.grid(alpha=.18)
    trace,=bx.plot([],[],color="#255d83",lw=1.7);dot,=bx.plot([],[],"o",color="#a94331",ms=5)
    label=ax.set_title("");writer=PillowWriter(fps=15)
    with writer.saving(fig,ROOT/"results/animations/wave3d_pulse.gif",dpi=90):
        for j in range(0,len(t),3):
            verts=np.c_[x,y,E[j]]
            patch.set_verts(verts[tri]);patch.set_facecolor(cmap(norm(E[j][tri].mean(axis=1))))
            label.set_text(f"COMSOL free surface · {t[j]:.2f} s\nVertical scale enlarged")
            trace.set_data(t[:j+1],rim[:j+1]);dot.set_data([t[j]],[rim[j]])
            writer.grab_frame()
    plt.close(fig)


if __name__=="__main__":
    plots,rows,h=compare();draw(plots,rows,h)
    print(json.dumps(rows,indent=2))
