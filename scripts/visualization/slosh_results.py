"""Extract COMSOL phase fields and reconstruct the alpha=0.5 surface of the residual pool."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from residence_figures import ROOT,RAW,DATA,records,col,save

CASES=["early0","early3","early12"]


def export_missing():
    binary=Path(os.environ.get("COMSOL_ROOT","D:/COMSOL Multiphysics 5.4"))/"bin/win64"
    to_export=[tag for tag in CASES if not (RAW/f"slosh_{tag}_surface.csv").exists()]
    if not to_export: return
    with tempfile.TemporaryDirectory(prefix="water_surface_") as folder:
        work=Path(folder); prefs=work/"prefs";prefs.mkdir()
        (prefs/"comsol.prefs").write_text("security.external.filepermission=full\ntempfiles.recovery.autosave=off\n")
        shutil.copy2(ROOT/"scripts/build_comsol_model/SloshSurface.java",work)
        subprocess.run([str(binary/"comsolcompile.exe"),"SloshSurface.java"],cwd=work,check=True)
        if not (work/"SloshSurface.class").exists(): raise RuntimeError("Phase-field extractor did not compile")
        for tag in to_export:
            shutil.copy2(ROOT/f"models/3D/slosh_{tag}.mph",work/"input.mph")
            with (ROOT/f"logs/slosh_{tag}_surface.log").open("wb") as log:
                subprocess.run([str(binary/"comsolbatch.exe"),"-inputfile","SloshSurface.class","-prefsdir",str(prefs),
                                "-autosave","off","-np","2","-nosave"],cwd=work,stdout=log,stderr=subprocess.STDOUT,check=True)
            df=pd.read_csv(work/"field.csv")
            surface=[]
            for (x,y),column in df.groupby([df.x_m.round(9),df.y_m.round(9)]):
                c=column.groupby(column.z_m.round(9)).water_fraction.mean().sort_index()
                z=c.index.to_numpy();a=c.to_numpy()
                crossing=np.where((a[:-1]>=.5)&(a[1:]<.5))[0]
                if len(crossing)!=1: continue
                i=crossing[0]
                surface.append((1000*x,1000*y,1000*(z[i]+(z[i+1]-z[i])*(.5-a[i])/(a[i+1]-a[i]))))
            if len(surface)<30: raise ValueError(f"Too few resolved water-air crossings: {len(surface)}")
            pd.DataFrame(surface,columns=["x_mm","y_mm","surface_z_mm"]).to_csv(RAW/f"slosh_{tag}_surface.csv",index=False)
            (work/"field.csv").unlink()


def main():
    export_missing()
    fig,axs=plt.subplots(1,3,figsize=(10.6,3.3),layout="constrained")
    summaries=[]
    for tag,label in zip(CASES,["0°","3°","12°"]):
        rows=records(RAW/f"slosh_{tag}.csv"); t=col(rows,"time_s")
        vol=col(rows,"water_ml")
        for ax,y in zip(axs,[col(rows,"centroid_x_mm"),100*(vol/vol[0]-1),col(rows,"liquid_rms_speed_m_s")*1000]):
            ax.plot(t,y,".-",label=label)
        summaries.append(dict(case=tag,initial_ml=vol[0],end_ml=vol[-1],last_time=t[-1],
                              last_x_mm=col(rows,"centroid_x_mm")[-1],min_alpha=min(col(rows,"alpha_min")),
                              max_alpha=max(col(rows,"alpha_max"))))
    for ax,label in zip(axs,["Water centroid, x (mm)","Water-volume change (%)","Liquid RMS speed (mm/s)"]):
        ax.set(xlabel="Time (s)",ylabel=label);ax.grid(alpha=.2)
    axs[0].legend(title="Peak forcing tilt")
    save(fig,"slosh_transient")
    cfg=json.loads((ROOT/"config/parameters.yaml").read_text("utf-8"))
    h0=1000*cfg["residual_ml"]*1e-6/(np.pi*(cfg["diameter_mm"]*.0005)**2)
    sections=[pd.read_csv(RAW/f"slosh_{tag}_surface.csv") for tag in CASES]
    lim=max(float(abs(d.surface_z_mm-h0).max()) for d in sections)
    fig=plt.figure(figsize=(10.6,3.25),layout="constrained")
    axes=[]
    for i,(d,label) in enumerate(zip(sections,["0°","3°","12°"])):
        ax=fig.add_subplot(1,3,i+1,projection="3d");axes.append(ax)
        z=d.surface_z_mm-h0
        ax.plot_trisurf(d.x_mm,d.y_mm,z,cmap="coolwarm",vmin=-lim,vmax=lim,linewidth=.05)
        ax.set(title=label+" peak tilt",xlabel="x (mm)",ylabel="y (mm)",zlabel="Δz (mm)",zlim=(-lim*1.1,lim*1.1))
        ax.view_init(elev=24,azim=-57);ax.set_box_aspect((1,1,.38))
    fig.colorbar(ScalarMappable(norm=Normalize(-lim,lim),cmap="coolwarm"),ax=axes,shrink=.58,
                 label="Interface displacement (mm)")
    save(fig,"slosh_interface")
    pd.DataFrame(summaries).to_csv(DATA/"slosh_summary.csv",index=False)


if __name__=="__main__":
    main()
