"""Bounded, independent finite-volume audit driven by a saved COMSOL refill field.

Uses the actual moving triangles and exported RANS velocity and diffusivity.
The native edge fluxes are made consistent with the prescribed change in each
cell volume. This postprocessor only covers the single solved stage.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

ROOT=Path(__file__).resolve().parents[2]


def volume(points, t):
    x=points[t]; d=x[:,1]-x[:,0]; e=x[:,2]-x[:,0]
    return np.pi*x[:,:,0].mean(axis=1)*abs(d[:,0]*e[:,1]-d[:,1]*e[:,0])


def compute(tag, dtmax):
    cfg=json.loads((ROOT/"config/parameters.yaml").read_text(encoding="utf-8-sig"))
    if "refill" not in tag: raise ValueError("This audit assumes a clean refill port.")
    raw=ROOT/"results/raw_data"
    df=pd.read_csv(raw/(tag+"_fields.csv")); tri=pd.read_csv(raw/(tag+"_triangles.csv")).to_numpy()
    frames=list(df.groupby(df.time_s.round(10),sort=True))
    frame_t=np.array([t for t,g in frames])
    vs=np.stack([g.sort_values("node")[["r_m","z_m","u_r_m_s","u_z_m_s","D_eff_m2_s"]].to_numpy()
                 for _,g in frames])
    p0=vs[0,:,:2]; vertices=p0[tri]
    a=vertices[:,1]-vertices[:,0];b=vertices[:,2]-vertices[:,0]
    flip=a[:,0]*b[:,1]-a[:,1]*b[:,0]<0
    tri[flip]=tri[flip][:,[0,2,1]]
    nt=len(tri)
    # The first incident CCW triangle owns each outward normal.
    records={}
    for j,(n0,n1,n2) in enumerate(tri):
        for pair in [(n0,n1),(n1,n2),(n2,n0)]:
            key=tuple(sorted(pair))
            if key in records: records[key][3]=j
            else: records[key]=[pair[0],pair[1],j,-1]
    i,j,left,right=np.array(list(records.values())).T
    inside=right>=0; L=left[inside]; R=right[inside]; ne=len(L); ids=np.arange(ne)
    inc=coo_matrix((np.r_[np.ones(ne),-np.ones(ne)],(np.r_[L,R],np.r_[ids,ids])),
                   shape=(nt,ne)).tocsr()
    top=p0[:,1].max()
    port=(~inside)&np.isclose(p0[i,1],top,atol=1e-8)&np.isclose(p0[j,1],top,atol=1e-8)&(
        np.maximum(p0[i,0],p0[j,0])<=cfg["neck_mm"]*0.0005+1e-8)
    if not port.any():raise ValueError("No inlet edges found")
    c=np.ones(nt);cframes=[c.copy()]; xi=volume(p0,tri)
    step_rows=[]; reports=[]
    for k,(ta,tb) in enumerate(zip(frame_t[:-1],frame_t[1:])):
        steps=int(np.ceil((tb-ta)/dtmax));dt=(tb-ta)/steps
        change=vs[k+1]-vs[k]; meshv=change[:,:2]/(tb-ta)
        for step in range(steps):
            mid=(step+.5)/steps
            val=vs[k]+mid*change
            p=val[:,:2]; v=val[:,2:4]-meshv
            xf=volume(p+dt*.5*meshv,tri)
            d=p[j]-p[i]; normals=np.stack([d[:,1],-d[:,0]],axis=1)
            radius=(p[i,0]+p[j,0])/2
            # Two-point Gauss integral of the P1 velocity times r on a straight edge.
            rv=radius[:,None]*(v[i]+v[j])/2 + (p[j,0]-p[i,0])[:,None]*(v[j]-v[i])/12
            rawflux=2*np.pi*np.einsum("ij,ij->i",rv,normals)
            q=(xf-xi).sum()/dt
            feed=np.maximum(-rawflux[port],0)
            if feed.sum()<=0: raise ValueError("No clean inflow detected")
            boundary_in=np.bincount(left[port],weights=q*feed/feed.sum(),minlength=nt)
            center=p[tri].mean(axis=1)
            area=2*np.pi*radius[inside]*np.linalg.norm(normals[inside],axis=1)
            distance=np.linalg.norm(center[L]-center[R],axis=1)
            weight=area/distance
            lap=(inc@diags(weight)@inc.T).tocsc()
            flux0=rawflux[inside]
            rhs=boundary_in-(xf-xi)/dt-inc@flux0
            # Sum(rhs) vanishes by the prescribed global water balance.
            psi=np.r_[0,spsolve(lap[1:,1:],rhs[1:])]
            flux=flux0+weight*(inc.T@psi)
            rel=np.linalg.norm(flux-flux0)/max(np.linalg.norm(flux0),1e-25)
            # Clean incoming water supplies zero old mass. No tracer crosses
            # the floor, wall or the material outer surface.
            diff=weight*(val[i[inside],4]+val[j[inside],4])/2
            if np.min(diff)<0: raise ValueError("Unphysical diffusivity")
            fplus=np.maximum(flux,0)+diff; fminus=np.minimum(flux,0)-diff
            operator=coo_matrix((np.r_[fplus,fminus,-fplus,-fminus],
                    (np.r_[L,L,R,R],np.r_[L,R,L,R])),shape=(nt,nt)).tocsc()
            c=spsolve(diags(xf,format="csc")+dt*operator,xi*c)
            xi=xf
            step_rows.append((ta+(step+1)*dt,xi.sum()*1e6,np.dot(xi,c)*1e6,c.min(),c.max(),rel,
                np.max(abs(inc@flux-boundary_in+(xf-volume(p-dt*.5*meshv,tri))/dt))*1e6))
        cframes.append(c.copy())
        fem=vs[k+1]; g=frames[k+1][1].sort_values("node")
        ccom=g.c.to_numpy()[tri].mean(axis=1)
        reports.append((tb,np.sqrt(np.dot(xi,(ccom-c)**2)/xi.sum()),np.sqrt(np.dot(xi,c**2)/xi.sum())))
    dest=ROOT/"results/processed_data"; dest.mkdir(parents=True,exist_ok=True)
    stem=f"{tag}_fv_dt{dtmax:g}".replace(".","p")
    pd.DataFrame(step_rows,columns=["time_s","water_ml","old_ml","c_min","c_max",
        "interior_flux_projection_relative_l2","max_cell_gcl_error_ml_s"]).to_csv(dest/(stem+".csv"),index=False)
    pd.DataFrame(reports,columns=["time_s","fem_fv_c_rms_difference","fv_c_rms"]).to_csv(dest/(stem+"_comparison.csv"),index=False)
    np.savez_compressed(dest/(stem+"_fields.npz"),t=frame_t,c=np.array(cframes),tri=tri,rz=vs[:,:,:2])
    # Local measurements use the same quadrature points in both discretizations.
    radii=np.array([0,.36,.56,.70,.84,1])*cfg["diameter_mm"]*.0005
    floor=np.array([1,.55,0,.45,0,.15])*cfg["groove_mm"]*.001
    region_rows=[]
    for k,t in enumerate(frame_t):
        rz=vs[k,:,:2][tri]
        points=rz.sum(axis=1,keepdims=True)/6+rz/2
        r=points[:,:,0];z=points[:,:,1];H=vs[k,:,1].max();rb=radii[-1]
        vert=frames[k][1].sort_values("node").c.to_numpy()[tri]
        cm=vert.sum(axis=1,keepdims=True)/6+vert/2
        e1,e2=rz[:,1]-rz[:,0],rz[:,2]-rz[:,0]
        w=abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])[:,None]*np.pi*r/3
        masks=dict(bottom=z<=.015,wall=r>=.95*rb,
                   groove=(r>.5*rb)&(r<.9*rb)&((z-np.interp(r,radii,floor))<=.002),
                   center=(r<.3*rb)&(z>.2*H)&(z<.8*H),bulk=(r<.95*rb)&(z>.015))
        for name,sel in masks.items():
            vol=(w*sel).sum()
            if vol<=0: continue
            for method,cval in [("COMSOL",cm),("FV",cframes[k][:,None])]:
                old=(w*sel*cval).sum()
                region_rows.append((t,name,method,vol*1e6,old*1e6,old/vol))
    pd.DataFrame(region_rows,columns=["time_s","region","method","region_ml","old_ml","c_mean"]).to_csv(
        dest/(stem+"_regions.csv"),index=False)
    return step_rows[-1],reports[-1]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",default="axis_refill_base")
    parser.add_argument("--dt",type=float,default=.05)
    args=parser.parse_args()
    if args.dt<=0:raise ValueError("dt must be positive")
    print(compute(args.case,args.dt))
