"""3D control: molecular diffusion, gentle top-layer withdrawal, layered refill.

Each rest is a no-flux FEM diffusion solve on the actual remaining liquid. The
model deliberately suppresses mechanical mixing. Times are shared with Model 0.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from bottle_geometry import ROOT,RAW,DATA,KINDS,disk,floor_height,make_profile,mesh,water_level

sys.path.insert(0,str(ROOT/"models"/"analytical"))
from ideal import schedule, write_csv


def elements(points,tets):
    edge=points[tets[:,1:]]-points[tets[:,:1]]
    vol=np.abs(np.linalg.det(edge))/6.
    gr=np.linalg.inv(edge).transpose(0,2,1)
    grad=np.concatenate([-gr.sum(axis=1)[:,None,:],gr],axis=1)
    return vol,vol[:,None,None]*(grad@grad.transpose(0,2,1))


def operators(p,kind,rings,steps,spacing_mm):
    xy,tris=disk(rings)
    floor=floor_height(kind,xy,p); zp,rp=make_profile(p)
    pts,tet,vol,z=mesh(xy,tris,floor,zp,rp,step=spacing_mm*.001)
    elev=np.sort(pts[tet,2],axis=1)
    events=schedule(p)
    volumes=sorted({float(e[4]) for e in events})
    surfaces={v:water_level(v*1e-6,elev,vol) for v in volumes}
    if any(h<=floor.max()+.00015 for h in surfaces.values()):
        raise ValueError("This 3D nested mesh requires its lowest surface above the entire floor. Use a smaller depth or higher residual for this control.")
    pts,tet,vol,z=mesh(xy,tris,floor,zp,rp,adding=surfaces.values(),step=spacing_mm*.001)
    nf=(np.argmin(abs(z-surfaces[max(volumes)]))+1)*len(xy)
    pts=pts[:nf]; tet=tet[tet.max(axis=1)<nf]
    vol,local=elements(pts,tet)
    durations={float(e[4]):e[2]-e[1] for e in events if e[0]=="rest"}
    out={}
    for v in volumes:
        n=(np.argmin(abs(z-surfaces[v]))+1)*len(xy)
        nt=3*len(tris)*(n//len(xy)-1)
        cell=tet[:nt]
        if cell.max()>=n or nt!=np.sum(tet.max(axis=1)<n):
            raise ValueError("Nested mesh ordering does not match the current cut.")
        w=np.bincount(cell.ravel(),weights=np.repeat(vol[:nt]/4,4),minlength=n)
        if abs(w.sum()*1e6-v)>1e-4: raise ValueError("Inconsistent cut volume")
        lu=None
        if v in durations:
            i,j=np.repeat(cell,4,axis=1),np.tile(cell,(1,4))
            k=coo_matrix((local[:nt].ravel(),(i.ravel(),j.ravel())),shape=(n,n)).tocsc()
            # Backward Euler. Scaling the matrix avoids tiny dimensional pivots.
            scaled_w=w*1e7
            A=diags(scaled_w,format="csc")+k*(1e7*p["diffusivity_m2_s"]*durations[v]/steps)
            lu=splu(A)
        out[v]=(w,lu)
    return events,pts,tet,out


def write_thresholds(stem,history,full):
    # Round-off in cut calibration can leave exactly 200 mL a few tens of
    # nanolitres above target and falsely delay a threshold by a whole sip.
    limits=[]
    for removal in (.9,.99,.999,.9999,.999999):
        target=full*(1.-removal)
        tol=max(5e-10*target,1e-14*full)
        item=("","","","")
        for cycle,stage,t0,t1,v0,v1,m0,m1 in history:
            if stage=="drink" and m1<=target+tol and m0>=target-tol:
                exact=t0+(t1-t0)*(v0-target)/(v0-v1) if cycle==1 else ""
                item=(cycle,t0,t1,exact); break
        limits.append((removal,*item))
    write_csv(DATA/(stem+"_thresholds.csv"),["removed_fraction","cycle","sip_start_s","sip_end_s","exact_s_if_uniform_first_cycle"],limits)


def run(p,kind,rings,steps,spacing_mm,ncycles,tag):
    tstart=time.monotonic()
    events,pts,tet,ops=operators(p,kind,rings,steps,spacing_mm)
    full,res=p["volume_ml"],p["residual_ml"]; period=events[-1][2]
    wfull=ops[full][0]
    history=[]; cycles=[]; residuals=[]
    counter={"drift":0.,"budget":0.,"min":1.,"max":0.}
    def advance(c,cycle,record):
        old=wfull*1e6@c; initial_old=old; current=full; removed_total=0.
        for stage,t0,t1,v0,v1,_,_ in events:
            before=old; v=float(v1); w,solve=ops[v]
            wold=ops[current][0]
            if stage=="drink":
                n=len(w)
                removed_old=1e6*((wold[:n]-w)@c[:n]+wold[n:]@c[n:])
                removed_total+=removed_old
                c=c[:n].copy()
            elif stage=="refill":
                a=np.zeros_like(w)
                a[:len(c)]=c*wold/w[:len(c)]
                c=a
            else:
                for _ in range(steps): c=solve.solve((w*1e7)*c)
            old=w*1e6@c
            if record:
                if stage=="rest" or stage=="refill":
                    counter["drift"]=max(counter["drift"],abs(old-before)/max(initial_old,1e-300))
                counter["min"]=min(counter["min"],float(c.min()))
                counter["max"]=max(counter["max"],float(c.max()))
                history.append((cycle,stage,(cycle-1)*period+t0,(cycle-1)*period+t1,v0,v1,before,old))
            current=v
        if record:
            counter["budget"]=max(counter["budget"],abs(initial_old-old-removed_total)/max(initial_old,1e-300))
        return c
    c=np.ones_like(wfull)
    cycles.append((0,0.,full,1.,float("nan")))
    for n in range(1,ncycles+1):
        old=wfull*1e6@c
        c=advance(c,n,True)
        after=wfull*1e6@c
        cycles.append((n,n*period,after,after/full,after/old))
    # Independent one-cycle residual of the final mass-normalized vector.
    phi=c/max(c); v=advance(phi.copy(),0,False)
    lam=wfull@v/(wfull@phi)
    err=np.sqrt(np.sum(wfull*(v-lam*phi)**2)/np.sum(wfull*v**2))
    rng=np.random.default_rng(3); a,b=rng.random(len(c)),rng.random(len(c))
    left=advance(.3*a+.7*b,0,False)
    right=.3*advance(a,0,False)+.7*advance(b,0,False)
    linear=np.linalg.norm(left-right)/np.linalg.norm(left)
    stem=f"geo3_stratified_{kind}"+("_"+tag if tag else "")
    write_csv(DATA/(stem+"_cycles.csv"),["cycle","time_s","old_ml","S","cycle_ratio"],cycles)
    write_csv(RAW/(stem+"_history.csv"),["cycle","stage","start_s","end_s","volume0_ml","volume1_ml","old0_ml","old1_ml"],history)
    if not tag: np.savez_compressed(RAW/(stem+"_mode.npz"),points=pts,mode=phi,tets=tet)
    write_thresholds(stem,history,full)
    mean_truncated=sum((r[3]-r[2])*(r[-2]+r[-1])/(2*full) for r in history)
    answer=dict(geometry=kind,rings=rings,steps_per_rest=steps,base_spacing_mm=spacing_mm,cycles=ncycles,
                full_nodes=len(c),full_tetrahedra=len(tet),cycle_s=period,lambda_dominant=lam,
                mode_relative_residual=err,linearity_relative_error=linear,e_fold_h=-period/np.log(lam)/3600,
                mean_exit_integral_h_through_last_cycle=mean_truncated/3600,last_S=cycles[-1][3],
                max_relative_rest_refill_drift=counter["drift"],max_relative_cycle_budget_error=counter["budget"],
                stage_min_concentration=counter["min"],stage_max_concentration=counter["max"],
                elapsed_s=time.monotonic()-tstart)
    (DATA/(stem+"_summary.json")).write_text(json.dumps(answer,indent=2),encoding="utf-8")
    print(json.dumps(answer),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,default=ROOT/"config"/"parameters.yaml")
    ap.add_argument("--geometry",nargs="+",choices=KINDS,default=list(KINDS))
    ap.add_argument("--rings",type=int,default=6); ap.add_argument("--steps",type=int,default=4)
    ap.add_argument("--spacing-mm",type=float,default=2.)
    ap.add_argument("--cycles",type=int); ap.add_argument("--tag",default="")
    ap.add_argument("--refresh-thresholds",action="store_true",help="Re-evaluate thresholds from existing raw histories")
    args=ap.parse_args(); p=json.loads(args.config.read_text(encoding="utf-8-sig"))
    with threadpool_limits(limits=1):
        if args.refresh_thresholds:
            for path in RAW.glob("geo3_stratified_*_history.csv"):
                with path.open() as f:
                    parsed=[(int(r[0]),r[1],*map(float,r[2:])) for r in list(csv.reader(f))[1:]]
                write_thresholds(path.name[:-len("_history.csv")],parsed,float(parsed[0][4]))
            sys.exit(0)
        for kind in args.geometry:
            run(p,kind,args.rings,args.steps,args.spacing_mm,args.cycles or p["cycles"],args.tag)
