"""Independent 1D flat-floor comparator with exact frustum volumes, no remap loss.

Vertical cross-sections are assumed uniform. This reduces exactly in the
straight cylindrical portion and approximates the distant wall bands/shoulder.
"""
import json
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import solve_banded
from bottle_geometry import ROOT,DATA,make_profile,write_table

sys.path.insert(0,str(ROOT/"models"/"analytical"))
from ideal import schedule


def solve(p,dz_mm,steps):
    z,r=make_profile(p); events=schedule(p); full=p["volume_ml"]
    def cap(h):
        zz=np.r_[z[z<h],h]
        rr=np.interp(zz,z,r)
        return 1e6*np.pi/3*np.sum(np.diff(zz)*(rr[:-1]**2+rr[:-1]*rr[1:]+rr[1:]**2))
    vv=sorted({e[4] for e in events})
    hh={v:brentq(lambda h:cap(h)-v,0.,z[-1],xtol=1e-14) for v in vv}
    edges=np.unique(np.r_[np.arange(0,hh[full],dz_mm*.001),[hh[v] for v in vv],z[z<hh[full]]])
    # Rounded chart levels can duplicate a nominal grid point by < 1 pm.
    edges=edges[np.r_[True,np.diff(edges)>1e-12]]
    vol=np.diff([cap(h)*1e-6 for h in edges]); centre=(edges[1:]+edges[:-1])*.5
    n={v:np.argmin(abs(edges-hh[v])) for v in vv}
    bands={}
    for stage,t0,t1,_,v,_,_ in events:
        if stage!="rest":continue
        m=n[v]; a=np.zeros((3,m)); a[1,:]=vol[:m]
        face=(t1-t0)/steps*p["diffusivity_m2_s"]*np.pi*np.interp(edges[1:m],z,r)**2/np.diff(centre[:m])
        a[0,1:]=-face; a[2,:-1]=-face; a[1,1:]+=face; a[1,:-1]+=face
        bands[v]=a
    c=np.ones_like(vol)
    for i in range(50):
        before=vol@c
        for stage,t0,t1,v0,v,_,_ in events:
            if stage=="drink": c=c[:n[v]]
            elif stage=="refill": c=np.pad(c,(0,n[v]-len(c)))
            else:
                for _ in range(steps):
                    c=solve_banded((1,1),bands[v],vol[:n[v]]*c,check_finite=False)
        after=vol@c
    lam=after/before
    return dict(column_spacing_mm=dz_mm,steps_per_rest=steps,cells=len(vol),cycles=i+1,
                lambda_dominant=lam,e_fold_h=-events[-1][2]/3600/np.log(lam),full_ml=sum(vol)*1e6)


if __name__=="__main__":
    p=json.loads((ROOT/"config"/"parameters.yaml").read_text())
    rows=[solve(p,dz,steps) for dz,steps in [(.5,16),(.25,32),(.125,64)]]
    write_table("geo3_flat_column_check.csv",rows)
    print(rows)
