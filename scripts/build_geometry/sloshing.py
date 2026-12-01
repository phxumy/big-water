"""Three-dimensional gravity-wave modes for the upright residual liquid.

Linear inviscid, irrotational small-amplitude waves, slip/impermeable wall,
atmospheric free surface; no capillarity or contact-line friction. P1 tetrahedra.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from bottle_geometry import ROOT, RAW, KINDS, disk, floor_height, make_profile, write_table


def residual_mesh(p,kind,rings):
    # For a fully wetted floor below an unwaisted cylindrical lower bottle,
    # V = A*h - integral b(x,y)dxdy, exactly for a piecewise-affine floor.
    xy,tris=disk(rings)
    s=floor_height(kind,xy,p)
    xy=xy*p["diameter_mm"]*.0005
    area=np.abs(np.cross(xy[tris[:,1]]-xy[tris[:,0]],xy[tris[:,2]]-xy[tris[:,0]]))*.5
    h=(p["residual_ml"]*1e-6+np.dot(area,s[tris].mean(axis=1)))/area.sum()
    if h<=s.max() or h>=.20*p["height_mm"]*.001:
        raise ValueError("Sloshing comparison requires a fully wetted floor and surface below the first body groove.")
    nl=max(5,rings//2+1); n=len(xy)
    z=s+(h-s)*np.linspace(0,1,nl+1)[:,None]
    pts=np.c_[np.tile(xy,(nl+1,1)),z.ravel()]
    a,b,c=tris.T
    loc=np.vstack([np.c_[a,b,c,c+n],np.c_[a,b,b+n,c+n],np.c_[a,a+n,b+n,c+n]])
    tets=(loc[None,:,:]+(np.arange(nl)*n)[:,None,None]).reshape(-1,4)
    return xy,tris,pts,tets,area,h


def assemble(tris,pts,tets,area):
    edge=pts[tets[:,1:]]-pts[tets[:,0,None]]
    volume=np.abs(np.linalg.det(edge))/6.
    gr=np.linalg.inv(edge).transpose(0,2,1)
    grad=np.concatenate([-gr.sum(axis=1)[:,None,:],gr],axis=1)
    kel=volume[:,None,None]*(grad@grad.transpose(0,2,1))
    i=np.repeat(tets,4,axis=1); j=np.tile(tets,(1,4))
    K=coo_matrix((kel.ravel(),(i.ravel(),j.ravel())),shape=(len(pts),len(pts))).tocsc()
    bm=area[:,None,None]*(np.eye(3)+1.)/12
    n=np.max(tris)+1
    Bs=coo_matrix((bm.ravel(),(np.repeat(tris,3,axis=1).ravel(),np.tile(tris,(1,3)).ravel())),shape=(n,n)).toarray()
    return K,Bs,volume


def evaluate(p,kind,rings,store=False):
    xy,tris,pts,tets,area,h=residual_mesh(p,kind,rings)
    K,B,vol=assemble(tris,pts,tets,area)
    n=len(xy)
    A=K[:-n,:-n]; C=K[:-n,-n:]
    lifting=splu(A).solve(C.toarray())
    S=K[-n:,-n:].toarray()-C.T@lifting
    lam,mode=eigh(.5*(S+S.T),B)
    omega=np.sqrt(9.80665*np.maximum(lam,0))
    # Initially at rest with a small free-surface tilt of one degree about y,
    # then released. All modes use the same consistent free-surface mass norm.
    eta=xy[:,0]*np.tan(np.deg2rad(1.))
    eta-=np.sum(B@eta)/B.sum()
    coeff=mode.T@B@eta
    period=2*np.pi/omega[1]
    analytic_radius=p["diameter_mm"]*.0005
    k=1.841183781/analytic_radius
    analytic=2*np.pi/np.sqrt(9.80665*k*np.tanh(k*h))
    if store:
        t=np.linspace(0,4*period,201)
        trajectory=mode@((coeff[:,None])*np.cos(omega[:,None]*t))
        velocity=mode@((-coeff*omega)[:,None]*np.sin(omega[:,None]*t))
        # Surface eigenvectors within a nearly degenerate pair can rotate with
        # mesh changes. Use the x-oriented projection onto the first pair.
        phi=mode[:,1:3]@coeff[1:3]
        np.savez_compressed(RAW/f"geo3_slosh_{kind}.npz",xy=xy,tri=tris,time=t,eta=trajectory.T,
                            mode=phi/max(abs(phi)),frequency_hz=omega/(2*np.pi),vertical_velocity=velocity.T)
    return dict(geometry=kind,rings=rings,nodes=len(pts),tetrahedra=len(tets),volume_ml=vol.sum()*1e6,
                liquid_height_mm=h*1000,first_period_s=period,first_frequency_hz=omega[1]/(2*np.pi),
                second_frequency_hz=omega[2]/(2*np.pi),pair_initial_energy_pct=100*sum(coeff[1:3]**2)/sum(coeff**2),
                flat_cylinder_exact_period_s=analytic if kind=="flat" else "",
                flat_relative_period_error_pct=100*(period/analytic-1) if kind=="flat" else "")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"config"/"parameters.yaml")
    parser.add_argument("--rings",type=int,nargs="+",default=[6,8,12])
    args=parser.parse_args()
    p=json.loads(args.config.read_text(encoding="utf-8-sig"))
    rows=[]
    with threadpool_limits(limits=2):
        for kind in KINDS:
            for rings in args.rings:
                row=evaluate(p,kind,rings,rings==max(args.rings))
                rows.append(row); print(row,flush=True)
    write_table("geo3_sloshing.csv",rows)
