"""Mesh/time refinement, pure-surface-drain remap benchmark and operator audit."""
import argparse
import csv
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/run_simulation'))
from transport_model import Cycle, ROOT, parameters
from transport_run import OUT, outlet_segments, crossing_fraction, save_csv, THRESHOLDS


def benchmark(c):
    b = c.b
    # Start with a bottom patch exactly aligned to the initial grid, independent of radius.
    cut = b.q[np.argmin(abs(b.q-.02))]
    m = (b.w.reshape(b.nz,b.nr)*(b.q[1:,None]<=cut)).ravel()
    for st in c.steps:
        if st.kind=='drain':
            m=st.run(m)
    vr=c.cfg['residual_ml']
    edges=vr*b.q
    exact=(np.maximum(0.,np.minimum(edges[1:],cut*c.v0)-edges[:-1])[:,None]*b.da/c.v0).ravel()
    return np.linalg.norm(m-exact,1)/sum(exact)


def solve_refinement(spec):
    kind,nr,nz,nf,nt=spec
    c=Cycle(parameters(),nr,nz,nf,nt)
    b=c.b
    # First power iterates coincide with the direct transients after scalar normalization.
    # Retain their true mass to locate discharge thresholds while obtaining the mode.
    mass=b.w.copy()
    scale=1.
    thresholds={}
    for iteration in range(1,100):
        nxt=mass.copy()
        for st in c.steps:
            if iteration<=8 and st.kind=='drain':
                old=nxt.sum()*scale
                time=(iteration-1)*c.period+st.t0
                for dt,dm_normalized in outlet_segments(c,st,nxt):
                    dm=dm_normalized*scale
                    for lim in THRESHOLDS:
                        frac=crossing_fraction(old,dm,lim)
                        if lim not in thresholds and frac is not None:
                            thresholds[lim]=(time+dt*frac)/3600
                    time+=dt
                    old-=dm
            nxt=st.run(nxt)
        lam=nxt.sum()
        scale*=lam
        nxt/=lam
        change=np.linalg.norm(mass-nxt,1)
        mass=nxt
        if change<2e-11:
            break
    test=c(mass)
    lam=test.sum()
    rc,zc=b.centers(c.v0)
    mode=mass/b.w
    peak=mode.argmax()
    row=dict(kind=kind,nr=nr,nz=nz,fill_steps=nf,rest_steps=nt,lambda_max=lam,
        tau_hours=-c.period/3600/np.log(lam),mode_residual=np.linalg.norm(test-lam*mass,1)/lam,
        peak_r_mm=1000*rc.ravel()[peak],peak_z_mm=1000*zc.ravel()[peak],
        centroid_r_mm=1000*(mass@rc.ravel()),centroid_z_mm=1000*(mass@zc.ravel()),
        drain_patch_relative_l1=benchmark(c),geom_flux_residual=c.geometry_error)
    for lim in THRESHOLDS:
        row['time_h_S_'+str(lim)] = thresholds.get(lim,np.nan)
    return row


def audits():
    cfg=parameters()
    c=Cycle(cfg,18,48,48,8)
    w=c.b.w
    rng=np.random.default_rng(197)
    x,y=w*rng.random(len(w)),w*rng.random(len(w))
    kx,ky=c(x),c(y)
    combo=c(.4*x+.7*y)
    lin=np.linalg.norm(combo-.4*kx-.7*ky,1)/np.linalg.norm(combo,1)
    twin=Cycle(cfg,18,48,48,8)
    repeat=np.max(np.abs(kx-twin(x)))
    full=c.v0
    vr=cfg['residual_ml']
    uniform=w.copy()
    for st in c.steps:
        if st.kind=='drain':
            uniform=st.run(uniform)
    water_remap_err=float(np.abs(uniform/w*full/vr-1).max())
    vrefilled=sum(s.v1-s.v0 for s in c.steps if s.kind=='fill')
    vdrain=sum(s.v0-s.v1 for s in c.steps if s.kind=='drain')
    first=float(c(w).sum())
    assert abs(first-vr/full)<2e-11 and lin<5e-12 and water_remap_err<1e-10
    assert abs(vdrain-(full-vr))<1e-10 and abs(vrefilled-vdrain)<1e-10
    return dict(operator_linearity_relative_L1=lin,repeat_rebuild_max_abs=repeat,
        drain_uniform_max_error=water_remap_err,one_cycle_S_uniform=first,
        expected_one_cycle_S_uniform=vr/full,drain_volume_ml=vdrain,refill_volume_ml=vrefilled,
        period_s=c.period,sharply_fitted_liquid_domain=True)


def run(workers):
    rowspec=[('space',a,b,96,16) for a,b in
             [(14,36),(32,88),(44,120),(60,164),(80,220),(108,296),(144,396),(184,506)]]
    rowspec += [('time',60,164,a,b) for a,b in [(24,4),(48,8),(192,32)]]
    rowspec += [('space_time',108,296,192,32),('space_time',144,396,192,32)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[]
        for r in pool.map(solve_refinement,rowspec):
            print(r,flush=True)
            rows.append(r)
            save_csv('transport_convergence.csv',rows)
    checks=audits()
    (OUT/'transport_validation.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    run(p.parse_args().workers)
