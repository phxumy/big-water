"""Run the periodic transport study, including independent outlet accounting."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from transport_model import Cycle, ROOT, parameters

OUT = ROOT/'results/processed_data'
RAW = ROOT/'results/raw_data'
THRESHOLDS = (1e-1,1e-2,1e-3,1e-4,1e-6)

def crossing_fraction(initial, removed, limit):
    # An equality at the exact end of a sip must not be deferred until the next hour.
    fuzz=2.e-12*limit
    if removed>0 and initial+fuzz>=limit and initial-removed<=limit+fuzz:
        return float(np.clip((initial-limit)/removed,0.,1.))
    return None


def save_csv(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def outlet_segments(cyc, step, mass):
    """Integrate the old-water outflow over the actually removed parts of axial slabs."""
    edges = step.v0*cyc.b.q
    slab = mass.reshape(cyc.b.nz,cyc.b.nr).sum(axis=1)
    for j in range(cyc.b.nz-1,-1,-1):
        dv = edges[j+1]-max(edges[j],step.v1)
        if dv<=0:
            break
        yield dv/cyc.cfg['drink_ml_s'], dv/(edges[j+1]-edges[j])*slab[j]


def direct(cfg, settings, prefix="transport"):
    c = Cycle(cfg,*settings)
    b, v0 = c.b,c.v0
    lam, eigenmass, iterations, eres = c.mode()
    phi = eigenmass/b.w
    phi /= max(phi)
    rc, zc = b.centers(v0)
    m = b.w.copy()
    hist, cycles, regions, thresholds, frames = [], [], [], [], []
    ext = {'min_c':1.,'max_c':0.,'step_relative_balance_error':0.,'step_absolute_balance_error':0.,
           'refill_rest_relative_mass_error':0.,'cumulative_relative_balance_error':0.}
    cumulative_out = 0.
    mean_time = 0.
    masks = c.masks()
    ncycles = int(cfg['cycles'])

    def snapshot(n, stage, t, vol, state):
        r,z = b.edges(vol)
        frames.append((n,stage,t,vol,(state/b.w*v0/vol).reshape(b.nz,b.nr),r,z))

    def record_cycle(n):
        S = m.sum()
        cycles.append(dict(cycle=n,time_s=n*c.period,S=S,V_old_ml=S*v0,S_ideal=(cfg['residual_ml']/v0)**n,
                           direct_ratio=(S/cycles[-1]['S'] if n and cycles[-1]['S'] else np.nan),
                           mode_shape_L1=(np.linalg.norm(m/S-eigenmass,1) if S>1e-295 else np.nan)))
        for name,mask2d in masks.items():
            mask = mask2d.ravel()
            frac = b.w[mask].sum()
            regions.append(dict(cycle=n,region=name,water_ml=frac*v0,mean_c=m[mask].sum()/frac if frac>0 else np.nan,
                                V_old_ml=v0*m[mask].sum(),mode_mean_normalized=phi[mask]@b.w[mask]/frac if frac>0 else np.nan))

    def event(n, stage, t, vol, state):
        s = state.sum()
        hist.append(dict(cycle=n,stage=stage,time_s=t,water_ml=vol,S=s,V_old_ml=s*v0))

    snapshot(0,'initial',0,v0,m)
    event(0,'initial',0,v0,m)
    record_cycle(0)
    for n in range(1,ncycles+1):
        tstart = (n-1)*c.period
        for step in c.steps:
            before = m.sum()
            released = 0.
            time = tstart+step.t0
            if step.kind=='drain':
                for dt,dm in outlet_segments(c,step,m):
                    s_initial = before-released
                    for limit in THRESHOLDS:
                        frac=crossing_fraction(s_initial,dm,limit)
                        if frac is not None and not any(x['target_S']==limit for x in thresholds):
                            crossing = time+frac*dt
                            thresholds.append(dict(target_S=limit,removed_percent=100*(1-limit),cycle=n,
                              completed_cycles_before=n-1,time_s=crossing,time_h=crossing/3600,stage=step.label))
                    mean_time += dt*(s_initial-.5*dm)
                    released += dm
                    time += dt
                if n==1 and step.label in ('sip_1',f'sip_{c.n_sips}'):
                    vh = .5*(step.v0+step.v1)
                    snapshot(n,step.label+'_half',tstart+.5*(step.t1+step.t0),vh,b.drain(step.v0,vh)@m)
            else:
                mean_time += before*(step.t1-step.t0)
            m = step.run(m)
            after = m.sum()
            if before>1e-280:
                err = abs(before-after-released)
                ext['step_relative_balance_error'] = max(ext['step_relative_balance_error'],err/before)
                ext['step_absolute_balance_error'] = max(ext['step_absolute_balance_error'],err)
                if step.kind!='drain':
                    ext['refill_rest_relative_mass_error'] = max(ext['refill_rest_relative_mass_error'],err/before)
            cumulative_out += released
            ext['cumulative_relative_balance_error'] = max(ext['cumulative_relative_balance_error'],abs(1-after-cumulative_out))
            conc = m/b.w*v0/step.v1
            ext['min_c'] = min(ext['min_c'],float(conc.min()))
            ext['max_c'] = max(ext['max_c'],float(conc.max()))
            stage = step.label
            if stage.startswith('sip_diffusion_'):
                continue
            if step.kind=='fill' and int(stage.split('_')[1]) not in set(np.ceil(np.linspace(1,settings[2],10)).astype(int)):
                continue
            absolute_t = tstart+step.t1
            event(n,stage,absolute_t,step.v1,m)
            if n<=3 or (stage=='cycle_end' and n in {5,10,20,50,ncycles}):
                snapshot(n,stage,absolute_t,step.v1,m)
        record_cycle(n)
    rq, zq = rc.ravel()[np.argmax(phi)], zc.ravel()[np.argmax(phi)]
    final_ratio = [row['direct_ratio'] for row in cycles if row['S']>1e-250 and row['cycle']>=5][-1:]
    # Positive order bound Kp <= r*p, m_final <= a*p. Survival decreases within a cycle.
    order_upper=float(np.max(c(eigenmass)/eigenmass))
    tail_bound=c.period*float(np.max(m/eigenmass))/(1-order_upper) if order_upper<1 else None
    summary = dict(grid_nr=settings[0], grid_nz=settings[1],fill_steps=settings[2], rest_steps=settings[3],
        geometry_capacity_ml=b.v[-1],calibrated_level_mm=b.edges(v0)[1][-1,0]*1000,period_s=c.period,
        n_sips=c.n_sips,eigenvalue=lam,eigen_iterations=iterations,eigen_residual_L1=eres,
        lifetime_s=-c.period/np.log(lam),truncated_mean_residence_s=mean_time,
        mean_tail_upper_bound_s=tail_bound,collatz_upper=order_upper,
        last_S=cycles[-1]['S'],last_resolved_direct_ratio=final_ratio,
        c_mode_peak_r_mm=rq*1000,c_mode_peak_z_mm=zq*1000,geometric_flux_residual=c.geometry_error,
        region_mode_mass_fractions={name:eigenmass[mask.ravel()].sum() for name,mask in masks.items()},
        near_peak_fraction=float(b.w[phi>.9].sum()), **ext)
    OUT.mkdir(parents=True,exist_ok=True)
    RAW.mkdir(parents=True,exist_ok=True)
    for name,data in [('cycles',cycles),('history',hist),('regions',regions),('thresholds',thresholds)]:
        if data:
            save_csv(f'{prefix}_{name}.csv',data)
    F = list(zip(*frames))
    np.savez_compressed(RAW/(prefix+'_fields.npz'),cycle=F[0],stage=F[1],time_s=F[2],water_ml=F[3],
                        c=F[4],r_edges_m=F[5],z_edges_m=F[6],mode=phi.reshape(b.nz,b.nr),
                        r_center_m=rc,z_center_m=zc,cell_volume_full_ml=(v0*b.w).reshape(b.nz,b.nr))
    (OUT/(prefix+'_summary.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--grid',nargs=2,type=int,default=[60,164],metavar=('NR','NZ'))
    p.add_argument('--fill-steps',type=int,default=96)
    p.add_argument('--rest-steps',type=int,default=16)
    p.add_argument('--calibrated',action='store_true',help='Use the stored CFD holdout-validated fit and write independent case files.')
    a=p.parse_args()
    cfg=parameters()
    prefix="transport"
    if a.calibrated:
        fit=json.loads((OUT/'transport_fit_summary.json').read_text(encoding='utf-8'))
        if not fit['holdout_passed']: raise ValueError("No accepted fit for the current case.")
        cfg['transport_return_strength'],cfg['transport_jet_spread']=fit['optimal_parameters']
        prefix="transport_calibrated"
    print(json.dumps(direct(cfg,[*a.grid,a.fill_steps,a.rest_steps],prefix),indent=2))
