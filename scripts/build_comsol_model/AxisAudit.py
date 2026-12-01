"""Independent checks of COMSOL ALE fields and 2*pi*r integrated fluxes."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
def samples(vertices):
    """Values at the symmetric degree-2 quadrature points of P1 triangles."""
    return vertices.sum(axis=1,keepdims=True)/6 + vertices/2


def summarize(fields, triangles):
    xyz = fields[["r_m", "z_m"]].to_numpy()[triangles]
    edge1, edge2 = xyz[:,1] - xyz[:,0], xyz[:,2] - xyz[:,0]
    area = abs(edge1[:,0]*edge2[:,1] - edge1[:,1]*edge2[:,0]) / 2
    radius = samples(xyz[:,:,0])
    weights = area[:,None] * (2*np.pi/3) * radius
    concentration = samples(fields.c.to_numpy()[triangles])
    ur = samples(fields.u_r_m_s.to_numpy()[triangles])
    uz = samples(fields.u_z_m_s.to_numpy()[triangles])
    water = weights.sum()
    old = (weights*concentration).sum()
    return dict(
        tri_water_ml=water*1e6, tri_old_ml=old*1e6,
        rms_speed_m_s=np.sqrt((weights*(ur**2+uz**2)).sum()/water),
        c_rms=np.sqrt((weights*concentration**2).sum()/water),
        c_min=fields.c.min(), c_max=fields.c.max(),
        speed_max_m_s=np.hypot(fields.u_r_m_s,fields.u_z_m_s).max(),
        surface_z_m=fields.z_m.max())


def audit(tag, cfg):
    raw = ROOT / "results/raw_data"
    stage = tag.split("_")[1]
    fill = stage == "refill"
    q = cfg["refill_ml_s"] if fill else -cfg["drink_ml_s"]
    v0 = cfg["residual_ml"] if fill else cfg["volume_ml"]
    last_sip=tag=="axis_drink_handoff"
    if last_sip:
        last=(cfg["volume_ml"]-cfg["residual_ml"])%cfg["sip_ml"] or cfg["sip_ml"]
        v0=cfg["residual_ml"]+last
        tend=last/abs(q)+.05
    mesh = pd.read_csv(raw / f"{tag}_triangles.csv").to_numpy()
    fields = pd.read_csv(raw / f"{tag}_fields.csv")
    native = pd.read_csv(raw / f"{tag}_integrals.csv")
    data = []
    for t, f in fields.groupby(fields.time_s.round(10),sort=True):
        row = native.loc[np.isclose(native.time_s,t,rtol=1e-10,atol=1e-12)]
        if len(row) != 1:
            raise ValueError("Unmatched COMSOL output time")
        row = row.iloc[0]
        dose = q*(t-.05*(-np.expm1(-t/.05)))
        target_q=q*(-np.expm1(-t/.05))
        if last_sip:
            ramp=.05
            def onset(x):
                return .5*(x-ramp/np.pi*np.sin(np.pi*x/ramp))
            dose=q*(onset(t) if t<ramp else (t-ramp/2 if t<tend-ramp else
                     tend-ramp-onset(max(0.,tend-t))))
            edge=max(0.,min(t,tend-t,ramp))
            target_q=q*.5*(1-np.cos(np.pi*edge/ramp))
        true_v = v0+dose
        mass_expected = v0 if fill else true_v
        x = dict(case=tag, time_s=t, triangles=len(mesh), **summarize(f,mesh))
        x.update(native_water_ml=row.water_m3*1e6, native_old_ml=row.old_m3*1e6,
            geometric_water_ml=true_v, old_budget_ml=mass_expected,
            volume_error_ml=row.water_m3*1e6-true_v,
            mass_budget_error_ml=row.old_m3*1e6-mass_expected,
            abs_top_mass_residual_ml_s=abs(row.absolute_top_flow_m3_s)*1e6,
            port_in_ml_s=row.jet_relative_in_m3_s*1e6,
            target_port_in_ml_s=target_q,
            outer_surface_leak_ml_s=row.annulus_abs_rel_m3_s*1e6,
            outer_old_net_out_ml_s=row.annulus_old_net_out_m3_s*1e6)
        data.append(x)
    return pd.DataFrame(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", help="Full names such as axis_refill_base")
    args=parser.parse_args()
    cfg=json.loads((ROOT/"config/parameters.yaml").read_text(encoding="utf-8-sig"))
    tags=args.cases or sorted(p.name[:-len("_integrals.csv")] for p in
        (ROOT/"results/raw_data").glob("axis_*_integrals.csv"))
    frames=pd.concat([audit(tag,cfg) for tag in tags],ignore_index=True)
    dest=ROOT/"results/processed_data"
    dest.mkdir(parents=True,exist_ok=True)
    frames.to_csv(dest/"axis_stage_audit.csv",index=False)
    frames[frames.time_s==1].to_csv(dest/"axis_mesh_time_t1.csv",index=False)
    print(frames.groupby("case").tail(1)[["case","time_s","native_water_ml",
        "native_old_ml","c_min","c_max","port_in_ml_s","outer_surface_leak_ml_s"]].to_string(index=False))


if __name__=="__main__":
    main()
