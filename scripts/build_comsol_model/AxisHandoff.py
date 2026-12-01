"""Compare physical starting states and the two independently solved refill stages."""
from pathlib import Path
from io import BytesIO
import zipfile
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from AxisAudit import samples

ROOT=Path(__file__).resolve().parents[2];RAW=ROOT/"results/raw_data"


def fields(label):
    frame=pd.read_csv(RAW/(label+"_fields.csv"))
    return {t:g.sort_values("node") for t,g in frame.groupby(frame.time_s.round(10))}


def compare(src,dst,tri):
    p=dst[["r_m","z_m"]].to_numpy(); srcp=src[["r_m","z_m"]].to_numpy()
    dist,ids=cKDTree(srcp).query(p)
    if dist.max()>1e-8 or len(np.unique(ids))!=len(ids):
        raise ValueError("Physical mesh nodes do not match one-to-one")
    a=src[["u_r_m_s","u_z_m_s","c"]].to_numpy()[ids]
    b=dst[["u_r_m_s","u_z_m_s","c"]].to_numpy()
    g=p[tri];e=g[:,1]-g[:,0];f=g[:,2]-g[:,0]
    w=abs(e[:,0]*f[:,1]-e[:,1]*f[:,0])[:,None]*np.pi*samples(g[:,:,0])/3
    def rms(v,idx):
        return np.sqrt(sum(np.sum(w*samples(v[:,j][tri])**2) for j in idx)/w.sum())
    velocity=rms(b,[0,1]); delta=rms(b-a,[0,1]);cold_diff=rms(b-a,[2])
    return dict(nodes=len(p),max_node_distance_m=dist.max(),source_velocity_rms=rms(a,[0,1]),
        target_velocity_rms=velocity,velocity_delta_rms=delta,
        velocity_delta_relative_to_target=delta/velocity if velocity else np.nan,
        c_delta_rms=cold_diff,max_node_delta_speed=np.linalg.norm((b-a)[:,:2],axis=1).max(),
        max_node_delta_c=abs(b[:,2]-a[:,2]).max(),
        source_old_ml=np.sum(w*samples(a[:,2][tri]))*1e6,
        target_old_ml=np.sum(w*samples(b[:,2][tri]))*1e6,
        water_ml=w.sum()*1e6)


def main():
    drink=fields("axis_drink_handoff"); ref=fields("axis_refill_base"); seeded=fields("axis_refill_handoff")
    tri=pd.read_csv(RAW/"axis_refill_handoff_triangles.csv").to_numpy()
    with zipfile.ZipFile(ROOT/"models/2D/axis_refill_handoff.mph") as archive:
        resources=[p for p in archive.namelist() if p.startswith("resources/fileResource") and p.endswith(".txt")]
        if len(resources)!=1:raise ValueError("Expected one embedded seed table in the refill MPH")
        original=np.loadtxt(BytesIO(archive.read(resources[0])))
    seed=pd.DataFrame(original,columns=["r_m","z_m","u_r_m_s","u_z_m_s","c"])
    result=[dict(stage="embedded_seed_copy",t_s=0,**compare(drink[max(drink)],seed,tri)),
            dict(stage="physical_handoff",t_s=0,**compare(drink[max(drink)],seeded[0],tri))]
    for t in sorted(seeded.keys() & ref.keys()):
        result.append(dict(stage="refill_seeded_vs_quiescent",t_s=t,**compare(ref[t],seeded[t],tri)))
    frame=pd.DataFrame(result)
    out=ROOT/"results/processed_data/axis_stage_handoff.csv"
    frame.to_csv(out,index=False)
    print(frame[frame.t_s.isin([0,.2,.7,2, max(seeded)])].to_string(index=False))


if __name__=="__main__":
    main()
