"""Parametric bottle liquid meshes and exact hydrostatic clipping of tetrahedra.

All lengths are in metres internally. The STL copy for external CAD uses mm.
Run with a SciPy/Matplotlib environment from any directory.
"""
import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import Delaunay


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "3D"
RAW = ROOT / "results" / "raw_data"
DATA = ROOT / "results" / "processed_data"
KINDS = ("flat", "dome", "petal")


def disk(rings):
    pts = [[0., 0.]]
    for j in range(1, rings + 1):
        count = 5 * j
        phase = (j % 2) * np.pi / count
        theta = 2 * np.pi * np.arange(count) / count + phase
        pts.extend(np.c_[np.cos(theta), np.sin(theta)] * j / rings)
    pts = np.asarray(pts)
    return pts, np.sort(Delaunay(pts).simplices, axis=1)


def floor_height(profile, xy, p):
    s = np.linalg.norm(xy, axis=1)
    a = np.arctan2(xy[:, 1], xy[:, 0])
    dome = np.maximum(0., 1. - (s / .79) ** 2) ** 2
    band = np.sin(np.pi * np.clip((s - .28) / .72, 0., 1.)) ** 2
    if profile == "flat":
        return np.zeros_like(s)
    if profile == "dome":
        return p["groove_mm"] * .001 * dome
    return p["groove_mm"] * .001 * (dome + .76 * band * (.5 + .5 * np.cos(5 * a)))


def make_profile(p):
    H = p["height_mm"] * .001
    R, rn = p["diameter_mm"] * .0005, p["neck_mm"] * .0005
    g_centres = np.asarray([.22, .51, .73]) * H
    width = .013 * H
    z = np.unique(np.r_[np.linspace(0, H, 51), .82*H, .945*H,
                        (g_centres[:, None] + width * np.linspace(-1., 1., 7)).ravel()])
    u = np.clip((z/H - .82)/.125, 0., 1.)
    radius = R - (R-rn) * (u*u*(3.-2.*u))
    for centre in g_centres:
        k = np.abs((z - centre)/width)
        radius -= .014 * R * np.where(k < 1., .5*(1.+np.cos(np.pi*k)), 0.)
    return z, radius


def mesh(xy, tris, bottom, profile_z, radius, adding=(), step=0.0017):
    # Above fade the layers are horizontal, below fade they follow the floor.
    fade = max(.00005, float(bottom.max()) + .00015) if bottom.max() > 1e-12 else .0
    H = profile_z[-1]
    fine_top = min(.135*H, .045)
    z = np.unique(np.round(np.r_[profile_z, np.linspace(0., fine_top, max(3, int(fine_top/step)+1)),
                                fade, list(adding)], 11))
    n = len(xy)
    pts = np.empty((len(z), n, 3))
    pts[:, :, :2] = np.interp(z, profile_z, radius)[:, None, None] * xy
    pts[:, :, 2] = z[:, None]
    if fade > 0:
        pts[:, :, 2] += np.maximum(0., 1.-z/fade)[:, None] * bottom
    a, b, c = tris.T
    local = np.vstack([np.column_stack([a,b,c,c+n]),
                       np.column_stack([a,b,b+n,c+n]), np.column_stack([a,a+n,b+n,c+n])])
    tets = (local[None,:,:] + (np.arange(len(z)-1)*n)[:,None,None]).reshape(-1,4)
    pts = pts.reshape(-1,3)
    det = np.linalg.det(pts[tets[:,1:]]-pts[tets[:,:1]])
    neg = det < 0
    tets[neg, :2] = tets[neg, 1::-1]
    volumes = np.abs(det) / 6
    if volumes.min() <= 0:
        raise ValueError("Invalid zero/negative-volume tetrahedron")
    return pts,tets,volumes,z


def volume_fractions(h, heights):
    """Exact affine tetrahedral fraction below h. Sorted vertex altitudes handle ties."""
    a,b,c,d = heights.T
    fraction = (d <= h).astype(float)
    low = (a < h) & (h <= b) & (a < d)
    aa,bb,cc,dd = heights[low].T
    fraction[low] = (h-aa)**3 / ((bb-aa)*(cc-aa)*(dd-aa))
    high = (c < h) & (h < d)
    aa,bb,cc,dd = heights[high].T
    fraction[high] = 1.-(dd-h)**3/((dd-aa)*(dd-bb)*(dd-cc))
    mid = (b < h) & (h <= c) & (h < d)
    aa,bb,cc,dd = heights[mid].T
    ac,ad,bc,bd = (h-aa)/(cc-aa),(h-aa)/(dd-aa),(h-bb)/(cc-bb),(h-bb)/(dd-bb)
    fraction[mid] = ac*ad*(1.-bd) + ac*bd*(1.-bc) + bc*bd
    return fraction


def water_level(target, heights, volumes):
    return brentq(lambda h: np.sum(volumes*volume_fractions(h, heights)) - target,
                  heights[:,0].min()-1.e-10, heights[:,-1].max()+1.e-10, xtol=1.e-12)


def surface_triangles(tets):
    faces = tets[:, [[0,2,1],[0,1,3],[0,3,2],[1,2,3]]].reshape(-1, 3)
    _, inds, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return faces[inds[counts==1]]


def write_stl(file, vertices, triangles):
    with file.open("wb") as f:
        f.write(b"Interior closed model; unit = millimetre".ljust(80, b" ") + struct.pack("<I", len(triangles)))
        for tri in vertices[triangles]*1000.:
            normal = np.cross(tri[1]-tri[0], tri[2]-tri[0])
            normal /= np.linalg.norm(normal)
            f.write(struct.pack("<12fH", *normal, *tri.flatten(), 0))


def write_mphtxt(path, pts, tets):
    with path.open("w", encoding="ascii") as f:
        f.write("# COMSOL 5.4 mesh, units m\n0 1\n1\n5 mesh1\n1\n3 obj\n0 0 1\n4 Mesh\n4\n3\n")
        f.write(f"{len(pts)}\n0\n")
        np.savetxt(f, pts, "%.13g")
        f.write(f"1\n3 tet\n4\n{len(tets)}\n")
        np.savetxt(f, tets, "%d")
        f.write(f"{len(tets)}\n")
        f.writelines("1\n" for _ in tets)


def write_table(name, rows):
    with (DATA/name).open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def build(kind,p,rings=8,save=True,tilts=True,step=.0017,alias=None):
    xy, tri = disk(rings)
    floor = floor_height(kind,xy,p)
    zp,rp=make_profile(p)
    pts,tets,vol,z=mesh(xy,tri,floor,zp,rp,step=step)
    initial,remain = p["volume_ml"]*1e-6, p["residual_ml"]*1e-6
    if not 0 < remain < initial <= vol.sum():
        raise ValueError(f"{kind} mesh capacity {vol.sum()*1e6:.3f} mL, requested {initial*1e6:.3f} mL; check dimensions.")
    heights=np.sort(pts[tets,2],axis=1)
    full=water_level(initial,heights,vol)
    residual=water_level(remain,heights,vol)
    flat_residual=residual > max(floor.max()+.00015, .00005)
    inserts=[full] + ([residual] if flat_residual else [])
    pts,tets,vol,z=mesh(xy,tri,floor,zp,rp,adding=inserts,step=step)
    full_layer=np.argmin(abs(z-full))
    nw=(full_layer+1)*len(xy)
    wet_tets=tets[np.max(tets,axis=1)<nw]
    wet_vol=vol[np.max(tets,axis=1)<nw].sum()
    base_mask=np.max(pts[tets,2],axis=1)<=residual+1e-10
    summary=dict(geometry=kind,rings=rings,mesh_nodes=len(pts),mesh_tets=len(tets),liquid_nodes=nw,
                 liquid_tets=len(wet_tets),capacity_ml=vol.sum()*1e6,fill_mm=full*1e3,water_ml=wet_vol*1e6,
                 residual_level_mm=residual*1e3,residual_ml=remain*1e6,
                 bottom_max_mm=floor.max()*1e3,aligned_residual=int(flat_residual))
    rows=[]
    if tilts:
        for angle in sorted({0.,float(p["tilt_deg"]),*p["scan"]["tilt_deg"]}):
            # Bottle coordinates: upward unit normal of the undisturbed water plane.
            theta=np.deg2rad(angle)
            altitude=pts[:,2]*np.cos(theta)-pts[:,0]*np.sin(theta)
            elev=np.sort(altitude[tets],axis=1)
            level=water_level(remain,elev,vol)
            f=volume_fractions(level,elev)
            mouth=altitude[-len(xy):].min()
            retained=(vol*volume_fractions(mouth,elev)).sum()
            rows.append(dict(geometry=kind,tilt_deg=angle,free_surface_offset_mm=level*1000,
                             volume_ml=(f*vol).sum()*1e6,static_capacity_at_spill_ml=retained*1e6,
                             stable_with_open_mouth=bool(level<=mouth+1e-10),
                             in_upright_residual_region_ml=(f[base_mask]*vol[base_mask]).sum()*1e6 if flat_residual else ""))
    if save:
        name=alias or kind
        if not alias:
            write_stl(MODEL/f"{kind}_cavity_mm.stl",pts,surface_triangles(tets))
            np.savez_compressed(RAW/f"geo3_{kind}.npz",points=pts,tets=tets,levels=z,xy=xy,
                                floor=floor,tri=tri,initial_level=full,residual_level=residual)
        write_mphtxt(MODEL/f"{name}_liquid.mphtxt",pts[:nw],wet_tets)
        (MODEL/f"{name}_physics.properties").write_text(
            f"hres={residual:.14g}\nD={p['diffusivity_m2_s']:.14g}\ninterval={p['interval_s']:.14g}\n"
            f"width={min(.003,.25*residual):.14g}\n",encoding="ascii")
    return summary,rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"config"/"parameters.yaml")
    parser.add_argument("--rings",type=int,default=8)
    parser.add_argument("--refine-petal",action="store_true",help="Also prepare a 12-ring, 0.9 mm base mesh for the COMSOL check.")
    args=parser.parse_args()
    params=json.loads(args.config.read_text(encoding="utf-8-sig"))
    summaries,rows=[],[]
    for kind in KINDS:
        summary,tilt=build(kind,params,args.rings)
        summaries.append(summary); rows.extend(tilt); print(summary, flush=True)
    write_table("geo3_geometry.csv",summaries)
    write_table("geo3_static_tilt.csv",rows)
    if args.refine_petal:
        row,refined_tilt=build("petal",params,12,tilts=True,step=.0009,alias="petal_refined")
        write_table("geo3_refined_geometry.csv",[row])
        write_table("geo3_refined_tilt.csv",refined_tilt)
