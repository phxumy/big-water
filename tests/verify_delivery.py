"""Verify packaged COMSOL solutions, links, water budgets, thresholds and viewable images."""
import csv
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/processed_data"


def rows(name):
    with (DATA/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def verify():
    report={"models":[],"documents":[]}
    cfg=json.loads((ROOT/"config/parameters.yaml").read_text("utf-8"))
    for p in sorted((ROOT/"models").rglob("*.mph")):
        with ZipFile(p) as z:
            assert z.testzip() is None,p
            assert "dmodel.xml" in z.namelist() and any(re.match(r"solution\d+\.mphbin$",s) for s in z.namelist()),p
        report["models"].append(str(p.relative_to(ROOT)))
    assert {"axis_drink_base.mph","axis_refill_base.mph","petal_diffusion.mph"} <= {Path(p).name for p in report["models"]}
    for md in [ROOT/"README.md",*sorted((ROOT/"report").glob("*.md"))]:
        for dest in re.findall(r'\]\(([^)]+)\)',md.read_text("utf-8")):
            dest=dest.strip("<>")
            if dest.startswith(("https://","http://","#")): continue
            assert (md.parent/dest.split("#")[0]).exists(),(md.name,dest)
        report["documents"].append(md.name)
    for name in ["ideal_cycles.csv","transport_cycles.csv","transport_fit_cycles.csv",
                 "geo3_stratified_petal_cycles.csv"]:
        data=rows(name)
        survival=np.array([float(r["S"]) for r in data])
        assert abs(survival[0]-1)<1e-10 and abs(survival[1]-cfg["residual_ml"]/cfg["volume_ml"])<1e-8,name
        assert all(np.diff(survival)<=1e-12) and all(survival>=0) and len(data)==cfg["cycles"]+1,name
    full,vr=cfg["volume_ml"],cfg["residual_ml"]
    for stage,start,end in [("drink",full,max(vr,full-cfg["sip_ml"])),("refill",vr,full)]:
        data=rows(f"axis_{stage}_triangle_audit.csv")
        assert abs(float(data[0]["water_ml"])-start)<1e-5 and abs(float(data[-1]["water_ml"])-end)<1e-5
    report["animation_frames"]={}
    for name in ["drink_refill.gif","calibrated_drink_refill.gif","wave3d_pulse.gif"]:
        with Image.open(ROOT/"results/animations"/name) as im:
            report["animation_frames"][name]=im.n_frames
            assert im.n_frames>15
            for i in range(im.n_frames): im.seek(i);im.load()
    independently_propagated=rows("transport_calibrated_cycles.csv")
    calibrated_reference=rows("transport_fit_cycles.csv")
    assert np.allclose([float(r["S"]) for r in independently_propagated],
                       [float(r["S"]) for r in calibrated_reference],rtol=1e-10,atol=0)
    figures=list((ROOT/"results/figures").glob("*.png"))
    for p in figures:
        with Image.open(p) as im: im.verify()
    report["png_figures"]=len(figures)
    (ROOT/"logs/delivery_verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Verified {len(report['models'])} solved MPH files, {report['png_figures']} PNG figures and animation frames {report['animation_frames']}.")


if __name__=="__main__":
    verify()
