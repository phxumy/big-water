"""Compile and solve one moving-surface stage with native COMSOL 5.4 Batch."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def properties_escape(value):
    return "".join(char if ord(char) < 128 else "\\u%04x" % ord(char)
                   for char in str(value).replace("\\", "/"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["drink", "refill"])
    parser.add_argument("--config", type=Path, default=ROOT / "config/parameters.yaml")
    parser.add_argument("--comsol", type=Path, default=Path(os.environ.get(
        "COMSOL_ROOT", "D:/COMSOL Multiphysics 5.4")))
    parser.add_argument("--h-mm", type=float, default=3.0)
    parser.add_argument("--maxstep", type=float, default=.12)
    parser.add_argument("--duration", type=float, help="seconds; default is one complete stage")
    parser.add_argument("--last-sip",action="store_true",
                        help="Start at residual+last partial sip, end flow at zero on the refill reference mesh")
    parser.add_argument("--seed-fields",type=Path,help="Previous stage node CSV, last frame, to initialise u and c")
    parser.add_argument("--rtol", type=float, default=.002)
    parser.add_argument("--label", default="base")
    parser.add_argument("--scalar-form", choices=["nonconservative","conservative"], default="nonconservative")
    parser.add_argument("--export-existing", action="store_true",
                        help="Read the existing solved MPH and re-export fields and integrals")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    fill = args.stage == "refill"
    cfgq = cfg["refill_ml_s"] if fill else -cfg["drink_ml_s"]
    v0 = cfg["residual_ml"] if fill else cfg["volume_ml"]
    if args.last_sip:
        if fill: raise ValueError("--last-sip applies to the drink stage")
        last=(cfg["volume_ml"]-cfg["residual_ml"])%cfg["sip_ml"] or cfg["sip_ml"]
        v0=cfg["residual_ml"]+last
    dv = cfg["volume_ml"] - v0 if fill else min(cfg["sip_ml"],v0-cfg["residual_ml"])
    ramp = .05
    # Integral of startup ramp Qnom*(1-exp(-t/tramp)) equals the target volume.
    from math import exp
    tend = dv / abs(cfgq)
    for _ in range(10):
        tend = dv / abs(cfgq) + ramp * (1-exp(-tend/ramp))
    if args.last_sip:
        tend=dv/abs(cfgq)+ramp
        if tend<2*ramp: raise ValueError("Last sip is too small for the requested two-sided startup ramp")
    pulse=tend
    tend = args.duration or tend
    if tend <= 0 or args.maxstep <= 0 or args.h_mm <= 0:
        raise ValueError("Positive duration, mesh size and time step required")
    times = sorted({0., tend, *[s for s in (.02,.05,.1,.2,.4,.7,1,1.5,2,3,5,7,10,12)
                                if 0 < s < tend]})
    tag = "axis_" + args.stage + "_" + args.label
    out = ROOT / "models/2D" / (tag + ".mph")
    raw = ROOT / "results/raw_data" / tag
    log = ROOT / "logs" / (tag + ("_export" if args.export_existing else "") + ".log")
    for folder in (out.parent, raw.parent, log.parent):
        folder.mkdir(exist_ok=True, parents=True)
    params = dict(stage=args.stage, Rbody=f'{cfg["diameter_mm"]/2}[mm]',
        Hbody=f'{cfg["height_mm"]}[mm]', a=f'{cfg["neck_mm"]/2}[mm]',
        Bdepth=f'{cfg["groove_mm"]}[mm]', Vstart=f'{v0}[ml]', Vfull=f'{cfg["volume_ml"]}[ml]',
        Qnom=f'{cfgq}[ml/s]', tramp=f'{ramp}[s]', rhoWater=f'{cfg["density_kg_m3"]}[kg/m^3]',
        visc=f'{cfg["viscosity_Pa_s"]}[Pa*s]', Dm=f'{cfg["diffusivity_m2_s"]}[m^2/s]',
        Sct=.7, hmax=f'{args.h_mm}[mm]', times=" ".join(map(str,times)),
        rtol=args.rtol, maxstep=f'{args.maxstep}[s]', mph=out, raw=raw,
        post=str(args.export_existing).lower(), scalarform=args.scalar_form,
        stopAtEnd=str(args.last_sip).lower(),tpulse=f"{pulse}[s]",Vres=f'{cfg["residual_ml"]}[ml]')
    bins = args.comsol / "bin/win64"
    with tempfile.TemporaryDirectory(prefix="axis_comsol_") as scratch:
        work = Path(scratch)
        src = Path(__file__).with_name("AxisBottle.java")
        shutil.copy(src, work)
        pref = work / "prefs"
        pref.mkdir()
        if args.seed_fields and not args.export_existing:
            import pandas as pd
            import numpy as np
            seed=pd.read_csv(args.seed_fields)
            final=seed[np.isclose(seed.time_s,seed.time_s.max(),rtol=1e-11,atol=1e-12)]
            cols=["r_m","z_m","u_r_m_s","u_z_m_s","c"]
            arr=final[cols].to_numpy()
            if not np.isfinite(arr).all(): raise ValueError("Seed contains nonfinite values")
            seed_path=work/"seed.txt";np.savetxt(seed_path,arr,fmt="%.17g")
            params["seed"]=seed_path
        (pref / "comsol.prefs").write_text(
            "security.external.filepermission=full\ntempfiles.recovery.autosave=off\n", encoding="ascii")
        (work / "axis.properties").write_text("\n".join(
            f"{k}={properties_escape(v)}" for k,v in params.items()), encoding="ascii")
        result = subprocess.run([str(bins/"comsolcompile.exe"), src.name], cwd=work,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if not (work / "AxisBottle.class").exists():
            raise RuntimeError(result.stdout.decode("gbk", errors="replace"))
        command = [str(bins/"comsolbatch.exe"), "-prefsdir",str(pref),"-autosave","off",
                   "-np","2","-nosave","-inputfile","AxisBottle.class","-batchlog",str(log)]
        stdout_log=log.with_suffix(".stdout.txt")
        with stdout_log.open("wb") as stream:
            result = subprocess.run(command, cwd=work, stdout=stream, stderr=subprocess.STDOUT)
        if stdout_log.stat().st_size==0:
            stdout_log.unlink()
        report = log.read_text(encoding="utf-8-sig",errors="replace")
        if result.returncode or "错误" in report or "Error" in report or not out.exists() or not Path(str(raw)+"_integrals.csv").exists():
            raise RuntimeError(report[-1500:])
        print(out)


if __name__ == "__main__":
    main()
