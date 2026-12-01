"""Build and solve one independently reproducible 3-D two-phase subcase in local COMSOL."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import math

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=Path(r"D:\COMSOL Multiphysics 5.4\bin\win64"))
    ap.add_argument("--mesh-mm", type=float, default=8.0)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--angle", type=float, help="Peak tilt of effective gravity (deg). Defaults to config shake setting.")
    ap.add_argument("--gamma", type=float, default=.00001, help="Level-set reinitialization speed (m/s)")
    ap.add_argument("--end", type=float, default=.06, help="Last requested output (s), positive multiple of 0.01")
    ap.add_argument("--conservative",action="store_true",help="Conservative level-set convection, streamline stabilization and manual field scales")
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--tag",default="configured")
    args = ap.parse_args()
    conf = json.loads((ROOT/"config/parameters.yaml").read_text(encoding="utf-8"))
    if min(args.dt,args.end,args.mesh_mm,args.gamma)<=0 or not math.isclose(round(args.end*100),args.end*100):
        ap.error("Use positive time steps, mesh, reinitialization speed and a final time on the 0.01 s output grid.")
    angle = conf["slosh_angles_deg"][conf["shake"]] if args.angle is None else args.angle
    name = "slosh_" + args.tag
    log_path = ROOT/"logs"/(name + ".log")
    template = (ROOT/"scripts/build_comsol_model/ResidualSlosh.java").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="water_slosh_") as folder:
        run = Path(folder)
        prefs = run/"prefs"
        prefs.mkdir()
        (prefs/"comsol.prefs").write_text("security.external.filepermission=full\ntempfiles.recovery.autosave=off\n")
        vals = dict(OUTPUT_DIR=run.as_posix(), RADIUS=conf["diameter_mm"]/2, VOLUME=conf["residual_ml"],
                    RHO=conf["density_kg_m3"], MU=conf["viscosity_Pa_s"], HMAX=args.mesh_mm,
                    DT=args.dt, ANGLE=angle, GAMMA=args.gamma, END=args.end,PERIOD=conf["slosh_period_s"],
                    CONSERVATIVE=str(args.conservative).lower())
        for key, val in vals.items():
            template = template.replace("__"+key+"__", str(val))
        (run/"ResidualSlosh.java").write_text(template, encoding="utf-8")
        with log_path.open("wb") as log:
            for argv in [[args.bin/"comsolcompile.exe","ResidualSlosh.java"],
                         [args.bin/"comsolbatch.exe","-np",str(args.cores),"-prefsdir",prefs,
                          "-autosave","off","-inputfile",run/"ResidualSlosh.class","-nosave"]]:
                result = subprocess.run(list(map(str,argv)), cwd=run, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f"COMSOL exit code {result.returncode}. See {log_path}")
                if str(argv[0]).endswith("comsolcompile.exe") and not (run/"ResidualSlosh.class").is_file():
                    raise RuntimeError(f"COMSOL did not compile the model. See {log_path}")
        if not (run/"history.csv").is_file():
            raise RuntimeError(f"COMSOL did not finish the integral audit. See {log_path}")
        shutil.copy2(run/"history.csv",ROOT/"results/raw_data"/(name + ".csv"))
        shutil.copy2(run/"pool.mph",ROOT/"models/3D"/(name + ".mph"))


if __name__ == "__main__":
    main()
