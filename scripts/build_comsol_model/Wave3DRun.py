"""Compile and solve 3D linear free-surface motion in local COMSOL 5.4 Batch."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[2]
CASES={"base":(10,0.005),"fine":(6.5,0.005),"timefine":(10,0.0025),"joint":(6.5,0.0025)}


def case(name,params,binpath):
    tmp=Path(tempfile.mkdtemp(prefix="wave3d_"))
    h,dt=CASES[name]; cfg=tmp/"case.properties"
    cfg.write_text(f"case={name}\nradius={params['diameter_mm']/2}\nvolume={params['residual_ml']}\nhmesh={h}\ndt={dt}\n",encoding="ascii")
    source=Path(__file__).with_name("Wave3D.java").read_text()
    def java(path): return path.as_posix().encode("unicode_escape").decode("ascii")
    (tmp/"Wave3D.java").write_text(source.replace("__ROOT__",java(ROOT)).replace("__CONTROL__",java(cfg)),encoding="ascii")
    (tmp/"comsol.prefs").write_text("security.external.filepermission=full\ntempfiles.recovery.autosave=off\n",encoding="ascii")
    subprocess.run([binpath/"comsolcompile.exe","Wave3D.java"],cwd=tmp,check=True)
    if not (tmp/"Wave3D.class").exists():raise RuntimeError("Wave3D compilation failed")
    data=ROOT/f"results/raw_data/wave3d_{name}.csv"
    old=data.stat().st_mtime_ns if data.exists() else 0
    log=ROOT/f"logs/wave3d_{name}.log"
    subprocess.run([binpath/"comsolbatch.exe","-inputfile",tmp/"Wave3D.class","-np","2",
                    "-prefsdir",tmp,"-autosave","off","-nosave","-batchlog",log],cwd=tmp,check=True)
    if not data.exists() or data.stat().st_mtime_ns<=old or "运行 Java 类时出错" in log.read_text(encoding="utf-8",errors="replace"):
        raise RuntimeError(f"3D linear wave failed; inspect {log}")
    print(f"Completed {name}",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comsol",type=Path,default=Path(r"D:\COMSOL Multiphysics 5.4"))
    ap.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    args=ap.parse_args(); p=json.loads((ROOT/"config/parameters.yaml").read_text())
    with ThreadPoolExecutor(max_workers=len(args.cases)) as pool:
        jobs=[pool.submit(case,k,p,args.comsol/"bin/win64") for k in args.cases]
        for job in jobs:job.result()
