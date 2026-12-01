"""Capture non-sensitive executable, runtime and local license-probe evidence."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]


def main():
    comsol=Path(os.environ.get("COMSOL_ROOT",r"D:\COMSOL Multiphysics 5.4"))
    binary=comsol/"bin/win64"
    batch=binary/"comsolbatch.exe"
    version=subprocess.run([str(batch),"-version"],capture_output=True).stdout.decode("gbk",errors="replace").strip() if batch.exists() else ""
    license_probe=ROOT/"logs/axis_license.stdout.txt"
    details={
        "system":platform.platform(),"comsol_root":str(comsol),"comsol_version":version,
        "tools":{x:(binary/x).is_file() for x in ["comsol.exe","comsolbatch.exe","comsolcompile.exe","comsolmphserver.exe"]},
        "java_runtime_bundled":(comsol/"java/win64/jre/bin/java.exe").is_file(),
        "matlab_detected":Path("D:/Matlab R2021a/bin/matlab.exe").is_file(),
        "matlab_livelink_directory_detected":(comsol/"mli").is_dir(),
        "python":sys.executable,"python_version":sys.version,
        "packages":{x:importlib.metadata.version(x) for x in ("numpy","scipy","pandas","matplotlib","pillow","threadpoolctl")},
        "java_api_probe_from_this_run":license_probe.read_text("utf-8-sig",errors="replace").splitlines() if license_probe.exists() else []
    }
    (ROOT/"logs/environment.json").write_text(json.dumps(details,indent=2,ensure_ascii=False),encoding="utf-8")
    print(version,sys.executable)


if __name__=="__main__":
    main()
