"""Build a self-contained portable folder (no uv / Python install needed on the target).

    uv run python tools/build_portable.py --out C:/portables/LLM-Inference-Manager \
        --llama-cpp C:/llama-cpp --with-profiles

Layout produced:
    python/      standalone CPython (python-build-standalone, from uv) + dependencies
    llama-cpp/   optional copy of a llama.cpp build
    app/ examples/ docs/ README.md
    data/        settings.json with paths relative to the folder (+ optional profiles)
    run.bat, LLM Inference Manager.vbs
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")

RUN_BAT = r"""@echo off
rem LLM Inference Manager (portable). Options: --browser | --headless
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
"%~dp0python\python.exe" -m app %*
"""

VBS = r"""' LLM Inference Manager (portable) - desktop window without a console
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
here = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = here
sh.Environment("Process")("PYTHONNOUSERSITE") = "1"
q = Chr(34)
sh.Run q & here & "\python\pythonw.exe" & q & " -m app", 0, False
"""


def run(cmd: list[str]) -> None:
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=True)


def find_standalone_python(version: str) -> Path:
    out = subprocess.run(["uv", "python", "dir"], capture_output=True, text=True, check=True).stdout.strip()
    cands = sorted(Path(out).glob(f"cpython-{version}.*-windows-x86_64-none"), reverse=True)
    for c in cands:
        if (c / "python.exe").is_file() and (c / "pythonw.exe").is_file():
            return c
    raise SystemExit(f"no uv-managed CPython {version} found - run: uv python install {version}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="C:/portables/LLM-Inference-Manager")
    ap.add_argument("--python", default="3.12")
    ap.add_argument("--llama-cpp", default="", help="folder with llama-server.exe to bundle")
    ap.add_argument("--with-profiles", action="store_true", help="copy data/profiles.json (your models)")
    ap.add_argument("--force", action="store_true", help="replace an existing output folder")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists():
        if not a.force:
            raise SystemExit(f"{out} exists - pass --force to rebuild it")
        if (out / "data").is_dir():  # keep the user's portable data across rebuilds
            shutil.copytree(out / "data", ROOT / "build" / "portable-data-backup", dirs_exist_ok=True)
        shutil.rmtree(out)
    out.mkdir(parents=True)

    print("[1/5] python runtime")
    src = find_standalone_python(a.python)
    shutil.copytree(src, out / "python", ignore=IGNORE)
    (out / "python" / "Lib" / "EXTERNALLY-MANAGED").unlink(missing_ok=True)

    print("[2/5] dependencies")
    req = ROOT / "build" / "requirements.txt"
    req.parent.mkdir(exist_ok=True)
    req.write_text(subprocess.run(["uv", "export", "--no-dev", "--no-hashes", "--no-emit-project",
                                   "--format", "requirements-txt"], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout, encoding="utf-8")
    run(["uv", "pip", "install", "--python", str(out / "python" / "python.exe"), "-r", str(req)])

    print("[3/5] app files")
    for d in ("app", "examples", "docs"):
        if (ROOT / d).is_dir():
            shutil.copytree(ROOT / d, out / d, ignore=IGNORE)
    shutil.copy2(ROOT / "README.md", out / "README.md")
    (out / "run.bat").write_text(RUN_BAT.replace("\n", "\r\n"), encoding="ascii")
    (out / "LLM Inference Manager.vbs").write_text(VBS.replace("\n", "\r\n"), encoding="ascii")

    print("[4/5] llama.cpp")
    exe = ""
    if a.llama_cpp:
        shutil.copytree(a.llama_cpp, out / "llama-cpp")
        exe = "llama-cpp/llama-server.exe"
        print("  bundled", a.llama_cpp)

    print("[5/5] data")
    (out / "data").mkdir()
    backup = ROOT / "build" / "portable-data-backup"
    cur = json.loads((backup / "settings.json").read_text(encoding="utf-8")) if (backup / "settings.json").is_file() \
        else json.loads((ROOT / "data" / "settings.json").read_text(encoding="utf-8")) \
        if (ROOT / "data" / "settings.json").is_file() else {}
    if exe:
        cur["llama_server_path"] = exe
    cur.setdefault("model_dirs", [])
    (out / "models").mkdir(exist_ok=True)
    if "models" not in cur["model_dirs"]:
        cur["model_dirs"].append("models")  # drop GGUF files into <portable>/models
    (out / "data" / "settings.json").write_text(json.dumps(cur, indent=2), encoding="utf-8")
    prof_src = backup / "profiles.json" if (backup / "profiles.json").is_file() else ROOT / "data" / "profiles.json"
    if a.with_profiles and prof_src.is_file():
        shutil.copy2(prof_src, out / "data" / "profiles.json")
    shutil.rmtree(backup, ignore_errors=True)

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20
    print(f"\nportable build ready: {out}  ({size:.0f} MB)")


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("the portable build targets Windows")
    main()
