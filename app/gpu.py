"""GPU / RAM stats via nvidia-smi and psutil (cached briefly)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time

import psutil

_cache: dict = {"t": 0.0, "data": None}
_NVSMI = shutil.which("nvidia-smi")


def stats(max_age: float = 2.0) -> dict:
    now = time.time()
    if _cache["data"] is not None and now - _cache["t"] < max_age:
        return _cache["data"]
    gpus = []
    if _NVSMI:
        try:
            out = subprocess.run(
                [_NVSMI, "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            ).stdout
            for line in out.strip().splitlines():
                idx, name, used, total, util, temp = [x.strip() for x in line.split(",")]
                gpus.append({"index": int(idx), "name": name, "used_mb": int(used), "total_mb": int(total),
                             "util": _num(util), "temp": _num(temp)})
        except Exception:
            pass
    vm = psutil.virtual_memory()
    data = {"gpus": gpus, "ram_used_mb": round(vm.used / 2**20), "ram_total_mb": round(vm.total / 2**20),
            "cpu_percent": psutil.cpu_percent(interval=None)}
    _cache.update(t=now, data=data)
    return data


def _num(v: str):
    try:
        return float(v)
    except ValueError:
        return None
