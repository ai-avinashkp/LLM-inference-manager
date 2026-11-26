"""Supervises the single `llama-server` router process and talks to its API."""

from __future__ import annotations

import collections
import ctypes
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

from .config import DATA_DIR, PRESET_INI, ROUTER_PID_FILE, Settings
from .profiles import display_cmd, router_argv

_SPAWN_RE = re.compile(r"spawning server instance with name=(\S+) on port (\d+)")
_CHILD_RE = re.compile(r"^\[(\d+)\]\s?(.*)$")
LOG_LINES = 8000


def _kill_tree(pid: int) -> None:
    try:
        procs = psutil.Process(pid).children(recursive=True) + [psutil.Process(pid)]
    except psutil.Error:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=10)


# ---------------------------------------------------------------- Windows job object
# Processes in a job with KILL_ON_JOB_CLOSE are terminated by the OS when the last handle
# to the job closes, i.e. when llamaServe exits for any reason. Child processes the router
# spawns are placed in the same job automatically.

_job_handle = None


def _bind_to_app_lifetime(proc: subprocess.Popen) -> None:
    global _job_handle
    if sys.platform != "win32":
        return
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    if _job_handle is None:
        h = k32.CreateJobObjectW(None, None)
        if not h:
            return
        info = EXTENDED_LIMIT()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):
            return
        _job_handle = h
    k32.AssignProcessToJobObject(_job_handle, int(proc._handle))  # type: ignore[attr-defined]


class LogBuffer:
    def __init__(self, maxlen: int = LOG_LINES) -> None:
        self._lines: collections.deque[dict] = collections.deque(maxlen=maxlen)
        self._seq = 0
        self._lock = threading.Lock()

    def add(self, src: str, text: str) -> None:
        with self._lock:
            self._seq += 1
            self._lines.append({"seq": self._seq, "ts": time.time(), "src": src, "text": text})

    def since(self, seq: int, src: str | None = None, limit: int = 1000) -> list[dict]:
        with self._lock:
            items = [ln for ln in self._lines if ln["seq"] > seq and (not src or ln["src"] == src)]
        return items[-limit:]

    @property
    def last_seq(self) -> int:
        return self._seq


def port_in_use(host: str, port: int) -> bool:
    h = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((h, port)) == 0


class RouterManager:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.started_at: float | None = None
        self.logs = LogBuffer()
        self.port_to_model: dict[str, str] = {}
        self.last_exit: int | None = None
        self.last_error = ""
        self.launched_settings: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._logfile = None

    # -------------------------------------------------------------- process control

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, s: Settings) -> None:
        with self._lock:
            if self.running:
                return
            self.last_error = ""
            if not Path(s.llama_server_path).is_file():
                raise RuntimeError(f"llama-server not found at '{s.llama_server_path}'. Fix it in Settings.")
            if port_in_use(s.router_host, s.router_port) and not self.cleanup_orphan(s):
                raise RuntimeError(
                    f"Port {s.router_port} is already in use (another llama-server or app?). "
                    "Stop it or change the router port in Settings.")
            argv = router_argv(s)
            self.logs.add("app", "starting router: " + display_cmd(argv))
            flags = 0
            if sys.platform == "win32":
                flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            self.proc = subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                cwd=str(DATA_DIR), creationflags=flags, bufsize=0,
            )
            if s.stop_router_on_exit:
                # Router + every model process it spawns die with llamaServe, even on a crash.
                _bind_to_app_lifetime(self.proc)
            try:
                ROUTER_PID_FILE.write_text(json.dumps({
                    "pid": self.proc.pid, "create_time": psutil.Process(self.proc.pid).create_time(),
                    "port": s.router_port}), encoding="utf-8")
            except (OSError, psutil.Error):
                pass
            self.started_at = time.time()
            self.port_to_model.clear()
            self.launched_settings = {k: getattr(s, k) for k in Settings.ROUTER_FIELDS}
            try:
                self._logfile = open(DATA_DIR / "router.log", "w", encoding="utf-8", errors="replace")
            except OSError:
                self._logfile = None
            threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue
            src = "router"
            m = _CHILD_RE.match(line)
            if m:
                src = self.port_to_model.get(m.group(1), f"port {m.group(1)}")
                line = m.group(2)
            else:
                sm = _SPAWN_RE.search(line)
                if sm:
                    self.port_to_model[sm.group(2)] = sm.group(1)
            self.logs.add(src, line)
            if self._logfile:
                try:
                    self._logfile.write(f"[{src}] {line}\n")
                    self._logfile.flush()
                except (OSError, ValueError):
                    pass
        code = proc.wait()
        self.last_exit = code
        self.logs.add("app", f"router exited with code {code}")

    def unload_all(self, s: Settings, timeout: float) -> list[str]:
        """Ask the router to unload every running model and wait until they are gone.
        Returns the ids still running when the timeout expired."""
        live = [m["id"] for m in self.models(s)
                if m.get("status", {}).get("value") in ("loaded", "loading", "sleeping")]
        if not live:
            return []
        self.logs.add("app", f"unloading {', '.join(live)}")
        for mid in live:
            try:
                self.unload_model(s, mid, timeout=3)
            except httpx.HTTPError:
                pass
        deadline = time.time() + timeout
        remaining = live
        while time.time() < deadline:
            states = {m["id"]: m.get("status", {}).get("value") for m in self.models(s)}
            remaining = [mid for mid in live if states.get(mid) in ("loaded", "loading", "sleeping")]
            if not remaining or not self.reachable(s):
                return []
            time.sleep(0.4)
        return remaining

    def stop(self, s: Settings | None = None) -> None:
        """Graceful stop: unload models through the router API (each child exits cleanly and
        frees its VRAM), then end the router. Anything still alive after the timeout is killed."""
        with self._lock:
            proc = self.proc
            if proc is None:
                return
            if proc.poll() is None:
                t0 = time.time()
                self.logs.add("app", "stopping router")
                stuck: list[str] = []
                if s is not None:
                    stuck = self.unload_all(s, timeout=s.stop_timeout_s)
                    if stuck:
                        self.logs.add("app", f"models did not unload in {s.stop_timeout_s}s, killing: {', '.join(stuck)}")
                _kill_tree(proc.pid)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                self.logs.add("app", f"router stopped in {time.time() - t0:.1f}s" + (" (forced)" if stuck else ""))
            self.proc = None
            self.started_at = None
            ROUTER_PID_FILE.unlink(missing_ok=True)
            if self._logfile:
                try:
                    self._logfile.close()
                except OSError:
                    pass
                self._logfile = None

    def restart(self, s: Settings) -> None:
        self.stop(s)
        time.sleep(0.5)
        self.start(s)

    def cleanup_orphan(self, s: Settings) -> bool:
        """A router left over from a previous llamaServe session (e.g. the app was killed)
        is stopped so it can be restarted under supervision. Never touches foreign servers."""
        try:
            info = json.loads(ROUTER_PID_FILE.read_text(encoding="utf-8"))
            p = psutil.Process(int(info["pid"]))
            if abs(p.create_time() - float(info["create_time"])) > 1 or "llama-server" not in p.name().lower():
                return False
            if str(PRESET_INI) not in " ".join(p.cmdline()):
                return False
        except (OSError, ValueError, KeyError, psutil.Error):
            return False
        self.logs.add("app", f"found router from a previous session (pid {p.pid}); stopping it")
        self.unload_all(s, timeout=s.stop_timeout_s)
        _kill_tree(p.pid)
        try:
            p.wait(timeout=10)
        except psutil.Error:
            pass
        ROUTER_PID_FILE.unlink(missing_ok=True)
        for _ in range(20):
            if not port_in_use(s.router_host, s.router_port):
                return True
            time.sleep(0.25)
        return False

    def status(self, s: Settings) -> dict:
        external = not self.running and port_in_use(s.router_host, s.router_port)
        pending = [k for k in Settings.ROUTER_FIELDS
                   if self.running and self.launched_settings.get(k) != getattr(s, k)]
        return {
            "running": self.running,
            "external": external,
            "pid": self.proc.pid if self.running and self.proc else None,
            "uptime": round(time.time() - self.started_at) if self.running and self.started_at else 0,
            "url": s.router_url(),
            "base_url": s.router_url() + "/v1",
            "last_exit": self.last_exit,
            "last_error": self.last_error,
            "restart_needed": pending,
            "command": display_cmd(router_argv(s), pretty=True),
        }

    # -------------------------------------------------------------- router API

    def _client(self, s: Settings, timeout: float = 10.0) -> httpx.Client:
        headers = {"Authorization": f"Bearer {s.api_key}"} if s.api_key else {}
        return httpx.Client(base_url=s.router_url(), headers=headers, timeout=timeout)

    def reachable(self, s: Settings) -> bool:
        return self.running or port_in_use(s.router_host, s.router_port)

    def models(self, s: Settings, reload: bool = False) -> list[dict]:
        if not self.reachable(s):
            return []
        try:
            with self._client(s, 5) as c:
                r = c.get("/models", params={"reload": 1} if reload else None)
                r.raise_for_status()
                return r.json().get("data", [])
        except Exception:
            return []

    def load_model(self, s: Settings, model_id: str) -> dict:
        with self._client(s) as c:
            r = c.post("/models/load", json={"model": model_id})
            return _json_or_error(r)

    def unload_model(self, s: Settings, model_id: str, timeout: float = 10.0) -> dict:
        with self._client(s, timeout) as c:
            r = c.post("/models/unload", json={"model": model_id})
            return _json_or_error(r)

    def request(self, s: Settings, method: str, path: str, json: Any = None, timeout: float = 120) -> dict:
        with self._client(s, timeout) as c:
            r = c.request(method, path, json=json)
            return _json_or_error(r)


def _json_or_error(r: httpx.Response) -> dict:
    try:
        data = r.json()
    except ValueError:
        data = {"raw": r.text[:2000]}
    if r.status_code >= 400:
        msg = data.get("error", {}).get("message") if isinstance(data.get("error"), dict) else data.get("error")
        return {"ok": False, "status": r.status_code, "error": msg or r.text[:500], "data": data}
    return {"ok": True, "status": r.status_code, "data": data}


router = RouterManager()
