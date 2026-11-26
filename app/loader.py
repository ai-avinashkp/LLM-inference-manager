"""Sequential model loading.

Asking the router to load several models at once makes them start in parallel; each one
sizes itself against the VRAM that is free *at that moment*, so together they overcommit the
GPU (on Windows the overflow silently spills into system RAM and everything gets slow).
This queue loads one model at a time, checks real free VRAM before each load, waits until
the model is ready (or failed), and cancels loads that hang.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Callable

from . import gpu
from .config import Settings
from .router import router

LIVE = ("loaded", "loading", "sleeping")


class LoadQueue:
    def __init__(self, get_settings: Callable[[], Settings], get_estimate: Callable[[str], dict | None]) -> None:
        self._settings = get_settings
        self._estimate = get_estimate
        self._queue: collections.deque[dict] = collections.deque()
        self._cv = threading.Condition()
        self.current: dict | None = None
        self.results: dict[str, dict] = {}
        self._cancel: set[str] = set()
        threading.Thread(target=self._worker, daemon=True, name="load-queue").start()

    # ---------------------------------------------------------------- public API

    def enqueue(self, model_id: str, force: bool = False) -> int:
        """Returns the 1-based position (0 = already loading)."""
        with self._cv:
            if self.current and self.current["id"] == model_id:
                return 0
            for i, it in enumerate(self._queue):
                if it["id"] == model_id:
                    it["force"] = it["force"] or force
                    return i + 1
            self.results.pop(model_id, None)
            self._cancel.discard(model_id)
            self._queue.append({"id": model_id, "force": force, "queued_at": time.time()})
            self._cv.notify_all()
            return len(self._queue)

    def cancel(self, model_id: str) -> bool:
        with self._cv:
            before = len(self._queue)
            self._queue = collections.deque(it for it in self._queue if it["id"] != model_id)
            hit = len(self._queue) != before
            if self.current and self.current["id"] == model_id:
                self._cancel.add(model_id)
                hit = True
            if hit:
                self.results[model_id] = _result("cancelled", "load cancelled")
            return hit

    def cancel_all(self) -> None:
        with self._cv:
            for it in self._queue:
                self.results[it["id"]] = _result("cancelled", "router stopped")
            self._queue.clear()
            if self.current:
                self._cancel.add(self.current["id"])

    def info(self, model_id: str) -> dict:
        with self._cv:
            if self.current and self.current["id"] == model_id:
                return {"state": "loading", "since": self.current["started_at"],
                        "elapsed": round(time.time() - self.current["started_at"]), "phase": self.current["phase"]}
            for i, it in enumerate(self._queue):
                if it["id"] == model_id:
                    return {"state": "queued", "position": i + 1}
            return self.results.get(model_id, {})

    def clear_result(self, model_id: str) -> None:
        with self._cv:
            self.results.pop(model_id, None)

    # ---------------------------------------------------------------- worker

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._queue:
                    self._cv.wait()
                item = self._queue.popleft()
                self.current = {"id": item["id"], "started_at": time.time(), "phase": "checking"}
            try:
                res = self._load(item)
            except Exception as e:  # never let the worker die
                res = _result("failed", f"internal error: {e}")
            with self._cv:
                self.results[item["id"]] = res
                self._cancel.discard(item["id"])
                self.current = None
            router.logs.add("app", f"load {item['id']}: {res['state']} - {res['message']}")

    def _status(self, s: Settings, mid: str) -> dict:
        for m in router.models(s):
            if m["id"] == mid:
                return m.get("status", {})
        return {}

    def _load(self, item: dict) -> dict:
        mid, s = item["id"], self._settings()
        # the router may still be starting (autostart right after launch)
        deadline = time.time() + 30
        while not router.reachable(s) or not router.models(s):
            if time.time() > deadline:
                return _result("failed", "router is not running")
            if mid in self._cancel:
                return _result("cancelled", "load cancelled")
            time.sleep(0.5)

        st = self._status(s, mid)
        if st.get("value") == "loaded":
            return _result("loaded", "already loaded")
        if not st:
            return _result("failed", f"the router does not know a model named '{mid}'")

        if not item["force"] and st.get("value") != "loading":
            blocked = self._vram_check(s, mid)
            if blocked:
                return _result("blocked", blocked)

        self.current["phase"] = "loading"
        t0 = time.time()
        if st.get("value") != "loading":
            r = router.load_model(s, mid)
            if not r.get("ok"):
                return _result("failed", f"router refused: {r.get('error')}")

        seen_loading = False
        while True:
            time.sleep(0.5)
            st = self._status(s, mid)
            v = st.get("value")
            if mid in self._cancel:
                router.unload_model(s, mid)
                return _result("cancelled", "load cancelled")
            if v == "loaded":
                time.sleep(1.5)  # let VRAM usage settle before the next model measures free memory
                return _result("loaded", f"ready in {time.time() - t0:.0f}s")
            if v == "loading":
                seen_loading = True
            elif v == "unloaded" and (st.get("failed") or seen_loading or time.time() - t0 > 5):
                code = st.get("exit_code")
                return _result("failed", f"llama-server exited (code {code}) - see this model's logs"
                               if st.get("failed") else "model was unloaded while loading")
            elif not router.reachable(s):
                return _result("failed", "router stopped while loading")
            if time.time() - t0 > s.load_timeout_s:
                router.unload_model(s, mid)
                return _result("timeout", f"still loading after {s.load_timeout_s}s - cancelled (see logs)")

    def _vram_check(self, s: Settings, mid: str) -> str:
        est = self._estimate(mid)
        g = gpu.stats(max_age=0).get("gpus") or []
        if not est or not est.get("ok") or est.get("cpu_only") or not g:
            return ""
        live = [m for m in router.models(s) if m.get("status", {}).get("value") in LIVE]
        if s.models_max and len(live) >= s.models_max:
            return ""  # the router will unload the least recently used model first
        free = g[0]["total_mb"] - g[0]["used_mb"]
        need = est["total"] + s.vram_reserve_mb
        if need > free:
            return (f"needs ≈{est['total']} MB VRAM + {s.vram_reserve_mb} MB reserve, but only {free} MB is free. "
                    "Unload another model, pick a lower-VRAM preset, or use 'Load anyway'.")
        return ""


def _result(state: str, message: str) -> dict:
    return {"state": state, "message": message, "at": time.time()}
