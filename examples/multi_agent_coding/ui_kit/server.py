"""Tiny web server shared by the practice exercises.

An exercise provides:
  - options()                         -> dict shown in the settings panel (tasks, defaults...)
  - runner(config, emit, should_stop) -> runs the exercise, calling emit(type, **data)
  - ui/index.html (+ js)              -> the page; uses /kit/kit.css and /kit/kit.js

Events are kept in memory and polled by the page (GET /api/run?after=<seq>).
"""

from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Callable

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

KIT_STATIC = Path(__file__).resolve().parent / "static"


class RunState:
    def __init__(self, config: dict) -> None:
        self.id = uuid.uuid4().hex[:8]
        self.config = config
        self.events: list[dict] = []
        self.done = False
        self.stop = False
        self.started = time.time()
        self._lock = threading.Lock()

    def emit(self, kind: str, **data: Any) -> None:
        with self._lock:
            self.events.append({"seq": len(self.events) + 1, "t": round(time.time() - self.started, 2),
                                "type": kind, **data})

    def since(self, seq: int) -> list[dict]:
        with self._lock:
            return self.events[seq:]


def create_app(title: str, exercise_dir: Path, options: Callable[[], dict],
               runner: Callable[[dict, Callable, Callable[[], bool]], Any],
               list_models: Callable[[], list[dict]]) -> FastAPI:
    app = FastAPI(title=title)
    app.mount("/kit", StaticFiles(directory=KIT_STATIC), name="kit")
    app.mount("/ui", StaticFiles(directory=exercise_dir / "ui"), name="ui")
    runs_dir = exercise_dir / "runs"
    state: dict[str, RunState | None] = {"current": None}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(exercise_dir / "ui" / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/options")
    def get_options():
        try:
            models, app_error = list_models(), None
        except Exception as e:  # app not running: the page shows a notification
            models, app_error = [], str(e)
        return {"title": title, "options": options(), "models": models, "app_error": app_error}

    @app.post("/api/run")
    def start_run(config: dict):
        cur = state["current"]
        if cur and not cur.done:
            raise HTTPException(409, "a run is already in progress")
        rs = RunState(config)
        state["current"] = rs

        def work():
            try:
                runner(config, rs.emit, lambda: rs.stop)
            except Exception as e:  # last line of defence: the page must always get run_done
                rs.emit("error", message=f"run crashed: {type(e).__name__}: {e}", trace=traceback.format_exc())
                if not any(ev["type"] == "run_done" for ev in rs.events):
                    rs.emit("run_done", summary=None)
            finally:
                rs.done = True

        threading.Thread(target=work, daemon=True, name=f"run-{rs.id}").start()
        return {"id": rs.id}

    @app.get("/api/run")
    def poll(after: int = 0):
        rs = state["current"]
        if rs is None:
            return {"id": None, "events": [], "done": True}
        return {"id": rs.id, "config": rs.config, "events": rs.since(after), "done": rs.done, "stopping": rs.stop}

    @app.post("/api/stop")
    def stop():
        rs = state["current"]
        if rs and not rs.done:
            rs.stop = True
            rs.emit("status", message="stop requested - finishing the current model call")
        return {"ok": True}

    @app.get("/api/history")
    def history(limit: int = 30):
        f = runs_dir / "history.jsonl"
        if not f.is_file():
            return []
        rows = []
        for line in f.read_text(encoding="utf-8").splitlines()[-limit:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows[::-1]

    @app.get("/api/transcript/{name}", response_class=PlainTextResponse)
    def transcript(name: str):
        p = runs_dir / Path(name).name  # no path traversal
        if p.suffix != ".md" or not p.is_file():
            raise HTTPException(404, "transcript not found")
        return p.read_text(encoding="utf-8")

    return app


def serve(app: FastAPI, port: int, open_browser: bool = True) -> None:
    url = f"http://127.0.0.1:{port}"
    print(f"{app.title}: {url}  (Ctrl+C to quit)")
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
