"""FastAPI app: control API + static UI. The OpenAI-compatible endpoint is the router itself."""

from __future__ import annotations

import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from . import __version__, gateway, gguf, gpu
from .catalog import catalog
from .config import PRESET_INI, STATIC_DIR, Settings, load_settings, save_settings
from .presets import COMMON_FIELDS, MODEL_TYPES, PHYSICAL_CORES, PRESETS, TYPE_LOCKED
from .profiles import (Profile, ProfileStore, display_cmd, effective_args, ini_section,
                       standalone_argv, validate)
from .loader import LoadQueue
from .router import router

settings: Settings = load_settings()
store = ProfileStore()


# ------------------------------------------------------------------ helpers

_mf_cache: dict[tuple[str, float], gguf.ModelFile] = {}


def model_file(path: str) -> gguf.ModelFile | None:
    p = Path(path)
    if not path or not p.is_file():
        return None
    key = (str(p), p.stat().st_mtime)
    if key not in _mf_cache:
        _mf_cache[key] = gguf.describe(p)
    return _mf_cache[key]


def estimate(p: Profile) -> dict:
    args, _ = effective_args(p)
    mm = Path(p.mmproj_path).stat().st_size if p.mmproj_path and Path(p.mmproj_path).is_file() else 0
    return gguf.estimate_vram_mb(model_file(p.model_path), args, mm)


def apply_profiles(reload_ids: list[str] | None = None) -> dict:
    """Rewrite the preset INI and hot-reload the router. Models whose preset changed
    are unloaded by the router; reload the ones that were loaded before."""
    store.write_ini()
    result = {"reloaded": False, "reloading": []}
    if not router.reachable(settings):
        return result
    before = {m["id"]: m.get("status", {}).get("value") for m in router.models(settings)}
    after = {m["id"]: m.get("status", {}).get("value") for m in router.models(settings, reload=True)}
    result["reloaded"] = True
    for pid in reload_ids or []:
        if before.get(pid) in ("loaded", "loading") and after.get(pid) == "unloaded":
            loads.enqueue(pid, force=True)  # its own VRAM was just released
            result["reloading"].append(pid)
    return result


def _estimate_for(mid: str) -> dict | None:
    p = store.get(mid)
    return estimate(p) if p else None


loads = LoadQueue(lambda: settings, _estimate_for)


def enqueue_autostart() -> list[str]:
    ids = [p.id for p in store.profiles if p.load_on_startup and not validate(p)]
    for pid in ids:
        loads.enqueue(pid)
    return ids


def start_router() -> None:
    store.write_ini()
    router.start(settings)
    enqueue_autostart()


def stop_router() -> None:
    loads.cancel_all()
    router.stop(settings)


def _is_phantom(m: dict) -> bool:
    """llama-server lists a 'default' preset with no model; hide it."""
    args = m.get("status", {}).get("args", [])
    return m.get("id") == "default" and "--model" not in args and "--hf-repo" not in args


# ------------------------------------------------------------------ app

@asynccontextmanager
async def lifespan(_app: FastAPI):
    catalog.load(settings.llama_server_path)
    store.write_ini()
    if settings.autostart_router:
        try:
            start_router()
        except Exception as e:
            router.last_error = str(e)
    yield
    await gateway.close()
    if settings.stop_router_on_exit:
        stop_router()


app = FastAPI(title="llamaServe", version=__version__, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.include_router(gateway.make_router(lambda: settings, lambda: [p.id for p in store.profiles]))


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/meta")
def meta():
    return {"version": __version__, "model_types": MODEL_TYPES, "presets": PRESETS,
            "common_fields": COMMON_FIELDS, "locked": TYPE_LOCKED, "physical_cores": PHYSICAL_CORES,
            "preset_ini": str(PRESET_INI), "router_fields": list(Settings.ROUTER_FIELDS)}


@app.get("/api/state")
def state():
    return {"router": router.status(settings), "gpu": gpu.stats(),
            "llama": {"exe": catalog.exe, "version": catalog.version, "error": catalog.error},
            "log_seq": router.logs.last_seq}


# -------- settings

@app.get("/api/settings")
def get_settings():
    return settings.model_dump()


@app.put("/api/settings")
def put_settings(body: dict[str, Any]):
    global settings
    try:
        new = Settings(**{**settings.model_dump(), **body})
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False, include_context=False))
    exe_changed = new.llama_server_path != settings.llama_server_path
    settings = new
    save_settings(settings)
    if exe_changed:
        catalog.load(settings.llama_server_path)
    return {"settings": settings.model_dump(), "router": router.status(settings)}


# -------- catalog / library

@app.get("/api/catalog")
def get_catalog(reload: bool = False):
    if reload or not catalog.args:
        catalog.load(settings.llama_server_path)
    return catalog.to_json()


@app.get("/api/library")
def library():
    t = time.time()
    files = gguf.scan(settings.model_dirs)
    used = {p.model_path.replace("\\", "/").lower(): p.id for p in store.profiles}
    out = []
    for f in files:
        d = f.to_dict()
        d["profile"] = used.get(f.path.replace("\\", "/").lower())
        out.append(d)
    return {"dirs": settings.model_dirs, "files": out, "scan_ms": round((time.time() - t) * 1000)}


# -------- profiles

class ProfileIn(BaseModel):
    profile: dict[str, Any]
    old_id: str | None = None


def _parse_profile(raw: dict) -> Profile:
    try:
        return Profile(**raw)
    except ValidationError as e:
        msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        raise HTTPException(422, msg)


@app.get("/api/profiles")
def list_profiles():
    return [p.model_dump() for p in store.profiles]


@app.post("/api/preview")
def preview(body: ProfileIn):
    try:
        p = Profile(**body.profile)
        id_error = ""
    except ValidationError as e:
        id_error = "; ".join(x["msg"] for x in e.errors())
        p = Profile(**{**body.profile, "id": "my-model", "type": body.profile.get("type") or "llm"})
    sec, warnings = ini_section(p)
    argv = standalone_argv(p, settings.llama_server_path or "llama-server")
    problems = validate(p) + ([id_error] if id_error else [])
    others = [q.id for q in store.profiles if q.id != (body.old_id or p.id)]
    if p.id in others:
        problems.append(f"another profile already uses id '{p.id}'")
    args, _ = effective_args(p)
    return {"ini": sec, "command": display_cmd(argv, pretty=True), "command_line": display_cmd(argv),
            "warnings": warnings, "problems": problems,
            "estimate": estimate(p), "effective_args": args,
            "model_info": (mf.to_dict() if (mf := model_file(p.model_path)) else None)}


@app.post("/api/profiles")
def save_profile(body: ProfileIn):
    p = _parse_profile(body.profile)
    if body.old_id is None and store.get(p.id):
        raise HTTPException(409, f"a profile named '{p.id}' already exists")
    if body.old_id and body.old_id != p.id and store.get(p.id):
        raise HTTPException(409, f"a profile named '{p.id}' already exists")
    renamed_from = body.old_id if body.old_id and body.old_id != p.id else None
    was_loaded = False
    if renamed_from and router.reachable(settings):
        was_loaded = any(m["id"] == renamed_from and m.get("status", {}).get("value") in ("loaded", "loading")
                         for m in router.models(settings))
        router.unload_model(settings, renamed_from)
    store.upsert(p, body.old_id)
    res = apply_profiles(reload_ids=[p.id])
    if was_loaded and not validate(p):
        loads.enqueue(p.id, force=True)
        res["reloading"].append(p.id)
    return {"profile": p.model_dump(), "problems": validate(p), **res}


@app.delete("/api/profiles/{pid}")
def delete_profile(pid: str):
    if not store.get(pid):
        raise HTTPException(404, "no such profile")
    loads.cancel(pid)
    if router.reachable(settings):
        router.unload_model(settings, pid)
    store.delete(pid)
    return apply_profiles()


@app.post("/api/profiles/{pid}/duplicate")
def duplicate_profile(pid: str):
    src = store.get(pid)
    if not src:
        raise HTTPException(404, "no such profile")
    n = 2
    while store.get(f"{pid}-{n}"):
        n += 1
    p = src.model_copy(update={"id": f"{pid}-{n}", "load_on_startup": False}, deep=True)
    store.upsert(p)
    apply_profiles()
    return p.model_dump()


# -------- router + models

@app.post("/api/router/{action}")
def router_action(action: str):
    try:
        if action == "start":
            start_router()
        elif action == "stop":
            stop_router()
        elif action == "restart":
            stop_router()
            start_router()
        else:
            raise HTTPException(404, "unknown action")
    except RuntimeError as e:
        router.last_error = str(e)
        raise HTTPException(409, str(e))
    return router.status(settings)


@app.get("/api/models")
def models():
    live = {m["id"]: m for m in router.models(settings)}
    out = []
    for p in store.profiles:
        m = live.pop(p.id, None)
        st = (m or {}).get("status", {})
        out.append({
            "id": p.id, "type": p.type, "profile": True, "model_path": p.model_path,
            "status": st.get("value", "offline" if not router.reachable(settings) else "not-listed"),
            "failed": bool(st.get("failed")), "exit_code": st.get("exit_code"),
            "args": st.get("args", []), "problems": validate(p), "estimate": estimate(p),
            "load_on_startup": p.load_on_startup, "queue": loads.info(p.id),
            "modalities": (m or {}).get("architecture", {}).get("input_modalities", []),
        })
    for m in live.values():
        if _is_phantom(m):
            continue
        st = m.get("status", {})
        out.append({"id": m["id"], "type": "external", "profile": False, "source": m.get("source"),
                    "status": st.get("value"), "failed": bool(st.get("failed")),
                    "exit_code": st.get("exit_code"), "args": st.get("args", []), "problems": [],
                    "estimate": None, "queue": loads.info(m["id"]),
                    "modalities": m.get("architecture", {}).get("input_modalities", [])})
    return out


@app.post("/api/models/{mid}/{action}")
def model_action(mid: str, action: str, force: bool = False):
    p = store.get(mid)
    if action == "dismiss":
        loads.clear_result(mid)
        return {"ok": True}
    if action == "cancel":
        return {"ok": loads.cancel(mid)}
    if not router.reachable(settings):
        raise HTTPException(409, "router is not running")
    if action == "load":
        if p and (probs := validate(p)):
            raise HTTPException(400, "; ".join(probs))
        pos = loads.enqueue(mid, force=force)
        return {"ok": True, "queued": pos}
    if action == "unload":
        loads.cancel(mid)
        loads.clear_result(mid)
        return router.unload_model(settings, mid)
    if action == "test":
        return run_test(mid, p.type if p else "llm")
    raise HTTPException(404, "unknown action")


def run_test(mid: str, mtype: str) -> dict:
    t = time.time()
    if mtype == "embedding":
        r = router.request(settings, "POST", "/v1/embeddings", {"model": mid, "input": ["hello world"]})
        if r["ok"]:
            vec = r["data"]["data"][0]["embedding"]
            r["summary"] = f"embedding dim = {len(vec)}, first values {[round(x, 4) for x in vec[:4]]}"
    elif mtype == "rerank":
        r = router.request(settings, "POST", "/v1/rerank", {
            "model": mid, "query": "What is a cat?",
            "documents": ["A cat is a small domesticated feline.", "Paris is the capital of France."]})
        if r["ok"]:
            r["summary"] = "scores: " + ", ".join(
                f"doc{x['index']}={x['relevance_score']:.3f}" for x in r["data"].get("results", []))
    else:
        r = router.request(settings, "POST", "/v1/chat/completions", {
            "model": mid, "max_tokens": 48, "temperature": 0,
            "messages": [{"role": "user", "content": "Reply with one short friendly sentence."}],
            "chat_template_kwargs": {"enable_thinking": False}})
        if r["ok"]:
            ch = r["data"]["choices"][0]["message"]
            tim = r["data"].get("timings", {})
            text = (ch.get("content") or "").strip() or ("[thinking] " + (ch.get("reasoning_content") or "")[:200])
            r["summary"] = text + (f"  ·  {tim['predicted_per_second']:.1f} tok/s" if tim.get("predicted_per_second") else "")
    r["ms"] = round((time.time() - t) * 1000)
    return r


@app.get("/api/logs")
def logs(after: int = 0, src: str | None = None, limit: int = 1000):
    return {"lines": router.logs.since(after, src or None, limit), "last": router.logs.last_seq,
            "sources": sorted({ln["src"] for ln in router.logs.since(0, None, 100000)})}


class OpenIn(BaseModel):
    url: str


@app.post("/api/open")
def open_url(body: OpenIn):
    if not body.url.startswith(("http://", "https://")):
        raise HTTPException(400, "only http(s) urls")
    webbrowser.open(body.url)
    return {"ok": True}
