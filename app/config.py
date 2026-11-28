"""Paths and persisted app settings (data/settings.json)."""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("LLAMASERVE_DATA", ROOT / "data"))
STATIC_DIR = Path(__file__).resolve().parent / "static"
SETTINGS_FILE = DATA_DIR / "settings.json"
PROFILES_FILE = DATA_DIR / "profiles.json"
PRESET_INI = DATA_DIR / "models.ini"
ROUTER_PID_FILE = DATA_DIR / "router.pid"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def resolve(p: str) -> str:
    """Paths in settings may be relative to the app folder (portable installs)."""
    if not p:
        return p
    path = Path(p)
    return str(path if path.is_absolute() else (ROOT / path).resolve())


def _detect_llama_server() -> str:
    if (ROOT / "llama-cpp" / "llama-server.exe").is_file():  # bundled (portable)
        return "llama-cpp/llama-server.exe"
    found = shutil.which("llama-server")
    if found:
        return str(Path(found))
    for candidate in (r"C:\llama-cpp\llama-server.exe", r"C:\llama.cpp\llama-server.exe"):
        if Path(candidate).is_file():
            return candidate
    return ""


def _default_model_dirs() -> list[str]:
    guess = ROOT / "models"
    return [str(guess)] if guess.is_dir() else []


class Settings(BaseModel):
    llama_server_path: str = Field(default_factory=_detect_llama_server)
    model_dirs: list[str] = Field(default_factory=_default_model_dirs)
    # router (the OpenAI-compatible endpoint clients use)
    router_host: str = "127.0.0.1"
    router_port: int = 9931
    api_key: str = ""
    models_max: int = 4
    models_autoload: bool = True
    sleep_idle_seconds: int = 0  # 0 = never sleep
    router_extra_args: str = ""
    # app behaviour
    ui_port: int = 8765
    autostart_router: bool = True
    stop_router_on_exit: bool = True
    # load safety
    vram_reserve_mb: int = 400      # keep this much VRAM free (Windows desktop, browser, ...)
    load_timeout_s: int = 300       # a model still "loading" after this is cancelled
    stop_timeout_s: int = 15        # graceful stop: wait this long for models to unload

    # Fields whose change only takes effect after a router restart.
    ROUTER_FIELDS: ClassVar[tuple[str, ...]] = (
        "llama_server_path", "router_host", "router_port", "api_key",
        "models_max", "models_autoload", "sleep_idle_seconds", "router_extra_args",
    )

    def exe(self) -> str:
        return resolve(self.llama_server_path)

    def dirs(self) -> list[str]:
        return [resolve(d) for d in self.model_dirs]

    def router_url(self) -> str:
        host = "127.0.0.1" if self.router_host in ("0.0.0.0", "::", "") else self.router_host
        return f"http://{host}:{self.router_port}"


_lock = threading.Lock()


def load_settings() -> Settings:
    if SETTINGS_FILE.is_file():
        try:
            return Settings(**json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    s = Settings()
    save_settings(s)
    return s


def save_settings(s: Settings) -> None:
    with _lock:
        tmp = SETTINGS_FILE.with_suffix(".tmp")
        tmp.write_text(s.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(SETTINGS_FILE)
