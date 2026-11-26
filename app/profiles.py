"""Model profiles: persisted in data/profiles.json, rendered to the router's preset INI."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .catalog import ROUTER_OWNED, catalog
from .config import PRESET_INI, PROFILES_FILE, Settings
from .presets import MODEL_TYPES, TYPE_LOCKED

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class Profile(BaseModel):
    id: str
    type: str = "llm"
    model_path: str = ""
    mmproj_path: str = ""
    args: dict[str, Any] = Field(default_factory=dict)
    extra_args: str = ""
    load_on_startup: bool = False
    notes: str = ""

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        v = v.strip()
        if not ID_RE.match(v):
            raise ValueError("id must be 1-64 chars: letters, digits, '.', '_' or '-'")
        if v == "default":
            raise ValueError("'default' is reserved by llama-server")
        return v

    @field_validator("type")
    @classmethod
    def _type(cls, v: str) -> str:
        if v not in MODEL_TYPES:
            raise ValueError(f"type must be one of {list(MODEL_TYPES)}")
        return v


# ------------------------------------------------------------------ argument handling

def _norm_path(p: str) -> str:
    return p.strip().strip('"').replace("\\", "/")


def parse_extra_args(text: str) -> tuple[dict[str, Any], list[str]]:
    """'--top-k 20 -fa on --no-mmap' -> ({'top-k': '20', 'flash-attn': 'on', 'mmap': False}, warnings)."""
    out: dict[str, Any] = {}
    warnings: list[str] = []
    if not text.strip():
        return out, warnings
    try:
        tokens = shlex.split(text.replace("\\", "/"), posix=True)
    except ValueError as e:
        return out, [f"extra args: {e}"]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok.startswith("-") or re.fullmatch(r"-\d+(\.\d+)?", tok):
            warnings.append(f"extra args: unexpected value '{tok}' ignored")
            i += 1
            continue
        arg, negated = catalog.resolve(tok)
        if arg is None:
            name = tok.lstrip("-")
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if nxt is not None and (not nxt.startswith("-") or re.fullmatch(r"-\d+(\.\d+)?", nxt)):
                out[name] = nxt
                i += 2
            else:
                out[name] = True
                i += 1
            continue
        if arg.kind == "bool":
            out[arg.key] = not negated
            i += 1
        else:
            if i + 1 >= len(tokens):
                warnings.append(f"extra args: '{tok}' needs a value")
                i += 1
                continue
            out[arg.key] = tokens[i + 1]
            i += 2
    return out, warnings


def effective_args(p: Profile) -> tuple[dict[str, Any], list[str]]:
    """Merge form args + extra args + locked type flags into canonical {key: value}."""
    warnings: list[str] = []
    merged: dict[str, Any] = {}
    for k, v in p.args.items():
        if v is None or (isinstance(v, str) and v.strip() == ""):
            continue
        arg, negated = catalog.resolve(k)
        key = arg.key if arg else k.lstrip("-")
        if negated and isinstance(v, bool):
            v = not v
        merged[key] = v
    extra, w = parse_extra_args(p.extra_args)
    warnings += w
    merged.update(extra)
    merged.update(TYPE_LOCKED.get(p.type, {}))
    if catalog.args:  # an unknown key can make the router reject the whole preset file
        for unknown in [k for k in merged if k not in catalog.by_name]:
            warnings.append(f"'--{unknown}' is not a flag of this llama-server build and was dropped")
            merged.pop(unknown)
    for owned in [k for k in merged if k in ROUTER_OWNED or k.startswith("models-")]:
        warnings.append(f"'{owned}' is managed by the router and was removed")
        merged.pop(owned)
    for k in ("model", "mmproj"):
        if k in merged:
            warnings.append(f"set '{k}' with the file fields, not as an argument")
            merged.pop(k)
    return merged, warnings


def validate(p: Profile, all_ids: list[str] | None = None) -> list[str]:
    problems: list[str] = []
    if not p.model_path:
        problems.append("model path is empty")
    elif not Path(p.model_path).is_file():
        problems.append(f"model file not found: {p.model_path}")
    if p.type == "vlm" and not p.mmproj_path:
        problems.append("VLM needs an mmproj (multimodal projector) file")
    if p.mmproj_path and not Path(p.mmproj_path).is_file():
        problems.append(f"mmproj file not found: {p.mmproj_path}")
    if all_ids is not None and all_ids.count(p.id) > 1:
        problems.append(f"duplicate id '{p.id}'")
    return problems


def _ini_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    s = str(v)
    return s.replace("\n", " ").strip()


def ini_section(p: Profile) -> tuple[str, list[str]]:
    args, warnings = effective_args(p)
    lines = [f"[{p.id}]", f"model = {_norm_path(p.model_path)}"]
    if p.mmproj_path:
        lines.append(f"mmproj = {_norm_path(p.mmproj_path)}")
    for k, v in args.items():
        arg = catalog.by_name.get(k)
        if isinstance(v, bool) and arg and arg.kind == "bool" and not v and arg.neg_names:
            lines.append(f"{arg.neg_names[-1].lstrip('-')} = true")
        else:
            lines.append(f"{k} = {_ini_value(v)}")
    # load_on_startup is NOT written as `load-on-startup`: the router would load all such
    # models in parallel and race for VRAM. llamaServe queues them one by one instead.
    return "\n".join(lines), warnings


def render_ini(profiles: list[Profile]) -> str:
    parts = ["; Generated by llamaServe - edit models in the UI, changes here are overwritten.",
             "version = 1", ""]
    for p in profiles:
        sec, _ = ini_section(p)
        parts += [sec, ""]
    return "\n".join(parts)


def _q(s: str) -> str:
    return subprocess.list2cmdline([s])


def standalone_argv(p: Profile, exe: str, port: int = 8080, host: str = "127.0.0.1") -> list[str]:
    """Equivalent single-model command (what the router runs, minus router plumbing)."""
    args, _ = effective_args(p)
    argv = [exe, "--model", _norm_path(p.model_path)]
    if p.mmproj_path:
        argv += ["--mmproj", _norm_path(p.mmproj_path)]
    for k, v in args.items():
        arg = catalog.by_name.get(k)
        if isinstance(v, bool):
            if v:
                argv.append(f"--{k}")
            elif arg and arg.neg_names:
                argv.append(arg.neg_names[-1])
            else:
                argv.append(f"--no-{k}")
        else:
            argv += [f"--{k}", _ini_value(v)]
    argv += ["--alias", p.id, "--host", host, "--port", str(port)]
    return argv


def router_argv(s: Settings) -> list[str]:
    argv = [s.llama_server_path, "--models-preset", str(PRESET_INI),
            "--host", s.router_host, "--port", str(s.router_port),
            "--models-max", str(s.models_max)]
    if not s.models_autoload:
        argv.append("--no-models-autoload")
    if s.sleep_idle_seconds and s.sleep_idle_seconds > 0:
        argv += ["--sleep-idle-seconds", str(s.sleep_idle_seconds)]
    if s.api_key:
        argv += ["--api-key", s.api_key]
    if s.router_extra_args.strip():
        argv += shlex.split(s.router_extra_args.replace("\\", "/"))
    return argv


def display_cmd(argv: list[str], mask_key: bool = True, pretty: bool = False) -> str:
    """Command line as text; `pretty` puts each flag on its own line (cmd.exe '^' continuation)."""
    shown = list(argv)
    if mask_key and "--api-key" in shown:
        i = shown.index("--api-key")
        if i + 1 < len(shown):
            shown[i + 1] = "********"
    if not pretty:
        return subprocess.list2cmdline(shown)
    groups: list[list[str]] = [[shown[0]]]
    for tok in shown[1:]:
        if tok.startswith("-") and not re.fullmatch(r"-\d+(\.\d+)?", tok):
            groups.append([tok])
        else:
            groups[-1].append(tok)
    return " ^\n  ".join(subprocess.list2cmdline(g) for g in groups)


# ------------------------------------------------------------------ persistence

class ProfileStore:
    def __init__(self, path: Path = PROFILES_FILE) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.profiles: list[Profile] = []
        self.load()

    def load(self) -> None:
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.profiles = [Profile(**r) for r in raw]
                return
            except Exception:
                backup = self.path.with_suffix(".broken.json")
                self.path.replace(backup)
        self.profiles = []

    def save(self) -> None:
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([p.model_dump() for p in self.profiles], indent=2), encoding="utf-8")
            tmp.replace(self.path)

    def get(self, pid: str) -> Profile | None:
        return next((p for p in self.profiles if p.id == pid), None)

    def upsert(self, p: Profile, old_id: str | None = None) -> None:
        target = old_id or p.id
        for i, cur in enumerate(self.profiles):
            if cur.id == target:
                self.profiles[i] = p
                break
        else:
            self.profiles.append(p)
        self.save()

    def delete(self, pid: str) -> bool:
        before = len(self.profiles)
        self.profiles = [p for p in self.profiles if p.id != pid]
        self.save()
        return len(self.profiles) != before

    def write_ini(self) -> str:
        text = render_ini([p for p in self.profiles if not validate(p)])
        tmp = PRESET_INI.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(PRESET_INI)
        return text
