"""Build an argument catalog by parsing `llama-server --help` of the installed build.

This keeps the UI in sync with whatever llama.cpp version is installed:
new flags appear automatically, removed ones disappear.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import DATA_DIR

DESC_COL = 40
_SECTION_RE = re.compile(r"^-----\s*(.+?)\s*-----$")
_ENV_RE = re.compile(r"\(env:\s*([A-Z0-9_]+)\)")
_DEFAULT_RE = re.compile(r"\(default:\s*([^()]*?(?:\([^()]*\)[^()]*?)*)\)", re.S)
_ALLOWED_RE = re.compile(r"allowed values:\s*([a-z0-9_, ]+)", re.I)

# Flags the router owns, or that make no sense per model.
ROUTER_OWNED = {
    "host", "port", "api-key", "api-key-file", "alias", "models-dir", "models-preset",
    "models-max", "models-autoload", "help", "version", "completion-bash", "cache-list",
    "license", "list-devices", "reuse-port", "path", "ssl-key-file", "ssl-cert-file",
    "webui", "ui-config", "ui-config-file", "offline", "log-file", "log-colors",
}


@dataclass
class Arg:
    key: str                     # canonical long name without dashes (INI key)
    names: list[str]             # every positive spelling, e.g. ["-c", "--ctx-size"]
    neg_names: list[str]         # e.g. ["--no-jinja"]
    metavar: str
    kind: str                    # bool | int | float | choice | path | string
    choices: list[str] = field(default_factory=list)
    default: str = ""
    help: str = ""
    env: str = ""
    section: str = ""
    router_owned: bool = False


def _split_flag_tokens(spec: str) -> tuple[list[str], str]:
    """'-c,    --ctx-size N' -> (['-c', '--ctx-size'], 'N')."""
    names, metavar = [], ""
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        parts = tok.split(None, 1)
        if parts and parts[0].startswith("-"):
            names.append(parts[0])
            if len(parts) > 1:
                metavar = parts[1].strip()
        elif names:  # metavar containing commas, e.g. '{none,mean,cls}' or '...,'
            metavar = (metavar + "," + tok) if metavar else tok
    return names, metavar


def _kind(metavar: str, help_text: str) -> tuple[str, list[str]]:
    mv = metavar.strip()
    if not mv:
        return "bool", []
    m = re.fullmatch(r"[\[{<]([^\]}>]+)[\]}>]", mv)
    if m and ("|" in m.group(1) or "," in m.group(1)):
        return "choice", [c.strip() for c in re.split(r"[|,]", m.group(1)) if c.strip()]
    allowed = _ALLOWED_RE.search(help_text)
    if allowed:
        return "choice", [c.strip() for c in allowed.group(1).split(",") if c.strip()]
    if mv in ("N", "SEED", "MiB"):
        dflt = _DEFAULT_RE.search(help_text)
        if dflt and re.match(r"-?\d+\.\d", dflt.group(1).strip().strip("'")):
            return "float", []
        return "int", []
    if mv in ("FNAME", "FILE", "PATH", "DIR"):
        return "path", []
    return "string", []


def parse_help(text: str) -> list[Arg]:
    entries: list[tuple[str, str, list[str]]] = []  # (section, flagspec, desc-lines)
    section = ""
    for raw in text.splitlines():
        line = raw.rstrip()
        sm = _SECTION_RE.match(line.strip())
        if sm:
            section = sm.group(1)
            continue
        if not line:
            continue
        if line.startswith("-"):
            if len(line) > DESC_COL and line[DESC_COL - 2:DESC_COL] == "  " and line[DESC_COL] != " ":
                entries.append((section, line[:DESC_COL].strip(), [line[DESC_COL:].strip()]))
            else:
                entries.append((section, line.strip(), []))
        elif entries and line.startswith(" "):
            entries[-1][2].append(line.strip())

    args: list[Arg] = []
    seen: set[str] = set()
    for section, spec, desc in entries:
        names, metavar = _split_flag_tokens(spec)
        if not names:
            continue
        help_text = " ".join(desc)
        pos = [n for n in names if not n.startswith("--no-") and n not in ("-nkvo", "-nocb", "-nr", "-ndio")]
        if not pos:  # flags literally named --no-xxx (e.g. --no-host) are positive switches
            pos = names
        neg = [n for n in names if n not in pos]
        longs = [n for n in pos if n.startswith("--")]
        key = (longs[-1] if longs else pos[-1]).lstrip("-")
        if key in seen:
            continue
        seen.add(key)
        kind, choices = _kind(metavar, help_text)
        env = _ENV_RE.search(help_text)
        dflt = _DEFAULT_RE.search(help_text)
        clean_help = _ENV_RE.sub("", help_text).strip()
        args.append(Arg(
            key=key, names=pos, neg_names=neg, metavar=metavar, kind=kind, choices=choices,
            default=(dflt.group(1).strip().strip("'") if dflt else ""), help=clean_help,
            env=env.group(1) if env else "", section=section,
            router_owned=key in ROUTER_OWNED or key.startswith("models-"),
        ))
    return args


class Catalog:
    def __init__(self) -> None:
        self.exe = ""
        self.version = ""
        self.args: list[Arg] = []
        self.by_name: dict[str, Arg] = {}
        self.error = ""

    def load(self, exe: str) -> None:
        """Parse --help of `exe` (cached on disk per exe size+mtime)."""
        self.exe, self.error = exe, ""
        p = Path(exe)
        if not p.is_file():
            self.error = f"llama-server not found: {exe}"
            self.args, self.by_name, self.version = [], {}, ""
            return
        st = p.stat()
        cache = DATA_DIR / "catalog_cache.json"
        sig = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data.get("sig") == sig:
                self._set([Arg(**a) for a in data["args"]], data.get("version", ""))
                return
        except Exception:
            pass
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            out = subprocess.run([str(p), "--help"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=30, creationflags=flags)
            ver = subprocess.run([str(p), "--version"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=30, creationflags=flags)
        except Exception as e:
            self.error = f"failed to run llama-server: {e}"
            return
        version = next((ln.strip() for ln in (ver.stdout + ver.stderr).splitlines()
                        if ln.startswith("version")), "")
        args = parse_help(out.stdout + "\n" + out.stderr)
        if not args:
            self.error = "could not parse llama-server --help output"
        self._set(args, version)
        try:
            cache.write_text(json.dumps({"sig": sig, "version": version,
                                         "args": [asdict(a) for a in args]}), encoding="utf-8")
        except OSError:
            pass

    def _set(self, args: list[Arg], version: str) -> None:
        self.args, self.version = args, version
        self.by_name = {}
        for a in args:
            self.by_name[a.key] = a
            for n in a.names + a.neg_names:
                self.by_name.setdefault(n.lstrip("-"), a)

    def resolve(self, name: str) -> tuple[Arg | None, bool]:
        """Map any spelling ('ngl', '--no-jinja', 'ctx-size') -> (Arg, negated)."""
        n = name.strip().lstrip("-")
        a = self.by_name.get(n)
        if a is None:
            return None, False
        return a, ("-" + n in a.neg_names or "--" + n in a.neg_names)

    def to_json(self) -> dict:
        return {"exe": self.exe, "version": self.version, "error": self.error,
                "args": [asdict(a) for a in self.args]}


catalog = Catalog()
