"""Shared helpers for the multi-agent practice exercises.

Every agent talks to its own per-model endpoint of LLM Inference Manager:
    http://127.0.0.1:8765/m/<model-id>/v1
so an agent is just: a name + a model id + a system prompt.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

APP = "http://127.0.0.1:8765"


# ---------------------------------------------------------------- app helpers

class SetupError(Exception):
    """Environment not ready (app not running, model missing / not loadable)."""


def list_models() -> list[dict]:
    try:
        return [m for m in httpx.get(f"{APP}/api/models", timeout=10).json() if m.get("profile")]
    except (httpx.HTTPError, ValueError) as e:
        raise SetupError(f"LLM Inference Manager is not running at {APP} - start it first (run.bat).") from e


def free_vram_for(model_ids: list[str]) -> list[str]:
    """Unload every loaded model that is NOT in model_ids (to make room). Returns what was unloaded."""
    freed = []
    for m in list_models():
        if m["id"] not in model_ids and m["status"] in ("loaded", "loading", "sleeping"):
            try:
                httpx.post(f"{APP}/api/models/{m['id']}/unload", timeout=10)
                freed.append(m["id"])
            except httpx.HTTPError:
                pass
    if freed:
        deadline = time.time() + 30
        while time.time() < deadline and any(
                m["id"] in freed and m["status"] != "unloaded" for m in list_models()):
            time.sleep(0.5)
        time.sleep(1.5)  # let VRAM usage settle before the next load measures free memory
    return freed


def ensure_loaded(model_ids: list[str], timeout: float = 300, should_stop=lambda: False) -> None:
    """Ask LLM Inference Manager to load the models (one at a time, VRAM-checked) and wait."""
    states = {m["id"]: m for m in list_models()}
    for mid in model_ids:
        if mid not in states:
            raise SetupError(f"model '{mid}' does not exist in LLM Inference Manager - create it first.")
        if states[mid]["status"] != "loaded":
            try:
                httpx.post(f"{APP}/api/models/{mid}/load", timeout=10)
            except httpx.HTTPError as e:
                raise SetupError(f"could not request loading '{mid}': {e}") from e
    deadline = time.time() + timeout
    while time.time() < deadline:
        if should_stop():
            raise SetupError("stopped while waiting for models to load")
        states = {m["id"]: m for m in list_models()}
        pending = [m for m in model_ids if states.get(m, {}).get("status") != "loaded"]
        if not pending:
            return
        for m in pending:
            q = states.get(m, {}).get("queue") or {}
            if q.get("state") in ("blocked", "failed", "timeout"):
                raise SetupError(f"could not load '{m}': {q.get('message')}")
        time.sleep(1)
    raise SetupError(f"timed out after {timeout}s waiting for {model_ids} to load")


# ---------------------------------------------------------------- transcript

@dataclass
class Transcript:
    title: str
    events: list[dict] = field(default_factory=list)
    started: float = field(default_factory=time.time)

    def add(self, agent: str, model: str, role: str, content: str, ms: int = 0, tokens: int = 0) -> None:
        self.events.append({"agent": agent, "model": model, "role": role, "content": content,
                            "ms": ms, "tokens": tokens, "t": round(time.time() - self.started, 2)})

    def stats(self) -> dict:
        calls = [e for e in self.events if e["role"] == "output"]
        return {"llm_calls": len(calls), "tokens": sum(e["tokens"] for e in calls),
                "llm_seconds": round(sum(e["ms"] for e in calls) / 1000, 1),
                "wall_seconds": round(time.time() - self.started, 1)}

    def save(self, folder: Path, extra: dict | None = None) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = folder / f"{stamp}-{re.sub(r'[^a-z0-9]+', '-', self.title.lower()).strip('-')[:40]}.md"
        lines = [f"# {self.title}", "", f"```json\n{json.dumps({**self.stats(), **(extra or {})}, indent=2)}\n```", ""]
        for e in self.events:
            head = f"## [{e['t']:>6}s] {e['agent']} ({e['model']}) - {e['role']}"
            if e["ms"]:
                head += f"  ·  {e['ms']} ms, {e['tokens']} tokens"
            lines += [head, "", e["content"], ""]
        path.write_text("\n".join(lines), encoding="utf-8")
        return path


# ---------------------------------------------------------------- agent

class AgentError(Exception):
    """A model call failed in a way the caller should handle (not a programming bug)."""

    def __init__(self, agent: str, message: str) -> None:
        super().__init__(f"{agent}: {message}")
        self.agent = agent


class StepInvalid(Exception):
    """The model answered, but the answer is unusable (bad JSON, code that doesn't compile...).
    The message is fed back to the model on the next attempt."""


def retry_step(fn, attempts: int, on_retry=lambda attempt, error: None):
    """Run fn(attempt, last_error) up to `attempts` times.

    fn raises StepInvalid (bad answer) or AgentError (call failed) to ask for another try;
    `last_error` lets fn tell the model what was wrong. After the last attempt the error is
    re-raised as AgentError so callers can fall back gracefully.
    """
    last = ""
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return fn(attempt, last)
        except (StepInvalid, AgentError) as e:
            last = str(e)
            if attempt < attempts:
                on_retry(attempt, last)
    raise AgentError("step", f"gave up after {attempts} attempt(s): {last}")


_THINK_TOKENS = ("<|channel>", "<think>")   # Gemma 4 thought channel, Qwen/DeepSeek-style think tag
_ban_cache: dict[str, list] = {}


def thinking_ban(model: str) -> list:
    """logit_bias entries that stop a model from opening its hidden thinking channel.

    Gemma 4 sometimes emits <|channel>thought on its own even with enable_thinking=false and
    --reasoning off; llama.cpp then applies the JSON grammar only AFTER the thought section, so the
    whole token budget goes into hidden reasoning and the JSON never appears. Banning the token at
    sampling time fixes it (measured: 4/12 -> 12/12 valid replies, 4x fewer tokens).
    Only tokens that are ONE special token in this model's vocabulary are banned."""
    if model in _ban_cache:
        return _ban_cache[model]
    bans = []
    for t in _THINK_TOKENS:
        try:
            ids = httpx.post(f"{APP}/m/{model}/tokenize", json={"content": t, "parse_special": True},
                             timeout=10).json().get("tokens", [])
        except (httpx.HTTPError, ValueError):
            continue
        if len(ids) == 1:
            tid = ids[0]["id"] if isinstance(ids[0], dict) else ids[0]
            bans.append([tid, False])
    _ban_cache[model] = bans
    return bans


_TRANSIENT = (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.PoolTimeout)


class Agent:
    def __init__(self, name: str, model: str, system: str, temperature: float = 0.3,
                 max_tokens: int = 1024, thinking: bool = False, timeout: float = 300, retries: int = 3) -> None:
        self.name, self.model, self.system = name, model, system
        self.base_url = f"{APP}/m/{model}/v1"
        self.temperature, self.max_tokens, self.thinking = temperature, max_tokens, thinking
        self.timeout, self.retries = timeout, retries
        self.last_finish = ""   # "stop" | "length" | ...
        self.last_ms = 0
        self.last_tokens = 0
        self.strict_json = True  # structured replies via template + /completion (grammar from token 1)

    def _strict_json(self, chat_body: dict, schema: dict) -> str:
        """Structured reply with the grammar enforced from the FIRST token.

        On the chat endpoint, llama.cpp's Gemma 4 handler applies response_format lazily (after any
        reasoning), so a model that starts "thinking" never produces the JSON (measured 4/12 valid).
        Formatting the prompt with the model's own template and generating via /completion with
        json_schema makes the reply start with '{' (measured 16/16 valid, 24 tokens on average)."""
        try:
            prompt = self._post({"messages": chat_body["messages"],
                                 "chat_template_kwargs": chat_body["chat_template_kwargs"]},
                                "/apply-template").get("prompt")
        except AgentError:
            prompt = None
        if not prompt:  # server without /apply-template: fall back to the chat endpoint
            self.strict_json = False
            chat_body["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
            data = self._post(chat_body)
            self.last_finish = data["choices"][0].get("finish_reason") or ""
            self.last_tokens = (data.get("usage") or {}).get("completion_tokens", 0)
            return (data["choices"][0]["message"].get("content") or "").strip()
        body = {"prompt": prompt, "json_schema": schema, "n_predict": chat_body["max_tokens"],
                "temperature": chat_body["temperature"], "cache_prompt": True}
        if chat_body.get("logit_bias"):
            body["logit_bias"] = chat_body["logit_bias"]
        data = self._post(body, "/completion")
        self.last_finish = "length" if data.get("stop_type") == "limit" else "stop"
        self.last_tokens = data.get("tokens_predicted", 0)
        return (data.get("content") or "").strip()

    def _post(self, body: dict, path: str = "/chat/completions") -> dict:
        """POST with retries for transient failures (model still loading, connection reset, timeout)."""
        delay = 2.0
        url = f"{self.base_url}{path}" if path.startswith("/chat") else f"{APP}/m/{self.model}{path}"
        for attempt in range(1, self.retries + 1):
            try:
                r = httpx.post(url, json=body, timeout=self.timeout)
            except _TRANSIENT as e:
                if attempt == self.retries:
                    raise AgentError(self.name, f"cannot reach model '{self.model}' ({type(e).__name__}). "
                                                "Is LLM Inference Manager running and the model loaded?") from e
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code in (502, 503) and attempt < self.retries:  # loading / router busy
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code >= 400:
                try:
                    msg = r.json().get("error", {}).get("message") or r.text
                except ValueError:
                    msg = r.text
                raise AgentError(self.name, f"HTTP {r.status_code} from '{self.model}': {str(msg)[:300]}")
            try:
                return r.json()
            except ValueError as e:
                raise AgentError(self.name, f"non-JSON response from '{self.model}'") from e
        raise AgentError(self.name, "unreachable")

    def ask(self, prompt: str, transcript: Transcript | None = None, schema: dict | None = None,
            history: list[dict] | None = None, max_tokens: int | None = None,
            temperature: float | None = None) -> str:
        messages = [{"role": "system", "content": self.system}, *(history or []),
                    {"role": "user", "content": prompt}]
        body: dict = {"messages": messages,
                      "temperature": self.temperature if temperature is None else temperature,
                      "max_tokens": max_tokens or self.max_tokens,
                      "chat_template_kwargs": {"enable_thinking": self.thinking}}
        ban = thinking_ban(self.model) if not self.thinking else []
        if ban:
            body["logit_bias"] = ban
        if transcript:
            transcript.add(self.name, self.model, "input", prompt)
        t = time.time()
        if schema and self.strict_json:
            text = self._strict_json(body, schema)
        else:
            if schema:  # llama.cpp turns the JSON schema into a grammar
                body["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
            data = self._post(body)
            try:
                choice = data["choices"][0]
                text = (choice["message"].get("content") or "").strip()
            except (KeyError, IndexError, TypeError) as e:
                raise AgentError(self.name, f"unexpected response shape: {str(data)[:200]}") from e
            self.last_finish = choice.get("finish_reason") or ""
            self.last_tokens = (data.get("usage") or {}).get("completion_tokens", 0)
        self.last_ms = round((time.time() - t) * 1000)
        if transcript:
            transcript.add(self.name, self.model, "output", text, self.last_ms, self.last_tokens)
        return text

    def ask_json(self, prompt: str, schema: dict, transcript: Transcript | None = None,
                 attempts: int = 2, max_tokens: int | None = None, temperature: float | None = None) -> dict:
        """Structured answer. The grammar guarantees valid JSON *while generating*, but a reply
        cut off by max_tokens is still truncated - detect that and retry with more room.
        Inside retry_step() pass attempts=1 so the step's retry limit is the only one.

        Known small-model failure: under a JSON grammar the model can loop on whitespace and
        never emit the object. That is reported as a distinct error so callers can retry cooler."""
        budget = max_tokens or self.max_tokens
        last_error = ""
        for attempt in range(1, attempts + 1):
            p = prompt if attempt == 1 else prompt + "\n\nBe concise: keep every text field under 40 words."
            temp = temperature if attempt == 1 else min(temperature if temperature is not None else self.temperature, 0.3)
            text = self.ask(p, transcript, schema=schema, max_tokens=budget, temperature=temp)
            if not text and self.last_tokens > 0:
                last_error = (f"empty reply after {self.last_tokens} tokens (model spent them in a hidden "
                              "thinking channel or looped) - retrying cooler")
            elif self.last_finish != "length":
                try:
                    data = json.loads(text)
                    if isinstance(data, dict):
                        return data
                    last_error = "JSON is not an object"
                except json.JSONDecodeError as e:
                    last_error = f"invalid JSON ({e.msg} at char {e.pos})"
            else:
                last_error = f"reply cut off at max_tokens={budget}"
            if transcript:
                transcript.add(self.name, self.model, "warning", f"structured reply rejected: {last_error}"
                               + (" - retrying" if attempt < attempts else ""))
            budget *= 2
        raise AgentError(self.name, f"could not get a valid structured reply: {last_error}")


_RUNNER = r'''
import json, sys
def expect_raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return
    except Exception as e:
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing was raised")
_src, _tests = json.loads(sys.stdin.read())
_ns = {"expect_raises": expect_raises}
_out = []
try:
    exec(compile(_src, "<candidate>", "exec"), _ns)
except Exception as e:
    print(json.dumps([[t, False, f"code failed to load: {type(e).__name__}: {e}"] for t in _tests])); sys.exit()
for _t in _tests:
    try:
        exec(_t, _ns); _out.append([_t, True, ""])
    except Exception as e:
        _out.append([_t, False, f"{type(e).__name__}: {e}"])
print(json.dumps(_out))
'''


def run_python_tests(code: str, tests: list[str], timeout: float = 10) -> list[dict]:
    """Run candidate code + test statements in a separate Python process.

    Not a real sandbox (the code runs as you): it is isolated mode (-I), a temp working
    directory and a timeout - fine for practising with your own local models.
    """
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", _RUNNER], input=json.dumps([code, tests]),
                               capture_output=True, text=True, timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired:
            return [{"test": t, "ok": False, "error": f"timed out after {timeout}s (infinite loop?)"} for t in tests]
    try:
        rows = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        err = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]
        return [{"test": t, "ok": False, "error": f"crashed: {err[0]}"} for t in tests]
    return [{"test": t, "ok": ok, "error": e} for t, ok, e in rows]


_CASE_RUNNER = r'''
import ast, json, sys
_src, _cases = json.loads(sys.stdin.read())
_ns = {}
def _short(x):
    s = repr(x)
    return s if len(s) <= 300 else s[:297] + "..."
try:
    exec(compile(_src, "<candidate>", "exec"), _ns)
except Exception as e:
    print(json.dumps([{"id": c["id"], "ok": False, "actual": f"code failed to load: {type(e).__name__}: {e}"} for c in _cases])); sys.exit()
_out = []
for c in _cases:
    try:
        if c["expect"] == "raises":
            try:
                r = eval(c["call"], _ns)
            except Exception as e:
                ok = any(k.__name__ == c["expected"] for k in type(e).__mro__)
                _out.append({"id": c["id"], "ok": ok, "actual": f"raised {type(e).__name__}: {e}"[:300]})
            else:
                _out.append({"id": c["id"], "ok": False, "actual": f"returned {_short(r)} (no exception)"})
        else:
            exp = ast.literal_eval(c["expected"])
            r = eval(c["call"], _ns)
            _out.append({"id": c["id"], "ok": r == exp, "actual": _short(r)})
    except Exception as e:
        _out.append({"id": c["id"], "ok": False, "actual": f"raised {type(e).__name__}: {e}"[:300]})
print(json.dumps(_out))
'''


def run_cases(code: str, cases: list[dict], timeout: float = 10) -> dict[str, dict]:
    """Run structured test cases {id, call, expect: value|raises, expected} against code.
    Returns {id: {ok, actual}} - `actual` is what really happened, for feedback to agents.
    If the batch times out (infinite loop), cases are re-run one by one to find the culprit."""
    import subprocess
    import sys
    import tempfile

    def batch(cs: list[dict], t: float) -> dict[str, dict] | None:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                p = subprocess.run([sys.executable, "-I", "-c", _CASE_RUNNER], input=json.dumps([code, cs]),
                                   capture_output=True, text=True, timeout=t, cwd=tmp)
            except subprocess.TimeoutExpired:
                return None
        try:
            return {r["id"]: {"ok": r["ok"], "actual": r["actual"]} for r in json.loads(p.stdout.strip().splitlines()[-1])}
        except (ValueError, IndexError, KeyError):
            err = ((p.stderr or p.stdout).strip().splitlines() or ["no output"])[-1]
            return {c["id"]: {"ok": False, "actual": f"runner crashed: {err[:200]}"} for c in cs}

    if not cases:
        return {}
    res = batch(cases, timeout)
    if res is not None:
        return res
    out = {}
    for c in cases:  # isolate the case that hangs
        r = batch([c], 3)
        out.update(r if r is not None else {c["id"]: {"ok": False, "actual": "timed out after 3s (infinite loop?)"}})
    return out


_FENCE_LINE = re.compile(r"^\s*```[\w+-]*\s*$")


def compiles(code: str) -> str:
    """'' if the code is valid Python, else the SyntaxError message."""
    try:
        compile(code, "<candidate>", "exec")
        return ""
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    except (ValueError, TypeError) as e:  # e.g. null bytes
        return f"{type(e).__name__}: {e}"


def extract_code(text: str) -> str:
    """Pull Python code out of a model reply.

    Handles: a normal ```python block, several blocks (largest one that compiles wins),
    an opening fence that is never closed (reply cut off), and stray fence lines.
    """
    def strip_fences(c: str) -> str:
        return "\n".join(ln for ln in c.splitlines() if not _FENCE_LINE.match(ln)).strip()

    blocks = [strip_fences(m.group(1)) for m in re.finditer(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)]
    blocks = [b for b in blocks if b]
    opened = re.search(r"```(?:python|py)?[ \t]*\n(.*)", text, re.S)        # fence never closed
    fallbacks = [strip_fences(opened.group(1)) if opened else "", strip_fences(text)]  # e.g. doubled fences
    fallbacks = [f for f in fallbacks if f]
    for group in (blocks, fallbacks):          # prefer real blocks, then fallbacks - each must compile
        valid = [c for c in group if not compiles(c)]
        if valid:
            return max(valid, key=len)
    return max(blocks or fallbacks or [""], key=len)  # nothing compiles: return the best guess
