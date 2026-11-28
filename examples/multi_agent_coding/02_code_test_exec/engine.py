"""Exercise 2 engine: code + test execution (tool use), with disputes and an arbiter.

    coder  ─┐ (in parallel, both from the spec only)
    tester ─┘ ──► run tests for real ──► failures ──► coder triage ─┬─ "my bug"        ──► fix code
                                                                    └─ "test is wrong" ──► arbiter ─┬─ wrong  → drop test
                                                                                                    └─ right  → coder fixes
Grading (never shown to agents): hidden tests from exercise 1 + a reference solution that
tells us which tester tests were really wrong and whether the arbiter ruled correctly.

Retries: every agent step is retried up to `retries` times when its answer is unusable;
the error is fed back to the model. After the limit the step falls back gracefully.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "shared"))  # common.py, ui_kit/

from common import (Agent, AgentError, SetupError, StepInvalid, Transcript, compiles,  # noqa: E402
                    ensure_loaded, extract_code, retry_step, run_cases, run_python_tests)
from reference import REFS  # noqa: E402

_spec = importlib.util.spec_from_file_location("ex1_tasks", HERE.parent / "01_code_review" / "tasks.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TASKS: dict = _mod.TASKS  # same tasks + hidden tests as exercise 1 -> results are comparable

Emit = Callable[..., None]

CODER_SYSTEM = """You are a senior Python developer.
Write exactly what the task asks: one self-contained Python function (helpers allowed), standard library only.
Handle every edge case and error condition in the specification.
Output ONLY one ```python code block. No explanations, no tests, no example usage."""

TESTER_SYSTEM = """You are a meticulous QA engineer. You write black-box test cases from a specification only;
you never see the implementation.
Each test is ONE call of the function and its expected outcome:
- expect "value": `expected` is a Python literal (e.g. 5400, [[1, 6]], ['a', 'b'], True)
- expect "raises": `expected` is the exception class name (e.g. ValueError)
`call` is a single Python expression calling the function, e.g. parse_duration('1h30m').
Cover normal cases, boundaries, and EVERY error condition the spec mentions.
Only test behaviour the spec actually defines. Double-check each expected value by hand."""

TRIAGE_SYSTEM = """You wrote the code under test. Some tests failed. For each failing test decide honestly:
- "fix_code" if your code is wrong according to the specification
- "test_is_wrong" ONLY if the test's expected outcome contradicts the specification
Judge by the specification, not by what your code currently does."""

ARBITER_SYSTEM = """You are a neutral arbiter. A developer claims some tests are wrong.
For each disputed test, compute the correct outcome yourself from the SPECIFICATION ONLY, step by step,
then rule "test_is_wrong" if the test's expected outcome contradicts the spec, otherwise "test_is_correct".
Ignore what any implementation does."""


def tests_schema(n_max: int) -> dict:
    return {"type": "object", "properties": {"tests": {"type": "array", "minItems": 3, "maxItems": n_max, "items": {
        "type": "object", "properties": {
            "purpose": {"type": "string", "maxLength": 120},
            "call": {"type": "string", "maxLength": 200},
            "expect": {"enum": ["value", "raises"]},
            "expected": {"type": "string", "maxLength": 200}},
        "required": ["purpose", "call", "expect", "expected"]}}}, "required": ["tests"]}


def triage_schema(ids: list[str]) -> dict:
    return {"type": "object", "properties": {"decisions": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"enum": ids}, "reason": {"type": "string", "maxLength": 250},
                                         "decision": {"enum": ["fix_code", "test_is_wrong"]}},
        "required": ["id", "reason", "decision"]}}}, "required": ["decisions"]}


def ruling_schema(ids: list[str]) -> dict:  # reason BEFORE ruling: think, then decide
    return {"type": "object", "properties": {"rulings": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"enum": ids}, "reason": {"type": "string", "maxLength": 350},
                                         "ruling": {"enum": ["test_is_wrong", "test_is_correct"]}},
        "required": ["id", "reason", "ruling"]}}}, "required": ["rulings"]}


@dataclass
class Config:
    coder: str = "qwen3.5-4b"
    tester: str = "gemma-e2b"
    arbiter: str = "qwen3.5-4b"
    rounds: int = 3
    max_tests: int = 10
    disputes: bool = True
    retries: int = 2
    tasks: list[str] = field(default_factory=lambda: list(TASKS))

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        c = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        c.rounds = max(1, min(int(c.rounds), 6))
        c.max_tests = max(4, min(int(c.max_tests), 16))
        c.retries = max(1, min(int(c.retries), 5))
        c.tasks = [t for t in c.tasks if t in TASKS] or list(TASKS)
        return c


def func_name(spec: str) -> str:
    m = re.search(r"`(\w+)\(", spec)
    return m.group(1) if m else ""


def validate_tests(raw: list, fname: str) -> tuple[list[dict], list[str]]:
    """Mechanical checks before any test is trusted: parsable call, literal expected value, no duplicates."""
    good, rejected, seen = [], [], set()
    for t in raw if isinstance(raw, list) else []:
        if not isinstance(t, dict):
            continue
        call = str(t.get("call", "")).strip().rstrip(";")
        exp_kind = t.get("expect")
        expected = str(t.get("expected", "")).strip()
        why = ""
        try:
            compile(call, "<call>", "eval")
        except SyntaxError:
            why = "call is not a valid Python expression"
        if not why and fname and not re.match(rf"^{re.escape(fname)}\s*\(", call):
            why = f"call must start with {fname}("
        if not why and exp_kind == "value":
            try:
                ast.literal_eval(expected)
            except (ValueError, SyntaxError):
                why = "expected value is not a Python literal"
        elif not why and exp_kind == "raises":
            expected = re.sub(r"\(.*\)$", "", expected).strip()
            if not re.fullmatch(r"[A-Za-z_]\w*", expected):
                why = "expected must be an exception class name"
        elif not why:
            why = "expect must be value or raises"
        if not why and call in seen:
            why = "duplicate call"
        if why:
            rejected.append(f"{call or '?'}: {why}")
            continue
        seen.add(call)
        good.append({"id": f"T{len(good) + 1}", "purpose": str(t.get("purpose", ""))[:120], "call": call,
                     "expect": exp_kind, "expected": expected})
    return good, rejected


def budget(agent: Agent, attempt: int) -> int:
    """More room on each retry: a cut-off JSON reply is the most common failure."""
    return agent.max_tokens * (2 ** (attempt - 1))


def describe(t: dict) -> str:
    return f"{t['call']}  ->  " + (f"raises {t['expected']}" if t["expect"] == "raises" else t["expected"])


def solve(name: str, cfg: Config, agents: dict[str, Agent], emit: Emit, stop: Callable[[], bool]) -> dict:
    task, spec = TASKS[name], TASKS[name]["spec"]
    fname = func_name(spec)
    coder, tester, arbiter = agents["coder"], agents["tester"], agents["arbiter"]
    tr = Transcript(f"code + tests - {name}")
    t0 = time.time()
    notes: list[str] = []
    stats = {"retries": 0, "disputes": 0, "upheld": 0, "dropped": 0, "rulings": []}
    emit("task_start", task=name, spec=spec)

    def on_retry(agent: Agent, what: str):
        def cb(attempt: int, error: str):
            stats["retries"] += 1
            emit("retry", task=name, agent=agent.name, model=agent.model, attempt=attempt,
                 limit=cfg.retries, what=what, message=error[:300])
        return cb

    # ---------------------------------------------------------- 1) code + tests in parallel
    def write_code(attempt: int, last: str) -> str:
        hint = f"\n\nYour previous answer was unusable: {last}. Output one complete ```python block." if last else ""
        code = extract_code(coder.ask(f"Task:\n{spec}{hint}", tr))
        if not code:
            raise StepInvalid("no code in the reply")
        if (err := compiles(code)):
            raise StepInvalid(f"code does not compile ({err})"
                              + (" - reply hit max_tokens" if coder.last_finish == "length" else ""))
        return code

    def write_tests(attempt: int, last: str) -> tuple[list[dict], list[str]]:
        hint = f"\n\nYour previous answer was unusable: {last}" if last else ""
        data = tester.ask_json(f"Specification:\n{spec}\n\nWrite between 6 and {cfg.max_tests} test cases.{hint}",
                               tests_schema(cfg.max_tests), tr, attempts=1, max_tokens=budget(tester, attempt))
        good, rejected = validate_tests(data.get("tests"), fname)
        if len(good) < 3:
            raise StepInvalid(f"only {len(good)} usable tests; problems: {'; '.join(rejected[:4]) or 'none'}")
        return good, rejected

    emit("working", task=name, agent="coder", model=coder.model, action="writing code (in parallel with the tester)")
    emit("working2", task=name, agent="tester", model=tester.model, action="writing tests from the spec")
    with ThreadPoolExecutor(2) as ex:
        f_code = ex.submit(retry_step, write_code, cfg.retries, on_retry(coder, "first draft"))
        f_tests = ex.submit(retry_step, write_tests, cfg.retries, on_retry(tester, "test cases"))
        try:
            code = f_code.result()
        except AgentError as e:
            code = None
            emit("error", task=name, message=f"coder could not produce working code: {e}")
        try:
            cases, rejected = f_tests.result()
        except AgentError as e:
            cases, rejected = [], []
            emit("warning", task=name, message=f"tester failed ({e}) - continuing without agent tests")
            notes.append("no agent tests")
    if code is None:
        tr.save(HERE / "runs", {"task": name, "status": "error"})
        return {"task": name, "status": "error", "hidden_passed": 0, "hidden_total": len(task["tests"]),
                "note": "no compilable first draft", **tr.stats(), **_quality(name, [], stats), "retries": stats["retries"]}
    emit("message", task=name, agent="coder", model=coder.model, round=0, content=code,
         ms=coder.last_ms, tokens=coder.last_tokens)
    emit("tests_written", task=name, agent="tester", model=tester.model, cases=cases, rejected=rejected,
         ms=tester.last_ms, tokens=tester.last_tokens)
    initial_cases = [dict(c) for c in cases]

    # ---------------------------------------------------------- 2) run -> triage -> arbitrate -> fix
    rounds_used, all_pass = 0, not cases
    for rnd in range(1, cfg.rounds + 1):
        if stop():
            notes.append("stopped by user")
            emit("warning", task=name, message="stopped by user - grading the current code")
            break
        if not cases:
            break
        rounds_used = rnd
        emit("working", task=name, agent="runner", model="python", action=f"running {len(cases)} tests (round {rnd})")
        res = run_cases(code, cases)
        failures = [c for c in cases if not res.get(c["id"], {}).get("ok")]
        emit("run_results", task=name, round=rnd, results=[{**c, **res.get(c["id"], {"ok": False, "actual": "?"})} for c in cases])
        if not failures:
            all_pass = True
            break
        to_fix = failures
        if cfg.disputes:
            to_fix = _disputes(name, spec, code, failures, res, cfg, coder, arbiter, emit, tr, stats, on_retry, rnd)
            dropped = {r["id"] for r in stats["rulings"] if r["round"] == rnd and r["ruling"] == "test_is_wrong"}
            cases = [c for c in cases if c["id"] not in dropped]
            if not to_fix:  # every failure was a wrong test: rerun with the cleaned suite
                continue
        if stop():
            notes.append("stopped by user")
            emit("warning", task=name, message="stopped by user - grading the current code")
            break
        emit("working", task=name, agent="coder", model=coder.model, action=f"fixing {len(to_fix)} failing test(s)")
        feedback = "\n".join(f"- {describe(c)}   but got: {res[c['id']]['actual']}" for c in to_fix)

        def revise(attempt: int, last: str) -> str:
            hint = f"\n\nYour previous answer was unusable: {last}." if last else ""
            new = extract_code(coder.ask(
                f"Task:\n{spec}\n\nYour code:\n```python\n{code}\n```\n\nThese tests were run and FAILED "
                f"(expected -> actual):\n{feedback}\n\nFix the code so it satisfies the specification "
                f"and output the full corrected code.{hint}", tr))
            if not new:
                raise StepInvalid("no code in the reply")
            if (err := compiles(new)):
                raise StepInvalid(f"code does not compile ({err})")
            return new

        try:
            code = retry_step(revise, cfg.retries, on_retry(coder, f"revision {rnd}"))
            emit("message", task=name, agent="coder", model=coder.model, round=rnd, content=code,
                 ms=coder.last_ms, tokens=coder.last_tokens)
        except AgentError as e:
            notes.append(f"revision {rnd} failed")
            emit("warning", task=name, message=f"revision failed ({e}) - keeping the previous code")
            break
    else:
        if cases:  # rounds exhausted: one last run so the reported suite status matches the final code
            res = run_cases(code, cases)
            all_pass = all(r["ok"] for r in res.values())
            emit("run_results", task=name, round=cfg.rounds + 1, final=True,
                 results=[{**c, **res.get(c["id"], {"ok": False, "actual": "?"})} for c in cases])
    if cases and not all_pass:
        notes.append("agent tests still failing")

    # ---------------------------------------------------------- 3) grading (agents never see this)
    emit("working", task=name, agent="grader", model="hidden tests", action="grading")
    hidden = run_python_tests(code, task["tests"])
    hp = sum(r["ok"] for r in hidden)
    emit("hidden", task=name, passed=hp, total=len(hidden), results=hidden)
    quality = _quality(name, initial_cases, stats)
    emit("quality", task=name, **quality)
    for r in hidden:
        tr.add("grader", "hidden tests", "result", f"{'PASS' if r['ok'] else 'FAIL'}  {r['test']}  {r['error']}")
    tr.add("final", coder.model, "code", f"```python\n{code}\n```")
    row = {"task": name, "status": "stopped" if "stopped by user" in notes else "ok",
           "hidden_passed": hp, "hidden_total": len(hidden), "agent_tests": len(cases),
           "agent_tests_pass": all_pass, "rounds": rounds_used, "retries": stats["retries"],
           "disputes": stats["disputes"], "dropped": stats["dropped"], "note": "; ".join(notes),
           **quality, **tr.stats()}
    row["transcript"] = tr.save(HERE / "runs", {k: v for k, v in row.items() if k != "transcript"}).name
    row["wall_seconds"] = round(time.time() - t0, 1)
    emit("task_done", task=name, row=row)
    return row


def _disputes(name, spec, code, failures, res, cfg, coder, arbiter, emit, tr, stats, on_retry, rnd) -> list[dict]:
    """Coder triages failures; disputed tests go to the arbiter. Returns the failures the coder must fix."""
    ids = [c["id"] for c in failures]
    listing = "\n".join(f"{c['id']}: {describe(c)}   but your code gave: {res[c['id']]['actual']}" for c in failures)
    emit("working", task=name, agent="coder", model=coder.model, action=f"triaging {len(failures)} failure(s)")

    def triage(attempt: int, last: str) -> dict:
        return coder.ask_json(f"Specification:\n{spec}\n\nYour code:\n```python\n{code}\n```\n\n"
                              f"Failing tests (expected -> actual):\n{listing}", triage_schema(ids), tr,
                              attempts=1, max_tokens=budget(coder, attempt))
    try:
        data = retry_step(triage, cfg.retries, on_retry(coder, "triage"))
        decisions = {d["id"]: d for d in data.get("decisions", []) if isinstance(d, dict) and d.get("id") in ids}
    except AgentError as e:
        emit("warning", task=name, message=f"triage failed ({e}) - treating all failures as code bugs")
        decisions = {}
    for i in ids:  # anything not answered counts as a code bug
        decisions.setdefault(i, {"id": i, "decision": "fix_code", "reason": "(no decision given)"})
    emit("triage", task=name, agent="coder", model=coder.model, round=rnd,
         decisions=[{**decisions[i], "test": describe(next(c for c in failures if c["id"] == i))} for i in ids],
         ms=coder.last_ms, tokens=coder.last_tokens)

    disputed = [c for c in failures if decisions[c["id"]]["decision"] == "test_is_wrong"]
    to_fix = [c for c in failures if decisions[c["id"]]["decision"] == "fix_code"]
    if not disputed:
        return to_fix
    stats["disputes"] += len(disputed)
    d_ids = [c["id"] for c in disputed]
    claims = "\n".join(f"{c['id']}: {describe(c)}\n   developer's objection: {decisions[c['id']]['reason']}" for c in disputed)
    emit("working", task=name, agent="arbiter", model=arbiter.model, action=f"ruling on {len(disputed)} disputed test(s)")

    def rule(attempt: int, last: str) -> dict:
        return arbiter.ask_json(f"Specification:\n{spec}\n\nDisputed tests:\n{claims}", ruling_schema(d_ids), tr,
                                attempts=1, max_tokens=budget(arbiter, attempt))
    try:
        data = retry_step(rule, cfg.retries, on_retry(arbiter, "ruling"))
        rulings = {r["id"]: r for r in data.get("rulings", []) if isinstance(r, dict) and r.get("id") in d_ids}
    except AgentError as e:
        emit("warning", task=name, message=f"arbiter failed ({e}) - keeping the disputed tests")
        rulings = {}
    out = []
    for c in disputed:
        r = rulings.get(c["id"], {"ruling": "test_is_correct", "reason": "(no ruling - test kept)"})
        rec = {"round": rnd, "id": c["id"], "test": describe(c), "case": c, "ruling": r["ruling"], "reason": r["reason"]}
        stats["rulings"].append(rec)
        if r["ruling"] == "test_is_wrong":
            stats["dropped"] += 1
        else:
            stats["upheld"] += 1
            to_fix.append(c)
        out.append(rec)
    emit("ruling", task=name, agent="arbiter", model=arbiter.model, round=rnd,
         rulings=[{k: v for k, v in r.items() if k != "case"} for r in out], ms=arbiter.last_ms, tokens=arbiter.last_tokens)
    return to_fix


def _quality(name: str, initial_cases: list[dict], stats: dict) -> dict:
    """Ground truth from the reference solution: which tester tests were really correct?"""
    if not initial_cases:
        return {"tests_written": 0, "tests_wrong": 0, "wrong_tests": [], "rulings_judged": 0, "rulings_right": 0}
    truth = run_cases(REFS[name], initial_cases)
    wrong = [c for c in initial_cases if not truth.get(c["id"], {}).get("ok")]
    judged = right = 0
    for r in stats["rulings"]:
        actually_wrong = not truth.get(r["id"], {}).get("ok", True)
        judged += 1
        right += (r["ruling"] == "test_is_wrong") == actually_wrong
    return {"tests_written": len(initial_cases), "tests_wrong": len(wrong),
            "wrong_tests": [f"{describe(c)}   (reference gives: {truth[c['id']]['actual']})" for c in wrong],
            "rulings_judged": judged, "rulings_right": right}


def run(cfg: Config, emit: Emit, stop: Callable[[], bool] = lambda: False) -> dict | None:
    emit("run_start", config=asdict(cfg), mode="disputes" if cfg.disputes else "fix-all")
    models = list(dict.fromkeys([cfg.coder, cfg.tester, cfg.arbiter if cfg.disputes else cfg.coder]))
    try:
        emit("status", message=f"loading models: {', '.join(models)}")
        ensure_loaded(models, should_stop=stop)
    except SetupError as e:
        emit("error", message=str(e))
        emit("run_done", summary=None)
        return None
    agents = {
        "coder": Agent("coder", cfg.coder, CODER_SYSTEM, temperature=0.2, max_tokens=1536, retries=cfg.retries + 1),
        "tester": Agent("tester", cfg.tester, TESTER_SYSTEM, temperature=0.3, max_tokens=2048, retries=cfg.retries + 1),
        "arbiter": Agent("arbiter", cfg.arbiter, ARBITER_SYSTEM, temperature=0.1, max_tokens=1536, retries=cfg.retries + 1),
    }
    rows = []
    for name in cfg.tasks:
        if stop():
            emit("warning", message="run stopped by user")
            break
        try:
            rows.append(solve(name, cfg, agents, emit, stop))
        except Exception as e:  # a bug must not take the whole run down
            emit("error", task=name, message=f"unexpected {type(e).__name__}: {e}", trace=traceback.format_exc())
            rows.append({"task": name, "status": "error", "hidden_passed": 0, "hidden_total": len(TASKS[name]["tests"]),
                         "note": str(e), "llm_calls": 0, "wall_seconds": 0, "retries": 0,
                         "tests_written": 0, "tests_wrong": 0, "rulings_judged": 0, "rulings_right": 0})
    hp, ht = sum(r["hidden_passed"] for r in rows), sum(r["hidden_total"] for r in rows)
    summary = {"time": time.strftime("%Y-%m-%d %H:%M"), "mode": "disputes" if cfg.disputes else "fix-all",
               "coder": cfg.coder, "tester": cfg.tester, "arbiter": cfg.arbiter if cfg.disputes else None,
               "rounds": cfg.rounds, "passed": hp, "total": ht, "pct": round(100 * hp / ht) if ht else 0,
               "tests_written": sum(r.get("tests_written", 0) for r in rows),
               "tests_wrong": sum(r.get("tests_wrong", 0) for r in rows),
               "rulings_judged": sum(r.get("rulings_judged", 0) for r in rows),
               "rulings_right": sum(r.get("rulings_right", 0) for r in rows),
               "retries": sum(r.get("retries", 0) for r in rows),
               "llm_calls": sum(r.get("llm_calls", 0) for r in rows),
               "seconds": round(sum(r.get("wall_seconds", 0) for r in rows), 1),
               "errors": sum(r["status"] == "error" for r in rows), "rows": rows}
    if rows:
        try:
            (HERE / "runs").mkdir(exist_ok=True)
            with open(HERE / "runs" / "history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in summary.items() if k != "rows"}) + "\n")
        except OSError:
            pass
    emit("run_done", summary=summary)
    return summary
