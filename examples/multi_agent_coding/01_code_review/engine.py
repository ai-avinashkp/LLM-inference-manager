"""Exercise 1 engine: generator-critic loop, emitting events for the CLI and the web UI.

Error policy
- environment problems (app down, model not loadable)  -> run stops with a clear error
- coder fails on the first draft                        -> task marked "error", next task
- reviewer fails / returns unusable JSON                -> warning, keep current code, still grade
- coder fails while revising                            -> warning, keep previous code, still grade
- unexpected bug inside a task                          -> task marked "error", next task
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "shared"))  # common.py, ui_kit/

from common import (Agent, AgentError, SetupError, StepInvalid, Transcript, compiles,  # noqa: E402
                    ensure_loaded, extract_code, retry_step, run_python_tests)
from tasks import TASKS  # noqa: E402

Emit = Callable[..., None]

CODER_SYSTEM = """You are a senior Python developer.
Write exactly what the task asks: one self-contained Python function (helpers allowed), standard library only.
Handle every edge case and error condition in the specification.
Output ONLY one ```python code block. No explanations, no tests, no example usage."""

REVIEWER_SYSTEM = """You are a strict senior code reviewer. You cannot run code; reason about it carefully.
Check the code against EVERY sentence of the specification:
- correctness on normal inputs
- each edge case and each required error (ValueError cases) mentioned in the spec
- inputs that would crash or loop forever
Report only real problems that would make the function behave differently from the spec.
Do not report style, naming, docstrings or performance unless the spec requires it.
Use severity: critical = wrong result or crash on a normal input, major = a spec'd edge case or error is wrong,
minor = harmless. Approve only when there are no critical or major issues.
Be concise: one or two sentences per problem and per fix."""

# Field order matters: llama.cpp generates JSON in schema order, so the model lists the issues
# first and only then decides the verdict. maxLength/maxItems keep the reply inside max_tokens.
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {"type": "array", "maxItems": 5, "items": {
            "type": "object",
            "properties": {"severity": {"enum": ["critical", "major", "minor"]},
                           "problem": {"type": "string", "maxLength": 300},
                           "fix": {"type": "string", "maxLength": 300}},
            "required": ["severity", "problem", "fix"]}},
        "summary": {"type": "string", "maxLength": 300},
        "verdict": {"enum": ["approve", "request_changes"]},
    },
    "required": ["issues", "summary", "verdict"],
}


@dataclass
class Config:
    coder: str = "qwen3.5-4b"
    reviewer: str = "gemma-e2b"
    rounds: int = 3
    tasks: list[str] = field(default_factory=lambda: list(TASKS))
    baseline: bool = False
    retries: int = 2  # attempts per agent step (1 = no retry)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        c = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        c.rounds = max(1, min(int(c.rounds), 6))
        c.retries = max(1, min(int(c.retries), 5))
        c.tasks = [t for t in c.tasks if t in TASKS] or list(TASKS)
        return c


def _clean_issues(raw) -> list[dict]:
    out = []
    for i in raw if isinstance(raw, list) else []:
        if not isinstance(i, dict):
            continue
        sev = i.get("severity") if i.get("severity") in ("critical", "major", "minor") else "major"
        out.append({"severity": sev, "problem": str(i.get("problem", "")).strip(), "fix": str(i.get("fix", "")).strip()})
    return out


def solve(name: str, coder: Agent, reviewer: Agent | None, rounds: int, emit: Emit, stop: Callable[[], bool],
          retries: int = 2) -> dict:
    task = TASKS[name]
    tr = Transcript(f"code review - {name}")
    t0 = time.time()
    history: list[dict] = []
    status, notes = "ok", []
    n_retries = 0
    emit("task_start", task=name, spec=task["spec"])

    def on_retry(agent: Agent, what: str):
        def cb(attempt: int, error: str):
            nonlocal n_retries
            n_retries += 1
            emit("retry", task=name, agent=agent.name, model=agent.model, attempt=attempt, limit=retries,
                 what=what, message=error[:300])
        return cb

    def code_step(prompt: str, last_seen: list):
        """Ask the coder for code; unusable answers (empty / doesn't compile) are retried with the error fed back."""
        def step(attempt: int, last: str) -> str:
            hint = f"\n\nYour previous answer was unusable: {last}. Output one complete ```python block." if last else ""
            code = extract_code(coder.ask(prompt + hint, tr))
            if code:
                last_seen.append(code)
            if not code:
                raise StepInvalid("no code in the reply")
            if (err := compiles(code)):
                raise StepInvalid(f"code does not compile ({err})"
                                  + (" - reply hit max_tokens" if coder.last_finish == "length" else ""))
            return code
        return step

    # 1) first draft - without it there is nothing to review or grade
    emit("working", task=name, agent="coder", model=coder.model, action="writing the first draft")
    seen: list[str] = []
    try:
        code = retry_step(code_step(f"Task:\n{task['spec']}", seen), retries, on_retry(coder, "first draft"))
    except AgentError:
        code = seen[-1] if seen else ""  # best non-compiling attempt: the reviewer can still help
        if code:
            notes.append("first draft does not compile")
            emit("warning", task=name, message=f"no compiling draft after {retries} attempt(s) - reviewing the last one")
    if not code:
        e = f"coder produced no code after {retries} attempt(s)"
        emit("error", task=name, message=e)
        tr.add("system", "-", "error", e)
        tr.save(HERE / "runs", {"task": name, "status": "error"})
        return {"task": name, "status": "error", "passed": 0, "total": len(task["tests"]), "rounds": 0,
                "approved": False, "note": e, "retries": n_retries, **tr.stats()}
    emit("message", task=name, agent="coder", model=coder.model, round=0, content=code,
         ms=coder.last_ms, tokens=coder.last_tokens)

    # 2) review loop
    for rnd in range(1, rounds + 1 if reviewer else 1):
        if stop():
            status = "stopped"
            notes.append("stopped by user")
            emit("warning", task=name, message="stopped by user - grading the current code")
            break
        emit("working", task=name, agent="reviewer", model=reviewer.model, action=f"reviewing (round {rnd})")
        review_prompt = f"Specification:\n{task['spec']}\n\nCode to review:\n```python\n{code}\n```"
        try:  # a cut-off / invalid JSON verdict is retried with a doubled token budget
            review = retry_step(lambda a, last: reviewer.ask_json(
                review_prompt + ("\n\nKeep every text field short." if last else ""), REVIEW_SCHEMA, tr,
                attempts=1, max_tokens=reviewer.max_tokens * 2 ** (a - 1)),
                retries, on_retry(reviewer, f"review round {rnd}"))
        except AgentError as e:
            notes.append(f"review round {rnd} failed")
            emit("warning", task=name, message=f"review failed ({e}) - keeping the current code")
            break
        issues = _clean_issues(review.get("issues"))
        verdict = review.get("verdict") if review.get("verdict") in ("approve", "request_changes") else "request_changes"
        blocking = [i for i in issues if i["severity"] in ("critical", "major")]
        # Guard: a small critic sometimes approves while listing a blocking issue (or vice versa).
        approved = verdict == "approve" and not blocking
        contradiction = verdict == "approve" and bool(blocking)
        history.append({"round": rnd, "approved": approved, "blocking": len(blocking),
                        "minor": len(issues) - len(blocking)})
        emit("review", task=name, agent="reviewer", model=reviewer.model, round=rnd, verdict=verdict,
             approved=approved, contradiction=contradiction, issues=issues,
             summary=str(review.get("summary", ""))[:400], ms=reviewer.last_ms, tokens=reviewer.last_tokens)
        if approved:
            break
        if stop():  # don't start another (slow) model call after the user pressed Stop
            status = "stopped"
            notes.append("stopped by user")
            emit("warning", task=name, message="stopped by user - grading the current code")
            break
        if rnd == rounds:
            notes.append("not approved within the round limit (last revision is unreviewed)")
        feedback = "\n".join(f"- [{i['severity']}] {i['problem']} -> fix: {i['fix']}" for i in blocking) \
            or "- the reviewer did not approve but listed no blocking issue; double-check the spec"
        emit("working", task=name, agent="coder", model=coder.model, action=f"revising (round {rnd})")
        try:
            code = retry_step(code_step(
                f"Task:\n{task['spec']}\n\nYour current code:\n```python\n{code}\n```\n\n"
                f"A reviewer found these problems:\n{feedback}\n\n"
                "Fix them (only if they are real problems according to the spec) and output the full corrected code.",
                []), retries, on_retry(coder, f"revision {rnd}"))
            emit("message", task=name, agent="coder", model=coder.model, round=rnd, content=code,
                 ms=coder.last_ms, tokens=coder.last_tokens)
        except AgentError as e:
            notes.append(f"revision {rnd} failed")
            emit("warning", task=name, message=f"revision failed after {retries} attempt(s) ({e}) - keeping the previous code")
            break

    # 3) hidden tests
    emit("working", task=name, agent="grader", model="hidden tests", action="running hidden tests")
    results = run_python_tests(code, task["tests"])
    passed = sum(r["ok"] for r in results)
    emit("tests", task=name, passed=passed, total=len(results), results=results)
    for r in results:
        tr.add("grader", "hidden tests", "result", f"{'PASS' if r['ok'] else 'FAIL'}  {r['test']}  {r['error']}")
    tr.add("final", coder.model, "code", f"```python\n{code}\n```")
    row = {"task": name, "status": status, "passed": passed, "total": len(results), "rounds": len(history),
           "retries": n_retries,
           "approved": bool(history and history[-1]["approved"]), "note": "; ".join(notes), **tr.stats()}
    row["transcript"] = tr.save(HERE / "runs", {"hidden_tests": f"{passed}/{len(results)}", "review_rounds": history,
                                                "status": status, "notes": notes}).name
    row["wall_seconds"] = round(time.time() - t0, 1)
    emit("task_done", task=name, row=row)
    return row


def run(cfg: Config, emit: Emit, stop: Callable[[], bool] = lambda: False) -> dict | None:
    mode = "baseline" if cfg.baseline else "review"
    emit("run_start", config=asdict(cfg), mode=mode)
    models = [cfg.coder] if cfg.baseline else [cfg.coder, cfg.reviewer]
    try:
        emit("status", message=f"loading models: {', '.join(dict.fromkeys(models))}")
        ensure_loaded(list(dict.fromkeys(models)), should_stop=stop)
    except SetupError as e:
        emit("error", message=str(e))
        emit("run_done", summary=None)
        return None

    coder = Agent("coder", cfg.coder, CODER_SYSTEM, temperature=0.2, max_tokens=1536, retries=cfg.retries + 1)
    reviewer = None if cfg.baseline else Agent("reviewer", cfg.reviewer, REVIEWER_SYSTEM, temperature=0.1,
                                               max_tokens=1536, retries=cfg.retries + 1)
    rows = []
    for name in cfg.tasks:
        if stop():
            emit("warning", message="run stopped by user")
            break
        try:
            rows.append(solve(name, coder, reviewer, cfg.rounds, emit, stop, cfg.retries))
        except Exception as e:  # a bug must not take the whole run down
            emit("error", task=name, message=f"unexpected {type(e).__name__}: {e}", trace=traceback.format_exc())
            rows.append({"task": name, "status": "error", "passed": 0, "total": len(TASKS[name]["tests"]),
                         "rounds": 0, "approved": False, "note": str(e), "llm_calls": 0, "wall_seconds": 0})

    tp, tt = sum(r["passed"] for r in rows), sum(r["total"] for r in rows)
    summary = {"time": time.strftime("%Y-%m-%d %H:%M"), "mode": mode, "coder": cfg.coder,
               "reviewer": None if cfg.baseline else cfg.reviewer, "rounds": cfg.rounds,
               "passed": tp, "total": tt, "pct": round(100 * tp / tt) if tt else 0,
               "llm_calls": sum(r.get("llm_calls", 0) for r in rows),
               "retries": sum(r.get("retries", 0) for r in rows),
               "seconds": round(sum(r.get("wall_seconds", 0) for r in rows), 1),
               "errors": sum(r["status"] == "error" for r in rows), "rows": rows}
    try:
        if not rows:  # stopped before any task ran: nothing worth recording
            raise OSError("empty run")
        (HERE / "runs").mkdir(exist_ok=True)
        with open(HERE / "runs" / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in summary.items() if k != "rows"}) + "\n")
    except OSError:
        pass
    emit("run_done", summary=summary)
    return summary
