"""Exercise 1 - Code with review (generator-critic), command-line version.

    uv run python examples/multi_agent_coding/01_code_review/run.py                       # all tasks, with review
    uv run python examples/multi_agent_coding/01_code_review/run.py --baseline            # coder alone (compare!)
    uv run python examples/multi_agent_coding/01_code_review/run.py --task roman_to_int --rounds 2
    uv run python examples/multi_agent_coding/01_code_review/run.py --coder gemma-e2b --reviewer qwen3.5-4b

Web UI version:  uv run python examples/multi_agent_coding/01_code_review/ui.py
"""

from __future__ import annotations

import argparse
import sys

from engine import TASKS, Config, run


def printer(kind: str, **e) -> None:
    if kind == "run_start":
        c = e["config"]
        who = f"coder={c['coder']}" + ("" if c["baseline"] else f", reviewer={c['reviewer']}, max {c['rounds']} rounds")
        print(f"\n=== Exercise 1: code with review - {e['mode'].upper()} ({who}) ===")
    elif kind == "status":
        print(f"... {e['message']}")
    elif kind == "task_start":
        print(f"\n> {e['task']}")
    elif kind == "review":
        tag = "approve" if e["approved"] else "request_changes"
        warn = "  (!) verdict contradicted its own issues" if e["contradiction"] else ""
        blocking = [i for i in e["issues"] if i["severity"] != "minor"]
        print(f"   round {e['round']}: {tag:15s} ({len(blocking)} blocking, {len(e['issues']) - len(blocking)} minor)"
              f" - {e['summary'][:80]}{warn}")
        for i in blocking:
            print(f"      - [{i['severity']}] {i['problem'][:110]}")
    elif kind == "tests":
        failed = [r for r in e["results"] if not r["ok"]]
        print(f"   hidden tests: {e['passed']}/{e['total']}"
              + (f"  first failure: {failed[0]['test']} -> {failed[0]['error'][:80]}" if failed else ""))
    elif kind == "retry":
        print(f"   [retry {e['attempt']}/{e['limit'] - 1}] {e['agent']} {e['what']}: {e['message'][:90]}")
    elif kind == "warning":
        print(f"   [warning] {e['message']}")
    elif kind == "error":
        print(f"   [error] {e['message']}", file=sys.stderr)
    elif kind == "run_done" and e["summary"]:
        s = e["summary"]
        print("\n=== Summary ===")
        print(f"{'task':16s} {'tests':>7s} {'rounds':>6s} {'approved':>8s} {'calls':>5s} {'time':>6s}  status")
        for r in s["rows"]:
            print(f"{r['task']:16s} {r['passed']:>3d}/{r['total']:<3d} {r['rounds']:>6d} {str(r['approved']):>8s} "
                  f"{r.get('llm_calls', 0):>5d} {r.get('wall_seconds', 0):>5.1f}s  {r['status']}"
                  + (f" ({r['note']})" if r.get("note") else ""))
        print(f"{'TOTAL':16s} {s['passed']:>3d}/{s['total']:<3d}  ({s['pct']}% of hidden tests)"
              f"   {s['llm_calls']} LLM calls, {s.get('retries', 0)} retries, {s['seconds']}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coder", default="qwen3.5-4b")
    ap.add_argument("--reviewer", default="gemma-e2b")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--task", default="all", choices=["all", *TASKS])
    ap.add_argument("--baseline", action="store_true", help="coder alone, no reviewer")
    ap.add_argument("--retries", type=int, default=2, help="attempts per agent step (1 = no retry)")
    a = ap.parse_args()
    cfg = Config(coder=a.coder, reviewer=a.reviewer, rounds=a.rounds, baseline=a.baseline, retries=a.retries,
                 tasks=list(TASKS) if a.task == "all" else [a.task])
    try:
        summary = run(cfg, printer)
    except KeyboardInterrupt:
        print("\ninterrupted")
        sys.exit(130)
    sys.exit(0 if summary else 1)


if __name__ == "__main__":
    main()
