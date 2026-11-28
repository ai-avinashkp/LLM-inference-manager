"""Exercise 2 - Code + test execution (tool use), command-line version.

    uv run python examples/multi_agent_coding/02_code_test_exec/run.py                    # all tasks
    uv run python examples/multi_agent_coding/02_code_test_exec/run.py --task roman_to_int
    uv run python examples/multi_agent_coding/02_code_test_exec/run.py --no-disputes      # coder must satisfy every test
    uv run python examples/multi_agent_coding/02_code_test_exec/run.py --retries 3 --rounds 4

Web UI version:  uv run python examples/multi_agent_coding/02_code_test_exec/ui.py
"""

from __future__ import annotations

import argparse
import sys

from engine import TASKS, Config, run


def printer(kind: str, **e) -> None:
    if kind == "run_start":
        c = e["config"]
        arb = f", arbiter={c['arbiter']}" if c["disputes"] else " (no disputes)"
        print(f"\n=== Exercise 2: code + tests - coder={c['coder']}, tester={c['tester']}{arb}, "
              f"max {c['rounds']} rounds, {c['retries']} attempts per step ===")
    elif kind == "status":
        print(f"... {e['message']}")
    elif kind == "task_start":
        print(f"\n> {e['task']}")
    elif kind == "tests_written":
        print(f"   tester wrote {len(e['cases'])} tests" + (f" ({len(e['rejected'])} rejected as malformed)" if e["rejected"] else ""))
    elif kind == "run_results":
        ok = sum(r["ok"] for r in e["results"])
        label = "final check" if e.get("final") else f"round {e['round']}"
        print(f"   {label}: {ok}/{len(e['results'])} agent tests pass")
        for r in [r for r in e["results"] if not r["ok"]][:4]:
            print(f"      x {r['call']}  expected {'raises ' + r['expected'] if r['expect'] == 'raises' else r['expected']}  got {r['actual'][:60]}")
    elif kind == "triage":
        d = e["decisions"]
        print(f"   triage: {sum(x['decision'] == 'fix_code' for x in d)} code bug(s), "
              f"{sum(x['decision'] == 'test_is_wrong' for x in d)} disputed test(s)")
    elif kind == "ruling":
        for r in e["rulings"]:
            print(f"   arbiter on {r['id']}: {r['ruling']:15s} {r['test'][:60]}")
    elif kind == "retry":
        print(f"   [retry {e['attempt']}/{e['limit'] - 1}] {e['agent']} {e['what']}: {e['message'][:90]}")
    elif kind == "hidden":
        print(f"   hidden tests: {e['passed']}/{e['total']}")
    elif kind == "quality" and e["tests_written"]:
        print(f"   ground truth: {e['tests_wrong']}/{e['tests_written']} tester tests were wrong"
              + (f", arbiter right {e['rulings_right']}/{e['rulings_judged']}" if e["rulings_judged"] else ""))
        for w in e["wrong_tests"][:3]:
            print(f"      wrong test: {w[:110]}")
    elif kind == "warning":
        print(f"   [warning] {e['message']}")
    elif kind == "error":
        print(f"   [error] {e['message']}", file=sys.stderr)
    elif kind == "run_done" and e["summary"]:
        s = e["summary"]
        print("\n=== Summary ===")
        print(f"{'task':16s} {'hidden':>7s} {'agent':>6s} {'wrong':>6s} {'disp':>5s} {'arb':>5s} {'retry':>5s} {'calls':>5s} {'time':>6s}")
        for r in s["rows"]:
            arb = f"{r.get('rulings_right', 0)}/{r.get('rulings_judged', 0)}" if r.get("rulings_judged") else "-"
            print(f"{r['task']:16s} {r['hidden_passed']:>3d}/{r['hidden_total']:<3d} "
                  f"{('pass' if r.get('agent_tests_pass') else 'fail'):>6s} "
                  f"{r.get('tests_wrong', 0):>2d}/{r.get('tests_written', 0):<3d} {r.get('disputes', 0):>5d} {arb:>5s} "
                  f"{r.get('retries', 0):>5d} {r.get('llm_calls', 0):>5d} {r.get('wall_seconds', 0):>5.1f}s"
                  + (f"  ({r['note']})" if r.get("note") else ""))
        print(f"{'TOTAL':16s} {s['passed']:>3d}/{s['total']:<3d}  ({s['pct']}% hidden)  wrong tester tests "
              f"{s['tests_wrong']}/{s['tests_written']}  arbiter {s['rulings_right']}/{s['rulings_judged']}  "
              f"retries {s['retries']}  {s['llm_calls']} calls, {s['seconds']}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Config()
    ap.add_argument("--coder", default=d.coder)
    ap.add_argument("--tester", default=d.tester)
    ap.add_argument("--arbiter", default=d.arbiter)
    ap.add_argument("--rounds", type=int, default=d.rounds)
    ap.add_argument("--max-tests", type=int, default=d.max_tests)
    ap.add_argument("--retries", type=int, default=d.retries, help="attempts per agent step (1 = no retry)")
    ap.add_argument("--no-disputes", action="store_true", help="coder must make every tester test pass")
    ap.add_argument("--task", default="all", choices=["all", *TASKS])
    a = ap.parse_args()
    cfg = Config(coder=a.coder, tester=a.tester, arbiter=a.arbiter, rounds=a.rounds, max_tests=a.max_tests,
                 retries=a.retries, disputes=not a.no_disputes, tasks=list(TASKS) if a.task == "all" else [a.task])
    try:
        summary = run(Config.from_dict(cfg.__dict__), printer)
    except KeyboardInterrupt:
        print("\ninterrupted")
        sys.exit(130)
    sys.exit(0 if summary else 1)


if __name__ == "__main__":
    main()
