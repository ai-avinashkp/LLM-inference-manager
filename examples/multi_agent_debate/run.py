"""Multi-agent debate - command-line version.

    uv run python examples/multi_agent_debate/run.py                          # 4 personas on gemma-e2b-x4, parallel
    uv run python examples/multi_agent_debate/run.py --turns 3 --max-words 90
    uv run python examples/multi_agent_debate/run.py --sweep 1,2,3            # does the turn limit change the outcome?
    uv run python examples/multi_agent_debate/run.py --mode sequential --model qwen3.5-4b --judge qwen3.5-4b
    uv run python examples/multi_agent_debate/run.py --topic "Is remote work better for junior developers?"

Web UI (chat view):  uv run python examples/multi_agent_debate/ui.py
"""

from __future__ import annotations

import argparse
import sys
import textwrap

from engine import DEFAULT_PERSONAS, DEFAULT_TOPIC, Config, run


def printer(kind: str, **e) -> None:
    wrap = lambda s, ind="      ": textwrap.fill(s, 100, initial_indent=ind, subsequent_indent=ind)  # noqa: E731
    if kind == "run_start":
        c = e["config"]
        print(f"\n=== Debate: {c['topic']}\n    mode={c['mode']}, personas={', '.join(p['name'] + '@' + p['model'] for p in c['personas'])},"
              f" judge={c['judge_model']}, turn limits={e['plan']}, max {c['max_words']} words, {c['search_budget']} searches each ===")
    elif kind == "status":
        print(f"... {e['message']}")
    elif kind == "debate_start":
        print(f"\n######## Debate {e['debate'] + 1}: {e['turns']} argument(s) per agent ########")
    elif kind == "search":
        found = ", ".join(f"{r['id']} {r['title']}" for r in e["results"]) or (e["error"] or "nothing")
        print(f"   [search] {e['agent']}: \"{e['query']}\" -> {found}")
    elif kind == "notes":
        print(f"   [notes] {e['agent']} initial view: {e['initial_view'][:140]}")
    elif kind == "message":
        cites = f"  [{', '.join(e['cites'])}]" if e["cites"] else ""
        c = e.get("copied")
        copy = (f"  [↪ repeats own R{c['round']} · {round(c['similarity'] * 100)}%]" if c and c["self"] else
                f"  [↪ same as {c['agent']} R{c['round']} · {round(c['similarity'] * 100)}%]" if c else "")
        print(f"\n   R{e['round']} {e['agent']} ({e['role']}) → @{e['addressing']}"
              f"{'  (fixed by moderator)' if e['fixed'] else ''}{copy}")
        if e["rebuts"]:
            print(wrap(f"rebuts: \"{e['rebuts']}\""))
        print(wrap(e["message"] + cites))
    elif kind == "closing":
        print(f"   [closing] {e['agent']}: changed mind={e['changed_mind']}, most convincing={e['most_convincing']} - {e['final_position'][:120]}")
    elif kind == "verdict":
        print(f"\n   === MODERATOR VERDICT: {e['answer'].upper()} (confidence {e['confidence']}) ===")
        print(wrap(e["conclusion"], "   "))
        for c in e["consensus"]:
            print(f"   + consensus: {c}")
        for d in e["disagreements"]:
            print(f"   - disagreement: {d}")
        print(f"   strongest argument: {e['strongest_argument']['agent']} - {e['strongest_argument']['why'][:140]}")
    elif kind == "retry":
        print(f"   [retry {e['attempt']}/{e['limit'] - 1}] {e['agent']} {e['what']}: {e['message'][:100]}")
    elif kind == "warning":
        print(f"   [warning] {e['message']}")
    elif kind == "error":
        print(f"   [error] {e['message']}", file=sys.stderr)
    elif kind == "run_done" and e["summary"] and e["summary"]["rows"]:
        print("\n=== Effect of the argument limit ===")
        print(f"{'turns':>5s} {'answer':>11s} {'conf':>7s} {'consens':>7s} {'disagr':>6s} {'msgs':>4s} {'words':>5s} "
              f"{'cites':>5s} {'minds':>5s} {'fixes':>5s} {'retry':>5s} {'calls':>5s} {'time':>7s}")
        for r in e["summary"]["rows"]:
            print(f"{r['turns']:>5d} {r['answer']:>11s} {r['confidence']:>7s} {r['consensus']:>7d} {r['disagreements']:>6d} "
                  f"{r['messages']:>4d} {r['words']:>5d} {r['citations']:>5d} {r['mind_changes']:>5d} {r['rule_fixes']:>5d} "
                  f"{r['retries']:>5d} {r['llm_calls']:>5d} {r['seconds']:>6.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Config()
    ap.add_argument("--topic", default=DEFAULT_TOPIC)
    ap.add_argument("--mode", choices=["parallel", "sequential"], default=d.mode)
    ap.add_argument("--model", default="", help="use this model for every persona (default: gemma-e2b-x4)")
    ap.add_argument("--judge", default=d.judge_model)
    ap.add_argument("--turns", type=int, default=d.turns, help="arguments per agent")
    ap.add_argument("--sweep", default="", help="comma list of turn limits, e.g. 1,2,3")
    ap.add_argument("--max-words", type=int, default=d.max_words)
    ap.add_argument("--searches", type=int, default=d.search_budget, help="web searches per agent")
    ap.add_argument("--retries", type=int, default=d.retries)
    ap.add_argument("--keep-other-models", action="store_true", help="don't unload models this debate doesn't use")
    a = ap.parse_args()
    personas = [dict(p, model=a.model or p["model"]) for p in DEFAULT_PERSONAS]
    try:
        cfg = Config.from_dict({"topic": a.topic, "mode": a.mode, "personas": personas, "judge_model": a.judge,
                                "turns": a.turns, "max_words": a.max_words, "search_budget": a.searches,
                                "retries": a.retries, "free_vram": not a.keep_other_models,
                                "sweep": [int(x) for x in a.sweep.split(",") if x.strip()]})
    except ValueError as e:
        sys.exit(f"invalid settings: {e}")
    try:
        summary = run(cfg, printer)
    except KeyboardInterrupt:
        print("\ninterrupted")
        sys.exit(130)
    sys.exit(0 if summary else 1)


if __name__ == "__main__":
    main()
