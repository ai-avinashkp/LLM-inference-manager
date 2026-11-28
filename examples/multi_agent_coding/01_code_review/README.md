# Exercise 1: Code with review (generator–critic)

```
          spec
           │
           ▼
 ┌──────── coder ────────┐   writes / revises code
 │  (qwen3.5-4b)         │
 └──────────┬────────────┘
            │ code
            ▼
 ┌─────── reviewer ──────┐   reads code, returns JSON:
 │  (gemma-e2b)          │   {issues[severity, problem, fix], summary, verdict}
 └──────────┬────────────┘
            │ blocking issues? ──yes──► back to coder (max N rounds)
            │ no
            ▼
   final code ──► hidden tests (the agents never see them)
```

**Pattern:** generator–critic, also called reflection or evaluator–optimizer. The critic **only reads** the code. Running it is exercise 2.

## Run

LLM Inference Manager must be running (`run.bat`). The script loads the models it needs.

### Web UI (recommended)

```powershell
uv run python examples/multi_agent_coding/01_code_review/ui.py        # opens http://127.0.0.1:8801
```

The page is IBM Carbon–style:
- **Settings panel:** coder and reviewer models, with their status and VRAM; the round limit; tasks; and a baseline toggle.
- **Live view:** a KPI row, a progress step per task, and a timeline of every agent message (code, review verdicts, issues tagged by severity, hidden-test results).
- **Results:** a results table with transcript links, and a **History** table for comparing baseline runs with review runs.

**Stop** finishes the current model call, then grades the code it has. Reloading the page reconnects to a run in progress.

### Command line

```powershell
uv run python examples/multi_agent_coding/01_code_review/run.py --baseline     # coder alone: your reference score
uv run python examples/multi_agent_coding/01_code_review/run.py                # coder + reviewer, max 3 rounds
uv run python examples/multi_agent_coding/01_code_review/run.py --task roman_to_int --rounds 2
uv run python examples/multi_agent_coding/01_code_review/run.py --coder gemma-e2b --reviewer qwen3.5-4b   # swap roles
```

Every task's full conversation is saved to `runs/*.md`: each prompt, each reply, timings, test results and the final code.

## What's in the code

| Idea | Where | Why |
|---|---|---|
| Per-model endpoints | `common.Agent` → `http://127.0.0.1:8765/m/<model>/v1` | Each agent is just *name + model + system prompt* |
| **Structured critic output** | `REVIEW_SCHEMA` + `response_format: json_schema` | llama.cpp turns the schema into a grammar, so the reply always parses |
| **Reason before judging** | `issues` comes before `verdict` in the schema | JSON is generated in schema order, so the model lists problems *before* it decides |
| **Don't trust the verdict alone** | `approved = verdict == "approve" and not blocking` | Small critics often say "approve" while listing a critical issue |
| Severity filter | only critical/major issues go back to the coder | Keeps the coder from chasing style nitpicks |
| Bounded loop | `--rounds` | Critics can disagree forever; always cap the loop |
| Hidden tests | `tasks.py` | Objective measure: did the review help? |

## Error handling

Small local models fail in predictable ways. The engine (`engine.py`) and the agent helper (`../common.py`) handle each one without crashing the run:

Every agent step has a **bounded retry** (`--retries`, default 2; also a slider in the UI). An unusable answer is retried with the error fed back to the model, and JSON steps get double the token budget on each retry. Retries are shown in the timeline and counted in the results.

| Failure | Detection | What happens |
|---|---|---|
| Reviewer JSON cut off by `max_tokens` | `finish_reason == "length"` or parse error | Retry once with double the budget and a "be concise" hint. If that fails too: warning, keep the current code, still grade it. `maxLength`/`maxItems` in the schema keep replies short in the first place. |
| Model still loading, connection reset, timeout | HTTP 502/503, network errors | Up to 3 retries with backoff, then a readable `AgentError` |
| Unknown model or other HTTP error | HTTP status | Readable `AgentError`, e.g. `HTTP 404 from 'x': unknown model` |
| Reply has a broken code fence (unclosed, doubled) | `extract_code` | Tries every candidate and returns one that compiles |
| A revision doesn't compile | `compile()` check | Revision rejected with a warning; the previous working code is kept |
| Coder fails on the first draft | `AgentError` | That task is marked `error`; the run continues with the next task |
| Reviewer approves while listing blocking issues | issue list vs. verdict | Treated as "changes requested", tagged *verdict contradicted its issues* |
| App not running / model can't be loaded (VRAM) | `SetupError` | Clean message and exit code 1, or a notification in the UI |
| Any unexpected bug inside a task | catch-all per task | Task marked `error` (traceback in the UI); other tasks still run |
| User presses Stop | flag checked before each model call | Current call finishes, the code is graded, the run ends as `stopped` |

## First results (RTX 3070 Ti 8 GB, coder = Qwen3.5-4B, reviewer = Gemma 4 E2B)

| Task | Baseline (coder only) | With review | Rounds | Notes |
|---|---|---|---|---|
| parse_duration | 6/10 | 8/10 | 3 | improved, still misses 2 validation cases |
| merge_intervals | 7/7 | 7/7 | 3 | ⚠️ never approved: reviewer kept flagging a mutation that didn't happen |
| roman_to_int | 6/10 | **10/10** | 3 | review found the missing validation (`IIII`, `VV`, `IC`) |
| top_k_frequent | 7/7 | 7/7 | 1 | approved first round |
| flatten | 6/6 | 6/6 | 3 | ⚠️ summary said "Approve" while listing a major issue |
| **Total** | **32/40 (80%)** | **38/40 (95%)** | | 5 → 31 LLM calls, ~17 s → ~155 s |

### Lessons from this run
1. **Review helps on spec-heavy tasks.** The validation rules in `roman_to_int` are where the critic paid off.
2. **Small critics hallucinate problems.** False positives waste rounds and can make the coder "fix" correct code. With read-only review, nothing proves who is right; exercise 2 fixes that by running tests.
3. **Verdicts can contradict their own reasoning.** That's why the code checks `issues`, not only `verdict`.
4. **Quality costs calls.** About 6× more LLM calls for +15 points. Decide when that's worth it, for example by reviewing only when the task spec is complex.

## Experiments to try

1. **Swap the roles** (`--coder gemma-e2b --reviewer qwen3.5-4b`). Does a stronger reviewer matter more than a stronger coder?
2. **Ask for evidence.** Add a `counterexample` field to each issue (`{"input": ..., "expected": ..., "actual_reasoning": ...}`) and tell the reviewer that issues without a concrete failing input will be ignored. Do false positives drop?
3. **Let the coder push back.** Allow the coder to answer "not a real issue because …". If the reviewer then agrees, approve.
4. **Turn on thinking for the reviewer** (`Agent(..., thinking=True)`, and raise `max_tokens`). Slower, but are verdicts more accurate?
5. **One round vs. three** (`--rounds 1`). Where do most of the gains come from?
6. **Same model for both roles** (`--coder qwen3.5-4b --reviewer qwen3.5-4b`). Is self-review as good as cross-model review?
7. **Add your own task** to `tasks.py`, with hidden tests that target an edge case you care about.

Next: **Exercise 2, code + test execution**. The critic gets a tool and *runs* tests, so arguments are settled by evidence instead of opinion.
