# Exercise 2: Code + test execution (tool use, disputes, arbiter)

```
            spec only                          spec only
                │                                  │
       ┌────────▼────────┐   in parallel  ┌────────▼────────┐
       │ coder           │◄──────────────►│ tester          │  black-box test cases as JSON:
       │ writes code     │                │ never sees code │  {call, expect: value|raises, expected}
       └────────┬────────┘                └────────┬────────┘
                └──────────► RUN for real ◄────────┘   tool: separate Python process, timeout,
                                  │                    per-test hang isolation
                     failures (expected vs ACTUAL)
                                  ▼
                     coder triages each failure
                     ├─ "my bug" ─────────────────────────► fix code ──► run again
                     └─ "test is wrong" ─► arbiter (spec only)
                                            ├─ test wrong → test dropped
                                            └─ test right → coder must fix
                                  ▼  (max N rounds)
        GRADING (agents never see it): hidden tests + reference solution
        → "which tester tests were really wrong?" and "was the arbiter right?"
```

In exercise 1 the critic could only **read** code, so it couldn't prove anything. Here, feedback is **evidence**: `roman_to_int('IV')` expected `4`, got *timed out after 3s*.

## Run

LLM Inference Manager must be running. Unloaded models are loaded automatically, if VRAM allows.

```powershell
uv run python examples/multi_agent_coding/02_code_test_exec/ui.py                    # web UI on http://127.0.0.1:8802
uv run python examples/multi_agent_coding/02_code_test_exec/run.py                   # CLI, all tasks
uv run python examples/multi_agent_coding/02_code_test_exec/run.py --no-disputes     # coder must satisfy EVERY test
uv run python examples/multi_agent_coding/02_code_test_exec/run.py --coder gemma-e2b --tester gemma-e2b-2 --arbiter gemma-e2b
uv run python examples/multi_agent_coding/02_code_test_exec/run.py --retries 3 --rounds 4 --max-tests 12
```

The tasks and hidden tests are the same as in exercise 1, so the scores compare directly.

## What's in the code

| Idea | Where | Why |
|---|---|---|
| **Parallel agents** | `ThreadPoolExecutor` in `solve()` | The coder and tester don't depend on each other, so they work at the same time |
| **Black-box tests** | the tester gets only the spec | Tests written after seeing the code tend to copy its bugs |
| **Structured tests** | `tests_schema` → `{call, expect, expected}` | Can be validated, run, and reported as *expected vs. actual* |
| **Mechanical validation** | `validate_tests()` | Rejects unparsable calls, non-literal expected values, wrong function names and duplicates *before* trusting a test |
| **Real execution** | `common.run_cases()` | Separate process, timeout; a batch that hangs is re-run case by case to find the culprit |
| **Disputes + arbiter** | `_disputes()` | Tests can be wrong too; a neutral agent decides from the spec. Its `reason` comes before its `ruling`, so it reasons first |
| **Ground truth** | `reference.py` + `_quality()` | A reference solution (grader-only) measures the *agents*: wrong tests, arbiter accuracy |
| **Bounded retries** | `common.retry_step()` | Each agent step gets up to `--retries` attempts; the error is fed back, and the token budget doubles for JSON |

## Retries and error handling

There are three levels, and each one is bounded:

1. **Network** (`Agent._post`): model still loading (503), connection reset, timeout. Up to `retries + 1` tries with increasing waits.
2. **Step** (`retry_step`): a reply that came back but is unusable, such as JSON cut off at `max_tokens`, code that doesn't compile, or fewer than 3 valid tests. Up to `--retries` attempts. The next prompt says what was wrong, and JSON steps get double the token budget.
3. **Fallback** when the limit is reached: the tester continues without tests, triage counts every failure as a code bug, the arbiter keeps the disputed tests, and a failed revision keeps the previous code. A task with no compilable first draft is marked `error`, and the run continues.

Every retry shows up as an event (CLI: `[retry 1/2] ...`, UI: a yellow card) and is counted in the results.

## First results (RTX 3070 Ti 8 GB, all Gemma 4 E2B: coder + arbiter, tester on a second copy)

| Task | Hidden | Agent tests | Wrong tester tests | Disputes → arbiter | What happened |
|---|---|---|---|---|---|
| parse_duration | 6/10 | failing | 0/8 | – | Tests were right; the coder couldn't fix single-unit inputs in 3 rounds |
| merge_intervals | 7/7 | pass | 0/7 | – | Passed on the first run |
| roman_to_int | **10/10** | pass | 0/9 | 1 → right 1/1 | **Execution found an infinite loop** (timeouts) that reading alone never would |
| top_k_frequent | 7/7 | pass | **2/8** | 3 → right 2/3 | The tester made 2 wrong tests; the arbiter first kept a wrong one, then dropped it |
| flatten | 6/6 | failing | 1/7 | – | A wrong test (*tuples stay intact*), but the coder blamed itself and never disputed it |
| **Total** | **36/40 (90%)** | | **3/39** | **3/4** | 31 LLM calls, 1 retry, ~173 s |

### Lessons
1. **Execution beats opinion.** Timeouts and *expected vs. actual* gave the coder unambiguous feedback.
2. **Tests can be wrong too.** About 8% of the tester's tests were wrong. Without disputes (`--no-disputes`), the coder would be pushed to "fix" correct code to match them.
3. **Agents can be too humble.** On `flatten` the coder accepted blame for a wrong test, so the arbiter was never asked. Asking for a dispute when the spec contradicts the test is a prompt you can tune.
4. **The arbiter isn't an oracle.** It was right on 3 of 4 rulings. Measuring that (ground truth) is the only way to know.

## Experiments to try

1. **`--no-disputes`**: how often does the coder break correct code to satisfy a wrong test?
2. **Stronger arbiter** (`--arbiter qwen3.5-4b`, when it fits in VRAM): does accuracy go up?
3. **Show the tester the code** (change its prompt): do tests get "easier" and miss bugs? Compare the wrong-test rate and the hidden score.
4. **Two testers voting**: keep only tests that two independent testers agree on. Fewer wrong tests?
5. **`--retries 1`** vs **`--retries 3`**: how many runs would have failed without retries?
6. **Property tests**: ask the tester for invariants (e.g. `merge_intervals(merge_intervals(x)) == merge_intervals(x)`) instead of fixed values.

Next: **Exercise 3, debate**. Two agents argue opposite sides and a judge decides: no code, just reasoning under pressure.
