# Multi-agent coding: baseline vs. review vs. review + tests

Small local LLMs write Python functions for 5 spec-heavy tasks, scored by **40 hidden tests** that no agent ever sees. The same problem set is solved three ways, so you can measure what each agent pattern really adds:

| | Pattern | Agents | Folder |
|---|---|---|---|
| **Baseline** | single agent | coder | `01_code_review --baseline` |
| **Exercise 1** | generator–critic | coder + reviewer (reads code, returns a JSON verdict) | [`01_code_review/`](01_code_review/) |
| **Exercise 2** | tool use + disputes | coder + tester (writes tests) + test **execution** + arbiter | [`02_code_test_exec/`](02_code_test_exec/) |

```
multi_agent_coding/
├── 01_code_review/      engine.py · run.py (CLI) · ui.py (web, :8801) · tasks.py (specs + hidden tests)
└── 02_code_test_exec/   engine.py · run.py (CLI) · ui.py (web, :8802) · reference.py (grader-only)

../shared/               used by every example:
├── common.py            Agent helper: per-model endpoint, strict JSON (grammar from the first token),
│                        bounded retries, sandboxed test runners, code extraction, transcripts
└── ui_kit/              shared web UI (FastAPI + IBM Carbon–style CSS/JS, no build step)
```

## Quick start

1. Start **LLM Inference Manager** (`run.bat` in the repo root) with at least one LLM model created (e.g. Gemma 4 E2B, Qwen3.5-4B). The scripts load the models they need, if they fit in VRAM.
2. Run an exercise:

```powershell
# web UI (recommended): settings panel, live agent timeline, results and history
uv run python examples/multi_agent_coding/01_code_review/ui.py        # http://127.0.0.1:8801
uv run python examples/multi_agent_coding/02_code_test_exec/ui.py     # http://127.0.0.1:8802

# command line
uv run python examples/multi_agent_coding/01_code_review/run.py --baseline
uv run python examples/multi_agent_coding/01_code_review/run.py --coder gemma-e2b --reviewer gemma-e2b-2
uv run python examples/multi_agent_coding/02_code_test_exec/run.py --coder gemma-e2b --tester gemma-e2b-2 --arbiter gemma-e2b
```

Each run saves full transcripts to `<exercise>/runs/*.md` and a summary line to `runs/history.jsonl` (both git-ignored).

## Results (RTX 3070 Ti Laptop, 8 GB · llama.cpp b9754)

Same 5 tasks and 40 hidden tests, same coder system prompt, temperature 0.2, thinking off, up to 2 attempts per step.

### Gemma 4 E2B (~2B effective parameters) in every role

| Task | Baseline | + Review | + Tests & fix, run 1 | + Tests & fix, run 2 |
|---|---|---|---|---|
| parse_duration | 6/10 | **10/10** | 6/10 | 6/10 |
| merge_intervals | 7/7 | 7/7 | 7/7 | 7/7 |
| roman_to_int | 2/10 | 9/10 | **10/10** | 7/10 |
| top_k_frequent | 7/7 | 7/7 | 7/7 | 7/7 |
| flatten | 6/6 | 6/6 | 6/6 | 6/6 |
| **Hidden tests** | **70%** | **98%** | **90%** | **82%** |
| LLM calls · time | 6 · 36 s | 29 · 152 s | 31 · 173 s | 28 · 157 s |

### Model size: Qwen3.5-4B as coder (reviewer Gemma E2B)

| | Baseline | + Review |
|---|---|---|
| Gemma 4 E2B coder (~2B effective) | 70% | 98% |
| Qwen3.5-4B coder (4B) | **80%** | 95% |

### What this shows

1. **Any second agent helps a lot.** +15 to +28 points over the single agent.
2. **A bigger model gives a better start, and review closes most of the gap.** The 4B coder beats the ~2B coder alone (80% vs. 70%). With a reviewer, both land at 95–98%. A cheap critic can stand in for some model size.
3. **Test execution didn't raise the score here; it moved the bottleneck.** Execution catches what reading can't (an infinite loop in `roman_to_int`) and gives proof instead of opinion. But the small **tester** wrote wrong tests (8% in run 1, 19% in run 2, 6 of 9 on one task), and the coder "fixed" correct code to match them.
4. **Review explains *why*; tests show *what*.** The review's explanation fixed `parse_duration` (10/10). Bare failing tests never did (6/10 in both runs).
5. **Quality costs about 5× more LLM calls and about 4× more time.**

**Caveats:** one or two runs per setup, 40 tests, and no fixed seed. Identical setups varied by ±8 points (90% vs. 82%), so treat differences under about 10 points as noise. The setups differ only in the feedback step: the review prompt passes *problem + suggested fix*, the test prompt passes *expected vs. actual*.

## LLM limitations observed

| Limitation | Seen as |
|---|---|
| Can't execute code mentally | Reviewer missed an infinite loop, "saw" a mutation that didn't exist |
| Overconfident | Tester wrote wrong expected values with no hint of doubt |
| Self-contradiction | "No issues found" next to a "critical" issue |
| Too agreeable | Coder accepted blame for wrong tests and broke correct code |
| Fragile output format | JSON cut off at max_tokens, doubled or unclosed code fences (hence schemas, validation, retries) |
| Nondeterministic | Same setup: 90% then 82% |
| Correlated blind spots | Same model family as tester and arbiter can share a misunderstanding |

Multi-agent design doesn't make a model smarter. It adds **checks around** each weakness, and each check is only as reliable as the model doing it.

## Next ideas

- **Combine the patterns:** execution for proof, plus a reviewer to explain failing tests, plus test validation (two testers voting).
- **Seeded, repeated runs** (`seed` per request, `--repeat N`) for mean ± spread per method.
- Larger models as reviewer or arbiter when VRAM allows.
