# Multi-agent debate: constrained, not guided

Four **characters** research a topic on the web, argue under hard constraints, and a neutral **moderator** writes the final conclusion. Nobody is assigned a side or told what to conclude; the constraints are enforced in code.

```
             topic (a yes/no question)
                       │
   ┌──────────┬────────┴────────┬──────────┐
   Ada        Marcus            Priya       Leo          personas = character, expertise, values
   data sci.  philosopher       engineer    ethics       (no stance, no target conclusion)
   │ each picks its own Wikipedia queries → private notes → initial view
   ▼
   Round 1..N   every message:  @mentions the participant it answers  (enforced by the grammar)
                                paraphrases the claim it rebuts      (validated)
                                ≤ max words, cites only its own sources [S#]
                                may ask for one more search for its next turn
   ▼
   Closing statements   final position · changed mind? · who convinced me most
   ▼
   Moderator (transcript only) → answer yes / no / it depends · confidence · consensus ·
                                 disagreements · strongest argument · conclusion
```

## Run

LLM Inference Manager must be running. "Unload other models" frees VRAM for the debate's models automatically.

```powershell
uv run python examples/multi_agent_debate/ui.py                       # chat UI on http://127.0.0.1:8803
uv run python examples/multi_agent_debate/run.py --turns 3            # CLI
uv run python examples/multi_agent_debate/run.py --sweep 1,2,3,4      # does the argument limit change the result?
uv run python examples/multi_agent_debate/run.py --mode sequential --model qwen3.5-4b --judge qwen3.5-4b
uv run python examples/multi_agent_debate/run.py --topic "Should beginner programmers let AI write most of their code?"
```

The page has a switcher next to the section title:
- **💬 Chat:** a WhatsApp-style group chat with sender names, reply quotes of the rebutted claim, highlighted @mentions, research notices, "typing…" bubbles, and the moderator's verdict as a green bubble.
- **📊 Analysis:** a detailed timeline, the verdict card, sources, and a comparison table for sweeps.
- **🕘 History:** all past debates.

### Run modes (and the "4 models in parallel" question)

| Mode | Models | VRAM | 4 agents writing at once |
|---|---|---|---|
| **Parallel · 1 Gemma E2B with 4 slots** (default, profile `gemma-e2b-x4`: `--parallel 4`, 32K context) | 1 copy | **1.97 GB** | **347 tok/s** total, 93 tok/s per agent |
| Parallel · 4 separate Gemma E2B copies | 4 copies | 7.10 GB | 138 tok/s total, 38 tok/s per agent |
| Sequential · Qwen3.5-4B, 4 personas | 1 copy | 4.4 GB | one agent at a time |

Measured on an RTX 3070 Ti Laptop (8 GB). **One model with parallel slots beats separate copies**: 3.6× less VRAM and 2.5× more throughput, because llama.cpp batches the slots in one GPU pass while separate processes compete for the GPU. Copies only make sense when agents need *different* models or settings.

In **parallel** mode everyone in a round answers the state after the previous round, like simultaneous moves. In **sequential** mode each speaker sees everything said before them in the same round.

## Constraints vs. guidance

| Constraint (enforced) | How |
|---|---|
| Arguments per agent | `--turns` / slider; `--sweep` runs one debate per limit |
| Must @mention the addressee | JSON-schema **pattern** `^@(Other1\|Other2…) …`: the grammar can't produce a message without it, and the addressee is read from it |
| Must rebut a specific claim | `rebuts` must be a real sentence (placeholders like "rebuts" are rejected and retried) |
| Word limit | validated; retried, then trimmed by the moderator as a last resort (shown as *fixed by moderator*) |
| Evidence | citations are an enum of the agent's **own** sources; fake ones like `[Private Notes]` are stripped |
| No copy-paste | a message whose words are ≥ 60% an earlier message (another agent's or its own) is labelled **↪ Same as Marcus · R1 · 97%** / **↪ Repeats own R1** at the top-right of its bubble, counted in *Copies*, and flagged to the moderator |
| Research budget | `--searches` per agent across the whole debate |
| Web text is untrusted | wrapped in `<web_evidence>`; the prompt says it is data, not instructions |

**Not guided:** personas describe *who* the agent is (expertise, values, temperament), never a side. The moderator gets only the transcript, the sources and the closing statements, and is told to decide from what was argued, with "it depends" allowed only when conditions were actually shown.

## Results: does the argument limit change the result?

**Topic A (balanced):** *"Should software teams run small local LLMs instead of cloud LLM APIs for their everyday coding work?"*

| Args / agent | Gemma E2B ×4 slots, parallel | Qwen3.5-4B, sequential |
|---|---|---|
| 1 | it depends (high) · 7 cites · 19 s | it depends (high) · 4 cites · 59 s |
| 2 | it depends (high) · 10 cites · 24 s | it depends (high) · 16 cites · 78 s |
| 3 | it depends (high) · 15 cites · 29 s | it depends (high) · 19 cites · 100 s |
| 4 | it depends (high) · 17 cites · 35 s | it depends (high) · 32 cites · 119 s |

**Topic B (one-sided):** *"Should beginner programmers let AI assistants write most of their code during their first year of learning?"*, Gemma ×4 slots:

| Args / agent | Conclusion | Consensus | Disagreements | Citations | Retries / moderator fixes |
|---|---|---|---|---|---|
| 1 | **no** (high) | 2 | 2 | 7 | 0 / 0 |
| 2 | **it depends** (high) | 2 | 2 | 12 | 2 / 1 |
| 3 | **no** (high) | 2 | 2 | 20 | 4 / 1 |
| 4 | **no** (high) | 1 | 4 | 21 | 4 / 3 |

### Findings
1. **The conclusion was robust to the argument limit.** All 8 balanced debates said "it depends", and the one-sided topic said "no" in 3 of 4. One flip (2 arguments → "it depends") had no trend behind it, so it's run-to-run noise, not an effect of the limit.
2. **What does change is depth.** More arguments bring more evidence (citations ×3–8), more words, and more disagreements surfaced (2 → 4); consensus shrinks slightly. Longer debates expose more nuance rather than reaching a different answer.
3. **Constraints get harder to follow as the context grows.** Retries and moderator fixes went 0 → 4 and 0 → 3 from 1 to 4 arguments.
4. **Models behave differently.** Gemma agents changed their minds more as debates got longer (0 → 2). Qwen agents dug in (all 4 claimed "changed mind" after 1 argument, then 0). Self-reported mind changes are unreliable; compare the stances in the transcript.
5. **Cost grows linearly:** about +5 s per extra round on Gemma ×4 (parallel), about +20 s on Qwen (sequential).

**Caveats:** one run per setting. Repeat each setting 3–5 times before drawing conclusions about small effects (finding 1 is itself an example of why).

## Hard-won lessons (structured output with small models)

These cost the most debugging time. The fixes live in [`../shared/common.py`](../shared/common.py) and help every exercise:

1. **Gemma 4 "thinks" even with `enable_thinking: false` and `--reasoning off`.** It sometimes emits its own `<|channel>thought` token or writes "Thinking Process:" as plain text. On the chat endpoint, llama.cpp applies the JSON grammar only *after* reasoning, so the token budget runs out with empty content (measured: only 4/12 valid replies).
   **Fix:** structured replies use the model's chat template (`/apply-template`) plus the raw `/completion` endpoint with `json_schema`, so the grammar applies from the **first token**. The thought-channel token is also banned with `logit_bias`. Result: **16/16 valid**, about 24 tokens instead of about 236, and a 2-argument debate went from 155 s to 27 s.
2. **A `pattern` constraint must exclude `"`.** `[^\n]` lets a raw quote end the JSON string early, which produces invalid JSON. Use `[^"\\\n]`.
3. **Don't trust an empty reply to mean "whitespace loop".** Check `reasoning_content`; that's where the tokens went.

## Experiments to try

- `--sweep 1,2,3,4,5,6` on your own topic, run **3 times each**: is any change consistent?
- **Mixed models:** Qwen as Ada, Gemma as the others (Custom mode). Does the stronger model dominate the conclusion?
- **Personas with values in tension** (e.g. a privacy maximalist vs. a growth hacker): does the conclusion move?
- `--searches 0`: how do arguments change without evidence? Do the agents hallucinate facts?
- **Swap the moderator** model: same transcript, different conclusion?
