# Examples

All examples use LLM Inference Manager's **per-model endpoints** (`http://127.0.0.1:8765/m/<model>/v1`), so every agent is just *a model + a system prompt*. Start the app first (`run.bat`).

| Example | What it shows | Run |
|---|---|---|
| [`two_agents.py`](two_agents.py) | Minimal planner → writer pipeline, plus parallel calls to two models | `uv run python examples/two_agents.py --planner qwen3.5-4b --writer gemma-e2b` |
| [`multi_agent_coding/`](multi_agent_coding/) | **Coding task:** baseline vs. code + review vs. code + review + test execution, scored by hidden tests, with an IBM Carbon–style web UI | see its [README](multi_agent_coding/README.md) |
| ↳ [`01_code_review/`](multi_agent_coding/01_code_review/) | Generator–critic: coder + reviewer with a structured JSON verdict | `uv run python examples/multi_agent_coding/01_code_review/ui.py` |
| ↳ [`02_code_test_exec/`](multi_agent_coding/02_code_test_exec/) | Tool use: tester writes tests, the code is executed, disputes go to an arbiter, agents are scored against ground truth | `uv run python examples/multi_agent_coding/02_code_test_exec/ui.py` |
