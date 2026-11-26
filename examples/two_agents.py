"""Tiny multi-agent example: every agent has its own per-model endpoint.

Each agent only knows its base_url - which model sits behind it is configured in
llamaServe (swap models there, the agent code does not change).

    uv run python examples/two_agents.py --planner gemma-e2b --writer gemma-e2b-2
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

APP = "http://127.0.0.1:8765"


class Agent:
    def __init__(self, name: str, model_id: str, system: str) -> None:
        self.name = name
        self.base_url = f"{APP}/m/{model_id}/v1"  # <- the agent's own endpoint
        self.system = system

    def ask(self, prompt: str, max_tokens: int = 300) -> str:
        r = httpx.post(f"{self.base_url}/chat/completions", timeout=300, json={
            "messages": [{"role": "system", "content": self.system}, {"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.7,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", default="gemma-e2b")
    ap.add_argument("--writer", default="gemma-e2b-2")
    ap.add_argument("--topic", default="why local LLM inference is useful")
    a = ap.parse_args()

    planner = Agent("planner", a.planner, "You plan. Reply with exactly 3 short numbered bullet points.")
    writer = Agent("writer", a.writer, "You write one concise, friendly paragraph.")

    t = time.time()
    plan = planner.ask(f"Plan a short paragraph about: {a.topic}")
    print(f"[planner @ {planner.base_url}]\n{plan}\n")
    text = writer.ask(f"Write the paragraph following this plan:\n{plan}")
    print(f"[writer @ {writer.base_url}]\n{text}\n")
    print(f"sequential pipeline: {time.time() - t:.1f}s")

    # both agents working at the same time on independent tasks
    t = time.time()
    with ThreadPoolExecutor() as ex:
        f1 = ex.submit(planner.ask, "List 3 uses of embeddings.", 120)
        f2 = ex.submit(writer.ask, "Describe a reranker in two sentences.", 120)
        print(f"[parallel] planner: {f1.result()[:120]}...\n[parallel] writer:  {f2.result()[:120]}...")
    print(f"parallel calls: {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
