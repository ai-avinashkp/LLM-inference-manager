"""Exercise 1 web UI.

    uv run python examples/multi_agent_coding/01_code_review/ui.py            # opens http://127.0.0.1:8801
    uv run python examples/multi_agent_coding/01_code_review/ui.py --no-browser

LLM Inference Manager must be running (it serves the models).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "shared"))  # common.py, ui_kit/

from common import list_models  # noqa: E402
from engine import TASKS, Config, run  # noqa: E402
from ui_kit.server import create_app, serve  # noqa: E402

PORT = 8801


def options() -> dict:
    d = Config()
    return {"defaults": {"coder": d.coder, "reviewer": d.reviewer, "rounds": d.rounds, "retries": d.retries},
            "tasks": [{"id": k, "spec": v["spec"], "tests": len(v["tests"])} for k, v in TASKS.items()]}


def runner(config: dict, emit, should_stop) -> None:
    run(Config.from_dict(config), emit, should_stop)


app = create_app("Exercise 1 · Code with review", HERE, options, runner, list_models)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    serve(app, a.port, open_browser=not a.no_browser)
