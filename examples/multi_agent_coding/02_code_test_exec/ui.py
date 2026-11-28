"""Exercise 2 web UI.

    uv run python examples/multi_agent_coding/02_code_test_exec/ui.py            # opens http://127.0.0.1:8802
    uv run python examples/multi_agent_coding/02_code_test_exec/ui.py --no-browser

LLM Inference Manager must be running (it serves the models).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "shared"))  # common.py, ui_kit/

from common import list_models  # noqa: E402
from engine import TASKS, Config, run  # noqa: E402
from ui_kit.server import create_app, serve  # noqa: E402

PORT = 8802


def options() -> dict:
    d = asdict(Config())
    d.pop("tasks")
    return {"defaults": d,
            "tasks": [{"id": k, "spec": v["spec"], "tests": len(v["tests"])} for k, v in TASKS.items()]}


def runner(config: dict, emit, should_stop) -> None:
    run(Config.from_dict(config), emit, should_stop)


app = create_app("Exercise 2 · Code + test execution", HERE, options, runner, list_models)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    serve(app, a.port, open_browser=not a.no_browser)
