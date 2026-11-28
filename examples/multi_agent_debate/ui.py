"""Multi-agent debate - web UI (chat view).

    uv run python examples/multi_agent_debate/ui.py            # opens http://127.0.0.1:8803
    uv run python examples/multi_agent_debate/ui.py --no-browser

LLM Inference Manager must be running (it serves the models).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))  # common.py, ui_kit/

from common import list_models  # noqa: E402
from engine import Config, run  # noqa: E402
from ui_kit.server import create_app, serve  # noqa: E402

PORT = 8803

PRESETS = [
    {"id": "x4", "label": "Parallel · 1 Gemma E2B with 4 slots (~2 GB, fastest)", "mode": "parallel",
     "models": ["gemma-e2b-x4"] * 4, "judge": "gemma-e2b-x4"},
    {"id": "copies", "label": "Parallel · 4 Gemma E2B copies (~7 GB)", "mode": "parallel",
     "models": ["gemma-e2b", "gemma-e2b-2", "gemma-e2b-3", "gemma-e2b-4"], "judge": "gemma-e2b"},
    {"id": "qwen", "label": "Sequential · Qwen3.5-4B, 4 personas", "mode": "sequential",
     "models": ["qwen3.5-4b"] * 4, "judge": "qwen3.5-4b"},
]


def options() -> dict:
    d = asdict(Config())
    return {"defaults": d, "presets": PRESETS}


def runner(config: dict, emit, should_stop) -> None:
    try:
        cfg = Config.from_dict(config)
    except ValueError as e:
        emit("error", message=f"invalid settings: {e}")
        emit("run_done", summary=None)
        return
    run(cfg, emit, should_stop)


app = create_app("Multi-agent debate", HERE, options, runner, list_models)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    serve(app, a.port, open_browser=not a.no_browser)
