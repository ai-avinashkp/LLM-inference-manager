<div align="center">

# LLM Inference Manager

**llamaServe: a desktop control panel for serving local GGUF models with llama.cpp through one OpenAI-compatible API**

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![llama.cpp](https://img.shields.io/badge/llama.cpp-router%20mode-black)
![OpenAI compatible](https://img.shields.io/badge/API-OpenAI%20compatible-412991?logo=openai&logoColor=white)
![GGUF](https://img.shields.io/badge/models-GGUF-orange)
![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6?logo=windows&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white)
![uv](https://img.shields.io/badge/packaged%20with-uv-DE5FE9)
![UI](https://img.shields.io/badge/UI-pywebview%20%2B%20Alpine.js-5b8ff0)

</div>

---

## What is it for?

Running local models with `llama-server` normally means typing long commands in a terminal, keeping a separate port for each model, and guessing whether the next model will still fit in VRAM.

**LLM Inference Manager** replaces that with a desktop app. You pick a `.gguf` file, choose a model type and preset from dropdowns, check the generated command and the VRAM estimate, and click **Load**. Every model you load is served behind **one OpenAI-compatible endpoint**:

```
http://127.0.0.1:9931/v1   →   model="qwen3.5-4b"     /v1/chat/completions
                               model="qwen3-embed"    /v1/embeddings
                               model="qwen3-rerank"   /v1/rerank
```

Every model **also gets its own endpoint**, so each agent in a multi-agent system can have its own `base_url`:

```
http://127.0.0.1:8765/m/planner/v1    →  e.g. Qwen3.5-4B
http://127.0.0.1:8765/m/writer/v1     →  e.g. Gemma 4 E2B
```

Several models can run at the same time: two LLMs, an LLM plus an embedder plus a reranker for RAG, a vision model, and so on. Any OpenAI SDK, LangChain, LlamaIndex or Open WebUI client works by pointing at one of those URLs.

## Description

The app is a thin management layer over the **router mode** built into llama.cpp's `llama-server`. llama.cpp does the heavy lifting: one isolated process per model, request routing by the `model` field, and LRU unloading. The app adds:

| | |
|---|---|
| **Model library** | Scans your folders for GGUF files and reads each file's header (architecture, parameter count, quantization, layers, trained context, vocabulary). Embedding, reranker, VLM and `mmproj` files are detected automatically; projector files are paired with their vision models. |
| **Model editor** | Type and preset dropdowns. The form fields come from the installed `llama-server --help`, so new flags appear automatically and removed ones disappear. A **live command preview** shows the standalone command and the generated router preset. |
| **Per-model endpoints** | `/m/<model>/v1/...` gives every model a fixed OpenAI-compatible base URL. The model is set by the URL (no `"model"` field needed), and streaming is passed through. Ideal for multi-agent setups. |
| **VRAM estimate** | Computed from the GGUF tensor index and attention layout: weights llama.cpp keeps on the CPU (e.g. Gemma per-layer embeddings), sliding-window and shared KV caches, hybrid/recurrent layers, and vocabulary-sized buffers for embedding models. Within ±20 MB of measured usage on Qwen3, Qwen3.5 and Gemma 4. |
| **Safe loading** | Models load **one at a time** through a queue. Real free VRAM (minus a reserve) is checked before each load, so a model that won't fit is blocked instead of silently spilling into system RAM. Stuck loads time out. |
| **Graceful lifecycle** | Stop and Restart unload models cleanly before stopping the router. The router and its model processes are tied to the app with a Windows Job Object, so nothing is left running even if the app crashes. A router left over from an earlier session is detected and cleaned up. |
| **Confirmation dialogs** | Every change (save, delete, unload, stop, settings) shows a before → after table, its effects (a reload, a needed restart, VRAM pressure, a rename breaking clients) and its risk level. |
| **Dashboard and logs** | Per-model status, load/unload/test buttons, GPU and RAM meters, copy-ready Python snippets, and live logs split per model. |
| **Desktop or browser** | Opens in a native window through pywebview (Edge WebView2) or in any browser. Runs offline: no CDN, no telemetry. |

### Screenshots

| Dashboard | Model editor |
|---|---|
| ![Dashboard](docs/dashboard.png) | ![Model editor](docs/model-editor.png) |

<details>
<summary>Model library</summary>

![Library](docs/library.png)
</details>

### Architecture

```
            agent A ──► :8765/m/planner/v1 ─┐      ┌── shared endpoint :9931/v1 ◄── any OpenAI client
            agent B ──► :8765/m/writer/v1  ─┤      │       ("model" field picks the model)
┌──────────── LLM Inference Manager (FastAPI :8765 + pywebview) ────────────┐
│ Per-model gateway · Library · Editor · Load queue · VRAM check · Logs     │
└───────┬───────────────────────────────────────────────────────────────────┘
        │ writes data/models.ini · starts/stops the router · load/unload · forwards /m/* calls
        ▼
 llama-server --models-preset models.ini   (router :9931)
        ├── llama-server  planner  (Qwen3.5-4B)    → chat / completions
        ├── llama-server  writer   (Gemma 4 E2B)   → chat / completions
        ├── llama-server  qwen3-embed              → embeddings
        └── llama-server  qwen3-rerank             → rerank
```

## Installation and setup

### Prerequisites

| Requirement | Notes |
|---|---|
| **Windows 10 / 11** | Uses Edge WebView2 (preinstalled on Windows 11) and Windows Job Objects. The FastAPI backend also runs elsewhere in `--browser` mode. |
| **[uv](https://docs.astral.sh/uv/getting-started/installation/)** | Python package and project manager. It also installs Python 3.12 if needed. |
| **llama.cpp** with router mode | A recent [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) (CUDA build for NVIDIA GPUs). `llama-server --help` must list `--models-preset`. |
| **NVIDIA GPU** (optional) | VRAM monitoring uses `nvidia-smi`. CPU-only models work too. |
| **GGUF models** | For example from [Hugging Face](https://huggingface.co/models?library=gguf). |

### 1. Install llama.cpp

Download a Windows release zip, for example `llama-*-bin-win-cuda-*-x64.zip`, and extract it, e.g. to `C:\llama-cpp`. Check that router mode is available:

```powershell
C:\llama-cpp\llama-server.exe --help | findstr models-preset
```

The app finds `llama-server` automatically if it's on `PATH` or in `C:\llama-cpp`. Otherwise, set the path in **Settings**.

### 2. Get the app

```powershell
git clone https://github.com/ai-avinashkp/LLM-inference-manager.git
cd LLM-inference-manager
uv sync
```

### 3. Run

| Command | What it does |
|---|---|
| `run.bat` | Desktop window; the console stays open for diagnostics |
| `llamaServe.vbs` | Desktop window, no console (double-click) |
| `run.bat --browser` | Opens in your default browser |
| `run.bat --headless` | Server only; UI at http://127.0.0.1:8765 |
| `uv run llamaserve` | Same as `run.bat` (installed script entry point) |

### Portable build (no uv or Python needed on the target)

```powershell
uv run python tools/build_portable.py --out C:/portables/LLM-Inference-Manager --llama-cpp C:/llama-cpp --with-profiles
```

This creates a self-contained folder (~260 MB) with its own Python 3.12 and dependencies, the app, an optional copy of llama.cpp, and settings that use folder-relative paths. Start it with `LLM Inference Manager.vbs` (no console) or `run.bat`. Add `--force` to rebuild; your portable settings and profiles are kept. The first launch can take 30–40 s while Windows Defender scans the new files.

### 4. First-time setup in the UI

1. **Settings**: check the `llama-server.exe` path and add your model folders, one per line. Folders are scanned recursively.
2. **Library**: click **Create model** next to a GGUF file. The type, a sensible ID and default flags are filled in for you.
3. **Editor**: pick a preset (e.g. *Balanced GPU · 8K context*, *Reasoning off*, *Embedding · last-token pooling*), adjust any field, check the command preview and the VRAM estimate, then **Save & apply**.
4. **Dashboard**: click **Load**, then **Test**. Copy the Python snippet into your code.

## Usage from code

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9931/v1", api_key="not-needed")

# chat / completion
reply = client.chat.completions.create(
    model="qwen3.5-4b",
    messages=[{"role": "user", "content": "Explain KV cache in one sentence."}],
)
print(reply.choices[0].message.content)

# embeddings
vec = client.embeddings.create(model="qwen3-embed", input=["hello world"]).data[0].embedding
```

```python
import httpx

# reranking (llama.cpp endpoint)
r = httpx.post("http://127.0.0.1:9931/v1/rerank", json={
    "model": "qwen3-rerank",
    "query": "What is a cat?",
    "documents": ["A cat is a small feline.", "Paris is in France."],
})
print(r.json()["results"])
```

### One endpoint per model (multi-agent)

```python
from openai import OpenAI

planner = OpenAI(base_url="http://127.0.0.1:8765/m/qwen3.5-4b/v1", api_key="x")
writer  = OpenAI(base_url="http://127.0.0.1:8765/m/gemma-e2b/v1",  api_key="x")

# the URL picks the model; the "model" argument is required by the SDK but ignored
plan = planner.chat.completions.create(model="-", messages=[{"role": "user", "content": "Plan 3 points on RAG"}])
text = writer.chat.completions.create(model="-", messages=[{"role": "user", "content": plan.choices[0].message.content}])
```

Name models by role (`planner`, `coder`, `critic`...) in the editor, and use **Duplicate** to give one GGUF file several roles with different settings. Swapping the model behind a role never changes agent code. A runnable two-agent demo is in [`examples/two_agents.py`](examples/two_agents.py):

```powershell
uv run python examples/two_agents.py --planner qwen3.5-4b --writer gemma-e2b
```

Requests to different models run in parallel, since each model is its own process; they share the GPU's compute. With **auto-load** on, a request that names an unloaded model loads it first. The llama.cpp web chat UI is available at `http://127.0.0.1:9931`.

## Multi-agent examples

[`examples/multi_agent_coding/`](examples/multi_agent_coding/) is a hands-on comparison of agent patterns on one coding problem set: 5 spec-heavy Python tasks, graded by 40 hidden tests no agent sees. Each exercise has a CLI and an IBM Carbon–style web UI with a live agent timeline.

| Exercise | Pattern |
|---|---|
| [`01_code_review/`](examples/multi_agent_coding/01_code_review/) | **Baseline** (coder alone) vs. **generator–critic** (coder + reviewer with a structured JSON verdict) |
| [`02_code_test_exec/`](examples/multi_agent_coding/02_code_test_exec/) | **Tool use**: tester writes tests, the code is **executed**, the coder fixes or disputes, an arbiter rules; agents are scored against a reference |

Results on an 8 GB GPU (hidden tests passed):

| Coder | Baseline | + Review | + Tests & fix |
|---|---|---|---|
| Gemma 4 E2B (~2B effective) | 70% | **98%** | 82–90% |
| Qwen3.5-4B (4B) | 80% | 95% | – |

[`examples/multi_agent_debate/`](examples/multi_agent_debate/) has **4 characters debate a topic**. Each researches on its own (Wikipedia), and they argue under enforced constraints: an argument limit, an @mention of the addressee via a grammar pattern, citations, and a word limit. A neutral moderator writes the conclusion. It runs as 1 Gemma E2B with 4 parallel slots (2 GB, 347 tok/s for 4 agents, versus 7 GB and 138 tok/s for 4 separate copies) or as sequential Qwen personas, with a chat UI. Sweeping the argument limit from 1 to 4 left the conclusion unchanged; more arguments added evidence and surfaced more disagreements.

A second agent adds 15–28 points, and review closes most of the gap between a ~2B and a 4B coder. Test execution adds proof (it caught an infinite loop), but a small tester's wrong tests become the new bottleneck. The details, caveats and observed LLM limitations are in the [example README](examples/multi_agent_coding/README.md).

## Configuration

All settings can be edited in the UI and are saved to `data/settings.json`.

| Setting | Default | Description |
|---|---|---|
| Router host / port | `127.0.0.1:9931` | The OpenAI-compatible endpoint. `0.0.0.0` exposes it to your network; set an API key in that case. |
| API key | none | Clients send `Authorization: Bearer <key>`. |
| Max loaded models | 4 | The least recently used model is unloaded when the limit is reached. |
| Auto-load | on | A request that names an unloaded model loads it. |
| Unload idle after | off | Puts idle models to sleep after N seconds. |
| VRAM reserve | 400 MB | Loads that would cut into this reserve are blocked. |
| Load timeout | 300 s | Loads still running after this are cancelled. |
| Stop timeout | 15 s | How long Stop waits for models to unload before killing them. |
| Start / stop router with the app | on / on | Router lifecycle follows the app (crash-safe). |

### Data files (`data/`, not committed)

| File | Purpose |
|---|---|
| `profiles.json` | Your models and their flags (source of truth) |
| `settings.json` | App and router settings |
| `models.ini` | Generated router preset (do not edit by hand) |
| `router.log` | Router and model output from the current session |
| `catalog_cache.json` | Parsed `llama-server --help`, refreshed when the binary changes |

## Project structure

```
app/
├── __main__.py   launcher: pywebview window / browser / headless
├── main.py       FastAPI routes (profiles, preview, router, models, logs)
├── gateway.py    per-model endpoints /m/<model>/v1/* (proxy with model injection, SSE passthrough)
├── router.py     router process: start, graceful stop, Job Object, orphan cleanup, log capture
├── loader.py     sequential load queue with VRAM checks and timeouts
├── profiles.py   model profiles → router preset INI and command preview
├── catalog.py    parses `llama-server --help` into a flag catalog
├── gguf.py       GGUF header reader, folder scanner, VRAM estimator
├── presets.py    model types, form fields and one-click presets
├── gpu.py        nvidia-smi / RAM stats
├── config.py     paths and settings
└── static/       UI (Alpine.js, vendored, no build step)
tools/
└── build_portable.py      self-contained Windows folder (bundled Python + optional llama.cpp)
examples/
├── two_agents.py          two agents, each on its own per-model endpoint
├── shared/                agent helper (strict JSON, retries, test runners), web search, Carbon-style UI kit
├── multi_agent_coding/    baseline vs. review vs. review + test execution (CLI + web UI)
│   ├── 01_code_review/
│   └── 02_code_test_exec/
└── multi_agent_debate/    4 characters research, argue under constraints, moderator concludes (chat UI)
```

## Tips for 8 GB GPUs

Measured VRAM per model on an RTX 3070 Ti Laptop (8 GB), llama.cpp b9754, all layers on GPU. The app's estimate is shown next to each:

| Model | Settings | Measured | Estimate |
|---|---|---|---|
| Gemma 4 E2B Q4_0 | ctx 8K, 1 slot | 1785 MB | 1785 MB |
| Qwen3.5-4B UD-Q6_K_XL | ctx 8K, 1 slot | 4491 MB | 4485 MB |
| Qwen3-Embedding-0.6B Q8_0 | ctx 2K, ubatch 512 / 2048 | 1291 / 2189 MB | 1300 / 2189 MB |
| Qwen3-Reranker-0.6B Q8_0 | ctx 4K, ubatch 4096 | 3617 MB | 3598 MB |

Example combinations that fit in 8 GB with the 400 MB reserve: **Qwen3.5-4B + Gemma E2B** (6.3 GB), **2 × Gemma E2B + embedder** (5.8 GB), **Qwen3.5-4B + embedder at ubatch 512** (5.8 GB).

- **For embedding and rerank models, VRAM is mostly batch size.** llama.cpp outputs every token of a ubatch, sized by the vocabulary. For Qwen3 0.6B that's about 0.6 MB per ubatch token: ~1.3 GB at `-ub 512`, ~2.2 GB at 2048 and ~3.6 GB at 4096. Use the smallest ubatch that holds your longest input; the *low VRAM* preset uses 512.
- On Windows, overfilled VRAM silently spills into system RAM and generation becomes many times slower. To get a clear error instead, set **NVIDIA Control Panel → Manage 3D settings → CUDA – Sysmem Fallback Policy → Prefer No Sysmem Fallback**.
- Laptop GPUs throttle hard on battery or in power-saving modes. Plug in and use a performance power mode.
- Requests from clients that name an unloaded model go straight to the router and bypass the load queue. When VRAM is tight, load models from the UI first.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Port 9931 is already in use" | Another server is using the port. Stop it, or change the router port in Settings. |
| A model shows `failed (exit N)` | Open **Logs** for that model. Common causes are a wrong path, too large a context for VRAM, or an unsupported architecture in your llama.cpp build. |
| A flag in the form shows "not found in this build" | Your llama.cpp build is older or newer than the preset expects. The catalog always follows the installed binary. |
| Blank desktop window | Install the [WebView2 runtime](https://developer.microsoft.com/microsoft-edge/webview2/), or use `run.bat --browser`. |

## Acknowledgements

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp), [FastAPI](https://fastapi.tiangolo.com/), [pywebview](https://pywebview.flowrl.com/) and [Alpine.js](https://alpinejs.dev/).
