"""Model types (what kind of server) and argument presets (one-click setting bundles)."""

from __future__ import annotations

import psutil

PHYSICAL_CORES = psutil.cpu_count(logical=False) or 4

# Form fields shown for each model type (any other flag can still be added).
COMMON_FIELDS: dict[str, list[str]] = {
    "llm": ["ctx-size", "n-gpu-layers", "flash-attn", "parallel", "cache-type-k", "cache-type-v",
            "reasoning", "reasoning-budget", "temperature", "top-p", "top-k", "min-p",
            "repeat-penalty", "threads", "batch-size", "ubatch-size", "jinja"],
    "vlm": ["ctx-size", "n-gpu-layers", "flash-attn", "parallel", "mmproj-offload",
            "image-max-tokens", "cache-type-k", "cache-type-v", "reasoning", "temperature",
            "top-p", "top-k", "min-p", "threads", "batch-size", "ubatch-size"],
    "embedding": ["ctx-size", "n-gpu-layers", "pooling", "embd-normalize", "batch-size",
                  "ubatch-size", "parallel", "threads", "flash-attn"],
    "rerank": ["ctx-size", "n-gpu-layers", "batch-size", "ubatch-size", "parallel", "threads",
               "flash-attn"],
}

MODEL_TYPES = {
    "llm": {"label": "LLM (chat / completion)",
            "endpoints": ["/v1/chat/completions", "/v1/completions"],
            "defaults": {"ctx-size": 8192, "n-gpu-layers": "all", "flash-attn": "auto"}},
    "vlm": {"label": "VLM (vision + text)",
            "endpoints": ["/v1/chat/completions"],
            "defaults": {"ctx-size": 8192, "n-gpu-layers": "all", "flash-attn": "auto"}},
    "embedding": {"label": "Embedding (encoder)",
                  "endpoints": ["/v1/embeddings"],
                  "defaults": {"embeddings": True, "ctx-size": 2048, "n-gpu-layers": "all",
                               "batch-size": 2048, "ubatch-size": 2048, "parallel": 2}},
    "rerank": {"label": "Reranker",
               "endpoints": ["/v1/rerank"],
               "defaults": {"reranking": True, "ctx-size": 4096, "n-gpu-layers": "all",
                            "batch-size": 2048, "ubatch-size": 2048, "parallel": 2}},
}

# Flags forced by the type (not editable in the form, always written).
TYPE_LOCKED = {"embedding": {"embeddings": True}, "rerank": {"reranking": True}}

PRESETS: list[dict] = [
    {"id": "balanced", "label": "Balanced GPU · 8K context", "types": ["llm", "vlm"],
     "desc": "All layers on GPU, 8K context, flash-attention auto. Good default for 3-8B models on 8 GB.",
     "args": {"ctx-size": 8192, "n-gpu-layers": "all", "flash-attn": "auto"}},
    {"id": "single-user", "label": "Single user · 1 slot", "types": ["llm", "vlm"],
     "desc": "One parallel slot: the whole context goes to one conversation and memory use is lowest.",
     "args": {"parallel": 1}},
    {"id": "long-ctx", "label": "Long context · 32K, q8 KV cache", "types": ["llm", "vlm"],
     "desc": "32K context with 8-bit KV cache (half the KV memory of f16). Needs flash-attention.",
     "args": {"ctx-size": 32768, "flash-attn": "on", "cache-type-k": "q8_0", "cache-type-v": "q8_0"}},
    {"id": "low-vram", "label": "Low VRAM · share GPU with other models", "types": ["llm", "vlm"],
     "desc": "4K context, q8 KV cache, 1 slot. Use when several models must fit in 8 GB together.",
     "args": {"ctx-size": 4096, "parallel": 1, "flash-attn": "on", "cache-type-k": "q8_0",
              "cache-type-v": "q8_0"}},
    {"id": "partial", "label": "Partial offload · 20 GPU layers", "types": ["llm", "vlm"],
     "desc": "Model too big for VRAM: put 20 layers on GPU, rest on CPU. Tune the number for your model.",
     "args": {"n-gpu-layers": 20, "threads": PHYSICAL_CORES}},
    {"id": "cpu", "label": "CPU only", "types": ["llm", "vlm", "embedding", "rerank"],
     "desc": f"No GPU. Uses {PHYSICAL_CORES} threads (physical cores).",
     "args": {"n-gpu-layers": 0, "threads": PHYSICAL_CORES}},
    {"id": "no-think", "label": "Reasoning off · fast answers", "types": ["llm", "vlm"],
     "desc": "Disable thinking for reasoning models (Qwen3/3.5, DeepSeek-R1 style).",
     "args": {"reasoning": "off"}},
    {"id": "think-budget", "label": "Reasoning budget · 1024 tokens", "types": ["llm", "vlm"],
     "desc": "Keep thinking on but cap it at 1024 tokens.",
     "args": {"reasoning": "on", "reasoning-budget": 1024}},
    {"id": "precise", "label": "Sampling · precise (coding / RAG)", "types": ["llm", "vlm"],
     "desc": "Low temperature for factual or code answers.",
     "args": {"temperature": 0.2, "top-p": 0.9, "top-k": 20, "min-p": 0.05}},
    {"id": "creative", "label": "Sampling · creative", "types": ["llm", "vlm"],
     "desc": "Higher temperature for writing and brainstorming.",
     "args": {"temperature": 1.0, "top-p": 0.95, "top-k": 64, "min-p": 0.02}},
    {"id": "emb-last", "label": "Embedding · last-token pooling (Qwen3, GTE-Qwen)", "types": ["embedding"],
     "desc": "Pooling for decoder-based embedding models such as Qwen3-Embedding.",
     "args": {"pooling": "last"}},
    {"id": "emb-mean", "label": "Embedding · mean pooling (nomic, e5, MiniLM)", "types": ["embedding"],
     "desc": "Average of token vectors. Most sentence-transformer style models.",
     "args": {"pooling": "mean"}},
    {"id": "emb-cls", "label": "Embedding · CLS pooling (bge)", "types": ["embedding"],
     "desc": "Uses the [CLS] token, e.g. bge-base / bge-large.",
     "args": {"pooling": "cls"}},
    {"id": "emb-small", "label": "Embedding/rerank · low VRAM (inputs ≤ 512 tokens)", "types": ["embedding", "rerank"],
     "desc": "ubatch 512: VRAM grows ~0.6 MB per ubatch token on Qwen3-size vocabularies, so this saves ~0.9 GB "
             "vs 2048. Each input (rerank: query + document) must fit in 512 tokens.",
     "args": {"ctx-size": 2048, "batch-size": 512, "ubatch-size": 512}},
    {"id": "emb-batch", "label": "Embedding/rerank · long inputs 8K (VRAM heavy)", "types": ["embedding", "rerank"],
     "desc": "Inputs up to 8K tokens. VRAM grows with ubatch x vocabulary: ~5 GB for a Qwen3 0.6B model. Check the estimate.",
     "args": {"ctx-size": 8192, "batch-size": 8192, "ubatch-size": 8192}},
]
