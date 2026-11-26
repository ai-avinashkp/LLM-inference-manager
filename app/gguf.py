"""Minimal GGUF header reader + model-folder scanner.

Only the metadata key/value section is read (tensor data is never touched),
so scanning multi-GB files is fast.
"""

from __future__ import annotations

import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_STRING, _ARRAY = 8, 9
_MAX_ARRAY_KEEP = 64  # longer arrays (tokenizer vocab...) are skipped

# llama_ftype -> quant label
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0", 38: "MXFP4",
}
_QUANT_RE = re.compile(r"(UD-)?(I?Q\d(?:_[0-9A-Z]+)*|BF16|F16|F32|MXFP4)", re.I)
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
EMBED_ARCHES = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3",
                "t5encoder", "modern-bert", "neo-bert", "eurobert"}


def _read_str(f: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _skip_or_read(f: BinaryIO, vtype: int) -> Any:
    if vtype in _SCALARS:
        fmt = _SCALARS[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == _STRING:
        return _read_str(f)
    if vtype == _ARRAY:
        (etype,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if etype in _SCALARS and count > _MAX_ARRAY_KEEP:
            f.seek(struct.calcsize(_SCALARS[etype]) * count, 1)
            return f"<array {count}>"
        if etype == _STRING and count > _MAX_ARRAY_KEEP:
            for _ in range(count):
                (n,) = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
            return f"<array {count}>"
        return [_skip_or_read(f, etype) for _ in range(count)]
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_metadata(path: str | Path) -> dict[str, Any]:
    with open(path, "rb", buffering=1 << 16) as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        (version,) = struct.unpack("<I", f.read(4))
        if version == 1:
            _tensors, n_kv = struct.unpack("<II", f.read(8))
        else:
            _tensors, n_kv = struct.unpack("<QQ", f.read(16))
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            meta[key] = _skip_or_read(f, vtype)
        return meta


@dataclass
class ModelFile:
    path: str
    name: str
    size_bytes: int
    kind: str  # llm | embedding | rerank | vlm | mmproj
    arch: str = ""
    quant: str = ""
    n_layers: int = 0
    ctx_train: int = 0
    n_embd: int = 0
    n_head_kv: int = 0
    head_dim_k: int = 0
    head_dim_v: int = 0
    attn_layers: int = 0  # layers that own a KV cache (hybrid models have fewer)
    n_vocab: int = 0
    params_label: str = ""
    shards: int = 1
    mmproj: list[str] = field(default_factory=list)  # candidate projector files
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _guess_quant(meta: dict, filename: str) -> str:
    # prefer the last quant-looking token in the filename (e.g. "...-UD-Q6_K_XL")
    hits = _QUANT_RE.findall(_SHARD_RE.sub("", filename).removesuffix(".gguf"))
    if hits:
        prefix, q = hits[-1]
        return (prefix + q).upper()
    ft = meta.get("general.file_type")
    return FILE_TYPES.get(ft, "") if isinstance(ft, int) else ""


def describe(path: Path, total_size: int | None = None, shards: int = 1) -> ModelFile:
    size = total_size if total_size is not None else path.stat().st_size
    mf = ModelFile(path=str(path), name=path.stem, size_bytes=size, kind="llm", shards=shards)
    lower = path.name.lower()
    try:
        meta = read_metadata(path)
    except Exception as e:  # corrupt / partial download
        mf.error = str(e)
        mf.kind = "mmproj" if lower.startswith("mmproj") else "llm"
        return mf

    arch = str(meta.get("general.architecture", ""))
    mf.arch = arch
    mf.name = str(meta.get("general.name") or path.stem)
    mf.quant = _guess_quant(meta, path.name)
    mf.params_label = str(meta.get("general.size_label", ""))
    g = lambda k, d=0: meta.get(f"{arch}.{k}", d)  # noqa: E731
    mf.n_layers = int(g("block_count") or 0)
    mf.ctx_train = int(g("context_length") or 0)
    mf.n_embd = int(g("embedding_length") or 0)
    n_head = g("attention.head_count") or 0
    n_head_kv = g("attention.head_count_kv") or n_head
    if isinstance(n_head, list):
        n_head = max(n_head) if n_head else 0
    if isinstance(n_head_kv, list):  # per-layer list: 0 => no attention in that layer
        nonzero = [x for x in n_head_kv if x]
        mf.attn_layers = len(nonzero)
        n_head_kv = max(nonzero) if nonzero else 0
    mf.n_head_kv = int(n_head_kv or 0)
    head_dim = (mf.n_embd // n_head) if n_head else 0
    mf.head_dim_k = int(g("attention.key_length") or head_dim)
    mf.head_dim_v = int(g("attention.value_length") or head_dim)
    vocab = g("vocab_size") or meta.get("tokenizer.ggml.tokens")
    if isinstance(vocab, str) and vocab.startswith("<array "):
        vocab = int(vocab[7:-1])
    elif isinstance(vocab, list):
        vocab = len(vocab)
    mf.n_vocab = int(vocab or 0)
    if not mf.attn_layers:
        interval = g("full_attention_interval") or 0
        mf.attn_layers = mf.n_layers // interval if interval else mf.n_layers

    if arch == "clip" or lower.startswith("mmproj") or meta.get("general.type") == "mmproj":
        mf.kind = "mmproj"
    elif "rerank" in lower or "rerank" in mf.name.lower():
        mf.kind = "rerank"
    elif (arch in EMBED_ARCHES or "embed" in lower or "embed" in mf.name.lower()
          or f"{arch}.pooling_type" in meta and arch not in ("qwen2", "llama")):
        mf.kind = "embedding"
    return mf


_cache: dict[tuple[str, float, int], ModelFile] = {}


def scan(dirs: list[str], max_depth: int = 4) -> list[ModelFile]:
    """Find GGUF models; group shards, attach mmproj files found in the same folder."""
    files: list[Path] = []
    for d in dirs:
        base = Path(d)
        if not base.is_dir():
            continue
        for p in base.rglob("*.gguf"):
            try:
                if len(p.relative_to(base).parts) <= max_depth and p.is_file():
                    files.append(p)
            except OSError:
                continue

    results: list[ModelFile] = []
    by_folder_mmproj: dict[Path, list[str]] = {}
    seen: set[str] = set()
    for p in sorted(set(files)):
        shard = _SHARD_RE.search(p.name)
        size, shards = None, 1
        if shard:
            if shard.group(1) != "00001":
                continue
            shards = int(shard.group(2))
            siblings = list(p.parent.glob(_SHARD_RE.sub("", p.name) + "-*-of-*.gguf"))
            size = sum(s.stat().st_size for s in siblings)
        st = p.stat()
        key = (str(p), st.st_mtime, size or st.st_size)
        mf = _cache.get(key) or describe(p, size, shards)
        _cache[key] = mf
        if str(p) in seen:
            continue
        seen.add(str(p))
        if mf.kind == "mmproj":
            by_folder_mmproj.setdefault(p.parent, []).append(str(p))
        results.append(mf)

    for mf in results:
        if mf.kind == "mmproj":
            continue
        cands = by_folder_mmproj.get(Path(mf.path).parent, [])
        # only pair when the folder clearly belongs to this model (1 model or name match)
        stem = Path(mf.path).stem.lower().split("-")[0]
        mf.mmproj = [c for c in cands if len(cands) == 1 or stem in Path(c).name.lower()] or cands
        if mf.mmproj and mf.kind == "llm":
            mf.kind = "vlm"
    return results


# ---------------------------------------------------------------- memory estimate

_KV_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32,
             "q4_1": 20 / 32, "iq4_nl": 18 / 32, "q5_0": 22 / 32, "q5_1": 24 / 32}
CUDA_OVERHEAD_MB = 350  # per process: CUDA context + misc buffers (measured on Windows)


def estimate_vram_mb(mf: ModelFile | None, args: dict[str, Any], mmproj_bytes: int = 0) -> dict:
    """Rough VRAM need for a model with given llama-server args. Returns MB numbers."""
    if mf is None or mf.error:
        return {"ok": False, "reason": "unknown model"}

    def _int(v, default):
        try:
            return int(str(v).strip())
        except (TypeError, ValueError):
            return default

    ngl_raw = str(args.get("n-gpu-layers", "auto")).lower()
    if ngl_raw in ("auto", "all", "-1", ""):
        frac = 1.0
    else:
        frac = min(1.0, max(0.0, _int(ngl_raw, 999) / max(1, mf.n_layers + 1)))
    if frac == 0:
        return {"ok": True, "total": 0, "weights": 0, "kv": 0, "overhead": 0, "ctx": 0, "cpu_only": True}

    ctx = _int(args.get("ctx-size", 0), 0) or mf.ctx_train or 4096
    bk = _KV_BYTES.get(str(args.get("cache-type-k", "f16")).lower(), 2.0)
    bv = _KV_BYTES.get(str(args.get("cache-type-v", "f16")).lower(), 2.0)
    kv = 0.0
    if mf.kind in ("llm", "vlm", "rerank", "embedding") and mf.attn_layers and mf.n_head_kv:
        kv = mf.attn_layers * ctx * mf.n_head_kv * (mf.head_dim_k * bk + mf.head_dim_v * bv)
    weights = mf.size_bytes * frac + (mmproj_bytes if str(args.get("mmproj-offload", "true")).lower() != "false" else 0)
    ub = _int(args.get("ubatch-size", 512), 512)
    if mf.kind in ("embedding", "rerank"):
        # Embedding/rerank servers output every token of a ubatch; llama.cpp sizes that buffer
        # by the vocabulary: ~ubatch x n_vocab x 4 bytes (measured on Qwen3 0.6B: 2189 MB total
        # at -ub 2048 vs 1291 MB at -ub 512).
        compute = max(150e6, ub * (mf.n_vocab or 32000) * 4 - 200e6)
    else:
        compute = max(150e6, mf.n_embd * ub * 4 * 12 + (ctx * ub * 4 if kv else 0) * 0.25)
    mb = lambda b: round(b / 2**20)  # noqa: E731
    total = mb(weights) + mb(kv * frac) + mb(compute) + CUDA_OVERHEAD_MB
    return {"ok": True, "total": total, "weights": mb(weights), "kv": mb(kv * frac),
            "compute": mb(compute), "overhead": CUDA_OVERHEAD_MB, "ctx": ctx, "gpu_fraction": round(frac, 2)}
