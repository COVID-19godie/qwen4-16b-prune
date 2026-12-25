"""Run Qwen4-35B-A3B-32e-MLX-4bit on 16GB Mac mini using read-only os.pread() PLE lookup.

Keeps all 384 ngram_embedding shard tensors (11.53 GB) on SSD (0 bytes written)
and keeps only ~6.75 GB of backbone + 32 mxfp8 experts + vision tower in memory.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from bisect import bisect_right
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm import generate
from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding
from mlx_vlm.models.qwen4_moe import Model as Qwen4MoeModel, ModelConfig as Qwen4MoeConfig
from mlx_vlm.utils import load_config, load_processor

DEFAULT_MODEL_DIR = Path("/Users/zmg/models/Qwen4-35B-A3B-128e-MLX-4bit")
PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."

DTYPE_BYTES = {
    "U8": 1, "I8": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8,
}
MLX_DTYPES = {
    "U8": mx.uint8, "U32": mx.uint32, "F16": mx.float16, "BF16": mx.bfloat16, "F32": mx.float32,
}


class PreadShardTable:
    """Pure read-only os.pread() lookup for a 4-bit quantized ShardedEmbedding."""

    def __init__(self, model_dir: Path, num_shards: int = 128):
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.wm: dict[str, str] = idx["weight_map"]
        self.fds: dict[str, int] = {}
        self.meta: dict[str, tuple[str, int, str, list[int], int]] = {}
        self.cache: dict[tuple[int, int], mx.array] = {}
        self.max_cache = 8192

        shard_headers: dict[str, tuple[int, dict]] = {}
        for s_idx in range(num_shards):
            for suf in ("weight", "scales", "biases"):
                k = f"{PREFIX}{s_idx}.{suf}"
                if k not in self.wm:
                    continue
                shard_file = self.wm[k]
                if shard_file not in shard_headers:
                    full_p = str(model_dir / shard_file)
                    fd = os.open(full_p, os.O_RDONLY)
                    self.fds[shard_file] = fd
                    hl = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                    h = json.loads(os.pread(fd, hl, 8).decode("utf-8"))
                    shard_headers[shard_file] = (8 + hl, h)
                data_start, h = shard_headers[shard_file]
                info = h[k]
                shape = info["shape"]
                dtype = info["dtype"]
                row_bytes = shape[1] * DTYPE_BYTES[dtype]
                abs_off = data_start + info["data_offsets"][0]
                self.meta[k] = (shard_file, abs_off, dtype, shape, row_bytes)

    def _read_rows(self, key: str, row_ids: list[int]) -> mx.array:
        shard_file, abs_off, dtype, shape, row_bytes = self.meta[key]
        fd = self.fds[shard_file]
        chunks = []
        for rid in row_ids:
            buf = os.pread(fd, row_bytes, abs_off + rid * row_bytes)
            chunks.append(buf)
        raw = b"".join(chunks)
        np_dt = {"U8": np.uint8, "U32": np.uint32, "F16": np.float16, "BF16": np.uint16, "F32": np.float32}[dtype]
        arr = mx.array(np.frombuffer(raw, dtype=np_dt))
        if dtype == "BF16":
            arr = arr.view(mx.bfloat16)
        return arr.reshape(len(row_ids), shape[1])

    def lookup(self, shard_idx: int, local_ids: list[int], group_size: int = 64, bits: int = 4) -> mx.array:
        w = self._read_rows(f"{PREFIX}{shard_idx}.weight", local_ids)
        s = self._read_rows(f"{PREFIX}{shard_idx}.scales", local_ids)
        b = self._read_rows(f"{PREFIX}{shard_idx}.biases", local_ids)
        return mx.dequantize(w, s, b, group_size=group_size, bits=bits)


def patch_sharded_embedding(table: PreadShardTable) -> None:
    def _pread_call(self, indices: mx.array) -> mx.array:
        flat = indices.reshape(-1)
        mx.eval(flat)
        host_indices = [int(x) for x in flat.tolist()]
        if not host_indices:
            return mx.zeros((*indices.shape, self.dims), dtype=mx.bfloat16)
        shard_indices = [bisect_right(self.shard_offsets, i) - 1 for i in host_indices]
        result = None
        for s_idx in sorted(set(shard_indices)):
            pos_list = [p for p, cs in enumerate(shard_indices) if cs == s_idx]
            local_ids = [host_indices[p] - self.shard_offsets[s_idx] for p in pos_list]
            vals = table.lookup(s_idx, local_ids)
            if result is None:
                result = mx.zeros((len(host_indices), self.dims), dtype=vals.dtype)
            result = result.at[mx.array(pos_list, dtype=mx.int32)].add(vals)
        return result.reshape(*indices.shape, self.dims)

    ShardedEmbedding.__call__ = _pread_call


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run pruned Qwen4 MLX model with read-only os.pread() PLE lookup (0 SSD writes)."
    )
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Path to MLX model directory")
    ap.add_argument(
        "--prompt",
        type=str,
        default="输出一条连续长弧 stroke 的 brush_cli JSON 参数，从 (120,240) 到 (420,260)，熟宣毛笔 langhao。只输出 JSON。",
    )
    ap.add_argument("--prompt-file", type=Path, default=None, help="Read prompt text from a UTF-8 file")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--prefill-step-size", type=int, default=256, help="Chunked prefill size (256 avoids OOM on 16GB)")
    args = ap.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    prompt_text = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt

    t0 = time.time()
    print(f"[1] Indexing PLE shards (pure read-only os.pread) from {model_dir} ...")
    table = PreadShardTable(model_dir)
    patch_sharded_embedding(table)

    print("[2] Loading backbone + routed experts + vision tower (skipping 11.53 GB PLE)...")
    config = load_config(str(model_dir), trust_remote_code=True)
    model = Qwen4MoeModel(Qwen4MoeConfig.from_dict(config))

    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    all_keys = set(idx["weight_map"].keys())
    q_cfg = config.get("quantization", {})
    if q_cfg:
        def class_predicate(path, module):
            if "ple_embedding.ngram_embedding.shards." in path:
                return False
            if path in q_cfg:
                return q_cfg[path]
            if f"{path}.scales" in all_keys and hasattr(module, "to_quantized"):
                return {"group_size": q_cfg.get("group_size", 64), "bits": q_cfg.get("bits", 4), "mode": q_cfg.get("mode", "affine")}
            return False
        nn.quantize(model, class_predicate=class_predicate)

    # Free the 11.53 GB placeholder ShardedEmbedding weights since os.pread() serves them from SSD
    for layer in model.language_model.model.layers:
        if hasattr(layer, "ple") and getattr(layer.ple, "ple_embedding", None) is not None:
            ng = layer.ple.ple_embedding.ngram_embedding
            if hasattr(ng, "shards"):
                ng.shards = []
    mx.clear_cache()

    shards = sorted(set(idx["weight_map"].values()))
    weights = {}
    for shard in shards:
        # Skip shards that ONLY contain ngram_embedding keys
        shard_keys = [k for k, v in idx["weight_map"].items() if v == shard]
        if all(k.startswith(PREFIX) for k in shard_keys):
            continue
        w = mx.load(str(model_dir / shard))
        for k, v in w.items():
            if not k.startswith(PREFIX):
                weights[k] = v

    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())
    print(f"[3] Loaded in {time.time() - t0:.1f}s | active_mem={mx.get_active_memory()/1e9:.2f} GB | peak_mem={mx.get_peak_memory()/1e9:.2f} GB")

    processor = load_processor(model_dir, trust_remote_code=True)
    print(f"[4] Running generation (prefill_step_size={args.prefill_step_size})...")
    generate(
        model,
        processor,
        prompt=prompt_text,
        max_tokens=args.max_tokens,
        temp=args.temp,
        prefill_step_size=args.prefill_step_size,
        verbose=True,
    )
    print(f"\n[DONE] peak_mem={mx.get_peak_memory()/1e9:.2f} GB")


if __name__ == "__main__":
    main()
