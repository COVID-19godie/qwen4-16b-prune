"""Compact streaming converter for Qwen4-35B-A3B-FP8-128e on 16GB Mac mini.

Skips writing the 11.53 GB PLE ngram_embedding shards (saves disk & RAM) and
quantizes routed experts (switch_mlp) to true 4-bit (group_size=64, affine),
keeping router/shared_expert/attention/vision at their quantized precision.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_moe import Model as Qwen4MoeModel, ModelConfig as Qwen4MoeConfig
from mlx_vlm.utils import load_config, load_model_weights

SRC = Path("/Users/zmg/models/Qwen4-35B-A3B-FP8-128e")
DST = Path("/Users/zmg/models/Qwen4-35B-A3B-128e-compact4")
PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."


def main() -> None:
    t0 = time.time()
    DST.mkdir(parents=True, exist_ok=True)
    print("[1] Loading config and initializing model (skipping PLE alloc)...")
    config = load_config(str(SRC), trust_remote_code=True)
    model = Qwen4MoeModel(Qwen4MoeConfig.from_dict(config))

    # Release PLE shards immediately to stay well under 16GB RAM
    for layer in model.language_model.model.layers:
        if hasattr(layer, "ple") and getattr(layer.ple, "ple_embedding", None) is not None:
            layer.ple.ple_embedding.ngram_embedding.shards = []

    print("[2] Quantizing linear layers to 4-bit (gs=64)...")
    def pred(path, m):
        if "ple_embedding.ngram_embedding.shards." in path:
            return False
        if "mlp.gate" in path and "shared_expert" not in path:
            return False  # keep router in BF16
        if "norm" in path:
            return False
        if hasattr(m, "weight") and m.weight.ndim >= 1 and m.weight.shape[-1] % 64 != 0:
            return False
        if hasattr(m, "to_quantized"):
            return {"group_size": 64, "bits": 4, "mode": "affine"}
        return False

    nn.quantize(model, class_predicate=pred)
    print(f"[3] Ready in {time.time()-t0:.1f}s | active_mem={mx.get_active_memory()/1e9:.2f} GB")


if __name__ == "__main__":
    main()
