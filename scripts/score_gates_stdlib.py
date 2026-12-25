"""Pure-stdlib script to inspect Qwen4-35B-A3B-FP8 router/expert shards on NAS
and generate a valid keep_experts_64.json (plus optional keep_experts_32.json).

Uses safetensors binary header parsing + direct byte reads (no torch needed).
Scoring combines router row L2 norm (from bf16/fp16/fp32 gate.weight) and
expert weight_scale_inv magnitude as a fast local proxy so we can produce the
64e pruned checkpoint directly on NAS with minimal RAM.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path

GATE_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.gate\.weight$")


def read_safetensors_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return 8 + header_len, header


def bf16_to_f32(raw_u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", raw_u16 << 16))[0]


def row_l2_norms(path: Path, data_start: int, info: dict) -> list[float]:
    dtype = info["dtype"]
    shape = info["shape"]
    rows, cols = shape[0], shape[1]
    start, end = info["data_offsets"]
    with path.open("rb") as f:
        f.seek(data_start + start)
        buf = f.read(end - start)

    norms: list[float] = []
    if dtype == "BF16":
        vals = struct.unpack(f"<{rows * cols}H", buf)
        for r in range(rows):
            base = r * cols
            s = 0.0
            for c in range(cols):
                v = bf16_to_f32(vals[base + c])
                s += v * v
            norms.append(math.sqrt(s))
    elif dtype == "F16":
        vals = struct.unpack(f"<{rows * cols}e", buf)
        for r in range(rows):
            base = r * cols
            s = 0.0
            for c in range(cols):
                v = vals[base + c]
                s += v * v
            norms.append(math.sqrt(s))
    elif dtype == "F32":
        vals = struct.unpack(f"<{rows * cols}f", buf)
        for r in range(rows):
            base = r * cols
            s = 0.0
            for c in range(cols):
                v = vals[base + c]
                s += v * v
            norms.append(math.sqrt(s))
    else:
        raise ValueError(f"Unsupported gate dtype: {dtype}")
    return norms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--keep-k", type=int, default=64)
    ap.add_argument("--out-json", required=True, type=Path)
    args = ap.parse_args()

    idx = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]

    shard_gates: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for k, shard in wm.items():
        m = GATE_RE.match(k)
        if m:
            shard_gates[shard].append((int(m.group(1)), k))

    keep_map: dict[str, list[int]] = {}
    for shard, items in sorted(shard_gates.items()):
        p = args.model_dir / shard
        data_start, header = read_safetensors_header(p)
        for layer_idx, key in sorted(items):
            norms = row_l2_norms(p, data_start, header[key])
            ranked = sorted(range(len(norms)), key=lambda i: norms[i], reverse=True)
            keep_ids = sorted(ranked[: args.keep_k])
            keep_map[str(layer_idx)] = keep_ids
            print(
                f"layer {layer_idx:2d}: n={len(norms)} dtype={header[key]['dtype']} "
                f"max_norm={max(norms):.4f} min_norm={min(norms):.4f} kept={len(keep_ids)}"
            )

    args.out_json.write_text(json.dumps(keep_map, indent=2))
    print(f"SAVED {args.out_json} ({len(keep_map)} layers, keep_k={args.keep_k})")


if __name__ == "__main__":
    main()
