"""Pure-stdlib streaming safetensors pruner for Qwen4-35B-A3B-FP8 on NAS.

Zero external dependencies (no torch, no safetensors package), minimal RAM.
- Filters routed expert keys and re-indexes them to 0..K-1.
- Slices mlp.gate.weight (and optional weight_scale_inv) along dim 0.
- Preserves vision tower (model.visual.*) and PLE modules by default.
- Drops mtp.* when --drop-mtp is set.
- Updates config.json (num_experts) and model.safetensors.index.json.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
from pathlib import Path

EXPERT_KEY_RE = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts\.)(\d+)(\..+)$"
)
GATE_KEY_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.gate\.(weight|weight_scale_inv)$"
)

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--keep-json", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--drop-vision", action="store_true")
    ap.add_argument("--drop-mtp", action="store_true")
    args = ap.parse_args()

    keep_map: dict[int, list[int]] = {
        int(k): sorted(set(v)) for k, v in json.loads(args.keep_json.read_text()).items()
    }
    target_counts = {len(v) for v in keep_map.values()}
    if len(target_counts) == 1:
        new_num_experts = next(iter(target_counts))
        per_layer_counts = None
    else:
        new_num_experts = max(target_counts)
        per_layer_counts = [len(keep_map[i]) for i in sorted(keep_map)]
    remap = {
        layer: {old_id: new_id for new_id, old_id in enumerate(ids)}
        for layer, ids in keep_map.items()
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
    shards = sorted(set(idx["weight_map"].values()))

    new_weight_map: dict[str, str] = {}
    total_bytes = 0
    kept_expert_keys = 0
    dropped_expert_keys = 0

    for shard in shards:
        src = args.model_dir / shard
        dst = args.out_dir / shard
        with src.open("rb") as fin:
            header_len = struct.unpack("<Q", fin.read(8))[0]
            header = json.loads(fin.read(header_len).decode("utf-8"))
            data_start = 8 + header_len

            metadata = header.get("__metadata__", {})
            items_to_write: list[tuple[str, dict, bytes | None, tuple[int, int] | None]] = []
            new_header: dict = {}
            if metadata:
                new_header["__metadata__"] = metadata
            offset = 0

            for key, info in header.items():
                if key == "__metadata__":
                    continue
                if args.drop_vision and ("visual." in key or "vision_tower" in key):
                    continue
                if args.drop_mtp and key.startswith("mtp."):
                    continue

                out_key = key
                m_exp = EXPERT_KEY_RE.match(key)
                if m_exp:
                    prefix, layer_s, exp_s, suffix = m_exp.groups()
                    layer_idx = int(layer_s)
                    exp_idx = int(exp_s)
                    if layer_idx in remap:
                        if exp_idx not in remap[layer_idx]:
                            dropped_expert_keys += 1
                            continue
                        out_key = f"{prefix}{remap[layer_idx][exp_idx]}{suffix}"
                        kept_expert_keys += 1

                m_gate = GATE_KEY_RE.match(key)
                start, end = info["data_offsets"]
                if m_gate and int(m_gate.group(1)) in keep_map:
                    ids = keep_map[int(m_gate.group(1))]
                    dtype = info["dtype"]
                    shape = list(info["shape"])
                    if len(shape) >= 1 and shape[0] >= max(ids) + 1:
                        elem_size = DTYPE_BYTES[dtype]
                        row_elems = 1
                        for d in shape[1:]:
                            row_elems *= d
                        row_bytes = row_elems * elem_size
                        fin.seek(data_start + start)
                        raw = fin.read(end - start)
                        sliced = b"".join(raw[i * row_bytes : (i + 1) * row_bytes] for i in ids)
                        shape[0] = len(ids)
                        nbytes = len(sliced)
                        new_header[out_key] = {
                            "dtype": dtype,
                            "shape": shape,
                            "data_offsets": [offset, offset + nbytes],
                        }
                        items_to_write.append((out_key, new_header[out_key], sliced, None))
                        new_weight_map[out_key] = shard
                        offset += nbytes
                        total_bytes += nbytes
                        continue

                nbytes = end - start
                new_header[out_key] = {
                    "dtype": info["dtype"],
                    "shape": info["shape"],
                    "data_offsets": [offset, offset + nbytes],
                }
                items_to_write.append((out_key, new_header[out_key], None, (data_start + start, nbytes)))
                new_weight_map[out_key] = shard
                offset += nbytes
                total_bytes += nbytes

            if not items_to_write:
                print(f"[SKIP] {shard}: empty")
                continue

            header_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
            pad = (8 - (len(header_bytes) % 8)) % 8
            header_bytes += b" " * pad

            with dst.open("wb") as fout:
                fout.write(struct.pack("<Q", len(header_bytes)))
                fout.write(header_bytes)
                for _ok, _info, mem_bytes, src_span in items_to_write:
                    if mem_bytes is not None:
                        fout.write(mem_bytes)
                    else:
                        pos, nbytes = src_span  # type: ignore[misc]
                        fin.seek(pos)
                        remaining = nbytes
                        while remaining > 0:
                            chunk = fin.read(min(remaining, 16 * 1024 * 1024))
                            if not chunk:
                                raise RuntimeError(f"Unexpected EOF in {shard}")
                            fout.write(chunk)
                            remaining -= len(chunk)

        print(f"[OK] {shard}: wrote {len(items_to_write)} tensors ({offset / 1e9:.2f} GB)")

    for item in args.model_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name not in {
            "config.json",
            "model.safetensors.index.json",
            "download.sh",
            "job.log",
            "job.pid",
            "status.json",
        }:
            shutil.copy2(item, args.out_dir / item.name)

    cfg = json.loads((args.model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    old_n = tc.get("num_experts")
    tc["num_experts"] = new_num_experts
    if per_layer_counts is not None:
        tc["num_experts_per_layer"] = per_layer_counts
    if tc.get("num_experts_per_tok", 8) > min(target_counts):
        tc["num_experts_per_tok"] = min(8, min(target_counts))
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    (args.out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}, indent=2)
    )
    print(
        f"DONE: num_experts {old_n} -> {new_num_experts}, "
        f"kept_expert_keys={kept_expert_keys}, dropped_expert_keys={dropped_expert_keys}, "
        f"total_size={total_bytes / 1e9:.2f} GB, out_dir={args.out_dir}"
    )


if __name__ == "__main__":
    main()
