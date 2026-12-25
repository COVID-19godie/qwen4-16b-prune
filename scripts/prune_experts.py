"""Stream-prune Qwen4-35B-A3B-FP8 MoE experts on CPU using safetensors.

Supports the FP8 layout where each routed expert is stored as separate keys:
    model.language_model.layers.{L}.mlp.experts.{E}.{down_proj,gate_proj,up_proj}.{weight,weight_scale_inv}

For each layer, kept expert IDs are filtered and re-indexed to 0..K-1, and
the router weight (mlp.gate.weight and optional weight_scale_inv) is sliced
along dim 0. Vision tower and PLE tensors are preserved by default.

Usage:
    python prune_experts.py \\
        --model-dir /vol2/1000/ai_hub/models/Qwen4-35B-A3B-FP8 \\
        --keep-json keep_experts_64.json \\
        --out-dir /vol2/1000/ai_hub/models/Qwen4-35B-A3B-FP8-64e \\
        --drop-mtp
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

EXPERT_KEY_RE = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts\.)(\d+)(\..+)$"
)
GATE_KEY_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.gate\.(weight|weight_scale_inv)$"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--keep-json", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--drop-vision", action="store_true", help="Drop model.visual.* weights")
    ap.add_argument("--drop-mtp", action="store_true", help="Drop mtp.* weights")
    args = ap.parse_args()

    keep_map: dict[int, list[int]] = {
        int(k): sorted(set(v)) for k, v in json.loads(args.keep_json.read_text()).items()
    }
    if not keep_map:
        raise SystemExit("keep_experts.json is empty.")

    target_counts = {len(v) for v in keep_map.values()}
    if len(target_counts) != 1:
        raise SystemExit(
            f"All layers must keep the same number of experts; got {target_counts}"
        )
    new_num_experts = next(iter(target_counts))
    remap: dict[int, dict[int, int]] = {
        layer: {old_id: new_id for new_id, old_id in enumerate(ids)}
        for layer, ids in keep_map.items()
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.model_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map: dict[str, str] = index["weight_map"]

    shards = sorted(set(weight_map.values()))
    new_weight_map: dict[str, str] = {}
    total_bytes = 0
    dropped_experts = 0
    kept_experts = 0

    for shard in shards:
        src = args.model_dir / shard
        dst = args.out_dir / shard
        out_tensors = {}

        with safe_open(str(src), framework="pt", device="cpu") as f:
            for key in f.keys():
                if args.drop_vision and ("visual." in key or "vision_tower" in key):
                    continue
                if args.drop_mtp and key.startswith("mtp."):
                    continue

                m_exp = EXPERT_KEY_RE.match(key)
                if m_exp:
                    prefix, layer_s, exp_s, suffix = m_exp.groups()
                    layer_idx = int(layer_s)
                    exp_idx = int(exp_s)
                    if layer_idx in remap:
                        if exp_idx not in remap[layer_idx]:
                            dropped_experts += 1
                            continue
                        new_exp_idx = remap[layer_idx][exp_idx]
                        out_key = f"{prefix}{new_exp_idx}{suffix}"
                        kept_experts += 1
                    else:
                        out_key = key
                    tensor = f.get_tensor(key)
                    out_tensors[out_key] = tensor
                    new_weight_map[out_key] = shard
                    total_bytes += tensor.numel() * tensor.element_size()
                    continue

                m_gate = GATE_KEY_RE.match(key)
                tensor = f.get_tensor(key)
                if m_gate:
                    layer_idx = int(m_gate.group(1))
                    if layer_idx in keep_map:
                        ids = keep_map[layer_idx]
                        if tensor.ndim >= 1 and tensor.shape[0] >= max(ids) + 1:
                            tensor = tensor[ids].contiguous()

                out_tensors[key] = tensor
                new_weight_map[key] = shard
                total_bytes += tensor.numel() * tensor.element_size()

        if out_tensors:
            save_file(out_tensors, str(dst), metadata={"format": "pt"})
            print(f"[OK] {shard}: saved {len(out_tensors)} tensors")
        else:
            print(f"[SKIP] {shard}: empty after filtering")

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

    cfg_path = args.model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    tc = cfg.get("text_config", cfg)
    old_n = tc.get("num_experts")
    tc["num_experts"] = new_num_experts
    if tc.get("num_experts_per_tok", 8) > new_num_experts:
        tc["num_experts_per_tok"] = min(8, new_num_experts)
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    new_index = {"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}
    (args.out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2, ensure_ascii=False)
    )

    print(
        f"DONE: num_experts {old_n} -> {new_num_experts}, "
        f"kept_expert_keys={kept_experts}, dropped_expert_keys={dropped_experts}, "
        f"total_size={total_bytes / 1e9:.2f} GB, out_dir={args.out_dir}"
    )


if __name__ == "__main__":
    main()
