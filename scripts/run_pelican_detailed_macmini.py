from __future__ import annotations

import json
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm import generate
from mlx_vlm.models.qwen4_moe import Model as Qwen4MoeModel, ModelConfig as Qwen4MoeConfig
from mlx_vlm.utils import load_config, load_processor
from run_qwen4_pread import PreadShardTable, patch_sharded_embedding, MODEL_DIR, PREFIX

t0 = time.time()
table = PreadShardTable(MODEL_DIR)
patch_sharded_embedding(table)
config = load_config(str(MODEL_DIR), trust_remote_code=True)
model = Qwen4MoeModel(Qwen4MoeConfig.from_dict(config))
idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
all_keys = set(idx["weight_map"].keys())
q_cfg = config.get("quantization", {})

def pred(path, m):
    if "ple_embedding.ngram_embedding.shards." in path:
        return False
    if path in q_cfg:
        return q_cfg[path]
    if f"{path}.scales" in all_keys and hasattr(m, "to_quantized"):
        return {"group_size": q_cfg.get("group_size", 64), "bits": q_cfg.get("bits", 4), "mode": q_cfg.get("mode", "affine")}
    return False

nn.quantize(model, class_predicate=pred)
for layer in model.language_model.model.layers:
    if hasattr(layer, "ple") and getattr(layer.ple, "ple_embedding", None) is not None:
        layer.ple.ple_embedding.ngram_embedding.shards = []

weights = {}
for shard in sorted(set(idx["weight_map"].values())):
    sk = [k for k, v in idx["weight_map"].items() if v == shard]
    if all(k.startswith(PREFIX) for k in sk):
        continue
    for k, v in mx.load(str(MODEL_DIR / shard)).items():
        if not k.startswith(PREFIX):
            weights[k] = v
model.load_weights(list(weights.items()), strict=False)
mx.eval(model.parameters())
processor = load_processor(MODEL_DIR, trust_remote_code=True)
print(f"[LOAD] {time.time()-t0:.2f}s peak={mx.get_peak_memory()/1e9:.2f} GB", flush=True)

user_prompt = Path("/Users/zmg/models/pelican_bike_detailed_compact.txt").read_text(encoding="utf-8").strip()
prompt = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>\n"

out = generate(
    model,
    processor,
    prompt=prompt,
    max_tokens=4096,
    temp=0.2,
    repetition_penalty=1.05,
    prefill_step_size=256,
    verbose=True,
)
text = out.text if hasattr(out, "text") else str(out)
Path("/Users/zmg/models/pelican_macmini_detailed_raw.txt").write_text(text, encoding="utf-8")
print(f"\n[DONE DETAILED] peak_mem={mx.get_peak_memory()/1e9:.2f} GB chars={len(text)}", flush=True)
