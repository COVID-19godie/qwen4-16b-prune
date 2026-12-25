"""Mini multi-domain benchmark on Qwen4-35B-A3B-128e-MLX-4bit (read-only os.pread PLE)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm import generate
from mlx_vlm.models.qwen4_moe import Model as Qwen4MoeModel, ModelConfig as Qwen4MoeConfig
from mlx_vlm.utils import load_config, load_processor

from run_qwen4_pread import PreadShardTable, patch_sharded_embedding, MODEL_DIR, PREFIX

TESTS = [
    ("math", "计算：一个矩形长 18 米，宽 7 米，求周长和面积。只回答数字，格式：周长=X,面积=Y", lambda s: "50" in s and "126" in s),
    ("math", "小明有 45 元，买 3 本单价 12 元的笔记本后还剩多少钱？只输出最终数字。", lambda s: "9" in s),
    ("logic", "如果所有的猫都怕水，汤姆是一只猫，那么汤姆怕水吗？用“是”或“否”开头。", lambda s: "是" in s[:10]),
    ("cn_qa", "中国的首都是哪座城市？一句话回答。", lambda s: "北京" in s),
    ("code", "用 Python 写一个函数 is_even(n) 判断偶数，只输出代码。", lambda s: "def is_even" in s and "% 2" in s),
    ("code", "用 Python 写一个列表推导式，生成 1 到 10 的平方。只输出代码。", lambda s: "for" in s and "**" in s),
    ("json", "输出一个合法 JSON 对象，包含 name='cat' 和 legs=4。只输出 JSON。", lambda s: "cat" in s and "4" in s and "{" in s and "}" in s),
    ("json", "输出一条 brush_cli stroke JSON，brush_type='langhao'，起点(10,20)终点(100,80)。只输出 JSON。", lambda s: "langhao" in s and "10" in s and "100" in s and "{" in s and "}" in s),
    ("english", "Translate into English: 人工智能正在改变世界。", lambda s: "artificial intelligence" in s.lower() or "ai " in s.lower()),
    ("summary", "用不超过 20 个字概括：混合专家模型通过路由每次只激活少量参数，因此推理速度更快。", lambda s: len(s.strip()) > 0 and ("专家" in s or "路由" in s or "参数" in s or "快" in s)),
]


def main() -> None:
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
    print(f"Loaded in {time.time()-t0:.1f}s | active={mx.get_active_memory()/1e9:.2f} GB")

    passed = 0
    results = []
    for i, (cat, prompt, check) in enumerate(TESTS, 1):
        out = generate(model, processor, prompt=prompt, max_tokens=96, temp=0.0, verbose=False)
        text = out.text if hasattr(out, "text") else str(out)
        ok = bool(check(text))
        passed += int(ok)
        tps = getattr(out, "generation_tps", 0.0)
        print(f"[{i:2d}/{len(TESTS)}] {cat:7s} | {'PASS' if ok else 'FAIL'} | {tps:5.1f} tok/s | {text.strip()[:70]!r}")
        results.append({"id": i, "category": cat, "pass": ok, "tps": round(tps, 2), "output": text.strip()[:200]})

    summary = {
        "model": "Qwen4-35B-A3B-128e-MLX-4bit",
        "passed": passed,
        "total": len(TESTS),
        "accuracy_pct": round(100.0 * passed / len(TESTS), 1),
        "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 2),
        "results": results,
    }
    Path("/Users/zmg/models/bench_128e_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nBENCH DONE: {passed}/{len(TESTS)} ({summary['accuracy_pct']}%) | peak_mem={summary['peak_mem_gb']} GB")


if __name__ == "__main__":
    main()
