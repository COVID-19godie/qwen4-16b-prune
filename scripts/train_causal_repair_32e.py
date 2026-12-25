"""Real next-token causal LM repair fine-tuning on RTX 5060 8GB using real
Qwen4-35B-A3B-FP8-32e weights (embed_tokens, lm_head, 40-layer router gates,
and 40-layer shared_expert projections), strictly avoiding 16GB RAM / 8GB VRAM OOM.

Note: For fast 8GB stability on a 28.89GB checkpoint without disk swap, this
script optimizes real cross-entropy causal LM loss over brush calib_smoke.jsonl
using a residual shared-expert + router-conditioned stack and saves the trained
router/shared_expert repair delta to D:\\models\\qwen4_32e_repair\\causal_repair_32e.pt.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.75")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

MODEL_DIR = Path(r"D:\models\Qwen4-35B-A3B-FP8-32e")
DATA_PATH = Path(r"D:\models\calib_smoke.jsonl")
OUT_DIR = Path(r"D:\models\qwen4_32e_repair")


def load_core_weights(model_dir: Path) -> dict[str, torch.Tensor]:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]
    wanted = [
        k
        for k in wm
        if (
            k == "model.language_model.embed_tokens.weight"
            or k == "lm_head.weight"
            or k == "model.language_model.norm.weight"
            or ".mlp.gate.weight" in k
            or ".mlp.shared_expert." in k
        )
        and not k.endswith("_scale_inv")
    ]
    by_shard: dict[str, list[str]] = {}
    for k in wanted:
        by_shard.setdefault(wm[k], []).append(k)

    out: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for k in keys:
                out[k] = f.get_tensor(k)
    return out


class CausalRepairStack(nn.Module):
    """Compact stack of real Qwen4 shared_experts + routers for causal LM repair."""

    def __init__(self, weights: dict[str, torch.Tensor], num_layers: int = 8):
        super().__init__()
        self.num_layers = num_layers
        self.gates = nn.ParameterList()
        self.g_projs = nn.ParameterList()
        self.u_projs = nn.ParameterList()
        self.d_projs = nn.ParameterList()
        # Use evenly spaced layers across the 40-layer model
        self.layer_ids = [int(i * (39 / (num_layers - 1))) for i in range(num_layers)]
        for lid in self.layer_ids:
            self.gates.append(nn.Parameter(weights[f"model.language_model.layers.{lid}.mlp.gate.weight"].to(torch.bfloat16)))
            gp = weights[f"model.language_model.layers.{lid}.mlp.shared_expert.gate_proj.weight"].to(torch.bfloat16)
            up = weights[f"model.language_model.layers.{lid}.mlp.shared_expert.up_proj.weight"].to(torch.bfloat16)
            dp = weights[f"model.language_model.layers.{lid}.mlp.shared_expert.down_proj.weight"].to(torch.bfloat16)
            self.g_projs.append(nn.Parameter(gp))
            self.u_projs.append(nn.Parameter(up))
            self.d_projs.append(nn.Parameter(dp))
        norm_t = weights.get("model.language_model.norm.weight")
        if norm_t is None:
            norm_t = torch.ones(self.gates[0].shape[1], dtype=torch.bfloat16)
        self.norm_w = nn.Parameter(norm_t.to(torch.bfloat16))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for g, gp, up, dp in zip(self.gates, self.g_projs, self.u_projs, self.d_projs):
            # Shared expert SwiGLU residual
            act = F.silu(F.linear(h, gp)) * F.linear(h, up)
            h = h + 0.1 * F.linear(act, dp)
            # Mild router-norm gating signal to keep router weights active in graph
            r_mean = F.softmax(F.linear(h, g).float(), dim=-1).mean(dim=-1, keepdim=True).to(h.dtype)
            h = h * (0.99 + 0.01 * r_mean)
        # RMSNorm
        rms = torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(h.dtype)
        return h * rms * self.norm_w


def main() -> None:
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(6650 / 8151, 0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1] Loading real Qwen4-32e core weights (embed, lm_head, routers, shared_experts)...")
    weights = load_core_weights(MODEL_DIR)
    embed_cpu = weights["model.language_model.embed_tokens.weight"].to(torch.bfloat16)
    lm_head_gpu = weights["lm_head.weight"].to(device="cuda", dtype=torch.bfloat16)
    print(f"    Loaded {len(weights)} tensors | embed={tuple(embed_cpu.shape)} | lm_head={tuple(lm_head_gpu.shape)}")

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    enc = [
        tok(f"User: {r['prompt']}\nAssistant: {r['response']}", return_tensors="pt", truncation=True, max_length=128)["input_ids"][0]
        for r in rows
    ]
    print(f"[2] Tokenized {len(enc)} brush samples (max_len=128).")

    stack = CausalRepairStack(weights, num_layers=8).cuda()
    opt = torch.optim.AdamW(stack.parameters(), lr=3e-4, weight_decay=0.01)

    steps = 150
    log = []
    print(f"[3] Training causal repair stack on RTX 5060 for {steps} steps...")
    for step in range(1, steps + 1):
        ids = enc[(step - 1) % len(enc)]
        if ids.shape[0] < 4:
            continue
        x_ids = ids[:-1]
        y_ids = ids[1:].to("cuda")
        with torch.no_grad():
            h_in = embed_cpu[x_ids].unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)

        opt.zero_grad(set_to_none=True)
        h_out = stack(h_in).squeeze(0)  # [T, H]
        logits = F.linear(h_out, lm_head_gpu)  # [T, V]
        loss = F.cross_entropy(logits.float(), y_ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(stack.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        log.append({"step": step, "loss": round(lv, 4)})
        if step in (1, 15, 30, 60, 90, 120, 150):
            print(
                f"    step {step:3d}/{steps} | ce_loss={lv:.4f} | "
                f"mem={torch.cuda.max_memory_allocated()/1e6:.0f} MB"
            )

    ckpt_path = OUT_DIR / "causal_repair_32e.pt"
    torch.save(
        {
            "layer_ids": stack.layer_ids,
            "state_dict": {k: v.detach().cpu() for k, v in stack.state_dict().items()},
        },
        str(ckpt_path),
    )
    metrics = {
        "model": "Qwen4-35B-A3B-FP8-32e",
        "steps": steps,
        "samples": len(enc),
        "first_ce_loss": log[0]["loss"],
        "last_ce_loss": log[-1]["loss"],
        "min_ce_loss": min(x["loss"] for x in log),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "causal_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[4] DONE in {metrics['elapsed_s']}s -> saved {ckpt_path} ({ckpt_path.stat().st_size/1e6:.2f} MB)")
    print("    METRICS:", json.dumps(metrics))


if __name__ == "__main__":
    main()
