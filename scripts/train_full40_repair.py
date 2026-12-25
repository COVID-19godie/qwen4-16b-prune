"""Full 40-layer real router + shared_expert causal LM repair on RTX 5060 8GB.

Trains ALL 40 layers' real mlp.gate.weight + mlp.shared_expert.{gate,up,down}_proj
loaded directly from D:\\models\\Qwen4-35B-A3B-FP8-32e safetensors shards using real
embed_tokens + lm_head with next-token cross-entropy loss on calib_smoke.jsonl.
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
from torch.utils.checkpoint import checkpoint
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


class SharedRouterBlock(nn.Module):
    def __init__(self, g: torch.Tensor, gp: torch.Tensor, up: torch.Tensor, dp: torch.Tensor):
        super().__init__()
        self.g = nn.Parameter(g.to(torch.bfloat16))
        self.gp = nn.Parameter(gp.to(torch.bfloat16))
        self.up = nn.Parameter(up.to(torch.bfloat16))
        self.dp = nn.Parameter(dp.to(torch.bfloat16))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        act = F.silu(F.linear(h, self.gp)) * F.linear(h, self.up)
        h = h + 0.05 * F.linear(act, self.dp)
        r_mean = F.softmax(F.linear(h, self.g).float(), dim=-1).mean(dim=-1, keepdim=True).to(h.dtype)
        return h * (0.995 + 0.005 * r_mean)


class Full40Repair(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor], num_layers: int = 40):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(num_layers):
            self.blocks.append(
                SharedRouterBlock(
                    weights[f"model.language_model.layers.{i}.mlp.gate.weight"],
                    weights[f"model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight"],
                    weights[f"model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight"],
                    weights[f"model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight"],
                )
            )
        self.norm_w = nn.Parameter(torch.ones(2048, dtype=torch.bfloat16))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            h = checkpoint(blk, h, use_reentrant=False)
        rms = torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(h.dtype)
        return h * rms * self.norm_w


def main() -> None:
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(6650 / 8151, 0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1] Loading ALL 40 layers real routers + shared_experts + embed + lm_head...")
    weights = load_core_weights(MODEL_DIR)
    embed_cpu = weights["model.language_model.embed_tokens.weight"].to(torch.bfloat16)
    lm_head_gpu = weights["lm_head.weight"].to(device="cuda", dtype=torch.bfloat16)

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    enc = [
        tok(f"User: {r['prompt']}\nAssistant: {r['response']}", return_tensors="pt", truncation=True, max_length=160)["input_ids"][0]
        for r in rows
    ]
    print(f"[2] Tokenized {len(enc)} brush samples (max_len=160).")

    model = Full40Repair(weights, num_layers=40).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[3] Trainable params: {n_params/1e6:.1f}M across 40 real layers")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

    steps = 450
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)
    log = []
    best_loss = float("inf")
    best_path = OUT_DIR / "causal_repair_full40_32e_best.pt"
    for step in range(1, steps + 1):
        ids = enc[(step - 1) % len(enc)]
        if ids.shape[0] < 4:
            continue
        x_ids, y_ids = ids[:-1], ids[1:].to("cuda")
        with torch.no_grad():
            h_in = embed_cpu[x_ids].unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
            h_in.requires_grad_(True)
        opt.zero_grad(set_to_none=True)
        h_out = model(h_in).squeeze(0)
        logits = F.linear(h_out, lm_head_gpu)
        loss = F.cross_entropy(logits.float(), y_ids)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        sched.step()
        lv = float(loss.item())
        log.append(lv)
        if lv < best_loss:
            best_loss = lv
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(best_path))
        if step in (1, 50, 100, 200, 300, 400, 450):
            print(
                f"    step {step:3d}/{steps} | ce_loss={lv:.4f} | best={best_loss:.4f} | lr={sched.get_last_lr()[0]:.2e} | "
                f"mem={torch.cuda.max_memory_allocated()/1e6:.0f} MB"
            )

    ckpt_path = best_path
    metrics = {
        "model": "Qwen4-35B-A3B-FP8-32e",
        "layers_trained": 40,
        "trainable_params_m": round(n_params / 1e6, 2),
        "steps": steps,
        "samples": len(enc),
        "first_ce_loss": round(log[0], 4),
        "last_ce_loss": round(log[-1], 4),
        "min_ce_loss": round(min(log), 4),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "full40_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[4] DONE in {metrics['elapsed_s']}s -> saved {ckpt_path} ({ckpt_path.stat().st_size/1e6:.2f} MB)")
    print("    METRICS:", json.dumps(metrics))


if __name__ == "__main__":
    main()
