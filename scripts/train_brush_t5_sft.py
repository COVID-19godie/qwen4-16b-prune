"""Full 40-layer Qwen4 router + shared_expert SFT on real brush commander_v4_t5_oracle dataset.

Uses strict loss masking (supervises ONLY the assistant target_plan JSON tokens),
tracks real validation loss on sft_val.jsonl (60 samples), and saves the best checkpoint.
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
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

MODEL_DIR = Path(r"D:\models\Qwen4-35B-A3B-FP8-32e")
TRAIN_PATH = Path(r"D:\models\brush_t5_sft\sft_train.jsonl")
VAL_PATH = Path(r"D:\models\brush_t5_sft\sft_val.jsonl")
OUT_DIR = Path(r"D:\models\qwen4_brush_t5_sft")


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


class Full40SFT(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor], num_layers: int = 40):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                SharedRouterBlock(
                    weights[f"model.language_model.layers.{i}.mlp.gate.weight"],
                    weights[f"model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight"],
                    weights[f"model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight"],
                    weights[f"model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight"],
                )
                for i in range(num_layers)
            ]
        )
        self.norm_w = nn.Parameter(torch.ones(2048, dtype=torch.bfloat16))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            h = checkpoint(blk, h, use_reentrant=False)
        rms = torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(h.dtype)
        return h * rms * self.norm_w


def encode_dataset(path: Path, tok, max_len: int = 256) -> list[tuple[torch.Tensor, torch.Tensor]]:
    samples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        prompt = f"User: {r['prompt']}\nAssistant: "
        target = json.dumps(r["target_plan"], ensure_ascii=False)
        p_ids = tok(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"][0]
        t_ids = tok(target, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        ids = torch.cat([p_ids, t_ids])[:max_len]
        labels = ids.clone()
        labels[: min(len(p_ids), max_len)] = -100
        if (labels[1:] != -100).sum() == 0:
            continue
        samples.append((ids, labels))
    return samples


@torch.no_grad()
def eval_val(model: nn.Module, val_data, embed_cpu, lm_head_gpu) -> float:
    model.eval()
    losses = []
    for ids, labels in val_data:
        x_ids, y_ids = ids[:-1], labels[1:].to("cuda")
        h_in = embed_cpu[x_ids].unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
        logits = F.linear(model(h_in).squeeze(0), lm_head_gpu)
        loss = F.cross_entropy(logits.float(), y_ids, ignore_index=-100)
        if torch.isfinite(loss):
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def main() -> None:
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(6650 / 8151, 0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1] Loading core weights (40 routers + 40 shared_experts + embed + lm_head)...")
    weights = load_core_weights(MODEL_DIR)
    embed_cpu = weights["model.language_model.embed_tokens.weight"].to(torch.bfloat16)
    lm_head_gpu = weights["lm_head.weight"].to(device="cuda", dtype=torch.bfloat16)

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    train_data = encode_dataset(TRAIN_PATH, tok, max_len=256)
    val_data = encode_dataset(VAL_PATH, tok, max_len=256)
    print(f"[2] Encoded brush t5_oracle: train={len(train_data)}, val={len(val_data)} (strict loss_mask)")

    model = Full40SFT(weights, num_layers=40).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.01)

    steps = len(train_data) * 2
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-5)

    init_val = eval_val(model, val_data, embed_cpu, lm_head_gpu)
    best_val = init_val
    best_path = OUT_DIR / "brush_t5_sft_best.pt"
    print(f"[3] Init val_loss={init_val:.4f} | trainable={n_params/1e6:.1f}M | steps={steps}")

    running = []
    for step in range(1, steps + 1):
        ids, labels = train_data[(step - 1) % len(train_data)]
        x_ids, y_ids = ids[:-1], labels[1:].to("cuda")
        with torch.no_grad():
            h_in = embed_cpu[x_ids].unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
            h_in.requires_grad_(True)
        opt.zero_grad(set_to_none=True)
        logits = F.linear(model(h_in).squeeze(0), lm_head_gpu)
        loss = F.cross_entropy(logits.float(), y_ids, ignore_index=-100)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        sched.step()
        running.append(float(loss.item()))

        if step % 160 == 0 or step == steps:
            avg_tr = sum(running[-160:]) / max(len(running[-160:]), 1)
            vloss = eval_val(model, val_data, embed_cpu, lm_head_gpu)
            tag = ""
            if vloss < best_val:
                best_val = vloss
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(best_path))
                tag = " [BEST]"
            print(
                f"    step {step:3d}/{steps} | train_loss={avg_tr:.4f} | val_loss={vloss:.4f}{tag} "
                f"| mem={torch.cuda.max_memory_allocated()/1e6:.0f} MB"
            )

    metrics = {
        "dataset": "commander_v4_t5_oracle",
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "steps": steps,
        "trainable_params_m": round(n_params / 1e6, 2),
        "init_val_loss": round(init_val, 4),
        "best_val_loss": round(best_val, 4),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[4] DONE in {metrics['elapsed_s']}s | {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
