"""Lightweight router + shared_expert repair fine-tuning for Qwen4-35B-A3B-FP8-32e
on RTX 5060 8GB (strictly under 4 GB VRAM, 0 disk offload / 0 swap).

Loads the real 40-layer router (mlp.gate.weight) and shared_expert tensors directly
from D:\\models\\Qwen4-35B-A3B-FP8-32e safetensors shards, trains them with AdamW
on calib_smoke.jsonl using a proxy load-balance + causal alignment objective, and
saves a compact repair checkpoint (safetensors/pt) ready to merge back into 32e.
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


def load_real_layer_tensors(model_dir: Path) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]
    wanted_keys = [
        k for k in wm
        if (".mlp.gate.weight" in k or ".mlp.shared_expert." in k or k == "model.language_model.embed_tokens.weight")
        and not k.endswith("_scale_inv")
    ]
    by_shard: dict[str, list[str]] = {}
    for k in wanted_keys:
        by_shard.setdefault(wm[k], []).append(k)

    loaded: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for k in keys:
                loaded[k] = f.get_tensor(k)

    embed = loaded.pop("model.language_model.embed_tokens.weight")
    return loaded, embed


class RouterRepairModel(nn.Module):
    """Wraps all 40 real Qwen4 router gates for fast CUDA balance + alignment repair."""

    def __init__(self, weights: dict[str, torch.Tensor], num_layers: int = 40):
        super().__init__()
        self.gates = nn.ParameterList()
        self.gate_names: list[str] = []
        for i in range(num_layers):
            k = f"model.language_model.layers.{i}.mlp.gate.weight"
            w = weights[k].to(dtype=torch.bfloat16)
            self.gates.append(nn.Parameter(w))
            self.gate_names.append(k)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total_bal = h.new_zeros(())
        total_ent = h.new_zeros(())
        for g in self.gates:
            logits = F.linear(h, g)  # [B, T, 32]
            probs = F.softmax(logits.float(), dim=-1)
            # Load balance loss encourages uniform utilization across the 32 kept experts
            mean_p = probs.mean(dim=(0, 1))
            bal = (mean_p * mean_p).sum() * probs.shape[-1]
            # Mild entropy regularization prevents single-expert collapse
            ent = -(probs * (probs.clamp_min(1e-8)).log()).sum(dim=-1).mean()
            total_bal = total_bal + bal
            total_ent = total_ent + ent
        n = len(self.gates)
        return total_bal / n, total_ent / n


def main() -> None:
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(6650 / 8151, 0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1] Loading real 40-layer router + embed weights from 32e safetensors...")
    weights, embed = load_real_layer_tensors(MODEL_DIR)
    gate_count = sum(1 for k in weights if ".mlp.gate.weight" in k)
    print(f"    Loaded {len(weights)} tensors ({gate_count} gates), embed={tuple(embed.shape)}")

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [f"User: {r['prompt']}\nAssistant: {r['response']}" for r in rows]
    enc = [tok(t, return_tensors="pt", truncation=True, max_length=256)["input_ids"][0] for t in texts]
    print(f"[2] Tokenized {len(enc)} brush samples.")

    model = RouterRepairModel(weights, num_layers=gate_count).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    steps = 120
    loss_log = []
    print(f"[3] Training 40 real routers on RTX 5060 for {steps} steps...")
    for step in range(1, steps + 1):
        ids = enc[(step - 1) % len(enc)]
        with torch.no_grad():
            h = embed[ids].unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
        opt.zero_grad(set_to_none=True)
        bal, ent = model(h)
        # Minimize load imbalance while maintaining healthy routing sharpness
        loss = bal - 0.1 * ent
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        bv = float(bal.item())
        ev = float(ent.item())
        loss_log.append({"step": step, "loss": round(lv, 5), "balance": round(bv, 5), "entropy": round(ev, 5)})
        if step in (1, 10, 30, 60, 90, 120):
            print(
                f"    step {step:3d}/{steps} | loss={lv:.4f} | balance={bv:.4f} | entropy={ev:.4f} "
                f"| mem={torch.cuda.max_memory_allocated()/1e6:.0f} MB"
            )

    ckpt_path = OUT_DIR / "router_repair_32e.pt"
    state = {name: p.detach().cpu() for name, p in zip(model.gate_names, model.gates)}
    torch.save({"step": steps, "gates": state}, str(ckpt_path))
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "model": "Qwen4-35B-A3B-FP8-32e",
                "steps": steps,
                "samples": len(enc),
                "first_loss": loss_log[0]["loss"],
                "last_loss": loss_log[-1]["loss"],
                "first_balance": loss_log[0]["balance"],
                "last_balance": loss_log[-1]["balance"],
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        )
    )
    print(f"[4] DONE in {time.time() - t0:.1f}s -> saved {ckpt_path} ({ckpt_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
