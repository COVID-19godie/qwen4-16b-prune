---
license: apache-2.0
language:
- zh
- en
tags:
- qwen4
- moe
- pruned
- mlx
- 4bit
- mixed-precision
- mac-mini-m4
- apple-silicon
- ple-ssd
pipeline_tag: text-generation
base_model: Qwen/Qwen4-35B-A3B-FP8
---

# Qwen4-35B-A3B-128e-MLX-4bit（16GB Mac mini M4 专属混合精度裁剪版）

> **“Qwen4 不发 16B，我来发！”**  
> 基于 `Qwen/Qwen4-35B-A3B-FP8`（40 层 × 256 路由专家 top-8 + 1 共享专家 + 视觉塔 + PLE），保留 **50% 专家（40×128）**，通过 **混合精度 + 纯只读 `os.pread()` PLE 查表 + 分块 Prefill**，让 **16GB Mac mini M4 零 OOM、0 字节 SSD 写入** 狂飙 **`29.4 tok/s`（峰值 `31–34 tok/s`）**！

## 实测亮点

| 指标 | 实测结果（Apple M4 16GB） |
|---|---|
| 模型磁盘占用 | ~22 GB（6 个 safetensors 分片，含完整 11.53 GB PLE 表） |
| 内存常驻 / 峰值 | **`11.54 GB`** 加载 / **`12.09–12.13 GB`** 短对话峰值 / **`12.25 GB`** 长提示词峰值 |
| SSD 写入磨损 | **`0 字节`**（`os.pread()` 纯只读 `O_RDONLY` 按行查表，拒绝 Swap 狂写） |
| 加载耗时 | **`4.0s`**（传统硬塞内存需 `65.0s` 且当场 OOM） |
| 生成速度 | 均速 **`29.4 tok/s`**（最高 `31.0–34.1 tok/s`），零复读 |
| 迷你 Bench V2 | **`8/10 (80%)`**，保留原生 `<think>` 思考模式，两道 JSON 题 100% PASS |
| 长提示词能力 | 加 `prefill_step_size=256` 可稳吃 **`2,615 tok` 输入 → `3,774 tok` 输出（总长 6,389 tok）**，Prefill **`127.8 tok/s`**、生成 **`24.97 tok/s`** |

## 混合精度配方

- **40×128 `switch_mlp` 路由专家**：重算量化为真 **`4-bit affine (group_size=64)`**
- **`router` / `shared_expert` / `attention` / `vision` / `PLE`**：全部保留高精度
- **丢弃**：1,565 个训练期 MTP 键
- **为什么是 `128e`？** 实测 `32e`（12.5%）、`64e`（25%）、`tapered64` 均因砍掉语法/收尾专家导致严重复读；`128e`（50%）是**零微调即可零复读**的甜点线！

## 快速运行（16GB Mac mini M4 / Apple Silicon）

随仓附带 **`run_qwen4_pread.py`**（纯只读 `os.pread()` PLE 查表启动器）。

```bash
# 依赖：mlx, mlx-vlm, numpy, tiktoken, xgrammar
python3 run_qwen4_pread.py
```

### 长提示词防 OOM 必加参数

使用 `mlx_vlm.generate()` 推理长提示词（>1,000 tokens）时，**务必显式传入 `prefill_step_size=256`**：

```python
out = generate(
    model,
    processor,
    prompt=prompt,
    max_tokens=4096,
    temp=0.2,
    repetition_penalty=1.05,
    prefill_step_size=256,  # 关键：分块 prefill，16GB 稳吃 2,600+ tok 提示词
    verbose=True,
)
```

## 原生动图 SVG 实测

- 使用 2,615 tokens 精确几何提示词 + `prefill_step_size=256`，16GB Mac mini M4 **零人工修补**一次吐出 **7,013 字符 / 16 组 SMIL 动画**的合法闭合《鹈鹕骑自行车》动图 SVG：
  - 车架/头管/把立/车把/前叉全部共端点零断点
  - 远近双侧 9 帧同步曲柄、水平踏板、弯膝折线腿与蹼状脚掌，脚底严丝合缝贴合脚蹬

## 免责声明与来源

- 本模型为基于开源模型 **`Qwen/Qwen4-35B-A3B-FP8`** 的非官方社区裁剪与混合精度量化版本，遵循原模型开源协议。
- 欢迎在 B 站搜索 **《Qwen4 不发 16B，我来发！》** 查看完整踩坑过程与源码。
