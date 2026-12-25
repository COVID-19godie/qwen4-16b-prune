# Qwen4-16B-Prune: 把 57GB 的 `Qwen4-35B-A3B-FP8` 裁剪成 16GB Mac mini M4 狂飙 29 tok/s 的专属模型

> **“Qwen4 不发 16B，我来发！”**  
> 本仓库完整记录了将 `Qwen/Qwen4-35B-A3B-FP8`（40 层 × 256 路由专家 top-8 + 1 共享专家 + 视觉塔 + PLE，共 57 GB / 33 分片 / 64,361 键）在本地设备上进行 **纯标准库流式专家裁剪 → 混合精度量化 → 只读 `os.pread()` PLE 查表 → 分块 Prefill 长提示词实测 → 8GB 显卡轻修复微调 → CPU/GGUF 跨平台部署** 的全部工程细节、源码、图表与避坑铁律。

![封面](assets/bilibili_cover_qwen4_16b.png)

## 模型下载链接（魔搭社区 / Hugging Face）

| 模型版本 | 平台 | 链接 |
|---|---|---|
| **原始底模 FP8**（57 GB，官方原版，供自定义专家裁剪） | ModelScope 魔搭社区 | https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8 |

> **重要警告（2026-12-25 排查实锤）**：此前通过云端脚本重建上传的 `128e-MLX-4bit`（**Hugging Face 与 ModelScope 两处分片字节完全相同**）存在致命 Bug——`PLE` `ngram_embedding.shards.*` 反量化数值被放大了约 **200×**（例如 `shard 0`：`scale -0.0718 → +14.94`，`bias +0.574 → -112.0`），会导致模型前向激活爆炸、输出全乱码！**已暂时下线两处链接，修复重传后恢复。**

---

## 核心成果一览（Apple Mac mini M4 · 16GB 统一内存）

| 指标 | 实测结果 |
|---|---|
| 原始底模 | `Qwen/Qwen4-35B-A3B-FP8`（57 GB / 33 分片 / 40×256 routed experts top-8） |
| 冠军裁剪版本 | **`Qwen4-35B-A3B-128e-MLX-4bit`**（保留 50% 专家：`40×128`） |
| 磁盘占用 | ~22 GB（6 个 safetensors 分片，含完整 11.53 GB PLE 查表） |
| 内存常驻 / 峰值 | **`11.54 GB`** 加载 / **`12.09–12.13 GB`** 短对话峰值 / **`12.25 GB`** 长提示词峰值 |
| SSD 写入磨损 | **`0 字节`**（`os.pread()` 纯 `O_RDONLY` 按行查表，拒绝 Swap 狂写） |
| 加载耗时 | **`4.0s`**（传统全量加载需 `65.0s` 且当场 OOM） |
| 生成速度 | 均速 **`29.4 tok/s`**（最高 `31.0–34.1 tok/s`），零复读 |
| 迷你 Bench V2 | **`8/10 (80%)`**（保留原生 `<think>` 思考模式，两道 JSON 题 100% PASS） |
| 长提示词实测 | 加 `prefill_step_size=256` 稳吃 **`2,615 tok` 输入 → `3,774 tok` 输出（总长 6,389 tok）**，Prefill **`127.8 tok/s`**、生成 **`24.97 tok/s`** |
| 8GB 显卡轻微调 | RTX 5060 8GB 跑 40 层 `router + shared_expert`（严格 `loss_mask`），`val_loss: 13.25 → 0.6857`（峰值显存 **`2.5 GB`** / 耗时 **`72.5s`**） |

---

## 一、模型结构拆解：为什么能拆？

`Qwen4-35B-A3B-FP8` 采用 `Qwen4MoeForConditionalGeneration` 架构：
- **40 层混合注意力**：30 层 `linear_attention` + 10 层 `indexed_attention`（`kv_heads=2, head_dim=256`），只有 10 层随上下文增长 KV Cache。
- **稀疏 MoE**：每层 **256 个路由专家（top-8 激活） + 1 个共享专家（`shared_expert`）**。
- **关键工程利好**：FP8 版本里**每个 routed expert 都是独立张量键**：
  ```text
  layers.{L}.mlp.experts.{E}.{down,gate,up}_proj.{weight,weight_scale_inv}
  ```
  不需要反量化或切分大矩阵！直接用**纯 Python 标准库**流式读取 safetensors 索引、按专家得分过滤并重编号 `0..K-1`、同步切片 `mlp.gate.weight`，在普通存储节点即可零依赖完成裁剪。
- **保留与丢弃原则**：
  - **完整保留**：333 个视觉塔键（vision tower）+ 138 个 PLE 键 + 每层 `shared_expert` + 所有 `attention` / `router`
  - **直接丢弃**：1,565 个训练期 MTP 键

![MoE 原理图](assets/white/07_why_moe_can_be_pruned.svg)

---

## 二、四代专家裁剪同台对比（为什么 50% 保留率是甜点线？）

在同一台 16GB Mac mini M4（`os.pread()` 只读 PLE）上实测 4 个裁剪版本：

| 版本 | 专家配置 | 专家精度 | 磁盘体积（FP8） | 内存峰值 | 生成速度 | 输出质量 |
|---|---|---|---|---|---|---|
| `32e` | `40×32` (12.5%) | `mxfp8` | 29 GiB | 7.17 GB | 28.75 tok/s | 严重复读（单字循环） |
| `64e` | `40×64` (25%) | `mxfp8` | 33 GiB | 11.32 GB | 28.11 tok/s | 严重复读（原句循环） |
| `tapered64` | `8×128 + 16×64 + 16×32` | `mxfp8` | 33 GiB | 11.32 GB | 28.30 tok/s | 复读 Markdown 标题 |
| **`128e`（冠军）** | **`40×128` (50%)** | **真 `4-bit affine gs=64`** | **41 GiB** | **12.08–12.13 GB** | **29.4 tok/s（峰值 34.1）** | **零微调直接零复读！JSON 合法闭合** |

核心结论：**切到 25% 保留率会误伤负责句子收尾、标点和 JSON 闭合的关键专家**。与其在 ~11 GB 里塞 64 个 8-bit 专家，不如在同样的内存预算里塞 **128 个真 `4-bit` 专家**，同时把关键控制层保留在高精度。

![架构拆解](assets/white/01_model_architecture_breakdown.png)
![四代对比](assets/white/03_four_gen_comparison.png)

---

## 三、绝招一：揪出 11.53 GB 大老虎 + 只读 `os.pread()`（0 伤 SSD）

转成 MLX 后模型总体积约 **17.3 GiB**，直接加载到 16GB Mac mini M4 会触发 OOM 并猛写 Swap 磨损 SSD。拆解权重占用后发现：
- **真正吃掉 `11.53 GB`（63.5%）的大老虎是 1.25 亿行的 `PLE` N-gram 查表**（`ple_embedding.ngram_embedding.shards.*`，384 个键）！
- 每个 token 每次推理只需要读取其中的极少数行，完全不需要把整张大表常驻内存。

**解法（`scripts/run_qwen4_pread.py`）**：
1. 跳过预加载 11.53 GB 的 PLE 分片，并将模型内 `ng.shards = []` 清空。
2. 以只读模式 `os.open(..., os.O_RDONLY)` 打开分片文件，重写 `ShardedEmbedding.__call__`，按 token 索引通过 **`os.pread()`** 精准读取对应行字节，用 `np.frombuffer` → `mx.array` → `mx.dequantize` 即时返回。
3. **实测收益**：加载耗时 **`65.0s → 1.3s`**（含全量化加载 `4.0s`），常驻内存降至 **`11.54 GB`**，**SSD 写入量严格为 `0 字节`**！

![SSD 内存架构流](assets/white/06_ssd_ram_vram_flow.svg)
![pread 前后对比](assets/white/02_pread_before_after.png)

---

## 四、绝招二：混合精度配方（`128e` 冠军配置）

脚本：`scripts/convert_128e_compact.py`

- **重算量化为真 `4-bit affine (group_size=64)`**：全部 120 个 `switch_mlp` 路由专家张量（40 层 × `gate/up/down`）
- **保留高精度**：`router`（`mlp.gate`）、`shared_expert`、`attention`、`vision tower`、`PLE`

![混合精度配方](assets/white/04_mixed_precision_recipe.png)

---

## 五、绝招三：分块 Prefill (`prefill_step_size=256`) 突破 16GB 长提示词 OOM

Apple M4 16GB 的 Metal 推荐工作集上限约为 **`12,124 MB` (`11.8 GiB`)**。默认 prefill 遇到长提示词（~1,300+ tokens）会在 `gated_delta_chunked` 中触发 OOM。

在 `mlx_vlm.generate()` 中显式传入 **`prefill_step_size=256`**：
- **16GB 内存直接吃下 `2,615 tokens` 长提示词**（Prefill **`127.8 tok/s`**）
- 连续生成 **`3,774 tokens`**（总长 **`6,389 tokens`**），生成速度 **`24.97 tok/s`**
- 峰值内存仅 **`12.25 GB`**，全程 **零 OOM、零复读**！

```python
out = generate(
    model,
    processor,
    prompt=prompt,
    max_tokens=4096,
    temp=0.2,
    repetition_penalty=1.05,
    prefill_step_size=256,  # 关键参数：分块 prefill，16GB 稳吃长提示词
    verbose=True,
)
```

---

## 六、迷你 Bench V1 → V2 复盘

| 版本 | 条件 | 得分 | 关键观察 |
|---|---|---|---|
| V1 | 裸字符串未套 Chat Template + `max_tokens=96` + `temp=0.0` | `5/10` | 部分 JSON 被截断；第 10 题紧约束下偶发 `2026-09-13` 日期复读 |
| **V2** | **正确套用 Chat Template + `max_tokens=160`** | **`8/10 (80%)`** | 原生 `<think>...</think>` 思考模式完整保留；日期复读彻底消失；两道 JSON 题（含 `brush_cli`）100% PASS |

---

## 七、压轴实测：原生「鹈鹕骑自行车」动图 SVG 双版本对照

两份动图 SVG 均 **100% 由 `Qwen4-35B-A3B-128e` 原生生成（零人工修补，仅去除 Markdown 围栏）**，并通过 `xml.etree.ElementTree` 严格校验：

| 版本 | 运行环境 | 速度 / 内存 | 输出规模 | 效果与评价 |
|---|---|---|---|---|
| **自由发挥版**（[pelican_win2_free.svg](assets/pelican_win2_free.svg)） | R9 6900HX 32GB (`Q4_K_M`, `-ngl 0 -t 8`) | Prefill `32.5 t/s` / Gen `9.5 t/s` | `6,180` 字符 / `9` 组 SMIL 动画 | XML 完整闭合无复读；但暴露自由发挥几何短板（双腿绕中轴螺旋桨旋转） |
| **精确长提示词版**（[pelican_128e_detailed.svg](assets/pelican_128e_detailed.svg)） | Mac mini M4 16GB (`MLX-4bit`, `prefill_step_size=256`) | Prefill **`127.8 t/s`** / Gen **`24.97 t/s`** / 峰值 **`12.25 GB`** | **`7,013` 字符 / `16` 组 SMIL 动画** | **零断点共端点车架 + 把立/车把/把套 + 远近双侧 9 帧同步曲柄/水平脚蹬/弯膝腿/蹼状脚掌贴合** |

---

## 八、跨平台部署（GGUF / `llama.cpp`）与硬件避坑铁律

将 `128e` 转换为 GGUF（`Q4_K_M`，23.92 GB）部署在 32GB 内存 AMD R9 6900HX 迷你主机上的实测经验：

1. **修复缺少 BPE merges**：`llama-cli` 报 `cannot find tokenizer merges in model file` 时，运行 `scripts/patch_gguf_merges.py` 从 `tiktoken.model` 重建 **247,676 条 BPE merges**，并保持 `GGUFValueType.ARRAY` `sub_type`（兼容 u64 PLE multipliers）。
2. **`llama-quantize` 二次量化**：从 `q8_0` 量化至 `Q4_K_M` 需加 `--allow-requantize`。
3. **AMD 核显 Vulkan 挂死铁律**：运行 `llama-cli.exe` / `llama-server.exe` **一律加 `-ngl 0`**（纯 CPU），否则触发 `ErrorDeviceLost` 导致整机死机失联。
4. **迷你主机 AVX2 满载过热保护铁律**：长提示词下默认 `-b 2048 -ub 512 -t 8` 容易触发过热断电，**一律加 `-b 128 -ub 128 -t 6`** 分块降载运行。
5. **KV Cache 缩放**（得益于仅 10/40 层为 `indexed_attention`）：`32K` 仅需 `0.34 GB` (`q8`)，`256K` 仅需 `2.68 GB` (`q8`)，`1M` 仅需 `5.37 GB` (`q4`)。

---

## 九、RTX 5060 8GB 轻修复微调彩蛋

脚本：`scripts/train_brush_t5_sft.py`  
在 8GB 显存上对 40 层 **`router + shared_expert`（128.45M 参数）** 进行严格 **`loss_mask`**（只对 assistant 回复/JSON/EOS 算 loss）微调：
- 数据集：480 训练 / 60 验证
- 结果：**`val_loss: 13.2532 → 0.6857`**
- 资源：峰值显存仅 **`2,565.3 MB`（~2.5 GB）**，总耗时仅 **`72.5s`**

![微调曲线](assets/white/05_brush_sft_val_loss.png)

---

## 十、自定义裁剪：按数量 / 按领域挑专家

### 1) 按数量快速裁剪（纯 Python 标准库，零外部依赖）

```bash
# 第一步：按 router gate.weight 行 L2 范数生成保留清单（支持任意 --keep-k，如 64 / 96 / 128）
python3 scripts/score_gates_stdlib.py \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --keep-k 96 \
  --out-json keep_96.json

# 第二步：流式裁剪、重编号 0..K-1、同步切片 gate.weight、丢弃 MTP（加 --drop-vision 可同时丢视觉塔）
python3 scripts/prune_safetensors_stdlib.py \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --keep-json keep_96.json \
  --out-dir /path/to/Qwen4-35B-A3B-FP8-96e \
  --drop-mtp
```

### 2) 按自己业务领域挑专家（自定义 JSON 格式）

`score_gates_stdlib.py` 使用的是免前向静态代理打分。如果你想按特定领域（如代码 / 数学 / 绘画）用真实校准集跑前向激活统计挑专家，只需生成同格式 JSON（键为层号字符串 `"0"`–`"39"`，值为该层要保留的旧专家 ID 列表，每层数量可不同）：

```json
{
  "0": [0, 3, 7, 12, ...],
  "1": [1, 4, 9, 15, ...],
  "39": [2, 5, 8, 19, ...]
}
```

然后直接传给 `scripts/prune_safetensors_stdlib.py --keep-json keep_custom.json ...` 即可完成零依赖流式裁剪！

### 3) 在 16GB Apple Silicon 上运行裁剪后的 MLX 模型

```bash
python3 scripts/run_qwen4_pread.py \
  --model-dir /path/to/Qwen4-35B-A3B-128e-MLX-4bit \
  --prefill-step-size 256 \
  --max-tokens 1024 \
  --prompt "你好，请用简短 JSON 自我介绍。"
```

> 注：`scripts/convert_128e_compact.py` 为早期 16GB MLX 量化内存探针骨架（已参数化 `--src`），仅用于评估量化后常驻内存占用，不含落盘导出逻辑。

---

## 十一、目录结构

```text
qwen4-16b-prune/
├── README.md                          # 完整技术报告与复现指南
├── LICENSE                            # Apache-2.0
├── keep_experts_128.json              # 40 层 × 128 保留专家索引清单
├── scripts/
│   ├── score_gates_stdlib.py          # 纯标准库专家 gate 权重评分
│   ├── prune_safetensors_stdlib.py    # 纯标准库零依赖流式裁剪与重编号
│   ├── prune_experts.py               # 通用专家裁剪脚本
│   ├── convert_128e_compact.py        # switch_mlp 4-bit affine gs=64 混合精度重算
│   ├── run_qwen4_pread.py             # 只读 os.pread() PLE 查表运行器（0 伤 SSD）
│   ├── run_mini_bench_128e.py         # 10 题迷你 Bench V2 评测
│   ├── run_pelican_detailed_macmini.py# 分块 prefill=256 长提示词运行示例
│   ├── patch_gguf_merges.py           # 修复 GGUF 247,676 条 BPE merges 与 PLE u64
│   ├── train_brush_t5_sft.py          # RTX 5060 8GB 40 层轻修复微调
│   ├── train_causal_repair_32e.py     # 32e 因果修复实验
│   ├── train_full40_repair.py         # 全 40 层修复实验
│   └── train_repair_router.py         # Router 定向修复实验
├── prompts/
│   ├── pelican_bike_free_prompt.txt
│   ├── pelican_bike_detailed_compact.txt
│   └── pelican_bike_detailed_prompt.txt
├── assets/
│   ├── bilibili_cover_qwen4_16b.png
│   ├── pelican_win2_free.svg
│   ├── pelican_128e_detailed.svg
│   └── white/                         # 7 张白底清爽架构与实验图表
└── docs/
    ├── MODEL_CARD.md                  # 魔搭社区模型卡
    └── VIDEO_SCRIPT.md                # B 站视频脚本大纲
```

---

## 许可与致谢

- 遵循 **Apache-2.0** 协议开源。
- 基于阿里通义千问开源模型 **`Qwen/Qwen4-35B-A3B-FP8`** 进行非官方社区裁剪与量化实验。
- 欢迎结合 B 站视频 **《Qwen4 不发 16B，我来发！Mac mini M4 16G 狂飙 29 tok/s》** 一起食用！
