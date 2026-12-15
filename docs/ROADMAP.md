# Pan 研发路线图（Roadmap）

> **文档版本**：v2.0（2026-12-15）｜**适用仓库**：`CeChat/pan`  
> 本文档定义 Pan 从 CPU 架构验证到原生 SIMD 推理引擎落地的四个演进阶段。每个阶段均设有**硬性定量验收闸门（Exit Criteria）**——覆盖翻译质量（FLORES-200 COMET / chrF++）、INT8 体积红线与 4 核 CPU `batch=1` P50/P95 延迟——未达标不得进入下一阶段。

---

## 阶段演进总览

```mermaid
flowchart LR
    P1["Phase 1: CPU 架构与收敛 PoC (已完成核心骨架与沙盒冒烟)"] --> G1{"Gate 1: 零 NaN 收敛 / INT8 ≤14 MB"}
    G1 --> P2["Phase 2: Colab 百万级蒸馏与 A/B 淘汰赛 (SSRU vs CTC vs Refine)"]
    P2 --> G2{"Gate 2: FLORES-200 COMET +1.5 / 选定主力拓扑"}
    G2 --> P3["Phase 3: QAT INT8/INT4 定型与多语对量产 (Shortlist 调优)"]
    P3 --> G3{"Gate 3: QAT ΔCOMET <0.2 / 整包 10–20 MB"}
    G3 --> P4["Phase 4: .pan 二进制导出与纯 Go / C++ / WASM SIMD 引擎"]
    P4 --> G4{"Gate 4: 4 核 batch=1 >1,000 tok/s (P50 <24 ms) / ΔCOMET <0.05"}
```

---

## Phase 1：CPU 架构与收敛 PoC（当前阶段）

**核心目标**：在不依赖大规模算力的前提下，跑通深瘦编码器 + 三分支解码器的完整代码闭环，验证梯度稳定性、合成重排收敛性与端侧体积/延迟数量级。

### 关键交付物
- [x] **单文件零依赖 PoC（`deep_thin_nmt_poc.py`）**：完成 Pre-RMSNorm + RoPE + SwiGLU + DeepNorm 10L 编码器，支持 `1L-SSRU` 与 `1-Step CTC` 一键对比。
- [x] **模块化生产骨架**：完成 `model.py`（含 `ssru`/`ctc`/`ctc_refine`、`share_enc_layers`、Per-Channel STE `QATLinear`）、`train.py`、`distill_pipeline.py`（多句 JSON 批蒸馏 + 启发式清洗 + ChrF-MBR / COMET-Kiwi + JSONL 断点续传）与 `shortlist_and_quant.py`。
- [x] **沙盒 CPU 冒烟与基线测速**：已在 Intel Xeon Platinum 8481C（2 逻辑核）完成 6L–12L 动态 INT8 测速、Lexical Shortlist 压缩验证（覆盖率 `94.15%`，投影计算量压缩 `105.0×`）及三分支零 NaN 收敛验证，结果回填至 `README.md`。
- [ ] **Colab CLI 一键训练冒烟**：在 Colab 免费 T4 上验证 `train.py --fp16` 与 `distill_pipeline.py --model glm-5.3-flash --reasoning_effort low` 端到端链路畅通。

### 定量验收闸门（Gate 1）

| 验收维度 | 硬性指标 | 当前状态 / 实测值 |
| :--- | :--- | :--- |
| **训练稳定性** | 合成语序重排任务下 `ssru`、`ctc`、`ctc_refine`（含 `--qat`）全部零 NaN 稳定收敛 | **已达标**（Loss 稳定下降：`ssru 4.74→3.74`、`ctc 6.58→4.89`、`ctc_refine 13.24→9.76`） |
| **INT8 体积红线** | 生产词表 `V=16,384` 下，`10L-SSRU` / `10L-CTC` 预估 INT8 体积 `<= 14.0 MB`（共享层模式 `<= 9.0 MB`） | **已达标**（`11.01 MiB`；开启 `share_enc_layers` 后 `7.88 MiB`） |
| **CPU `batch=1` 基线** | PyTorch Dynamic INT8 参考实现（`src=24→24`）吞吐 `> 1,000 tok/s`（P50 `< 24 ms`） | **已达标**（2 核沙盒实测：`10L-SSRU 13.98 ms / 1,717 tok/s`，`10L-CTC 8.01 ms / 2,997 tok/s`） |

---

## Phase 2：Colab GPU 百万级蒸馏与 A/B 淘汰赛

**核心目标**：在真实语对（首发 `En↔Zh`，随后扩展 `En↔Ja` / `En↔De`）上构建 `2M–5M` 高纯度 LLM 蒸馏语料，在统一预算与评测协议下完成三种解码器的科学 A/B 对比，锁定生产主力拓扑。

### 关键交付物
- **百万级蒸馏数据集**：使用 `GLM-5.3-Flash`（`--reasoning_effort low`，API 批蒸馏）与/或本地 vLLM `Gemma 4 12B/26B` 合成 `2M–5M` 候选池，经 `HeuristicFilter` + `HybridMBRCometReranker` 提纯后训练专属 SentencePiece Unigram 词表（对照 `V=16,384` 与 `V=32,768`）。
- **统一 A/B 对照实验矩阵**（Colab L4/A100，`bf16` + 长度分桶）：
  1. `Pan-10L-1L-SSRU`（`d=256, d_ff=512`）
  2. `Pan-10L-1Step-CTC`（`2×` 上采样 + 1L 双向薄层）
  3. `Pan-10L-2Step-Refine`（1L 草稿 + 1L 条件精修）
  4. 外部对照基线：同体积经典 Bergamot Tiny/Base 模型
- **三档句长延迟报告**：在标准 4 核 CPU、`batch=1` 下实测短句（8 tok）、常规句（24 tok）与长句（64 tok）的 P50 / P95 延迟与 tok/s。

### 定量验收闸门（Gate 2）

| 验收维度 | 硬性指标（以首发 `En↔Zh` FLORES-200 `devtest` 为准） |
| :--- | :--- |
| **FLORES-200 COMET (`wmt22-comet-da`)** | 主力模型（预期 `10L-1L-SSRU`）相对同体积 Bergamot 基线 **`+1.5` COMET 以上**（目标绝对值 `>= 82.0`）；`1-Step CTC` 或 `2-Step Refine` 与 `1L-SSRU` 落差 `<= 1.2` COMET |
| **FLORES-200 chrF++** | 主力模型相对同体积 Bergamot 基线 **`+2.0` chrF++ 以上**，无明显漏译/复读退化 |
| **INT8 体积红线** | 主力模型纯权重 INT8 体积 **`<= 16.0 MB`**（`V=16,384` 目标 `<= 12.5 MB`） |
| **4 核 CPU `batch=1` 延迟（PyTorch/ONNX INT8）** | 常规 24-token 句：`1L-SSRU` **P50 `<= 28 ms` / P95 `<= 38 ms`**；`1-Step CTC` **P50 `<= 15 ms` / P95 `<= 22 ms`** |

---

## Phase 3：QAT INT8 / INT4 定型与多语对规模化

**核心目标**：通过 QAT 尾段微调消除量化精度折损，完成词法 Shortlist 极致调优，探索 `W4A8` 超轻量边界，并量产首批 6 个标准语对模型包。

### 关键交付物
- **QAT 生产定型权重**：对 Phase 2 胜出拓扑执行最后 `10–15%` 步数 Per-Channel Weight INT8 QAT 微调，压制 SwiGLU 激活离群值。
- **紧凑二进制词法 Shortlist**：结合 `eflomal` / `fast_align` 词对齐与教师注意力先验生成短列表，完成 `K=64 / 128 / 256` 质量-延迟扫描，默认锁定 `K=128` 零掉点配置。
- **W4A8（Group-wise INT4）压缩探索**：验证 `group_size=32/64` INT4 权重 + INT8 激活，探索将完整单语对压缩至 **`6–8 MB`**（适配移动端/MCU）。
- **首批 6 语对标准化发布**：`en-zh`、`zh-en`、`en-ja`、`ja-en`、`en-de`、`en-fr`，附完整 FLORES-200 评测卡与 SHA-256 校验清单。

### 定量验收闸门（Gate 3）

| 验收维度 | 硬性指标 |
| :--- | :--- |
| **QAT 量化无损性（FLORES-200）** | QAT INT8 相对 FP16/BF16 参考模型：**`ΔCOMET < 0.20`** 且 **`ΔchrF++ < 0.30`**；接入 `K=128` Shortlist 后额外 **`ΔCOMET < 0.10`** |
| **单语对打包体积红线** | 完整发布包（INT8 权重 + SentencePiece 词表 + 压缩 Shortlist）严格控制在 **`10–20 MB`**；超轻量 `W4A8` / 共享层分支 **`<= 8.0 MB`** |
| **4 核 CPU `batch=1` 延迟（导出前参考）** | `K=128` Shortlist 启用后，24-token 句解码阶段延迟较全词表下降 **`>= 3.0×`**，端到端 P50 **`<= 24 ms`** / P95 **`<= 34 ms`** |

---

## Phase 4：`.pan` 二进制权重导出与原生 SIMD 引擎对接

**核心目标**：彻底剥离 Python / PyTorch 运行时开销，通过统一的 64B 对齐二进制容器格式 `.pan` 将模型零拷贝接入纯 Go、C++20 与 WebAssembly SIMD128 原生推理引擎，兑现 4 核 CPU `batch=1` **>1,000 tok/s** 的终极工程指标。

### 4.1 `.pan` v1 二进制权重对接规范

为使纯 Go（`CGO_ENABLED=0` + Plan 9 汇编）、C++20 与浏览器 WASM 引擎共享单一权威权重产物，`.pan` 文件采用**小端序、64 字节对齐、支持零拷贝 `mmap` 与 Go `fs.FS` 嵌入**的分段布局：

| 段偏移 / 区域 | 对齐要求 | 二进制结构与字段约定 |
| :--- | :---: | :--- |
| **1. Fixed Header (64 B)** | `64 B` | `magic[8] = "PAN1\0\0\0\0"`、`format_ver (u32)`、`flags (u32, 含 W8A8_PER_CH / W4A8_G32 / TIED_EMB / SHARE_ENC)`、`n_tensors (u32)`、`config_offset/len (u64)`、`spm_offset/len (u64)`、`shortlist_offset/len (u64)`、`tensor_dir_offset (u64)`、`header_crc32 (u32)` |
| **2. Model Config JSON** | `64 B` | 完整序列化 `NMTConfig`（`vocab_size`, `d_model`, `n_heads`, `d_ff`, `enc_layers`, `dec_layers`, `decoder_type`, `share_enc_layers`, `ctc_upsample`, `ctc_refine_layers`, `rope_base`, `pad_id`, `bos_id`, `eos_id`, `unk_id`） |
| **3. Embedded SentencePiece** | `64 B` | 原始 SentencePiece `.model` 二进制流，支持单文件离线加载，无需外部词表路径依赖 |
| **4. Compressed Shortlist** | `64 B` | CSR 紧凑结构：`global_top_k (u16[G])` + `row_offsets (u32[V+1])` + `col_ids (u16[NNZ])`，推理时按源句去重合并并 64-对齐裁剪至 `K` |
| **5. Tensor Directory** | `64 B` | 每条记录含：`name_hash / name`、`dtype`（`INT8_SYM_CH` / `INT4_G32` / `FP32`）、`ndim`、`shape[4]`、`data_offset`、`scale_offset`、`nbytes` |
| **6. Tensor Payload** | **`64 B` 强对齐** | 权重与缩放因子分离存储，满足直接 `mmap` 映射给 AVX2 / AVX-512 / NEON / WASM SIMD 向量加载指令 |

#### 数值与量化契约（跨引擎一致性核心）
1. **Per-Channel 对称 INT8 权重**：严格对齐 `model.py` 中 `fake_quant_per_channel_int8` 定义——每输出通道存 `int8[out, in]`（范围 `[-127, 127]`）与对应 `fp32[out]` 的 `scale = max(|W_row|) / 127.0`；反量化公式为 $\hat{W}_{i,j} = q_{i,j} \cdot \text{scale}_i$。
2. **Tied Embedding 单份存储**：仅存储一份 `embed.weight`（Per-Row INT8 + `fp32[V]` scales），同时服务于输入查表、全词表 `lm_head` 以及 Shortlist 子矩阵 gather。
3. **FP32 保护张量**：所有 `RMSNorm.weight`、`SSRU.proj.bias` 均以原始 `FP32` 存储；RoPE 三角表由引擎按 `rope_base` 启动时预计算，不占文件体积。
4. **ISA 微核重排策略**：`.pan` 磁盘格式保持平台无关的行主序（Row-Major），由各原生引擎在加载阶段（`< 10 ms`）一次性按目标微核完成内存重排（如 x86 AVX-512 `VNNI vpdpbusd` 4-byte 分组、ARM64 `I8MM SMMLA` `2×8×2` 分块、WASM `i32x4.dot_i16x8_s`），兼顾单文件分发与峰值 SIMD 利用率。

### 4.2 目标原生推理引擎交付物
- **纯 Go 零 CGO 引擎（`package pan`）**：`CGO_ENABLED=0` + Plan 9 汇编 SIMD 微核（运行时自动探测 AVX-512 VNNI / AVX2 / ARM64 NEON SDOT 并保留纯 Go 回退）；编码器采用 4 核持久化无锁 `WorkerPool`，`1L-SSRU` 小算子采用单核内联执行；暴露极简流式/单句 API 与可选 HTTP `DynamicBatcher`。
- **C++20 轻量推理库**：零第三方重依赖，支持 `mmap` 加载 `.pan`，供桌面客户端与移动端（iOS/Android JNI）集成。
- **WebAssembly SIMD128 产物**：编译为单 `.wasm` + 浏览器 Cache API / OPFS 缓存 `.pan`，支持纯前端离线毫秒级网页与实时字幕翻译。
- **黄金数值校验集（`golden_vectors.bin`）**：随导出脚本生成固定测试句的 Encoder 隐藏态、Step-0 Logits 与贪心输出序列，纳入 Go / C++ / WASM 的 CI 回归测试。

### 定量验收闸门（Gate 4）

| 验收维度 | 硬性指标（最终发布红线） |
| :--- | :--- |
| **跨运行时数值等价性** | 原生引擎（Go / C++ / WASM）与 PyTorch QAT 参考实现相比：Encoder 隐藏态 Cosine Similarity **`> 0.999`**、测试集贪心输出 Token 一致率 **`> 99.5%`**、FLORES-200 **`ΔCOMET < 0.05`** |
| **冷启动与体积红线** | `.pan` 容器元数据开销 **`< 1%`**，整包体积维持 **`10–20 MB`**；`mmap` 加载 + 微核重排冷启动时间 **`< 20 ms`** |
| **4 核 CPU `batch=1` 延迟（`1L-SSRU`）** | 通用 4 核 x86-64（AVX2/VNNI）与 ARM64（Apple Silicon / NEON SDOT）实测 24-token 句：**吞吐 `> 1,000 tok/s`**，**P50 `< 24 ms`**，**P95 `< 32 ms`** |
| **4 核 CPU `batch=1` 延迟（`1-Step CTC`）** | 同环境实测 24-token 句：**吞吐 `> 2,000 tok/s`**，**P50 `< 12 ms`**，**P95 `< 18 ms`** |
