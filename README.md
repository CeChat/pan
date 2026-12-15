# Pan (`CeChat/pan`)

面向端侧 CPU 极速推理的新一代轻量级神经机器翻译（NMT）模型与训练管线。

**核心目标**：在通用 4 核 CPU、单请求无批处理（`batch=1`）条件下实现 **>1,000 tok/s** 吞吐与 **\~10–20 MB** INT8 权重体积，同时借助现代多语言 LLM 序列级蒸馏逼近大模型翻译质量。

## 为什么是 Pan

经典 [Bergamot](https://www.google.com/search?q=https%3A%2F%2Fbrowser.mt%2F) 证明了「深编码器 + 极浅 SSRU 解码器 + 词法 Shortlist + INT8 GEMM」在端侧翻译中的工程统治力，但其架构与训练范式停留在 2019–2021 年（Post-LN、ReLU FFN、传统 NMT 教师、离线静态量化）。

Pan 继承 Bergamot「面向硬件微架构设计模型」的工程哲学，引入三项现代升级：

1. **深瘦现代编码器（Deep & Thin Encoder）**：以 `10–12L` 窄宽度编码器（`d_model=256`、`n_heads=8`、`d_head=32`、`d_ff=512`）替代传统 `6L × 512` 宽编码器，融合 **Pre-RMSNorm + RoPE + SwiGLU + DeepNorm 残差缩放**（可选跨层参数共享），全量权重严格对齐 64B Cache Line 与 AVX2/VNNI/NEON SIMD 宽度。

2. **LLM 教师蒸馏 + MBR 质量提纯**：使用强开源多语言 LLM 生成高流利度伪平行语料，通过启发式清洗 + **MBR / COMET-Kiwi** 重排消除多模态翻译歧义，显著降低小容量学生模型的学习熵。

3. **面向量化与 `batch=1` 延迟的极速解码**：提供 **1L SSRU + 词法 Shortlist**（默认稳态）、**1-Step CTC**（极致并行吞吐）与 **2-Step 极简精修**三种解码路径，并配合 **QAT（量化感知微调）** 直接面向 INT8/INT4 端侧推理引擎定型。

## 全链路架构

```
flowchart LR
    A["单语/平行源语料"] --> B["多语言 LLM 教师生成 (N-best 采样)"]
    B --> C["启发式清洗 + MBR / COMET-Kiwi 重排"]
    C --> D["低熵蒸馏训练集 (Sequence-Level KD)"]
    D --> E["深瘦 Encoder 训练 (Pre-RMSNorm + RoPE + SwiGLU + DeepNorm)"]
    E --> F["解码器分支: 1L-SSRU / 1-Step CTC / 2-Step Refine"]
    F --> G["QAT 量化感知微调 (FakeQuant INT8/INT4)"]
    G --> H["词法 Shortlist 构建 + INT8 权重导出"]
    H --> I["端侧 4 核 CPU 推理 (batch=1, >1000 tok/s)"]

```

## 架构路线对比

| 维度 | 经典 Bergamot (Tiny/Base) | Pan 深瘦 1L-SSRU (默认) | Pan 单步 CTC | Pan 2 步极简精修 | 
| ----- | ----- | ----- | ----- | ----- | 
| **编码器结构** | 6L, `d=256/512`, Post-LN, ReLU | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm | 
| **解码器结构** | 2L SSRU (自回归) | **1L SSRU** (自回归 + KV 缓存) | 2× 上采样投影 + 1L 双向薄层 (非自回归) | 1L 双向草稿 + 1L 条件精修 (2 步) | 
| **参数量 (`V=16k`)** | \~15–20M | **\~11.5M** (非词表 \~7.4M) | **\~11.4M** (非词表 \~7.2M) | **\~12.1M** (非词表 \~7.9M) | 
| **INT8 体积 (`V=16k`)** | \~16–22 MB | **\~12 MB** | **\~12 MB** | **\~13 MB** | 
| **解码串行步数** | $L_{\text{tgt}}$ 步 | $L_{\text{tgt}}$ 步 (单层极轻 GEMV) | **1 步** (整句并行 GEMM) | **2 步** (两次并行 GEMM) | 
| **Shortlist 依赖** | 强依赖 (压缩 Softmax) | 强依赖 (`K=64–256`, 消除词表瓶颈) | 可选 (整句 GEMM 分摊词表开销) | 可选 (第 2 步可结合 Top-K 剪枝) | 
| **长距语序重排 (如 En↔Zh)** | 强 | **强** (自回归严格建模目标端依赖) | 中等 (高度依赖蒸馏降熵) | 较强 (第 2 步修正局部漏译与重复) | 
| **`batch=1` 4 核 CPU 定位** | 行业基线 | **质量/延迟最均衡的首选方案** | **极限低延迟 / 超高吞吐上限** | 折中探索方案 (填补 CTC 质量缺口) | 

> 更底层的微架构分析（GEMM vs GEMV、L2 Cache 驻留、线程同步与多步扩散为何在 4 核 CPU 上不划算）见 [docs/ARCHITECTURE.md](https://www.google.com/search?q=docs%2FARCHITECTURE.md)。

## 目录结构

```
pan/
├── README.md                    # 项目总览、架构对比与快速上手
├── requirements.txt             # Python 依赖（PyTorch / SentencePiece / 评测工具）
├── model.py                     # Pan 核心模型定义（DeepThinEncoder / SSRU / CTC / 2-Step）
├── train.py                     # 训练与 QAT 入口（支持 AMP bf16/fp16、长度分桶、蒸馏数据读取）
├── distill_pipeline.py          # LLM 教师批量生成、启发式清洗与 MBR / COMET-Kiwi 重排管线
├── shortlist_and_quant.py       # 词法对齐 Shortlist 构建、动态 INT8 量化与多深度 batch=1 测速
├── deep_thin_nmt_poc.py         # 单文件零依赖 PoC（合成重排收敛验证 + INT8 延迟对比）
└── docs/
    ├── ARCHITECTURE.md          # 深瘦编码器、CPU 微架构分析、解码器选型与蒸馏/QAT 设计
    └── ROADMAP.md               # Phase 1–4 分阶段研发路线图（直至原生 Go/C++/WASM 引擎）

```

## 快速上手

### 1. 环境安装

```
pip install -r requirements.txt

```

### 2. 本地 CPU 冒烟测试（验证收敛与延迟）

使用单文件 PoC 在本地 CPU 上完成合成语序重排（模拟 En↔Zh 短语换序）收敛验证及 `1L-SSRU` vs `1-Step CTC` 生产级尺寸 INT8 延迟对比：

```
python3 deep_thin_nmt_poc.py \
  --mode both \
  --decoder compare \
  --enc_layers 10 \
  --dec_layers 1 \
  --d_model 256 \
  --d_ff 512 \
  --vocab_size 16384 \
  --shortlist_k 128 \
  --num_threads 4

```

若使用模块化训练入口进行本地冒烟验证：

```
python3 train.py --smoke_test --decoder ssru --enc_layers 10 --dec_layers 1 --d_model 256 --d_ff 512

```

### 3. Colab CLI 一键 GPU 训练

通过 Colab CLI 在 T4 / L4 GPU 上直接拉起训练（开启 `bf16`/`fp16` 混合精度与长度分桶）：

```
# 单文件 PoC 验证
colab run --gpu T4 deep_thin_nmt_poc.py -- --mode both --decoder compare --bf16

# 模块化正式训练（1L-SSRU）
colab run --gpu T4 train.py -- \
  --decoder ssru \
  --enc_layers 10 \
  --dec_layers 1 \
  --d_model 256 \
  --d_ff 512 \
  --batch_size 128 \
  --bf16

```

### 4. 蒸馏管线与 INT8 Shortlist 多深度测速

```
# 离线验证 LLM 蒸馏全链路（生成 -> 启发式清洗 -> chrF/COMET-Kiwi MBR 重排 -> 导出 TSV/JSONL）
python3 distill_pipeline.py --dry_run

# 构建词法 Shortlist 并执行 6L/8L/10L/12L × (SSRU, CTC) 动态 INT8 batch=1 延迟扫描
python3 shortlist_and_quant.py \
  --mode both \
  --enc_layers 6 8 10 12 \
  --decoders ssru ctc \
  --vocab_size 16384 \
  --shortlist_k 128

```

## 基准测试（实测数据）

> 以下区域用于记录集成测试与沙盒环境实测结果（`batch=1`，4 核 CPU，源句 24 tokens → 目标句 \~24 tokens）。

测试环境：Intel Xeon Platinum 8481C（沙盒 `2` 逻辑核，`threads=2`）、PyTorch `2.15.0+cpu`、动态 INT8 量化、`vocab=16384, d_model=256, n_heads=8, d_ff=512, dec_layers=1`、`batch=1`（`src=24 -> out=24`）、SSRU `shortlist_k=128`。

| Enc Layers | Decoder | 参数量 (M) | 预估 INT8 (MB) | Encoder (ms) | Decoder (ms) | 总延迟 (ms) | 吞吐 (tok/s) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| 6 | SSRU | 8.92 | 8.50 | 3.46 | 8.38 | 11.84 | 2,026.7 | 
| 6 | CTC | 8.92 | 8.50 | 3.53 | 2.24 | 5.76 | 4,163.7 | 
| 8 | SSRU | 10.23 | 9.76 | 4.42 | 8.57 | 13.00 | 1,846.8 | 
| 8 | CTC | 10.23 | 9.75 | 4.63 | 2.21 | 6.84 | 3,509.6 | 
| 10 | SSRU | 11.54 | 11.01 | 5.55 | 8.43 | 13.98 | 1,717.2 | 
| 10 | CTC | 11.54 | 11.01 | 5.75 | 2.26 | 8.01 | 2,996.6 | 
| 12 | SSRU | 12.85 | 12.26 | 6.81 | 8.35 | 15.16 | 1,582.7 | 
| 12 | CTC | 12.85 | 12.26 | 7.81 | 2.62 | 10.43 | 2,301.7 | 

* **跨层权重共享（`--share_enc_layers`）**：10 层 Encoder 开启每 2 层共享后，`ssru`/`ctc` 参数量可由 `11.54M` 压缩至 `8.26M`（预估 INT8 `7.88 MB`），`ctc_refine` 由 `12.33M`（`11.76 MB`）压缩至 `9.05M`（`8.63 MB`）。

* **Lexical Shortlist 离线压缩实测**（3,000 对双语 Zipf 合成语料，`top_k=24, global_top_k=48`）：Held-out Token 覆盖率 `94.15%`，平均句级候选表长度 `156.1 / 16384`，输出投影矩阵计算量压缩 **`105.0×`**。

* **CPU 冒烟收敛实测**（`d=128, 6L Enc + 1L Dec`，合成短语重排任务）：`ssru`（含 EMA + Checkpoint 续训 + 44 层 per-channel INT8 QAT）Loss `4.74 → 3.74`；`ctc`（含 `--qat` + `--share_enc_layers`）Loss `6.58 → 4.89`；`ctc_refine`（含 `--qat` + `--bf16`）联合 Loss `13.24 → 9.76`，全部零 NaN 稳定收敛。

## 文档导航

* 深度架构与硬件微架构分析：[docs/ARCHITECTURE.md](https://www.google.com/search?q=docs%2FARCHITECTURE.md)

* 分阶段研发路线图（Phase 1–4）：[docs/ROADMAP.md](https://www.google.com/search?q=docs%2FROADMAP.md)