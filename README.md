# Pan (`CeChat/pan`)

面向端侧 CPU 即时推理的新一代轻量级神经机器翻译（NMT）架构与全链路训练管线。

Pan 的工程目标明确而克制：在通用 4 核 CPU、单请求无批处理（`batch=1`）条件下实现 **>1,000 tok/s** 实时吞吐，将完整模型体积控制在 **10–20 MB（INT8）**，并通过**开源合规的多语言 LLM 序列级蒸馏**逼近大模型翻译质量，服务于浏览器扩展、本地桌面客户端及离线边缘设备。

| 核心维度 | 设计目标 | 当前沙盒 2 核 CPU 实测参考 |
| :--- | :--- | :--- |
| **INT8 权重体积** | 10–20 MB（`V=16,384`） | **8.50–12.26 MB**（跨层共享低至 **7.88 MB**） |
| **`batch=1` 端侧吞吐** | 4 核 CPU >1,000 tok/s | 2 核即达 **1,582.7–4,163.7 tok/s** |
| **蒸馏数据合规性** | 仅使用开源/商用合规多语言 LLM | 支持 OpenCode Go / Command Code / vLLM + `GLM-5.3-Flash` |
| **量化友好度** | 端到端 QAT 定型，零后训练大幅掉点 | 44 层 per-channel INT8 QAT 稳定收敛 |

## 为什么在 2026 年重做轻量级翻译模型

2019–2021 年的 [Bergamot](https://browser.mt/) 确立了端侧翻译的经典工程范式——**深编码器 + 极浅 SSRU 解码器 + 词法 Shortlist + INT8 GEMM**。但在 2026 年的硬件与模型生态下，传统 Bergamot 管线已出现明显的代际落差：

| 演进维度 | 经典 Bergamot（2019–2021） | Pan（2026） | 工程收益 |
| :--- | :--- | :--- | :--- |
| **编码器微架构** | 6 层宽网络（`d=512`）、Post-LN、ReLU | **10–12 层深瘦网络**（`d=256, d_ff=512`）、Pre-RMSNorm + RoPE + SwiGLU + DeepNorm | 同样预算下更深的语义组合能力，权重严格对齐 64B Cache Line 与 SIMD 宽度 |
| **蒸馏教师与数据** | 传统 NMT 教师 + 单路 Beam 译文 | **开源合规多语言 LLM**（如 `GLM-5.3-Flash`）多句 Batch 生成 + 启发式清洗 + **MBR / COMET-Kiwi** 重排 | 消除多模态翻译歧义，显著降低小容量学生模型的学习熵 |
| **解码器与并行度** | 2L SSRU 自回归 | **1L-SSRU + Shortlist**（默认稳态）/ **1-Step CTC** / **2-Step CTC-Refine** | 将串行 GEMV 压缩至单层或 1–2 步整句并行 GEMM |
| **量化工作流** | 训练后离线静态量化（PTQ） | **44 层 Per-Channel INT8 QAT** + EMA + 动态/静态导出 | 直接面向端侧 INT8 推理引擎定型，收敛更稳 |

## 端到端系统架构

Pan 将数据蒸馏、模型训练、量化压缩与端侧推理打通为一条可断点续传的闭环流水线：

```mermaid
flowchart TB
    subgraph S1["1. 开源合规蒸馏与限速采集 (distill_pipeline.py)"]
        A1["源语料输入 (JSONL / TSV)"] --> A2["多教师 / GLM-5.3-Flash 多句 JSON Batch 蒸馏"]
        A2 --> A3["RPM 限速器 + 增量 JSONL 断点续传 (--resume)"]
    end

    subgraph S2["2. 数据清洗与降熵提纯"]
        A3 --> B1["启发式清洗 (空值 / 源文照抄 / 长度比 / N-gram 复读检测)"]
        B1 --> B2["MBR (chrF) / COMET-Kiwi 重排与低分过滤"]
        B2 --> B3["低熵伪平行训练集 (TSV / JSONL)"]
    end

    subgraph S3["3. 深瘦模型训练与量化感知微调 (train.py)"]
        B3 --> C1["DeepThinEncoder (10-12L, d=256, Pre-RMSNorm / RoPE / SwiGLU / DeepNorm)"]
        C1 --> C2["三路解码器训练 (1L-SSRU / 1-Step CTC / 2-Step CTC-Refine)"]
        C2 --> C3["Per-Channel INT8 QAT + EMA 权重平滑"]
    end

    subgraph S4["4. 词法压缩与端侧即时推理 (shortlist_and_quant.py)"]
        C3 --> D1["词法对齐 Shortlist 构建 + INT8 量化导出"]
        D1 --> D2["端侧 CPU batch=1 实时推理 (>1,000 tok/s, 10-20 MB)"]
    end
```

## `DeepThinNMT` 模型结构与解码器选型

`model.py` 中的 `DeepThinNMT` 将 65% 以上的非词表参数集中到整句并行执行的深瘦编码器中，并在解码端提供三条可切换分支以覆盖不同的质量-延迟工作点：

```mermaid
flowchart TB
    SRC["源语言 Token 序列 (src_ids)"] --> EMB["共享词表嵌入 (Vocab=16,384, d_model=256)"]
    EMB --> ENC["DeepThinEncoder: 10-12x ThinEncoderLayer (可选每 2 层权重共享)"]

    subgraph ENCDETAIL["ThinEncoderLayer 核心算子"]
        E1["Pre-RMSNorm -> MultiHeadAttention (n_heads=8, d_head=32, RoPE)"]
        E2["Pre-RMSNorm -> SwiGLU FFN (d_ff=512) + DeepNorm 残差缩放"]
        E1 --> E2
    end

    ENC -.-> ENCDETAIL
    ENC --> MEM["编码器上下文表征 H_enc (L_src x 256)"]

    MEM --> B1["分支 A: 1L-SSRU + Lexical Shortlist (默认稳态)"]
    MEM --> B2["分支 B: 1-Step CTC (极致并行吞吐)"]
    MEM --> B3["分支 C: 2-Step CTC-Refine (并行草稿 + 条件精修)"]

    B1 --> B1D["单层自回归 SSRU + Cross-Attn + Shortlist 投影 (K=64-256)"]
    B2 --> B2D["2x 上采样投影 + 1L 双向薄层 -> CTC 折叠输出"]
    B3 --> B3D["Step 1: CTC 并行草稿 -> Step 2: 1L 双向条件精修"]

    B1D --> OUT["目标语言译文 (tgt_ids)"]
    B2D --> OUT
    B3D --> OUT
```

### 架构路线对比

| 维度 | 经典 Bergamot (Tiny/Base) | Pan `1L-SSRU`（默认） | Pan `1-Step CTC` | Pan `2-Step CTC-Refine` |
| :--- | :--- | :--- | :--- | :--- |
| **编码器结构** | 6L, `d=256/512`, Post-LN, ReLU | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm |
| **解码器结构** | 2L SSRU（自回归） | **1L SSRU**（自回归 + KV 缓存） | 2× 上采样投影 + 1L 双向薄层（非自回归） | 1L 双向草稿 + 1L 条件精修（2 步） |
| **参数量 (`V=16k`)** | ~15–20M | **11.54M**（非词表 ~7.4M） | **11.54M**（非词表 ~7.2M） | **12.33M**（非词表 ~7.9M） |
| **预估 INT8 体积** | ~16–22 MB | **11.01 MB** | **11.01 MB** | **11.76 MB** |
| **解码串行步数** | $L_{\text{tgt}}$ 步 | $L_{\text{tgt}}$ 步（单层极轻 GEMV） | **1 步**（整句并行 GEMM） | **2 步**（两次并行 GEMM） |
| **Shortlist 依赖** | 强依赖 | 强依赖（`K=64–256`，消除词表瓶颈） | 可选（整句 GEMM 分摊词表开销） | 可选（第 2 步可结合 Top-K 剪枝） |
| **长距语序重排（如 En↔Zh）** | 强 | **强**（自回归严格建模目标端依赖） | 中等（高度依赖蒸馏降熵） | 较强（第 2 步修正局部漏译与重复） |
| **端侧 CPU 定位** | 行业基线 | **质量与延迟最均衡的首选方案** | **极限低延迟与吞吐上限** | 折中探索方案（填补 CTC 质量缺口） |

## 沙盒 2 核 CPU 实测基准

以下均为已验证的沙盒环境实测结果（未外推至 4 核）：

- **测试环境**：Intel Xeon Platinum 8481C（沙盒 `2` 逻辑核，`threads=2`）、PyTorch `2.15.0+cpu`、动态 INT8 量化、`vocab=16384, d_model=256, n_heads=8, d_ff=512, dec_layers=1`、`batch=1`（`src=24 -> out=24`）、SSRU `shortlist_k=128`。

| Enc Layers | Decoder | 参数量 (M) | 预估 INT8 (MB) | Encoder (ms) | Decoder (ms) | 总延迟 (ms) | 吞吐 (tok/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 6 | SSRU | 8.92 | 8.50 | 3.46 | 8.38 | 11.84 | 2,026.7 |
| 6 | CTC | 8.92 | 8.50 | 3.53 | 2.24 | 5.76 | 4,163.7 |
| 8 | SSRU | 10.23 | 9.76 | 4.42 | 8.57 | 13.00 | 1,846.8 |
| 8 | CTC | 10.23 | 9.75 | 4.63 | 2.21 | 6.84 | 3,509.6 |
| 10 | SSRU | 11.54 | 11.01 | 5.55 | 8.43 | 13.98 | 1,717.2 |
| 10 | CTC | 11.54 | 11.01 | 5.75 | 2.26 | 8.01 | 2,996.6 |
| 12 | SSRU | 12.85 | 12.26 | 6.81 | 8.35 | 15.16 | 1,582.7 |
| 12 | CTC | 12.85 | 12.26 | 7.81 | 2.62 | 10.43 | 2,301.7 |

### 关键组件实测结论

- **跨层权重共享（`--share_enc_layers`）**：10 层 Encoder 开启每 2 层共享后，`ssru` / `ctc` 参数量由 `11.54M` 压缩至 `8.26M`（预估 INT8 `7.88 MB`）；`ctc_refine` 参数量由 `12.33M`（`11.76 MB`）压缩至 `9.05M`（`8.63 MB`）。
- **Lexical Shortlist 离线压缩实测**（3,000 对双语 Zipf 合成语料，`top_k=24, global_top_k=48`）：Held-out Token 覆盖率 **`94.15%`**，平均句级候选表长度 `156.1 / 16384`，输出投影矩阵计算量压缩 **`105.0×`**。
- **三路解码器 QAT 冒烟收敛实测**（`d=128, 6L Enc + 1L Dec`，合成短语重排任务）：
  - `ssru`（含 EMA + Checkpoint 续训 + 44 层 per-channel INT8 QAT）：Loss `4.74 → 3.74`
  - `ctc`（含 `--qat` + `--share_enc_layers`）：Loss `6.58 → 4.89`
  - `ctc_refine`（含 `--qat` + `--bf16`）：联合 Loss `13.24 → 9.76`
  - 三路均在 CPU 上零 NaN 稳定收敛。

## 快速上手

### 1. 环境安装

```bash
# 核心最小依赖（torch + numpy，即可运行全部本地冒烟、QAT 与 INT8 测速）
pip install -r requirements.txt

# 生产全链路可选依赖（16k 词表 / HF 语料与 FLORES-200 / LLM 蒸馏 / BLEU & chrF++ 评测）
pip install sentencepiece datasets openai sacrebleu
```

### 2. 1 分钟本地 CPU 冒烟与 INT8 测速

一键跑通**语料准备 → 蒸馏 → 三路解码器 QAT 冒烟训练 → INT8 统一评测**全链路（无需 GPU 与外网）：

```bash
./run_ab_experiment.sh --smoke
```

也可以按模块单独运行单文件 PoC、模块化训练冒烟或 Shortlist / 多深度 INT8 延迟扫描：

```bash
# 单文件零依赖 PoC（合成短语重排收敛 + 10L SSRU vs CTC 动态 INT8 对比）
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

# 模块化训练冒烟（1L-SSRU + EMA + QAT）
python3 train.py \
  --mode smoke \
  --decoder ssru \
  --enc_layers 6 \
  --dec_layers 1 \
  --d_model 128 \
  --d_ff 256 \
  --ema \
  --qat

# 构建词法 Shortlist 并执行 6L/8L/10L/12L × (SSRU, CTC) 动态 INT8 batch=1 扫描
python3 shortlist_and_quant.py \
  --mode both \
  --enc_layers 6 8 10 12 \
  --decoders ssru ctc \
  --vocab_size 16384 \
  --shortlist_k 128
```

### 3. 一条龙实战闭环（语料准备 → 16k 词表 → 批量蒸馏 → 三路 A/B/C 淘汰赛 → FLORES-200 评测）

#### Step 1：源语料清洗、去重与长度分层抽样（`prepare_corpus.py`）

先通过 `--dry_run` 验证本地清洗与分层抽样逻辑，再从本地文件或 HuggingFace `datasets` 生成待蒸馏源语料 TSV：

```bash
# 本地离线冒烟
python3 prepare_corpus.py --dry_run --output /tmp/pan_prepared_dry.tsv

# 从 HuggingFace 流式抽样并清洗去重（输出供 distill_pipeline.py 使用）
python3 prepare_corpus.py \
  --hf_dataset HuggingFaceFW/fineweb-edu \
  --hf_config sample-10BT \
  --hf_streaming \
  --hf_limit 200000 \
  --lang en \
  --max_samples 50000 \
  --single_col \
  --output data/mono_en.tsv
```

#### Step 2：训练 16k 共享 SentencePiece 词表（`train_spm.py`）

严格对齐 `DeepThinNMT` 特殊 Token ID 契约（`pad=0, bos=1, eos=2, unk=3`），构建 `vocab_size=16384` 双语联合词表：

```bash
# 先校验参数与 NMTConfig ID 契约（--dry_run 无需训练即可导出配置）
python3 train_spm.py \
  --input data/distilled_en_zh.tsv \
  --model_prefix data/spm_16k \
  --vocab_size 16384 \
  --dry_run

# 正式训练 16k 联合 Unigram 词表（En+Zh 推荐 character_coverage=0.9995）
python3 train_spm.py \
  --input data/distilled_en_zh.tsv \
  --model_prefix data/spm_16k \
  --vocab_size 16384 \
  --model_type unigram \
  --character_coverage 0.9995
```

#### Step 3：多句 JSON Batch 蒸馏（`distill_pipeline.py`）

先用离线 `--dry_run` 验证清洗、chrF-MBR 重排与 TSV/JSONL 导出闭环：

```bash
python3 distill_pipeline.py --dry_run --batch_sentences 4 --output_jsonl work/dry_ckpt.jsonl
```

生产蒸馏时，`distill_pipeline.py` 支持通过 OpenAI 兼容接口对接 **OpenCode Go**、**Command Code** 或本地 **vLLM / SGLang**，将 16 条源句打包为单次 JSON 请求以摊薄请求配额与延迟，并自动进行 RPM 限速与增量 JSONL 断点续传：

```bash
export OPENAI_API_KEY="<your_api_key>"

python3 distill_pipeline.py \
  --input data/mono_en.tsv \
  --api_base "https://<gateway-host>/v1" \
  --model "glm-5.3-flash" \
  --src_lang "English" \
  --tgt_lang "Chinese" \
  --batch_sentences 16 \
  --num_candidates 4 \
  --reasoning_effort low \
  --rpm 30 \
  --concurrency 4 \
  --extra_header "x-opencode-session: pan-distill-en-zh" \
  --scorer chrf_mbr \
  --output_tsv data/distilled_en_zh.tsv \
  --output_jsonl work/distill_en_zh_ckpt.jsonl \
  --resume
```

> 若网关无需自定义 Header，可省略 `--extra_header`；若需更高质量估计，安装 `unbabel-comet` 后将 `--scorer` 切换为 `comet_kiwi` 或 `hybrid`。进程中断后重复执行上述命令，`--resume` 会自动跳过 `--output_jsonl` 中已完成的 `sample_id`。

#### Step 4：Colab T4/L4 三路解码器 A/B/C 淘汰赛（`run_ab_experiment.sh`）

固定 `10L Enc (d=256, d_ff=512)`，在同份蒸馏语料与 16k 词表上依次完成 `ssru`、`ctc`、`ctc_refine` 的基础训练 + Per-Channel INT8 QAT 微调 + `eval.py` 统一评测：

```bash
DATA_TSV=/content/drive/MyDrive/pan/distilled_en_zh.tsv \
SPM_MODEL=/content/drive/MyDrive/pan/spm_16k.model \
VAL_TSV=/content/drive/MyDrive/pan/valid_en_zh.tsv \
OUT_DIR=/content/drive/MyDrive/pan/ab_exp_v1 \
./run_ab_experiment.sh
```

若仅需单路快速训练，也可使用 `colab run --gpu T4` 直接调用 `train.py`（默认启用 CUDA AMP，支持 EMA、QAT 与周期性 Checkpoint 保存）：

```bash
colab run --gpu T4 train.py -- \
  --mode train \
  --train_data data/distilled_en_zh.tsv \
  --spm_model data/spm_16k.model \
  --decoder ssru \
  --enc_layers 10 \
  --dec_layers 1 \
  --d_model 256 \
  --d_ff 512 \
  --batch_size 128 \
  --epochs 10 \
  --ema \
  --qat \
  --save_dir checkpoints/pan_10l_ssru
```

#### Step 5：FLORES-200 质量与 INT8 延迟评测（`eval.py`）

在本地 CPU 或验证机上对淘汰赛产出的 Checkpoint 执行统一 BLEU / chrF++ 质量评测与动态 INT8 `batch=1` 吞吐对比：

```bash
# 本地离线冒烟（16 条内置 EN-ZH 样例 + 动态 INT8）
python3 eval.py --dry_run --int8

# FLORES-200 devtest 正式评测（eng_Latn -> zho_Hans，加载 EMA + 动态 INT8）
python3 eval.py \
  --checkpoint /content/drive/MyDrive/pan/ab_exp_v1/ckpts/ssru_qat/best.pt \
  --use_ema \
  --spm_model /content/drive/MyDrive/pan/spm_16k.model \
  --flores200 \
  --flores_split devtest \
  --src_lang eng_Latn \
  --tgt_lang zho_Hans \
  --int8 \
  --report_json /content/drive/MyDrive/pan/ab_exp_v1/eval/ssru_flores200.json
```

## 目录结构

```text
pan/
├── README.md                    # 项目总览、架构图、实测基准与一条龙快速上手
├── AGENT.md                     # 面向 AI 编程助手的仓库约定、契约与冒烟清单
├── requirements.txt             # Python 依赖（核心最小依赖 + 可选分词/语料/蒸馏/评测分组）
├── prepare_corpus.py            # 源语料清洗、归一化去重、长度分层抽样与 HF datasets 流式拉取
├── train_spm.py                 # 16k 双语共享 SentencePiece 词表训练与 NMTConfig ID 契约校验
├── distill_pipeline.py          # OpenAI 兼容多句 JSON Batch 蒸馏、RPM 限速、断点续传与 MBR/COMET-Kiwi 重排
├── model.py                     # DeepThinNMT 核心实现（ThinEncoderLayer / SSRU / CTC / 2-Step / QATLinear）
├── train.py                     # 训练与 QAT 入口（AMP、长度分桶、EMA、Checkpoint 续训）
├── eval.py                      # 统一评测入口（BLEU/chrF++/COMET、FLORES-200、动态 INT8 batch=1 延迟基准）
├── shortlist_and_quant.py       # 词法对齐 Shortlist 构建、动态 INT8 量化与多深度 batch=1 测速
├── run_ab_experiment.sh         # 三路解码器 A/B/C 淘汰赛一键编排脚本（--smoke 与正式 Colab 模式）
├── deep_thin_nmt_poc.py         # 单文件零依赖 PoC（合成重排收敛验证 + INT8 延迟对比）
└── docs/
    ├── ARCHITECTURE.md          # 深瘦编码器、CPU 微架构分析、解码器选型与蒸馏/QAT 设计
    └── ROADMAP.md               # Phase 1–4 分阶段研发路线图（直至原生 Go/C++/WASM 引擎）
```

## 延伸文档与协作

- **深度架构与硬件微架构分析**：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 详述 GEMM vs GEMV、L2 Cache 驻留、4 核 CPU 线程同步开销及为何放弃多步扩散解码。
- **分阶段研发路线图（Phase 1–4）**：[docs/ROADMAP.md](docs/ROADMAP.md) — 从 PyTorch 验证、大规模开源蒸馏到原生 Go/C++/WASM 端侧推理引擎的里程碑规划。
- **AI 协作与开发约定**：[AGENT.md](AGENT.md) — 供 Coding Agent 快速掌握仓库模块职责、验证命令与修改约束。