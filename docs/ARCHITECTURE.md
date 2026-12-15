# Pan 技术架构白皮书

> **文档版本**：v2.0（2026-12-15）｜**代码基线**：`CeChat/pan`（`model.py` / `distill_pipeline.py` / `train.py` / `shortlist_and_quant.py`）  
> **目标规格**：通用 4 核 CPU、`batch=1` 实时吞吐 **>1,000 tok/s**、单语对 INT8 体积 **10–20 MB**，以现代多语言 LLM 序列级蒸馏逼近大模型翻译质量。

---

## 1. 深瘦编码器与 `DeepThinNMT` 模型拓扑

> **核心结论**：在 6–9 MB 非词表参数预算下，将编码器从「浅宽（`6L × 512`）」重构为「深瘦（`10–12L × 256`）」，可把中英等长距语序重排压力完全吸收到高算术强度的编码阶段，使 `1L` 极浅解码器或单步并行 CTC 在不明显掉点的前提下成立。

### 1.1 `DeepThinNMT` 内部张量流图

下图完整映射 `model.py` 中 `DeepThinNMT` 的前向计算图，包含词表共享初始化、Pre-RMSNorm + RoPE + SwiGLU + DeepNorm 编码栈、可选跨层参数共享，以及 `ssru` / `ctc` / `ctc_refine` 三条可切换解码分支：

```mermaid
flowchart TB
    SRC["src_ids: [B, T_src]"] --> EMB["Tied Embedding: [V=16384, 256] (std=0.02, pad_id=0 归零)"]
    EMB --> H0["源端隐藏态: [B, T_src, 256]"]

    subgraph ENC["Deep & Thin Encoder (默认 N=10 层, 可选 share_enc_layers 每 2 层共享权重)"]
        direction TB
        H0 --> N1["Pre-RMSNorm"]
        N1 --> MHA["Multi-Head Attention (8 Heads × d_head=32) + RoPE"]
        MHA --> R1["DeepNorm 残差叠加: x + (1/sqrt(2N)) · Attn"]
        H0 --> R1
        R1 --> N2["Pre-RMSNorm"]
        N2 --> FFN["SwiGLU FFN: w_gate_up(256→1024) → SiLU·Up → w_down(512→256)"]
        FFN --> R2["DeepNorm 残差叠加: x + (1/sqrt(2N)) · FFN"]
        R1 --> R2
        R2 --> LOOP{"循环执行 N 次 (share=True 时索引 layer_idx // 2)"}
        LOOP --> ENORM["enc_norm (RMSNorm) → enc_out: [B, T_src, 256]"]
    end

    ENORM --> BRANCH{"decoder_type 路由"}

    subgraph B1["分支 A: ssru (默认稳态, 1L 自回归)"]
        direction TB
        KV["预计算 Cross-Attn K/V 缓存 (GEMM)"]
        TGT["tgt_in_ids → Tied Embed: [B, T_tgt, 256]"] --> D1["Pre-RMSNorm → SSRU 遗忘门递归: c_t = f_t⊙c_{t-1} + (1-f_t)⊙u_t"]
        D1 --> D2["Pre-RMSNorm → Cross-Attn (复用 KV 缓存) + SwiGLU FFN"]
        KV --> D2
        D2 --> DN1["dec_norm → [B, T_tgt, 256]"]
        DN1 --> SL["Tied lm_head / Lexical Shortlist (K=64–256)"]
        SL --> OUT1["SSRU Logits: [B, T_tgt, V 或 K]"]
    end

    subgraph B2["分支 B: ctc (极限吞吐, 1-Step 并行)"]
        direction TB
        UP1["ctc_upsample_proj (2×): [B, 2·T_src, 256]"] --> CL1["ctc_layers (ThinEncoderLayer + RoPE, res_scale=1.0)"]
        CL1 --> DN2["dec_norm → Tied lm_head"]
        DN2 --> OUT2["Step-1 Logits: [B, 2·T_src, V] → ctc_collapse"]
    end

    subgraph B3["分支 C: ctc_refine (2-Step 迭代精修)"]
        direction TB
        UP2["Step 1: _ctc_step1 → h1 + logits1"] --> ARG["argmax(logits1.detach) → draft_ids → Tied Embed → draft_emb"]
        UP2 --> CAT["concat([h1, draft_emb]): [B, 2·T_src, 512]"]
        ARG --> CAT
        CAT --> FUSE["refine_fuse (512→256) → refine_layers (RoPE) → refine_norm"]
        FUSE --> OUT3["Step-2 Logits: [B, 2·T_src, V] → ctc_collapse"]
    end

    BRANCH -- "ssru" --> KV
    BRANCH -- "ssru" --> TGT
    BRANCH -- "ctc" --> UP1
    BRANCH -- "ctc_refine" --> UP2
```

### 1.2 深瘦编码器的核心工程组件

Pan 编码器抛弃了原始 Transformer 与初代 Bergamot 的 Post-LN / 绝对正弦位置编码 / ReLU FFN 组合，改用面向深度收敛与端侧 SIMD 友好的现代轻量模块：

1. **深度优先的参数分配**：Transformer 单层参数量按 $O(d_{\text{model}}^2)$ 增长，按层数 $N$ 线性增长。将 `d_model` 从 `512` 减半至 `256` 后，单层参数量压缩至原来的 $1/4$（仅 `0.656M`），同等参数预算即可堆叠 `10–12` 层深度，充分完成跨语言句法重排与多跳（multi-hop）语义路由。
2. **Pre-RMSNorm**：去除 LayerNorm 的均值中心化步骤，仅保留均方根归一化，减少一次全局归约（reduction）与访存带宽占用；同时保证 10–12 层深网络在前向与反向传播中的梯度通畅。
3. **RoPE（旋转位置编码）**：直接对 `Q/K` 施加相对位置复数旋转，不引入额外可学习位置表参数，具备良好的长句外推能力，并同步复用于 `ctc` / `ctc_refine` 上采样后的 `2·T_src` 序列（预计算缓存长度 `max_len * ctc_upsample`）。
4. **SwiGLU FFN（`d_ff = 2 × d_model = 512`）**：在窄维度下提供比 ReLU 更强的非线性门控特征选择；实现上将 `w_gate` 与 `w_up` 融合为单次线性投影 `w_gate_up (256 → 1024)`，减少一次 GEMM/GEMV 调度开销。
5. **DeepNorm 残差缩放**：为避免 10–12 层深瘦编码器在训练初期出现激活方差膨胀，编码层残差支路显式乘以 $\alpha = \frac{1}{\sqrt{2N_{\text{enc}}}}$（`N=10` 时 $\alpha \approx 0.2236$），大幅降低学习率 Warmup 调参敏感度。
6. **权重共享与初始化约束**：
   - **Tied Embeddings All**：源词表、目标词表与 `lm_head` 共享同一份 `[V, d_model]` 矩阵（`V=16,384, d=256` 仅占 `4.19M` 参数），初始化采用 `N(0, 0.02^2)` 并强制将 `pad_id=0` 行清零，防止初始 Logits 方差过大导致梯度尖峰。
   - **可选跨层参数共享（`share_enc_layers=True`）**：每 2 层编码器共享一组物理权重（10 层逻辑深度仅存 5 组物理层），可将 `10L-SSRU` / `10L-CTC` 总参数从 `11.54M` 压至 `8.26M`（INT8 约 `7.88 MB`），面向 <8 MB 超轻量客户端或嵌入式 MCU 场景。

### 1.3 硬件 SIMD 与 Cache Line 对齐原则

Pan 的每一项张量维度均为 **32 与 64 的整数倍**，消除 x86-64 与 ARM64 向量化内核中的标量尾部循环（tail loop）：

| 维度参数 | Pan 默认值 | 硬件微架构对齐意义 |
| :--- | :---: | :--- |
| `d_model` | `256` | INT8 下单行恰好 `256 B = 4 × 64 B`（4 条完整 Cache Line），对齐访问零跨行惩罚 |
| `n_heads` | `8` | 4 核 CPU 上每核恰好分配 2 个 Head，负载均衡无余数 |
| `d_head` | `32` | FP32 下占 `128 B`（4× AVX2 YMM / 2× AVX-512 ZMM / 8× NEON）；INT8 下占 `32 B`（1× AVX2 / 2× NEON） |
| `d_ff` | `512` | 融合 `w_gate_up` 输出 `1024`，完美匹配 AVX-512 `VNNI (vpdpbusd)` 与 ARM64 `I8MM (SMMLA)` 微核分块 |
| `vocab_size` | `16,384` (或 `32,768`) | 配合词法 Shortlist 裁剪至 `K=64–256`（64 对齐），使输出层 GEMV 完整驻留 L1d/L2 Cache |

---

## 2. `batch=1` CPU 微架构分析与解码器选型

> **核心结论**：在端侧 4 核 CPU `batch=1` 实时翻译中，编码器是计算受限的高密度 GEMM，而自回归解码器是带宽受限的低算术强度 GEMV；因此必须把计算尽量留在编码器，并将解码器每步工作集锁死在单核 L2 Cache（`< 0.85 MB`）内，同时明确放弃高 FLOPs 的多步离散扩散方案。

### 2.1 `batch=1` CPU 微架构执行对比图

```mermaid
flowchart TB
    subgraph S1["阶段 1: Deep & Thin Encoder (整句 GEMM, 4 核并行)"]
        direction LR
        E_IN["输入矩阵 X: [24, 256]"] --> E_OP["4 核按输出通道分块并行 GEMM (算术强度 ~48 Ops/Byte)"]
        E_OP --> E_CACHE["10 层权重 ~6.56 MB 常驻共享 L3, 喂饱 AVX2/VNNI/NEON 流水线"]
    end

    subgraph S2["阶段 2A: 1L-SSRU + Shortlist (单核 L2 驻留 GEMV)"]
        direction LR
        R_IN["单步向量 x_t: [1, 256]"] --> R_OP["单核内联执行 (规避 2–5 μs 多核 Barrier 同步开销)"]
        R_OP --> R_CACHE["1L SSRU (~0.79 MB) 锁死 L2 + Shortlist K=128 (~33 KB) 锁死 L1d"]
    end

    subgraph S3["阶段 2B: 1-Step CTC (全程 GEMM, 4 核并行)"]
        direction LR
        C_IN["2× 上采样矩阵: [48, 256]"] --> C_OP["单步整句并行 GEMM (彻底消灭 GEMV 与串行长尾)"]
        C_OP --> C_CACHE["理论吞吐 2–3× 于 SSRU (依赖 LLM 单模态蒸馏压低条件熵)"]
    end

    subgraph S4["反面对照: 多步离散扩散 / 迭代 NAT (T ≥ 8, 明确否决)"]
        direction LR
        D_IN["每步全序列 [L, 256] × T 次迭代"] --> D_OP["每步执行双向自注意力 + FFN (总 FLOPs 为 1L-SSRU 的 4–10×)"]
        D_OP --> D_CACHE["重复流式扫描权重驱逐 L2 + T 次全序列同步 → 4 核 CPU 延迟全面劣势"]
    end

    S1 --> S2
    S1 --> S3
    S1 -. "架构淘汰" .-> S4
```

### 2.2 算术强度与 L2/L3 Cache 工作集测算

设权重矩阵 $W \in \mathbb{R}^{M \times K}$（INT8 占 $MK$ 字节）：
- **编码器（GEMM）**：整句输入 $X \in \mathbb{R}^{L \times K}$（典型 $L=24$），权重每加载一次复用 $L$ 次，算术强度约 $2L \approx 48\text{ Ops/Byte}$，受制于 SIMD 峰值算力。
- **自回归解码器（GEMV）**：每步输入仅 $x_t \in \mathbb{R}^{1 \times K}$，算术强度骤降至 **~2 Ops/Byte**，完全受制于缓存/内存带宽。

以默认配置（`10L Enc + 1L SSRU, d=256, d_ff=512, V=16,384`，总计 `11.54M` 唯一参数 / `11.01 MiB` INT8）测算工作集：

| 模块 | 唯一参数量 | INT8 体积 | 缓存驻留行为（主流 4 核 CPU） |
| :--- | :---: | :---: | :--- |
| 单层 `ThinEncoderLayer` | `0.656M` | **~0.63 MiB** | 逐层流式执行，单层完全驻留 L2/L3 |
| 10 层编码器合计 | `6.559M` | **~6.25 MiB** | 整套编码器常驻 4 核共享 L3（4–16 MB），零 DRAM 抖动 |
| **1L `SSRUDecoderLayer`** | `0.788M` | **~0.75 MiB** | **整层解码器常驻单核 L2/SLC**，24 步自回归几乎零主存访问 |
| 词法 Shortlist (`K=128`) | `0.033M` | **~32 KiB** | **完全常驻 L1d Cache**（32–64 KiB） |
| 全词表 `lm_head` (`V=16,384`) | `4.194M` | ~4.00 MiB | 若无 Shortlist，每步扫描 4 MiB 将直接驱逐 L2 中的解码器权重 |

### 2.3 线程同步开销与四类解码路线对比

在 `batch=1` 下，一次 `256 × 256` INT8 GEMV 仅需 `65,536` 次乘加，单核 AVX2/VNNI 执行耗时仅 **~1–2 μs**；若强行触发 4 核 OpenMP `parallel for`，线程唤醒与 barrier 同步开销（约 `2–5 μs`）反而大于计算本身。因此原生引擎对编码器采用 **4 核输出通道分块并行**，对 1L-SSRU 解码步内的小矩阵 GEMV、RMSNorm 与逐元素门控则采用 **单核内联执行 + 持久化无锁 WorkerPool**。

| 解码方案 | 核心机制 | `batch=1` 4 核 CPU 表现 | 沙盒实测参考（2 核 Xeon 8481C, PyTorch INT8, `src=24→24`） | 工程定位 |
| :--- | :--- | :--- | :--- | :--- |
| **`1L-SSRU + Shortlist`** | 遗忘门递归取代自注意力；Cross-Attn K/V 编码后一次性预计算；Shortlist 裁剪输出层 | 工作集 `< 0.85 MB` 锁死 L2，长距语序重排稳健 | 10L 总延迟 `13.98 ms`（Enc `5.55 ms` + Dec `8.43 ms`），`1,717 tok/s` | **默认生产主力**（质量/延迟帕累托最优） |
| **`1-Step CTC`** | `2×` 线性上采样 + 1L 双向薄层，单步并行输出并折叠 Blank/重复 | 全程 100% GEMM，消灭串行长尾；依赖蒸馏降熵 | 10L 总延迟 `8.01 ms`（Enc `5.75 ms` + Dec `2.26 ms`），`2,997 tok/s` | **极限低延迟 / 超高吞吐分支** |
| **`2-Step ctc_refine`** | Step 1 生成离散草稿并查表反馈至 `refine_fuse`，Step 2 执行 1L 双向精修 | 仅 2 次并行 GEMM，可修复单步 CTC 局部漏词/重复 | 10L 参数 `12.33M`（INT8 `11.76 MiB`），延迟介于 CTC 与 SSRU 之间 | **质量-吞吐折中探索分支** |
| **多步离散扩散 ($T \ge 8$)** | $T=8\text{–}16$ 步 Mask-Predict / 离散去噪 | 总 FLOPs 为 1L-SSRU 的 **4–10×**，缓存抖动严重 | 不立项 | **明确否决**（仅适合 GPU 大 Batch） |

---

## 3. 现代蒸馏提纯管线与 QAT 量化感知微调

> **核心结论**：11.5M 小容量学生模型的质量上限取决于目标分布的条件熵——通过多句 JSON 批蒸馏、启发式硬清洗与 ChrF-MBR / COMET-Kiwi 重排将多模态译文坍缩为单一高共识目标，再辅以尾段 Per-Channel INT8 QAT，可在几乎零掉点的前提下完成端侧压缩。

### 3.1 现代蒸馏与提纯流水线图

下图对应 `distill_pipeline.py` 的生产级数据闭环（支持 `--batch_sentences` 打包、`--rpm` 限速、`--reasoning_effort` 控制、`--extra_header` 网关透传与 `--resume` 增量断点续传）：

```mermaid
flowchart LR
    IN["源语料输入 (.jsonl / .tsv)"] --> CHK{"--resume 断点检查"}
    CHK -- "已存在 sample_id" --> SKIP["从已有 JSONL 跳过已完成样本"]
    CHK -- "待处理样本" --> PACK["多句打包 (--batch_sentences N) + RateLimiter RPM 限速 + ThreadPoolExecutor 并发"]

    PACK --> API["OpenAI 兼容教师 API (含 reasoning_effort / extra_header / 指数退避重试)"]
    API --> PARSE{"_extract_json_array 解析与长度对齐校验"}
    PARSE -- "对齐成功" --> UNPACK["解包每句 N 条原始候选"]
    PARSE -- "解析/长度失败" --> FB["自动降级: 单句回退请求 generate()"]
    FB --> UNPACK

    UNPACK --> CLEAN["HeuristicFilter 启发式清洗: 去套话前缀 → 空/纯标点 → 原文照抄 → 字符密度感知长度比(CJK 2.5×) → N-gram 复读死循环"]
    CLEAN --> RERANK["CandidateReranker 重排: ChrF-MBR / COMET-Kiwi / Hybrid (1-w)·MBR + w·QE"]
    RERANK --> GATE{"best.score ≥ min_score?"}

    GATE -- "通过" --> KEEP["保留最高共识单一译文"]
    GATE -- "丢弃" --> DROP["标记 tgt=null 并记录 rejected_reasons"]

    KEEP --> FLUSH["线程安全增量写入 --output_jsonl (write_lock + flush 断点续传)"]
    DROP --> FLUSH
    SKIP --> MERGE["按原始顺序聚合记录"]
    FLUSH --> MERGE
    MERGE --> TSV["导出平行训练语料 --output_tsv (可选第 3 列分数)"]
```

### 3.2 启发式过滤与 MBR 重排的关键细节

- **脚本感知有效长度比**：中英等 Latin↔CJK 语对的字符数天然不对称，`HeuristicFilter` 将每个 CJK 字符折算为 `2.5×` 拉丁字符信息密度（`eff_len = non_cjk + 2.5 * cjk`），在 `[0.35, 2.8]` 区间内精准剔除漏译与幻觉扩写。
- **零依赖基线与神经 QE 融合**：默认内置零依赖字符 6-gram `ChrFMBRReranker`（$U(h_i) = \frac{1}{N-1}\sum_{j \ne i}\text{chrF}(h_i, h_j)$），可在无 GPU 环境下直接完成共识提纯；在配备 GPU 时可切换 `--scorer hybrid`，以 `0.4 × chrF-MBR + 0.6 × COMET-Kiwi (wmt22-cometkiwi-da)` 联合选优，兼顾语义忠实度与分布单峰性。

### 3.3 QAT（量化感知微调）策略与导出对齐

窄宽度模型（`d_model=256`）的 SwiGLU 门控通道容易产生激活离群值，纯离线 PTQ 常造成 `0.5–1.5` COMET 掉点。Pan 在 `model.py` 与 `train.py` 中采用 **BF16/FP16 全量收敛 → 最后 10–15% 步数开启 QAT 尾段微调** 的两阶段策略：

- **权重伪量化（`QATLinear` + STE）**：调用 `model.enable_qat(True)` 后，所有 `nn.Linear` 原地替换为 `QATLinear`（严格保持 `state_dict` 键名不变，且通过对象引用断言 `lm_head.weight is embed.weight` 确保词表共享不被破坏），前向执行 Per-Output-Channel 对称 INT8 伪量化（量化网格 `[-127, 127]`，`scale = max(|W_row|) / 127.0`），反向采用直通估计器（STE）。
- **激活与敏感算子保护**：端侧推理对线性层输入采用 Per-Token 动态 INT8 量化；`RMSNorm`、RoPE 旋转、`SSRU` 的 `Sigmoid` 遗忘门与残差累加保持 FP32 精度。
- **Shortlist 同步量化验证**：在 `translate_ssru_greedy` 与 `shortlist_and_quant.py` 中，被裁剪出的 `[K, 256]` Shortlist 权重子集同样经过逐行对称 INT8 量化，确保训练期假量化、PyTorch 验证与 Phase 4 原生 SIMD 内核之间的数值余弦相似度 `> 0.999`。

---

## 4. 教师模型选型与 Colab 算力配比

> **核心结论**：百万级蒸馏的核心约束是「单位百万译文成本 × 吞吐速度 × 多语言质量」的乘积；商业 API 批量蒸馏首选 **`GLM-5.3-Flash`（务必开启 `reasoning_effort=low`）**，本地私有部署首选 **Apache 2.0 的 `Gemma 4 12B/26B`**，而重推理/高价编码旗舰模型不应投入全量语料合成。

### 4.1 教师模型选型工程对比表

| 候选教师模型 | 许可与架构特征 | 翻译质量与风格 | 吞吐与成本特征 | Pan 蒸馏推荐定位与工程注意项 |
| :--- | :--- | :--- | :--- | :--- |
| **`GLM-5.3-Flash`** *(API 首选)* | **MIT** 开源许可；`320B` 总参 / `18B` 激活 MoE | 中英及多语言流畅度极高，指令遵循稳健，JSON 批格式解析成功率高 | **极低单价 + 高并发吞吐**；为 `distill_pipeline.py` 默认模型 | **百万级 API 批蒸馏主力**；必须显式传 `--reasoning_effort low`（或关闭思考），避免思考 token 吞噬延迟与预算 |
| **`Gemma 4 12B / 26B`** *(本地首选)* | **Apache 2.0** 开源权重；稠密 / 轻量高效结构 | 多语言覆盖均衡、术语干净、几乎无多余套话前缀 | 零外部 API 费用；单张 L4/A100 上 vLLM 批吞吐极高 | **本地 vLLM 自建教师主力**；适合数据合规敏感语料、离线大规模自生成或 Colab L4/A100 长期跑批 |
| **`Qwen / DeepSeek` 系列** *(如 Qwen2.5/3 32B–72B, DeepSeek-V3)* | Apache 2.0 / MIT 开源生态 | **中英（Zh↔En）及中日/CJK 语对表现顶尖**，专业领域术语准确 | 32B–72B 需 A100 或多卡 FP8/AWQ；API 价格适中 | **中英高质量补强 / 多教师集成（Ensemble）来源**；若选用带思考链的推理变体，需严格限制思考预算 |
| **`Grok 4.7`** *(不推荐)* | 闭源长程推理导向模型 | 偏向长程推理与解释性输出，**较话痨（易附带解释/注释）** | 生成慢、**无原生 Batch API**、单句清洗丢弃/截断成本高 | **不用于大批量蒸馏**；高延迟与无批处理接口导致百万句周期与成本均失控 |
| **`GPT-6.3 Astra`** *(仅作黄金标尺)* | 闭源编码与复杂推理旗舰 | 顶级语义理解，但面向软件工程/长推理而非高频短句翻译 | **输出约 \$40 / 1M tokens**，较 `GLM-5.3-Flash` 贵两个数量级 | **严禁用于全量蒸馏**；仅限抽取 `1k–5k` 难句作为人工/自动评测的黄金校准集（Golden Audit Set） |

### 4.2 Colab GPU 算力分工矩阵（免费 T4 / L4 / A100）

在 Colab 有限的会话时长与显存配额下，应将「API 批蒸馏（网络 I/O 密集）」「本地 vLLM 教师（大显存密集）」与「学生训练（计算密集）」严格解耦：

| Colab 规格 | 硬件特性 | API 批蒸馏（`distill_pipeline.py`） | 本地 vLLM 教师部署 | 学生训练与 QAT（`train.py`） |
| :--- | :--- | :--- | :--- | :--- |
| **免费 T4（16 GB）** | Turing 架构；仅支持 `FP16`（无原生 `BF16`），显存带宽 ~320 GB/s | **强烈推荐**：几乎不占显存；开启 `--batch_sentences 8–16 --concurrency 8–16 --resume`，GPU 可兼跑 `COMET-Kiwi` QE 打分 | **不推荐**：16 GB 仅勉强塞下 7B–12B INT4/AWQ，KV Cache 极小、批吞吐低 | **适合 PoC 与单语对轻量实验**：Pan 仅 ~11.5M 参数，开启 `--fp16` + 长度分桶 + `batch_size=128–256` 可流畅训练 |
| **L4（24 GB）** | Ada Lovelace 架构；**原生 `BF16` + FP8**，能效比极高 | **搭配 Hybrid QE 使用**：纯调 API 略浪费，推荐开启 `--scorer hybrid --comet_gpus 1` 同步完成神经 QE 重排 | **高性价比甜蜜点**：可流畅运行 **`Gemma 4 12B`（BF16/FP8）** 或 **`Gemma 4 26B`（FP8/AWQ）**，配合本地 `127.0.0.1:8000/v1` 零费用跑批 | **Phase 2–3 主力训练卡**：原生 `--bf16` + `batch_size=256–512`，数小时内完成 2M–5M 语料收敛与尾段 QAT 微调 |
| **A100（80 GB）** | Ampere 架构；原生 `BF16`、HBM2e 2 TB/s 超高带宽 | **仅用于超大规模离线 QE**：适合对数百万候选池集中执行 `COMET-Kiwi` / `COMET-22` 大 Batch 评分 | **满血本地教师引擎**：无压力托管 **`Gemma 4 26B`（BF16）**、`Qwen 32B–72B`（FP8/AWQ），vLLM 大并发吞吐拉满且零 RPM 限制 | **Phase 2 A/B 矩阵与多语对批量冲刺**：快速并行对比 `ssru` / `ctc` / `ctc_refine` × `V=16k/32k`，以及 6 组多语对规模化量产 |

### 4.3 推荐实操工作流

1. **零成本/低预算启动（T4 + `GLM-5.3-Flash` API）**：在免费 T4 实例上运行 `distill_pipeline.py --model glm-5.3-flash --reasoning_effort low --batch_sentences 12 --concurrency 12 --output_jsonl ckpt.jsonl --resume`，将 2M 源句分片增量落盘；完成后原地用 T4 跑 `train.py --fp16` 验证 `1L-SSRU` 与 `1-Step CTC` 基线。
2. **中规模量产（L4 + 本地 `Gemma 4` / `GLM-5.3-Flash` + Hybrid QE）**：在 L4 上用 vLLM 托管 `Gemma 4 12B/26B`（或结合 `GLM-5.3-Flash` 做双教师候选池），开启 `--scorer hybrid --comet_gpus 1` 产出高纯度语料，再直接切换 L4 `--bf16` 完成完整训练与 QAT 定型。
