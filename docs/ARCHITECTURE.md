# Pan 技术架构白皮书

本文档详述 `CeChat/pan` 在端侧 4 核 CPU（`batch=1`、>1,000 tok/s、~10–20 MB INT8）硬约束下的模型微架构设计、解码器选型依据，以及面向小容量学生模型的现代蒸馏与量化感知微调（QAT）策略。

---

## 1. 为什么采用 Deep & Thin Encoder

在固定参数预算（非词表权重 6–9 MB INT8）下，编码器面临「浅宽（如 `4L × d=512`）」与「深瘦（如 `10–12L × d=256`）」的拓扑抉择。对于机器翻译——尤其是中英（Zh↔En）等存在长距语序重排的语对——**深瘦结构在表达能力、Cache 行为与计算密度上全面占优**。

### 1.1 表达深度 vs 宽度冗余

- **参数复杂度**：标准 Transformer 层的参数量随 $d_{\text{model}}^2$ 增长，而随层数 $N$ 线性增长。将 `d_model` 从 `512` 减半至 `256`，单层参数量降至原来的 $1/4$，同等参数预算可堆叠 `10–12` 层深度。
- **跨语言重排能力**：深度决定了上下文信息经由自注意力进行多跳（multi-hop）路由的次数。更深的编码器能将源句的句法树与语义对齐充分吸收到编码表征中，使解码器退化为「轻量查询与词汇渲染器」，从而让 `1L` 极浅解码器在不掉点或极小掉点的前提下成立。

### 1.2 现代轻量模块组合

Pan 编码器抛弃了原始 Transformer 与初代 Bergamot 的 Post-LN / 绝对正弦位置编码 / ReLU FFN 组合，采用面向深度收敛与端侧低延迟的现代组件：

1. **Pre-RMSNorm**：去掉 LayerNorm 的均值减法与方差中心化，仅做均方根归一化，减少一次全局归约（reduction）与内存读写；在 CPU 向量化实现中比 LayerNorm 更快，且天然保证深层梯度通畅。
2. **RoPE（旋转位置编码）**：在 `Q/K` 投影后直接施加相对位置旋转，无额外可学习位置表参数，具备优异的句长外推能力（短句训练、长句翻译稳定）。
3. **SwiGLU FFN（`d_ff = 2 × d_model = 512`）**：相比 ReLU FFN，门控线性单元在窄维度下提供更强的非线性特征选择能力；我们将 `w_gate` 与 `w_up` 合并为单次 `d_model → 2 * d_ff` 矩阵乘，减少一次 GEMM 调度开销。
4. **DeepNorm 残差缩放**：深瘦编码器（`10–12L`）在初期训练易出现激活方差膨胀与梯度尖峰。Pan 在残差分支引入 $\alpha = \frac{1}{\sqrt{2N_{\text{enc}}}}$ 的显式缩放（`x = x + res_scale * sublayer(norm(x))`），无需繁琐的 Warmup 调参即可稳定收敛。
5. **权重共享策略**：
   - **Tied Embeddings All**：源词表、目标词表与输出投影 `lm_head` 共享同一份 `[V, d_model]` 矩阵（`V=16,384, d=256` 仅占 `4.19 MB` INT8），并采用 `std=0.02` 窄方差初始化避免初始 Logits 爆炸。
   - **可选跨层参数共享（ALBERT / Universal 风格分组共享）**：在极端内存受限场景（如 <8 MB 目标或 MCU/ESP32-P4），支持每 2 层共享一组注意力/FFN 权重（10 层逻辑深度仅存 5 组物理权重），进一步压低 L2/L3 带宽压力。

### 1.3 `d_model` / `d_head` 与 SIMD 硬件对齐原则

Pan 的所有维度均为 **32 与 64 的整数倍**，直接贴合 x86-64 与 ARM64 的硬件向量宽与 Cache Line：

| 维度参数 | Pan 默认值 | 硬件对齐意义 |
| :--- | :---: | :--- |
| `d_model` | `256` | INT8 下单行恰好 `256 B = 4 × 64 B`（4 条完整 Cache Line），无尾部标量残余循环（tail loop） |
| `n_heads` | `8` | 4 核 CPU 上每个核恰好负责 2 个 Head，负载均衡无余数 |
| `d_head` | `32` | FP32 下为 `128 B`（4 个 AVX2 YMM / 2 个 AVX-512 ZMM / 8 个 NEON 寄存器）；INT8 下为 `32 B`（1 个 AVX2 / 2 个 NEON 寄存器），点积归约零浪费 |
| `d_ff` | `512` | 合并 `gate+up` 后输出 `1024`，完美匹配 `VNNI (vpdpbusd)` 4-byte 分组与 `ARM64 I8MM (SMMLA)` `2×8 × 8×2` 矩阵微核（micro-kernel） |
| `vocab_size` | `16,384` (或 `32,768`) | 配合词法 Shortlist 裁剪至 `K=64–256`（64 对齐），使输出层 GEMV 在 L1/L2 内高速完成 |

---

## 2. `batch=1` CPU 微架构分析与解码器选型

在离线大吞吐批处理（`batch=64`）场景下，CPU 处于计算受限（compute-bound）区间；但在端侧实时翻译（`batch=1`、单句 `L=16–32` tokens）下，瓶颈彻底转向**内存带宽（memory-bound）、Cache 驻留率与多线程同步开销**。

### 2.1 GEMM vs GEMV：编码器与解码器的算术强度鸿沟

设权重矩阵为 $W \in \mathbb{R}^{M \times K}$（INT8 占 $MK$ 字节）：

- **编码器（整句前向，GEMM）**：输入为 $X \in \mathbb{R}^{L \times K}$（$L \approx 24$）。每从内存加载一次 $W$，可复用 $L$ 次执行 $2LMK$ 次乘加，算术强度约为 $2L \approx 48\text{ Ops/Byte}$。在现代 CPU 上可充分喂饱 AVX-512 VNNI / ARM64 SDOT 流水线。
- **自回归解码器（逐 Token 前向，GEMV）**：每步输入仅为 $x_t \in \mathbb{R}^{1 \times K}$。每加载一次 $W$ 仅执行 $2MK$ 次乘加，算术强度骤降至 **~2 Ops/Byte**。此时延迟完全由**权重读取带宽**决定，而非算力峰值。

因此，端侧 `batch=1` 架构优化的第一铁律是：**尽可能把计算留在 Encoder（GEMM），并把 Decoder 的每步权重读取量压到极限（L2 Cache 驻留）**。

### 2.2 L2 Cache 驻留与工作集测算

主流端侧 CPU（Apple Silicon / Intel Core / AMD Ryzen / ARM Cortex-A7x）的单核私有 L2 Cache 为 `256 KB – 1 MB`，4 核共享 L3 Cache 为 `4 – 16 MB`。

以 Pan 默认配置（`d=256, d_ff=512, 10L Enc + 1L SSRU, V=16384`）为例，INT8 权重量化工作集如下：

| 模块 | 参数量 | INT8 体积 | 缓存驻留特性 |
| :--- | :---: | :---: | :--- |
| 单层 `ThinEncoderLayer` | `0.656M` | **~0.66 MB** | 逐层流式执行，单层权重完全驻留单核 L2 / 共享 L3 |
| 10 层编码器合计 | `6.56M` | **~6.56 MB** | 整套编码器常驻 L3 Cache，无 DRAM 抖动 |
| **1L `SSRUDecoderLayer`** | `0.788M` | **~0.79 MB** | **整层解码器权重常驻 L2/SLC！** 24 步自回归解码几乎零主存访问 |
| 词法 Shortlist (`K=128`) | `0.033M` | **~33 KB** | 完全常驻 **L1d Cache**（32–64 KB） |
| 全词表 `lm_head` (`V=16384`) | `4.19M` | ~4.19 MB | 若无 Shortlist，每步解码需扫 4.19 MB，将直接驱逐 L2 中的解码层权重 |

这一测算清晰揭示了两个关键设计：
1. **为什么必须是 1L 解码器 + Shortlist**：`0.79 MB` 的 1L SSRU 加上 `33 KB` 的 Shortlist，使整个自回归循环的工作集控制在 `< 0.85 MB`，稳稳锁死在高速缓存内；若改为 4L 或 6L 解码器，不仅步内延迟倍增，还会触发 L2 频繁换出。
2. **Cross-Attention KV 预计算缓存**：在编码结束时一次性对 `enc_out` 执行 `K/V` 投影（GEMM），解码循环内只做极轻的 `Q` 投影与点积，彻底消除解码步内的源端线性投影开销。

### 2.3 线程同步开销与 4 核扩展瓶颈

在 `batch=1` 下，单次 `256 × 256` INT8 GEMV 仅需 `65,536` 次乘加，单核 AVX2/VNNI 执行时间仅 **~1–2 μs**。如果对如此微小的矩阵乘启动 4 线程 OpenMP `parallel for`，线程唤醒与 barrier 同步（约 `2–5 μs`）将反客为主，甚至比单核更慢。

Pan 的解码器设计与后续原生引擎调度遵循以下原则：
- **编码器阶段（GEMM）**：矩阵规模为 `[24, 256] × [256, 512]`，适合在 4 核间按输出通道分块并行。
- **解码器阶段（GEMV）**：单层 SSRU + Shortlist 步内算子极小，原生引擎应采用持久化无锁自旋/条件变量 `WorkerPool`，且对小于 L1 阈值的算子（如 RMSNorm、SSRU 逐元素门控、小规模 Shortlist）直接**单核内联执行**，避免无谓的跨核同步。

### 2.4 三种解码器选型对比与「为何放弃多步扩散」

| 方案 | 核心机制 | `batch=1` CPU 优势 | 局限与应对 |
| :--- | :--- | :--- | :--- |
| **1L SSRU + Shortlist** *(默认推荐)* | 以逐元素遗忘门递归 `c_t = f_t ⊙ c_{t-1} + (1-f_t) ⊙ u_t` 取代自注意力，无增长型 Self-Attn KV Cache | 状态恒定 `O(d)`、零二次方注意力开销、工作集 `< 0.85 MB` 锁死 L2；质量最稳健，长距重排无短板 | 存在 $L_{\text{tgt}}$ 步串行依赖；通过 Shortlist (`K=64–128`) 与融合 INT8 内核将单步压至 `< 0.3 ms` |
| **1-Step CTC** *(极限吞吐)* | 编码器输出经 `2×` 线性上采样 + 1 层双向薄层，单步并行输出整句 Logits 并折叠 Blank/重复 | **彻底消灭 GEMV**，全程 100% 高算术强度 GEMM；理论吞吐可达 SSRU 的 2–3× | 对目标端多模态（同一源句多种合法译法）敏感，原始语料易产生漏译/重复；**必须依赖 LLM 单模态蒸馏**压低条件熵 |
| **2-Step 极简精修** *(探索分支)* | Step 1 生成整句草稿（CTC 或 Masked-LM 初始预测），Step 2 对低置信度位置执行一次整句双向精修 | 仅 2 次并行 GEMM，无自回归串行长尾；可修复单步 CTC 的局部语法断裂与漏词 | 相比 1-Step CTC 延迟增加 ~40–60%，需在 Phase 2 通过 FLORES-200 实测其相对 1L-SSRU 的质量/延迟帕累托前沿 |
| **多步离散扩散 / 迭代 NAT ($T \ge 8$)** *(明确否决)* | 通过 $T=8\text{–}16$ 步迭代去噪（Mask-Predict / Discrete Diffusion）逐步生成译文 | GPU 大 Batch 下可并行批处理 | **在 4 核 CPU `batch=1` 下完全不划算**：每步都需对整句 $L_{\text{tgt}}$ 执行双向自注意力 + FFN，总 FLOPs 是 1L-SSRU 的 **4–10×**；每步重复遍历整层权重导致缓存带宽浪费，且 $T$ 次整句同步叠加后延迟显著劣于 `1L-SSRU` 与 `1-Step CTC` |

---

## 3. 现代蒸馏配方与 QAT 量化感知微调策略

小容量学生模型（~11.5M）的上限并非由参数量单独决定，而是由**训练目标的条件熵（目标分布的平滑度与单模态性）**决定。

### 3.1 序列级 LLM 蒸馏 + MBR / COMET-Kiwi 提纯

经典平行语料（如 WMT / OPUS）充斥着噪声、意译分歧与对齐错位，小模型在拟合高熵目标时会把大量容量浪费在「猜哪种译法」上。Pan 的蒸馏管线（`distill_pipeline.py`）包含三步：

1. **强开源多语言 LLM 教师生成**：
   - 选用强多语言开源教师（如 Qwen2.5-32B/72B、Gemma-2-27B 或专用翻译大模型），对单语源句与清洗后的平行源句生成高质量译文。
   - 优先使用低温度 / Beam 采样生成 $N$ 条候选（$N=4\text{–}8$），兼顾单语域覆盖（口语、新闻、技术文档、界面短文本）。
2. **启发式硬清洗（Rule-based Filtering）**：
   - 剔除长度比异常、源/目标语种识别（LID）错误、重复 n-gram 死循环、未翻译残留及特殊格式破坏样本。
3. **MBR（Minimum Bayes Risk）与 COMET-Kiwi 重排**：
   - 使用无参考质量估计模型（如 `wmt22-cometkiwi-da`）对每条候选打分，或在 $N$ 条候选间计算两两 chrF++/COMET 相似度执行 MBR 选优，仅保留最高共识译文作为学生模型的单一确定性目标（Sequence-Level KD）。
   - 该步骤将多模态翻译分布坍缩为**低熵单峰分布**，使 10L 深瘦编码器 + 1L SSRU / 1-Step CTC 的收敛速度与 BLEU/COMET 得分同步跃升。

### 3.2 QAT（量化感知微调）策略

端侧推理目标是全链路 INT8（以及 Phase 3 的 INT4 权重压缩）。纯离线 PTQ（Post-Training Quantization）在窄宽度模型（`d=256`）上容易因 SwiGLU 激活离群值（outliers）导致精度掉点（通常损失 0.5–1.5 COMET）。

Pan 采用 **FP16/BF16 全量收敛 → QAT 尾段微调（最后 10–15% 步数）** 的两阶段策略：

- **量化粒度**：
  - **权重**：Per-Channel 对称 INT8 量化（`[-127, 127]`），离线预计算每个输出通道的 `scale`，零运行时额外开销。
  - **激活**：Per-Token 动态非对称/对称 INT8 量化，适配端侧 `batch=1` 下不同句长与词频的动态范围波动。
- **FakeQuant / LSQ 注入**：在 `train.py` 的 QAT 阶段对所有 `Linear`（Encoder Q/K/V/O、SwiGLU、SSRU 投影、Cross-Attn）插入直通估计器（STE）伪量化节点，让模型主动抑制 SwiGLU 门控通道中的极端离群值。
- **敏感算子保护**：`RMSNorm`、RoPE 旋转、`Sigmoid` 门控与残差累加保持 FP32 计算；共享 `Embedding / lm_head` 采用 Per-Row INT8 量化，确保词表体积压缩 4× 的同时不劣化细粒度选词精度。
- **导出对齐**：`shortlist_and_quant.py` 验证 PyTorch 量化图与目标原生引擎（AVX-512 VNNI / NEON SDOT）的数值误差（Cosine Similarity > 0.999），为 Phase 4 零精度损失迁移至原生推理引擎铺平道路。
