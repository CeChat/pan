# Pan 研发路线图（Roadmap）

本文档定义 `CeChat/pan` 从架构验证到端侧原生推理引擎落地的四个演进阶段。每个阶段均设有可量化的退出门槛（Exit Criteria），未达标不进入下一阶段。

---

## Phase 1：CPU 架构与收敛 PoC（当前阶段）

**核心目标**：在不依赖大规模算力的前提下，跑通深瘦编码器 + 多解码器分支的完整代码闭环，验证梯度稳定性、合成重排收敛性与端侧体积/延迟数量级。

- **关键交付物**：
  - [x] 单文件零依赖 PoC（`deep_thin_nmt_poc.py`）：完成 Pre-RMSNorm + RoPE + SwiGLU + DeepNorm 10L 编码器，支持 `1L-SSRU` 与 `1-Step CTC` 一键切换与对比。
  - [x] 模块化代码骨架：`model.py`、`train.py`、`distill_pipeline.py`、`shortlist_and_quant.py` 与完整技术文档。
  - [ ] 沙盒/本地 4 核 CPU 集成冒烟测试：记录精确的模型体积、合成重排任务收敛曲线以及 PyTorch Dynamic INT8 `batch=1` 延迟基线并回填至 `README.md`。
- **退出门槛**：
  - 合成语序重排任务中，`1L-SSRU` 与 `1-Step CTC` 均稳定收敛（无梯度爆炸/NaN）。
  - 生产级词表（`V=16,384`）下，INT8 体积稳定落在 `11–14 MB` 区间；`colab run --gpu T4` 一键训练入口验证可用。

---

## Phase 2：Colab GPU 百万级语料蒸馏与 A/B 评测

**核心目标**：在真实语对（首发 `En↔Zh`，随后扩展 `En↔Ja` / `En↔De`）上使用百万级 LLM 蒸馏语料训练模型，在统一基准上完成三种解码器的科学 A/B 淘汰赛。

- **核心工作**：
  - **数据构建**：基于 `distill_pipeline.py` 使用强开源多语言 LLM 教师生成 `2M–5M` 句级蒸馏语料，经启发式过滤 + MBR / COMET-Kiwi 重排后训练专属 SentencePiece Unigram 词表（`V=16,384` 与 `V=32,768` 对照）。
  - **统一 A/B 对照训练**（Colab T4/L4/A100 GPU，`bf16` + 长度分桶）：
    1. `Pan-10L-1L-SSRU`（`d=256, d_ff=512`）
    2. `Pan-10L-1Step-CTC`（`2×` 上采样 + 1L 双向薄层）
    3. `Pan-10L-2Step-Refine`（草稿 + 条件精修）
    4. 基线对照：同体积经典 Bergamot 模型
  - **多维评测体系**：
    - **翻译质量**：FLORES-200 (`devtest`) 上的 **COMET (`wmt22-comet-da`)**、**COMET-Kiwi** 与 **chrF++ / sacreBLEU**。
    - **端侧延迟**：4 核 CPU、`batch=1` 下的 **P50 / P95 延迟**与 **tok/s 吞吐**（覆盖短句 8 tok、常规 24 tok、长句 64 tok 三档）。
- **退出门槛**：
  - 选出综合帕累托最优的主力架构（预期 `1L-SSRU` 为质量主力，`1-Step CTC` 为极限延迟分支）。
  - 同体积（~12–16 MB INT8）下，主力模型在 FLORES-200 上显著超越经典 Bergamot 基线（目标 COMET `+1.5` 以上）。

---

## Phase 3：QAT INT8 / INT4 极限定型与多语对训练

**核心目标**：消除量化精度折损，定型生产级多语对权重包，并探索极端端侧场景的 INT4 压缩边界。

- **核心工作**：
  - **QAT 量化感知微调**：对 Phase 2 胜出模型接入 Per-Channel Weight + Per-Token Activation 伪量化微调（最后 10–15% 步数），压制 SwiGLU 离群值，确保 INT8 相对 FP16 的 COMET 损失 `< 0.2`。
  - **词法 Shortlist 极致优化**：基于统计词对齐（fast_align / eflomal）+ 教师注意力先验生成紧凑二进制 Shortlist 表，在 `K=64 / 128 / 256` 三档做质量-延迟扫描，力争 `K=128` 零掉点。
  - **INT4 权重压缩实验（W4A8）**：评估 Group-wise INT4（`group_size=32/64`）+ INT8 激活量化，探索将整套模型压缩至 **~6–8 MB** 的可行性（面向超轻量客户端、移动端与嵌入式/MCU 场景）。
  - **多语对规模化**：发布首批标准化模型包（`en-zh`、`zh-en`、`en-ja`、`ja-en`、`en-de`、`en-fr`），统一权重元数据规范与校验清单。
- **退出门槛**：
  - QAT INT8 模型相对 FP16 的 COMET 落差 `< 0.2`，且单语对打包体积（含 SPM 词表 + Shortlist）控制在 `10–20 MB`。

---

## Phase 4：权重导出与原生 SIMD 推理引擎对接

**核心目标**：彻底脱离 Python / PyTorch 运行时开销，通过紧凑二进制格式将 Pan 权重接入纯 Go / C++ / WASM 原生 SIMD 推理引擎，兑现 4 核 CPU `batch=1` **>1,000 tok/s** 的工程目标。

- **核心工作**：
  - **Pan 紧凑权重容器格式（`.pan` / Safetensors-INT8）**：
    - 64B 对齐的零拷贝 `mmap` 权重布局，直接按微核需求预重排（pre-pack）INT8 矩阵块（适配 `AVX-512 VNNI`、`AVX2`、`ARM64 I8MM SMMLA` 与 `NEON SDOT`），加载时间 `< 20 ms`。
    - 单文件内嵌模型超参头、SentencePiece 词表与压缩 Shortlist 索引，支持 Go `fs.FS` 嵌入与浏览器单文件缓存。
  - **纯 Go 零 CGO 原生引擎对接**：
    - 基于纯 Go（`CGO_ENABLED=0`）+ Plan 9 汇编 SIMD 微核（自动运行时 CPU 特性分发与通用纯 Go 回退），实现 `ThinEncoderLayer`（Pre-RMSNorm + RoPE + SwiGLU）与 `1L-SSRU` / `1-Step CTC` 推理图。
    - 复用持久化 `WorkerPool`、小算子单核内联（消除 `batch=1` 同步抖动）与可选 HTTP `DynamicBatcher`，暴露简洁的 `package pan` Go SDK。
  - **C++20 与浏览器 WASM 落地**：
    - 提供轻量零依赖 C++20 推理库与 **WebAssembly SIMD128** 编译产物，使浏览器扩展与纯前端页面可在本地离线完成毫秒级网页/字幕实时翻译。
- **退出门槛**：
  - 通用 4 核 x86-64（AVX2/VNNI）与 ARM64（Apple Silicon / NEON SDOT）环境下，原生引擎 `batch=1` 端到端实测稳定突破 **1,000 tok/s**（常规 24-token 句端到端延迟 `< 24 ms`）。
  - 原生引擎与 PyTorch QAT 参考实现在测试集上输出 Token 一致率 > 99.5%，COMET 误差 `< 0.05`。
