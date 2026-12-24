---
title: "我们在 RL 中讨论训推一致，是在讨论什么：算子、采样空间与异步 Staleness 预算"
subtitle: "从总偏移预算出发，拆解输入 token、算子层面一致、采样空间对齐与异步策略滞后的工程边界"
date: "2026-12-24"
updated: "2026-12-24"
category: "post-training"
keywords: ["训推一致性", "Batch Invariance", "Async RL", "Off-Policy", "MoE"]
summary: "在 LLM 强化学习中，训推一致不仅涉及浮点归约与算子对齐，还覆盖 token ID 保真、采样支持集截断与异步策略滞后。本文从总偏移预算出发，按五层系统边界拆解训推失配的来源、权衡与控制手段，并结合主流开源与自研实践给出选型参考。"
featured: false
---

在大语言模型强化学习（RL）中，不同方向的工程师谈论「训推一致」时，关注的往往是系统的不同环节：

- **内核与算子视角**：核心问题是 IEEE-754 浮点加法非结合性、GEMM / Attention / RMSNorm 的分块与归约顺序、Batch Invariance、跨设备集合通信归约树，以及训练与推理算子在精度和数学形式上的等价性。
- **推理引擎视角**：Continuous Batching、Paged KV Cache、前缀缓存、低比特量化解码与矩阵吸收路径是高吞吐 Rollout 的常用优化，重点是在维持服务吞吐的同时，控制这些优化相对训练前向引入的数值分歧。
- **算法与优化视角**：核心矛盾是 Rollout 行为策略与训练目标策略之间的 off-policy 分布偏移，包括 MoE 离散路由翻转、`top-p` / `top-k` 截断支持集与全词表策略评估的不对齐，以及重要性采样比率方差与 KL 稳定性。
- **RL 系统与框架视角**：重点在于端到端 token ID 保真（TITO）、跨引擎权重同步，以及如何通过压低同权重系统偏移，换取异步训练中更大的策略滞后（Policy Staleness）余量。

这些问题分布在不同层级，彼此不能互相替代。消除单边推理引擎的动态合批抖动，无法弥合训推两侧的内核实现或采样截断差异；即使同权重下两侧前向逐比特相等，异步调度与多步复用引入的策略滞后依然存在。

本文先用总对数重要性采样比率把「同权重系统失配」和「跨步策略滞后」拆开，说明压低同权重偏移如何直接换取更大的异步窗口；然后按输入 token、算子层面一致、采样空间对齐、off-policy 算法与异步调度五层梳理误差来源与工程边界，并在各层结合主流框架与论文实现说明落地取舍。

---

## 1. 训推一致的目标：压低系统噪声，留出 Policy Staleness 预算

### 1.1 先区分「同权重系统对齐」与「跨步策略滞后」

RL 训练中的策略概率偏离由两类不同性质的误差组成：

- **同权重系统偏移（$\Delta_{\mathrm{sys}}$）**：推理与训练加载同一份权重 $\theta_k$，但对同一条轨迹算出的逐 token `log_prob` 不相等。误差来源覆盖 tokenization 错位、算子与并行归约差异、MoE 离散路由翻转以及 `top-p` / `top-k` 采样支持集截断。
- **跨步策略滞后（$\Delta_{\mathrm{stale}}$）**：训练端执行多 mini-batch 复用或异步队列消费时，更新权重推进到 $\theta_{k+\tau}$（$\tau > 0$），此时即使两侧引擎在同权重下逐比特一致，新旧策略分布仍会偏离。

在具体落地时，容易混淆的一点是**把 Batch Invariance 当成训推一致的独立层级**。单次运行确定性（固定输入和 batch shape 下的可复现性）与 Batch Invariance（允许动态 batch size、Chunked Prefill 和前缀缓存变化下的结果不变性）都属于单引擎内部特性，主要约束推理侧结果稳定，本身不涉及训练引擎（单算子精度与 Batch Invariance 内核的九类根因见 [算子确定性与 Batch 一致性内核](/post/operator-determinism-and-batch-invariance-kernels) 第 1 节）。

在 RL 训推一致的语境下，更准确的分层是把 Batch Invariance、训推双边 MatMul / Attention / 通信算子的逐比特对齐，以及 MoE 路由重放统一归入**算子层面一致（Operator-Level Consistency）**。推理侧先满足 Batch Invariance，再与训练侧对齐实际执行的矩阵乘、注意力、通信归约树与数值格式，同权重下的前向才具备逐比特相等的前提。

### 1.2 总偏移预算方程：同权重误差直接挤压安全异步窗口

设推理引擎在历史权重 $\theta_k$ 下采样出动作 $a_t$，训练引擎在权重 $\theta_{k+\tau}$ 上计算策略梯度。插入同一历史权重 $\theta_k$ 在训练引擎下的前向分布 $\pi_{\theta_k}^{\mathrm{train}}$ 作为中间项，总对数重要性采样比率可以拆成两项之和：

$$
\log \frac{\pi_{\theta_{k+\tau}}^{\mathrm{train}}(a_t \mid s_t)}{\pi_{\theta_k}^{\mathrm{infer}}(a_t \mid s_t)}
\;=\;
\underbrace{\log \frac{\pi_{\theta_k}^{\mathrm{train}}(a_t \mid s_t)}{\pi_{\theta_k}^{\mathrm{infer}}(a_t \mid s_t)}}_{\Delta_{\mathrm{sys}}:\;\text{输入 / 算子 / 路由 / 采样空间失配}}
\;+\;
\underbrace{\log \frac{\pi_{\theta_{k+\tau}}^{\mathrm{train}}(a_t \mid s_t)}{\pi_{\theta_k}^{\mathrm{train}}(a_t \mid s_t)}}_{\Delta_{\mathrm{stale}}(\tau):\;\text{异步 RL 与多步更新的策略滞后}}
$$

在比率空间记 $\rho_t^{\mathrm{sys}} = \exp(\Delta_{\mathrm{sys}})$、$\rho_t^{\mathrm{stale}}(\tau) = \exp(\Delta_{\mathrm{stale}}(\tau))$，则总比率为 $\rho_t^{\mathrm{total}} = \rho_t^{\mathrm{sys}} \cdot \rho_t^{\mathrm{stale}}(\tau)$。

![总对数重要性采样比率分解与有限信任域预算对比：压低同权重系统偏移以扩大异步策略滞后安全窗口](./assets/rl-ti-consistency-budget-decomposition.svg)

从吞吐与稳定性的关系看，这两项的作用不同（见 1.2 节配图）：

- **$\Delta_{\mathrm{sys}}$ 增加方差，但通常不带来并发收益**。除低比特量化推理和 MLA 矩阵吸收这类主动换取解码速度的设计外，retokenize 错位、归约树抖动、MoE 边界翻转和采样掩码缺失只会消耗信任域预算，不会缩短长尾等待时间。
- **$\Delta_{\mathrm{stale}}(\tau)$ 用受控的策略偏离换取集群吞吐**。将异步 staleness 上界 $\tau_{\max}$ 从 $0$ 放到 $1\text{–}4$ 步，允许长思维链跨权重版本执行 Partial Rollout，或提高单批样本的 mini-batch 复用次数，可以直接减少长尾同步等待。

RL 训练能容忍的偏离上限是有限的。工程中常用三项指标监控偏离是否接近临界：token 级二阶矩 $\chi^2_{\mathrm{tok}} = \mathbb{E}[(\rho_t^{\mathrm{total}})^2] - 1$（通常控制在 $\chi^2_{\mathrm{tok}} < 1$）、Schulman $k_3$ KL 估计 $\widehat{D}_{\mathrm{KL}}^{(k_3)} = \mathbb{E}[\rho_t - \log \rho_t - 1]$，以及掩码或拒绝采样后的有效 token 保留率 $\rho_{\mathrm{keep}}$（`arXiv:2605.12070` 与 `verl` 实践常以 $\rho_{\mathrm{keep}} \ge 0.9$ 为参考阈值）。

由于 $\rho_t^{\mathrm{sys}}$ 与 $\rho_t^{\mathrm{stale}}(\tau)$ 呈乘性叠加，当 $\Delta_{\mathrm{sys}}$ 在 $\tau = 0$ 时就让 $\chi^2_{\mathrm{tok}}$ 达到 $0.5\text{–}0.8$，开启 $\tau = 1$ 的异步队列或 2 段以上的 Partial Rollout 就容易触发方差越界、高比例样本丢弃和梯度尖峰。反过来，把 $\Delta_{\mathrm{sys}}$ 压到接近 $0$ 之后，同样的稳定上限可以分配给更大的 $\tau$ 和更深的异步流水线。这就是 RL 系统投入精力治理训推一致的工程目的。

### 1.3 五层系统边界与站内专题索引

一条 RL 轨迹从 Prompt 编码、推理生成、日志回传到训练更新，训推误差会从五个层级进入。下图给出五层结构，下表对应站内相关的专题文章。

![五层训推一致性架构：底层三层负责从源头压低同权重系统偏移，顶层两层负责管理策略滞后与残余误差](./assets/rl-ti-consistency-five-layer-map.svg)

| 系统层级 | 误差来源 | 常见控制手段 | 相关站内文章 |
| :--- | :--- | :--- | :--- |
| **L1 · 输入与 Token 层** | detokenize / retokenize 错位、Chat Template 差异、多轮工具拼接污染 | 在线 TITO（Token-In-Token-Out）前缀森林、模板单测 | [Harbor 与 Agentic RL 接入生态](/post/harbor-agentic-rl-harness-ecosystem)、[Agentic RL 轨迹压缩与分叉](/post/agentic-rl-trajectory-compaction-branching) |
| **L2 · 算子层面一致** | 推理动态合批归约漂移、训推 MatMul/Attention/通信算子与精度差异、MoE 离散路由翻转 | Batch Invariance、训推算子 Bitwise 对齐（GEMM / 注意力路径 / 通信归约树 / FP32 `log_softmax`）、MoE R2/R3 路由重放 | [算子确定性与 Batch 一致性内核](/post/operator-determinism-and-batch-invariance-kernels)、[MoE RL 路由重放 R2/R3](/post/moe-rl-routing-replay-r2-r3)、[DeepSeek MLA 矩阵吸收](/post/deepseek-mla-kv-compression-weight-absorption)、[TorchTitan FP8/MXFP8/NVFP4 低精度实现](/post/torchtitan-low-precision-fp8-mxfp8-nvfp4) |
| **L3 · 采样空间层** | `top-p` / `top-k` 截断导致行为策略与训练策略动作支持集不一致 | 采样掩码回传（Keep Sampling Mask）、有界支持集重放 | [Score Centering 与截断支持集对齐](/post/score-centering-off-policy-rl-gradient) |
| **L4 · Off-Policy 算法层** | 残余系统偏移与异步滞后带来的方差放大、Mean-Score Drift 与优化器放大 | TIS/MIS/Geo-RS、IcePop/KPop、SIS、Score Centering、GSPO/CISPO/SAPO/DPPO、LR 衰减 | [GRPO 算法机制](/post/grpo-algorithm-mechanics)、[重要性采样与 GRPO 变体一致性](/post/rl-importance-ratio-grpo-variants-consistency)、[Selective Importance Sampling（SIS）](/post/selective-importance-sampling-off-policy-rl)、[Score Centering](/post/score-centering-off-policy-rl-gradient) |
| **L5 · 异步调度与排障层** | 多版本 Partial Rollout 锚点失准、高 staleness 样本拥堵与底层首差定位 | 水位反压、Bypass Mode / Revised PPO-EWMA、Rollout 打桩与逐算子二分 | [异步 RL 系统架构演进](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles)、[MiniMax-M4 与 Forge V2.0](/post/minimax-m4-rl-mopd-forge)、[大规模 RL 训练精度定位方法论](/post/rl-training-precision-debugging-methodology) |

---

## 2. 算子层面一致：Batch Invariance、训推算子对齐与路由重放

底层计算一致包含三个部分：推理侧单引擎内的 Batch Invariance、训推双边在 MatMul / Attention / 通信算子上的逐比特对齐，以及针对离散分支的算子与路由重放（见 2.2 节配图）。这三部分覆盖的误差源不同，不能互相替代。

### 2.1 Batch Invariance 的作用边界与训推算子逐比特对齐

**第一部分是 Batch Invariance**。IEEE-754 浮点加法不满足结合律 $(a \oplus b) \oplus c \neq a \oplus (b \oplus c)$。高吞吐推理引擎会随 batch size $B$、Chunked Prefill 切分和前缀缓存（APC / RadixAttention）命中长度动态切换内核分块与归约策略；同一段逻辑上下文经过不同归约括号序，半精度 ULP 舍入差在数十层残差后就会偏移逐 token `log_prob`，甚至在贪婪解码下翻转 `argmax`（Thinking Machines Lab 在 2025 年 9 月系统拆解了这一现象）。

消除单引擎内部由动态形状和内存布局引起的归约抖动，需要固定三类核心算子的归约顺序（例如 vLLM `VLLM_BATCH_INVARIANT=1`、SGLang `--enable-deterministic-inference` 与 DeepSeek-V4 `arXiv:2606.19348` §3.3 的实现；具体内核与九类触发条件见 [算子确定性与 Batch 一致性内核](/post/operator-determinism-and-batch-invariance-kernels) 第 2–4 节）：

- **RMSNorm**：改用 1 CTA 处理 1 行的数据并行归约，不在小 batch 下切换 Split-Reduction。
- **GEMM**：从禁用 Split-K 演进到按静态权重形状 $(N, K)$ 固定分段数 $S$ 的同序累加（例如 vLLM PR `#75082` 与 SGLang Segmented MatMul），或在主路径采用避免动态 Split-K 的定制内核（如 DeepGEMM）。
- **Attention**：采用固定切块大小（Fixed Split-Size）替代随 batch size 浮动的 Split-KV；开启前缀缓存时先写回新 KV 再按绝对位置统一分块；避免滑窗注意力（SWA）与 APC 叠加时的块级窗口并集多扫全 `-inf` 块、尾块模板切换（如 `511` vs `512`）与 PagedAttention 物理页逆序合并搬运。

**第二部分是训推双边算子逐比特对齐**。Batch Invariance 只保证推理引擎自身在不同并发负载下结果一致，训练引擎并没有参与其中。要把同权重下的训练和推理对齐到逐比特一致，还必须对齐双方实际执行的四类算子与数值路径：

1. **MatMul / GEMM 与量化格式**：训练侧常用 cuBLAS BF16 GEMM，推理侧可能使用 CUTLASS / DeepGEMM 或开启 FP8 / MXFP8 / NVFP4 量化解码（量化块粒度与缩放因子差异见 [TorchTitan 与 TorchAO 低精度训练](/post/torchtitan-low-precision-fp8-mxfp8-nvfp4)）。只要两侧 GEMM 分块归约序、微缩放块大小（如 $1 \times 32$ E8M0 vs $1 \times 128$ FP32 scale）或舍入模式不同，Step-0 的 $\Delta_{\mathrm{sys}}$ 就非零。
2. **Attention 数学形态与实现**：训练与推理常对等价的注意力公式采用不同融合内核或计算路径（如不同的分块变体，或矩阵吸收态与未吸收态切换）。典型例子是 DeepSeek MLA（详见 [DeepSeek MLA 推理机制拆解](/post/deepseek-mla-kv-compression-weight-absorption) 第 3 节）。训练与冷启动 Prefill 走未吸收的多头 MHA 路径（单头内积维 $192$），推理 Decode 与高前缀命中则为了省 HBM 带宽走矩阵吸收态 MQA 路径（把 $\mathbf{W}_i^{UK}$ 吸到 Query 侧、把 $\mathbf{W}_i^{UV}$ 延后到输出侧，单头内积维 $576$）。两套公式在实数域等价，但在 BF16 下乘法和累加顺序完全不同，单边开 Batch Invariance 无法消除两者差异。
3. **集合通信归约树（TP / EP / CP）**：推理池常开 `TP = 4` 或 `TP = 8` 压低单请求延迟，训练侧常跑 FSDP `TP = 1` 或不同的 CP 切分。行并行线性层在 `TP = 1` 与 `TP = 4` 下经历不同的卡内累加与跨卡 All-Reduce 树。除非在行并行层统一归约树——例如 **TBIK**（`arXiv:2511.17826`，ICML 2026，将卡内与跨卡归约统一到固定叶块平衡二叉树，实测 `TP = 1` 与 `TP = 4` 概率偏差为 `0.000000%`）——或对齐双方并行切分，否则跨并行度仍会产生数值偏差。
4. **`log_softmax` 数值精度**：推理采样器、Prompt `logprobs` 与训练输出头需要在相同温度缩放下的连续 FP32 logits 上执行 `log_softmax(logits.float())`，避免一侧在 BF16 上归约求和引入额外截断误差。

### 2.2 算子与路由重放：同权重逐比特对齐与多步异步的边界

**第三部分是算子与路由重放（Operator & Routing Replay）**。连续算子的误差是平滑的，而 MoE Top-$k$ 选专家属于离散分段函数，门控 logits 跨过边界就会切换整个专家 MLP 的输出。

![算子层面一致的三个组成部分以及同权重逐比特对齐与多步异步场景下 MoE 路由重放的适用边界](./assets/rl-operator-bi-vs-replay-boundary.svg)

在什么条件下需要开启 MoE 路由重放（`R2` / `R3` / DeepSeek `Keep Routing`），按两种运行状态区分（与站内 [算子确定性与 Batch 一致性内核](/post/operator-determinism-and-batch-invariance-kernels) 第 5.1 节和 [MoE RL 路由重放 R2/R3](/post/moe-rl-routing-replay-r2-r3) 第 2 节口径一致，见 2.2 节配图下半部分）：

- **状态 A · 同权重全链路逐比特对齐（Regime A）**：训练与推理的 GEMM、Attention、通信归约树、数值格式以及 MoE Router 门控和专家内核全部对齐到逐比特一致时，在同权重 Step-0 下，每层 Router 的输入激活与门控 logits 逐比特相等，Top-$k$ 选出的专家索引不会翻转。**此时 Step-0 可以不开启 R3**，省去 `[T-1, L, K]` 路由索引采集、传输与训练侧挂载，也避免 R3 在部分引擎上对前缀缓存或抢占续写的限制。
- **状态 B · 非逐比特 / 量化 Rollout，或存在多步 / 异步权重滞后（Regime B）**：实际集群常为了推理吞吐保留默认的非 Batch Invariant 内核、开启 FP8/FP4 量化或采用与训练不同的 TP/EP 切分；同时训练侧也会执行多 mini-batch 更新或异步流水线（$\theta_{k+\tau} \neq \theta_k$）。满足上述任一条件时，门控 logits 在 Top-$k$ 边界附近会发生偏移，浅层一旦切换激活专家，输出差会经残差连接逐层放大为 IS 比率尖峰。此时开启 **R3（Rollout Routing Replay / DeepSeek-V3.2 Keep Routing）** 性价比很高：用 `uint8` 存 48–64 层 MoE 路由索引仅占 KV Cache 体积的约 `0.4%`，即可在不改写底层推理核的前提下固定激活专家子空间；**R2（Vanilla Routing Replay）** 则用于固定训练侧多步更新期间的专家漂移。

工程实现上需要留意两条细节（源码分析见 [MoE RL 路由重放 R2/R3](/post/moe-rl-routing-replay-r2-r3) 第 2.2–2.3 节）：
1. **R2 / R3 不冻结 Router 梯度**：Megatron-LM 原生 `RouterReplay` 用回放索引替换 `torch.topk`，随后执行 `probs = scores.gather(1, top_indices)`，`scores` 仍在计算图中，门控权重 $W_{\mathrm{gate}}$ 正常更新；被阻断的是「新策略原本想切换到的未选中专家」的 MLP 权重梯度。
2. **高 staleness 下 R3 会累积方向偏置**：当异步滞后很大、新旧策略在大量 token 上意图切换专家时，强制回放旧路由会让梯度偏向历史子空间，此时需要缩短权重同步周期，或配合路由漂移过滤（如 RDC）与 off-policy 修正。

此外，L1–L2 还有三项基础对齐要求：
- **Tokenization 重放（TITO）**：多轮 Agentic RL 若把推理生成的 token detokenize 为文本、经外部环境拼接后再在训练侧 retokenize，JSON 键序微调、空格合并或特殊 token 切分变化都会让前缀 token ID 错位。可靠做法是在代理网关维护**在线 TITO（Token-In-Token-Out）追加式前缀森林**（详见 [Harbor 与 Agentic RL 接入生态](/post/harbor-agentic-rl-harness-ecosystem) 与 [Agentic RL 轨迹压缩与分叉](/post/agentic-rl-trajectory-compaction-branching)），直接将推理引擎输出的 `token_ids` 与 `rollout_logprobs` 传入训练端。
- **关闭前向 Dropout**：RL 训练和 Rollout 统一关闭 Dropout，避免同权重下随机掩码引入前向分歧。
- **请求级 RNG seed 与排序约定**：非贪婪采样回归测试中固定请求级 `sampling_seed`，并在 MoE Combine 等路径核对 `torch.topk(..., sorted=...)` 的列序约定（例如 `slime` 对齐 SGLang 的 `sorted=False` 语义）。

---

## 3. 采样空间一致：Top-p 与 Top-k 截断带来的支持集失配

即使 L1 的 token ID 和 L2 的前向算子全部对齐到 0-bit 误差，开启 `top_p < 1.0` 或有限 `top_k` 采样后，训练与推理之间仍然存在系统性偏差。这一层误差来自采样截断改变了动作空间的支撑集。

### 3.1 截断边界翻转与动作支持集失配

当推理侧开启 `top-p`、`top-k` 或 `min-p` 截断采样时，会产生两类问题：

1. **截断边界不连续翻转**：`top-p` 需要对词表概率排序并求前缀累加和（cumsum）。当多个候选词概率接近或累积和刚好落在阈值 $p$ 附近时，排序 tie-breaking 规则或半精度 softmax 细微差异会把边界词翻进或翻出候选集。
2. **动作支持集不等价**：这一偏差在双精度零误差下同样成立。推理侧实际从截断重归一化分布 $\pi_{\mathrm{rollout}}^{\mathrm{trunc}}$ 中采样，有效支撑集为 $\mathcal{S}_t = \{v \in \mathcal{V} : M_t(v) = 1\}$，被截断的尾部词表 $\mathcal{V} \setminus \mathcal{S}_t$ 采样概率为 $0$。标准训练框架则对全词表 $\mathcal{V}$ 计算未掩码 Softmax：

$$
\operatorname{supp}\big(\pi_{\mathrm{rollout}}^{\mathrm{trunc}}(\cdot \mid s_t)\big) = \mathcal{S}_t \;\subsetneq\; \mathcal{V} = \operatorname{supp}\big(\pi_\theta(\cdot \mid s_t)\big)
$$

动作空间不重合会带来三个直接后果（见 3.2 节配图上半部分）：

- **重要性采样比率与 KL 估计有偏**：推理侧上报的 `processed_logprobs` 以 $\sum_{v \in \mathcal{S}_t} e^{z_v / T}$ 为分母，训练侧以全词表 $\sum_{v \in \mathcal{V}} e^{z_v / T}$ 为分母。由于前者不超过后者，即便 logits 完全相等，训练侧 $\log \pi_\theta(y_t)$ 仍系统性低于推理侧 `processed_logprobs`，造成 $\rho_t = \pi_\theta / \pi_{\mathrm{rollout}} < 1$。如果改为上报未截断的 `raw_logprobs`，则上报值不等于真实采样概率，同样破坏重要性采样的无偏条件。
- **负优势更新向被截断的尾部泄漏概率质量**：Softmax 对数概率对 logits 的梯度为 $\nabla_{\mathbf{z}_t} \log \pi_\theta(y_t) = \mathbf{e}_{y_t} - \mathbf{p}_\theta$。样本获得负优势（$\hat{A}_t < 0$）时，压低已采样 token $y_t$ 的概率会把等量梯度分给其余所有词表 token，其中包括 Rollout 时被 `top-p` 屏蔽、从未参与采样的数万个低概率尾部词。多步累积后，这些未受采样检验的尾部词（异语种字符或生僻乱码 token）概率上升，导致输出语言混杂。
- **破坏下游修正算法的前提**：[Selective Importance Sampling](/post/selective-importance-sampling-off-policy-rl) 第 2.4 节与 [Score Centering](/post/score-centering-off-policy-rl-gradient) 第 3.2 节都要求训练分布与采样分布共享同一支撑集。推理截断而训练未加掩码时，SIS 的局部包络常数 $\widehat{M}_t$ 与 Score Centering 的尾部质量重标定都会失真。

### 3.2 采样掩码回传：Keep Sampling Mask

对齐截断后动作支持集的直接做法，是在推理采样阶段记录每个生成步存活的候选集合，并在训练前向按同一掩码重归一化。**DeepSeek-V3.2** 技术报告（`arXiv:2512.02556` §3.1 *Scaling GRPO*）将这一协议命名为 **Keep Sampling Mask**：推理引擎执行 `top-p` / `top-k` 截断时，记录每个生成步存活的候选掩码 $M_t \in \{0, 1\}^{|\mathcal{V}|}$（等价于存活 token ID 集合 $\mathcal{S}_t$），训练前向计算策略分布 $\pi_\theta'$ 时施加相同掩码并重归一化：

$$
z'_{t,v} =
\begin{cases}
z_{t,v} / T, & M_t(v) = 1 \\
-\infty, & M_t(v) = 0
\end{cases}
\qquad\Longrightarrow\qquad
\log \pi'_\theta(y_t \mid s_t) = z'_{t, y_t} - \log \sum_{v \in \mathcal{S}_t} \exp(z'_{t, v})
$$

![未掩码全词表训练导致的动作支持集失配与尾部概率泄漏，对比 DeepSeek-V3.2 Keep Sampling Mask 与有界采样掩码重放链路](./assets/rl-sampling-space-keep-mask-flow.svg)

对任意被截断的尾部 token $u \notin \mathcal{S}_t$，有 $\pi'_\theta(u \mid s_t) = 0$，求导可得 $\partial \log \pi'_\theta(y_t) / \partial z_{t,u} = 0$。负优势梯度只在存活集合 $\mathcal{S}_t$ 内重新分配，恢复 $\operatorname{supp}(\pi'_\theta) \equiv \operatorname{supp}(\pi_{\mathrm{rollout}}^{\mathrm{trunc}})$，同时阻止尾部乱码概率抬升。

到这里，同权重系统侧的三组控制手段就齐全了（见 3.2 节配图底部）：L1 用 **TITO** 对齐 token ID，L2 用 **算子层面一致**（Batch Invariance + 训推 MatMul/Attention/通信算子逐比特对齐 + MoE R3）对齐前向 logits 与专家子空间，L3 用 **Keep Sampling Mask** 对齐截断后的动作支持集。

### 3.3 开源有界支持集重放实现

按词表全长（例如 $152\text{K}$）为每个 token 保存密集布尔掩码，内存与网络传输开销过高，纯 `top-p` 在高熵步也可能保留上万候选。2026 年主流开源框架普遍采用**有界稀疏支持集回传（Bounded Sparse Support Replay）**：给 `top-p` 叠加显式 `top_k` 上界（常见 `64`–`128`，上限常设 `512`），每步只传存活的紧凑 `token_ids`（及可选的压缩 `logprobs`）。

核验各上游仓库主干，采样掩码回传已经打通如下实现：

| 开源项目 | 上游源码 / PR 位置 | 实现细节与带宽控制 |
| :--- | :--- | :--- |
| **`vllm-project/vllm`** | `docs/training/rollout_artifacts/sampling_mask.md`、`vllm/v1/worker/gpu/sample/output.py` | 启用 `--return-sampling-mask --logprobs-mode processed_logprobs`；要求 `temperature > 0` 且 **`top_k > 0`**（防止纯 `top-p` 产生过宽掩码），自动禁用 FlashInfer 采样器并兼容投机解码 |
| **`sgl-project/sglang`** | `python/sglang/srt/layers/sampler.py`（`_SamplingMaskCapture`、`SamplingMaskOutput`） | 提供 `sampling_mask_max_tokens` 上界保护，支持 `return_flat_raw_sampling_mask` 扁平二进制输出，减少嵌套 JSON 序列化开销 |
| **`radixark/miles`** | PR `#4815`、`miles/utils/sampling_mask.py`、`miles/backends/training_utils/data/sampling_mask.py` | 向 SGLang 请求扁平 base64 数组并解码为 `RolloutSamplingMask`（`ids` + `offsets`），与 Score Centering 共享候选支持集数组（`rollout_topk_from_support`） |
| **`THUDM/slime`** | `docker/patch/latest/sglang-top_p.patch` | 跨 PD 分离队列透传 `output_top_p_token_ids`、`output_top_p_log_probs` 与 `output_token_sampling_mask_idx`，连接 SGLang 与 Megatron 重放 |
| **`PrimeIntellect-ai/prime-rl`** | PR `#4176`（2026-10-24 合并） | 实现有界采样掩码重放（`top_p` + 默认 `top_k = 128`，最大 `512`），推理侧剔除 `-inf` 占位槽位仅传真实支持集；训练侧在重放支持集上计算精确 Score Centering 与 IcePop |
| **`verl-project/verl`** | `docs/algo/rollout_corr.md`、`verl/trainer/ppo/score_centering.py` | 在 Score Centering 路径根据推理侧签发的 `rollout_support_complete` 布尔标记自动切换精确支持集重归一化，无完整标记时回退到全词表 Top-$k$ + Tail 近似 |

在训练侧计算掩码重归一化时，不需要在完整 `[N, V]` logits 上构造同形状布尔掩码（容易 OOM）。直接按有界 `support_ids`（形状 `[N, K]`）做 `gather` 即可，词表并行下只需一次 $O(N \cdot K)$ 轻量通信聚齐存活 logits：

```python title="keep_sampling_mask_logprob.py"
import torch


def masked_support_log_probs(
    logits: torch.Tensor,          # [N, V] token logits slice
    sampled_ids: torch.Tensor,     # [N] sampled action y_t
    support_ids: torch.Tensor,     # [N, K] bounded surviving token IDs from rollout
    support_valid: torch.Tensor,   # [N, K] bool mask for variable-length nucleus rows
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute exact log pi'_theta(y_t | s_t) normalized strictly over rollout support S_t."""
    if temperature <= 0.0:
        raise ValueError("Keep Sampling Mask requires temperature > 0.")
    scaled = logits.float() / temperature
    # Gather only bounded support logits instead of allocating a full [N, V] mask
    sup_logits = torch.gather(scaled, dim=-1, index=support_ids)
    sup_logits = sup_logits.masked_fill(~support_valid, float("-inf"))
    log_z_support = torch.logsumexp(sup_logits, dim=-1)
    sampled_logit = torch.gather(scaled, dim=-1, index=sampled_ids.unsqueeze(-1)).squeeze(-1)
    return sampled_logit - log_z_support
```

> [!TIP] 未截断采样的边界条件
> 如果推理使用未截断采样（`top_p = 1.0, top_k = -1, min_p = 0.0`），行为策略本来就在全词表 $\mathcal{V}$ 上采样，不存在支持集截断失配，不需要回传采样掩码。只要启用了 `top_p < 1.0` 或 `top_k > 0`，建议同时设置 `top_k` 上界并评估开启 Keep Sampling Mask 或 `rollout_support_complete` 对齐。

---

## 4. 异步策略滞后与 Off-Policy 算法补偿

压低 L1–L3 的同权重系统偏移 $\Delta_{\mathrm{sys}}$ 后，大规模集群的 GPU 利用率与收敛稳定性取决于 L5（异步调度与多版本 Partial Rollout）和 L4（off-policy 修正与优化器步长）如何配合处理 $\Delta_{\mathrm{stale}}(\tau)$ 及残余系统误差。

### 4.1 异步 Partial Rollout 与乘性方差放大

长思维链推理和容器沙箱多轮 Agent 任务的长尾效应明显：中位轨迹长度通常为 $2\text{K}\text{–}4\text{K}$ token，长尾轨迹可达 $32\text{K}$ token 或数分钟工具超时，同步共卡架构常有超过 $80\%$ 的算力等待最后几条慢样本。主流框架演化出两类异步模式（架构细节与实测数据见 [异步 RL 系统架构演进](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles)）：

- **共卡近似 Partial Rollout 异步（如 `verl` V1 `colocate_async`）**：保留统一 GPU 池，通过水位超发（如 `watermark_batches = 2`）与满批截断，把单步等待从批内最大值降到中位数附近，未完成的长尾保留前缀跨权重版本续写；4 节点 Qwen3.5-35B-A3B 实测缩短 $35.4\%$ 耗时，接近分离式异步水平。
- **全异步分离池 + Partial Rollout（如 `verl` `separate_async`、`AReaL`、`ROLL Flash`、`NeMo-RL`、`Miles`）**：推理池与训练池独立扩缩容并流式重叠，由水位门控限制 staleness $\tau \le \tau_{\max}$，通过稀疏 Delta 或 P2P RDMA 在秒级完成权重刷新。

开启 Partial Rollout 后，单条长轨迹会由多份历史权重分段拼装（`trajectory_spans >= 2`），引发两个直接问题：

1. **Missing Old Logits 语义串扰（`arXiv:2605.12070`）**：训练器只持有当前权重，无法用单次前向还原历史分段生成时的 $\pi_{\theta_k}^{\mathrm{train}}$。如果沿用同步习惯在训练侧用 $\pi_{\mathrm{async}}$ 重算 `old_log_prob`，原本只应度量同版本引擎差的 $r_d = \pi_{\mathrm{async}} / \mu_{\mathrm{old}}$ 会混入版本滞后，而策略更新比 $r_s = \pi_\theta / \pi_{\mathrm{async}}$ 会低估真实 staleness。目前有两类主流修法：
   - **Bypass 两策略模式（`bypass_mode = True`）**：令 $\pi_{\mathrm{old}} \equiv \mu_{\mathrm{old}}$（直接使用推理侧记录的逐 token `rollout_log_probs`），跳过重算前向与历史权重快照，将总比率 $\rho_t^{\mathrm{total}} = \pi_\theta / \mu_{\mathrm{old}}$ 直接交给下游裁剪与纠偏。
   - **低开销近似解耦（Revised PPO-EWMA）**：维护随 staleness 自适应衰减的 EWMA 锚点权重 $\theta_{\mathrm{prox}}$（$\beta_{\mathrm{prox}} \approx W_{\mathrm{stale}} / (W_{\mathrm{stale}} + 2)$），并在有效保留率 $\rho_t < 0.9$ 时重置 $\theta_{\mathrm{prox}} \leftarrow \theta$，以较低显存开销恢复双阈值解耦。
2. **乘性方差放大压缩安全异步窗口**：总比率 $\rho_t^{\mathrm{total}} = \rho_t^{\mathrm{sys}} \cdot \rho_t^{\mathrm{stale}}(\tau)$ 的方差和越界拒收率随 $\tau$ 快速上升（见 4.1 节配图）。

![乘性偏移在异步 RL 中的放大动力学：未对齐引擎在 tau=1..2 达到 chi2=1 与 10% 丢弃率阈值，对齐引擎可多出 2..3 步安全异步窗口](./assets/rl-async-staleness-headroom-dynamics.svg)

对比 4.1 节配图的左右两张曲线可以看到直接差异：
- **未对齐引擎**在 $\tau = 0$ 时就带有较高的基础 $\chi^2_{\mathrm{tok}}$ 和接近 $10\%$ 的掩码拒收率。放开 $\tau = 1\text{–}2$ 或多段 Partial Rollout 后，方差会越过上限，长轨迹因更容易出现越界 token 而被高频拒收，浪费 Rollout 算力并引入**长度偏差**（短轨迹留存率高于长轨迹）。
- **已压低 $\Delta_{\mathrm{sys}}$ 的对齐引擎**将 $\tau = 0$ 基线控制在零附近，在同等稳定阈值下可以支持 $\tau = 2\text{–}4$ 的异步窗口与多版本续写，并把有效 token 保留率维持在 $90\%$ 以上。

### 4.2 Off-Policy 算法修正机制与适用边界

处理 $\tau > 0$ 的策略滞后以及成本受限时保留的残余 $\Delta_{\mathrm{sys}}$，算法层主要有五类工具（推导与源码细节见 [重要性采样与 GRPO 变体一致性](/post/rl-importance-ratio-grpo-variants-consistency)、[SIS](/post/selective-importance-sampling-off-policy-rl) 与 [Score Centering](/post/score-centering-off-policy-rl-gradient)）：

| 算法机制 | 代表出处 | 处理的误差类型 | 核心做法 | 使用边界与约束 |
| :--- | :--- | :--- | :--- | :--- |
| **TIS / MIS / Geo-RS / Token Veto** | Yao (2025)、Liu & Li (*When Speed Kills Stability*, 2025)、`arXiv:2512.23075` | 长尾 IS 比率方差爆炸（$\chi^2 \gg 1$）与极端离群轨迹 | Token-TIS 对权重封顶并保留 100% 样本；MIS / Geo-RS 按比率窗或序列几何平均过滤；Token Veto 否决含极端低比值 token 的整条轨迹 | 截断和过滤破坏零均值条件，会引入均值漂移；上界 $C$ 过大时会失去方差控制 |
| **IcePop 与 KPop** | Ring-1T (`arXiv:2510.18855`)；Ant + NUS KPop (2026) | MoE 长链失配；高置信 token 偏移与低概率探索词误删之间的冲突 | IcePop 用双侧固定比率窗 $[\alpha, \beta]$（默认 `[0.5, 5.0]`）过滤；KPop 改用对称二元伯努利 KL $\max(D_{\mathrm{KL}}^B(p_{\mathrm{train}}\|p_{\mathrm{roll}}), D_{\mathrm{KL}}^B(p_{\mathrm{roll}}\|p_{\mathrm{train}})) \le \phi$，由 $\frac{p}{2(1-p)}$ 自适应收紧高置信 token | KPop 遇非有限 KL 须强拒并监控 `bad_kl_ratio`；**不要与 DPPO/CPPO 叠加**（会覆盖安全方向豁免并重复加权） |
| **Selective Importance Sampling（SIS）** | `arXiv:2607.04728` | 长序列 token 级代理误差上界 $e^D - 1$ 随累计对数偏差 $D$ 指数增长 | 在 Proposal Top-$K$ 局部包络内做逐 token 拒绝采样，通过的 token 按权重 $1$ 的等价 on-policy 样本处理，未通过的交下游裁剪 | 要求支持集一致（开 `top-p`/`top-k` 需先对齐掩码）；与 `use_fused_kernels` 互斥 |
| **Score Centering（SC / RSC / StableReinforce）** | `arXiv:2609.20807`、`arXiv:2611.21791`、Tinker | 强量化（FP4/INT4 KV）或截断 IS 残留的 **Mean-Score Drift**（前缀 $h_t$ 上 $\bar{s}_q(h_t) \neq 0$ 导致反馈发散） | 加性减去采样分布平均得分 $\mathbb{E}_q[w_v s_v]$（Top-$k$ + Tail 或 MC-$M$），与乘性 IS 正交；叠加无权 Sampler-Learner KL 补回 logit 自饱和约束 | 需用 Bypass 真实采样概率且不能对 Top-$k$ 做局部重归一化；纯 SC 不改协方差分布，高滞后需叠加 TIS/MIS |
| **信任域变体与动态 LR 衰减** | GSPO (`2507.18071`)、SAPO (`2511.20347`)、CISPO (`2506.13585`)、DPPO (`2602.04879`)、*Beyond Precision* (`2602.01826`) | 粒度不匹配、硬裁剪丢梯度、长程优化噪声与失配互相放大 | GSPO 用序列几何平均平抑单 token 抖动；SAPO 用非对称软门控；CISPO 封顶权重不置零梯度；DeepSeek-V3.2 引入无偏 KL 与序列级 off-policy 掩码；*Beyond Precision* 监测响应长度突增并衰减学习率以抑制失配 | CISPO 依赖较低训推偏移；GSPO 阈值在 $10^{-4}$ 量级；LR 衰减不能替代错误配置或 retokenize 修复 |

Zhang、Yingru Li 等人在 ***Beyond Precision: Training-Inference Mismatch is an Optimization Problem and Simple LR Scheduling Fixes It***（`arXiv:2602.01826`，2026）中补充了优化动力学视角。在严格单步 on-policy 设定（`Qwen3-4B`，初始学习率 `1e-6`）下，恒定学习率跑至约 3000 步时，梯度噪声与训推失配指标同步上升并引发崩塌；通过响应长度预警触发学习率衰减、缩小参数更新步长后，同一套混合引擎下的训推失配明显回落。这说明训推失配会随优化轨迹动态放大：大步长更新会把参数推向数值和路由敏感区，缩小更新步长能减缓这一过程。

### 4.3 主流 RL 框架的实现配置对照

下表汇总六个主流 RL 系统在 L1–L5 各层的工程配置：

| 框架 / 系统 | L1 输入（TITO） | L2 算子层面一致（BI / 算子 / R3） | L3 采样空间掩码 | L4 Off-Policy 算法组合 | L5 异步与 staleness 控制 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`verl`（V1 主线）** | `AgentLoop` + Uni-Agent Gateway（规划合入核心） | Megatron / VeOmni 原生 R2 / R3；对接 vLLM / SGLang BI | `rollout_support_complete` 支持集对齐（SC 路径） | Rollout Correction（Token/Seq TIS、MIS、Geo-RS、IcePop、KPop）、SIS、Score Centering、DAPO/GSPO/DPPO/CPPO | `colocate_async` + `separate_async` + `TransferQueue` + `Bypass` + `sharded_p2p` / `delta_sharded` |
| **`AReaL`** | 原生 token 序列流转与可中断前缀保存 | 对接 SGLang / vLLM 确定性后端与 MoE 对齐 | 支持截断参数对齐与按需扩展 | Decoupled PPO（行为/近端解耦）、TIS、KPop（Ring-2.6 生态集成） | `StalenessManager` 容量门控 + Pause-Resume Partial Rollout + `awex` |
| **`ROLL` / `ROLL Flash`** | 环境粒度轨迹管理（`TrajEnvManager`） | 支持 Megatron MoE Router Replay | 支持推理与训练采样参数统一 | `pg_variant` 切换 `tis` / `cispo` / `topr` / `kimi15` / `ppo` | 样本/环境无屏障并发 + `async_generation_ratio` + 事务型 `ReplayBuffer` + `RemoteBatch` |
| **`NeMo-RL`** | Gym `/tokenize` 向直连 vLLM FP32 捕获演进（PR `#4148`/`#4717`） | 推进 FSDP2 + Gym R3（PR `#4170`）；对接 vLLM BI | 随 vLLM `--return-sampling-mask` 演进 | GRPO / MOPD + `top_logprobs` 支撑 Score Centering | `SingleControllerActor` + `TransferQueue` + 5 种可插拔 `PromptGroupSampler` |
| **`Miles`（承袭 `Slime`）** | Miles Session Server v1/v2 前缀森林 TITO + 模板校验 | SGLang `--enable-return-routed-experts` + R3 + `sorted=False` 列序对齐 | 原生扁平 base64 采样掩码（PR `#4815`）；Slime `sglang-top_p.patch` | TIS / IcePop / Score Centering（共享支持集数组）+ MXFP8/NVFP4 低精度 | 持久化 `FullyAsyncRolloutFn` + `DefaultDataBuffer` 两阶段过滤 + 万亿参数 P2P RDMA |
| **`MiniMax Forge V2.0`** | AFlow 零侵入网关 + Tree-MSA 前缀树 | **推理优先的比特级算子对齐**（`MegaMoE` 训练直调推理核、`split-k=1`，端到端损 `4.36%`） | 训推统一采样口径 | CISPO（单侧上界）+ MOPD + Optimizer 数值三修复（FP4 / AdamW $\varepsilon$ / Muon $\beta=0.80$） | 共址 EPD 解耦 + 预测式 P/D 热切换 + `Windowed-FIFO` + Fast MegaEngine 半异步快车道 |

---

## 5. 2025–2026 工程实践进展与选型建议

### 5.1 2025–2026 业界实践的两类技术路径

2025 年下半年至 2026 年底，各实验室与开源社区围绕算子对齐严格度和异步吞吐形成了两类主要路线（见 5.1 节配图）：

![2025 至 2026 年训推一致性业界定位图：按算子与子空间对齐严格度与异步吞吐容忍度划分的两类工程路线](./assets/rl-ti-consistency-industry-landscape.svg)

1. **DeepSeek：从子空间与算法协议（V3.2）走向底层确定性内核（V4）**
   - **DeepSeek-V3.2**（`arXiv:2512.02556` §3.1，2025-12）在扩大 GRPO 后训练算力时采用四项机制：**Unbiased KL Estimate**、**Off-Policy Sequence Masking**、**Keep Routing** 与 **Keep Sampling Mask**。该方案允许训推底层算子保留差异，用路由重放和采样掩码消除高方差离散断裂，再由序列掩码和无偏 KL 控制残余偏差。
   - **DeepSeek-V4**（`arXiv:2606.19348` §3.3，2026-04）将对齐下沉到内核层：用自研 **DeepGEMM** 替代 cuBLAS 消除主路径动态 Split-K；用单 SM 核配合 Hopper/Blackwell Thread Block Cluster DSMEM 多 SM 核实现双内核同序波次填充；用每 SM 独立缓冲与跨 Rank 隔离消除稀疏注意力与 MoE 反向 `atomicAdd` 竞争，将前向 `train-infer KL` 压回零附近。
2. **Thinking Machines Lab 与开源推理算子生态（vLLM / SGLang / TBIK）**
   - Thinking Machines Lab（2025-09）的 *Defeating Nondeterminism in LLM Inference* 推动了 Batch Invariance 内核落地。随后 vLLM（`VLLM_BATCH_INVARIANT=1`、Breakable CUDA Graphs、PR `#75082` 固定分段 Split-K）与 SGLang（`--enable-deterministic-inference`、`fa3`/`fa4`/`triton` Radix Cache 确定性、`--rl-on-policy-target`、SM100+ FlashInfer Batch Invariant BF16/MXFP8/MoE）将端到端开销从早期原型的 `61.5%` 降到 `25%–45%`（平均约 `34.35%`）。
   - **TBIK**（`arXiv:2511.17826`，ICML 2026）解决了跨张量并行维度归约树不一致问题（`TP=1` vs `TP=4` 偏差 `0.000000%`），其 Hopper `wgmma` 后端相对 Triton 版提速 $1.65\times\text{–}2.11\times$。
3. **垂直自研底座与开源异步集群的并行发展**
   - **MiniMax-M4 / Forge V2.0**（`arXiv:2612.11484` §5.4）在垂直一体化栈上实现了推理优先的算子比特级对齐：推理保留 `97.25%` 效率、训练 `87.50%`、端到端损失 `4.36%`，配合半异步快车道与 Rollout-Driven EPLB，将 P99 staleness 降低 `68%`（详见 [MiniMax-M4 后训练与 RL 体系拆解](/post/minimax-m4-rl-mopd-forge)）。
   - **InclusionAI（Ring-1T IcePop / KPop + AReaL）、ByteDance（`verl`）、RadixArk / Zhipu（`Miles` / `Slime`）、NVIDIA（`NeMo-RL`）、Alibaba（`ROLL`）与 Prime Intellect（`prime-rl`）** 将「TITO + R3 + 有界 Keep Sampling Mask + Bypass / Revised PPO-EWMA + TIS/KPop/SC + 异步 Partial Rollout」做成开源多模型集群的常用配置。

### 5.2 两类路径的成本边界与场景选型

两类路径的前置条件与工程成本各有侧重：

- **路径 A · 严格算子逐比特对齐（Strict Bitwise / 垂直自研内核）**
  - **前置条件**：团队可控模型与内核栈，或可接受 Batch Invariance 推理约 `25%–45%` 的吞吐开销（如当前 vLLM / SGLang 确定性模式实测区间）与跨 TP 对齐约束；训推保持一致数值精度，不依赖异构非对齐量化加速。
  - **收益**：同权重 $\Delta_{\mathrm{sys}} \equiv 0$；单步同步时可省去重算 `old_log_prob`，Step-0 可不开 R3；精度排查时可直接排除底层算子噪声，CISPO 这类无停步算法也能稳定收敛。
  - **成本与边界**：开源多模型平台上跨仓库维护同步内核的成本高；**不能自动解决 $\tau > 0$ 的异步权重滞后、多 mini-batch 复用和未对齐的 `top-p`/`top-k` 采样截断**。
- **路径 B · 高速 Rollout + 重放与掩码 + Off-Policy 算法 + 异步窗口**
  - **前置条件**：基于开源推理与训练引擎异构部署多架构大模型、高稀疏 MoE、FP8/FP4 量化推理或多轮 Agentic RL（如 `vLLM` / `SGLang` 搭配 `verl` / `Miles` / `AReaL` / `ROLL` / `NeMo-RL`）。
  - **收益**：保留推理引擎全部吞吐优化（CUDA Graph、吸收态注意力、FP8/FP4 量化、任意 TP/EP 解耦部署）；用较低数据面开销（TITO + 约 `0.4%` KV 体积的 `uint8` R3 + 有界 Keep Sampling Mask）消除离散断裂，把残余连续误差与 $\tau = 1\text{–}4$ 的异步滞后交给 Bypass + TIS/KPop/SIS/Score Centering + 动态 LR 处理。
  - **成本与边界**：需要维护路由索引、采样掩码、候选 `log_prob` 等跨引擎数据契约及对应监控（$\chi^2_{\mathrm{tok}}$、无效 KL 比例、越界率、采样头部质量）；高 staleness 下需防范 R3 偏置累积。

按实际任务形态，可对照下表选择配置：

| 业务场景 | 建议路径 | 基础配置 | 扩展项与排障入口 |
| :--- | :--- | :--- | :--- |
| **精度排查、框架回归 CI、算法消融对照** | **路径 A（严格对齐）** | 开启 Batch Invariance 确定性推理（如 vLLM `VLLM_BATCH_INVARIANT=1` 或 SGLang `--enable-deterministic-inference`）、固定请求级 `seed`、同步 $\tau = 0$ | 出现首偏步异常时，按 [大规模 RL 训练精度定位方法论](/post/rl-training-precision-debugging-methodology) 执行四层基线收口、Rollout 打桩与单步逐算子二分 |
| **中小规模稠密模型（$\le 32\text{B}$，短中上下文）** | **路径 A 或轻路径 B** | 对齐温度、FP32 `log_softmax` 与 `top-p` 支持集；可先测共卡异步 + `Bypass` 模式压缩长尾 | 需要严格算法基线时单卡或同 TP 开 Batch Invariance 内核；偏吞吐时用 Token-TIS + DAPO/DPPO |
| **开源栈百亿至万亿级 MoE / 量化长思维链 RL** | **路径 B（重放 + 算法）** | FP32 Router 门控 + **R3（`uint8`）** + 开 `top-p`/`top-k` 时配 **有界 Keep Sampling Mask** + `Bypass`（或 Revised PPO-EWMA） | 叠加 **KPop / Geo-RS + Score Centering**（强量化优先 SC+TIS，不要把 KPop 与 DPPO/CPPO 混开）；放开异步 $\tau \in [1, 4]$ 前先在 $\tau = 0$ 验收基础 `k3_kl` 与 $\chi^2_{\mathrm{tok}}$ |
| **长程多轮 Agentic RL（沙箱、工具调用、上下文压缩）** | **路径 B（TITO + Partial Rollout）** | **在线 TITO 前缀森林**（避免 retokenize）+ `Bypass Mode`（避开 Missing Old Logits）+ 会话亲和路由 + Partial Rollout | 配合共卡或分离式异步调度 + 响应长度预警触发 LR 衰减；MoE 同步加开 R3 与支持集掩码 |
| **全栈自研模型与底层内核团队** | **融合路径（路径 A 底座 + 半异步）** | 推理优先的比特级算子对齐（参考 Forge V2.0 / DeepSeek-V4）+ 统一低精度前向契约 | Step-0 可省去 R3 管道，叠加半异步快车道、Rollout-Driven EPLB 与 CISPO/SAPO |

排查和治理 RL 训推一致时，先在 $\tau = 0$ 下按输入 token、算子层面一致和采样空间三层收紧 $\Delta_{\mathrm{sys}}$，再根据实测的 $\chi^2_{\mathrm{tok}}$ 与有效保留率逐步放开异步 staleness $\tau$ 和 Partial Rollout 跨度，能够在稳定性和集群吞吐之间得到可量化的平衡。

---

## 参考文献

1. DeepSeek-AI. **[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)**. arXiv:2512.02556, 2025. — 第 3.1 节 *Scaling GRPO* 提出 Keep Routing、Keep Sampling Mask、Unbiased KL Estimate 与 Off-Policy Sequence Masking 四项稳定化策略。
2. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — 第 3.3 节介绍 DeepGEMM、单/多 SM DSMEM 双内核同序解码与无 `atomicAdd` 反向确定性内核库。
3. Horace He and Thinking Machines Lab. **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Thinking Machines Lab Blog, September 2025. — 说明 Batch Invariance 缺失是 `temperature=0` 非确定性的根因，给出 RMSNorm、GEMM 与固定 Split-Size Attention 方案。
4. Yaxiang Zhang, Yingru Li, Jiacai Liu, Jiawei Xu, Ziniu Li, Qian Liu, and Haoyuan Li. **[Beyond Precision: Training-Inference Mismatch is an Optimization Problem and Simple LR Scheduling Fixes It](https://arxiv.org/abs/2602.01826)**. arXiv:2602.01826, 2026. — 从优化动力学角度分析训推失配与梯度噪声同步放大，提出响应长度预警与学习率衰减抑制失配。
5. Jiacai Liu, Yingru Li, Yuqian Fu, Jiawei Wang, Qian Liu, and Yu Shen. **[When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch](https://richardli.xyz/rl-collapse)**. Blog Series, September 2025; Yingru Li et al. **[Trust Region Masking for Long-Horizon LLM Reinforcement Learning](https://arxiv.org/abs/2512.23075)**. arXiv:2512.23075, 2025. — 用 TV 距离与 $\chi^2$ 散度刻画训推失配崩塌机制，并给出 `verl` Rollout Correction（TIS/MIS/Geo-RS）的理论依据。
6. Feng Yao et al. **[Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl)**. Technical Blog, 2025. — 分析同步混合引擎下的隐性 Off-Policy 现象并评估 Token-TIS 修正效果。
7. InclusionAI / Ant Group. **[Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model](https://arxiv.org/abs/2510.18855)**. arXiv:2510.18855, 2025. — 在万亿参数 MoE 模型 Ring-1T 中提出双侧比率掩码 IcePop 抑制长思维链训推失配。
8. Wenhan Ma et al. **[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)**. arXiv:2510.11370, 2025; Chujie Zheng et al. **[Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374)**. arXiv:2512.01374, 2025. — 提出 Rollout Routing Replay（R3）并给出训推差与策略滞后双源分解。
9. Zhong Guan et al. **[Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction](https://arxiv.org/abs/2605.12070)**. arXiv:2605.12070, 2026. — 形式化多版本 Partial Rollout 中的 Missing Old Logits 语义串扰，对比 Bypass Mode、精确恢复与 Revised PPO-EWMA。
10. Jiacheng Zhang et al. **[Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch (TBIK)](https://arxiv.org/abs/2511.17826)**. ICML 2026 / arXiv:2511.17826, 2025. — 用统一平衡二叉树归约实现跨张量并行维度（`TP=1` vs `TP=4`）的 `0.000000%` 概率偏差。
11. Penghui Qi et al. **[Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/abs/2510.26788)**. arXiv:2510.26788, 2025. — 从浮点尾数精度角度对比 BF16 与 FP16 对 RL 训推一致性的影响。
12. Martin Marek et al. **[Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807)**. arXiv:2609.20807, 2026; **[Regularized Score Centering](https://arxiv.org/abs/2611.21791)**. arXiv:2611.21791, 2026. — 分析训推失配下的 Mean-Score Drift 反馈环并提出与 IS 正交的加性去偏与 Sampler-Learner KL 信任域。
13. vLLM, SGLang, verl, Miles, Slime & prime-rl Upstream Repositories. **[vLLM Sampling Mask Docs](https://github.com/vllm-project/vllm/blob/main/docs/training/rollout_artifacts/sampling_mask.md)**、`sgl-project/sglang` (`python/sglang/srt/layers/sampler.py`)、**[verl Rollout Correction](https://github.com/verl-project/verl/blob/main/docs/algo/rollout_corr.md)**、**[Miles PR #4815](https://github.com/radixark/miles/pull/4815)**、**[Slime `sglang-top_p.patch`](https://github.com/THUDM/slime/blob/main/docker/patch/latest/sglang-top_p.patch)** 与 **[prime-rl PR #4176](https://github.com/PrimeIntellect-ai/prime-rl/pull/4176)**, 2026. — 本文第 3–4 节核验的 Keep Sampling Mask、有界采样支持集重放与 Rollout Correction 上游实现。
