---
title: "RL ChunkLoss 设计与实现：破解大词表长序列后训练的 LM Head 显存瓶颈"
subtitle: "基于 verl 与 Megatron-Core 拆解分块前向、叶子求导取系数提前反向、Float16Module 精度边界与 CP 正交切分"
date: "2026-12-09"
updated: "2026-12-17"
category: "post-training"
keywords: ["ChunkLoss", "verl", "Megatron", "显存优化", "策略梯度"]
summary: "在大词表与长序列强化学习训练中，尾 PP Stage 的 LM Head logits 与 FP32 log-softmax/entropy 保存张量往往成为 OOM 主因。本文基于 verl 与 Megatron-Core 架构，系统阐述作者原创设计的分块前向（Level 1）与叶子求导取系数提前反向（Level 2）的数学原理、代码实现与工程边界。"
featured: false
original: true
originalNote: "本文提出的 RL ChunkLoss 两级分块与「叶子求导取系数」提前反向方法为作者基于 verl 与 Megatron-Core 工程实践原创设计，欢迎交流、复现与引用，转载请注明出处。"
---

在大词表（$128\text{K}$–$256\text{K}$）与长思维链（$16\text{K}$–$64\text{K}$）强化学习（RL）训练中，尾 Pipeline Parallel（PP）Stage 往往率先在策略更新阶段（`update_actor`）触发 OOM。排查显存分配栈后，常见根因并不在 Decoder 激活或优化器状态，而在模型末端的 LM Head 与 `log_probs` / `entropy` 计算通路。

常规前向一次性产出整段序列的全词表 `logits`，并在自动微分图中把 FP32 版本的 `softmax` 和 `entropy` 中间张量一直保留到反向传播结束。针对这一问题，**本文提出的 RL ChunkLoss 两级分块与「叶子求导取系数」提前反向机制，是作者基于 `verl` 与 `Megatron-Core` 工程实践原创设计的系统方法**：它将「全序列一次性过头计算」通路拆解为按序列维度分块执行的 **Level 1（分块前向）** 与 **Level 2（叶子求导取系数 + 逐块提前反向）** 两级机制，在不改动任何 RL 策略损失函数与 Megatron 流水线调度器的前提下，将尾 Stage 的词表维显存驻留降低一个数量级。

---

## 一、为什么 LM Head 会顶爆 RL 尾 Stage 显存

### 1.1 什么是 ChunkLoss：概念澄清与显存杠杆

ChunkLoss 不是某一种新的损失函数，而是把「对整条序列一次性过 LM Head 并计算损失」改造成「沿序列维度切成 $N$ 块，逐块执行 LM Head 与后处理（并在 Level 2 中逐块提前反向释放）」的系统范式。

该设计的全部收益来自**词表维度与隐藏维度的数量级落差**。以常见开源大词表模型参数为例：词表大小 $V = 151{,}936$，张量并行度 $\text{TP} = 4$，单卡局部词表维度 $V/\text{TP} = 37{,}984$；隐藏维度 $h = 5120$。两者相差 **$7.42\times$**。

常规路径在尾 Stage 保留 $\mathcal{O}(s_{\text{cp}} \cdot V/\text{TP})$ 量级的常驻张量，其中 $s_{\text{cp}}$ 为当前 Context Parallel（CP）rank 持有的 packed 序列长度。ChunkLoss 将显存占用重构为：

$$
\underbrace{\mathcal{O}\!\left(s_{\text{cp}} \cdot \frac{V}{\text{TP}}\right)}_{\text{全序列词表维常驻}}
\;\longrightarrow\;
\underbrace{\mathcal{O}\!\left(\frac{s_{\text{cp}}}{N} \cdot \frac{V}{\text{TP}}\right)}_{\text{单块词表维瞬态}}
\;+\;
\underbrace{\mathcal{O}\!\left(s_{\text{cp}} \cdot h\right)}_{\text{隐藏维常驻}}
$$

只要 $V/\text{TP} \gg h$，用隐藏维的轻量常驻换取词表维张量缩小至 $1/N$，即可获得数 GiB 级别的净显存收益。

### 1.2 四类显存放大源（对应 verl + Megatron-Core 通路）

检视开源 `verl`（`verl/workers/engine/megatron/transformer_impl.py` 与 `utils/tensor_parallel.py`）和 `Megatron-Core`（`megatron/core/transformer/module.py` 与 `ops/loss/cross_entropy.py`）的标准训练链路，尾 PP Stage 的显存峰值由四类张量叠加形成：

1. **BF16 Logits 与 FP32 升宽瞬态共存**：`GPTModel` 末层的 `ColumnParallelLinear` 输出 BF16 `logits`（$2 s_{\text{cp}} V/\text{TP}$ 字节）。随后外层 `Float16Module.forward` 在末 PP Stage 调用 `float16_to_fp32(outputs)`，新分配一份 FP32 `logits`（$4 s_{\text{cp}} V/\text{TP}$ 字节）。在升宽完成、旧张量释放前，两份全词表张量并存。
2. **`VocabParallelCrossEntropy` 保存的 FP32 Softmax**：`verl` 的 `vocab_parallel_log_probs_from_logits` 调用 Megatron-Core 的 `vocab_parallel_cross_entropy`。该算子原地将 FP32 `logits` 改写为 `exp_logits`（归一化概率），并通过 `ctx.save_for_backward(exp_logits, ...)` 保留至反向传播结束，持续占据 $4 s_{\text{cp}} V/\text{TP}$ 字节。
3. **可微熵正则导致的 3 倍 FP32 驻留**：当 `calculate_entropy=True` 且需要梯度（`entropy_coeff > 0`）时，由于交叉熵会原地改写 `logits`，`verl` 的 `_lm_head_logits_processor` 必须先执行 `logits_bak = logits.clone()`。而 `_VocabParallelEntropy.forward` 又通过 `ctx.save_for_backward(vocab_parallel_logits, softmax_logits, ...)` 保存两份全词表 FP32 张量，加上交叉熵保存的 `exp_logits`，共有 **3 份完整 FP32 词表张量**（$12 s_{\text{cp}} V/\text{TP}$ 字节）一直存活到反向阶段。
4. **多流 MTP（Multi-Token Prediction）视图保活**：对于启用 $m$ 流 MTP 头的架构，如果模型在 LM Head 之后才切出主流 `logits[:, :b, :]` 给 RL 使用，PyTorch 切片返回的是共享底层存储的 view，整块 $m$ 流 `logits`（$2m \cdot s_{\text{cp}} V/\text{TP}$ 字节）将被迫保活到反向结束，且 $(m-1)/m$ 的头矩阵乘法算力被白白浪费。

### 1.3 逐字节显存模型、分块数 $N$ 敏感度与三项核算口径

取一组贴近开源 32B–72B / MoE 大词表长上下文 RL 训练的配置：$s_{\text{cp}} = 16{,}384$，$V/\text{TP} = 37{,}984$（对应 $V = 151{,}936, \text{TP} = 4$），$h = 5120$，模型权重为 BF16，分块数 $N = 8$。各基础张量体积如下（$1\text{ GiB} = 2^{30}\text{ B}$）：

- 单流 BF16 `logits`：$16384 \times 37984 \times 2\text{ B} = 1.159\text{ GiB}$
- 单流 FP32 `logits` / `exp_logits`：$16384 \times 37984 \times 4\text{ B} = 2.318\text{ GiB}$
- 单流 BF16 `hidden_states`：$16384 \times 5120 \times 2\text{ B} = 0.156\text{ GiB}$
- FP32 `GradAccumulator` 缓冲（Level 2 新增常驻）：$16384 \times 5120 \times 4\text{ B} = 0.312\text{ GiB}$
- 全量 FP32 `log_probs` / 梯度系数 `coeff`：$16384 \times 4\text{ B} \approx 0.062\text{ MiB}$（相对 GiB 量级可忽略）

![尾 PP Stage 单卡 LM Head 峰值显存对比（Level 0 vs Level 1 vs Level 2）](./assets/rl-chunkloss-memory-lifecycle.svg)

将不同 RL 训练场景下的单卡、单 micro-batch 尾 Stage 峰值显存汇总如下（单位：GiB，$N=8$）：

| 训练场景 | Level 0（基线，$N=1$） | Level 1（分块前向，$N=8$） | Level 2（提前反向，$N=8$） | 收益机制拆解 |
| :--- | :---: | :---: | :---: | :--- |
| 单流训练（$m=1$，无熵正则） | `3.48` | `2.46`（省 `1.01`） | `0.75`（省 `2.73`） | L1 消除 BF16+FP32 瞬态并存峰值；L2 将 `2.32 GiB` CE saved 压缩为 `1/N` 瞬态 |
| 单流训练（$m=1$，`entropy_coeff > 0`） | `6.96` | `7.10`（无收益） | `1.33`（省 `5.63`） | L1 保持完整 autograd 图，3 份 FP32 saved 全部滞留；必须靠 L2 逐块反向释放 |
| 多流 MTP 仅训主流（$m=4$，无熵正则） | `6.96` | `2.62`（省 `4.34`） | `0.90`（省 `6.05`） | L1 在头前切主流，同时消灭 4 流 view 驻留并省去 75% LM Head 矩阵乘算力 |
| 推理式前向（`forward_only=True`，`m=1`） | `3.48` | `0.43`（省 `3.04`） | — | `no_grad` 下无 saved tensor，L1 单独实现约 $8\times$ 峰值压降 |

设 $s = s_{\text{cp}}$、$V_{\text{local}} = V/\text{TP}$、$k_{\text{saved}} \in \{1, 3\}$ 表示反向需保留的全词表 FP32 张量份数（无熵正则取 $1$，可微熵正则取 $3$），可写出两级峰值显存的通用近似公式：

$$
M_{\text{L1}}(N) \approx s \cdot V_{\text{local}} \cdot \left(\frac{2}{N} + 4 k_{\text{saved}}\right) + \mathbb{I}_{m > 1} \cdot 2 s h
$$

$$
M_{\text{L2}}(N) \approx s \cdot V_{\text{local}} \cdot \frac{2 + 4 k_{\text{saved}}}{N} + 4 s h + \mathbb{I}_{m > 1} \cdot 2 s h
$$

代入 $N \in \{4, 8, 16\}$ 观察边际收益（以 $m=1$ 无熵正则与 $m=4$ MTP 为例）：

| 分块数 $N$ | $m=1$ 无熵正则 L2 峰值（净省） | $m=1$ 可微熵 L2 峰值（净省） | $m=4$ MTP L2 峰值（净省） |
| :---: | :---: | :---: | :---: |
| `4` | `1.18 GiB`（省 `2.30 GiB`） | `2.34 GiB`（省 `4.61 GiB`） | `1.34 GiB`（省 `5.62 GiB`） |
| `8` | `0.75 GiB`（省 `2.73 GiB`） | `1.33 GiB`（省 `5.63 GiB`） | `0.90 GiB`（省 `6.05 GiB`） |
| `16` | `0.53 GiB`（省 `2.95 GiB`） | `0.82 GiB`（省 `6.14 GiB`） | `0.69 GiB`（省 `6.27 GiB`） |

因为瞬态项按 $1/N$ 衰减，$N$ 从 $4$ 增至 $8$ 带来明显下降，从 $8$ 增至 $16$ 的增量收益已不足 `0.25 GiB`（可微熵下约 `0.5 GiB`），同时会增加 Python 循环与算子发射次数，因此 **`N = 8` 通常是大词表场景的工程甜点**。

> [!NOTE] 显存核算中的三项易错口径
> 1. **`hidden_states` 基张量对消**：在基线路径中，进入 LM Head 的 `hidden_states` 同样需要为 `output_layer.weight` 的权重梯度计算而保存。两条路径均持有该张量，差值对消，不应重复计为 ChunkLoss 的新增开销；仅在多流 MTP 切片时计入主流 `.contiguous()` 拷贝（$2sh$）。
> 2. **并行维度受益范围**：上述公式按单卡局部量（$s_{\text{cp}}, V/\text{TP}$）推导，直接对应单张 GPU 的收益。在 PP 维度上**仅尾 PP Stage 受益**（其余 Stage 没有 LM Head）；在 TP 与 CP 维度上，尾 Stage 内的每个 rank 等额受益；DP 维度完全复制。
> 3. **in-flight micro-batch 倍数**：在非重叠单微批反传下，尾 Stage 同时只驻留 1 个 micro-batch 的头路径张量；若流水线在尾 Stage 存在多个未释放的 in-flight micro-batch，基线占用与分块收益按 in-flight 数量同步放大。

---

## 二、RL 为什么不能直接照搬预训练 Chunked CE，也无法完全依赖 Fused Kernel

### 2.1 预训练 CE 与 RL 策略损失的三个结构差异

预训练阶段已经普遍采用分块交叉熵（Chunked Cross-Entropy）：模型前向跳过 LM Head 直接返回 `hidden_states`，随后在 `loss_func` 内对每个 chunk 独立计算交叉熵并立刻反向。但 RL 策略训练存在三个结构性差异，导致预训练方案无法直接套用：

1. **消费接口不同**：预训练直接把 `logits` 归约为标量交叉熵；RL 训练（如 [GRPO 算法原理与单步实现](/post/grpo-algorithm-mechanics)）则要求先经 `logits_processor` 将词表维 `logits` 转换为逐 token 的小张量 `log_probs`（形状 `[b, s]`）以及可选的 `entropy`，再送入策略损失函数。如果只让模型返回 `hidden_states` 而不重构后处理层，下游 `logits_processor` 会将隐藏态误当作词表 `logits` 计算，直接崩溃或产生静默错误。
2. **策略损失家族庞大且迭代频繁**：以开源 `verl/trainer/ppo/core_algos.py` 为例，内置的策略损失注册表已涵盖 `vanilla`（PPO / GRPO clip）、`gspo`、`dppo_tv`、`dppo_kl`、`sapo`、`clip_cov`、`kl_cov`、`geo_mean`、`cispo` 以及 `bypass_mode`（`ppo_clip` / `reinforce` 组合），外加 `kl_penalty` 与 `entropy_loss`。若按预训练思路为每种损失手写分块公式，维护成本极高。
3. **跨 token 与跨序列全局统计量破坏了可分解性**：预训练交叉熵天然满足逐 token 可加性 $L = \sum_t w_t \cdot \mathrm{ce}_t$，每个 chunk 可独立构造局部标量 $\sum_{t \in \text{chunk}} w_t \cdot \mathrm{ce}_t$ 并立刻反向。而现代 RL 算法普遍依赖全序列乃至全批次统计量，例如：
   - **GSPO（Group Sequence Policy Optimization）**：`verl` 的 `compute_policy_loss_gspo` 先对整条回复计算序列级平均对数比率 $\bar{\delta}_i = \frac{1}{|y_i|}\sum_t (\log \pi_\theta - \log \pi_{\text{old}})$，再经直通估计器构造每个 token 的序列重要性比率。在看完整条回复前，单个 chunk 无法算出 $\bar{\delta}_i$。
   - **Bypass Mode off-policy 校正**：`verl` 的 `compute_policy_loss_bypass_mode` 会在 `torch.no_grad()` 下利用当前策略 `log_probs` 与推理侧 `rollout_log_probs` 计算序列级重要性采样权重、全批次归一化因子（`rollout_is_batch_normalize`）、拒绝采样掩码与 token veto 掩码，再分发给底层损失函数。
   - **协方差与分位数筛选类损失（如 `clip_cov` / `kl_cov`）**：需要收集整批或整条序列的 `log_probs` 分布后才能决定哪些 token 参与梯度更新。

### 2.2 四条显存优化路线的定位与边界对比

围绕 LM Head 显存瓶颈，开源社区存在四条常见路线。下表梳理它们在 `verl + Megatron-Core` 栈中的定位与取舍：

| 方案 | 典型代表 | 消灭全量 Logits | 消灭 FP32 Saved | 额外 Head 算力 | 生态与算子限制 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 仅分块算熵 | `verl` `vocab_parallel_entropy_with_chunking` | 否 | 仅缓解熵中间态 | 几乎无 | `logits` 已全量物化，无法消除 CE saved 与多流 view 驻留 |
| 融合线性交叉熵 | `verl` `use_fused_kernels`（Triton / TileLang / Liger，受 Cut Cross-Entropy 启发） | 是 | 是 | 视实现而定（通常无或极低） | 强绑定内核支持的输出头形态；难以兼容自定义 `logits_processor`（如 `verl` 明确禁止与 `calculate_sum_pi_squared` 同开），新硬件/多流变体适配成本高 |
| **RL ChunkLoss Level 1** | 分块前向（保留完整 autograd 图） | 是 | 否 | 无（多流 MTP 反而省 75%） | 纯 PyTorch / Megatron 原语，硬件无关，前向与基线严格对齐；`forward_only` 与多流场景收益显著 |
| **RL ChunkLoss Level 2** | 叶子求导取系数 + 逐块提前反向 | 是 | 是 | 多 1 遍 LM Head 前向 | 纯 PyTorch / Megatron 原语，**对任意可微 RL 损失零侵入**；要求 `dropout = 0`，放弃与基线的二进制 bit 一致 |

如果集群硬件与模型配置落在 `use_fused_kernels` 支持矩阵内、且无需自定义 `logits_processor` 钩子，优先选择融合算子；一旦涉及自定义 logits 处理（采样掩码、Top-K 蒸馏、多流 MTP 裁剪）或异构加速器生态，RL ChunkLoss 提供了通用性更强的系统级解法。

---

## 三、核心架构：两级分块与「叶子求导取系数」两遍法

观察 `verl/workers/utils/losses.py` 中的 `ppo_loss` 与 `core_algos.py` 全文，可以得到一条关键代码事实：

> [!IMPORTANT] Loss 无关架构的唯一前提
> 所有 RL 策略损失（含 PPO/GRPO、GSPO、DPPO、Bypass Mode、KL 正则与熵正则）都可以写成 $L = f(\boldsymbol{\ell}[, \boldsymbol{e}])$，其中**唯一需要求导的输入张量是逐 token 的 $\boldsymbol{\ell} = \log p$（以及 `entropy_coeff > 0` 时的熵 $\boldsymbol{e}$）**；其余输入（`old_log_probs`、`advantages`、`response_mask`、`rollout_is_weights`、`ref_log_prob`）在计算图中均已处于 detached 状态。

基于这一事实，把分块与提前反向封装在「`hidden_states` → `log_probs` / `entropy`」转换层，即可做到**策略损失函数一行不改、Megatron 流水线调度器一行不改**。

### 3.1 Level 1：分块前向（Chunked Forward）

在 `chunk_seq_num > 1` 且未启用提前反向（或处于 `forward_only=True` 推理式前向）时，执行 Level 1：

1. 模型在尾 PP Stage 的 `post_process` 段跳过常规全量 LM Head，直接输出隐藏态 `hidden_states`（若启用 Sequence Parallel，先在序列维聚齐；若含多流 MTP，先切出主流并 `.contiguous()`）。
2. 驱动器将 `hidden_states` 与 `logits_processor_args`（如 `label`、`temperature` 以及任何逐 token 掩码/Top-K 索引）沿 packed 序列轴同步切分为 $N$ 个 chunk（使用 `torch.chunk`，天然容忍序列长度不能被 $N$ 整除）。
3. 循环遍历 $k = 1 \dots N$，逐块调用 `output_layer` 与原有的 `_lm_head_logits_processor`，收集各块的 `log_probs_k`（及可选 `entropy_k` 等字段）。
4. 在 packed 空间沿序列轴执行 `torch.cat` 拼接，再调用原有的 `postprocess_packed_seqs` / `postprocess_thd_engine` 解包回 `[b, s]` 布局，交给下游 `ppo_loss`。

由于 LM Head 矩阵乘、词表并行 `log_softmax`（TP 组内 `all_reduce` 求 max 与 sum-exp）、熵计算以及温度缩放均为**逐 token 独立操作**，沿序列维分块与这些算子完全正交。在修复 §5.1 所述的 `Float16Module` dtype 边界后，确定性算子下 Level 1 的前向输出与基线严格逐位一致（bitwise identical），且 autograd 计算图完整保留。

### 3.2 Level 2：提前反向的数学基础——链式法则解耦

Level 1 无法消除训练态下为反向传播保留的 FP32 `exp_logits` 与 `_VocabParallelEntropy` 中间张量。要做到「算完一个 chunk 立刻反向并释放其全部 saved tensors」，必须解决 §2.1 提出的难题：策略损失含跨 token 统计量，单看一个 chunk 写不出局部标量损失。

由多元链式法则，无论策略损失 $L = f(\boldsymbol{\ell}, \boldsymbol{e})$ 内部嵌套多少层跨序列聚合、条件截断或批次归一化，它对隐藏态 $H \in \mathbb{R}^{s_{\text{cp}} \times h}$ 与 LM Head 权重 $W$ 的梯度都严格满足线性分解：

$$
\frac{\partial L}{\partial H}
= \sum_{t=1}^{s_{\text{cp}}} c_t^{\ell}\,\frac{\partial \ell_t}{\partial H}
+ \sum_{t=1}^{s_{\text{cp}}} c_t^{e}\,\frac{\partial e_t}{\partial H},
\qquad
\frac{\partial L}{\partial W}
= \sum_{t=1}^{s_{\text{cp}}} c_t^{\ell}\,\frac{\partial \ell_t}{\partial W}
+ \sum_{t=1}^{s_{\text{cp}}} c_t^{e}\,\frac{\partial e_t}{\partial W}
$$

其中逐 token 梯度系数定义为：

$$
c_t^{\ell} := \frac{\partial L}{\partial \ell_t},
\qquad
c_t^{e} := \frac{\partial L}{\partial e_t}
$$

这一分解揭示了两个关键性质：

1. **系数与上游计算图解耦**：$c_t^{\ell}$ 和 $c_t^{e}$ 是纯数值张量，仅取决于全量 $(\boldsymbol{\ell}, \boldsymbol{e})$ 的**取值**以及损失函数 $f$ 的代码路径，不依赖 $\boldsymbol{\ell}$ 背后是否挂着 LM Head 与 Decoder 的计算图。
2. **局部人造标量精确复现全图反向**：一旦拿到了冻结的常数向量 $(c^{\ell}, c^{e})$，对第 $k$ 个 chunk 构造人造标量 $s_k = \alpha \sum_{t \in \text{chunk } k} (c_t^{\ell}\,\hat{\ell}_t + c_t^{e}\,\hat{e}_t)$ 并立即调用 `s_k.backward()`，autograd 就会精确累加该块对 $H_k$ 与 $W$ 的偏导贡献。

换言之，预训练 Chunked CE 中「先算全局有效 token 数，再逐块构造加权交叉熵反向」只是上述方法在 $c_t = -w_t / N_{\text{valid}}$ 时的特例；「叶子求导取系数」将其推广到了任意可微 RL 策略损失。

### 3.3 Pass A 与 Pass B：一张单体计算图如何拆成三段

Level 2 将原本连成一体的「Decoder → LM Head → LogP → Policy Loss」大图拆为三个独立阶段，阶段间仅通过体积极小的系数张量 `coeff` 与 `GradAccumulator` 衔接：

![RL ChunkLoss Level 2：叶子求导取系数与提前反向数据流](./assets/rl-chunkloss-two-pass-architecture.svg)

#### Pass A：无梯度生产全量值 + 人造叶子求导取系数

1. **无梯度分块前向**：在 `torch.no_grad()` 上下文内，逐 chunk 调用 `output_layer` 与原 `_lm_head_logits_processor`。由于不构建 autograd 图，每个 chunk 的 BF16 `logits` 与 FP32 临时缓冲区算完即释，显存仅留存打包拼接并解包后的全量 `log_probs`（以及可选 `entropy`、监控指标），总占用通常在几百 KB 到数 MB。
2. **全量叶子化**：对解包到全量 `[b, s]` 空间的 `log_probs` 调用 `.detach().requires_grad_(True)`，构造一个**上游没有计算图的人造叶子节点**（仅当 `entropy_coeff != 0` 且需对熵反传时，同时将 `entropy` 叶子化；若熵仅用于监控，保持 detached）。
3. **零改动调用原损失并求导**：直接调用未经修改的原 `ppo_loss(leaf_output, data)`，所有跨 token 统计量（GSPO 序列均值、Bypass 批次归一化、拒绝采样掩码、`torch.maximum` / `clamp` 截断分支）全部在完整序列的真实数值上执行，监控指标 `metrics` 也与基线逐点一致。随后对返回的标量执行 `policy_loss.backward()`：反向传播只走过轻量级的策略损失算子，到达 `leaf_logp` 立即停止（无 GEMM、无词表张量），几乎零开销地得到精确系数 $c^{\ell} = \texttt{leaf\_logp.grad}$。
4. **保存与回流**：Pass A 只需留存三样小产物——全量系数 `coeff`（经与前向同参的 `repack_fn` 映射回 packed CP 局部空间）、脱离计算图的 `policy_loss.detach()` 标量值、以及日志字典 `metrics`。Pass A 的轻量计算图在 `backward()` 结束后自动销毁。

> [!TIP] 空掩码短路边界（`zero_loss`）
> 在 `bypass_mode` 拒绝采样把整个 micro-batch 的有效 token 全部滤空时，部分策略损失实现会走短路分支（如返回 `log_prob.sum() * 0.0` 或无梯度常量 `0.0`）。此时 `policy_loss.requires_grad` 可能为 `False`，或 `leaf_logp.grad` 为 `None`。驱动器应先检查 `policy_loss.requires_grad`，并在 `.grad is None` 时将 `coeff` 视为全零（或直接跳过 Pass B、以零梯度构造 Bridge），确保与基线语义完全一致。

#### Pass B：局部叶子逐块重算 + 立即反向释放

Pass A 是无梯度的，因此 Pass B 需要对每个 chunk $k$ 带梯度重算一次轻量化的「`hidden_chunk → output_layer → logp (+ entropy)`」局部子图：

1. **构造局部隐藏态叶子**：从 `torch.chunk(ctx.hidden_states, N, dim=0)` 拿到的切片仍挂在 Decoder 大图上，必须执行：
   ```python
   hidden_leaf = hidden_chunk.detach().requires_grad_(True)
   ```
   这两个调用缺一不可：如果只调 `requires_grad_(True)` 而不 `detach()`，局部 `backward()` 会顺着原图一路反传穿透整个 Decoder，彻底破坏提前反向并引发二次反传错误；如果只调 `detach()` 而不打开 `requires_grad_(True)`，则 `hidden_leaf.grad` 为 `None`，无法收集隐藏态梯度。
2. **跳过仅监控分支**：Pass B 只需调用最小可微子图 `logp_entropy_fn`（重算 `log_probs`，仅当 `coeff_entropy` 存在时才重算可微 `entropy`），跳过仅在 Pass A 产出的 `no_grad` 监控统计量（如 `bypass_mode` 下 `entropy_coeff=0` 时的监控熵、Top-K 采样统计等）。
3. **构造带缩放系数的人造标量并立即反向**：计算局部标量 $s_k = \alpha \cdot \sum_{t \in \text{chunk } k} (c_t^{\ell}\,\hat{\ell}_t + c_t^{e}\,\hat{e}_t)$ 并立刻执行 `s_k.backward()`。这次反传恰好停在两个叶子节点：
   - **叶子①（`output_layer.weight`）**：LM Head 权重本身是模型参数叶子，梯度带缩放因子 $\alpha$ 直接累加进参数的 `.grad`（或 Megatron `main_grad`），不再经过后续流水线调度器；
   - **叶子②（`hidden_leaf`）**：梯度停在断开的 `hidden_leaf.grad` 上，随后除以 $\alpha$ 写入 `GradAccumulator`。本轮循环结束时，当前 chunk 的 BF16 `logits` 与 FP32 `exp_logits` / `softmax` 随局部变量销毁立即释放。

> [!NOTE] 为什么选择「两遍法」而非为每个损失手写单遍公式？
> 省掉 Pass A 的一次 LM Head 前向需要把每种策略损失显式拆分为「跨 token 数值统计」和「局部可微梯度项」。除了每新增一种 RL 算法都要重写适配并承担手写求导风险外，像分位数、全序列均值比率等非因果统计量在单遍流式扫描下根本无法写出精确的逐块标量。LM Head 仅相当于一层词表投影矩阵乘，多算一遍的端到端步时开销通常在个位数百分比（多流 MTP 场景下因为切了主流，Level 2 的 1 流 × 2 遍算力甚至只有基线 4 流 × 1 遍的一半），用极小的算力换取全家族策略损失的零改动接入与数学精确性是划算的工程权衡。

### 3.4 GradAccumulator、Bridge 与 Megatron Schedule 的缩放闭环

在 Megatron-Core 分布式训练中，反向传播由 `megatron/core/pipeline_parallel/schedules.py` 统一驱动，而非由训练脚本直接调用。流水线调度器只认一个契约：`loss_func` 返回一个挂载在模型计算图上的标量损失，随后由 `forward_step_calc_loss` 施加归一化缩放，再由 `backward_step` 施加 `config.grad_scale_func` 并触发整段 Decoder 反向、梯度归约钩子以及 PP Stage 间的 P2P 梯度通信。

Pass B 在计算图之外完成了 LM Head 段的反向，导致 `hidden_states` 与策略损失之间出现断层。为此引入两个轻量组件把梯度直接接回调度器：

1. **`GradAccumulator`（预分配 FP32 梯度缓冲）**：在进入 Pass B 循环前，预先分配一块与 `hidden_states` 同形状的 FP32 缓冲区（体积 $4sh$）。每个 chunk 反向结束后，将 `hidden_leaf.grad / alpha` 原地拷入对应切片并立刻释放局部梯度。相比用 Python `list` 收集 $N$ 段梯度最后 `torch.cat`，预分配缓冲区避免了 $2\times$ 拼接峰值，并在 FP32 下保持累加精度，最终 `result()` 统一转回 `hidden_states.dtype`。
2. **`_DecoderOutputGradientBackProp`（Autograd Bridge）**：一个极简 `torch.autograd.Function`：
   - **前向**：接收 `(hidden_states, accumulated_grad, total_loss.detach())`，保存 `accumulated_grad`，原样返回 `total_loss.detach()`。因为输入包含原始未 detach 的 `hidden_states`，返回的标量重新挂载到了 Decoder 计算图上；**`total_loss` 必须显式 `.detach()`**，否则 Bridge 节点会挂在 Pass A 已经 `backward()` 过并释放的旧图上，调度器反向时会立即报 `Trying to backward through the graph a second time`。
   - **反向**：当 Megatron 调度器对返回标量执行缩放并 `backward()` 时，Bridge 的 `backward(ctx, grad_output)` 收到携带完整调度器缩放因子的 `grad_output`，直接返回 `accumulated_grad * grad_output` 作为原始 `hidden_states` 的梯度，单点驱动整个 Decoder 与上游 PP Stage 的标准反传。

#### Scale 等价对齐（精确匹配 Megatron-Core 与 verl）

为什么 Pass B 要先乘 $\alpha$，写入 `GradAccumulator` 前又除以 $\alpha$，最后在 Bridge 反向时再乘 `grad_output`？因为两路参数的梯度路径不同：

- **LM Head 权重梯度**只在 Pass B 中产生，不经过调度器的 `backward_step`，因此必须在 Pass B 乘上一次 $\alpha$；
- **Decoder 参数梯度**从 Bridge 经调度器的 `backward_step` 回传，必然会乘上调度器传来的 `grad_output`；因此在写入 `GradAccumulator` 前必须先除以 $\alpha$ 消除重复缩放。

只要 $\alpha$ 严格等于 Megatron 调度器在 `loss_func` 返回标量到 `backward()` 之间施加的 in-graph 总缩放因子，两路梯度就能逐项对齐：

$$
\alpha =
\begin{cases}
\mathrm{grad\_scale\_func}\!\left(\dfrac{\mathrm{cp\_size}}{\mathrm{num\_microbatches}}\right), & \text{2-tuple 路径（}\texttt{calculate\_per\_token\_loss=False}\text{）} \\[10pt]
\mathrm{grad\_scale\_func}(1.0), & \text{3-tuple 路径（}\texttt{calculate\_per\_token\_loss=True}\text{）}
\end{cases}
$$

- **Megatron-Core 2-tuple 路径（`calculate_per_token_loss=False`）**：检查 `megatron/core/pipeline_parallel/schedules.py` 的 `forward_step_calc_loss` 与 `backward_step`，调度器先执行 `output_tensor *= cp_size; output_tensor /= num_microbatches`，再施加 `config.grad_scale_func`（BF16 为恒等映射，FP16 为动态 `optimizer.scale_loss`）。`verl` 的 `postprocess_micro_batch_func` 会先将全局归一化后的 `loss` 乘以 `num_microbatches` 再返回给调度器；只要 Pass A 对该已预乘的 `scaled_loss`（而非裸 `loss`）求导，`coeff` 自动包含 `num_microbatches` 因子，与上式 $\alpha$ 精确抵消。若某些定制版 Megatron 调度器把 `dp_cp` 均值折叠在 `schedules.py` 中（即除以 `num_microbatches * dp_cp_size / cp_size`），$\alpha$ 相应对齐为 $\mathrm{grad\_scale\_func}(\mathrm{cp\_size} / (\mathrm{num\_microbatches} \cdot \mathrm{dp\_cp\_size}))$。
- **Megatron-Core 3-tuple 路径（`calculate_per_token_loss=True`，`verl` 在 `CP > 1` 时自动启用）**：`forward_step_calc_loss` 跳过对 `output_tensor` 的除法，所有参数梯度（含 LM Head 与 Decoder）统一在 `finalize_model_grads` 阶段除以全局 `total_num_tokens`。此时调度器仅施加 `grad_scale_func`，Pass A 直接对 `verl` 返回给调度器的第一项 `local_sum = loss * routed_num_tokens / dp_size` 求导，即可将全部全局归一化因子编入 `coeff`。

---

## 四、基于 verl 与 Megatron-Core 的参考实现

下面给出一套完全基于开源 `verl` 与 `Megatron-Core` 契约组织的模块化参考实现。代码拆分为三个职责单一的组件，不修改 `verl/trainer/ppo/core_algos.py` 与 `megatron/core/pipeline_parallel/schedules.py`。

### 4.1 梯度累积缓冲与 Autograd Bridge

```python title="chunked_bridge.py"
import torch


class GradAccumulator:
    """Pre-allocated FP32 buffer for collecting per-chunk hidden gradients."""

    def __init__(self, reference: torch.Tensor, seq_dim: int = 0) -> None:
        self._target_dtype = reference.dtype
        self._seq_dim = seq_dim
        self._buffer = torch.zeros_like(reference, dtype=torch.float32)
        self._offset = 0

    @torch.no_grad()
    def add(self, chunk_grad: torch.Tensor) -> None:
        chunk_len = chunk_grad.shape[self._seq_dim]
        slices = [slice(None)] * self._buffer.ndim
        slices[self._seq_dim] = slice(self._offset, self._offset + chunk_len)
        self._buffer[tuple(slices)].copy_(chunk_grad.float())
        self._offset += chunk_len

    def result(self) -> torch.Tensor:
        if self._offset != self._buffer.shape[self._seq_dim]:
            raise RuntimeError(
                f"Incomplete chunk gradient accumulation: got {self._offset}, "
                f"expected {self._buffer.shape[self._seq_dim]}"
            )
        return self._buffer.to(self._target_dtype)


class _DecoderOutputGradientBackProp(torch.autograd.Function):
    """Inject pre-computed hidden gradients into Megatron's pipeline backward."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        accumulated_grad: torch.Tensor,
        total_loss: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(accumulated_grad)
        return total_loss.detach()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (accumulated_grad,) = ctx.saved_tensors
        return accumulated_grad * grad_output, None, None


def build_chunked_loss_bridge(
    hidden_states: torch.Tensor,
    accumulated_grad: torch.Tensor,
    total_loss: torch.Tensor,
) -> torch.Tensor:
    # Detach total_loss so the bridge node never attaches to Pass A's freed graph.
    return _DecoderOutputGradientBackProp.apply(
        hidden_states, accumulated_grad, total_loss.detach()
    )
```

### 4.2 Level 1 与 Level 2 核心驱动器

驱动器保持无状态设计，通过 `ChunkedRLContext` 接收解耦后的打包/解包闭包与 LM Head 回调，方便单元测试直接注入恒等闭包。代码中显式处理了 `Float16Module` 的 dtype 边界还原与空掩码 `zero_loss` 边界。

```python title="chunked_rl_head.py"
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from chunked_bridge import GradAccumulator, build_chunked_loss_bridge


@dataclass
class ChunkedRLContext:
    """Contract between Megatron GPTModel hidden output and verl policy loss."""

    hidden_states: torch.Tensor          # [s_cp, 1, h] main-stream, SP-gathered
    output_layer: nn.Module              # Megatron ColumnParallelLinear (LM Head)
    output_weight: torch.Tensor | None   # Shared embedding weight if tied
    params_dtype: torch.dtype            # Model parameter dtype (e.g. torch.bfloat16)
    lm_head_in_fp32: bool                # True only when FP32 LM Head is explicitly enabled
    logits_processor: Callable           # Full verl _lm_head_logits_processor (L1 & Pass A)
    logp_entropy_fn: Callable            # Minimal differentiable subgraph for Pass B
    logits_processor_args: dict[str, Any]
    unpack_fn: Callable                  # packed [1, s_cp] -> full [b, s] (with CP all_gather)
    repack_fn: Callable                  # full [b, s] -> packed [1, s_cp] (same-param CP slice)
    num_chunks: int
    cp_size: int
    calculate_per_token_loss: bool
    grad_scale_func: Callable | None     # Megatron config.grad_scale_func


def _slice_processor_args(args: dict[str, Any], num_chunks: int, seq_dim: int = 1) -> list[dict[str, Any]]:
    """Slice every packed sequence tensor in logits_processor_args along seq_dim."""
    chunked_maps = [{} for _ in range(num_chunks)]
    for key, val in args.items():
        if isinstance(val, torch.Tensor) and val.ndim >= 2:
            parts = torch.chunk(val, num_chunks, dim=seq_dim)
            for idx, part in enumerate(parts):
                chunked_maps[idx][key] = part
        else:
            for idx in range(num_chunks):
                chunked_maps[idx][key] = val
    return chunked_maps


def _run_lm_head_chunk(ctx: ChunkedRLContext, hidden_chunk: torch.Tensor) -> torch.Tensor:
    """Run LM Head on one chunk while preserving Float16Module's exact dtype boundary."""
    # Step 1: restore params_dtype before ColumnParallelLinear (undo Float16Module post_convert)
    if not ctx.lm_head_in_fp32 and hidden_chunk.dtype != ctx.params_dtype:
        head_input = hidden_chunk.to(ctx.params_dtype)
    else:
        head_input = hidden_chunk

    # Note: hidden_states was gathered across SP before chunking, so ensure
    # output_layer runs without triggering a second SP all-gather.
    prev_sp = getattr(ctx.output_layer, "sequence_parallel", False)
    if prev_sp:
        ctx.output_layer.sequence_parallel = False
    try:
        logits_sbh, _ = ctx.output_layer(head_input, weight=ctx.output_weight)
    finally:
        if prev_sp:
            ctx.output_layer.sequence_parallel = True

    # Step 2: reconstruct Float16Module's FP32 output boundary for VocabParallelCrossEntropy
    # Convert [s_chunk, 1, V/tp] -> [1, s_chunk, V/tp] in FP32 to match verl THD layout
    return logits_sbh.transpose(0, 1).contiguous().float()


def _resolve_early_backward_scale(
    ctx: ChunkedRLContext,
    num_microbatches: int,
    device: torch.device,
) -> torch.Tensor:
    """Match the exact in-graph scalar factor Megatron schedules.py applies before backward."""
    base = 1.0 if ctx.calculate_per_token_loss else (ctx.cp_size / float(num_microbatches))
    scale = torch.tensor(base, dtype=torch.float32, device=device)
    if ctx.grad_scale_func is not None:
        scale = ctx.grad_scale_func(scale)
    return scale


def run_chunked_forward(ctx: ChunkedRLContext) -> dict[str, torch.Tensor]:
    """Level 1: chunked forward with intact autograd graph (used in L1 & forward_only)."""
    hidden_chunks = torch.chunk(ctx.hidden_states, ctx.num_chunks, dim=0)
    arg_chunks = _slice_processor_args(ctx.logits_processor_args, len(hidden_chunks), seq_dim=1)

    collected: dict[str, list[torch.Tensor]] = {}
    for h_chunk, kwargs_chunk in zip(hidden_chunks, arg_chunks):
        logits_chunk = _run_lm_head_chunk(ctx, h_chunk)
        out_chunk = ctx.logits_processor(logits_chunk, **kwargs_chunk)
        for key, tensor in out_chunk.items():
            collected.setdefault(key, []).append(tensor)

    return {
        key: ctx.unpack_fn(torch.cat(parts, dim=1))
        for key, parts in collected.items()
    }


def run_chunked_training(
    ctx: ChunkedRLContext,
    schedule_loss_fn: Callable[[dict[str, torch.Tensor]], tuple[torch.Tensor, Any]],
    num_microbatches: int,
) -> tuple[torch.Tensor, Any]:
    """Level 2: Pass A leaf coefficient extraction + Pass B per-chunk early backward.

    `schedule_loss_fn` wraps verl's postprocess/ppo_loss and returns the exact
    `(loss_for_schedule, extra_payload)` tuple expected by Megatron schedules.py.
    """
    # --- Pass A: no_grad chunked forward to materialize full-seq logp (few MB) ---
    with torch.no_grad():
        unpacked = run_chunked_forward(ctx)

    # Build artificial leaves on full-sequence tensors (no upstream LM Head graph)
    leaf_output: dict[str, torch.Tensor] = {}
    need_entropy_grad = False
    for key, val in unpacked.items():
        if key == "log_probs":
            leaf_output[key] = val.detach().requires_grad_(True)
        elif key == "entropy":
            # Only require grad if policy loss actually differentiates through entropy;
            # attaching requires_grad on a small [b, s] tensor is cheap and safe:
            # if entropy_coeff == 0, leaf_output["entropy"].grad remains None.
            leaf_output[key] = val.detach().requires_grad_(True)
            need_entropy_grad = True
        else:
            leaf_output[key] = val.detach()

    # Run unmodified verl policy loss on the full-sequence artificial leaf
    loss_for_schedule, extra_payload = schedule_loss_fn(leaf_output)

    if loss_for_schedule.requires_grad:
        loss_for_schedule.backward()

    coeff_logp_full = leaf_output["log_probs"].grad
    coeff_ent_full = leaf_output["entropy"].grad if need_entropy_grad else None

    # Empty-mask / zero-loss fast path: avoid redundant Pass B work
    if coeff_logp_full is None and coeff_ent_full is None:
        zero_grad = torch.zeros_like(ctx.hidden_states)
        bridged = build_chunked_loss_bridge(ctx.hidden_states, zero_grad, loss_for_schedule)
        return bridged, extra_payload

    # Repack full [b, s] coefficients into local packed CP layout using the SAME function
    coeff_logp_packed = (
        ctx.repack_fn(coeff_logp_full) if coeff_logp_full is not None else None
    )
    coeff_ent_packed = (
        ctx.repack_fn(coeff_ent_full) if coeff_ent_full is not None else None
    )

    # --- Pass B: per-chunk recompute + immediate backward + immediate free ---
    hidden_chunks = torch.chunk(ctx.hidden_states, ctx.num_chunks, dim=0)
    n_actual = len(hidden_chunks)
    arg_chunks = _slice_processor_args(ctx.logits_processor_args, n_actual, seq_dim=1)
    cl_chunks = (
        torch.chunk(coeff_logp_packed, n_actual, dim=1)
        if coeff_logp_packed is not None
        else [None] * n_actual
    )
    ce_chunks = (
        torch.chunk(coeff_ent_packed, n_actual, dim=1)
        if coeff_ent_packed is not None
        else [None] * n_actual
    )

    alpha = _resolve_early_backward_scale(ctx, num_microbatches, ctx.hidden_states.device)
    grad_acc = GradAccumulator(ctx.hidden_states, seq_dim=0)
    compute_ent_in_pass_b = coeff_ent_packed is not None

    for h_chunk, kwargs_chunk, cl_c, ce_c in zip(hidden_chunks, arg_chunks, cl_chunks, ce_chunks):
        h_leaf = h_chunk.detach().requires_grad_(True)
        logits_chunk = _run_lm_head_chunk(ctx, h_leaf)
        logp_c, ent_c = ctx.logp_entropy_fn(
            logits_chunk, compute_entropy=compute_ent_in_pass_b, **kwargs_chunk
        )

        chunk_scalar = logits_chunk.new_zeros((), dtype=torch.float32)
        if cl_c is not None:
            chunk_scalar = chunk_scalar + (cl_c.float() * logp_c.float()).sum()
        if ce_c is not None and ent_c is not None:
            chunk_scalar = chunk_scalar + (ce_c.float() * ent_c.float()).sum()

        if chunk_scalar.requires_grad:
            (chunk_scalar * alpha).backward()
            # Divide back by alpha: Megatron schedule will multiply grad_output (= alpha) at Bridge
            grad_acc.add(h_leaf.grad / alpha)
        else:
            grad_acc.add(torch.zeros_like(h_leaf))
        del logits_chunk, logp_c, ent_c, chunk_scalar, h_leaf

    bridged_loss = build_chunked_loss_bridge(
        ctx.hidden_states, grad_acc.result(), loss_for_schedule
    )
    return bridged_loss, extra_payload
```

### 4.3 接入 verl 引擎与 Megatron-Core GPTModel

在 Megatron-Core 0.18+ 中，`GPTModel.forward` 已原生提供 `output_processor` 钩子（在 `self.output_layer` 执行前拦截 `hidden_states`）；在更早版本中，只需在 `post_process` 阶段通过轻量包装返回 `hidden_states` 即可。`verl` 侧仅需两处极薄适配：

1. **`gptmodel_forward_model_engine`（`verl/workers/engine/megatron/models/model_forward.py`）**：当 `chunk_seq_num > 1` 且处于末 PP Stage、非 `value_model` 时，截获 `hidden_states` 并装配 `ChunkedRLContext`。若处于 Level 2 条件（`not forward_only and chunk_loss_early_backward`），直接把 `ctx` 透传给 `postprocess_micro_batch_func`；否则立刻执行 `run_chunked_forward(ctx)`（Level 1）返回标准 `dict`。
2. **`postprocess_micro_batch_func`（`verl/workers/engine/megatron/transformer_impl.py`）**：将原有逻辑重命名为内部函数 `_postprocess_micro_batch_impl`，外层按 `isinstance(output, ChunkedRLContext)` 做薄分发。

```python title="verl_megatron_integration.py"
import torch
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

from chunked_rl_head import (
    ChunkedRLContext,
    run_chunked_training,
)


def hidden_passthrough_processor(*, hidden_states: torch.Tensor, config, **kwargs) -> torch.Tensor:
    """Megatron-Core 0.18+ native output_processor hook to skip monolithic LM Head."""
    if config.sequence_parallel:
        # IMPORTANT: pass tensor_parallel_output_grad=False because ColumnParallelLinear
        # inside _run_lm_head_chunk already all-reduces dHidden across TP ranks!
        hidden_states = gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=False
        )
    return hidden_states


def postprocess_micro_batch_with_chunkloss(
    engine,
    output,
    data,
    forward_only: bool,
    loss_function,
    local_cp_size: int | None = None,
):
    """Thin dispatcher around verl's MegatronEngineWithLMHead.postprocess_micro_batch_func."""
    if not isinstance(output, ChunkedRLContext):
        # Baseline (N=1), Level 1, or forward_only: unmodified verl path
        return engine._postprocess_micro_batch_impl(
            output, data, forward_only=forward_only, loss_function=loss_function, local_cp_size=local_cp_size
        )

    # Level 2: wrap unmodified _postprocess_micro_batch_impl so Pass A runs exact verl scaling
    def _schedule_loss_wrapper(leaf_model_output: dict[str, torch.Tensor]):
        res = engine._postprocess_micro_batch_impl(
            leaf_model_output,
            data,
            forward_only=False,
            loss_function=loss_function,
            local_cp_size=local_cp_size,
        )
        # Preserve both 2-tuple (scaled_loss, stats) and 3-tuple (local_sum, num_tokens, stats)
        if len(res) == 3:
            local_sum, local_num_tokens, stats = res
            return local_sum, (local_num_tokens, stats)
        scaled_loss, stats = res
        return scaled_loss, (stats,)

    bridged_loss, rest = run_chunked_training(
        ctx=output,
        schedule_loss_fn=_schedule_loss_wrapper,
        num_microbatches=data["num_micro_batch"],
    )
    return (bridged_loss, *rest)
```

---

## 五、关键工程边界与分布式并行协同

RL ChunkLoss 上线到大规模分布式集群时，下面三条工程边界最容易在单机测试中被遗漏。

![两条核心工程边界：Float16Module 精度契约与 Context Parallel 布局映射](./assets/rl-chunkloss-float16-cp-boundaries.svg)

### 5.1 最隐蔽的精度陷阱：`Float16Module` 的 Dtype 隐式边界

在 Megatron-Core 的混合精度训练中，模型外部必然包裹着 `Float16Module`（`megatron/core/transformer/module.py`）。其 `forward` 在首个 PP Stage 将输入从 FP32 转为 BF16/FP16，在最后一个 PP Stage 将模型返回值统一调用 `float16_to_fp32(outputs)` 转为 FP32，以便下游交叉熵在 FP32 下保持数值稳定。

普通路径（`chunk_seq_num = 1`）下，这条边界完全自洽：

1. `GPTModel` 内部执行 `output_layer`（BF16 隐藏态 × BF16 权重 → BF16 `logits`）。
2. `Float16Module.forward` 将返回值 `logits` 从 BF16 无损升宽至 FP32。
3. `verl` 的 `vocab_parallel_log_probs_from_logits` 在 FP32 上计算 `log_probs`。

启用 ChunkLoss 后，模型改为在 LM Head 之前返回 `hidden_states`，LM Head 被移到了 `Float16Module` 边界之外。`Float16Module` 不区分返回值是 `logits` 还是 `hidden_states`，直接将 `hidden_states` 转换为了 FP32。如果驱动器直接把这份 FP32 `hidden_states` 喂给 BF16 权重的 `ColumnParallelLinear`，会产生两种后果：

- **标准 CUDA `F.linear`**：立即抛出 `RuntimeError: expected scalar type Float but found BFloat16`。
- **允许混合精度输入的定制或异构矩阵乘算子**：完全不报错，也不改变计算图结构，而是静默将 LM Head GEMM 提升至 FP32 执行。训练侧算出的 `log_probs` 与推理侧 BF16 引擎（vLLM / SGLang）产生系统性舍入偏差，表现为训推概率的 Pearson 相关系数异常跌落，且全序列每个 token 都带有被 $(1-p)$ 调制的平滑小扰动。

**对称修复（两处缺一不可）**：

1. **进头恢复 `params_dtype`**：当未显式开启 FP32 LM Head 时，在进入 `output_layer` 前将 `hidden_chunk` 转回 `params_dtype`（FP32 → BF16 是 `float16_to_fp32` 的无损往返）。
2. **出头重建 FP32 边界**：在 `output_layer` 返回后显式调用 `.float()`，将 BF16 `logits_chunk` 升宽回 FP32 再送入 `vocab_parallel_cross_entropy`。

> [!WARNING] 单元测试盲区提醒
> 如果单元测试直接构造 BF16 `hidden_states` 传给驱动器，绕过了外层 `Float16Module` 包装，就永远测不到这条精度边界。验证 Level 1 与基线逐位对齐时，必须使用真实 `Float16Module` 包裹模型后再比对。

### 5.2 Context Parallel（CP）与 Sequence Parallel（SP）的正交协同

#### CP 与 Chunk 零新增通信

阅读 `verl/workers/engine/megatron/models/util.py` 中的 `preprocess_packed_seqs` / `postprocess_packed_seqs`（以及引擎版的 `preprocess_thd_engine` / `postprocess_thd_engine`）可以看到，CP 与 ChunkLoss 是完全正交的两级切分：

- **切分顺序**：输入序列先经 CP 切分为当前 rank 的局部 packed 片段 `[1, s_cp]`（支持 Megatron 负载均衡的 `zigzag` 两段式布局与 `contiguous` 连续布局），再在每个 rank 内部把 `s_cp` 切为 $N$ 个 chunk。
- **不聚合 Logits**：无论基线还是 ChunkLoss，词表维 `logits` 都只在 CP 局部空间产生并消费，**从不跨 CP 做 `all_gather`**。
- **仅聚合小张量 LogP**：在 `postprocess_packed_seqs` 中，CP 组仅对逐 token 标量 `log_probs` 执行 `all_gather`（`total_tokens × 4 B`，通常仅数百 KB 到 1 MB），且远端 rank 使用 `.detach()`，仅本 rank 分片保留梯度图。所有 CP rank 在全量 `[b, s]` 上冗余算出相同的 `ppo_loss` 与 `coeff`。
- **回流铁律（禁手写切片）**：Level 2 将全量系数 `coeff [b, s]` 映射回本 rank 局部 packed 空间时，**必须调用与前向完全同参的 `preprocess_packed_seqs` / `preprocess_thd_engine`（`repack_fn`）**，严禁手写下标切片。复用同一函数即可同时兼容 `zigzag` 与 `contiguous` 布局，且属于纯本地内存索引操作，**新增通信量为零**。

#### SP 反向双重归约陷阱（`tensor_parallel_output_grad`）

当开启 Megatron-Core 的 `sequence_parallel=True` 时，模型末层输出的 `hidden_states` 沿序列维切分在各 TP rank 上（形状 `[s_cp / tp, b, h]`）。在进入分块循环前，必须先通过 `gather_from_sequence_parallel_region` 聚齐完整 `[s_cp, b, h]`，否则各 TP rank 各自切块会导致 token 顺序错位。

此时必须严格匹配内外两层 TP 通信语义，防止 Decoder 梯度被意外放大 $\text{TP}$ 倍：

- **方案 A（推荐，前文代码采用）**：在 chunk 内调用标准 `ColumnParallelLinear` 并临时将 `output_layer.sequence_parallel` 设为 `False`。检查 Megatron-Core `layers.py` 中 `ColumnParallelLinear.forward` 可知，当 `sequence_parallel`、`allreduce_dgrad` 与 `disable_grad_reduce` 均为 `False` 时，前向会自动插入 `copy_to_tensor_model_parallel_region`，在每个 chunk 反向时执行 TP `all_reduce`，使 `h_leaf.grad` 成为跨 TP 归约后的完整梯度。因此外层 `gather_from_sequence_parallel_region` 必须传入 **`tensor_parallel_output_grad=False`**（反向仅做本地 `split`，不再执行 `reduce_scatter`）。
- **方案 B（合并为单次外层归约）**：chunk 内直接对本地词表分片权重做原始 `F.linear(h_chunk, W_tp)`（或同时临时设置 `disable_grad_reduce=True` 跳过 `copy_to_tensor_model_parallel_region`），不执行逐块 TP `all_reduce`，由 `GradAccumulator` 收集各 TP rank 的局部梯度。外层 `gather_from_sequence_parallel_region` 则传入 **`tensor_parallel_output_grad=True`**，由其反向通过一次 `reduce_scatter` 同时完成 TP 求和与 SP 切分。

`verl/workers/engine/megatron/models/model_forward_fused.py` 在对接 Liger TP-FLSCE 与 Triton/TileLang 后端时，正是依据同一原则动态切换 `tensor_parallel_output_grad` 标志。

### 5.3 复杂 RL 特性兼容矩阵

| RL 特性 | 兼容性 | 机制与落地要点 |
| :--- | :---: | :--- |
| **Bypass Mode**（`rollout_correction.bypass_mode=True`） | 兼容 | Bypass 直接用 `rollout_log_probs` 充当 `old_log_probs`，跳过 actor 的 `compute_log_prob`（少一个受益点而非冲突），ref 与训练前向照常受益；若 bypass 为监控强制计算 entropy（`entropy_coeff=0`），Level 2 将其收进 Pass A `no_grad`，Pass B 不重算，反而比基线再省一份全词表张量 |
| **逐 Token Logits 钩子**（采样掩码、Top-K 蒸馏、`sum_pi_squared`） | 兼容 | 词表维归约/Top-K 与序列分块正交；驱动器按同一序列轴同步切分 `logits_processor_args` 中的所有 2D/3D 张量即可，TP 组内 `all_gather` / `all_reduce` 逐块严格对齐 |
| **Dynamic Batch Size** | 兼容 | 每个训练步的 `num_microbatches` 动态变化，Level 2 逐次读取当前步的实际 `num_microbatches` 计算 $\alpha$ |
| **MoE Router Replay（R2 / R3）** | 兼容 | 路由记录与重放作用于 Decoder 各 MoE 层，与 LM Head 外移完全正交 |
| **FP16 动态 Loss Scale** | 兼容 | `_resolve_early_backward_scale` 直接调用 `config.grad_scale_func`，Pass B 与调度器在同一训练步读取完全相同的动态缩放系数 |
| **Critic / Value Model** | 强制关闭 | `MegatronEngineWithValueHead` 输出标量价值而非全词表 `logits`，显存收益近乎为零，且无 `logits_processor` |
| **MTP 训练损失（`mtp_enable_train=True`）** | v1 回退 | 多流辅头仍需全流交叉熵，与「头前切主流」冲突；后续扩展可让主流走 RL 驱动器、辅流走预训练 Chunked CE，两路 `GradAccumulator` 相加后进 Bridge |
| **1F1B Overlap / `overlap_grad_reduce` / `defer_embedding_wgrad_compute`** | 守卫拦截 | Level 2 提前反向绕过了调度器的统一反传时机，若直接叠加异步梯度归约或延迟 embedding `wgrad` 会触发 grad-ready 时序错乱，需显式移植 deferred grad-ready 注册逻辑后方可开启 |

---

## 六、工程治理、权衡选型与线上排障清单

### 6.1 配置注入期守卫：优雅回退与 Fail-Fast 的划界原则

不要把兼容性判断全部推迟到运行时。将守卫前置到**配置注入期（模型初始化之前）**有两项直接收益：一是回退组合可直接按原版模型构建，等价于特性从未开启；二是会静默破坏梯度的非法组合在启动前即被拦截，避免消耗数小时集群算力后才发现收敛异常。

| 触发条件 | 处置策略 | 原因说明 |
| :--- | :--- | :--- |
| `chunk_seq_num == 1`（默认） | 完全旁路 | 零行为差异、零性能开销 |
| 角色不属于 Actor / Ref（如 Critic、Reward Model） | 配置期强制置 `1` + Warning | 价值头非全词表，避免破坏 `value_model` 语义 |
| `use_fused_kernels=True` | 配置期强制置 `1` + Warning | 融合算子已走独立无物化通路，二者互斥 |
| `mtp_enable_train=True` 或非 packed（BSHD）路径 | 配置期强制置 `1` + Warning | v1 暂未适配，回退保证正确性 |
| **Level 2 + `dropout > 0`** | **Fail-Fast 抛异常** | Pass A 与 Pass B 若采到不同 dropout 掩码，系数与重算值不匹配，会静默产生错误梯度 |
| **Level 2 + `overlap_grad_reduce` / `defer_embedding_wgrad_compute`** | **Fail-Fast 抛异常** | 提前反向改变 `output_layer.weight` 的梯度就绪时机，未移植延迟注册钩子时可能漏归约梯度 |

### 6.2 数值对齐立场与分层验证体系

RL ChunkLoss 应明确区分两级模式的数值契约：

- **Level 1**：在补齐 `Float16Module` dtype 边界且开启确定性算子时，前向 `log_probs` / `entropy` 应与基线**逐位一致**（`torch.equal` 或极小浮点误差），可用于对训推一致性高度敏感的验证基线。
- **Level 2**：**数值语义优先于二进制对齐**。由于逐块提前反向改变了权重梯度与隐藏态梯度的浮点累加顺序，Level 2 保证链式法则与缩放系数在数学上精确等价，但不承诺与基线 hex 级一致。

上线前建议按以下四层清单逐项验证：

1. **带 `Float16Module` 包装的梯度单测**：在玩具模型上构造包含跨 token 统计量（如 GSPO 序列均值）、`entropy_coeff > 0`、不能被 $N$ 整除的序列长度（如 $s=35, N=4$）、空掩码分支以及模拟 Megatron `cp_size / num_microbatches` 和动态 `grad_scale_func` 的调度缩放，验证 Level 2 产出的 Decoder 梯度与 LM Head 权重梯度均与基线 `allclose`（FP32 误差约 $10^{-6}$ 量级，BF16 误差在 $10^{-3}$ 容差内）。
2. **CP 布局对齐单测**：在 `cp_size >= 2` 下分别测试 `zigzag` 与 `contiguous` 布局，确认 `repack_fn(coeff)` 切片后与基线局部梯度逐位置对齐。
3. **小模型多步收敛对照**：在 3B–7B 模型上用 GRPO / GSPO / Bypass 各跑 100 步，对比 `N=1`、`N=8 (L1)`、`N=8 (L2)` 的 `pg_loss` 曲线、`grad_norm` 轨迹与训推 Pearson 相关性。
4. **目标规模显存与性能门禁**：在尾 PP Stage 通过 `torch.cuda.max_memory_allocated()`（异构后端对应 `torch.npu.max_memory_allocated()`）打点核对显存压降是否匹配 §1.3 理论模型，并验证 Level 2 的端到端步时回退控制在可接受红线内（例如 $\le 3\%$）。

### 6.3 适用边界与 3 步 OOM 快速自查

根据显存公式，ChunkLoss 的净收益正比于 $s_{\text{cp}} \cdot (V/\text{TP})$。遇到 RL 训练 OOM 时，先按以下 3 步排查，不要盲目开启：

1. **确认故障卡是否位于尾 PP Stage**：查看报错 rank 到 PP Stage 的映射。如果 OOM 发生在非尾 Stage（Decoder 激活、MoE 路由或 Attention 缓存），LM Head 根本不在该卡上，开启 ChunkLoss 没有任何效果。
2. **确认故障阶段与显存分配栈**：检查 OOM 是否发生在 `update_actor` 或 `compute_log_prob` / `compute_ref_log_prob`，且分配峰值是否落在 `ColumnParallelLinear`（`output_layer`）、`vocab_parallel_cross_entropy` 或 `_VocabParallelEntropy` 附近。若 OOM 发生在 Rollout 推理引擎（KV Cache）或优化器状态域，应转向推理显存调度或优化器 offload。
3. **按需选择分级策略**：
   - 若算子与模型完全满足 `use_fused_kernels` 约束且无自定义 `logits_processor` 钩子，优先直接开启融合线性交叉熵；
   - 在通用 Megatron + 自定义 `logits_processor` 场景下，默认优先开启 **Level 1（$N=8$）**——零额外算力、前向严格对齐，可先拿回 `forward_only` 峰值与多流 MTP 大头收益；
   - 仅当训练态下 FP32 `exp_logits` / 可微 `entropy` 保存张量仍是尾 Stage 瓶颈时，再显式开启 **Level 2（`early_backward`）**。

---

## 参考文献

1. Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256. — `verl` 系统架构论文，阐述了单控制器数据流与 Megatron-Core 训练后端的集成设计。
2. verl-project. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)**. GitHub. — 本文 `MegatronEngineWithLMHead`、`core_algos.py`、`tensor_parallel.py` 及 THD/CP 打包解包工具（`preprocess_packed_seqs` / `postprocess_packed_seqs`）的开源实现依据。
3. Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary et al. **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)** & **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. SC 2021 / arXiv:2104.04473. — 本文 `GPTModel`、`Float16Module`、`VocabParallelCrossEntropy`、Sequence Parallel 与 `schedules.py` 缩放契约的开源源码依据。
4. Erik Wijmans, Brody Huval, Alexander Hertzberg, Vladlen Koltun, Philipp Krähenbühl. **[Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009)**. ICLR 2025 / arXiv:2411.09009. — 量化分析了大词表交叉熵显存瓶颈并提出 Cut Cross-Entropy 融合算子路线，为本文路线对比提供对照基线。
5. Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu et al. (Qwen Team). **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — 序列级重要性比率算法（GSPO），是本文分析 RL 跨 token 统计量不可分块分解的核心示例。
6. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Multi-Token Prediction（MTP）多流输出架构背景，对应本文多流视图保活与头前切主流优化分析。
