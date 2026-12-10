---
title: "Context Parallelism 与 Sequence Packing 下的 LogP 显存优化：先算后聚与对齐边界"
subtitle: "从消除 [S, V] 全词表 All-Gather 峰值出发，拆解因果移位隔离、Ulysses 与 Zigzag 双布局对齐及 verl 上游实现"
date: "2026-12-10"
updated: "2026-12-10"
category: "post-training"
keywords: ["Context Parallelism", "Sequence Packing", "verl", "显存优化"]
summary: "在长上下文、大词表的强化学习训练中，若在 Context Parallelism 前向后先对完整 [S, V] logits 执行 all-gather 再计算 log_probs，会直接吞噬 CP 的显存收益。本文阐明「本地先算 logp、再聚标量」的数学等价性、量化显存与通信收益，并结合 verl 主干源码拆解因果移位隔离、Ulysses/Zigzag 双布局对齐以及与 TP、ChunkLoss 的正交叠加。"
featured: false
---

在长思维链强化学习（PPO / [GRPO](#/post/grpo-algorithm-mechanics) 等）训练中，Actor 与 Reference 模型在每个步长都需要为整批生成序列计算逐 token 的对数概率 `log_probs`（以及可选的策略熵 `entropy`）。当上下文长度扩展到 $32\text{K}$–$128\text{K}$、词表规模达到 $128\text{K}$–$256\text{K}$ 时，训练系统通常会同时开启 **Context Parallelism（CP）** 与 **Sequence Packing（去填充打包）**，将变长样本拼成紧凑的一维序列并沿序列维切分到多张卡上。

如果 LM Head 之后仍然沿用直观的收集顺序——先在 CP 通信组内对各卡输出做 `all_gather`，拼出完整形状 `[S, V]` 的 `logits`，再统一计算 `log_probs`——单卡在聚齐瞬间就必须同时容纳本地分片与全序列全词表 `logits`。这种写法不仅让单卡显存峰值重新回到 $\mathcal{O}(S \cdot V)$、抵消掉 CP 在序列维分摊显存的收益，还会在 CP 通信域内传输十余 GiB 的全词表浮点张量。

将计算顺序反过来——**先在每个 CP rank 本地结合对齐切分好的 `label` 算完标量 `log_probs`，再对不含词表维度的标量做 `all_gather` 并还原变长样本**——可以在严格保持数值等价的前提下，将单卡 `logits` 峰值压回 $1/\text{CP}$，并把 CP 收集阶段的通信量缩减 $V$ 倍（FP32 口径下 $V = 128{,}256$ 时约 $12.8\text{ 万倍}$）。

---

## 一、核心矛盾：为什么先 Gather Logits 会吞噬 CP 收益

在启用 CP（并行度为 $\text{CP}$）与 Sequence Packing 后，一条总长度为 $S$ 的 packed 序列会被切分为 $\text{CP}$ 份，每张卡仅对长度 $S / \text{CP}$ 的本地分片执行 Transformer 层与 LM Head 投影，得到本地 `logits_local`，形状为 `[1, S/CP, V/TP]`（未开 TP 时为 `[1, S/CP, V]`）。

问题出在 LM Head 与策略损失之间的衔接方式：

1. **基线顺序（先 Gather Logits，再算 LogP）**：
   - 各 CP rank 先把 `[1, S/CP, V]` 的 `logits_local` 在 CP 组内执行 `all_gather`，并在序列维拼接为完整 `[1, S, V]`；
   - 在聚合完成、旧张量尚未释放的窗口内，单卡同时驻留 `logits_local` 与 `gathered_logits`（若实现先分配 `output_list` 再 `torch.cat`，瞬态峰值还会进一步放大）；
   - 随后在完整 `[1, S, V]` 上调用 `log_softmax` 与目标 token 索引，最终仅保留 `[1, S]` 的标量 `log_probs`（仅几十到几百 KiB）。
2. **优化顺序（先算本地 LogP，再 Gather 标量）**：
   - 将同样按 CP 布局切分好的 `label_shard`（以及 `temperature`、`label_mask` 等逐 token 辅助张量）直接送入各卡本地的 `logits_processor`；
   - 每张卡在本地完成 `log_softmax` 与目标词索引，立刻将 `[1, S/CP, V]` 降维为 `[1, S/CP]` 的标量 `log_probs_local`，词表维 $V$ 在本地消除；
   - CP 组仅对标量 `log_probs_local` 执行 `all_gather` 拼成 `[1, S]`，最后按打包元数据 unpad 还原回各条变长样本。

![Context Parallelism 场景下「先 Gather 全词表 Logits」与「本地先算 LogP 再 Gather 标量」的显存峰值与通信量动态对比](./assets/cp-packing-logp-comparison.gif)

这两种顺序的输入完全相同，最终产出的 `log_probs` 也完全一致，区别仅在于**在跨卡通信之前还是之后消掉词表维度 $V$**。

---

## 二、数学等价性与显存、通信量化算账

### 2.1 逐 Token 独立性与梯度等价性

设完整 packed 序列的 `logits` 张量为 $Z \in \mathbb{R}^{S \times V}$，对应的移位目标标签为 $y \in \{0, \dots, V-1\}^{S}$。第 $t$ 个位置的对数概率 $\ell_t$ 与信息熵 $H_t$ 定义为：

$$
\ell_t = \log p(y_t \mid x_{\le t}) = Z_{t, y_t} - \log \sum_{v=0}^{V-1} \exp(Z_{t, v})
$$

$$
H_t = -\sum_{v=0}^{V-1} p_{t, v} \log p_{t, v}, \qquad p_{t, v} = \frac{\exp(Z_{t, v})}{\sum_{u=0}^{V-1} \exp(Z_{t, u})}
$$

从定义可以直接看出，无论是 $\ell_t$ 还是 $H_t$，所有归约（`max`、`sum-exp`、`gather`）都严格局限在词表维 $V$ 内部，**序列维 $S$ 上任意两个位置 $t_1 \neq t_2$ 之间不存在任何数据依赖**。

记 $\mathcal{P}_{\text{CP}}$ 为任意双射的 CP 序列重排与切分映射（无论是连续切分还是 Zigzag 头尾配对切分），其逆重排与聚合映射为 $\mathcal{P}_{\text{CP}}^{-1}$。当 $Z$ 与 $y$ 经由同一映射 $\mathcal{P}_{\text{CP}}$ 同步切分到各 CP rank 时，逐 token 算子 $\Phi \in \{\operatorname{LogP}, \operatorname{Entropy}\}$ 与 $\mathcal{P}_{\text{CP}}$ 严格可交换：

$$
\mathcal{P}_{\text{CP}}^{-1}\!\Big(\Phi\big(\mathcal{P}_{\text{CP}}(Z),\, \mathcal{P}_{\text{CP}}(y)\big)\Big)
\;=\;
\Phi(Z,\, y)
$$

在训练态的反向传播中，设下游策略损失为 $L = f(\boldsymbol{\ell}, \boldsymbol{H})$。由于所有 CP rank 在标量 `all_gather` 后得到相同的完整 $(\boldsymbol{\ell}, \boldsymbol{H})$ 并计算出相同的标量损失 $L$，只要在 CP `all_gather` 时**仅保留当前 `cp_rank` 分片的 autograd 计算图，对其余 rank 传回的分片执行 `.detach()`**（或在自定义 `torch.autograd.Function` 的 `backward` 中仅按 `cp_rank` 切出本卡对应的 `grad_output` 片段），本卡本地 `logits_local` 收到的梯度就恰好是 $\partial L / \partial Z_{\text{local}}$，既不会丢失梯度，也不会对远端分片重复反传。

### 2.2 显存峰值与通信量对比

设打包后总序列长度为 $S$，词表大小为 $V$，Context Parallel 并行度为 $\text{CP}$，Tensor Parallel 并行度为 $\text{TP}$，单个元素字节数为 $b$（BF16 取 $b = 2$，FP32 取 $b = 4$）。在混合精度训练中，LM Head 产出的 BF16 `logits` 通常在进入 `log_softmax` / `vocab_parallel_cross_entropy` 前升宽为 FP32（如 Megatron-Core `Float16Module` 的输出边界），因此下表同时给出通用符号公式以及 **$S = 32{,}768$、$V = 128{,}256$、$\text{CP} = 8$、$\text{TP} = 1$** 下的 BF16 与 FP32 精确数值（$1\text{ GiB} = 2^{30}\text{ B}$，$1\text{ KiB} = 2^{10}\text{ B}$）：

| 指标 | 基线（先 Gather Logits） | 优化（先算 LogP 再 Gather） | 典型值：BF16（$b=2$） | 典型值：FP32（$b=4$） | 优化幅度 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| 本地 `logits_local` | $\dfrac{S}{\text{CP}} \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{S}{\text{CP}} \cdot \dfrac{V}{\text{TP}} \cdot b$ | `0.98 GiB` → `0.98 GiB` | `1.96 GiB` → `1.96 GiB` | 相同 |
| 聚合后 `gathered_logits` | $S \cdot \dfrac{V}{\text{TP}} \cdot b$ | `0`（不物化） | `7.83 GiB` → `0` | `15.66 GiB` → `0` | 消除 $S \cdot \frac{V}{\text{TP}} \cdot b$ |
| 单卡 Logits 峰值下界（local + gathered） | $\left(1 + \dfrac{1}{\text{CP}}\right) S \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{1}{\text{CP}} S \cdot \dfrac{V}{\text{TP}} \cdot b$ | `8.81 GiB` → `0.98 GiB` | `17.61 GiB` → `1.96 GiB` | 降至 $\dfrac{1}{\text{CP}+1}$（`-88.9%`） |
| 标量 `log_probs` 全量占用（FP32） | $4 S$ | $4 S$ | `128 KiB` | `128 KiB` | 可忽略 |
| CP Ring All-Gather 单卡发送量 | $\dfrac{\text{CP}-1}{\text{CP}} S \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{\text{CP}-1}{\text{CP}} \cdot 4 S$ | `6.85 GiB` → `112 KiB` | `13.70 GiB` → `112 KiB` | 缩减 $64{,}128\times$（BF16）/ **$128{,}256\times$（$V\times$，FP32）** |

> [!NOTE] 核算口径说明
> 1. 上表中的基线峰值按「`logits_local` 与 `gathered_logits` 至少同时存活」计算下界（即 $1 + 1/\text{CP}$ 倍全量 `logits`）。如果代码采用 `output_list = [torch.empty_like(x) for _ in range(cp_size)]` 再接 `torch.cat(output_list, dim=1)`，在 `cat` 返回前还会多出一份完整 `gathered_logits` 缓冲区，峰值会升至 $(2 + 1/\text{CP}) \cdot S \cdot (V/\text{TP}) \cdot b$。
> 2. 若开启训练态反向传播，基线路径下 `vocab_parallel_cross_entropy` 还会把整份 FP32 `exp_logits`（$4 S V / \text{TP}$）保存到反向结束；优化路径下仅保留本地分片（$4 (S/\text{CP}) (V/\text{TP})$），常驻激活同样按 $1/\text{CP}$ 等比下降。
> 3. 开启 $\text{TP} > 1$ 时（且 LM Head 保持词表并行，不提前 `full_tensor()`），本地与全量 `logits` 的显存与通信量均同步除以 $\text{TP}$，但优化前后**比例关系保持不变**。

---

## 三、工程落地最易踩坑的三条边界

数学上「先算后聚」只有一行交换律，但在真实的 Sequence Packing + Context Parallelism 训练链路中，只要任意一处索引或掩码错位，模型就会出现静默的 `log_probs` 偏移甚至发散。下图拆解了从变长样本打包到最终 unpad 还原的完整对齐链路。

![变长 Sequence Packing 与 Context Parallelism 对齐全链路：切分前因果移位、Ulysses 连续切分与 Megatron Zigzag 切分及标量聚合还原](./assets/cp-packing-label-alignment.svg)

### 3.1 边界一：Sequence Packing 下的因果移位与双 CP 布局对齐

自回归语言模型中，位置 $t$ 的 `logits` 预测的是位置 $t + 1$ 的 token，即 `label[t] = input_ids[t + 1]`。将多条变长样本拼成一维 packed 序列并叠加 CP 后，因果移位面临两层错位风险：

1. **切分后移位导致的跨 CP Rank 断链**：如果先把 `input_ids` 切到各 CP rank，再在每个 rank 本地对分片执行 `torch.roll(local_ids, shifts=-1)`，那么 Rank 0 最后一个 token 的 `label` 就会回绕成 Rank 0 的第 0 个 token，而不是 Rank 1 的第 0 个 token。上游 `verl` 在融合算子接入 Ulysses SP 时就曾遇到此类缺陷（issue `#6068`），修复方式是在切分之前对全局序列完成移位，再把移位后的 `shift_labels` 同步切分给各 rank。
2. **跨样本边界串味与两种 CP 切分格局的差异**：
   - **Contiguous 连续切分（Ulysses SP/CP 及 Megatron `cp_layout="contiguous"`）**：全局 packed 缓冲区按顺序等分为 $\text{CP}$ 段。此时有两种边界处理习惯：
     - **全局 `roll(-1)` + 下游 `response_mask` 屏蔽**：先对整条全局 packed 序列做 `torch.roll(input_ids_rmpad, shifts=-1, dims=1)`，再统一填充与切片。此时样本 $A$ 的最后一个 token 会暂时拿到样本 $B$ 的第 0 个 token 作为 `label`；在纯 RL 损失中，下游按 `response_mask` 或 `[-response_length - 1 : -1]` 截取回复区时天然会跳过每条样本的末尾位置，因此不影响策略梯度。但如果下游用于 SFT 全序列交叉熵或 MTP（Multi-Token Prediction）损失，则必须显式屏蔽每条样本的尾位。
     - **逐样本取模移位（`cu_seqlens` 隔离）**：对第 $i$ 条长度为 $L_i$ 的样本，按 `(idx + 1) % L_i` 构造局部标签索引并配合 `label_mask` 将 $t = L_i - 1$ 置为无效。这样样本 $A$ 的末尾绝不会跨样本读取样本 $B$ 的首 token，同时索引仍合法落在 $[0, V-1]$ 内。
   - **Zigzag 负载均衡切分（Megatron-Core / Ring Attention 默认布局）**：在因果注意力下，序列后半段的计算量远大于前半段。为了均衡各卡的 Attention 算力，Megatron-Core 将每条样本填充至 $2 \cdot \text{TP} \cdot \text{CP}$ 的倍数后切成 $2 \cdot \text{CP}$ 个等长小块，让 Rank $r$ 同时持有第 $r$ 块（靠前）与第 $2\text{CP} - 1 - r$ 块（靠后）。
     - 在这种非连续布局下，同一张卡内的两段数据在原序列中**并不相邻**。如果在切分后的局部缓冲区直接做 `torch.roll(-1)`，前半块的最后一个位置会错误地拿到后半块的第一个 token，而后半块的最后一个位置会错误地拿到下一条样本的开头。
     - 正确做法有两种等价实现：其一是**先对每条样本的原始序列完成移位（必要时先填充再移位或先移位再补零），再将 `labels` 用与 `input_ids` 完全相同的 Zigzag 索引规则切片**；其二是如 `verl` 的 `preprocess_thd_engine` 所做，先按 Zigzag 拷贝并记录每个块尾的真实后继 token（`saved_roll_dict`），执行 `torch.roll(-1)` 后再将所有块尾位置精确覆写回原序列的真实下一个 token。

### 3.2 边界二：长度对齐填充、动态 Batch Size 与 Unpad 还原

CP 组内的 `torch.distributed.all_gather` 要求所有参与 rank 的本地张量形状完全一致，因此 Packing 阶段必须引入受控的填充（Padding），并在聚合后精准剥离：

1. **对齐模数因布局与量化配方而异**：
   - FSDP + Ulysses 路径：对整条全局 packed 序列尾部补齐 `pad_size = (sp_size - total_nnz % sp_size) % sp_size`（若开启静态分桶 `pad_to_length`，需在全局 `roll` 之后、SP 切分之前先补齐到桶长，再补齐 `sp_size` 倍数）。
   - Megatron-Core THD 路径：`contiguous` 布局按 `tp_size * cp_size` 逐样本对齐，`zigzag` 布局按 `tp_size * cp_size * 2` 逐样本对齐；如果开启了 FP8 / NVFP4 低精度训练，每条样本还需进一步对齐到 $\operatorname{lcm}(\text{quant\_align\_size}, \text{align\_size})$，总长度对齐到 `align_size * 128` 以满足 TransformerEngine 的内核约束。
   - 当启用 Dynamic Batch Size（`use_dynamic_bsz=True`）时，打包调度器按 token 总预算（如 `max_packing_token_size * cp_size`）把样本动态分箱，使同一 micro-batch 在各 CP rank 上拿到严格等长的局部序列，避免 `all_gather` 发生 shape mismatch 或 NCCL 卡死。
2. **辅助张量同步填充与数值安全**：
   - `label` 的填充位应填合法词表 ID（如 `0`），防止 `gather` 或 `vocab_parallel_cross_entropy` 出现越界访存；
   - `temperature` 的填充位**严禁填 `0`**，否则 `logits / temperature` 会产生 `inf` / `NaN` 并污染梯度。工程上应填充 `1.0`（或在除之前做 `temperature[temperature <= 0] = 1e-8` 兜底）；
   - `label_mask` 在填充位与样本尾位统一置 `False`，将对应 `log_probs` / `entropy` 显式清零。
3. **按原布局 Unpad 与存储连续性**：
   - `contiguous` 布局在 `all_gather` 拼接后只需切除末尾 `pad_size` 个元素，再按 `cu_seqlens` 切回各样本；
   - `zigzag` 布局必须对每条样本逐一从 $\text{CP}$ 个 rank 的返回切片中拆出前半块与后半块、放回各自原始区间，再截断到未填充的原始长度 `seq_len`；
   - 若最终组装为 PyTorch Jagged `NestedTensor`（`as_nested_tensor`），各条切片建议显式 `.contiguous()`，避免部分加速器后端在 view 上保留底层大缓冲区导致 `values.numel()` 校验失败。

### 3.3 边界三：与 Tensor Parallel 及 ChunkLoss 的正交叠加

实际大规模 RL 训练往往同时叠加 **TP、CP 与单卡显存削峰技术**，需要厘清它们各自作用的张量维度与协作顺序：

1. **TP × CP 双维正交**：
   - 当同时开启 $\text{TP} > 1$ 与 $\text{CP} > 1$ 时，`logits_local` 的形状为 `[1, S/CP, V/TP]`——序列维切在 CP 组，词表维切在 TP 组。
   - 计算本地 `log_probs` 时，调用 `vocab_parallel_log_probs_from_logits`（底层为 Megatron-Core 的 `vocab_parallel_cross_entropy`），它只在 TP 组内对标量统计量 `logits_max` 与 `sum_exp` 做极轻量的 `all_reduce`，直接返回 `[1, S/CP]` 标量，**从不跨 TP 聚合全词表 `logits`**，也**从不跨 CP 聚合 `logits`**。
   - 计算完本地标量后，再在 CP 组内对 `[1, S/CP]` 执行标量 `all_gather`。两条通信路径完全正交、互不干扰。
   - 需要注意一个框架差异：在 Megatron-Core 引擎中，TP 默认保持词表并行（不物化全词表）；而在 FSDP2 + DTensor TP 路径中，如果 `logits_rmpad` 是沿词表维切分的 `DTensor` 且未接 vocab-parallel loss，框架会在本地调用 `logits_rmpad.full_tensor()` 先聚齐 TP 词表维再算 `log_softmax`——这依然避免了跨 CP 的 `all_gather`，但单卡显存按完整 $V$ 而非 $V/\text{TP}$ 计。
2. **与 RL ChunkLoss 的两级叠加**：
   - 本文讨论的「CP 本地先算 logp 再 gather」解决的是**跨卡维度**的显存爆炸，把峰值从 $\mathcal{O}(S \cdot V/\text{TP})$ 降到单卡本地的 $\mathcal{O}((S/\text{CP}) \cdot (V/\text{TP}))$。
   - 当单卡本地序列 $S/\text{CP}$ 依然很长（例如 $16\text{K}$），或开启可微熵正则（`entropy_coeff > 0`）导致单卡仍需保留 3 份 FP32 词表张量时，可以在本文基础上进一步叠加 **[RL ChunkLoss](#/post/rl-chunkloss-design)**：在每个 CP rank 内部，沿序列维将本地 `hidden_states` 与对齐后的 `label_shard` 继续切为 $N$ 个 chunk，逐块过 LM Head、算本地 `logp`（Level 2 下逐块提前反向释放 saved tensors），最后在 CP 组聚合标量 `log_probs` 并通过同参 `repack_fn` 零通信回流梯度系数。
   - 两者串联后的单卡瞬态词表显存进一步收敛为：

$$
\mathcal{O}(S \cdot V)
\;\xrightarrow{\;\text{TP 词表并行}\;}\;
\mathcal{O}\!\left(S \cdot \frac{V}{\text{TP}}\right)
\;\xrightarrow{\;\text{CP 先算后聚}\;}\;
\mathcal{O}\!\left(\frac{S}{\text{CP}} \cdot \frac{V}{\text{TP}}\right)
\;\xrightarrow{\;\text{ChunkLoss}\;}\;
\mathcal{O}\!\left(\frac{S}{\text{CP} \cdot N} \cdot \frac{V}{\text{TP}}\right)
$$

---

## 四、上游 `volcengine/verl` 主干实现校对与退化排查

核对 `volcengine/verl` `main` 分支（commit `24385f9`，`2026-12-09`），FSDP 与 Megatron-Core 两条主流训练引擎在 packed 模式下都已落地「本地先算 `log_probs` / `entropy`，再跨 CP 聚合标量」，但在布局选择、移位时机与梯度回传细节上存在清晰差异：

| 对比维度 | FSDP + Ulysses 路径 | Megatron-Core CP 路径 |
| :--- | :--- | :--- |
| 核心源码位置 | `verl/workers/engine/fsdp/transformer_impl.py`（`FSDPEngineWithLMHead`）、`verl/workers/engine/fsdp/utils/ulysses.py` | `verl/workers/engine/megatron/transformer_impl.py`（`MegatronEngineWithLMHead`）、`models/model_forward.py`、`models/util.py` |
| Packing 格式 | 强制 `use_remove_padding=True`，输入为 Jagged `NestedTensor`，展平为 `[1, total_nnz]` | 强制 `data_format="thd"`，使用 `PackedSeqParams` 维护 `cu_seqlens_q_padded` |
| CP 切分格局 | 连续切分（`ulysses_pad_and_slice_inputs` + `slice_input_tensor`） | 支持 `cp_layout="zigzag"`（默认）与 `cp_layout="contiguous"` 双模式 |
| 因果移位时机 | 在全局打包序列上先 `torch.roll(input_ids_rmpad, -1, dim=1)`，再补齐并切片 | 由 `preprocess_thd_engine(..., need_roll=(k == "label"))` 在切片阶段按布局完成：`contiguous` 用 `(idx + 1) % L_i` 隔离样本边界，`zigzag` 用 `saved_roll_dict` 修正每个块尾后继 |
| 本地消 $V$ 算子 | `logprobs_from_logits`、`entropy_from_logits(_with_chunking)`（若开启 DTensor TP 先 `full_tensor()`） | `_lm_head_logits_processor` 内调 `vocab_parallel_log_probs_from_logits` 与 `vocab_parallel_entropy(_with_chunking)`（TP 内归约，不聚齐 $V$） |
| 标量 CP Gather 与反向图 | `gather_outputs_and_unpad` → 自定义 `Gather.apply`，反向按 `sp_rank` 切片并按 `grad_scaler` 缩放 | `postprocess_thd_engine` → `dist.all_gather(output_list, output.detach())` 后覆写 `output_list[cp_rank] = output`，仅本地分片保留 autograd 图 |
| Unpad 还原方式 | 切除全局末尾 `pad_size` 后经 `nested_tensor_from_jagged(v, cu_seqlens)` 还原 | `contiguous` 直接 `cat` 按偏移切片；`zigzag` 逐样本拼接头尾两段后截断至原始长度，再 `as_nested_tensor` |

### 哪些场景容易静默退化回「先 Gather 全词表 Logits」？

即便框架主干已经支持本地计算 `log_probs`，二次开发或接入新模型时，以下三类场景仍经常意外退化回基线路径并触发 OOM：

1. **外部化 `logits_processor` 或关闭 Packing 分支**：检视 `verl/workers/engine/megatron/models/model_forward.py` 中的 `gptmodel_forward_model_engine` 可见，只有同时满足 `post_process and logits_processor is not None` 时，才会在本地执行 `logits_processor(output_orig, **args)` 再对标量调用 `postprocess_thd_engine`。如果调用方把 `logits_processor` 留在外层（传入 `logits_processor=None`），代码会直接落入 `else` 分支对完整词表的 `output_orig` 调用 `postprocess_thd_engine`，瞬间在 CP 组内触发 `[1, packed_len, V/TP]` 的全词表 `all_gather`。早期自定义分支中非 packed（`pack_seqs=False`）路径出现 OOM 往往源于同一原因。
2. **全词表消费者（Full-Vocab Distillation / Logits Export）**：如果任务需要每个 token 在完整词表 $V$ 上的分布（例如全词表 KL 蒸馏或导出全量 logits 做离线分析），单靠标量归约无法满足需求，只能保留词表维或改用分块/融合蒸馏算子。但若是 **Top-$K$ 蒸馏**（如 `verl` 的 `distillation_use_topk`），只需像 `label` 一样将 `teacher_ids` 按相同 CP 布局同步切分到各卡，在本地取出 Top-$K$ 对数概率（形状 `[S/CP, K]`，$K \ll V$）后再聚合，依然完全不需要跨 CP 传输完整 logits。
3. **自定义多模态（VLM）前向包装**：视觉语言模型在嵌入阶段需要插入图像/视频 token。若自定义包装在语言模型前向结束后先执行全局 gather 还原文本位置，再计算 `log_probs`，就会退化回 $\mathcal{O}(S \cdot V)$ 峰值；正确做法是像 `verl` 的 `preprocess_vlm_thd_engine` 一样在语言模型前向之前完成对齐打包，LM Head 之后仍走同一套本地 `logits_processor` + 标量 `postprocess` 通路。

---

## 五、最小可验证 PyTorch 实现与数值等价性测试

下面给出一份无外部分布式依赖的最小 PyTorch 参考实现，完整覆盖**变长多序列打包、逐样本因果移位与尾位屏蔽、`contiguous`（Ulysses 风格）与 `zigzag`（Megatron CP 风格）两种切分与还原算法**，并同时验证 `log_probs` 与 `entropy` 在「先 Gather Logits 再计算」与「本地先计算再 Gather 标量」两种顺序下的严格数值等价性。

```python title="cp_packing_logp_ref.py"
"""Minimal verifiable PyTorch reference implementation for CP + Sequence Packing local logp/entropy."""

import torch
import torch.nn.functional as F


def _pad_to_multiple(length: int, align: int) -> int:
    return (align - length % align) % align


def compute_logp_and_entropy(
    logits: torch.Tensor, labels: torch.Tensor, valid_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-wise log_probs and entropy in FP32, masking invalid/padded positions to 0."""
    logits_f32 = logits.float()
    log_probs_vocab = F.log_softmax(logits_f32, dim=-1)
    safe_labels = labels.clamp(min=0).unsqueeze(-1)
    token_logp = log_probs_vocab.gather(dim=-1, index=safe_labels).squeeze(-1)
    probs = log_probs_vocab.exp()
    token_entropy = -(probs * log_probs_vocab).sum(dim=-1)
    mask_f = valid_mask.to(token_logp.dtype)
    return token_logp * mask_f, token_entropy * mask_f


def build_per_seq_shifted_labels(
    seq_tokens: list[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Shift labels left by 1 *within each sequence* and mask each sequence's tail token.

    This guarantees sequence A's last token never reads sequence B's first token as label.
    """
    shifted_labels = []
    valid_masks = []
    for tok in seq_tokens:
        seq_len = tok.shape[0]
        lbl = torch.roll(tok, shifts=-1, dims=0)
        mask = torch.ones(seq_len, dtype=torch.bool, device=tok.device)
        mask[-1] = False
        shifted_labels.append(lbl)
        valid_masks.append(mask)
    return shifted_labels, valid_masks


def pack_and_shard_contiguous(
    seq_tensors: list[torch.Tensor],
    cp_size: int,
    pad_value: float | int | bool = 0,
) -> tuple[list[torch.Tensor], list[int], int]:
    """Pack variable-length sequences, right-pad to multiple of cp_size, split contiguously."""
    lengths = [t.shape[0] for t in seq_tensors]
    packed = torch.cat(seq_tensors, dim=0)
    pad_size = _pad_to_multiple(packed.shape[0], cp_size)
    if pad_size > 0:
        pad_shape = (pad_size, *packed.shape[1:])
        pad_tensor = torch.full(pad_shape, pad_value, dtype=packed.dtype, device=packed.device)
        packed = torch.cat([packed, pad_tensor], dim=0)
    shards = list(torch.chunk(packed, cp_size, dim=0))
    return shards, lengths, pad_size


def gather_and_unpad_contiguous(
    rank_shards: list[torch.Tensor], lengths: list[int], pad_size: int
) -> list[torch.Tensor]:
    """Simulate CP all-gather for contiguous shards, drop trailing pad, split back by lengths."""
    gathered = torch.cat(rank_shards, dim=0)
    if pad_size > 0:
        gathered = gathered[:-pad_size]
    return list(torch.split(gathered, lengths, dim=0))


def pack_and_shard_zigzag(
    seq_tensors: list[torch.Tensor],
    cp_size: int,
    pad_value: float | int | bool = 0,
) -> tuple[list[torch.Tensor], list[int], list[int]]:
    """Megatron-style zigzag CP sharding: pad each sequence to 2 * cp_size, pair head & tail."""
    align = 2 * cp_size
    orig_lengths = [t.shape[0] for t in seq_tensors]
    padded_lengths = []
    rank_chunks: list[list[torch.Tensor]] = [[] for _ in range(cp_size)]

    for t in seq_tensors:
        pad = _pad_to_multiple(t.shape[0], align)
        if pad > 0:
            pad_shape = (pad, *t.shape[1:])
            t = torch.cat(
                [t, torch.full(pad_shape, pad_value, dtype=t.dtype, device=t.device)], dim=0
            )
        padded_len = t.shape[0]
        padded_lengths.append(padded_len)
        half = padded_len // (2 * cp_size)
        for r in range(cp_size):
            first = t[r * half : (r + 1) * half]
            second = t[padded_len - (r + 1) * half : padded_len - r * half]
            rank_chunks[r].append(torch.cat([first, second], dim=0))

    shards = [torch.cat(chunks, dim=0) for chunks in rank_chunks]
    return shards, orig_lengths, padded_lengths


def gather_and_unpad_zigzag(
    rank_shards: list[torch.Tensor], orig_lengths: list[int], padded_lengths: list[int]
) -> list[torch.Tensor]:
    """Simulate CP all-gather for zigzag shards, reconstruct each sequence, slice to orig_len."""
    cp_size = len(rank_shards)
    restored = []
    offset = 0
    for orig_len, padded_len in zip(orig_lengths, padded_lengths):
        local_len = padded_len // cp_size
        half = local_len // 2
        buf = torch.empty(
            (padded_len, *rank_shards[0].shape[1:]),
            dtype=rank_shards[0].dtype,
            device=rank_shards[0].device,
        )
        for r in range(cp_size):
            seg = rank_shards[r][offset : offset + local_len]
            buf[r * half : (r + 1) * half] = seg[:half]
            buf[padded_len - (r + 1) * half : padded_len - r * half] = seg[half:]
        restored.append(buf[:orig_len])
        offset += local_len
    return restored


def verify_cp_packing_equivalence(cp_size: int = 4, vocab_size: int = 128) -> None:
    torch.manual_seed(42)
    lengths = [13, 21, 9]  # Intentionally non-multiples of cp_size and 2*cp_size
    seq_tokens = [torch.randint(0, vocab_size, (L,)) for L in lengths]
    seq_logits = [torch.randn(L, vocab_size, dtype=torch.float32) for L in lengths]
    seq_labels, seq_masks = build_per_seq_shifted_labels(seq_tokens)

    ref_logp, ref_ent = [], []
    for lg, lb, mk in zip(seq_logits, seq_labels, seq_masks):
        lp, ent = compute_logp_and_entropy(lg, lb, mk)
        ref_logp.append(lp)
        ref_ent.append(ent)

    for layout in ("contiguous", "zigzag"):
        if layout == "contiguous":
            logits_shards, orig_lens, meta = pack_and_shard_contiguous(seq_logits, cp_size, 0.0)
            label_shards, _, _ = pack_and_shard_contiguous(seq_labels, cp_size, 0)
            mask_shards, _, _ = pack_and_shard_contiguous(seq_masks, cp_size, False)
            unpad_fn = gather_and_unpad_contiguous
        else:
            logits_shards, orig_lens, meta = pack_and_shard_zigzag(seq_logits, cp_size, 0.0)
            label_shards, _, _ = pack_and_shard_zigzag(seq_labels, cp_size, 0)
            mask_shards, _, _ = pack_and_shard_zigzag(seq_masks, cp_size, False)
            unpad_fn = gather_and_unpad_zigzag

        # Baseline: gather full [S, V] logits across CP first, then compute logp & entropy
        full_logits_seqs = unpad_fn(logits_shards, orig_lens, meta)
        base_logp, base_ent = [], []
        for lg, lb, mk in zip(full_logits_seqs, seq_labels, seq_masks):
            lp, ent = compute_logp_and_entropy(lg, lb, mk)
            base_logp.append(lp)
            base_ent.append(ent)

        # Optimized: compute local [S/CP] logp & entropy per CP rank, then gather scalars only
        local_logp_shards, local_ent_shards = [], []
        for r in range(cp_size):
            lp_r, ent_r = compute_logp_and_entropy(logits_shards[r], label_shards[r], mask_shards[r])
            local_logp_shards.append(lp_r)
            local_ent_shards.append(ent_r)
        opt_logp = unpad_fn(local_logp_shards, orig_lens, meta)
        opt_ent = unpad_fn(local_ent_shards, orig_lens, meta)

        max_lp_err = max((a - b).abs().max().item() for a, b in zip(base_logp, opt_logp))
        max_ent_err = max((a - b).abs().max().item() for a, b in zip(base_ent, opt_ent))
        max_ref_err = max((a - b).abs().max().item() for a, b in zip(ref_logp, opt_logp))
        assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(base_logp, opt_logp))
        assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(base_ent, opt_ent))
        print(
            f"[{layout:10s}] logp max_err={max_lp_err:.2e}, "
            f"entropy max_err={max_ent_err:.2e}, vs_ref={max_ref_err:.2e}"
        )


if __name__ == "__main__":
    verify_cp_packing_equivalence()
```

因为 `log_softmax` 与熵归约在词表维 $V$ 内部逐行执行，改变序列维切片顺序不会改变任何单个 token 内部的浮点累加次序。在 FP32 下，上述测试中 `contiguous` 与 `zigzag` 两种布局的 `log_probs` 与 `entropy` 相对于基线及未切分参考实现的最大绝对误差均为 `0.00e+00`。

> [!TIP] 线上集成自检清单
> 在真实集群把自定义模型或新并行布局接入「先算后聚」路径前，建议依次核对四项：
> 1. 确认 `logits_processor` 注入到了模型前向内部（而非先 gather 完整 `logits` 再在外部调用）；
> 2. 确认所有与 token 对齐的输入（`label`、`temperature`、`label_mask`、`topk_labels`）与 `input_ids` 共用同一套 CP 切分函数与对齐参数；
> 3. 确认单测覆盖不能被 `2 * cp_size` 整除的变长序列、跨样本尾 token 掩码以及 `temperature` 填充位非零校验；
> 4. 用显存打点（`torch.cuda.max_memory_allocated()` 或异构后端等价接口）验证尾 PP Stage 峰值确实不再随 `cp_size` 回弹，若单卡本地 `[S/CP, V/TP]` 仍是瓶颈，再叠加 [RL ChunkLoss](#/post/rl-chunkloss-design) 或融合线性交叉熵。

---

## 参考文献

1. Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256. — `verl` 系统架构论文，阐述了单控制器数据流与多并行后端集成设计。
2. verl-project. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)**. GitHub（核对主干 commit `24385f9`, 2026-12-09）. — 本文 FSDP Ulysses 路径（`FSDPEngineWithLMHead`、`ulysses.py`）与 Megatron-Core CP 路径（`MegatronEngineWithLMHead`、`model_forward.py`、`util.py`）的源码依据。
3. Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He. **[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)**. arXiv:2309.14509, 2023. — 提出按连续序列切片与 All-to-All 头切分结合的 Ulysses 序列并行方法，对应本文 Contiguous CP 布局。
4. Hao Liu, Matei Zaharia, Pieter Abbeel. **[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)**. ICLR 2024 / arXiv:2310.01889. — 提出环形块级注意力长序列并行，为 Megatron-Core 与 TransformerEngine 中因果负载均衡（Zigzag）Context Parallelism 的算法基础。
5. Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary et al. **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)** & **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. SC 2021 / arXiv:2104.04473. — 本文 `VocabParallelCrossEntropy`、`PackedSeqParams` 与 TP/CP 正交并行的源码依据。
6. Erik Wijmans, Brody Huval, Alexander Hertzberg, Vladlen Koltun, Philipp Krähenbühl. **[Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009)**. ICLR 2025 / arXiv:2411.09009. — 系统分析了大词表交叉熵的显存瓶颈，为单卡本地削峰路线提供对照参考。
