---
title: "Context Parallelism 与 Sequence Packing 下的 LogP 显存优化：先算后聚与对齐边界"
subtitle: "消除 [S, V] 全词表 All-Gather 峰值：因果移位隔离、Ulysses 与 Zigzag 双布局对齐及 verl 上游实现"
date: "2026-12-10"
updated: "2026-12-29"
category: "post-training"
keywords: ["Context Parallelism", "Sequence Packing", "verl", "显存优化"]
summary: "在长上下文、大词表的强化学习训练中，若在 Context Parallelism 前向后先对完整 [S, V] logits 执行 all-gather 再计算 log_probs，会抵消 CP 的显存收益。本文证明「本地先算 logp、再聚标量」的数学等价性，量化显存与通信降幅，并结合 verl 主干源码说明因果移位隔离、Ulysses 与 Zigzag 双布局对齐以及与 TP、ChunkLoss 的正交叠加。"
featured: false
---

在长思维链强化学习训练（如 PPO 与 [GRPO](/post/grpo-algorithm-mechanics)）中，Actor 与 Reference 模型每步都要为整批生成序列计算逐 token 的 `log_probs`（对数概率）及可选的策略熵 `entropy`。上下文长度扩到 $32\text{K}$–$128\text{K}$、词表规模达到 $128\text{K}$–$256\text{K}$ 后，训练系统通常会同时开启 **Context Parallelism（CP）** 与 **Sequence Packing**。系统先把变长样本拼成无填充的一维序列，再沿序列维切分到多张 GPU 上。

如果 LM Head 之后沿用直观的收集顺序，各卡会在 CP 通信组内先执行 `all_gather` 拼出完整 `[S, V]` 形状的 `logits`，再统一计算 `log_probs`。聚齐瞬间，单卡必须同时容纳本地分片与全序列全词表 `logits`。这种做法让单卡显存峰值回到 $\mathcal{O}(S \cdot V)$，抵消 CP 在序列维分摊显存的效果，并在 CP 通信域内传输十余 GiB 的全词表浮点张量。

将顺序反过来可以消除这一峰值。每个 CP rank 先在本地用同步切分的 `label` 算完标量 `log_probs`，随后再对不含词表维度的标量执行 `all_gather` 并还原变长样本。这一改动保持严格数值等价，把单卡 `logits` 峰值压回 $1/\text{CP}$，并将 CP 收集阶段的通信量缩减 $V$ 倍。在 FP32 口径下，词表 $V = 128{,}256$ 时通信量下降约 $12.8\text{ 万倍}$。

---

## 1. 核心矛盾：为什么先 Gather Logits 会抵消 CP 显存收益

开启并行度为 $\text{CP}$ 的上下文并行与 Sequence Packing 后，总长度为 $S$ 的 packed 序列被切分为 $\text{CP}$ 份。每张卡只对长度为 $S / \text{CP}$ 的本地分片执行 Transformer 层与 LM Head 投影，输出本地张量 `logits_local`。开启 TP 时其形状为 `[1, S/CP, V/TP]`，未开 TP 时为 `[1, S/CP, V]`。

问题出在 LM Head 与策略损失之间的衔接顺序。

#### 基线顺序：先 Gather Logits，再算 LogP

1. 各 CP rank 对形状 `[1, S/CP, V]` 的 `logits_local` 在 CP 组内执行 `all_gather`，并在序列维拼成完整 `[1, S, V]`。
2. 聚合完成且旧张量释放之前，单卡同时驻留 `logits_local` 与 `gathered_logits`。若实现先分配 `output_list` 再执行 `torch.cat`，瞬态峰值还会进一步放大。
3. 系统在完整 `[1, S, V]` 上执行 `log_softmax` 与目标 token 索引，最终仅保留 `[1, S]` 标量 `log_probs`，体积只有几十到几百 KiB。

#### 优化顺序：本地先算 LogP，再 Gather 标量

1. 调度层把按相同 CP 布局切分好的 `label_shard` 以及 `temperature`、`label_mask` 等逐 token 辅助张量送入各卡本地 `logits_processor`。
2. 每张卡在本地执行 `log_softmax` 与目标词索引，立刻将 `[1, S/CP, V]` 降维成 `[1, S/CP]` 标量 `log_probs_local`，在通信前消去词表维 $V$。
3. CP 组仅对标量 `log_probs_local` 执行 `all_gather` 拼成 `[1, S]`，再按打包元数据 unpad 还原为各条变长样本。

![Context Parallelism 场景下「先 Gather 全词表 Logits」与「本地先算 LogP 再 Gather 标量」的显存峰值与通信量动态对比](./assets/cp-packing-logp-comparison.gif)

两种顺序接收完全相同的输入，输出完全一致的 `log_probs`。唯一区别在于**在跨卡通信之前还是之后消去词表维度 $V$**。

---

## 2. 数学等价性与显存、通信量化分析

### 2.1 逐 Token 独立性与梯度等价性

设完整 packed 序列的 `logits` 张量为 $Z \in \mathbb{R}^{S \times V}$，对应的移位目标标签为 $y \in \{0, \dots, V-1\}^{S}$。第 $t$ 个位置的对数概率 $\ell_t$ 与信息熵 $H_t$ 定义为：

$$
\ell_t = \log p(y_t \mid x_{\le t}) = Z_{t, y_t} - \log \sum_{v=0}^{V-1} \exp(Z_{t, v})
$$

$$
H_t = -\sum_{v=0}^{V-1} p_{t, v} \log p_{t, v}, \qquad p_{t, v} = \frac{\exp(Z_{t, v})}{\sum_{u=0}^{V-1} \exp(Z_{t, u})}
$$

从公式可见，计算 $\ell_t$ 与 $H_t$ 的所有归约（`max`、`sum-exp`、`gather`）都局限在词表维 $V$ 内部。**序列维 $S$ 上任意两个位置 $t_1 \neq t_2$ 之间不存在数据依赖**。

记 $\mathcal{P}_{\text{CP}}$ 为任意双射 CP 序列重排与切分映射（连续切分或 Zigzag 头尾配对切分），其逆重排与聚合映射记为 $\mathcal{P}_{\text{CP}}^{-1}$。当 $Z$ 与 $y$ 经同一映射 $\mathcal{P}_{\text{CP}}$ 同步切分到各 CP rank 时，逐 token 算子 $\Phi \in \{\operatorname{LogP}, \operatorname{Entropy}\}$ 与 $\mathcal{P}_{\text{CP}}$ 严格可交换：

$$
\mathcal{P}_{\text{CP}}^{-1}\!\Big(\Phi\big(\mathcal{P}_{\text{CP}}(Z),\, \mathcal{P}_{\text{CP}}(y)\big)\Big)
\;=\;
\Phi(Z,\, y)
$$

在训练态反向传播中，设下游策略损失为 $L = f(\boldsymbol{\ell}, \boldsymbol{H})$。标量 `all_gather` 结束后，每个 CP rank 都拿到完整的 $(\boldsymbol{\ell}, \boldsymbol{H})$ 并算出相同的标量损失 $L$。因此 CP `all_gather` 只需**保留当前 `cp_rank` 分片的 autograd 计算图，并对远端 rank 传回的分片调用 `.detach()`**。也可以通过自定义 `torch.autograd.Function`，在 `backward` 中仅按 `cp_rank` 切出本卡对应的 `grad_output` 片段。这样本卡 `logits_local` 收到的梯度恰好等于 $\partial L / \partial Z_{\text{local}}$，既不丢梯度，也不会对远端分片重复反传。

### 2.2 显存峰值与通信量对比

设打包后总序列长度为 $S$，词表大小为 $V$，上下文并行度为 $\text{CP}$，张量并行度为 $\text{TP}$，单元素字节数为 $b$（BF16 取 $b = 2$，FP32 取 $b = 4$）。混合精度训练中，LM Head 输出的 BF16 `logits` 通常在进入 `log_softmax` 或 `vocab_parallel_cross_entropy` 前升宽为 FP32，例如 Megatron-Core 的 `Float16Module` 输出边界。下表给出通用公式，以及 **$S = 32{,}768$、$V = 128{,}256$、$\text{CP} = 8$、$\text{TP} = 1$** 下的 BF16 与 FP32 精确数值（$1\text{ GiB} = 2^{30}\text{ B}$，$1\text{ KiB} = 2^{10}\text{ B}$）：

| 指标 | 基线（先 Gather Logits） | 优化（先算 LogP 再 Gather） | 典型值：BF16（$b=2$） | 典型值：FP32（$b=4$） | 优化幅度 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| 本地 `logits_local` | $\dfrac{S}{\text{CP}} \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{S}{\text{CP}} \cdot \dfrac{V}{\text{TP}} \cdot b$ | `0.98 GiB` → `0.98 GiB` | `1.96 GiB` → `1.96 GiB` | 相同 |
| 聚合后 `gathered_logits` | $S \cdot \dfrac{V}{\text{TP}} \cdot b$ | `0`（不物化） | `7.83 GiB` → `0` | `15.66 GiB` → `0` | 消除 $S \cdot \frac{V}{\text{TP}} \cdot b$ |
| 单卡 Logits 峰值下界（local + gathered） | $\left(1 + \dfrac{1}{\text{CP}}\right) S \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{1}{\text{CP}} S \cdot \dfrac{V}{\text{TP}} \cdot b$ | `8.81 GiB` → `0.98 GiB` | `17.61 GiB` → `1.96 GiB` | 降至 $\dfrac{1}{\text{CP}+1}$（`-88.9%`） |
| 标量 `log_probs` 全量占用（FP32） | $4 S$ | $4 S$ | `128 KiB` | `128 KiB` | 可忽略 |
| CP Ring All-Gather 单卡发送量 | $\dfrac{\text{CP}-1}{\text{CP}} S \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{\text{CP}-1}{\text{CP}} \cdot 4 S$ | `6.85 GiB` → `112 KiB` | `13.70 GiB` → `112 KiB` | 缩减 $64{,}128\times$（BF16）/ **$128{,}256\times$（$V\times$，FP32）** |

> [!NOTE] 核算口径说明
> 1. 表中基线峰值按 `logits_local` 与 `gathered_logits` 同时存活的下界计算，即全量 `logits` 的 $1 + 1/\text{CP}$ 倍。如果实现先分配 `output_list = [torch.empty_like(x) for _ in range(cp_size)]` 再接 `torch.cat(output_list, dim=1)`，`cat` 返回前会额外占一份完整缓冲区，峰值升至 $(2 + 1/\text{CP}) \cdot S \cdot (V/\text{TP}) \cdot b$。
> 2. 开启训练态反向传播时，基线路径下的 `vocab_parallel_cross_entropy` 还会把整份 FP32 `exp_logits`（$4 S V / \text{TP}$）保留到反向结束。优化路径只保留本地分片 $4 (S/\text{CP}) (V/\text{TP})$，常驻激活同样按 $1/\text{CP}$ 下降。
> 3. 开启 $\text{TP} > 1$ 且 LM Head 保持词表并行（不提前调用 `full_tensor()`）时，本地与全量 `logits` 的显存与通信量均除以 $\text{TP}$，优化前后的比例关系保持不变。

---

## 3. 工程落地中的三条对齐边界

数学上「先算后聚」只有一行交换律。但在真实的 Sequence Packing 加 Context Parallelism 训练链路中，只要任意一处索引或掩码错位，模型就会在无报错情况下产生 `log_probs` 偏移甚至训练发散。下图展示从变长样本打包到最终 unpad 还原的完整对齐链路。

![变长 Sequence Packing 与 Context Parallelism 对齐全链路：切分前因果移位、Ulysses 连续切分与 Megatron Zigzag 切分及标量聚合还原](./assets/cp-packing-label-alignment.svg)

### 3.1 边界一：Sequence Packing 下的因果移位与双 CP 布局对齐

自回归语言模型中，位置 $t$ 的 `logits` 预测位置 $t + 1$ 的 token，即 `label[t] = input_ids[t + 1]`。把多条变长样本拼成一维 packed 序列并叠加 CP 后，因果移位存在两类错位风险。

#### 切分后移位导致的跨 CP Rank 断链

如果先把 `input_ids` 切到各 CP rank，再在每个 rank 本地执行 `torch.roll(local_ids, shifts=-1)`，Rank 0 最后一个 token 的 `label` 会回绕到 Rank 0 的第 0 个 token，而不是 Rank 1 的第 0 个 token。上游 `verl` 在融合算子接入 Ulysses SP 时曾遇到这一缺陷（issue `#6068`）。修复方式是在切分前先对全局序列完成移位，再把移位后的 `shift_labels` 同步切分给各 rank。

#### Contiguous 连续切分的样本边界处理

在 Ulysses SP/CP 以及 Megatron `cp_layout="contiguous"` 下，全局 packed 缓冲区按顺序等分为 $\text{CP}$ 段。工程上有两种常见的样本边界处理习惯。

第一种是全局 `roll(-1)` 配合下游 `response_mask` 屏蔽。代码先对整条全局 packed 序列执行 `torch.roll(input_ids_rmpad, shifts=-1, dims=1)`，再统一填充与切片。此时样本 $A$ 的最后一个 token 会暂时取到样本 $B$ 的第 0 个 token 作为 `label`。在纯 RL 损失中，下游按 `response_mask` 或 `[-response_length - 1 : -1]` 截取回复区时会跳过每条样本的末尾位置，因此不影响策略梯度。但如果下游用于 SFT 全序列交叉熵或 MTP（Multi-Token Prediction）损失，必须显式屏蔽每条样本的尾位。

第二种是逐样本取模移位（`cu_seqlens` 隔离）。对第 $i$ 条长度为 $L_i$ 的样本，代码按 `(idx + 1) % L_i` 构造局部标签索引，同时通过 `label_mask` 将 $t = L_i - 1$ 置为无效。这样样本 $A$ 的末尾绝不会跨样本读取样本 $B$ 的首 token，且每个标签索引都合法落在 $[0, V-1]$ 内。

#### Zigzag 负载均衡切分的块尾移位

因果注意力下，序列后半段的计算量远高于前半段。为了均衡各卡的 Attention 算力，Megatron-Core 与 Ring Attention 默认采用 Zigzag 布局。系统先把每条样本填充到 $2 \cdot \text{TP} \cdot \text{CP}$ 的倍数，再切成 $2 \cdot \text{CP}$ 个等长小块，让 Rank $r$ 同时持有靠前的第 $r$ 块与靠后的第 $2\text{CP} - 1 - r$ 块。

在这种非连续布局下，同一张卡内的两段数据在原序列中**并不相邻**。若直接在切分后的局部缓冲区调用 `torch.roll(-1)`，前半块末尾会错误取到后半块的首个 token，后半块末尾则会取到下一条样本的开头。

有两种等价的正确实现。其一是**先对每条样本的原始序列完成移位**（先填充再移位，或先移位再补零），再按与 `input_ids` 完全相同的 Zigzag 索引规则切分 `labels`。其二是采用 `verl` 的 `preprocess_thd_engine` 做法：按 Zigzag 拷贝分块时记录每个块尾的真实后继 token（`saved_roll_dict`），执行 `torch.roll(-1)` 后再把每个块尾精确覆写回原序列的真实下一个 token。

### 3.2 边界二：长度对齐填充、动态 Batch Size 与 Unpad 还原

CP 组内的 `torch.distributed.all_gather` 要求所有参与 rank 的本地张量形状完全一致。因此 Packing 阶段必须施加受控填充，并在聚合后准确剥离。

#### 不同布局与量化配方的对齐模数

在 FSDP + Ulysses 路径下，系统对全局 packed 序列尾部补齐 `pad_size = (sp_size - total_nnz % sp_size) % sp_size`。若开启静态分桶 `pad_to_length`，需在全局 `roll` 之后、SP 切分之前先补齐到桶长，再对齐到 `sp_size` 的倍数。

在 Megatron-Core THD 路径下，`contiguous` 布局按 `tp_size * cp_size` 逐样本对齐，`zigzag` 布局按 `tp_size * cp_size * 2` 逐样本对齐。开启 FP8 或 NVFP4 低精度训练时，每条样本还需对齐到 $\operatorname{lcm}(\text{quant\_align\_size}, \text{align\_size})$，总长度对齐到 `align_size * 128` 以满足 TransformerEngine 内核要求。

开启 Dynamic Batch Size（`use_dynamic_bsz=True`）后，打包调度器按 token 总预算（如 `max_packing_token_size * cp_size`）对样本动态分箱。这样同一 micro-batch 在各 CP rank 上拿到严格等长的局部序列，避免 `all_gather` 触发 shape mismatch 或 NCCL 卡死。

#### 辅助张量同步填充与数值安全

填充所有逐 token 辅助张量时，必须遵守三条数值安全规则：

1. 将 `label` 填充位设为合法词表 ID（如 `0`），防止 `gather` 或 `vocab_parallel_cross_entropy` 越界访存。
2. **禁止将 `temperature` 填充位设为 `0`**，否则 `logits / temperature` 会产生 `inf` 或 `NaN` 并破坏梯度。应填充 `1.0`，或在除法前将 `temperature[temperature <= 0]` 钳位到 `1e-8`。
3. 将填充位与样本尾位的 `label_mask` 统一置为 `False`，把对应位置的 `log_probs` 与 `entropy` 显式清零。

#### 按原布局 Unpad 与存储连续性

聚合标量后，还原步骤必须与切分格局严格对应。`contiguous` 布局在 `all_gather` 拼接后切除末尾 `pad_size` 个元素，再按 `cu_seqlens` 切回各条样本。`zigzag` 布局需要逐条样本从 $\text{CP}$ 个 rank 的切片中拆出前半块与后半块，放回各自原始区间，再截断到未填充的原始长度 `seq_len`。

若最终组装为 PyTorch Jagged `NestedTensor`（`as_nested_tensor`），应对每条切片显式调用 `.contiguous()`。这可以防止部分加速器后端在 view 上保留底层大缓冲区而导致 `values.numel()` 校验失败。

### 3.3 边界三：与 Tensor Parallel 及 ChunkLoss 的正交叠加

大规模 RL 训练通常同时开启 **TP、CP 与单卡显存削峰技术**。理清它们各自作用的张量维度与执行顺序，就能无冲突叠加。

#### TP 与 CP 双维正交

同时开启 $\text{TP} > 1$ 与 $\text{CP} > 1$ 时，`logits_local` 的形状为 `[1, S/CP, V/TP]`，序列维切在 CP 组，词表维切在 TP 组。计算本地 `log_probs` 时，系统调用 `vocab_parallel_log_probs_from_logits`（底层为 Megatron-Core 的 `vocab_parallel_cross_entropy`）。该算子仅在 TP 组内对标量统计量 `logits_max` 与 `sum_exp` 做轻量 `all_reduce`，直接返回 `[1, S/CP]` 标量，**既不跨 TP 聚合全词表 `logits`，也不跨 CP 聚合 `logits`**。

拿到本地标量后，CP 组对 `[1, S/CP]` 执行标量 `all_gather`。两条集合通信路径作用于正交维度，互不干扰。

需要注意一处框架差异。Megatron-Core 引擎默认保持词表并行，不会物化完整词表。而在 FSDP2 + DTensor TP 路径中，如果 `logits_rmpad` 是沿词表维切分的 `DTensor` 且未接入 vocab-parallel loss，引擎会在本地先调用 `logits_rmpad.full_tensor()` 聚齐 TP 词表维再算 `log_softmax`。这依然避免了跨 CP 的 `all_gather`，但单卡显存按完整 $V$ 而非 $V/\text{TP}$ 计算。

#### 与 RL ChunkLoss 的两级叠加

CP 下「本地先算 logp 再 gather」消除的是**跨卡维度**的显存峰值，将单卡占用从 $\mathcal{O}(S \cdot V/\text{TP})$ 降到本地的 $\mathcal{O}((S/\text{CP}) \cdot (V/\text{TP}))$。

当单卡本地序列 $S/\text{CP}$ 依然较长（例如 $16\text{K}$），或开启可微熵正则（`entropy_coeff > 0`）使单卡仍需保留 3 份 FP32 词表张量时，可以在本文基础上叠加 **[RL ChunkLoss](/post/rl-chunkloss-design)**。每个 CP rank 内部沿序列维把本地 `hidden_states` 与对齐的 `label_shard` 继续切分为 $N$ 个 chunk，逐块执行 LM Head 并计算本地 `logp`（Level 2 下逐块提前反向释放 saved tensors）。随后在 CP 组内聚合标量 `log_probs`，再经同参 `repack_fn` 零通信回流梯度系数。

三层优化串联后，单卡瞬态词表显存逐级缩减为：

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

## 4. 上游 `volcengine/verl` 主干实现校对与退化排查

核对 `volcengine/verl` `main` 分支（commit `24385f9`，`2026-12-09`），FSDP 与 Megatron-Core 两条训练引擎在 packed 模式下均已实现本地计算 `log_probs` / `entropy` 后再跨 CP 聚合标量。两者在布局选择、移位时机与梯度回传细节上存在以下差异：

| 对比维度 | FSDP + Ulysses 路径 | Megatron-Core CP 路径 |
| :--- | :--- | :--- |
| 核心源码位置 | `verl/workers/engine/fsdp/transformer_impl.py`（`FSDPEngineWithLMHead`）、`verl/workers/engine/fsdp/utils/ulysses.py` | `verl/workers/engine/megatron/transformer_impl.py`（`MegatronEngineWithLMHead`）、`models/model_forward.py`、`models/util.py` |
| Packing 格式 | 强制 `use_remove_padding=True`，输入为 Jagged `NestedTensor`，展平为 `[1, total_nnz]` | 强制 `data_format="thd"`，使用 `PackedSeqParams` 维护 `cu_seqlens_q_padded` |
| CP 切分格局 | 连续切分（`ulysses_pad_and_slice_inputs` + `slice_input_tensor`） | 支持 `cp_layout="zigzag"`（默认）与 `cp_layout="contiguous"` 双模式 |
| 因果移位时机 | 在全局打包序列上先执行 `torch.roll(input_ids_rmpad, -1, dim=1)`，再补齐并切片 | 由 `preprocess_thd_engine(..., need_roll=(k == "label"))` 在切片阶段按布局完成。`contiguous` 用 `(idx + 1) % L_i` 隔离样本边界，`zigzag` 用 `saved_roll_dict` 修正每个块尾后继 |
| 本地消 $V$ 算子 | `logprobs_from_logits`、`entropy_from_logits(_with_chunking)`（开启 DTensor TP 时先 `full_tensor()`） | `_lm_head_logits_processor` 内调 `vocab_parallel_log_probs_from_logits` 与 `vocab_parallel_entropy(_with_chunking)`（TP 内归约，不聚齐 $V$） |
| 标量 CP Gather 与反向图 | `gather_outputs_and_unpad` → 自定义 `Gather.apply`，反向按 `sp_rank` 切片并按 `grad_scaler` 缩放 | `postprocess_thd_engine` → `dist.all_gather(output_list, output.detach())` 后覆写 `output_list[cp_rank] = output`，仅本地分片保留 autograd 图 |
| Unpad 还原方式 | 切除全局末尾 `pad_size` 后经 `nested_tensor_from_jagged(v, cu_seqlens)` 还原 | `contiguous` 直接 `cat` 按偏移切片。`zigzag` 逐样本拼接头尾两段后截断至原始长度，再 `as_nested_tensor` |

### 4.1 容易退化回「先 Gather 全词表 Logits」的三类场景

即使框架主干已经支持本地计算 `log_probs`，二次开发或接入新模型时，以下三类场景仍常退化回基线路径并触发 OOM。

第一类是外部化 `logits_processor` 或关闭 Packing 分支。查看 `verl/workers/engine/megatron/models/model_forward.py` 中的 `gptmodel_forward_model_engine` 可见，只有同时满足 `post_process and logits_processor is not None` 时，引擎才会在本地执行 `logits_processor(output_orig, **args)` 再对标量调用 `postprocess_thd_engine`。若调用方传入 `logits_processor=None` 而在外层算损失，代码会落入 `else` 分支，对完整词表的 `output_orig` 执行 `postprocess_thd_engine`，立刻在 CP 组内触发 `[1, packed_len, V/TP]` 全词表 `all_gather`。早期自定义分支中非 packed（`pack_seqs=False`）路径触发 OOM 往往源于同一问题。

第二类是全词表消费者（全词表蒸馏或全量 Logits 导出）。全词表 KL 蒸馏或离线导出原始 logits 需要每个 token 在完整词表 $V$ 上的分布。本地标量归约无法满足这类任务，系统只能保留词表维或改用分块/融合蒸馏算子。但对于 **Top-$K$ 蒸馏**（如 `verl` 的 `distillation_use_topk`），只需像 `label` 一样把 `teacher_ids` 按相同 CP 布局同步切分到各卡。各卡在本地取出形状 `[S/CP, K]`（$K \ll V$）的 Top-$K$ 对数概率后再跨 CP 聚合，依然无需传输完整 logits。

第三类是自定义多模态（VLM）前向包装。视觉语言模型在嵌入阶段插入图像或视频 token。若自定义包装在语言模型前向结束后先执行全局 gather 还原文本位置再计算 `log_probs`，显存峰值会重新回到 $\mathcal{O}(S \cdot V)$。正确做法是参考 `verl` 的 `preprocess_vlm_thd_engine`，在语言模型前向之前完成对齐打包，使 LM Head 之后仍沿用本地 `logits_processor` 加标量 `postprocess` 通路。

---

## 5. 最小可验证 PyTorch 实现与数值等价性测试

下面给出一份无外部分布式依赖的最小 PyTorch 参考实现。它覆盖**变长多序列打包、逐样本因果移位与尾位屏蔽**，以及 **`contiguous`（Ulysses 风格）与 `zigzag`（Megatron CP 风格）两种切分与还原算法**。脚本同时验证 `log_probs` 与 `entropy` 在两种执行顺序下的严格数值等价性。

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

`log_softmax` 与熵归约在词表维 $V$ 内部逐行执行，改变序列维切片顺序不会改变任何单个 token 内部的浮点累加次序。在 FP32 下，`contiguous` 与 `zigzag` 两种布局的 `log_probs` 与 `entropy` 相对于基线及未切分参考实现的最大绝对误差均为 `0.00e+00`。

> [!TIP] 线上集成自检清单
> 在真实集群把自定义模型或新并行布局接入「先算后聚」路径前，依次核对以下四项：
> 1. 确认 `logits_processor` 已注入模型前向内部，而不是先 gather 完整 `logits` 再在外部调用。
> 2. 确认所有与 token 对齐的输入（`label`、`temperature`、`label_mask`、`topk_labels`）与 `input_ids` 共用同一套 CP 切分函数与对齐参数。
> 3. 确认单测覆盖不能被 `2 * cp_size` 整除的变长序列、跨样本尾 token 掩码以及 `temperature` 填充位非零校验。
> 4. 用 `torch.cuda.max_memory_allocated()` 或异构后端等价接口验证尾 PP Stage 峰值不再随 `cp_size` 回弹。若单卡本地 `[S/CP, V/TP]` 仍是瓶颈，再叠加 [RL ChunkLoss](/post/rl-chunkloss-design) 或融合线性交叉熵。

---

## 参考文献

1. Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256. — `verl` 系统架构论文，阐述了单控制器数据流与多并行后端集成设计。
2. verl-project. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)**. GitHub（核对主干 commit `24385f9`, 2026-12-09）. — 本文 FSDP Ulysses 路径（`FSDPEngineWithLMHead`、`ulysses.py`）与 Megatron-Core CP 路径（`MegatronEngineWithLMHead`、`model_forward.py`、`util.py`）的源码依据。
3. Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He. **[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)**. arXiv:2309.14509, 2023. — 提出按连续序列切片与 All-to-All 头切分结合的 Ulysses 序列并行方法，对应本文 Contiguous CP 布局。
4. Hao Liu, Matei Zaharia, Pieter Abbeel. **[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)**. ICLR 2024 / arXiv:2310.01889. — 提出环形块级注意力长序列并行，为 Megatron-Core 与 TransformerEngine 中因果负载均衡（Zigzag）Context Parallelism 的算法基础。
5. Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary et al. **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)** & **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. SC 2021 / arXiv:2104.04473. — 本文 `VocabParallelCrossEntropy`、`PackedSeqParams` 与 TP/CP 正交并行的源码依据。
6. Erik Wijmans, Brody Huval, Alexander Hertzberg, Vladlen Koltun, Philipp Krähenbühl. **[Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009)**. ICLR 2025 / arXiv:2411.09009. — 系统分析了大词表交叉熵的显存瓶颈，为单卡本地削峰路线提供对照参考。
