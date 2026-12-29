---
title: "Megatron-LM Loss 计算与梯度缩放演进：三层乘子核对与并行等价推导"
subtitle: "变长微批梯度偏差、loss_func 与流水线及 DDP 的五代接口变更、CP 乘子抵消和 MoE 辅助损失缩放对齐"
date: "2026-12-22"
updated: "2026-12-29"
category: "craft-notes"
keywords: ["Megatron", "Context Parallelism", "梯度缩放", "MoE", "排障"]
summary: "Megatron-LM 的 token 损失缩放分布在 loss_func、流水线调度与 DDP 归约三层，任意一层多乘或漏除都会改变有效学习率与样本权重。本文基于 2019 至 2026 年 NVIDIA/Megatron-LM 上游提交，核对五代缩放机制、三层乘子关系、Context Parallelism 乘子抵消以及 MoE 辅助损失的并行对齐边界。"
featured: false
---

单卡训练计算一个 batch 的交叉熵损失时，通常只需调用一次 `.mean()`。进入多维并行与梯度累积后，这一均值计算会分布在四个位置：`loss_func`、`schedules.py`、`DistributedDataParallel` 与 `finalize_model_grads`。任意一层多乘或漏除一个系数时，训练不会报错。但有效学习率、变长样本权重或辅助损失强度都会发生偏移。

下文先用两微批变长手算例说明旧版微批平均的梯度偏差。接着核对 `NVIDIA/Megatron-LM`（验证至 `main` 提交 `83f0d8652`，2026-12-21）的五代缩放演进与三层乘子关系。最后分析 Context Parallelism 乘子抵消与 MoE 辅助损失 `aux_loss` 的并行边界，并给出单步核查清单。

## 1. 为什么分布式训练的 Loss 不能只靠 `.mean()`

### 1.1 Sample-Level 与 Token-Level 的梯度权重差异

在单进程无并行场景下，每个有效 token 对应交叉熵损失 $\ell_i$ 与掩码 $m_i \in \{0, 1\}$。工程上通常采用两种汇总口径。

Sample-Level（样本级平均）先在每条样本内对有效 token 求均值，再对批次内所有样本求均值。在这种口径下，短样本里的单个 token 权重高于长样本。

Token-Level（全局 Token 级平均）先把批次内全部有效 token 的损失求和，再除以全局有效 token 总数。此时每个有效 token 对参数更新贡献相同的权重。

反向传播只使用损失对参数的偏导数，标量损失数值本身不进入优化器更新。无论前端在何处做除法，Loss 汇总的作用都是给每个 token 的梯度 $\mathbf{g}_i = \nabla_w \ell_i$ 分配缩放系数。

引入梯度累积步数 $G$、数据并行度 $D$ 与上下文并行度 $C$ 后，分别对应配置中的 `num_microbatches`、`dp_size` 与 `cp_size`。完整梯度更新需要三层协作完成。

第一层是损失函数层 `loss_func`。它计算局部交叉熵与有效 token 计数，并打包日志统计量。第二层是调度器层 `schedules.py`。它串联 $G$ 个 micro-batch 的前反向累积，并决定在微批内缩放还是延后到步末统一缩放。第三层是分布式同步层 `DDP` 与 `finalize_model_grads`。它们跨 `dp_cp` 通信域归约梯度桶。开启全局逐 token 归一后，步末还会统一乘以全局有效 token 总数的倒数。

### 1.2 两微批变长手算例：短微批梯度为何被放大 5 倍

设单卡运行 $D = 1, C = 1$，并累积 $G = 2$ 个 micro-batch。在 SFT 回复掩码或变长 Sequence Packing 的尾块中，两个微批的有效 token 数可能悬殊：

- 微批 1（MB1）只有 $n_1 = 2$ 个有效 token，损失为 $[2.0, 4.0]$，局部和为 $6.0$，微批均值为 $3.0$。
- 微批 2（MB2）有 $n_2 = 10$ 个有效 token，每个损失均为 $1.2$，局部和为 $12.0$，微批均值为 $1.2$。

整个全局 batch 共有 $N_{\text{global}} = 2 + 10 = 12$ 个有效 token，真实逐 token 平均损失为：

$$
\mathcal{L}_{\text{token}} = \frac{6.0 + 12.0}{2 + 10} = 1.50
$$

下面对照两种梯度累积实现。

在旧版微批平均模式 `calculate_per_token_loss = False` 下，每个微批先除以本地有效 token 数，调度器再除以 $G = 2$：

- MB1 内每个 token 的梯度权重为 $\frac{1}{n_1} \times \frac{1}{G} = \frac{1}{2} \times \frac{1}{2} = \frac{1}{4} = 0.25$。
- MB2 内每个 token 的梯度权重为 $\frac{1}{n_2} \times \frac{1}{G} = \frac{1}{10} \times \frac{1}{2} = \frac{1}{20} = 0.05$。
- 等效损失变为 $\frac{3.0 + 1.2}{2} = 2.10$，相对真值 $1.50$ 偏移 $+40\%$。**MB1 中单个 token 的梯度权重是 MB2 的 $5\times$**。

在全局 Token 级归一模式 `calculate_per_token_loss = True` 下，两个微批都不做局部除法。反向传播直接累加原始损失和 $6.0$ 与 $12.0$ 对应的梯度。步末再统一乘以 $\frac{1}{2 + 10} = \frac{1}{12} \approx 0.0833$。两个微批内全部 12 个有效 token 获得完全相等的权重。

![变长两微批场景下旧版微批平均与全局 Token 级归一的单 Token 梯度权重数值对照](./assets/megatron-sample-vs-token-loss-bias.svg)

在早期定长无掩码预训练中，每个微批的有效 token 数恒等于 `micro_batch_size * seq_length`，因此 $\frac{1}{n_k \cdot G} = \frac{1}{N_{\text{global}}}$ 恰好成立。进入 SFT 回复掩码、Padding 对齐或变长 Packing 后，各微批有效 token 数不再相等。旧版微批平均会持续放大短微批的梯度噪声。

## 2. Megatron-LM Loss 与梯度缩放的五代演进

核对 `NVIDIA/Megatron-LM` 上游提交记录，核心改动涉及六个文件：`pretrain_gpt.py`、`megatron/training/losses.py`、`megatron/core/pipeline_parallel/schedules.py`、`megatron/core/distributed/distributed_data_parallel.py`、`megatron/core/distributed/finalize_model_grads.py` 与 `megatron/core/transformer/moe/router.py`。Loss 计算与梯度缩放先后经历了五代结构变更。

![NVIDIA/Megatron-LM 从 2019 年至 2026 年主干的 Loss 计算与梯度缩放五代演进时间线](./assets/megatron-loss-evolution-timeline.svg)

| 演进阶段 | 时间与核验锚点 | 触发动因 | 接口与三层缩放变化 |
| :--- | :--- | :--- | :--- |
| **第一代：经典微批平均** | 2019–2023.10 | 定长预训练下最简实现 | `loss_func` 返回 2 元组微批均值，`schedules` 除 $G$，DDP 除 $D$ |
| **第二代：CP 域与乘子补偿** | 2023.10（`4c0daab17`、`796ac33d1`、`65a91fa02`） | 长序列引入 Context Parallelism，DDP 归约域扩至 `dp_cp` | `loss_func` 先跨 `cp_group` 求全序列均值再乘 $C$，日志标量不乘 $C$ |
| **第三代：全局 Token 级归一** | 2024.04–06（`adfa873d9`、`795b45cc0`、`a4b31f223`） | 修复变长/掩码样本梯度权重失衡，兼顾 BF16 归约精度 | 升级 3 元组返回值，新增 `--calculate-per-token-loss` 与 `--ddp-average-in-collective` |
| **第四代：去通信化与交叉修复** | 2025.03–12（`5946e24b3`、`87d9d2506`、`3806ec275`、`1aef9f8ef`、PR `#2237`） | 暴露 `per_token_loss + CP` 错乘 $C$、每微批同步开销及 MoE `aux_loss` 失配 | 移除 `loss_func` 内 CP/DP `AllReduce`，步末跨 `dp_cp` 归约 `num_tokens` 与日志，补齐 MoE 缩放 |
| **第五代：2026 主干精细化加固** | 2026.02–12（PR `#3159`、`#5047`、`#5798`、`#8532`、`#9052`、`main@83f0d8652`） | MTP/DSA/Dynamic CP/FSDP 扩展与低精度数值边界暴露 | 抽离 `losses.py` 并接入 `rerun`，修复 `TP > 1` 下 `aux_loss` 与 0-D 缩放张量低精度截断 |

### 2.1 第一代与第二代：定长微批平均与 CP 乘子补偿（2019–2023.10）

2023 年 10 月之前，`pretrain_gpt.py` 的 `loss_func` 只有几行。它计算局部有效交叉熵均值 `loss = sum(losses * loss_mask) / loss_mask.sum()`，并返回 2 元组 `(loss, {'lm loss': averaged_loss[0]})`。随后 `schedules.py` 将返回值除以 `num_microbatches`，DDP 在归约前乘以 `1.0 / dp_size`。

2023 年 10 月 5 日，上游在 `4c0daab17` 合入 Context Parallelism。同年 10 月 14 日，`796ac33d1` 为 `pretrain_gpt.py` 补齐了序列切分与 CP 损失函数。一条长序列拆到 $C$ 张 CP 卡后，各卡仍持有相同的参数副本。Megatron 将 DDP 梯度归约域从 `dp_group` 扩展为 `dp_cp_group`，默认缩放系数变为 $1 / (D \cdot C)$。

如果 `loss_func` 跨 `cp_group` 归约算出全序列平均损失 `loss_global` 并直接返回，反向梯度经 `dp_cp_group` 时会再除以 $C$，导致梯度缩小 $C$ 倍。`796ac33d1` 因此改为 `return loss * args.context_parallel_size, {'lm loss': averaged_loss[0]}`。反向标量乘以 $C$ 抵消 DDP 的 $1/C$，日志上报的 `averaged_loss` 保持原值。

同日提交 `65a91fa02` 修复了一个 autograd 构造细节。它将打包损失和与 token 计数的 `torch.tensor([...])` 替换为 `torch.cat([sum.view(1), cnt.view(1)])`，防止新建叶子张量切断计算图。

### 2.2 第三代：引入 `--calculate-per-token-loss` 与集合内平均（2024.04–06）

2024 年 4 月 29 日，提交 `adfa873d9`（*Fix Cross Entropy Loss Averaging*）重构了 Loss 接口。`loss_func` 改为返回 3 元组 `(loss_sum, num_tokens, reporting_dict)`，不在回调内部做除法。`finalize_model_grads` 新增 `num_tokens` 参数，在步末跨 PP 广播该计数并执行 `model_chunk.scale_gradients(1.0 / num_tokens)`。

两周后的 2024 年 5 月 10 日，提交 `795b45cc0`（*Put Per-Token-Cross-Entropy calculation behind an argument*）新增开关 `--calculate-per-token-loss`。该参数默认 `False`，以兼容存量预训练。`schedules.py` 通过 `len(outputs) == 3` 与 `len(outputs) == 2` 同时支持新旧签名。

2024 年 6 月 4 日，`a4b31f223` 新增 `--ddp-average-in-collective`。当 `calculate_per_token_loss` 关闭且梯度桶使用 BF16 或 FP16 时，在大规模 DP 下先乘 $1/(D \cdot C)$ 再求和可能触发下溢。开启该开关后，Megatron 将除法交给 NCCL 的 `ReduceOp.AVG` 原语。非专家参数桶的预缩放因子设为 `1.0`。MoE 专家参数只在大小为 $E_{\text{dp}} = D \cdot C / \text{EP}$ 的 `expt_dp_group` 内做 `AVG`。因此专家桶额外预乘 `edp_size / dp_cp_size`，保持全局缩放因子仍等于 $1 / (D \cdot C)$。

### 2.3 第四代：交叉 Bug 修复与移除 `loss_func` 跨卡通信（2025.03–12）

新开关与 CP、MoE 叠加后，2025 年暴露出三类多特性交叉缺陷。这些缺陷推动上游移除了 `loss_func` 中的跨卡同步。

#### `per_token_loss` 与 CP 重复乘 $C$（`5946e24b3`）

旧版 `pretrain_gpt.py` 无条件返回 `loss[0] * args.context_parallel_size`。开启 `--calculate-per-token-loss` 后，DDP 已将缩放因子改为 `1.0` 并停止除以 $C$。但 `loss_func` 仍在乘 $C$，导致梯度被放大 $C$ 倍。

2025 年 3 月 8 日的 `5946e24b3` 将 `* cp_size` 移出 `loss_func`，只保留在 `schedules.py` 的 `not config.calculate_per_token_loss` 分支中。该提交把 `loss[0]` 改为 `loss[0].clone()`，以满足 `deallocate_output_tensor` 对 `._base is None` 的断言。它还在 DDP 初始化处添加断言，禁止同时开启 `calculate_per_token_loss=True` 与 `average_in_collective=True`。

#### 移除 `loss_func` 内部跨卡通信（`3806ec275` 与 `1aef9f8ef`）

在高频梯度累积循环中，每个 micro-batch 在 `loss_func` 内执行 `cp_group` 和 `dp_group` 两次小张量 `AllReduce`。这既拉长步时，又把缩放语义耦合进了用户回调。2025 年 4 月 30 日的 `3806ec275` 移除了 `loss_func` 内的全部通信。此后各 rank 只返回本地分片损失和 `loss_r` 与本地有效 token 数 `num_tokens_r`。

当 `calculate_per_token_loss=False` 时，`schedules.py` 直接执行 `output_tensor /= num_tokens`，不再显式乘 `cp_size`。本地分片只包含 $M/C$ 个 token，除以本地有效数已经隐含了 $\times C$ 倍率（见第 4 节推导）。2025 年 9 月 9 日的 `1aef9f8ef` 将该行改为 `output_tensor /= torch.clamp(num_tokens, min=1)`，防止全 Mask 微批除零产生 `NaN`。

当 `calculate_per_token_loss=True` 时，`finalize_model_grads` 将 `num_tokens` 的归约域从 `dp_group` 扩至 `dp_cp_group`，在步末一次算出全局有效 token 总数。日志上报的 `reporting_loss` 也推迟到 `train_step` 末尾，跨 `dp_cp_group` 一次性归约。

#### MoE `aux_loss` 的两轮缩放修复（`87d9d2506` 与 PR `#2237`）

2025 年 4 月 2 日的 `87d9d2506` 修复了重复除分母的缺陷。开启 `--calculate-per-token-loss` 后，`finalize_model_grads` 原本会对 `aux_loss` 梯度再除一遍全局 token 数。同年 12 月 7 日的 PR `#2237`（`f6e0d425a`）补齐了另一分支，修复了关闭 `calculate_per_token_loss` 且开启 CP 时 `MoEAuxLossAutoScaler` 漏乘 `cp_size` 的问题。

### 2.4 第五代：2026 主干的精细化与低精度加固（`main@83f0d8652`）

在 2026 年 12 月 21 日的 `NVIDIA/Megatron-LM` 主干 `83f0d8652` 上，这套缩放体系已覆盖多头预测 MTP、动态上下文并行 Dynamic CP 与低精度梯度桶。

#### 独立 Loss 入口与 Rerun 校验

`pretrain_gpt.py` 不再内联定义 `loss_func`，改为统一调用 `megatron/training/losses.py` 中的 `language_model_loss`。该函数只做本地张量运算，不触发通信。外层通过 `_checked_loss` 接入 `rerun_state_machine`，负责 NaN、Inf 与 Spiky Loss 检查。

#### MoE、MTP 与 DSA 辅助损失对齐

PR `#3159`（`a22c40e8d`，2026-02-18）与 PR `#7498`（`1a82f514b`，2026-11-16）对齐了 MTP 在 `per_token_loss` 与 CP 下的归一化逻辑。PR `#3459` 另提供独立的 `mtp_grad_scale_func`。

在 MoE 侧，PR `#5047`（`9ef8a2a42`，2026-06-03）补上了 `TP > 1` 序列并行下 `aux_loss` 与 `z_loss` 缺失的 `tp_cp_group.size()` 预乘因子。PR `#5798`（`e3fe5508c`，2026-07-17）消除了序列级 `seq_aux_loss` 随 MBS 变化的 `1/MBS` 偏差。面对 Dynamic CP，主干按实际 `aux_loss_scale_reduce_groups` 实时归约有效 token 数，替代静态乘 `group_size`。

#### CUDA Graph 兼容与低精度数值安全

`finalize_model_grads.py` 用 `safe_num_tokens = torch.clamp(num_tokens, min=1)` 替换了会引发 Host-Device 同步的 `if num_tokens > 0:` 分支。

PR `#8532`（`53015a0d7`，2026-10-28）修复了 0-D 标量精度问题。PyTorch 将 0-D 张量 `1.0 / safe_num_tokens` 乘入 FP16 或 BF16 梯度桶时不会提升标量精度，容易下溢归零。上游改用单元素视图保持 FP32 乘法。

PR `#9052`（`66197eddf`，2026-11-13）补齐了 Megatron-FSDP 在 `average_in_collective=True` 下专家参数的残余 `edp_size / dp_cp_size` 缩放系数。此外，`finalize_model_grads.py` 已支持 Megatron-FSDP v2 与 Generalized Tensor Parallelism `dp_cp_gtp_remat`。

## 3. 三层乘子核对：`calculate_per_token_loss` 关闭与开启对比

沿主干 `83f0d8652` 展开完整前反向路径，可以逐层核对 `calculate_per_token_loss=False` 与 `True` 在四个环节的乘子接力。

![Megatron-LM 在 calculate_per_token_loss 关闭与开启两种模式下的三层乘子端到端对照](./assets/megatron-three-layer-loss-scaling.svg)

### 3.1 逐层乘子对照

设数据并行度为 $D$，上下文并行度为 $C$，梯度累积微批数为 $G$。记第 $(d, c)$ 号 `dp_cp` rank 在第 $k$ 个 micro-batch 上的本地有效 token 数为 $n_{d,c,k}$，有效 token 损失之和为 $L_{d,c,k} = \sum_{i \in I_{d,c,k}} \ell_i$。全步全局有效 token 总数为：

$$
N_{\text{global}} = \sum_{d=1}^{D} \sum_{c=1}^{C} \sum_{k=1}^{G} n_{d,c,k}
$$

下表按主干 3 元组 `language_model_loss` 列出四个环节的乘子：

| 执行环节 | 源码位置（`main@83f0d8652`） | `calculate_per_token_loss = False` | `calculate_per_token_loss = True` |
| :--- | :--- | :---: | :---: |
| **Layer 1：`loss_func`** | `megatron/training/losses.py` | 返回本地和 $(L_r, n_r)$，乘子 $= 1$ | 返回本地和 $(L_r, n_r)$，乘子 $= 1$ |
| **Layer 2：`forward_step_calc_loss`** | `megatron/core/pipeline_parallel/schedules.py` | 乘 $\dfrac{1}{\max(n_r, 1) \cdot G}$ | 乘 $1$，并跨 $G$ 个微批累加 `total_num_tokens` |
| **Layer 3：DDP 梯度桶归约** | `megatron/core/distributed/distributed_data_parallel.py` | 跨 `dp_cp` 归约并乘 $\dfrac{1}{D \cdot C}$（或 `AVG`） | 设 `gradient_scaling_factor = 1.0`（纯 `SUM`，禁用 `AVG`） |
| **Layer 4：`finalize_model_grads`** | `megatron/core/distributed/finalize_model_grads.py` | `num_tokens=None`，跳过缩放 | PP 广播并跨 `dp_cp` 归约 $N_{\text{global}}$，统一乘 $\dfrac{1}{\max(N_{\text{global}}, 1)}$ |
| **单 Token 最终梯度乘子** | 端到端连乘 | $\dfrac{1}{n_{d,c,k} \cdot G \cdot D \cdot C}$ | $\dfrac{1}{N_{\text{global}}}$ |

当所有微批、DP rank 与 CP rank 的有效 token 数完全一致（$n_{d,c,k} \equiv n_0$）时，全局总数为 $N_{\text{global}} = D \cdot C \cdot G \cdot n_0$。两种模式的最终乘子相等：

$$
\frac{1}{n_0 \cdot G \cdot D \cdot C} = \frac{1}{N_{\text{global}}}
$$

只要任意两个微批或两个 CP rank 的有效 token 数不等，关闭 `calculate_per_token_loss` 就会给不同位置的 token 分配不同的分母 $n_{d,c,k} \cdot G \cdot D \cdot C$。开启 `calculate_per_token_loss` 则始终让全部有效 token 共享同一分母 $N_{\text{global}}$。

### 3.2 核心源码骨架核对

下面两段精简骨架摘自 `NVIDIA/Megatron-LM` 主干 `83f0d8652`，保留关键控制流与真实符号名。第一段对应 `losses.py` 与 `schedules.py` 的前向损失与微批调度：

```python title="megatron/training/losses.py & pipeline_parallel/schedules.py (骨架)"
def language_model_loss(loss_mask, output_tensor):
    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)
    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    report = {"lm loss": torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])}
    return loss, num_tokens, report


def forward_step_calc_loss(loss_func, output_tensor, config, num_microbatches, cp_group_size):
    outputs = loss_func(output_tensor)
    if len(outputs) == 3:
        output_tensor, num_tokens, loss_reduced = outputs
        if not config.calculate_per_token_loss:
            output_tensor /= torch.clamp(num_tokens, min=1)
            output_tensor /= num_microbatches
    else:  # 兼容 legacy 2 元组（已在回调内跨 CP 求出全序列均值）
        output_tensor, loss_reduced = outputs
        output_tensor *= cp_group_size
        output_tensor /= num_microbatches
    return output_tensor, num_tokens, loss_reduced
```

第二段对应 `distributed_data_parallel.py` 的梯度桶缩放配置与 `finalize_model_grads.py` 的步末全局归一：

```python title="megatron/core/distributed/distributed_data_parallel.py & finalize_model_grads.py (骨架)"
def compute_ddp_grad_scale(config, ddp_config, dp_cp_group, expt_dp_group):
    if config.calculate_per_token_loss:
        assert not ddp_config.average_in_collective
        return 1.0, 1.0
    if ddp_config.average_in_collective:
        return 1.0, expt_dp_group.size() / dp_cp_group.size()
    inv_dp_cp = 1.0 / dp_cp_group.size()
    return inv_dp_cp, inv_dp_cp


def finalize_per_token_scale(model, num_tokens, pp_group, dp_cp_group, pp_last_rank):
    if num_tokens is None:
        return
    # 仅末 PP Stage 持有有效计数，先跨 PP 广播再跨 dp_cp 累加全局 token 总数
    torch.distributed.broadcast(num_tokens, src=pp_last_rank, group=pp_group)
    torch.distributed.all_reduce(num_tokens, group=dp_cp_group)
    scaling = 1.0 / torch.clamp(num_tokens, min=1)
    for model_chunk in model:
        model_chunk.scale_gradients(scaling)
```

> [!WARNING] 开启 `--calculate-per-token-loss` 时的两项数值前提
> 在反向传播与 DDP `AllReduce(SUM)` 期间，梯度桶保存的是尚未除以 $N_{\text{global}}$ 的整步梯度总和。它的幅值比旧版高出数个数量级。如果使用 FP16 训练且关闭 FP32 梯度累积与归约，动态 Loss Scaling 会连续溢出。务必开启 `--accumulate-allreduce-grads-in-fp32`（即 `grad_reduce_in_fp32=True`）。
>
> 在自建训练循环或外部框架的非 PP 路径中，忘记注册 `config.finalize_model_grads_func` 会跳过 DP 梯度同步。详见 [Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查](/post/megatron-non-pp-grad-norm-dp-scaling-debug)。开启 `--calculate-per-token-loss` 时，它还会跳过 `1.0 / safe_num_tokens` 缩放，使单步梯度放大数万倍。启动前应断言该回调非空。

## 4. 两个高频并行边界：CP 乘子抵消与 MoE 辅助损失对齐

常规 DP 预训练较少触发缩放故障。高频错误集中在开启 **Context Parallelism** 或 **MoE 辅助负载均衡损失** 的交叉配置中。

![CP=2 梯度等价性数值验证与 MoE aux_loss 在两种模式下的并行缩放对齐](./assets/megatron-cp-and-auxloss-scaling.svg)

### 4.1 开启 CP 后的梯度等价性证明与新旧版本差异

设单条序列长度为 $N$，有效 token 掩码总数为 $M = \sum_{i=1}^N m_i$，每个有效 token 损失为 $\ell_i$。关闭 CP 时，单卡最小化全局平均损失 $\text{loss}_{\text{global}} = \frac{1}{M}\sum_{i=1}^N m_i \ell_i$。任意共享参数 $w$ 收到的真实梯度为：

$$
\nabla_w^{\text{no-CP}} = \frac{1}{M}\sum_{i=1}^{N} m_i \frac{\partial \ell_i}{\partial w}
$$

开启 $C$ 路 CP 后，序列划分为 $C$ 个互不相交的子集 $I_1, \dots, I_C$。DDP 在 `dp_cp` 通信域内执行平均归约，对 $C$ 张 CP 卡求均值，等效于乘以 $\frac{1}{C}$。

下面用具体数值验证两代接口。设 $M = 8, C = 2, D = 1, G = 1$。Rank 0 上 4 个 token 的梯度均为 $1.0$，局部和为 $4$。Rank 1 上 4 个 token 的梯度均为 $3.0$，局部和为 $12$。无 CP 真实梯度为 $\frac{4 + 12}{8} = 2.0$。

#### 旧版 2 元组接口：先跨 CP 求均值，再乘 $C$

前向先跨 `cp_group` 算出全序列平均损失 $\text{loss}_{\text{global}} = \frac{L_{\text{global}}}{M}$。`torch.distributed.all_reduce` 只在原地修改数值，不会跨卡反向传播梯度。每张 CP 卡的计算图只连接本卡子序列 $I_r$。

如果直接返回 `loss_global` 而漏乘 $C$，Rank 0 本地反传得到 $\frac{4}{8} = 0.5$，Rank 1 得到 $\frac{12}{8} = 1.5$。经 DDP 跨 `dp_cp` 求平均后，梯度变为 $\nabla w = \frac{0.5 + 1.5}{2} = 1.0$，比真值缩小了 $C = 2$ 倍。

改为返回 $\text{loss}_{\text{returned}} = \text{loss}_{\text{global}} \times C$ 后，Rank 0 本地反传得到 $2 \times \frac{4}{8} = 1.0$，Rank 1 得到 $2 \times \frac{12}{8} = 3.0$。经 DDP 跨 `dp_cp` 平均后：

$$
\frac{1}{C}\sum_{r=1}^{C}\left(C \cdot \frac{1}{M}\sum_{i \in I_r} m_i \frac{\partial \ell_i}{\partial w}\right) = \frac{1}{M}\sum_{i=1}^{N} m_i \frac{\partial \ell_i}{\partial w} = \frac{1.0 + 3.0}{2} = 2.0
$$

乘子 $C$ 与 DDP 的 $\frac{1}{C}$ 精确抵消，梯度与无 CP 时一致。日志上报的 `reporting_loss` 只用于监控，不参与 `.backward()`，绝不能乘 $C$。

#### 主干 3 元组接口：本地直接除 $m_r$ 的不均匀掩码边界

在 `3806ec275` 之后的主干 3 元组接口中，如果各 CP rank 的有效 token 数均匀（$m_0 = m_1 = 4 = M/C$），关闭 `calculate_per_token_loss` 时 `schedules.py` 执行 `output_tensor /= m_r`。Rank 0 得到 $\frac{4}{4} = 1.0$，Rank 1 得到 $\frac{12}{4} = 3.0$。DDP 除以 $2$ 后同样得到 $2.0$，不需要显式乘 $C$。

但如果掩码在 CP rank 间分布不均匀，该模式会出现偏差。设 Rank 0 只有 $m_0 = 1$ 个梯度为 $1.0$ 的 token，Rank 1 有 $m_1 = 7$ 个梯度均为 $3.0$ 的 token。此时真实均值应为 $\frac{1 + 21}{8} = 2.75$。关闭 `calculate_per_token_loss` 时，Rank 0 除以 $1$ 得 $1.0$，Rank 1 除以 $7$ 得 $3.0$。DDP 平均后只得到 $\frac{1.0 + 3.0}{2} = 2.00$，产生跨 CP rank 的加权偏移。

开启 `--calculate-per-token-loss` 后，Rank 0 贡献未除和 $1.0$ 和计数 $1$，Rank 1 贡献未除和 $21.0$ 和计数 $7$。DDP 执行纯 `SUM` 得到 $22.0$。`finalize_model_grads` 跨 `dp_cp` 归约出总计数 $1 + 7 = 8$ 并乘以 $\frac{1}{8}$，精确还原 $2.75$。

CP 切分下的 `logits` 显存优化与 Zigzag/Contiguous 因果移位边界，见 [Context Parallelism 与 Sequence Packing 下的 LogP 显存优化](/post/verl-cp-packing-logp-memory-opt)。大词表长序列后训练的分块损失反传设计，见 [RL ChunkLoss 设计与实现](/post/rl-chunkloss-design)。

### 4.2 MoE 辅助负载均衡损失的物理意义与缩放对齐

传统 MoE 采用 Switch Transformer 的负载均衡辅助损失。如需用无辅助损失动态偏置替代该项，见 [DeepSeek-V3 Auxiliary-Loss-Free 负载均衡](/post/deepseek-v3-auxiliary-loss-free-moe-balancing)。在 Megatron-Core `megatron/core/transformer/moe/moe_utils.py` 的 `switch_load_balancing_loss_func` 中，第 $r$ 张卡上的局部辅助损失定义为：

$$
\mathcal{L}_{\text{aux}, r} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_{i, r}, \qquad f_i = \frac{\text{tokens\_per\_expert}_i}{T_{\text{seq}} \cdot K}, \qquad P_{i, r} = \frac{1}{T_{\text{seq}}} \sum_{t \in B_r} p_{t, i}
$$

三项各自承担不同的物理作用。

第一项 $f_i$ 脱离计算图，表示负载均衡统计域内第 $i$ 个专家分得的路由份额。每个 token 选择 `topk` $= K$ 个专家，总路由次数为 $T_{\text{seq}} \cdot K$。反向传播时 $f_i$ 作为常数权重，负载越高的专家受到的梯度惩罚越重。

第二项乘以专家总数 $E$，防止辅助损失梯度随专家数增加而衰减。完全均衡时 $f_i = 1/E$，乘积 $E \cdot f_i$ 恒等于 $1$。路由概率 $p_{t,i}$ 的梯度量级因此不随 $E$ 改变。

第三项 $P_{i, r}$ 中的 $1 / T_{\text{seq}}$ 用于跨卡求和归一化。`router.py` 中的 `probs` 只覆盖本卡局部子集 $B_r$。对所有 `tp_cp` rank 求和后，$\sum_r P_{i, r} = \frac{1}{T_{\text{seq}}}\sum_{t} p_{t, i}$ 恰好等于整条序列的平均概率分布。

MoE 层的 `aux_loss` 在模型中间层产生，不经过末层 `loss_func`。Megatron 通过 `MoEAuxLossAutoScaler` 在反向传播时将辅助损失梯度直接注入路由激活。为了使路由器权重收到的 `aux_loss` 梯度与主损失保持稳定的相对比例，**其净并行缩放目标恒为 $\frac{1}{D \cdot G}$**，与 TP、CP 及序列长度无关。

#### `calculate_per_token_loss = False`（默认模式）

路由器权重标记为 `sequence_parallel=True`。各 TP rank 的局部梯度在步末由 `_allreduce_non_tensor_model_parallel_grads` 执行纯 `SUM`，恢复 TP 维度的 $\sum P_{i,r}$。跨 CP 维度则进入 DDP 的 `dp_cp_group` 归约，既执行 `SUM` 又额外乘以 $\frac{1}{D \cdot C}$。如果不做补偿，梯度会漏乘 $C$。

工程上有两种等价的对齐方案。第一种方案是将 `sequence_partition_group` 缩小为不含 CP 的 `tp_group`。此时单卡分母从 $T_{\text{seq}}$ 变为 $T_{\text{seq}} / C$，单卡梯度扩大 $C$ 倍，刚好抵消 DDP 的 $\frac{1}{C}$。其代价是负载均衡统计只覆盖单张 CP 卡的子序列。

第二种方案是 Megatron-LM 上游 PR `#2237` 采用的全序列方案。`router.py` 保持跨 `tp_cp_group` 统计 `tokens_per_expert` 与 $T_{\text{seq}}$。同时 `schedules.py` 将注入缩放改为 `MoEAuxLossAutoScaler.set_loss_scale(loss_scale * cp_size / num_microbatches)`。连乘得到 $\frac{C}{G} \times \frac{1}{D \cdot C} = \frac{1}{D \cdot G}$，既保留完整长序列的负载统计，又精确抵消 DDP 的 $\frac{1}{C}$。

#### `calculate_per_token_loss = True`（全局 Token 级归一模式）

在此模式下，`schedules.py` 将 `MoEAuxLossAutoScaler` 设为 `loss_scale`，既不除 $G$ 也不乘 $C$。DDP 缩放因子为 `1.0`。步末 `finalize_model_grads` 会将全模型所有参数（包含 MoE Router）的梯度统一乘以 $\frac{1}{N_{\text{global}}} = \frac{1}{D \cdot G \cdot T_{\text{seq}}}$。

`switch_load_balancing_loss_func` 内部已经对 $P_{i,r}$ 除过一次 $T_{\text{seq}}$。如果不做补偿，辅助损失梯度会被多除一遍 $T_{\text{seq}}$，缩小上千倍并失去均衡约束作用。

上游在 `87d9d2506` 的初次修复只乘了本地 token 数 `activation.shape[0]`，即 $T_{\text{local}}$。在 `TP > 1` 或 `CP > 1` 时，它仍少乘了 $\text{TP} \cdot C$ 倍。PR `#5047`（`9ef8a2a42`）将其修正为预乘整个归约域的有效 token 总数 $T_{\text{seq}} = T_{\text{local}} \cdot \text{TP} \cdot C$。在主干 `router.py` 中，该数值按 `aux_loss_scale_reduce_groups` 实时归约得到 `aux_loss_scale_num_tokens`，最终抵消为：

$$
T_{\text{seq}} \times \frac{1}{D \cdot G \cdot T_{\text{seq}}} = \frac{1}{D \cdot G}
$$

辅助损失梯度在任意 TP、CP、DP、MBS 与 Dynamic CP 配置下均与主损失保持一致的相对权重。

## 5. 一线训练核查清单

在自建训练脚本、接入外部 RL/SFT 框架或升级 Megatron-Core 版本时，按以下五步做单步数值核对，可提前拦截隐蔽的 Loss 缩放错误：

1. 固定同一批变长含 Mask 数据与 seed，对比 `(DP=1, CP=1, G=4)` 与 `(DP=2, CP=2, G=1)` 的单步全局 `grad_norm` 及首层参数梯度 L2 范数。开启 `--calculate-per-token-loss` 与 `--accumulate-allreduce-grads-in-fp32` 后，两组相对误差应在浮点舍入量级（通常 $< 10^{-4}$）。若相差 $2\times$ 或 $4\times$ 等整数倍，优先检查 `loss_func` 是否重复乘了 `cp_size`，或 DDP 是否漏设 `gradient_scaling_factor = 1.0`。
2. 核查自定义 `loss_func` 是否返回 3 元组 `(loss_sum, local_num_tokens, report_dict)`，确认内部不含额外的 `cp_group` 归约或 `* cp_size` 乘法。若沿用旧版 2 元组回调，确认 `schedules.py` 的 2 元组分支会补乘 `cp_group_size`。
3. 只要微批间或 CP rank 间存在有效 token 数差异（如 SFT、Packing 或 Masked CP），强制开启 `--calculate-per-token-loss` 并关闭 `--ddp-average-in-collective`。同时确认 `grad_reduce_in_fp32=True`，避免步末除分母前梯度桶溢出。
4. 构造仅开启 `aux_loss` 且主损失系数置 `0` 的单步单元测试。遍历 `TP`、`CP`、`MBS` 与 `calculate_per_token_loss` 组合，核对 MoE、MTP 或 DSA 辅助损失的路由器权重梯度是否不变。
5. 在非 PP 路径或二次封装 Megatron-Core 的训练入口中，启动前断言 `config.finalize_model_grads_func is not None`，防止步末梯度同步与 `1 / N_global` 缩放未经报错即被跳过。

## 参考文献

1. NVIDIA. **[NVIDIA/Megatron-LM Source Repository (main@83f0d8652)](https://github.com/NVIDIA/Megatron-LM/tree/83f0d8652fffd7785593d1db3fb5b126dbf01580)**. GitHub, 2026. — 本文核验 `losses.py`、`schedules.py`、`distributed_data_parallel.py`、`finalize_model_grads.py`、`moe_utils.py` 与 `router.py` 的上游源码基准。
2. NVIDIA/Megatron-LM Commits **[796ac33d1](https://github.com/NVIDIA/Megatron-LM/commit/796ac33d1)** & **[65a91fa02](https://github.com/NVIDIA/Megatron-LM/commit/65a91fa02)** (2023-10-14). — Context Parallelism 首次引入 `loss_func` 跨 CP 归约与乘以 `cp_size` 补偿的原始实现。
3. NVIDIA/Megatron-LM Commits **[adfa873d9](https://github.com/NVIDIA/Megatron-LM/commit/adfa873d9)** (2024-04-29), **[795b45cc0](https://github.com/NVIDIA/Megatron-LM/commit/795b45cc0)** (2024-05-10) & **[a4b31f223](https://github.com/NVIDIA/Megatron-LM/commit/a4b31f223)** (2024-06-04). — 引入 3 元组 `loss_func`、`--calculate-per-token-loss` 与 `--ddp-average-in-collective` 的关键提交。
4. NVIDIA/Megatron-LM Commits **[5946e24b3](https://github.com/NVIDIA/Megatron-LM/commit/5946e24b3)** (2025-03-08), **[87d9d2506](https://github.com/NVIDIA/Megatron-LM/commit/87d9d2506)** (2025-04-02), **[3806ec275](https://github.com/NVIDIA/Megatron-LM/commit/3806ec275)** (2025-04-30) & **[PR #2237](https://github.com/NVIDIA/Megatron-LM/pull/2237)** (2025-12-07). — 修复 `per_token_loss + CP` 重复乘 $C$、移除 `loss_func` 内跨卡通信及修复 CP/逐 token 下 MoE `aux_loss` 缩放。
5. NVIDIA/Megatron-LM Pull Requests **[#3159](https://github.com/NVIDIA/Megatron-LM/pull/3159)**, **[#5047](https://github.com/NVIDIA/Megatron-LM/pull/5047)**, **[#5798](https://github.com/NVIDIA/Megatron-LM/pull/5798)**, **[#8532](https://github.com/NVIDIA/Megatron-LM/pull/8532)** & **[#9052](https://github.com/NVIDIA/Megatron-LM/pull/9052)** (2026). — 2026 年主干对 MTP、`TP > 1` 下 MoE `aux_loss`/`z_loss`、序列级 `seq_aux_loss`、低精度 FP32 视图缩放及 FSDP 专家梯度缩放的精细加固。
6. William Fedus, Barret Zoph, Noam Shazeer. **[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)**. JMLR / arXiv:2101.03961, 2021. — 定义了 Megatron-Core `switch_load_balancing_loss_func` 沿用的经典 MoE 辅助负载均衡损失公式。
7. Zihan Qiu, Zeyu Huang, Bo Zheng, et al. **[Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873)**. arXiv:2501.11873, 2025. — 阐明了全局批次（Global-Batch）负载均衡损失与统计域选择对 MoE 专业化的影响，直接对应 Megatron-Core `global_aux_loss` 实现。
