---
title: "Megatron-LM Loss 计算与梯度缩放历次演进：三层乘子对账与并行等价推导"
subtitle: "从两微批变长手算偏差出发，沿上游提交脉络拆解 loss_func、流水线调度与 DDP 的五代演进，补齐 CP 乘子抵消与 MoE 辅助损失对齐边界"
date: "2026-12-22"
updated: "2026-12-22"
category: "craft-notes"
keywords: ["Megatron", "Context Parallelism", "梯度缩放", "MoE", "排障"]
summary: "在 Megatron-LM 中，token 损失的均值化操作直接决定每个 token 对参数梯度的权重，横跨 loss_func、流水线调度与 DDP 归约三层。本文结合 NVIDIA/Megatron-LM 从 2019 年至 2026 年主干的真实提交，梳理五代机制演进、三层乘子对账、CP 乘子抵消及 MoE 辅助损失的缩放防呆边界。"
featured: false
---

单卡训练中，计算一个 batch 的交叉熵损失通常只需要调用一次 `.mean()`。进入多维并行与梯度累积之后，同样一行均值计算却会拆散在 `loss_func`、流水线调度器（`schedules.py`）、数据并行梯度桶（`DistributedDataParallel`）以及步末收尾函数（`finalize_model_grads`）四个位置。任意一层的缩放因子多乘或漏除一项，模型不会报错，但有效学习率、变长样本权重或辅助损失强度会悄然偏移。

本文先用一个小数字手算例说明为什么旧版微批平均会在变长场景下扭曲梯度，再基于 `NVIDIA/Megatron-LM` 真实提交历史（核验至 `main` 提交 `83f0d8652`，2026-12-21）梳理五代 Loss 与梯度缩放机制的演进脉络，随后逐层列出 `calculate_per_token_loss` 关闭与开启时的乘子账本，最后拆解 Context Parallelism（CP）乘子抵消与 MoE 辅助损失（`aux_loss`）这两类常见隐蔽故障，并给出一线核查清单。

## 1. 为什么分布式训练的 Loss 不能只靠 `.mean()`

### 1.1 Sample-Level 与 Token-Level 的梯度权重差异

在单进程无并行场景下，拿到批次内每个有效 token 的交叉熵损失 $\ell_i$ 与掩码 $m_i \in \{0, 1\}$ 后，通常有两种汇总口径：

- **Sample-Level（样本级平均）**：先在每条样本内对有效 token 求均值，再对批次内所有样本求均值。短样本里的单个 token 权重高于长样本。
- **Token-Level（全局 Token 级平均）**：把批次内所有有效 token 的损失求和，再除以有效 token 总数。每个有效 token 对参数更新贡献相等的权重。

反向传播只关心损失对参数的偏导数，标量损失的数值本身不直接参与优化器更新。因此，无论前端怎么组织除法，Loss 汇总的物理作用就是给每个 token 的梯度 $\mathbf{g}_i = \nabla_w \ell_i$ 分配缩放系数。

当训练引入梯度累积步数 $G$（`num_microbatches`）、数据并行度 $D$（`dp_size`）与上下文并行度 $C$（`cp_size`）后，完整梯度更新必须跨三层协作完成：

1. **损失函数层（`loss_func`）**：计算局部交叉熵与有效 token 计数，并准备日志统计量。
2. **调度器层（`schedules.py`）**：串联 $G$ 个 micro-batch 的前反向累积，并决定在微批内缩放还是延后到步末统一缩放。
3. **分布式同步层（`DDP` 与 `finalize_model_grads`）**：跨 `dp_cp` 通信域归约梯度桶，并在开启全局逐 token 归一时统一乘以全局有效 token 总数的倒数。

### 1.2 两微批变长手算例：短微批梯度为何被放大 5 倍

假设单卡运行（$D = 1, C = 1$），梯度累积 $G = 2$ 个 micro-batch，在 SFT 回复掩码或变长打包（Sequence Packing）的尾块中，两个微批的有效 token 数悬殊：

- **微批 1（MB1）**：仅 $n_1 = 2$ 个有效 token，损失为 $[2.0, 4.0]$，局部和为 $6.0$，微批均值为 $3.0$。
- **微批 2（MB2）**：有 $n_2 = 10$ 个有效 token，每个损失均为 $1.2$，局部和为 $12.0$，微批均值为 $1.2$。

整个全局 batch 共有 $N_{\text{global}} = 2 + 10 = 12$ 个有效 token，真实逐 token 平均损失为：

$$
\mathcal{L}_{\text{token}} = \frac{6.0 + 12.0}{2 + 10} = 1.50
$$

对比两种梯度累积实现：

1. **旧版微批平均（`calculate_per_token_loss = False`）**：每个微批先各自除以本地有效 token 数，再由调度器除以 $G = 2$。
   - MB1 内每个 token 获得的梯度权重为 $\frac{1}{n_1} \times \frac{1}{G} = \frac{1}{2} \times \frac{1}{2} = \frac{1}{4} = 0.25$。
   - MB2 内每个 token 获得的梯度权重为 $\frac{1}{n_2} \times \frac{1}{G} = \frac{1}{10} \times \frac{1}{2} = \frac{1}{20} = 0.05$。
   - 此时等效损失变成 $\frac{3.0 + 1.2}{2} = 2.10$（相对真值 $1.50$ 偏移 $+40\%$），**MB1 中单个 token 的梯度权重是 MB2 的 $5\times$**。
2. **全局 Token 级归一（`calculate_per_token_loss = True`）**：两个微批都不做局部除法，直接把原始损失和 $6.0$ 与 $12.0$ 送入反向传播累加梯度，步末统一乘以 $\frac{1}{2 + 10} = \frac{1}{12} \approx 0.0833$。两个微批内所有 12 个有效 token 权重严格相等。

![变长两微批场景下旧版微批平均与全局 Token 级归一的单 Token 梯度权重数值对照](./assets/megatron-sample-vs-token-loss-bias.svg)

在早期全满长定长预训练里，每个微批的有效 token 数恒等于 `micro_batch_size * seq_length`，所以 $\frac{1}{n_k \cdot G} = \frac{1}{N_{\text{global}}}$ 巧合成立。一旦进入 SFT 掩码训练、Padding 对齐或变长 Packing，各微批有效 token 数不再相等，旧版微批平均就会持续放大短微批的梯度噪声。

## 2. Megatron-LM Loss 与梯度缩放的五代演进

追踪 `NVIDIA/Megatron-LM` 上游仓库中 `pretrain_gpt.py`、`megatron/training/losses.py`、`megatron/core/pipeline_parallel/schedules.py`、`megatron/core/distributed/distributed_data_parallel.py`、`megatron/core/distributed/finalize_model_grads.py` 与 `megatron/core/transformer/moe/router.py` 的提交记录，Loss 计算与梯度缩放一共经历了五次结构性演进。

![NVIDIA/Megatron-LM 从 2019 年至 2026 年主干的 Loss 计算与梯度缩放五代演进时间线](./assets/megatron-loss-evolution-timeline.svg)

| 演进阶段 | 时间与核验锚点 | 触发动因 | 接口与三层缩放变化 |
| :--- | :--- | :--- | :--- |
| **第一代：经典微批平均** | 2019–2023.10 | 定长预训练下最简实现 | `loss_func` 返 2 元组微批均值；`schedules` 除 $G$；DDP 除 $D$ |
| **第二代：CP 域与乘子补偿** | 2023.10（`4c0daab17`、`796ac33d1`、`65a91fa02`） | 长序列引入 Context Parallelism，DDP 归约域扩至 `dp_cp` | `loss_func` 先跨 `cp_group` 求全序列均值再乘 $C$；日志标量不乘 $C$ |
| **第三代：全局 Token 级归一** | 2024.04–06（`adfa873d9`、`795b45cc0`、`a4b31f223`） | 修复变长/掩码样本梯度权重失衡，兼顾 BF16 规约精度 | 升级 3 元组返回值，新增 `--calculate-per-token-loss` 与 `--ddp-average-in-collective` |
| **第四代：去通信化与交叉修复** | 2025.03–12（`5946e24b3`、`87d9d2506`、`3806ec275`、`1aef9f8ef`、PR `#2237`） | 暴露 `per_token_loss + CP` 错乘 $C$、每微批同步开销及 MoE `aux_loss` 失配 | 移除 `loss_func` 内 CP/DP `AllReduce`；步末跨 `dp_cp` 归约 `num_tokens` 与日志；补齐 MoE 缩放 |
| **第五代：2026 主干精细化加固** | 2026.02–12（PR `#3159`、`#5047`、`#5798`、`#8532`、`#9052`、`main@83f0d8652`） | MTP/DSA/Dynamic CP/FSDP 扩展与低精度数值边界暴露 | 抽离 `losses.py` 并接入 `rerun`；修复 `TP > 1` 下 `aux_loss` 与 0-D 缩放张量低精度截断 |

### 2.1 第一代与第二代：从定长微批平均到 CP 乘子补偿（2019–2023.10）

在 2023 年 10 月之前，`pretrain_gpt.py` 的 `loss_func` 只有几行：计算局部有效交叉熵均值 `loss = sum(losses * loss_mask) / loss_mask.sum()`，返回 2 元组 `(loss, {'lm loss': averaged_loss[0]})`。随后 `schedules.py` 对返回值除以 `num_microbatches`，DDP 在归约前乘以 `1.0 / dp_size`。

2023 年 10 月，上游合并了 Context Parallelism（`4c0daab17`，2023-10-05）并在 `796ac33d1`（2023-10-14）为 `pretrain_gpt.py` 补齐序列切分与 CP 损失函数。由于一条长序列被拆到 $C$ 张 CP 卡上，各卡参数副本完全相同，Megatron 将 DDP 梯度归约域从 `dp_group` 扩展为 `dp_cp_group`，DDP 的默认缩放系数随之变为 $1 / (D \cdot C)$。

如果 `loss_func` 在跨 `cp_group` 规约求出全序列平均损失 `loss_global` 后直接返回，反向经 `dp_cp_group` 再除以 $C$ 就会让梯度凭空缩小 $C$ 倍。因此 `796ac33d1` 将返回值改为 `return loss * args.context_parallel_size, {'lm loss': averaged_loss[0]}`：反向标量乘以 $C$ 抵消 DDP 的 $1/C$，日志上报的 `averaged_loss` 则保持原值。紧随其后的提交 `65a91fa02`（同日）还修了一个隐蔽细节——把打包损失和与 token 数的 `torch.tensor([...])` 改为 `torch.cat([sum.view(1), cnt.view(1)])`，防止 `torch.tensor` 构造新叶子张量而意外断开 autograd 计算图。

### 2.2 第三代：引入 `--calculate-per-token-loss` 与集合内平均（2024.04–06）

2024 年 4 月 29 日，上游通过 `adfa873d9`（*Fix Cross Entropy Loss Averaging*）重构了 Loss 契约：

- `loss_func` 改为返回 3 元组 `(loss_sum, num_tokens, reporting_dict)`，不再在 `loss_func` 内部做除法；
- `finalize_model_grads` 新增 `num_tokens` 参数，在步末跨 PP 广播并统一执行 `model_chunk.scale_gradients(1.0 / num_tokens)`。

两周后，`795b45cc0`（2024-05-10，*Put Per-Token-Cross-Entropy calculation behind an argument*）把该行为收敛到可选开关 `--calculate-per-token-loss` 下（默认 `False` 以兼容存量预训练），同时在 `schedules.py` 中用 `len(outputs) == 3` 与 `len(outputs) == 2` 兼容新旧两代 `loss_func` 签名。

同年 6 月 4 日，`a4b31f223` 新增 `--ddp-average-in-collective`。当关闭 `calculate_per_token_loss` 且使用 BF16/FP16 梯度桶时，先乘以 $1/(D \cdot C)$ 再求和容易在超大 DP 规模下发生低精度下溢；开启该选项后，Megatron 把除法推给 NCCL 的 `ReduceOp.AVG` 集合原语，非专家参数桶的预缩放因子设为 `1.0`，而 MoE 专家参数因为只在 `expt_dp_group`（大小为 $E_{\text{dp}} = D \cdot C / \text{EP}$）内做 `AVG`，则预乘 `edp_size / dp_cp_size` 以保持全局缩放因子同样等于 $1 / (D \cdot C)$。

### 2.3 第四代：交叉 Bug 暴露与取消 `loss_func` 跨卡通信（2025.03–12）

新开关与 CP、MoE 叠加后，2025 年陆续暴露出三类典型的多特性交叉缺陷，并推动了一次关键的架构瘦身：

1. **`per_token_loss + CP` 重复乘 $C$（`5946e24b3`，2025-03-08）**：旧版 `pretrain_gpt.py` 无条件返回 `loss[0] * args.context_parallel_size`。开启 `--calculate-per-token-loss` 后，DDP 已把缩放因子改为 `1.0`（不再除 $C$），但 `loss_func` 仍在乘 $C$，导致梯度被多放大 $C$ 倍。该提交将 `* cp_size` 移出 `loss_func`，只放入 `schedules.py` 的 `not config.calculate_per_token_loss` 分支（并把 `loss[0]` 改成 `loss[0].clone()` 以满足 `deallocate_output_tensor` 对 `._base is None` 的断言），同时在 DDP 初始化处增加断言，禁止 `calculate_per_token_loss=True` 与 `average_in_collective=True` 同时开启。
2. **移除 `loss_func` 内部全部跨卡通信（`3806ec275`，2025-04-30）**：在高频梯度累积循环里，每个 micro-batch 都在 `loss_func` 中执行 `cp_group` 和 `dp_group` 两次小张量 `AllReduce`，既拖慢步时，又让缩放语义耦合在用户回调中。`3806ec275` 彻底删掉了 `loss_func` 内的所有通信，每个 rank 只返回本地分片的损失和 `loss_r` 与本地有效 token 数 `num_tokens_r`：
   - 当 `calculate_per_token_loss=False` 时，`schedules.py` 直接执行 `output_tensor /= num_tokens`（不再乘 `cp_size`！因为本地分片只有 $M/C$ 个 token，除以本地有效数已经隐含了 $\times C$ 倍率，后文第 4 节会给出定量验证）；
   - 当 `calculate_per_token_loss=True` 时，`finalize_model_grads` 将 `num_tokens` 的归约域从 `dp_group` 改为 `dp_cp_group`，步末一次规约出全局有效 token 总数；
   - 日志上报的 `reporting_loss` 则推迟到 `train_step` 末尾，跨 `dp_cp_group` 一次性归约。
   - 随后 `1aef9f8ef`（2025-09-09）在 `schedules.py` 中将 `output_tensor /= num_tokens` 改为 `output_tensor /= torch.clamp(num_tokens, min=1)`，防止某些微批全被 Mask 时除零产出 `NaN`。
3. **MoE `aux_loss` 的两轮缩放修复**：`87d9d2506`（2025-04-02）修复了开启 `--calculate-per-token-loss` 后 `aux_loss` 梯度被 `finalize_model_grads` 多除一遍 token 数的问题；PR `#2237`（`f6e0d425a`，2025-12-07）则修复了关闭 `calculate_per_token_loss` 且开启 CP 时 `MoEAuxLossAutoScaler` 漏乘 `cp_size` 的问题。

### 2.4 第五代：2026 主干的精细化与低精度加固（`main@83f0d8652`）

检视 2026 年 12 月的最新 `NVIDIA/Megatron-LM` 主干（commit `83f0d8652`，2026-12-21），这套体系已经扩展到多头预测、动态上下文并行与低精度梯度桶：

- **Loss 入口独立化与 Rerun 校验**：`pretrain_gpt.py` 不再内联定义 `loss_func`，统一调用 `megatron/training/losses.py` 中的 `language_model_loss`（纯本地张量运算，零通信），外层经 `_checked_loss` 接入 `rerun_state_machine` 的 NaN / Inf / Spiky Loss 检查。
- **MoE、MTP 与 DSA 辅助损失全面对齐**：PR `#3159`（`a22c40e8d`，2026-02-18）与 PR `#7498`（`1a82f514b`，2026-11-16）对齐了 MTP 在 `per_token_loss` 与 CP 下的归一化（PR `#3459` 另提供独立的 `mtp_grad_scale_func`）；PR `#5047`（`9ef8a2a42`，2026-06-03）修补了 `TP > 1` 序列并行下 MoE `aux_loss` / `z_loss` 预乘因子漏掉 `tp_cp_group.size()` 的缺陷；PR `#5798`（`e3fe5508c`，2026-07-17）消除了序列级 `seq_aux_loss` 随 MBS 变化的 `1/MBS` 偏差；针对 Dynamic CP，当前主干改为按实际 `aux_loss_scale_reduce_groups` 实时归约有效 token 数，避免静态乘 `group_size` 失效。
- **CUDA Graph 兼容与低精度数值安全**：`finalize_model_grads.py` 用 `safe_num_tokens = torch.clamp(num_tokens, min=1)` 替代了会触发 Host-Device 同步的 `if num_tokens > 0:` 分支；PR `#8532`（`53015a0d7`，2026-10-28）修复了 0-D 缩放张量 `1.0 / safe_num_tokens` 乘入 FP16/BF16 梯度桶时因 PyTorch 不提升 0-D 标量精度而导致的下溢归零问题（改用单元素视图保持 FP32 乘法）；PR `#9052`（`66197eddf`，2026-11-13）则补齐了 Megatron-FSDP 在 `average_in_collective=True` 下专家参数残余 `edp_size / dp_cp_size` 缩放系数，且 `finalize_model_grads.py` 已兼容 Megatron-FSDP v2 与 Generalized Tensor Parallelism（`dp_cp_gtp_remat`）。

## 3. 三层乘子对账：`calculate_per_token_loss` 关闭与开启对比

把最新主干（`83f0d8652`）的完整前反向路径展开，能清晰看到 `calculate_per_token_loss=False` 与 `True` 如何在四个环节接力完成缩放。

![Megatron-LM 在 calculate_per_token_loss 关闭与开启两种模式下的三层乘子端到端对照](./assets/megatron-three-layer-loss-scaling.svg)

### 3.1 逐层乘子总账

设数据并行度为 $D$、上下文并行度为 $C$、梯度累积微批数为 $G$。记第 $(d, c)$ 号 `dp_cp` rank 在第 $k$ 个 micro-batch 上的本地有效 token 数为 $n_{d,c,k}$，其上全部有效 token 的损失之和为 $L_{d,c,k} = \sum_{i \in I_{d,c,k}} \ell_i$。全步全局有效 token 总数为：

$$
N_{\text{global}} = \sum_{d=1}^{D} \sum_{c=1}^{C} \sum_{k=1}^{G} n_{d,c,k}
$$

将四个环节的乘子逐列对齐如下（以主干 3 元组 `language_model_loss` 为准）：

| 执行环节 | 源码位置（`main@83f0d8652`） | `calculate_per_token_loss = False` | `calculate_per_token_loss = True` |
| :--- | :--- | :---: | :---: |
| **Layer 1：`loss_func`** | `megatron/training/losses.py` | 返本地和 $(L_r, n_r)$，乘子 $= 1$ | 返本地和 $(L_r, n_r)$，乘子 $= 1$ |
| **Layer 2：`forward_step_calc_loss`** | `megatron/core/pipeline_parallel/schedules.py` | 乘 $\dfrac{1}{\max(n_r, 1) \cdot G}$ | 乘 $1$；跨 $G$ 个微批累加 `total_num_tokens` |
| **Layer 3：DDP 梯度桶归约** | `megatron/core/distributed/distributed_data_parallel.py` | `dp_cp` 规约并乘 $\dfrac{1}{D \cdot C}$（或 `AVG`） | 置 `gradient_scaling_factor = 1.0`（纯 `SUM`，禁 `AVG`） |
| **Layer 4：`finalize_model_grads`** | `megatron/core/distributed/finalize_model_grads.py` | `num_tokens=None`，跳过缩放 | PP 广播 + `dp_cp` 规约 $N_{\text{global}}$，统一乘 $\dfrac{1}{\max(N_{\text{global}}, 1)}$ |
| **单 Token 最终梯度乘子** | 端到端连乘 | $\dfrac{1}{n_{d,c,k} \cdot G \cdot D \cdot C}$ | $\dfrac{1}{N_{\text{global}}}$ |

对账结果一目了然：

- **当所有微批、所有 DP 与 CP rank 的有效 token 数完全一致**（$n_{d,c,k} \equiv n_0$）时，$N_{\text{global}} = D \cdot C \cdot G \cdot n_0$，两种模式的最终乘子严格相等：
  $$\frac{1}{n_0 \cdot G \cdot D \cdot C} = \frac{1}{N_{\text{global}}}$$
- **只要任意两个微批或两个 CP rank 的有效 token 数不同**，关闭 `calculate_per_token_loss` 就会令不同位置的 token 拿到不同的分母 $n_{d,c,k} \cdot G \cdot D \cdot C$，而开启 `calculate_per_token_loss` 始终保证所有有效 token 共享唯一分母 $N_{\text{global}}$。

### 3.2 核心源码骨架核对

以下两段精简骨架摘自 `NVIDIA/Megatron-LM` 主干 `83f0d8652`，保留关键控制流与真实符号名。第一段对应 `losses.py` 与 `schedules.py` 的前向与微批调度：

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
> 1. **未除分母前的梯度幅值偏大**：反向传播与 DDP `AllReduce(SUM)` 期间，梯度桶内累积的是整步全局 token 的梯度总和（未除以 $N_{\text{global}}$），幅值比旧版高出数个数量级。若在 FP16 下关闭 FP32 梯度累积与归约，极易触发动态 Loss Scaling 连续溢出；工程上应配合 `--accumulate-allreduce-grads-in-fp32`（即 `grad_reduce_in_fp32=True`）。
> 2. **步末 `finalize_model_grads_func` 不可遗漏**：如果自建训练循环或外部框架在非 PP 路径中忘记注册 `config.finalize_model_grads_func`，不仅会跳过 DP 梯度同步（详见 [Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查](/post/megatron-non-pp-grad-norm-dp-scaling-debug)），开启 `--calculate-per-token-loss` 时还会同时跳过 `1.0 / safe_num_tokens` 缩放，导致单步梯度直接放大数万倍。

## 4. 两个高频隐蔽坑：CP 乘子抵消与 MoE 辅助损失对齐

理解了主干三层对账之后，实战中最容易写错的通常不在常规 DP 预训练，而在开启 **Context Parallelism** 或 **MoE 辅助负载均衡损失** 的交叉组合。

![CP=2 梯度等价性数值验证与 MoE aux_loss 在两种模式下的并行缩放对齐](./assets/megatron-cp-and-auxloss-scaling.svg)

### 4.1 开启 CP 后的梯度等价性证明与新旧版本差异

设单条序列包含 $N$ 个位置，有效 token 掩码总数为 $M = \sum_{i=1}^N m_i$，每个有效 token 损失为 $\ell_i$。不开启 CP 时，单卡最小化全局平均损失 $\text{loss}_{\text{global}} = \frac{1}{M}\sum_{i=1}^N m_i \ell_i$，任意共享参数 $w$ 收到的真实梯度为：

$$
\nabla_w^{\text{no-CP}} = \frac{1}{M}\sum_{i=1}^{N} m_i \frac{\partial \ell_i}{\partial w}
$$

开启 $C$ 路 CP 后，序列被划分为 $C$ 个互不相交的子集 $I_1, \dots, I_C$，DDP 在 `dp_cp` 通信域内执行平均规约（对 $C$ 个 CP rank 求平均，即乘以 $\frac{1}{C}$）。下面用具体数值（$M = 8, C = 2, D = 1, G = 1$；Rank 0 上 4 个 token 梯度均为 $1.0$、和为 $4$，Rank 1 上 4 个 token 梯度均为 $3.0$、和为 $12$，无 CP 真值为 $\frac{4 + 12}{8} = 2.0$）对照两种实现：

1. **旧版接口与 legacy 2 元组（先跨 CP 规约全序列均值，再乘 $C$）**：
   - 在前向先跨 `cp_group` 算出全序列平均损失 $\text{loss}_{\text{global}} = \frac{L_{\text{global}}}{M}$。注意前向 `torch.distributed.all_reduce` 原地修改数值而不跨卡反传梯度，每张 CP 卡的本地计算图只连接本卡子序列 $I_r$。
   - **如果直接返回 `loss_global`（漏乘 $C$）**：Rank 0 本地反传得到 $\frac{4}{8} = 0.5$，Rank 1 得到 $\frac{12}{8} = 1.5$；经 DDP 跨 `dp_cp` 平均后 $\nabla w = \frac{0.5 + 1.5}{2} = 1.0$，梯度被错误缩小了 $C = 2$ 倍。
   - **返回 $\text{loss}_{\text{returned}} = \text{loss}_{\text{global}} \times C$**：Rank 0 本地反传得到 $2 \times \frac{4}{8} = 1.0$，Rank 1 得到 $2 \times \frac{12}{8} = 3.0$；经 DDP 跨 `dp_cp` 平均后：
     $$\frac{1}{C}\sum_{r=1}^{C}\left(C \cdot \frac{1}{M}\sum_{i \in I_r} m_i \frac{\partial \ell_i}{\partial w}\right) = \frac{1}{M}\sum_{i=1}^{N} m_i \frac{\partial \ell_i}{\partial w} = \frac{1.0 + 3.0}{2} = 2.0$$
     乘子 $C$ 与 DDP 的 $\frac{1}{C}$ 精确抵消，与无 CP 梯度完全一致。同时，日志上报的 `reporting_loss` 只用于监控，不参与 `.backward()`，因此绝不能乘 $C$。
2. **主干 3 元组接口（`3806ec275` 之后，本地直接除 $m_r$）的隐蔽边界**：
   - 当各 CP rank 有效 token 数均匀（$m_0 = m_1 = 4 = M/C$）时，关闭 `calculate_per_token_loss` 后 `schedules.py` 直接执行 `output_tensor /= m_r`，Rank 0 得 $\frac{4}{4} = 1.0$、Rank 1 得 $\frac{12}{4} = 3.0$，经 DDP 除 $2$ 后同样等于 $2.0$，无需显式乘 $C$。
   - **但如果序列内掩码分布跨 CP rank 不均匀**（例如 $m_0 = 1$ 个 token 梯度为 $1.0$，$m_1 = 7$ 个 token 梯度均为 $3.0$，真实均值为 $\frac{1 + 21}{8} = 2.75$）：关闭 `calculate_per_token_loss` 时，Rank 0 除以 $1$ 得 $1.0$、Rank 1 除以 $7$ 得 $3.0$，DDP 平均给出 $\frac{1.0 + 3.0}{2} = 2.00$，产生 **CP rank 间隐蔽加权偏差**！
   - 开启 `--calculate-per-token-loss` 后，Rank 0 贡献未除和 $1.0$（计数 $1$），Rank 1 贡献未除和 $21.0$（计数 $7$），DDP 做纯 `SUM` 得 $22.0$，`finalize_model_grads` 跨 `dp_cp` 规约出总计数 $1 + 7 = 8$ 并乘以 $\frac{1}{8}$，精确还原 $2.75$。

关于 CP 切分下 `logits` 显存优化与 Zigzag / Contiguous 因果移位边界，可另见 [Context Parallelism 与 Sequence Packing 下的 LogP 显存优化](/post/verl-cp-packing-logp-memory-opt)；大词表长序列后训练的分块损失反传设计可参考 [RL ChunkLoss 设计与实现](/post/rl-chunkloss-design)。

### 4.2 MoE 辅助负载均衡损失的物理意义与缩放对齐

传统 MoE 采用 Switch Transformer 的负载均衡辅助损失（关于通过无辅助损失动态偏置替代该项的设计，见 [DeepSeek-V3 Auxiliary-Loss-Free 负载均衡](/post/deepseek-v3-auxiliary-loss-free-moe-balancing)）。在 Megatron-Core（`megatron/core/transformer/moe/moe_utils.py`）的 `switch_load_balancing_loss_func` 中，第 $r$ 张卡上的局部辅助损失定义为：

$$
\mathcal{L}_{\text{aux}, r} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_{i, r}, \qquad f_i = \frac{\text{tokens\_per\_expert}_i}{T_{\text{seq}} \cdot K}, \qquad P_{i, r} = \frac{1}{T_{\text{seq}}} \sum_{t \in B_r} p_{t, i}
$$

拆解其中三项的物理角色：

- **$f_i$（脱离计算图）**：负载均衡统计域内第 $i$ 个专家实际分得的路由份额（因每个 token 选 `topk` $= K$ 个专家，总路由次数为 $T_{\text{seq}} \cdot K$）。该项不可微，反向时视作常数权重，负载越高的专家对应的梯度惩罚越重。
- **乘以专家总数 $E$**：防止辅助损失梯度随专家数量增加而衰减。在完全均衡时 $f_i = 1/E$，乘积 $E \cdot f_i$ 恒等于 $1$，使得路由概率 $p_{t,i}$ 收到的梯度量级不随 $E$ 变化。
- **$P_{i, r}$ 中的 $1 / T_{\text{seq}}$**：在 `router.py` 计算辅助损失时，由于 `probs` 是本卡局部子集 $B_r$ 的路由概率，对所有 `tp_cp` rank 求和后 $\sum_r P_{i, r} = \frac{1}{T_{\text{seq}}}\sum_{t} p_{t, i}$ 恰好构成整条序列的平均概率分布。

因为 MoE 层的 `aux_loss` 在模型中间层就地产生，并不经过末层 `loss_func`，Megatron 通过 `MoEAuxLossAutoScaler` 在反向传播时把辅助损失梯度直接注入路由激活。为了保证最终作用于路由器权重的 `aux_loss` 梯度与主损失保持稳定的相对比例，**其净并行缩放目标恒为 $\frac{1}{D \cdot G}$**（与 TP、CP 及序列长度无关）。下面对照两种模式下的防呆逻辑：

1. **`calculate_per_token_loss = False`（默认模式）**：
   - **为什么容易漏掉 $C$**：路由器权重标记为 `sequence_parallel=True`，各 TP rank 持有的局部梯度在步末由 `_allreduce_non_tensor_model_parallel_grads` 执行纯 `SUM`（恢复 TP 维度的 $\sum P_{i,r}$）；而跨 CP 维度则落入 DDP 的 `dp_cp_group` 归约，既做了 `SUM` 又多乘了一次 $\frac{1}{D \cdot C}$！
   - **两种等价的对齐方式**：
     - **方式一（缩小统计域至 `tp_group`，不跨 CP）**：如果把辅助损失的 `sequence_partition_group` 设为不含 CP 的 `tp_group`，则单卡公式里的分母从 $T_{\text{seq}}$ 变成 $T_{\text{seq}} / C$，单卡梯度天然放大 $C$ 倍，刚好与 DDP 的 $\frac{1}{C}$ 抵消。不过此时负载均衡统计只在单张 CP 卡的子序列内进行。
     - **方式二（Megatron-LM 上游 PR `#2237` 方案，统计域保持 `tp_cp_group`）**：为了在完整长序列上统计真实的专家负载，`router.py` 跨 `tp_cp_group` 统计 `tokens_per_expert` 与 $T_{\text{seq}}$，同时 `schedules.py` 将注入缩放改为 `MoEAuxLossAutoScaler.set_loss_scale(loss_scale * cp_size / num_microbatches)`。于是 $\frac{C}{G} \times \frac{1}{D \cdot C} = \frac{1}{D \cdot G}$，既保留全序列负载统计，又精确抵消 DDP 的 $\frac{1}{C}$。
2. **`calculate_per_token_loss = True`（全局 Token 级归一模式）**：
   - 此时 `schedules.py` 将 `MoEAuxLossAutoScaler` 设为 `loss_scale`（不再除 $G$、也不乘 $C$），DDP 缩放因子为 `1.0`，而 `finalize_model_grads` 会把全模型所有参数（包括 MoE Router！）的梯度统一乘以 $\frac{1}{N_{\text{global}}} = \frac{1}{D \cdot G \cdot T_{\text{seq}}}$。
   - 由于 `switch_load_balancing_loss_func` 内部已经对 $P_{i,r}$ 除过一次 $T_{\text{seq}}$，如果不做补偿，辅助损失梯度会被多除一遍 $T_{\text{seq}}$（缩小上千倍，负载均衡形同虚设）。
   - 上游在 `87d9d2506` 初次修复时只乘了本地 token 数 `activation.shape[0]`（即 $T_{\text{local}}$），导致 `TP > 1` 或 `CP > 1` 时仍少乘了 $\text{TP} \cdot C$ 倍；PR `#5047`（`9ef8a2a42`）进一步修正为预乘整个归约域的有效 token 总数 $T_{\text{seq}} = T_{\text{local}} \cdot \text{TP} \cdot C$（在当前主干 `router.py` 中对应按 `aux_loss_scale_reduce_groups` 实时归约得到的 `aux_loss_scale_num_tokens`）。由此可得：
     $$T_{\text{seq}} \times \frac{1}{D \cdot G \cdot T_{\text{seq}}} = \frac{1}{D \cdot G}$$
     辅助损失梯度在任意 TP、CP、DP、MBS 与 Dynamic CP 配置下均与主损失保持严格一致的相对权重。

## 5. 一线训练核查清单

在自建训练脚本、接入外部 RL/SFT 框架或升级 Megatron-Core 版本时，按以下五步做一次单步数值对账，可以提前拦截绝大多数隐蔽的 Loss 缩放故障：

1. **单步固定 GBS 等价性回归**：固定同一批变长含 Mask 数据与随机种子，对比 `(DP=1, CP=1, G=4)` 与 `(DP=2, CP=2, G=1)` 两组的单步全局 `grad_norm` 与首层参数梯度 L2 范数。在开启 `--calculate-per-token-loss` 与 `--accumulate-allreduce-grads-in-fp32` 后，两组相对误差应在浮点累加舍入量级（通常 $< 10^{-4}$）；若相差整数倍（如 $2\times$、$4\times$），优先排查 `loss_func` 是否重复乘了 `cp_size` 或 DDP 是否漏设 `gradient_scaling_factor = 1.0`。
2. **核查 `loss_func` 返回签名与通信边界**：确认自定义 `loss_func` 返回 3 元组 `(loss_sum, local_num_tokens, report_dict)` 且内部不含额外的 `cp_group` 归约或 `* cp_size` 乘法（若沿用旧版 2 元组回调，则确认 `schedules.py` 的 2 元组分支会补乘 `cp_group_size`）。
3. **SFT / Packing / Masked CP 强制开启 `--calculate-per-token-loss`**：只要微批间或 CP rank 间存在有效 token 数差异，就应开启 `--calculate-per-token-loss` 并关闭 `--ddp-average-in-collective`，同时确认 `grad_reduce_in_fp32=True` 避免步末除分母前梯度桶溢出。
4. **单独校验辅助损失（MoE / MTP / DSA）梯度量级**：构造仅开启 `aux_loss`（主损失系数置 `0`）的 1 步单元测试，改变 `TP`、`CP`、`MBS` 与 `calculate_per_token_loss` 开关，检查 Router 权重梯度是否保持不变。
5. **核对 `finalize_model_grads_func` 注入**：在非 PP 或二次封装 Megatron-Core 的场景下，训练启动前打印断言 `config.finalize_model_grads_func is not None`，防止步末梯度同步与 `1 / N_global` 缩放被静默跳过。

## 参考文献

1. NVIDIA. **[NVIDIA/Megatron-LM Source Repository (main@83f0d8652)](https://github.com/NVIDIA/Megatron-LM/tree/83f0d8652fffd7785593d1db3fb5b126dbf01580)**. GitHub, 2026. — 本文核验 `losses.py`、`schedules.py`、`distributed_data_parallel.py`、`finalize_model_grads.py`、`moe_utils.py` 与 `router.py` 的上游源码基准。
2. NVIDIA/Megatron-LM Commits **[796ac33d1](https://github.com/NVIDIA/Megatron-LM/commit/796ac33d1)** & **[65a91fa02](https://github.com/NVIDIA/Megatron-LM/commit/65a91fa02)** (2023-10-14). — Context Parallelism 首次引入 `loss_func` 跨 CP 归约与乘以 `cp_size` 补偿的原始实现。
3. NVIDIA/Megatron-LM Commits **[adfa873d9](https://github.com/NVIDIA/Megatron-LM/commit/adfa873d9)** (2024-04-29), **[795b45cc0](https://github.com/NVIDIA/Megatron-LM/commit/795b45cc0)** (2024-05-10) & **[a4b31f223](https://github.com/NVIDIA/Megatron-LM/commit/a4b31f223)** (2024-06-04). — 引入 3 元组 `loss_func`、`--calculate-per-token-loss` 与 `--ddp-average-in-collective` 的关键提交。
4. NVIDIA/Megatron-LM Commits **[5946e24b3](https://github.com/NVIDIA/Megatron-LM/commit/5946e24b3)** (2025-03-08), **[87d9d2506](https://github.com/NVIDIA/Megatron-LM/commit/87d9d2506)** (2025-04-02), **[3806ec275](https://github.com/NVIDIA/Megatron-LM/commit/3806ec275)** (2025-04-30) & **[PR #2237](https://github.com/NVIDIA/Megatron-LM/pull/2237)** (2025-12-07). — 修复 `per_token_loss + CP` 重复乘 $C$、移除 `loss_func` 内跨卡通信及修复 CP/逐 token 下 MoE `aux_loss` 缩放。
5. NVIDIA/Megatron-LM Pull Requests **[#3159](https://github.com/NVIDIA/Megatron-LM/pull/3159)**, **[#5047](https://github.com/NVIDIA/Megatron-LM/pull/5047)**, **[#5798](https://github.com/NVIDIA/Megatron-LM/pull/5798)**, **[#8532](https://github.com/NVIDIA/Megatron-LM/pull/8532)** & **[#9052](https://github.com/NVIDIA/Megatron-LM/pull/9052)** (2026). — 2026 年主干对 MTP、`TP > 1` 下 MoE `aux_loss`/`z_loss`、序列级 `seq_aux_loss`、低精度 FP32 视图缩放及 FSDP 专家梯度缩放的精细加固。
6. William Fedus, Barret Zoph, Noam Shazeer. **[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)**. JMLR / arXiv:2101.03961, 2021. — 定义了 Megatron-Core `switch_load_balancing_loss_func` 沿用的经典 MoE 辅助负载均衡损失公式。
7. Zihan Qiu, Zeyu Huang, Bo Zheng, et al. **[Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873)**. arXiv:2501.11873, 2025. — 阐明了全局批次（Global-Batch）负载均衡损失与统计域选择对 MoE 专业化的影响，直接对应 Megatron-Core `global_aux_loss` 实现。
