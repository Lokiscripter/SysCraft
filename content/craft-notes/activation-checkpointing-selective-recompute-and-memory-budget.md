---
title: "Activation Checkpointing 与 Selective Recompute (SAC) 全解：从显存账本到分布式与编译优化"
subtitle: "从单层 Transformer/MoE 激活显存账本出发，拆解 PyTorch 重计算底层机制、五类重计算粒度谱系、分布式并行耦合边界及 CPU Offload / NPU Swap 定量选型"
date: "2026-12-28"
updated: "2026-12-28"
category: "craft-notes"
keywords: ["Activation Checkpointing", "Selective Recompute", "显存优化", "PyTorch", "Megatron"]
summary: "大模型长上下文与 MoE 训练中，激活显存常先于权重和优化器状态触及 HBM 上限。本文对照经典论文与 PyTorch、Megatron-Core、TorchTitan 及 MindSpeed 主干源码，定量拆解激活显存来源、PyTorch 两条 checkpoint 执行路径、五类重计算粒度策略、分布式并行耦合陷阱，以及重计算与异步 CPU Offload / NPU Swap 的协同边界。"
featured: false
---

在大规模 Transformer 与稀疏混合专家（MoE）模型训练中，参数、梯度与优化器状态可以随着数据并行分片（ZeRO / FSDP2）与张量并行（TP）持续摊薄到集群各卡；中间激活（activation）却与序列长度 $s$、micro-batch size $b$、网络层数 $L$ 以及流水线在途微批数直接挂钩。当上下文从 4K 拉长到 32K 甚至 128K，或者 MoE 激活专家数 $K$ 放大中间维度时，往往是激活张量先于模型权重撑爆设备 HBM。

Activation Checkpointing（激活重计算，又称 Gradient Checkpointing 或 Rematerialization）通过在前向主动丢弃部分中间激活、反向传播需要时从保留的边界张量局部重算，用可控的计算时间换取显存下降。但工程上很少直接套用「整层全重算」：全量重算会带来约 $33\%$ 的额外训练算力，且在不同模型结构与并行拓扑下，各算子「每额外消耗 1 FLOP 能省下的显存字节数」相差两到三个数量级。如何精确选择重算粒度、避免破坏 FSDP2/EP/PP 通信调度，并在重计算与异步卸载（CPU Offload / NPU Swap）之间划清边界，直接决定了大规模训练的显存余量与 MFU。

> [!NOTE] 本文源码核验与符号约定
> 文中涉及的框架机制、配置项与接口行为均核对自上游主干源码快照：[`pytorch/pytorch`](https://github.com/pytorch/pytorch)（`71e4e4f5`，2026-12-27）、[`NVIDIA/Megatron-LM`](https://github.com/NVIDIA/Megatron-LM)（`30968f9b`，2026-12-25）、[`pytorch/torchtitan`](https://github.com/pytorch/torchtitan)（`e57a7673`，2026-12-27）以及 [`Ascend/MindSpeed`](https://github.com/Ascend/MindSpeed)（`b2d2e775`，2026-12-26）。
>
> 全文维度记号统一为：$s$ 为序列长度，$b$ 为单卡 micro-batch size，$h$ 为隐藏维，$a$ 为查询注意力头数，$d_{\text{ff}}$ 为 FFN 中间维，$L$ 为层数，$t$ 为张量并行度（TP），$p$ 为流水线并行度（PP），$K$ 为 MoE 每 token 激活路由专家数。未特殊说明时按 BF16/FP16 混合精度（每元素 2 字节）核算。

---

## 1. 为什么激活显存会先于权重撑爆 GPU：从经典账本到现代架构修正

### 1.1 反向链式法则为什么必须暂存中间激活

训练显存主要由四类静态与动态项构成：模型参数 $P$、梯度 $G$、优化器状态 $O$ 以及前向保存的中间激活 $A$（另含少量临时工作区与通信缓存 $T$）。在 BF16 权重 + FP32 主权重与 AdamW 的标准混合精度配置下，每参数静态状态合计约 $18\Psi$ 字节（若梯度为 BF16 则约 $16\Psi$ 字节），且这些静态状态可以被分布式优化器或 FSDP2 沿数据并行维度均匀切分到数百甚至数千张卡上。

中间激活无法靠增大数据并行规模摊薄。原因来自自动微分的链式法则：

- **线性投影需要保存输入张量**：对于矩阵乘 $Y = X W$，反向计算权重梯度与输入梯度分别为 $\nabla_W \mathcal{L} = X^\top \nabla_Y \mathcal{L}$ 与 $\nabla_X \mathcal{L} = \nabla_Y \mathcal{L}\, W^\top$。权重 $W$ 本身常驻显存，但输入 $X$ 必须从前向一直存活到该层反向执行完毕，才能计算 $\nabla_W \mathcal{L}$。
- **非线性算子与归一化需要保存前向状态**：SiLU、GeLU、Softmax 的导数依赖前向输入或输出概率分布；LayerNorm / RMSNorm 的反向需要前向输入及归一化统计量（均值、方差倒数）；Dropout 反向需要前向生成的 1-byte 随机掩码。

在无重计算时，第 $1$ 层前向产出的激活必须跨越整整 $L$ 层前向与 $L$ 层反向才会被释放。因此全局激活显存按 $\Theta(L \cdot b \cdot s \cdot h)$ 随层数、序列长度和 batch size 同步放大；而在多卡扩展中，增加数据并行数不会减少单卡的 $b$ 与 $s$，静态参数越分越小，动态激活占比反而越拉越高。

### 1.2 Korthikanti 2022 经典公式逐项拆解与 TP+SP 切分

Korthikanti 等人在 *Reducing Activation Recomputation in Large Transformer Models*（`arXiv:2205.05198`）中，针对标准 GPT 类 Transformer 层（MHA + $4h$ GeLU MLP + 两个 LayerNorm + Dropout，16-bit 激活与 1-byte Dropout 掩码）给出了单层前向保存激活的精确字节账本：

$$
M_{\text{layer}}^{\text{classic}} = sbh\left(34 + 5\frac{as}{h}\right) = 34sbh + 5as^2b \;\text{bytes}
$$

这 $34sbh + 5as^2b$ 字节逐项归因如下：

| 子模块 | 保存的张量明细 | 元素数与字节口径 | 单层占用（bytes） | 仅 TP 切分后（除以 $t$） | TP + SP 切分后 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **LayerNorm（×2）** | Pre-Attn 与 Pre-MLP 两次输入 | $2 \times sbh \times 2\,\text{B}$ | $4sbh$ | $4sbh$（未切分） | $4sbh / t$ |
| **Attention 线性与掩码** | QKV 共享输入（$2sbh$）、$Q,K$（$4sbh$）、$V$（$2sbh$）、$W_O$ 输入（$2sbh$）、输出 Dropout 掩码（$1sbh$） | 5 份线性输入 + 1 份掩码 | $11sbh$ | $3sbh + 8sbh / t$ | $11sbh / t$ |
| **Attention 核心（$O(s^2)$）** | Softmax 输入 $QK^\top$（$2as^2b$）、Dropout 输入 $P$（$2as^2b$）、注意力 Dropout 掩码（$1as^2b$） | 2 份 BF16 矩阵 + 1 份掩码 | $5as^2b$ | $5as^2b / t$ | $5as^2b / t$ |
| **MLP（$4h$ GeLU）** | FC1 输入（$2sbh$）、GeLU 输入（$8sbh$）、FC2 输入（$8sbh$）、输出 Dropout 掩码（$1sbh$） | 含两份 $4h$ 中间张量 | $19sbh$ | $3sbh + 16sbh / t$ | $19sbh / t$ |
| **单层合计** | — | — | **$34sbh + 5as^2b$** | **$10sbh + \frac{24sbh + 5as^2b}{t}$** | **$\frac{34sbh + 5as^2b}{t}$** |

从最后两列能看清两项关键约束：

1. **只开 TP 不开 SP 会留下 $10sbh$ 的不可缩减底噪**：LayerNorm 输入（$4sbh$）、QKV 与 FC1 入口输入（$4sbh$）以及两处残差 Dropout 掩码（$2sbh$）在纯 TP 模式下会在 $t$ 张卡上各存一份完整副本。引入序列并行（Sequence Parallelism, SP）把这部分区域沿序列维切成 $s/t$ 后，单层总激活才真正按 $1/t$ 线性下降。
2. **早期长序列下的绝对大头是 $5as^2b$**：取 70B 级别参数（$h = 8192, a = 64, L = 80, t = 8$）且 $b = 1, s = 8192$ 核算：
   - 线性项 $34sbh / t = 34 \times 8192 \times 1 \times 8192 / 8 \approx 272\,\text{MiB/层}$，80 层合计约 $21.25\,\text{GiB}$；
   - 二次项 $5as^2b / t = 5 \times 64 \times 8192^2 / 8 \approx 2.50\,\text{GiB/层}$，80 层合计高达 **$200\,\text{GiB}$**，是线性项的 $9.4\times$。

正因为 $5as^2b$ 占去九成以上激活显存，但计算 Softmax 与 Dropout 只占整层极少 FLOPs，Korthikanti 等人在 2022 年提出了最初的 **Selective Activation Recomputation**：只丢弃并重算 Core Attention 中这 $5as^2b$ 部分，保留全部大矩阵乘输出。

### 1.3 现代架构修正：FlashAttention、SwiGLU、MLA 与 MoE 的新显存大头

进入 2024–2026 年的现代训练栈后，经典账本发生了四处结构性变化，如果仍套用旧公式做容量规划会产生严重偏差：

1. **FlashAttention 已默认消除 $5as^2b$ 驻留**：FlashAttention-2/3 将 $QK^\top$ 分数与 Softmax 概率留在片上 SRAM 分块消费，前向仅向 HBM 写入 $Q, K, V, O$ 和每行 FP32 的 logsumexp 向量 $L \in \mathbb{R}^{b \cdot a \cdot s}$（仅 $4abs$ 字节），反向在内核内部基于 $L$ 就地重算 $S$ 与 $P$（详见站内 [Online Softmax 与 FlashAttention 分块重算](/post/online-softmax-flashattention-tiling-and-mask-nan)）。以 $a = 64, s = 8192$ 为例，$4abs$ 仅约 $2\,\text{MiB/层}$，相比原本 $2.50\,\text{GiB/层}$ 缩小了三个数量级。同时，现代大模型预训练普遍关闭 Dropout（`dropout = 0`），原来的 1-byte 掩码项也随之消失。
2. **SwiGLU 把稠密 FFN 中间激活推高**：现代模型（如 Llama 3、Qwen3）用三矩阵 SwiGLU 替代二矩阵 GeLU，前向需要保存共享输入 $X$（$2sbh$）、门控投影输出 `gate`（$2sbd_{\text{ff}}$）、上投影输出 `up`（$2sbd_{\text{ff}}$）以及逐元素门控结果 `silu(gate) * up`（$2sbd_{\text{ff}}$，作为 `w_down` 的输入），合计 $2sbh + 6sbd_{\text{ff}}$ 字节。当 $d_{\text{ff}} = 3.5h$（如 Llama 3 70B，$h=8192, d_{\text{ff}}=28672$）时，单单 SwiGLU FFN 就占 $23sbh$ 字节。
3. **MLA 的低秩锚点与高维上投影失衡**：DeepSeek-V2/V3 的 Multi-Head Latent Attention（维度细节可对照站内 [DeepSeek MLA 推理机制拆解](/post/deepseek-mla-kv-compression-weight-absorption)）先把隐状态压缩为低秩潜向量 $\mathbf{c}^Q \in \mathbb{R}^{d_c'}$ 与 $\mathbf{c}^{KV} \in \mathbb{R}^{d_c}$（如 $d_c' = 1536, d_c = 512$），再经上投影展开至 $n_h (d_h + d_h^R)$ 维。展开后的 $Q, K, V$ 体积远大于低秩潜向量，因此 DeepSeek-V3 技术报告（`arXiv:2412.19437` §3.4）选择保留低秩锚点，在反向重算全部 RMSNorm、MLA 上投影与 SwiGLU 激活。
4. **MoE Top-$K$ 路由引发激活倍增**：在稀疏 MoE 层中，每个 token 被路由并分发到 $K$ 个专家（例如 $K = 6$ 或 $8$）。经过 `All-to-All` Dispatch 与 Token Permutation 后，送入专家 `w13` 分组矩阵乘的 `dispatched_input` 行数膨胀为 $K \cdot b \cdot s$，占用 $2Ksbh$ 字节；随后的 `gate`/`up` 预激活占 $4Ksbd_{\text{ff}}^{\text{exp}}$ 字节，SwiGLU 输出（`w2` 输入）再占 $2Ksbd_{\text{ff}}^{\text{exp}}$ 字节。即便单专家 $d_{\text{ff}}^{\text{exp}}$ 较小（如 $2048$），乘以 $K = 8$ 后，MoE 层的激活体积仍远超同激活参数量的稠密层。

把单层各算子放在「节省显存字节数 vs 额外重算 FLOPs」同一把尺子下衡量，就能直接看出选择性重计算的优先级排序（设 BF16、SwiGLU $d_{\text{ff}} \approx 3h$，MoE 路由 $K=8, d_{\text{ff}}^{\text{exp}} \approx 0.25h$）：

| 算子 / 激活项 | 单 token 保存字节数（BF16） | 单 token 重算前向 FLOPs | 性价比（Bytes saved / kFLOP） | 重计算优先级判断 |
| :--- | :---: | :---: | :---: | :--- |
| **RMSNorm / LayerNorm** | $2h$（单次） | $\approx 5h\text{--}7h$ | **$\sim 290\text{--}400$** | 极高性价比：几乎零算力换取可观显存，必选重算 |
| **SwiGLU 逐元素激活（`silu(gate)*up`）** | $2d_{\text{ff}}$（MoE 为 $2Kd_{\text{ff}}^{\text{exp}}$） | $\approx 5d_{\text{ff}}\text{--}6d_{\text{ff}}$ | **$\sim 330\text{--}400$** | 极高性价比：Megatron `moe_act` 与 DeepSeek-V3 首选 |
| **FlashAttention 内部 $S, P$ 矩阵** | $4as$（若落盘 HBM） | $2sh$（因果）/ $4sh$（非因果） | 随 $s$ 增长 | 已由 FlashAttention 内核在 SRAM 内自动重算，无需框架二次包裹 |
| **MLA 上投影（$\mathbf{c}^{Q/KV} \to Q,K,V$）** | $2 n_h (2d_h + d_h^R)$ | $2 d_c' n_h d_h + 4 d_c n_h d_h$ | 高于稠密 FFN | 高性价比：低秩输入极小、展开输出极大，保留潜向量重算展开 |
| **MoE 路由专家 `w13` 分组矩阵乘** | $4Kd_{\text{ff}}^{\text{exp}}$（`gate+up`） | $4K h d_{\text{ff}}^{\text{exp}}$ | $1000 / h$（约 $0.12\text{--}0.24$） | 绝对体积最大：单位性价比与稠密 GEMM 同级，但 Top-$K$ 膨胀使单点省显存最多，是 TorchTitan 默认唯一重算的 GEMM |
| **稠密投影 GEMM（`wqkv` / `wo` / `w2`）** | $2d_{\text{out}}$ | $2 h d_{\text{out}}$ | $1000 / h$（约 $0.12\text{--}0.24$） | 低性价比：重算消耗大量 Tensor Core 算力，仅在显存受限时按步长交替重算或异步卸载 |
| **EP `All-to-All` Dispatch / Combine** | $2K h$ | 跨机通信延迟（非纯 FLOPs） | 极差（暴露通信停顿） | 工程红线：避免重放跨节点集合通信 |

![传统 MHA 到现代 FlashAttention、SwiGLU、MLA 与 MoE 层的单层激活显存构成变迁及算子重计算性价比象限](./assets/ac-01-activation-memory-efficiency.svg)

这张量化排行与象限图构成了后文所有 Selective Recompute 策略的共同依据：**优先丢弃算术强度低、保存体积大的访存密集型算子（Norm、逐元素激活、低秩展开），保护高算力 GEMM，并在分布式环境下严守集合通信边界。**

---

## 2. Activation Checkpointing 底层执行流程与工程陷阱

### 2.1 前向丢弃与反向按需重算的完整时序与算力账本

Activation Checkpointing 把原本连续的 $L$ 层前向切分为若干检查点段（最常见是以单个 Transformer Block 为一段）。一次完整迭代的执行分为三个阶段：

1. **前向传播（仅保留段边界输入）**：进入第 $i$ 段前向时，框架屏蔽内部中间张量的持久化保存（在 `use_reentrant=True` 下关闭梯度追踪，在 `use_reentrant=False` 下拦截 `saved_tensors`），仅把该段的输入张量 $X_i$ 与随机状态（RNG state）留在显存中。算完第 $i$ 段输出 $X_{i+1}$ 后，段内全部临时激活立刻释放回缓存分配器。
2. **反向触达边界触发局部重算**：反向传播按逆序从第 $L$ 层推进到第 $i$ 层。一旦反向引擎需要消费第 $i$ 段的某个中间激活，检查点机制取出此前保留的边界输入 $X_i$ 与前向 RNG 快照，在开启自动微分的上下文中**重新执行一次第 $i$ 段前向**，重建该段内部的 Autograd 子图与全部中间激活。
3. **局部反传并立即回收**：利用刚刚重建的中间激活，完成第 $i$ 段的输入梯度 $\nabla_{X_i}\mathcal{L}$ 与权重梯度 $\nabla_{W_i}\mathcal{L}$ 计算。离开第 $i$ 段时，该段重算出的所有临时激活立刻释放，峰值显存回落，接着推进到第 $i-1$ 段。

整个过程中，激活显存随时间呈现典型的**锯齿状波形**：前向阶段显存仅按每层一个边界张量（$2sbh$）缓慢爬升；反向阶段每次只叠加**当前正在重算的 1 段**临时激活，算完即释放。

关于计算开销，工程上常有人误以为「多跑一次前向等于慢 $50\%$」。按标准矩阵乘算力口径核算，单层前向耗时约 $1\text{F}$，反向同时计算输入梯度（dGrad）与权重梯度（wGrad）耗时约 $2\text{B}$（即 $2\times$ 前向计算量）：

- **无重计算总算力**：$1\text{F} + 2\text{B} = 3\text{F}$；
- **全量重计算总算力**：$1\text{F} + 1\text{F}_{\text{recomp}} + 2\text{B} = 4\text{F}$。

额外增加的计算量占比为：

$$
\frac{4\text{F} - 3\text{F}}{3\text{F}} = \frac{1}{3} \approx 33.3\%
$$

如果把前向本身视为 1 个单位，端到端训练算力增加的是 $33.3\%$ 而非 $50\%$。实际集群步时增量通常落在 $20\%\text{--}35\%$ 之间：一方面，省出的显存允许调大 micro-batch size，抬高 GEMM 算术强度与 Tensor Core 利用率，抵消一部分重算耗时；另一方面，如果重算触发了额外的权重拉取通信（例如 FSDP2 嵌套顺序配置错误），步时恶化则会突破 $40\%$。

![Activation Checkpointing 的前向丢弃与反向重算执行时序（+33.3% 算力增量）及锯齿状激活 HBM 显存演化曲线](./assets/ac-02-forward-backward-timeline.svg)

### 2.2 PyTorch 两条实现路径：use_reentrant=True 与 use_reentrant=False 源码拆解

在 `pytorch/pytorch`（`71e4e4f5`）的 `torch/utils/checkpoint.py` 中，`torch.utils.checkpoint.checkpoint` 内部维护着两条机制迥异的执行路径，由参数 `use_reentrant` 切换。上游源码在未显式传参时会发出 `UserWarning` 提示未来版本将强制显式传入，并明确推荐 `use_reentrant=False`。

**路径一：Legacy `use_reentrant=True`（`CheckpointFunction`）**

`CheckpointFunction` 是一个自定义的 `torch.autograd.Function`：

- **Forward**：先调用 `check_backward_validity(args)` 检查输入张量，记录当前 CPU 与设备 RNG 状态，随后在 `with torch.no_grad():` 下执行用户函数 `run_function(*args)`。因为关闭了 Autograd，段内算子不会构建任何反向图，也不会保存中间张量；`CheckpointFunction.forward` 仅把段输入张量存入 `ctx.save_for_backward`，并把整个检查点段在外部计算图中折叠成**单个黑盒节点**。
- **Backward**：反向引擎进入 `CheckpointFunction.backward` 后，恢复前向 RNG 状态，对输入做 `detach_variable` 并设 `requires_grad=True`，在 `with torch.enable_grad():` 下完整重跑一次 `run_function`，最后显式调用 `torch.autograd.backward(outputs, grad_outputs)`——也就是**在一次正在执行的 `backward()` 内部再次重入（re-enter）Autograd 反向引擎**。

这种「黑盒折叠 + 反向重入」设计带来了五类根源性限制：

1. **必须有至少一个输入带 `requires_grad=True`**：因为前向在 `no_grad` 下运行，如果段输入全部不需要梯度（例如冻结的前几层之后接可训练层，或仅靠模块内部参数求导），`CheckpointFunction` 不会把自身挂到外部计算图，导致段内可训练参数的梯度静默丢失。
2. **不支持 `torch.autograd.grad` 与局部求导**：外部计算图根本看不见段内子图，无法对段内特定输入执行局部 `inputs=` 过滤求导，也不支持段内出现 `.detach()` 截断张量。
3. **不支持 Early-Stop**：无论反向实际需要哪些中间张量，重算永远把 `run_function` 从头到尾跑完。
4. **不支持关键字参数（`kwargs`）与嵌套容器张量**：`autograd.Function.forward` 只追踪位置参数中的裸 `Tensor`。
5. **容易与 DDP / FSDP 通信钩子重入冲突**：由于在反向中重入触发二次 `autograd.backward`，当与 DDP `find_unused_parameters=True` 或早期 FSDP 反向钩子混用时，容易打乱参数就绪计数或触发重复梯度归约报错。

**路径二：现代推荐 `use_reentrant=False`（`_checkpoint_without_reentrant_generator` + `saved_tensors_hooks`）**

`use_reentrant=False` 不再依赖自定义 `autograd.Function`，改由 PyTorch 原生的 `torch.autograd.graph.saved_tensors_hooks` 在正常建图的前向过程中替换保存逻辑：

1. **前向正常建图，但只存空占位符（`_checkpoint_hook`）**：前向不进入 `no_grad`，而是正常构造完整的 Autograd 反向图节点，同时套上内部钩子 `_checkpoint_hook`。每当段内算子试图把中间激活写入 `SavedVariable` 时，`pack_hook(x)` 并不保留张量 `x`，而是丢弃它的显存引用，仅向 `_CheckpointFrame` 登记一个轻量占位对象 `_Holder`（可选记录 shape/dtype/device 元数据用于确定性校验）。
2. **首次 `unpack_hook` 触发单次整段重算（`_recomputation_hook`）**：反向传播按正常 Autograd 图逆序推进，不会发生反向引擎重入。当段内**第一个**需要读取激活的反向节点触发 `unpack_hook(holder)` 时，它检查 `frame.is_recomputed[gid]`：若尚未重算，则取出保存的段输入，恢复前向 RNG 状态，在 `_recomputation_hook` 上下文中重新执行 `frame.recompute_fn(*args)`。重算过程中，每遇到一次 `SavedVariable` 保存动作，`_recomputation_hook` 就把刚算出的真实张量按序号填回对应 `_Holder` 的缓存槽。
3. **Early-Stop 提前中止与同段缓存复用**：`_CheckpointFrame` 通过弱引用（`weak_holders`）精确知道外部反向图还剩下哪些尚未消费的 `_Holder`。一旦最后一个存活占位符拿到重算出的张量，`_recomputation_hook` 立即抛出内部控制异常 `_StopRecomputationError`，直接中断剩余前向重算（可用 `set_checkpoint_early_stop(False)` 关闭）。随后，该检查点段内其余反向节点触发 `unpack_hook` 时，直接从各自 `_Holder` 取出已缓存的张量，消费完即释放，整段只会重算一次。

![PyTorch 中 Legacy use_reentrant=True（CheckpointFunction 反向重入）与推荐 use_reentrant=False（saved_tensors_hooks + Early-Stop）内部执行流程对比](./assets/ac-03-pytorch-reentrant-vs-hooks.svg)

两种实现的核心差异对照如下：

| 对比维度 | `use_reentrant=True`（Legacy） | `use_reentrant=False`（推荐） |
| :--- | :--- | :--- |
| **底层原语** | 自定义 `torch.autograd.Function` | `saved_tensors_hooks` + `_CheckpointFrame` |
| **前向建图方式** | `torch.no_grad()`，整段折叠为单节点 | 正常建图，仅拦截并丢弃保存张量 |
| **反向执行方式** | 在 `backward()` 内重入调用 `autograd.backward` | 标准单次反向遍历，首次 `unpack` 触发局部重算 |
| **Early-Stop** | 不支持（必须跑完整段） | 默认支持（`_StopRecomputationError` 提前退出） |
| **无梯度输入 / `kwargs` / 嵌套结构** | 不支持（易静默丢梯度或报错） | 完整支持 |
| **与 SAC / FSDP2 / DDP 兼容性** | 不支持 `context_fn`（无法跑 SAC），易与钩子冲突 | 完整支持 `context_fn`（SAC 底座）与 FSDP2 / DDP |

### 2.3 RNG 状态保存与确定性复现流程

如果检查点段内部包含依赖随机数的算子（如 Attention Dropout、Hidden Dropout 或随机深度 DropPath），前向与反向重算必须生成**完全相同的随机掩码**。一旦两次 RNG 状态错位，前向被置零的激活在反向重算时可能非零，反向传播计算的梯度就会对应到另一个子网络，导致训练 Loss 震荡甚至发散。

在 `torch/utils/checkpoint.py` 中，`preserve_rng_state=True`（默认开启）按三步保证随机数一致：

1. **前向入口快照**：进入检查点前，通过 `get_device_states(*args)` 与 `torch.get_rng_state()` 捕获当前 CPU 和相关加速器设备的 RNG 状态字节流。
2. **重算期隔离回放（`torch.random.fork_rng`）**：反向触发重算前，用 `fork_rng` 暂存当前反向线程的实时 RNG 状态，再将前向保存的快照写回发生器，确保重算期间所有随机算子产生逐比特一致的输出。
3. **重算出口恢复**：重算结束后（无论正常完成还是触发 Early-Stop），`finally` 块把发生器恢复到重算前的实时状态，防止检查点段破坏外部随机流推进。

在分布式训练框架中，单条全局 CUDA RNG 流还不够用。Megatron-Core 在 `megatron/core/tensor_parallel/random.py` 中维护了多轨道状态管理器 `CudaRNGStatesTracker`，为数据并行、张量并行（`model-parallel-rng`）与专家并行（`expert-parallel-rng`）分别维护独立发生器，并在 `megatron/core/activation_policy/recompute/checkpointing.py` 的 `_replay_rng_states` 中将所有活跃轨道一并保存与回放。

```mermaid
%% caption: Activation Checkpointing 前反向 RNG 状态快照、隔离回放与现场恢复时序
sequenceDiagram
    participant Fwd as "前向入口"
    participant RNG as "CPU / CUDA RNG 与 Tracker"
    participant Recomp as "反向重算 (fork_rng)"
    Fwd->>RNG: "1. get_device_states() 捕获前向快照"
    Fwd->>Fwd: "执行前向 Dropout (生成 mask_fwd)"
    Recomp->>RNG: "2. 暂存当前反向实时 RNG 状态"
    Recomp->>RNG: "写入前向快照 (含 model/expert-parallel 轨道)"
    Recomp->>Recomp: "3. 重算前向生成逐比特一致的 mask_fwd"
    Recomp->>RNG: "4. finally 恢复反向实时 RNG 状态"
```

> [!TIP] 何时可以安全关闭 `preserve_rng_state=False`
> 当模型在检查点段内完全不调用随机算子时（例如当前主流大模型预训练普遍设置 `attention_dropout = 0.0` 与 `hidden_dropout = 0.0`），关闭 `preserve_rng_state=False` 可以省去每层前反向读写 GPU RNG 状态张量的同步与内核开销。需要注意：在 TorchTitan 最新主干的 `torch_remat`（`ActivationRematConfig`）中，如果检查点内存在被跳过重放的保存区域，仅在块入口恢复 RNG 状态会导致跳过区域后的随机数序列错位，因此 `ActivationRematConfig` 强制要求 `preserve_rng_state=False`，若未来引入随机算子需通过显式 `RecomputeStateHook` 单独管理。

### 2.4 高频工程陷阱与排查清单

1. **原地修改（In-place Operation）破坏保存输入**：检查点依赖段入口张量在反向重算前保持不变。如果段内代码对输入张量做了 `x.add_(...)` 或 `relu_(x)`，重算读取到的将是已被改写的版本，触发 PyTorch `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`，严重时若绕过版本检查还会造成静默数值错位。检查点边界输入与段内首层算子应一律使用非原地版本。
2. **有状态统计量被双重更新**：任何在前向执行副作用的代码（如 `BatchNorm` 更新 `running_mean` / `running_var`、MoE 辅助统计累计 token 负载、自定义列表 `append` 记录日志）在反向重算时会再跑一遍。PyTorch 对标准 `BatchNorm` 内置了重算期跳过统计更新的兼容逻辑，但用户自定义模块中的统计累加必须显式检测重算阶段（例如借助 `is_activation_recomputing()` 或框架自带状态守卫），或将统计移到检查点之外。
3. **SAC 嵌套用户 `saved_tensors_hooks` 的隐式旁路**：使用 Operator-level SAC 时，被标记为 `MUST_SAVE` 的张量缓存在 SAC 自己的字典存储中，并不经过 Autograd `SavedVariable`。如果在 SAC 外层同时套了 `save_on_cpu` 或自定义异步卸载钩子，早期 PyTorch 会导致 SAC 缓存的张量漏过卸载钩子仍滞留在 GPU。在 `pytorch/pytorch@71e4e4f5` 中，`checkpoint()` 新增了 `respect_saved_tensors_hooks` 参数：当检测到外层存在用户 `saved_tensors_hooks` 且该参数未显式指定时，直接抛出 `RuntimeError` 强制调用方明确是否把 SAC 缓存张量也路由进外层钩子。
4. **DDP / 冻结参数下的梯度缺失**：若仍遗留 `use_reentrant=True`，且输入端为整数 token ID（无梯度）或前端参数已冻结，整段重计算会静默跳过反向。在 PyTorch 2.x 工程实践中应统一迁移至 `use_reentrant=False`。

---

## 3. 重计算粒度谱系：五种核心策略的原理、流程与对比

围绕「省多少显存、花多少算力、有多容易适配并行与图编译」，当前开源训练栈沉淀出了五种主流重计算策略。下表按控制粒度从粗到细给出横向对照：

| 策略名称 | 控制粒度 | 典型激活显存降幅 | 典型额外计算开销 | 核心机制与代表实现 | 适用场景 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **1. 整层全重算（Full AC）** | Transformer 层 / 多层分段 | 极高（$70\%\text{--}90\%$） | 高（$\sim 33\%$ FLOPs） | 每层或每 $k$ 层仅存入口输入；Megatron `full` + `uniform` / `FullActivationRematConfig` | 显存极度紧张、超长序列或单卡小集群压测 |
| **2. 按层部分重算（Partial-Layer AC）** | 指定前 $k$ 层或按 Stage 异构层 | 中至高（随比例线性可调） | 线性可调（$0\%\text{--}33\%$） | 仅对部分层包 Full AC；Megatron `full` + `block` / TorchTitan `BlockRematOverride` | 显存仅差少量余量、或 PP 1F1B 首尾 Stage 显存不均 |
| **3. 模块级选择性重算（Module Selective）** | 语义子模块白名单 | 高（$50\%\text{--}75\%$） | 低（$3\%\text{--}12\%$） | 白名单重算低算力大体积模块 + `CheckpointWithoutOutput`；Megatron `recompute_modules`、DeepSeek-V3 | 大规模 Megatron / MoE / MLA 预训练主力方案 |
| **4. 算子级 SAC 与语义 RegionAC** | ATen 算子流 / 模型语义区域 | 高且连续可调 | 低至中（$5\%\text{--}20\%$） | `__torch_dispatch__` 周期保存 `mm`（PyTorch SAC），演进至 `torch_remat` 区域策略（TorchTitan） | PyTorch 原生 FSDP2/TorchTitan 栈、需兼顾可读性与 MoE 定制 |
| **5. 编译器自动求解（Auto-SAC）** | 联合 FX 图节点 | 帕累托连续可调（`0.0–1.0`） | 预算约束下近似最小 | AOTAutograd Min-Cut + Knapsack 求解；`torch.compile` + `activation_memory_budget` | 全图稳定无 graph break、希望免手工调参的编译训练 |

![五种激活重计算策略在显存降幅与额外算力帕累托前沿上的分布及从粗到细的粒度谱系总览](./assets/ac-04-five-strategies-spectrum.svg)

### 3.1 策略一：整层重计算与分段理论（Full AC 与 uniform / block）

Chen 等人在 2016 年的经典论文 *Training Deep Nets with Sublinear Memory Cost*（`arXiv:1604.06174`）中给出了分段重计算的通用复杂度上界：对一条由 $N$ 个均匀算子串联的网络，每隔 $k$ 个算子保留一个边界检查点，前向共保存 $N/k$ 个边界张量，反向每次只需在当前段内重算并暂存 $k$ 个算子的激活。总显存代价为：

$$
M(k) = \frac{N}{k} + k \;\ge\; 2\sqrt{N}
$$

当段长取 $k = \sqrt{N}$ 时，显存从 $O(N)$ 降至 $O(\sqrt{N})$，且总计算量仅增加一次前向。

把这套理论放进 Transformer 架构时，必须加上一项关键修正：**层间边界张量与层内总激活的体积并不相等**。单个 Transformer 层的入口隐藏态仅占 $M_{\text{in}} = 2sbh$ 字节，而一层内部（即便开启 FlashAttention）保存的 SwiGLU、Norm 与投影激活高达 $M_{\text{inner}} \approx 24\text{--}34\,sbh$ 字节，两者相差超过一个数量级。设模型共 $L$ 层、每 $k$ 层作为一个 checkpoint 单元，总激活显存为：

$$
M_{\text{total}}(k) = \frac{L}{k} \cdot M_{\text{in}} + k \cdot M_{\text{inner}}
$$

对 $k$ 求导令其为零，最优分段层数为：

$$
k^* = \sqrt{\frac{L \cdot M_{\text{in}}}{M_{\text{inner}}}}
$$

代入 $L = 64$、$M_{\text{inner}} / M_{\text{in}} \approx 16$，可得 $k^* = \sqrt{64 / 16} = 2$；对 $L = 32$ 而言 $k^* \approx 1.4$。因此在实际 Transformer 训练中，Megatron-Core（`megatron/core/activation_policy/recompute/recompute.py` 中的 `checkpointed_forward`）开启 `recompute_granularity="full"`、`recompute_method="uniform"` 时，`recompute_num_layers` 通常只设为 `1`（逐层重算）或 `2`（两层一组），而不会像朴素 $\sqrt{N}$ 公式那样取到 `8`——把 $k$ 设得过大反而会让反向单次重算的段内激活峰值 $k \cdot M_{\text{inner}}$ 暴涨。

### 3.2 策略二：按层部分重计算（Layer-wise / Partial-Layer AC）

当集群只差几 GiB 显存就会 OOM、或者关闭全重算后刚好超限 $15\%$ 时，直接对全部 $L$ 层打开 Full AC 会白白损失 $33\%$ 的有效算力。按层部分重计算只对其中 $r$ 层（$0 < r < L$）开启整层重算，其余 $L - r$ 层正常保留激活，使显存节省与额外算力在 $[0, 33\%]$ 之间按 $r/L$ 线性调节。

工程上有两种典型布局：

- **前 $k$ 层连续重算（Megatron `recompute_method="block"`）**：在当前流水线 Stage 持有的层列表里，仅对索引 $0 \le l < \text{recompute\_num\_layers}$ 的前 $k$ 层启用 Full AC，后续层正常保留激活。之所以优先重算靠前的层，是因为靠前层的激活在显存中的存活时间最长，早早丢弃可以压缩整个前反向周期的内存积分面积，同时也与流水线首段高在途微批的特征契合。
- **按块定点覆盖（TorchTitan `BlockRematOverride`）**：在最新 `pytorch/torchtitan@e57a7673` 中，通过 `BlockRematOverride(blocks=["layers.0", "layers.1"], recompute_regions=[...])` 按全局层 FQN 为指定层单独加重或减轻重算策略；即便经过流水线切分，覆盖规则也会跟随原始层 ID 落到对应 Stage 上，避免所有层为少数显存峰值买单。

![策略一 uniform 均匀分段重计算（含最优段长公式）与策略二 block 按层前缀部分重计算的详细结构对比](./assets/ac-05-full-uniform-block-partial.svg)

### 3.3 策略三：Megatron-Core 模块级 Selective Recompute 与 CheckpointWithoutOutput

2022 年最初的 Megatron 选择性重计算只覆盖 `core_attn`；但在 FlashAttention 普及且 MLA、MoE 成为主流架构后，Megatron-Core（`NVIDIA/Megatron-LM@30968f9b`）在 `transformer_config.py` 中将其扩展为模块白名单 `recompute_modules`，支持自由组合：

- **`core_attn`**（默认项）：重算核心注意力（非 FlashAttention 场景的 $O(s^2)$ 项）。
- **`layernorm`**：重算 `input_layernorm` 与 `pre_mlp_layernorm`——算力极低、收益稳定。
- **`moe_act`**：重算 MoE 专家 MLP 内部激活函数（如 SwiGLU 的 `silu(gate) * up`）。
- **`mla_up_proj`**：重算 MLA 的低秩上投影与 RoPE 应用，仅保留低维潜向量。
- **`mlp` / `shared_experts` / `moe`**：面向稠密 MLP、共享专家或整块 MoE 层的较粗粒度选项（开启 `moe` 时须谨慎评估重放 EP 通信的代价）。
- **面向前沿架构的细粒度项**：最新主干还补充了 GatedDeltaNet（`gdn`、`gdn_norm_out`）、Hyper-Connections（`mhc`）与稀疏注意力索引（`dsa_simple_routing`、`dsa_indexer_k`）等专用开关。

DeepSeek-V3 技术报告（`arXiv:2412.19437` §3.4）给出了一套经过 671B MoE 预训练验证的经典模块级配方：**反向重算所有 RMSNorm、MLA 上投影与 SwiGLU 激活函数**，保留昂贵的线性投影与跨节点通信输出，并以极低的额外计算代价换取大幅激活显存削减。

这里隐藏着一个容易被忽略的底层实现难题：**标准的 `checkpoint(func, x)` 只丢弃函数内部的中间激活，但会保留函数的返回值 `y` 给下游算子使用**。对于 `RMSNorm` 或 `SwiGLU` 这种单算子子模块，它们几乎没有「内部中间激活」，真正占显存的恰恰是**输出张量 `y` 本身**（例如 `SwiGLU` 的输出被紧接着的 `w_down` 线性层保存为反向输入）。如果只用普通 `checkpoint` 包裹 `SwiGLU`，显存几乎一字节都省不下来。

为此，Megatron-Core 在 `megatron/core/activation_policy/recompute/checkpointing.py` 中设计了 **`CheckpointWithoutOutput`** 机制：

1. 前向调用 `out = ckpt.checkpoint(func, *inputs)` 算出输出 `out` 并交给紧接着的下游算子（如 `w_down`）消费。
2. 下游算子前向执行完毕后，立即调用 `ckpt.discard_output_and_register_recompute(next_out)`：通过 `out.untyped_storage().resize_(0)` **主动把输出张量 `out` 的底层 HBM 存储归零释放**（仅保留张量元数据外壳），并在下游输出 `next_out` 上挂载反向钩子。
3. 反向传播流回 `next_out` 之前，钩子抢先触发重算：重新为 `out` 分配同尺寸存储并重跑 `func(*inputs)` 把数值原地写回 `out.untyped_storage()`，随后下游算子的反向核函数读取到的 `out` 与从未释放过完全一致。

这种「消费完即清空底层 storage、反传前钩子原地回填」的技巧，才让 `layernorm`、`moe_act` 与 `mla_up_proj` 这类薄模块真正兑现了显存收益。

![策略三 Megatron-Core 模块级选择性重计算白名单边界与 CheckpointWithoutOutput 底层 storage 清空回填四步生命周期](./assets/ac-06-megatron-selective-without-output.svg)

### 3.4 策略四：算子级 SAC 与语义区域 RegionAC

在不希望把模型代码写满框架专属 `if config.recompute_xxx:` 分支的 PyTorch 原生生态中，选择性重计算沿两条演进路径发展：**算子级 SAC（Operator-level SAC）** 与 **语义区域 RegionAC（`torch_remat`）**。

**第一阶段：PyTorch 原生算子级 SAC（`CheckpointPolicy` + `__torch_dispatch__`）**

PyTorch 在 `torch/utils/checkpoint.py` 中提供了 `CheckpointPolicy` 枚举（`MUST_SAVE`、`PREFER_SAVE`、`MUST_RECOMPUTE`、`PREFER_RECOMPUTE`，以及面向卸载扩展的 `MUST_CPU_OFFLOAD` / `PREFER_CPU_OFFLOAD`）和上下文工厂 `create_selective_checkpoint_contexts(policy_fn)`。配合 `use_reentrant=False` 时，它的运行机制由一对 `TorchDispatchMode` 子类协作完成：

- **前向阶段（`_CachingTorchDispatchMode`）**：拦截检查点段内每一条派发到 ATen 层的算子（如 `aten.mm.default`、`aten._scaled_dot_product_flash_attention.default`、`aten.silu.default`）。算子执行完成后调用用户的 `policy_fn(ctx, op, *args, **kwargs)`：若返回 `MUST_SAVE` / `PREFER_SAVE`，就把算子输出缓存进按 `(op_key, call_idx)` 索引的 `storage` 字典；若返回 `RECOMPUTE`，则直接丢弃不缓存。此外，对注册了有序副作用（ordered effect）的非别名算子，Eager SAC 会自动将 `PREFER_RECOMPUTE` 提升为 `MUST_SAVE`，防止重放破坏语义。
- **反向重算阶段（`_CachedTorchDispatchMode`）**：当 `_checkpoint_hook` 首次 `unpack` 触发局部重算时，切入 `_CachedTorchDispatchMode`。每拦截一条 ATen 算子，按相同计数键查表：命中缓存则**直接跳过算子计算并返回前向缓存的输出张量**（消费后标记 `_CONSUMED` 释放引用）；未命中则现场重新执行该算子。

借助这套机制，无需修改一行模型结构，只需约 20 行策略函数就能实现经典的「**每 $N$ 次高算力 `aten.mm` 保存一次，其余低算力算子全部重算**」（例如保留全部 FlashAttention 输出和奇数次矩阵乘，丢弃偶数次矩阵乘和全部 Norm/SiLU/Softmax）：

```python title="pytorch_op_sac_every_nth_mm.py"
import torch
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

SAVE_OPS = {
    torch.ops.aten.mm.default,
    torch.ops.aten._scaled_dot_product_flash_attention.default,
}

def make_every_nth_mm_policy(save_interval: int = 2):
    mm_count = {"fwd": 0, "recomp": 0}

    def policy_fn(ctx, op, *args, **kwargs):
        phase = "recomp" if ctx.is_recompute else "fwd"
        if op == torch.ops.aten.mm.default:
            idx = mm_count[phase]
            mm_count[phase] += 1
            return (
                CheckpointPolicy.MUST_SAVE
                if idx % save_interval == 0
                else CheckpointPolicy.PREFER_RECOMPUTE
            )
        if op in SAVE_OPS:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return policy_fn

def run_sac_block(block, x):
    return checkpoint(
        block,
        x,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(
            make_every_nth_mm_policy(save_interval=2)
        ),
    )
```

**第二阶段：TorchTitan 从算子计数演进到语义区域 `torch_remat`（RegionAC）**

算子级 SAC 接入极轻，但在真实 MoE 与低精度训练中暴露出明显脆弱性：策略绑定的是底层 ATen 算子出现顺序，一旦更换融合算子、开启 FP8/MXFP8 量化或加入自定义 Grouped GEMM，同一层内 `aten.mm` 的触发次数和形状都会飘移，导致「交替保存第 2 次 `mm`」在无意中保错了对象或漏保了昂贵通信。

因此，在最新 `pytorch/torchtitan@e57a7673`（`torchtitan/distributed/activation_remat.py` 与 `ACTIVATION_REMAT.md`）中，TorchTitan 移除了旧版基于算子计数的 `SelectiveAC`，统一升级为基于 `torch_remat` 的语义区域重计算架构，核心思想是**「模型声明边界、配置选择策略、消费者声明依赖」**：

- **模型侧声明稳定语义区域**：通过 `remat.region(fn, name, recompute=...)` 标注计算与通信单元（例如 `Linear` 自动声明 `<fqn>.linear`，`GroupedLinear` 声明 `<fqn>.grouped_mm`，`ColumnParallelLinear` 独立拆出 `<fqn>.tp_gather`，EP 分发器声明 `token_dispatcher.ep_communication`）。
- **配置侧用 glob 模式声明白名单/黑名单**：`ActivationRematConfig` 提供 `save_regions` 与优先级更高的 `recompute_regions`，区域外未标注的 Norm、SwiGLU 逐元素激活与残差默认全部重算。其默认生产策略 `DefaultActivationRematConfig` 极具代表性：
  - `save_regions = ["*"]`（保留所有已声明的重计算单元，包括 Attention 投影、EP All-to-All 与 `w2`）；
  - `recompute_regions = ["*routed_experts.w13.*"]`（**仅重算随 Top-$K$ 膨胀的路由专家 `w13` 分组矩阵乘**，以及所有区域外的 Norm/SwiGLU 激活；`w2` 保持保存是因为它的输入恰好是重放时本就要重建的激活输出，重算 `w2` 不会再省出额外显存，只会白花时间）。
- **消费者显式声明重放依赖**：当保存在 `SAVE` 区域的输出被区域外的普通重算算子读取时（如 `gate, up = w13_out.unbind(-2)` 后执行 `F.silu(gate) * up`），调用 `remat.recompute_needs_tensor(gate, up)` 通知运行时保留该输出以供重放，避免过度保存无人读取的返回值。

![策略四 PyTorch 算子级 SAC（__torch_dispatch__ 周期保存 aten.mm）与 TorchTitan 语义区域 RegionAC（torch_remat）执行流程对比](./assets/ac-07-op-sac-and-region-remat.svg)

### 3.5 策略五：编译器自动求解 Auto-SAC（AOTAutograd Min-Cut 与 Memory Budget）

上述四种策略都依赖工程师手工挑选层、模块或算子。开启 `torch.compile` 后，PyTorch 中端 **AOTAutograd**（`torch/_functorch/partitioners.py` 中的 `min_cut_rematerialization_partition`）可以在前向与反向合成的**联合 FX 计算图（Joint Graph）**上自动求解保存与重算边界。

它的建模与求解分两步进行：

1. **图切分与默认 Min-Cut**：AOTAutograd 把联合图拆成前向子图 $G_{\text{fwd}}$ 与反向子图 $G_{\text{bwd}}$，跨界边代表需要从前向保存到反向的激活张量。先把不可重算节点（如集合通信、随机状态、有副作用算子及被标注 `MUST_SAVE` 的节点）锁死，将剩余可重算的廉价算子（pointwise、view、归一化等）纳入候选集，借助**最大流最小割（Max-Flow Min-Cut）**寻找总保存字节数最小的切分面，自然把低算力算子推到反向与后续核函数融合重算。
2. **连续显存预算求解（`activation_memory_budget`）**：当默认 Min-Cut（偏重运行效率、默认不重算高算力 `mm` 与 Attention）依然超出显存时，可以通过 `torch._functorch.config.activation_memory_budget` 给定一个 $[0.0, 1.0]$ 之间的连续旋钮。此时分区器先估算各候选可重算子图的保存显存 $m_i$ 与重算耗时 $r_i$（可由理论模型或实际微基准 `activation_memory_budget_runtime_estimator` 测得），把选择问题转化为**受显存上限约束的重算耗时最小化背包问题（Knapsack）**：

$$
\min_{x_i \in \{0, 1\}} \sum_{i} (1 - x_i) \cdot r_i \quad \text{s.t.} \quad \sum_{i} x_i \cdot m_i \le B_{\max}(\text{budget})
$$

在 `pytorch/pytorch@71e4e4f5` 的 `partitioners.py` 中，该背包问题支持多种求解器（`activation_memory_budget_solver`）：`greedy`（按 $r_i / m_i$ 性价比贪心）、`dp` / `dp_knapsack_sliding_hirschberg`（动态规划精确求解）以及 `ilp`（整数线性规划），甚至能输出预估的显存-耗时帕累托前沿曲线辅助选点。

![策略五 torch.compile AOTAutograd 联合图 Min-Cut 与 activation_memory_budget 背包求解流程及配置边界](./assets/ac-08-aotautograd-mincut-budget.svg)

```python title="torch_compile_memory_budget.py"
import torch
import torch._functorch.config as functorch_config

# 0.0 -> 最小激活显存基线（类似全量重算）；1.0 -> 默认运行时最优基线
functorch_config.activation_memory_budget = 0.5
functorch_config.activation_memory_budget_solver = "dp"

compiled_block = torch.compile(transformer_block, fullgraph=True)
```

> [!WARNING] 避免误解 `activation_memory_budget` 的语义与使用边界
> 1. **`budget = 0.5` 不是「占用 50% GPU 总显存」，也不是「重算 50% 层数」**：它是在当前编译子图的「最小可保存激活内存（`0.0`）」与「默认不重算高算力算子的基线内存（`1.0`）」之间做线性插值。
> 2. **这是进程级全局配置且强依赖完整捕图**：如果模型前向存在频繁的 Dynamo Graph Break（图断裂）或高度动态的 MoE Token 形状，联合图会被切碎成多个孤立小图，分区器丧失全局视野，收益会明显退化；同时分布式训练下必须确保所有 rank 的求解结果对集合通信保持完全一致，避免重算复制通信引发 NCCL 死锁（图编译与分布式通信的深度协同见站内 [分布式训练的图编译路线](/post/distributed-training-graph-compilation)）。

---

## 4. 与分布式并行的耦合机制：TP/SP、FSDP2、PP 与 MoE EP

在真实千卡集群中，Activation Checkpointing 从来不是孤立开关，它与 TP/SP、FSDP2、PP 和 MoE EP 的交互决定着会不会出现隐蔽的通信翻倍或显存失衡。

### 4.1 TP 与 Sequence Parallelism：`distribute_saved_activations` 的互斥与通信权衡

在纯 TP（未开 SP）模式下，每层入口输入张量 $X_i \in \mathbb{R}^{s \times b \times h}$ 在 $t$ 张 TP 卡上是完全相同的副本。即便开启了 Full AC，每张卡仍需存下 $L \cdot 2sbh$ 字节的重复输入。Megatron 提供了 `distribute_saved_activations=True`：在 `CheckpointFunction.forward` 保存 `args[0]` 前，先把它沿扁平 1D 切分成 $t$ 份，每卡只留 $1/t$；等到 `backward` 触发重算前，再在 TP 组内做一次 `AllGather` 拼回完整输入。

同时开启 **Sequence Parallelism（`sequence_parallel=True`）** 时，Megatron-Core（`transformer_config.py`）会直接抛出 `ValueError` 禁止两者并存。原因很直接：开启 SP 后，LayerNorm 与残差主干上的层入口张量本身就已经按序列维切成 $[s/t, b, h]$，不再存在跨 TP 副本冗余；强行再切一次既无必要，还会破坏 SP 的切分语义。

此外，在 TP+SP 下做细粒度重计算时，需要把**计算投影与 TP 通信分开决策**。以 TorchTitan `torch_remat` 对并行线性层的拆分设计为例：

- 对 `ColumnParallelLinear`，把输入 `AllGather`（`tp_gather`）与本地矩阵乘（`linear`）拆为两个区域：**保存 `linear` 而重算 `tp_gather`** 可以只保留 $1/t$ 大小的序列分片，反向求权重梯度时再重放一次快速机内 NVLink `AllGather`，避免在 HBM 中长留 $t\times$ 膨胀的汇聚输入。
- 对 `RowParallelLinear`，则应同时保存 `linear` 与 `tp_reduce`（`ReduceScatter` / `AllReduce`）：如果只保存 `linear` 却重算 `tp_reduce`，反倒不得不把大 $t$ 倍的局部和张量留到反向。

### 4.2 FSDP2 参数预取与 AC 包裹顺序：消除反向双重 AllGather

在 PyTorch FSDP2（`fully_shard`）训练中，开启 `reshard_after_forward=True`（标准 ZeRO-3 行为）时，**激活重计算与 `fully_shard` 的嵌套顺序是一条硬红线**：

- **正确顺序：`TP → AC → compile → FSDP2`（FSDP2 在外，AC 在内）**
  - **前向**：进入第 $i$ 层时，FSDP2 `pre_forward` 先触发 `AllGather` 拉齐完整权重（并异步预取第 $i+1$ 层）→ 执行被 AC 包裹的层前向（丢弃内部激活）→ FSDP2 `post_forward` 立刻 `reshard` 释放完整权重。
  - **反向**：进入第 $i$ 层反向时，FSDP2 `pre_backward` **只执行一次 `AllGather`** 拉齐完整权重 → 紧接着 AC `unpack_hook` 触发局部重算，**直接复用这份已就绪的完整权重** → 重算完毕立刻在同一份权重上跑完层反向梯度 → FSDP2 `post_backward` 统一 `reshard` 并异步 `ReduceScatter` 梯度。全反向阶段每层仅 1 次 `AllGather`。
- **错误顺序：`FSDP2` 在内、`AC` 在外（先 `fully_shard`，再用 `checkpoint_wrapper` 包裹外层）**
  - **反向灾难（Double AllGather）**：反向触达该层时，外层 AC 先启动重算，重算再次走入内层 FSDP2 的 `pre_forward` → **第 1 次 `AllGather`** → 跑完重算后触碰内层 FSDP2 `post_forward` → **`reshard` 当场把刚拉来的权重扔掉** → 几微秒后真正执行该层反向算子，触发 FSDP2 `pre_backward` → **被迫发起第 2 次 `AllGather`** 重新拉取同一层权重。这不仅让反向权重通信量翻倍，还会破坏 FSDP2 的跨层预取流水线。

![FSDP2 与 AC 正误包裹顺序（单次 vs 双重反向 AllGather）、PP 1F1B 跨 Stage 异构 AC 分配与 MoE EP / TP+SP 耦合边界](./assets/ac-09-distributed-fsdp2-pp-ep-coupling.svg)

下面给出符合 PyTorch 2.x 与 TorchTitan 主干约定的标准初始化顺序（务必统一使用非重入模式 `CheckpointImpl.NO_REENTRANT`）：

```python title="fsdp2_ac_canonical_order.py"
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import fully_shard

def wrap_model_ac_then_fsdp2(model, dp_mesh, block_cls):
    # 1. 先在内部对每个 Transformer Block 套非重入 AC（或 SAC / torch_remat）
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(
            m, checkpoint_impl=CheckpointImpl.NO_REENTRANT
        ),
        check_fn=lambda m: isinstance(m, block_cls),
    )
    # 2. 再自底向上在外层施加 FSDP2 fully_shard，确保反向重算与反传复用单次 AllGather
    for layer in model.layers:
        fully_shard(layer, mesh=dp_mesh, reshard_after_forward=True)
    fully_shard(model, mesh=dp_mesh, reshard_after_forward=True)
    return model
```

当 HBM 余量较充裕、但跨节点 FSDP 通信成为主要瓶颈时，也可以针对部分层关闭 `reshard_after_forward=False`（退化为 ZeRO-2 风格）或配合 HSDP 仅在机内 NVLink 域重分片，直接省去反向那一次 `AllGather`。

### 4.3 Pipeline Parallelism 1F1B 的非对称显存压力与异构 AC 分配

在流水线并行（PP）的 1F1B 调度下，不同 Stage 同时滞留在显存中的在途（in-flight）micro-batch 激活数量存在严重的线性倾斜：

- 对于标准 1F1B（虚拟流水段 $v = 1$），Stage $r \in \{0, \dots, p-1\}$ 在首个反向回传释放激活前，必须连续发射并暂存 **$p - r$ 个 micro-batch** 的前向激活：Stage 0 承受 $p$ 倍单微批激活峰值，而末段 Stage $p-1$ 仅滞留 $1$ 个 micro-batch。
- 对于 Interleaved 1F1B（VPP，$v > 1$），rank $r$ 的 warmup 块数为 $n_{\text{warmup}}(r) = \min\big(2(p - r - 1) + (v - 1)p,\; m \cdot v\big)$，Stage 0 依然承受全流水线最高的激活驻留压力（首尾计算与显存失衡的定量拆解见站内 [流水线并行负载均衡：NoopTransformerLayer 与非对称切分](/post/pipeline-parallel-load-balance-noop-layer)）。

如果在所有 PP Stage 上按统一参数开启相同的 Full AC，就会出现两头不讨好的浪费：Stage 0 刚刚不 OOM，Stage $p-1$ 却空出几十 GiB 闲置 HBM，同时白白多跑了 $33\%$ 的重算，且末段还要叠加大词表 LM Head 与 Cross-Entropy，容易把末段拖成整条流水线的最慢短板（straggler）。

更合理的工程做法是**按 Stage 梯度化配置 AC**：

- **Stage 0 与前段 Stage**：配置最激进的重计算策略（如更高比例的 `block` 层数、叠加 `moe_act`/`mla_up_proj` 选择性重算，或配合 `offload_block_input`）。
- **中段 Stage**：逐步放宽重算层数或退回轻量的模块级 Selective Recompute。
- **末段 Stage $p-1$**：由于在途 micro-batch 最少且本身计算负载偏重（LM Head + Loss），尽量关闭或最小化 Transformer 层重算，把显存换给步时提速，顺带拉平各 Stage 间的 1F1B 节拍。

```mermaid
%% caption: 1F1B 流水线按在途 micro-batch 压力梯度配置各 Stage 重计算策略
flowchart LR
    S0["Stage 0 (在途 p 个微批)"] --> S1["Stage 1..p-2 (在途 p-r 个微批)"]
    S1 --> SL["Stage p-1 (在途 1 个微批 + LM Head)"]
    S0 -.-> P0["高比例 Block AC + Input Offload"]
    S1 -.-> P1["逐级递减 Block / 模块级 Selective"]
    SL -.-> PL["最小化或关闭 AC，压低尾段短板耗时"]
```

### 4.4 MoE Expert Parallelism：为什么绝不轻易重算 All-to-All

在稀疏 MoE 训练中，一个 MoE 层的完整路径是：

$$
\text{Router Gate + Top-}K \;\longrightarrow\; \text{Token Permute + EP All-to-All Dispatch} \;\longrightarrow\; \text{Experts (w13} \to \text{SwiGLU} \to \text{w2)} \;\longrightarrow\; \text{EP All-to-All Combine + Unpermute}
$$

对 MoE 层设计重计算策略必须守住两条红线：

1. **绝不轻易重放跨节点 `All-to-All` Dispatch / Combine**：EP `All-to-All` 往往跨越机间 IB/RoCE/HCCS 网络，既受网络带宽限制，又受专家负载不均带来的长尾同步拖累。如果把整块 MoE 层包进粗糙的 Full AC，反向重算时会平白多出一次完整的前向 Dispatch + Combine 通信，通信暴露时间远高于省下那点显存的收益。
2. **必须锁定前向的 Top-$K$ 路由决策**：即使重算路由前的 Norm，也不能让重算阶段因浮点非确定性或归约顺序差异重新算出不同的 Top-$K$ 专家索引，否则反向梯度会回传到错误的专家权重，直接破坏数值正确性。

基于这两条约束，Megatron-Core 的 `recompute_modules`（推荐 `layernorm` + `moe_act` + `mla_up_proj`，慎开整块 `moe`）与 TorchTitan 的 `DefaultActivationRematConfig`（强制保存 `routing_decision` 与 `ep_communication`，仅重算 `routed_experts.w13` 与区域外 SwiGLU）采用同一切分原则：**重算本地高膨胀激活与廉价算子，保留跨卡 EP 通信结果与路由索引。**

---

## 5. 重计算与 CPU Offload / 昇腾 NPU Swap 的定量选型与混合编排

当开启模块级 Selective Recompute 后显存仍然不够，工程师通常面临一个关键抉择：**是继续加码重计算（走向 Full AC，牺牲算力），还是把保留下来的昂贵激活异步卸载到 Host 锁页内存（CPU Offload / 昇腾 NPU Swap，借用 PCIe/HCCS 带宽换取零额外 FLOPs）？**

关于异步 DMA 拷贝流、锁页缓冲、`record_stream` 多流滞留修复以及昇腾 MindSpeed `--swap-attention` 的四态 `SwapTensor` 底层实现，站内已在 [PyTorch H2D/D2H 异步传输与 CPU Offload 机制](/post/pytorch-async-transfer-cpu-offload-pipeline) 与 [昇腾 NPU 显存分层与排障实践](/post/ascend-npu-memory-tuning) 中完整拆解；本节聚焦**重计算与卸载之间的定量切换判据和混合流水编排**。

### 5.1 重算耗时与搬运暴露耗时的定量判据

针对单个候选激活（字节数 $B_{\text{act}}$，前向生成计算量 $\text{FLOPs}_{\text{op}}$），比较两种方案给整步壁钟时间带来的**净增量**：

- **选择重计算的暴露耗时**：重算直接占用设备计算单元，几乎无法与同层反向计算重叠，净增耗时为：
  $$
  T_{\text{recomp}} = \frac{\text{FLOPs}_{\text{op}}}{\text{MFU}_{\text{op}} \cdot \text{Peak}} \quad \text{（访存受限算子则按 } \frac{B_{\text{HBM,rw}}}{\text{BW}_{\text{HBM}}} \text{ 估算）}
  $$
- **选择异步 Offload / Swap 的暴露耗时**：在独立拷贝流与提前 $k$ 层预取流水下，前向 D2H 可与相邻层前向窗口 $T_{\text{fwd,overlap}}$ 重叠，反向 H2D 可与相邻层反向窗口 $T_{\text{bwd,overlap}}$ 重叠。只有超出重叠窗口的部分才会暴露为步时停顿：
  $$
  T_{\text{swap}} = \max\!\left(0,\; \frac{B_{\text{act}}}{\text{BW}_{\text{D2H}}} - T_{\text{fwd,overlap}}\right) + \max\!\left(0,\; \frac{B_{\text{act}}}{\text{BW}_{\text{H2D}}} - T_{\text{bwd,overlap}}\right)
  $$

直接对比 $T_{\text{recomp}}$ 与 $T_{\text{swap}}$ 就能划出清晰的工程边界：

- **情形 A（PCIe/HCCS 带宽充裕、$T_{\text{swap}} \approx 0$）**：以 H100 PCIe Gen5 x16 实测单向有效带宽 $\text{BW} \approx 52\,\text{GB/s}$ 为例，若单层待卸载的昂贵激活（如 Attention 输出与主干投影输入）共 $B_{\text{act}} = 256\,\text{MB}$，单向传输耗时仅 $4.9\,\text{ms}$；只要相邻层前向计算时间 $T_{\text{fwd,overlap}} \ge 5\,\text{ms}$，前向 D2H 与反向 H2D（反向时间约为前向 $2\times$）均可被完全掩盖，$T_{\text{swap}} \approx 0 \ll T_{\text{recomp}}$。此时异步 Offload 严格优于继续加码 Full AC。
- **情形 B（带宽受限或超小 Batch、$T_{\text{swap}} > T_{\text{recomp}}$）**：在 8 卡共享 PCIe Gen4 通道的节点上，多卡并发卸载时单卡有效带宽可能跌至 $16\text{--}20\,\text{GB/s}$。若试图把单层 $512\,\text{MB}$ 的低算力 SwiGLU/Norm 激活全量 Swap，单向耗时高达 $25\text{--}32\,\text{ms}$；而单层前向计算仅 $12\,\text{ms}$，每层前向就会暴露 $13\text{--}20\,\text{ms}$ 纯等待气泡。相比之下，在 HBM3 上现场重算一次 RMSNorm + SwiGLU 只需不到 $0.5\,\text{ms}$，$T_{\text{recomp}} \ll T_{\text{swap}}$，此时必须交给 Selective Recompute。

### 5.2 混合流水线编排与选型决策矩阵

在大规模长上下文训练的实际部署中，Selective Recompute 与 Async Offload / Swap 按算术强度分层配合：

![重计算耗时与异步 Offload/Swap 暴露耗时定量选型流程及三层混合显存优化防线](./assets/ac-10-recompute-vs-offload-hybrid.svg)

1. **第一层防线（必开）：FlashAttention + 廉价算子 Selective Recompute**。先用 FlashAttention 消掉 $O(s^2)$ 矩阵，再用模块级或区域级 SAC 丢弃 RMSNorm、SwiGLU、MLA 上投影等高字节/低算力激活。这一步几乎零带宽占用、算力损耗控制在 $5\%$ 左右，即可砍掉半数以上激活显存。
2. **第二层防线（带宽换算力）：高算力激活异步 Offload / NPU Swap**。当显存仍不足以容纳目标序列长度时，优先对剩余高算力模块的保留激活（如 Attention 主输出、大型 GEMM 输入，或 TorchTitan `ActivationStore` 中的 `offload_regions` / `offload_block_input`，以及昇腾 `Ascend/MindSpeed` 的 `--swap-attention` 配合 FlashAttention 与 `CPU_AFFINITY_CONF` NUMA 绑核）启用异步双流卸载，确保每层卸载字节数压在 $B_{\text{act}} \le \text{BW}_{\text{D2H}} \cdot T_{\text{fwd}}$ 以内。
3. **第三层防线（极端显存受限）：叠加 Full/Partial AC + `offload_block_input` 或激活量化保存**。在超长上下文（64K–256K）或大 PP 深度下，即便开启全层重算，光 $L$ 层边界输入 $L \cdot 2sbh$（乘以 Stage 0 的 $p$ 个在途 micro-batch）也可能吃掉数十 GiB 显存。此时可把 Full/Partial AC 与边界输入异步卸载（`offload_block_input=True`）叠加，或将保留激活以 FP8 块级量化格式暂存（如 DeepSeek-V3 §3.4 的细粒度 FP8 激活存储，或 TorchTitan `ActivationRematConfig.quantization` 的 `Float8Blockwise128Quantizer`，需验证精度容差）。

下表汇总了五类典型训练工况下的工程选型路径：

| 训练工况 | 首选策略组合 | 关键参数与边界注意 |
| :--- | :--- | :--- |
| **中小模型 / 短上下文（4K–8K），显存略紧** | 模块级 Selective（`layernorm` + `moe_act`）或少量层 Partial `block` | 避免整层 Full AC 白损 $33\%$ 算力；优先确认 FlashAttention 已生效 |
| **稠密大模型 + FSDP2 + `torch.compile`** | Auto-SAC（`activation_memory_budget`）或 `torch_remat` 区域配置 | 严守 `TP → AC → compile → FSDP2` 顺序防双 AllGather；先扫 `budget = 0.7 → 0.5 → 0.3` 实测步时 |
| **大规模 MoE + MLA（64K 以下）** | Selective Recompute（`layernorm`, `mla_up_proj`, `moe_act` / `routed_experts.w13`） | 锁定路由索引、严禁重放跨节点 EP `All-to-All`；按需配合 FP8 激活存储 |
| **深度 PP 1F1B（$p \ge 4$）** | Stage 异构 AC（Stage 0 重、末 Stage 轻） | 利用末段在途微批少的特点省下重算耗时，同时缓解 LM Head 短板 |
| **超长上下文（64K–256K）或单机显存极紧** | Selective/Full AC + 异步 CPU Offload / MindSpeed `--swap-attention` | 核算 $B_{\text{act}} / \text{BW}_{\text{D2H}} \le T_{\text{fwd}}$，开启 NUMA 绑核，外层套 `saved_tensors_hooks` 时显式配置 `respect_saved_tensors_hooks` |

---

## 6. 参考文献

1. Tianqi Chen, Bing Xu, Chiyuan Zhang, Carlos Guestrin. **[Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)**. arXiv:1604.06174, 2016. — 提出分段激活重计算与 $O(\sqrt{N})$ 显存上界理论，对应第 3.1 节分段推导。
2. Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, Bryan Catanzaro. **[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)**. MLSys 2023 / arXiv:2205.05198, 2022. — 给出单层 Transformer 激活显存精确账本 $sbh(34 + 5\frac{as}{h})$、序列并行（SP）切分与 Selective Activation Recomputation，对应第 1.2 节与第 3.3 节。
3. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024 (Section 3.4). — 阐述 MLA + MoE 架构下重算 RMSNorm、MLA 上投影与 SwiGLU 并结合细粒度 FP8 保存激活的实践方案，对应第 1.3 节、第 3.3 节与第 5.2 节。
4. PyTorch Upstream Source (`pytorch/pytorch`, commit `71e4e4f5`). **[`torch/utils/checkpoint.py`](https://github.com/pytorch/pytorch/blob/71e4e4f51f19858ece5de4e5046aff6c0fb35efe/torch/utils/checkpoint.py)**、**[`torch/distributed/algorithms/_checkpoint/checkpoint_wrapper.py`](https://github.com/pytorch/pytorch/blob/71e4e4f51f19858ece5de4e5046aff6c0fb35efe/torch/distributed/algorithms/_checkpoint/checkpoint_wrapper.py)** 与 **[`torch/_functorch/partitioners.py`](https://github.com/pytorch/pytorch/blob/71e4e4f51f19858ece5de4e5046aff6c0fb35efe/torch/_functorch/partitioners.py)**. GitHub, 2026. — 对应第 2.2–2.4 节 `CheckpointFunction` vs `_checkpoint_without_reentrant`、第 3.4 节 `CheckpointPolicy` / `__torch_dispatch__` 与第 3.5 节 `min_cut_rematerialization_partition` 及背包求解器实现。
5. NVIDIA Megatron-LM (`NVIDIA/Megatron-LM`, commit `30968f9b`). **[`megatron/core/transformer/transformer_config.py`](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/transformer/transformer_config.py)**、**[`megatron/core/activation_policy/recompute/checkpointing.py`](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/activation_policy/recompute/checkpointing.py)** 与 **[`megatron/core/activation_policy/recompute/recompute.py`](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/activation_policy/recompute/recompute.py)**. GitHub, 2026. — 对应第 3.1–3.3 节与第 4.1 节 `recompute_modules`、`uniform`/`block` 模式、`CheckpointWithoutOutput` 与 `distribute_saved_activations` 实现。
6. PyTorch TorchTitan (`pytorch/torchtitan`, commit `e57a7673`). **[`torchtitan/distributed/activation_remat.py`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/activation_remat.py)** 与 **[`torchtitan/distributed/ACTIVATION_REMAT.md`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/ACTIVATION_REMAT.md)**. GitHub, 2026. — 对应第 3.2 节、第 3.4 节与第 4.2 节 `torch_remat` 语义区域配置、`DefaultActivationRematConfig`、`BlockRematOverride` 及与 FSDP2 / `ActivationStore` 协同设计。
7. Ascend MindSpeed (`Ascend/MindSpeed`, commit `b2d2e775`). **[MindSpeed Memory & Swap Documentation](https://github.com/Ascend/MindSpeed/tree/b2d2e775865c758fde4084d3c0aef8f5abd2bd53/docs/zh/features)**. GitHub, 2026. — 对应第 5 节昇腾 NPU `--swap-attention` 与选择性重计算的协同配置边界。
