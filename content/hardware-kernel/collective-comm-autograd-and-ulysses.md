---
title: "集合通信的自动微分对偶与 DeepSpeed-Ulysses 序列并行剖析"
subtitle: "从跨 rank 线性伴随算子与 Ring 通信量账本出发，拆解 Megatron TP/SP 算子对、Ulysses 两次 All-to-All 与 2D USP 混合切分"
date: "2026-12-20"
updated: "2026-12-20"
category: "hardware-kernel"
keywords: ["集合通信", "All-to-All", "DeepSpeed-Ulysses", "Context Parallelism", "Megatron"]
summary: "分布式训练框架必须为集合通信手写反向传播。本文把集合通信建模为跨 rank 线性算子并统一推导五大原语的伴随对偶与单卡发送流量，结合 Megatron-LM 与 DeepSpeed 主干源码剖析 TP/SP 算子替换、DeepSpeed-Ulysses 两次 All-to-All 的通信缩放优势及 2D USP 混合边界。"
featured: false
---

单卡训练中，PyTorch Autograd 会自动追踪每个张量算子并生成反向计算图。进入多卡模型并行或上下文并行后，`torch.distributed` 下的 `all_reduce`、`all_gather`、`reduce_scatter` 与 `all_to_all` 属于跨进程通信原语，底层直接修改预分配缓冲区，对原生自动微分引擎不可见。分布式框架因此必须用自定义 `torch.autograd.Function`（或在图编译路径下通过 `torch.library.custom_op` 注册梯度）为每次前向通信显式配对反向通信。

工程笔记中对这些反向算子与通信量公式常出现三类混淆：把 `AllReduce` 的反向无条件等同于 `Identity`，忽略下游分支是否独立；在 Ring 通信量表里漏掉 `AllReduce` 的系数 $2$，误以为 Megatron 的 TP+SP 相比纯 TP 省掉一半通信量；或把纯 TP 反向阶段的两次 `AllReduce` 错归到行并行层。本文从线性伴随算子出发统一推导五大集合通信的前反向对偶与精确流量账本，再对照最新上游源码，把这套对偶机制落到 Megatron TP/SP 与 DeepSpeed-Ulysses 序列并行中。

> [!NOTE] 本文源码核验基线
> 文中引用的开源实现与参数语义均核对自上游主干快照：`NVIDIA/Megatron-LM`（`megatron/core/tensor_parallel/mappings.py`，commit `750f75b`，2026-12-20）、`deepspeedai/DeepSpeed`（`deepspeed/sequence/layer.py`，commit `d37cb28`，2026-12-18）以及 `feifeibear/long-context-attention`（`yunchang/hybrid/attn_layer.py` 与 `yunchang/comm/all_to_all.py`，commit `72df7da`，2026-11-26）。

---

## 1. 为什么集合通信需要手写 `backward`：线性伴随算子视角

### 1.1 Autograd 与图编译为什么看不见通信依赖

在 PyTorch 急切执行（Eager）模式下，`torch.distributed.all_reduce(x)` 与 `all_to_all_single(out, inp)` 直接调用 NCCL 等通信库读写显存，不会向 Autograd 计算图写入 `grad_fn`。如果直接在前向代码里调用底层通信 API，反向传播要么在原地修改处触发版本冲突，要么直接断掉梯度链路。

即便切到 `torch.compile`，这个问题依然存在。`deepspeedai/DeepSpeed` 在 `deepspeed/sequence/layer.py` 中明确记录了这一陷阱：若前端函数先分配 `output = torch.empty_like(input)`，再通过副作用通信算子填充 `output`，编译器内联前向函数后会判定 `output` 与 `input` 之间没有数据依赖，导致前向结果完全正确，但上游梯度静默归零。DeepSpeed 在图编译路径中因此用 `@torch.library.custom_op("deepspeed::dim_zero_all_to_all")` 配合 `register_autograd` 把通信注册为不透明算子，使追踪器直接绑定其反向规则。

### 1.2 用块矩阵伴随 $A^\top$ 统一推导反向算子

虽然集合通信跨越多个进程，但常见训练原语（`Broadcast`、`Reduce`、`AllReduce`、`AllGather`、`ReduceScatter`、`All-to-All`）在数学上全部都是**线性算子**——它们只对各 rank 的张量执行复制、重排或求和，不涉及非线性映射。

设通信组包含 $P$ 个 rank，编号为 $r \in \{0, 1, \dots, P-1\}$。把所有 rank 的输入张量按序拼成一个全局列向量 $\mathbf{x} = [\mathbf{x}_0^\top, \dots, \mathbf{x}_{P-1}^\top]^\top$，输出拼成 $\mathbf{y} = [\mathbf{y}_0^\top, \dots, \mathbf{y}_{P-1}^\top]^\top$。前向集合通信可以写成固定的块矩阵乘法：

$$
\mathbf{y} = A \mathbf{x}
$$

设全局标量损失函数为 $\mathcal{L}$，各 rank 从下游收到的输出梯度为 $\mathbf{g} = [\mathbf{g}_0^\top, \dots, \mathbf{g}_{P-1}^\top]^\top$，其中 $\mathbf{g}_r = \frac{\partial \mathcal{L}}{\partial \mathbf{y}_r}$。由链式法则和内积守恒，损失的一阶微分满足：

$$
\mathrm{d}\mathcal{L} = \langle \mathbf{g}, \mathrm{d}\mathbf{y} \rangle = \langle \mathbf{g}, A\,\mathrm{d}\mathbf{x} \rangle = \langle A^\top \mathbf{g}, \mathrm{d}\mathbf{x} \rangle
$$

由此直接得到所有集合通信的统一反向公式（向量-雅可比积，VJP）：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = A^\top \mathbf{g}
$$

前向通信矩阵 $A$ 的转置（线性伴随算子）$A^\top$，唯一决定了反向传播应当执行的集合通信原语。

---

## 2. 五大集合通信的反向对偶与精确通信量账本

### 2.1 用 $A^\top$ 逐一推导五组对偶关系

下面直接写出五大原语的块矩阵 $A$ 与转置 $A^\top$，并厘清两处最容易混淆的语义边界。设单个张量或分片维度为 $m$，$I_m$ 为 $m \times m$ 单位矩阵，$\mathbf{1}_P \in \mathbb{R}^{P}$ 为全 $1$ 列向量。

1. **`Broadcast` $\leftrightarrow$ `Reduce(Sum)`（以及 `Copy` $\leftrightarrow$ `AllReduce(Sum)`）**
   - `Broadcast` 把根节点 $\mathbf{x}_{\mathrm{root}} \in \mathbb{R}^m$ 复制给全部 $P$ 个 rank，映射矩阵为 $A = \mathbf{1}_P \otimes I_m = [I_m, \dots, I_m]^\top$。
   - 转置为 $A^\top = \mathbf{1}_P^\top \otimes I_m = [I_m, \dots, I_m]$，即 $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_{\mathrm{root}}} = \sum_{r=0}^{P-1} \mathbf{g}_r$，语义为将所有 rank 的梯度求和并归约到根节点，即 **`Reduce(Sum)`**。反之，`Reduce(Sum)` 的伴随是 **`Broadcast`**。
   - 当输入 $\mathbf{x}$ 本身已在每个 rank 各自保存了一份副本（如 Megatron 进入张量并行域前的 `_CopyToModelParallelRegion`），前向无需通信（局部 `Identity`），但每个 rank 的下游计算分支互不相同。反向时必须把 $P$ 条分支的局部梯度求和并同步回全部 rank，因此反向操作是 **`AllReduce(Sum)`**。

2. **`AllReduce(Sum)`：必须区分「独立下游」与「副本下游」**
   - `AllReduce(Sum)` 把各 rank 输入求和并广播给全部 rank：$\mathbf{y}_r = \sum_{j=0}^{P-1} \mathbf{x}_j$。块矩阵为 $A = (\mathbf{1}_P \mathbf{1}_P^\top) \otimes I_m$，这是一个对称矩阵（$A^\top = A$）。
   - **情况 A（下游分支互异）**：如果各 rank 拿到 $\mathbf{y}_r$ 后分别计算不同的下游子图（如各自计算局部损失 $\mathcal{L}_r(\mathbf{y}_r)$，总损失 $\mathcal{L} = \sum_r \mathcal{L}_r$），那么各 rank 回传的局部梯度 $\mathbf{g}_r$ 互不相同。由 $A^\top = A$，反向必须再做一次 **`AllReduce(Sum)`** 才能得到 $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \sum_{r=0}^{P-1} \mathbf{g}_r$。
   - **情况 B（下游复制，即 Megatron TP 语境）**：在张量并行输出端，`AllReduce(Sum)` 产出的是同一个逻辑变量 $\mathbf{y}$ 在 $P$ 张卡上的完全相同副本。下游（例如复制执行的 LayerNorm 或残差加法）在每张卡上产生完全相同的总梯度 $\mathbf{g}_{\mathrm{global}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}}$。此时 $\mathbf{y} = \sum_j \mathbf{x}_j$ 对单卡输入 $\mathbf{x}_i$ 的导数为 $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \mathbf{g}_{\mathrm{global}} \cdot I_m = \mathbf{g}_{\mathrm{global}}$。由于每张卡已经持有完整 $\mathbf{g}_{\mathrm{global}}$，反向只需零通信直通（**`Identity`**）。如果在这种语境下再做一次 `AllReduce(Sum)`，梯度会被错误放大 $P$ 倍。

3. **`AllGather` $\leftrightarrow$ `ReduceScatter(Sum)`（或副本下游下的 `Split`）**
   - `AllGather` 把各 rank 的分片 $\mathbf{x}_i \in \mathbb{R}^m$ 拼接成完整张量 $\mathbf{y}_r = [\mathbf{x}_0; \dots; \mathbf{x}_{P-1}] \in \mathbb{R}^{Pm}$ 并交给所有 rank，块矩阵为 $A = \mathbf{1}_P \otimes I_{Pm}$。
   - 转置为 $A^\top = \mathbf{1}_P^\top \otimes I_{Pm}$。记 rank $r$ 收到的下游梯度按块拆分为 $\mathbf{g}_r = [\mathbf{g}_{r,0}; \dots; \mathbf{g}_{r,P-1}]$，则 rank $i$ 所需的输入梯度为：
     $$
     \frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \sum_{r=0}^{P-1} \mathbf{g}_{r,i}
     $$
     先把所有 rank 在第 $i$ 段的梯度求和，再把第 $i$ 段交给 rank $i$，这正是 **`ReduceScatter(Sum)`**。
   - 同样需要区分下游是否复制：如果 `AllGather` 之后进入的是张量并行等分叉计算（各 rank 的 $\mathbf{g}_r$ 是局部偏导贡献），反向必须做 **`ReduceScatter(Sum)`**；如果下游在所有 rank 上完全复制（每张卡收到的 $\mathbf{g}_r$ 都是相同的总梯度 $\mathbf{g}_{\mathrm{global}}$），反向只需本地切出第 $i$ 段（**`Split`**），零通信即可完成。

4. **`ReduceScatter(Sum)` $\leftrightarrow$ `AllGather`**
   - `ReduceScatter(Sum)` 的前向矩阵 $A = \mathbf{1}_P^\top \otimes I_{Pm}$ 恰好是 `AllGather` 矩阵的转置。
   - 取转置得 $A^\top = \mathbf{1}_P \otimes I_{Pm}$：各 rank 持有分片梯度 $\mathbf{g}_i \in \mathbb{R}^m$，反向拼接成完整梯度 $[\mathbf{g}_0; \dots; \mathbf{g}_{P-1}]$ 分发给所有 rank，即 **`AllGather`**。

5. **`All-to-All` $\leftrightarrow$ 逆向 `All-to-All`（自对偶）**
   - 把 rank $r$ 的本地张量切成 $P$ 份 $[\mathbf{x}_{r,0}; \dots; \mathbf{x}_{r,P-1}]$，前向 `All-to-All` 把 $\mathbf{x}_{r,j}$ 发给 rank $j$ 的第 $r$ 个槽位，输出满足 $\mathbf{y}_{j,r} = \mathbf{x}_{r,j}$。
   - 在全局视角下，这是一个块置换矩阵 $\Pi$（等价于对 $P \times P$ 分块矩阵做转置 $Y = X^\top$）。置换矩阵满足正交性 $\Pi^\top = \Pi^{-1}$。
   - 等长切分时，$\Pi$ 是对合矩阵（$\Pi^2 = I$），反向直接执行一次相同的 **`All-to-All`**；不等长切分（`all_to_all_v`，常见于 MoE 路由或非整除头数场景）时，$\Pi^\top = \Pi^{-1}$ 对应把前向的 `input_split_sizes` 与 `output_split_sizes` 互换后再执行一次 **`All-to-All`**。

![分布式集合通信的线性伴随对偶关系、4-rank 数据分片示意与 Ring 单卡发送量对照](./assets/collective-autograd-duality-matrix.svg)

### 2.2 统一口径下的精确通信量账本

计算通信耗时时，必须同时明确两个口径，否则公式很容易差出一个 $P$ 倍或 $2$ 倍：

1. **流量口径**：现代高速互连（NVLink、InfiniBand、RoCE）均为全双工链路，发送与接收并行进行。工程上统一以**单 rank 单向发送流量 $V_{\mathrm{send}}$** 衡量通信时间：$T_{\mathrm{bw}} = V_{\mathrm{send}} / B_{\mathrm{link}}$（这也与 NCCL `busbw` 换算口径一致）。
2. **张量尺度口径**：明确区分**全局未切分张量大小 $M$** 与**单 rank 局部张量大小 $S_{\mathrm{local}}$**。在 `AllGather` / `ReduceScatter` / `AllReduce` 中，完整张量大小为 $M$，分片大小为 $m = M/P$；而在 `All-to-All` 中，若每张卡原本持有的局部张量大小为 $S_{\mathrm{local}}$，切成 $P$ 份后只需把其中 $P-1$ 份发给其余 rank，因此每卡发送量为 $\frac{P-1}{P} S_{\mathrm{local}}$。

按 Ring（或带宽最优流水线）算法，五大原语的单卡发送流量汇总如下：

| 集合通信原语 | 输入 / 输出（单 rank） | 单卡发送量 $V_{\mathrm{send}}$（精确） | $P \to \infty$ 极限 | 相对倍率（同为 $M$ 口径） | $M = 1\text{ GiB}, P = 8$ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `AllGather` | $M/P \to M$ | $\dfrac{P-1}{P} M$ | $M$ | $1\times$ | $896\text{ MiB}$ |
| `ReduceScatter` | $M \to M/P$ | $\dfrac{P-1}{P} M$ | $M$ | $1\times$ | $896\text{ MiB}$ |
| `AllReduce` | $M \to M$ | $2 \cdot \dfrac{P-1}{P} M$ | $2M$ | $2\times$ | $1792\text{ MiB}$ |
| `Broadcast` / `Reduce` | root $M$ / 全员 $M$ | $\approx \dfrac{P-1}{P} M$（大消息流水线） | $\approx M$ | $1\times$ | $\approx 896\text{ MiB}$ |
| `All-to-All`（一般） | $S_{\mathrm{local}} \to S_{\mathrm{local}}$ | $\dfrac{P-1}{P} S_{\mathrm{local}}$ | $S_{\mathrm{local}}$ | — | — |
| `All-to-All`（全局 $M$ 已分片，$S_{\mathrm{local}} = M/P$） | $M/P \to M/P$ | $\dfrac{P-1}{P^2} M$ | $M/P \to 0$ | $1/P$ | $112\text{ MiB}$ |

> [!WARNING] 两处高频笔误勘误
> 1. **`AllReduce` 的系数 $2$**：Ring-AllReduce 由一轮 `ReduceScatter`（发送 $\frac{P-1}{P}M$）和一轮 `AllGather`（发送 $\frac{P-1}{P}M$）串联而成，单卡发送总量为 $2\frac{P-1}{P}M$。不少速查表在精确公式列漏写了系数 $2$，只写成了 $\frac{P-1}{P}M$。
> 2. **`Broadcast` / `Reduce` 的算法前提**：朴素二项树（Binomial Tree）下，根节点需要发出 $\lceil \log_2 P \rceil M$，延迟最优（$O(\log_2 P)$）但根节点带宽受限；针对大张量，NCCL 等通信库采用双二叉树流水线或 Scatter + AllGather（Van de Geijn 算法），将有效单卡发送流量压到 $\frac{P-1}{P}M$ 至 $M$ 量级。

当 $P \ge 8$ 时，系数 $\frac{P-1}{P}$ 已达 $0.875$（$P=16$ 时为 $0.9375$，$P=64$ 时为 $0.984$）。这意味着对于 `AllReduce`、`AllGather` 与 `ReduceScatter`，单卡通信量很快饱和在 $2M$ 或 $M$，继续扩大并行度无法摊薄单卡流量；只有当输入本身已按 $P$ 切分（$S_{\mathrm{local}} = M/P$）且通信原语为 `All-to-All` 时，单卡发送量 $\frac{P-1}{P^2}M$ 才会随 $P$ 增大而按 $1/P$ 下降。

---

## 3. 对偶算子在 Megatron TP 与 TP+SP 中的真实落点

### 3.1 `NVIDIA/Megatron-LM` `mappings.py` 全量算子对照

核对 `NVIDIA/Megatron-LM` 主干 `megatron/core/tensor_parallel/mappings.py`（commit `750f75b`），框架把第 2 节推导的全部对偶关系封装成了一组 `torch.autograd.Function` 类：

| Autograd 类名 | `forward` 操作 | `backward` 操作 | 典型使用场景 |
| :--- | :--- | :--- | :--- |
| `_CopyToModelParallelRegion`（算子 $f$） | `Identity`（零通信） | `AllReduce(Sum)` | 纯 TP 下进入列并行层（`QKV`、`fc1`） |
| `_ReduceFromModelParallelRegion`（算子 $g$） | `AllReduce(Sum)` | `Identity`（零通信） | 纯 TP 下退出行并行层（`W_O`、`fc2`） |
| `_ScatterToModelParallelRegion` | 本地按末维 `Split` | 末维 `AllGather` | 将完整张量切入行并行层 |
| `_GatherFromModelParallelRegion` | 末维 `AllGather` | 本地按末维 `Split` | 汇集列并行输出至复制下游 |
| `_ScatterToSequenceParallelRegion` | 本地按首维 `Split` | 首维 `AllGather` | 进入序列并行域 |
| `_GatherFromSequenceParallelRegion` | 首维 `AllGather` | `ReduceScatter` 或 `Split` | TP+SP 下进入列并行层（由 `tensor_parallel_output_grad` 控制） |
| `_ReduceScatterToSequenceParallelRegion` | 首维 `ReduceScatter(Sum)` | 首维 `AllGather` | TP+SP 下退出行并行层 |
| `_AllGatherFromTensorParallelRegion` | 末维 `AllGather` | 末维 `ReduceScatter(Sum)` | TP 域内跨卡汇集且下游继续分叉 |
| `_AllToAll` | `all_to_all_single` | 互换 split 列表后 `all_to_all_single` | MoE Token 分发与 `sp2hp` / `hp2sp` 重排 |

以下摘录 `mappings.py` 中最具代表性的四个类，其中 `_GatherFromSequenceParallelRegion` 直观印证了第 2.1 节关于“下游是否复制”的判断逻辑，`_AllToAll` 展示了不等长切分下 `input_split_sizes` 与 `output_split_sizes` 的严格对调：

```python title="megatron/core/tensor_parallel/mappings.py (核心摘录, commit 750f75b)"
class _CopyToModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return input_

    @staticmethod
    def backward(ctx, grad_output):
        return _reduce(grad_output, ctx.group), None


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group, ordered=False):
        if ordered:
            return ordered_all_reduce(input_, group)
        return _reduce(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input_,
        group,
        tensor_parallel_output_grad=True,
        output_split_sizes=None,
        use_global_buffer=False,
    ):
        ctx.tensor_parallel_output_grad = tensor_parallel_output_grad
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.use_global_buffer = use_global_buffer
        return _gather_along_first_dim(input_, group, output_split_sizes, use_global_buffer)

    @staticmethod
    def backward(ctx, grad_output):
        # 下游处于 TP 区域时，各 rank 梯度为局部偏导，需 ReduceScatter；
        # 下游为复制计算时，各 rank 梯度已相同，仅需本地 Split。
        if ctx.tensor_parallel_output_grad:
            grad_input = _reduce_scatter_along_first_dim(
                grad_output, ctx.group, ctx.output_split_sizes, ctx.use_global_buffer
            )
        else:
            assert ctx.output_split_sizes is None
            grad_input = _split_along_first_dim(grad_output, ctx.group)
        return grad_input, None, None, None, None


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input, output_split_sizes, input_split_sizes, use_nccl_stream=False):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.use_nccl_stream = use_nccl_stream
        if group.size() == 1:
            return input
        input = input.contiguous()
        if output_split_sizes is None:
            output = torch.empty_like(input)
        else:
            output = input.new_empty(
                size=[sum(output_split_sizes)] + list(input.size()[1:]),
                dtype=input.dtype,
                device=torch.cuda.current_device(),
            )
        torch.distributed.all_to_all_single(
            output,
            input,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return output

    @staticmethod
    def backward(ctx, *grad_output):
        return (
            None,
            _AllToAll.apply(
                ctx.group,
                *grad_output,
                ctx.input_split_sizes,
                ctx.output_split_sizes,
                ctx.use_nccl_stream,
            ),
            None,
            None,
            None,
        )
```

### 3.2 纯 TP 为何每层触发 4 次 `AllReduce`：厘清反向归属

在纯张量并行（Shoeybi et al., `arXiv:1909.08053`）中，一个标准 Transformer 层包含 Attention 和 MLP 两个子块，每个子块都由一个**列并行线性层**（按输出维切分权重 $W = [W_0, \dots, W_{P-1}]$）紧接一个**行并行线性层**（按输入维切分权重 $W = [W_0; \dots; W_{P-1}]$）构成：

- **列并行层（`QKV`、`MLP fc1`）**：输入 $X$ 在各 rank 上保持完整副本，先经过算子 $f$（`_CopyToModelParallelRegion`），再计算局部输出 $Y_i = X W_i$。
  - 前向：$f$ 是 `Identity`，**0 次通信**。
  - 反向：总输入梯度满足 $\frac{\partial \mathcal{L}}{\partial X} = \sum_{i=0}^{P-1} \frac{\partial \mathcal{L}}{\partial Y_i} W_i^\top$。每个 rank 算完自己的局部项 $\frac{\partial \mathcal{L}}{\partial Y_i} W_i^\top$ 后，由 $f$ 的反向触发 **1 次 `AllReduce(Sum)`**。
- **行并行层（`W_O`、`MLP fc2`）**：输入 $X_i$ 天然按特征维切分，各 rank 先算局部乘积 $Z_i = X_i W_i$，再经过算子 $g$（`_ReduceFromModelParallelRegion`）求和得到 $Y = \sum_i Z_i$。
  - 前向：$g$ 触发 **1 次 `AllReduce(Sum)`**。
  - 反向：每个 rank 收到相同的下游总梯度 $\frac{\partial \mathcal{L}}{\partial Y}$，$g$ 的反向是 `Identity`（**0 次通信**），各 rank 直接计算自身所需的输入分片梯度 $\frac{\partial \mathcal{L}}{\partial X_i} = \frac{\partial \mathcal{L}}{\partial Y} W_i^\top$ 与权重梯度 $\frac{\partial \mathcal{L}}{\partial W_i} = X_i^\top \frac{\partial \mathcal{L}}{\partial Y}$。

将 Attention 与 MLP 合并统计，纯 TP 每层的通信位置如下表所示：

| 子模块 | 线性层切分方式 | 前向通信 | 反向通信 |
| :--- | :--- | :--- | :--- |
| `QKV Linear` | Column Parallel（入口挂 $f$） | 无（`Identity`） | **1 × `AllReduce`**（$f$ 反向） |
| `Attention W_O` | Row Parallel（出口挂 $g$） | **1 × `AllReduce`**（$g$ 前向） | 无（`Identity`） |
| `MLP fc1` | Column Parallel（入口挂 $f$） | 无（`Identity`） | **1 × `AllReduce`**（$f$ 反向） |
| `MLP fc2` | Row Parallel（出口挂 $g$） | **1 × `AllReduce`**（$g$ 前向） | 无（`Identity`） |

一个常见误区是认为“行并行层在前向和反向各触发一次 `AllReduce`，列并行层全程无通信”。对照算子 $f$ 与 $g$ 的源码可以确认：**前向的 2 次 `AllReduce` 落在行并行层出口（$g$），反向的 2 次 `AllReduce` 落在列并行层入口（$f$）**，总计每层 4 次 `AllReduce`，单卡总发送流量为：

$$
V_{\mathrm{send}}^{\mathrm{TP}} = 4 \times 2 \cdot \frac{P-1}{P} M = 8 \cdot \frac{P-1}{P} M
$$

### 3.3 TP+SP：用 `AllGather` + `ReduceScatter` 拆解 `AllReduce`

纯 TP 的显存痛点在于 LayerNorm、Dropout 和残差连接位于 TP 域之外：每张卡都保存了完整的序列激活，这部分冗余显存不随并行度 $P$ 缩小。

Megatron-LM 在 `arXiv:2205.05198` 中提出与 TP 绑定的序列并行（Sequence Parallelism, SP）：把 LayerNorm 与 Dropout 的激活沿序列维 $N$ 均分到 $P$ 张卡上（两者均为逐 token 运算，切分序列不影响数值）。为衔接内部的列/行并行线性层，TP+SP 把前后的共轭算子对替换为：

- **进入列并行层**：将 $f$（`Identity` / `AllReduce`）替换为 `_GatherFromSequenceParallelRegion`（前向 **`AllGather`**，反向 **`ReduceScatter`**）。
- **退出行并行层**：将 $g$（`AllReduce` / `Identity`）替换为 `_ReduceScatterToSequenceParallelRegion`（前向 **`ReduceScatter`**，反向 **`AllGather`**）。

对照通信账本可以直接验证一个关键结论：**TP+SP 并没有减少总通信量**。每个 Transformer 层内，前向执行 2 次 `AllGather` + 2 次 `ReduceScatter`，反向同样执行 2 次 `ReduceScatter` + 2 次 `AllGather`，单卡总发送流量为：

$$
V_{\mathrm{send}}^{\mathrm{TP+SP}} = (4 + 4) \times \frac{P-1}{P} M = 8 \cdot \frac{P-1}{P} M = V_{\mathrm{send}}^{\mathrm{TP}}
$$

TP+SP 的真正收益在显存。记微批次为 $b$、序列长度为 $s$、隐藏维为 $h$、注意力头数为 $a$，在 BF16（2 字节）标准激活口径下（`arXiv:2205.05198` Table 1）：

- **无并行单卡激活**：$sbh\left(34 + 5\frac{as}{h}\right)$ 字节。
- **纯 TP（并行度 $P$）**：$sbh\left(10 + \frac{24}{P} + 5\frac{as}{hP}\right)$ 字节，其中未除以 $P$ 的 $10sbh$ 正是两个 LayerNorm 的输入/输出与两处 Dropout mask 的冗余副本。
- **TP+SP（并行度 $P$）**：$sbh\left(\frac{34}{P} + 5\frac{as}{hP}\right)$ 字节，在保持总通信量不变的前提下，把全部层内激活（含使用 FlashAttention 消除 $5as/(hP)$ 项之后占主体的线性激活）严格按 $1/P$ 切分。

但 Megatron SP 存在结构性局限：它强绑定 TP，并且每次进入注意力层前都要做 `AllGather` 拼回完整序列，单卡单层前向通信量始终停留在 $4\frac{P-1}{P} M \approx 4Nd$（设 $b=1$，$M=Nd$），**无法随卡数 $P$ 增大而下降**。当上下文长度 $N$ 扩展到数十万 token 时，这种 $O(N)$ 的恒定单卡通信会迅速成为训练瓶颈。

---

## 4. DeepSpeed-Ulysses：用自对偶 `All-to-All` 做序列并行

### 4.1 核心思路：从序列切分转置为注意力头切分

DeepSpeed-Ulysses（Jacobs et al., `arXiv:2309.14509`）提供了另一条不依赖 TP 切分权重的序列并行路径。观察标准多头注意力（MHA）的数据依赖结构：

- **Token 独立算子**（LayerNorm、QKV 线性投影、$W_O$ 线性投影、MLP、残差连接）：各 token 之间互不依赖，但在隐藏维 $d$ 上需要完整特征。这类算子天然适合**按序列维切分**：单卡持有 $[B, N/P, d]$。
- **核心 Attention 算子**（$\operatorname{softmax}(QK^\top / \sqrt{d_h}) V$）：各注意力头之间完全独立，但每个头内部必须看到完整的序列长度 $N$。这类算子天然适合**按头维切分**：单卡持有 $[B, N, H/P, d_h]$。

如果单卡原本持有序列分片 $[B, N/P, H, d_h]$，要在进入 FlashAttention 前变成 $[B, N, H/P, d_h]$，需要的恰好是一次跨卡转置——**`All-to-All`**。计算完局部注意力后，再执行一次逆向 **`All-to-All`**，即可把 $[B, N, H/P, d_h]$ 还原回 $[B, N/P, H, d_h]$，直接衔接后续的 $W_O$ 与 MLP。

### 4.2 前向与反向完整数据流及 DeepSpeed 源码核验

以 $P = 4$ 张卡、batch size $B$、全局序列长度 $N$、总注意力头数 $H$、单头维度 $d_h$（$d = H d_h$）为例，单层 Attention 的前向与反向路径高度对称：

1. **本地 QKV 投影**：每张卡持有输入切片 $X_{\mathrm{local}} \in \mathbb{R}^{B \times (N/P) \times d}$ 以及完整权重 $W_Q, W_K, W_V$（权重可与 ZeRO / FSDP 正交切分），直接算出本地 $Q, K, V \in \mathbb{R}^{B \times (N/P) \times H \times d_h}$。
2. **第一次 `All-to-All`（Sequence-sharded $\to$ Head-sharded）**：沿头维（`scatter_idx = 2`）切分、沿序列维（`gather_idx = 1`）聚合。通信后每张卡持有 $H/P$ 个注意力头的**完整序列** $Q', K', V' \in \mathbb{R}^{B \times N \times (H/P) \times d_h}$。
3. **本地 FlashAttention**：由于本地已经集齐所负责头的完整序列，直接调用单卡 FlashAttention 或 SDPA，**注意力核内部 0 通信**，得到输出 $O' \in \mathbb{R}^{B \times N \times (H/P) \times d_h}$。
4. **第二次 `All-to-All`（Head-sharded $\to$ Sequence-sharded）**：沿序列维（`scatter_idx = 1`）切分、沿头维（`gather_idx = 2`）聚合，还原为 $O_{\mathrm{local}} \in \mathbb{R}^{B \times (N/P) \times H \times d_h}$，展平为 $[B, N/P, d]$ 送入本地 $W_O$ 与 MLP。
5. **反向传播（`_SeqAllToAll` 自对偶互换）**：依据第 2.1 节的块置换转置性质，反向时先对 $\mathrm{d}O_{\mathrm{local}}$ 执行 `All-to-All`（将 `scatter_idx` 与 `gather_idx` 互换，把梯度从序列切分转回头切分），送入本地 FlashAttention 反向算出 $\mathrm{d}Q', \mathrm{d}K', \mathrm{d}V'$，再对三者各执行一次逆向 `All-to-All` 还原为序列切分梯度 $\mathrm{d}Q, \mathrm{d}K, \mathrm{d}V$，回传至 QKV 投影层。

![DeepSpeed-Ulysses 在 4-rank 下的前向与反向 All-to-All 布局转换及 USP 通信量对比](./assets/deepspeed-ulysses-alltoall-flow.svg)

核对 `deepspeedai/DeepSpeed` 主干 `deepspeed/sequence/layer.py`（commit `d37cb28`），`_SeqAllToAll` 与 `DistributedAttention` 正是按上述对偶关系实现。最新主干同时补齐了两项关键工程细节：一是通过 `num_kv_heads` 按 KV 组而非 Q 头数决定切分（防止 GQA 下把同一组 Q 与 KV 拆散到不同 rank）；二是当 `num_kv_heads >= P` 但不能被 $P$ 整除时自动回退至 `uneven_heads_all2all`（基于 `all_to_all_single` 不等长切分）：

```python title="deepspeed/sequence/layer.py (核心摘录, commit d37cb28)"
class _SeqAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        group,
        input,
        scatter_idx,
        gather_idx,
        batch_dim_idx,
        stream=None,
        handle=None,
        type=None,
        is_fwd=True,
        num_kv_heads=None,
    ):
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        ctx.batch_dim_idx = batch_dim_idx
        ctx.stream = stream
        ctx.handle = handle
        ctx.type = type
        # 在前向 scatter 阶段解析并缓存 num_kv_heads，供反向互换维度时复用
        num_kv_heads = _resolve_kv_heads(
            input, scatter_idx, dist.get_world_size(group), num_kv_heads
        )
        ctx.num_kv_heads = num_kv_heads
        return single_all_to_all(
            input,
            scatter_idx,
            gather_idx,
            batch_dim_idx,
            group,
            async_op=False,
            num_kv_heads=num_kv_heads,
        )

    @staticmethod
    def backward(ctx, *grad_output):
        # 严格利用 All-to-All 自对偶性：互换 scatter_idx 与 gather_idx
        return (
            None,
            _SeqAllToAll.apply(
                ctx.group,
                *grad_output,
                ctx.gather_idx,
                ctx.scatter_idx,
                ctx.batch_dim_idx,
                ctx.stream,
                ctx.handle,
                ctx.type,
                False,
                ctx.num_kv_heads,
            ),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class DistributedAttention(torch.nn.Module):
    def forward(self, query, key, value, batch_dim_idx, *args, **kwargs):
        # GQA 下必须按 KV 头数切分，保证每个 Q 头与其对应的 KV 头落在同一 rank
        num_kv_heads = self.num_kv_heads if self.num_kv_heads is not None else key.shape[2]

        # 第一次 All-to-All: [B, N/P, H, d_h] -> [B, N, H/P, d_h]
        q = _SeqAllToAll.apply(
            self.spg, query, self.scatter_idx, self.gather_idx,
            batch_dim_idx, None, None, "q", True, num_kv_heads,
        )
        k = _SeqAllToAll.apply(
            self.spg, key, self.scatter_idx, self.gather_idx,
            batch_dim_idx, None, None, "k", True, num_kv_heads,
        )
        v = _SeqAllToAll.apply(
            self.spg, value, self.scatter_idx, self.gather_idx,
            batch_dim_idx, None, None, "v", True, num_kv_heads,
        )

        # 本地完整序列 Attention，内部 0 通信
        context = self.local_attn(q, k, v, *args, **kwargs)

        # 第二次 All-to-All: [B, N, H/P, d_h] -> [B, N/P, H, d_h]
        return _SeqAllToAll.apply(
            self.spg, context, self.gather_idx, self.scatter_idx,
            batch_dim_idx, None, None, "o", True, num_kv_heads,
        )
```

### 4.3 精确通信量推导：为什么每卡流量随 $P$ 增大而下降

套用第 2.2 节的统一公式，把全局序列激活大小记为 $M = N d$（设 $B = 1$）。在 Ulysses 进入第一次 `All-to-All` 前，每张卡仅持有局部张量 $S_{\mathrm{local}} = \frac{N}{P} d$。

- **标准 MHA（$H_q = H_{kv} = H$，$d = H d_h$）**：前向需对 $Q, K, V$（3 个张量）和 $O$（1 个张量）共执行 4 个张量的 `All-to-All`，每张卡总发送流量为：
  $$
  V_{\mathrm{send, fwd}}^{\mathrm{Ulysses\text{-}MHA}} = 4 \cdot \frac{P-1}{P} \cdot \frac{N d}{P} = 4 \cdot \frac{P-1}{P^2} N d \approx \frac{4 N d}{P}
  $$
  反向传播对 $\mathrm{d}O, \mathrm{d}Q, \mathrm{d}K, \mathrm{d}V$ 执行完全对称的 4 次传输，因此前向 + 反向合计约 $\frac{8Nd}{P}$。
- **对比 Megatron TP+SP**：每层前向 2 次 `AllGather` + 2 次 `ReduceScatter`，单卡发送量 $4 \frac{P-1}{P} N d \approx 4Nd$。Ulysses 的单卡通信量比 Megatron TP+SP 低 $P$ 倍；**将序列长度 $N$ 与卡数 $P$ 按相同比例放大时，Ulysses 的单卡通信量保持常数**。
- **GQA 场景（$H_q$ 个查询头、$H_{kv}$ 个键值头，分组比 $g = H_q / H_{kv}$，$d_{kv} = H_{kv} d_h = d/g$）**：
  - 当 $P \le H_{kv}$ 时，$K$ 与 $V$ 无需复制，单张卡上 $K$ 或 $V$ 的局部大小为 $\frac{N d_{kv}}{P}$。前向总发送量进一步降为：
    $$
    V_{\mathrm{send, fwd}}^{\mathrm{Ulysses\text{-}GQA}} = \left(2 + \frac{2}{g}\right) \frac{P-1}{P^2} N d
    $$
  - 当 $P > H_{kv}$（但仍满足 $P \le H_q$）时，为了给每张卡分配至少一个完整 KV 头，系统必须在通信前把每个 KV 头复制 $P / H_{kv}$ 份。复制后每张卡通信前持有 $P$ 个逻辑 KV 头的 $N/P$ 序列切片，尺寸恒定为 $N d_h$。此时 $K, V$ 两项的发送量变为 $2 \frac{P-1}{P} N d_h$，**不再随 $P$ 增大而下降**，而是在 $P$ 继续增大时逼近上限 $2 N d_h$。

### 4.4 三大工程瓶颈与 2D 混合并行 USP

Ulysses 的 $O(N/P)$ 缩放收益非常显著，但在超长上下文大集群训练中受限于三个硬边界：

1. **注意力头数硬上限与 GQA 约束**：Ulysses 要求每个头内部维度 $d_h$ 保持完整，因此并行度绝对不能超过查询头数（$P \le H_q$）。主流模型普遍采用 GQA（例如 $H_{kv} = 8$），一旦 $P > H_{kv}$，要么像 DeepSpeed `DistributedAttention` 直接断言拒绝（`num_kv_heads >= seq_world_size`），要么引入 KV 复制抵消带宽优势。
2. **`All-to-All` 的跨机网络拥塞**：单次 `All-to-All` 在 $P$ 张卡间产生 $P(P-1)$ 条并发点对点流。在单机 8 卡 NVSwitch 全互联域内，所有卡共享高对分带宽，通信效率接近线速；跨机走 InfiniBand 或 RoCE 时，单条消息切片尺寸缩小为 $N d_h / P^2$，小包开销与多对一 Incast 拥塞会明显拉低有效带宽。
3. **计算-通信重叠空间受限**：Ring Attention（`arXiv:2310.01889`）在环上逐拍传递 $K, V$ 分片，每次点对点传输可以与当前块的 FlashAttention 计算高度重叠；Ulysses 的两次 `All-to-All` 直接卡在 Attention 前后的关键路径上，只能借助多流和反向 Hook 对 `dq` / `dk` 的通信与线性层权重梯度计算做局部流水掩盖。

为同时突破头数上限与跨机拥塞，**USP（Unified Sequence Parallelism，`arXiv:2405.07719`，开源实现 `feifeibear/long-context-attention`）**把上下文并行域拆成二维网格 $P = P_u \times P_r$：

- **内层 $P_u$（机内 NVLink）运行 Ulysses**：令 $P_u \le H_{kv}$（通常取机内卡数如 $4$ 或 $8$），在 NVSwitch 上跑满 `All-to-All` 带宽，且不触发 KV 复制。
- **外层 $P_r = P / P_u$（跨机 IB / RoCE）运行 Ring Attention**：仅在跨机节点间执行环形 P2P 传递，避免跨机 `All-to-All` 拥塞，并把跨机 KV 传输隐藏在 FlashAttention 计算背后。

在 `feifeibear/long-context-attention` 的 `LongContextAttention.forward`（`yunchang/hybrid/attn_layer.py`，commit `72df7da`）中，这一 2D 组合极其简洁：先在 `ulysses_pg` 上用 `SeqAllToAll4D` 把序列分片转置为局部头切片，再直接调用 `ring_attn_fn(..., group=self.ring_pg)`，最后在 `ulysses_pg` 上调用逆向 `SeqAllToAll4D` 还原布局。其前向单卡发送量精确分解为两张独立网络上的负载：

- **机内 Ulysses（`All-to-All`）**：$\left(2 + \frac{2}{g}\right) \frac{P_u - 1}{P_u} \cdot \frac{N d}{P}$
- **跨机 Ring（P2P）**：每卡在 Ring 阶段持有 $N/P_r$ 序列长度与 $H_{kv}/P_u$ 个 KV 头（单块大小 $\frac{N d_{kv}}{P}$），经 $P_r - 1$ 步传递 $K, V$，发送量为 $2 (P_r - 1) \frac{N d_{kv}}{P} = 2 \frac{P_r - 1}{P_r} \cdot \frac{N d_{kv}}{P_u}$

下表汇总四种并行方案在单层 Attention（记 $g = H_q / H_{kv}$）上的核心工程指标：

| 并行方案 | 单卡前向发送量 $V_{\mathrm{send, fwd}}$ | 单卡反向发送量 $V_{\mathrm{send, bwd}}$ | 随并行度 $P$ 变化 | 并行度上限与 GQA 敏感度 | 通信-计算重叠与拓扑适配 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Megatron TP+SP | $4 \frac{P-1}{P} N d$（整层含 MLP） | $4 \frac{P-1}{P} N d$（整层含 MLP） | 趋近常数 $4Nd$ | 受限于 $H_{kv}$ 与单卡 GEMM 效率 | 强依赖机内高带宽，需结合 async overlap |
| DeepSpeed-Ulysses | $\left(2 + \frac{2}{g}\right)\frac{P-1}{P^2} N d$（$P \le H_{kv}$） | 与前向相同 | 按 $1/P$ 递减 | 硬上限 $P \le H_q$；$P > H_{kv}$ 需复制 KV | 关键路径同步 `All-to-All`，最适配机内 NVSwitch |
| Ring Attention | $2 \frac{P-1}{P} \frac{N d}{g}$ | $4 \frac{P-1}{P} \frac{N d}{g}$（传 $K,V,\mathrm{d}K,\mathrm{d}V$） | 趋近常数 $\frac{2Nd}{g}$ | 无头数上限；GQA 下流量缩减 $g$ 倍 | 环形 P2P 与 Attention 高度重叠，适配跨机 IB |
| 2D USP（$P_u \times P_r$） | 机内 $\left(2+\frac{2}{g}\right)\frac{P_u-1}{P_u}\frac{Nd}{P}$<br>跨机 $2\frac{P_r-1}{P_r}\frac{Nd}{g P_u}$ | 机内同前向<br>跨机 $4\frac{P_r-1}{P_r}\frac{Nd}{g P_u}$ | 机内按 $1/P$，跨机按 $1/(g P_u)$ | $P_u \le H_{kv}$，$P_r$ 无上限 | 机内吃满 NVLink，跨机 P2P 被计算掩盖 |

---

## 5. 适用边界与站内延伸

### 5.1 工程选型建议

结合通信量账本与硬件拓扑特性，长上下文训练的序列并行选型可以按三条规则直接决策：

1. **单机内扩展（$P \le 8$ 且 $P \le H_{kv}$）**：优先直接启用 DeepSpeed-Ulysses。此时机内 NVSwitch 提供无拥塞的全互联带宽，且单卡通信量比 Ring Attention 更小、延迟更低，同时直接复用任意单卡 FlashAttention 算子（包括变长打包与稀疏掩码），无需改造底层注意力核。
2. **多机超长上下文（$P > 8$ 或 $P > H_{kv}$）**：优先采用 2D USP，把 $P_u$ 设在机内且不超过 $H_{kv}$（如 $P_u = \min(8, H_{kv})$），其余扩展度交给跨机 Ring 维 $P_r = P / P_u$。若模型采用极小 KV 头数（例如 MQA 下 $H_{kv} = 1$ 或 $2$），则直接退化为纯 Ring Attention（$P_u = 1$）通常更稳健，避免反复复制 KV。
3. **与 TP、EP、DP 叠加时的通信域对齐**：在 4D/5D 混合并行中，TP 与 Ulysses 同样偏好机内高带宽域；若单机同时开启 TP 与 Ulysses，需满足 $\mathrm{TP} \times P_u \le \text{单机卡数}$ 且每卡在 TP 切分后的剩余 KV 头数 $H_{kv} / \mathrm{TP}$ 仍不小于 $P_u$。

### 5.2 站内延伸阅读

- **CP 下游显存边界与双布局对齐**：开启 Ulysses 或 Zigzag Ring CP 后，LM Head 之后如果直接对 `[S, V]` logits 执行 `AllGather` 会抵消 CP 显存收益，详见 [Context Parallelism 与 Sequence Packing 下的 LogP 显存优化：先算后聚与对齐边界](/post/verl-cp-packing-logp-memory-opt)。
- **`All-to-All` 在 MoE 专家并行中的落地**：除序列并行外，`All-to-All` 同样是 MoE Token 分发的核心通信原语，结合 Megatron 双并行网格的分析见 [MoE 并行策略 TP Extend EP 与独立 ETP 设计：从算术强度退化到双网格拓扑](/post/moe-tp-extend-ep-parallel-design)。
- **集合通信排障实战**：当分布式训练出现梯度同步遗漏或集合通信异常时，可参考 [Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查与数学证明](/post/megatron-non-pp-grad-norm-dp-scaling-debug)。

---

## 参考文献

1. Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, Bryan Catanzaro. **[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)**. arXiv:1909.08053, 2019. — 提出列并行与行并行交替的张量并行切分及共轭算子对 $f / g$。
2. Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, Bryan Catanzaro. **[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)**. arXiv:2205.05198, 2022. — 提出与 TP 绑定的 Sequence Parallelism，将 `AllReduce` 拆解为 `AllGather` 与 `ReduceScatter` 并量化层内激活显存公式。
3. Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He. **[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)**. arXiv:2309.14509, 2023. — 提出基于两次 `All-to-All` 维度转置的序列并行算法，实现 $O(N/P)$ 单卡通信复杂度。
4. Hao Liu, Matei Zaharia, Pieter Abbeel. **[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)**. arXiv:2310.01889, 2023. — 提出基于环形 P2P 传递 KV 与计算重叠的长上下文注意力并行方案。
5. Jiarui Fang, Shangchun Zhao. **[USP: A Unified Sequence Parallelism Approach for Long Context Generative AI](https://arxiv.org/abs/2405.07719)**. arXiv:2405.07719, 2024. — 提出融合 Ulysses 与 Ring Attention 的 2D 混合序列并行框架，解决 GQA 头数限制与跨机通信瓶颈。
6. NVIDIA. **[Megatron-LM: `megatron/core/tensor_parallel/mappings.py`](https://github.com/NVIDIA/Megatron-LM/blob/750f75b1ecdead7dcc210c370ff14bd2661f26b0/megatron/core/tensor_parallel/mappings.py)**. GitHub (commit `750f75b`), 2026-12-20. — 核验 TP/SP 全部 `torch.autograd.Function` 前反向通信实现与 `_AllToAll` 不等长切分对调逻辑。
7. DeepSpeed Team. **[DeepSpeed: `deepspeed/sequence/layer.py`](https://github.com/deepspeedai/DeepSpeed/blob/d37cb2876bc05f8f8fb4d041b522aefbe3d9202a/deepspeed/sequence/layer.py)**. GitHub (commit `d37cb28`), 2026-12-18. — 核验 `_SeqAllToAll` 维度互换、`DistributedAttention` GQA 约束与 `torch.compile` 自定义通信算子注册。
8. Jiarui Fang et al. **[long-context-attention (yunchang): `yunchang/hybrid/attn_layer.py` & `yunchang/comm/all_to_all.py`](https://github.com/feifeibear/long-context-attention/blob/72df7da9421a71f26db57a3f53c5aaafdede03bb/yunchang/hybrid/attn_layer.py)**. GitHub (commit `72df7da`), 2026-11-26. — 核验 2D USP 混合序列并行层与 `SeqAllToAll4D` 实现。
