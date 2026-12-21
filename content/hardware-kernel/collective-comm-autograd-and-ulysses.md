---
title: "集合通信的反向传播推导与 DeepSpeed-Ulysses 序列并行"
subtitle: "通过块矩阵转置推导五种集合通信的反向算子与 Ring 发送量，对照 Megatron-LM TP/SP、DeepSpeed-Ulysses 与 2D USP 源码"
date: "2026-12-20"
updated: "2026-12-21"
category: "hardware-kernel"
keywords: ["集合通信", "All-to-All", "DeepSpeed-Ulysses", "Context Parallelism", "Megatron"]
summary: "PyTorch Autograd 无法追踪跨进程集合通信，框架必须手动配对反向原语。本文用块矩阵转置推导 Broadcast、Reduce、AllReduce、AllGather、ReduceScatter 与 All-to-All 的反向算子和 Ring 单卡发送量，并对照 Megatron-LM、DeepSpeed 与 yunchang 源码分析 TP/SP 算子替换、Ulysses 两次 All-to-All 及 2D USP 切分条件。"
featured: false
---

单卡训练时，PyTorch Autograd 自动追踪张量算子并构建反向计算图。多卡模型并行或上下文并行引入 `torch.distributed` 下的 `all_reduce`、`all_gather`、`reduce_scatter` 与 `all_to_all` 后，这些跨进程原语直接在底层修改预分配缓冲区，对原生自动微分引擎不可见。分布式框架因此需要通过自定义 `torch.autograd.Function`（或在 `torch.compile` 路径下通过 `torch.library.custom_op` 注册梯度）为每次前向通信配对反向通信。

工程笔记中对集合通信的反向规则与通信量计算常出现三类错误：把 `AllReduce` 的反向一律写成 `Identity`，忽略下游分支是否独立；在 Ring 通信量公式里漏掉 `AllReduce` 的系数 $2$，误以为 Megatron TP+SP 比纯 TP 少一半通信量；或把纯 TP 反向阶段的两次 `AllReduce` 错归到行并行层。本文用块矩阵转置推导五种集合通信的前反向对偶与单卡发送量公式，再对照上游源码核对 Megatron-LM TP/SP、DeepSpeed-Ulysses 与 2D USP 的具体实现。

> [!NOTE] 本文源码核验基线
> 文中引用的实现与参数语义均核对自上游主干快照：`NVIDIA/Megatron-LM`（`megatron/core/tensor_parallel/mappings.py`，commit `750f75b`，2026-12-20）、`deepspeedai/DeepSpeed`（`deepspeed/sequence/layer.py`，commit `d37cb28`，2026-12-18）以及 `feifeibear/long-context-attention`（`yunchang/hybrid/attn_layer.py` 与 `yunchang/comm/all_to_all.py`，commit `72df7da`，2026-11-26）。

---

## 1. 集合通信为何需要手写 `backward`

### 1.1 Autograd 与 `torch.compile` 为何丢失通信梯度

在 PyTorch 急切执行（Eager）模式下，`torch.distributed.all_reduce(x)` 和 `all_to_all_single(out, inp)` 直接调用 NCCL 读写显存，不会在输出张量上写入 `grad_fn`。若在前向代码里直接调用底层通信 API，反向传播会在原地修改处报版本冲突，或者直接中断梯度反传。

`torch.compile` 同样无法自动推断跨进程通信依赖。`deepspeedai/DeepSpeed` 在 `deepspeed/sequence/layer.py` 中记录了这一问题：如果前向函数先分配 `output = torch.empty_like(input)`，再由通信算子以副作用填充 `output`，编译器内联后无法识别 `output` 对 `input` 的数据依赖，前向输出正确，但上游梯度会静默归零。DeepSpeed 在图编译路径下通过 `@torch.library.custom_op("deepspeed::dim_zero_all_to_all")` 配合 `register_autograd` 将通信注册为不透明算子，让追踪器直接绑定其反向规则。

### 1.2 用块矩阵转置推导反向通信原语

训练中常用的集合通信原语（`Broadcast`、`Reduce`、`AllReduce`、`AllGather`、`ReduceScatter`、`All-to-All`）都是线性映射：它们只对各 rank 的张量执行复制、重排或求和，不做非线性变换。

设通信组包含 $P$ 个 rank，编号为 $r \in \{0, 1, \dots, P-1\}$。将各 rank 的输入张量按序拼为全局列向量 $\mathbf{x} = [\mathbf{x}_0^\top, \dots, \mathbf{x}_{P-1}^\top]^\top$，输出拼为 $\mathbf{y} = [\mathbf{y}_0^\top, \dots, \mathbf{y}_{P-1}^\top]^\top$。前向集合通信可写成固定的块矩阵乘法：

$$
\mathbf{y} = A \mathbf{x}
$$

设全局标量损失函数为 $\mathcal{L}$，各 rank 从下游收到的输出梯度为 $\mathbf{g} = [\mathbf{g}_0^\top, \dots, \mathbf{g}_{P-1}^\top]^\top$，其中 $\mathbf{g}_r = \frac{\partial \mathcal{L}}{\partial \mathbf{y}_r}$。由链式法则和内积守恒，损失的一阶微分满足：

$$
\mathrm{d}\mathcal{L} = \langle \mathbf{g}, \mathrm{d}\mathbf{y} \rangle = \langle \mathbf{g}, A\,\mathrm{d}\mathbf{x} \rangle = \langle A^\top \mathbf{g}, \mathrm{d}\mathbf{x} \rangle
$$

由此得到集合通信的统一反向公式（向量-雅可比积，VJP）：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = A^\top \mathbf{g}
$$

前向块矩阵 $A$ 的转置 $A^\top$ 直接决定反向传播需要调用的集合通信原语。

---

## 2. 五种集合通信的反向原语与 Ring 发送量

### 2.1 逐一推导五组前反向通信配对

下面写出五种原语的前向块矩阵 $A$ 与转置 $A^\top$，并区分下游计算独立与复制两种情况。设单个张量或分片维度为 $m$，$I_m$ 为 $m \times m$ 单位矩阵，$\mathbf{1}_P \in \mathbb{R}^{P}$ 为全 $1$ 列向量。

1. **`Broadcast` $\leftrightarrow$ `Reduce(Sum)`（以及 `Copy` $\leftrightarrow$ `AllReduce(Sum)`）**
   - `Broadcast` 将根节点 $\mathbf{x}_{\mathrm{root}} \in \mathbb{R}^m$ 复制给全部 $P$ 个 rank，前向矩阵为 $A = \mathbf{1}_P \otimes I_m = [I_m, \dots, I_m]^\top$。
   - 转置为 $A^\top = \mathbf{1}_P^\top \otimes I_m = [I_m, \dots, I_m]$，即 $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_{\mathrm{root}}} = \sum_{r=0}^{P-1} \mathbf{g}_r$，表示将所有 rank 的梯度求和并归约到根节点，对应 **`Reduce(Sum)`**。反之，`Reduce(Sum)` 的反向原语是 **`Broadcast`**。
   - 当输入 $\mathbf{x}$ 已在每个 rank 各自保存一份副本时（例如 Megatron 进入张量并行域的 `_CopyToModelParallelRegion`），前向不做通信（局部 `Identity`），但每个 rank 的下游计算分支互不相同。反向需要将 $P$ 条分支的局部梯度求和并同步回全部 rank，因此反向操作为 **`AllReduce(Sum)`**。

2. **`AllReduce(Sum)`：区分「独立下游」与「副本下游」**
   - `AllReduce(Sum)` 对各 rank 输入求和并广播给全部 rank：$\mathbf{y}_r = \sum_{j=0}^{P-1} \mathbf{x}_j$。块矩阵为 $A = (\mathbf{1}_P \mathbf{1}_P^\top) \otimes I_m$，是对称矩阵（$A^\top = A$）。
   - **情况 A（下游分支互异）**：若各 rank 拿到 $\mathbf{y}_r$ 后分别执行不同的下游子图（例如各自计算局部损失 $\mathcal{L}_r(\mathbf{y}_r)$，总损失 $\mathcal{L} = \sum_r \mathcal{L}_r$），各 rank 回传的局部梯度 $\mathbf{g}_r$ 互不相同。由 $A^\top = A$，反向必须再执行一次 **`AllReduce(Sum)`**，得到 $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \sum_{r=0}^{P-1} \mathbf{g}_r$。
   - **情况 B（下游复制，Megatron TP 场景）**：在张量并行输出端，`AllReduce(Sum)` 产出同一个逻辑变量 $\mathbf{y}$ 在 $P$ 张卡上的相同副本。下游复制执行的 LayerNorm 或残差加法在每张卡上产出相同的总梯度 $\mathbf{g}_{\mathrm{global}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}}$。由于 $\mathbf{y} = \sum_j \mathbf{x}_j$ 对单卡输入 $\mathbf{x}_i$ 的导数为 $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \mathbf{g}_{\mathrm{global}} \cdot I_m = \mathbf{g}_{\mathrm{global}}$，每张卡本地已有完整 $\mathbf{g}_{\mathrm{global}}$，反向直接透传（**`Identity`**），零通信。若在此场景下再执行一次 `AllReduce(Sum)`，梯度会被错误放大 $P$ 倍。

3. **`AllGather` $\leftrightarrow$ `ReduceScatter(Sum)`（或副本下游下的 `Split`）**
   - `AllGather` 将各 rank 的分片 $\mathbf{x}_i \in \mathbb{R}^m$ 拼接为完整张量 $\mathbf{y}_r = [\mathbf{x}_0; \dots; \mathbf{x}_{P-1}] \in \mathbb{R}^{Pm}$ 并写入所有 rank，块矩阵为 $A = \mathbf{1}_P \otimes I_{Pm}$。
   - 转置为 $A^\top = \mathbf{1}_P^\top \otimes I_{Pm}$。将 rank $r$ 收到的下游梯度按块拆分为 $\mathbf{g}_r = [\mathbf{g}_{r,0}; \dots; \mathbf{g}_{r,P-1}]$，则 rank $i$ 需要的输入梯度为：
     $$
     \frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \sum_{r=0}^{P-1} \mathbf{g}_{r,i}
     $$
     先对所有 rank 的第 $i$ 段梯度求和，再把第 $i$ 段结果写入 rank $i$，对应原语为 **`ReduceScatter(Sum)`**。
   - 同样需要区分下游是否复制：若 `AllGather` 之后进入张量并行等分叉计算（各 rank 的 $\mathbf{g}_r$ 是局部偏导贡献），反向必须执行 **`ReduceScatter(Sum)`**；若下游在所有 rank 上完全复制（每张卡收到的 $\mathbf{g}_r$ 都是相同的总梯度 $\mathbf{g}_{\mathrm{global}}$），反向只需本地切出第 $i$ 段（**`Split`**），零通信。

4. **`ReduceScatter(Sum)` $\leftrightarrow$ `AllGather`**
   - `ReduceScatter(Sum)` 的前向矩阵为 $A = \mathbf{1}_P^\top \otimes I_{Pm}$，与 `AllGather` 互为转置。
   - 转置后 $A^\top = \mathbf{1}_P \otimes I_{Pm}$：各 rank 持有分片梯度 $\mathbf{g}_i \in \mathbb{R}^m$，反向将其拼接为完整梯度 $[\mathbf{g}_0; \dots; \mathbf{g}_{P-1}]$ 并写入所有 rank，即 **`AllGather`**。

5. **`All-to-All` $\leftrightarrow$ 逆向 `All-to-All`（自对偶）**
   - 将 rank $r$ 的本地张量切成 $P$ 份 $[\mathbf{x}_{r,0}; \dots; \mathbf{x}_{r,P-1}]$，前向 `All-to-All` 把 $\mathbf{x}_{r,j}$ 发送到 rank $j$ 的第 $r$ 个槽位，输出满足 $\mathbf{y}_{j,r} = \mathbf{x}_{r,j}$。
   - 将所有 rank 的输入拼为全局向量后，该操作对应块置换矩阵 $\Pi$（等价于对 $P \times P$ 分块矩阵做转置 $Y = X^\top$）。置换矩阵满足正交性 $\Pi^\top = \Pi^{-1}$。
   - 等长切分时，$\Pi$ 是对合矩阵（$\Pi^2 = I$），反向直接再执行一次相同的 **`All-to-All`**；不等长切分（`all_to_all_v`，常见于 MoE 路由或非整除头数场景）时，$\Pi^\top = \Pi^{-1}$ 要求互换前向的 `input_split_sizes` 与 `output_split_sizes` 后再执行一次 **`All-to-All`**。

![分布式集合通信的线性伴随对偶关系、4-rank 数据分片示意与 Ring 单卡发送量对照](./assets/collective-autograd-duality-matrix.svg)

### 2.2 单卡发送量公式与口径对照

计算集合通信耗时前，需要统一两项口径，否则结果容易偏差 $P$ 倍或 $2$ 倍：

1. **流量口径**：NVLink、InfiniBand 与 RoCE 均为全双工互连，发送与接收并行。工程上统一以**单 rank 单向发送量 $V_{\mathrm{send}}$** 计算带宽耗时：$T_{\mathrm{bw}} = V_{\mathrm{send}} / B_{\mathrm{link}}$（与 NCCL `busbw` 口径一致）。
2. **张量尺度口径**：区分**全局未切分张量大小 $M$** 与**单 rank 局部张量大小 $S_{\mathrm{local}}$**。在 `AllGather`、`ReduceScatter` 与 `AllReduce` 中，完整张量大小为 $M$，分片大小为 $m = M/P$；在 `All-to-All` 中，若每张卡原有局部张量大小为 $S_{\mathrm{local}}$，切成 $P$ 份后只需把其中 $P-1$ 份发给其余 rank，单卡发送量为 $\frac{P-1}{P} S_{\mathrm{local}}$。

按 Ring（或带宽最优流水线）算法，五种原语的单卡发送量如下：

| 集合通信原语 | 输入 / 输出（单 rank） | 单卡发送量 $V_{\mathrm{send}}$（精确） | $P \to \infty$ 极限 | 相对倍率（同为 $M$ 口径） | $M = 1\text{ GiB}, P = 8$ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `AllGather` | $M/P \to M$ | $\dfrac{P-1}{P} M$ | $M$ | $1\times$ | $896\text{ MiB}$ |
| `ReduceScatter` | $M \to M/P$ | $\dfrac{P-1}{P} M$ | $M$ | $1\times$ | $896\text{ MiB}$ |
| `AllReduce` | $M \to M$ | $2 \cdot \dfrac{P-1}{P} M$ | $2M$ | $2\times$ | $1792\text{ MiB}$ |
| `Broadcast` / `Reduce` | root $M$ / 全员 $M$ | $\approx \dfrac{P-1}{P} M$（大消息流水线） | $\approx M$ | $1\times$ | $\approx 896\text{ MiB}$ |
| `All-to-All`（一般） | $S_{\mathrm{local}} \to S_{\mathrm{local}}$ | $\dfrac{P-1}{P} S_{\mathrm{local}}$ | $S_{\mathrm{local}}$ | — | — |
| `All-to-All`（全局 $M$ 已分片，$S_{\mathrm{local}} = M/P$） | $M/P \to M/P$ | $\dfrac{P-1}{P^2} M$ | $M/P \to 0$ | $1/P$ | $112\text{ MiB}$ |

> [!WARNING] 两处常见公式错误
> 1. **`AllReduce` 漏写系数 $2$**：Ring-AllReduce 由一轮 `ReduceScatter`（发送 $\frac{P-1}{P}M$）串联一轮 `AllGather`（发送 $\frac{P-1}{P}M$）组成，单卡发送总量为 $2\frac{P-1}{P}M$，而非 $\frac{P-1}{P}M$。
> 2. **`Broadcast` / `Reduce` 的算法前提**：朴素二项树（Binomial Tree）下，根节点需发送 $\lceil \log_2 P \rceil M$，延迟为 $O(\log_2 P)$ 但根节点带宽受限；大张量场景下，NCCL 等通信库采用双二叉树流水线或 Scatter + AllGather（Van de Geijn 算法），将有效单卡发送量压到 $\frac{P-1}{P}M$ 至 $M$ 量级。

当 $P \ge 8$ 时，$\frac{P-1}{P}$ 已达到 $0.875$（$P=16$ 为 $0.9375$，$P=64$ 为 $0.984$）。因此，`AllReduce`、`AllGather` 与 `ReduceScatter` 的单卡发送量很快逼近 $2M$ 或 $M$，增大并行度无法摊薄单卡流量。只有当输入已按 $P$ 切分（$S_{\mathrm{local}} = M/P$）且执行 `All-to-All` 时，单卡发送量 $\frac{P-1}{P^2}M$ 才会按 $1/P$ 下降。

---

## 3. Megatron-LM 中 TP 与 TP+SP 的通信对偶实现

### 3.1 Megatron-LM `mappings.py` 中的通信算子清单

`NVIDIA/Megatron-LM` 主干 `megatron/core/tensor_parallel/mappings.py`（commit `750f75b`）把第 2 节推导的前反向配对封装为以下 `torch.autograd.Function` 类：

| Autograd 类名 | `forward` 操作 | `backward` 操作 | 使用位置 |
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

下面摘录 `mappings.py` 中的四个类。`_GatherFromSequenceParallelRegion` 通过 `tensor_parallel_output_grad` 区分下游是否复制；`_AllToAll` 在不等长切分下对调 `input_split_sizes` 与 `output_split_sizes`：

```python title="megatron/core/tensor_parallel/mappings.py (commit 750f75b)"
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

### 3.2 纯 TP 每层 4 次 `AllReduce` 的前反向分布

在纯张量并行（Shoeybi et al., `arXiv:1909.08053`）中，单个 Transformer 层包含 Attention 和 MLP 两个子块，每个子块由一个**列并行线性层**（按输出维切分权重 $W = [W_0, \dots, W_{P-1}]$）紧接一个**行并行线性层**（按输入维切分权重 $W = [W_0; \dots; W_{P-1}]$）组成：

- **列并行层（`QKV`、`MLP fc1`）**：各 rank 持有完整输入副本 $X$，先经过算子 $f$（`_CopyToModelParallelRegion`），再计算局部输出 $Y_i = X W_i$。
  - 前向：$f$ 执行 `Identity`，**0 次通信**。
  - 反向：总输入梯度为 $\frac{\partial \mathcal{L}}{\partial X} = \sum_{i=0}^{P-1} \frac{\partial \mathcal{L}}{\partial Y_i} W_i^\top$。各 rank 算出局部项 $\frac{\partial \mathcal{L}}{\partial Y_i} W_i^\top$ 后，$f$ 的反向触发 **1 次 `AllReduce(Sum)`**。
- **行并行层（`W_O`、`MLP fc2`）**：输入 $X_i$ 已按特征维切分，各 rank 先算局部乘积 $Z_i = X_i W_i$，再经算子 $g$（`_ReduceFromModelParallelRegion`）求和得到 $Y = \sum_i Z_i$。
  - 前向：$g$ 触发 **1 次 `AllReduce(Sum)`**。
  - 反向：各 rank 收到相同的下游总梯度 $\frac{\partial \mathcal{L}}{\partial Y}$，$g$ 的反向执行 `Identity`（**0 次通信**），各 rank 直接计算自身所需的输入分片梯度 $\frac{\partial \mathcal{L}}{\partial X_i} = \frac{\partial \mathcal{L}}{\partial Y} W_i^\top$ 和权重梯度 $\frac{\partial \mathcal{L}}{\partial W_i} = X_i^\top \frac{\partial \mathcal{L}}{\partial Y}$。

合并 Attention 与 MLP 两个子块，纯 TP 每层的通信分布如下：

| 子模块 | 线性层切分方式 | 前向通信 | 反向通信 |
| :--- | :--- | :--- | :--- |
| `QKV Linear` | Column Parallel（入口挂 $f$） | 无（`Identity`） | **1 × `AllReduce`**（$f$ 反向） |
| `Attention W_O` | Row Parallel（出口挂 $g$） | **1 × `AllReduce`**（$g$ 前向） | 无（`Identity`） |
| `MLP fc1` | Column Parallel（入口挂 $f$） | 无（`Identity`） | **1 × `AllReduce`**（$f$ 反向） |
| `MLP fc2` | Row Parallel（出口挂 $g$） | **1 × `AllReduce`**（$g$ 前向） | 无（`Identity`） |

常见误解是行并行层在前向和反向各执行一次 `AllReduce`、列并行层不通信。对照算子 $f$ 和 $g$ 的代码，实际分布为：**前向的 2 次 `AllReduce` 在行并行层出口（$g$）触发，反向的 2 次 `AllReduce` 在列并行层入口（$f$）触发**。每层共 4 次 `AllReduce`，单卡总发送量为：

$$
V_{\mathrm{send}}^{\mathrm{TP}} = 4 \times 2 \cdot \frac{P-1}{P} M = 8 \cdot \frac{P-1}{P} M
$$

### 3.3 TP+SP 用 `AllGather` 与 `ReduceScatter` 替换 `AllReduce`

纯 TP 中，LayerNorm、Dropout 和残差连接位于 TP 域之外，每张卡都保存完整序列的激活副本，这部分显存不随并行度 $P$ 增大而减少。

Megatron-LM 在 `arXiv:2205.05198` 中提出与 TP 绑定的序列并行（Sequence Parallelism, SP）：由于 LayerNorm 与 Dropout 都是逐 token 运算，系统将它们的激活沿序列维 $N$ 均分到 $P$ 张卡上，不改变数值结果。为衔接内部的列并行与行并行线性层，TP+SP 把前后的算子对替换为：

- **进入列并行层**：将 $f$（`Identity` / `AllReduce`）替换为 `_GatherFromSequenceParallelRegion`（前向 **`AllGather`**，反向 **`ReduceScatter`**）。
- **退出行并行层**：将 $g$（`AllReduce` / `Identity`）替换为 `_ReduceScatterToSequenceParallelRegion`（前向 **`ReduceScatter`**，反向 **`AllGather`**）。

按第 2.2 节的公式计算，**TP+SP 与纯 TP 的总通信量完全相等**。每个 Transformer 层内，前向执行 2 次 `AllGather` + 2 次 `ReduceScatter`，反向同样执行 2 次 `ReduceScatter` + 2 次 `AllGather`，单卡总发送量为：

$$
V_{\mathrm{send}}^{\mathrm{TP+SP}} = (4 + 4) \times \frac{P-1}{P} M = 8 \cdot \frac{P-1}{P} M = V_{\mathrm{send}}^{\mathrm{TP}}
$$

TP+SP 减少的是激活显存。记微批次为 $b$、序列长度为 $s$、隐藏维为 $h$、注意力头数为 $a$，在 BF16（2 字节）标准激活口径下（`arXiv:2205.05198` Table 1）：

- **无并行单卡激活**：$sbh\left(34 + 5\frac{as}{h}\right)$ 字节。
- **纯 TP（并行度 $P$）**：$sbh\left(10 + \frac{24}{P} + 5\frac{as}{hP}\right)$ 字节，其中未除以 $P$ 的 $10sbh$ 来自两个 LayerNorm 的输入/输出与两处 Dropout mask 副本。
- **TP+SP（并行度 $P$）**：$sbh\left(\frac{34}{P} + 5\frac{as}{hP}\right)$ 字节，在总通信量不变的前提下，将全部层内激活（含启用 FlashAttention 消除 $5as/(hP)$ 项之后占主体的线性激活）按 $1/P$ 切分。

但 Megatron SP 必须与 TP 绑定使用，且每次进入注意力层前都要通过 `AllGather` 拼回完整序列。单卡单层前向发送量固定为 $4\frac{P-1}{P} M \approx 4Nd$（取 $b=1$，$M=Nd$），**不随卡数 $P$ 增大而下降**；当序列长度 $N$ 达到数十万 token 时，每卡 $O(N)$ 的通信开销会直接拉低吞吐。

---

## 4. DeepSpeed-Ulysses 的两次 `All-to-All` 序列并行

### 4.1 序列切分与注意力头切分的维度转置

DeepSpeed-Ulysses（Jacobs et al., `arXiv:2309.14509`）不需要按 TP 切分权重，直接利用标准多头注意力（MHA）的两类维度依赖：

- **逐 Token 算子**（LayerNorm、QKV 线性投影、$W_O$ 线性投影、MLP、残差连接）：各 token 之间无依赖，但需要完整隐藏维 $d$，适合按序列维切分，单卡持有 $[B, N/P, d]$。
- **核心 Attention 算子**（$\operatorname{softmax}(QK^\top / \sqrt{d_h}) V$）：各注意力头之间无依赖，但每个头需要完整序列长度 $N$，适合按头维切分，单卡持有 $[B, N, H/P, d_h]$。

单卡从序列分片 $[B, N/P, H, d_h]$ 转为头分片 $[B, N, H/P, d_h]$，需要一次跨卡维度转置 **`All-to-All`**。本地注意力算完后，再执行一次逆向 **`All-to-All`**，将 $[B, N, H/P, d_h]$ 还原为 $[B, N/P, H, d_h]$，继续执行本地 $W_O$ 与 MLP。

### 4.2 前反向张量形状变化与 DeepSpeed 源码实现

以 $P = 4$ 张卡、batch size $B$、全局序列长度 $N$、总注意力头数 $H$、单头维度 $d_h$（$d = H d_h$）为例，单层 Attention 的前向与反向步骤如下：

1. **本地 QKV 投影**：每张卡持有输入切片 $X_{\mathrm{local}} \in \mathbb{R}^{B \times (N/P) \times d}$ 和完整权重 $W_Q, W_K, W_V$（权重可与 ZeRO / FSDP 正交切分），计算本地 $Q, K, V \in \mathbb{R}^{B \times (N/P) \times H \times d_h}$。
2. **第一次 `All-to-All`（Sequence-sharded $\to$ Head-sharded）**：沿头维（`scatter_idx = 2`）切分、沿序列维（`gather_idx = 1`）聚合。通信完成后，每张卡持有 $H/P$ 个注意力头的**完整序列** $Q', K', V' \in \mathbb{R}^{B \times N \times (H/P) \times d_h}$。
3. **本地 FlashAttention**：每张卡本地已集齐所负责头的完整序列，直接调用单卡 FlashAttention 或 SDPA，**注意力核内部 0 通信**，输出 $O' \in \mathbb{R}^{B \times N \times (H/P) \times d_h}$。
4. **第二次 `All-to-All`（Head-sharded $\to$ Sequence-sharded）**：沿序列维（`scatter_idx = 1`）切分、沿头维（`gather_idx = 2`）聚合，还原为 $O_{\mathrm{local}} \in \mathbb{R}^{B \times (N/P) \times H \times d_h}$，展平为 $[B, N/P, d]$ 后送入本地 $W_O$ 与 MLP。
5. **反向传播（`_SeqAllToAll` 自对偶互换）**：依据第 2.1 节的块置换转置性质，反向先对 $\mathrm{d}O_{\mathrm{local}}$ 执行 `All-to-All`（互换 `scatter_idx` 与 `gather_idx`，将梯度从序列切分转回头切分），送入本地 FlashAttention 反向算出 $\mathrm{d}Q', \mathrm{d}K', \mathrm{d}V'$，再对三者各执行一次逆向 `All-to-All` 还原为序列切分梯度 $\mathrm{d}Q, \mathrm{d}K, \mathrm{d}V$，回传至 QKV 投影层。

![DeepSpeed-Ulysses 在 4-rank 下的前向与反向 All-to-All 布局转换及 USP 通信量对比](./assets/deepspeed-ulysses-alltoall-flow.svg)

`deepspeedai/DeepSpeed` 主干 `deepspeed/sequence/layer.py`（commit `d37cb28`）中的 `_SeqAllToAll` 与 `DistributedAttention` 按上述流程实现，并处理了两类 GQA 边界情况：一是通过 `num_kv_heads` 按 KV 头数而非 Q 头数决定切分，避免同一组 Q 与 KV 被拆到不同 rank；二是当 `num_kv_heads >= P` 但不能被 $P$ 整除时，自动回退到基于不等长 `all_to_all_single` 的 `uneven_heads_all2all`：

```python title="deepspeed/sequence/layer.py (commit d37cb28)"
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
        # 互换 scatter_idx 与 gather_idx 执行逆向 All-to-All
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
        # GQA 下按 KV 头数切分，保证每个 Q 头与对应的 KV 头落在同一 rank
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

### 4.3 单卡通信量计算：MHA 与 GQA 下的 1/P 缩放

设 $B = 1$，全局序列激活大小为 $M = N d$。进入第一次 `All-to-All` 前，每张卡持有局部张量 $S_{\mathrm{local}} = \frac{N}{P} d$。

- **标准 MHA（$H_q = H_{kv} = H$，$d = H d_h$）**：前向需对 $Q, K, V$（3 个张量）和 $O$（1 个张量）共执行 4 个张量的 `All-to-All`，每张卡总发送量为：
  $$
  V_{\mathrm{send, fwd}}^{\mathrm{Ulysses\text{-}MHA}} = 4 \cdot \frac{P-1}{P} \cdot \frac{N d}{P} = 4 \cdot \frac{P-1}{P^2} N d \approx \frac{4 N d}{P}
  $$
  反向传播对 $\mathrm{d}O, \mathrm{d}Q, \mathrm{d}K, \mathrm{d}V$ 执行对称的 4 次传输，前向 + 反向合计约 $\frac{8Nd}{P}$。
- **对比 Megatron TP+SP**：每层前向执行 2 次 `AllGather` + 2 次 `ReduceScatter`，单卡发送量为 $4 \frac{P-1}{P} N d \approx 4Nd$。Ulysses 的单卡通信量比 Megatron TP+SP 低 $P$ 倍；**将序列长度 $N$ 与卡数 $P$ 按同比例放大时，Ulysses 的单卡通信量保持常数**。
- **GQA 场景（$H_q$ 个查询头、$H_{kv}$ 个键值头，分组比 $g = H_q / H_{kv}$，$d_{kv} = H_{kv} d_h = d/g$）**：
  - 当 $P \le H_{kv}$ 时，$K$ 与 $V$ 无需复制，单张卡上 $K$ 或 $V$ 的局部大小为 $\frac{N d_{kv}}{P}$。前向总发送量降为：
    $$
    V_{\mathrm{send, fwd}}^{\mathrm{Ulysses\text{-}GQA}} = \left(2 + \frac{2}{g}\right) \frac{P-1}{P^2} N d
    $$
  - 当 $P > H_{kv}$（仍满足 $P \le H_q$）时，为了给每张卡分配至少一个完整 KV 头，系统必须在通信前将每个 KV 头复制 $P / H_{kv}$ 份。复制后，每张卡通信前持有 $P$ 个逻辑 KV 头的 $N/P$ 序列切片，尺寸固定为 $N d_h$。此时 $K, V$ 两项的发送量变为 $2 \frac{P-1}{P} N d_h$，**不再随 $P$ 增大而下降**，并随 $P$ 增大逼近 $2 N d_h$。

### 4.4 头数上限、跨机拥塞与 2D 混合并行 USP

Ulysses 在多机超长上下文训练中有三个工程限制：

1. **注意力头数上限与 GQA 约束**：Ulysses 要求每个头内部维度 $d_h$ 完整，因此并行度不能超过查询头数（$P \le H_q$）。主流模型普遍采用 GQA（如 $H_{kv} = 8$），一旦 $P > H_{kv}$，要么像 DeepSpeed `DistributedAttention` 直接断言拒绝（`num_kv_heads >= seq_world_size`），要么复制 KV 抵消带宽收益。
2. **跨机 `All-to-All` 网络拥塞**：单次 `All-to-All` 在 $P$ 张卡间产生 $P(P-1)$ 条并发点对点流。在单机 8 卡 NVSwitch 全互联域内，所有卡共享高对分带宽，通信效率接近线速；跨机走 InfiniBand 或 RoCE 时，单条消息切片缩小到 $N d_h / P^2$，小包开销与多对一 Incast 拥塞会拉低有效带宽。
3. **计算与通信重叠空间有限**：Ring Attention（`arXiv:2310.01889`）在环上逐拍传递 $K, V$ 分片，每次点对点传输可与当前块的 FlashAttention 计算重叠；Ulysses 的两次 `All-to-All` 位于 Attention 前后的关键路径上，只能借助多流和反向 Hook 对 `dq` / `dk` 通信与线性层权重梯度计算做局部掩盖。

为了绕开头数上限与跨机拥塞，**USP（Unified Sequence Parallelism，`arXiv:2405.07719`，开源实现 `feifeibear/long-context-attention`）**将上下文并行域划分为二维网格 $P = P_u \times P_r$：

- **内层 $P_u$（机内 NVLink）运行 Ulysses**：令 $P_u \le H_{kv}$（通常取机内卡数如 $4$ 或 $8$），在 NVSwitch 上跑满 `All-to-All` 带宽，且不触发 KV 复制。
- **外层 $P_r = P / P_u$（跨机 IB / RoCE）运行 Ring Attention**：仅在跨机节点间执行环形 P2P 传递，避免跨机 `All-to-All` 拥塞，并将跨机 KV 传输隐藏在 FlashAttention 计算背后。

`feifeibear/long-context-attention` 的 `LongContextAttention.forward`（`yunchang/hybrid/attn_layer.py`，commit `72df7da`）按三步串联这两维并行：先在 `ulysses_pg` 上调用 `SeqAllToAll4D` 把序列分片转置为局部头切片，再调用 `ring_attn_fn(..., group=self.ring_pg)`，最后在 `ulysses_pg` 上调用逆向 `SeqAllToAll4D` 还原布局。前向单卡发送量分别落在机内与跨机两层网络上：

- **机内 Ulysses（`All-to-All`）**：$\left(2 + \frac{2}{g}\right) \frac{P_u - 1}{P_u} \cdot \frac{N d}{P}$
- **跨机 Ring（P2P）**：每卡在 Ring 阶段持有 $N/P_r$ 序列长度与 $H_{kv}/P_u$ 个 KV 头（单块大小 $\frac{N d_{kv}}{P}$），经 $P_r - 1$ 步传递 $K, V$，发送量为 $2 (P_r - 1) \frac{N d_{kv}}{P} = 2 \frac{P_r - 1}{P_r} \cdot \frac{N d_{kv}}{P_u}$

下表对比四种方案在单层 Attention（$g = H_q / H_{kv}$）上的通信量与适用范围：

| 并行方案 | 单卡前向发送量 $V_{\mathrm{send, fwd}}$ | 单卡反向发送量 $V_{\mathrm{send, bwd}}$ | 随并行度 $P$ 变化 | 并行度上限与 GQA 敏感度 | 通信-计算重叠与拓扑适配 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Megatron TP+SP | $4 \frac{P-1}{P} N d$（整层含 MLP） | $4 \frac{P-1}{P} N d$（整层含 MLP） | 趋近常数 $4Nd$ | 受限于 $H_{kv}$ 与单卡 GEMM 效率 | 强依赖机内高带宽，需结合 async overlap |
| DeepSpeed-Ulysses | $\left(2 + \frac{2}{g}\right)\frac{P-1}{P^2} N d$（$P \le H_{kv}$） | 与前向相同 | 按 $1/P$ 递减 | 硬上限 $P \le H_q$；$P > H_{kv}$ 需复制 KV | 关键路径同步 `All-to-All`，适配机内 NVSwitch |
| Ring Attention | $2 \frac{P-1}{P} \frac{N d}{g}$ | $4 \frac{P-1}{P} \frac{N d}{g}$（传 $K,V,\mathrm{d}K,\mathrm{d}V$） | 趋近常数 $\frac{2Nd}{g}$ | 无头数上限；GQA 下流量缩减 $g$ 倍 | 环形 P2P 与 Attention 重叠，适配跨机 IB |
| 2D USP（$P_u \times P_r$） | 机内 $\left(2+\frac{2}{g}\right)\frac{P_u-1}{P_u}\frac{Nd}{P}$<br>跨机 $2\frac{P_r-1}{P_r}\frac{Nd}{g P_u}$ | 机内同前向<br>跨机 $4\frac{P_r-1}{P_r}\frac{Nd}{g P_u}$ | 机内按 $1/P$，跨机按 $1/(g P_u)$ | $P_u \le H_{kv}$，$P_r$ 无上限 | 机内走 NVLink，跨机 P2P 与计算重叠 |

---

## 5. 工程选型条件与延伸阅读

### 5.1 并行策略选型条件

按单卡通信量公式和集群互连拓扑，长上下文序列并行可按以下条件选择：

1. **单机内扩展（$P \le 8$ 且 $P \le H_{kv}$）**：直接启用 DeepSpeed-Ulysses。机内 NVSwitch 提供无拥塞全互联带宽，单卡通信量比 Ring Attention 更小、延迟更低，且直接复用任意单卡 FlashAttention 算子（含变长打包与稀疏掩码），无需修改注意力核。
2. **多机超长上下文（$P > 8$ 或 $P > H_{kv}$）**：采用 2D USP，将 $P_u$ 限制在机内且不超过 $H_{kv}$（如 $P_u = \min(8, H_{kv})$），其余扩展度交给跨机 Ring 维 $P_r = P / P_u$。若模型 KV 头数极少（例如 MQA 下 $H_{kv} = 1$ 或 $2$），直接退化为纯 Ring Attention（$P_u = 1$），避免反复复制 KV。
3. **与 TP、EP、DP 叠加时的通信域对齐**：在 4D/5D 混合并行中，TP 与 Ulysses 都依赖机内高带宽域；单机同时开启 TP 与 Ulysses 时，需满足 $\mathrm{TP} \times P_u \le \text{单机卡数}$，且 TP 切分后每卡剩余的 KV 头数 $H_{kv} / \mathrm{TP}$ 不小于 $P_u$。

### 5.2 相关文章

- **CP 下游显存边界与双布局对齐**：开启 Ulysses 或 Zigzag Ring CP 后，LM Head 之后若直接对 `[S, V]` logits 执行 `AllGather` 会抵消 CP 的显存收益，详见 [Context Parallelism 与 Sequence Packing 下的 LogP 显存优化：先算后聚与对齐边界](/post/verl-cp-packing-logp-memory-opt)。
- **MoE 专家并行中的 `All-to-All` 与双网格拓扑**：除序列并行外，`All-to-All` 也用于 MoE 的 Token 分发，结合 Megatron 双并行网格的分析见 [MoE 并行策略 TP Extend EP 与独立 ETP 设计：从算术强度退化到双网格拓扑](/post/moe-tp-extend-ep-parallel-design)。
- **集合通信梯度同步排障**：分布式训练出现梯度同步遗漏或 Grad Norm 异常时，可参考 [Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查与数学证明](/post/megatron-non-pp-grad-norm-dp-scaling-debug)。

---

## 参考文献

1. Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, Bryan Catanzaro. **[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)**. arXiv:1909.08053, 2019. — 提出列并行与行并行交替的张量并行切分及共轭算子对 $f / g$。
2. Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, Bryan Catanzaro. **[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)**. arXiv:2205.05198, 2022. — 提出与 TP 绑定的 Sequence Parallelism，将 `AllReduce` 拆解为 `AllGather` 与 `ReduceScatter` 并给出层内激活显存公式。
3. Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He. **[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)**. arXiv:2309.14509, 2023. — 提出基于两次 `All-to-All` 维度转置的序列并行算法，将单卡通信量降至 $O(N/P)$。
4. Hao Liu, Matei Zaharia, Pieter Abbeel. **[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)**. arXiv:2310.01889, 2023. — 提出基于环形 P2P 传递 KV 并与计算重叠的长上下文注意力并行方案。
5. Jiarui Fang, Shangchun Zhao. **[USP: A Unified Sequence Parallelism Approach for Long Context Generative AI](https://arxiv.org/abs/2405.07719)**. arXiv:2405.07719, 2024. — 提出融合 Ulysses 与 Ring Attention 的 2D 混合序列并行框架，解决 GQA 头数限制与跨机通信拥塞。
6. NVIDIA. **[Megatron-LM: `megatron/core/tensor_parallel/mappings.py`](https://github.com/NVIDIA/Megatron-LM/blob/750f75b1ecdead7dcc210c370ff14bd2661f26b0/megatron/core/tensor_parallel/mappings.py)**. GitHub (commit `750f75b`), 2026-12-20. — 核验 TP/SP 全部 `torch.autograd.Function` 前反向通信实现与 `_AllToAll` 不等长切分对调逻辑。
7. DeepSpeed Team. **[DeepSpeed: `deepspeed/sequence/layer.py`](https://github.com/deepspeedai/DeepSpeed/blob/d37cb2876bc05f8f8fb4d041b522aefbe3d9202a/deepspeed/sequence/layer.py)**. GitHub (commit `d37cb28`), 2026-12-18. — 核验 `_SeqAllToAll` 维度互换、`DistributedAttention` GQA 约束与 `torch.compile` 自定义通信算子注册。
8. Jiarui Fang et al. **[long-context-attention (yunchang): `yunchang/hybrid/attn_layer.py` & `yunchang/comm/all_to_all.py`](https://github.com/feifeibear/long-context-attention/blob/72df7da9421a71f26db57a3f53c5aaafdede03bb/yunchang/hybrid/attn_layer.py)**. GitHub (commit `72df7da`), 2026-11-26. — 核验 2D USP 混合序列并行层与 `SeqAllToAll4D` 实现。
