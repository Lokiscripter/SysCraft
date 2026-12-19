---
title: "MoE 并行策略 TP Extend EP 与独立 ETP 设计：从算术强度退化到双网格拓扑"
subtitle: "从细粒度 MoE 专家层切 TP 的 Roofline 退化与冗余通信出发，拆解 Megatron-LM 双并行网格、Token 分发链路与工程边界"
date: "2026-12-19"
updated: "2026-12-19"
category: "pre-training"
keywords: ["MoE", "Expert Parallelism", "Tensor Parallelism", "Megatron", "All-to-All"]
summary: "细粒度 MoE 在专家层继续沿用注意力层的 Tensor Parallelism 会切窄专家权重、压低 GEMM 算术强度，并叠加额外的 All-Gather 与 Reduce-Scatter 通信。本文结合 NVIDIA/Megatron-LM 主干源码，拆解 TP Extend EP 与独立 ETP 双并行网格、All-to-All 分发链路及工程选型边界。"
featured: false
---

在稠密大语言模型训练中，张量并行（Tensor Parallelism, TP）与序列并行（Sequence Parallelism, SP）能把单个解码器层内的注意力投影和前馈网络（FFN）沿隐藏维均匀切分到机内高速互连域。进入混合专家（Mixture of Experts, MoE）预训练后，注意力层仍保持稠密大矩阵形态，但路由专家前馈网络普遍走向细粒度拆分。如果专家层直接继承注意力层的 TP 维度并与专家并行（Expert Parallelism, EP）叠加，单专家权重矩阵会被切得很窄，同时在前反向路径上多出两轮专家内集合通信。

工程中常把“专家层取消 TP 切分、并将注意力层的 TP 进程维度并入扩展 EP 域”的策略称为 **TP Extend EP**。在 `NVIDIA/Megatron-LM` 主干代码中，这一策略统一由独立的专家张量并行度 `--expert-tensor-parallel-size`（简称 `ETP`）、专家模型并行度 `--expert-model-parallel-size`（`EP`）与序列并行 `--sequence-parallel`（`SP`）共同表达。下文所有源码路径、参数约束与通信语义均核对自 `NVIDIA/Megatron-LM` 主干提交 `417f81c`（2026-12-19）。

## 1. 问题起因：细粒度 MoE 在专家层切 TP 为何变慢

### 1.1 稠密 FFN 与细粒度专家的矩阵尺度差异

在稠密模型中，单层 SwiGLU FFN 的中间维度 $d_{\mathrm{ff}}$ 通常达到隐藏维度 $H$ 的 $2.5\times$ 至 $4\times$（例如 $H = 8192$ 对应 $d_{\mathrm{ff}} = 28672$）。按 $\mathrm{TP} = 8$ 切分后，单卡上的列并行输出宽为 $2 d_{\mathrm{ff}} / 8 = 7168$，行并行输入宽为 $d_{\mathrm{ff}} / 8 = 3584$。两个维度仍处于数千量级，Tensor Core 矩阵乘（GEMM）保持较高的计算密度，切分带来的机内通信开销容易被大矩阵计算覆盖。

现代大规模 MoE 模型把宽 FFN 拆分为上百个细粒度专家，同时提高每次激活的专家数量 $k$：

- **DeepSeek-V3**（arXiv:2412.19437）：隐藏维 $H = 7168$，路由专家数 $N_r = 256$，每 token 激活 $k = 8$ 个路由专家，单专家中间维度仅 $d_{\mathrm{ff}}^{\mathrm{moe}} = 2048$（SwiGLU 下 `fc1` 输出宽为 $2 d_{\mathrm{ff}}^{\mathrm{moe}} = 4096$，`fc2` 输入宽为 $2048$）。
- **Qwen3-235B-A22B**：隐藏维 $H = 4096$，路由专家数 $N_r = 128$，每 token 激活 $k = 8$ 个专家，单专家中间维度仅 $d_{\mathrm{ff}}^{\mathrm{moe}} = 1536$。

如果专家层继续沿用注意力层的 $\mathrm{TP} = 8$（即 $\mathrm{ETP} = 8$），DeepSeek-V3 单专家的 `fc2` 权重矩阵会被切窄到 $K_2 = d_{\mathrm{ff}}^{\mathrm{moe}} / 8 = 256$；Qwen3-235B-A22B 甚至跌至 $1536 / 8 = 192$。权重维度的骤降直接触发两项硬件瓶颈：算术强度跌落 Roofline 拐点，以及分组矩阵乘（Grouped GEMM）的切块碎片化。

### 1.2 算术强度跌破 Roofline 拐点与 Grouped GEMM 碎片化

对于 BF16（元素字节数 $b = 2$）下的单次矩阵乘 $\mathbf{A}_{M \times K} \mathbf{B}_{K \times N} = \mathbf{C}_{M \times N}$，理想零重读情况下的理论算术强度（Arithmetic Intensity, AI）定义为总浮点运算量与输入、权重、输出三张矩阵总访存字节数之比：

$$
\mathrm{AI}(M, K, N) = \frac{2 M K N}{b\,(M K + K N + M N)} = \frac{1}{\frac{1}{N} + \frac{1}{M} + \frac{1}{K}} \quad (\text{BF16},\; b = 2)
$$

上式表明，只要 $M$、$K$、$N$ 三个维度中任意一个明显变小，算术强度就会受限于最小维度。以 NVIDIA H100 SXM5 为参考基线（BF16 Tensor Core 峰值算力约 $989\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$），硬件 Roofline 拐点约为：

$$
\mathrm{Ridge}_{\mathrm{H100,BF16}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2\text{ FLOP/Byte}
$$

考察 64 卡训练 DeepSeek-V3 路由 MoE 层的典型单微批次场景：每个数据并行（DP）域微批次含 $T_{\mathrm{dp}} = 4096$ 个 token，注意力层开启 $\mathrm{TP} = 8$ 与序列并行（SP），因此每张卡进入 MoE 层时持有 $T_{\mathrm{local}} = T_{\mathrm{dp}} / \mathrm{TP} = 512$ 个 token。假设路由负载均衡，比较两种等显存配置下每个局部专家的实际 GEMM 形状与算术强度：

1. **传统叠加（$\mathrm{TP} = 8,\; \mathrm{ETP} = 8,\; \mathrm{EP} = 8$）**：每卡负责 $N_{\mathrm{local}} = 256 / 8 = 32$ 个专家，每个专家仅存 $1/8$ 权重。经过 `A2A(EP)` 与 `All-Gather(ETP)` 后，单个局部专家接收 $M = (512 \times 8 / 32) \times 8 = 1024$ 个 token。
   - `fc1` 形状 $(1024, 7168) \times (7168, 512)$：$\mathrm{AI}_1 \approx 325.8\text{ FLOP/Byte}$，仅略高于拐点。
   - `fc2` 形状 $(1024, 256) \times (256, 7168)$：$\mathrm{AI}_2 \approx 199.1\text{ FLOP/Byte}$，**跌破 H100 拐点**，退化为 HBM 访存受限（Memory-Bound），且归约维 $K_2 = 256$ 仅覆盖少量 Tensor Core 流水切片。
2. **TP Extend EP（$\mathrm{TP} = 8,\; \mathrm{ETP} = 1,\; \mathrm{EP} = 64$）**：每卡仅负责 $N_{\mathrm{local}} = 256 / 64 = 4$ 个**完整**专家。经过 `A2A(EP=64)` 后，单专家同样接收 $M = 512 \times 8 / 4 = 1024$ 个 token，但权重维度不再被切分。
   - `fc1` 形状 $(1024, 7168) \times (7168, 4096)$：$\mathrm{AI}_1 \approx 735.2\text{ FLOP/Byte}$（提升 $2.26\times$）。
   - `fc2` 形状 $(1024, 2048) \times (2048, 7168)$：$\mathrm{AI}_2 \approx 623.3\text{ FLOP/Byte}$（提升 $3.13\times$），稳居计算受限（Compute-Bound）区间。

除了单专家算术强度提升，Grouped GEMM 的任务粒度也同步改善。总浮点计算量相同时，传统叠加方案要把单卡计算拆成 32 组窄矩阵乘，而 TP Extend EP 将其收敛为 4 组全宽矩阵乘，减少了分组元信息与尾部波次（wave quantization）浪费。

### 1.3 ETP 叠加通信与 EP 路由通信账本

计算粒度之外，专家层切 TP 还会直接放大激活通信量。在 Megatron-Core 的 `MoEAlltoAllTokenDispatcher` 路径中，单张卡先对本地 $T_{\mathrm{local}}$ 个 token 按 Top-$k$ 复制重排为 $T_{\mathrm{local}} k$ 条专家输入，再沿 EP 域执行 Dispatch `All-to-All`；如果此时 $\mathrm{ETP} > 1$，同一 `expt_tp` 组内的多张卡共同持有同一批专家的不同权重切片，系统必须在专家计算前对 `A2A(EP)` 的输出再做一次 `All-Gather(ETP)`，在专家计算后再做一次 `Reduce-Scatter(ETP)`，最后执行 Combine `All-to-All`。

在均匀路由下，单卡单层前向的两项激活通信量分别为：

$$
V_{\mathrm{A2A}} = 2\,\frac{\mathrm{EP}-1}{\mathrm{EP}}\,T_{\mathrm{local}}\,k\,H\,b
$$

$$
V_{\mathrm{ETP}} = 2\,(\mathrm{ETP}-1)\,T_{\mathrm{local}}\,k\,H\,b
$$

公式中的系数 $2$ 对应前向的 Dispatch 与 Combine（或 `All-Gather` 与 `Reduce-Scatter`）。`All-Gather(ETP)` 与 `Reduce-Scatter(ETP)` 作用在已经被 Top-$k$ 展开后的张量上，因此其通信量同时乘以 $k$ 和 $(\mathrm{ETP} - 1)$。代入上述 64 卡 DeepSeek-V3 参数（$T_{\mathrm{local}} = 512,\; k = 8,\; H = 7168,\; b = 2\text{ B}$，单项基准块 $T_{\mathrm{local}} k H b = 56.0\text{ MB}$）：

- 传统路径（$\mathrm{ETP} = 8,\; \mathrm{EP} = 8$）：`A2A(EP)` 双向搬运 $98.0\text{ MB}$，额外 `AG(ETP) + RS(ETP)` 搬运 $2 \times 7 \times 56.0 = 784.0\text{ MB}$，单层前向总通信高达 $882.0\text{ MB/GPU}$。
- TP Extend EP（$\mathrm{ETP} = 1,\; \mathrm{EP} = 64$）：$V_{\mathrm{ETP}} = 0$，仅保留双向 `A2A(EP=64)`，单层前向总通信为 $2 \times \frac{63}{64} \times 56.0 = 110.25\text{ MB/GPU}$，总流量下降 $87.5\%$。

更关键的是物理域分解：在 8 卡单机集群上，传统方案的 `EP = 8` 组步长为 8，全部 7 个对端都跨节点，跨机 RDMA 流量为 $2 \times \frac{7}{8} \times 56.0 = 98.0\text{ MB/GPU}$；TP Extend EP 将 `EP` 扩展到 64 后，63 个对端中有 7 个位于本机 NVLink 内、56 个位于其余 7 个节点，跨机比例恰好仍是 $56 / 64 = 7 / 8$，跨机 RDMA 总字节数维持在 $98.0\text{ MB/GPU}$ 不变，而机内 NVLink 流量从 $784.0\text{ MB}$ 骤降至 $12.25\text{ MB}$。

## 2. 核心机制：TP Extend EP 与独立 ETP 双网格拓扑

### 2.1 从历史 `--moe-extended-tp` 到独立 `--expert-tensor-parallel-size`

理解社区中常见的命名差异，需要把两类方向相反的特性区分开：

- **早期 `--moe-extended-tp`（扩展专家 TP）**：2024 年 5 月合入 Megatron-LM（提交 `e61c3841` / `30d08d8f`），目标场景是单专家极大的粗粒度 MoE。它把单个专家的权重继续沿 $\mathrm{TP} \times \mathrm{EP}$ 维度切分以容纳超大专家权重，现已不再保留为最新主干的独立开关。
- **TP Extend EP（将 TP 维度并入 EP）**：目标场景是细粒度 MoE。注意力层与路由器维持原有 `TP + SP`，专家层不再切分单专家权重，而是把原本分配给 TP 的进程维度吸收为更宽的 EP 域，让原本位于同一 TP 组内的卡各自持有不同的完整专家。

在最新 `NVIDIA/Megatron-LM` 主干（`417f81c`）中，上述策略不需要额外的特化开关，而是由解耦后的**双并行网格**原生表达：用户在注意力与稠密层设置 `--tensor-model-parallel-size`（`TP`）并开启 `--sequence-parallel`（`SP`），在专家层独立指定 `--expert-tensor-parallel-size`（`ETP`）与 `--expert-model-parallel-size`（`EP`）。当用户显式设置 `--expert-tensor-parallel-size 1` 并将 `--expert-model-parallel-size` 扩大为原 $\mathrm{EP} \times \mathrm{TP}$ 时，框架即自动构造出精确的 TP Extend EP 拓扑。

### 2.2 双并行网格守恒约束与 Rank 映射

设集群总卡数为 $W$，流水线并行度为 $\mathrm{PP}$。在 `megatron/core/parallel_state.py` 中，Megatron-Core 为同一组物理 GPU 同时构建两套并行因子分解（暂不计入可选的 GTP 重物化轴）：

1. **稠密 / 注意力域（Dense Grid）**：负责 Embedding、Attention、LayerNorm、Router 与共享专家，满足
   $$
   W = \mathrm{TP} \times \mathrm{CP} \times \mathrm{DP} \times \mathrm{PP}
   $$
2. **路由专家域（Expert Grid）**：负责路由专家权重、Token 分发与专家梯度归约，其中 $\mathrm{CP}$ 在专家域折叠为 1，导出独立的专家数据并行度 $\mathrm{EDP}$：
   $$
   W = \mathrm{ETP} \times \mathrm{EP} \times \mathrm{EDP} \times \mathrm{PP}, \qquad \mathrm{EDP} = \frac{W}{\mathrm{ETP} \times \mathrm{EP} \times \mathrm{PP}}
   $$

由于流水线阶段划分必须在两套网格间严格对齐（`parallel_state.py:L1116` 强制校验两者的 `pp` 通信组完全一致），固定 $\mathrm{PP}$ 后，两套网格满足以下跨维度守恒方程：

$$
\mathrm{TP} \times \mathrm{CP} \times \mathrm{DP} = \mathrm{ETP} \times \mathrm{EP} \times \mathrm{EDP}
$$

当 $\mathrm{CP} = 1$ 时，方程简化为 $\mathrm{TP} \times \mathrm{DP} = \mathrm{ETP} \times \mathrm{EP} \times \mathrm{EDP}$。把 $\mathrm{ETP}$ 从 $\mathrm{TP}$ 降至 $1$ 后，释放出的 $\mathrm{TP}$ 倍卡数自由度只有两个去向：

- **并入 `EP`（即 TP Extend EP）**：令 $\mathrm{EP}' = \mathrm{EP} \times \mathrm{TP}$，$\mathrm{EDP}$ 保持不变。单卡专家显存总量与每专家接收 token 数 $M$ 均保持不变，同时获得全宽矩阵乘与零 ETP 通信。
- **并入 `EDP`（保机内 EP）**：保持 $\mathrm{EP}$ 不变，令 $\mathrm{EDP}' = \mathrm{EDP} \times \mathrm{TP}$。`EP` 轴落入最内侧步长为 1 的机内 NVLink 域，跨机只做专家梯度通信，但每卡需存放 $\mathrm{TP}\times$ 数量的局部专家，且单专家批次 $M$ 同步缩小 $\mathrm{TP}\times$。

在默认排布顺序 `order="tp-cp-ep-dp-pp"`（从左到右由内向外，最左侧维度 rank 步长为 1）下，以 16 卡（2 节点 × 8 卡）、16 个路由专家、注意力层固定 $\mathrm{TP} = 4, \mathrm{DP} = 4, \mathrm{CP} = 1, \mathrm{PP} = 1$ 为例，可以直观看到物理 rank 的映射变化：

- **传统叠加（$\mathrm{ETP} = 4,\; \mathrm{EP} = 4,\; \mathrm{EDP} = 1$）**：最内层 `expt_tp` 占用步长 1，因此 Rank `0..3` 共享 `E0–E3` 的 4 份切片，`EP` 组步长为 4（`{0,4,8,12}` 等）。
- **TP Extend EP（$\mathrm{ETP} = 1,\; \mathrm{EP} = 16,\; \mathrm{EDP} = 1$）**：最内层 `expt_tp` 坍缩为 1，`EP` 直接接管步长 1 的连续 rank。原 `TP` 组内的 4 张卡转化为连续的 4 个 `EP` rank，新旧编号满足 $\mathrm{ep\_rank}_{\text{new}} = \mathrm{ep\_rank}_{\text{old}} \times \mathrm{TP} + \mathrm{tp\_rank}$，16 张卡各自持有 1 个完整专家 `E0` 至 `E15`。

![MoE 双并行网格拓扑对比：传统 TPxEP 叠加与 TP Extend EP（ETP=1）在 16 卡双节点集群上的物理 rank 与权重切分映射](./assets/moe-tp-vs-etp-grid-topology.svg)

## 3. 端到端执行链路与 Megatron-Core 源码剖析

将独立 `ETP` 双网格落地到完整的前向、反向与优化器更新，框架需要协调四个关键模块：并行通信域初始化、SP 到 Router 的序列衔接、Token Dispatcher 的通信条件分支，以及专家权重切分与 `expt_dp` 梯度缩放。

### 3.1 并行通信域构建：`RankGenerator` 与 `HyperCommGrid`

在 `megatron/core/parallel_state.py`（`417f81c`）的 `initialize_model_parallel()` 中，Megatron-Core 先基于 `TP/CP/DP/PP` 实例化稠密域的 `token_rank_generator`，再以默认回退值 `expert_tensor_parallel_size = tensor_model_parallel_size`（仅当用户未传参时）计算 `expert_data_parallel_size`，并实例化独立的 `expert_decoder_rank_generator`：

```python title="megatron/core/parallel_state.py (417f81c, L1065-L1120 精简)"
token_rank_generator = RankGenerator(
    tp=tensor_model_parallel_size,
    ep=1,
    dp=data_parallel_size,
    pp=pipeline_model_parallel_size,
    cp=context_parallel_size,
    order=decoder_order,
    rank_offset=rank_offset,
    gtp_remat=gtp_remat_size,
)

if expert_tensor_parallel_size is None:
    expert_tensor_parallel_size = tensor_model_parallel_size
expert_tensor_model_pipeline_parallel_size = (
    expert_tensor_parallel_size
    * expert_model_parallel_size
    * pipeline_model_parallel_size
    * expert_gtp_remat_size
)
expert_data_parallel_size = world_size // expert_tensor_model_pipeline_parallel_size

expert_decoder_rank_generator = RankGenerator(
    tp=expert_tensor_parallel_size,
    ep=expert_model_parallel_size,
    dp=expert_data_parallel_size,
    pp=pipeline_model_parallel_size,
    cp=1,
    order=expert_order,
    rank_offset=rank_offset,
    gtp_remat=expert_gtp_remat_size,
)

assert token_rank_generator.get_ranks("pp") == expert_decoder_rank_generator.get_ranks("pp")
```

随后，`initialize_model_parallel()` 从 `expert_decoder_rank_generator` 中派生出全部专家侧通信组（`parallel_state.py:L1612-L1707`），并封装进 `ProcessGroupCollection` 透传给下游模块：

| 通信组字段（`ProcessGroupCollection`） | 枚举维度 | 典型用途 |
| :--- | :--- | :--- |
| `pg_collection.ep` | `ep` | `MoEAlltoAllTokenDispatcher` 的 Dispatch / Combine `All-to-All` |
| `pg_collection.expt_tp` | `tp`（即 `ETP`） | 专家内权重切分、`AG(ETP)` 与 `RS(ETP)`（`ETP = 1` 时退化为单卡无通信） |
| `pg_collection.tp_ep` | `tp-ep` | 元信息统计 `num_local_tokens_per_expert` 的全局聚合，以及 `allgather` 分发器通信域 |
| `pg_collection.expt_dp` | `dp`（即 `EDP`） | 专家权重梯度归约与分布式优化器分片域 |

在新引入的 `megatron/core/hyper_comm_grid.py`（`417f81c`）中，这一双视图抽象进一步泛化为 `HyperCommGrid.register_view(name, shape, dim_names, shared_dims)`：允许在同一段连续 rank 区间上注册多种因子分解视图，并在注册期自动校验共享维度（例如 `pp`）在各视图下的进程组成员完全一致。

### 3.2 Attention 到 Router 的 SP 衔接约束

双网格设计有一个容易忽略的前提：**当注意力层开启 `TP > 1` 且训练 MoE 层时，必须开启 `--sequence-parallel`（`SP`）**。

原因在于张量语义的边界衔接：

1. 如果关闭 SP，注意力层末端的 `RowParallelLinear` 会执行 `All-Reduce(TP)`，导致同一 `TP` 组内的每张卡都持有**完全相同**的整条序列 $[S, B, H]$。当专家层进入 `ETP = 1` 且将 `TP` 并入 `EP` 时，原本冗余复制的 $\mathrm{TP}$ 份相同 token 会被各自送进路由器，在扩展 `EP` 域上被重复路由并重复计算 $\mathrm{TP}$ 次。
2. 开启 SP 后，注意力层末端执行 `Reduce-Scatter(TP)`，每张卡仅保留不重叠的序列分片 $[S / \mathrm{TP}, B, H]$。在 `megatron/core/transformer/moe/moe_layer.py` 中，训练前向显式检查这一约束：

```python title="megatron/core/transformer/moe/moe_layer.py (417f81c, L810-L814)"
if self.training and self.attn_tp_group.size() > 1 and not self.config.sequence_parallel:
    raise ValueError(
        "During training, performance may degrade if MoE and tensor parallelism"
        "are enabled without also enabling sequence parallelism."
    )
```

路由器本身不需要做额外的跨卡张量切分。在 `megatron/core/transformer/moe/router.py:L125` 中，路由器权重与偏置在各卡保持完整副本，但被标记为 `sequence_parallel` 属性（`setattr(self.weight, 'sequence_parallel', self.config.sequence_parallel)`）：

- 前向阶段，每张卡直接对自己的本地序列分片 $[S / \mathrm{TP}, B, H]$ 独立计算门控打分、Top-$k$ 选路与概率归一化，无需在 Attention 与 MoE 之间插入额外的 `All-Gather` 或 `Split`。
- 反向阶段，由于每个 `TP` rank 只处理了整条序列的 $1/\mathrm{TP}$，Megatron-Core 根据 `sequence_parallel=True` 标记自动对路由器权重梯度在 `TP` 组内执行 `All-Reduce`，保证跨 `TP` 副本的路由器参数严格同步。

### 3.3 Token 分发与跨 ETP 边界通信：`MoEAlltoAllTokenDispatcher`

路由器输出本地分片的 `probs` 与布尔掩码 `routing_map` 后，控制权交给 `MoEAlltoAllTokenDispatcher`（`megatron/core/transformer/moe/token_dispatcher.py`）。理解 `ETP = 1` 为何能够免除专家内 TP 通信的关键，在于 `MoETokenDispatcher.__init__`（`L95-L100`）显式将模块内部的 `self.tp_group` 绑定为 `pg_collection.expt_tp`，而不是注意力层的 `pg_collection.tp`。

整条前向链路包含 7 个有序步骤（`token_dispatcher.py:L395-L403, L721-L851`）：

1. **`preprocess`**：统计本地路由给每个专家的 token 数 `num_local_tokens_per_expert`，在 `tp_ep_group` 上聚合全局计数，算出 `All-to-All` 的 `input_splits`、`output_splits` 与 `output_splits_tp`。
2. **`dispatch_preprocess`（Permutation 1）**：将本地 $[T_{\mathrm{local}}, H]$ 按目标专家重排并展开为 $[T_{\mathrm{local}} k, H]$。
3. **`token_dispatch`**：在 `self.ep_group` 上执行变长 `all_to_all`，把 token 与路由概率发送到目标专家所在的 rank。
4. **`dispatch_postprocess`**：仅当 `self.tp_size > 1`（即 $\mathrm{ETP} > 1$）时，在 `expt_tp` 上执行 `gather_from_sequence_parallel_region`；若本卡持有多个局部专家（`num_local_experts > 1`），再按局部专家编号做第二次重排（`sort_chunks_by_idxs`）。
5. **专家前向计算**：执行 `TEGroupedMLP`（`fc1` → 激活 → `fc2`）并乘以路由概率。
6. **`combine_preprocess`**：逆序还原局部专家排布；仅当 `self.tp_size > 1`（即 $\mathrm{ETP} > 1$）时，在 `expt_tp` 上执行 `reduce_scatter_to_sequence_parallel_region`，汇总切分后的 `fc2` 部分和。
7. **`token_combine` 与 `combine_postprocess`**：在 `self.ep_group` 上执行逆向 `all_to_all` 并 `unpermute` 还原回原始序列分片形状 $[S/\mathrm{TP}, B, H]$，直接衔接下一个解码器层的残差连接与 `All-Gather(TP)`。

核心通信分支在 `token_dispatcher.py` 中的实现如下：

```python title="megatron/core/transformer/moe/token_dispatcher.py (417f81c, L721-L851 精简)"
# 1. token_dispatch: 沿 EP 域发送重排后的 token 与概率
global_input_tokens = all_to_all(
    self.ep_group, permutated_local_input_tokens, self.output_splits, self.input_splits
)
global_probs = all_to_all(
    self.ep_group, permuted_probs, self.output_splits, self.input_splits
)

# 2. dispatch_postprocess: self.tp_size == expt_tp.size()
# 当 ETP = 1 时直接跳过，消除全部专家内 All-Gather 通信
if self.tp_size > 1:
    output_split_sizes = None if self.output_splits_tp is None else self.output_splits_tp.tolist()
    global_input_tokens = gather_from_sequence_parallel_region(
        global_input_tokens, group=self.tp_group, output_split_sizes=output_split_sizes
    )
    global_probs = gather_from_sequence_parallel_region(
        global_probs, group=self.tp_group, output_split_sizes=output_split_sizes
    )

# ... 本地专家 Grouped GEMM (fc1 -> act -> fc2) ...

# 3. combine_preprocess: 当 ETP = 1 时直接跳过 Reduce-Scatter
if self.tp_size > 1:
    input_split_sizes = None if self.output_splits_tp is None else self.output_splits_tp.tolist()
    hidden_states = reduce_scatter_to_sequence_parallel_region(
        hidden_states.to(self.probs.dtype), group=self.tp_group, input_split_sizes=input_split_sizes
    ).to(hidden_states.dtype)

# 4. token_combine: 沿 EP 域收回专家输出
permutated_local_input_tokens = all_to_all(
    self.ep_group, hidden_states, self.input_splits, self.output_splits
)
```

对照两条链路的数据流与下方定量账本，可以清楚看到 `ETP = 1` 带来的双重结构收益：跳过两侧 `expt_tp` 集合通信，同时让中间的 Grouped GEMM 恢复完整权重宽度。

![单层 MoE 前向执行链路、通信量账本与单专家 GEMM 算术强度对比（64 卡 DeepSeek-V3 路由专家，BF16）](./assets/moe-etp-dispatch-comm-roofline.svg)

> [!NOTE] `alltoall` 分发器与 `allgather` 分发器的通信边界
> 除了 `MoEAlltoAllTokenDispatcher`，Megatron-Core 还提供 `MoEAllGatherTokenDispatcher`（`token_dispatcher.py:L252-L385`）。后者直接在 `tp_ep_group` 上对**未按 Top-$k$ 展开**的隐状态执行 `All-Gather`（单向搬运 $(\mathrm{ETP}\cdot\mathrm{EP} - 1)\,T_{\mathrm{local}} H b$），反向/Combine 执行 `Reduce-Scatter`。当 $\mathrm{EP}$ 极小且 $\mathrm{ETP}\cdot\mathrm{EP} \le k$ 时，对未展开 token 做 `All-Gather` 可以避免同一 token 向多个专家重复发送的广播放大；一旦进入大规模扩展 EP（例如 $\mathrm{EP} = 64 \gg k = 8$），`All-Gather` 流量会暴涨至 `All-to-All` 的 $\frac{\mathrm{EP}}{k} = 8\times$，因此大 EP 场景必须使用 `alltoall` 或基于 DeepEP / NCCL-EP 的 `flex` 分发器。

### 3.4 专家权重切分、梯度缩放与分布式优化器分片

通信链路之外，专家层自身的参数构造与梯度归约也全部以 `expt_tp` 与 `expt_dp` 为准：

1. **权重切分与显式通信关闭**：在 `megatron/core/transformer/moe/experts.py`（`TEGroupedMLP.__init__`, `L315-L363`）与 `megatron/core/extensions/transformer_engine.py`（`TEGroupedLinear.__init__`, `L3270-L3305`）中，专家的 `linear_fc1` 与 `linear_fc2` 均从 `pg_collection.expt_tp` 读取并行度 `tp_size`：
   - 列并行 `linear_fc1` 将输出维切分为 `output_size // tp_size`；
   - 行并行 `linear_fc2` 将输入维切分为 `input_size // tp_size`；
   - 同时关闭 Transformer Engine 内部隐式 TP 通信（`parallel_mode = None`），由 Token Dispatcher 统一接管。
   - 当 `ETP = 1` 时，`tp_size = 1`，单专家 `fc1` 与 `fc2` 保持完整权重形状，并且支持开启 `TEGroupedMLP` 的算子融合路径（`experts.py:L593` 明确要求 `self.tp_group.size() == 1` 才能启用 TE Op Fuser 融合 SwiGLU）。

2. **梯度归约域与缩放因子修正**：在 `megatron/core/distributed/distributed_data_parallel.py`（`L326-L352, L862-L867`）中，DDP 通过 `is_expert_parallel = not getattr(param, 'allreduce', True)` 将参数隔离到独立缓冲桶：
   - 非专家参数在 `intra_dp_cp_group`（大小为 $\mathrm{DP} \times \mathrm{CP}$）上做梯度归约；
   - 专家参数在 `intra_expt_dp_group`（大小为 $\mathrm{EDP}$）上做梯度归约。
   - 因为全局损失是在全部 $\mathrm{DP} \times \mathrm{CP}$ 个样本分片上求平均的，如果集体通信启用 `average_in_collective=True`（即归约时默认除以通信组大小），专家梯度仅被除以 $\mathrm{EDP}$ 而非 $\mathrm{DP} \times \mathrm{CP}$，幅值会偏大 $\frac{\mathrm{DP}\cdot\mathrm{CP}}{\mathrm{EDP}}$ 倍。为此，DDP 显式乘以校正因子：

```python title="megatron/core/distributed/distributed_data_parallel.py (417f81c, L326-L352 精简)"
if self.ddp_config.average_in_collective:
    gradient_scaling_factor = 1.0
    expert_gradient_scaling_factor = self.expt_dp_group.size() / self.dp_cp_group.size()
else:
    data_parallel_world_size = self.dp_cp_group.size()
    gradient_scaling_factor = 1.0 / data_parallel_world_size
    expert_gradient_scaling_factor = (
        1.0 / data_parallel_world_size
    ) * expert_gtp_correction
```

3. **分布式优化器状态分片**：在 `megatron/core/optimizer/distrib_optimizer.py`（`L738-L770`）中，启用 Distributed Optimizer（ZeRO-1 语义）后，非专家参数的 FP32 主权重与 Adam 一二阶矩按 `dp_cp_group` 切分，专家参数的主权重与优化器状态则按 `expert_data_parallel_world_size`（即 $\mathrm{EDP}$）对齐分片。这意味着在总卡数固定时，若将 $\mathrm{TP}$ 自由度并入 $\mathrm{EP}$（$\mathrm{EDP}$ 不变），专家优化器显存与基线持平；若不扩 $\mathrm{EP}$ 而并入 $\mathrm{EDP}$，优化器状态会被切得更细，但每卡需承载的 BF16 专家参数副本会成倍增加。

## 4. 定量对比与工程适用边界

### 4.1 64 卡细粒度 MoE 三种配置对照

回到第 1 节的 64 卡（8 节点 × 8 卡 H100 SXM5）DeepSeek-V3 路由 MoE 配置（$H = 7168,\; d_{\mathrm{ff}}^{\mathrm{moe}} = 2048,\; N_r = 256,\; k = 8,\; \mathrm{TP} = 8,\; \mathrm{DP} = 8,\; \mathrm{CP} = 1,\; \mathrm{PP} = 1,\; T_{\mathrm{dp}} = 4096,\; T_{\mathrm{local}} = 512$，BF16 精度），将三种典型的并行组合并列对比：

| 指标（单层、单卡视角） | A. 传统叠加（`ETP=8, EP=8, EDP=1`） | B. TP Extend EP（`ETP=1, EP=64, EDP=1`） | C. 仅关 ETP 留机内 EP（`ETP=1, EP=8, EDP=8`） |
| :--- | :---: | :---: | :---: |
| 每卡局部专家数 $N_{\mathrm{local}}$ | 32（各存 $1/8$） | 4（完整权重） | 32（完整权重） |
| 单专家路由 token 数 $M$ | 1024 | 1024 | 128 |
| `fc1` GEMM 形状与 AI（FLOP/B） | $(1024, 7168) \times (7168, 512)$ · `325.8` | $(1024, 7168) \times (7168, 4096)$ · `735.2` | $(128, 7168) \times (7168, 4096)$ · `122.0` |
| `fc2` GEMM 形状与 AI（FLOP/B） | $(1024, 256) \times (256, 7168)$ · `199.1`（受限） | $(1024, 2048) \times (2048, 7168)$ · `623.3` | $(128, 2048) \times (2048, 7168)$ · `118.5`（受限） |
| 单层专家 BF16 权重显存 | 336.0 MB | 336.0 MB | 2688.0 MB（$8\times$） |
| 前向跨机 RDMA 流量 | 98.0 MB（7 对端） | 98.0 MB（56 对端） | 0.0 MB（机内 EP） |
| 前向机内 NVLink 流量 | 784.0 MB（ETP AG+RS） | 12.25 MB（机内 A2A） | 98.0 MB（机内 A2A） |
| 单层前向总通信量 | 882.0 MB | 110.25 MB（$-87.5\%$） | 98.0 MB（$-88.9\%$） |

对照 B 与 C 可以得出一条重要的工程推论：**单纯设置 `--expert-tensor-parallel-size 1` 而不配合扩展 `EP`（方案 C）并不等价于 TP Extend EP**。在方案 C 中，虽然 `EP = 8` 缩回单机 NVLink 彻底消除了跨机 `All-to-All`，但单卡专家参数显存直接膨胀 $8\times$（58 层路由专家仅 BF16 权重就占约 $152\text{ GB}$，在未叠 FSDP2/ZeRO-3 分片前无法装入单卡 HBM）；更重要的是，由于 `EP` 未扩大且取消了 `AG(ETP)` 的 token 汇聚效应，每专家平均 token 数 $M$ 从 1024 暴跌至 128，导致 `fc1` 与 `fc2` 双双跌入 `120 FLOP/Byte` 附近的访存受限区间。

只有像方案 B 那样在 `ETP = 1` 的同时将原 `TP` 维度并入 `EP`，才能同时守住单卡显存基线与单专家批次 $M$，把 GEMM 推回高算术强度区间，并削掉 $784\text{ MB}$ 的机内 ETP 集合通信。

### 4.2 何时不建议把 ETP 压到 1

TP Extend EP 针对细粒度 MoE 效果明显，但在以下四类场景中，强行将 `ETP = 1` 并无上限扩展 `EP` 会引发反向退化，需要保留 $\mathrm{ETP} > 1$ 或采用折中网格（例如 $\mathrm{ETP} = 2,\; \mathrm{EP} = 32$）：

1. **粗粒度超大专家受显存硬上限约束**：如果模型总专家数很少（例如 8 或 16 专家），而单个专家的 $d_{\mathrm{ff}}^{\mathrm{moe}}$ 超过 $14336$ 甚至 $28672$，扩展 `EP` 的上限受制于总专家数（$\mathrm{EP} \le N_r$）。此时单个专家自身的参数与激活显存可能撑爆单卡，且切分 `ETP = 2` 或 `4` 后矩阵宽度仍保持在数千量级，保留适度 `ETP` 是合理选择。
2. **跨节点 RDMA 小包扇出与延迟敏感**：如上表所示，方案 B 与方案 A 的跨机 RDMA 总字节数虽然同为 $98.0\text{ MB/GPU}$，但每张卡的跨机 RDMA 对端数从 7 个增加到 56 个，单次点对点消息切片缩小为原来的 $1/8$。当微批次较短（例如 $T_{\mathrm{dp}} = 1024$，$T_{\mathrm{local}} = 128$）或集群跨机网络拥塞控制较弱时，细碎小包的 RDMA 延迟可能抵消算力收益。工程上通常需配合节点受限路由（Node-Limited Routing，限制单 token 最多路由至 $M \le 4$ 个节点）或机内 NVLink 聚合后再跨机转发的分层 `All-to-All`（如 DeepEP）来压低跨机扇出。
3. **局部专家数过少放大负载不均长尾**：在无丢弃 token（dropless）训练下，整层耗时取决于负载最重的那张卡。当每卡持有 32 个专家时，多个专家的瞬时负载波动可以在单卡内产生统计平滑效应；当 `EP` 扩展到每卡仅剩 1–4 个专家时，单个热门专家的过载会直接放大为整卡长尾等待，必须配合高质量的负载均衡机制（如无辅助损失动态偏置更新）使用。
4. **局部专家计算已被大微批次拉满且跨机网络极弱**：如果业务允许极大微批次（使单专家 $M$ 在小 `EP` 下也能超过 512）并且叠加了 FSDP2 跨 `EDP` 参数分片，方案 C 这类“将 `EP` 锁定在单机 NVLink 内、把跨机通信全部转为可预取重叠的权重/梯度 `EDP` 通信”的策略，在弱 RDMA 集群上反而可能优于超大跨机 `EP`。

## 5. 站内关联与延伸阅读

MoE 分布式训练中的网格规划、负载均衡与架构降维彼此耦合，可以结合站内以下文章对照阅读：

- **[VeOmni 的 FSDP2 与 EP 组合设计：DeviceMesh 维度排序与 ep_outside 权衡](/post/veomni-fsdp2-ep-devicemesh-design)**：对比 Megatron-Core 静态 3D/ETP 网格与 PyTorch 原生 FSDP2 + EP 双 `DeviceMesh` 设计，深入拆解如何将 `EP` 锁定在单机高带宽域而把参数分片通信移到跨机重叠。
- **[DeepSeek-V3 Auxiliary-Loss-Free 负载均衡：无辅助损失偏置更新与 Megatron-LM 实现](/post/deepseek-v3-auxiliary-loss-free-moe-balancing)**：详解扩展大 `EP` 时必不可少的配套机制——无辅助损失动态偏置均衡与 Node-Limited Routing 如何抑制热点专家长尾和跨机扇出。
- **[Latent MoE 架构设计与训练稳定化：从潜空间通信压缩到 Kimi K3 实践](/post/latent-moe-architecture-and-stability)**：当 `ETP = 1` 消除冗余张量通信后，MoE 的剩余通信硬开销集中在 `All-to-All` 的隐维度 $H$；该文拆解如何通过潜空间投影直接压缩 `All-to-All` 传输带宽。

## 参考文献

1. NVIDIA Megatron-LM Team. **[NVIDIA/Megatron-LM Mainline Source Code (`417f81c`)](https://github.com/NVIDIA/Megatron-LM/tree/417f81c937755c03e781a27fdb5b7ab2a17512f9)**. GitHub, 2026-12-19. — 本文核验双并行网格（`parallel_state.py`、`hyper_comm_grid.py`）、`MoEAlltoAllTokenDispatcher`（`token_dispatcher.py`）、`TEGroupedMLP`（`experts.py`、`transformer_engine.py`）与 DDP/DistributedOptimizer 专家梯度缩放实现的一手代码基线。
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — 提供细粒度 MoE（$H=7168,\; d_{\mathrm{ff}}^{\mathrm{moe}}=2048,\; 256$ 选 $8$）模型规格、跨节点专家并行与 Node-Limited Routing 的大规模预训练实践。
3. Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro. **[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)**. arXiv:2205.05198, 2022. — 提出与张量并行配套的序列并行（Sequence Parallelism）机制，是 Attention `TP` 与 MoE `ETP = 1` 直接衔接的基础前提。
4. Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. **[GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)**. arXiv:2006.16668, 2020. — 奠定大规模 MoE 专家并行（EP）与 `All-to-All` Token Dispatch / Combine 通信模式。
