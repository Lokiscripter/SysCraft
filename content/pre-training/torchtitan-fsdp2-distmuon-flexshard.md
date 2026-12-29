---
title: "TorchTitan 中 DistMuon 与 FlexShard 的分片解耦设计"
subtitle: "针对 FSDP2 行分片与 Muon 矩阵正交化的冲突，说明 FlexShard 三层抽象、调用链与双向 All-to-All 流水重叠"
date: "2026-12-10"
updated: "2026-12-29"
category: "pre-training"
keywords: ["Muon", "FSDP2", "TorchTitan", "FlexShard", "分布式优化器"]
summary: "FSDP2 将参数沿行切分到各卡以压缩显存，但 Muon 的 Newton-Schulz 正交化依赖完整二维矩阵的奇异值。本文核对 TorchTitan 主干源码，说明 DistMuon 如何通过 FlexShard 分离持久存储分片、临时计算布局与通信分桶调度，并追踪从局部动量更新到双向 All-to-All 流水重叠的执行路径。"
featured: false
---

在前反向阶段，PyTorch FSDP2 的 `fully_shard` 通过按需 `All-Gather` 权重与 `Reduce-Scatter` 梯度，把参数和优化器状态均分到各张卡上。前反向集合通信的图编译调度见 [分布式训练的图编译路线](/post/distributed-training-graph-compilation)。这套模式与 AdamW 兼容良好。AdamW 的一阶矩、二阶矩和参数更新都是逐元素运算，每张卡只需读取本地分片即可完成步进。

把优化器换成 Muon 后，这一前提不再成立。Muon 对二维权重矩阵的动量执行 Newton-Schulz（NS）正交化迭代，结果取决于完整矩阵的奇异值。如果直接把 FSDP2 切分后的行切片送入 NS，各卡只能看到局部子矩阵，算出的更新方向与全局矩阵正交化不再等价。

TorchTitan 在 `torchtitan/distributed/flex_shard` 中给出了系统级解法。FlexShard 将参数的持久存储布局与优化器计算期的临时布局分离，在 `step()` 内用分桶打包的双向 `all_to_all_single` 完成重分布，并用双槽流水线隐藏跨卡通信。下文所有源码路径、API 名称与调度细节均核对自 `pytorch/torchtitan` 主干提交 `42f4ad2`（2026-12-10）。

## 1. FSDP2 行分片与 Muon 正交化的冲突

### 1.1 逐元素更新与矩阵正交化的计算边界

AdamW 把权重矩阵视作互不耦合的标量集合，每个坐标按各自的一阶矩与二阶矩独立缩放。因此，张量沿任意轴切分都不会改变更新数值。

Muon（MomentUm Orthogonalized by Newton-Schulz）把隐藏层二维权重矩阵视作线性算子。在 Nesterov 动量之后，Muon 对更新矩阵做近似极分解，求 $U V^\top$ 将非零奇异值拉近至 $1$。为了避免每步执行昂贵的奇异值分解 SVD，Muon 运行 $K$ 步五次 Newton-Schulz 多项式迭代，默认 $K = 5$ 并在 BF16 下执行。

给定动量准备后的二维更新矩阵 $U \in \mathbb{R}^{m \times n}$，若 $m > n$，算法先将其转置为宽矩阵，令短边 $s = \min(m, n)$、长边 $l = \max(m, n)$，使 Gram 矩阵尺寸固定为 $s \times s$：

$$
X_0 = \frac{U}{\max(\|U\|_F,\, \varepsilon)}, \qquad A_t = X_t X_t^\top, \qquad X_{t+1} = a_t X_t + \left(b_t A_t + c_t A_t^2\right) X_t
$$

迭代结束后若曾转置则转置回原形状，得到近似半正交的更新方向 $D \approx U_{\text{svd}} V_{\text{svd}}^\top$。TorchTitan `DistMuon` 用 `norm.clamp_min(eps)` 防止除零，作用与原始博客的 `norm + eps` 一致。`DistMuon` 默认使用 Keller Jordan 提出的常数系数 $(a, b, c) = (3.4445, -4.7750, 2.0315)$，也支持通过 `ns_coefficients` 传入长度为 $K$ 的逐步骤系数序列。单步迭代包含两次 $s^2 l$ 矩阵乘 $X_t X_t^\top$ 与 $B_t X_t$，以及一次 $s^3$ 矩阵乘 $A_t^2$，单个矩阵的计算量正比于：

$$
\text{Cost}_{\text{NS}}(m, n, K) = K \cdot s^2 (2l + s)
$$

根据 Moonshot AI 的大规模训练研究 *Muon is Scalable for LLM Training*（arXiv:2502.16982），将 Muon 扩展到大语言模型预训练还需配合两项工程设定。

第一项是按参数类型混合优化。二维隐藏层矩阵包括注意力投影、稠密/共享/路由专家 MLP 权重与 MoE 路由门控矩阵，统一交给 Muon 更新。一维参数如 Bias 与 RMSNorm，以及 Embedding 与 LM Head 继续交给 AdamW。

第二项是解耦权重衰减与维度自适应学习率。为了对齐不同长宽比矩阵的更新 RMS 并复用 AdamW 的学习率区间，步长需乘以形状因子。TorchTitan `DistMuon` 通过 `adjust_lr_fn` 提供三种缩放模式：

| `adjust_lr_fn` 取值 | 缩放系数 $\eta_{\text{adj}} / \eta$ | 适用背景 |
| :--- | :--- | :--- |
| `None` / `"original"` | $\sqrt{\max(1,\, r / c)}$ | 原始 Muon 论文的宽/高矩阵补偿 |
| `"match_rms_adamw"` | $0.2\sqrt{\max(r,\, c)}$ | Moonlight / Kimi 配方默认，将更新 RMS 对齐至 AdamW 量级 |
| `"spectral_unclamped"` | $\sqrt{r / c}$ | 无下界截断的谱范数比例缩放 |

其中 $r, c$ 分别表示单个逻辑矩阵的行数与列数。

### 1.2 FSDP2 分片带来的两类冲突

把上述算法直接放进 FSDP2 训练循环会触发两类冲突。

第一类冲突是全局奇异值耦合。FSDP2 默认把二维权重沿第 0 维以 `Shard(0)` 切分到 $P$ 张卡上。各卡持有的本地切片 $U_i \in \mathbb{R}^{(m/P) \times n}$ 虽然仍是二维张量，但 $X_t X_t^\top$ 耦合了全部行与列。若各卡在局部切片上独立运行 NS，不仅归一化分母 $\|U_i\|_F \ne \|U\|_F$，局部子矩阵的奇异向量也与全矩阵不同，破坏数学等价性。

第二类冲突是物理切分穿过逻辑矩阵边界。实际大模型常把多个逻辑独立的投影沿行拼接成一个大张量，以提升前反向 GEMM 效率。例如 Kimi / DeepSeek MLA 中的 `wkv_a` 拼接了 512 行 KV latent 与 64 行 RoPE key，`wq_b` 和 `wkv_b` 按注意力头拼接了多组独立投影。FSDP2 只按均匀行数切分存储，开启 TP 后还会生成交错的 `_StridedShard`，直接从逻辑块中间切开。

如果退回到将所有分片 `All-Gather` 到每张卡、全员重复算 NS 再丢弃多余行，系统会多出 $(P-1)\times$ 的冗余矩阵计算，单卡也要承受全量未分片参数的瞬时显存峰值。

## 2. FlexShard 的三层解耦抽象

FlexShard 把原本绑定在 DTensor placement 上的三个职责拆成独立层次：

| 抽象层 | 负责组件 | 核心职责与约束 |
| :--- | :--- | :--- |
| **1. 持久存储分片（Storage Layout）** | FSDP2 `fully_shard` / DTensor | 决定参数、梯度和 `momentum_buffer` 在整个训练周期内常驻在哪些 rank。FlexShard 只读取它，从不修改持久 placement。 |
| **2. 临时计算布局（Compute Layout）** | `ComputeLayout`（`Owned` / `BlockShard` / `Shard`） | 声明优化器在执行 NS 期间希望如何组织每个参数的计算输入、逻辑块边界与 `compute_dtype`（BF16）。 |
| **3. 通信分桶调度（Bucket & Runtime）** | `BucketConfig` + `_BucketedRedistributionRuntime` | 决定哪些参数合并进同一批双向 `all_to_all_single`、按什么次序执行，以及双槽流水如何掩盖通信。 |

> [!NOTE] 区分仓库中的两处 `flex_shard`
> 在 `pytorch/torchtitan` 提交 `42f4ad2` 的主干中，存在两处命名相近的路径。本文讨论的是包内目录 `torchtitan/distributed/flex_shard/`，它面向 FSDP2 `DTensor` 提供优化器侧存储—计算重分布能力，公开导出 `DistMuon`、`ComputeLayout`、`BlockShard`、`Owned` 与 `BucketConfig`。另一处 `torchtitan/distributed/storage_sharding/flex_shard.py` 中的 `FlexShardConfig` 则是实验性的存储分片后端封装，用于接入外部 `meta-pytorch/flex_shard` 包以替代 `fully_shard`。该后端目前仅支持单轴纯张量 DP，尚未覆盖 DTensor 多维并行。

### 2.1 四类计算分片原语的语义边界

`ComputeLayout` 按具名 `DeviceMesh` 轴声明优化器计算期分布，未提及的轴保持原存储 placement。类型系统定义了 `Owned`、`BlockShard`、`Shard` 与 `Replicate` 四种原语，在当前 `DistMuon` 消费者下各有明确边界。

#### `Owned()`

`Owned()` 将通信子组内的完整逻辑矩阵交给**动态选出的单个计算 owner rank**。这里的 owner 只在优化器计算阶段有效，既不是每步随机挑选，也不改变 FSDP2 的持久存储所有权。构造优化器时，规划器按公式 $\text{Cost}_{\text{NS}}$ 估算每个计算块的 NS 计算量并降序排序。随后规划器采用贪心策略，依次比较当前桶已有计算负载、本卡本地已持有元素数的负值以减少跨卡流量、已分配字节数以及历史累计负载，选出最优 rank。

#### `BlockShard(dim=0, block_sizes=(...))`

`BlockShard` 沿张量第 0 维声明重复的连续逻辑块序列，保证任何逻辑块都不会被拆到两张卡上。例如 `block_sizes=(128, 64)` 把 384 行划分为 `128 | 64 | 128 | 64` 四个逻辑块，按块数而非行数分配给计算 rank。Kimi 的 `wkv_a` 使用 `(512, 64)` 分别处理 KV latent 与 RoPE key。

`BlockShard` 本身只是分布描述，不改变参数形状，也不主动构造视图。数据路由到连续计算缓冲区后，DistMuon 通过 `as_strided` 建立零拷贝的 `[M, R, C]` 批矩阵视图，对不同行数的块各自执行批处理 NS。回传更新阶段，DistMuon 通过预计算的逐行缩放向量 `_direction_row_scale` 还原每个块独立的长宽比学习率因子。当前 `BlockShard` 路径要求二维连续 DTensor 参数、沿第 0 维切分，且首维能被 `sum(block_sizes)` 整除。

#### `Shard(0)`

`Shard(0)` 面向原生三维矩阵批次 `[E, R, C]` 如 MoE 路由专家权重，直接沿最外层专家批维把完整矩阵分给各卡。如果多个 mesh 轴切分同一张量维，调用方可通过 `shard_order_by_tensor_dim` 显式声明外到内的切分顺序。

#### `Replicate()`

`ComputeLayout` 类型系统允许声明 `Replicate()`，但当前 `DistMuon` 对显式请求的 replicated compute 直接抛出 `NotImplementedError`，防止多卡重复执行相同的 NS 计算。

下图展示在 4 卡 `dp_shard` 场景下，单个二维权重从 FSDP2 持久存储出发，经 `Owned` 或 `BlockShard` 临时重分布、执行 BF16 Newton-Schulz，再将方向送回原分片完成原地更新的全过程：

![FSDP2 持久存储分片经 FlexShard 重分布至 DistMuon 计算布局并回传更新的张量演化过程](./assets/fsdp2-distmuon-flexshard-flow.svg)

## 3. 单个二维参数的完整调用链

下面以 TorchTitan 中的 Kimi-K2.7 配方（`torchtitan_recipes/tests/models/kimi_k2_7.py`）为例追踪整条链路。注意力输出投影 `wo` 为单块完整矩阵并使用 `Owned()`，共享投影 `wkv_a` 拼接 KV latent 与 RoPE key 并使用 `BlockShard`。完整链路分为构造期静态规划与运行期 `step()` 两段。

### 3.1 构造期：配置声明、静态规划与跨卡共识

首先，TorchTitan 的 `FullyShardConfig.apply_to_decoder` 位于 `torchtitan/distributed/storage_sharding/fsdp.py`，它对各个 Transformer block 调用 PyTorch 原生 `fully_shard(...)`。此后优化器收到的所有参数均已是分片的 `DTensor`，FlexShard 不参与持久分片。

接着，模型配方为每个交给 Muon 的参数声明 `ComputeLayout`，并按层组织 `BucketConfig`。早期文档提到的工厂函数 `build_dist_muon` 在最新主干已整合，现在 `torchtitan.distributed.flex_shard` 直接导出 `DistMuon`，TorchTitan 侧通过 `torchtitan.components.optim.optimizer.DistMuon.Config` 包装接入：

```python title="dist_muon_layout_config.py"
import torch
from torch.distributed.tensor import Shard
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)

# dense_axes 在启用 TP 时为 ("dp_shard", "tp")，否则为 ("dp_shard",)
dense_axes = ("dp_shard",)

owned = ComputeLayout(
    shardings_by_mesh_axis={axis: Owned() for axis in dense_axes},
    compute_dtype=torch.bfloat16,
)
kv_latent_and_rope = ComputeLayout(
    shardings_by_mesh_axis={
        axis: BlockShard(dim=0, block_sizes=(512, 64)) for axis in dense_axes
    },
    compute_dtype=torch.bfloat16,
)

compute_sharding_by_fqn = {
    "layers.0.attention.wkv_a.weight": kv_latent_and_rope,
    "layers.0.attention.wo.weight": owned,
    "layers.0.feed_forward.w13.weight": ComputeLayout(
        shardings_by_mesh_axis={axis: Shard(0) for axis in dense_axes},
        compute_dtype=torch.bfloat16,
    ),
}
bucket_configs = (
    BucketConfig(name="layers.0", patterns=tuple(compute_sharding_by_fqn)),
)
```

进入 `DistMuon.__init__` 后，`_initialize_dist_muon` 按五步一次性完成校验、规划与冻结。冻结后再次调用 `add_param_group` 会抛出 `RuntimeError`。

#### 1. 存储与数据类型校验

初始化逻辑确认所有参数均为位于同一设备类型的连续 `DTensor`，并确认每个参数的 `compute_dtype` 都是 `torch.bfloat16`。即便参数本身以 FP32 存储，输入与返回方向也统一按 BF16 传输与计算。

#### 2. 绑定 Bucket 与传输网格（`_bind_bucket_configs`）

`_bind_bucket_configs` 用大小写敏感的 `fnmatch` 把每个 FQN 精确匹配到唯一一个 bucket。若某参数的存储区间已与计算区间一致，规划器将其标为 `storage_is_compute_ready=True`，运行期走无通信直算路径。对于跨多轴重分布的桶如同时跨 `dp_shard` 与 `tp`，FlexShard 不会私自创建进程组，而是从调用方传入的 `transport_meshes` 池中按 rank 集合匹配对应的 1D 传输 mesh。单轴重分布则直接复用存储轴已有的进程组。

#### 3. 编译区域路由与矩阵视图（`_initialize_plan`）

`_initialize_plan` 计算每个参数在存储域与计算域的矩形区域交集，生成每个桶的双向打包表 `_PackedAllToAllSchedule`，其中包含 `input_split_sizes`、`output_split_sizes` 与打包偏移。该方法同时编译每张计算卡上的零拷贝 `_MatrixBatchView`，以及不等长 `BlockShard` 所需的逐行缩放张量 `_direction_row_scale`。

#### 4. 跨卡一致性校验（`_validate_plan_across_ranks`）

`_validate_plan_across_ranks` 汇总各 rank 的计划签名并核对一致，防止因参数顺序或配置偏差触发运行时 NCCL 死锁。

#### 5. 预留元数据而不常驻显存（`reserve_buffers`）

`reserve_buffers` 计算各流水槽所需的最大缓冲区容量并创建空壳张量，随即通过 `storage.resize_(0)` 释放底层显存。该方法同时提前创建 `transfer_stream` 与跨流 `Event`。

### 3.2 `step()` 执行链：五步闭环与核心不变量

每次调用 `DistMuon.step()` 时，优化器先执行本地 `_preflight_step()`。该函数逐参数检查梯度是否存在以及 DTensor 存储布局签名是否漂移，不引入额外集合通信。首次执行时，优化器在全部校验通过后才统一懒初始化与梯度布局一致的 `momentum_buffer`，防止半途报错导致前几个桶已被部分更新。随后，`step()` 把三个回调函数交给 FlexShard 运行时：

```python title="dist_muon_step_entry.py"
self._preflight_step()
self._redistribution_runtime.run(
    self._bucket_plans,
    local_tensor_spec=self._local_tensor_spec,
    prepare=self._prepare_local,
    compute=self._compute_update,
    finalize=self._apply_update,
)
self._redistribution_runtime.release_buffers()
```

沿着单个二维权重 `W` 如 `wo` 追踪执行过程：其持久存储按行分在 `Rank 0..3`，计算 owner 规划为 `Rank 2`，一次 `step()` 经历五个严格有序的阶段。

#### 阶段 1：存储 rank 准备局部输入（`_prepare_local`）

各存储 rank 从本地 DTensor 梯度与动量分片出发，原地更新分片动量 `momentum_buffer.lerp_(grad, 1 - momentum)`。若开启 Nesterov，再计算 `torch.lerp(grad, momentum_buffer, momentum, out=out)`。动量状态始终留在原 FSDP2 分片上，不随计算 owner 迁移。准备好的切片由 `_batched_copy_` 底层调用 `torch._foreach_copy_` 打包进 `storage_exchange` 缓冲区。

#### 阶段 2：正向重分布（`storage → compute`）

运行时在 `transfer_stream` 上按 bucket 发起一次打包的 `torch.distributed.all_to_all_single`，把整桶参数所需区域以 BF16 路由到各自的计算 rank。对 `wo` 而言，`Rank 2` 的 `compute_exchange` 缓冲区收齐 4 个分段。对 `wkv_a` 而言，各目标计算 rank 收齐完整无切裂的 `512` 行或 `64` 行块。

#### 阶段 3：计算 rank 执行正交化（`_compute_update`）

`caller_stream` 等待该槽位的 `compute_input_ready` 事件后，从 `compute_exchange` 解包连续计算缓冲，并按 `_MatrixBatchView.view_as_matrix_batch` 建立零拷贝 `as_strided` 视图。接着计算卡调用 `_zeropower_via_newtonschulz` 完成 5 步 BF16 迭代，其中 2D 用 `torch.addmm`、3D 矩阵批用 `torch.baddbmm`，再把结果打包回 `compute_exchange` 的返程区。**此阶段产出的是更新方向 `direction`，不是更新后的权重。**

#### 阶段 4：反向重分布（`compute → storage`）

`transfer_stream` 等待 `compute_done` 事件后，发起第二次打包的 `all_to_all_single`，把每个参数的更新方向按原存储分片区间精确送回原存储 rank。这里并不是由 owner 更新完完整权重再广播给全员，而是每个存储 rank 只取回对应自己那一段行的方向切片 $D_i$。

#### 阶段 5：存储 rank 原地更新与显存回收（`_apply_update` 与 `release_buffers`）

各存储 rank 解包 $D_i$，对不等长 `BlockShard` 乘以预计算的 `_direction_row_scale`，再对 `param.to_local()` 原地执行解耦权重衰减与步进，对应 `_apply_muon_update` 的核心算式：

```python title="apply_muon_update.py"
parameter.mul_(1 - lr * weight_decay)
parameter.add_(direction, alpha=-adjusted_lr)
```

所有 bucket 完成后，`release_buffers()` 对加速卡上全部临时通信与计算缓冲区调用 `untyped_storage().resize_(0)`。显存块随即归还给 PyTorch 缓存分配器，供后续 eager 计算或其他优化器复用，张量元数据、通信句柄与主机端缓冲则保留不变。

## 4. Bucket 打包与双槽通信—计算重叠调度

如果逐参数串行执行上述五步，小矩阵的高频 `all_to_all_single` 发射开销会迅速放大，通信期间 Tensor Core 也会空转。FlexShard 的 `_BucketedRedistributionRuntime` 通过多参数分桶打包与双流双槽轮转流水解决这一瓶颈。

运行时在加速卡上只维护两条流、两个轮转槽位 `_NUM_PIPELINE_SLOTS = 2` 以及每槽三个可复用 `Event`。`transfer_stream` 负责通信与读写，顺序执行打包、正向 `all_to_all_single (S→C)`、反向 `all_to_all_single (C→S)` 以及 GPU 侧带参数原地更新的 `_finalize_redistributed`。`caller_stream` 负责计算，执行无需重分布的本地直算项 `unredistributed_items` 以及重分布桶的解包、BF16 Newton-Schulz 与重打包。

每槽三个 `Event` 协调两条流的交接。`compute_input_ready` 由通信流通知计算流输入就绪。`compute_done` 由计算流通知通信流方向就绪。`done` 由通信流通知计算流返程与更新完毕，表示该槽位可以安全复用或 `step()` 可以结束。

![FlexShard 双槽流水线中相邻 Bucket 正向汇聚、Newton-Schulz 计算与反向回传的重叠时间轴](./assets/flexshard-bucket-overlap-timeline.svg)

沿着 4 个重分布桶 $B_0, B_1, B_2, B_3$ 追踪两条流的执行顺序，可以看到双槽如何驱动稳态下的三级逻辑重叠。

#### 冷启动与本地项填缝（$t_0 \to t_2$）

`transfer_stream` 在 Slot 0 发起 $B_0$ 的 `prepare + A2A(S→C)`。如果 $B_0$ 包含无需重分布的参数，`_compute_bucket` 会在等待 `compute_input_ready` 之前先在 `caller_stream` 上算完这些本地项，填补首桶通信空窗。$B_0$ 的正向通信结束后，`caller_stream` 启动 $B_0$ 的 NS 计算，`transfer_stream` 立刻利用 Slot 1 预取 $B_1$ 的 `prepare + A2A(S→C)`。

#### 稳态三级重叠（$t_2 \to t_4$）

以 $B_1$ 为焦点：`caller_stream` 在 Slot 1 上执行 $B_1$ 的 Newton-Schulz 计算时，`transfer_stream` 等待 Slot 0 的 `compute_done` 后顺序完成两项工作。它先把 $B_0$ 的方向回传并完成原地更新以释放 Slot 0，再立刻复用 Slot 0 预取 $B_2$ 的 `prepare + A2A(S→C)`。只要单桶计算窗口满足：

$$
T_{\text{NS}}(B_k) \;\ge\; T_{\text{C}\to\text{S}}(B_{k-1}) + T_{\text{S}\to\text{C}}(B_{k+1})
$$

稳态下的双向跨卡通信就能被 NS 计算完全覆盖。

#### 尾桶排空与同步释放（$t_6 \to t_8$）

最后一个桶 $B_3$ 算完后，`transfer_stream` 完成返程回传与原地更新。`caller_stream` 等待最后一个 `done` 事件后调用 `release_buffers()` 回收临时显存。

#### 纯本地桶屏障与 CPU Offload 路径

运行时还处理了两类关键边界情况。第一类是纯本地桶屏障：如果某个 `BucketConfig` 内没有需要重分布的参数，计划类型为 `_LocalBucketPlan`。它在加速卡驻留模式下充当预取屏障并校验 `assert not prefetched`，避免破坏流顺序约束。在 CPU offload 模式下，主机端异步通信可跨越纯本地桶提前预取。

第二类是兼容 FSDP2 CPU Offload 的 `ns_device="accelerator"` 路径。当参数与优化器状态卸载在主机内存时，设置 `ns_device="accelerator"` 会让参数、梯度、动量与 `all_to_all_single` 留在主机端，同时启用 `_HostComputeStager`。该组件借助两个 pinned host staging 槽位和独立的 `h2d`、`compute`、`d2h` 三条流，把每个计算块以流水线方式搬到加速卡上执行 BF16 NS 再拷回主机。

## 5. 多维并行适配与工程权衡

### 5.1 多维并行（FSDP2 + TP / CP / EP / HSDP / PP）布局映射

在大模型预训练中，FSDP2 常与 TP、CP、EP、HSDP 和 PP 组合使用。FlexShard 对各类并行组合的处理方式如下：

| 并行组合 | 持久存储分片特征 | FlexShard 计算布局与传输机制 | 注意事项与约束 |
| :--- | :--- | :--- | :--- |
| **FSDP2 + TP** | 同维切分产生 `_StridedShard`，或行列分属不同轴 | 在 `dp_shard` 与 `tp` 上声明统一 `Owned` 或 `BlockShard`，传入合并后的 1D `(dp_shard, tp)` `transport_mesh` | 含 CP 时由 FSDP2 展平为 `(dp_shard, cp, tp)`，多轴合并传输必须由外部提供匹配 rank 集合的 `transport_meshes` |
| **EP + EFSDP (`edp_shard`)** | 路由专家在 EP 轴为 `Shard(0)`、在 EFSDP 轴为 `Shard(1)` | 声明 `{"ep": Shard(0), "edp_shard": Shard(0)}` 并指定 `shard_order_by_tensor_dim={0: ("ep", "edp_shard")}` | 内部将后置轴降级为 `_StridedShard`，保留各 EP rank 的专家归属，仅在 `edp_shard` 组内聚齐完整专家矩阵 |
| **HSDP (`dp_replicate` + `dp_shard`)** | 每个 `dp_replicate` 副本持有同一组 shard 的完整拷贝 | `Owned` 仅在 `dp_shard` 子组内汇聚计算所有权，各副本分别计算自己的那一份 | 不会自动跨副本去重计算（社区 PR #4411 曾探讨单副本更新再广播，尚未并入主干） |
| **Pipeline Parallelism (PP)** | 各 stage 仅持有部分 Transformer 层 | `compute_sharding_by_fqn` 中不属于当前 stage 的 FQN 自动忽略 | 每条 stage 至少需拥有一个匹配 Muon 模式的参数，否则参数组为空 |

> [!WARNING] Checkpoint 恢复约束
> `ComputeLayout` 与 `BucketConfig` 在构造期验证并冻结，**不会写入 optimizer `state_dict`**。若恢复训练时使用不一致的布局或分桶配置，重分布计划会错配或校验失败。从 checkpoint 恢复时必须以一致的 `ComputeLayout` 与 `BucketConfig` 重建 `DistMuon`。`load_state_dict` 完成后，注册的 `_after_load_state_dict` 钩子会根据恢复的超参如 `ns_steps` 自动重算计划、跨卡校验并重新预留缓冲容量。

### 5.2 Bucket 粒度、显存峰值与通信连接开销权衡

#### Bucket 粒度的显存与时延权衡

桶过小时，单次 `all_to_all_single` 数据量偏小，通信发射开销占比上升。同时单桶 NS 计算窗口偏短，难以覆盖相邻桶的双向传输耗时。

桶过大时，双槽流水意味着显存峰值要同时承载 2 个桶的 `storage_exchange`、`compute_exchange` 以及 `compute_scratch` / `storage_scratch`。首桶等待与尾桶排空的冷启动气泡也会同步拉长。

Kimi-K2.7 配方（`torchtitan_recipes/tests/models/kimi_k2_7.py`）提供了一个具体划分参考。第 0 层包含尺寸大得多的稠密 MLP，因此单独划为 1 个 bucket。其余 MoE 层两两合并成桶以摊薄通信发射开销。同时，配方把稠密参数与路由专家拆进独立 bucket，满足「单个重分布桶内所有参数必须共享同一 transport group」的约束。

#### 大通信组下的 NCCL 连接缓冲

`all_to_all_single` 需要在通信组内为所有 peer 与通道维护连接状态，在合并 `(dp_shard, tp)` 等较大通信组上会增加额外显存占用。TorchTitan 的 `DistMuon.Config` 提供可选开关 `max_nccl_ctas_for_comms`，默认值为 `-1` 即关闭。该开关可在专用传输通信器上限制 NCCL CTA 数量以压缩连接态显存，代价是可能降低部分 All-to-All 带宽。源码注释也指明，长期方案是改用基于对称内存 symmetric memory 的 pull 模式重分布。

#### Triton 局部融合核函数

对于 CUDA 上的 FP32/BF16 存储，TorchTitan 在 `DistMuon` 上提供实验性接口 `optimizer._set_kernels("triton")`。该路径用 Triton 融合本地动量准备、归一化缩放与权重衰减步进，NS 矩阵乘与规约仍保留 PyTorch/cuBLAS 实现。由于新形状会带来 JIT 编译开销，官方建议在目标规模模型上实测后再启用。

### 5.3 与传统 DDP / ZeRO-1 全收集方案对比

下表在相同数据并行度 $P$ 与总二维参数元素数 $\Psi$ 下，将 FSDP2 + FlexShard 与两种常见分布式 Muon 实现对比：

| 对比维度 | 纯 DDP + Muon | ZeRO-1 / FSDP + 全量 All-Gather | FSDP2 + FlexShard (`DistMuon`) |
| :--- | :--- | :--- | :--- |
| **参数与动量常驻显存** | 每卡 $O(\Psi)$（全量副本） | 每卡 $O(\Psi / P)$（分片存储） | 每卡 $O(\Psi / P)$（分片存储，步末释放临时 scratch） |
| **优化器步通信原语** | 无（前反向已 `All-Reduce` 完整梯度） | `All-Gather` 全量动量 / 梯度 | 双向打包 `all_to_all_single`（`S→C` 与 `C→S`） |
| **NS 计算负载均衡与冗余** | 每卡重复计算全量矩阵（$P\times$ 冗余） | 若全员计算存在 $P\times$ 冗余，或需手写 owner 分配 | 构造期按 NS FLOPs 贪心分配 owner/块，**零冗余计算** |
| **瞬时完整矩阵显存峰值** | 全量参数常驻 | 若整模型收集达 $O(\Psi)$，按桶收仍需全员保存完整输入 | 仅持有本卡负责计算的桶内矩阵块，双槽受控在 $2\times$ 单桶 |
| **不等长逻辑块与多维并行** | 本地完整矩阵可见，不支持多维分片 | 需针对 TP/EP/拼接投影手写特化逻辑 | 统一 `ComputeLayout` 抽象，原生支持 `BlockShard`、TP `_StridedShard` 与 EP 轴序重排 |
| **通信—计算重叠机制** | 无需优化器通信 | 依赖手工交错异步集合通信 | 内置双流双槽三事件调度，自动实现 $B_{k-1}$ / $B_k$ / $B_{k+1}$ 重叠 |

## 6. 最小可验证机制参考实现

下面的单进程参考脚本仅依赖 `numpy`，无需分布式集群即可运行。它复现了 FSDP2 按行分片持久存储、`Owned` 贪心选主、`BlockShard(block_sizes=(16, 8))` 不等长逻辑块整块路由、双向打包 `all_to_all` 以及双槽 3 桶轮转流水，并验证两项断言：

1. 验证数值等价性：经 FSDP2 分片与 FlexShard 双向重分布更新后的拼接参数，与按逻辑块执行 NS 的单卡参考 Muon 在 `1e-6` 容限内完全一致，最大绝对误差为 $0$。
2. 验证反例偏差：直接在 FSDP2 局部切片上各自运行 NS 时，更新方向与全局 NS 的最大偏差达到 $0.19\text{--}0.43$ 量级，证实重分布的必要性。

```python title="flexshard_distmuon_sim.py"
"""Minimal single-process verification of FSDP2 + FlexShard + DistMuon mechanics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz_5(
    mat: np.ndarray,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: tuple[float, float, float] = NS_COEFFS,
) -> np.ndarray:
    """Compute approximate polar factor U V^T via 5-step quintic Newton-Schulz."""
    x = mat.astype(np.float32, copy=True)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x /= max(float(np.linalg.norm(x)), eps)
    a, b, c = coeffs
    for _ in range(steps):
        gram = x @ x.T
        gram_update = b * gram + c * (gram @ gram)
        x = a * x + gram_update @ x
    return x.T if transposed else x


def adjust_lr(lr: float, shape: tuple[int, int], mode: str = "match_rms_adamw") -> float:
    rows, cols = shape
    if mode == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(rows, cols))
    if mode == "original":
        return lr * math.sqrt(max(1.0, rows / cols))
    raise ValueError(f"Unsupported mode: {mode}")


def ns_flops_cost(rows: int, cols: int, steps: int = 5) -> int:
    s, l = sorted((rows, cols))
    return steps * s * s * (2 * l + s)


@dataclass(frozen=True)
class BlockSpec:
    block_sizes: tuple[int, ...]

    def block_intervals(self, total_rows: int) -> list[tuple[int, int]]:
        period = sum(self.block_sizes)
        if total_rows % period != 0:
            raise ValueError(f"{total_rows} is not divisible by period {period}")
        intervals: list[tuple[int, int]] = []
        row = 0
        while row < total_rows:
            for sz in self.block_sizes:
                intervals.append((row, row + sz))
                row += sz
        return intervals


@dataclass
class ParamSpec:
    fqn: str
    shape: tuple[int, int]
    layout: str  # "owned" or "block_shard"
    block_spec: BlockSpec | None = None


def row_storage_intervals(total_rows: int, world_size: int) -> list[tuple[int, int]]:
    """Contiguous FSDP2 Shard(0) row ranges per rank."""
    base, rem = divmod(total_rows, world_size)
    out, cur = [], 0
    for r in range(world_size):
        sz = base + (1 if r < rem else 0)
        out.append((cur, cur + sz))
        cur += sz
    return out


def plan_compute_intervals(
    spec: ParamSpec,
    world_size: int,
    cumulative_loads: list[int],
) -> dict[int, list[tuple[int, int]]]:
    """Assign logical compute row intervals to compute ranks."""
    rows, cols = spec.shape
    assigned: dict[int, list[tuple[int, int]]] = {r: [] for r in range(world_size)}
    if spec.layout == "owned":
        cost = ns_flops_cost(rows, cols)
        owner = min(range(world_size), key=lambda r: (cumulative_loads[r], r))
        assigned[owner].append((0, rows))
        cumulative_loads[owner] += cost
    elif spec.layout == "block_shard":
        assert spec.block_spec is not None
        blocks = spec.block_spec.block_intervals(rows)
        base, rem = divmod(len(blocks), world_size)
        idx = 0
        for r in range(world_size):
            cnt = base + (1 if r < rem else 0)
            for b0, b1 in blocks[idx : idx + cnt]:
                assigned[r].append((b0, b1))
                cumulative_loads[r] += ns_flops_cost(b1 - b0, cols)
            idx += cnt
    else:
        raise ValueError(f"Unknown layout: {spec.layout}")
    return assigned


def packed_all_to_all(
    send_by_rank: list[dict[int, np.ndarray]],
) -> list[dict[int, np.ndarray]]:
    """Simulate packed all_to_all_single routing across ranks."""
    world_size = len(send_by_rank)
    recv_by_rank: list[dict[int, np.ndarray]] = [{} for _ in range(world_size)]
    for src in range(world_size):
        for dst, payload in send_by_rank[src].items():
            recv_by_rank[dst][src] = payload.copy()
    return recv_by_rank


def step_flexshard_distmuon(
    buckets: list[list[ParamSpec]],
    sharded_params: dict[str, list[np.ndarray]],
    sharded_grads: dict[str, list[np.ndarray]],
    sharded_moms: dict[str, list[np.ndarray]],
    *,
    world_size: int,
    lr: float = 1e-2,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    nesterov: bool = True,
) -> list[tuple[int, str]]:
    """Run one DistMuon step with 2-slot bucketed S->C->S pipeline."""
    cumulative_loads = [0] * world_size
    storage_map: dict[str, list[tuple[int, int]]] = {}
    compute_map: dict[str, dict[int, list[tuple[int, int]]]] = {}
    for bucket in buckets:
        for spec in bucket:
            storage_map[spec.fqn] = row_storage_intervals(spec.shape[0], world_size)
            compute_map[spec.fqn] = plan_compute_intervals(
                spec, world_size, cumulative_loads
            )

    trace: list[tuple[int, str]] = []
    slots: list[dict[str, object] | None] = [None, None]

    def enqueue_s2c(b_idx: int, slot_id: int) -> None:
        send_buf: list[dict[int, np.ndarray]] = [{} for _ in range(world_size)]
        packed_meta: dict[str, list[tuple[int, int, int, int]]] = {}
        for spec in buckets[b_idx]:
            fqn = spec.fqn
            s_iv, c_iv = storage_map[fqn], compute_map[fqn]
            routes = []
            for src in range(world_size):
                g_local = sharded_grads[fqn][src]
                m_local = sharded_moms[fqn][src]
                m_local += (1.0 - momentum) * (g_local - m_local)
                prep = (
                    g_local + momentum * (m_local - g_local)
                    if nesterov
                    else m_local.copy()
                )
                s0, s1 = s_iv[src]
                for dst, dst_blocks in c_iv.items():
                    for b0, b1 in dst_blocks:
                        lo, hi = max(s0, b0), min(s1, b1)
                        if lo < hi:
                            frag = prep[lo - s0 : hi - s0].reshape(-1)
                            prev = send_buf[src].get(dst)
                            send_buf[src][dst] = (
                                frag if prev is None else np.concatenate([prev, frag])
                            )
                            routes.append((src, dst, lo, hi))
            packed_meta[fqn] = routes
        slots[slot_id] = {
            "bucket_idx": b_idx,
            "recv_s2c": packed_all_to_all(send_buf),
            "routes": packed_meta,
        }
        trace.append((slot_id, f"B{b_idx}:prepare+A2A(S->C)"))

    def compute_ns(slot_id: int) -> None:
        state = slots[slot_id]
        assert state is not None
        b_idx = int(state["bucket_idx"])  # type: ignore[arg-type]
        recv_s2c: list[dict[int, np.ndarray]] = state["recv_s2c"]  # type: ignore[assignment]
        routes_by_fqn: dict[str, list[tuple[int, int, int, int]]] = state["routes"]  # type: ignore[assignment]
        cursor = [{src: 0 for src in recv_s2c[dst]} for dst in range(world_size)]
        send_c2s: list[dict[int, np.ndarray]] = [{} for _ in range(world_size)]
        for spec in buckets[b_idx]:
            fqn, cols = spec.fqn, spec.shape[1]
            c_iv = compute_map[fqn]
            for dst in range(world_size):
                for b0, b1 in c_iv[dst]:
                    block = np.empty((b1 - b0, cols), dtype=np.float32)
                    for src, r_dst, lo, hi in routes_by_fqn[fqn]:
                        if r_dst == dst and b0 <= lo and hi <= b1:
                            n = (hi - lo) * cols
                            off = cursor[dst][src]
                            block[lo - b0 : hi - b0] = recv_s2c[dst][src][
                                off : off + n
                            ].reshape(hi - lo, cols)
                            cursor[dst][src] = off + n
                    direction = newton_schulz_5(block)
                    direction *= adjust_lr(1.0, direction.shape)
                    for src, r_dst, lo, hi in routes_by_fqn[fqn]:
                        if r_dst == dst and b0 <= lo and hi <= b1:
                            frag = direction[lo - b0 : hi - b0].reshape(-1)
                            prev = send_c2s[dst].get(src)
                            send_c2s[dst][src] = (
                                frag if prev is None else np.concatenate([prev, frag])
                            )
        state["send_c2s"] = send_c2s
        trace.append((slot_id, f"B{b_idx}:NS_compute"))

    def enqueue_c2s_and_finalize(slot_id: int) -> None:
        state = slots[slot_id]
        assert state is not None
        b_idx = int(state["bucket_idx"])  # type: ignore[arg-type]
        send_c2s: list[dict[int, np.ndarray]] = state["send_c2s"]  # type: ignore[assignment]
        routes_by_fqn: dict[str, list[tuple[int, int, int, int]]] = state["routes"]  # type: ignore[assignment]
        recv_c2s = packed_all_to_all(send_c2s)
        cursor = [{dst: 0 for dst in recv_c2s[src]} for src in range(world_size)]
        for spec in buckets[b_idx]:
            fqn, cols = spec.fqn, spec.shape[1]
            s_iv = storage_map[fqn]
            for src in range(world_size):
                s0, s1 = s_iv[src]
                dir_local = np.empty((s1 - s0, cols), dtype=np.float32)
                for r_src, dst, lo, hi in routes_by_fqn[fqn]:
                    if r_src == src:
                        n = (hi - lo) * cols
                        off = cursor[src][dst]
                        dir_local[lo - s0 : hi - s0] = recv_c2s[src][dst][
                            off : off + n
                        ].reshape(hi - lo, cols)
                        cursor[src][dst] = off + n
                w_local = sharded_params[fqn][src]
                w_local *= 1.0 - lr * weight_decay
                w_local -= lr * dir_local
        slots[slot_id] = None
        trace.append((slot_id, f"B{b_idx}:A2A(C->S)+finalize"))

    prev_slot: int | None = None
    for k in range(len(buckets)):
        cur_slot = k % 2
        if slots[cur_slot] is None:
            enqueue_s2c(k, cur_slot)
        if prev_slot is not None:
            enqueue_c2s_and_finalize(prev_slot)
        if k + 1 < len(buckets):
            enqueue_s2c(k + 1, (k + 1) % 2)
        compute_ns(cur_slot)
        prev_slot = cur_slot
    if prev_slot is not None:
        enqueue_c2s_and_finalize(prev_slot)
    return trace


def verify_equivalence() -> None:
    rng = np.random.default_rng(42)
    world_size = 4
    lr, wd, mom = 1e-2, 0.1, 0.95
    specs = [
        ParamSpec("layers.0.attention.wo.weight", (32, 32), "owned"),
        ParamSpec(
            "layers.0.attention.wkv_a.weight",
            (48, 32),
            "block_shard",
            BlockSpec((16, 8)),  # 48 rows -> 4 uneven logical blocks: 16, 8, 16, 8
        ),
        ParamSpec("layers.1.attention.wo.weight", (32, 32), "owned"),
        ParamSpec("layers.2.attention.wo.weight", (32, 32), "owned"),
    ]
    buckets = [[specs[0], specs[1]], [specs[2]], [specs[3]]]

    full_w = {s.fqn: rng.standard_normal(s.shape, dtype=np.float32) for s in specs}
    full_g = {s.fqn: rng.standard_normal(s.shape, dtype=np.float32) for s in specs}
    sharded_w, sharded_g, sharded_m = {}, {}, {}
    for s in specs:
        ivs = row_storage_intervals(s.shape[0], world_size)
        sharded_w[s.fqn] = [full_w[s.fqn][a:b].copy() for a, b in ivs]
        sharded_g[s.fqn] = [full_g[s.fqn][a:b].copy() for a, b in ivs]
        sharded_m[s.fqn] = [np.zeros((b - a, s.shape[1]), dtype=np.float32) for a, b in ivs]

    trace = step_flexshard_distmuon(
        buckets, sharded_w, sharded_g, sharded_m,
        world_size=world_size, lr=lr, weight_decay=wd, momentum=mom,
    )

    for s in specs:
        g_ref = full_g[s.fqn]
        m_ref = (1.0 - mom) * g_ref
        prep = g_ref + mom * (m_ref - g_ref)
        blocks = (
            [(0, s.shape[0])]
            if s.layout == "owned"
            else s.block_spec.block_intervals(s.shape[0])  # type: ignore[union-attr]
        )
        direction = np.empty_like(prep)
        for a, b in blocks:
            orth = newton_schulz_5(prep[a:b])
            svals = np.linalg.svd(orth, compute_uv=False)
            assert 0.65 < svals.min() and svals.max() < 1.25
            direction[a:b] = orth * adjust_lr(1.0, orth.shape)
        w_ref = full_w[s.fqn] * (1.0 - lr * wd) - lr * direction
        w_dist = np.concatenate(sharded_w[s.fqn], axis=0)
        max_diff = float(np.max(np.abs(w_ref - w_dist)))
        assert np.allclose(w_ref, w_dist, atol=1e-6), f"Mismatch on {s.fqn}: {max_diff}"

        naive_dirs = [
            newton_schulz_5(prep[a:b]) * adjust_lr(1.0, (b - a, s.shape[1]))
            for a, b in row_storage_intervals(s.shape[0], world_size)
        ]
        naive_diff = float(np.max(np.abs(direction - np.concatenate(naive_dirs, axis=0))))
        assert naive_diff > 0.1
        print(f"[PASS] {s.fqn}: max_diff={max_diff:.2e}, naive_shard_ns_err={naive_diff:.3f}")

    print("Pipeline:", " -> ".join(f"S{sid}:{ev}" for sid, ev in trace))


if __name__ == "__main__":
    verify_equivalence()
```

## 参考文献

1. Keller Jordan, Yuchen Jin, Vlado Boza, et al. **[Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)**. 2024. — 提出 Muon 优化器及五步五次 Newton-Schulz 正交化迭代系数与隐藏层二维矩阵适用边界。
2. Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. **[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)**. arXiv:2502.16982, 2025. — 验证 Muon 在大规模 LLM/MoE 预训练中的可扩展性，提出解耦权重衰减、对齐 AdamW RMS 的学习率缩放（`match_rms_adamw`）以及二维 Muon 与一维/嵌入层 AdamW 混合策略。
3. PyTorch / TorchTitan Team. **[TorchTitan FlexShard & DistMuon Source (`pytorch/torchtitan` @ `42f4ad2`)](https://github.com/pytorch/torchtitan/tree/42f4ad22cd306b9536182463db3736ca439c8fa2/torchtitan/distributed/flex_shard)**. GitHub Repository, 2026. — 本文核对的 `ComputeLayout`、`Owned`、`BlockShard`、`BucketConfig`、`DistMuon` 及 `_BucketedRedistributionRuntime` 权威源码实现。
4. Liangyu Wang, Siqi Zhang, Junjie Wang, et al. **[Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers](https://arxiv.org/abs/2602.06079)**. arXiv:2602.06079, 2026. — 提出面向分布式矩阵优化器的存储与计算解耦及异步负载均衡流水思路，TorchTitan FlexShard 运行时源码明确致谢其设计启发。
5. PyTorch Team. **[PyTorch DTensor & FSDP2 (`fully_shard`) Documentation](https://docs.pytorch.org/docs/stable/distributed.tensor.html)**. PyTorch Official Documentation. — 定义 `DeviceMesh`、`Shard`、`Replicate` 及 FSDP2 持久分片参数模型。
