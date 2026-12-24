---
title: "VeOmni 的 FSDP2 与 EP 组合设计：DeviceMesh 维度排序与 ep_outside 权衡"
subtitle: "从稠密 FSDP2 到 MoE 专家并行，拆解多维 DeviceMesh 物理拓扑映射、ep_outside 通信域反转与双 Mesh 参数分片执行链路"
date: "2026-12-18"
updated: "2026-12-18"
category: "pre-training"
keywords: ["FSDP2", "VeOmni", "Expert Parallelism", "DeviceMesh", "DTensor"]
summary: "在 MoE 预训练中组合 FSDP2 与 Expert Parallelism（EP）时，非专家层按全量数据并行域分片，专家层却已按专家维切散到各卡。本文结合 ByteDance-Seed/VeOmni 主干源码，拆解多维 DeviceMesh 的物理拓扑排序原则、ep_outside 内外模式的通信域权衡，以及双 Mesh 参数分片、All-to-All 调度与优化器、检查点适配路径。"
featured: false
---

在稠密大语言模型训练中，PyTorch FSDP2（`fully_shard`）把所有参数统一挂在同一个数据并行网格上。前向计算按层发起 `All-Gather` 聚合权重，反向计算按层发起 `Reduce-Scatter` 归约梯度，所有层遵循同一套切分与通信规则。

一旦模型切换为混合专家结构（MoE）并开启专家并行（Expert Parallelism，EP），这套单一网格模型就会失效。注意力、归一化与路由门控仍需要在全局数据并行域上共享完整副本，路由专家权重却已经沿专家维拆散到不同计算卡上。如果训练框架继续对整个解码器层套用同一份全局网格，权重分片、梯度归约、梯度裁剪与检查点读写都会出现语义错位。

ByteDance-Seed 开源的分布式训练框架 VeOmni 在 PyTorch 原生 `DeviceMesh`、`DTensor` 与 `fully_shard` 之上，给出了一套面向 MoE 的双 Mesh 组合方案。下文所有源码路径、参数名与行为均核对自 `ByteDance-Seed/VeOmni` 主干提交 `85623c8`（2026-12-18）；对于早期版本与最新主干之间发生演进的设计（如 `ep_outside` 参数收拢与 `cp`/`ulysses` 维度对调），文中会结合对应提交记录逐项说明。

## 1. 从稠密 FSDP2 到 MoE：为什么单一 `dp_mesh` 装不下 EP

### 1.1 稠密模型下的单层 FSDP2 基线

在没有 EP 的稠密 Transformer 训练中，FSDP2 对每个解码器层调用一次 `fully_shard(layer, mesh=dp_mesh)`。该调用把层内所有 `nn.Parameter` 替换为沿第 0 维切分的 `DTensor`（`Shard(0)`）。假设集群共有 $W = 16$ 张卡，权重矩阵 $W_{\text{attn}} \in \mathbb{R}^{H \times H}$ 在每张卡上仅常驻 $[H/16, H]$ 的本地分片。

一次标准前反向步骤只涉及同一个通信域 `dp_mesh`：

1. 前向进入该层前，FSDP2 的 pre-forward hook 在 `dp_mesh` 上执行 `All-Gather`，临时拼出完整权重 $[H, H]$。
2. 前向计算结束后，post-forward hook 释放完整权重缓冲区（`reshard_after_forward=True`），回落到 $[H/16, H]$。
3. 反向进入该层前，FSDP2 再次 `All-Gather` 权重；反向算出本地梯度后，post-backward hook 在 `dp_mesh` 上执行 `Reduce-Scatter`，并按全局卡数 $W = 16$ 求平均，将对应的 $[H/16, H]$ 梯度分片写入 `param.grad`。

整套机制依赖一个隐含前提：通信组内的全部 16 张卡在逻辑上持有**同一份参数**。

### 1.2 引入 EP 后产生的三处直接冲突

假设现在将模型换为 128 专家的 MoE（以 `veomni/models/transformers/qwen3_moe/modeling_qwen3_moe.py` 的三维堆叠专家权重为例，单层 `gate_up_proj` 形状为 $[128, 2I, H]$，`down_proj` 形状为 $[128, H, I]$），在 16 张卡上开启 `ep_size = 8`。

每个解码器层内部随即分裂为两类语义不同的参数：

- **非专家参数**（Attention、RMSNorm、MoE Router 门控）：16 张卡逻辑上仍共享同一套权重，按全部 16 张卡做 FSDP2 分片。
- **路由专家参数**（`experts.gate_up_proj`、`experts.down_proj`）：128 个专家先沿第 0 维均匀分配给 8 个 EP rank，每张卡仅负责 $128 / 8 = 16$ 个专家，局部形状分别变为 $[16, 2I, H]$ 与 $[16, H, I]$。

如果此时仍对整个解码器层直接调用一次 `fully_shard(layer, mesh=dp_mesh)`，系统会立刻暴露三处冲突：

1. **分片域错位，权重被跨专家拼混**：处于不同 EP rank 的两张卡持有的是编号完全不同的专家（例如 rank 0 持有专家 $0\text{–}15$，rank 1 持有专家 $16\text{–}31$）。如果 `All-Gather` 覆盖整个 16 卡 `dp_mesh`，不同专家的切片会被当成同一张张量的分片拼接在一起，直接破坏计算语义。
2. **梯度归约域与除法因子不一致**：16 卡开启 `ep_size = 8` 后，每组 16 个专家实际上只存在 $16 / 8 = 2$ 份副本（组成一个大小为 $N_{\text{ep\_fsdp}} = 2$ 的子组）。专家梯度只能在这 2 张持有相同专家的卡之间做 `Reduce-Scatter`。然而全局损失是在 16 张卡的全部微批次上取平均的；如果 FSDP2 默认按子组大小 $2$ 除梯度，专家梯度幅值就会比非专家层放大 $8\times$。
3. **切分轴撞车**：专家权重第 0 维已经被 EP 切分。如果 FSDP2 默认继续沿第 0 维（`Shard(0)`）二次切分，一是当局部专家数 $E / N_{\text{ep}}$ 不能被 $N_{\text{ep\_fsdp}}$ 整除时会出现不均衡分片，二是检查点保存与恢复若未显式声明跨两级维度的交错布局（`_StridedShard`），就会把全局专家编号排乱。

因此，FSDP2 与 EP 组合的前提，是在框架层为非专家参数和专家参数构造各自独立的 `DeviceMesh` 视图，并对同一解码器层执行自底向上的嵌套分片。

## 2. 多维 `DeviceMesh` 的物理拓扑排序与双 Mesh 派生

### 2.1 物理带宽层次与“外疏内密”排序原则

多机训练集群的互连带宽存在明显断层：单机内部 8 张卡通过 NVLink（NVIDIA GPU）或 HCCS（Ascend NPU）高速互连，单卡双向带宽通常在数百 GB/s 量级；跨节点通信经过 InfiniBand 或 RoCE RDMA 网络，单卡带宽通常只有机内的 $1/5$ 到 $1/10$。

PyTorch `DeviceMesh` 按行主序（C-order）把连续的全局 rank 编号填入多维张量。以 16 卡（2 节点 × 8 卡，节点 0 对应 rank `0..7`，节点 1 对应 rank `8..15`）为例，给定三维网格形状 `(2, 2, 4)`：

- **最内层（最右侧）维度**步长为 1，通信组内的 rank 编号连续（`[0,1,2,3]`、`[4,5,6,7]`、`[8,9,10,11]`、`[12,13,14,15]`），优先完全落在单机高速互连域内。
- **中间维度**步长为 4，通信组为 `[0,4]`、`[1,5]` 等，仍在单机内但跨 NVSwitch/域边界。
- **最外层（最左侧）维度**步长为 8，通信组为 `[0,8]`、`[1,9]` 等，直接跨越节点边界走 RDMA。

由此得出多维 `DeviceMesh` 的维度排序原则：**通信频率低或易于与计算重叠的并行维度放外层，通信频密、位于关键路径且带宽敏感的并行维度放内层。**

### 2.2 VeOmni 的 6 维全局网格与扁平化子视图

在 `ByteDance-Seed/VeOmni`（`85623c8`）的 `veomni/distributed/parallel_state.py` 中，`_init_parallel_state()` 按以下从外到内的顺序构造全局 `device_mesh`：

```python title="veomni/distributed/parallel_state.py (85623c8, L642-L693)"
# With TP disabled, the last mesh dimension has stride-1 ranks. Keep
# Ulysses inside CP so its groups can stay within a node when CP spans nodes.
mesh_shape = []
mesh_dim_names = []
for d, dim_name in zip(
    [pp_size, dp_replicate_size, dp_shard_size, cp_size, ulysses_size, tp_size],
    ["pp", "dp_replicate", "dp_shard", "cp", "ulysses", "tp"],
):
    if d > 1 or dim_name in ["dp_shard"]:
        mesh_shape.append(d)
        mesh_dim_names.append(dim_name)

device_mesh = init_device_mesh(
    device_type=device_type,
    mesh_shape=tuple(mesh_shape),
    mesh_dim_names=tuple(mesh_dim_names),
)
```

这 6 个维度从外到内严格对应物理通信强度：

| 位置 | 维度名 | 典型通信模式 | 排位依据 |
| :--- | :--- | :--- | :--- |
| 1（最外） | `pp` | 阶段间点对点 `Send`/`Recv` | 仅在流水线阶段边界传输激活，带宽占比最低 |
| 2 | `dp_replicate` | HSDP 副本间梯度 `All-Reduce` | 每步反向末尾执行一次，可跨节点容忍较高延迟 |
| 3 | `dp_shard` | FSDP2 参数 `All-Gather` / `Reduce-Scatter` | 按层通信，但支持前反向预取与计算流水重叠 |
| 4 | `cp` | Context Parallel 序列块环状/键值通信 | 跨长序列通信，部分场景需要跨节点扩展 |
| 5 | `ulysses` | Ulysses 序列并行 `All-to-All` | 每层注意力前后执行两次 `All-to-All`，对机内带宽更敏感 |
| 6（最内） | `tp` | Tensor Parallel 层内 `All-Reduce` / `Reduce-Scatter` | 每层多次同步阻塞，必须紧贴单机高带宽域 |

> [!NOTE] 主干演进说明：`cp` 与 `ulysses` 的顺序调整
> 早期版本曾采用 `[pp, dp_replicate, dp_shard, ulysses, cp, tp]`。在提交 `86c5ec1`（2026-09-30，PR #1257）中，VeOmni 将 `ulysses` 移至 `cp` 内侧。当关闭 TP（`tp_size = 1`）时，最右侧有效维度的 rank 步长为 1；把 `ulysses` 放在 `cp` 内侧后，即使 `cp` 跨越节点，Ulysses 的注意力头 `All-to-All` 仍优先留在单机内部。

全局网格创建完成后，`_init_parallel_state()` 会通过 `_flatten()` 派生出 4 个供不同子系统消费的逻辑视图：

- `dp`：合并 `(dp_replicate?, dp_shard)`，仅用于数据加载器划分样本分片，不在该视图上建通信。
- `sp`：合并 `(cp?, ulysses?)`，供序列并行通信使用（注：当前版本 `ParallelState.__post_init__` 明确禁止 `cp_size > 1` 与 `ulysses_size > 1` 同时开启）。
- `dp_shard_sp`：合并 `(dp_shard, cp?, ulysses?)`，将序列并行维度并入 FSDP2 的参数分片池。
- `dp_sp`：合并 `(dp_replicate?, dp_shard, cp?, ulysses?)`，用于全局 loss 归约。

非专家层的 `ParallelState.fsdp_mesh` 直接从这组视图解析：若开启 HSDP（`dp_replicate_size > 1`），返回二维网格 `("dp_replicate", "dp_shard_sp")`（未开 SP 时为 `("dp_replicate", "dp_shard")`）；若为纯 FSDP2，则返回一维网格 `"dp_shard_sp"`（或 `"dp_shard"`）。

### 2.3 为什么单独构造 EP（`ExtraParallel`）网格

VeOmni 没有把 `ep` 硬塞进上述 6 维主网格，而是在 `ParallelState` 中抽象出通用的 `ExtraParallel` 槽位（默认包含 `"ep"`，也兼容词表并行 `"emb"` 或 `"ple"`），在 `dp_shard_sp` 的卡池上另建一张独立 `DeviceMesh`（`veomni/distributed/parallel_state.py:L695-L726`）：

```python title="veomni/distributed/parallel_state.py (85623c8, L695-L726)"
for para_size, para_outside, para_name in zip(
    extra_parallel_sizes, extra_parallel_placement_innermost, extra_parallel_names
):
    if para_size > 1:
        # TODO: drop para_outside?
        assert not para_outside, f"{para_name} is not supported when para_outside is True."

        # NOTE: Support HSDP for extra parallel. For example, world_size=1024
        # - dense param device_mesh: (dp_replicate, dp_shard_sp)=(4, 256)
        # - ep_size=8, expert parallel device_mesh: (ep_replicate, ep_fsdp, ep)=(4, 32, 8)
        # Note that ep_size should be a factor of dp_shard_sp_size.
        param_mesh_shape, para_mesh_dim_names = [], []
        if dp_replicate_size > 1:
            param_mesh_shape.append(dp_replicate_size)
            para_mesh_dim_names.append(f"{para_name}_replicate")
        dp_shard_sp_size = device_mesh["dp_shard_sp"].size()
        assert dp_shard_sp_size % para_size == 0, (
            f"{para_name}_size({para_size}) must be a factor of dp_shard_sp_size({dp_shard_sp_size})"
        )
        para_fsdp_size = dp_shard_sp_size // para_size
        param_mesh_shape.append(para_fsdp_size)
        param_mesh_shape.append(para_size)
        para_mesh_dim_names.append(f"{para_name}_fsdp")
        para_mesh_dim_names.append(para_name)

        para_mesh = init_device_mesh(
            device_type=device_type,
            mesh_shape=param_mesh_shape,
            mesh_dim_names=para_mesh_dim_names,
            **({"backend_override": ep_override} if para_name == "ep" and ep_override else {}),
        )
        extra_parallel_fsdp_device_mesh[f"{para_name}"] = para_mesh
```

这两套网格共享完全相同的底层 GPU 集合，但划分维度彼此解耦：

- 设 $W = 1024$、`dp_replicate_size = 4`、`dp_shard_sp_size = 256`、`ep_size = 8`（`tp = pp = 1`）。
- 非专家参数看到的网格是 `(dp_replicate=4, dp_shard_sp=256)`：4 个副本组，组内 256 张卡切分参数。
- 专家参数看到的网格是 `(ep_replicate=4, ep_fsdp=32, ep=8)`：同样 4 个副本组，每个副本组把 256 张卡拆成 `ep_fsdp = 32` 与 `ep = 8`。同一套 rank 集合上，非专家层与专家层各取所需，互不干扰。

上述代码第 700 行直接断言 `assert not para_outside`。理解这一限制，需要先拆解 `ep_outside=True` 与 `ep_outside=False` 两种拓扑的通信差异。

## 3. 核心权衡：`ep_outside=True` 与 `ep_outside=False` 的拓扑推演

### 3.1 16 卡（2 节点 × 8 卡）的精确 Rank 矩阵推演

设集群规模为 16 卡（2 个节点，每节点 8 卡：Node 0 为 rank `0..7`，Node 1 为 rank `8..15`），模型每层含 $E = 128$ 个专家，并行配置为 `ep_size = 8`、`ep_fsdp_size = 2`（不开启 HSDP，`tp = pp = 1`）。每张卡负责 $128 / 8 = 16$ 个专家，每组专家由 2 张卡通过 FSDP2 共享分片（记作 `s0`、`s1`）。

在 VeOmni 早期实现（PR #867 `ffee7e8` 之前）中，`init_ep_mesh_matrix(ep_size, ep_fsdp_size, ep_outside)` 通过 `ep_outside` 布尔开关切换两种完全反转的 rank 排布方式：

- **`ep_outside=True`（外部 EP 模式）**：按 `arange(16).view(8, 2)` 构造形状为 `(ep=8, ep_fsdp=2)` 的矩阵。此时 `ep_fsdp` 位于最内层（步长 1），`ep` 位于外层（步长 2）。
- **`ep_outside=False`（内部 EP 模式，也是当前主干固定采用的排布）**：按 `arange(16).view(2, 8)` 构造形状为 `(ep_fsdp=2, ep=8)` 的矩阵（早期代码等价写成 `.view(2, 8).transpose(0, 1)` 配合 `("ep", "ep_fsdp")`）。此时 `ep` 位于最内层（步长 1），`ep_fsdp` 位于外层（步长 8）。

下面这段最小可运行脚本还原了两种模式在 16 卡上的精确分组矩阵与跨节点统计：

```python title="ep_outside_rank_mapping.py"
def build_ep_groups(world_size: int, ep_size: int, ep_outside: bool):
    assert world_size % ep_size == 0
    ep_fsdp_size = world_size // ep_size

    if ep_outside:
        # shape = (ep_size, ep_fsdp_size): ep_fsdp is stride-1 (innermost)
        grid = [
            list(range(e * ep_fsdp_size, (e + 1) * ep_fsdp_size))
            for e in range(ep_size)
        ]
        ep_fsdp_groups = grid
        ep_groups = [
            [grid[e][f] for e in range(ep_size)] for f in range(ep_fsdp_size)
        ]
    else:
        # shape = (ep_fsdp_size, ep_size): ep is stride-1 (innermost)
        grid = [
            list(range(f * ep_size, (f + 1) * ep_size))
            for f in range(ep_fsdp_size)
        ]
        ep_groups = grid
        ep_fsdp_groups = [
            [grid[f][e] for f in range(ep_fsdp_size)] for e in range(ep_size)
        ]

    return ep_groups, ep_fsdp_groups


def count_cross_node(groups: list[list[int]], gpus_per_node: int = 8) -> int:
    return sum(len({r // gpus_per_node for r in g}) > 1 for g in groups)


if __name__ == "__main__":
    for flag in (True, False):
        ep_g, fsdp_g = build_ep_groups(world_size=16, ep_size=8, ep_outside=flag)
        print(f"=== ep_outside={flag} ===")
        print(f"ep_groups ({count_cross_node(ep_g)}/{len(ep_g)} cross-node): {ep_g}")
        print(f"ep_fsdp_groups ({count_cross_node(fsdp_g)}/{len(fsdp_g)} cross-node): {fsdp_g}")
```

运行结果直接给出两种模式下的精确分组：

**模式 A：`ep_outside=True`**

- `ep_fsdp_groups`（同专家组，8 组，**0/8 跨机**）：
  - Node 0 机内：`[0, 1]`（E0–15）、`[2, 3]`（E16–31）、`[4, 5]`（E32–47）、`[6, 7]`（E48–63）
  - Node 1 机内：`[8, 9]`（E64–79）、`[10, 11]`（E80–95）、`[12, 13]`（E96–111）、`[14, 15]`（E112–127）
- `ep_groups`（token 路由组，2 组，**2/2 跨机**）：
  - `ep_group 0`：`[0, 2, 4, 6, 8, 10, 12, 14]`
  - `ep_group 1`：`[1, 3, 5, 7, 9, 11, 13, 15]`

在这种排布下，专家权重的 FSDP2 `All-Gather` 和 `Reduce-Scatter` 全部留在机内高速互连上；代价是每张卡发起的 EP `All-to-All` 有一半流量必须跨节点走 RDMA。

**模式 B：`ep_outside=False`**

- `ep_groups`（token 路由组，2 组，**0/2 跨机**）：
  - Node 0 机内：`[0, 1, 2, 3, 4, 5, 6, 7]`（覆盖全部 E0–127 的 `s0` 分片）
  - Node 1 机内：`[8, 9, 10, 11, 12, 13, 14, 15]`（覆盖全部 E0–127 的 `s1` 分片）
- `ep_fsdp_groups`（同专家组，8 组，**8/8 跨机**）：
  - `[0, 8]`（E0–15）、`[1, 9]`（E16–31）、`[2, 10]`（E32–47）、…、`[7, 15]`（E112–127）

在这种排布下，EP `All-to-All` 100% 落在单机 NVLink/HCCS 内部；代价是专家权重的 `ep_fsdp` `All-Gather` 与 `Reduce-Scatter` 全部转为跨机 RDMA 通信。

下图把两种模式映射到完全相同的 16 张物理卡上，便于对照每张卡持有的专家编号、FSDP 分片与跨机通信落点：

![16 卡集群（2 节点 × 8 卡，128 专家）中 ep_outside=True 与 ep_outside=False 的物理通信域对比](./assets/veomni-ep-outside-mesh-topology.svg)

### 3.2 通信量建模与重叠能力差异

决定把哪种通信放进机内，不能只看单次字节数，还要同时看**通信量随超参的缩放关系**与**能否与计算重叠**。

对单层 MoE 而言，记每卡 micro-batch size 为 $B_{\text{micro}}$、序列长度为 $S$、每个 token 激活专家数为 $K$（Top-$K$）、隐藏维度为 $H$、激活元素字节数为 $b_{\text{act}}$（BF16 下为 2 字节）。假设路由均衡，单卡在前向 dispatch 与 combine 两次 `All-to-All` 中发送的有效字节数合计约为：

$$
V_{\text{EP}}^{\text{fwd}} \approx 2 \cdot B_{\text{micro}} \cdot S \cdot K \cdot H \cdot b_{\text{act}} \cdot \frac{N_{\text{ep}} - 1}{N_{\text{ep}}}
$$

反向阶段对称触发两次逆向 `All-to-All`，因此单层前反向总 EP 激活通信量正比于 $B_{\text{micro}} \cdot S \cdot K \cdot H$。如果序列长度从 4K 拉长到 32K，或者 Top-$K$ 从 2 提高到 8，EP 通信量会成倍膨胀。在单微批次前向路径上，局部专家 Grouped GEMM 必须等待 dispatch `All-to-All` 返回后才能启动，combine `All-to-All` 必须在 GEMM 完成后才能发出，位于计算关键路径上，难以靠简单预取掩盖。

再看同一层中 `ep_fsdp` 维度的权重通信量。记单层单个专家的参数量为 $P_{\text{exp}}$（例如 SwiGLU 三矩阵约为 $3 H I$），权重与梯度通信字节数为 $b_w$ 与 $b_g$。每张卡仅负责 $E / N_{\text{ep}}$ 个局部专家，因此单层前向 `All-Gather`（若开启 `reshard_after_forward=True` 反向需重聚一次）与反向 `Reduce-Scatter` 的单卡通信量约为：

$$
V_{\text{ep\_fsdp}} \approx \frac{E}{N_{\text{ep}}} \cdot P_{\text{exp}} \cdot (2 b_w + b_g) \cdot \frac{N_{\text{ep\_fsdp}} - 1}{N_{\text{ep\_fsdp}}}
$$

对比两式可以看出两条关键差异：

1. **$V_{\text{ep\_fsdp}}$ 与序列长度 $S$、微批次 $B_{\text{micro}}$ 和 Top-$K$ 无关**。在长序列、大 Top-$K$ 或大微批次训练中，激活通信 $V_{\text{EP}}$ 往往迅速超过权重通信 $V_{\text{ep\_fsdp}}$。
2. **`ep_fsdp` 通信天然可预取重叠**。计算第 $l$ 层注意力或专家 GEMM 时，FSDP2 可以在独立通信流上提前发起第 $l+1$ 层专家的 `All-Gather`，并在反向异步归约上一层梯度；只要跨机 RDMA 传输时间小于单层计算窗口，跨机延迟就能被隐藏。

### 3.3 工程选型对照与 VeOmni 主干收拢原因

综合通信量与可重叠性，两种模式在分布式系统设计中的适用边界如下：

| 对比维度 | `ep_outside=True`（`ep_fsdp` 在内） | `ep_outside=False`（`ep` 在内） |
| :--- | :--- | :--- |
| 机内高带宽域（NVLink/HCCS）承载 | `ep_fsdp` 权重 `All-Gather` / `Reduce-Scatter` | `ep` token `All-to-All` dispatch / combine |
| 跨机低带宽域（RDMA）承载 | `ep` token `All-to-All`（关键路径，难掩盖） | `ep_fsdp` 权重通信（可层间预取重叠） |
| 较具优势的负载特征 | 极短序列、低 Top-$K$（如 $K=1,2$）、小 $B_{\text{micro}}$ 且每卡局部专家参数极大（$E / N_{\text{ep}} \cdot P_{\text{exp}}$ 很高，单层计算窗口盖不住跨机权重拉取） | 常规及长序列（$\ge 4\text{K}$）、中高 Top-$K$（$K \ge 4$）、启用层间预取且 $N_{\text{ep}} \le \text{单机卡数}$ |
| 机内/机间带宽比很大（如 8×–10×）时 | 跨机 `All-to-All` 抖动和尾延迟显著放大 | 把最难掩盖的 `All-to-All` 留在机内，收益最大 |
| VeOmni 主干（`85623c8`）支持状态 | **已禁用**（`_init_parallel_state` 触发 `assert not para_outside`） | **唯一受支持拓扑**（构造 `(ep_replicate?, ep_fsdp, ep)`） |

> [!IMPORTANT] 为什么 VeOmni 主干在 PR #867（`ffee7e8`）中收拢并禁用了 `ep_outside=True`？
> 虽然 `AcceleratorConfig`（`veomni/arguments/arguments_types.py:L1023`）仍保留 `ep_outside: bool = False` 以维持配置字段兼容，但自提交 `ffee7e8`（2026-06-29，PR #867）为 EP 引入 HSDP 支持后，VeOmni 移除了原有的 `init_para_mesh_matrix` 转置逻辑，改用 PyTorch 原生 `init_device_mesh` 直接构建 `(ep_replicate?, ep_fsdp, ep)`，并在 `_init_parallel_state` 中强制 `assert not para_outside`。原因集中在三点：
> 1. **长上下文与高 Top-$K$ 下的通信收益**：现代 MoE 训练普遍使用长上下文与高 Top-$K$，`ep` 放最内层能够把最难重叠的 `All-to-All` 留在机内，跨机 `ep_fsdp` 则可由 FSDP2 预取机制覆盖。
> 2. **对齐 HSDP 三维网格**：在 3D `(ep_replicate, ep_fsdp, ep)` 拓扑下，将 `ep` 置于最内层可以让每个 HSDP 副本块自然覆盖连续的物理节点，无需维护自定义非标准 rank 映射表。
> 3. **适配运行时 EP 负载均衡**：VeOmni 的动态专家副本调度（`train.moe_ep_load_balance`，见 `arguments_types.py:L1240`）需要在 `ep_group` 上高频传输热点专家副本与 token，明确要求 `ep_outside=False` 以保障机内局域性。

## 4. FSDP2 + DTensor 执行路径：从 `ParallelPlan` 到前反向、优化器与检查点

明确双 Mesh 拓扑后，下一步是沿着 `ByteDance-Seed/VeOmni`（`85623c8`）的真实调用链，追踪参数如何完成分片、前反向如何配合两套通信域，以及优化器、梯度裁剪与分布式检查点如何处理跨 Mesh `DTensor`。

![VeOmni 双 Mesh 派生、自底向上 fully_shard 分片与 MoE 前反向执行流](./assets/veomni-fsdp2-ep-dual-mesh-flow.svg)

### 4.1 Step 1：`ParallelPlan.apply()` 的 EP 预切片与“降级为本地张量”

在 VeOmni 中，每个支持 EP 的模型通过 `get_parallel_plan()` 声明哪些参数属于专家维切分。以 `veomni/models/transformers/qwen3_moe/parallel_plan.py` 为例：

```python title="veomni/models/transformers/qwen3_moe/parallel_plan.py (85623c8)"
from torch.distributed._tensor import Shard
from ....distributed.parallel_plan import ParallelPlan


def get_parallel_plan():
    ep_plan = {
        "model.layers.*.mlp.experts.gate_up_proj": Shard(0),
        "model.layers.*.mlp.experts.down_proj": Shard(0),
    }
    return ParallelPlan(extra_parallel_plan={"ep": ep_plan})
```

初始化 `ParallelPlan` 时，框架会自动从参数 FQN 去掉末段属性名，推导出父模块路径集合 `extra_parallel_fsdp_no_shard_module["ep"] = {"model.layers.*.mlp.experts"}`，供后续 `parallelize_model_fsdp2` 精确识别哪些子模块需要单独绑定 `ep_fsdp` 网格。

进入 `parallelize_model_fsdp2()` 后，Step 1 调用 `parallel_plan.apply(model, parallel_state.extra_parallel_fsdp_device_mesh)`。该方法对每个匹配 `ep_plan` 的专家参数执行三件事（`veomni/distributed/parallel_plan.py:L30-L48, L164-L190`）：

1. **按 `ep_rank` 切出本地专家子集**：将全局专家张量 $[E, H, I]$ 沿第 0 维切为当前 EP rank 负责的 $[E / N_{\text{ep}}, H, I]$。
   - **主干实现细节**：早期版本曾借助 `DTensor.from_local(..., Replicate) -> redistribute(..., Shard(0)) -> to_local()` 完成切片；最新主干（`85623c8`）将其替换为轻量函数 `_local_extra_parallel_parameter()`——在 `meta` 设备初始化路径直接构造 `param.data.new_empty(local_shape)`，在已物化张量上调用 `param.data.narrow(dim, para_rank * local_size, local_size).contiguous()`。这样既避免 `DTensor.from_local` 提前物化 `meta` 张量，也避免保留全局存储体积。
2. **保持普通本地 `nn.Parameter` 身份（不挂 EP `DTensor`）**：切片后的专家权重故意不保留 `ep` 维的 `DTensor` 包装，只把普通本地张量写回模型模块。
3. **挂载 `SpecInfo` 元数据**：在参数上附加 `SpecInfo(para_name="ep", placement=Shard(0), fqn=fqn, para_fsdp_mesh=para_fsdp_mesh)`，同时在模型上登记全局字典 `model._fqn2spec_info`（涵盖别名参数），把完整的双维切分信息留给后续 FSDP2、检查点与权重加载器读取。

为什么要把 EP 切片“降级”为普通本地张量？如果专家参数带着 `ep_mesh` 的 `DTensor` 身份进入前向，PyTorch 的 DTensor 分发机制会在矩阵乘时尝试自动同步或触发不兼容的布局检查；降级为普通本地张量后，EP 的 token 路由完全由 `veomni/distributed/moe/moe_layer.py` 中的显式 `All-to-All` 接管，Step 2 也能直接让 FSDP2 在 `ep_fsdp` 网格上包裹专家模块。

### 4.2 Step 2 & 3：自底向上的双 Mesh `fully_shard` 嵌套与梯度缩放

完成 EP 切片后，`parallelize_model_fsdp2()`（`veomni/distributed/torch_parallelize.py:L931-L1107`）准备两套 `fully_shard` 参数字典：

- **非专家配置 `fsdp_kwargs`**：`mesh = parallel_state.fsdp_mesh`（`(dp_replicate?, dp_shard_sp)`），默认沿第 0 维切分（`Shard(0)`，支持单参数 `_veomni_fsdp_shard_dim` 覆盖）。
- **专家配置 `extra_parallel_fsdp_kwargs["ep"]`**：从 `para_mesh = (ep_replicate?, ep_fsdp, ep)` 去掉最内层 `ep` 维，得到 `para_fsdp_mesh = para_mesh[para_mesh_dim_names[:-1]]`（即纯 FSDP2 下的 `(ep_fsdp,)` 或 HSDP 下的 `(ep_replicate, ep_fsdp)`）。其 `shard_placement_fn` 默认返回 `Shard(1)`，把局部专家的二维矩阵首轴（例如 `down_proj` 的 $[E / N_{\text{ep}}, H, I]$ 中的 $H$，或 `gate_up_proj` 的 $[E / N_{\text{ep}}, 2I, H]$ 中的 $2I$）切分为 $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$ 或 $[E / N_{\text{ep}}, 2I / N_{\text{ep\_fsdp}}, H]$。

> [!TIP] `Shard(1)` 默认布局与 Muon 优化器的 `Shard(0)` 零通信特例
> `torch_parallelize.py:L943-L976` 同时支持通过 `expert_fsdp_shard_dim=0` 或 `muon_expert_zero_comm=True` 将专家 FSDP2 切分轴切换为 `Shard(0)`（前提是三维专家堆叠的局部专家数 $E / N_{\text{ep}}$ 能被 $N_{\text{ep\_fsdp}}$ 整除）。切换后，每张卡常驻的是若干个**完整二维专家矩阵** $[E / (N_{\text{ep}} \cdot N_{\text{ep\_fsdp}}), H, I]$，使 `DistributedMuon` 可以直接在本地批量执行 Newton-Schulz 正交化而无需额外跨卡重分布（关于 FSDP2 与 Muon 在二维矩阵正交化上的分片冲突与重分布机制，可参阅 [FSDP2 遇上 Muon：TorchTitan 中 DistMuon 如何借助 FlexShard 解耦存储与计算](/post/torchtitan-fsdp2-distmuon-flexshard)）。无论选择 `Shard(1)` 还是 `Shard(0)`，VeOmni 都会将该维度写入 `spec_info.fsdp_shard_dim` 供检查点层读取。

接着，VeOmni 按 `sort_fqn_by_submodule_first()` 从最深子模块向外遍历每个解码器层，严格按**先内后外**的顺序执行 `fully_shard`：

```python title="veomni/distributed/torch_parallelize.py (85623c8, L1018-L1107 精简)"
for layer_fqn, (layer_mod, extra_parallel_mod) in layer_pairs_list:
    layer_mod._fsdp_modules = []

    # 1. 先包裹层内所有专家子模块（绑定 ep_fsdp 网格）
    for para in parallel_state.extra_parallel_names:
        if not parallel_state.extra_parallel_enabled(para):
            continue
        for _para_mod in extra_parallel_mod[para]:
            if isinstance(_para_mod, FSDPModule):
                continue
            fully_shard(_para_mod, **extra_parallel_fsdp_kwargs[para])
            gradient_divide_factor = parallel_state.extra_parallel_gradient_divide_factor(para)
            _configure_extra_parallel_reduce_scatter(
                _para_mod,
                gradient_divide_factor,
                reduce_scatter_size=_fsdp_reduce_scatter_size(extra_parallel_fsdp_kwargs[para]["mesh"]),
                mixed_precision=mixed_precision,
            )
            layer_mod._fsdp_modules.append(_para_mod)

    # 2. 若存在需要保持高精度的子模块（如 FP32 MoE Top-K Gate），单独包裹
    if mp_ignored_classes:
        for sub_mod in layer_mod.modules():
            if isinstance(sub_mod, mp_ignored_classes) and not isinstance(sub_mod, FSDPModule):
                fully_shard(sub_mod, **fsdp_kwargs_without_mp)
                layer_mod._fsdp_modules.append(sub_mod)

    # 3. 再包裹解码器层剩余部分（绑定全局 fsdp_mesh；自动跳过已包裹的 FSDPModule）
    if not isinstance(layer_mod, FSDPModule):
        fully_shard(layer_mod, **fsdp_kwargs)
        layer_mod._fsdp_modules.append(layer_mod)

# 4. 最后包裹根模型（不显式传 reshard_after_forward，保留 FSDP2 根模块默认不释放行为）
root_fsdp_kwargs = {k: v for k, v in fsdp_kwargs.items() if k != "reshard_after_forward"}
fully_shard(model, **root_fsdp_kwargs)
```

上述包装流程包含两处直接影响数值正确性与显存峰值的细节：

1. **修正专家梯度除法因子与规避 NCCL BF16 `PreMulSum` 清零故障**：
   专家模块只在大小为 $N_{\text{ep\_fsdp}}$ 的子组上做 `Reduce-Scatter`，但全局梯度平均分母必须是全量数据并行卡数 $W$（`parallel_state.extra_parallel_gradient_divide_factor("ep")` 在 `tp = pp = 1` 时返回 `world_size`）。因此必须显式调用 `_para_mod.set_gradient_divide_factor(world_size)`。
   然而在 PyTorch FSDP2 中，一旦 `gradient_divide_factor != reduce_scatter_size`（开启 `ep_size > 1` 时必然成立），PyTorch 默认改用 `ncclRedOpCreatePreMulSum(1 / factor)`；在 BF16 梯度归约下，NCCL `PreMulSum` 会错误截断宿主 FP32 标量低位，导致形如 $1/2^k$ 的缩放系数直接把梯度清零。为此，`_configure_extra_parallel_reduce_scatter()` 在 `reduce_scatter_size > 1` 时强制开启 `_para_mod.set_force_sum_reduction_for_comms(True)`，改用 `ReduceOp.SUM` 加本地 ATen 除法；在 Ascend NPU 上则通过 `apply_hccl_premul_sum_patch()` 兜底。
2. **显式编排层间前反向预取与激活重算配合**：
   因为一个解码器层被拆成了内层 `experts` 与外层 `layer_mod` 多个 `FSDPModule`，FSDP2 默认的单链预取无法自动跨层衔接。`torch_parallelize.py:L1137-L1177` 利用每层记录的 `layer_mod._fsdp_modules` 显式调用 `set_modules_to_forward_prefetch` 与 `set_modules_to_backward_prefetch`。特别在反向预取中，触发点挂在内层 `experts` 模块（`current_block._fsdp_modules[0]`）而非外层 `layer_mod` 上：开启激活重算（gradient checkpointing）时，这样可以防止第 $l$ 层刚开始重算前向就过早预取第 $l-1$ 层的专家权重，避免显存峰值叠加（关于运行时预取与图编译通信调度的能力边界对比，可参阅 [分布式训练的图编译路线：如何让集合通信进入计算图并参与调度](/post/distributed-training-graph-compilation)）。

### 4.3 前向与反向：FSDP2 集合通信与 EP All-to-All 的协同

以单层 MoE 专家执行为例，前向阶段两条通信流按严格时序交替接力：

1. **外层非专家计算**：`layer_mod` 的 pre-forward hook 在 `fsdp_mesh` 上 `All-Gather` 注意力与 Router 权重，算出隐状态 `hidden_states` 以及每个 token 的目标专家索引 `selected_experts` 与路由权重 `routing_weights`。
2. **专家权重聚合（`ep_fsdp_mesh`）**：执行进入 `experts_mod` 时，内层 FSDP2 pre-forward hook 在 `ep_fsdp` 维度上执行 `All-Gather`（若有层间预取则已完成），把本地分片 $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$ 临时还原为 $[E / N_{\text{ep}}, H, I]$。
3. **EP token 分发与专家计算（`ep_group`）**：`veomni/distributed/moe/moe_layer.py` 的 `dispatch_to_ep_class()` 串联四步操作：
   - `preprocess()`：在 `ep_group` 上执行 `all_gather_into_tensor`，汇总各 EP rank 发往每个专家的 token 数量，得到本次 `All-to-All` 的 `input_splits` 与 `output_splits`；
   - `token_pre_all2all()`：先按目标专家重排本地 token（`moe_token_permute`），再调用 `_AllToAll.apply(ep_group, ...)` 执行变长 `dist.all_to_all_single`，收到远端 token 后按本地专家编号归组排序（`sort_chunks_by_idxs`）；
   - 本地 `Grouped GEMM`：直接消费步骤 2 还原好的 $[E / N_{\text{ep}}, H, I]$ 本地专家权重完成前向计算；
   - `tokens_post_all2all()`：反向还原分块顺序，在 `ep_group` 上发起第二次 `all_to_all`（combine），把计算结果送回各 token 原本所在的 rank，并按 `routing_weights` 加权还原为原始形状。
4. **专家权重释放**：退出 `experts_mod` 时，FSDP2 post-forward hook 释放完整专家权重缓冲区，显存回落至 $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$。

反向传播按精确逆序展开：

- 进入 `experts_mod` 反向前，FSDP2 再次在 `ep_fsdp` 维度上 `All-Gather` 本地专家权重；
- `_AllToAll.backward`（`veomni/distributed/moe/comm.py:L89-L95`）自动互换 `input_splits` 与 `output_splits`，在 `ep_group` 上依次执行逆向 combine 与逆向 dispatch 的 `all_to_all_single`；
- 本地 Grouped GEMM 反向算出输入梯度与局部专家权重梯度 `dW`；
- 退出 `experts_mod` 反向后，FSDP2 post-backward hook 在 `ep_fsdp` 维度上执行 `Reduce-Scatter`（`SUM` 后除以全局 $W$），把归约后的梯度分片写入各卡 `param.grad`。

### 4.4 双 Mesh `DTensor` 的下游边界：优化器、梯度裁剪与 DCP 检查点

模型完成双 Mesh 分片后，内部同时存在挂载在不同 `DeviceMesh` 上的两类 `DTensor`（非专家参数位于 `fsdp_mesh`，专家参数位于 `ep_fsdp` 子网格）。前反向之外，优化器、梯度裁剪与分布式检查点三处环节都需要按网格显式隔离：

#### 1. 优化器按 Mesh 分桶（`MultiOptimizer`）

PyTorch 的多张量融合更新算子（`foreach_*` / `fused` AdamW）要求同一个参数组内的所有 `DTensor` 拥有一致的 `DeviceMesh`。如果把两套网格的参数混进同一个 `AdamW`，`optimizer.step()` 会直接因网格不匹配报错。

VeOmni 的 `build_extra_parallel_fsdp2_optimizer()`（`veomni/optim/optimizer.py:L660-L678, L935-L1121`）遍历模型参数，通过检查 `p.device_mesh.mesh_dim_names` 是否包含 `"ep_fsdp"` 把参数分为 `"ep"` 与 `"non_extra_parallel"` 两桶（开启 Muon 时再按二维/非二维拆分为 `muon_ep`、`muon_non_extra_parallel` 与对应 AdamW 子优化器），分别构建独立优化器实例，并统一装入 `MultiOptimizer`。同时它把分桶结果缓存为 `model._extra_parallel_param_groups`，供梯度裁剪直接复用。

#### 2. 跨双域的全局梯度范数裁剪（`extra_parallel_fsdp2_clip_grad_norm`）

标准 `torch.nn.utils.clip_grad_norm_` 无法用一次集合通信归约跨两套网格的梯度范数。在 `veomni/distributed/fsdp2/clip_grad_norm.py:L114-L293` 中，VeOmni 将全局 $L_p$ 范数计算拆成独立归约再汇合：

- **非专家参数桶**：先在本地求梯度 $p$ 次方和，再沿 `fsdp_group`（HSDP 下仅沿分片轴 `dp_shard_sp_group`，避免副本重复计数）执行一次 `All-Reduce`。
- **专家参数桶**：本地专家分片在二维 `(ep_fsdp, ep)` 空间上互不重叠，因此先沿 `ep_fsdp_group` 归约一次，再沿 `ep_group` 归约一次，覆盖全部 $E$ 个专家的完整梯度平方和。如果使用了跨 EP 复制的共享 LoRA 参数（`LoraSharedExperts`），则单独拆入 `extra_parallel_replicated_params` 桶并跳过 `ep_group` 归约，防止梯度范数被错误放大 $\sqrt{N_{\text{ep}}}$ 倍。
- 最后把各桶结果相加开 $1/p$ 次方（$L_\infty$ 范数则逐桶取 `torch.maximum`），用同一个全局裁剪系数缩放所有参数桶的梯度。

#### 3. 分布式检查点（DCP）的 EP 维度补回与剥离

运行时，专家参数虽然物理上是二维切分结果 $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$，但它在 PyTorch 类型系统里只是一个挂载在 1D `(ep_fsdp,)`（或 HSDP 2D `(ep_replicate, ep_fsdp)`）网格上的 `DTensor`——因为 Step 1 早已剥离了 `ep` 维的 `DTensor` 身份。

如果此时直接调用 PyTorch Distributed Checkpoint（`dcp.save`），DCP 会误以为该张量的全局形状只有 $[E / N_{\text{ep}}, H, I]$，进而判定不同 EP rank 持有相同坐标的重复分片，导致除一个 EP rank 之外其余专家权重全部丢失。

VeOmni 在 `veomni/checkpoint/dcp_checkpointer.py:L107-L190, L386-L502` 中用一对对称的无通信元数据重包装函数解决了这个问题：

- **保存前（`restore_extra_parallel_dim`）**：`ModelState.state_dict()` 与 `OptimizerState.state_dict()` 依据 `SpecInfo` 中的 `para_fsdp_mesh`、`ep_shard_dim`（通常为 0）与 `fsdp_shard_dim`（默认 1，Muon 零通信模式下为 0），调用 `rewrap_dtensor_local()` 把本地分片重新挂回完整的 2D `(ep_fsdp, ep)` 或 3D `(ep_replicate, ep_fsdp, ep)` 网格，再交给 DCP 写盘：
  - 当 `ep_shard_dim = 0` 且 `fsdp_shard_dim = 1`（默认布局）时，2D placement 为 `[Shard(1), Shard(0)]`（HSDP 下为 `[Replicate(), Shard(1), Shard(0)]`）。
  - 当 `ep_shard_dim == fsdp_shard_dim == 0`（Muon 零通信整专家布局）时，物理切分顺序是先 EP 后 FSDP，但网格轴顺序是 `(ep_fsdp, ep)`。代码在 `ep_fsdp` 轴上填入 `_StridedShard(0, split_factor=ep_size)`，无需任何拷贝或通信即可在 DCP 元数据中精确还原每个全局专家 ID 的坐标。
- **加载后（`drop_extra_parallel_dim`）**：`dcp.load` 借助完整网格元数据自动支持跨不同并行拓扑（如修改 `ep_size` 或总卡数）重分片读取；读入后 `ModelState.load_state_dict()` 与 `OptimizerState.load_state_dict()` 立即剥离最内层 `ep` 轴，把张量还原回运行时 1D `(ep_fsdp,)`（或 2D HSDP）`DTensor`，再写回 FSDP2 模型与优化器状态。

下表汇总了非专家层与专家层在 VeOmni 整条训练生命周期中的完整映射边界：

| 生命周期环节 | 非专家层（Attention / Router / Norm） | MoE 专家层（`gate_up_proj` / `down_proj`） |
| :--- | :--- | :--- |
| 绑定的 FSDP2 网格 | `fsdp_mesh`：`dp_shard_sp` 或 `(dp_replicate, dp_shard_sp)` | `ep_fsdp` 子网格：`(ep_fsdp,)` 或 `(ep_replicate, ep_fsdp)` |
| 运行时常驻张量形状与 placement | $[W_0 / N_{\text{fsdp}}, W_1]$，`Shard(0)` | 默认 $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$，`Shard(1)`；Muon 零通信模式为 `Shard(0)` |
| 前反向通信原语与域 | `All-Gather` / `Reduce-Scatter`（`fsdp_mesh`） | 权重 `All-Gather` / `Reduce-Scatter`（`ep_fsdp`）+ token `All-to-All`（`ep_group`） |
| 梯度除法因子 | 默认 `fsdp_mesh` 大小 | 显式 `set_gradient_divide_factor(W)` + `SUM` 后本地除 |
| 优化器归属 | `MultiOptimizer["non_extra_parallel"]` | `MultiOptimizer["ep"]`（Muon 下分列 `muon_ep` / `ep`） |
| 全局梯度裁剪归约域 | `fsdp_group`（HSDP 下仅分片轴） | 先 `ep_fsdp_group`，再 `ep_group` |
| DCP 读写重包装 | 直接使用原生 FSDP2 `DTensor` | 保存前 `restore_extra_parallel_dim`（同轴用 `_StridedShard`），加载后 `drop_extra_parallel_dim` |

## 参考文献

1. ByteDance-Seed VeOmni Team. **[VeOmni: Scaling Any Modality Model Training with Model-Centric Distributed Recipe Zoo](https://arxiv.org/abs/2508.02317)**. arXiv:2508.02317 (AAAI 2026). — VeOmni 开源多模态与 MoE 分布式训练框架技术报告。
2. ByteDance-Seed. **[VeOmni Distributed & Checkpoint Source (`ByteDance-Seed/VeOmni` @ `85623c8`)](https://github.com/ByteDance-Seed/VeOmni/tree/85623c83b717e3526a8186dd41ebade8f79e9c08/veomni/distributed)**. GitHub Repository, 2026. — 本文核对的 `parallel_state.py`、`parallel_plan.py`、`torch_parallelize.py`、`moe/moe_layer.py`、`fsdp2/clip_grad_norm.py`、`optim/optimizer.py` 与 `checkpoint/dcp_checkpointer.py` 主干源码实现。
3. ByteDance-Seed. **[VeOmni Commit `ffee7e8` (#867): Support HSDP for Expert Parallel](https://github.com/ByteDance-Seed/VeOmni/commit/ffee7e8)** 与 **[Commit `86c5ec1` (#1257): Place Ulysses Inside CP on Device Mesh](https://github.com/ByteDance-Seed/VeOmni/commit/86c5ec1)**. GitHub Commits, 2026. — 记录 `ep_outside=True` 收拢为 `(ep_replicate?, ep_fsdp, ep)` 以及全局网格中 `cp`/`ulysses` 顺序演进的原始提交。
4. PyTorch Team. **[PyTorch DTensor, DeviceMesh & FSDP2 (`fully_shard`) Documentation](https://docs.pytorch.org/docs/stable/distributed.tensor.html)** 与 **[PyTorch Distributed Checkpoint (DCP) Documentation](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)**. PyTorch Official Documentation. — 定义多维 `DeviceMesh`、`DTensor` 分片原语、可组合 `fully_shard` 以及分布式检查点重分片接口。
