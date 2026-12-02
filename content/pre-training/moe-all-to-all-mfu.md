---
title: "MoE 大规模预训练中的 All-to-All 通信瓶颈与 MFU 拆解"
subtitle: "从计算访存比到 EP/TP 拓扑映射，建立可量化的千卡训练性能模型"
date: "2026-11-26"
updated: "2026-11-28"
category: "pre-training"
keywords: ["MoE", "All-to-All", "MFU", "EP"]
summary: "当模型进入千亿稀疏参数时代，决定集群有效算力利用率（MFU）的往往不再是 GEMM 算子本身，而是 Expert Parallelism 下的跨节点 All-to-All 抖动与负载不均衡。本文整理了 Roofline 估算与通信掩盖边界的推导过程。"
featured: true
---

在大规模 Mixture-of-Experts（MoE）预训练中，工程团队最常遇到的错觉是：单卡算子 Benchmark 跑满 75% 的硬件峰值，但千卡端到端 MFU 却长期徘徊在 32% 左右。问题通常不在矩阵乘法，而在 **Token Dispatch / Combine 引入的跨机 All-to-All 通信尾延迟**与**计算流水的气泡叠加**。

## 1. 量化有效算力（MFU）

对于激活参数量为 $N_{\text{act}}$ 的 MoE 模型，单步处理 $B \cdot S$ 个 token 时，前向加反向的理论浮点计算量（计入重计算系数 $\alpha \in [0, 1]$）可近似写为：

$$
\text{FLOPs}_{\text{step}} \approx (6 + 2\alpha) \cdot N_{\text{act}} \cdot B \cdot S + 12 \cdot L \cdot H \cdot S^2 \cdot B
$$

若集群包含 $P$ 张加速卡，单卡硬件 BF16 峰值算力为 $F_{\text{peak}}$，实测步耗时为 $T_{\text{step}}$，则端到端模型算力利用率（Model FLOPs Utilization）为：

$$
\text{MFU} = \frac{\text{FLOPs}_{\text{step}}}{P \cdot F_{\text{peak}} \cdot T_{\text{step}}}
$$

> [!IMPORTANT] 稀疏度与通信算力比
> 在 MoE 架构中，总参数量 $N_{\text{total}}$ 决定显存与通信拓扑压力，而分子上的理论计算量只由激活参数 $N_{\text{act}}$ 决定。**稀疏度越高，通信与计算的时间比值越容易失衡。**

## 2. All-to-All 通信量与 Overlap 边界

假设采用 Top-$k$ 路由、隐藏层维度为 $d$、数据类型字节数为 $b$（BF16 下 $b = 2$，FP8 Dispatch 下 $b = 1$），单张 GPU 上每个 micro-batch 含 $M$ 个 token，则单层 MoE 在前向 Dispatch 阶段需要跨 EP 组发出的字节量上界为：

$$
V_{\text{dispatch}} = M \cdot k \cdot d \cdot b \cdot \left(1 - \frac{1}{\text{EP}}\right)
$$

当把 EP 组放在高带宽域内（如机内 NVLink，双向有效带宽 $B_{\text{intra}} \approx 400\text{ GB/s}$）与跨机 RDMA 域（$B_{\text{inter}} \approx 45\text{ GB/s}$）对比时，通信时间相差近一个数量级：

| 拓扑映射策略 | EP 跨越域 | 单层 Dispatch 延迟（估算） | 通信掩盖难度 | 典型适用规模 |
| :--- | :--- | :--- | :--- | :--- |
| `TP=8` 机内 + `EP=8` 跨机 | IB / RoCE 跨机 | `2.4 ms - 4.1 ms` | 高，需双流微批交错 | 稠密层偏重、EP 较小 |
| `EP=8` 机内 + `PP/DP` 跨机 | NVLink 机内 | `0.28 ms - 0.45 ms` | 低，单层 MLP 即可盖住 | 高稀疏度 Fine-Grained MoE |
| `Node-Limited Routing` + 双流 Overlap | 限制跨机跳数 $M_{\text{node}} \le 4$ | `0.85 ms - 1.3 ms` | 中，配合 DualPipe 掩盖 | 超千卡 DeepSeek-V3 类架构 |

## 3. 用 Dual-Microbatch 掩盖 Dispatch 尾延迟

单纯依靠 PyTorch 默认流执行 `AllToAll -> GroupedGEMM -> AllToAll` 会形成严格的串行依赖。工程上最直接有效的破局方式，是将单个 micro-batch 沿 token 维拆分为两半（Chunk A / Chunk B），在独立通信流与计算流之间交错执行：

```python title="moe_overlap.py"
import torch
import torch.distributed as dist

def overlapped_moe_forward(
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    ep_group: dist.ProcessGroup,
    comm_stream: torch.cuda.Stream,
    compute_fn,
):
    """通过双分片将 All-to-All 通信隐藏在 GroupedGEMM 计算之下。"""
    main_stream = torch.cuda.current_stream()

    # 1. 在通信流启动 Chunk A 的 Dispatch
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_stream(main_stream)
        recv_a, handle_a = async_all_to_all(x_a, ep_group)

    # 2. 等待 Chunk A 到达后在主流计算，同时通信流发起 Chunk B 的 Dispatch
    handle_a.wait()
    with torch.cuda.stream(comm_stream):
        recv_b, handle_b = async_all_to_all(x_b, ep_group)

    out_a = compute_fn(recv_a)

    # 3. 主流算 Chunk B 的同时，通信流回传 Chunk A 的 Combine
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_stream(main_stream)
        comb_a, handle_comb_a = async_all_to_all(out_a, ep_group)

    handle_b.wait()
    out_b = compute_fn(recv_b)
    comb_b, handle_comb_b = async_all_to_all(out_b, ep_group)

    handle_comb_a.wait()
    handle_comb_b.wait()
    return comb_a, comb_b
```

### 生产排查清单

当你在 Nsight Systems 或 Torch Profiler 里看到通信掩盖失效时，优先检查以下三件事：

1. **隐式同步点**：Router 的 `capacity` 计算若出现 `.item()` 或动态 shape 的 `torch.nonzero()`，会瞬间打断整个 CUDA Graph 与异步发射队列。
2. **Aux-Loss-Free 负载均衡滞后**：个别热点 Expert 承载 3 倍以上 token 时，GroupedGEMM 的长尾时间直接拖垮整组 Barrier。
3. **跨流显存生命周期**：异步通信张量必须通过 `tensor.record_stream(comm_stream)` 告知 CUDA Caching Allocator，防止显存复用导致静默数据损坏。

<details>
<summary>展开查看：常用 NCCL 与 Overlap 排查环境变量速查</summary>

- `NCCL_DEBUG=INFO` 与 `NCCL_DEBUG_SUBSYS=INIT,NET`：核对实际走的是 NVLink、SHM 还是 IB/RoCE 网卡。
- `CUDA_DEVICE_MAX_CONNECTIONS=1`：避免硬件队列抢占导致通信 Kernel 被大 GEMM 饥饿阻塞（配合双流 Overlap 时需结合实测开启或关闭）。
- `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`：发生集合通信卡死时及时抛出栈信息，避免整组集群静默 Hang 住。

</details>

## 4. 小结

把 MoE 训练跑快，本质上是在硬件拓扑约束下做**字节移动预算管理**。先算清楚单层通信字节与计算周期的比值，再决定 `TP / EP / PP / CP` 的摆放顺序，比盲目调参能省下数周的集群试错成本。
