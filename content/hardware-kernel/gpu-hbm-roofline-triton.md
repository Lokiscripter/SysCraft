---
title: "从 Roofline 到 Triton 融合算子：理解 GPU 访存层次与 Kernel 优化"
subtitle: "从 HBM / L2 / Shared Memory 带宽壁垒出发，拆解算子融合、分块计算与内存合并访问"
date: "2026-11-12"
updated: "2026-11-12"
category: "hardware-kernel"
keywords: ["Triton", "CUDA", "Roofline", "Kernel 融合"]
summary: "大模型底层算子调优的核心往往不是手写汇编，而是看清数据在 HBM、L2 Cache、Shared Memory 与寄存器之间的搬运路径。本文从 Roofline 模型出发，梳理算子融合与 Triton 分块调优的基本思路。"
featured: false
---

在大模型训练与推理的性能剖析中，很多看似复杂的算子（RMSNorm、RoPE、SwiGLU、CrossEntropy、Softmax）在 PyTorch eager 模式下都受限于同一件事：**反复读写 HBM（显存带宽瓶颈）与频繁启动小 Kernel（Launch Overhead）。**

## 1. 先看硬件账本：算力与带宽的失衡

以主流数据中心 GPU 为例，Tensor Core 提供的 BF16 峰值算力与 HBM 带宽之间存在约两个数量级的脊点算术强度（Ridge Point）：

$$
\text{AI}_{\text{ridge}} = \frac{F_{\text{peak}}}{\text{BW}_{\text{HBM}}}
$$

![GPU 算力与 HBM 带宽 Roofline 示意图](./assets/roofline-hbm.svg)

对于 Element-wise 或 Reduction 类算子（如 `LayerNorm` / `RMSNorm` / `SiLU`），每个元素只做寥寥数次浮点运算，算术强度远低于 $\text{AI}_{\text{ridge}}$。此时优化重点不在 FLOPs，而在**尽量减少 HBM 读写次数（Memory Transactions）**。

> [!IMPORTANT]
> **Kernel 融合的本质**
> 把原本需要多次落盘到 HBM 的中间张量留在片上寄存器（Registers）或 Shared Memory（SRAM）中直接消费，把 $k$ 次 HBM 往返压缩为 $1$ 次读 + $1$ 次写。

## 2. 用 Triton 写一个单趟融合 RMSNorm

把 `x * rsqrt(mean(x^2) + eps) * weight` 写进单个 Triton Kernel，整行特征在片上 SRAM 内完成归约与缩放，中间激活完全不经过 HBM：

```python title="fused_rmsnorm.py"
import triton
import triton.language as tl

@triton.jit
def fused_rmsnorm_kernel(
    x_ptr, w_ptr, y_ptr,
    stride_x, n_cols, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    var = tl.sum(x * x, axis=0) / n_cols
    inv_rms = tl.rsqrt(var + eps)
    y = x * inv_rms * w

    tl.store(y_ptr + row * stride_x + cols, y.to(tl.bfloat16), mask=mask)
```

## 3. 硬件算子调优检查表

| 优化维度 | 常见问题 | 排查手段与抓手 |
| :--- | :--- | :--- |
| 访存合并（Coalescing） | Warp 内相邻线程跨步读取导致扇区带宽浪费 | Nsight Compute 检查 `Global Load Efficiency` 与 L1/L2 命中率 |
| Shared Memory 冲突 | Bank Conflict 串行化片上读写 | 对共享内存二维分块加入 padding 或 Swizzle 索引映射 |
| 占用率（Occupancy） | 寄存器溢出（Register Spill）到 Local Memory | 调整 `num_warps` / `BLOCK_SIZE`，在局部性与并行度间折中 |
| 异步搬运重叠 | Tensor Core 等待全局内存加载 | 利用 TMA / `cp.async` 多级流水线（Software Pipelining）隐藏访存延迟 |

<details>
<summary>展开查看：常用底层硬件剖析命令速查</summary>

- **Nsight Compute 采集 Roofline 与内存指标**：`ncu --set full --target-processes all -o kernel_profile python bench.py`
- **查看 Triton 生成的 PTX / SASS**：设置 `TRITON_PRINT_AUTOTUNING=1` 或读取编译缓存目录中的 `.ptx` / `.cubin` 文件核对向量化指令（如 `LDG.E.128`）。

</details>
