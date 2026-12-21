---
title: "从 Safe Softmax、Online Softmax 到 FlashAttention：分块重排与全 Mask NaN 边界"
subtitle: "从 GPU HBM/SRAM 访存层次出发，推导 Online Softmax 递推、FlashAttention-1/2/3 分块与反向重算，并核验全 -inf 掩码行在上游算子中的 NaN 防护"
date: "2026-12-21"
updated: "2026-12-21"
category: "hardware-kernel"
keywords: ["FlashAttention", "Online Softmax", "显存优化", "CUDA", "数值稳定性"]
summary: "普通矩阵乘法早已借助片上 SRAM 分块隐藏 HBM 带宽墙，而标准 Attention 受制于 Softmax 的跨行全局归一化，被迫把 O(N²) 中间矩阵反复落回 HBM。本文推导 Safe Softmax 到 Online Softmax 的递推重排，拆解 FlashAttention 前向分块、反向重算与三代演进，并对照上游源码核验全 -inf 掩码行的 NaN 边界与防护机制。"
featured: false
---

普通矩阵乘法（GEMM）面对 GPU 较低的 HBM 带宽和有限的片上 SRAM 容量，早已能通过分块（Tiling）把数据留在片上反复复用，让 Tensor Core 跑在计算受限区间。把线性矩阵乘换成标准 Attention 后，情况立刻反转：只增加了一个行维 Softmax，算子就被迫把 $N \times N$ 的中间分数矩阵与概率矩阵反复写回 HBM，计算核心在长序列下长期空等数据搬运。

打破这一僵局的关键算法变化，来自将 Softmax 的全局归一化改写为可增量重缩放的递推形式。从 Safe Softmax 到 Online Softmax，再到把在线归一化直接嵌入分块矩阵乘的 FlashAttention-1/2/3，每一代演化都在削减非必要的 HBM 搬运与非矩阵乘标量开销。而在生产训练和推理中，同一套公式还隐藏着一个高频数值边界：当某一行 Query 对应的所有 Key 都被掩码置为 $-\infty$ 时，不同算子实现会分别触发 `NaN` 毒化、均匀权重泄漏或静默归零。

> [!NOTE] 本文符号约定与源码核验基线
> 全文按单注意力头展开，序列长度为 $N$（非对称场景记为 $N_q, N_k$），头维度为 $d$，输入张量为 $Q, K, V \in \mathbb{R}^{N \times d}$，缩放系数 $\tau = 1/\sqrt{d}$，注意力分数矩阵 $S = \tau Q K^\top \in \mathbb{R}^{N \times N}$，概率矩阵 $P = \operatorname{softmax}(S) \in \mathbb{R}^{N \times N}$，输出矩阵 $O = P V \in \mathbb{R}^{N \times d}$。
>
> 文中引用的内核护栏与框架行为均核验自上游主干快照：[`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention)（`csrc/flash_attn/src/softmax.h`、`csrc/flash_attn/src/flash_bwd_kernel.h`、`hopper/softmax.h`，commit `0d037635`，2026-12-18）与 [`pytorch/pytorch`](https://github.com/pytorch/pytorch)（`aten/src/ATen/native/transformers/attention.cpp`、`tools/autograd/derivatives.yaml`、`aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h`，commit `010e007f`，2026-12-21）。

---

## 1. 为什么 Attention 卡在 HBM 带宽，而矩阵乘不会

### 1.1 GPU 存储层级与 Roofline 拐点

现代 GPU 的计算吞吐增长速度远超显存带宽。理解 Attention 的性能瓶颈，先要看清数据在片外显存与片上存储之间的容量与带宽落差：

| 存储层级 | 物理位置与共享范围 | A100 SXM4 (80 GB) | H100 SXM5 (80 GB) | 管理方式 |
| :--- | :--- | :--- | :--- | :--- |
| 寄存器（Registers） | SM 内部，线程私有 | 256 KB / SM（共 27 MB） | 256 KB / SM（共 33 MB） | 编译器分配 |
| 共享内存（Shared Memory / SRAM） | SM 内部，线程块共享 | 192 KB / SM（108 SM ≈ 20 MB，约 19 TB/s） | 256 KB / SM（132 SM ≈ 33 MB，最高 228 KB 可配，约 33 TB/s） | 程序员显式控制 |
| L2 Cache | 整卡共享片上缓存 | 40 MB | 50 MB | 硬件自动管理 |
| 全局显存（HBM） | 片外堆叠显存，全卡共享 | 80 GB HBM2e，2.04 TB/s（40 GB 版为 1.56 TB/s） | 80 GB HBM3，3.35 TB/s | Kernel 显式读写 |
| 主机内存（Host DRAM） | CPU 侧主存 | 数百 GB 至 TB 级，经 PCIe/NVLink 互连 | 数百 GB 至 TB 级，经 PCIe/NVLink 互连 | 显式主机/设备拷贝 |

用 Roofline 模型的算术强度拐点（峰值算力 / HBM 带宽）衡量：

- **A100 SXM4 (80 GB)**：FP16/BF16 稠密 Tensor Core 峰值 $312\text{ TFLOPS}$，HBM2e 带宽 $2.04\text{ TB/s}$，算术强度拐点约 $153\text{ FLOPs/Byte}$（40 GB 版带宽 $1.56\text{ TB/s}$，拐点约 $201\text{ FLOPs/Byte}$）。
- **H100 SXM5 (80 GB)**：FP16/BF16 稠密 Tensor Core 峰值 $989\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$，算术强度拐点升至约 $295\text{ FLOPs/Byte}$。

这意味着 H100 每从 HBM 搬运 1 字节数据，片上 Tensor Core 就需要完成接近 300 次浮点运算才能打满算力。任何每字节只做几次算术运算就把中间结果写回 HBM 的算子，都会落在访存受限（Memory-Bound）区间。

### 1.2 矩阵乘的分块复用与 Softmax 引入的全局依赖

普通矩阵乘法 $C = A B$（$A \in \mathbb{R}^{M \times K}, B \in \mathbb{R}^{K \times N}$）具备严格可加性。每个输出块 $C_{ij}$ 可以拆成沿归约维 $K$ 的累加和：

$$
C_{ij} = \sum_{k} A_{ik} B_{kj}
$$

线程块只需把 $A_{ik}$ 与 $B_{kj}$ 搬入共享内存，在寄存器中持续累加 $C_{ij}$；如果块边长取 $128$，搬进片上的每个元素都会被复用 $128$ 次，算术强度轻松跨过 Roofline 拐点。即便把 Attention 中的 Softmax 去掉、只计算 $(Q K^\top) V$，整个过程也只剩线性矩阵乘，同样可以直接按块累加完成，无需把 $N \times N$ 中间结果写回 HBM。

加入行维 Softmax 后，数据流立刻出现全局跨列依赖：要计算第 $i$ 行第 $j$ 列的概率 $P_{ij}$，常规做法必须先看完整行的全部 $N$ 个分数 $S_{i, 1 \dots N}$，求得整行最大值和指数和分母后才能归一化。标准 PyTorch / CUDA 实现因此将 Attention 拆成三个独立 Kernel，并在 HBM 中物化（Materialize）两张 $N \times N$ 中间矩阵：

1. **计算分数矩阵**：从 HBM 读取 $Q, K$（$2Nd$），计算 $S = \tau Q K^\top$ 并写回 HBM（$N^2$）。
2. **执行行维 Softmax**：从 HBM 读取 $S$（块内融合时读 $N^2$；超长序列无法驻留片上时，Safe Softmax 需读 $3N^2$），写回概率矩阵 $P$（$N^2$）。
3. **计算加权输出**：从 HBM 读取 $P, V$（$N^2 + Nd$），计算 $O = P V$ 并写回 HBM（$Nd$）。

即便 Softmax Kernel 本身已做片上融合、只读一次 $S$，单头标准 Attention 前向的 HBM 访问总量仍高达 $4Nd + 4N^2$ 个元素（$\Theta(N^2)$）。以常见的 $N = 8192, d = 128$、BF16 精度（每元素 2 字节）为例：

- $N d = 1.05 \times 10^6$ 个元素（约 $2\text{ MiB}$）；
- $N^2 = 6.71 \times 10^7$ 个元素（约 $128\text{ MiB}$），是 $Nd$ 的 $64$ 倍。

单头仅存 $S$ 和 $P$ 就占去 $256\text{ MiB}$ 显存，32 个注意力头叠加后单层仅中间注意力矩阵就需要 $8\text{ GiB}$。当序列拉长到 $32\text{K}$ 或 $128\text{K}$ 时，HBM 容量和带宽都会迅速耗尽。造成瓶颈的根本原因在于中间结果在 HBM 与 SRAM 之间反复往返，而卡住分块融合的障碍正是 Softmax 的跨行全局依赖。

---

## 2. 从 Naive Softmax、Safe Softmax 到 Online Softmax

### 2.1 Naive Softmax 的指数上溢与 Safe Softmax 的三遍访存

对于长度为 $N$ 的输入向量 $\mathbf{x} = (x_1, \dots, x_N)$，原始定义（Naive Softmax）写作：

$$
y_j = \frac{e^{x_j}}{\sum_{k=1}^{N} e^{x_k}}
$$

在半精度格式下，该公式极易上溢。FP16 的最大有限数为 $65{,}504$，只要某个分数 $x_j > \ln(65504) \approx 11.09$，$e^{x_j}$ 就会溢出为 `inf`，导致分子分母出现 `inf / inf = NaN`。BF16 的动态范围接近 FP32（上限约 $3.39 \times 10^{38}$），但当分数超过 $\ln(3.39 \times 10^{38}) \approx 88.7$ 时同样上溢。

Safe Softmax 利用指数函数的平移不变性解决溢出：先求整行最大值 $m = \max_{1 \le k \le N} x_k$，再把所有元素减去 $m$：

$$
y_j = \frac{e^{x_j - m}}{\sum_{k=1}^{N} e^{x_k - m}}
$$

减去 $m$ 后，每个指数的幂次都满足 $x_j - m \le 0$，对应的 $e^{x_j - m} \in (0, 1]$，彻底消除上溢；只要向量中存在有限值，至少有一个位置取到 $e^0 = 1$，分母下界为 $1$，也避免了所有元素同时下溢为 $0$。

Safe Softmax 解决数值稳定的代价是增加了一次全局扫描。当向量长度 $N$ 超过片上寄存器或共享内存容量时，算法必须对全局显存遍历三遍：

1. **第一遍读**：遍历 $x_1 \dots x_N$，计算全局最大值 $m$。
2. **第二遍读**：再次遍历 $x_1 \dots x_N$，累加分母 $\ell = \sum_{k=1}^{N} e^{x_k - m}$。
3. **第三遍读 + 写**：第三次读取 $x_1 \dots x_N$，计算 $y_j = e^{x_j - m} / \ell$ 并写回显存。

每个元素共产生 3 次全局读和 1 次全局写，总计 4 次全局显存访问。由于 Softmax 几乎没有数据复用，这 3 遍全局扫描直接把算子锁死在 HBM 带宽墙上。

### 2.2 Online Softmax 递推推导与等价性证明

Milakov 与 Gimelshein 在 2018 年提出 **Online Softmax**（`arXiv:1805.02867`），把 Safe Softmax 的前两遍扫描合并为单遍流式计算。算法在遍历 $j = 1, \dots, N$ 时只维护两个标量状态：当前已见元素的最大值 $m_j$，以及以 $m_j$ 为基准的归一化分母 $\ell_j$。初始化 $m_0 = -\infty$、$\ell_0 = 0$，每读入一个新元素 $x_j$ 执行如下更新：

$$
m_j = \max(m_{j-1},\, x_j)
$$

$$
\ell_j = \ell_{j-1} \cdot e^{m_{j-1} - m_j} + e^{x_j - m_j}
$$

用数学归纳法可以验证，遍历结束时 $(m_N, \ell_N)$ 与 Safe Softmax 的两遍扫描结果严格相等：

- **基础情况（$j = 1$）**：$m_1 = \max(-\infty, x_1) = x_1$，$\ell_1 = 0 \cdot e^{-\infty - x_1} + e^{x_1 - x_1} = 1 = \sum_{k=1}^{1} e^{x_k - m_1}$。（实现中首元素直接初始化 $\ell_1 = 1$，避免计算 $0 \cdot 0$。）
- **归纳递推**：假设前 $j-1$ 步满足 $\ell_{j-1} = \sum_{k=1}^{j-1} e^{x_k - m_{j-1}}$。代入第 $j$ 步更新式：

$$
\ell_j = \left(\sum_{k=1}^{j-1} e^{x_k - m_{j-1}}\right) e^{m_{j-1} - m_j} + e^{x_j - m_j} = \sum_{k=1}^{j-1} e^{x_k - m_j} + e^{x_j - m_j} = \sum_{k=1}^{j} e^{x_k - m_j}
$$

当 $j = N$ 时，$m_N = \max_k x_k$，$\ell_N = \sum_{k=1}^{N} e^{x_k - m_N}$。同时，由于 $m_j \ge m_{j-1}$ 且 $m_j \ge x_j$，递推中的两个指数幂次 $m_{j-1} - m_j$ 与 $x_j - m_j$ 均非正，全过程与 Safe Softmax 一样不会上溢。

更重要的是，该递推天然满足**结合律（Associativity）**。如果把一行数据切成两个独立区间，分别算得局部统计量 $(m^{(1)}, \ell^{(1)})$ 和 $(m^{(2)}, \ell^{(2)})$，合并规则完全对称：

$$
m = \max\!\left(m^{(1)},\, m^{(2)}\right), \qquad \ell = \ell^{(1)} e^{m^{(1)} - m} + \ell^{(2)} e^{m^{(2)} - m}
$$

这一结合律让 CUDA Warp 内的线程可以并行处理不同片段后再做树形归约，也为下一节把 Online Softmax 直接扩展到块级矩阵乘法提供了数学基础。

下表汇总三种 Softmax 实现的访存账本与特性：

| 算法 | 数值防溢出 | 输入遍历次数 | 每元素全局访存（读 + 写） | 硬件与工程收益 |
| :--- | :--- | :---: | :---: | :--- |
| Naive Softmax | 否（FP16 下 $x > 11.09$ 上溢） | 2 遍 | 3 次（2 读 1 写） | 无法用于大模型训练与推理 |
| Safe Softmax | 是（减去全局最大值 $m$） | 3 遍 | 4 次（3 读 1 写） | 数值安全，但长向量下访存冗余高 |
| Online Softmax | 是（维护单调递增的 $m_j$） | 2 遍 | 3 次（2 读 1 写） | 独立 Softmax 提速约 1.3×，与 Top-K 融合最高提速约 5×（`arXiv:1805.02867`）；打破跨块串行依赖 |

独立执行 Softmax 时，Online Softmax 仍需第二遍读取输入并写回概率向量 $y_j$。但 Attention 并不需要把概率矩阵 $P$ 落盘，它真正需要的是加权和 $O = P V$。一旦把 $V$ 的加权累加也纳入同一个在线重缩放循环，第二遍全局遍历就能彻底消失。

---

## 3. 把 Online Softmax 嵌入分块 Attention：FlashAttention 前向、反向与三代演进

![从标准 Safe Softmax、Online Softmax 到 FlashAttention-2 分块执行的访存演进](./assets/softmax-to-flashattention-tiling.svg)

### 3.1 分块前向递推与精确性证明

将 $Q$ 沿序列维划分为 $T_r = \lceil N / B_r \rceil$ 个行块 $Q_i \in \mathbb{R}^{B_r \times d}$，将 $K, V$ 划分为 $T_c = \lceil N / B_c \rceil$ 个列块 $K_j, V_j \in \mathbb{R}^{B_c \times d}$。以 FlashAttention-2 的外 $Q$ 内 $KV$ 调度为例：外层循环固定一个查询块 $Q_i$ 驻留片上 SRAM / 寄存器，在片上初始化当前行最大值 $m_i^{(0)} = -\infty \in \mathbb{R}^{B_r}$、归一化分母 $\ell_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_r}$ 以及**未除分母的输出分子累加器** $\tilde{O}_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_r \times d}$。

内层循环流式扫描 $j = 1, \dots, T_c$，逐块将 $K_j, V_j$ 加载进 SRAM 并完成以下四步：

1. **片上计算块内分数**：$S_{ij} = \tau Q_i K_j^\top \in \mathbb{R}^{B_r \times B_c}$（若有因果或滑动窗口掩码，直接在此处将无效位置置为 $-\infty$）。
2. **更新行最大值与重缩放因子**：
   $$
   \tilde{m}_{ij} = \operatorname{rowmax}(S_{ij}), \qquad m_i^{(j)} = \max\!\left(m_i^{(j-1)},\, \tilde{m}_{ij}\right), \qquad \alpha_{ij} = \exp\!\left(m_i^{(j-1)} - m_i^{(j)}\right)
   $$
3. **计算局部未归一化权重并更新分母**：
   $$
   \tilde{P}_{ij} = \exp\!\left(S_{ij} - m_i^{(j)}\right), \qquad \ell_i^{(j)} = \alpha_{ij} \odot \ell_i^{(j-1)} + \operatorname{rowsum}(\tilde{P}_{ij})
   $$
4. **重缩放旧分子并累加当前 $V_j$ 贡献**：
   $$
   \tilde{O}_i^{(j)} = \operatorname{diag}(\alpha_{ij}) \tilde{O}_i^{(j-1)} + \tilde{P}_{ij} V_j
   $$

所有 $T_c$ 个 $KV$ 块遍历完毕后，**只在循环末尾做一次归一化**（延迟归一化，Deferred Rescaling），将最终输出 $O_i$ 与标量对数配分函数 $L_i$ 写回 HBM：

$$
O_i = \operatorname{diag}\!\left(\ell_i^{(T_c)}\right)^{-1} \tilde{O}_i^{(T_c)}, \qquad L_i = m_i^{(T_c)} + \log \ell_i^{(T_c)}
$$

为什么分块计算不引入任何近似？对前 $j$ 个块维持不变式 $\tilde{O}_i^{(j)} = \sum_{b=1}^{j} \exp(S_{ib} - m_i^{(j)}) V_b$：

$$
\tilde{O}_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) \sum_{b=1}^{j-1} e^{S_{ib} - m_i^{(j-1)}} V_b + e^{S_{ij} - m_i^{(j)}} V_b\Big|_{b=j} = \sum_{b=1}^{j} e^{S_{ib} - m_i^{(j)}} V_b
$$

当 $j = T_c$ 时，除以 $\ell_i^{(T_c)} = \sum_{b=1}^{T_c} \operatorname{rowsum}(\exp(S_{ib} - m_i^{(T_c)}))$ 得到的正是整行精确的 $\operatorname{softmax}(S_i) V$。FlashAttention 与标准 Attention 的差异仅来自浮点加法结合律引起的舍入误差（BF16 下通常在 $10^{-3}$ 量级，FP16 下在 $10^{-4}$ 量级），没有低秩截断，也没有稀疏丢弃。

在 CUDA 实现细节上，`Dao-AILab/flash-attention`（`softmax.h`）不会直接调用自然指数 `expf`，而是将缩放系数预先乘上 $\log_2 e$，把 $\exp(x - m)$ 转为 `exp2f(x * scale_log2 - m * scale_log2)`。这样编译器可以直接发射单条融合乘加（`FFMA`）加硬件特殊功能单元的以 2 为底指数指令（`MUFU.EX2`），减少指令延迟。

从访存复杂度看，FlashAttention-1 论文（`arXiv:2205.14135` Theorem 2）证明：当片上 SRAM 容量为 $M$ 时，选择块大小 $B_c = \lceil M / (4d) \rceil$、$B_r = \min(\lceil M / (4d) \rceil, d)$，总 HBM 访存量降至 $\Theta(N^2 d^2 / M)$。在 FlashAttention-2 的外 $Q$ 内 $KV$ 调度下，$Q$ 仅读 1 次（$Nd$），$O$ 仅写 1 次（$Nd$），$K$ 与 $V$ 各读 $T_r = \lceil N / B_r \rceil$ 次（$2 N^2 d / B_r$），总 HBM 搬运量为 $2Nd + 2N^2 d / B_r$。矩阵 $S$ 与 $P$ 从头到尾只在 SRAM 和寄存器中产生并立即消费，从未落盘到 HBM，峰值激活显存随之从 $O(N^2)$ 降至 $O(N)$。

下面用一段精简 PyTorch 代码给出 FlashAttention-2 风格的分块前向逻辑（含延迟归一化与全掩码行保护），可直接核对每一步状态更新：

```python title="flash_attention_v2_ref.py"
import math
import torch


def flash_attention_v2_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    block_q: int = 64,
    block_kv: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-head tiled Online Softmax forward with deferred rescaling."""
    n_q, d = q.shape
    n_k = k.shape[0]
    scale = 1.0 / math.sqrt(d)

    out = torch.empty((n_q, d), device=q.device, dtype=q.dtype)
    lse = torch.empty((n_q,), device=q.device, dtype=torch.float32)

    for i in range(0, n_q, block_q):
        q_tile = q[i : i + block_q].float()  # [Br, d], stays on-chip
        br = q_tile.shape[0]
        m_i = torch.full((br,), float("-inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((br,), device=q.device, dtype=torch.float32)
        o_acc = torch.zeros((br, d), device=q.device, dtype=torch.float32)

        for j in range(0, n_k, block_kv):
            k_tile = k[j : j + block_kv].float()  # [Bc, d]
            v_tile = v[j : j + block_kv].float()  # [Bc, d]

            s_ij = (q_tile @ k_tile.transpose(-2, -1)) * scale
            if attn_mask is not None:
                s_ij = s_ij + attn_mask[i : i + br, j : j + k_tile.shape[0]]

            m_tile = s_ij.max(dim=-1).values
            m_new = torch.maximum(m_i, m_tile)

            # Guard -inf - (-inf) when a row has seen only masked keys so far
            m_new_safe = torch.where(torch.isneginf(m_new), torch.zeros_like(m_new), m_new)
            alpha = torch.exp(m_i - m_new_safe)
            p_tilde = torch.exp(s_ij - m_new_safe.unsqueeze(-1))

            l_i = alpha * l_i + p_tilde.sum(dim=-1)
            o_acc = alpha.unsqueeze(-1) * o_acc + p_tilde @ v_tile
            m_i = m_new

        # Deferred rescaling: divide by l_i once at the end; guard zero-sum rows
        empty_row = (l_i == 0.0) | torch.isnan(l_i)
        inv_l = torch.where(empty_row, torch.zeros_like(l_i), 1.0 / l_i)
        out[i : i + br] = (o_acc * inv_l.unsqueeze(-1)).to(q.dtype)
        lse[i : i + br] = torch.where(
            empty_row,
            torch.full_like(m_i, float("inf")),
            m_i + torch.log(l_i.clamp_min(1e-38)),
        )

    return out, lse
```

### 3.2 反向传播：只存对数配分函数与重算换带宽

前向阶段不保存 $P \in \mathbb{R}^{N \times N}$，反向传播计算梯度时如何恢复注意力权重？

给定上游梯度 $dO \in \mathbb{R}^{N \times d}$，标准 Attention 反向公式为：

$$
dV = P^\top dO, \qquad dP = dO \, V^\top
$$

$$
D_i = \sum_{j=1}^{N} P_{ij} dP_{ij}, \qquad dS_{ij} = P_{ij} \left(dP_{ij} - D_i\right)
$$

$$
dQ = \tau \, dS \, K, \qquad dK = \tau \, dS^\top Q
$$

FlashAttention 利用两个代数化简，把反向传播所需的前向保存状态压缩到仅需 $O \in \mathbb{R}^{N \times d}$ 和每行 1 个标量 $L_i = m_i + \log \ell_i \in \mathbb{R}^{N}$（FlashAttention-1 曾分别保存 $m_i$ 和 $\ell_i$ 两个向量，FlashAttention-2 合并为单个 $L_i$）：

1. **一行恢复 $P_{ij}$**：由于 $P_{ij} = \frac{e^{S_{ij} - m_i}}{\ell_i} = \exp(S_{ij} - m_i - \log \ell_i) = \exp(S_{ij} - L_i)$，反向分块在 SRAM 中重算 $S_{ij} = \tau Q_i K_j^\top$ 后，直接减去存下来的标量 $L_i$ 再取指数即可恢复精确的 $P_{ij}$，无需重新做行最大值和分母归约。
2. **用 $O_i$ 提前消掉 $D_i$ 对 $P$ 的依赖**：展开 $D_i$ 可得

$$
D_i = \sum_{j=1}^{N} P_{ij} (dO_i^\top V_j) = dO_i^\top \left(\sum_{j=1}^{N} P_{ij} V_j\right) = dO_i^\top O_i = \operatorname{rowsum}(dO_i \odot O_i)
$$

反向 Kernel 启动前只需先扫一遍 $O$ 与 $dO$ 算出 $D \in \mathbb{R}^{N}$，块内计算 $dS_{ij}$ 时便不再依赖整行的 $P_{i, \cdot}$。

关于「重算明明多了 FLOPs，为什么反而更快」，直接对照计算与访存账本就能明白：标准 Attention 反向需要 4 次矩阵乘（$dV, dP, dQ, dK$），FlashAttention 反向因重算 $S_{ij} = \tau Q_i K_j^\top$ 变成 5 次矩阵乘，反向 FLOPs 增加约 25%（前反向合计 7 次矩阵乘对比 6 次，增幅约 17%）。但标准反向必须从 HBM 读出 $N \times N$ 的 $P$ 并读写中间的 $dP, dS$，而 FlashAttention 把这些 $O(N^2)$ 的 HBM 搬运全部消除。在 H100 等高算力芯片上，多算一次片上 Tensor Core 矩阵乘的耗时远小于把 $N \times N$ 矩阵搬过 HBM 的耗时，因此「多算换少搬」同时赢得了更低显存和更短墙钟时间。

### 3.3 从 FlashAttention-1 到 FlashAttention-3 的三代硬件瓶颈演进

FlashAttention-1 证明了 IO 感知分块的可行性，但在 A100 上的 FP16 Tensor Core 算力利用率仍只有约 25%–40%；将其直接搬到 Hopper H100 上，FlashAttention-2 也只能用到约 35% 的理论峰值。三代演进各自瞄准了不同层面的硬件瓶颈：

| 演进维度 | FlashAttention-1（2022，Ampere） | FlashAttention-2（2023，Ampere / Ada） | FlashAttention-3（2024，Hopper H100） |
| :--- | :--- | :--- | :--- |
| 目标硬件瓶颈 | 消除 $O(N^2)$ 中间矩阵的 HBM 读写 | 削减非 GEMM 标量指令、提升 SM 占用率与 Warp 并行效率 | 掩盖 HBM 搬运与 SFU Softmax 延迟，释放 Hopper 异步单元与 FP8 算力 |
| 循环嵌套顺序 | 外层 $K_j, V_j$，内层 $Q_i$（每次内循环均需读写 $O_i$ 至 HBM） | **外层 $Q_i$，内层 $K_j, V_j$**（$O_i$ 常驻片上，仅末尾写回 HBM 一次） | 延续外 $Q$ 内 $KV$，并在块间做 Ping-Pong 调度 |
| 重缩放与标量开销 | 每轮内循环都除以 $\ell_i^{(j)}$；前向保存 $(m_i, \ell_i)$ 两个向量 | **延迟归一化（Deferred Rescaling）**，仅末尾除一次 $\ell_i$；仅存单个 $L_i$ | 利用异步流水线将 Softmax 标量运算与 `WGMMA` 矩阵乘重叠 |
| 并行粒度与 Warp 切分 | 仅按 `(batch, heads)` 切分块；块内 **Split-K**（4 Warp 需写共享内存同步累加 $O_i$） | 增加按序列 $Q$ 块并行；块内改为 **Split-Q**（各 Warp 独立负责不相交 $Q$ 行，零共享内存写冲突） | **Warp Specialization**：Producer Warp 专职发起 TMA 异步加载，Consumer Warpgroup 专职执行 `WGMMA` 与 Softmax |
| Causal 掩码优化 | 遍历全部块，对上三角块仍做无效计算或条件判断 | 直接**跳过严格上三角纯掩码块**，下三角全有效块免掩码检查（省约一半算力与访存） | 延续块级跳过，并支持持久 Kernel（Persistent Kernel）均衡各 SM 负载 |
| 低精度与实测利用率 | A100 FP16 约 25%–40% 峰值 | A100 FP16 达 50%–73% 峰值；在 H100 上约 35% 峰值 | H100 FP16 达 ~75% 峰值（约 740 TFLOPS）；FP8 借块量化与**非相干处理（Incoherent Processing）**压低离群值误差 ~2.6×，逼近 1.2 PFLOPS |

FlashAttention-2 解决的核心矛盾是 A100 上的算力配比失衡：A100 的 FP16 Tensor Core 峰值达 $312\text{ TFLOPS}$，而 FP32 CUDA Core 标量算力仅 $19.5\text{ TFLOPS}$，相差 16 倍。每减少一次非矩阵乘的标量除法或共享内存同步，就能显著拉高整体吞吐。

到了 Hopper H100，硬件新增了异步多维拷贝引擎 **TMA（Tensor Memory Accelerator）** 与以 4 个 Warp（128 线程）为粒度的异步矩阵乘指令 **WGMMA**。FlashAttention-3 不再让同一组线程串行执行「加载 $K, V$ → 算 $Q K^\top$ → 算 Softmax → 算 $P V$」，而是通过 **Warp Specialization** 把线程块拆成生产者与消费者，同时在两个消费者 Warpgroup 之间做 Ping-Pong 错峰：当一组 Warpgroup 在执行 `WGMMA` 占用 Tensor Core 时，另一组同时在特殊功能单元（SFU）上计算 Softmax 的 `MUFU.EX2`，生产者则通过 TMA 把下一块 $K_{j+1}, V_{j+1}$ 预取进 SRAM。三套硬件流水线真正并行运转，才把 H100 的 FP16 利用率从 35% 拉到 75%。

---

## 4. 全 Mask 行的数值边界：0/0 触发 NaN 与框架行为差异

掌握分块机制后，工程实践里最常踩的隐蔽故障往往不在主干公式，而在边界输入：**某一行 Query 对应的所有 Key 都被 Mask 掉**。

![全 -inf 掩码行触发 NaN 的传播路径与上游算子安全护栏对比](./assets/attention-all-masked-nan-guard.svg)

### 4.1 全负无穷行如何引发前向 NaN 与反向权重毒化

假设第 $i$ 行所有 Key 位置都被加上了掩码值 $-\infty$，即整行分数为 $S_{i, \cdot} = [-\infty, -\infty, \dots, -\infty]$。追踪三种 Softmax 公式的浮点求值：

- **Naive Softmax**：每个分子 $e^{-\infty} = 0$，分母为 $0$，相除得到 `0.0 / 0.0 = NaN`。
- **Safe Softmax**：整行最大值 $m_i = \max_j S_{ij} = -\infty$；减去最大值时触发 IEEE-754 未定义减法 `(-inf) - (-inf) = NaN`，随后 $e^{\text{NaN}} = \text{NaN}$，整行概率全部变成 `NaN`。
- **无保护的 Online Softmax**：初始 $m_i = -\infty, \ell_i = 0$，扫描完所有全掩码块后，$m_i$ 仍为 $-\infty$、$\ell_i$ 仍为 $0$；无论是块间重缩放计算 $\exp((-\infty) - (-\infty))$，还是末尾执行 `0.0 / 0.0`，都会立刻产出 `NaN`。

前向出现单行 `NaN` 后，训练崩溃几乎不可逆。即便下游在计算交叉熵 Loss 时用 `valid_mask` 把这一行乘 `0` 屏蔽掉，IEEE-754 规定 `0.0 * NaN = NaN`，该行依然会污染整个 Batch 的 Loss。哪怕前向恰好跳过该行的 Loss，反向传播计算 $dV = P^\top dO$ 和 $dK = \tau dS^\top Q$ 时，矩阵乘法也会把单行 `NaN` 扩散到所有 Key/Value 列的梯度，再传回 $W_Q, W_K, W_V$ 权重矩阵。经过一次 AdamW 更新，权重与一阶、二阶动量（`exp_avg`、`exp_avg_sq`）同时被写坏为 `NaN`，后续所有步的输出全部报废，只能回退 Checkpoint。

生产代码中，全掩码行经常在以下四类场景里悄悄出现：

1. **左填充（Left Padding）叠加因果掩码**：Decoder 推理或 RL 采样批量拼接变长前缀时，左侧 Padding Token 的位置索引小于第一个有效 Token，若因果掩码与 Padding 掩码同时取交集，Padding 所在行对所有有效 Key 均不可见。
2. **滑动窗口（Sliding Window）越界**：窗口掩码与 Padding 或分块边界叠加时，部分查询位置的窗口内恰好没有任何有效 Key。
3. **变长打包（Sequence Packing）中的空切片或填充行**：某些样本在数据清洗或截断后有效长度为 0，整条序列的掩码全为无效。
4. **自定义稀疏 / 块掩码漏开对角线**：构造结构化注意力掩码时，把 Query 对自身的对角线位置也一并置为无效。

### 4.2 用有限大负数替代负无穷为什么仍有陷阱

工程中常见的「土法防御」是不用 `-inf`，改用有限大负数（例如 FP16 下填 `-1e4`，或 BF16 下填 `torch.finfo(torch.bfloat16).min` 约 $-3.39 \times 10^{38}$）来构造加性掩码。这种做法在 Safe Softmax 下会产生截然不同但同样危险的后果：

- 当某一行**部分**位置为有限正常值、其余位置为 $-10^4$ 时，行最大值 $m_i$ 取自有效位置，$e^{-10^4 - m_i}$ 下溢为 $0$，掩码看似正常生效。
- 当某一行**全部**位置都是 $-10^4$ 时，Safe Softmax 算出的行最大值 $m_i = -10^4$，减法结果变成 $(-10^4) - (-10^4) = 0$，于是每个位置都有 $e^0 = 1$！整行输出变成**均匀分布** $P_{ij} = 1 / N$。

如果是在没有减最大值的 Naive Softmax 下，$e^{-10^4}$ 会直接下溢为 $0$ 并退回 `0 / 0 = NaN`；但在实际框架普遍采用的 Safe Softmax 下，有限大负数不会报 `NaN`，而是把本该完全屏蔽的行静默变成对所有 Padding/未来 Token 的等权平均，把脏特征读入隐状态，同时向被掩码的 Key/Value 传回错误梯度。此外，如果在 FP16 中误填 `-1e9`，该数值本身已超出 FP16 上界 `65504`，写入张量时就会被截断成 `-inf`，重新触发 `NaN`。

### 4.3 上游源码核验：F.softmax、PyTorch SDPA 与 FlashAttention 的行为差异

不同底层算子对全 `-inf` 行的处理并不统一。同一个模型，只要更换掩码形态（例如从 `is_causal=True` 改为显式传入浮点 `attn_mask`）或切换 GPU 架构，PyTorch SDPA 的后端调度就会发生变化，原本被某后端兜住的 Bug 可能立刻变成 `NaN` 崩溃。

结合上游主干源码，各路径在全 `-inf` 行上的精确行为对照如下：

| 算子 / 后端路径 | 源码位置（已核验） | 全 `-inf` 行前向行为 | 全 `-inf` 行反向行为 | 有限大负数（如 `-1e4`）行为 |
| :--- | :--- | :--- | :--- | :--- |
| 手写 `F.softmax(S, dim=-1)` | 标准 Safe Softmax | 输出 `NaN` | 梯度 `NaN` 并毒化权重 | **均匀泄漏 `1/N`** |
| PyTorch SDPA `MATH` | `attention.cpp:770,1022`；`derivatives.yaml:2972` | 调用 `at::_safe_softmax`，对 `all(isneginf)` 行经 `where_out` 置 `0.0` | `_softmax_backward_data` 复用已归零的 `result`，梯度为 `0.0` | `isneginf` 为假，**仍泄漏 `1/N`** |
| PyTorch SDPA `MEM_EFFICIENT`（CUTLASS） | `mem_eff_attention/kernel_forward.h:1185-1195,1273-1288` | 块内 `mi == -inf` 时临时置 `mi = 0` 防 `exp2f(-inf - (-inf))`；收尾将全掩码行 `s_prime = 1, mi = 0`，输出 `0` 且 `lse = 0` | $S_{ij} = -\infty$ 减 `lse = 0` 仍得 $-\infty \implies P_{ij} = 0$，梯度安全（前提是掩码位 $K, V$ 不含 `NaN`） | **均匀泄漏 `1/N`** |
| `Dao-AILab/flash-attention` FA2 | `csrc/flash_attn/src/softmax.h:76,156,178-181`；`flash_bwd_kernel.h:411-416,536` | 块内 `max == -INFINITY` 替换 `0.f`；末尾检测 `sum == 0.f \|\| sum != sum`，保持输出 `0`，写 `lse = Split ? -INFINITY : INFINITY` | 非 Split 路径 `lse = +INFINITY`，重算 $P_{ij} = \exp(S_{ij} - (+\infty)) = 0$，前反向均无 `NaN` | 仅支持内置掩码语义，外部传有限大负数不触发 `-inf` 保护 |
| `Dao-AILab/flash-attention` FA3 | `hopper/softmax.h:78,118,144,151` | 块内相同 `-INFINITY` 保护；`finalize` 中 `sum == 0.f \|\| sum != sum` 直接置 `inv_sum = 0.f` 强制清零输出 | 配合 `finalize` 保护与反向重算护栏清零 | 同上 |

这里有两处非常关键的源码细节值得看透：

1. **为什么 FlashAttention-2 在 `normalize_softmax_lse` 里把非 Split 路径的 `lse` 设为 `+INFINITY`，而 Split 路径设为 `-INFINITY`？**
   在 `csrc/flash_attn/src/softmax.h:178-180` 中：
   ```cpp title="Dao-AILab/flash-attention/csrc/flash_attn/src/softmax.h"
   float sum = row_sum(mi);
   float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
   lse(mi) = (sum == 0.f || sum != sum)
       ? (Split ? -INFINITY : INFINITY)
       : row_max(mi) * softmax_scale + __logf(sum);
   ```
   - `sum != sum` 利用 IEEE-754 中 `NaN` 不等于自身的特性，同时捕获零和与异常 `NaN`。
   - **非 Split 路径（常规训练反向）**要执行 $P_{ij} = \exp(S_{ij} - L_i)$（见 `flash_bwd_kernel.h:536`）。如果把全掩码行或越界行的 $L_i$ 设为 $+\infty$，那么无论重算出的 $S_{ij}$ 是有限值还是 $-\infty$，都有 $S_{ij} - (+\infty) = -\infty$，取指数后严格得到 $P_{ij} = 0$；如果错误地设成 $-\infty$，一旦 $S_{ij} = -\infty$ 就会立刻触发 `(-inf) - (-inf) = NaN`。
   - **Split 路径（FlashDecoding 多块切分 KV）**后续还要跨切分块做 `logaddexp` 归约合并局部 LSE，此时 $-\infty$ 才是 `logaddexp(-inf, x) = x` 的加法幺元，保证空切分块不干扰非空切分块的结果。

2. **PyTorch SDPA 的后端分流陷阱**：
   在 PyTorch 的 `F.scaled_dot_product_attention` 中，传入显式浮点或布尔 `attn_mask` 时，`FLASH_ATTENTION` 后端会被自动禁用并回落到 `MEM_EFFICIENT` 或 `MATH`。如果上层代码为了兼容旧版本 PyTorch 或自研算子，把原本的布尔/负无穷掩码替换成了 `-1e4`，那么连 `MATH` 后端里 `at::_safe_softmax` 的 `isneginf()` 检测也会一起失效。

### 4.4 工程防御清单与安全包装写法

在训练框架和推理引擎中处理自定义注意力掩码时，建议按以下三条规则落地，而不是事后用 `torch.nan_to_num` 兜底：

1. **不要在训练期依赖 `torch.nan_to_num(out, nan=0.0)` 事后补救**：如果 `softmax` 的前向输出已经是 `NaN`，PyTorch 自动微分在反向穿过 `nan_to_num` 与 `softmax` 节点时，上游梯度链里仍会出现 `0 * NaN = NaN`。
2. **前向置哨兵 + 输出归零**：在进入 Attention 之前检测全掩码行，仅对这些行临时放开一个哨兵位置（如第 0 个 Key，保持该行 Softmax 良定义且梯度有限），算出输出后再用 `torch.where` 将全掩码行的输出显式置 `0.0`。因为输入 `torch.where` 的两个分支都是有限值，反向传给全掩码行的梯度也严格为 `0.0`，既无 `NaN` 也没有均匀权重泄漏。
3. **保证被掩码区域的 `K` / `V` 不含脏 `NaN`**：在 `MEM_EFFICIENT` 或手动 `P @ V` 路径下，即便某列权重 $P_{ij} = 0$，只要对应 $V_j$ 中残留未初始化的 `NaN`，`0.0 * NaN` 依然会把整行输出染坏。

```python title="safe_masked_sdpa.py"
import torch
import torch.nn.functional as F


def safe_masked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    keep_mask: torch.Tensor,
) -> torch.Tensor:
    """Backend-agnostic SDPA wrapper safe against all-masked query rows.

    Args:
        q: [B, H, L_q, D]
        k: [B, H, L_k, D]
        v: [B, H, L_k, D]
        keep_mask: bool tensor broadcastable to [B, H, L_q, L_k], True = visible.
    """
    all_masked = ~keep_mask.any(dim=-1, keepdim=True)  # [..., L_q, 1]
    if not all_masked.any():
        return F.scaled_dot_product_attention(q, k, v, attn_mask=keep_mask)

    # Unmask key index 0 for all-masked rows so softmax stays finite in fwd & bwd
    safe_mask = keep_mask.clone()
    safe_mask[..., 0:1] = safe_mask[..., 0:1] | all_masked

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask)
    # Both branches are finite -> backward receives exact 0.0 gradient on masked rows
    return torch.where(all_masked, torch.zeros_like(out), out)
```

> [!TIP] 何时可以省掉额外掩码检查
> 如果业务场景严格使用标准右对齐因果掩码（`is_causal=True` 且 $N_q \le N_k$，每个 Query 至少可见自身），或采用 Varlen 打包且保证每条样本长度 $\ge 1$，则不存在全掩码行，直接走原生 FlashAttention 路径即可，无需额外分配 `safe_mask`。一旦引入左填充、滑动窗口或任意稀疏拓扑，就应在掩码构造层加入上述保护。

---

## 5. 延伸阅读

Online Softmax 与分块 SRAM 复用是现代长上下文注意力算子的公共底座，不同架构与并行系统在此之上进一步扩展了访存与通信边界：

- **推理 Decode 阶段的 KV 带宽压缩**：FlashAttention 解决了训练和 Prefill 阶段的 $O(N^2)$ 中间矩阵访存，而自回归 Decode 阶段（$N_q = 1$）的瓶颈落在反复读取历史 KV Cache，详见 [DeepSeek MLA 推理机制拆解：低秩 KV 压缩、解耦 RoPE 与矩阵吸收](/post/deepseek-mla-kv-compression-weight-absorption)。
- **动态稀疏注意力与硬件共享访存**：结合 MLA 吸收态把 Top-$k$ 离散采样压回高复用 SRAM 访存的算子设计，详见 [DeepSeek Sparse Attention 拆解：为什么动态稀疏注意力必须落在 MLA 的 MQA 模式下](/post/deepseek-sparse-attention-mla-kernel)。
- **线性注意力的分块矩阵化**：如果去掉 Softmax、改用逐通道遗忘门控维护固定尺寸状态，如何通过 Chunkwise 并行与 WY/UT 变换把递推拉回 Tensor Core GEMM，详见 [KDA 为什么能跑得像 GDN 一样快：逐通道门控、DPLR 特化与分块并行算子拆解](/post/kda-chunkwise-hardware-efficiency)。
- **跨卡超长上下文序列并行**：当单卡显存即便开启 FlashAttention 仍装不下百万级序列激活时，Ulysses 与 Ring Attention 如何把单卡分块算子扩展到多卡集群，详见 [集合通信的反向传播推导与 DeepSpeed-Ulysses 序列并行](/post/collective-comm-autograd-and-ulysses)。

---

## 参考文献

1. Maxim Milakov, Natalia Gimelshein. **[Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)**. arXiv:1805.02867, 2018. — 首次提出合并最大值与分母扫描的 Online Softmax 递推公式，将全局遍历从 3 遍降至 2 遍并给出独立与融合 Top-K 加速基准。
2. Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. **[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)**. NeurIPS 2022 / arXiv:2205.14135, 2022. — 提出基于 HBM/SRAM 分块、Online Softmax 与反向重算的精确 IO 感知注意力算法及 $\Theta(N^2 d^2 / M)$ 访存复杂度证明。
3. Tri Dao. **[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)**. ICLR 2024 / arXiv:2307.08691, 2023. — 引入外 $Q$ 内 $KV$ 循环重排、延迟归一化、单标量 $L_i$ 存储、Split-Q Warp 切分与 Causal 块跳过优化。
4. Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. **[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)**. NeurIPS 2024 / arXiv:2407.08608, 2024. — 面向 Hopper 架构引入 TMA 与 WGMMA 异步流水线、Warp Specialization、Ping-Pong 调度及 FP8 非相干处理。
5. Dao-AILab. **[flash-attention: `csrc/flash_attn/src/softmax.h`, `flash_bwd_kernel.h` & `hopper/softmax.h`](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223/csrc/flash_attn/src/softmax.h)**. GitHub (commit `0d037635`), 2026-12-18. — 核验 FA2/FA3 块内 `-INFINITY` 替换、`sum == 0.f || sum != sum` 护栏、`Split ? -INFINITY : INFINITY` 语义及反向 `exp2` 重算逻辑。
6. PyTorch Team. **[pytorch: `aten/src/ATen/native/transformers/attention.cpp`, `derivatives.yaml` & `cuda/mem_eff_attention/kernel_forward.h`](https://github.com/pytorch/pytorch/blob/010e007f6112/aten/src/ATen/native/transformers/attention.cpp)**. GitHub (commit `010e007f`), 2026-12-21. — 核验 SDPA `MATH` 后端的 `at::_safe_softmax` 归零与反向规则，以及 `MEM_EFFICIENT` 后端在全掩码行上的 `mi`/`s_prime`/`lse` 防护实现。
