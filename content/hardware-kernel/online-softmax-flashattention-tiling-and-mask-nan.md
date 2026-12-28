---
title: "从 Safe Softmax、Online Softmax 到 FlashAttention：分块重排与全 Mask NaN 边界"
subtitle: "从 GPU 访存直觉与小算例手算起步，逐步推导 Online Softmax、FlashAttention-1/2/3 分块与反向重算，并核验全 -inf 掩码行的 NaN 防护"
date: "2026-12-21"
updated: "2026-12-21"
category: "hardware-kernel"
keywords: ["FlashAttention", "Online Softmax", "显存优化", "CUDA", "数值稳定性"]
summary: "标准 Attention 在长序列下受制于 Softmax 的跨行全局归一化，被迫将 O(N²) 中间矩阵反复落回 HBM。本文从 GPU 访存直觉和具体数字手算出发，循序推导 Safe Softmax、Online Softmax 与 FlashAttention-1/2/3 分块重算机制，并对照上游源码核验全 -inf 掩码行的 NaN 边界与安全封装。"
featured: false
---

普通矩阵乘法（GEMM）在 GPU 上可以轻松把算力吃满，把矩阵乘换成标准 Attention 后，速度却会在长序列下明显掉下来。两者之间只多了一个行维 Softmax，但它把原本可以分块完成的计算拆成了多轮显存往返，迫使算子把 $N \times N$ 的中间分数矩阵和概率矩阵反复写回全局显存（HBM）。

解决这一瓶颈的算法主线非常清晰：先用 **Safe Softmax** 解决指数溢出，再用 **Online Softmax** 把「求最大值」和「求分母」合并成单遍递推，最后用 **FlashAttention** 把这套在线重缩放直接嵌进矩阵分块循环，让中间结果留在高速片上存储（SRAM）中就地消费。本文先从硬件直觉和 3~4 个数字的手算算例讲起，再推导出完整的矩阵分块算法、反向重算与三代演进，最后对照上游源码拆解工程里高频踩坑的全 Mask 行 `NaN` 边界。

> [!NOTE] 本文符号约定与源码核验基线
> 全文按单注意力头展开，序列长度为 $N$（非对称场景记为 $N_q, N_k$），头维度为 $d$，输入张量为 $Q, K, V \in \mathbb{R}^{N \times d}$，缩放系数 $\tau = 1/\sqrt{d}$。注意力分数矩阵为 $S = \tau Q K^\top \in \mathbb{R}^{N \times N}$，概率矩阵为 $P = \operatorname{softmax}(S) \in \mathbb{R}^{N \times N}$，输出矩阵为 $O = P V \in \mathbb{R}^{N \times d}$。
>
> 文中引用的内核护栏与框架行为均核验自上游主干快照：[`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention)（`csrc/flash_attn/src/softmax.h`、`csrc/flash_attn/src/flash_bwd_kernel.h`、`hopper/softmax.h`，commit `0d037635`，2026-12-18）与 [`pytorch/pytorch`](https://github.com/pytorch/pytorch)（`aten/src/ATen/native/transformers/attention.cpp`、`tools/autograd/derivatives.yaml`、`aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h`，commit `010e007f`，2026-12-21）。

---

## 1. 为什么 Attention 卡在显存搬运，而矩阵乘不会

### 1.1 先建立硬件直觉：算得极快，搬得很慢

理解 FlashAttention 之前，只需记住 GPU 硬件的一条基本事实：**计算速度和显存搬运速度不在一个量级上**。

可以把 GPU 拆成两个区域来理解：

- **片上工作台（SRAM / Shared Memory + Registers）**：紧贴计算核心，读写带宽极高（几十 TB/s），但容量很小，整张卡只有几十 MB。
- **片外大仓库（HBM 全局显存）**：能装下几十 GB 的模型权重与输入张量，但进出带宽比片上低一个数量级（2–3 TB/s）。

计算核心每秒能做几百次乘加运算，但如果每次算完几步就把中间结果搬回 HBM 仓库、下一步再搬回来，计算核心绝大部分时间都在空等数据。对照两代常见训练卡的规格就能看到这一落差：

| 存储层级 | 物理位置与共享范围 | A100 SXM4 (80 GB) | H100 SXM5 (80 GB) | 管理方式 |
| :--- | :--- | :--- | :--- | :--- |
| 寄存器（Registers） | SM 内部，线程私有 | 256 KB / SM（共 27 MB） | 256 KB / SM（共 33 MB） | 编译器分配 |
| 共享内存（Shared Memory / SRAM） | SM 内部，线程块共享 | 192 KB / SM（108 SM ≈ 20 MB，约 19 TB/s） | 256 KB / SM（132 SM ≈ 33 MB，最高 228 KB 可配，约 33 TB/s） | 程序员显式控制 |
| L2 Cache | 整卡共享片上缓存 | 40 MB | 50 MB | 硬件自动管理 |
| 全局显存（HBM） | 片外堆叠显存，全卡共享 | 80 GB HBM2e，2.04 TB/s（40 GB 版为 1.56 TB/s） | 80 GB HBM3，3.35 TB/s | Kernel 显式读写 |
| 主机内存（Host DRAM） | CPU 侧主存 | 数百 GB 至 TB 级，经 PCIe/NVLink 互连 | 数百 GB 至 TB 级，经 PCIe/NVLink 互连 | 显式主机/设备拷贝 |

衡量一个算子究竟是「卡搬运」还是「卡计算」，常用的指标叫**算术强度（Arithmetic Intensity）**：

$$
\text{算术强度} = \frac{\text{浮点运算次数（FLOPs）}}{\text{HBM 访存字节数（Bytes）}}
$$

硬件的峰值算力除以 HBM 带宽，决定了 Roofline 模型的拐点：

- **A100 SXM4 (80 GB)**：FP16/BF16 稠密 Tensor Core 峰值 $312\text{ TFLOPS}$，HBM2e 带宽 $2.04\text{ TB/s}$，拐点约 $153\text{ FLOPs/Byte}$（40 GB 版带宽 $1.56\text{ TB/s}$，拐点约 $201\text{ FLOPs/Byte}$）。
- **H100 SXM5 (80 GB)**：FP16/BF16 稠密 Tensor Core 峰值 $989\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$，拐点升至约 $295\text{ FLOPs/Byte}$。

算术强度低于拐点时，算子处于**访存受限（Memory-Bound）**区间，增加再多算力也无法提速；高于拐点时，算子进入**计算受限（Compute-Bound）**区间，Tensor Core 才能接近满载运行。在 H100 上，每从 HBM 搬进 1 字节数据，片上必须做接近 300 次浮点运算，算力才不会闲置。

### 1.2 算一笔显存账：为什么加了 Softmax 就卡住了

普通矩阵乘法 $C = A B$（$A \in \mathbb{R}^{M \times K}, B \in \mathbb{R}^{K \times N}$）具备严格可加性。每个输出块 $C_{ij}$ 都能拆成沿归约维 $K$ 的分段累加和：

$$
C_{ij} = \sum_{k} A_{ik} B_{kj}
$$

线程块把 $128 \times 128$ 的小块 $A_{ik}$ 与 $B_{kj}$ 搬进 SRAM 后，每个元素会被复用 $128$ 次乘加。单块读取 $2 \times 128^2 \times 2\text{ Bytes} = 64\text{ KiB}$（FP16），完成 $2 \times 128^3 \approx 419\text{ 万次}$ 浮点运算，单块算术强度就达到 $64\text{ FLOPs/Byte}$，结合更大分块和寄存器复用能轻松跨过拐点。如果把 Attention 中的 Softmax 拿掉、只算 $(Q K^\top) V$，同样可以按块累加，不需要把 $N \times N$ 中间结果写回 HBM。

加入行维 Softmax 后，情况发生变化。按常规公式，要算出第 $i$ 行第 $j$ 列的概率 $P_{ij}$，必须先看完整行的全部 $N$ 个分数 $S_{i, 1 \dots N}$，求出整行最大值和指数和分母后才能做除法。标准 PyTorch / CUDA 实现因此把 Attention 拆成三个独立 Kernel，并在 HBM 中物化（Materialize）两张 $N \times N$ 中间矩阵：

1. **算分数矩阵**：从 HBM 读取 $Q, K$（$2Nd$），计算 $S = \tau Q K^\top$ 并写回 HBM（$N^2$）。
2. **算行维 Softmax**：从 HBM 读取 $S$（块内融合时读 $N^2$；超长序列放不进片上时，Safe Softmax 需读 $3N^2$），算出概率矩阵 $P$ 并写回 HBM（$N^2$）。Softmax 对每个元素只做几次标量运算，算术强度不足 $2\text{ FLOPs/Byte}$，完全卡在 HBM 带宽上。
3. **算加权输出**：从 HBM 读取 $P, V$（$N^2 + Nd$），计算 $O = P V$ 并写回 HBM（$Nd$）。

代一组常见大模型参数算一笔具体账：取序列长度 $N = 8192$、头维度 $d = 128$、$32$ 个注意力头、FP16/BF16 精度（每元素 2 字节）：

- 单头一张 $Q, K, V$ 或 $O$ 矩阵：$N d = 1{,}048{,}576$ 个元素，占用 **$2\text{ MiB}$**。
- 单头一张 $S$ 或 $P$ 矩阵：$N^2 = 67{,}108{,}864$ 个元素，占用 **$128\text{ MiB}$**，是 $Q$ 矩阵的 **$64$ 倍**。
- 32 个头叠加后，单层仅存放 $S$ 和 $P$ 就占去 **$8\text{ GiB}$** 显存。
- 即使 Softmax 核已做片上融合、只读一遍 $S$，单头前向 HBM 访问总量仍达 $4Nd + 4N^2 = 520\text{ MiB}$；32 个头合计搬运 **$16.25\text{ GiB}$**，其中 **$16\text{ GiB}$** 全花在读写 $S$ 和 $P$ 上（若 Softmax 未融合、按三遍扫描实现，单层搬运量会升至 **$24.25\text{ GiB}$**）。

当序列拉长到 $32\text{K}$ 或 $128\text{K}$ 时，$N^2$ 项按平方增长，HBM 容量和带宽都会迅速耗尽。想把 $S$ 和 $P$ 留在片上 SRAM 直接消化，必须先解开 Softmax 对整行全局统计量的强依赖。

---

## 2. 用具体数字走一遍：Naive、Safe 与 Online Softmax

### 2.1 Naive Softmax 为什么会溢出，Safe Softmax 怎么补救

给定长度为 $N$ 的输入分数向量 $\mathbf{x} = (x_1, \dots, x_N)$，原始定义（Naive Softmax）为：

$$
y_j = \frac{e^{x_j}}{\sum_{k=1}^{N} e^{x_k}}
$$

直接按原始公式计算在半精度下极易上溢。看一个只有 3 个数的例子：设 $\mathbf{x} = [100, 102, 101]$。

- FP16 能表示的最大有限正数只有 $65{,}504$，只要 $x_j > \ln(65504) \approx 11.09$，$e^{x_j}$ 就会溢出成 `inf`。
- 对 $\mathbf{x} = [100, 102, 101]$，甚至 $e^{100} \approx 2.69 \times 10^{43}$ 连 FP32 上限（约 $3.40 \times 10^{38}$）都会一并冲爆。三个指数全变成 `inf`，相除触发 `inf / inf = NaN`。
- 即便换成动态范围更大的 BF16（上限约 $3.39 \times 10^{38}$），只要输入超过 $\ln(3.39 \times 10^{38}) \approx 88.7$ 同样上溢。

**Safe Softmax** 利用指数函数的平移不变性解决这一问题：先找出整行最大值 $m = \max_{1 \le k \le N} x_k$，再把所有元素减去 $m$：

$$
y_j = \frac{e^{x_j - m}}{\sum_{k=1}^{N} e^{x_k - m}}
$$

这一步等价于分子分母同乘常数 $e^{-m}$，数学结果保持不变。回到刚才的例子 $\mathbf{x} = [100, 102, 101]$：

1. 求最大值：$m = \max(100, 102, 101) = 102$。
2. 全体减 $102$：得到 $[-2, 0, -1]$，每个指数幂次都不超过 $0$。
3. 求指数与分母：$e^{-2} \approx 0.1353$、$e^{0} = 1.0000$、$e^{-1} \approx 0.3679$，分母 $\ell \approx 1.5032$。
4. 归一化输出：$[0.0900, 0.6652, 0.2447]$。

减去 $m$ 后，所有指数值都落在 $(0, 1]$ 区间内，彻底杜绝上溢；只要输入里至少有一个有限数，最大值处必有 $e^0 = 1$，分母下界为 $1$，也避免了所有元素一起下溢为 $0$。

Safe Softmax 的代价是多出一遍全局扫描。当向量长度 $N$ 超过片上容量时，算法必须访问全局显存三遍：

1. **第 1 遍读**：扫完 $x_1 \dots x_N$，求出全局最大值 $m$。
2. **第 2 遍读**：再扫一遍 $x_1 \dots x_N$，累加分母 $\ell = \sum_{k=1}^{N} e^{x_k - m}$。
3. **第 3 遍读 + 写**：第三次读取 $x_1 \dots x_N$，算出 $y_j = e^{x_j - m} / \ell$ 并写回显存。

每个元素经历 3 次全局读和 1 次全局写（共 4 次显存访问），访存开销很高。

### 2.2 Online Softmax：没看完所有数，怎么边扫边算分母

初学者看到这里通常会冒出一个直觉疑问：**既然每个指数都要减去整行最大值 $m$，没看完最后一个数之前，我怎么知道最大值是谁？**

Milakov 与 Gimelshein 在 2018 年提出的 **Online Softmax**（`arXiv:1805.02867`）给出了一个很直接的解法：**先按目前见过的最大值暂算一版旧分母；如果后面遇到更大的新最大值，就把旧分母统一乘上一个缩小系数 $e^{m_{\text{旧}} - m_{\text{新}}}$，直接换算到新基准上，不用回头重读前面的元素。**

为什么乘一次 $e^{m_{\text{旧}} - m_{\text{新}}}$ 就够了？因为旧分母里的每一项都是 $e^{x_k - m_{\text{旧}}}$，整体乘上 $e^{m_{\text{旧}} - m_{\text{新}}}$ 后，指数相加恰好把 $m_{\text{旧}}$ 抵消掉：

$$
e^{x_k - m_{\text{旧}}} \cdot e^{m_{\text{旧}} - m_{\text{新}}} = e^{x_k - m_{\text{新}}}
$$

我们用 4 个具体数字 $\mathbf{x} = [1.0, 3.0, 2.0, 4.0]$ 完整手算一遍。初始化 $m_0 = -\infty, \ell_0 = 0$，逐步追踪每一步的状态变化：

| 步骤 $j$ | 读入 $x_j$ | 最大值变化 $m_{\text{旧}} \to m_{\text{新}}$ | 修正系数 $\alpha = e^{m_{\text{旧}} - m_{\text{新}}}$ | 新元素项 $e^{x_j - m_{\text{新}}}$ | 更新后分母 $\ell_j = \ell_{j-1}\cdot\alpha + e^{x_j - m_{\text{新}}}$ |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | $1.0$ | $-\infty \to 1.0$ | $0$（首步基准） | $e^{1.0-1.0} = 1.0000$ | $\ell_1 = 1.0000$ |
| 2 | $3.0$ | $1.0 \to 3.0$（更新） | $e^{1.0-3.0} = e^{-2} \approx 0.1353$ | $e^{3.0-3.0} = 1.0000$ | $\ell_2 = 1.0000 \times 0.1353 + 1.0000 = 1.1353$ |
| 3 | $2.0$ | $3.0 \to 3.0$（不变） | $e^{3.0-3.0} = 1.0000$ | $e^{2.0-3.0} = e^{-1} \approx 0.3679$ | $\ell_3 = 1.1353 \times 1.0000 + 0.3679 = 1.5032$ |
| 4 | $4.0$ | $3.0 \to 4.0$（更新） | $e^{3.0-4.0} = e^{-1} \approx 0.3679$ | $e^{4.0-4.0} = 1.0000$ | $\ell_4 = 1.5032 \times 0.3679 + 1.0000 = 1.5530$ |

核对一下标准 Safe Softmax 的结果：整行最大值 $m = 4.0$，直接算分母为

$$
\ell = e^{1.0-4.0} + e^{3.0-4.0} + e^{2.0-4.0} + e^{4.0-4.0} = e^{-3} + e^{-1} + e^{-2} + e^{0} \approx 0.0498 + 0.3679 + 0.1353 + 1.0000 = 1.5530
$$

两者完全相等。把这个过程写成一般递推式：在遍历 $j = 1, \dots, N$ 时只维护两个标量 $m_j$ 和 $\ell_j$（初始化 $m_0 = -\infty, \ell_0 = 0$）：

$$
m_j = \max(m_{j-1},\, x_j)
$$

$$
\ell_j = \ell_{j-1} \cdot e^{m_{j-1} - m_j} + e^{x_j - m_j}
$$

用数学归纳法可以严格证明它与 Safe Softmax 等价：

- **基础情况（$j = 1$）**：$m_1 = x_1$，$\ell_1 = 1 = \sum_{k=1}^{1} e^{x_k - m_1}$（代码中首步直接置 $\ell_1 = 1$，避免计算 $0 \cdot e^{-\infty}$）。
- **归纳递推**：假设前 $j-1$ 步满足 $\ell_{j-1} = \sum_{k=1}^{j-1} e^{x_k - m_{j-1}}$，代入第 $j$ 步更新式：

$$
\ell_j = \left(\sum_{k=1}^{j-1} e^{x_k - m_{j-1}}\right) e^{m_{j-1} - m_j} + e^{x_j - m_j} = \sum_{k=1}^{j-1} e^{x_k - m_j} + e^{x_j - m_j} = \sum_{k=1}^{j} e^{x_k - m_j}
$$

全过程中因为 $m_j \ge m_{j-1}$ 且 $m_j \ge x_j$，两个指数的幂次都不大于 $0$，与 Safe Softmax 一样绝不会上溢。

更进一步，这条递推规则天然满足**结合律（Associativity）**。把一行数据切成两段，各自算出局部统计量 $(m^{(1)}, \ell^{(1)})$ 和 $(m^{(2)}, \ell^{(2)})$，合并两段的方式完全对称：

$$
m = \max\!\left(m^{(1)},\, m^{(2)}\right), \qquad \ell = \ell^{(1)} e^{m^{(1)} - m} + \ell^{(2)} e^{m^{(2)} - m}
$$

这一性质让 GPU 里的多线程可以分别处理不同区间再做归约，也为后面把 Softmax 推广到矩阵分块铺平了道路。

下表汇总三种 Softmax 的访存账本：

| 算法 | 数值防溢出 | 输入遍历次数 | 每元素全局访存（读 + 写） | 硬件与工程收益 |
| :--- | :--- | :---: | :---: | :--- |
| Naive Softmax | 否（FP16 下 $x > 11.09$ 上溢） | 2 遍 | 3 次（2 读 1 写） | 无法用于大模型训练与推理 |
| Safe Softmax | 是（减去全局最大值 $m$） | 3 遍 | 4 次（3 读 1 写） | 数值安全，但长向量下访存冗余高 |
| Online Softmax | 是（维护单调递增的 $m_j$） | 2 遍 | 3 次（2 读 1 写） | 独立 Softmax 提速约 1.3×，与 Top-K 融合最高提速约 5×（`arXiv:1805.02867`）；打破跨块串行依赖 |

单独执行 Softmax 时，Online Softmax 仍然需要第二遍读取输入来写出概率向量 $y_j$。但 Attention 并不需要把概率矩阵 $P$ 存下来，最终要的只是加权和 $O = P V$。只要把 $V$ 的加权累加也放进同一个重缩放循环里，第二遍全局遍历就会彻底消失。

---

## 3. 把 Online Softmax 嵌入分块 Attention：FlashAttention 推导与演进

### 3.1 先看超小例子：1 行 Query 面对 2 个 KV 块

在直接面对一堆矩阵上下标之前，我们先用刚才那组完全相同的分数，算完一个「1 行 Query + 2 个 KV 块」的超小例子。为方便心算，设每个 Value 只是 1 维标量（$d = 1$；实际 $d = 128$ 时，每个维度执行完全相同的标量乘加）：

- **块 1（前两个 Token）**：分数 $s^{(1)} = [1.0, 3.0]$，对应值 $v^{(1)} = [2, 1]$。
- **块 2（后两个 Token）**：分数 $s^{(2)} = [2.0, 4.0]$，对应值 $v^{(2)} = [3, 4]$。

![FlashAttention 单行 Query 面对两块 KV 的分块重缩放手算图解](./assets/flashattention-two-block-walkthrough.svg)

按上图的三个步骤一步步走：

1. **Step 1（处理块 1，建立初始基准）**：
   - 块 1 局部最大值 $m^{(1)} = \max(1.0, 3.0) = 3.0$。
   - 算出以 $3.0$ 为基准的未归一化权重 $\tilde{P}^{(1)} = [e^{1.0-3.0}, e^{3.0-3.0}] = [e^{-2}, 1] \approx [0.1353, 1.0000]$。
   - 局部累加分母：$\ell^{(1)} = e^{-2} + 1 \approx 1.1353$。
   - 局部**未除分母的加权和**：$\tilde{O}^{(1)} = e^{-2}\cdot 2 + 1\cdot 1 \approx 1.2707$。
   - 注意这里**先不除以 $\ell^{(1)}$**，直接把 $(m^{(1)}, \ell^{(1)}, \tilde{O}^{(1)})$ 留在片上 SRAM。

2. **Step 2（处理块 2，发现新最大值并同步重缩放）**：
   - 块 2 局部最大值是 $4.0$，更新全局最大值 $m^{(2)} = \max(3.0, 4.0) = 4.0$。
   - 基准从 $3.0$ 抬高到 $4.0$，计算缩小系数：
     $$
     \alpha = e^{3.0 - 4.0} = e^{-1} \approx 0.3679
     $$
   - 块 2 自己以新基准 $4.0$ 算局部权重 $\tilde{P}^{(2)} = [e^{2.0-4.0}, e^{4.0-4.0}] = [e^{-2}, 1] \approx [0.1353, 1.0000]$，得到块 2 局部和 $1.1353$，以及块 2 加权贡献 $\tilde{P}^{(2)} v^{(2)} = e^{-2}\cdot 3 + 1\cdot 4 \approx 4.4060$。
   - **关键一步**：把旧分母 $\ell^{(1)}$ 和旧未归一化输出 $\tilde{O}^{(1)}$ **同时乘上 $\alpha$**，换算到新基准 $4.0$ 下，再直接加上块 2 的贡献：
     $$
     \ell^{(2)} = \alpha \ell^{(1)} + 1.1353 \approx 0.3679 \times 1.1353 + 1.1353 = 0.4177 + 1.1353 = 1.5530
     $$
     $$
     \tilde{O}^{(2)} = \alpha \tilde{O}^{(1)} + 4.4060 \approx 0.3679 \times 1.2707 + 4.4060 = 0.4675 + 4.4060 = 4.8735
     $$
   - 全程没有回头重读块 1 的分数或 Value，却把块 1 的两项权重精确换算成了 $e^{-3}$ 和 $e^{-1}$。

3. **Step 3（循环末尾一次性除分母）**：
   - 全部 KV 块扫完后，只在最后做一次除法：
     $$
     O = \frac{\tilde{O}^{(2)}}{\ell^{(2)}} \approx \frac{4.8735}{1.5530} \approx 3.1381
     $$
   - 同时顺手记下一个标量对数配分函数（Log-Sum-Exp，简称 LSE）留给反向传播：
     $$
     L = m^{(2)} + \ln \ell^{(2)} \approx 4.0 + \ln(1.5530) \approx 4.4402
     $$

拿全序列 Safe Softmax 核对一遍：4 个分数 $[1.0, 3.0, 2.0, 4.0]$ 的完整概率是 $[0.0321, 0.2369, 0.0871, 0.6439]$，与 $[2, 1, 3, 4]$ 做点积得到 $0.0321\times 2 + 0.2369\times 1 + 0.0871\times 3 + 0.6439\times 4 \approx 3.1381$，与分块结果完全一致。

这个小例子也直接说明了 **FlashAttention-2 延迟归一化（Deferred Rescaling）** 的好处：在早期的 FlashAttention-1 里，每扫完一块都要除以当前的 $\ell^{(j)}$ 得到归一化输出 $O^{(j)}$，下一块进来再乘回旧分母 $\ell^{(j-1)}$ 才能重缩放；把除法推迟到最后一块结束再做，数学上完全等价，却省掉了每一轮内循环里的标量除法与反复乘回。

### 3.2 推广到矩阵分块：算法流程与精确性证明

看懂单行两块后，把标量换成行向量、把两个块换成 $T_c$ 个矩阵块，就是完整的 FlashAttention-2 前向算法。

![从标准 Safe Softmax、Online Softmax 到 FlashAttention-2 分块执行的访存演进](./assets/softmax-to-flashattention-tiling.svg)

先把算法中用到的符号一一对应清楚：

- $Q_i \in \mathbb{R}^{B_r \times d}$：第 $i$ 个查询行块，每次取 $B_r$ 行 Query（外循环固定在片上），共有 $T_r = \lceil N / B_r \rceil$ 块。
- $K_j, V_j \in \mathbb{R}^{B_c \times d}$：第 $j$ 个 Key/Value 列块，每次取 $B_c$ 行 KV（内循环流式读入），共有 $T_c = \lceil N / B_c \rceil$ 块。
- $m_i^{(j)} \in \mathbb{R}^{B_r}$：处理完前 $j$ 个 KV 块后，块内每一行目前见过的最大分数。
- $\ell_i^{(j)} \in \mathbb{R}^{B_r}$：以 $m_i^{(j)}$ 为基准的每行分母累加值。
- $\tilde{O}_i^{(j)} \in \mathbb{R}^{B_r \times d}$：尚未除以分母的输出分子累加器。

采用 FlashAttention-2 的**外 $Q$ 内 $KV$** 调度：外层循环把一个 $Q_i$ 固定在片上 SRAM / 寄存器，初始化 $m_i^{(0)} = -\infty$、$\ell_i^{(0)} = \mathbf{0}$、$\tilde{O}_i^{(0)} = \mathbf{0}$；内层循环依次遍历 $j = 1, \dots, T_c$，将 $K_j, V_j$ 加载到 SRAM，执行四步：

1. **片上计算块内分数**：$S_{ij} = \tau Q_i K_j^\top \in \mathbb{R}^{B_r \times B_c}$（若有因果或滑动窗口掩码，直接在此处将无效位置置为 $-\infty$）。
2. **更新行最大值与重缩放系数**：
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

所有 $T_c$ 个 $KV$ 块遍历完毕后，只在循环末尾做一次归一化，将最终输出 $O_i$ 与标量对数配分函数 $L_i$ 写回 HBM：

$$
O_i = \operatorname{diag}\!\left(\ell_i^{(T_c)}\right)^{-1} \tilde{O}_i^{(T_c)}, \qquad L_i = m_i^{(T_c)} + \log \ell_i^{(T_c)}
$$

为什么这套矩阵分块计算没有任何近似？只要对前 $j$ 个块维持不变式 $\tilde{O}_i^{(j)} = \sum_{b=1}^{j} \exp(S_{ib} - m_i^{(j)}) V_b$，代入第 4 步就能直接消掉旧最大值 $m_i^{(j-1)}$：

$$
\tilde{O}_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) \sum_{b=1}^{j-1} e^{S_{ib} - m_i^{(j-1)}} V_b + e^{S_{ij} - m_i^{(j)}} V_j = \sum_{b=1}^{j} e^{S_{ib} - m_i^{(j)}} V_b
$$

当 $j = T_c$ 时，再除以 $\ell_i^{(T_c)} = \sum_{b=1}^{T_c} \operatorname{rowsum}(\exp(S_{ib} - m_i^{(T_c)}))$，得到的就是整行精确的 $\operatorname{softmax}(S_i) V$。FlashAttention 与标准 Attention 的数值差异仅来自浮点加法结合律引起的舍入误差（BF16 下通常在 $10^{-3}$ 量级，FP16 下在 $10^{-4}$ 量级），没有低秩截断，也没有稀疏丢弃。

在 CUDA 内核实现上，`Dao-AILab/flash-attention`（`softmax.h`）不会直接调用自然指数 `expf`，而是把缩放系数预先乘上 $\log_2 e$，将 $\exp(x - m)$ 写成 `exp2f(x * scale_log2 - m * scale_log2)`。编译器可以直接发射单条融合乘加（`FFMA`）加硬件特殊功能单元的以 2 为底指数指令（`MUFU.EX2`），降低指令延迟。

从访存复杂度看，FlashAttention-1 论文（`arXiv:2205.14135` Theorem 2）证明：当片上 SRAM 容量为 $M$ 时，选择块大小 $B_c = \lceil M / (4d) \rceil$、$B_r = \min(\lceil M / (4d) \rceil, d)$，总 HBM 访存量降至 $\Theta(N^2 d^2 / M)$。在 FlashAttention-2 的外 $Q$ 内 $KV$ 调度下，$Q$ 只读 1 次（$Nd$），$O$ 只写 1 次（$Nd$），$K$ 与 $V$ 各读 $T_r = \lceil N / B_r \rceil$ 次（$2 N^2 d / B_r$），总 HBM 搬运量为 $2Nd + 2N^2 d / B_r$。矩阵 $S$ 与 $P$ 全程只在 SRAM 和寄存器里产生并立即消费，从未落盘到 HBM，峰值激活显存随之从 $O(N^2)$ 降至 $O(N)$。

下面是一段精简 PyTorch 参考实现，完整对应上面的四步分块更新、延迟归一化与全掩码行保护：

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

### 3.3 反向传播：为什么多算一遍反而更快

第一次读 FlashAttention 论文时，很多人会对反向传播感到困惑：**前向不存概率矩阵 $P$，反向宁可重新算一遍 $QK^\top$，计算量明明变大了，怎么运行时间反而更短？**

原因和第 1 节一样：**在 GPU 上，多做一次片上矩阵乘的耗时，远小于把一张 $N \times N$ 矩阵从 HBM 写出去再读回来的耗时**。

先看反向传播怎么仅靠一个标量就把 $P$ 恢复出来。给定上游梯度 $dO \in \mathbb{R}^{N \times d}$，标准 Attention 的反向梯度公式为：

$$
dV = P^\top dO, \qquad dP = dO \, V^\top
$$

$$
D_i = \sum_{j=1}^{N} P_{ij} dP_{ij}, \qquad dS_{ij} = P_{ij} \left(dP_{ij} - D_i\right)
$$

$$
dQ = \tau \, dS \, K, \qquad dK = \tau \, dS^\top Q
$$

FlashAttention 利用两个代数化简，前向只需保存输出 $O \in \mathbb{R}^{N \times d}$ 和每行 1 个标量 $L_i = m_i + \log \ell_i \in \mathbb{R}^{N}$（FlashAttention-1 曾分别保存 $m_i$ 和 $\ell_i$ 两个向量，FlashAttention-2 合并为单个 $L_i$）：

1. **一行直接恢复 $P_{ij}$**：把分母塞进指数内部，立刻得到
   $$
   P_{ij} = \frac{e^{S_{ij} - m_i}}{\ell_i} = \exp(S_{ij} - m_i - \log \ell_i) = \exp(S_{ij} - L_i)
   $$
   拿 3.1 节的手算例子验一下：刚才存下来的标量 $L \approx 4.4402$，反向对 4 个分数 $[1.0, 3.0, 2.0, 4.0]$ 直接算 $\exp(s_k - 4.4402)$，立刻还原出 $[0.0321, 0.2369, 0.0871, 0.6439]$，根本不需要重新找最大值或做整行求和。
2. **用 $O_i$ 提前消掉 $D_i$ 对 $P$ 的依赖**：展开 $D_i$ 可得
   $$
   D_i = \sum_{j=1}^{N} P_{ij} (dO_i^\top V_j) = dO_i^\top \left(\sum_{j=1}^{N} P_{ij} V_j\right) = dO_i^\top O_i = \operatorname{rowsum}(dO_i \odot O_i)
   $$
   反向 Kernel 启动前先扫一遍 $O$ 与 $dO$ 算出 $D \in \mathbb{R}^{N}$，之后在块内计算 $dS_{ij}$ 时就不再依赖整行的 $P_{i, \cdot}$。

对照计算和访存两本账就能看清为什么「重算更快」：标准 Attention 反向需要 4 次矩阵乘（$dV, dP, dQ, dK$），FlashAttention 反向多出一次片上重算 $S_{ij} = \tau Q_i K_j^\top$，变成 5 次矩阵乘，反向 FLOPs 增加约 25%（前反向合计 7 次对比 6 次，增幅约 17%）。但标准反向必须从 HBM 读回 $N \times N$ 的 $P$ 并读写中间的 $dP, dS$，而 FlashAttention 把这些 $O(N^2)$ 的慢速 HBM 搬运全部消除。在高算力 GPU 上，用廉价算力换掉昂贵访存，同时降低了显存占用和墙钟时间。

### 3.4 从 FlashAttention-1 到 FlashAttention-3：按硬件瓶颈逐代拆解

三代 FlashAttention 的演进思路都很务实：每一代都先找出上一代没吃满硬件的地方，再做针对性改造。

1. **FlashAttention-1（2022，Ampere A100）解决了什么、还差在哪里**：
   - **解决的问题**：消除了 $O(N^2)$ 中间矩阵的 HBM 落盘，首次让长序列精确 Attention 走出显存和带宽瓶颈。
   - **遗留的瓶颈**：在 A100 上的 FP16 Tensor Core 利用率只有约 25%–40%。原因主要有四点：循环顺序采用「外 KV 内 Q」，每次内循环都要把 $O_i$ 读出再写回 HBM；每扫一块都要做一次标量除法；并行只切分 `(batch, heads)`，长序列小 Batch 时占不满全部 SM，且块内 4 个 Warp 按 K 维切分（Split-K），算完要写共享内存再同步归约；Causal 掩码下仍对右上角全掩码块做冗余计算。

2. **FlashAttention-2（2023，Ampere / Ada）改了哪四处**：
   - **外 Q 内 KV 调度**：把 $Q_i$ 和输出累加器 $\tilde{O}_i$ 固定在片上，$O_i$ 只在循环末尾写回 HBM 一次。
   - **延迟归一化**：内循环去掉标量除法，只在最后除一次 $\ell_i$，前向也只保存单个 $L_i$。A100 的 FP16 Tensor Core 峰值（$312\text{ TFLOPS}$）是 FP32 标量算力（$19.5\text{ TFLOPS}$）的 16 倍，每少做一次非矩阵乘标量指令，吞吐提升都非常明显。
   - **序列维并行 + Split-Q**：外层增加按 Query 块并行以打满 SM；块内改为各 Warp 独立负责互不相交的 $Q$ 行，写输出时零共享内存同步冲突。
   - **跳过 Causal 上三角空块**：因果掩码下直接跳过严格上三角的纯掩码块，下三角全有效块也免去逐元素掩码判断，省掉约一半计算与访存。最终 A100 利用率提升到 50%–73%。

3. **FlashAttention-3（2024，Hopper H100）面对新硬件改了什么**：
   - **上一代的瓶颈**：把 FlashAttention-2 直接搬到 Hopper H100 上，利用率会掉回约 35%。H100 算力暴涨后，让同一组线程串行执行「搬 $K, V$ → 算 $QK^\top$ → 算 Softmax → 算 $PV$」，会导致 Tensor Core 在等数据搬运和等 Softmax 指数计算期间频繁空转。
   - **核心改造**：利用 Hopper 新增的异步拷贝引擎 **TMA（Tensor Memory Accelerator）** 和异步矩阵乘指令 **WGMMA**，引入 **Warp Specialization**——把线程块拆成专职搬数据的生产者 Warp（Producer）和专职计算的消费者 Warpgroup（Consumer），并让两组消费者做 **Ping-Pong 错峰调度**。当一组消费者占用 Tensor Core 执行 `WGMMA` 时，另一组同时在特殊功能单元（SFU）算 Softmax 的 `MUFU.EX2`，生产者则通过 TMA 把下一块 $K_{j+1}, V_{j+1}$ 预取进 SRAM。三套硬件流水线真正并行重叠，H100 FP16 利用率升至 ~75%（约 740 TFLOPS）；在 FP8 下结合块量化与**非相干处理（Incoherent Processing）**压低离群值误差 ~2.6×，吞吐逼近 1.2 PFLOPS。

下表汇总三代演进对照：

| 演进维度 | FlashAttention-1（2022，Ampere） | FlashAttention-2（2023，Ampere / Ada） | FlashAttention-3（2024，Hopper H100） |
| :--- | :--- | :--- | :--- |
| 目标硬件瓶颈 | 消除 $O(N^2)$ 中间矩阵的 HBM 读写 | 削减非 GEMM 标量指令、提升 SM 占用率与 Warp 并行效率 | 掩盖 HBM 搬运与 SFU Softmax 延迟，释放 Hopper 异步单元与 FP8 算力 |
| 循环嵌套顺序 | 外层 $K_j, V_j$，内层 $Q_i$（每次内循环均需读写 $O_i$ 至 HBM） | **外层 $Q_i$，内层 $K_j, V_j$**（$O_i$ 常驻片上，仅末尾写回 HBM 一次） | 延续外 $Q$ 内 $KV$，并在块间做 Ping-Pong 调度 |
| 重缩放与标量开销 | 每轮内循环都除以 $\ell_i^{(j)}$；前向保存 $(m_i, \ell_i)$ 两个向量 | **延迟归一化（Deferred Rescaling）**，仅末尾除一次 $\ell_i$；仅存单个 $L_i$ | 利用异步流水线将 Softmax 标量运算与 `WGMMA` 矩阵乘重叠 |
| 并行粒度与 Warp 切分 | 仅按 `(batch, heads)` 切分块；块内 **Split-K**（4 Warp 需写共享内存同步累加 $O_i$） | 增加按序列 $Q$ 块并行；块内改为 **Split-Q**（各 Warp 独立负责不相交 $Q$ 行，零共享内存写冲突） | **Warp Specialization**：Producer Warp 专职发起 TMA 异步加载，Consumer Warpgroup 专职执行 `WGMMA` 与 Softmax |
| Causal 掩码优化 | 遍历全部块，对上三角块仍做无效计算或条件判断 | 直接**跳过严格上三角纯掩码块**，下三角全有效块免掩码检查（省约一半算力与访存） | 延续块级跳过，并支持持久 Kernel（Persistent Kernel）均衡各 SM 负载 |
| 低精度与实测利用率 | A100 FP16 约 25%–40% 峰值 | A100 FP16 达 50%–73% 峰值；在 H100 上约 35% 峰值 | H100 FP16 达 ~75% 峰值（约 740 TFLOPS）；FP8 借块量化与**非相干处理**压低离群值误差 ~2.6×，逼近 1.2 PFLOPS |

---

## 4. 全 Mask 行的数值边界：0/0 触发 NaN 与框架行为差异

掌握分块公式后，工程实践中最容易触发线上崩溃的故障往往藏在一个边界输入里：**某一行 Query 对应的所有 Key 都被掩码屏蔽掉了**。

![全 -inf 掩码行触发 NaN 的传播路径与上游算子安全护栏对比](./assets/attention-all-masked-nan-guard.svg)

### 4.1 用 3 个 Token 看清全 Mask 行的两种失效路径

先看一个只有 3 个 Key 的极简例子：假设第 $i$ 行 Query 对这 3 个 Key 全部不可见。

- **做法 A（加 $-\infty$ 掩码）**：整行分数变成 $[-\infty, -\infty, -\infty]$。
  - Safe Softmax 先求整行最大值：$m_i = -\infty$。
  - 接下来每个位置减去最大值，触发 IEEE-754 未定义运算 `(-inf) - (-inf) = NaN`。
  - 取指数 $e^{\text{NaN}} = \text{NaN}$，整行概率全部变成 `NaN`。
  - 在 Naive Softmax 下则得到 $e^{-\infty} = 0$，触发 `0.0 / 0.0 = NaN`；在无保护的 Online Softmax 下，扫描完全掩码块后 $m_i = -\infty, \ell_i = 0$，无论是块间计算 $\exp((-\infty) - (-\infty))$ 还是末尾执行 `0.0 / 0.0` 都会立刻吐出 `NaN`。

- **做法 B（改加有限大负数 `-1e4` 掩码）**：整行分数变成 $[-10000, -10000, -10000]$。
  - 工程里很多人以为换成 `-1e4` 就能绕开 `NaN`。但代入 Safe Softmax 算一遍就会发现漏洞：
  - 整行最大值是 $m_i = -10000$；
  - 全体减去最大值后变成 $[0, 0, 0]$；
  - 取指数得到 $[e^0, e^0, e^0] = [1, 1, 1]$，归一化后输出 **$[1/3, 1/3, 1/3]$**！

这个 3-token 小例子一眼就能看出两者的危害差别：填 $-\infty$ 会直接把模型炸成 `NaN`；而填 `-1e4` 在**部分位置被掩码**时看似正常（有效位置提供正常最大值，$e^{-10000 - m_i}$ 下溢为 $0$），一旦遇到**整行全被掩码**，Safe Softmax 不会报错，反而静默输出均匀分布 $1/N$，把本该完全屏蔽的 Padding 或未来 Token 等权混入隐状态，并向被掩码的 Key/Value 传回错误梯度。此外，如果在 FP16 下误填 `-1e9`，该数值超出 FP16 上界 `65504`，写入张量时会被直接截断为 `-inf`，重新触发 `NaN`。

前向一旦出现单行 `NaN`，训练崩溃几乎不可逆。即便下游算交叉熵 Loss 时用 `valid_mask` 把该行乘 `0` 屏蔽，IEEE-754 规定 `0.0 * NaN = NaN`，该行依然会污染整个 Batch 的 Loss。哪怕前向恰好跳过该行 Loss，反向计算 $dV = P^\top dO$ 和 $dK = \tau dS^\top Q$ 时，矩阵乘法也会把单行 `NaN` 扩散到所有 Key/Value 列的梯度，进而写坏 $W_Q, W_K, W_V$ 与 AdamW 的一阶、二阶动量（`exp_avg`、`exp_avg_sq`），后续所有步全部报废，只能回退 Checkpoint。

生产代码里，全掩码行经常在以下四类场景中悄然出现：

1. **左填充（Left Padding）叠加因果掩码**：Decoder 推理或 RL 采样批量拼接变长前缀时，左侧 Padding Token 的位置索引小于第一个有效 Token，因果掩码与 Padding 掩码取交集后，Padding 行对所有有效 Key 均不可见。
2. **滑动窗口（Sliding Window）越界**：窗口掩码与 Padding 或分块边界叠加时，部分查询位置的窗口内恰好没有任何有效 Key。
3. **变长打包（Sequence Packing）中的空切片或填充行**：某些样本在清洗或截断后有效长度为 0，整条序列的掩码全为无效。
4. **自定义稀疏 / 块掩码漏开对角线**：构造结构化注意力掩码时，把 Query 对自身的对角线位置也置为无效。

### 4.2 上游源码核验：F.softmax、PyTorch SDPA 与 FlashAttention 的行为差异

不同底层算子对全 $-\infty$ 行的处理并不一致。同一个模型，只要改变掩码传入形式（比如从 `is_causal=True` 改成显式传入浮点 `attn_mask`）或切换 GPU 架构，PyTorch SDPA 的后端调度就会切换，原本被某个后端兜住的问题可能立刻变成 `NaN` 崩溃。

对照上游主干源码，各路径在全 $-\infty$ 行上的行为如下：

| 算子 / 后端路径 | 源码位置（已核验） | 全 `-inf` 行前向行为 | 全 `-inf` 行反向行为 | 有限大负数（如 `-1e4`）行为 |
| :--- | :--- | :--- | :--- | :--- |
| 手写 `F.softmax(S, dim=-1)` | 标准 Safe Softmax | 输出 `NaN` | 梯度 `NaN` 并毒化权重 | **均匀泄漏 `1/N`** |
| PyTorch SDPA `MATH` | `attention.cpp:770,1022`；`derivatives.yaml:2972` | 调用 `at::_safe_softmax`，对 `all(isneginf)` 行经 `where_out` 置 `0.0` | `_softmax_backward_data` 复用已归零的 `result`，梯度为 `0.0` | `isneginf` 为假，**仍泄漏 `1/N`** |
| PyTorch SDPA `MEM_EFFICIENT`（CUTLASS） | `mem_eff_attention/kernel_forward.h:1185-1195,1273-1288` | 块内 `mi == -inf` 时临时置 `mi = 0` 防 `exp2f(-inf - (-inf))`；收尾将全掩码行 `s_prime = 1, mi = 0`，输出 `0` 且 `lse = 0` | $S_{ij} = -\infty$ 减 `lse = 0` 仍得 $-\infty \implies P_{ij} = 0$，梯度安全（前提是掩码位 $K, V$ 不含 `NaN`） | **均匀泄漏 `1/N`** |
| `Dao-AILab/flash-attention` FA2 | `csrc/flash_attn/src/softmax.h:76,156,178-181`；`flash_bwd_kernel.h:411-416,536` | 块内 `max == -INFINITY` 替换 `0.f`；末尾检测 `sum == 0.f \|\| sum != sum`，保持输出 `0`，写 `lse = Split ? -INFINITY : INFINITY` | 非 Split 路径 `lse = +INFINITY`，重算 $P_{ij} = \exp(S_{ij} - (+\infty)) = 0$，前反向均无 `NaN` | 仅支持内置掩码语义，外部传有限大负数不触发 `-inf` 保护 |
| `Dao-AILab/flash-attention` FA3 | `hopper/softmax.h:78,118,144,151` | 块内相同 `-INFINITY` 保护；`finalize` 中 `sum == 0.f \|\| sum != sum` 直接置 `inv_sum = 0.f` 强制清零输出 | 配合 `finalize` 保护与反向重算护栏清零 | 同上 |

源码里有两处细节非常容易被忽略：

1. **为什么 FlashAttention-2 在 `normalize_softmax_lse` 里把非 Split 路径的 `lse` 设为 `+INFINITY`，而 Split 路径设为 `-INFINITY`？**
   查看 `csrc/flash_attn/src/softmax.h:178-180`：
   ```cpp title="Dao-AILab/flash-attention/csrc/flash_attn/src/softmax.h"
   float sum = row_sum(mi);
   float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
   lse(mi) = (sum == 0.f || sum != sum)
       ? (Split ? -INFINITY : INFINITY)
       : row_max(mi) * softmax_scale + __logf(sum);
   ```
   - `sum != sum` 利用 IEEE-754 中 `NaN` 不等于自身的特性，一条判断同时捕获零和与异常 `NaN`。
   - **非 Split 路径（常规训练反向）**要执行 $P_{ij} = \exp(S_{ij} - L_i)$（见 `flash_bwd_kernel.h:536`）。把全掩码行或越界行的 $L_i$ 设为 $+\infty$ 后，无论重算出的 $S_{ij}$ 是有限值还是 $-\infty$，都有 $S_{ij} - (+\infty) = -\infty$，取指数严格得 $P_{ij} = 0$；若误设为 $-\infty$，一旦 $S_{ij} = -\infty$ 就会立刻触发 `(-inf) - (-inf) = NaN`。
   - **Split 路径（FlashDecoding 多块切分 KV）**后续还要跨切分块做 `logaddexp` 归约合并局部 LSE，此时 $-\infty$ 才是 `logaddexp(-inf, x) = x` 的加法幺元，保证空切分块不污染非空切分块的结果。

2. **PyTorch SDPA 的后端分流陷阱**：
   在 `F.scaled_dot_product_attention` 中，传入显式浮点或布尔 `attn_mask` 时，`FLASH_ATTENTION` 后端会被自动禁用并回落到 `MEM_EFFICIENT` 或 `MATH`。如果业务代码为了兼容旧版本 PyTorch 或自研算子，把原本的布尔/负无穷掩码替换成了 `-1e4`，那么连 `MATH` 后端里 `at::_safe_softmax` 的 `isneginf()` 检测也会一起失效。

### 4.3 工程防御清单与安全包装写法

在训练框架和推理引擎中处理自定义注意力掩码时，按以下三条规则防护，避免事后用 `torch.nan_to_num` 兜底：

1. **不要在训练期依赖 `torch.nan_to_num(out, nan=0.0)` 补救**：如果 `softmax` 的前向输出已经是 `NaN`，PyTorch 自动微分反向穿过 `nan_to_num` 和 `softmax` 节点时，上游梯度链仍会产生 `0 * NaN = NaN`。
2. **前向置哨兵 + 输出归零**：进入 Attention 前检测全掩码行，仅对这些行临时放开一个哨兵位置（如第 0 个 Key，保持该行 Softmax 良定义且梯度有限），算出输出后再用 `torch.where` 将全掩码行的输出显式置 `0.0`。因为输入 `torch.where` 的两个分支都是有限值，反向传给全掩码行的梯度也严格为 `0.0`，既无 `NaN` 也没有均匀权重泄漏。
3. **保证被掩码区域的 `K` / `V` 不含脏 `NaN`**：在 `MEM_EFFICIENT` 或手动 `P @ V` 路径下，即便某列权重 $P_{ij} = 0$，只要对应 $V_j$ 中残留未初始化的 `NaN`，`0.0 * NaN` 仍会把整行输出染坏。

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
- **动态稀疏注意力与硬件共享访存**：结合 MLA 吸收态把 Top-$k$ 离散采样压回高复用 SRAM 访存的算子设计，详见 [DeepSeek Sparse Attention（DSA）在 MLA 的 MQA 模式下的访存与算子设计](/post/deepseek-sparse-attention-mla-kernel)。
- **线性注意力的分块矩阵化**：如果去掉 Softmax、改用逐通道遗忘门控维护固定尺寸状态，如何通过 Chunkwise 并行与 WY/UT 变换把递推拉回 Tensor Core GEMM，详见 [Kimi Delta Attention（KDA）的逐通道门控与 Chunkwise 硬件高效实现](/post/kda-chunkwise-hardware-efficiency)。
- **跨卡超长上下文序列并行**：当单卡显存即便开启 FlashAttention 仍装不下百万级序列激活时，Ulysses 与 Ring Attention 如何把单卡分块算子扩展到多卡集群，详见 [集合通信的反向传播推导与 DeepSpeed-Ulysses 序列并行](/post/collective-comm-autograd-and-ulysses)。

---

## 参考文献

1. Maxim Milakov, Natalia Gimelshein. **[Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)**. arXiv:1805.02867, 2018. — 首次提出合并最大值与分母扫描的 Online Softmax 递推公式，将全局遍历从 3 遍降至 2 遍并给出独立与融合 Top-K 加速基准。
2. Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. **[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)**. NeurIPS 2022 / arXiv:2205.14135, 2022. — 提出基于 HBM/SRAM 分块、Online Softmax 与反向重算的精确 IO 感知注意力算法及 $\Theta(N^2 d^2 / M)$ 访存复杂度证明。
3. Tri Dao. **[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)**. ICLR 2024 / arXiv:2307.08691, 2023. — 引入外 $Q$ 内 $KV$ 循环重排、延迟归一化、单标量 $L_i$ 存储、Split-Q Warp 切分与 Causal 块跳过优化。
4. Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. **[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)**. NeurIPS 2024 / arXiv:2407.08608, 2024. — 面向 Hopper 架构引入 TMA 与 WGMMA 异步流水线、Warp Specialization、Ping-Pong 调度及 FP8 非相干处理。
5. Dao-AILab. **[flash-attention: `csrc/flash_attn/src/softmax.h`, `flash_bwd_kernel.h` & `hopper/softmax.h`](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223/csrc/flash_attn/src/softmax.h)**. GitHub (commit `0d037635`), 2026-12-18. — 核验 FA2/FA3 块内 `-INFINITY` 替换、`sum == 0.f || sum != sum` 护栏、`Split ? -INFINITY : INFINITY` 语义及反向 `exp2` 重算逻辑。
6. PyTorch Team. **[pytorch: `aten/src/ATen/native/transformers/attention.cpp`, `derivatives.yaml` & `cuda/mem_eff_attention/kernel_forward.h`](https://github.com/pytorch/pytorch/blob/010e007f6112/aten/src/ATen/native/transformers/attention.cpp)**. GitHub (commit `010e007f`), 2026-12-21. — 核验 SDPA `MATH` 后端的 `at::_safe_softmax` 归零与反向规则，以及 `MEM_EFFICIENT` 后端在全掩码行上的 `mi`/`s_prime`/`lse` 防护实现。
