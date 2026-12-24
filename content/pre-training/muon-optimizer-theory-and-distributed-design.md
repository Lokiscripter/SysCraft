---
title: "Muon 优化器原理与分布式设计：从谱范数正交化到大规模预训练通信"
subtitle: "从矩阵谱范数最速下降与 Newton-Schulz 多项式逼近出发，拆解大规模预训练缩放、RL 低信噪比阶段边界与 TP/DP/ZeRO 整矩阵通信范式"
date: "2026-12-15"
updated: "2026-12-15"
category: "pre-training"
keywords: ["Muon", "Newton-Schulz", "分布式优化器", "Megatron", "TorchTitan"]
summary: "Muon 将隐藏层二维权重更新建模为谱范数约束下的最速下降，通过低精度 Newton-Schulz 或 Polar Express 迭代近似计算矩阵符号函数 msign。本文拆解其数学推导、预训练缩放与稳态控制、RL 低信噪比下的尾部噪声放大边界，以及 TP/DP/ZeRO 分布式通信设计。"
featured: false
---

在大语言模型预训练中，AdamW 长期占据默认位置。它将每个参数元素视作独立标量，通过一阶矩与二阶矩逐坐标调节步长。这种逐元素（element-wise）视角忽略了 Transformer 隐藏层权重的二维线性算子结构，也带来了与模型宽度、长宽比耦合的尺度问题。

Muon（MomentUm Orthogonalized by Newton-Schulz）针对神经网络隐藏层的二维权重矩阵，在 Nesterov 动量之后对更新矩阵施加近似正交化（矩阵符号函数 $\operatorname{msign}$）。从 Moonshot AI 的 Moonlight（16B/3B 激活 MoE）到万亿参数的 Kimi K2，再到 PyTorch TorchTitan 与 NVIDIA Megatron-LM 主干集成，Muon 已从单机实验走向超大规模分布式预训练。

本文按「数学机制 → 低精度数值迭代 → 大规模预训练缩放与稳态控制 → 预训练与 RL 阶段边界 → 分布式通信架构」的顺序展开拆解，并在文末提供可直接运行的 NumPy 数值验证脚本。关于 PyTorch FSDP2 下 `FlexShard` 与 `DistMuon` 的三层抽象、双槽流水重叠与源码调用链，可参阅姊妹篇 [FSDP2 遇上 Muon：TorchTitan 中 DistMuon 如何借助 FlexShard 解耦存储与计算](#/post/torchtitan-fsdp2-distmuon-flexshard)，本文不再重复展开其运行时细节。下文涉及的所有开源实现均核对自上游主干提交：`KellerJordan/Muon`（`f98f1cacc0`）、`MoonshotAI/Moonlight`（`c2ad5b20c6`）、`NVIDIA/Megatron-LM`（`9c48e9786a`，2026-12-15）与 `pytorch/torchtitan`（`dc6e0d7810`，2026-12-15）。

## 1. 为什么需要矩阵级优化器：谱范数最速下降与 `msign`

### 1.1 范数约束视角下的优化器统一框架

按照 Bernstein & Newhouse（2024）以及苏剑林对矩阵最速下降的分析框架，一阶优化器的每一步更新都可以写成「在某种范数球约束下，最小化损失函数的一阶线性近似」：

$$
\Delta \mathbf{W}^* = \arg\min_{\|\Delta \mathbf{W}\| \le \eta} \left\langle \mathbf{M}_t,\, \Delta \mathbf{W} \right\rangle_F
$$

其中 $\mathbf{M}_t \in \mathbb{R}^{m \times n}$ 是当前步的梯度动量，$\langle \mathbf{A}, \mathbf{B} \rangle_F = \operatorname{tr}(\mathbf{A}^\top \mathbf{B})$ 为 Frobenius 内积。约束集合所选的范数 $\|\cdot\|$ 直接决定了优化器的更新方向：

| 优化器族 | 约束范数 $\|\Delta \mathbf{W}\|$ | 最优更新方向 $\Delta \mathbf{W}^* / (-\eta)$ | 几何含义与局限 |
| :--- | :--- | :--- | :--- |
| **Normalized SGD / SGDM** | Frobenius 范数 $\|\Delta \mathbf{W}\|_F$ | $\mathbf{M}_t / \|\mathbf{M}_t\|_F$ | 仅限制所有元素平方和，不同奇异方向按原梯度比例失衡更新 |
| **SignSGD / AdamW** | 逐元素无穷范数 $\|\Delta \mathbf{W}\|_\infty = \max_{i,j} |\Delta W_{ij}|$ | $\operatorname{sign}(\mathbf{M}_t)$（AdamW 叠加逐坐标方差归一化） | 把矩阵拆成 $mn$ 个独立标量；对隐藏层线性映射而言，固定 $\|\Delta \mathbf{W}\|_\infty$ 无法直接约束输出向量扰动 |
| **Muon** | 矩阵谱范数（诱导 $L_2$ 算子范数）$\|\Delta \mathbf{W}\|_2 = \sigma_{\max}(\Delta \mathbf{W})$ | $\operatorname{msign}(\mathbf{M}_t) = \mathbf{U}\mathbf{V}^\top$ | 直接约束线性层 $\mathbf{y} = \mathbf{W}\mathbf{x}$ 的最坏输出扰动 $\|\Delta \mathbf{y}\|_2 \le \|\Delta \mathbf{W}\|_2 \|\mathbf{x}\|_2$ |

对于隐藏层线性投影 $\mathbf{y} = \mathbf{W}\mathbf{x}$，输入激活 $\mathbf{x}$ 与输出激活 $\mathbf{y}$ 在 RMSNorm / LayerNorm 约束下位于欧氏球面上。权重变化 $\Delta \mathbf{W}$ 引起的输出偏移满足：

$$
\|\Delta \mathbf{y}\|_2 = \|\Delta \mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta \mathbf{W}\|_2 \cdot \|\mathbf{x}\|_2
$$

等号在 $\mathbf{x}$ 对齐 $\Delta \mathbf{W}$ 最大右奇异向量时取到。因此，控制单步特征扰动最紧的度量是矩阵谱范数 $\|\Delta \mathbf{W}\|_2$，而非逐元素 $L_\infty$ 范数或 Frobenius 范数。

### 1.2 从谱范数最速下降推导出 $\operatorname{msign}(\mathbf{M}_t)$

设动量矩阵 $\mathbf{M}_t \in \mathbb{R}^{m \times n}$ 的紧凑奇异值分解（reduced SVD）为 $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$，其中 $\mathbf{U} \in \mathbb{R}^{m \times r}$、$\mathbf{V} \in \mathbb{R}^{n \times r}$ 列正交，$\mathbf{\Sigma} = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$ 且 $\sigma_1 \ge \dots \ge \sigma_r > 0$。

将 $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ 代入目标内积，利用迹的循环不变性：

$$
\left\langle \mathbf{M}_t,\, \Delta \mathbf{W} \right\rangle_F = \operatorname{tr}\!\left(\mathbf{V}\mathbf{\Sigma}\mathbf{U}^\top \Delta \mathbf{W}\right) = \operatorname{tr}\!\left(\mathbf{\Sigma}\, \mathbf{U}^\top \Delta \mathbf{W} \mathbf{V}\right) = \sum_{i=1}^{r} \sigma_i \left(\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V}\right)_{ii}
$$

由于 $\mathbf{U}$ 和 $\mathbf{V}$ 列正交，任意矩阵 $\Delta \mathbf{W}$ 满足 $\|\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V}\|_2 \le \|\Delta \mathbf{W}\|_2 \le \eta$，其对角元必然满足 $\left|(\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V})_{ii}\right| \le \eta$。由此得到下界（即谱范数的对偶范数为核范数 $\|\mathbf{M}_t\|_* = \sum_{i=1}^r \sigma_i$）：

$$
\left\langle \mathbf{M}_t,\, \Delta \mathbf{W} \right\rangle_F \ge -\eta \sum_{i=1}^{r} \sigma_i = -\eta \|\mathbf{M}_t\|_*
$$

当且仅当对所有 $i = 1, \dots, r$ 都有 $(\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V})_{ii} = -\eta$ 时取到等号。在所有满足该条件且 $\|\Delta \mathbf{W}\|_2 \le \eta$ 的解中，取最小 Frobenius 范数解即得：

$$
\Delta \mathbf{W}^* = -\eta\, \mathbf{U}\mathbf{V}^\top = -\eta\, \operatorname{msign}(\mathbf{M}_t)
$$

其中矩阵符号函数（matrix sign / polar factor）等价写成：

$$
\operatorname{msign}(\mathbf{M}) = \mathbf{U}\mathbf{V}^\top = \left(\mathbf{M}\mathbf{M}^\top\right)^{-1/2} \mathbf{M} = \mathbf{M}\left(\mathbf{M}^\top \mathbf{M}\right)^{-1/2}
$$

从投影几何看，$\operatorname{msign}(\mathbf{M})$ 同时也是 Frobenius 范数下距离 $\mathbf{M}$ 最近的半正交矩阵：

$$
\operatorname{msign}(\mathbf{M}) = \arg\min_{\mathbf{O}^\top \mathbf{O} = \mathbf{I} \;\text{or}\; \mathbf{O}\mathbf{O}^\top = \mathbf{I}} \|\mathbf{O} - \mathbf{M}\|_F
$$

它把动量矩阵的所有非零奇异值全部归一化为 $1$，同时完整保留左右奇异向量空间 $(\mathbf{U}, \mathbf{V})$。

### 1.3 与 Shampoo 的联系及拉齐奇异值谱的几何意义

Muon 与二阶预处理优化器 Shampoo（Gupta et al., 2018）存在直接的代数联系。Shampoo 维护左右两侧梯度外积的滑动累加矩阵 $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ 与 $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$，更新方向为 $\mathbf{L}_t^{-1/4} \mathbf{G}_t \mathbf{R}_t^{-1/4}$。

若去掉历史累加、仅取当前动量 $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ 的瞬时预处理器 $\mathbf{L} = \mathbf{M}_t \mathbf{M}_t^\top$ 与 $\mathbf{R} = \mathbf{M}_t^\top \mathbf{M}_t$，代入 Shampoo 公式可得：

$$
\left(\mathbf{M}_t \mathbf{M}_t^\top\right)^{-1/4} \mathbf{M}_t \left(\mathbf{M}_t^\top \mathbf{M}_t\right)^{-1/4}
= \left(\mathbf{U}\mathbf{\Sigma}^{-1/2}\mathbf{U}^\top\right)\left(\mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top\right)\left(\mathbf{V}\mathbf{\Sigma}^{-1/2}\mathbf{V}^\top\right)
= \mathbf{U}\mathbf{V}^\top
= \operatorname{msign}(\mathbf{M}_t)
$$

也就是说，Muon 等价于「将无历史累加的瞬时 Shampoo 作用在 Nesterov 动量上」，却完全省去了存储与求逆 $m \times m$ 和 $n \times n$ 预处理矩阵的显存与算力开销。

在 Transformer 实际训练中，隐藏层的梯度和动量矩阵往往近似低秩：前几个奇异方向占据了绝大部分能量，长尾奇异方向几乎被淹没。SGD 与 AdamW 的更新步长仍偏向主导方向，而 $\operatorname{msign}$ 将所有有效奇异值拉齐到同一量级，放大了长尾正交方向的更新幅度。Moonlight 论文（arXiv:2502.16982 §3.4）用归一化的奇异值熵（SVD Entropy）定量验证了这一现象：

$$
H(\sigma) = -\frac{1}{\log n} \sum_{i=1}^{n} \frac{\sigma_i^2}{\sum_{j=1}^n \sigma_j^2} \log \frac{\sigma_i^2}{\sum_{j=1}^n \sigma_j^2}
$$

在 1.2T tokens 的预训练检查点上，Moonlight 中超过 $90\%$ 的权重矩阵在 Muon 下的奇异值熵高于同配置 AdamW 基线，且这一差异在 MoE 路由门控矩阵（Router）上最为显著，印证了 Muon 能在更多奇异方向上持续更新权重。

## 2. `msign` 的低精度数值计算：Newton-Schulz 与 Polar Express

直接对每个权重矩阵每步运行精确 SVD 的时间复杂度为 $O(mn\min(m, n))$，且 SVD 在 GPU 上缺乏足够高的 Tensor Core 并行度（Polar Express 论文实测用 `torch.linalg.svd` 会使单步训练壁钟时间直接翻倍）。Muon 能在大规模预训练中落地，关键在于用少量低精度（BF16）矩阵乘迭代近似 $\operatorname{msign}(\mathbf{M}_t)$。

### 2.1 五次奇多项式迭代、Frobenius 预缩放与宽矩阵转置

对任意仅含奇次项的实多项式 $p(x) = a x + b x^3 + c x^5$，将其作用于矩阵 $\mathbf{X} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$（令 Gram 矩阵 $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\mathbf{\Sigma}^2\mathbf{U}^\top$）：

$$
p(\mathbf{X}) = a \mathbf{X} + b \left(\mathbf{X}\mathbf{X}^\top\right)\mathbf{X} + c \left(\mathbf{X}\mathbf{X}^\top\right)^2 \mathbf{X} = \mathbf{U}\, p(\mathbf{\Sigma})\, \mathbf{V}^\top
$$

奇多项式在保持左右奇异向量 $(\mathbf{U}, \mathbf{V})$ 严格不变的前提下，将每个奇异值独立映射为 $\sigma_{k+1} = p_k(\sigma_k)$。只要构造一组多项式 $p_1, \dots, p_T$，使复合映射 $p_T \circ \dots \circ p_1(x)$ 在区间 $[\ell, 1]$ 上逼近常数 $1$，就能仅靠矩阵乘完成近似正交化。

工程实现包含两项固定前置变换：

1. **宽矩阵转置**：对 $\mathbf{G} \in \mathbb{R}^{m \times n}$，若 $m > n$ 则先转置为 $\mathbf{X} \in \mathbb{R}^{s \times l}$（其中短边 $s = \min(m, n)$、长边 $l = \max(m, n)$），使 Gram 矩阵 $\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top$ 的尺寸固定为更小的 $s \times s$ 而非 $l \times l$，迭代结束后再转置还原。
2. **Frobenius 范数预缩放**：设 $\mathbf{X}_0 = \mathbf{X} / (\|\mathbf{X}\|_F + \varepsilon)$（Keller Jordan 与 Moonlight 取 $\varepsilon = 10^{-7}$）。因为任意矩阵满足 $\sigma_{\max}(\mathbf{X}) \le \|\mathbf{X}\|_F$，该归一化以极低代价保证全部初始奇异值落入收敛域 $(0, 1]$，无需运行幂迭代估算最大奇异值。

随后执行 $T$ 步（通常 $T = 5$）五次多项式迭代（全部在 `bfloat16` 下计算）：

$$
\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top, \qquad \mathbf{B}_k = b_k \mathbf{A}_k + c_k \mathbf{A}_k^2, \qquad \mathbf{X}_{k+1} = a_k \mathbf{X}_k + \mathbf{B}_k \mathbf{X}_k
$$

### 2.2 多项式系数演进：经典 Padé、Keller Jordan 与 Polar Express

在 $T = 5$ 步的固定算力预算下，系数组 $(a_k, b_k, c_k)$ 的选择经历了从「局部高阶收敛」到「全局 minimax 最优」的四代演进：

1. **经典五次 Padé / Newton-Schulz**：取固定系数 $(a, b, c) = (\frac{15}{8}, -\frac{10}{8}, \frac{3}{8}) = (1.875, -1.25, 0.375)$，满足 $p(1)=1$ 且 $p'(1)=p''(1)=0$。它在 $x = 1$ 附近三阶收敛，但原点斜率仅为 $1.875$——经过 Frobenius 缩放后，矩阵中的小奇异值（如 $10^{-3}\text{--}10^{-2}$）在 5 步内几乎爬升不动。
2. **Keller Jordan 固定五次系数**：`KellerJordan/Muon`（`f98f1cacc0`）选用固定系数 $(a, b, c) = (3.4445, -4.7750, 2.0315)$。作者有意牺牲在 $x = 1$ 处的精确收敛，换取更高的原点斜率 $3.4445$，让 5 步迭代快速抬升小奇异值；最终映射值在约 $[0.68, 1.15]$ 之间小幅振荡（原仓文档指出这对训练质量并无伤害）。
3. **逐阶优化系数（`modded-nanogpt` / 数值搜索）**：允许 5 步使用不同系数，前几步采用更陡的原点斜率（如 $a_1 = 4.0848$）迅速拉起尾部奇异值，后两步收窄斜率（$a_4 = 2.8769, a_5 = 2.8366$）压平振荡幅度。苏剑林在《msign算子的Newton-Schulz迭代（上）》（2025-05）中系统讨论了按步参数化并用数值优化寻找局部最优系数的思路。
4. **Polar Express（逐阶 Minimax 最优多项式，arXiv:2505.16932）**：Amsel 等人证明，对复合多项式最小化最大误差问题 $\min_{p_1,\dots,p_T} \max_{x \in [\ell, 1]} |1 - (p_T \circ \dots \circ p_1)(x)|$，**贪心逐阶求解单步 minimax 最优奇多项式就是全局最优解**（每步可通过等值振荡定理与 Remez 算法在 FP64 下离线精确求解；苏剑林在下篇博客中也对该结论做了推导梳理）。

Polar Express 同时解决了 `bfloat16` 有限精度下的两类数值陷阱：

- **上界舍入溢出（Safety Factor）**：BF16 的机器精度为 $\epsilon_{\text{mach}} = 2^{-8} \approx 3.91 \times 10^{-3}$，舍入误差可能把个别奇异值推到略高于当前上界 $u_t$ 的位置，进而被五次多项式放大发散。Polar Express 将除末步外的多项式替换为 $p_t(\cdot / 1.01)$，并在初始缩放时将分母乘以 $1.01$，留出 $1\%$ 的安全裕度。
- **非单调振荡引发的精度丢失（Cushion）**：当 $\ell_t \ll u_t$ 时，纯 minimax 多项式在区间内部剧烈振荡，可能把某些较大奇异值压低至接近 $0$ 甚至翻号。Polar Express 在离线求解时对下界施加缓冲 $\max(\ell_t, c_{\text{cushion}} u_t)$（论文伪代码示意取 $u_t / 10$，官方实现取 $c_{\text{cushion}} \approx 0.02407$、$\ell_1 = 10^{-3}$），抑制早期步骤的过度下冲。

下表汇总四组 5 步系数的具体数值，并给出第 6 节参考脚本在标量区间 $[10^{-3}, 0.99]$（大矩阵经 Frobenius 范数缩放后尾部奇异值落入该量级）及 $64 \times 64$ 病态测试矩阵（奇异值按等比数列分布于 $[10^{-3}, 1]$，条件数 $\kappa = 10^3$）上的实测逼近精度：

| 方案 | 5 步五次系数 $(a_k, b_k, c_k)$ | 区间 $[10^{-3}, 0.99]$ 最大误差 $\max\|1 - p_5(x)\|$ | $p_5(10^{-3})$ 尾部抬升 | $64\times 64$ 矩阵（$\kappa=10^3$）BF16 奇异值范围 / 中位数 | 相对 Frobenius 误差（FP32 / BF16） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **经典五次 NS** | 5 步固定 $(1.875, -1.25, 0.375)$ | $0.9768$ | $0.0232$ | $[0.010, 1.001]$ / $0.316$ | $0.676$ / $0.676$ |
| **Keller Jordan** | 5 步固定 $(3.4445, -4.7750, 2.0315)$ | $0.5295$ | $0.4705$ | $[0.177, 1.201]$ / $0.844$ | $0.312$ / $0.317$ |
| **Modded-NanoGPT** | $(4.0848,-6.8946,2.9270) \to \dots \to (2.8366,-3.0525,1.2012)$ | $0.5250$ | $0.4750$ | $[0.197, 1.146]$ / $0.991$ | $0.269$ / $0.276$ |
| **Polar Express** | 离线 Remez 逐阶生成（$a_1 \approx 8.29 \to a_5 \approx 2.30$，含 $1.01$ 安全因子） | **$0.1537$** | **$0.8463$** | **$[0.366, 1.127]$ / $0.986$** | **$0.167$ / $0.185$** |

在相同 5 步计算量下，Modded-NanoGPT 系数在 $[0.01, 0.99]$ 上压平振荡的能力很强（最大误差仅 $0.0318$），但在 $10^{-3}$ 极小奇异值处仍会回落到 $0.475$；Polar Express 则针对 $\ell = 10^{-3}$ 全局均衡误差，将整个 $[10^{-3}, 0.99]$ 区间的最大偏差压至 $0.1537$，使病态矩阵在 BF16 下的相对 Frobenius 误差从 Keller Jordan 的 $0.317$ 降至 $0.185$（相对 FP32 仅增加 $0.018$）。同时 Polar Express 论文消融也确认：在语言模型预训练中，把步数从 $5\text{--}6$ 步继续增加到 $30$ 步甚至精确 SVD 并不能带来额外的验证集 Loss 收益。

![Muon 优化器完整更新链路与三种五步五次多项式奇异值谱映射曲线对比](./assets/muon-msign-spectral-pipeline.svg)

### 2.3 FLOPs 开销核算与 SYRK 算子加速

对单个形状为 $m \times n$ 的线性层权重（短边 $s = \min(m, n)$，长边 $l = \max(m, n)$），每步五次迭代包含三次矩阵乘：$\mathbf{A} = \mathbf{X}\mathbf{X}^\top$（$2 s^2 l$ FLOPs）、$\mathbf{A}^2$（$2 s^3$ FLOPs）与 $\mathbf{B}\mathbf{X}$（$2 s^2 l$ FLOPs），共 $2(2 s^2 l + s^3)$ FLOPs。$T$ 步总计为：

$$
\text{FLOPs}_{\text{NS}} = 2 T s^2 (2l + s) \le 6 T s^2 l
$$

同一线性层在全局 batch size 为 $B_{\text{tok}}$ 个 token 的单步前向与反向传播中，矩阵乘总算力为 $\text{FLOPs}_{\text{fwd+bwd}} = 6 B_{\text{tok}} s l$。两者之比满足上界：

$$
\frac{\text{FLOPs}_{\text{NS}}}{\text{FLOPs}_{\text{fwd+bwd}}} = \frac{2 T s^2 (2l + s)}{6 B_{\text{tok}} s l} \le \frac{T \cdot s}{B_{\text{tok}}}
$$

代入典型大模型预训练配置即可看到具体量级：

- **中等批量（$s = 4096, B_{\text{tok}} = 4 \times 10^6, T = 5$）**：额外算力占比至多为 $\frac{5 \times 4096}{4 \times 10^6} \approx 0.51\%$；
- **超大批量（如 Kimi K2，$s = 7168, B_{\text{tok}} = 67 \times 10^6, T = 5$）**：额外算力占比低至 $\approx 0.05\%$。

此外，迭代中的前两次矩阵乘 $\mathbf{X}\mathbf{X}^\top$ 与 $\mathbf{A}^2$ 的输出均为对称矩阵。NVIDIA `emerging_optimizers`（已被 `NVIDIA/Megatron-LM` `9c48e9786a` 通过 `--muon-use-syrk` 接入）提供了基于 Triton 的对称秩-$k$ 更新内核（SYRK / `batched_tsyrk_ex`），仅计算上/下三角并镜像写回，可将这两次 Gram 矩阵乘的算力减半，使单步总算力从 $2(2s^2 l + s^3)$ 降至 $3 s^2 l + s^3$。

## 3. 大规模 LLM 预训练的缩放细节与稳态控制

Keller Jordan 原版 Muon 在小规模 NanoGPT 上表现突出，但 Moonshot AI 在 Moonlight（arXiv:2502.16982）与 Kimi K2（arXiv:2507.20534）的规模化实验中发现，直接放大到数十亿至万亿参数、数万亿 tokens 时，必须补齐四项关键设计。

### 3.1 Match RMS 形状缩放：为何要乘 $0.2\sqrt{\max(A, B)}$

对于任意形状为 $A \times B$、秩为 $r \le \min(A, B)$ 的矩阵，其精确正交化输出 $\mathbf{O} = \mathbf{U}_{[:,:r]}\mathbf{V}_{[:,:r]}^\top$ 的 Frobenius 范数平方满足：

$$
\|\mathbf{O}\|_F^2 = \operatorname{tr}\!\left(\mathbf{O}^\top \mathbf{O}\right) = \operatorname{tr}\!\left(\mathbf{V}_{[:,:r]} \mathbf{U}_{[:,:r]}^\top \mathbf{U}_{[:,:r]} \mathbf{V}_{[:,:r]}^\top\right) = \operatorname{tr}(\mathbf{I}_r) = r
$$

因此，矩阵 $\mathbf{O}$ 的元素均方根（Update RMS）严格等于（Moonlight Appendix A, Lemma 1）：

$$
\operatorname{RMS}(\mathbf{O}) = \sqrt{\frac{\|\mathbf{O}\|_F^2}{AB}} = \sqrt{\frac{r}{AB}}
$$

在绝大多数训练步中动量矩阵满秩（$r = \min(A, B)$），化简为：

$$
\operatorname{RMS}(\mathbf{O}) = \sqrt{\frac{\min(A, B)}{AB}} = \frac{1}{\sqrt{\max(A, B)}}
$$

这揭示了一个跨形状失衡问题：AdamW 在实践中的单步更新 RMS 稳定落在 $0.2\text{--}0.4$ 之间，基本不随矩阵尺寸变化；而裸 $\operatorname{msign}$ 的更新 RMS 随 $1/\sqrt{\max(A, B)}$ 衰减。结果是：

- 宽大的 FFN 矩阵（如 $[H, 4H]$）更新幅度只有注意力投影 $[H, H]$ 的一半，表达能力学习偏慢；
- 窄小的投影矩阵（如 GQA/MLA 独立切分的 KV 头）更新幅度过大，容易引发震荡。

为了在全模型不同形状的矩阵之间保持一致的更新 RMS，并直接复用为 AdamW 调好的学习率与权重衰减调度，Moonlight 引入了 **Match RMS 缩放**（`match_rms_adamw`）：

$$
\mathbf{W}_t = \mathbf{W}_{t-1} - \eta_t \left(0.2 \sqrt{\max(A, B)}\, \mathbf{O}_t + \lambda \mathbf{W}_{t-1}\right)
$$

乘上 $0.2\sqrt{\max(A, B)}$ 后，无论 $(A, B)$ 是方阵、宽矩阵还是高矩阵，有效更新 RMS 均锚定在 $0.2$ 左右。对比当前主流框架中常见的三种学习率缩放公式：

| 缩放模式 | 缩放因子 $\eta_{\text{adj}} / \eta$ | 理论动机与适用场景 |
| :--- | :--- | :--- |
| **`original`（Keller Jordan）** | $\sqrt{\max(1, A/B)}$ | 侧重控制高矩阵（输出维 $A >$ 输入维 $B$）的谱范数映射，不对齐 AdamW 步长量级，需要为 Muon 单独调较大 `lr` |
| **`match_rms_adamw`（Moonlight / Kimi）** | $0.2\sqrt{\max(A, B)}$ | 将所有形状的更新 RMS 对齐至 AdamW 的 $\sim 0.2$，可直接复用 AdamW 的 `lr` 与 `weight_decay` 曲线 |
| **`spectral_unclamped`（$\mu$P 谱缩放）** | $\sqrt{A/B}$ | 按 $\mu$P 特征更新尺度要求令 $\|\Delta \mathbf{W}\|_2 \propto \sqrt{d_{\text{out}} / d_{\text{in}}}$，适合跨模型宽度做超参零样本迁移 |

在计算最优（compute-optimal）缩放律对比中，Moonlight（arXiv:2502.16982 §3.2）测得 Muon 仅需 **约 $52\%$ 的训练 FLOPs** 即可达到与精调 AdamW 相同的验证集损失（约 $2\times$ 计算效率）。Essential AI（arXiv:2505.02222）进一步验证了 Muon 在超大 Batch Size 下的工程价值：超出 AdamW 的临界批量（Critical Batch Size）后，Muon 仍能维持更高的数据效率，从而扩展了训练时间与算力之间的帕累托前沿。

### 3.2 解耦权重衰减与权重谱范数上界

Keller Jordan 最初的短程实验未开启权重衰减（Weight Decay）。Moonlight 在 800M 参数 / 100B tokens（约 $5\times$ Chinchilla 最优 token 数的过训练区）中发现，不带权重衰减的 Muon 虽在前期下降更快，但权重与层激活的 RMS 会持续膨胀并逐渐逼近 BF16 有效精度边界，中后期反而被 AdamW 反超。

引入 AdamW 风格的解耦权重衰减后，迭代形式变为：

$$
\mathbf{W}_t = (1 - \eta_t \lambda)\mathbf{W}_{t-1} - \eta_t \alpha\, \mathbf{O}_t
$$

其中 $\alpha = 0.2\sqrt{\max(A, B)}$ 为步长缩放因子（若吸收进有效学习率则 $\alpha = 1$）。对两边取谱范数 $\|\cdot\|_2$，利用三角不等式与精确正交化性质 $\|\mathbf{O}_t\|_2 = 1$：

$$
\|\mathbf{W}_t\|_2 \le (1 - \eta_t \lambda)\|\mathbf{W}_{t-1}\|_2 + \eta_t \alpha
$$

在恒定学习率 $\eta$（满足 $0 < \eta \lambda < 1$）下递归展开，可直接得到权重谱范数的确定性上界：

$$
\|\mathbf{W}_t\|_2 \le (1 - \eta\lambda)^t \|\mathbf{W}_0\|_2 + \frac{\alpha}{\lambda}\left(1 - (1 - \eta\lambda)^t\right) \;\xrightarrow{t \to \infty}\; \frac{\alpha}{\lambda}
$$

即使每一步更新都以最坏情况沿着同一奇异方向叠加，解耦权重衰减仍能把 $\|\mathbf{W}_t\|_2$ 严格限制在 $\alpha / \lambda$ 以内（而实际随机梯度方向近似正交，平衡态权重 RMS 会更小，与 $\sqrt{\eta / \lambda}$ 同阶）。此外，Moonlight Appendix D 明确提示：对 `RMSNorm` 的一维缩放参数 $\gamma$ 同样保持权重衰减，有助于防止深层残差流激活 RMS 失控。

### 3.3 参数分组边界与融合投影切分权衡

Muon 只适用于隐藏层稠密二维权重，现代预训练几乎都采用「Muon + AdamW 混合优化」：

| 参数类别 | 推荐优化器 | 工程与数学原因 |
| :--- | :---: | :--- |
| Attention Q/K/V/O 投影、MLP 权重、MoE 专家权重与 Router 门控 | **Muon** | 稠密二维线性算子，谱范数约束直接控制特征映射扰动；MoE Router 受益于高奇异值熵 |
| Embedding 词嵌入层 | **AdamW** | 按 token 稀疏更新，词频服从 Zipf 分布；对整张词表做全局 `msign` 会把低频词与高频词的奇异子空间错误耦合 |
| LM Head 输出分类头 | **AdamW** | 输出维度为词表大小 $V$，各词类梯度方差跨数量级，逐坐标自适应步长更稳健 |
| 1D 参数（Bias、RMSNorm / LayerNorm $\gamma$） | **AdamW** | 一维向量无二维奇异值谱结构 |
| 高维卷积核（如 4D Conv） | **Muon（按需重塑）** | 如需使用，需将后三维展平为 `[C_out, C_in * kH * kW]` 执行 `msign` 后还原 |

另一个容易被忽略的工程细节是**融合线性层（Fused Linear）是否需要拆分后再做 `msign`**。为了提升前反向 GEMM 效率，主流框架常将 $W_Q, W_K, W_V$ 拼接为单个 `[3H, H]` 矩阵，将 SwiGLU 的 Gate 与 Up 拼接为 `[2 d_ff, H]`，或将 MLA 的 `wkv_a` 拼接为 `[d_kv_lora + d_rope, H]`。

如果直接把拼接大张量送入 `msign`，会产生两处副作用：第一，不同语义投影的奇异向量在 $\mathbf{X}\mathbf{X}^\top$ 中相互耦合；第二，Match RMS 中的 $\max(A, B)$ 按拼接后维度计算，改变了单个子矩阵的有效步长。因此，工程框架普遍提供了拆分支持：

- `NVIDIA/Megatron-LM`（`9c48e9786a`）的 `TensorParallelMuon` 提供 `split_qkv=True`（按 Q/K/V 三个逻辑投影切分）及更细粒度的 `split_qkv_per_head=True`（按注意力头切分）选项；
- `pytorch/torchtitan`（`dc6e0d7810`）的 `DistMuon` 通过 `BlockShard(dim=0, block_sizes=(...))` 为 `wkv_a`（如 `(512, 64)`）、`wq_b` 和 `wkv_b` 声明不等长逻辑块，使每个逻辑块独立正交化并按各自长宽比计算缩放系数。

### 3.4 Attention Logit 爆炸、MuonClip（QK-Clip）与架构侧对照

尽管叠加了 Weight Decay 和 Match RMS，Moonshot AI 在将 Muon 推向更大规模（9B 激活 / 53B 总参 MoE 以及 1.04T 总参 Kimi K2）时，遇到了比 AdamW 更频繁出现的**注意力 Logit 爆炸**：部分注意力头的最大点积打分 $\max_{i,j} \frac{1}{\sqrt{d}} \mathbf{Q}_i^h (\mathbf{K}_j^h)^\top$ 会在训练早期迅速突破 $1000$，引发 Softmax 饱和、梯度尖峰乃至训练发散。

常规缓解手段在 MLA（Multi-head Latent Attention）架构下存在局限：Logit Soft-Cap 只截断前向输出而不约束权重增长；标准 QK-Norm 需要对每个头的完整 Key 向量做归一化，而 MLA 在推理吸收模式下并不显式展开 Key 矩阵。为此，Kimi K2（arXiv:2507.20534 §2.1）提出了 **MuonClip（Muon + QK-Clip）**：

1. **前向追踪每头最大 Logit**：不改动当前步前反向计算，仅记录每个注意力头 $h$ 在全局 batch 内的最大打分（跨 DP/CP 域执行 `AllReduce(MAX)`，见 `megatron/core/optimizer/qk_clip.py`）：
   $$
   S_{\max}^h = \frac{1}{\sqrt{d}} \max_{\mathbf{X} \in B} \max_{i, j} \mathbf{Q}_i^h \left(\mathbf{K}_j^h\right)^\top
   $$
2. **优化器步后按头精准缩放权重**：仅对超过阈值 $\tau$（Kimi K2 取 $\tau = 100$）的异常头计算缩放因子 $\gamma_h = \min(1, \tau / S_{\max}^h)$，避免干扰其余正常头。
   - **标准 MHA**：按均衡系数 $\alpha$（默认 $0.5$）同步缩减该头的 Q/K 权重：
     $$
     \mathbf{W}_q^h \leftarrow \gamma_h^{\alpha}\, \mathbf{W}_q^h, \qquad \mathbf{W}_k^h \leftarrow \gamma_h^{1-\alpha}\, \mathbf{W}_k^h
     $$
   - **MLA 架构**：仅缩放头私有的投影分支，**不动跨头共享的 RoPE Key 分支 $\mathbf{W}_{kr}$**，以保证不波及正常头：
     $$
     \mathbf{W}_{qc}^h \leftarrow \sqrt{\gamma_h}\, \mathbf{W}_{qc}^h, \qquad \mathbf{W}_{kc}^h \leftarrow \sqrt{\gamma_h}\, \mathbf{W}_{kc}^h, \qquad \mathbf{W}_{qr}^h \leftarrow \gamma_h\, \mathbf{W}_{qr}^h
     $$

缩放后，下一训练步该头的非位置点积与 RoPE 点积幅值均严格乘以 $\gamma_h$，将最大 Logit 压回 $\tau$ 附近。在 Kimi K2 15.5T tokens 全程预训练中，最大 Logit 早期被平稳压在 $100$ 以内，约 $30\%$ 训练步后自然回落到安全区间，全程未出现 Loss 尖峰。

与之形成架构侧对照的是 DeepSeek-V4（详见 [DeepSeek-V4 混合注意力机制拆解](#/post/deepseek-v4-csa-hca-hybrid-attention)）：它在放弃经典 MLA 潜空间展开、转向单头共享 `K = V` 底座后，直接为展开到各头的 Query 施加无权重 `RMSNorm`，为共享 KV 施加带权重 `RMSNorm`。点积双方向量范数在结构上受控，使训练采用 Muon 时无需额外挂载 QK-Clip 裁剪逻辑。两种路线代表了不同的系统取舍——QK-Clip 属于优化器侧零架构改动、零推理开销的稳态补丁；无权重 Query RMSNorm 属于架构侧内生约束，适合新底座从头设计时一并纳入。

### 3.5 延伸方向：基于 `msign` 的奇异值裁剪 `mclip` 与流式幂迭代

QK-Clip 在触发时对整个头矩阵乘以统一标量 $\gamma_h$，会把正常奇异值与异常大奇异值一并缩小。一个更精细的数学问题是直接做**奇异值裁剪（Matrix Clipping, `mclip`）**：仅把超过上界的奇异值截断，保留其余奇异值不变：

$$
\operatorname{mclip}_{[0, 1]}(\mathbf{M}) = \mathbf{U}\, \min(\mathbf{\Sigma}, 1)\, \mathbf{V}^\top
$$

苏剑林在《通过msign来计算奇异值裁剪mclip（上/下）》（`spaces.ac.cn/archives/11006`、`11024`）中，借用标量恒等式 $\min(x, 1) = \frac{1}{2}[x + 1 - (x - 1)\operatorname{sign}(x - 1)]$ 将 `mclip` 转化为矩阵乘法与 `msign` 的组合表达，并在下篇针对嵌套 `msign` 的截断误差给出了去嵌套的低误差改进方案。由于 `mclip` 只截断超大奇异值而不把尾部小奇异值强行抬高到 $1$，这一性质在后训练低信噪比场景中同样有直接价值（见第 4.3 节）。

但 `mclip` 的推导也暴露了 Newton-Schulz 多项式迭代的根本局限：**它深度特化于 $\operatorname{msign}$ 这单一函数**，一旦需要替换为任意谱函数 $f(\mathbf{\Sigma})$、谱约束投影或流形回缩（retraction），就必须费力拼凑代数恒等式或重新设计迭代多项式。针对这一边界，苏剑林在 2026 年的《基于流式幂迭代的Muon实现》系列（`spaces.ac.cn/archives/11654` 起）提出「边训练边分摊 SVD」的流式思路：利用相邻训练步动量矩阵变化平缓的特性，缓存上一步的奇异子空间作为热启动，在每步训练中仅执行极少量幂迭代与快速 QR 分解（如带位移的 Cholesky QR），在维持可接受算力开销的同时显式逼近完整奇异值分解，为后续推广到一般谱优化算子留出了接口。

## 4. 阶段边界：为什么 Muon 适合预训练，却在 RL 阶段容易失稳

Muon 在大规模预训练阶段能带来明显的 Loss 收敛加速与约 $2\times$ 计算效率收益，但把同一套默认配方直接迁到强化学习（RL，如 PPO / GRPO / RLVR）后训练时，常出现策略偏移、KL 尖峰甚至精度坍塌。这一反差并非偶发的超参敏感，而是预训练与 RL 在梯度信噪比（SNR）、有效秩结构与幅值稳定性上的根本差异所致。

### 4.1 数学机理：低 SNR 下的奇异值白化与尾部噪声放大

将当前步动量矩阵分解为真实优化信号与随机估计噪声：

$$
\mathbf{M}_t = \mathbf{S}_t + \mathbf{E}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

按谱范数最速下降求得的矩阵符号函数 $\operatorname{msign}(\mathbf{M}_t) = \mathbf{U}\mathbf{V}^\top = \sum_{i=1}^{r} (\sigma_i^{-1} \cdot \sigma_i) \mathbf{u}_i \mathbf{v}_i^\top$，相当于把第 $i$ 个奇异方向的权重乘以 $1/\sigma_i$，将全部非零奇异值拉齐到 $1$（即**均匀谱白化**，uniform spectral whitening）。同一算子在不同训练阶段呈现截然不同的作用：

- **预训练阶段（高 SNR、稠密监督）**：单步全局批量常达数百万至上亿 token，且每个 token 都给出稠密的交叉熵预测梯度。此时每步梯度信噪比 $\operatorname{SNR}(\mathbf{G}) := \|\mathbb{E}[\mathbf{G}]\|_F^2 / \mathbb{E}[\|\mathbf{G} - \mathbb{E}[\mathbf{G}]\|_F^2]$ 较高，中小奇异值 $\sigma_i$ 对应的大多是条件数较差但真实存在的长尾特征。乘以 $1/\sigma_i$ 起到谱预条件作用，能打破前几个主导方向的垄断、提高权重奇异值熵，从而加快 Loss 收敛。
- **RL 阶段（低 SNR、稀疏低秩信号）**：在 GRPO / PPO / RLVR 等以结果奖励为主的后训练中，监督信号高度稀疏。Fan 等人（arXiv:2605.19282 §4 & Appendix C）推导并实测了 SFT 与 GRPO 的每步梯度 SNR，指出三类放大方差的机制：
  1. **轨迹级稀疏监督与退化分组**：监督从逐 token 交叉熵退化为整条轨迹的标量奖励；当题目过难（成功率 $p \to 0$）或过易（$p \to 1$）时，组内采样奖励全同导致优势对比归零，有效信噪比随 $\kappa_g(p) \approx p(1-p)$ 骤降；
  2. **Off-policy 重要性采样放大方差**：策略 $\pi_\theta$ 偏离采样策略 $\pi_{\mathrm{old}}$ 时，单步梯度方差被放大 $(1 + \chi^2)$ 倍，其中 $\chi^2 = \mathbb{E}_{\pi_{\mathrm{old}}}[r_{i,t}^2] - 1$；
  3. **策略比率裁剪折损信号**：PPO/GRPO 裁剪率为 $\alpha$ 时，有效信噪比进一步衰减为 $(1 - \alpha)$ 倍。

在低 SNR 状态下，真实策略梯度 $\mathbf{S}_t$ 高度稀疏且集中在前少数主奇异方向上（低秩结构），而长尾中小奇异值主要由 Monte Carlo 采样方差与优势估计噪声 $\mathbf{E}_t$ 占据。此时 $\operatorname{msign}$ 按 $1/\sigma_i$ 把噪声主导的尾部子空间抬升到与主信号同等权重。即便工程实现采用 5 步 Newton-Schulz 或 Polar Express 近似——虽然在极小奇异值处有有限多项式衰减，但为加速预训练尾部拉升而设计的陡峭原点斜率（$a_1 \in [3.44, 8.29]$，如第 2.2 节表所示，可将 $10^{-3}$ 奇异值抬升至 $0.47\text{--}0.85$）——同样会显著放大中尾部噪声子空间的能量。

Ruan 等人（arXiv:2607.16169）在 Qwen2.5-1.5B GRPO 上的更新谱诊断直接印证了这一现象：变换前的原始动量在 AdamW 与 Muon 下均为低秩，AdamW 实际施加更新的归一化稳定秩 $\bar{r}_{\mathrm{st}}(\mathbf{X}) = \|\mathbf{X}\|_F^2 / (\|\mathbf{X}\|_2^2 \min(m, n))$ 仅为 **$0.015$**，而 Muon 将其展平至 **$0.585\text{--}0.635$**，把更新能量铺满大量尾部方向。

第 6 节参考脚本构造了 $64 \times 64$ 可控矩阵 $\mathbf{M} = \mathbf{S} + \mathbf{E}$，对比「高秩高 SNR 预训练态（$r=56$，病态奇异值 $[0.2, 4.0]$，$\mathrm{SNR}=25$）」与「低秩低 SNR 稀疏 RL 态（$r=4$，奇异值 $[4.0, 2.5, 1.8, 1.2]$，$\mathrm{SNR}=1.0$）」下各谱映射算子的行为：

| 谱映射算子 | 预训练态 $\cos(\mathbf{D}, \operatorname{msign}(\mathbf{S}))$ | 预训练态噪声子空间能量占比 | RL 态 $\cos(\mathbf{D}, \mathbf{S})$ | RL 态噪声子空间能量占比 | 谱行为特征 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **原始动量 $\mathbf{M}$** | $0.754$ | $0.8\%$ | $0.711$ | $49.4\%$ | 保留原谱比例；预训练长尾受压制 |
| **精确 $\operatorname{msign}$（SVD）** | **$0.858$** | $17.9\%$ | **$0.218$** | **$94.6\%$** | 均匀拉齐到 $1$；低 SNR 下超九成能量落入噪声子空间 |
| **5 步 NS（Keller Jordan）** | $0.848$ | $17.0\%$ | $0.199$ | $95.1\%$ | 高原点斜率同样剧烈放大尾部噪声 |
| **5 步 NS（Polar Express）** | **$0.860$** | $16.7\%$ | $0.216$ | $94.5\%$ | 预训练逼近最优，但在低 SNR 态与精确 `msign` 同样放大噪声 |
| **奇异值裁剪 `mclip`（$\tau=2.0$）** | $0.818$ | $1.3\%$ | $0.538$ | $68.4\%$ | 仅截断超大奇异值，不将尾部小奇异值拉高到 $1$ |
| **高通 NS（Pion，2+3 步）** | $0.328$ | $0.1\%$ | **$0.907$** | **$10.3\%$** | 主动压制尾部噪声；但预训练态会误伤真实长尾特征 |

对照表清晰呈现了两类场景的结构反转：在预训练态，`msign` 与 5 步 Polar Express 将更新方向与理想谱预条件方向 $\operatorname{msign}(\mathbf{S})$ 的余弦相似度从 $0.754$ 提升至 $0.860$，且噪声子空间占比可控；而在低秩稀疏 RL 态，同一算子把更新方向与真实信号 $\mathbf{S}$ 的余弦相似度从 $0.711$ 拉低至 $0.199\text{--}0.218$，噪声子空间能量占比从 $49.4\%$ 飙升至 $94.5\%\text{--}95.1\%$。反之，高通 NS 在 RL 态将噪声能量压至 $10.3\%$，但在预训练态因滤除长尾特征导致与 $\operatorname{msign}(\mathbf{S})$ 的相似度跌至 $0.328$——说明预训练与 RL 对尾部奇异值的需求本身就是相反的。

### 4.2 幅值剥离与逐坐标方差衰减缺失：对比 AdamW 的稳态行为

除了尾部奇异值噪声放大，Muon 与 AdamW 在更新幅值与方差控制上的两处机制差异，在 RL 阶段同样会被放大：

1. **缺少逐坐标二阶矩方差阻尼**：AdamW 维护历史梯度平方的滑动平均 $\mathbf{v}_t$，对跨步反复震荡的高方差坐标除以 $\sqrt{\mathbf{v}_t} + \epsilon$ 自动缩小步长；Muon 为省去二阶矩显存只保留一阶动量，对高频噪声坐标缺乏逐元素历史方差惩罚。
2. **原始梯度幅值被完全剥离**：在 RL 训练中，若当前 batch 内大量分组奖励退化（全对或全错）或有效优势很弱，真实梯度整体幅值会自然变小。AdamW 在 $|\mathbf{m}_t| \ll \sqrt{\mathbf{v}_t}$ 时有效更新幅度随信号变弱而衰减；而 Muon 的 $\operatorname{msign}(\mathbf{M}_t)$（叠加 Match RMS 缩放后）把每一步的谱范数恒定锁定在 $1$ 附近、元素更新 RMS 锁定在 $\approx 0.2$ 左右——无论当前 batch 有效优势有多微弱、噪声占比有多高，模型依然迈出满额步长。

由于 RL 对策略分布的 KL 散度、输出熵以及推理格式（如结构标签、工具调用语法）高度敏感，持续向权重矩阵注入恒定幅值且频谱被均匀白化的噪声更新，很容易诱发 KL 尖峰、策略熵坍塌或格式崩坏。

### 4.3 预训练/后训练切换、公开实证与工程选型边界

综合近期论文与大模型技术报告的一手披露，Muon 在后训练与 RL 中的表现并非简单的「全盘失效」，而是存在明确的适用前提与边界条件：

1. **预训练—微调优化器失配（Moonlight & 苏剑林）**：
   Moonlight（arXiv:2502.16982 §3.5, Table 6–7）在 Moonlight-1.2T（`tulu-3-sft-mixture` 微调 2 epochs）上完整消融了四种「预训练 × SFT」优化器组合：`Muon-PT + Muon-SFT` 综合最优（MMLU `55.7` / HumanEval `57.3` / MBPP `55.6` / GSM8K `68.0`），但跨阶段切换时均出现明显退化（`AdamW-PT + Muon-SFT` 的 GSM8K 为 `62.1`，低于 `AdamW-PT + AdamW-SFT` 的 `64.6`；`Muon-PT + AdamW-SFT` 的 MMLU 跌至 `50.2`）。在由 AdamW 预训练的公开基座 `Qwen2.5-7B` 上直接改用 Muon 做 SFT，四项基准均略低于 AdamW（MMLU `70.8` vs `71.4`，HumanEval `77.4` vs `79.3`，MBPP `71.6` vs `71.9`，GSM8K `85.8` vs `89.8`）。苏剑林（`spaces.ac.cn/archives/10739`、`11416`）指出，Muon 满秩正交化更新会持续干预小奇异值分量、塑造出有效秩更高的权重结构，而 AdamW 预训练权重的有效秩相对偏低，两者在参数几何上的差异使跨阶段直接切换容易水土不服。
2. **前沿大模型技术报告的公开选型现状**：
   - **Kimi K2（arXiv:2507.20534 §3.2.4）**：预训练使用 MuonClip，**SFT 与 RL 阶段明确沿用 Muon**。需注意其同时满足三项强稳态前提：基座本身由 Muon 预训练（不存在 AdamW → Muon 失配）；RL 损失函数内置带 $\tau > 0$ 的二次对数比率正则项 $\left(r(x, y_i) - \bar{r}(x) - \tau \log\frac{\pi_\theta(y_i|x)}{\pi_{\mathrm{old}}(y_i|x)}\right)^2$ 强约束策略偏移；同时在 RL 目标中混入高质量语料的稠密 **PTX 辅助损失**（用逐 token 交叉熵梯度对冲稀疏奖励噪声），并配合长度预算控制与采样温度衰减。
   - **DeepSeek-V4（arXiv:2606.19348）、DeepSeek-V4.1-Flash（arXiv:2609.19969）与 Kimi K3（arXiv:2607.24653）**：三份报告均在**预训练**章节明确披露采用 Muon 及其变体（DeepSeek-V4 采用混合 NS 的 Muon；DeepSeek-V4.1-Flash 对 Query 引入 Head-wise Muon、对词表与输出头采用 Sinkhorn 平衡更新；Kimi K3 采用 Per-Head Muon + QK-Clip），但三者在后训练/RL 章节均**未公开披露** RL 阶段是否继续使用 Muon 或切回 AdamW。
3. **RL 专项实证的正反边界（Pion 与 Agentic RL 研究）**：
   - **单轮 RLVR 坍塌与高通修复（Fan et al., arXiv:2605.19282）**：在 Qwen3-1.7B / 4B（AdamW 预训练基座）上的 GRPO 与 GMPO（MATH500 与 GSM8K，共 8 组配置）实验中，默认 Muon **全部发生策略坍塌**（验证准确率掉至接近 $0$），而 AdamW 稳步上升。作者据此提出 **Pion**，用两阶段 **高通 NS（High-Pass NS）** 替换 Muon 的均匀白化：前 $k_p$ 步使用单调提升多项式 $f_p(\sigma) = 1.875\sigma - 1.25\sigma^3 + 0.375\sigma^5$，后 $k_s$ 步使用尾部抑制多项式 $f_s(\sigma) = 2.5\sigma^3 - 1.5\sigma^5$——因 $f_s'(0) = 0$ 消去了原点一次项，主奇异值锚定在 $1$ 而尾部噪声奇异值被压向 $0$，并可选 per-head 模式保护预训练注意力头分化。Pion 在同等迭代开销下消除坍塌并在 8 组设定中超过 AdamW；反向消融（低通镜像 `LPMuon`）同样无法训练，证实抑制尾部奇异值是关键所在。
   - **稀疏奖励 Agentic RL 的有效区间（Ruan et al., arXiv:2607.16169）**：在 ALFWorld（及 WebShop 迁移）上使用 Qwen2.5-Instruct（0.5B–3B）评测 GRPO / GiGPO / GraphGPO，结果表明 Muon 在 RL 中并非在任何配方下都必然发散。在共享低方差 KL 惩罚（系数 $0.01$）与 PPO 裁剪下，采用 Keller Jordan fan-in 缩放的高学习率 Muon（$3 \times 10^{-5}$，隐层更新 RMS 为 AdamW $10^{-6}$ 基线的 $3.53\times$）能在优化空间尚充裕时保持稳定，并提高后期成功率。但边界同样明确：按 $10\times$ 启发式选取的低学习率 Muon（$10^{-5}$）收益不稳定；调优学习率后的 AdamW 在 3B GraphGPO 上几乎追平高学习率 Muon；**当通过全预算 RMS 匹配对照将 Muon 隐层更新幅值对齐到 AdamW 时，其优势消失甚至弱于 AdamW**（GiGPO 对照中后期成功率 $0.255$ vs AdamW $0.384$，归一化 AUC $0.096$ vs $0.153$）。这说明该配方下的增益与 fan-in 缩放所承受的更大有效步长紧密绑定，而非均匀谱白化本身在低 SNR RL 中普适优于 AdamW。
4. **截断与裁剪谱替代路线（POME 与 `mclip` / MuCon）**：
   - **POME（Liu et al., arXiv:2510.06627）** 不改动训练循环，而是在后训练结束后对权重增量 $\Delta\mathbf{W} = \mathbf{W}_{\mathrm{ft}} - \mathbf{W}_{\mathrm{pre}}$ 做截断 SVD——均衡主奇异方向的同时直接裁掉噪声主导的尾部小奇异值，在 Qwen2.5-Math-7B / 72B RLHF（均分 $+0.7 / +0.8$）与 Dr.GRPO（均分 $+2.1$，AIME24 $43.3\% \to 46.7\%$）上取得稳定增益，从权重增量侧印证后训练尾部奇异值以噪声为主。
   - **`mclip`（苏剑林）与 MuCon（Albert Yi, arXiv:2605.26459）** 将 $\operatorname{msign}$ 替换为 $\operatorname{mclip}_\tau(\mathbf{M}) = \mathbf{U}\operatorname{diag}(\min(\sigma_i, \tau))\mathbf{V}^\top$（向谱范数球 $\{\mathbf{X}: \|\mathbf{X}\|_2 \le \tau\}$ 的 Frobenius 投影），只压住超过阈值 $\tau$ 的异常大奇异值，不强行抬升 $\sigma_i \le \tau$ 的小奇异值。不过 `MuCon` 也指出，免 SVD 矩阵函数逼近在奇异值落于阈值 $\tau$ 附近时存在病态条件数，实际部署仍需配合边界正则化或稳定谱原语。

> [!TIP] 工程选型建议：预训练与 RL 阶段的优化器边界
> - **默认稳健方案（RL 切回 AdamW）**：若基座由 AdamW 预训练（绝大多数开源权重），或处于单轮 RLVR、小 batch、高方差稀疏奖励设定，RL 阶段优先采用 AdamW，规避跨优化器失配与尾部噪声放大。
> - **若在 RL 尝试 Muon 或谱优化器，需同时配套四项约束**：（1）优先在 Muon 预训练基座上延续；（2）开启显式 KL 正则化与严格比率裁剪，增大有效 rollout batch、过滤零优势退化组，必要时混入稠密 PTX / SFT 辅助损失；（3）对注意力投影采用按头切分（Per-Head），并在小规模验证集上监控响应裁剪率、策略熵与格式合规率，避免直接照搬预训练学习率换算经验；（4）优先考虑不抬升尾部小奇异值的替代谱算子（如高通 NS 的 Pion、`mclip` / MuCon 或后处理截断 POME）。

## 5. 分布式训练中的 Muon 通信架构与负载均衡

在单卡或小规模数据并行中，Muon 只需几十行代码即可运行；进入多维并行（TP + PP + EP + DP/ZeRO-1/FSDP）后，参数分片与全局正交化之间的冲突开始主导系统设计。

### 5.1 全局矩阵耦合：为何不能在分片上直接做 Newton-Schulz

分布式训练框架（ZeRO-1、FSDP2、TP）将参数、梯度与优化器状态切分到多张卡上，使单卡显存随并行度线性下降。AdamW 与切分天然兼容，因为它的计算完全逐元素可分。

Muon 的 $\operatorname{msign}(\mathbf{M})$ 是**全局非线性矩阵算子**，每一行与每一列都通过 Frobenius 范数 $\|\mathbf{M}\|_F$ 和 Gram 矩阵 $\mathbf{X}\mathbf{X}^\top$ 深度耦合。假设矩阵 $\mathbf{M}$ 按行切分为 $P$ 块 $\mathbf{M}_0, \dots, \mathbf{M}_{P-1}$：

$$
\operatorname{msign}\!\left(\begin{bmatrix} \mathbf{M}_0 \\ \vdots \\ \mathbf{M}_{P-1} \end{bmatrix}\right) \;\neq\; \begin{bmatrix} \operatorname{msign}(\mathbf{M}_0) \\ \vdots \\ \operatorname{msign}(\mathbf{M}_{P-1}) \end{bmatrix}
$$

第 6 节的数值验证表明：将一个 $128 \times 128$ 矩阵沿行均分为 4 份各自运行 5 步 Polar Express 后拼接，结果与完整矩阵正交化的相对 Frobenius 偏差达 **$52.5\%$**，全局正交误差从 $0.172$ 升至 $0.903$。因此，分布式 Muon 的设计目标很明确：在保留低显存分片存储的前提下，以尽量小的通信量和无重复计算的方式完成每个完整逻辑矩阵的正交化。

### 5.2 张量并行（TP）域内的四种处理模式

当二维线性层开启张量并行（ColumnParallel 按行切、RowParallel 按列切）时，单个逻辑矩阵被切散在 TP 组内各卡上。核对 `NVIDIA/Megatron-LM`（`9c48e9786a`，`megatron/core/optimizer/emerging_optimizers.py` 与 `layer_sharded_muon.py`），当前开源主干提供了四类 TP 处理模式：

| TP 模式 | 通信原语与频次 | 数学等价性 | 计算冗余 | 典型适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **`blockwise`** | 无 TP 通信 | **近似**（仅在局部切片独立做 NS） | 无 | TP 切分恰好对齐独立逻辑块（如分组注意力的独立头组），或通信极受限时的近似折中 |
| **`duplicated`** | 每参数 1 次 TP `AllGather`（BF16） | **严格等价** | $\text{TP}\times$ 冗余（各 TP rank 重复算同一完整矩阵） | 中小矩阵、高带宽节点内 NVLink 场景，实现简单 |
| **`distributed`** | 每步 NS 内对 $s \times s$ Gram 矩阵做 `AllReduce`（$T$ 次） | **严格等价** | 局部乘法分摊，$s \times s$ 规约共享 | 极端长宽比矩阵（$l \gg s$），通信量 $T \cdot 2s^2$ 小于单次 `AllGather` 的 $s \cdot l$ |
| **`layer_sharded`**（`LayerShardedMuon`） | 双向 `all_to_all`（汇聚到单 Home Rank → 算完散回） | **严格等价** | **零冗余**（每矩阵仅 1 张卡算 NS） | 大 TP 或 `GTP_remat × TP` 组合域，消除 $\text{TP}\times$ 重复 NS 计算 |

Megatron-LM 在 `tp_mode="auto"` 下内置了解析代价模型（`_select_tp_mode`），针对每个权重形状 $(m, n)$ 对比 `duplicated` 与 `distributed` 的「计算时间 + 通信时间」之和：

- `duplicated` 搬运字节数为 $m n \cdot \text{elem\_size} \cdot \frac{\text{TP}-1}{\text{TP}}$，算力为完整矩阵 $T$ 步 NS；
- `distributed` 搬运字节数为 $T \cdot 2 n^2 \cdot \text{elem\_size} \cdot \frac{\text{TP}-1}{\text{TP}}$（按窄边 $n$ 做 $T$ 次 Gram 规约），局部大矩阵乘按 $m / \text{TP}$ 分摊。

跨节点低带宽时优先选单次 `AllGather` 的 `duplicated` 避免多轮小消息延迟，节点内 NVLink 充裕且矩阵极宽时则偏向 `distributed`；若权重数量充足且需彻底去冗余，则交由 `LayerShardedMuon` 通过双向 `All-to-All` 将不同权重分散给不同 TP Home Rank 并行计算。

### 5.3 数据并行（DDP / ZeRO-1 / FSDP）下的整矩阵还原与 Owner 分派

从单机 DDP 到 ZeRO-1、FSDP2 与 HSDP，数据并行维度的 Muon 实现演化出四类常见架构：

#### 路线一：纯 DDP 参数级 Owner 轮转（`KellerJordan/Muon`）

在未开启优化器状态分片的纯 DDP 下，反向传播结束后每张卡都已通过 `AllReduce` 持有全部完整梯度。如果所有 DP rank 都对全部参数执行 NS，会造成 $P\times$ 重复计算。`KellerJordan/Muon`（`muon.py`）的解法极为简洁：将所有 Muon 参数按尺寸降序排列，每次取连续 $P$ 个参数，第 $r$ 号卡只负责更新第 $\text{base} + r$ 个参数的动量与 NS，随后发起一次 `dist.all_gather` 将更新后的权重同步给全员。该方案实现不到 20 行，消除了 $(P-1)/P$ 的冗余计算，但每张卡仍需常驻全量参数与动量（$O(\Psi)$ 显存）。

#### 路线二：扁平 Buffer ZeRO-1 与 Moonlight Distributed Muon

当模型进入百亿/千亿规模，必须通过 ZeRO-1 将主权重与优化器状态切分到 $P$ 张 DP 卡上（显存降至 $O(\Psi / P)$；相比维护一阶矩和二阶矩的 AdamW，Muon 只需保存一份动量缓冲，优化器状态显存直接减半）。

经典 Megatron 风格的 `DistributedOptimizer` 将同类型参数拼接到一块连续的一维扁平 Buffer 中，再按字节均匀切成 $P$ 段分给各 DP rank。这种布局对 AdamW 零开销，但**切分边界经常落在某个二维矩阵中间**，导致同一个逻辑矩阵被拆散到相邻两张或多张 DP 卡上。

Moonlight（arXiv:2502.16982 §2.3 & Alg 1）提出了基于 ZeRO-1 的 **Distributed Muon**：

1. 反向结束后按标准 ZeRO-1 对 FP32 梯度执行 `Reduce-Scatter`，各卡在本地分片上完成动量更新并转为 BF16；
2. 对被 DP 边界切开的逻辑矩阵，沿 DP 组发起 **BF16 `Gather`**，重构出完整二维动量矩阵；
3. 执行 5 步 BF16 Newton-Schulz，截取出属于本地主权重区间的那一段更新方向，应用解耦权重衰减与步进；
4. 按标准 ZeRO-1 对更新后的参数执行 `All-Gather`。

从通信总量看，经典 FP32 通信口径的 ZeRO-1 AdamW 每参数需传输 $4\text{ B}$（梯度 Reduce-Scatter）$+ 4\text{ B}$（参数 All-Gather）$= 8\text{ B}$；Distributed Muon 仅对跨边界局部参数增加至多 $2\text{ B}$ 的 BF16 `Gather`，因此总通信量被严格限制在 ZeRO-1 AdamW 的 **$(1, 1.25]\times$** 区间内。

但工程实践表明，扁平 Buffer 还原路径有两类明显短板需要注意：

- **冗余计算隐患**：如果一个跨界矩阵的片段落在多张 DP 卡上，且每张持有片段的卡都各自执行 `Gather` 并独立计算完整 NS 再丢弃非本地行，就会重新引入重复 NS 计算；
- **同步暴露与长尾倾斜**：如果先做完一轮同步 `AllGather` 重建，再按简单取模（如 `batch_idx % dp_size`）指派计算 rank，最后同步 `Broadcast` 回写，那么整段重分布与广播耗时完全暴露在优化器关键路径上无法被计算掩盖，且大矩阵与小矩阵负载不均时，其余 rank 必须在 `Broadcast` 处空等最慢的计算 rank。

#### 路线三：整矩阵持久归属 vs 存储—计算解耦（Megatron-LM 与 TorchTitan）

为同时消除边界切裂、重复计算与通信暴露，Megatron-LM 与 TorchTitan 采用了两条不同的架构路线：

1. **整矩阵边界对齐与持久归属（Megatron-LM `LayerWiseDistributedOptimizer` & `TensorAtomic`）**：
   在 `NVIDIA/Megatron-LM`（`9c48e9786a`，`layer_wise_optimizer.py` 与 `megatron_fsdp/src/docs/muon.md`）中，`tag_params_for_buffer_routing` 会在 DDP 构造 Buffer 前把所有 2D Muon 权重与非 Muon 参数分流：Embedding、Bias 和 Norm 留在传统字节级 `DistributedOptimizer` 中，而 2D Muon 矩阵进入按完整张量对齐的 LayerWise Buffer，每个完整矩阵的梯度、动量与 FP32 主权重持久归属单个 DP owner rank。这样一来，优化器步内无需跨卡通信，也没有重复 NS 计算或临时缓冲显存峰值；代价是前反向 `AllGather` / `Reduce-Scatter` 的各卡段长略微不均（取决于整张量贪心装箱平衡度），且要求单实例 DP 归属（`num_distributed_optimizer_instances == 1`）。
2. **存储—计算解耦 + FLOPs 贪心选主 + 异步流水重叠（Megatron `MFSDP v2 FsdpMuon` & TorchTitan `DistMuon + FlexShard`）**：
   另一条路线保留前反向高度均衡的行/块分片存储（`RowAtomic` / `BlockAtomic` 或 FSDP2 `Shard(0)`），仅在优化器 `step()` 期间临时解耦计算布局：
   - **Megatron `MFSDP v2 FsdpMuon`**：对完整落在单卡的参数零通信直算；仅对跨卡分裂矩阵，由 `owner_planning.py` 按估算 NS 算力在持有片段的 rank 间贪心选出唯一计算 owner，通过异步点对点（P2P）`Gather` / `Scatter` 仅搬运远端碎片，并用滑动窗口 `num_groups_in_flight` 让下一组的 `Gather` 与上一组的 `Scatter` 重叠当前组的 NS 计算。
   - **TorchTitan `DistMuon` + `FlexShard`**：在构造期按单矩阵 NS 算力 $T \cdot s^2(2l + s)$ 降序贪心分配 `Owned()` 计算 owner 或按 `BlockShard` 分配完整逻辑块，运行期将多个参数打成 `Bucket`，在双流双槽流水线上用双向打包 `all_to_all_single`（`storage → compute` 与 `compute → storage`）实现稳态三级通算重叠，步末立即回收临时缓冲显存（完整调用链与时序图见 [TorchTitan FSDP2 + DistMuon + FlexShard 拆解](#/post/torchtitan-fsdp2-distmuon-flexshard)）。

![分布式 Muon 在 TP 与 DP/ZeRO 维度下的整矩阵还原、Owner 均衡分派与通信流对比](./assets/muon-distributed-comm-patterns.svg)

下表横向对比四类分布式 Muon 方案的核心系统权衡（设 DP 度为 $P$、二维参数总元素数为 $\Psi$）：

| 对比维度 | 纯 DDP Owner 轮转（`KellerJordan/Muon`） | 扁平 Buffer ZeRO-1（Moonlight 算法） | 整矩阵持久归属（Megatron `LayerWise` / `TensorAtomic`） | 存储—计算解耦（Megatron `MFSDP FsdpMuon` / TorchTitan `FlexShard`） |
| :--- | :--- | :--- | :--- | :--- |
| **常驻优化器显存** | $O(\Psi)$（每卡全量参数） | $O(\Psi / P)$（1 份动量，为 AdamW 一半） | $O(\Psi / P)$（整矩阵装箱，略有余量） | $O(\Psi / P)$（严格均分，步末释放临时缓冲） |
| **优化器步通信原语** | 更新后 `AllGather` 权重 | 跨界参数 BF16 `Gather`（总通信 $\le 1.25\times$ AdamW） | **零通信**（完整矩阵已常驻 owner） | 异步 P2P `Gather/Scatter` 或双向打包 `all_to_all_single` |
| **NS 计算冗余** | 零冗余 | 取决于是否按参数去重；跨界各算则有冗余 | **零冗余** | **零冗余**（按 NS FLOPs 贪心负载均衡） |
| **前反向平衡度** | 完美对称 | 完美对称（按字节均切） | 轻度不均（受最大单矩阵粒度约束） | 完美对称（不改持久分片） |
| **通算重叠与多维支持** | 简单串行，仅单维 DP | 需手工交错 Gather 与 NS | 无需步内重叠；依赖单实例 DP | 内置多槽/飞行窗口流水；原生适配 TP/EP/不等长逻辑块 |

#### 工程补充：批量化 NS 与 HSDP 复制域去冗余

在任意分布式通信架构之上，还有两项与具体框架解耦的通用优化手段：

1. **同形状参数批量化 NS（Batched NS）**：Transformer 各层的同类型权重（如不同层的 `wo`、或 MoE 的多个专家矩阵 `[E, R, C]`）形状一致。逐参数循环调用 NS 会触发 $O(N)$ 次小矩阵 GEMM 启动开销且难以打满 Tensor Core；将同形状矩阵堆叠为 3D 张量 `[B, R, C]` 并使用 `torch.baddbmm`（或批量 SYRK 内核）执行批量 NS，可将启动开销压到 $O(1)$ 并显著提升算力利用率（但需按单批总元素上限分桶，防止瞬时临时显存触发 OOM）。
2. **HSDP 复制域（Replicate Domain）状态与计算去冗余**：在混合分片数据并行（HSDP = 节点内 `shard` × 节点间 `replicate`）下，跨节点的 $R$ 个复制副本持有相同的模型参数切片。如果每个复制副本各自维护 FP32 主权重、动量并重复执行 NS，会造成 $R\times$ 的显存与算力浪费。通过在 `replicate` 域内按参数大小贪心指定唯一 owner 持有 FP32 主权重与优化器状态（反向阶段仍收集全员梯度确保 `grad_norm` 语义一致），仅由 owner 执行 Muon 更新再通过打包 `Broadcast` 同步更新后的低精度模型参数，即可将复制域内的主权重显存与 NS 算力均压缩至 $1/R$。

## 6. 最小可验证 Python / NumPy 参考实现

下面的独立脚本仅依赖 `numpy`，无需 GPU 或分布式集群即可直接运行。它完整复现并断言了本文的六组核心数值性质：

1. **5 步多项式 `msign` 精度对照（FP32 与模拟 BF16）**：在 $64 \times 64$、条件数 $\kappa = 10^3$ 的病态矩阵上对比经典 Padé、Keller Jordan、Modded-NanoGPT 与 Polar Express 相对精确 SVD 的奇异值分布与误差；
2. **Match RMS 跨形状一致性**：验证 `[64, 64]`、`[64, 256]`、`[256, 64]` 与 `[16, 64]` 四种形状下裸 `msign` RMS 严格满足 $1/\sqrt{\max(A, B)}$，乘以 $0.2\sqrt{\max(A, B)}$ 后统一对齐到 $\approx 0.20$；
3. **解耦权重衰减谱范数上界**：在最坏对抗同向更新下验证 $\|\mathbf{W}_t\|_2$ 精确收敛到理论渐近上界 $\alpha / \lambda$；
4. **MLA 每头 QK-Clip 精准缩放**：验证仅超阈值头的非位置与 RoPE 点积幅值按 $\gamma_h = \tau / S_{\max}^h$ 等比收缩，正常头保持完全不变；
5. **分片局部 NS 失效反例**：定量验证将 $128 \times 128$ 矩阵沿行均分为 4 份各自运行 NS 后拼接，与完整矩阵 NS 的相对 Frobenius 偏差达 $52.5\%$ 且全局正交性严重退化；
6. **预训练高 SNR vs RL 低 SNR 尾部噪声放大对照**：构造 $\mathbf{M} = \mathbf{S} + \mathbf{E}$，对比高秩高 SNR 预训练态与低秩低 SNR 稀疏 RL 态下原始动量、精确 `msign`、5 步 NS（Keller Jordan / Polar Express）、`mclip` 与 Pion 高通 NS 的信号余弦相似度及噪声子空间能量占比。

```python title="muon_reference_verify.py"
"""Minimal NumPy verification of Muon math, NS/Polar Express, Match-RMS, QK-Clip, sharded NS error, and RL low-SNR noise amplification."""

from __future__ import annotations

import math
import numpy as np

# 1. Verified 5-step quintic polynomial coefficient sets
CLASSICAL_NS5 = [(1.875, -1.25, 0.375)] * 5
KELLER_JORDAN_NS5 = [(3.4445, -4.7750, 2.0315)] * 5
MODDED_NANOGPT_NS5 = [
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
]
# Polar Express (arXiv:2505.16932, Listing 1) degree-5 coeffs for l=1e-3, T=5
_PE_RAW = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
]
POLAR_EXPRESS_5 = [
    (a / 1.01, b / (1.01**3), c / (1.01**5)) for a, b, c in _PE_RAW[:-1]
] + [_PE_RAW[-1]]
# Pion High-Pass NS (arXiv:2605.19282, Eqs. 7-8): 2 Promotion + 3 Suppression steps
PION_HIGH_PASS_5 = [(1.875, -1.25, 0.375)] * 2 + [(0.0, 2.5, -1.5)] * 3


def to_bf16_sim(x: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE bfloat16 via round-to-nearest-even."""
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def exact_msign_svd(mat: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """Exact matrix sign function U V^T via reduced SVD."""
    u, s, vt = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    mask = s > tol * (s[0] if s.size else 1.0)
    return (u[:, mask] @ vt[mask, :]).astype(np.float32)


def exact_mclip_svd(mat: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Exact singular-value clipping U diag(min(sigma, tau)) V^T via SVD."""
    u, s, vt = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    return (u @ np.diag(np.minimum(s, tau)) @ vt).astype(np.float32)


def poly_msign(
    mat: np.ndarray,
    coeffs: list[tuple[float, float, float]],
    *,
    bf16: bool = False,
    norm_safety: float = 1.0,
    eps: float = 1e-7,
) -> np.ndarray:
    """Quintic polynomial iteration for msign(M) with wide-matrix transpose."""
    cast = to_bf16_sim if bf16 else (lambda a: a.astype(np.float32, copy=False))
    x = cast(mat.astype(np.float32, copy=True))
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    denom = float(np.linalg.norm(x)) * norm_safety + eps
    x = cast(x / denom)
    for a, b, c in coeffs:
        gram = cast(x @ x.T)
        gram2 = cast(gram @ gram)
        b_mat = cast(b * gram + c * gram2)
        x = cast(a * x + cast(b_mat @ x))
    return x.T if transposed else x


def muon_step_match_rms(
    w: np.ndarray,
    grad: np.ndarray,
    mom: np.ndarray,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.1,
    beta: float = 0.95,
    nesterov: bool = True,
    matched_rms: float = 0.2,
    coeffs: list[tuple[float, float, float]] = POLAR_EXPRESS_5,
    norm_safety: float = 1.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single Muon update with Moonlight Match-RMS scaling and decoupled weight decay."""
    mom_new = beta * mom + (1.0 - beta) * grad
    ns_in = (1.0 - beta) * grad + beta * mom_new if nesterov else mom_new
    orth = poly_msign(ns_in, coeffs, bf16=True, norm_safety=norm_safety)
    rows, cols = w.shape
    scale = matched_rms * math.sqrt(max(rows, cols))
    scaled_update = scale * orth
    w_new = w * (1.0 - lr * weight_decay) - lr * scaled_update
    return w_new, mom_new, scaled_update


def qk_clip_mla(
    w_qc: np.ndarray,
    w_kc: np.ndarray,
    w_qr: np.ndarray,
    s_max_per_head: np.ndarray,
    tau: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-head MLA QK-Clip (Kimi K2 Alg. 1): scale unshared Q/K weights when S_max^h > tau."""
    w_qc_out, w_kc_out, w_qr_out = w_qc.copy(), w_kc.copy(), w_qr.copy()
    for h, s_max in enumerate(s_max_per_head):
        if s_max > tau:
            gamma = tau / float(s_max)
            w_qc_out[h] *= math.sqrt(gamma)
            w_kc_out[h] *= math.sqrt(gamma)
            w_qr_out[h] *= gamma
    return w_qc_out, w_kc_out, w_qr_out


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Frobenius cosine similarity between two matrices."""
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def noise_subspace_energy(d: np.ndarray, u_sig: np.ndarray, v_sig: np.ndarray) -> float:
    """Fraction of squared Frobenius norm falling outside the true signal subspace."""
    proj = (u_sig @ (u_sig.T @ d @ v_sig)) @ v_sig.T
    perp = d - proj
    return float(np.sum(perp**2) / (np.sum(d**2) + 1e-12))


def verify_all() -> None:
    rng = np.random.default_rng(2026)

    # 1. Ill-conditioned 64x64 matrix (sigma in [1e-3, 1])
    u, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    v, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    mat = (u @ np.diag(np.geomspace(1.0, 1e-3, 64)) @ v.T).astype(np.float32)
    ref = exact_msign_svd(mat)

    err_kj = float(np.linalg.norm(poly_msign(mat, KELLER_JORDAN_NS5, bf16=True) - ref) / np.linalg.norm(ref))
    err_pe = float(
        np.linalg.norm(poly_msign(mat, POLAR_EXPRESS_5, bf16=True, norm_safety=1.01) - ref)
        / np.linalg.norm(ref)
    )
    assert err_pe < err_kj < 0.35
    print(f"[PASS] BF16 msign rel_frob_err: KellerJordan={err_kj:.3f}, PolarExpress={err_pe:.3f}")

    # 2. Match-RMS consistency across shapes
    for shape in [(64, 64), (64, 256), (256, 64), (16, 64)]:
        w = rng.standard_normal(shape).astype(np.float32) * 0.02
        g = rng.standard_normal(shape).astype(np.float32)
        raw_rms = float(np.sqrt(np.mean(exact_msign_svd(g) ** 2)))
        assert abs(raw_rms - 1.0 / math.sqrt(max(shape))) < 1e-6
        _, _, upd = muon_step_match_rms(w, g, np.zeros_like(w))
        matched_rms = float(np.sqrt(np.mean(upd**2)))
        assert 0.17 < matched_rms < 0.23
        print(f"[PASS] shape={shape}: raw_rms={raw_rms:.4f}, match_rms={matched_rms:.4f}")

    # 3. Decoupled weight decay spectral norm upper bound
    w = rng.standard_normal((32, 32)).astype(np.float32) * 0.02
    lr, wd, alpha = 0.05, 0.2, 0.2 * math.sqrt(32)
    fixed_dir = exact_msign_svd(rng.standard_normal((32, 32)).astype(np.float32))
    for _ in range(1500):
        w = w * (1.0 - lr * wd) - lr * alpha * fixed_dir
    w_spec = float(np.linalg.norm(w, ord=2))
    assert abs(w_spec - alpha / wd) < 1e-3
    print(f"[PASS] Weight decay spectral bound: ||W||_2={w_spec:.4f} == alpha/wd={alpha / wd:.4f}")

    # 4. Per-head MLA QK-Clip
    w_qc = rng.standard_normal((4, 32, 32)).astype(np.float32)
    w_kc = rng.standard_normal((4, 32, 32)).astype(np.float32)
    w_qr = rng.standard_normal((4, 16, 16)).astype(np.float32)
    s_max = np.array([45.0, 250.0, 88.0, 400.0], dtype=np.float32)
    w_qc2, w_kc2, w_qr2 = qk_clip_mla(w_qc, w_kc, w_qr, s_max, tau=100.0)
    assert np.allclose(w_qc2[0], w_qc[0]) and np.allclose(w_qc2[2], w_qc[2])
    c_ratio = float(np.linalg.norm(w_qc2[1] @ w_kc2[1].T) / np.linalg.norm(w_qc[1] @ w_kc[1].T))
    r_ratio = float(np.linalg.norm(w_qr2[1]) / np.linalg.norm(w_qr[1]))
    assert abs(c_ratio - 0.4) < 1e-5 and abs(r_ratio - 0.4) < 1e-5
    print(f"[PASS] MLA QK-Clip head 1: content_scale={c_ratio:.4f}, rotary_scale={r_ratio:.4f}")

    # 5. Sharded local NS != Full-matrix NS
    g_full = rng.standard_normal((128, 128)).astype(np.float32)
    full_ns = poly_msign(g_full, POLAR_EXPRESS_5, norm_safety=1.01)
    local_ns = np.concatenate(
        [poly_msign(s, POLAR_EXPRESS_5, norm_safety=1.01) for s in np.split(g_full, 4, axis=0)],
        axis=0,
    )
    rel_err = float(np.linalg.norm(local_ns - full_ns) / np.linalg.norm(full_ns))
    orth_full = float(np.linalg.norm(full_ns.T @ full_ns - np.eye(128)) / math.sqrt(128))
    orth_local = float(np.linalg.norm(local_ns.T @ local_ns - np.eye(128)) / math.sqrt(128))
    assert rel_err > 0.4 and orth_local > 4.0 * orth_full
    print(
        f"[PASS] 4-way row-sharded local NS vs full NS: rel_frob_err={rel_err:.3f}, "
        f"orth_err(full)={orth_full:.3f} vs orth_err(sharded)={orth_local:.3f}"
    )

    # 6. Pre-training high-SNR dense vs RL low-SNR sparse noise amplification
    rng_snr = np.random.default_rng(2026)
    u_all, _ = np.linalg.qr(rng_snr.standard_normal((64, 64)))
    v_all, _ = np.linalg.qr(rng_snr.standard_normal((64, 64)))

    # Regime A: Pre-training (rank=56 ill-conditioned signal, SNR=25)
    u_pt, v_pt = u_all[:, :56], v_all[:, :56]
    s_pt = (u_pt @ np.diag(np.geomspace(4.0, 0.2, 56)) @ v_pt.T).astype(np.float32)
    e_pt = rng_snr.standard_normal((64, 64)).astype(np.float32)
    e_pt *= float(np.linalg.norm(s_pt) / (math.sqrt(25.0) * np.linalg.norm(e_pt)))
    m_pt = s_pt + e_pt
    s_pt_orth = exact_msign_svd(s_pt)
    pt_raw_cos = cosine_sim(m_pt, s_pt_orth)
    pt_pe_cos = cosine_sim(poly_msign(m_pt, POLAR_EXPRESS_5, norm_safety=1.01), s_pt_orth)
    pt_hp_cos = cosine_sim(poly_msign(m_pt, PION_HIGH_PASS_5), s_pt_orth)
    assert pt_pe_cos > pt_raw_cos and pt_hp_cos < 0.4

    # Regime B: RL sparse (rank=4 signal, SNR=1.0)
    u_rl, v_rl = u_all[:, :4], v_all[:, :4]
    s_rl = (u_rl @ np.diag(np.array([4.0, 2.5, 1.8, 1.2])) @ v_rl.T).astype(np.float32)
    e_rl = rng_snr.standard_normal((64, 64)).astype(np.float32)
    e_rl *= float(np.linalg.norm(s_rl) / np.linalg.norm(e_rl))
    m_rl = s_rl + e_rl

    rl_msign = exact_msign_svd(m_rl)
    rl_pe = poly_msign(m_rl, POLAR_EXPRESS_5, norm_safety=1.01)
    rl_mclip = exact_mclip_svd(m_rl, tau=2.0)
    rl_hp = poly_msign(m_rl, PION_HIGH_PASS_5)

    assert cosine_sim(rl_msign, s_rl) < 0.25 and noise_subspace_energy(rl_msign, u_rl, v_rl) > 0.9
    assert cosine_sim(rl_pe, s_rl) < 0.25 and noise_subspace_energy(rl_pe, u_rl, v_rl) > 0.9
    assert cosine_sim(rl_mclip, s_rl) > 2.0 * cosine_sim(rl_msign, s_rl)
    assert noise_subspace_energy(rl_mclip, u_rl, v_rl) < noise_subspace_energy(rl_msign, u_rl, v_rl) - 0.2
    assert cosine_sim(rl_hp, s_rl) > 0.85 and noise_subspace_energy(rl_hp, u_rl, v_rl) < 0.15
    print(
        f"[PASS] Pretrain cos(D,msign(S)): raw={pt_raw_cos:.3f}, PolarExpress={pt_pe_cos:.3f}, PionHP={pt_hp_cos:.3f}"
    )
    print(
        f"[PASS] RL low-SNR cos(D,S) / noise_energy: raw={cosine_sim(m_rl, s_rl):.3f}/{noise_subspace_energy(m_rl, u_rl, v_rl):.3f}, "
        f"msign={cosine_sim(rl_msign, s_rl):.3f}/{noise_subspace_energy(rl_msign, u_rl, v_rl):.3f}, "
        f"mclip={cosine_sim(rl_mclip, s_rl):.3f}/{noise_subspace_energy(rl_mclip, u_rl, v_rl):.3f}, "
        f"PionHP={cosine_sim(rl_hp, s_rl):.3f}/{noise_subspace_energy(rl_hp, u_rl, v_rl):.3f}"
    )


if __name__ == "__main__":
    verify_all()
```

## 7. 参考文献

1. Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, Jeremy Bernstein. **[Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)**. Blog Post, Dec 2024; official code **[`KellerJordan/Muon` @ `f98f1cacc0`](https://github.com/KellerJordan/Muon/tree/f98f1cacc0)**. — 提出 Muon 算法、五步五次 Newton-Schulz 迭代系数、FLOPs 开销分析及纯 DDP 参数级 Owner 轮转实现。
2. Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. **[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)**. arXiv:2502.16982, 2025; companion repository **[`MoonshotAI/Moonlight` @ `c2ad5b20c6`](https://github.com/MoonshotAI/Moonlight/tree/c2ad5b20c6)**. — 验证 Muon 的 2× 预训练计算效率，提出解耦权重衰减、Match RMS 缩放（$0.2\sqrt{\max(A, B)}$）、奇异值熵分析、预训练—SFT 优化器切换消融（§3.5）与基于 ZeRO-1 的 Distributed Muon。
3. Noah Amsel, David Persson, Christopher Musco, Robert M. Gower. **[The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm](https://arxiv.org/abs/2505.16932)**. arXiv:2505.16932 (ICLR 2026), 2025. — 证明贪心逐阶 minimax 奇多项式组合的全局最优性，并提出面向 BF16 数值稳定性的 $1.01$ 安全因子与下界缓冲机制。
4. Essential AI: Ishaan Shah, Anthony M. Polloreno, Karl Stratos, et al. **[Practical Efficiency of Muon for Pretraining](https://arxiv.org/abs/2505.02222)**. arXiv:2505.02222, 2025. — 系统分析 Muon 超越临界批量后仍保持数据效率的特性，以及与 $\mu$P 的结合实践。
5. Kimi Team. **[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)**. arXiv:2507.20534, 2025. — 在万亿参数 MoE（15.5T tokens）预训练中提出 MuonClip 与面向 MLA 的每头 QK-Clip 稳态控制机制，并披露在 SFT 与 RL 阶段配合二次 $\tau$-KL 正则项与 PTX 辅助损失继续使用 Muon。
6. Chongyu Fan, Gaowen Liu, Mingyi Hong, Ramana Rao Kompella, Sijia Liu. **[Rethinking Muon Beyond Pretraining: Spectral Failures and High-Pass Remedies for VLA and RLVR](https://arxiv.org/abs/2605.19282)**. arXiv:2605.19282, 2026. — 理论推导并实测 SFT 与 GRPO 的每步梯度 SNR 差距，揭示默认 Muon 在 RLVR 下的尾部噪声放大与策略坍塌，并提出两阶段高通 NS 替代方案 Pion。
7. Kai Ruan, Jinghao Lin, Zihe Huang, Ziqi Zhou, Qianshan Wei, Xuan Wang, Hao Sun. **[When Does Muon Help Agentic Reinforcement Learning?](https://arxiv.org/abs/2607.16169)**. arXiv:2607.16169, 2026. — 在 ALFWorld / WebShop 稀疏奖励 Agentic RL 上系统界定 fan-in Muon 的有效步长区间、更新谱展平现象与全预算 RMS 匹配对照边界。
8. Yong Liu, Di Fu, Yang Luo, Zirui Zhu, Minhao Cheng, Cho-Jui Hsieh, Yang You. **[POME: Post Optimization Model Edit via Muon-style Projection](https://arxiv.org/abs/2510.06627)**. arXiv:2510.06627, 2025. — 通过对后训练权重差 $\Delta\mathbf{W}$ 施加截断 SVD 均衡主方向并裁除尾部噪声奇异值，在 RLHF 与 Dr.GRPO 模型上验证离线谱去噪收益。
9. Albert Yi. **[MuCon: Clipped Muon Updates for LLM Training](https://arxiv.org/abs/2605.26459)**. arXiv:2605.26459, 2026. — 研究以奇异值裁剪算子 $\operatorname{MClip}_\tau$ 替代极因子 `msign` 的 MuCon 变体，并剖析免 SVD 矩阵函数逼近在裁剪阈值附近面临的条件数病态问题。
10. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**（arXiv:2606.19348, 2026）与 **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)**（arXiv:2609.19969, 2026）；Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**（arXiv:2607.24653, 2026）. — 前沿超大规模模型在预训练阶段采用混合 NS Muon、Head-wise / Per-Head Muon 与 Sinkhorn 平衡更新的公开工程披露。
11. 苏剑林. **[Muon优化器赏析：从向量到矩阵的本质跨越](https://spaces.ac.cn/archives/10592)**（2024）、**[Muon续集：为什么我们选择尝试Muon？](https://spaces.ac.cn/archives/10739)**（2025）、**[Muon优化器指南：快速上手与关键细节](https://spaces.ac.cn/archives/11416)**（2025）. 科学空间（Scientific Spaces）. — 从谱范数最速下降、权重衰减平衡态、RMS 对齐、参数分工及预训练/微调有效秩失配角度系统梳理 Muon 理论与实践细节。
12. 苏剑林. **[msign算子的Newton-Schulz迭代（上）](https://spaces.ac.cn/archives/10922)** / **[（下）](https://spaces.ac.cn/archives/10996)**（2025）、**[通过msign来计算奇异值裁剪mclip（上）](https://spaces.ac.cn/archives/11006)** / **[（下）](https://spaces.ac.cn/archives/11024)**（2025）、**[基于流式幂迭代的Muon实现：1. 初识](https://spaces.ac.cn/archives/11654)**（2026）. 科学空间（Scientific Spaces）. — 剖析五次多项式系数优化、基于 `msign` 构造奇异值裁剪 `mclip` 及流式幂迭代扩展思路。
13. NVIDIA Megatron-LM Team. **[`NVIDIA/Megatron-LM` Optimizer & MFSDP Muon Source (`9c48e9786a`)](https://github.com/NVIDIA/Megatron-LM/tree/9c48e9786a/megatron/core/optimizer)**. GitHub Repository, 2026. — 本文核对的 `TensorParallelMuon`（`blockwise`/`duplicated`/`distributed`/`auto`）、`LayerShardedMuon`、`LayerWiseDistributedOptimizer`、`qk_clip.py` 及 `MFSDP v2 FsdpMuon` 上游实现。
14. PyTorch / TorchTitan Team. **[`pytorch/torchtitan` FlexShard & DistMuon Source (`dc6e0d7810`)](https://github.com/pytorch/torchtitan/tree/dc6e0d7810/torchtitan/distributed/flex_shard)**. GitHub Repository, 2026. — 本文对照的 FSDP2 存储—计算解耦与 `BlockShard`/`Owned` 双槽流水线参考实现（站内详述见 [FSDP2 遇上 Muon：TorchTitan 中 DistMuon 如何借助 FlexShard 解耦存储与计算](#/post/torchtitan-fsdp2-distmuon-flexshard)）。
