---
title: "Latent MoE 结构设计与训练稳定性分析"
subtitle: "围绕潜空间投影、All-to-All 通信与参数缩放权衡，对照 NVIDIA LatentMoE、Kimi K3 与 Megatron-LM 实现"
date: "2026-12-11"
updated: "2026-12-29"
category: "model-architecture"
keywords: ["Latent MoE", "MoE", "All-to-All", "SwiGLU", "Megatron"]
summary: "标准 MoE 在大专家并行下面临专家权重访存与 All-to-All 通信开销。本文结合 NVIDIA LatentMoE（arXiv:2601.18089）、Kimi K3（arXiv:2607.24653）与 Megatron-LM 源码，说明潜空间投影的结构边界与通信容量换算，并对比硬裁剪 SwiGLU、SiTU-GLU、聚合后 RMSNorm 与 Quantile Balancing 的稳定化机制。"
featured: false
---

混合专家模型（MoE）规模扩大后，单卡吞吐与延迟往往不受限于矩阵乘算力。真正占主导的是两类数据搬运。一类是低延迟解码阶段反复从 HBM 读取稀疏专家权重。另一类是大专家并行（EP）下，跨卡搬运完整隐藏维度的 `All-to-All` 通信。

NVIDIA 在 *LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts*（arXiv:2601.18089）中提出了一种潜空间路由结构。该方案不再把路由 token 按主干隐藏宽度 $d$ 送入专家并行通信和专家 FFN。相反，共享下投影先将 token 压到更窄的潜空间维度 $\ell < d$。`All-to-All` 分发、路由专家计算与聚合全部在潜空间完成，最后再由共享上投影还原回 $d$ 维主干。路由器和共享专家仍保留在原始 $d$ 维空间。省出的访存与通信预算可以投入到更大的总专家数 $N$ 和激活专家数 $K$ 上，以扩大组合表达空间。

当这套架构进入万亿参数稀疏训练阶段，新的稳定性挑战随之出现。Moonshot AI 在 *Kimi K3: Open Frontier Intelligence*（arXiv:2607.24653）中落地了 **Stable LatentMoE**，总参数达到 **2.78T**，激活参数为 **104.2B**，每层配置 **896 选 16 路由专家**。在这一规模下，潜空间连续矩阵乘链会放大激活幅值，近千个专家也让路由负载均衡更难维持。本文结合 arXiv:2601.18089、arXiv:2607.24653 与 `NVIDIA/Megatron-LM` 主干提交 `2906deb`（2026-12-11）的源码，分析 Latent MoE 的结构边界与参数通信换算。后文随后对比硬裁剪 SwiGLU 与 Kimi K3 的三项稳定化机制。

## 1. 标准 MoE 在大 EP 下的显存带宽与通信开销瓶颈

标准 MoE 层为每个输入 token $\mathbf{x} \in \mathbb{R}^{d}$ 计算门控分数并选出 $K$ 个路由专家。随后，跨卡分发、专家 FFN 计算和回传聚合全部停留在原始隐藏维度 $d$ 上。这种做法在低延迟服务和高吞吐训练/推理场景下都会触及带宽上限。

### 1.1 低延迟解码下的 HBM 权重访存瓶颈

在交互式低延迟推理的小 batch 解码阶段，分配到单个专家的平均 token 数为 $t_{\mathrm{exp}} = \frac{t_{\mathrm{total}} \cdot K}{N}$。该数值通常只有几十到几百。以 arXiv:2601.18089 的硬件建模为例，Qwen3-235B-A22B 采用 $d=4096, m=1536, N=128, K=8$，部署在 $\mathrm{EP}=64$ 的 NVIDIA GB200 上。单卡 FP4 峰值算力为 $F=10\text{ PFLOPs}$，HBM 带宽为 $\mathrm{BW}_{\mathrm{HBM}}=8\text{ TB/s}$，对应的算力与带宽拐点为：

$$
\frac{F}{\mathrm{BW}_{\mathrm{HBM}}} = 1250\text{ FLOPs/byte}
$$

对于规模为 $d \cdot m$ 的单专家线性层权重，FP4 下的单专家算术强度（Arithmetic Intensity）为：

$$
I = \frac{2 \cdot t_{\mathrm{exp}} \cdot d \cdot m}{d \cdot m + t_{\mathrm{exp}} \cdot (d + m)}
$$

代入上述尺寸求解 $I \ge 1250$，单专家 batch size 需要达到 $t_{\mathrm{exp}} \ge 1418$ 才能进入计算受限区。小 batch 解码远低于这一阈值，执行时间主要由从 HBM 搬运专家权重决定。对于无偏置 SwiGLU 专家（含 `gate`、`up`、`down` 三个矩阵），单个活跃专家的权重加载量正比于：

$$
P_{\mathrm{exp,std}} = 3 \cdot d \cdot m
$$

每多激活一个专家，HBM 权重读取量就随 $d \cdot m$ 线性增长。

### 1.2 高吞吐大 EP 下的 All-to-All 通信开销

当 batch size 足够大、专家 GEMM 进入计算受限区后，跨卡专家并行通信会迅速成为端到端主导项。设本地卡当前 batch 包含 $T = B \cdot S$ 个 token，每个 token 路由到 $K$ 个专家。标准 MoE 在 `All-to-All` Dispatch 和 Combine 阶段都搬运完整 $d$ 维向量，单向传输元素数正比于：

$$
V_{\mathrm{A2A,std}} \propto B \cdot S \cdot K \cdot d
$$

从单卡均摊视角统计，每卡驻留 $N/\mathrm{EP}$ 个专家，每专家处理 $t_{\mathrm{exp}}$ 个 token。单卡每层的 `All-to-All` 流量同样正比于 $(N/\mathrm{EP}) \cdot t_{\mathrm{exp}} \cdot d$。

想要同时压低权重访存（正比于 $d \cdot m$）和 `All-to-All` 通信（正比于 $K \cdot d$），直观思路是缩减 $K$、$m$ 或 $d$。但 arXiv:2601.18089 的分析表明，这三项维度的精度代价并不对称。

首先，有效非线性预算受限于 $U_{\mathrm{eff}} \propto K \cdot m$。单个 token 经由路由专家获得的有效非线性宽度正比于 $K \cdot m$。直接减小激活专家数 $K$ 或专家中间维度 $m$ 会削弱非线性表达能力，造成精度下降。

其次，隐藏维度 $d$ 存在任务本征秩下界 $r_{\mathrm{eff}}$。只要压缩后的路由输入输出维度满足 $\ell \ge r_{\mathrm{eff}}$，模型就能保留任务所需的有效自由度。只有当 $\ell < r_{\mathrm{eff}}$ 时，模型质量才会明显退化。

因此，在保持 $m$ 与主干宽度 $d$ 不变的前提下，Latent MoE 将**稀疏路由路径的输入输出接口从 $d$ 压缩至 $\ell = d / \alpha$**，其中 $\alpha = d/\ell > 1$ 为压缩比。这一改动可以同时降低专家权重访存与跨卡通信开销。

## 2. Latent MoE 的结构设计与维度边界

Latent MoE 只改写稀疏路由专家支路。Transformer 主干残差流宽度、注意力层、路由器与共享专家都保持原始宽度 $d$。下图对比了标准 MoE 与 Latent MoE 的端到端张量维度流向和通信路径：

![标准 MoE 与 Latent MoE 端到端数据流、Router 保维与 EP All-to-All 通信路径对比](./assets/latent-moe-vs-standard-moe-flow.svg)

### 2.1 三条基本结构原则

#### 路由器保留原始维度 $d$

门控路由器 $\mathbf{W}_r \in \mathbb{R}^{N' \times d}$ 始终读取未压缩的原始隐藏态 $\mathbf{x} \in \mathbb{R}^{d}$，输出 Top-$K'$ 专家索引与路由权重 $p_i$。路由器本身的计算量和参数占比极低。保留完整 $d$ 维输入可以避免降维削弱路由判别力。

#### 先降维再 Dispatch，Combine 后再升维

在 `All-to-All` Dispatch 之前，无偏置共享下投影矩阵 $\mathbf{W}_{\downarrow} \in \mathbb{R}^{\ell \times d}$ 将所有待路由 token 压到潜空间 $\mathbf{z} \in \mathbb{R}^{\ell}$。此后，EP Dispatch、本地路由专家的门控 FFN（$\ell \to m \to \ell$）、EP Combine 与路由加权求和全部在 $\ell$ 维潜空间内完成。聚合结果回到原卡后，再依次经过潜空间 `RMSNorm` 与无偏置共享上投影矩阵 $\mathbf{W}_{\uparrow} \in \mathbb{R}^{d \times \ell}$，还原回 $\mathbb{R}^{d}$。

#### 共享专家保留在原始维度 $d$

当模型配置了共享专家（如 DeepSeek-V3、Nemotron-3 与 Kimi K3 的设计）时，共享专家直接读取原始 $\mathbf{x} \in \mathbb{R}^{d}$。它在全宽空间独立计算，并在上投影 $\mathbf{W}_{\uparrow}$ 之后与路由分支输出相加。共享专家不参与 EP `All-to-All` 分发，且对每个 token 都会激活。将其保留在 $d$ 维不会增加跨卡路由流量，同时有助于稳住跨 token 的通用表示。

### 2.2 标准 MoE 与 Latent MoE 前向形式化对比

对单个 token $\mathbf{x} \in \mathbb{R}^{d}$，记路由专家集合为 $\{E_i\}$，Top-$K$ 索引集为 $\mathcal{T}_K$，归一化路由权重为 $p_i$，共享专家之和为 $\sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\mathbf{x})$。

标准 MoE 的前向计算全程停留在 $\mathbb{R}^{d}$：

$$
\mathbf{y}_{\mathrm{routed}}^{\mathrm{std}} = \sum_{i \in \mathcal{T}_{K, N}} p_i \, E_i(\mathbf{x};\, d), \qquad \mathbf{y}^{\mathrm{std}} = \mathbf{y}_{\mathrm{routed}}^{\mathrm{std}} + \sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\mathbf{x};\, d)
$$

其中每个路由专家执行映射 $E_i(\cdot;\, d): \mathbb{R}^{d} \to \mathbb{R}^{d}$。

Latent MoE 将路由分支转入潜空间 $\mathbb{R}^{\ell}$（$\ell = d / \alpha$），并在聚合后插入 $\ell$ 维 `RMSNorm`。这一结构对应 Kimi K3（arXiv:2607.24653 式 11）的 Normalized LatentMoE 形式：

$$
\mathbf{z} = \mathbf{W}_{\downarrow}\mathbf{x} \in \mathbb{R}^{\ell}, \qquad \mathbf{u} = \sum_{i \in \mathcal{T}_{K', N'}} p'_i \, E_i(\mathbf{z};\, \ell) \in \mathbb{R}^{\ell}
$$

$$
\mathbf{y}_{\mathrm{routed}}^{\mathrm{lat}} = \mathbf{W}_{\uparrow} \cdot \mathrm{RMSNorm}_{\ell}(\mathbf{u}), \qquad \mathbf{y}^{\mathrm{lat}} = \mathbf{y}_{\mathrm{routed}}^{\mathrm{lat}} + \sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\mathbf{x};\, d)
$$

其中 $\mathbf{W}_{\downarrow} \in \mathbb{R}^{\ell \times d}$ 与 $\mathbf{W}_{\uparrow} \in \mathbb{R}^{d \times \ell}$ 是层内所有 token 共享的可学习无偏置线性投影。每个路由专家执行映射 $E_i(\cdot;\, \ell): \mathbb{R}^{\ell} \to \mathbb{R}^{m} \to \mathbb{R}^{\ell}$。路由器权重 $p'$ 仍由原始 $\mathbf{x} \in \mathbb{R}^{d}$ 计算得到。

### 2.3 通信量、参数量与专家容量换算

将路由接口宽度从 $d$ 压到 $\ell = d / \alpha$ 后，单个无偏置门控 FFN 专家的参数量从 $3 d m$ 降为 $3 \ell m$，缩小为原来的 $1/\alpha$。这里要区分一个常见误解：**单专家参数量减半，直接原因是专家输入输出维度从 $d$ 压为 $\ell$，而不是缩小中间维度 $m$**。保持 $m$ 不变才能维持有效非线性宽度。

arXiv:2601.18089 基于组合稀疏性不等式给出了两种标准预算分配模式。将总专家数与激活专家数同时放大 $\alpha$ 倍后，单 token 可选的专家组合空间呈指数级扩张：

$$
\binom{\alpha N}{\alpha K} \ge \binom{N}{K}^{\alpha}
$$

#### 效率优先模式（$\ell\text{-MoE}_{\mathrm{eff}}$）

该模式先将路由维度从 $d$ 压至 $\ell$，再仅按比例扩大总专家数 $N' = \alpha N$ 以维持路由专家总参数量不变，同时保持激活数 $K$ 不变。此时 `All-to-All` 通信量与单专家权重加载量同步降为原来的 $1/\alpha$。论文实验显示，该模式的验证集损失与标准 MoE 持平。

#### 精度优先模式（$\ell\text{-MoE}_{\mathrm{acc}}$）

该模式为论文推荐方案，将省出的 $\alpha$ 倍通信与访存预算用来同时放大 $N' = \alpha N$ 与 $K' = \alpha K$。此时 `All-to-All` 流量（$K' \ell = K d$）与活跃专家访存开销回到与标准 MoE 持平的水平。与此同时，组合空间按 $\alpha$ 次幂扩张，有效非线性预算 $K' m$ 也同步放大。在 16BT-2BA 到 95BT-8BA 规模（以及后续 Nemotron-3 Super / Ultra 架构）上，这一配置改善了精度与推理成本之间的帕累托权衡。论文消融还表明，在 16BT 与 95BT 规模下取 $\alpha \le 4$ 可保持质量不降，但若压缩后不扩大 $N'$ 则会明显掉点。

工程选型也可以落在两者之间的**折中工作点**。例如在 $\alpha = 2$ 时，将 $N$ 翻倍而把 $K$ 放大 $1.5\times$。下面采用一组教学推演尺寸做四组配置对比：设 $d = 1536, \ell = 768, m = 768, \alpha = 2$，基准配置为 $N = 128, K = 8$。统计范围仅包含路由专家与潜空间共享投影，不含路由器、共享专家和 RMSNorm：

| 指标（单 MoE 层，无偏置 SwiGLU） | 标准 MoE ($N=128, K=8$) | $\ell\text{-MoE}_{\mathrm{eff}}$ ($N'=256, K=8$) | 折中教学配置 ($N'=256, K'=12$) | $\ell\text{-MoE}_{\mathrm{acc}}$ ($N'=256, K'=16$) |
| :--- | :---: | :---: | :---: | :---: |
| 路由专家 I/O → 中间维度 | $1536 \to 768 \to 1536$ | $768 \to 768 \to 768$ | $768 \to 768 \to 768$ | $768 \to 768 \to 768$ |
| 单路由专家参数量 | $3{,}538{,}944$ ($3dm$) | $1{,}769{,}472$ ($1/2$) | $1{,}769{,}472$ ($1/2$) | $1{,}769{,}472$ ($1/2$) |
| 全部路由专家参数量 | $452{,}984{,}832$ | $452{,}984{,}832$ (持平) | $452{,}984{,}832$ (持平) | $452{,}984{,}832$ (持平) |
| 共享下/上投影参数 ($2d\ell$) | $0$ | $2{,}359{,}296$ | $2{,}359{,}296$ | $2{,}359{,}296$ |
| 单 token 活跃路由参数（含投影） | $28{,}311{,}552$ | $16{,}515{,}072$ ($-41.7\%$) | $23{,}592{,}960$ ($-16.7\%$) | $30{,}670{,}848$ ($+8.3\%$) |
| 单 token 前向路由 FLOPs | $56.62\text{M}$ ($6Kdm$) | $33.03\text{M}$ ($-41.7\%$) | $47.19\text{M}$ ($-16.7\%$) | $61.34\text{M}$ ($+8.3\%$) |
| 单 token 单向 A2A 传输元素数 | $12{,}288$ ($Kd$) | $6{,}144$ ($-50.0\%$) | $9{,}216$ ($-25.0\%$) | $12{,}288$ (持平) |
| 专家组合空间大小 | $\binom{128}{8}$ | $\binom{256}{8}$ | $\binom{256}{12}$ | $\binom{256}{16} \ge \binom{128}{8}^2$ |

上表中，单 token 前向路由 FLOPs 按矩阵乘 $2 \times \text{MACs}$ 核算。标准 MoE 为 $6 K d m$，Latent MoE 为 $4 d \ell + 6 K' \ell m$，与 Megatron-LM 中 `moe_flops` 的估算公式一致。共享投影 $\mathbf{W}_{\downarrow}$ 与 $\mathbf{W}_{\uparrow}$ 的 $2 d \ell$ 参数由同一 batch 的全部 token 复用。在中等以上 batch size 下，它们的 HBM 权重加载时间会被充分均摊，因此 $\ell\text{-MoE}_{\mathrm{acc}}$ 模式的端到端访存带宽依然接近持平。

> [!NOTE] 结构推演与实测口径边界
> 上表数值来自示例尺寸 $d=1536, \ell=768, m=768$ 的结构推导，用来量化维度变化对参数量、FLOPs 和通信元素数的确定性影响。这些结果不代表特定集群上的端到端实测吞吐或下游精度。实际收益还取决于负载均衡程度、Grouped GEMM 核效率、NVLink/RDMA 拓扑以及训练超参。

### 2.4 大规模稀疏配置对照：从 Kimi K2 到 Kimi K3 Stable LatentMoE

结合公开的万亿参数级模型配置，可以观察 Latent MoE 在不同规模下的参数取舍。下表对比了标准 MoE（Kimi K2）、NVIDIA LatentMoE 研究基准（arXiv:2601.18089）与 Moonshot AI 2.78T 模型 **Kimi K3**（arXiv:2607.24653）的核心 MoE 规格：

| 架构项 | Kimi K2（标准 MoE） | NVIDIA LatentMoE 95BT-8BA 基准 | Kimi K3（Stable LatentMoE） |
| :--- | :---: | :---: | :---: |
| 总参数 / 激活参数 | 1.04T / 32.6B | 95B / 8B | **2.78T / 104.2B**（93 层，含 1 层稠密） |
| 主干隐藏维度 $d$ | 7168 | 4096 | **7168**（与 K2 持平） |
| 潜空间维度 $\ell$（压缩比 $\ell / d$） | —（全程 $d$ 维） | 1024（$0.25\times, \alpha=4$） | **3584（$0.5\times, \alpha=2$）** |
| 单专家中间维度 $m$ | 2048 | 2688 | **3072**（较 K2 增 $50\%$） |
| 路由专家数 $N$ / 激活数 $K$ | 384 / 8（稀疏度 48） | 512 / 24（$\ell\text{-MoE}_{\mathrm{acc}}$） | **896 / 16（稀疏度 56）** |
| 全宽共享专家数 $N_s$ | 1 | 2 | **2**（留在 $d=7168$） |
| 专家激活函数 | SwiGLU | Squared-ReLU | **SiTU-GLU**（$\beta_1=4, \beta_2=25$） |
| 聚合后归一化与路由均衡 | 无 / Aux-Loss-Free | 原论文未插 Norm / Aux-Loss-Free | **Normalized LatentMoE + Quantile Balancing** |

对照 Kimi K2 与 Kimi K3 可以看到具体取舍。K3 维持主干维度 $d = 7168$ 不变，采用 $\ell = 3584$ 的半宽潜空间。在此基础上，K3 将路由专家数从 $384$ 增至 $896$，并将每 token 激活专家数从 $8$ 翻倍至 $16$（稀疏度达 $56$）。由于 `All-to-All` 单向通信维度折半，激活专家数翻倍时跨卡通信流量仍保持在可控区间。2 个全宽共享专家留在 $d = 7168$，负责通用变换。结合 KDA 线性注意力、Block AttnRes 与训练配方改进，K3 论文报告其整体 scaling 效率较 K2 提升约 $2.5\times$。

但 Kimi K3 论文第 2.3 节也指出，在 **2.8T 参数、896 路由专家、稀疏度 56** 的高稀疏配置下，原始 LatentMoE 会面临两类明显的训练稳定性问题。

第一类问题是多级连续线性映射引发的激活幅值放大。路由支路将 $\mathbf{W}_{\downarrow}$、门控双分支专家 FFN（$\mathbf{W}_g / \mathbf{W}_u \to \mathbf{W}_2$）和 $\mathbf{W}_{\uparrow}$ 串联成四级连续矩阵乘。在 2.8T 规模与低精度训练下，路由支路的激活幅值容易发散并超出数值动态范围。

第二类问题是近千专家超出传统 Aux-Loss-Free 的可控区间。当每层路由专家接近 $10^3$ 个时，传统固定步长偏置更新很难同时兼顾收敛速度与负载震荡。轻微的负载失衡就会拖慢专家并行吞吐，并留下大量欠训练专家。

## 3. 三项训练稳定性设计：从硬裁剪到 Kimi K3 Stable LatentMoE

针对上述两类问题，现有论文与框架在潜空间路由链路上引入了三项互补机制。它们分别负责**路由负载均衡**、**门控激活上界约束**与**聚合后尺度归一化**。下图展示了三项机制在计算链路中的串联位置，并对比硬裁剪 SwiGLU 与 Kimi K3 SiTU-GLU。图右侧同时给出通信预算换取专家扩容的缩放权衡：

![Latent MoE 三项训练稳定性机制（Quantile Balancing、硬裁剪 SwiGLU vs SiTU-GLU、Normalized LatentMoE）与通信容量缩放对比](./assets/latent-moe-stability-and-scaling.svg)

### 3.1 门控激活约束：硬裁剪 SwiGLU 与 Kimi K3 SiTU-GLU 对比

无偏置门控 FFN 的第一层线性投影把输入 $\mathbf{z} \in \mathbb{R}^{\ell}$ 映射为 $2m$ 维张量。该张量沿最后一维均分为门控分支 $\mathbf{h}_{\mathrm{gate}} = \mathbf{W}_g \mathbf{z}$ 与线性分支 $\mathbf{h}_{\mathrm{up}} = \mathbf{W}_u \mathbf{z}$。标准 SwiGLU 计算方式为：

$$
\mathrm{SwiGLU}(\mathbf{h}_{\mathrm{gate}}, \mathbf{h}_{\mathrm{up}}) = \mathrm{SiLU}(\mathbf{h}_{\mathrm{gate}}) \odot \mathbf{h}_{\mathrm{up}}
$$

在正半轴上，$\mathrm{SiLU}(x) = x \cdot \sigma(x) \approx x$，两个乘性因子均无上界。一旦同通道的大正值同时出现，乘积就会按**二次方放大**。在窄潜空间和高稀疏多专家配置下，单个专家每步收到的平均 token 数变少，局部梯度噪声增大。少数通道的异常大值因此容易超出 BF16 或 FP8 的动态范围。

针对乘性门控的数值溢出风险，目前主要有两种处理方式：**硬裁剪（Hard Clamping）**与 **Kimi K3 平滑软帽（SiTU-GLU）**。

#### 路线 A：FP32 非对称硬裁剪（`gpt-oss` / Megatron `activation_func_clamp_value`）

执行 $\mathrm{SiLU}(\cdot) \odot (\cdot)$ 之前，算子先将 `gate` 与 `up` 提升到 FP32，再按阈值 $c > 0$（常见取 $c = 7.0$ 或 $c = 10.0$）施加非对称硬裁剪：

$$
\tilde{\mathbf{g}} = \min(\mathbf{h}_{\mathrm{gate}},\, c), \qquad \tilde{\mathbf{u}} = \mathrm{clip}(\mathbf{h}_{\mathrm{up}},\, -c,\, c), \qquad \mathbf{o} = \mathrm{SiLU}(\tilde{\mathbf{g}}) \odot \tilde{\mathbf{u}}
$$

`gate` 分支只截上界 $\le c$。当 $x < 0$ 时，$\mathrm{SiLU}(x)$ 的值域始终落在 $[-0.2785, 0)$ 内，且 $x \to -\infty$ 时趋近于 $0$。保留负半轴可以维持门控关闭通道的语义，同时不切断负侧梯度。`up` 分支则采用对称双侧裁剪 $[-c, c]$，因为线性分支在正负两侧均无界。

OpenAI `gpt-oss`（arXiv:2508.10925）在 MoE 专家中设置了 `swiglu_limit = 7.0`。`NVIDIA/Megatron-LM`（`2906deb`）则通过 `TransformerConfig.activation_func_clamp_value`，在 `megatron/core/fusions/fused_bias_swiglu.py` 的 `clamped_swiglu` 中实现了上述 FP32 非对称裁剪。

#### 路线 B：Kimi K3 平滑软帽激活 SiTU-GLU（arXiv:2607.24653 式 12）

硬裁剪实现直接，但存在两处数学限制。它在边界点 $\pm c$ 处不可导。更关键的是，一旦激活进入饱和区（$g > c$ 或 $|u| > c$），反向梯度直接归零，权重失去把异常激活拉回正常工作区的纠偏信号。

Kimi K3 提出 **Sigmoid Tanh Unit GLU（SiTU-GLU）**，改用处处光滑的缩放双曲正切 $\mathrm{softcap}(x, \beta) = \beta \tanh(x / \beta)$，分别约束 Swish 门支的线性因子与 `up` 支上界（arXiv:2607.24653 式 12）：

$$
\mathrm{SiTU\text{-}GLU}(\mathbf{x}) = \left[\beta_1 \tanh\!\left(\frac{\mathbf{W}_g \mathbf{x}}{\beta_1}\right) \odot \sigma(\mathbf{W}_g \mathbf{x})\right] \odot \left[\beta_2 \tanh\!\left(\frac{\mathbf{W}_u \mathbf{x}}{\beta_2}\right)\right]
$$

Kimi K3 设门支上限 $\beta_1 = 4$、升维支上限 $\beta_2 = 25$，从而给出严格的光滑输出界：

$$
|\mathrm{SiTU\text{-}GLU}(\mathbf{x})| \le \beta_1 \beta_2 = 100
$$

下表对比了两种门控限幅方案的导数性质与框架支持：

| 对比维度 | 硬裁剪 SwiGLU（Hard Clamp） | Kimi K3 SiTU-GLU（Smooth Softcap） |
| :--- | :--- | :--- |
| 门支 / 升维支形式 | $\mathrm{SiLU}(\min(g, c)) \odot \mathrm{clip}(u, -c, c)$ | $[\beta_1 \tanh(g/\beta_1)\sigma(g)] \odot [\beta_2 \tanh(u/\beta_2)]$ |
| 原点附近行为（正常工作区） | 与 SwiGLU 严格一致 | $\beta \tanh(x/\beta) = x - \frac{x^3}{3\beta^2} + \mathcal{O}(x^5)$，一阶恒等于 SwiGLU |
| 边界与大值区可导性 | $\pm c$ 处有尖角不可导，饱和区导数恒为 $0$ | 处处 $C^\infty$ 光滑，导数 $\frac{\mathrm{d}}{\mathrm{d}x}[\beta\tanh(x/\beta)] = \operatorname{sech}^2(x/\beta) > 0$，饱和区仍保留非零小梯度 |
| 输出幅值上界 | $|\mathbf{o}| \le c \cdot \mathrm{SiLU}(c) \approx c^2$（如 $c=10$ 时约 $100$） | 严格受限于 $\beta_1 \beta_2$（$\beta_1=4, \beta_2=25$ 时为 $100$），门支更早软饱和以抑制乘性放大 |
| Megatron-LM（`2906deb`）支持 | `activation_func_clamp_value`（`clamped_swiglu`） | `activation_func_tanh_clamp_scale` + `activation_func_tanh_clamp_scale_linear`（`megatron/core/activations.py` 中 `situ_glu`） |

> [!WARNING] 激活裁剪与软帽的适用边界
> 1. 同时设置 `activation_func_clamp_value` 与 `activation_func_tanh_clamp_scale` 会触发 Megatron-LM（`2906deb`）配置校验失败。两项选项互斥，且仅适用于门控双分支激活。非门控激活如 Squared-ReLU 没有 `gate`/`up` 切分，不适用该类双支裁剪。
> 2. 这类限幅只作用于专家 MLP 激活。部分框架开启该选项时会透传给共享专家 MLP，但绝不裁剪 Router logits 或路由概率 $p_i$。

### 3.2 聚合后 RMSNorm（Normalized LatentMoE）：约束上投影输入尺度

在潜空间中，$K'$ 个被选中的专家各自输出 $\ell$ 维向量。经 `All-to-All` Combine 返回原卡后，按路由权重求和得到 $\mathbf{u} = \sum_{i \in \mathcal{T}_{K'}} p'_i E_i(\mathbf{z}) \in \mathbb{R}^{\ell}$。

与标准 MoE 不同，Latent MoE 在聚合结果汇入残差流之前，多了一层跨 token 共享的升维矩阵 $\mathbf{W}_{\uparrow} \in \mathbb{R}^{d \times \ell}$。随着 $K'$ 扩大和不同 token 的路由权重分布波动，$\mathbf{u}$ 的均方根幅值会随训练步数与层深漂移。若直接将未归一化的 $\mathbf{u}$ 乘以 $\mathbf{W}_{\uparrow}$，前向阶段会把窄维度方差直接投射进全宽残差流。反向阶段也会放大 $\mathbf{W}_{\uparrow}$ 与 $\mathbf{W}_{\downarrow}$ 这对共享矩阵的梯度震荡。

在 EP Combine 聚合完成后、共享上投影 $\mathbf{W}_{\uparrow}$ 之前插入 $\ell$ 维 `RMSNorm`，可以将上投影输入幅值锚定在固定尺度：

$$
\mathrm{RMSNorm}_{\ell}(\mathbf{u};\, \varepsilon) = \frac{\mathbf{u}}{\sqrt{\frac{1}{\ell}\sum_{j=1}^{\ell} u_{j}^{2} + \varepsilon}} \odot \boldsymbol{\gamma}, \qquad \mathbf{y}_{\mathrm{routed}} = \mathbf{W}_{\uparrow} \cdot \mathrm{RMSNorm}_{\ell}(\mathbf{u};\, \varepsilon)
$$

其中 $\boldsymbol{\gamma} \in \mathbb{R}^{\ell}$ 为可学习缩放参数，初始化为全 $1$。Kimi K3（arXiv:2607.24653 §2.3.1）在 2.8T 规模上的消融结果验证了该设计的作用。这层 `RMSNorm` 计算与通信开销极低，能够压低路由支路汇入全宽共享分支前的尺度敏感度。它还一致改善了验证集 loss 与下游基准表现，对应了 Megatron-Core 引入 `moe_use_norm_before_up_proj` 的原因。

实现该归一化层时需满足三条约束：

1. 将它放在 `combine_postprocess` 全部路由专家输出完成加权汇总之后、`up_proj`（$\mathbf{W}_{\uparrow}$）之前。它不作用于路由器输入，也不替代 Transformer Block 原有的 Pre-Norm。
2. 归一化维度必须为 $\ell$ 而非 $d$。该层只增加 $\ell$ 个标量参数，不引入任何跨卡通信。
3. 仅在开启 Latent MoE（$0 < \ell < d$）时启用。未配置潜空间维度时不能单独打开该选项。

### 3.3 Quantile Balancing（QB）：近千专家下的一步分位数负载均衡

标准 MoE 使用辅助负载均衡 loss（auxiliary loss）时，会向路由器梯度注入与语言建模目标无关的干扰项。DeepSeek-V3 提出的 aux-loss-free 路由通过独立偏置向量 $\mathbf{b}$ 分离了专家选择与门控权重（arXiv:2607.24653 式 13）：

$$
\mathbf{s}_i = \sigma(\mathbf{W}_r \mathbf{x}_i), \qquad \mathcal{T}_i = \operatorname{argtop}_k(\mathbf{s}_i + \mathbf{b}), \qquad p_{i,j} = \frac{s_{i,j}}{\sum_{r \in \mathcal{T}_i} s_{i,r}},\quad j \in \mathcal{T}_i
$$

偏置 $\mathbf{b}$ 只决定哪些专家进入 Top-$k$，既不参与混合权重 $p_{i,j}$ 计算，也不干扰路由器梯度。原版 aux-loss-free 使用固定步长规则 $b_j^{(t+1)} = b_j^{(t)} + \gamma \operatorname{sign}(\bar{\ell} - \ell_j^{(t)})$ 更新偏置。步长 $\gamma$ 过小会导致纠偏缓慢，过大则引发负载震荡。当每层路由专家扩到 $N' = 896$ 个时，这一调参权衡会更加明显。

Kimi K3 提出 **Quantile Balancing（QB，arXiv:2607.24653 §2.3.3）**，利用单次前向统计直接解析求出下一轮偏置，无需调节步长超参 $\gamma$。

#### 用 Top-$(k+1)$ 读取每 token 入选门槛

设全局 batch 包含 $m$ 个 token 与 $n$ 个路由专家，目标均衡负载为 $q = mk / n$。前向阶段对偏置后分数 $\mathbf{s}_i + \mathbf{b}^{(t)}$ 执行 Top-$(k+1)$。前 $k$ 名作为本次实际路由结果，第 $k+1$ 名分数记为该 token 的入选门槛 $\alpha_i^{(t)}$。任何专家要进入 token $i$ 的 Top-$k$，分数必须严格高于 $\alpha_i^{(t)}$。这种做法省去了单独计算 token 侧分位数的开销。

#### 用 margin 的 $(1 - k/n)$ 分位数一步求偏置

固定当前门槛 $\alpha_i^{(t)}$，候选偏置 $\widehat{b}_j^{(t+1)}$ 分配给专家 $j$ 的 token 数为：

$$
\sum_{i=1}^{m} \mathbf{1}\!\left[s_{i,j} + \widehat{b}_j^{(t+1)} > \alpha_i^{(t)}\right] = \sum_{i=1}^{m} \mathbf{1}\!\left[s_{i,j} - \alpha_i^{(t)} > -\widehat{b}_j^{(t+1)}\right]
$$

要让该计数恰好等于目标负载 $q$（占总样本比例 $q / m = k / n$），需要令阈值 $-\widehat{b}_j^{(t+1)}$ 等于原始分数相对门槛的余量（margin）$\mathbf{s}_{:,j} - \boldsymbol{\alpha}^{(t)}$ 的 $(1 - k/n)$ 分位数。再对所有专家减去公共均值，统一平移不改变 Top-$k$ 排序，即得到 QB 更新式（arXiv:2607.24653 式 14）：

$$
\widehat{b}_j^{(t+1)} \leftarrow -\operatorname{quantile}_{1 - k/n}\!\left(\mathbf{s}_{:,j} - \boldsymbol{\alpha}^{(t)}\right), \qquad \mathbf{b}^{(t+1)} \leftarrow \widehat{\mathbf{b}}^{(t+1)} - \operatorname{mean}\!\left(\widehat{\mathbf{b}}^{(t+1)}\right)\mathbf{1}
$$

需要留意式中的**负号**。若热门专家 $j$ 的 margin 分位数为正，$-\operatorname{quantile}$ 会给出负偏置以压低其负载。若冷门专家的 margin 分位数为负，公式会给出正偏置将其拉回均衡线。

#### 因果性与推理期偏置冻结

为了维持训练因果性，本步算出的 $\mathbf{b}^{(t+1)}$ 只在**下一个 step** 生效。当前 batch 绝不使用由自身算出的偏置执行路由。进入推理部署阶段后，直接冻结最终偏置。

#### 分布式实现：可加直方图分位数估计

在大规模预训练中，全局 batch 的 margin 数量可达百万级，且分散在各 DP/EP rank 与梯度累积 micro-batch 中。全量收集 margin 来求精确分位数的通信代价过高。Kimi K3 在各卡本地为每个专家维护几百个 bin 的 margin 直方图，每步只执行**一次 `all-reduce` 对 bin 计数求和**。直方图计数严格可加，与数据分片方式无关。汇总后即可按 bin 宽精度直接读出全局 batch 的 $(1 - k/n)$ 分位数，有效控制跨卡统计通信量。

## 4. 上游开源框架支持现状核对（Megatron-LM）

对照 `NVIDIA/Megatron-LM` 主干提交 `2906deb`（2026-12-11），主干不仅内置了 NVIDIA LatentMoE 与硬裁剪 SwiGLU，也已将 Kimi K3 的 `SiTU-GLU` 和 `Normalized LatentMoE` 接入 Core 与 Bridge 模型。下表列出各项机制在源码中的对应位置：

| 机制 / 参数 | Megatron-LM（`2906deb`）配置项或模块 | 关键实现细节 |
| :--- | :--- | :--- |
| 潜空间维度 $\ell$ | `TransformerConfig.moe_latent_size` | 默认 `None`。设置后仅路由专家使用潜空间宽度，`mlp.py` 用 `use_latent_size = (moe_latent_size is not None) and is_expert` 保证共享专家留在 $d$ 维 |
| 下/上共享投影 $\mathbf{W}_{\downarrow}, \mathbf{W}_{\uparrow}$ | `MoELayer.fc1_latent_proj` / `fc2_latent_proj`（`moe_layer.py`） | 采用 `parallel_mode="duplicated"` 的线性层。`fc1_latent_proj` 在 `route()` 后、`dispatch_preprocess()` 前执行，`fc2_latent_proj` 在 `combine_postprocess()` 后执行 |
| 聚合后潜空间归一化 | `moe_use_norm_before_up_proj` → `MoELayer.fc2_norm` 与 `KimiK3MoELayer.routed_expert_norm` | Core 依赖 `moe_latent_size` 在 `combine_postprocess` 与 `fc2_latent_proj` 之间构造 $\ell$ 维 `TENorm`。`megatron/bridge/models/kimi/kimi_k3/modeling/layers.py` 中 `KimiK3MoELayer` 在同位置放置 `KimiRMSNorm` |
| 硬裁剪 SwiGLU | `TransformerConfig.activation_func_clamp_value` → `clamped_swiglu`（`fused_bias_swiglu.py`） | 在 FP32 下执行 `gate.clamp(max=c)` 与 `up.clamp(min=-c, max=c)`。校验参数为有限正数、仅限 MoE 且 `glu_linear_offset == 0.0` |
| Kimi K3 SiTU-GLU | `activation_func_tanh_clamp_scale` / `activation_func_tanh_clamp_scale_linear` → `situ_glu`（`activations.py`） | 原生实现 `s * tanh(x / s) * sigmoid(x)` 与解耦的 linear 软帽，对应 Kimi K3 的 $\beta_1, \beta_2$ 参数，与硬裁剪互斥 |
| 路由偏置与 FLOPs 估算 | `moe_router_enable_expert_bias`、`moe_flops(...)`（`moe_layer.py`） | Bridge 中 Kimi K3 将 `moe_router_bias_update_rate=0.0`，保留外置或 QB 更新接口及推理冻结偏置。`moe_flops` 按潜空间路由宽度加 `4 * tokens * hidden_size * moe_latent_size` 核算 |
| 共享专家通信重叠边界 | `MoELayer.preprocess`（`moe_layer.py`） | 训练期开启 `moe_latent_size` 时暂不支持 `moe_shared_expert_overlap`（抛出 `AssertionError`）。推理期仅在 NVLS dispatcher 下通过侧流提前在全维 `hidden_states` 上启动共享专家 |

在任意框架中启动 Latent MoE 训练前，可按以下 4 步完成初始化与早期训练自检：

1. 核查路由专家权重形状，确认每个路由专家的 `fc1` 为 `(2m, l)`、`fc2` 为 `(l, m)`，而非 `(2m, d)` 和 `(d, m)`。
2. 核查投影与归一化模块，确认层内挂载了 `down_proj`（$d \to \ell$）、`up_proj`（$\ell \to d$）以及维度为 $\ell$ 的聚合后 `RMSNorm`。
3. 核查路由器与共享专家维度，确认 `router.in_features == d` 且共享专家输入输出宽度保持为 $d$，避免这两条支路被误压缩。
4. 在前几个训练 step 监控激活极值、聚合 RMS 与路由负载。硬裁剪检查 $\max(\tilde{\mathbf{g}}) \le c$ 和 $\max(|\tilde{\mathbf{u}}|) \le c$，SiTU-GLU 检查 $|\mathbf{o}| \le \beta_1 \beta_2$，同时确认 `combine_norm` 输出 RMS 稳定在 $1.0$ 附近并跟踪 QB 更新后的 `max_load / mean_load` 峰值比。

## 5. 最小可验证 PyTorch 参考实现与单测

下面的独立参考实现包含 `clamped_swiglu`、`situ_glu`、`quantile_balancing_step`、`StandardMoELayer` 与 `LatentMoELayer`。其中 `quantile_balancing_step` 同时支持精确分位数与分布式可加直方图分位数估计。读者可以在单机上直接运行该脚本，验证维度流向、参数通信比例与三项稳定性机制：

```python title="latent_moe_reference.py"
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def clamped_swiglu(
    gate: torch.Tensor, up: torch.Tensor, limit: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hard-clamped SwiGLU computed in FP32 (Megatron activation_func_clamp_value)."""
    g = gate.to(torch.float32).clamp(max=limit)
    u = up.to(torch.float32).clamp(min=-limit, max=limit)
    return F.silu(g) * u, g, u


def situ_glu(
    gate: torch.Tensor,
    up: torch.Tensor,
    beta1: float = 4.0,
    beta2: float = 25.0,
) -> torch.Tensor:
    """Kimi K3 SiTU-GLU in FP32: smooth output bound |f| <= beta1 * beta2."""
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    g_cap = beta1 * torch.tanh(g / beta1) * torch.sigmoid(g)
    u_cap = beta2 * torch.tanh(u / beta2)
    return g_cap * u_cap


def quantile_balancing_step(
    scores: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    num_bins: Optional[int] = None,
    margin_range: Tuple[float, float] = (-2.0, 2.0),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One forward pass of Kimi K3 Quantile Balancing (arXiv:2607.24653 Eq. 13-14).

    Args:
        scores: Raw sigmoid router scores of shape [M, N].
        bias: Current per-expert selection bias of shape [N].
        top_k: Number of routed experts per token (k < N).
        num_bins: If set, use additive per-expert histograms (simulating all-reduce).
    Returns:
        (topk_idx, routing_probs, next_bias)
    """
    num_tokens, num_experts = scores.shape
    if not (1 <= top_k < num_experts):
        raise ValueError("Quantile Balancing requires 1 <= top_k < num_experts.")

    biased = scores + bias.unsqueeze(0)
    top_kp1_vals, top_kp1_idx = torch.topk(biased, k=top_k + 1, dim=-1)
    topk_idx = top_kp1_idx[:, :top_k]
    cutoff = top_kp1_vals[:, top_k]  # (k+1)-th biased score: alpha_i^(t)

    # Normalized routing weights use raw scores only (bias does not enter gradients).
    selected_scores = torch.gather(scores, dim=-1, index=topk_idx)
    probs = selected_scores / selected_scores.sum(dim=-1, keepdim=True).clamp(min=1e-9)

    margins = scores - cutoff.unsqueeze(-1)  # [M, N]: s_{i,j} - alpha_i^(t)
    q_level = 1.0 - (top_k / float(num_experts))

    if num_bins is None:
        q_vals = torch.quantile(margins.to(torch.float32), q=q_level, dim=0)
    else:
        lo, hi = margin_range
        edges = torch.linspace(lo, hi, steps=num_bins + 1, device=scores.device)
        width = (hi - lo) / num_bins
        bin_idx = ((margins.to(torch.float32) - lo) / width).floor().clamp(0, num_bins - 1).long()
        counts = torch.zeros(num_bins, num_experts, dtype=torch.float32, device=scores.device)
        ones = torch.ones_like(bin_idx, dtype=torch.float32)
        counts.scatter_add_(0, bin_idx, ones)
        # In distributed training, a single all-reduce sums `counts` across ranks here.
        cdf = counts.cumsum(dim=0) / float(num_tokens)
        target_bins = (cdf >= q_level).to(torch.int64).argmax(dim=0)
        q_vals = edges[target_bins] + 0.5 * width

    raw_next_bias = -q_vals
    next_bias = raw_next_bias - raw_next_bias.mean()
    return topk_idx, probs, next_bias


class RMSNorm(nn.Module):
    """Lightweight RMSNorm for latent-space post-combine stabilization."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * rms).to(orig_dtype)
        return out * self.weight


class SwiGLUExpert(nn.Module):
    """Bias-free gated FFN supporting vanilla SwiGLU, hard clamp, and Kimi K3 SiTU-GLU."""

    def __init__(
        self,
        io_dim: int,
        intermediate_dim: int,
        swiglu_limit: Optional[float] = None,
        situ_betas: Optional[Tuple[float, float]] = None,
    ) -> None:
        super().__init__()
        if swiglu_limit is not None and situ_betas is not None:
            raise ValueError("Set at most one of swiglu_limit or situ_betas.")
        if swiglu_limit is not None and (
            not math.isfinite(swiglu_limit) or swiglu_limit <= 0.0
        ):
            raise ValueError("swiglu_limit must be finite and greater than zero.")
        self.io_dim = io_dim
        self.intermediate_dim = intermediate_dim
        self.swiglu_limit = swiglu_limit
        self.situ_betas = situ_betas
        self.fc1 = nn.Linear(io_dim, 2 * intermediate_dim, bias=False)
        self.fc2 = nn.Linear(intermediate_dim, io_dim, bias=False)
        self.last_stats: Dict[str, float] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        h = self.fc1(x)
        gate, up = torch.chunk(h.to(torch.float32), 2, dim=-1)
        if self.situ_betas is not None:
            beta1, beta2 = self.situ_betas
            act_fp32 = situ_glu(gate, up, beta1=beta1, beta2=beta2)
            if act_fp32.numel() > 0:
                self.last_stats = {"act_abs_max": float(act_fp32.abs().max().item())}
        elif self.swiglu_limit is not None:
            act_fp32, gate_c, up_c = clamped_swiglu(gate, up, self.swiglu_limit)
            if gate_c.numel() > 0:
                self.last_stats = {
                    "gate_max": float(gate_c.max().item()),
                    "up_min": float(up_c.min().item()),
                    "up_max": float(up_c.max().item()),
                }
        else:
            act_fp32 = F.silu(gate) * up
        return self.fc2(act_fp32.to(orig_dtype))


@dataclass(frozen=True)
class MoECostReport:
    single_expert_params: int
    total_routed_expert_params: int
    latent_proj_params: int
    active_routed_params_per_token: int
    dispatch_elements_per_direction: int


class StandardMoELayer(nn.Module):
    """Baseline MoE: router, dispatch/combine, and experts all operate in d-dim."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        shared_intermediate_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not (1 <= top_k <= num_experts):
            raise ValueError("top_k must satisfy 1 <= top_k <= num_experts.")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(hidden_size, intermediate_size) for _ in range(num_experts)]
        )
        self.shared_expert = (
            SwiGLUExpert(hidden_size, shared_intermediate_size)
            if shared_intermediate_size is not None
            else None
        )

    def routed_cost(self, num_tokens: int) -> MoECostReport:
        single = 3 * self.hidden_size * self.intermediate_size
        total = self.num_experts * single
        active = self.top_k * single
        dispatch_elems = num_tokens * self.top_k * self.hidden_size
        return MoECostReport(single, total, 0, active, dispatch_elems)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_size)
        logits = self.router(x_flat)
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        probs = F.softmax(topk_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        y_routed = torch.zeros_like(x_flat)
        dispatch_elems = 0
        for expert_id, expert in enumerate(self.experts):
            token_ids, slot_ids = torch.where(topk_idx == expert_id)
            if token_ids.numel() == 0:
                continue
            dispatched = x_flat[token_ids]
            dispatch_elems += dispatched.numel()
            out = expert(dispatched) * probs[token_ids, slot_ids].unsqueeze(-1)
            y_routed.index_add_(0, token_ids, out)

        y = y_routed
        if self.shared_expert is not None:
            y = y + self.shared_expert(x_flat)
        return y.reshape(orig_shape), dispatch_elems


class LatentMoELayer(nn.Module):
    """Latent MoE: d-dim router & shared expert, l-dim routed dispatch/experts."""

    def __init__(
        self,
        hidden_size: int,
        latent_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        shared_intermediate_size: Optional[int] = None,
        swiglu_limit: Optional[float] = 10.0,
        situ_betas: Optional[Tuple[float, float]] = None,
        latent_combine_layernorm: bool = True,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if not (0 < latent_size < hidden_size):
            raise ValueError("latent_size must satisfy 0 < latent_size < hidden_size.")
        if not (1 <= top_k <= num_experts):
            raise ValueError("top_k must satisfy 1 <= top_k <= num_experts.")
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k

        # Router always reads original d-dimensional hidden states.
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.down_proj = nn.Linear(hidden_size, latent_size, bias=False)
        self.experts = nn.ModuleList(
            [
                SwiGLUExpert(
                    latent_size,
                    intermediate_size,
                    swiglu_limit=swiglu_limit,
                    situ_betas=situ_betas,
                )
                for _ in range(num_experts)
            ]
        )
        self.combine_norm = (
            RMSNorm(latent_size, eps=norm_eps) if latent_combine_layernorm else None
        )
        self.up_proj = nn.Linear(latent_size, hidden_size, bias=False)
        self.shared_expert = (
            SwiGLUExpert(
                hidden_size,
                shared_intermediate_size,
                swiglu_limit=swiglu_limit,
                situ_betas=situ_betas,
            )
            if shared_intermediate_size is not None
            else None
        )
        self.last_pre_up_rms: float = 0.0

    def routed_cost(self, num_tokens: int) -> MoECostReport:
        single = 3 * self.latent_size * self.intermediate_size
        total = self.num_experts * single
        proj = 2 * self.hidden_size * self.latent_size
        active = proj + self.top_k * single
        dispatch_elems = num_tokens * self.top_k * self.latent_size
        return MoECostReport(single, total, proj, active, dispatch_elems)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_size)

        # 1. Route in original d-dim space.
        logits = self.router(x_flat)
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        probs = F.softmax(topk_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        # 2. Down-project to latent space before EP All-to-All dispatch.
        z = self.down_proj(x_flat)

        # 3. Dispatch, compute experts, and combine entirely in l-dim latent space.
        y_latent = torch.zeros_like(z)
        dispatch_elems = 0
        for expert_id, expert in enumerate(self.experts):
            token_ids, slot_ids = torch.where(topk_idx == expert_id)
            if token_ids.numel() == 0:
                continue
            dispatched = z[token_ids]
            dispatch_elems += dispatched.numel()
            out = expert(dispatched) * probs[token_ids, slot_ids].unsqueeze(-1)
            y_latent.index_add_(0, token_ids, out)

        # 4. Normalize combined latent states before up-projecting back to d-dim.
        if self.combine_norm is not None:
            y_latent = self.combine_norm(y_latent)
        self.last_pre_up_rms = float(
            y_latent.to(torch.float32).pow(2).mean(dim=-1).sqrt().mean().item()
        )
        y_routed = self.up_proj(y_latent)

        # 5. Parallel shared expert operates in original d-dim space.
        y = y_routed
        if self.shared_expert is not None:
            y = y + self.shared_expert(x_flat)
        return y.reshape(orig_shape), dispatch_elems
```

配套单元测试覆盖以下验证项。它校验输入输出形状、参数量公式以及三类缩放模式下的 `All-to-All` 传输元素比例。它对比了硬裁剪与 `SiTU-GLU` 的输出上界及饱和区导数，验证硬裁剪饱和区斜率为 $0$ 而 `SiTU-GLU` 保持严格正斜率。测试还核对聚合后 `RMSNorm` 尺度，并检验 Quantile Balancing 在强偏置且含零负载专家场景下的收敛表现。它验证 QB 能在 1 步内恢复全部专家负载、2 步将峰值失衡比压至 $1.2\times$ 以内，同时确认直方图分位数与精确分位数一致：

```python title="test_latent_moe.py"
import pytest
import torch

from latent_moe_reference import (
    LatentMoELayer,
    StandardMoELayer,
    clamped_swiglu,
    quantile_balancing_step,
    situ_glu,
)


def count_module_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_shapes_params_communication_and_stability() -> None:
    torch.manual_seed(0)
    batch, seq_len = 2, 16
    num_tokens = batch * seq_len
    d, latent, m = 64, 32, 32  # alpha = d / latent = 2
    n_std, k_std = 8, 2
    n_lat, k_eff, k_mid, k_acc = 16, 2, 3, 4

    x = torch.randn(batch, seq_len, d)
    std = StandardMoELayer(d, m, n_std, k_std, shared_intermediate_size=d)
    lat_eff = LatentMoELayer(
        d, latent, m, n_lat, k_eff, shared_intermediate_size=d,
        swiglu_limit=10.0, latent_combine_layernorm=True,
    )
    lat_mid = LatentMoELayer(
        d, latent, m, n_lat, k_mid, shared_intermediate_size=d,
        swiglu_limit=10.0, latent_combine_layernorm=True,
    )
    lat_acc = LatentMoELayer(
        d, latent, m, n_lat, k_acc, shared_intermediate_size=d,
        swiglu_limit=10.0, latent_combine_layernorm=True,
    )
    lat_situ = LatentMoELayer(
        d, latent, m, n_lat, k_mid, shared_intermediate_size=d,
        swiglu_limit=None, situ_betas=(4.0, 25.0), latent_combine_layernorm=True,
    )

    y_std, elems_std = std(x)
    y_eff, elems_eff = lat_eff(x)
    y_mid, elems_mid = lat_mid(x)
    y_acc, elems_acc = lat_acc(x)
    y_situ, _ = lat_situ(x)
    assert y_std.shape == y_eff.shape == y_mid.shape == y_acc.shape == y_situ.shape == (batch, seq_len, d)

    # Routed expert parameter parity & projection parameter count
    assert count_module_params(std.experts) == std.routed_cost(num_tokens).total_routed_expert_params
    assert count_module_params(lat_eff.experts) == count_module_params(std.experts)
    assert count_module_params(lat_eff.down_proj) + count_module_params(lat_eff.up_proj) == 2 * d * latent
    assert lat_eff.router.in_features == d

    # All-to-All element count ratios: alpha reduction, 0.75x intermediate, 1.0x iso-bandwidth
    assert elems_std / elems_eff == d / latent
    assert elems_mid / elems_std == (k_mid * latent) / (k_std * d)
    assert elems_acc == elems_std

    # Hard clamp vs SiTU-GLU bounds under 100x adversarial input spikes
    x_spike = torch.randn(batch, seq_len, d) * 100.0
    lat_mid(x_spike)
    for expert in lat_mid.experts:
        if expert.last_stats:
            assert expert.last_stats["gate_max"] <= 10.0 + 1e-6
            assert -10.0 - 1e-6 <= expert.last_stats["up_min"]
            assert expert.last_stats["up_max"] <= 10.0 + 1e-6
    assert abs(lat_mid.last_pre_up_rms - 1.0) < 1e-2

    lat_situ(x_spike)
    for expert in lat_situ.experts:
        if expert.last_stats:
            assert expert.last_stats["act_abs_max"] <= 100.0 + 1e-5
    assert abs(lat_situ.last_pre_up_rms - 1.0) < 1e-2

    # Configuration guards
    for bad_latent in (0, d, d + 8):
        with pytest.raises(ValueError):
            LatentMoELayer(d, bad_latent, m, n_lat, k_eff)
    with pytest.raises(ValueError):
        LatentMoELayer(d, latent, m, n_lat, k_eff, swiglu_limit=0.0)
    with pytest.raises(ValueError):
        LatentMoELayer(d, latent, m, n_lat, k_eff, swiglu_limit=10.0, situ_betas=(4.0, 25.0))


def test_situ_glu_smoothness_and_quantile_balancing() -> None:
    # 1. SiTU-GLU bound |f| <= beta1 * beta2 and non-zero saturated slope vs hard clamp
    g_large = torch.tensor([12.0, 12.1])
    u_large = torch.tensor([12.0, 12.0])
    hard_out, _, _ = clamped_swiglu(g_large, u_large, limit=10.0)
    soft_out = situ_glu(g_large, u_large, beta1=4.0, beta2=25.0)
    assert float(hard_out[1].item() - hard_out[0].item()) == 0.0  # zero slope past clamp
    assert float(soft_out[1].item() - soft_out[0].item()) > 0.0   # non-zero smooth gradient
    assert float(situ_glu(torch.tensor([1e4]), torch.tensor([1e4]), 4.0, 25.0).abs().max().item()) <= 100.0 + 1e-5

    # Near-origin parity with vanilla SwiGLU
    g_small = torch.tensor([0.1, -0.1])
    u_small = torch.tensor([0.2, 0.3])
    vanilla = torch.nn.functional.silu(g_small) * u_small
    assert float((situ_glu(g_small, u_small, 4.0, 25.0) - vanilla).abs().max().item()) < 1e-4

    # 2. Quantile Balancing revives dying experts in 1 step and converges within 2 steps
    torch.manual_seed(7)
    m_tokens, n_experts, top_k = 1024, 16, 2
    target_load = m_tokens * top_k / n_experts  # 128 tokens/expert
    skew = torch.linspace(1.5, -1.5, steps=n_experts).unsqueeze(0)
    scores = torch.sigmoid(torch.randn(m_tokens, n_experts) * 0.5 + skew)
    zero_bias = torch.zeros(n_experts)

    idx_0, _, bias_1 = quantile_balancing_step(scores, zero_bias, top_k=top_k)
    _, _, bias_1_hist = quantile_balancing_step(scores, zero_bias, top_k=top_k, num_bins=512)
    assert abs(float(bias_1.mean().item())) < 1e-5
    assert float((bias_1 - bias_1_hist).abs().max().item()) < 0.02

    idx_1, _, bias_2 = quantile_balancing_step(scores, bias_1, top_k=top_k)
    idx_2, _, _ = quantile_balancing_step(scores, bias_2, top_k=top_k)
    load_0 = torch.bincount(idx_0.reshape(-1), minlength=n_experts).to(torch.float32)
    load_1 = torch.bincount(idx_1.reshape(-1), minlength=n_experts).to(torch.float32)
    load_2 = torch.bincount(idx_2.reshape(-1), minlength=n_experts).to(torch.float32)

    assert float(load_0.min().item()) == 0.0                 # dying experts before QB
    assert float(load_0.max().item()) / target_load > 4.0    # severe initial skew
    assert float(load_1.min().item()) / target_load > 0.7    # all experts revived in 1 step
    assert float(load_2.max().item()) / target_load < 1.2    # near-uniform within 2 steps
```

## 参考文献

1. Venmugil Elango, Nidhi Bhatia, Roger Waleffe, Rasoul Shafipour, Tomer Asida, et al. **[LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/abs/2601.18089)**. arXiv:2601.18089, 2026. — 提出 LatentMoE 架构、访存与通信 Roofline 建模、本征秩约束 $r_{\mathrm{eff}}$ 以及 $\ell\text{-MoE}_{\mathrm{eff}}$ / $\ell\text{-MoE}_{\mathrm{acc}}$ 两种缩放配方。
2. Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**（开源仓库：[MoonshotAI/Kimi-K3](https://github.com/MoonshotAI/Kimi-K3)）. arXiv:2607.24653, 2026. — 在 2.78T / 104.2B 激活、896 选 16 极稀疏规模下提出 Stable LatentMoE，涵盖 Normalized LatentMoE（式 11）、SiTU-GLU（式 12）与 Quantile Balancing（式 13–14 及分布式直方图分位数估计）。
3. NVIDIA et al. **[NVIDIA Nemotron 3: Efficient and Open Intelligence](https://arxiv.org/abs/2512.20856)**. arXiv:2512.20856, 2025. — 报告 Nemotron-3 Super 与 Ultra 在更大规模和更长训练周期下对 LatentMoE 架构的工程落地。
4. NVIDIA. **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)** (`main` @ `2906deb`, 2026-12-11). — 上游开源实现参考，核对 `moe_latent_size`、`moe_use_norm_before_up_proj`、`activation_func_clamp_value` / `clamped_swiglu`、`activation_func_tanh_clamp_scale` / `situ_glu`、`KimiK3MoELayer` 与 `moe_flops`。
5. OpenAI. **[gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)**. arXiv:2508.10925, 2025. — 公开大规模 MoE 模型中引入 `swiglu_limit` 门控激活硬裁剪的典型工程实践。
6. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024/2025. — 细粒度路由专家、全维共享专家残差支路与无辅助损失负载均衡（aux-loss-free load balancing）的经典架构参考。
