---
title: "Attention Residuals（AttnRes）：从均匀残差累加到深度方向注意力聚合"
subtitle: "从 PreNorm 残差稀释问题出发，拆解 Full AttnRes、Block AttnRes 及其流水线通信与两阶段推理实现"
date: "2026-12-18"
updated: "2026-12-18"
category: "model-architecture"
keywords: ["AttnRes", "残差连接", "Kimi K3", "流水线并行", "Megatron"]
summary: "标准 PreNorm 残差沿深度以固定权重 1 均匀累加各层输出，容易在深层网络中引发隐藏态膨胀与浅层稀释。本文结合 arXiv:2603.15031、Kimi K3（arXiv:2607.24653）与 Megatron-LM 源码，梳理 Full 与 Block AttnRes 的机制、流水线通信、两阶段推理与消融边界。"
featured: false
---

在 Kimi K3（2.78T 总参数、104.2B 激活参数、93 层）的架构设计中，信息流沿三个正交维度展开：序列维度采用 Kimi Delta Attention（KDA）与 Gated MLA 混合注意力（KDA 分块算子细节见 [Kimi Delta Attention（KDA）的逐通道门控与 Chunkwise 硬件高效实现](/post/kda-chunkwise-hardware-efficiency)），宽度维度采用 Stable LatentMoE（见 [Latent MoE 结构设计与训练稳定性分析](/post/latent-moe-architecture-and-stability)），深度维度则采用 **Attention Residuals（AttnRes）** 替代标准残差累加。

本文聚焦深度维度。结合 *Attention Residuals* 技术报告（`arXiv:2603.15031`）、*Kimi K3 Technical Report*（`arXiv:2607.24653`）、官方仓库 `MoonshotAI/Attention-Residuals`（提交 `85e2231`）与 `NVIDIA/Megatron-LM`（提交 `09de1a2`）中的 Kimi K3 源码，本文依次说明标准 PreNorm 残差在深层网络中的两类瓶颈、Full AttnRes 的设计动机、Block AttnRes 的系统压缩方案，以及分布式流水线通信、两阶段推理与消融实验给出的工程边界。

为保持公式紧凑，全文沿用 `arXiv:2603.15031` 的子层记号：单个 token 的隐藏向量维度为 $d$，模型包含 $L$ 个子层（将每个自注意力层与 MLP 层各计为 1 个子层，即 $L_b$ 个 Transformer 层对应 $L = 2 L_b$ 个子层）。记输入第 $l$ 个子层的隐藏态为 $\mathbf{h}_l \in \mathbb{R}^d$，词嵌入为 $\mathbf{h}_1$，第 $l$ 个子层的变换函数为 $f_l(\cdot)$。涉及 Kimi K3 实机分块配置时，下文会显式标注「Transformer 层」与「子层」的对应关系。

## 1. 标准 PreNorm 残差在深层网络中的两类瓶颈

现代语言模型普遍采用 PreNorm 残差更新：

$$
\mathbf{h}_l = \mathbf{h}_{l-1} + f_{l-1}(\mathbf{h}_{l-1})
$$

将递推式展开到第 1 层，第 $l$ 层的输入等于词嵌入与此前所有子层输出的直接求和：

$$
\mathbf{h}_l = \mathbf{h}_1 + \sum_{i=1}^{l-1} f_i(\mathbf{h}_i)
$$

在反向传播中，损失 $\mathcal{L}$ 对任意中间状态 $\mathbf{h}_l$ 的梯度包含一条恒等映射路径：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{h}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{h}_L} \prod_{j=l}^{L-1} \left(\mathbf{I} + \frac{\partial f_j}{\partial \mathbf{h}_j}\right)
$$

展开乘积后，恒等项 $\mathbf{I}$ 始终存在，避免了 PostNorm 中连乘归一化带来的梯度消失。但当网络加深到几十甚至近百个 Transformer 层（例如 Kimi K3 的 93 层、186 个子层）时，这种固定权重为 $1$ 的均匀累加会暴露两类具体问题：

1. **隐藏态范数膨胀与 PreNorm 稀释（PreNorm dilution）**：由于每层输出都以固定系数 $1$ 直接累加，主干隐藏态范数 $\|\mathbf{h}_l\|$ 随深度近似按 $O(L)$ 增长。进入更深层之前，PreNorm 会先把 $\mathbf{h}_l$ 重新归一化回固定尺度，单层输出在累加状态中的相对占比持续下降。深层为了在膨胀后的主干中产生足够影响，被迫学出越来越大的输出幅值；早期浅层的局部表示则被不断叠加的新输出稀释。
2. **单状态不可逆压缩与无法按需选择**：第 $l$ 层只能看到混合后的单一向量 $\mathbf{h}_{l-1}$，无法直接访问单个历史层输出 $f_i(\mathbf{h}_i)$。自注意力子层与 MLP 子层接收完全相同的等权和，既无法按输入内容强调或抑制某一段历史层，也无法找回被前序累加淹没的早期信息。

此前围绕残差连接的改进主要沿两条路径展开，但都未同时解决「跨层访问」与「输入依赖选择」：

- **单状态门控递推**（如 Highway Networks）：写成 $\mathbf{h}_l = (1 - \mathbf{g}_l) \odot \mathbf{h}_{l-1} + \mathbf{g}_l \odot f_{l-1}(\mathbf{h}_{l-1})$，虽引入了输入相关门控，但每层依然只能读取压缩后的紧邻前驱 $\mathbf{h}_{l-1}$，早期信息一旦被门控衰减就无法在更深层单独召回。
- **静态跨层连接**（如 DenseNet、DenseFormer）：允许每层读取所有前序层输出，但聚合系数在训练完成后固定为与输入无关的标量或通道投影权重，无法随当前 token 的上下文内容动态调整。

## 2. Full AttnRes：沿深度维度执行 Softmax 注意力

标准残差在深度轴上的行为，与 RNN 在时间轴上的隐状态递推具有直接对偶性：RNN 把所有历史 token 压缩进单一隐状态，Transformer 用序列维度的 Softmax 注意力替换时间递推，让每个位置按内容动态加权读取任意前序位置。Full AttnRes 把同一机制迁移到深度轴。

### 2.1 核心公式与核函数

在 Full AttnRes 中，第 $l$ 层不再对前序输出做等权求和，而是用概率归一化权重 $\alpha_{i \to l}$ 对词嵌入及所有前序子层输出做加权聚合（`arXiv:2603.15031` 式 1–4，`arXiv:2607.24653` 式 8–9）：

$$
\mathbf{h}_l = \sum_{i=0}^{l-1} \alpha_{i \to l} \cdot \mathbf{v}_i, \qquad \sum_{i=0}^{l-1} \alpha_{i \to l} = 1
$$

其中查询、键与值定义为：

$$
\mathbf{q}_l = \mathbf{w}_l \in \mathbb{R}^d, \qquad \mathbf{k}_i = \mathbf{v}_i = \begin{cases} \mathbf{h}_1, & i = 0 \\ f_i(\mathbf{h}_i), & 1 \le i \le l - 1 \end{cases}
$$

注意力权重采用带 Key 归一化的 Softmax 核：

$$
\phi(\mathbf{q}, \mathbf{k}) = \exp\!\left(\mathbf{q}^\top \operatorname{RMSNorm}(\mathbf{k})\right), \qquad \alpha_{i \to l} = \frac{\phi(\mathbf{q}_l, \mathbf{k}_i)}{\sum_{j=0}^{l-1} \phi(\mathbf{q}_l, \mathbf{k}_j)}
$$

### 2.2 三项关键设计决策

Full AttnRes 的参数增量极小，每层只新增一个伪查询向量 $\mathbf{w}_l \in \mathbb{R}^d$ 和一个 $\operatorname{RMSNorm}$。这一形式包含三项直接决定收敛稳定性和系统效率的设计：

1. **为什么查询 $\mathbf{w}_l$ 是层级静态参数，而非动态输入投影？**
   虽然 $\mathbf{w}_l$ 本身不随输入 token 变化，但参与点积的键 $\mathbf{k}_i = f_i(\mathbf{h}_i)$ 是当前 token 在第 $i$ 层的实际输出，因此最终权重 $\alpha_{i \to l}$ 仍然随每个 token 的语义内容动态变化。如果改用线性层从当前隐藏态动态投影出 $\mathbf{q}_l$，虽然 16 层消融实验的验证损失可从 `1.737` 进一步降到 `1.731`，但每层会增加 $d \times d$ 的参数矩阵，且 $\mathbf{q}_l$ 必须等前一层算完才能生成，从而强制解码阶段逐层串行读取历史缓存。固定为静态层级参数 $\mathbf{w}_l$ 将查询生成与前向计算解耦，这是后续两阶段批量推理能够摊销访存的前提。
2. **为什么只对 Key 做 RMSNorm，而不对 Value 做归一化？**
   不同深度的层输出在幅值上存在天然差异。如果不对 $\mathbf{k}_i$ 归一化，范数偏大的层会凭更大的点积幅值垄断 Softmax 权重，压制其他层的梯度信号。对 $\mathbf{k}_i$ 施加 $\operatorname{RMSNorm}$ 使竞争只取决于方向匹配度；同时保留未归一化的 $\mathbf{v}_i$ 参与加权求和，不破坏各层特征原本的相对幅度。聚合完成后，输出 $\mathbf{h}_l$ 再进入该子层常规的 PreNorm（`input_layernorm` 或 `pre_mlp_layernorm`）。
3. **为什么伪查询向量 $\mathbf{w}_l$ 必须零初始化？**
   在训练起点，如果将所有 $\mathbf{w}_l$ 初始化为 $\mathbf{0}$，则对所有源 $i$ 均有 $\mathbf{w}_l^\top \operatorname{RMSNorm}(\mathbf{k}_i) = 0$，Softmax 权重精确退化为均匀分布 $\alpha_{i \to l} = 1/l$。这让网络在初始化阶段呈现平滑的等权平均行为，避免了随机查询权重在训练初期放大激活方差引发的损失震荡。

### 2.3 Full AttnRes 的规模化瓶颈

单看计算量，序列长度 $T$ 往往达到数万至百万，而模型深度 $L$ 通常在 $10^2$ 量级，Full AttnRes 每 token 所需的 $O(L^2 d)$ 算术开销与主干矩阵乘相比可以忽略。在不开启激活重计算和流水线并行的小规模训练中，所有前序层输出原本就要留在显存里供反向传播使用，Full AttnRes 几乎不增加额外显存。

但进入大规模分布式预训练后，**激活重计算（Activation Checkpointing）**与**流水线并行（Pipeline Parallelism, PP）**是标配：

- 开启激活重计算时，普通残差架构可以随时丢弃已算完的中间层输出，反向传播时再按需重算；Full AttnRes 却要求把全部 $L$ 个子层输出全程保活，显存占用随深度呈 $O(Ld)$ 增长。
- 开启流水线并行时，下游 Stage 的每一层都需要访问此前所有 Stage 的历史层输出，跨 Stage 点对点通信量同样随深度增长到 $O(Ld)$。

本地算子融合可以压缩单卡访存，却无法消除跨 Stage 的 $O(Ld)$ 通信墙。这是引入 Block AttnRes 的直接原因。

## 3. Block AttnRes：块内累加、块间注意力与系统优化

Block AttnRes 在标准残差与 Full AttnRes 之间建立了一个可调粒度：保留块内的轻量残差累加，只在块级摘要之间执行深度注意力。下图对照了标准残差、Full AttnRes 与 Block AttnRes 的数据流结构与复杂度演进：

![标准 PreNorm 残差、Full AttnRes 与 Block AttnRes 深度聚合路径与复杂度对比](./assets/attnres-standard-vs-full-vs-block.svg)

### 3.1 块内归约与块间注意力形式化

将全模型 $L$ 个子层划分为 $N$ 个连续块 $\mathcal{B}_1, \dots, \mathcal{B}_N$，每块包含 $S = L / N$ 个子层（当 $L$ 不能被 $N$ 整除时，最后一个块承接余下的 $L \bmod N$ 个子层）。在块 $n$ 内部，各子层输出通过标准加法归约为单个块表征 $\mathbf{b}_n$（`arXiv:2603.15031` 式 5）：

$$
\mathbf{b}_n = \sum_{j \in \mathcal{B}_n} f_j(\mathbf{h}_j)
$$

记块 $n$ 内前 $i$ 个子层的累加部分和为 $\mathbf{b}_n^i$（满足 $\mathbf{b}_n^S = \mathbf{b}_n$），并固定令 $\mathbf{b}_0 = \mathbf{h}_1$，确保词嵌入始终作为独立源保留，不被第一块后续层淹没。

计算块 $n$ 内第 $i$ 个子层的输入 $\mathbf{h}_l$ 时，注意力所面对的值矩阵 $\mathbf{V}$ 由已完成的前序块表征与当前块部分和组成（`arXiv:2603.15031` 式 6，`arXiv:2607.24653` 式 10）：

$$
\mathbf{V} = \begin{cases}
\left[\mathbf{b}_0,\; \mathbf{b}_1,\; \dots,\; \mathbf{b}_{n-1}\right]^\top, & i = 1\text{（块内首层）} \\
\left[\mathbf{b}_0,\; \mathbf{b}_1,\; \dots,\; \mathbf{b}_{n-1},\; \mathbf{b}_n^{i-1}\right]^\top, & i \ge 2\text{（块内后续层）}
\end{cases}
$$

键矩阵仍取 $\mathbf{K} = \operatorname{RMSNorm}(\mathbf{V})$，Softmax 权重与加权求和沿用 Full AttnRes 的定义。全模型末尾的输出头之前，再执行一次最终汇聚，对 $\mathbf{b}_0$ 与全部 $N$ 个块表征做加权聚合。

> [!IMPORTANT]
> **块内部分和与完整块的尺度对齐**：块内第 2 层的部分和 $\mathbf{b}_n^1$ 只包含 1 个子层输出，而已完成块 $\mathbf{b}_{n-1}$ 累加了 $S$ 个子层输出，两者天然存在数倍的范数差。Block AttnRes 在计算注意力打分前对 $\mathbf{V}$ 的每一行独立执行 $\operatorname{RMSNorm}$，直接消除了「已完成块」与「块内部分和」之间的幅值偏置。

通过块级压缩，Block AttnRes 把深度状态显存与跨 Stage 通信从 $O(Ld)$ 压低到 $O(Nd)$，深度注意力算术复杂度从 $O(L^2 d)$ 降到 $O(LNd)$。参数 $N$ 连续连接了两种极端：$N = 1$ 退化为词嵌入独立保留的标准残差，$N = L$ 精确还原为 Full AttnRes。论文实证表明，$N \approx 8$ 即可回收绝大部分精度收益。

在 Kimi K3 中，模型主干共 **93 个 Transformer 层**（69 层 KDA 与 24 层 Gated MLA，合 186 个子层）。架构按每 12 个 Transformer 层（24 个子层）划为 1 个 AttnRes 块，构成 **8 个块**（前 7 块各含 12 层，第 8 块含剩余 9 层），加上独立保留的词嵌入 $\mathbf{b}_0$，末层输出汇聚共读取 **9 个深度源**。此外，Kimi K3 的 EAGLE-3 投机解码草稿头还直接取出第 1、第 4 与末个 AttnRes 块表征，拼接投影后作为低、中、高层融合特征（`arXiv:2607.24653` §4.1.4）。

### 3.2 流水线并行通信与跨阶段缓存

即便状态数量降到了 $N$，在采用交错 1F1B 流水线（Interleaved Pipeline Parallelism）的大规模集群上，如果每次 Stage 切换都重传完整历史块，仍然会产生大量冗余流量。

设流水线包含 $P$ 个物理 Stage、每个物理 Stage 承载 $V$ 个虚拟 Stage（总计 $C = PV$ 个流水线 chunk），平均每个物理 Stage 产出 $N_p$ 个块表征。第 $j$ 个 chunk 进入边界时已累积 $j N_p$ 个块：

- **朴素全量传输**：每次边界切换都发送全部已累积块，单 token 总通信量为（`arXiv:2603.15031` 式 7）：
  $$
  \mathrm{Comm}_{\mathrm{naive}} = \sum_{j=1}^{C-1} j N_p d = \frac{C(C-1)}{2} N_p d
  $$
  单次边界传输峰值随总 chunk 数呈 $O(C)$ 增长。
- **跨阶段本地缓存（Cross-Stage Caching）**：同一个物理 Rank 会按序执行虚拟阶段 $v = 1, 2, \dots, V$。只要物理 Rank 在本地保留前序虚拟阶段已经收到的块表征，从第 2 个虚拟阶段（$v \ge 2$）起，上游只需发送自该 Rank 上一次执行以来新产生的增量块（约 $P N_p$ 个），单 token 总通信量降为（`arXiv:2603.15031` 式 8）：
  $$
  \mathrm{Comm}_{\mathrm{cached}} = \frac{P(P-1)}{2} N_p d + (V - 1) P^2 N_p d
  $$
  单次边界通信峰值从 $O(C)$ 降至 $O(P)$，压缩了 $V$ 倍，在稳态 1F1B 调度下可与计算完全重叠，反向传播复用同一缓存策略。由于每个块在物理 Rank 上只存一份，叠加激活重计算清除块间注意力中间量后，每层激活显存与标准残差架构基本持平。论文报告在开启 PP 时，Block AttnRes 的端到端训练时间开销低于 **4%**（不开启 PP 时几乎可忽略）。

下图展示了 Block AttnRes 在深度分块、流水线跨阶段缓存传递以及两阶段推理访存摊销中的完整数据流：

![Block AttnRes 深度分块、流水线跨阶段增量缓存与两阶段推理数据流](./assets/block-attnres-pp-memory-flow.svg)

### 3.3 两阶段推理调度与长上下文 Prefill 显存控制

推理阶段的瓶颈从跨机通信转向单卡 HBM 访存带宽。若逐层独立读取前面所有已缓存的块表征，每层都要扫一遍 $N$ 个块，总访问次数为 $O(LN)$。

利用伪查询 $\mathbf{w}_l$ 与输入无关的特性，`arXiv:2603.15031` §4.2 设计了**两阶段计算（Two-Phase Computation）**策略（Algorithm 1）：

1. **Phase 1（块间批量注意力）**：进入块 $n$ 时，将块内全部 $S$ 层的伪查询拼成查询矩阵 $\mathbf{Q} = [\mathbf{w}_l]_{l \in \mathcal{B}_n} \in \mathbb{R}^{S \times d}$，对已缓存的块表征 $\mathbf{K}, \mathbf{V} = [\mathbf{b}_0; \dots; \mathbf{b}_{n-1}]$ 执行一次批量矩阵计算，同时返回每层的跨块未归一化输出 $\mathbf{o}_l^{(1)}$ 以及 Softmax 统计量（最大值 $m_l^{(1)}$ 与指数和 $\ell_l^{(1)}$）。原本需要读取 $S$ 次的块缓存被摊销为只读 $1$ 次。
2. **Phase 2（块内串行注意力 + Online Softmax 合并）**：在块内按顺序执行各层。块首层（$i=1$）直接输出 $\mathbf{h}_l = \mathbf{o}_l^{(1)} / \ell_l^{(1)}$；后续层（$i \ge 2$）仅对当前块部分和 $\mathbf{b}_n^{i-1}$ 计算单路统计量 $(\mathbf{o}_l^{(2)}, m_l^{(2)}, \ell_l^{(2)})$，再用 Online Softmax 逐元素合并两路结果：
   $$
   m_l = \max\!\left(m_l^{(1)},\; m_l^{(2)}\right), \qquad \mathbf{h}_l = \frac{e^{m_l^{(1)} - m_l}\,\mathbf{o}_l^{(1)} + e^{m_l^{(2)} - m_l}\,\mathbf{o}_l^{(2)}}{e^{m_l^{(1)} - m_l}\,\ell_l^{(1)} + e^{m_l^{(2)} - m_l}\,\ell_l^{(2)}}
   $$
   该合并算子纯属逐元素运算，可直接与相邻的残差加法或 PreNorm 融合，不额外落盘。

下表汇总了 `arXiv:2603.15031` Table 1 给出的单 token 每层残差机制访存 I/O 对比（不含子层函数 $f_l$ 内部访存；典型配置 $L = 128, N = 8, S = L / N = 16$）：

| 残差机制（采用两阶段推理调度） | 阶段分解 | 每层读 I/O | 每层写 I/O | 合计符号表达式 | 典型值（$L=128, N=8, S=16$） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 标准残差（PreNorm） | Residual Merge | $2d$ | $d$ | $3d$ | $3d$ |
| Full AttnRes | Phase 1（摊销）+ Phase 2 | $(N-1)d + (S-1)d$ | $d + d$ | $(S + N)d$ | $24d$ |
| Block AttnRes | Phase 1（摊销）+ Phase 2 | $\frac{N}{S}d + 3d$ | $d + d$ | $(\frac{N}{S} + 5)d$ | $5.5d$ |

Block AttnRes 将每层残差 I/O 从 Full AttnRes 的 $24d$ 压缩至 $5.5d$，仅比标准残差的 $3d$ 多出 $2.5d$。叠加 Phase 1 与块首层计算的部分重叠，典型推理负载下的端到端延迟开销低于 **2%**。

长上下文 Prefill 场景还需要控制块缓存的峰值显存。以 128K 序列、$N = 8$ 块为例，单卡完整存储 $N \cdot T \cdot d$ 个块元素大约需要 `15 GB` 显存。论文给出的应对方案是**沿序列维在 $P$ 张张量并行（TP）卡上切分块缓存**：Phase 1 在各卡本地序列分片独立执行；Phase 2 的 Online Softmax 合并直接嵌入标准 TP `Reduce-Scatter` 与 `All-Gather` 路径中完成。该切分将 128K 示例的单卡峰值显存压到约 `1.9 GB`；若同时启用 `16K` 粒度的 Chunked Prefill，额外显存进一步降到 **`0.3 GB` 以下**。

## 4. 开源实现拆解：官方逻辑与 Megatron-LM Kimi K3 源码对照

为了把公式对应到真实工程代码，下面直接对照 `NVIDIA/Megatron-LM` 提交 `09de1a2` 中 `megatron/bridge/models/kimi/kimi_k3/modeling/` 的 Block AttnRes 实现（与 `MoonshotAI/Attention-Residuals` 提交 `85e2231` 的参考伪代码保持数学等价，同时补齐了数值精度、激活重计算与 PP 打包细节）。

### 4.1 FP32 权重融合与 Key 归一化聚合

在 `megatron/bridge/models/kimi/kimi_k3/modeling/ops.py` 中，`attn_res_aggregate` 实现了单次跨块注意力聚合：

```python title="megatron/bridge/models/kimi/kimi_k3/modeling/ops.py (09de1a2)"
import torch
from torch import nn


def attn_res_aggregate(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    score_proj: nn.Linear,
    score_norm: nn.Module,
    output_norm: nn.Module,
) -> torch.Tensor:
    """Aggregate completed AttnRes block snapshots and the current intra-block prefix."""
    rows = torch.cat((block_residual, prefix_sum.unsqueeze(-2)), dim=-2)
    rows_float = rows.float()
    normalized = rows_float * torch.rsqrt(
        rows_float.square().mean(dim=-1, keepdim=True) + score_norm.eps
    )
    score_weight = score_norm.weight.float() * score_proj.weight.squeeze(0).float()
    scores = (normalized * score_weight).sum(dim=-1)
    probabilities = torch.softmax(scores, dim=-1)
    mixed = (probabilities.unsqueeze(-1) * rows_float).sum(dim=-2).to(rows.dtype)
    return output_norm(mixed)
```

这段实现包含三个工程细节：

1. **全程 FP32 归约**：`rows` 在归一化、打分、Softmax 与加权求和阶段统一升为 `float32`，仅在进入子层 PreNorm（`output_norm`）前转回原精度，防止深度累加值在 BF16 下出现舍入漂移。
2. **RMSNorm 缩放权重与伪查询融合**：因为 $\mathbf{w}_l^\top \big(\boldsymbol{\gamma} \odot \hat{\mathbf{k}}_i\big) = (\boldsymbol{\gamma} \odot \mathbf{w}_l)^\top \hat{\mathbf{k}}_i$，代码把 `score_norm.weight` 与 `score_proj.weight` 直接逐元素相乘为单个向量 `score_weight`，省去一次中间张量写回。
3. **Key 归一化、Value 保原幅**：`normalized` 仅用于计算 `scores`，最终加权求和乘的是未归一化的 `rows_float`；聚合结果 `mixed` 再交给该子层的 `input_layernorm` 或 `pre_mlp_layernorm`（末层输出汇聚时 `output_norm` 为 `nn.Identity()`，紧接模型最终 `final_norm`）。

### 4.2 无副作用状态传递与块边界切分

在 `MoonshotAI/Attention-Residuals` 的教学伪代码中，块历史保存在 Python `list` 中并用 `blocks.append(...)` 原地修改。进入 Megatron-LM 生产训练后，原地修改外部列表会破坏激活重计算（`checkpoint` replay）的确定性。因此，`megatron/bridge/models/kimi/kimi_k3/modeling/stack.py` 与 `pipeline.py` 将深度状态统一表达为两个不可变张量 `(prefix, bank)`：

```python title="megatron/bridge/models/kimi/kimi_k3/modeling/stack.py & pipeline.py (09de1a2, 节选)"
import torch


def kimi_k3_layer_step(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    *,
    is_attention: bool,
    source_index: int,
    block_size: int,
    aggregate_fn,
    input_norm,
    sublayer_fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional single-sublayer step matching KimiK3Layer.forward."""
    if is_attention:
        inputs = aggregate_fn(prefix, bank) if bank.shape[-2] else input_norm(prefix)
        block_start = source_index % block_size == 0
        if block_start:
            bank = torch.cat((bank, prefix.unsqueeze(-2)), dim=-2)
        output = sublayer_fn(inputs)
        prefix = output if block_start else prefix + output
    else:
        inputs = aggregate_fn(prefix, bank)
        output = sublayer_fn(inputs)
        prefix = prefix + output
    return prefix, bank


def pack_stage_boundary(prefix_sum: torch.Tensor, block_residual: torch.Tensor) -> torch.Tensor:
    """Pack intra-block prefix and completed snapshot bank into one PP tensor."""
    if block_residual.shape[-2] <= 0:
        raise ValueError("A pipeline boundary must follow the first AttnRes snapshot")
    return torch.cat((prefix_sum, block_residual.flatten(-2)), dim=-1)


def unpack_stage_boundary(
    packed: torch.Tensor, hidden_size: int, num_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack prefix and snapshot bank received across a pipeline boundary."""
    expected = (1 + num_rows) * hidden_size
    if packed.shape[-1] != expected:
        raise ValueError(
            f"stage-boundary payload width {packed.shape[-1]} != (1 + {num_rows}) * {hidden_size}"
        )
    prefix_sum = packed[..., :hidden_size].contiguous()
    block_residual = packed[..., hidden_size:].unflatten(-1, (num_rows, hidden_size)).contiguous()
    return prefix_sum, block_residual
```

对照 `stack.py` 与 `kimi_k3_config.py` 可以理清块边界的精确执行顺序（以 Kimi K3 的 `block_size = 12` 为例）：

- **第 0 个 Transformer 层（`source_index = 0`）进入时**：`bank` 为空（0 行），`prefix` 存放词嵌入 $\mathbf{h}_1$。注意力子层跳过跨块聚合，直接执行 `input_layernorm(prefix)`；随后触发 `block_start = True`，把 $\mathbf{h}_1$ 写入 `bank` 作为 $\mathbf{b}_0$，并用该层注意力输出重置 `prefix` 开启第 1 块。
- **第 12、24、…、84 个 Transformer 层进入时**：`prefix` 恰好是上一块全部 24 个子层累加完的完整块表征 $\mathbf{b}_n$。注意力子层先用 `aggregate_fn(prefix, bank)` 聚合 $[\mathbf{b}_0, \dots, \mathbf{b}_{n-1}, \mathbf{b}_n]$，再触发 `block_start = True` 将 $\mathbf{b}_n$ 固化进 `bank`，同时用本层注意力输出重新初始化 `prefix` 进入下一块。
- **跨 PP 阶段传输**：`KimiK3TransformerConfig` 开启了 `variable_seq_lengths = True`，因为每个 PP Stage 边界处的 `bank` 行数 `num_rows = (layer_idx + block_size - 1) // block_size` 随深度递增，需要通过 `pack_stage_boundary` 打包为 `(1 + num_rows) * hidden_size` 的单一连续张量并在边界动态协商形状。在 `Megatron-LM` 提交 `09de1a2` 中，Kimi K3 Bridge 暂未开放虚拟流水线（`virtual_pipeline_model_parallel_size is None`）；如果训练框架启用交错虚拟流水线（$V > 1$），则需在 Stage 间补充前文第 3.2 节的本地缓存增量传输逻辑。

## 5. 论文实证、消融结论与工程适用边界

### 5.1 Scaling Law 与 48B 预训练动态

`arXiv:2603.15031` §5.1 在 5 组 MoE 模型规模上（激活参数 `194M` 至 `528M`，训练 token `38.7B` 至 `119.0B`，上下文 `8192`）固定使用对基线调优的超参数，对比了 PreNorm 基线、Block AttnRes（$N = 8$）与 Full AttnRes，并拟合幂律 $\mathcal{L} = A \cdot C^{-\alpha}$（算力 $C$ 单位为 PFLOP/s-days）：

| 变体 | 幂律拟合公式 | 194M 激活验证损失 | 436M 激活验证损失 | 528M 激活验证损失 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline（PreNorm） | $1.891 \times C^{-0.057}$ | `1.931` | `1.766` | `1.719` |
| Block AttnRes（$N = 8$） | $1.870 \times C^{-0.058}$ | `1.909` | `1.746` | `1.693` |
| Full AttnRes | $1.865 \times C^{-0.057}$ | `1.899` | `1.737` | `1.692` |

在 `5.6` PFLOP/s-days 算力处，Block AttnRes 达到验证损失 `1.692`（基线为 `1.714`），等效于基线增加约 **1.25×** 训练算力才能达到的水平。在 528M 激活规模点上，Block AttnRes（`1.693`）与 Full AttnRes（`1.692`）的验证损失差距收窄至 `0.001`。

在更大规模的 Kimi Linear 48B（3B 激活、27 个 Transformer 层即 54 个子层，每 6 子层为 1 块构成 9 块 + 词嵌入，1.4T tokens 两阶段预训练）实验中（`arXiv:2603.15031` §5.2）：

- **训练动态**：PreNorm 基线的逐层输出幅值随深度单调攀升，且最早几层的梯度范数显著偏大；接入 Block AttnRes 后，输出幅值在每个块边界被选择性聚合重置，呈现有界的周期形态，梯度范数沿深度分布更均衡。
- **下游任务表现**：Block AttnRes 在全部评测基准上持平或优于同配方基线，多步推理与代码生成增幅最突出（Table 3）：

| 类别 | 基准任务 | Baseline | Block AttnRes | 变化 |
| :--- | :--- | :---: | :---: | :---: |
| 通用推理与知识 | GPQA-Diamond | 36.9 | **44.4** | +7.5 |
| | TriviaQA | 69.9 | **71.8** | +1.9 |
| | BBH | 76.3 | **78.0** | +1.7 |
| | MMLU | 73.5 | **74.6** | +1.1 |
| 数学与代码 | Math | 53.5 | **57.1** | +3.6 |
| | HumanEval | 59.1 | **62.2** | +3.1 |
| | MBPP | 72.0 | **73.9** | +1.9 |
| 中文理解 | C-Eval | 79.6 | **82.5** | +2.9 |
| | CMMLU | 82.0 | **82.9** | +0.9 |

### 5.2 关键组件消融与学到的深度模式

`arXiv:2603.15031` §5.3 在 16 个 Transformer 层配置（436M 激活参数组）上拆解了各组件贡献（Table 4）：

| 消融变体 | 16 层验证损失 | 核心观察 |
| :--- | :---: | :--- |
| Baseline（PreNorm） | `1.766` | 固定等权累加基线 |
| DenseFormer | `1.767` | 输入无关静态标量跨层加权，未带来增益 |
| SWA（仅保留最近 8 层 + 词嵌入） | `1.764` | 仅看局部近邻几乎无效，说明远距跨层回取是关键 |
| Full AttnRes | `1.737` | 静态伪查询 + RMSNorm Key + Softmax |
| ↳ 改用输入依赖动态 Query | `1.731` | 损失再降 `0.006`，但引入 $d^2$ 投影并破坏两阶段推理批处理 |
| ↳ 改用输入无关可学习标量权重 | `1.749` | 失去按内容选择能力，损失回升 `0.012` |
| ↳ 将 Softmax 换为 Sigmoid | `1.741` | 缺少源间概率竞争，选择性减弱 |
| ↳ 移除 Key 侧 RMSNorm | `1.743` | 高范数层主导打分，性能下降 |
| Block AttnRes（$S = 4$） | `1.746` | 显存与通信压至 $O(Nd)$，保留大部分收益 |
| ↳ 改用多头深度注意力（$H = 16$） | `1.752` | 分通道独立选层反而变差，说明层相关性在通道维整体一致 |
| ↳ 移除 Key 侧 RMSNorm | `1.750` | 完整块与部分和尺度失配，损失上升 |

块大小扫描（Fig. 6）显示，当 $S \in \{2, 4, 8\}$ 时验证损失稳定落在 `1.745–1.748` 附近，直到 $S$ 增大到 `16` 与 `32` 才逐步退化回基线。对学到的权重矩阵 $\alpha_{i \to l}$ 做可视化分析（Fig. 8），还能看到三个稳定规律：

- **局部主干叠加远距跳跃**：每层最高权重仍落在紧邻前驱（对角线占优），同时部分中深层会出现明显的非对角集中，形成学出来的跨层跳跃连接。
- **词嵌入持续保活**：源 $0$（$\mathbf{b}_0 = \mathbf{h}_1$）在全模型深度上始终保持非零权重，尤其在注意力子层输入前更明显。
- **子层分工差异**：Pre-Attention 输入倾向于更宽的跨层感受野，Pre-MLP 输入则更集中在最近表示，与「注意力负责路由聚合、MLP 负责局部变换」的功能分工一致。

### 5.3 工程落地边界与权衡清单

在决定是否将 Block AttnRes 引入自有训练与推理栈时，可以按以下边界做判断：

1. **深宽比收益与解码延迟的权衡**：在固定总计算量（$\approx 6.5 \times 10^{19}$ FLOPs）与激活参数（$\approx 2.3 \times 10^8$）的架构扫描中，PreNorm 基线的最优深宽比位于 $d_{\mathrm{model}} / L_b \approx 60$（损失 `1.847`），而 AttnRes 将最优点移至更深更窄的 $d_{\mathrm{model}} / L_b \approx 45$（损失 `1.802`）。但论文也指出，加深层数会拉长自回归解码的串行关键路径，线上选型仍需在验证损失与解码时延之间折中，不应盲目堆高深度。
2. **模型深度门槛**：当模型只有十几层且不面临严重的 PreNorm 稀释时，标准残差已足够稳定，引入跨 Stage 状态打包与两阶段 Kernel 的工程收益有限；深度达到数十至近百层（如 48B 54 子层、Kimi K3 93 层 186 子层）时，改善梯度均衡与跨层检索的收益更明确。
3. **四项必须对齐的工程细节**：
   - **初始化**：所有伪查询向量 $\mathbf{w}_l$ 必须严格零初始化；`score_norm` 的权重初始化为全 $1$，并保持 FP32 累加。
   - **重计算兼容**：在启用 Activation Checkpointing 时，将 `(prefix, bank)` 作为显式不可变张量传入与返回，避免原地修改容器引起重放状态错位；若启用 `distribute_saved_activations`，需将 `prefix` 与持久保存的 `bank` 隔离存储（见 `Megatron-LM` `stack.py` 第 298–303 行）。
   - **流水线调度匹配**：单虚拟阶段 PP 可通过动态宽度打包直接传输 `(prefix, bank)`；若使用交错虚拟流水线（$V > 1$），应实现物理 Rank 级块缓存与增量发送，避免边界通信随 $V$ 线性放大。
   - **长上下文推理**：当上下文达到 128K 以上时，必须将块缓存沿序列维切分到 TP 组并结合 Chunked Prefill，否则 $N \cdot T \cdot d$ 的额外缓存会迅速挤占 KV Cache 显存预算。

## 参考文献

1. Kimi Team (Guangyu Chen, Yu Zhang, Jianlin Su, et al.). **[Attention Residuals](https://arxiv.org/abs/2603.15031)**. arXiv:2603.15031, 2026. — 提出 Full AttnRes 与 Block AttnRes、跨阶段流水线缓存、两阶段推理调度、Scaling Law 与 48B 预训练消融实验。
2. Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**. arXiv:2607.24653, 2026. — 介绍 Kimi K3 三维扩展架构，以及 93 层主干按 12 层划为 8 个 AttnRes 块（含词嵌入共 9 源）的落地配置。
3. Moonshot AI. **[MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals)**（commit `85e2231`, 2026）. — AttnRes 官方仓库与 PyTorch 风格参考伪代码。
4. NVIDIA. **[NVIDIA/Megatron-LM — Kimi K3 Modeling](https://github.com/NVIDIA/Megatron-LM/tree/09de1a2/megatron/bridge/models/kimi/kimi_k3)**（commit `09de1a2`, 2026）. — Megatron-LM 中 `attn_res_aggregate`、`KimiK3Layer`/`KimiK3Stack` 与 `pack_stage_boundary` 的开源训练实现。
5. Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. **[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)**. CVPR 2016 / arXiv:1512.03385. — 标准恒等映射残差连接的原始工作。
6. Ruibin Xiong et al. **[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)**. ICML 2020 / arXiv:2002.04745. — 分析 PreNorm 与 PostNorm 在梯度传播和深层激活尺度上的差异。
7. Maxim Milakov, Natalia Gimelshein. **[Online Normalizer Calculation for Softmax](https://arxiv.org/abs/1805.02867)**. arXiv:1805.02867, 2018. — Block AttnRes 两阶段推理合并跨块与块内注意力所采用的 Online Softmax 算法。
8. Matteo Pagliardini, Daniele Paliotta, Martin Jaggi, François Fleuret. **[DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging](https://arxiv.org/abs/2402.02622)**. arXiv:2402.02622, 2024. — 静态标量跨层加权基线，用于对照输入依赖深度注意力的作用。
