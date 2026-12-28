---
title: "Kimi Delta Attention（KDA）的逐通道门控与 Chunkwise 硬件高效实现"
subtitle: "分析线性注意力逐通道衰减的数值与算力瓶颈，推导 Key 绑定化简与 WY / UT 分块矩阵化算子"
date: "2026-12-09"
updated: "2026-12-09"
category: "hardware-kernel"
keywords: ["KDA", "线性注意力", "Gated DeltaNet", "Chunkwise 并行", "Tensor Core"]
summary: "Kimi Delta Attention（KDA）引入逐通道对角遗忘门控，本身并不比标量门控的 Gated DeltaNet 更硬件友好。本文回顾线性注意力从累加记忆到门控 Delta 规则的演化，推导逐通道衰减在 Chunkwise 并行中的数值与算力瓶颈，并说明 KDA 如何通过 Key 绑定与 WY/UT 变换将计算收回 Tensor Core GEMM。"
featured: false
---

工程讨论中常出现一个容易误解的说法：「Kimi Delta Attention（KDA）比 Gated DeltaNet（GDN）更硬件友好」。事实恰恰相反：KDA 把遗忘门从每个注意力头共享一个标量细化为逐通道对角矩阵 $\operatorname{Diag}(\boldsymbol{\alpha}_t)$，这种表达形式在分块并行化时比标量门控更难处理，也更容易引发数值上溢。

KDA 真正的算子贡献不是「逐通道门控天然便宜」，而是通过一组代数约束，把通用对角加低秩（DPLR）转移矩阵里的低秩向量全部绑定到当前 Key 上。这个约束砍掉了分块算法里的两步二级分块（Secondary Chunking）和三次矩阵乘法，使逐通道门控的 Kernel 吞吐在 64K 长度内达到通用 DPLR 实现的约 2 倍，并逼近标量门控的 GDN。

为避免不同文献在矩阵转置约定上混用，全文统一采用 Kimi Linear 与 `flash-linear-attention`（`fla/ops/kda`）的形状约定：单头序列长度为 $T$，键与查询维度为 $d_k$，值维度为 $d_v$（常见 $d_k = d_v = d_h$）；第 $t$ 步的输入列向量满足 $\mathbf{q}_t, \mathbf{k}_t \in \mathbb{R}^{d_k}$、$\mathbf{v}_t \in \mathbb{R}^{d_v}$，状态矩阵为 $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$（$\mathbf{S}_0 = \mathbf{0}$），输出读出为 $\mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t \in \mathbb{R}^{d_v}$。

## 1. 线性注意力的硬件瓶颈：为什么逐 Token 递推喂不饱 GPU

标准 Softmax Attention 在长上下文场景面临两类刚性开销：训练与 Prefill 阶段需要计算全部历史两两相似度，计算量随序列长度呈 $O(T^2)$ 增长；自回归 Decode 阶段必须常驻并逐 token 搬运线性膨胀的 KV Cache，在 1M 上下文下解码吞吐直接受限于显存带宽。

线性注意力通过去掉 Softmax、利用矩阵乘法结合律交换求值顺序来打破二次复杂度。对因果序列有：

$$
\mathbf{o}_t = \sum_{j=1}^{t} (\mathbf{q}_t^\top \mathbf{k}_j)\,\mathbf{v}_j = \left(\sum_{j=1}^{t} \mathbf{k}_j \mathbf{v}_j^\top\right)^{\!\top} \mathbf{q}_t = \mathbf{S}_t^\top \mathbf{q}_t
$$

括号内的状态矩阵 $\mathbf{S}_t = \sum_{j=1}^{t} \mathbf{k}_j \mathbf{v}_j^\top \in \mathbb{R}^{d_k \times d_v}$ 尺寸固定，与序列长度 $T$ 无关，可以按 RNN 形式增量维护：

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top
$$

单看渐近复杂度，训练和 Prefill 降到了 $O(T)$，解码每步访存降为 $O(1)$。但如果在 GPU 上按上述递推逐 token 执行训练或 Prefill，硬件利用率会极低，原因来自两处叠加瓶颈：

1. **序列维度的严格顺序依赖**：第 $t$ 步必须等待 $\mathbf{S}_{t-1}$ 写回，无法沿序列长度并行展开。
2. **极低的算术强度（Arithmetic Intensity）**：每一步只做一次秩-1 外积更新（约 $2 d_k d_v$ 次浮点运算），却要对整个状态矩阵 $\mathbf{S} \in \mathbb{R}^{d_k \times d_v}$ 完成一读一写（BF16 下约 $4 d_k d_v$ 字节）。算术强度仅有约 $0.5\text{ FLOP/Byte}$，远低于现代 GPU Tensor Core 数百 FLOP/Byte 的 Roofline 拐点，算子完全被访存带宽卡死，Tensor Core 长期空转。

因此，工程上可落地的线性注意力都采用 **Chunkwise 并行算法**（分块并行）：把长度为 $T$ 的序列切分为固定块长 $C$（通常 $C = 64$）的若干块。块内把递推展开为稠密矩阵乘法（GEMM）送入 Tensor Core 并行计算，仅在 $T/C$ 个块边界之间串行传递状态矩阵 $\mathbf{S}_{[c]}$。

GDN、通用 DPLR 与 KDA 的计算框架都遵循这一分块范式，真正的效率分水岭出现在**块内并行化如何处理状态衰减项**。

## 2. 记忆管理演化：从朴素累加到 GDN 与 KDA

早期朴素线性注意力在真实语言建模任务上显著落后于 Softmax Attention，根源在于**有限容量干扰**：$\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ 的自由度固定，持续叠加外积 $\mathbf{k}_t \mathbf{v}_t^\top$ 会导致不同键值对在有限维度内互相碰撞、无法精确读出。围绕「如何管理这块固定大小的记忆矩阵」，线性注意力沿两条互补路线演进：

### 2.1 遗忘门控与 Delta 规则的互补

- **路线 1：遗忘门控（Decay / Gating）——批量清空旧记忆**。在递推中引入数据依赖的衰减系数，让模型在状态饱和前主动压低过时信息的权重。RetNet 采用固定标量衰减，Mamba-2 采用数据依赖的标量衰减 $\alpha_t \in (0, 1)$，而 GLA（Gated Linear Attention）则引入逐通道对角衰减 $\operatorname{Diag}(\boldsymbol{\alpha}_t)$：
  $$
  \mathbf{S}_t = \operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top, \qquad \boldsymbol{\alpha}_t \in (0, 1)^{d_k}
  $$
- **路线 2：Delta 规则——纠错式定点改写**。单纯衰减无法在不伤及其他记忆的前提下精准替换某个特定键的值。DeltaNet 借鉴 Fast Weight Programmer 与经典 Delta 学习规则，写入前先用当前 $\mathbf{k}_t$ 从旧状态读出预测值 $\mathbf{S}_{t-1}^\top \mathbf{k}_t$，仅按学习率 $\beta_t \in (0, 1)$ 写入残差 $\mathbf{v}_t - \mathbf{S}_{t-1}^\top \mathbf{k}_t$：
  $$
  \mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \left(\mathbf{v}_t - \mathbf{S}_{t-1}^\top \mathbf{k}_t\right)^\top = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
  $$
  式中的 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 构成广义 Householder 变换，负责先擦除旧值在 $\mathbf{k}_t$ 方向的分量，再写入新值。

两条路线恰好互补：遗忘门负责快速清空大片历史，Delta 规则负责精确覆写单条关联。将两者结合即得到 **Gated DeltaNet（GDN）**（Yang et al., ICLR 2025）：

$$
\mathbf{S}_t = \alpha_t \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
$$

在 GDN 中，$\alpha_t \in (0, 1)$ 是每个注意力头共享的标量遗忘门，整个更新过程等价于对记忆矩阵做带权重衰减（Weight Decay）的在线梯度下降。

### 2.2 KDA 的细化与 3:1 混合架构共识

GDN 的局限在于遗忘粒度偏粗：标量 $\alpha_t$ 像一把总闸，只要调低 $\alpha_t$ 清理某一类过时信息，同一注意力头里的所有特征通道都会被等比例冲淡。

Kimi Linear 提出的 **KDA（Kimi Delta Attention）** 将标量 $\alpha_t$ 细化为逐通道对角矩阵 $\operatorname{Diag}(\boldsymbol{\alpha}_t)$（$\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$）：

$$
\mathbf{S}_t = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
$$

注意这里两个矩阵的乘法顺序不能交换：由于对角矩阵 $\operatorname{Diag}(\boldsymbol{\alpha}_t)$ 与秩-1 投影 $\mathbf{k}_t \mathbf{k}_t^\top$ 不满足交换律，KDA 定义的是**先按通道衰减旧状态 $\tilde{\mathbf{S}}_{t-1} = \operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1}$，再对衰减后的状态执行 Delta 纠错写入** $\mathbf{S}_t = \tilde{\mathbf{S}}_{t-1} + \beta_t \mathbf{k}_t (\mathbf{v}_t - \tilde{\mathbf{S}}_{t-1}^\top \mathbf{k}_t)^\top$。

下表梳理了线性注意力各阶段解决的核心痛点及生产落地的混合架构配置：

| 机制 / 架构 | 状态转移形式 $\mathbf{S}_t = \mathbf{T}_t \mathbf{S}_{t-1} + \Delta_t$ | 解决的核心痛点 | 遗忘粒度 |
| :--- | :--- | :--- | :--- |
| 朴素线性注意力 | $\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | 打破 $O(T^2)$ 复杂度与线性增长 KV Cache | 无 |
| GLA | $\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | 数据依赖衰减，缓解有限状态饱和 | 逐通道 |
| DeltaNet | $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | 纠错式定点覆写，提升上下文检索 | 无整体遗忘 |
| Gated DeltaNet（GDN） | $\alpha_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | 结合整体清空与定点修改 | 每头标量 |
| 通用 DPLR（如 RWKV-7） | $(\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | 最大化对角加低秩状态转移自由度 | 逐通道 |
| KDA（Kimi Linear） | $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | 在保留逐通道遗忘与 Delta 语义下压缩算子开销 | 逐通道 |

在工业界大规模模型中，纯线性层依然无法替代无损检索（固定矩阵终究是有损压缩），因此主流方案普遍采用 **3:1 混合层配比**（75% 线性层 + 25% 全注意力层）：

- **Qwen3-Next** 采用 3 层 Gated DeltaNet + 1 层带输出 Sigmoid 门的 Gated Full Attention（线性层配合因果 Conv1D 与 Q/K L2 归一化，全注意力层借输出门抑制 Attention Sink 与异常大激活）。
- **Kimi Linear** 采用 3 层 KDA + 1 层无位置编码（NoPE）的 MLA（由 KDA 衰减机制隐式提供位置偏置）。据 Kimi Linear 论文报告，在同配方预训练对比中，短上下文 MMLU-Pro 上 KDA 混合架构达到 51.0，高于 GDN 混合基线的 47.9 与全 MLA 基线的 47.2；在 1M 上下文推理中，KV Cache 最多减少 75%，解码吞吐最高提升至全注意力的 6 倍。

## 3. 标量门控为什么便宜，逐通道门控加上通用 DPLR 贵在哪里

要看清 KDA 究竟省下了什么开销，需要先在分块推导里追踪**累积衰减**（Cumulative Decay）。

考察长度为 $C$ 的单个 Chunk（块内局部下标 $r \in \{1, \dots, C\}$）。记每步逐通道对数衰减为 $\mathbf{g}_r = \log \boldsymbol{\alpha}_r \in (-\infty, 0]^{d_k}$，块内前缀对数累积为：

$$
\boldsymbol{\gamma}_r = \sum_{m=1}^{r} \mathbf{g}_m \in (-\infty, 0]^{d_k}, \qquad \boldsymbol{\Gamma}_r = \operatorname{Diag}\!\left(\exp(\boldsymbol{\gamma}_r)\right)
$$

位置 $j$ 的写入信息传递到块内后续位置 $r$（$1 \le j \le r \le C$）时，需要乘上区间 $(j, r]$ 内的相对累积衰减：

$$
\boldsymbol{\Gamma}_{j \to r} = \prod_{m=j+1}^{r} \operatorname{Diag}(\boldsymbol{\alpha}_m) = \boldsymbol{\Gamma}_r \boldsymbol{\Gamma}_j^{-1} = \operatorname{Diag}\!\left(\exp(\boldsymbol{\gamma}_r - \boldsymbol{\gamma}_j)\right)
$$

由此产生的块内加权内积矩阵（衰减 Gram 矩阵）通式为：

$$
A_{r, j}^{qk} = \mathbf{q}_r^\top \boldsymbol{\Gamma}_{j \to r} \mathbf{k}_j = \sum_{d=1}^{d_k} q_{r, d} \, \exp\!\left(\gamma_{r, d} - \gamma_{j, d}\right) k_{j, d}, \qquad r \ge j
$$

![GDN 标量门控、通用 DPLR 与 KDA Key 绑定特化在状态转移、块内 Gram 构造与硬件算力特征上的对比](./assets/kda-gating-dplr-comparison.svg)

对照上图的三列路径，标量门控与逐通道门控在 GPU 算子实现上的分叉非常清晰：

### 3.1 标量门控（GDN）为什么几乎零额外成本

在 GDN 中，$\gamma_r$ 是与通道下标 $d$ 无关的标量。因此 $\exp(\gamma_r - \gamma_j)$ 可以直接提到通道求和符号 $\sum_{d=1}^{d_k}$ 外侧：

$$
A_{r, j}^{qk} = \exp(\gamma_r - \gamma_j) \sum_{d=1}^{d_k} q_{r, d} k_{j, d} \implies \mathbf{A}^{qk} = \operatorname{Tril}\!\left(\mathbf{Q}\mathbf{K}^\top\right) \odot \mathbf{D}_{\text{scalar}}
$$

这里 $\mathbf{Q}\mathbf{K}^\top$ 是一次标准的 BF16/FP16 Tensor Core GEMM，外部乘上的 $\mathbf{D}_{\text{scalar}}$ 满足 $\gamma_r - \gamma_j \le 0$，元素严格落在 $(0, 1]$ 之间，既不需要拆分成 $e^{\gamma_r} \cdot e^{-\gamma_j}$，也不存在倒数上溢风险。

### 3.2 逐通道门控叠加通用 DPLR 的两笔「硬件税」

当衰减升级为逐通道向量 $\boldsymbol{\gamma}_r \in \mathbb{R}^{d_k}$ 时，$\exp(\gamma_{r, d} - \gamma_{j, d})$ 夹在通道内积 $\sum_d$ 内部，无法提到矩阵乘法外侧，从而同时触发两笔代价：

1. **数值稳定性税（$1/\Gamma$ 上溢与二级分块）**：若试图直接按 $\exp(\gamma_{r,d}) \cdot \exp(-\gamma_{j,d})$ 拆成两次逐元素缩放加一次整块 GEMM，那么当块内累积对数衰减很负（例如 64 步累积至 $\gamma_{j, d} = -30$）时，倒数因子 $1/\Gamma_{j,d} = \exp(-\gamma_{j,d}) = e^{30} \approx 10^{13}$ 会迅速溢出半精度表示范围。
   前作 GLA 的解法是在对数域维护 $\boldsymbol{\gamma}_r$ 并引入**二级分块（Secondary Chunking）**：将 $C = 64$ 的块进一步切成 $4$ 个长度为 $B_s = 16$ 的子块（Tile）：
   - **偏对角子块（$r$ 在子块 $p$、$j$ 在子块 $q$，且 $p > q$）**：取子块 $q$ 末尾位置 $m$ 作为锚点。由于 $r > m \ge j$ 且每步 $\mathbf{g}_t \le \mathbf{0}$，恒有 $\gamma_{r, d} - \gamma_{m, d} \le 0$ 且 $\gamma_{m, d} - \gamma_{j, d} \le 0$。两边指数都严格落在 $(0, 1]$，可以安全改写为半精度 Tensor Core GEMM：
     $$
     \mathbf{A}_{(p, q)}^{qk} = \left(\mathbf{Q}_{(p)} \odot e^{\boldsymbol{\gamma}_{(p)} - \boldsymbol{\gamma}_m}\right)\left(\mathbf{K}_{(q)} \odot e^{\boldsymbol{\gamma}_m - \boldsymbol{\gamma}_{(q)}}\right)^\top
     $$
   - **对角子块（$p = q$，$r, j$ 位于同一 $16$-token 子块内）**：不存在能把所有 $r \ge j$ 分隔开的单一锚点，只能在寄存器中以 FP32 直接按差值 $\exp(\gamma_{r, d} - \gamma_{j, d})$ 归约，无法走半精度 Tensor Core，拉低整体算力吞吐。
2. **通用 DPLR 的额外算力与 I/O 税**：对于通用对角加低秩更新（如 RWKV-7）
   $$
   \mathbf{S}_t = \left(\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top\right)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top
   $$
   由于低秩向量 $\mathbf{a}_t, \mathbf{b}_t$ 与键向量 $\mathbf{k}_t$ 三者相互独立，将递推写为 $\mathbf{S}_r = \operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1} + \mathbf{a}_r \mathbf{z}_r^\top + \mathbf{k}_r \mathbf{v}_r^\top$（其中 $\mathbf{z}_r^\top = -\mathbf{b}_r^\top \mathbf{S}_{r-1}$）后，块内同时存在 $\mathbf{a}_j \mathbf{z}_j^\top$ 与 $\mathbf{k}_j \mathbf{v}_j^\top$ **两条独立的秩-1 写入流**。
   展开块内递推与输出公式时，算子不得不构造 **4 组**不同的衰减 Gram 矩阵——$\mathbf{A}^{ba}$、$\mathbf{A}^{bk}$、$\mathbf{A}^{qa}$、$\mathbf{A}^{qk}$（需要执行 4 轮二级分块），并在块内右端项、块间状态更新与输出累加中多出 3 次独立 GEMM 及对应的 HBM 中间张量读写。

> [!IMPORTANT] 核心权衡
> 逐通道门控提供了更细粒度的记忆管理能力，但如果按通用 DPLR 形式直接分块，需要同时支付「二级分块 + FP32 稳态」与「双秩-1 流带来的 4 组衰减 Gram + 3 次冗余 GEMM」两笔硬件税。

## 4. KDA 的代数化简与 WY / UT 分块并行推导

KDA 的突破口在于把通用 DPLR 的独立低秩自由度收回经典 Delta 规则的结构约束之内。

### 4.1 把低秩向量绑定到 Key：砍掉 2 步二级分块与 3 次 GEMM

展开 KDA 的状态转移矩阵：

$$
\mathbf{T}_t = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\operatorname{Diag}(\boldsymbol{\alpha}_t) = \operatorname{Diag}(\boldsymbol{\alpha}_t) - (\beta_t \mathbf{k}_t)(\mathbf{k}_t \odot \boldsymbol{\alpha}_t)^\top
$$

对照通用 DPLR 形式 $\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top$，KDA 等价于施加了两条绑定约束：

$$
\mathbf{a}_t = \beta_t \mathbf{k}_t, \qquad \mathbf{b}_t = \mathbf{k}_t \odot \boldsymbol{\alpha}_t
$$

这个绑定让块内原本分离的两条秩-1 流合并为一条。在块内局部步 $r \in \{1, \dots, C\}$ 定义**净写入向量（Pseudo-Value）** $\mathbf{u}_r \in \mathbb{R}^{d_v}$：

$$
\mathbf{u}_r^\top := \beta_r \left(\mathbf{v}_r^\top - \mathbf{k}_r^\top \operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1}\right)
$$

于是 KDA 的块内递推退化为**仅含单条秩-1 流的纯对角衰减累加**：

$$
\mathbf{S}_r = \operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1} + \mathbf{k}_r \mathbf{u}_r^\top
$$

从块入口状态 $\mathbf{S}_{[c]} := \mathbf{S}_{(c-1)C}$ 展开到步 $r$，立得：

$$
\mathbf{S}_r = \boldsymbol{\Gamma}_r \mathbf{S}_{[c]} + \sum_{j=1}^{r} \boldsymbol{\Gamma}_{j \to r} \mathbf{k}_j \mathbf{u}_j^\top
$$

观察 $\mathbf{b}_r^\top \boldsymbol{\Gamma}_{j \to r-1} = \mathbf{k}_r^\top \operatorname{Diag}(\boldsymbol{\alpha}_r)\boldsymbol{\Gamma}_{j \to r-1} = \mathbf{k}_r^\top \boldsymbol{\Gamma}_{j \to r}$，将 $\mathbf{S}_{r-1}$ 代回 $\mathbf{u}_r^\top$ 的定义，各项立即对齐并发生连锁消元：

1. **4 步二级分块减半为 2 步**：原本通用的 $\mathbf{A}^{ba}$ 与 $\mathbf{A}^{bk}$ 塌缩为同一个矩阵 $\mathbf{A}^{kk}$；原本的 $\mathbf{A}^{qa}$ 与 $\mathbf{A}^{qk}$ 合并为同一个矩阵 $\mathbf{A}^{qk}$。二级分块计算与 FP32 对角 Tile 开销直接砍半。
2. **省掉 3 次矩阵乘法**：
   - 求解净写入 $\mathbf{U}$ 时，$\mathbf{v}_r$ 直接进入右端项 $\beta_r \mathbf{v}_r$，省去通用 DPLR 中计算 $\mathbf{A}^{bk}\mathbf{V}$ 的一次 GEMM；
   - 块间状态更新中，原本的 $\tilde{\mathbf{A}}^\top \mathbf{Z}_{[c]} + \tilde{\mathbf{K}}^\top \mathbf{V}$ 合并为单次 GEMM $\tilde{\mathbf{K}}^\top \mathbf{U}$；
   - 块内输出累加中，原本的 $\mathbf{A}^{qa}\mathbf{Z}_{[c]} + \mathbf{A}^{qk}\mathbf{V}$ 合并为单次 GEMM $\mathbf{A}^{qk}\mathbf{U}$。
3. **语义对齐**：通用 DPLR 放开 $\mathbf{a}_t, \mathbf{b}_t, \mathbf{k}_t$ 后反而偏离了 Delta 规则的纠错语义；Key 绑定既省去了算力，又保留了精确擦除再写入的机制。

### 4.2 WY 表示、UT 变换与三阶段 Chunkwise 流水线

将上节得到的 $\operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1} = \boldsymbol{\Gamma}_r \mathbf{S}_{[c]} + \sum_{j=1}^{r-1} \boldsymbol{\Gamma}_{j \to r}\mathbf{k}_j \mathbf{u}_j^\top$ 代入 $\mathbf{u}_r^\top$ 的定义，移项整理得到关于块内净写入矩阵 $\mathbf{U}_{[c]} = [\mathbf{u}_1, \dots, \mathbf{u}_C]^\top \in \mathbb{R}^{C \times d_v}$ 的单位下三角线性方程组：

$$
\left(\mathbf{I} + \mathbf{M}_{[c]}\right)\mathbf{U}_{[c]} = \operatorname{Diag}(\boldsymbol{\beta}_{[c]})\mathbf{V}_{[c]} - \operatorname{Diag}(\boldsymbol{\beta}_{[c]})\left(\mathbf{K}_{[c]} \odot e^{\boldsymbol{\gamma}}\right)\mathbf{S}_{[c]}
$$

其中 $\boldsymbol{\gamma} = [\boldsymbol{\gamma}_1, \dots, \boldsymbol{\gamma}_C]^\top \in \mathbb{R}^{C \times d_k}$ 为块内逐行堆叠的对数累积衰减矩阵（下文 $\boldsymbol{\gamma}_C - \boldsymbol{\gamma}$ 表示末行向量 $\boldsymbol{\gamma}_C$ 按行广播减 $\boldsymbol{\gamma}$），$\mathbf{M}_{[c]} \in \mathbb{R}^{C \times C}$ 是严格下三角矩阵（对角线及上三角全为 $0$）：

$$
\left(\mathbf{M}_{[c]}\right)_{r, j} = \begin{cases} \beta_r\,\mathbf{k}_r^\top \operatorname{Diag}\!\left(e^{\boldsymbol{\gamma}_r - \boldsymbol{\gamma}_j}\right)\mathbf{k}_j, & r > j \\ 0, & r \le j \end{cases}
$$

借助数值线性代数中压缩连乘 Householder 变换的 **WY 表示**（Compact WY Representation），记单位下三角逆矩阵 $\mathbf{T}_{[c]} = (\mathbf{I} + \mathbf{M}_{[c]})^{-1} \in \mathbb{R}^{C \times C}$，即可把依赖块入口状态 $\mathbf{S}_{[c]}$ 的部分与仅依赖当前块输入的部分彻底解耦：

$$
\mathbf{U}_{[c]} = \underbrace{\mathbf{T}_{[c]}\operatorname{Diag}(\boldsymbol{\beta}_{[c]})\mathbf{V}_{[c]}}_{\tilde{\mathbf{U}}_{[c]}} - \underbrace{\mathbf{T}_{[c]}\operatorname{Diag}(\boldsymbol{\beta}_{[c]})\left(\mathbf{K}_{[c]} \odot e^{\boldsymbol{\gamma}}\right)}_{\mathbf{W}_{[c]}}\mathbf{S}_{[c]}
$$

这里还有一个关键的算子细节：**UT 变换（UT Transform）对非 Matmul FLOPs 的削减**。在 GPU 上，如果按朴素 WY 递推逐行构造 $\mathbf{W}_{[c]}$，会产生大量细碎的逐元素缩放与访存操作（non-matmul FLOPs），拖慢整体 Kernel 速度。参照 Joffrain 等人的 UT 变换思想与 Comba 的参数化方式，恒等式

$$
\left(\mathbf{I} + \operatorname{StrictTril}\!\left(\operatorname{Diag}(\boldsymbol{\beta})\mathbf{A}^{kk}\right)\right)^{-1}\operatorname{Diag}(\boldsymbol{\beta}) = \left(\operatorname{Diag}(\boldsymbol{\beta})^{-1} + \operatorname{StrictTril}(\mathbf{A}^{kk})\right)^{-1}
$$

将标量步长 $\boldsymbol{\beta}$ 直接吸收进三角求逆结构。工程实现中（如 `fla/ops/kda`），为防止 $\beta_r \to 0$ 时 $\beta_r^{-1}$ 数值奇异，Kernel 通常保持单位下三角矩阵 $\mathbf{T}_{[c]} = (\mathbf{I} + \mathbf{M}_{[c]})^{-1}$ 在片上 SRAM 中分块前代求解（`solve_tril`，按 $16 \times 16$ 子块并行合并），再把 $\boldsymbol{\beta}$ 与 $e^{\boldsymbol{\gamma}}$ 的缩放直接融合进构造 $\tilde{\mathbf{U}}_{[c]}, \mathbf{W}_{[c]}$ 的矩阵乘加载阶段（`recompute_w_u`），把非 Matmul 开销压到最低。

![逐 Token 串行递推与 KDA 三阶段 Chunkwise 并行流水线的数据流对比](./assets/kda-chunkwise-dataflow.svg)

如上图所示，完整的 KDA 分块前向拆解为三个清晰阶段：

1. **Stage 1：块内并行 WY / UT 准备（跨 $T/C$ 个块完全并行）**。对每个块并行计算前缀对数衰减 $\boldsymbol{\gamma}_r$，用二级分块求 $\mathbf{A}_{[c]}^{kk}$，经 `solve_tril` 求逆得 $\mathbf{T}_{[c]}$，产出块局部矩阵 $\tilde{\mathbf{U}}_{[c]} \in \mathbb{R}^{C \times d_v}$ 与 $\mathbf{W}_{[c]} \in \mathbb{R}^{C \times d_k}$。该阶段完全不依赖历史状态 $\mathbf{S}_{[c]}$。
2. **Stage 2：块间状态递推（仅 $T/C$ 步串行，每块 2 次稠密 GEMM）**。沿块索引 $c = 1, \dots, T/C$ 依次推进：
   $$
   \mathbf{U}_{[c]} = \tilde{\mathbf{U}}_{[c]} - \mathbf{W}_{[c]}\mathbf{S}_{[c]}, \qquad \mathbf{S}_{[c+1]} = \boldsymbol{\Gamma}_C \mathbf{S}_{[c]} + \underbrace{\left(\mathbf{K}_{[c]} \odot e^{\boldsymbol{\gamma}_C - \boldsymbol{\gamma}}\right)^\top}_{\tilde{\mathbf{K}}_{[c]}^\top}\mathbf{U}_{[c]}
   $$
   注意状态更新中的指数项 $\boldsymbol{\gamma}_C - \boldsymbol{\gamma}_j \le \mathbf{0}$ 对所有 $j \in \{1, \dots, C\}$ 恒非正，不会出现任何 $1/\Gamma$ 上溢。当 $C = 64$ 时，串行深度缩减为逐 token 递推的 $1/64$，且每步计算量从秩-1 外积放大为 $[C, d_k] \times [d_k, d_v]$ 稠密矩阵乘。
3. **Stage 3：块内并行输出（跨所有块完全并行）**。拿到每个块的入口状态 $\mathbf{S}_{[c]}$ 与净写入 $\mathbf{U}_{[c]}$ 后，通过二级分块求 $\mathbf{A}_{[c]}^{qk}$，用两次稠密 GEMM 并行产出整块输出：
   $$
   \mathbf{O}_{[c]} = \left(\mathbf{Q}_{[c]} \odot e^{\boldsymbol{\gamma}}\right)\mathbf{S}_{[c]} + \mathbf{A}_{[c]}^{qk}\mathbf{U}_{[c]}
   $$

### 4.3 FLOPs 复杂度交叉点与对角 Tile 的数值下界优化

按 Kimi Linear 论文给出的单头前向浮点运算量分析（记 $d_k = d_v = d_h$，块长 $C$）：

$$
\operatorname{FLOP}_{\text{KDA}}(T;\, C, d_h) = 6 T d_h^2 + 3 T C d_h + T C^2, \qquad \operatorname{FLOP}_{\text{FullAttn}}(T;\, d_h) \approx 2 T^2 d_h
$$

其中 $6 T d_h^2$ 正好对应 Stage 2 和 Stage 3 中每个块三次 $[C, d_h] \times [d_h, d_h]$ 级别的稠密 GEMM（$\mathbf{W}\mathbf{S}$、$\tilde{\mathbf{K}}^\top \mathbf{U}$、$\tilde{\mathbf{Q}}\mathbf{S}$，每次 $2 C d_h^2$ FLOPs，乘以 $T/C$ 个块即得 $6 T d_h^2$），而 $T C^2$ 来自 $C \times C$ 下三角系统求解。

代入常见配置可直接算出 KDA 与因果全注意力的计算量交叉点：
- 当 $d_h = 128, C = 64$ 时，令 $2 T^2 \cdot 128 = T(6 \cdot 128^2 + 3 \cdot 64 \cdot 128 + 64^2)$，解得交叉点在 $T = 496$ token；
- 当 $d_h = 64, C = 64$ 时，交叉点在 $T = 320$ token。

超过数百 token 后，KDA 相对全注意力的理论算力优势随序列长度线性拉大；而在实际 GPU 运行时间上，Key 绑定带来的算子精简使 KDA 在 64K 长度内达到通用 DPLR Kernel 的约 2 倍速度。

> [!TIP] 进一步消除对角 Tile 的 FP32 回退
> 前文提到，二级分块中 $16 \times 16$ 的对角子块仍需防 $1/\Gamma$ 上溢，往往回退到 FP32 逐元素归约。后续工程实践给出了一个简洁的数值范围约束思路：通过对缩放 Sigmoid 给单步对数衰减设置下界（例如 $g_{\min} = -5$），可保证任意 16-token 子块内的累积对数衰减严格落在 $(-80, 0)$ 之间。由于 $e^{80} \approx 5.5 \times 10^{34}$ 仍低于 BF16 上限（约 $3.4 \times 10^{38}$），倒数缩放不会溢出，连对角子块也能完全保留在 BF16 Tensor Core 稠密 GEMM 路径上执行。

## 5. 最小可验证 PyTorch 对照实现与 Kernel 代码映射

下面的脚本提供单头 KDA 的两份等价实现：`naive_recurrent_kda`（逐 token 递推基线）与 `chunkwise_kda`（含 $B_s = 16$ 二级分块锚点拆分与 WY/UT 三阶段流水线）。即使构造极端负对数衰减（单步 $g \sim -12$，64 步累积达 $-600$，朴素 $1/\Gamma$ 写法会在 FP64 下直接溢出为 `inf`），该分块实现仍与逐 token 基线在数值上严格对齐：

```python title="kda_chunkwise_ref.py"
import torch


def naive_recurrent_kda(
    q: torch.Tensor,      # [T, dk]
    k: torch.Tensor,      # [T, dk]
    v: torch.Tensor,      # [T, dv]
    g: torch.Tensor,      # [T, dk], per-channel log-decay (<= 0)
    beta: torch.Tensor,   # [T],     delta step size in (0, 1)
) -> tuple[torch.Tensor, torch.Tensor]:
    """逐 token KDA 参考实现（FP32 累加）：S_t = (I - beta_t k_t k_t^T) Diag(exp(g_t)) S_{t-1} + beta_t k_t v_t^T."""
    q_f, k_f, v_f = q.float(), k.float(), v.float()
    g_f, b_f = g.float(), beta.float()
    T, dk = k_f.shape
    dv = v_f.shape[-1]

    state = torch.zeros((dk, dv), dtype=torch.float32, device=q.device)
    out = torch.empty((T, dv), dtype=torch.float32, device=q.device)

    for t in range(T):
        alpha_t = torch.exp(g_f[t])                           # [dk]
        decayed = alpha_t[:, None] * state                    # Diag(alpha_t) S_{t-1}
        pred = k_f[t] @ decayed                               # S_{t-1}^T Diag(alpha_t) k_t, [dv]
        state = decayed + b_f[t] * torch.outer(k_f[t], v_f[t] - pred)
        out[t] = q_f[t] @ state                               # o_t = S_t^T q_t

    return out, state


def _decayed_gram_secondary(
    x: torch.Tensor,          # [C, dk]
    y: torch.Tensor,          # [C, dk]
    gamma: torch.Tensor,      # [C, dk], intra-chunk cumsum of g (<= 0)
    sub_size: int = 16,
    strict_lower: bool = False,
) -> torch.Tensor:
    """二级分块构造衰减 Gram 矩阵 A[r, j] = sum_d x[r, d] exp(gamma[r, d] - gamma[j, d]) y[j, d]."""
    C = x.shape[0]
    if C % sub_size != 0:
        raise ValueError(f"chunk_size ({C}) must be divisible by sub_size ({sub_size}).")

    gram = torch.zeros((C, C), dtype=torch.float32, device=x.device)
    n_sub = C // sub_size
    tri_offset = -1 if strict_lower else 0
    diag_mask = torch.tril(
        torch.ones((sub_size, sub_size), dtype=torch.bool, device=x.device),
        diagonal=tri_offset,
    )

    for p in range(n_sub):
        r0, r1 = p * sub_size, (p + 1) * sub_size
        # 1. 偏对角子块 (q < p)：以子块 q 末尾 m 为锚点，两侧指数均 <= 0，可直接走 GEMM
        for q_idx in range(p):
            c0, c1 = q_idx * sub_size, (q_idx + 1) * sub_size
            g_anchor = gamma[c1 - 1]                          # [dk]
            x_scaled = x[r0:r1] * torch.exp(gamma[r0:r1] - g_anchor[None, :])
            y_scaled = y[c0:c1] * torch.exp(g_anchor[None, :] - gamma[c0:c1])
            gram[r0:r1, c0:c1] = x_scaled @ y_scaled.T

        # 2. 对角子块 (p == q)：直接用安全差值 exp(gamma[r] - gamma[j]) 计算，避免 1/Gamma 上溢
        g_sub = gamma[r0:r1]                                  # [sub_size, dk]
        diff = g_sub[:, None, :] - g_sub[None, :, :]          # [sub_size, sub_size, dk]
        safe_diff = torch.where(diag_mask[:, :, None], diff, torch.full_like(diff, -1e9))
        decay = torch.where(diag_mask[:, :, None], torch.exp(safe_diff), torch.zeros_like(diff))
        gram[r0:r1, r0:r1] = torch.einsum("rd,rjd,jd->rj", x[r0:r1], decay, y[r0:r1])

    return gram


def chunkwise_kda(
    q: torch.Tensor,          # [T, dk]
    k: torch.Tensor,          # [T, dk]
    v: torch.Tensor,          # [T, dv]
    g: torch.Tensor,          # [T, dk], per-channel log-decay (<= 0)
    beta: torch.Tensor,       # [T],     delta step size in (0, 1)
    chunk_size: int = 64,
    sub_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """KDA 三阶段 Chunkwise WY/UT 并行算法（T 需为 chunk_size 整数倍，实际 Kernel 末尾补零对齐）。"""
    q_f, k_f, v_f = q.float(), k.float(), v.float()
    g_f, b_f = g.float(), beta.float()
    T, dk = k_f.shape
    dv = v_f.shape[-1]
    if T % chunk_size != 0:
        raise ValueError(f"Sequence length T ({T}) must be divisible by chunk_size ({chunk_size}).")

    n_chunks = T // chunk_size
    eye_c = torch.eye(chunk_size, dtype=torch.float32, device=q.device)

    # Stage 1（实际 Triton 实现跨所有 n_chunks 并行执行）：构造 WY/UT 因子与衰减 Gram
    u_tildes, w_mats, a_qks, gammas = [], [], [], []
    for c in range(n_chunks):
        s0, s1 = c * chunk_size, (c + 1) * chunk_size
        q_c, k_c, v_c = q_f[s0:s1], k_f[s0:s1], v_f[s0:s1]
        g_c, b_c = g_f[s0:s1], b_f[s0:s1]
        gamma = torch.cumsum(g_c, dim=0)                      # [C, dk], 恒 <= 0

        a_kk = _decayed_gram_secondary(k_c, k_c, gamma, sub_size=sub_size, strict_lower=True)
        a_qk = _decayed_gram_secondary(q_c, k_c, gamma, sub_size=sub_size, strict_lower=False)

        # 单位下三角求逆 T = (I + StrictTril(Diag(beta) A_kk))^{-1}，对 beta -> 0 仍数值安全
        tri_sys = eye_c + b_c[:, None] * a_kk
        t_inv = torch.linalg.solve_triangular(tri_sys, eye_c, upper=False, unitriangular=True)

        u_tilde = t_inv @ (b_c[:, None] * v_c)                # [C, dv]
        w_mat = t_inv @ ((b_c[:, None] * k_c) * torch.exp(gamma))  # [C, dk]

        u_tildes.append(u_tilde)
        w_mats.append(w_mat)
        a_qks.append(a_qk)
        gammas.append(gamma)

    # Stage 2（仅沿 n_chunks = T / C 串行）：块间状态传递
    state = torch.zeros((dk, dv), dtype=torch.float32, device=q.device)
    chunk_states, u_nets = [], []
    for c in range(n_chunks):
        s0, s1 = c * chunk_size, (c + 1) * chunk_size
        k_c = k_f[s0:s1]
        gamma = gammas[c]
        gamma_end = gamma[-1]                                 # [dk]

        chunk_states.append(state)
        u_c = u_tildes[c] - w_mats[c] @ state                 # GEMM 1: [C, dk] @ [dk, dv]
        u_nets.append(u_c)

        k_decay_end = k_c * torch.exp(gamma_end[None, :] - gamma)  # 指数恒 <= 0，无上溢
        state = torch.exp(gamma_end)[:, None] * state + k_decay_end.T @ u_c  # GEMM 2

    # Stage 3（实际 Triton 实现跨所有 n_chunks 并行执行）：块内并行输出 GEMM
    outputs = []
    for c in range(n_chunks):
        s0, s1 = c * chunk_size, (c + 1) * chunk_size
        q_c = q_f[s0:s1]
        o_c = (q_c * torch.exp(gammas[c])) @ chunk_states[c] + a_qks[c] @ u_nets[c]
        outputs.append(o_c)

    return torch.cat(outputs, dim=0), state


if __name__ == "__main__":
    torch.manual_seed(0)
    T, dk, dv = 128, 32, 24
    q = torch.randn(T, dk) * 0.5
    k = torch.nn.functional.normalize(torch.randn(T, dk), dim=-1)
    v = torch.randn(T, dv) * 0.5
    g = -torch.abs(torch.randn(T, dk)) * 12.0  # 极端负衰减压力测试
    beta = torch.sigmoid(torch.randn(T))

    o_ref, s_ref = naive_recurrent_kda(q, k, v, g, beta)
    o_chk, s_chk = chunkwise_kda(q, k, v, g, beta, chunk_size=64, sub_size=16)
    assert torch.allclose(o_ref, o_chk, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_ref, s_chk, atol=1e-4, rtol=1e-4)
```

如果准备对照生产级 Triton Kernel 阅读源码，开源仓库 `fla-org/flash-linear-attention` 的 `fla/ops/kda/` 目录直接对应本文拆解的各个模块：

- `fla/ops/kda/naive.py`：逐 token 递推参考实现（`naive_recurrent_kda`），用于单测验证 Triton 算子的数值精度；
- `fla/ops/kda/wy_fast.py`：快速 WY / UT 重计算算子（如 `recompute_w_u_fwd`），将 $\boldsymbol{\beta}$ 与对数衰减缩放融合进矩阵加载；
- `fla/ops/kda/chunk.py`：完整的前反向 Chunkwise Triton 编排，串联二级分块衰减 Gram 构造、`solve_tril` 分块三角求逆、块间状态传递与块内输出 GEMM。

回到开篇的问题：KDA 的算子速度并非来自逐通道门控本身，而是来自**用「低秩向量绑定到 Key」这一代数约束，换掉了逐通道门控本应支付的两步二级分块与三次冗余矩阵乘法**。理解了这一层，再去读 GLA、GDN、RWKV-7 与 KDA 的 Kernel 代码，就能看出它们本质上都在同一条 Roofline 约束下做表达力与矩阵化效率的交换。

## 参考文献

1. Kimi Team, Yu Zhang, et al. **[Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)**. arXiv:2510.26692, 2025. — 提出 KDA 逐通道门控 Delta 规则、Key 绑定特化 DPLR 分块并行算法、FLOPs 分析及 3:1 KDA+MLA 混合架构。
2. Songlin Yang, Jan Kautz, Ali Hatamizadeh. **[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)**. ICLR 2025 / arXiv:2412.06464, 2024. — 提出结合标量遗忘门与 Delta 规则的 Gated DeltaNet（GDN）及其硬件高效分块并行训练算法。
3. Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. **[Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484)**. NeurIPS 2024 / arXiv:2406.06484, 2024. — 引入广义 Householder 变换与 WY 表示，解决 DeltaNet 沿序列维度分块并行的 HBM I/O 瓶颈。
4. Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. **[Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/abs/2312.06635)**. ICML 2024 / arXiv:2312.06635, 2024. — 提出逐通道数据依赖门控 GLA 以及解决累积衰减倒数上溢的二级分块（Secondary Chunking）算法。
5. Bo Peng, Ruichong Zhang, Daniel Goldstein, et al. **[RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456)**. arXiv:2503.14456, 2025. — 给出独立低秩向量的通用对角加低秩（DPLR）状态转移演化形式，作为本文对比的通用 DPLR 代表。
6. Jiaxi Hu, Yongqi Pan, Jusen Du, et al. **[Comba: Improving Bilinear RNNs with Closed-loop Control](https://arxiv.org/abs/2506.02475)**. arXiv:2506.02475, 2025. — 探讨双线性循环网络闭环控制与面向硬件效率的三角参数化设计，为 KDA 的 WY/UT 算子化简提供参考。
7. Thierry Joffrain, Tze Meng Low, Enrique S. Quintana-Ortí, Robert A. van de Geijn, Field G. Van Zee. **[Accumulating Householder Transformations, Revisited](https://dl.acm.org/doi/10.1145/1141885.1141886)**. ACM Transactions on Mathematical Software (TOMS), 32(2):169–179, 2006. — 提出 UT 变换（$\mathbf{I} - \mathbf{U}\mathbf{T}^{-1}\mathbf{U}^\top$），用于将连续秩-1 Householder 变换高效合并为块矩阵乘。
8. Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. **[Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)**. ICML 2020 / arXiv:2006.16236, 2020. — 建立线性注意力与固定大小状态矩阵 RNN 递推之间的等价视角。
9. Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. **[Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174)**. ICML 2021 / arXiv:2102.11174, 2021. — 从快权重编程（Fast Weight Programmer）角度剖析线性注意力有限记忆干扰并引入 Delta 纠错更新。
10. Songlin Yang, Yu Zhang, et al. **[Flash Linear Attention (`fla-org/flash-linear-attention`)](https://github.com/fla-org/flash-linear-attention)**. GitHub Repository. — 收录官方 KDA 参考实现与 Triton Kernel（`fla/ops/kda/naive.py`、`wy_fast.py`、`chunk.py`）。
