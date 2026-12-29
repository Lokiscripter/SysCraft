---
title: "DeepSeek Sparse Attention（DSA）在 MLA 的 MQA 模式下的访存与算子设计"
subtitle: "Lightning Indexer、共享潜向量 Top-k 选择、从稀疏迁移到直接起训的路线与开源算子实现"
date: "2026-12-11"
updated: "2026-12-29"
category: "model-architecture"
keywords: ["DSA", "MLA", "稀疏注意力", "Lightning Indexer", "FlashMLA"]
summary: "动态 Top-k 稀疏注意力若在标准 MHA 上按头独立筛选历史 token，离散访存会迅速占满 HBM 带宽。本文基于 Roofline 访存核算，说明 DeepSeek-V3.2 如何在 MLA 的 MQA 模式下实例化 DSA，分析 Lightning Indexer 的 FP8 计算、两阶段稀疏迁移、直接从稀疏注意力起训的前置条件，以及 FlashMLA 与 DeepGEMM 开源算子实现。"
featured: false
---

长上下文注意力加速目前主要有两条技术路线。一条是以 [KDA 与 Gated DeltaNet](/post/kda-chunkwise-hardware-efficiency) 为代表的**线性注意力**，它将历史上下文压缩进固定尺寸的状态矩阵。另一条是以 DeepSeek-V3.2-Exp 提出的 **DeepSeek Sparse Attention（DSA）** 为代表的**细粒度动态稀疏注意力**。DSA 保留无损的历史缓存，只为每个查询动态挑选最相关的 $k$ 个历史 token 参与核心注意力计算。

讨论 DSA 时，常见两处概念偏差。第一，把核心注意力复杂度从 $O(L^2)$ 降到 $O(Lk)$ 称作「指数级加速」。它实际是二次到线性的多项式降阶，加速比约 $L/k$，而且前端打分器本身仍保持 $O(L^2)$。第二，把 DSA 看成在标准注意力前加一层 Top-$k$ 过滤。如果直接把逐 token 动态 Top-$k$ 接到标准 MHA（Multi-Head Attention）上，离散 gather 会放大 HBM 访存，算力节省很难转化为端到端加速。

DSA 能在 GPU 上获得端到端推理与长文本训练加速，依靠三项核心机制。首先，它将稀疏选择落在 **MLA（Multi-Head Latent Attention）的 MQA（Multi-Query Attention）吸收模式**下，实现跨头共享访存。其次，它用 **FP8 + ReLU + 单键头共享**构造轻量的 **Lightning Indexer**。最后，训练流程从早期的 **Dense Warm-up → Sparse Training** 持续预训练迁移，发展到验证质量持平后在单次预训练中直接起训稀疏注意力。

为对照 DeepSeek-V3.2-Exp（671B）官方公开实现 `config_671B_v3.2.json`，全文采用统一的符号与维度约定。主注意力采用隐藏层维度 $d = 7168$、主注意力头数 $H = 128$、查询低秩压缩维度 $d_q' = 1536$ 和 KV 潜向量压缩维度 $d_c = 512$。单头参数为非位置查询/键维度 $d_h^C = 128$、解耦 RoPE 维度 $d_r = 64$ 与值维度 $d_v = 128$。索引器参数为头数 $H^I = 64$、头维度 $d^I = 128$，单查询选中历史 token 数 $k = 2048$。在因果序列中，第 $t$ 个查询 token 允许访问所有历史位置 $s \le t$。

## 1. 动态稀疏注意力与 MLA 的 MQA 访存模式

评估稀疏注意力的收益不能只看 FLOPs。在自回归解码和长上下文稀疏检索中，GPU Tensor Core 往往受限于 HBM 带宽，而不是乘加算力。

### 1.1 MHA / GQA 下的离散 Gather 访存瓶颈

假设我们在 $H = 128$ 头的标准 MHA 中，为每个查询 token 动态挑选 $k = 2048$ 个历史 token。即使全部注意力头恰好选中同一批 token，BF16 精度下每个历史 token 仍需搬运 $128 \times (192 + 128) \times 2 = 81{,}920\text{ B}$，即 80 KiB。读取 $2048$ 个历史 token 会产生约 $160\text{ MiB}$ 的单步 HBM 访存。

如果每个注意力头各自独立执行 Top-$k$ 选择，不同头拉取的 KV 地址互不重合。GPU 的异步拷贝单元如 Hopper 与 Blackwell 的 TMA，无法让多个查询头复用片上 SRAM 里的同一份 KV Tile。此时单头算术强度跌至约 $1\text{ FLOP/Byte}$，Tensor Core 长时间空转。

因此在算子层面，动态细粒度稀疏注意力要维持高 Tensor Core 利用率，每份从 HBM 载入 SRAM 的 KV 条目须被尽量多的查询头共享（Yuan et al., 2025 与 Shazeer, 2019）。

### 1.2 MLA 的两种计算模式与 MQA 权重吸收

DeepSeek-V2 提出的 MLA 把每个历史 token 的 KV 信息压入两个跨头共享的向量：低秩潜向量 $\mathbf{c}_s^{KV} \in \mathbb{R}^{d_c}$ 和解耦 RoPE 键向量 $\mathbf{k}_s^R \in \mathbb{R}^{d_r}$。计算主注意力时，MLA 具有数学等价但访存特征不同的两种执行模式。

在 **MHA 展开模式**下，模型通过上投影矩阵 $\mathbf{W}_i^{UK} \in \mathbb{R}^{d_h^C \times d_c}$ 和 $\mathbf{W}_i^{UV} \in \mathbb{R}^{d_v \times d_c}$，为每个头还原键 $\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}$ 与值 $\mathbf{v}_{s,i}^C = \mathbf{W}_i^{UV} \mathbf{c}_s^{KV}$。这种模式在稠密短序列 Prefill 阶段计算量更低，每头 $QK^\top + PV$ 内积总维仅为 $d_h^C + d_r + d_v = 320$。但展开后的 KV 体积又回到多头规模。

在 **MQA 吸收模式**下，算子利用线性投影结合律，把 $\mathbf{W}_i^{UK}$ 提前吸收进查询侧，并把 $\mathbf{W}_i^{UV}$ 延后到注意力加权求和之后：

$$
(\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C = (\mathbf{q}_{t,i}^C)^\top \mathbf{W}_i^{UK} \mathbf{c}_s^{KV} = \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV} \triangleq (\mathbf{q}_{t,i}^A)^\top \mathbf{c}_s^{KV}
$$

$$
\mathbf{o}_{t,i} = \sum_{s \in S_t} \alpha_{t,s}^{(i)} \mathbf{W}_i^{UV} \mathbf{c}_s^{KV} = \mathbf{W}_i^{UV} \left(\sum_{s \in S_t} \alpha_{t,s}^{(i)} \mathbf{c}_s^{KV}\right) \triangleq \mathbf{W}_i^{UV} \mathbf{o}_{t,i}^C
$$

吸收后的 MQA 模式让每个历史 token $s$ 在 KV Cache 中只占 **1 个共享槽位**，即 `num_heads_k = 1`：

$$
\tilde{\mathbf{c}}_s = \left[\mathbf{c}_s^{KV};\, \mathbf{k}_s^R\right] \in \mathbb{R}^{d_c + d_r} = \mathbb{R}^{512 + 64}
$$

在 DeepSeek-V3.2 的 FP8 稀疏布局中，也就是 FlashMLA 的 `656 Bytes/token` 格式，每条记录由三段连续存储构成。前 512 字节存放 `float8_e4m3` 量化的 $\mathbf{c}_s^{KV}$。中间 16 字节存放 4 个 `float32` 块缩放因子，每 128 维共享一个 scale。末尾 128 字节存放 `bfloat16` 精度的 64 维 RoPE 键 $\mathbf{k}_s^R$。

把 DSA 实例化在 MQA 模式下后，全部 $H = 128$ 个主查询头共享同一份 Top-$k$ 索引集合 $S_t$。Kernel 只需按 $S_t$ 从 HBM 中 gather 一次 $2048$ 个压缩条目，总读取量仅为 $2048 \times 656\text{ B} = 1.28\text{ MiB}$。这批片上数据供 128 个查询头共同复用，完成 $QK^\top$ 和 $PV$ 矩阵乘。单步解码的算术强度从 MHA 的约 $1\text{ FLOP/Byte}$ 提升到约 $425\text{ FLOP/Byte}$，使稀疏检索进入 Tensor Core 的高吞吐区间。

![DeepSeek Sparse Attention 在 MLA 的 MQA 模式下的端到端前向计算与访存数据流](./assets/dsa-lightning-indexer-mla-flow.svg)

> [!NOTE] 短序列 Prefill 为什么会切回 Masked MHA 模式
> MQA 吸收模式将单头内积维度从 $d_h^C + d_r + d_v = 320$ 扩大到 $2 d_c + d_r = 1088$，放大了 $3.4\times$。当上下文长度 $L$ 只有数千 token、接近或小于 $k=2048$ 时，序列维度的剪枝省不出足够算力来抵消通道扩张。因此 DeepSeek-V3.2-Exp 在短序列 Prefill 中使用带掩码的 MHA 模式模拟 DSA，在长序列 Prefill 和全部 Decode 阶段再走 MQA 稀疏算子。

## 2. Lightning Indexer 的计算开销与实现细节

细粒度稀疏选择把核心注意力复杂度降到了 $O(Lk)$。但为了筛出进入 $S_t$ 的历史 token，前端打分器仍要评估当前查询 $t$ 与全部历史位置 $s \le t$ 的相关性。如果打分器本身耗时过高，就会抵消稀疏核心注意力的收益。

### 2.1 打分公式与计算开销控制

DeepSeek-V3.2-Exp 设计的 **Lightning Indexer** 将位置 $t$ 与历史位置 $s \le t$ 之间的索引分定义为：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \mathrm{ReLU}\!\left(\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I\right)
$$

其中 $\mathbf{q}_{t,j}^I \in \mathbb{R}^{d^I}$ 由主查询压缩潜向量 $\mathbf{c}_t^Q$ 线性投影得到。键向量 $\mathbf{k}_s^I \in \mathbb{R}^{d^I}$ 与每头动态标量权重 $w_{t,j}^I \in \mathbb{R}$ 则由输入隐状态 $\mathbf{h}_s, \mathbf{h}_t$ 投影得到。

尽管该公式的渐近复杂度仍是 $O(L^2)$，工程实现从内存布局、计算维度、激活函数和数值精度四个维度压低了常数项。

第一，索引器内部同样使用 MQA 键共享。公式中的 $\mathbf{k}_s^I$ 不带头下标 $j$，全部 $H^I = 64$ 个索引器查询头共享同一个 $d^I = 128$ 维键向量。每个历史 token 在索引器缓存中只占 128 字节 FP8 激活加 4 字节缩放因子，合计 $132\text{ B/token}$，远小于主模型 KV Cache。

第二，索引器压低了计算维度。主 MLA 在 MQA 模式下有 $128$ 个头，每头需完成 $576$ 维键查询内积加 $512$ 维值加权，合计 $1088$ 维。索引器只有 $H^I = 64$ 个头、单次内积 $d^I = 128$ 维，且没有 Value 加权步骤。因此，一次全序列打分的乘加运算量仅为稠密 MQA 主注意力的 $64 \times 128 / (128 \times 1088) \approx 5.9\%$。

第三，索引器用 ReLU 替代 Softmax。Softmax 需要沿全序列做 max 归约、指数运算与全局求和归一化，在低精度流式分块中引入同步开销。ReLU 是逐元素零截断，非负且无指数溢出风险。Kernel 可以在寄存器中直接将其与 $w_{t,j}^I$ 乘加融合，并归约为标量分数 $I_{t,s}$。

第四，索引器在量化前加入旋转变换并跑在 FP8 Tensor Core 上。在 `DeepSeek-V3.2-Exp` 官方实现中，$\mathbf{q}_{t,j}^I$ 和 $\mathbf{k}_s^I$ 在进入 FP8 块量化前先经过一次快速 Hadamard 变换 `rotate_activation`，把少数通道的异常大激活分散到全部 128 个维度。随后，计算交由 `DeepGEMM` 的专用 FP8 MQA Logits 算子在 Tensor Core 上执行，FP8 算力峰值为主路径 BF16 的 2 倍。

### 2.2 细粒度 Token 选择与复现要点

得到索引分向量 $I_{t,:}$ 后，选择器沿因果范围 $s \le t$ 挑出分数最高的 $k$ 个历史 token 构成集合 $S_t$。随后，核心 MQA 注意力只读取这批对应的压缩 KV 条目：

$$
S_t = \left\{ s \le t \;\middle|\; I_{t,s} \in \mathrm{Top}\text{-}k(I_{t,:}) \right\}, \qquad \mathbf{u}_t = \mathrm{Attn}\!\left(\mathbf{h}_t,\, \left\{\tilde{\mathbf{c}}_s \mid s \in S_t\right\}\right)
$$

对照 DeepSeek-V3.2-Exp 官方推理代码 `inference/model.py`，自研算子复现时必须核对以下三处细节：

> [!WARNING] Indexer 复现中的三处精度关键细节
> 1. Indexer 的 RoPE 内存排布与主 MLA 相反。Indexer 只对前 64 维施加部分 RoPE，且必须使用**非交错排布（`interleaved=False`，前半与后半配对）**。主 MLA 的 RoPE 则使用**交错排布（`interleaved=True`，相邻奇偶维配对）**。DeepSeek 官方在 2025 年 11 月 17 日修复了早期推理示例中的这一不一致问题，混用会立刻引起长文精度掉点。
> 2. $\mathbf{k}_s^I$ 在施加 RoPE 前必须经过 `LayerNorm(128)`，对应代码中的 `k_norm`。聚合权重 $w_{t,j}^I$ 由 FP32 隐状态投影产生，并乘以 $(H^I)^{-1/2}$、量化 scale 以及 $(d^I)^{-1/2}$。
> 3. 在 TP/SP 多卡并行推理下，虽然主注意力按头切分到各卡，但每张卡的 Top-$k$ 索引集合 $S_t$ 必须严格一致。官方实现让各卡保留完整 Indexer 计算或校验一致，否则不同头组会看到分裂的上下文子集。

## 3. 分阶段稀疏迁移、梯度解耦与直接起训演进

在数百 B 参数规模上，早期对 DSA 的核心疑问是稀疏检索能否在长上下文基准和大规模强化学习上追平稠密 MLA。在质量尚未得到大规模实证前，直接投入数十万亿 token 从头预训练风险过高。因此 DeepSeek-V3.2 和后续复现 DSA 的 GLM-5 都先走**从既有稠密 MLA 底座经持续预训练迁移**的四阶段路线。四个阶段依次为 **Stage 0（Dense Base 稠密底座）→ Stage 1（Dense Warm-up 单独热身 LI）→ Stage 2（Sparse Training 切换稀疏解耦续训）→ Stage 3（Sparse Post-Training 稀疏态后训练）**。当迁移路线验证了质量持平后，新一代模型开始在单次预训练内直接起训稀疏注意力，详见 3.5 节。

![DSA 全生命周期四阶段分阶段训练演进示意图：注意力形态从稠密切换至稀疏、主模型与 Lightning Indexer 冻结与可训练状态及 DeepSeek-V3.2 与 GLM-5 公开配方](./assets/dsa-phased-training-roadmap.svg)

下表按迁移周期的四个阶段，汇总了注意力计算形态、参数冻结边界、损失目标以及 DeepSeek-V3.2 和 GLM-5 公开披露的训练尺度：

| 训练阶段 | 注意力形态 | 主模型参数状态 | Lightning Indexer 状态 | 损失函数与梯度边界 | 公开配方尺度（DeepSeek-V3.2 / GLM-5） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0：Dense Base** | 全序列稠密 MLA（$O(L^2)$） | 可训练（预训练与长窗扩展） | 尚未挂载 | 标准 $\mathcal{L}_{\mathrm{LM}}$ | DeepSeek-V3.1-Terminus（128K），GLM-5 744B Mid-Training 终点 |
| **Stage 1：Dense Warm-up** | **保持全序列稠密 MLA** | **全部冻结（Frozen）** | **单独可训练**（冷启动排序） | 仅全序列 $\mathcal{L}_{\text{warm-up}}^I$（KL 蒸馏），无 CE Loss | V3.2：1,000 步，$16\times 128\text{K}$（2.1B tok），$\text{lr}=10^{-3}$。GLM-5：1,000 步，$14\times 202{,}752$（2.84B tok），$\text{lr}=5\times 10^{-3}$ |
| **Stage 2：Sparse Training** | **切换 Top-$k$ 稀疏 MLA**（$k=2048$） | **解冻可训练** | **可训练，但输入 `detach`** | 主模型仅受 $\mathcal{L}_{\mathrm{LM}}$，LI 仅受 $S_t$ 集 $\mathcal{L}_{\text{sparse}}^I$ | V3.2：15,000 步，$480\times 128\text{K}$（943.7B tok），$\text{lr}=7.3\times 10^{-6}$。GLM-5：744B 底座 20B tok（GLM-4.7-Flash 消融 150B tok） |
| **Stage 3：Post-Training** | **保持 Top-$k$ 稀疏 MLA**（与推理同构） | SFT / 专家蒸馏 + RL 全参更新 | V3.2 保持稀疏路由（未披露是否冻结），GLM-5 RL 阶段默认冻结 LI | SFT 损失 / GRPO 策略梯度 | V3.2：Specialist Distillation + Mixed GRPO。GLM-5：异步 RL + 确定性 `torch.topk` |

### 3.1 长上下文稀疏迁移中 Dense Warm-up 的作用

在 $L \gg k$ 的长上下文持续预训练迁移中，把刚插入且随机初始化的 Lightning Indexer 直接切到硬 Top-$k$ 并同步解冻主模型，会引发两项破坏。

第一，随机索引器在 128K 上下文中几乎等同于随机抽取 $2048$ 个历史位置，占比不足全序列的 $1.6\%$。原本承载核心语义的高权重 token 会被大量丢弃，导致主注意力输出分布失真、语言建模损失迅速上升。

第二，如果此时解冻主模型权重，反向传播会迫使已经收敛的 Q/K/V 投影迁就随机截断后的残缺上下文。这会破坏 Stage 0 积累的长程表征。

因此，基于成熟稠密长文基座做稀疏迁移时，公开配方都将 **Stage 1（保持 Dense Attention + 冻结主模型 + 单独热身 LI）** 设为必需的前置步骤。先在无截断的稠密前向中把索引器的排序分布对齐到主注意力，再切换到稀疏模式。这一前提针对长上下文 $L \gg k$ 下事后加装随机索引器的迁移场景。至于从零预训练时如何跳过独立的完整稠密 MLA 基座，我们放到 3.5 节结合完整周期分析。

### 3.2 Stage 1 与 Stage 2 的 KL 对齐及 `detach` 梯度解耦

DeepSeek-V3.2-Exp 与 DeepSeek-V3.2 在两阶段持续预训练中，全程沿用与 DeepSeek-V3.1-Terminus 128K 长上下文扩展一致的数据分布。下图对比了两个阶段的计算图与梯度流：

![DSA 两阶段持续预训练（Dense Warm-up 与 Sparse Training）及梯度解耦机制对照图](./assets/dsa-two-stage-training-kl.svg)

#### Stage 1：Dense Warm-up（冻结主模型与全序列 KL 蒸馏）

主模型保持全稠密注意力并冻结全部主模型参数，训练只更新 Lightning Indexer。对每个查询位置 $t$，系统汇总全部 $H$ 个头在历史位置 $1 \dots t$ 上的主注意力权重。随后沿序列维度做 $L_1$ 归一化，生成目标分布 $p_{t,:} \in \mathbb{R}^t$：

$$
\tilde{p}_{t,s} = \sum_{i=1}^{H} \alpha_{t,s}^{(i)}, \qquad p_{t,s} = \frac{\tilde{p}_{t,s}}{\sum_{r=1}^{t} \tilde{p}_{t,r}}
$$

Indexer 以最小化前向 KL 散度为唯一目标，以主注意力为教师、索引器为学生：

$$
\mathcal{L}_{\text{warm-up}}^I = \sum_{t} D_{\mathrm{KL}}\!\left(p_{t,:} \,\|\, \mathrm{Softmax}(I_{t,:})\right)
$$

这一阶段开销很小。DeepSeek-V3.2 采用学习率 $10^{-3}$，训练 1,000 步，每步 16 条 128K 序列，总计约 **2.1B tokens**，就能完成索引器排序能力的冷启动。

#### Stage 2：Sparse Training（开启 Top-$k$ 与输入 `detach` 梯度解耦）

热身结束后，训练切入稀疏模式。系统开启细粒度 Top-$k$ 选择，设 $k = 2048$，并解冻全部主模型和索引器参数。DeepSeek-V3.2 以学习率 $7.3 \times 10^{-6}$ 训练 15,000 步，每步 480 条 128K 序列，总计 **943.7B tokens**。

这一阶段采用严格的双目标梯度解耦，不让语言建模梯度穿过离散稀疏选择器反传。Top-$k$ 索引选取是分段常数算子，本身不可微。如果借助 Straight-Through Estimator 或 Gumbel 近似把 $\mathcal{L}_{\mathrm{LM}}$ 梯度硬传回索引器，语言建模信号和排序信号会在共享隐状态 $\mathbf{h}_t$ 与 $\mathbf{c}_t^Q$ 上冲突并诱发震荡。

因此，前向计算把送入 Indexer 的输入从主模型计算图显式 `detach` 出来，让两条优化路径完全隔离。主模型参数只接收语言建模交叉熵损失 $\mathcal{L}_{\mathrm{LM}}$ 的梯度，去适应在稀疏上下文 $S_t$ 上预测。Indexer 参数只接收选中集合 $S_t$ 上的 KL 对齐损失梯度，教师分布 $p_{t,S_t}$ 同样不回传梯度到主注意力：

$$
\mathcal{L}_{\text{sparse}}^I = \sum_{t} D_{\mathrm{KL}}\!\left(p_{t,S_t} \,\|\, \mathrm{Softmax}(I_{t,S_t})\right)
$$

Stage 2 的 KL 散度只在选中的 $k = 2048$ 个 token 集合 $S_t$ 上计算，无需保留全序列 $O(L^2)$ 主注意力概率矩阵。主注意力在 $S_t$ 上的权重经跨头求和与 $L_1$ 归一化后直接得到 $p_{t,S_t}$，持续校准索引器对核心候选集的相对排序。

### 3.3 Stage 3：后训练稀疏一致性与基准对照

持续预训练结束后，DeepSeek-V3.2-Exp 与 DeepSeek-V3.2 在后训练阶段全程维持相同的稀疏注意力模式和 $k = 2048$ 配置。后训练包含两大部分。第一部分是**专家蒸馏（Specialist Distillation）**，覆盖数学、代码、逻辑推理、Agent 搜索与编程。第二部分是单阶段**混合 GRPO 强化学习**，合并推理、Agent 与人类对齐。需要注意的是，DeepSeek-V3.2 论文未单独披露后训练期间是否冻结索引器权重。

在 DeepSeek-V3.2-Exp 技术报告与 DeepSeek-V3.1-Terminus 的同配后训练对照评测中，引入 DSA 后的模型质量基本持平。MMLU-Pro 达 85.0，V3.1-Terminus 为 85.0。AIME 2025 达 89.3，对比基线 88.4。SWE Verified 为 67.8，对比 68.4。BrowseComp 为 40.1，对比 38.5。按每 GPU 小时 2 USD 折算的官方 H800 集群成本评测显示，128K 位置的 Prefill 与 Decode 百万 token 成本都较稠密版本明显下降。

### 3.4 GLM-5 消融实证与 RL 阶段冻结策略

智谱于 2026 年 2 月发布的 **GLM-5 技术报告**（744B 总参 / 40B 激活 MoE，`arXiv:2602.15763`）完整复现并验证了这套 DSA 分阶段迁移路线，并补充了两项工程实证。

第一项实证定量拆开了 Stage 1 与 Stage 2 各自的贡献。GLM-5 团队在基于 MLA 的 `GLM-4.7-Flash` 上做了对照实验：Stage 1 冻结主模型、单独热身 LI 1,000 步（batch size 16），Stage 2 联合续训 150B tokens。在 RULER 评测中，仅做 Stage 1 就切稀疏推理，4K–64K 长度几乎无损：4K 为 97.51 对比 97.44，64K 为 84.05 对比 85.34，掉点集中在 128K（79.21 → 71.35）。补上 Stage 2 稀疏联合续训后，128K 回升到 78.86，仅差 0.35 分，且 16K/32K/64K 略高于稠密基线。

在 744B 的 GLM-5 主模型上，团队从 Mid-Training 终点权重出发，执行 1,000 步 Dense Warm-up，每步 14 条 202,752-token 序列，最大 $\text{lr} = 5\times 10^{-3}$，再叠加仅 **20B tokens** 稀疏适配。结果显示，128K 长上下文基准与后续 SFT 损失曲线均与稠密 MLA 打平：MQ-NIAH-128k 达 100.0 对比 100.0，MV-NIAH-128k 达 97.0 对比 95.5，SQuAD-128k 达 86.0 对比 79.7。这表明只要 Stage 1 热身充分，Stage 2 稀疏适配所需的 token 预算远低于从头训练，可根据模型规模和底座成熟度灵活压缩。

第二项实证涉及 Stage 3 大规模 RL 中的索引器冻结与确定性 Top-$k$ 选点。GLM-5 报告在 *DSA RL insights* 一节披露，RL 阶段默认冻结 Lightning Indexer 参数。这一做法既省去索引器训练算力，也防止策略更新期间索引器学习波动引起 Top-$k$ 选点漂移。

此外，MoE 在 RL 中常用 Routing Replay 缓存每 token 少量专家 ID，但 DSA 每个 token 要选 $k = 2048$ 个历史位置。逐 token 缓存并跨引擎传输 2048 个索引的显存与通信成本过高。GLM-5 实测表明，若推理与训练引擎使用非确定性的 CUDA 或 TileLang Top-$k$ 算子，微小选点分歧会在数步内触发熵塌缩和性能回落。将训练引擎改为确定性的 `torch.topk` 后，训推选点失配得到缓解，RL 训练恢复稳定。

### 3.5 从「先稠密 MLA 后迁移」到「直接从 DSA 起训」的演进条件与工程路线

DeepSeek-V3.2 与 GLM-5 证实稀疏迁移的长上下文和 RL 质量不逊于稠密 MLA。工程关注点随之转向下一个问题：新一代模型能否跳过完整稠密预训练基座，直接从 DSA 起训。

这里跳过的只是「先训完数十万亿 token 稠密注意力基座 → 再事后做 CPT 稀疏迁移」的双阶段流程，而不是抛弃 MLA 底座。无论稀疏模式在第几步介入，DSA 在 GPU 上提速的前提都没有变：每个历史 token 必须落在单槽位共享压缩 KV Cache 上。这一底层缓存可以是吸收态 MQA-MLA（见 [DeepSeek MLA 推理机制](/post/deepseek-mla-kv-compression-weight-absorption)），也可以是 DeepSeek-V4 的原生单头共享 `K = V` 结构（见 [DeepSeek-V4 混合注意力机制](/post/deepseek-v4-csa-hca-hybrid-attention)）。两种结构都让 128 个查询头复用同一份 Top-$k$ gather 流量。两条路线区分的是稀疏化介入的时机，而不是底层缓存形态。

#### 早期走 CPT 迁移的原因与 Step 0 硬切 Top-$k$ 的优化障碍

DeepSeek-V3.2（`arXiv:2512.02556`, Section 2.1.1）直接复用了已扩窗至 128K 的 DeepSeek-V3.1-Terminus 底座。GLM-5 技术报告（`arXiv:2602.15763`, Section 2.1）也明确说明，通过持续预训练引入 DSA 避免了从头预训练的高试错成本。在数百 B 规模上，未验证稀疏缩放律就直接投入数千万 GPU-hour 从零起训，一旦 128K 检索或大规模 RL 掉点便难以挽回。相比之下，用不到 1T（V3.2）甚至 20B（GLM-5）token 做 CPT 迁移，就能以低算力成本验证短文、长文与 RL 质量。

从优化机制看，如果在长序列 $L \gg k$ 的 Step 0 同时随机初始化主模型和独立 Lightning Indexer 并立刻开启硬 Top-$k$，会触发「随机教师 + 随机学生」死锁。硬 Top-$k$ 是分段常数算子，无法把交叉熵损失 $\mathcal{L}_{\mathrm{LM}}$ 的梯度直接传给索引器，索引器只能靠主注意力的跨头分布 $p_{t,:}$ 做 KL 蒸馏。但在 Step 0，随机主模型输出接近均匀噪声，索引器学不到有效排序目标。反过来，随机索引器会截断超过 $95\%$ 的历史上下文，导致主模型特征退化并产生 blind heads。被长期漏选的位置既拿不到注意力权重也拿不到梯度，负责精确复制或跨段归纳的注意力头因此难以发育。

稀疏迁移验证质量持平后，公开论文与模型实践形成了三条直接起训路线，不再先训完整稠密 MLA 基座再做事后 CPT：

![从先稠密 MLA 后迁移到直接从稀疏注意力起训的三类训练路线对比，以及 671B 配置下 DSA 与稠密 MHA 的训练算力拐点曲线](./assets/dsa-from-scratch-training-routes.svg)

#### 路线一：单次预训练内嵌短窗自然稠密期（$L \le k$）或短稠密前缀

大模型从零预训练的早期通常运行在较短的序列长度上，例如 $L = 2\text{K}$ 或 $4\text{K}$。对标准 DSA 而言，只要满足 $L \le k$ 或在初期令 $k \ge L$，Top-$k$ 选点在数学上就退化为无截断的全因果注意力。这正是第 5 节数值不变量 1 验证的 `k_eff = min(k, L) = L`。

在这一窗口内，主模型完全不受稀疏噪声干扰。Lightning Indexer 可以同步挂载，并通过输入 `detach` 的 KL 损失对精确稠密注意力完成在线校准。当课程表按 `4K → 16K → 64K → 128K → 1M` 拉长上下文时，索引器已经具备稳定排序能力。训练随即直接进入原生稀疏阶段，不再需要维护单独的完整稠密长文底座。

DeepSeek-V4（`arXiv:2606.19348`, Section 4.2.2）直接落地了这种单次预训练过渡。`DeepSeek-V4-Flash` 总计训练 32T tokens，序列沿 `4K → 16K → 64K → 1M` 递进，其中仅前 **1T tokens**（约占 $3.1\%$）跑稠密注意力。扩窗到 `64K` 时，模型经极短阶段热身 CSA 的 Lightning Indexer，余下约 $97\%$ 的预训练全程保持稀疏直至 `1M`。`DeepSeek-V4-Pro` 总计 33T tokens，沿用同一单次流程，只略微拉长了初始稠密段。

#### 路线二：依靠固定局部窗口分支取消稠密热身，从 Step 0 稀疏起训

DeepSeek-V4.1-Flash（`arXiv:2609.19969`, Section 1 & Section 4.2.2）给出了完全取消稠密热身的实证。该 552B 模型在 45T 多模态语料上**直接以 64K 长度、纯稀疏注意力（CSA2）从头起训，不设任何稠密热身阶段**。训练至 34T tokens 时，上下文进一步扩展到 `1M`。

这一简化依赖两处结构设计，详细机制见 [DeepSeek-V4.1-Flash CED 架构](/post/deepseek-v4-1-flash-ced-architecture)。第一，除前 2 层纯局部注意力外，每层 CSA2 都并接一条未压缩的 128-token 局部滑动窗口（SWA）分支。即使在 Step 0 全局索引器尚未收敛，近邻 token 仍通过 SWA 提供连续稳定的梯度流，防止主模型特征退化。第二，CSA2 简化了索引键路径，直接从主 KV 线性投影生成索引键，降低了索引器冷启动阶段的表示漂移。

#### 路线三：去掉独立 KL 索引器的块级原生稀疏起训（NSA 与 MoBA）

与 DSA 的独立索引器加 KL 蒸馏不同，另一类从零起训方案直接复用主注意力信号或可微分支，无需额外冷启动蒸馏。

DeepSeek 早期提出的 **NSA（Native Sparse Attention，`arXiv:2502.11089`，ACL 2025）** 将每层拆为三条独立 KV 投影的并行分支，再经门控融合。第一条是粗粒度块压缩，块长 $l = 32$、步长 $d = 16$。第二条是细粒度块选择，块长 $l' = 64$、选 $n = 16$ 块并固定保留首块与近邻 2 块。第三条是长度 $w = 512$ 的局部滑动窗口。选择分支的块重要性分数 $\mathbf{p}_t^{\text{slc}}$ 直接由压缩分支的 Softmax 注意力概率 $\mathbf{p}_t^{\text{cmp}}$ 聚合导出（Section 3.3, Eq. 8–9）。系统不需要独立索引器和辅助 KL 损失，梯度从 Step 0 即可端到端穿过压缩分支与滑窗分支反传。论文在 27B/3B 激活 MoE 模型上跑了 270B tokens（8K）从头预训练加 32K 扩窗，训练损失与下游指标均不逊于全注意力。在 Section 6.1 的 3B 消融中，采用 KL 辅助损失监督块选择器或无参数 min-max 启发式，即便叠加 1,000 步全注意力冷启动，收敛损失仍差于 NSA。

Moonshot AI 提出的 **MoBA（Mixture of Block Attention，`arXiv:2502.13189`）** 不引入任何额外可学习路由参数。它直接计算查询 $\mathbf{q}$ 与各历史块均值键 $\mathrm{mean\_pool}(\mathbf{K}[I_i])$ 的内积来选出 Top-$k$ 块，并强制纳入当前因果块，类似 MoE 中的共享专家。因为没有独立索引器权重，MoBA 既支持 Step 0 稀疏起训，也能随时与全注意力互切。论文 Section 3.2 在 1.5B 模型、30B tokens、32K 长度下实测，前 $90\%$ tokens 走 MoBA、后 $10\%$ 切回全注意力。序列尾部的位置级损失几乎与全程全注意力重合，切换点没有明显损失尖峰。SFT 阶段把顶层若干层切回全注意力，还能缓解 prompt 损失掩码造成的稀疏梯度不足。

对比来看，NSA 与 MoBA 面向 GQA/MHA 上 FlashAttention 的连续块加载特性，路由粒度在 64 至 2048 token 的块级。DSA 依托 MLA 的单槽共享潜向量做 token 级细粒度检索，在 KV Cache 体积和精确单点召回上更有优势。不过由于引入了独立轻量化索引器，DSA 从零起训时必须借短窗自然稠密、短稠密前缀或局部 SWA 分支渡过冷启动。下表对比了四类训练路线的核心取舍：

| 训练路线与代表模型 | 稀疏介入时机 | 路由粒度与底层缓存 | 冷启动与梯度机制 | 适用场景与主要取舍 |
| :--- | :--- | :--- | :--- | :--- |
| **事后 CPT 稀疏迁移**<br>（DeepSeek-V3.2 / GLM-5） | 完整稠密长文基座完成后 | token 级 · MLA MQA 单槽 | 独立 Stage 1 冻结主模型 KL 热身 + Stage 2 `detach` 联训 | 适合在成熟稠密底座上低成本验证与交付 DSA，但前期已付出完整稠密训练算力 |
| **单次预训练 + 短稠密前缀**<br>（DeepSeek-V4 / $L \le k$ 方案） | 短窗期（4K–16K）稠密，扩至 64K 切稀疏 | token/4-tok 级 · MLA 或 Shared K=V | 短窗期（或 $L \le k$）自然无截断，扩窗时短热身 LI 后全程稀疏 | 兼顾短窗吞吐与冷启动稳定，省去 90% 以上中后期长文预训练的二次方开销 |
| **零热身原生稀疏起训**<br>（DeepSeek-V4.1-Flash CSA2） | Step 0 起直接在 64K 稀疏起训 | 2-tok/1-tok 级 · Shared K=V + 跨层共享 | 并接 128-token 局部 SWA 提供连续梯度，索引键由主 KV 投影，无稠密热身 | 流程最简，要求起步长度已高于吞吐拐点 $L^*$ 且架构具备局部可见分支 |
| **无独立索引器原生稀疏**<br>（NSA / MoBA） | Step 0 起全程稀疏（MoBA 可切稠密） | 块级（64 / 2048 tok）· GQA / MHA | NSA 由压缩分支导出打分端到端可微，MoBA 用块均值键无参数路由 | 无需 KL 蒸馏与额外索引器，块级粒度较粗且原生按 GQA/MHA 连续块设计 |

#### 直接从 DSA 起训的四项工程判据与算力拐点 $L^*$

即使决定在下一代模型中跳过完整的稠密 MLA 预训练，工程落地仍受四项约束制约。

第一是**性能无损的前置验证门槛**。千万级 GPU-hour 的从零预训练容错空间很小。团队通常先通过 V3.2 或 GLM-5 这类 CPT 迁移，证实长文检索（RULER / NIAH / LongBench）和大规模 RL 不逊于稠密 MLA。通过验证后，下一代从零预训练才会把稀疏注意力设为默认结构。

第二是**训练吞吐拐点 $L^*$ 决定了短窗期为何常先跑稠密 FlashMLA**。沿用第 4.1 节的 671B 配置（$H = 128, d_h^C = 128, d_r = 64, d_v = 128, d_c = 512, H^I = 64, d^I = 128, k = 2048$），我们可以精确对比单层因果前向的注意力算力。未吸收稠密 MHA 的每头内积总维为 $d_h^C + d_r + d_v = 320$，因果三角矩阵算力为：

$$
F_{\text{Dense-MHA}}(L) = H(d_h^C + d_r + d_v) L^2 = 40{,}960\, L^2
$$

在吸收态 MQA 模式下，DSA 主注意力的每头内积总维扩张到 $2 d_c + d_r = 1088$，精确因果交互对数为 $Lk - k^2/2$。同时，前端 FP8 Lightning Indexer 需要完成全序列因果打分 $H^I d^I L^2 = 8{,}192\, L^2$。按 FP8 Tensor Core 峰值算力为 BF16 的 $2\times$ 折算成等效 BF16 算力，DSA 总算力为：

$$
F_{\text{DSA, BF16-eq}}(L) \approx \frac{1}{2} H^I d^I L^2 + 2 H(2 d_c + d_r)\!\left(Lk - \frac{k^2}{2}\right) = 4{,}096\, L^2 + 278{,}528\!\left(Lk - \frac{k^2}{2}\right)
$$

令 $F_{\text{DSA, BF16-eq}}(L) = F_{\text{Dense-MHA}}(L)$，可解得等效算力拐点 **$L^* \approx 14.0\text{K}$**。若不计 FP8 双倍折算，原始 FLOPs 拐点约为 **$15.9\text{K}$**。

代入典型预训练序列长度，差异非常直观。在 $L = 4\text{K}$ 和 $8\text{K}$ 时，DSA 等效算力分别为 $1.82\text{ TFLOPs}$ 和 $4.36\text{ TFLOPs}$，反而是未吸收稠密 MHA（$0.69\text{ TFLOPs}$ 与 $2.75\text{ TFLOPs}$）的 **$2.65\times$** 和 **$1.59\times$**。再叠加 Top-$k$ 排序、离散 KV gather 和反向稀疏梯度累加开销，短窗期跑 MQA 稀疏算子墙钟时间反而更慢。

在 $L = 16\text{K}$ 处，两者算力接近打平，$9.86$ 对比 $11.00\text{ TFLOPs}$，比值为 $0.90\times$，但内核调度开销仍会抵消大部分收益。到 $L = 32\text{K}$ 时算力下降 $1.95\times$，$64\text{K}$ 时下降 $3.23\times$，$128\text{K}$ 时下降 $4.87\times$，稀疏执行才体现出端到端训练吞吐优势。这组算力边界解释了两个工程选择：DeepSeek-V4 在 `4K → 16K` 保留稠密注意力、到 `64K` 再切稀疏，而 DeepSeek-V4.1-Flash 直接把稀疏起训的初始长度定在 `64K`。

第三是**路由冷启动与 Blind Heads 防护**。若从零起训保留独立 Lightning Indexer，仍须维持输入 `detach` 隔离，防止语言建模梯度与排序 KL 梯度在共享隐状态上冲突。架构同时需要一项冷启动保护机制。一种做法是借 $L \le k$ 或短窗稠密前缀先校准索引器再截断。另一种做法像 CSA2、NSA 和 MoBA 那样，在每层提供无条件可见的局部滑窗或当前块分支。即使早期索引器尚未校准，局部梯度流也不会被切断。

第四是**跨训练阶段的算子与分布连续性**。短窗期使用未吸收 MHA 稠密算子（FlashAttention 或稠密 FlashMLA），长窗期切到吸收态 MQA 稀疏算子，两者在数学上严格等价，见 1.2 节与 [DeepSeek MLA 推理机制](/post/deepseek-mla-kv-compression-weight-absorption)。唯一引入的分布跳变来自 Top-$k$ 截断本身。配合短周期索引器热身与学习率衔接，即可将切换点的损失波动控制在很低水平。

## 4. 复杂度、HBM 访存分析与开源算子栈

### 4.1 精确算力与 HBM 访存对照（128K 上下文，k = 2048）

下面按 DeepSeek-V3.2-Exp 671B 公开配置（$H = 128, d_c = 512, d_r = 64, H^I = 64, d^I = 128, L = 131{,}072, k = 2048$），核算**单层、单条查询 token 在 Decode 阶段**的精确算力与 HBM 访存，以及 128K 因果 Prefill 阶段的整序列核心算力：

| 方案（单层，671B 配置） | 渐近复杂度（整序列） | Decode 单 token FLOPs（$L=128\text{K}$） | Decode 单 token HBM 读取（$L=128\text{K}$） | Decode 算术强度（BS=1） | 128K 因果 Prefill 算力 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **标准 MHA（BF16）** | $O(L^2)$ | $10.74\text{ GFLOPs}$ | $10.00\text{ GiB}$ | $\approx 1.0\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$ |
| **Dense MLA（MQA FP8）** | $O(L^2)$ | $36.51\text{ GFLOPs}$ | $82.0\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$（MHA 模式） |
| **DSA：Lightning Indexer（FP8）** | $O(L^2)$ | $2.15\text{ GFLOPs}$（FP8） | $16.5\text{ MiB}$ | $\approx 124\text{ FLOP/B}$ | $140.7\text{ TFLOPs}$（FP8） |
| **DSA：Core Sparse MLA（FP8）** | $O(Lk)$ | $0.57\text{ GFLOPs}$ | $1.28\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $74.8\text{ TFLOPs}$ |
| **DSA 合计（Indexer + Core）** | $O(L^2)_{\text{idx}} + O(Lk)_{\text{core}}$ | **$2.72\text{ GFLOPs}$**（$\downarrow 13.4\times$） | **$17.78\text{ MiB}$**（$\downarrow 4.6\times$） | $124\text{–}425\text{ FLOP/B}$ | **$215.5\text{ TFLOPs}$**（含 FP8） |

这组核算揭示出两项工程特征。首先，在 128K Decode 阶段，Lightning Indexer 占了 DSA 剩余开销的大头。核心稀疏 MLA 仅消耗 $0.57\text{ GFLOPs}$ 和 $1.28\text{ MiB}$ 访存，较 Dense MLA 均压缩 64 倍。全序列扫描的 Indexer 则消耗 $2.15\text{ GFLOPs}$ 和 $16.5\text{ MiB}$ 访存。因此，能否将 Indexer 打分与 Top-$k$ 选点写进高吞吐的 FP8/FP4 融合算子，直接决定 DSA 的端到端加速上限。

其次，对照站内 [KDA 硬件效率分析](/post/kda-chunkwise-hardware-efficiency)，细粒度动态稀疏注意力（DSA）与线性注意力（KDA / GDN）在硬件与训练特性上互补：

| 对比维度 | 线性注意力（如 KDA / GDN） | 细粒度动态稀疏注意力（DSA） |
| :--- | :--- | :--- |
| **状态表示** | 固定尺寸有损压缩状态矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ | 无损压缩潜向量 KV Cache $[\mathbf{c}_s^{KV}; \mathbf{k}_s^R]$ + 索引键 $\mathbf{k}_s^I$ |
| **Decode 单步访存** | $O(1)$（常量状态矩阵，与 $L$ 无关） | $O(L)_{\text{idx}} + O(k)_{\text{core}}$（线性但系数极小，$132\text{ B/tok}$） |
| **精确长程检索** | 受固定状态容量限制，工程上常按 3:1 混用全注意力层 | 任意历史位置均可通过 Top-$k$ 精确召回，无需混合层 |
| **预训练与迁移成本** | 结构差异大，通常需要从头预训练或高成本蒸馏 | 既可从既有 MLA 稠密权重经两阶段 CPT 低成本迁移，也可在验证无损后直接从零起训 |

### 4.2 上游开源算子与推理栈实现

截至 2026 年 12 月，DSA 的索引器算子、稀疏 MLA 内核与分布式调度已落地在四个主流开源仓库中。

#### `deepseek-ai/DeepGEMM`

主干代码（核验 `09e7d8e7ed`，2026-11-26）提供了面向 Lightning Indexer 的融合 MQA Logits 算子。单个 Kernel 直接融合 $\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I$、ReLU 激活、按头权重 $w_{t,j}^I$ 缩放与跨头归约。Hopper（SM90）提供非分页 Prefill 算子 `sm90_fp8_mqa_logits.cuh` 和分页 Decode 算子 `sm90_fp8_paged_mqa_logits.cuh`。Blackwell（SM100）进一步扩展出 `fp8_fp4_mqa_logits` 和 `fp8_fp4_paged_mqa_logits`，支持打包 `UE8M0` 缩放因子与稀疏元数据调度。

#### `deepseek-ai/FlashMLA`

主干代码（核验 `98cea9223f`，2026-12-02）提供 token 级稀疏 MLA 的 Prefill 算子 `flash_mla_sparse_fwd` 和 Decode 算子 `flash_mla_with_kvcache`。两类算子强制 `num_heads_k = 1`，接收 `indices` 和变长 `topk_length` 以跳过无效计算。自 2026-09-30 版本起，FlashMLA 主干转向 SM100 与昇腾 Ascend 950 NPU，并更新为 528B/288B 缓存格式。如果在 Hopper（SM90）上运行 DeepSeek-V3.2 原始的 `656 Bytes/token` 格式，官方指引锁定至 commit `ba89a3466e`。

#### `sgl-project/sglang`

主干代码（核验 `9f2ac72f7e`，2026-12-11）在 `python/sglang/srt/layers/attention/dsa/` 与 `python/sglang/kernels/jit/csrc/dsa/` 中维护完整 DSA 后端。实现涵盖 `dsa_indexer.py`、Prefill CUDA Graph 支持（`dsa_prefill_cuda_graph.py`）、融合索引缓存写入（`fused_store_index_cache.cuh`）以及 `litetopk_prefill` 候选集筛选。针对超长上下文，仓库还实现了 Decode Context Parallelism 分布式 Top-$k$ 归并（`dsa_dcp.py` 与 `dcp_fused_topk.cuh`）。

#### `vllm-project/vllm`

主干代码（核验 `479741e5b4`，2026-12-11）在 `vllm/model_executor/layers/sparse_attn_indexer.py` 和 `vllm/model_executor/kernels/attention/dsa/` 中封装了 Lightning Indexer。前端调用 DeepGEMM 的 `fp8_fp4_mqa_logits` 和 `fp8_fp4_paged_mqa_logits`，配合 Radix Top-$k$ 选择（`deep_select_topk`）与融合算子 `fused_mqa_topk.py`。核心稀疏注意力通过 `vllm/v1/attention/backends/mla/` 下的 `flashattn_mla_sparse.py` 与 `flashinfer_mla_sparse.py` 适配多代 GPU。

## 5. 最小可验证 PyTorch 参考实现与数值不变量

下面的独立脚本实现了 MQA 键共享的 `LightningIndexer`、吸收态跨头共享 gather 的 `SparseMLAAttention` 以及 Stage 1 / Stage 2 KL 对齐损失。脚本内置三项数值不变量自检：

1. 验证 $k = L$ 时的稠密等价性。当选中数等于序列长度时，稀疏路径输出与全稠密 MQA-MLA 完全一致。
2. 验证严格因果隔离。扰动任意未来位置 $s > t$ 的输入隐状态，对前缀位置 $\le t$ 的索引打分和注意力输出产生零变化。
3. 验证 Stage 2 梯度解耦。主语言建模损失 $\mathcal{L}_{\mathrm{LM}}$ 反向传播后，`indexer` 全部参数梯度必须为 `None`。选中集 KL 损失 $\mathcal{L}^I$ 反向传播后，主 MLA 全部参数梯度必须为 `None`，且 `indexer` 获得有限非零梯度。

为突出算法与梯度边界，最小实现省略了生产代码中的非交错 partial RoPE、Hadamard 旋转与块级 FP8 量化细节。

```python title="dsa_mla_reference.py"
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightningIndexer(nn.Module):
    """Minimal reference implementation of the DSA Lightning Indexer (MQA key-shared)."""

    def __init__(self, d_model: int, q_lora_rank: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = (head_dim ** -0.5) * (n_heads ** -0.5)

        self.wq_idx = nn.Linear(q_lora_rank, n_heads * head_dim, bias=False)
        self.wk_idx = nn.Linear(d_model, head_dim, bias=False)
        self.k_norm = nn.LayerNorm(head_dim)
        self.w_proj = nn.Linear(d_model, n_heads, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        c_q: torch.Tensor,
        topk: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        q_i = self.wq_idx(c_q).view(bsz, seq_len, self.n_heads, self.head_dim)
        # Single key head shared across all H^I indexer heads: [B, L, d^I]
        k_i = self.k_norm(self.wk_idx(h))
        w_i = self.w_proj(h.float()) * self.scale  # [B, L, H^I]

        # I_{t,s} = sum_{j=1}^{H^I} w_{t,j}^I * ReLU(q_{t,j}^I . k_s^I)
        dots = torch.einsum("bthd,bsd->bths", q_i.float(), k_i.float())
        scores = (F.relu(dots) * w_i.unsqueeze(-1)).sum(dim=2)  # [B, L, L]

        causal_invalid = torch.triu(
            torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_invalid.unsqueeze(0), float("-inf"))

        k_eff = min(topk, seq_len)
        topk_indices = scores.topk(k_eff, dim=-1).indices  # [B, L, k_eff]
        return scores, topk_indices


class SparseMLAAttention(nn.Module):
    """Absorbed MQA-mode MLA with shared Top-k latent gather and Stage 1/2 support."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        d_nope: int,
        d_rope: int,
        d_v: int,
        idx_heads: int,
        idx_dim: int,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.kv_lora_rank = kv_lora_rank
        self.d_nope = d_nope
        self.d_rope = d_rope
        self.d_v = d_v
        self.softmax_scale = (d_nope + d_rope) ** -0.5

        self.wq_a = nn.Linear(d_model, q_lora_rank, bias=False)
        self.wq_b = nn.Linear(q_lora_rank, n_heads * (d_nope + d_rope), bias=False)
        self.wkv_a = nn.Linear(d_model, kv_lora_rank + d_rope, bias=False)
        self.w_uk = nn.Parameter(torch.randn(n_heads, d_nope, kv_lora_rank) * (d_nope ** -0.5))
        self.w_uv = nn.Parameter(torch.randn(n_heads, d_v, kv_lora_rank) * (kv_lora_rank ** -0.5))
        self.wo = nn.Linear(n_heads * d_v, d_model, bias=False)

        self.indexer = LightningIndexer(d_model, q_lora_rank, idx_heads, idx_dim)

    def forward(
        self,
        h: torch.Tensor,
        topk: int,
        dense: bool = False,
        detach_indexer: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        c_q = self.wq_a(h)
        q_full = self.wq_b(c_q).view(bsz, seq_len, self.n_heads, self.d_nope + self.d_rope)
        q_c, q_r = torch.split(q_full, [self.d_nope, self.d_rope], dim=-1)

        # Absorb W^{UK} into query: q_{t,i}^A = (W_i^{UK})^T q_{t,i}^C -> [B, L, H, d_c]
        q_a = torch.einsum("bthd,hdc->bthc", q_c, self.w_uk)
        q_absorbed = torch.cat([q_a, q_r], dim=-1)  # [B, L, H, d_c + d_r]

        # Single shared KV latent + decoupled RoPE key per token (num_heads_k = 1)
        kv_entry = self.wkv_a(h)  # [B, L, d_c + d_r]
        c_kv = kv_entry[..., : self.kv_lora_rank]

        # Detach indexer inputs in Stage 2 so LM gradients never enter the indexer
        idx_h = h.detach() if detach_indexer else h
        idx_cq = c_q.detach() if detach_indexer else c_q
        index_scores, topk_indices = self.indexer(idx_h, idx_cq, topk=topk)

        causal_invalid = torch.triu(
            torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool),
            diagonal=1,
        )

        if dense:
            logits = torch.einsum("bthd,bsd->bths", q_absorbed, kv_entry) * self.softmax_scale
            logits = logits.masked_fill(causal_invalid[None, :, None, :], float("-inf"))
            attn_probs = F.softmax(logits, dim=-1, dtype=torch.float32).to(h.dtype)
            o_latent = torch.einsum("bths,bsc->bthc", attn_probs, c_kv)
        else:
            # Shared gather once across all H query heads: [B, L, k_eff, d_c + d_r]
            k_eff = topk_indices.size(-1)
            flat_idx = topk_indices.reshape(bsz, seq_len * k_eff)
            gathered_kv = kv_entry.gather(
                1, flat_idx.unsqueeze(-1).expand(-1, -1, self.kv_lora_rank + self.d_rope)
            ).view(bsz, seq_len, k_eff, self.kv_lora_rank + self.d_rope)
            gathered_c_kv = gathered_kv[..., : self.kv_lora_rank]

            # Guard padding indices when t + 1 < k_eff
            q_pos = torch.arange(seq_len, device=h.device).view(1, seq_len, 1)
            invalid_sel = topk_indices > q_pos

            logits = torch.einsum("bthd,btkd->bthk", q_absorbed, gathered_kv) * self.softmax_scale
            logits = logits.masked_fill(invalid_sel.unsqueeze(2), float("-inf"))
            attn_probs = F.softmax(logits, dim=-1, dtype=torch.float32).to(h.dtype)
            o_latent = torch.einsum("bthk,btkc->bthc", attn_probs, gathered_c_kv)

        # Deferred up-projection: o_{t,i} = W_i^{UV} o_{t,i}^C
        o_heads = torch.einsum("bthc,hvc->bthv", o_latent, self.w_uv)
        out = self.wo(o_heads.reshape(bsz, seq_len, self.n_heads * self.d_v))
        return out, attn_probs, index_scores, topk_indices


def compute_indexer_kl_loss(
    attn_probs: torch.Tensor,
    index_scores: torch.Tensor,
    topk_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Stage 1 (topk_indices=None): D_KL(p_{t,:} || Softmax(I_{t,:}))
    Stage 2 (topk_indices set):  D_KL(p_{t,S_t} || Softmax(I_{t,S_t}))
    """
    p_sum = attn_probs.detach().float().sum(dim=2)
    p_target = p_sum / p_sum.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    if topk_indices is None:
        log_q = F.log_softmax(index_scores.float(), dim=-1)
        valid = torch.isfinite(index_scores)
    else:
        sel_scores = index_scores.gather(-1, topk_indices).float()
        q_pos = torch.arange(index_scores.size(1), device=index_scores.device).view(1, -1, 1)
        valid = topk_indices <= q_pos
        sel_scores = sel_scores.masked_fill(~valid, float("-inf"))
        log_q = F.log_softmax(sel_scores, dim=-1)

    log_q_safe = torch.where(valid, log_q, torch.zeros_like(log_q))
    p_safe = torch.where(valid, p_target, torch.zeros_like(p_target))
    log_p_safe = torch.where(p_safe > 0, p_safe.clamp_min(1e-12).log(), torch.zeros_like(p_safe))
    return (p_safe * (log_p_safe - log_q_safe)).sum(dim=-1).mean()


def verify_invariants() -> None:
    torch.manual_seed(42)
    bsz, seq_len, d_model = 2, 16, 64
    model = SparseMLAAttention(
        d_model=d_model, n_heads=8, q_lora_rank=32, kv_lora_rank=24,
        d_nope=16, d_rope=8, d_v=16, idx_heads=4, idx_dim=16,
    )
    h = torch.randn(bsz, seq_len, d_model, requires_grad=True)

    # 1. Exact equivalence when k == L
    out_dense, _, _, _ = model(h, topk=seq_len, dense=True)
    out_sparse_full, _, _, _ = model(h, topk=seq_len, dense=False)
    assert (out_dense - out_sparse_full).abs().max().item() < 1e-5

    # 2. Strict causality: future perturbations do not affect prefix [:, :cut+1]
    cut = 7
    h_pert = h.detach().clone()
    h_pert[:, cut + 1 :, :] += 10.0
    out_a, _, scores_a, _ = model(h.detach(), topk=4, dense=False)
    out_b, _, scores_b, _ = model(h_pert, topk=4, dense=False)
    tril = torch.tril(torch.ones(cut + 1, cut + 1, dtype=torch.bool))
    assert (out_a[:, : cut + 1] - out_b[:, : cut + 1]).abs().max().item() == 0.0
    assert (scores_a[:, : cut + 1, : cut + 1][:, tril] - scores_b[:, : cut + 1, : cut + 1][:, tril]).abs().max().item() == 0.0

    # 3. Stage 2 gradient decoupling: LM loss never updates indexer; KL loss never updates backbone
    model.zero_grad()
    out, probs, idx_scores, topk_idx = model(h, topk=6, dense=False, detach_indexer=True)
    out.pow(2).mean().backward()
    assert all(p.grad is None for p in model.indexer.parameters())

    model.zero_grad()
    out, probs, idx_scores, topk_idx = model(h, topk=6, dense=False, detach_indexer=True)
    kl_loss = compute_indexer_kl_loss(probs, idx_scores, topk_indices=topk_idx)
    kl_loss.backward()
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("indexer."))
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.indexer.parameters())


if __name__ == "__main__":
    verify_invariants()
```

## 参考文献

1. DeepSeek-AI. **[DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf)**. DeepSeek-AI Technical Report & Reference Implementation (`deepseek-ai/DeepSeek-V3.2-Exp`, commit `87e509a2e5`), 2025. — DSA 架构原型、Lightning Indexer 打分公式、MLA MQA 模式实例化、两阶段持续预训练超参及 2025-11-17 RoPE 非交错排布修正的原始出处。
2. DeepSeek-AI, Aixin Liu, Aoxue Mei, Bangcai Lin, et al. **[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)**. arXiv:2512.02556, 2025. — DeepSeek-V3.2 完整论文，涵盖 DSA 稀疏架构、分阶段持续预训练配方、大规模强化学习与 Agent 任务合成管线。
3. GLM-5 Team, Aohan Zeng, Xin Lv, Zhenyu Hou, et al. **[GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)**. arXiv:2602.15763, 2026. — 公开复现 DSA Dense Warm-up → Sparse Adaptation 分阶段训练（含 GLM-4.7-Flash RULER 消融），并披露 RL 阶段默认冻结 Lightning Indexer 与改用确定性 `torch.topk` 解决训推选点失配的工程实践。
4. DeepSeek-AI, Aixin Liu, Bei Feng, Bin Wang, et al. **[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)**. arXiv:2405.04434, 2024. — Multi-Head Latent Attention（MLA）低秩键值联合压缩、解耦 RoPE 与矩阵吸收推导的原始文献。
5. Jingyang Yuan, Huazuo Gao, Damai Dai, et al. **[Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)**. ACL 2025 (arXiv:2502.11089). — 分析稀疏注意力 Kernel 为何要求同一 KV 条目跨查询头共享，并提出压缩、选择与滑窗三分支端到端从零起训方案及 Section 6.1 辅助损失消融。
6. Enzhe Lu, Zhejun Jiang, Jingyuan Liu, et al. **[MoBA: Mixture of Block Attention for Long-Context LLMs](https://arxiv.org/abs/2502.13189)**. arXiv:2502.13189, 2025. — 提出基于块均值键内积的无参数块级稀疏注意力，验证从零起训及稀疏/全注意力无损混合切换。
7. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — 第 4.2.2 节披露在单次 32T/33T token 预训练中仅用前期短窗稠密预热（V4-Flash 为前 1T token）、进入 64K 后切换稀疏注意力并延续至 1M 的工程配方。
8. DeepSeek-AI. **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)**. arXiv:2609.19969, 2026. — 第 1 节与第 4.2.2 节披露在 64K 长度上以 CSA2 稀疏注意力从头起训 45T token、不设稠密注意力热身阶段的实证。
9. Noam Shazeer. **[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)**. arXiv:1911.02150, 2019. — Multi-Query Attention（MQA）原始论文，阐述单键值头共享对解码阶段显存带宽瓶颈的缓解机制。
10. DeepSeek-AI. **[FlashMLA: Efficient Multi-head Latent Attention Kernels](https://github.com/deepseek-ai/FlashMLA)** (主干 commit `98cea9223f`, 2026-12-02; V3.2 Hopper 656B 布局 commit `ba89a3466e`). — Token 级稀疏 MLA Prefill/Decode 算子接口及 FP8 压缩 KV 缓存字节排布的一手代码依据。
11. DeepSeek-AI. **[DeepGEMM: Clean and Efficient BLAS Kernel Library on GPU](https://github.com/deepseek-ai/DeepGEMM)** (主干 commit `09e7d8e7ed`, 2026-11-26). — Hopper/Blackwell 上 Lightning Indexer 专用 `fp8_mqa_logits` / `fp8_fp4_paged_mqa_logits` 融合算子实现。
12. SGLang & vLLM Contributors. **[SGLang DSA Backend](https://github.com/sgl-project/sglang)** (`9f2ac72f7e`, 2026-12-11) 与 **[vLLM Sparse Attention Indexer](https://github.com/vllm-project/vllm)** (`479741e5b4`, 2026-12-11). — 主流推理框架中 DSA Indexer、Radix Top-$k$、DCP 分布式索引归并与稀疏 MLA 后端的生产集成参考。
