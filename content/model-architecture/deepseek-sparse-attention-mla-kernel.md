---
title: "DeepSeek Sparse Attention 拆解：为什么动态稀疏注意力必须落在 MLA 的 MQA 模式下"
subtitle: "从 HBM 访存带宽与算术强度出发，拆解 Lightning Indexer、共享潜向量 Top-k 选择、四阶段稀疏迁移训练与开源算子栈"
date: "2026-12-11"
updated: "2026-12-11"
category: "model-architecture"
keywords: ["DSA", "MLA", "稀疏注意力", "Lightning Indexer", "FlashMLA"]
summary: "动态 Top-k 稀疏注意力如果在标准 MHA 上按头独立筛选历史 token，离散访存会迅速打满 HBM 带宽。本文从 Roofline 访存账本出发，拆解 DeepSeek-V3.2-Exp 如何将 DeepSeek Sparse Attention（DSA）实例化在 MLA 的 MQA 模式下，并梳理 Lightning Indexer 的 FP8 计算细节、两阶段 KL 梯度解耦训练及 FlashMLA/DeepGEMM 开源算子落地。"
featured: false
---

长上下文注意力加速目前沿着两条主线演进：一条是以 [KDA 与 Gated DeltaNet](#/post/kda-chunkwise-hardware-efficiency) 为代表的**线性注意力**，把历史上下文压缩进固定尺寸的状态矩阵；另一条是以 DeepSeek-V3.2-Exp 提出的 **DeepSeek Sparse Attention（DSA）** 为代表的**细粒度动态稀疏注意力**，保留无损历史缓存，只为每个查询动态挑选最相关的 $k$ 个历史 token 参与核心注意力计算。

讨论 DSA 时，常见两处概念偏差。第一，把核心注意力复杂度从 $O(L^2)$ 降到 $O(Lk)$ 说成「指数级加速」——它实际是二次到线性的多项式降阶（加速比约 $L/k$），且前端打分器本身仍是 $O(L^2)$。第二，以为 DSA 只是在标准注意力前加了一个 Top-$k$ 过滤层。如果直接把逐 token 动态 Top-$k$ 接到标准 MHA（Multi-Head Attention）上，离散 gather 会放大 HBM 访存，算力节省很难转化为端到端加速。

DSA 能够在 GPU 上兑现端到端推理与长文本训练收益，依赖三处协同设计：把稀疏选择落在 **MLA（Multi-Head Latent Attention）的 MQA（Multi-Query Attention）吸收模式**下实现跨头共享访存；用 **FP8 + ReLU + 单键头共享**构造足够轻量的 **Lightning Indexer**；通过 **Dense Warm-up → Sparse Training** 两阶段持续预训练与输入 `detach` 梯度解耦，将已有的稠密大模型平滑迁移到稀疏模式。

为便于对照 DeepSeek-V3.2-Exp（671B）官方公开实现（`config_671B_v3.2.json`），全文统一采用如下符号与维度约定：隐藏层维度 $d = 7168$，主注意力头数 $H = 128$，查询低秩压缩维度 $d_q' = 1536$，KV 潜向量压缩维度 $d_c = 512$，非位置查询/键维度 $d_h^C = 128$，解耦 RoPE 维度 $d_r = 64$，值维度 $d_v = 128$；索引器头数 $H^I = 64$，索引器头维度 $d^I = 128$，单查询选中历史 token 数 $k = 2048$；因果序列中第 $t$ 个查询 token 允许访问历史位置 $s \le t$。

## 1. 为什么动态稀疏注意力必须落在 MLA 的 MQA 模式下

稀疏注意力的收益不能只看 FLOPs 账本。在自回归解码和长上下文稀疏检索场景中，GPU Tensor Core 的瓶颈往往在 HBM 带宽而非乘加算力。

### 1.1 MHA / GQA 下的离散 Gather 访存困境

假设在 $H = 128$ 头的标准 MHA 中为每个查询 token 动态挑选 $k = 2048$ 个历史 token。即使所有头恰好选中相同的 token，BF16 下每个历史 token 仍需搬运 $128 \times (192 + 128) \times 2 = 81{,}920\text{ B}$（80 KiB），$2048$ 个 token 对应约 $160\text{ MiB}$ 的单步 HBM 读取。如果每个注意力头各自独立做 Top-$k$ 选择，不同头拉取的 KV 地址互不重合，GPU 的异步拷贝单元（如 Hopper/Blackwell 的 TMA）无法在多个 query head 之间复用同一份片上共享内存（SRAM）中的 KV Tile，单头算术强度掉到约 $1\text{ FLOP/Byte}$，Tensor Core 长期空转。

换言之，在算子层面，**动态细粒度稀疏注意力要跑满 Tensor Core，同一份从 HBM 加载进 SRAM 的 KV 条目必须被尽可能多的查询头共享**（Yuan et al., 2025; Shazeer, 2019）。

### 1.2 MLA 的两种计算模式与 MQA 权重吸收

DeepSeek-V2 提出的 MLA 把每个历史 token 的键值信息压缩进一个跨头共享的低秩潜向量 $\mathbf{c}_s^{KV} \in \mathbb{R}^{d_c}$ 与一个跨头共享的解耦 RoPE 键向量 $\mathbf{k}_s^R \in \mathbb{R}^{d_r}$。在计算主注意力时，MLA 存在数学等价但访存特征截然不同的两种执行模式：

1. **MHA 展开模式**：通过上投影矩阵 $\mathbf{W}_i^{UK} \in \mathbb{R}^{d_h^C \times d_c}$ 和 $\mathbf{W}_i^{UV} \in \mathbb{R}^{d_v \times d_c}$ 还原每个头的键 $\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}$ 与值 $\mathbf{v}_{s,i}^C = \mathbf{W}_i^{UV} \mathbf{c}_s^{KV}$。该模式在稠密短序列 Prefill 中计算量更小（每头 $QK^\top + PV$ 内积维度合计 $d_h^C + d_r + d_v = 320$），但展开后的 KV 体积膨胀回多头形态。
2. **MQA 吸收模式**：利用线性投影结合律，把 $\mathbf{W}_i^{UK}$ 提前吸收到查询侧，把 $\mathbf{W}_i^{UV}$ 延后到注意力加权求和之后：
   $$
   (\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C = (\mathbf{q}_{t,i}^C)^\top \mathbf{W}_i^{UK} \mathbf{c}_s^{KV} = \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV} \triangleq (\mathbf{q}_{t,i}^A)^\top \mathbf{c}_s^{KV}
   $$
   $$
   \mathbf{o}_{t,i} = \sum_{s \in S_t} \alpha_{t,s}^{(i)} \mathbf{W}_i^{UV} \mathbf{c}_s^{KV} = \mathbf{W}_i^{UV} \left(\sum_{s \in S_t} \alpha_{t,s}^{(i)} \mathbf{c}_s^{KV}\right) \triangleq \mathbf{W}_i^{UV} \mathbf{o}_{t,i}^C
   $$

在吸收后的 MQA 模式下，每个历史 token $s$ 在 KV Cache 中只有 **1 个共享槽位**（`num_heads_k = 1`）：

$$
\tilde{\mathbf{c}}_s = \left[\mathbf{c}_s^{KV};\, \mathbf{k}_s^R\right] \in \mathbb{R}^{d_c + d_r} = \mathbb{R}^{512 + 64}
$$

在 DeepSeek-V3.2 的 FP8 稀疏布局中（对应 FlashMLA 的 `656 Bytes/token` 格式），该条目由三段连续存储组成：前 512 字节为 `float8_e4m3` 量化的 $\mathbf{c}_s^{KV}$，中间 16 字节为 4 个 `float32` 块缩放因子（每 128 维共享一个 scale），末尾 128 字节为保留 `bfloat16` 精度的 64 维 RoPE 键 $\mathbf{k}_s^R$。

把 DSA 实例化在这个 MQA 模式下，所有 $H = 128$ 个主查询头共享同一份 Top-$k$ 索引集合 $S_t$。Kernel 只需按 $S_t$ 从 HBM 中 gather 一次 $2048$ 个压缩条目（仅 $2048 \times 656\text{ B} = 1.28\text{ MiB}$），即可在片上同时喂给 128 个查询头完成 $QK^\top$ 与 $PV$ 矩阵乘。单步解码的算术强度从 MHA 的约 $1\text{ FLOP/Byte}$ 抬升至约 $425\text{ FLOP/Byte}$，把稀疏检索从访存受限区间拉回 Tensor Core 的高吞吐区间。

![DeepSeek Sparse Attention 在 MLA 的 MQA 模式下的端到端前向计算与访存数据流](./assets/dsa-lightning-indexer-mla-flow.svg)

> [!NOTE] 短序列 Prefill 为什么会切回 Masked MHA 模式
> MQA 吸收模式把单头内积维度从 $d_h^C + d_r + d_v = 320$ 扩大到了 $2 d_c + d_r = 1088$（放大 $3.4\times$）。当上下文长度 $L$ 较短（例如数千 token，接近或小于 $k=2048$）时，稀疏化带来的序列维度压缩抵消不了通道维度扩张。因此 DeepSeek-V3.2-Exp 在短序列 Prefill 场景中专门使用带掩码的 MHA 模式来模拟 DSA，而在长序列 Prefill 与全部 Decode 阶段走 MQA 稀疏算子。

## 2. Lightning Indexer 为什么足够便宜

细粒度稀疏选择把核心注意力复杂度降到了 $O(Lk)$，但为了决定哪些历史 token 进入 $S_t$，前端打分器仍需评估当前查询 $t$ 与所有历史位置 $s \le t$ 的相关性。如果打分器本身太重，长序列加速就会被前端吃掉。

### 2.1 打分公式与四层成本压缩

DeepSeek-V3.2-Exp 设计的 **Lightning Indexer** 将位置 $t$ 与历史位置 $s$（$s \le t$）之间的索引分定义为：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \mathrm{ReLU}\!\left(\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I\right)
$$

其中 $\mathbf{q}_{t,j}^I \in \mathbb{R}^{d^I}$ 由主查询压缩潜向量 $\mathbf{c}_t^Q$ 线性投影得到，$\mathbf{k}_s^I \in \mathbb{R}^{d^I}$ 与每个头的动态聚合标量权重 $w_{t,j}^I \in \mathbb{R}$ 由输入隐状态 $\mathbf{h}_s, \mathbf{h}_t$ 投影得到。

尽管该公式的渐近复杂度依然是 $O(L^2)$，它在工程实现上通过四层压缩把墙钟耗时压到了主注意力的零头：

1. **索引器内部同样采用 MQA 键共享**：注意公式中的 $\mathbf{k}_s^I$ **不带头下标 $j$**。所有 $H^I = 64$ 个索引器查询头共享同一个 $d^I = 128$ 维的键向量。每个历史 token 在索引器缓存中仅占 128 字节（FP8 激活）加 4 字节缩放因子（合计 $132\text{ B/token}$），远小于主模型 KV Cache。
2. **极小头数与窄内积维度**：相比主 MLA 在 MQA 模式下每头 $576$ 维键查询内积加 $512$ 维值加权（合计 $1088$ 维、$128$ 头），索引器仅有 $H^I = 64$ 头、单次内积 $d^I = 128$ 维，且没有 Value 加权阶段。单次全序列打分的乘加运算量仅为稠密 MQA 主注意力的 $64 \times 128 / (128 \times 1088) \approx 5.9\%$。
3. **ReLU 替代 Softmax**：Softmax 需要沿全序列做 max 归约、指数运算与全局求和归一化，在低精度和流式分块中引入额外同步开销；ReLU 是纯逐元素零截断，天然非负且无指数溢出风险，在寄存器中即可与 $w_{t,j}^I$ 乘加融合，直接归约为标量分数 $I_{t,s}$。
4. **Hadamard 旋转 + 原生 FP8 Tensor Core 执行**：在 `DeepSeek-V3.2-Exp` 官方实现中，$\mathbf{q}_{t,j}^I$ 与 $\mathbf{k}_s^I$ 在进入 FP8 块量化前先做一次快速 Hadamard 变换（`rotate_activation`），把少数通道上的异常大激活均匀分散到全部 128 个维度，再交由 `DeepGEMM` 的专用 FP8 MQA Logits 算子在 Tensor Core 上执行（FP8 算力峰值为主路径 BF16 的 2 倍）。

### 2.2 细粒度 Token 选择与实现踩坑点

拿到索引分向量 $I_{t,:}$ 后，选择器沿因果范围 $s \le t$ 选取分数最高的 $k$ 个历史 token 构成集合 $S_t$，再将对应的压缩 KV 条目送入核心 MQA 注意力：

$$
S_t = \left\{ s \le t \;\middle|\; I_{t,s} \in \mathrm{Top}\text{-}k(I_{t,:}) \right\}, \qquad \mathbf{u}_t = \mathrm{Attn}\!\left(\mathbf{h}_t,\, \left\{\tilde{\mathbf{c}}_s \mid s \in S_t\right\}\right)
$$

对照 DeepSeek-V3.2-Exp 官方推理代码（`inference/model.py`），有三个容易在自研算子复现时踩坑的细节：

> [!WARNING] Indexer 复现中的三处精度关键细节
> 1. **RoPE 内存排布与主 MLA 相反**：Indexer 仅对前 64 维施加部分 RoPE（partial RoPE），且必须使用**非交错排布（`interleaved=False`，前半与后半配对）**；而主 MLA 模块的 RoPE 使用**交错排布（`interleaved=True`，相邻奇偶维配对）**。DeepSeek 官方在 2025 年 11 月 17 日专门修复过早期推理示例中的这一排布不一致问题，混用会直接导致长文精度掉点。
> 2. **键向量归一化与权重精度**：$\mathbf{k}_s^I$ 在施加 RoPE 前必须经过 `LayerNorm(128)`（`k_norm`）；聚合权重 $w_{t,j}^I$ 由 FP32 隐状态投影产生，并乘以缩放系数 $(H^I)^{-1/2}$ 以及量化 scale 与 $(d^I)^{-1/2}$。
> 3. **多卡张量并行下的索引一致性**：在 TP/SP 并行推理中，虽然主注意力按头切分到各卡，但每张卡上的 Top-$k$ 索引 $S_t$ 必须完全一致（官方实现中各卡保留完整 Indexer 计算或校验一致），否则不同头组看到的上下文集合会分裂。

## 3. 分阶段训练演进与梯度解耦机制

从头预训练一个数百 B 规模的稀疏注意力模型成本极高；在实际工程落地中，DeepSeek-V3.2 与后续采用 DSA 路线的 GLM-5 均采用**从稠密 MLA 底座平滑迁移**的四阶段路线：**Stage 0（Dense Base 稠密底座）→ Stage 1（Dense Warm-up 单独热身 LI）→ Stage 2（Sparse Training 切换稀疏解耦续训）→ Stage 3（Sparse Post-Training 稀疏态后训练）**。

![DSA 全生命周期四阶段分阶段训练演进示意图：注意力形态从稠密切换至稀疏、主干与 Lightning Indexer 冻结与可训练状态及 DeepSeek-V3.2 与 GLM-5 公开配方](./assets/dsa-phased-training-roadmap.svg)

下表按生命周期四个阶段汇总了注意力计算形态、参数冻结边界、损失目标以及 DeepSeek-V3.2 与 GLM-5 公开披露的训练尺度：

| 训练阶段 | 注意力形态 | 主干参数状态 | Lightning Indexer 状态 | 损失函数与梯度边界 | 公开配方尺度（DeepSeek-V3.2 / GLM-5） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0：Dense Base** | 全序列稠密 MLA（$O(L^2)$） | 可训练（预训练与长窗扩展） | 尚未挂载 | 标准 $\mathcal{L}_{\mathrm{LM}}$ | DeepSeek-V3.1-Terminus（128K）；GLM-5 744B Mid-Training 终点 |
| **Stage 1：Dense Warm-up** | **保持全序列稠密 MLA** | **全部冻结（Frozen）** | **单独可训练**（冷启动排序） | 仅全序列 $\mathcal{L}_{\text{warm-up}}^I$（KL 蒸馏），无 CE Loss | V3.2：1,000 步，$16\times 128\text{K}$（2.1B tok），$\text{lr}=10^{-3}$；GLM-5：1,000 步，$14\times 202{,}752$（2.84B tok），$\text{lr}=5\times 10^{-3}$ |
| **Stage 2：Sparse Training** | **切换 Top-$k$ 稀疏 MLA**（$k=2048$） | **解冻可训练** | **可训练，但输入 `detach`** | 主干仅受 $\mathcal{L}_{\mathrm{LM}}$；LI 仅受 $S_t$ 集 $\mathcal{L}_{\text{sparse}}^I$ | V3.2：15,000 步，$480\times 128\text{K}$（943.7B tok），$\text{lr}=7.3\times 10^{-6}$；GLM-5：744B 底座 20B tok（GLM-4.7-Flash 消融 150B tok） |
| **Stage 3：Post-Training** | **保持 Top-$k$ 稀疏 MLA**（与推理同构） | SFT / 专家蒸馏 + RL 全参更新 | V3.2 保持稀疏路由（未披露是否冻结）；GLM-5 RL 阶段默认冻结 LI | SFT 损失 / GRPO 策略梯度 | V3.2：Specialist Distillation + Mixed GRPO；GLM-5：异步 RL + 确定性 `torch.topk` |

### 3.1 为什么不能跳过 Dense Warm-up 直接切换 Sparse Attention

把新插入的 Lightning Indexer 直接切到 Top-$k$ 稀疏模式并同步解冻主干，会立刻触发两重破坏：

1. **冷启动截断关键上下文**：随机初始化的索引器在 128K 上下文中几乎等同于随机采样 $2048$ 个历史位置（不足全序列的 $1.6\%$），原本承载核心语义的高权重 token 被大量丢弃，主注意力的输出分布瞬间失真，语言建模损失剧烈反弹。
2. **主干表征被错误梯度污染**：如果此时主干权重处于解冻状态，反向传播会迫使已经训练好的 Q/K/V 投影去迎合随机截断后的残缺上下文，破坏 Stage 0 积累的长程表征能力。

因此，公开实践都把 **Stage 1（保持 Dense Attention + 冻结主干 + 单独热身 LI）** 设为不可省略的前置门槛：先在无截断的稠密前向中把索引器的排序分布拉齐到主注意力，再跨过 `Dense → Sparse` 切换边界。

### 3.2 Stage 1 与 Stage 2 的 KL 对齐及 `detach` 梯度解耦

DeepSeek-V3.2-Exp 与 DeepSeek-V3.2 在持续预训练的两个阶段中，全程使用与 DeepSeek-V3.1-Terminus 128K 长上下文扩展一致的数据分布。下面把 Stage 1 与 Stage 2 内部的计算图与梯度流拆开对照：

![DSA 两阶段持续预训练（Dense Warm-up 与 Sparse Training）及梯度解耦机制对照图](./assets/dsa-two-stage-training-kl.svg)

**Stage 1：Dense Warm-up（冻结主干，全序列 KL 蒸馏）**。主模型保持全稠密注意力且冻结全部主干参数，仅更新 Lightning Indexer。对每个查询位置 $t$，系统取出主注意力全部 $H$ 个头在历史位置 $1 \dots t$ 上的注意力权重，跨头求和后再沿序列维度做 $L_1$ 归一化，构造目标分布 $p_{t,:} \in \mathbb{R}^t$：

$$
\tilde{p}_{t,s} = \sum_{i=1}^{H} \alpha_{t,s}^{(i)}, \qquad p_{t,s} = \frac{\tilde{p}_{t,s}}{\sum_{r=1}^{t} \tilde{p}_{t,r}}
$$

Indexer 以最小化前向 KL 散度为唯一目标（主注意力作教师，索引器作学生）：

$$
\mathcal{L}_{\text{warm-up}}^I = \sum_{t} D_{\mathrm{KL}}\!\left(p_{t,:} \,\|\, \mathrm{Softmax}(I_{t,:})\right)
$$

这一阶段开销极低：DeepSeek-V3.2 采用学习率 $10^{-3}$，训练 1,000 步（每步 16 条 128K 序列，总计约 **2.1B tokens**），即可完成索引器排序能力的冷启动。

**Stage 2：Sparse Training（开启 Top-$k$ 与输入 `detach` 梯度解耦）**。热身结束后，训练切入稀疏阶段：启用细粒度 Top-$k$ 选择（$k = 2048$），解冻全部主模型参数与索引器参数，在学习率 $7.3 \times 10^{-6}$ 下训练 15,000 步（每步 480 条 128K 序列，总计 **943.7B tokens**）。

这一阶段的核心机制是**严格的双目标梯度解耦**，而不是试图让语言建模梯度穿过离散稀疏选择器反向传播：

1. **为何不让主任务梯度反传进索引器**：Top-$k$ 索引选取是离散分段常数算子，本身不可微。如果用 Straight-Through Estimator 或 Gumbel 近似把语言建模损失 $\mathcal{L}_{\mathrm{LM}}$ 的梯度强行传回索引器，主干语言建模信号与索引器排序信号会在共享的隐状态 $\mathbf{h}_t$ 与 $\mathbf{c}_t^Q$ 上互相拉扯，容易引发训练震荡。
2. **显式 `detach` 切断计算图**：前向计算中将送入 Indexer 的输入从主干计算图 `detach` 出来，使两条优化路径互不干扰：
   - **主模型参数**只接收语言建模交叉熵损失 $\mathcal{L}_{\mathrm{LM}}$ 的梯度，适应在稀疏上下文 $S_t$ 上预测；
   - **Indexer 参数**只接收选中集合 $S_t$ 上的 KL 对齐损失梯度（教师分布 $p_{t,S_t}$ 同样不反传梯度回主注意力）：
     $$
     \mathcal{L}_{\text{sparse}}^I = \sum_{t} D_{\mathrm{KL}}\!\left(p_{t,S_t} \,\|\, \mathrm{Softmax}(I_{t,S_t})\right)
     $$

Stage 2 的 KL 散度只在被选中的 $k = 2048$ 个 token 集合 $S_t$ 上计算，无需保留全序列 $O(L^2)$ 的主注意力概率矩阵。主注意力在稀疏集 $S_t$ 上产生的权重经跨头求和与 $L_1$ 归一化后即为 $p_{t,S_t}$，持续校准索引器对核心候选集的相对排序。

### 3.3 Stage 3：后训练稀疏一致性与基准对照

持续预训练完成后，DeepSeek-V3.2-Exp 与 DeepSeek-V3.2 在后训练阶段（包含数学、代码、逻辑推理、Agent 搜索与编程等领域的**专家蒸馏 Specialist Distillation**，以及把推理、Agent 与人类对齐合并为单阶段的**混合 GRPO 强化学习**）全程保持与 Stage 2 相同的稀疏注意力模式与 $k = 2048$ 配置（DeepSeek-V3.2 论文未单独披露后训练阶段是否冻结索引器权重）。

根据 DeepSeek-V3.2-Exp 技术报告中与 DeepSeek-V3.1-Terminus 在同配后训练下的对照评测，引入 DSA 后模型质量基本持平：MMLU-Pro 为 85.0（V3.1-Terminus 85.0），AIME 2025 为 89.3（88.4），SWE Verified 为 67.8（68.4），BrowseComp 为 40.1（38.5）；同时在官方基于 H800 集群（按每 GPU 小时 2 USD 折算）的推理成本评测中，长上下文 Prefill 与 Decode 在 128K 位置的百万 token 成本均较稠密版本大幅下降。

### 3.4 业界公开跟进实践：GLM-5 的消融实证与 RL 阶段冻结策略

智谱在 2026 年 2 月发布的 **GLM-5 技术报告**（744B 总参 / 40B 激活 MoE，`arXiv:2602.15763`）完整复现并验证了这套 DSA 分阶段迁移路线，同时补充了两项关键工程实证：

1. **Stage 1 与 Stage 2 各自贡献的定量拆分**：GLM-5 团队在基于 MLA 的 `GLM-4.7-Flash` 上做了对照实验——Stage 1 保持主干冻结、单独热身 LI 1,000 步（batch size 16），Stage 2 联合续训 150B tokens。在 RULER 长上下文评测中，**仅完成 Stage 1 热身就切稀疏推理**在 4K–64K 长度上几乎无损（4K 为 97.51 vs 97.44，64K 为 84.05 vs 85.34），掉点主要集中在 128K（79.21 → 71.35）；**补足 Stage 2 稀疏联合续训**后，128K 追回至 78.86（仅差 0.35 分），且在 16K/32K/64K 上略超原稠密基线。而在 744B 的 GLM-5 主模型上，从 Mid-Training 终点出发，经过 1,000 步 Dense Warm-up（每步 14 条 202,752-token 序列、最大 $\text{lr} = 5\times 10^{-3}$）加仅 **20B tokens** 的稀疏适配，长上下文基准（MQ-NIAH-128k 100.0 vs 100.0、MV-NIAH-128k 97.0 vs 95.5、SQuAD-128k 86.0 vs 79.7）与后续 SFT 损失曲线即与稠密 MLA 打平。这说明只要 Stage 1 热身到位，Stage 2 稀疏适配所需的 token 预算远低于从头训练，甚至可按模型规模和底座成熟度灵活压缩。
2. **Stage 3（大规模 RL）中的 LI 冻结与确定性 Top-$k$**：GLM-5 报告在 *DSA RL insights* 一节披露了 DSA 进入强化学习后的两处实战经验：
   - **默认冻结 Lightning Indexer 参数**：在 RL 阶段冻结 LI 权重既能节省训练计算，也能防止策略更新期间索引器学习不稳定导致 Top-$k$ 选点剧烈漂移。
   - **训推一致性要求确定性 Top-$k$ 算子**：MoE 在 RL 中常用 Routing Replay 缓存每步激活的少量专家 ID 来对齐推理与训练；但 DSA 每个 token 要选 $k = 2048$ 个历史位置，逐 token 缓存并跨引擎传输 2048 个索引的显存与通信代价不可承受。GLM-5 实测发现，推理引擎与训练引擎若使用非确定性的 CUDA / TileLang Top-$k$ 算子，仅训练数步就会因选点微小分歧触发熵值骤降与性能崩塌；在训练引擎中改为确定性的 `torch.topk` 后，训推选点失配得到有效缓解，RL 训练恢复稳定。

## 4. 复杂度、HBM 访存与开源算子栈账本

### 4.1 精确算力与 HBM 访存对照（$L = 128\text{K}, k = 2048$）

为了把「DSA 到底省了多少」量化清楚，下面按 DeepSeek-V3.2-Exp 671B 的真实配置（$H = 128, d_c = 512, d_r = 64, H^I = 64, d^I = 128, L = 131{,}072, k = 2048$）核算**单层、单条查询 token 在 Decode 阶段**的精确算力与 HBM 访存（以及 128K 因果 Prefill 阶段的整序列核心算力）：

| 方案（单层，671B 配置） | 渐近复杂度（整序列） | Decode 单 token FLOPs（$L=128\text{K}$） | Decode 单 token HBM 读取（$L=128\text{K}$） | Decode 算术强度（BS=1） | 128K 因果 Prefill 算力 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **标准 MHA（BF16）** | $O(L^2)$ | $10.74\text{ GFLOPs}$ | $10.00\text{ GiB}$ | $\approx 1.0\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$ |
| **Dense MLA（MQA FP8）** | $O(L^2)$ | $36.51\text{ GFLOPs}$ | $82.0\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$（MHA 模式） |
| **DSA：Lightning Indexer（FP8）** | $O(L^2)$ | $2.15\text{ GFLOPs}$（FP8） | $16.5\text{ MiB}$ | $\approx 124\text{ FLOP/B}$ | $140.7\text{ TFLOPs}$（FP8） |
| **DSA：Core Sparse MLA（FP8）** | $O(Lk)$ | $0.57\text{ GFLOPs}$ | $1.28\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $74.8\text{ TFLOPs}$ |
| **DSA 合计（Indexer + Core）** | $O(L^2)_{\text{idx}} + O(Lk)_{\text{core}}$ | **$2.72\text{ GFLOPs}$**（$\downarrow 13.4\times$） | **$17.78\text{ MiB}$**（$\downarrow 4.6\times$） | $124\text{–}425\text{ FLOP/B}$ | **$215.5\text{ TFLOPs}$**（含 FP8） |

这张账本揭示了两个直觉之外的工程事实：

1. **在 128K Decode 下，Lightning Indexer 反而占了 DSA 总开销的大头**：核心稀疏 MLA 只消耗 $0.57\text{ GFLOPs}$ 和 $1.28\text{ MiB}$ 访存（较 Dense MLA 双双压缩 64 倍），而全序列扫描的 Indexer 消耗 $2.15\text{ GFLOPs}$ 和 $16.5\text{ MiB}$ 访存。因此，能否把 Indexer 打分与 Top-$k$ 选点写进极限吞吐的 FP8/FP4 融合算子，直接决定了 DSA 的端到端加速上限。
2. **与线性注意力（KDA / GDN）的路线互补**：结合站内 [KDA 硬件效率分析](#/post/kda-chunkwise-hardware-efficiency) 对照，两条长上下文路线在硬件特征上各有所长：

| 对比维度 | 线性注意力（如 KDA / GDN） | 细粒度动态稀疏注意力（DSA） |
| :--- | :--- | :--- |
| **状态表示** | 固定尺寸有损压缩状态矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ | 无损压缩潜向量 KV Cache $[\mathbf{c}_s^{KV}; \mathbf{k}_s^R]$ + 索引键 $\mathbf{k}_s^I$ |
| **Decode 单步访存** | $O(1)$（常量状态矩阵，与 $L$ 无关） | $O(L)_{\text{idx}} + O(k)_{\text{core}}$（线性但系数极小，$132\text{ B/tok}$） |
| **精确长程检索** | 受固定状态容量干扰，工业界常需 3:1 混用全注意力层 | 任意历史位置均可通过 Top-$k$ 精确召回，无需混合架构 |
| **存量模型改造成本** | 结构差异大，通常需要从头预训练或高成本蒸馏 | 可直接从现有 MLA 稠密权重经两阶段持续预训练平滑迁移 |

### 4.2 上游开源算子与推理栈落地现状

截至 2026 年 12 月，DSA 的索引器算子、稀疏 MLA 内核与分布式调度已落地到四个主流开源仓库：

- **`deepseek-ai/DeepGEMM`**（核验主干 `09e7d8e7ed`，2026-11-26）：提供专门针对 Lightning Indexer 的融合 MQA Logits 算子，把 $\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I$、ReLU 激活、按头权重 $w_{t,j}^I$ 缩放与跨头归约全部融进单个 Kernel。Hopper（SM90）提供 `sm90_fp8_mqa_logits.cuh`（非分页 Prefill）与 `sm90_fp8_paged_mqa_logits.cuh`（分页 Decode）；Blackwell（SM100）进一步扩展为 `fp8_fp4_mqa_logits` 与 `fp8_fp4_paged_mqa_logits`，支持打包 `UE8M0` 缩放因子与稀疏元数据调度。
- **`deepseek-ai/FlashMLA`**（核验主干 `98cea9223f`，2026-12-02）：提供 token 级稀疏 MLA 的 Prefill 算子 `flash_mla_sparse_fwd` 与 Decode 算子 `flash_mla_with_kvcache`（强制 `num_heads_k = 1`、接收 `indices` 与变长 `topk_length` 跳过无效计算）。需要注意的是，FlashMLA 主干自 2026-09-30 版本起面向新一代硬件（SM100 与昇腾 Ascend 950 NPU）并更新了 528B/288B 缓存格式；若在 Hopper（SM90）上运行 DeepSeek-V3.2 经典的 `656 Bytes/token` 格式，官方明确指引锁定至 commit `ba89a3466e`。
- **`sgl-project/sglang`**（核验主干 `9f2ac72f7e`，2026-12-11）：在 `python/sglang/srt/layers/attention/dsa/` 与 `python/sglang/kernels/jit/csrc/dsa/` 中维护完整 DSA 后端，涵盖 `dsa_indexer.py`、Prefill CUDA Graph 支持（`dsa_prefill_cuda_graph.py`）、融合索引缓存写入（`fused_store_index_cache.cuh`）、`litetopk_prefill` 候选集筛选，以及面向超长上下文的 Decode Context Parallelism 分布式 Top-$k$ 归并（`dsa_dcp.py`、`dcp_fused_topk.cuh`）。
- **`vllm-project/vllm`**（核验主干 `479741e5b4`，2026-12-11）：在 `vllm/model_executor/layers/sparse_attn_indexer.py` 与 `vllm/model_executor/kernels/attention/dsa/` 中封装了 Lightning Indexer、DeepGEMM `fp8_fp4_mqa_logits` / `fp8_fp4_paged_mqa_logits` 调用、Radix Top-$k$ 选择（`deep_select_topk`）以及融合 `fused_mqa_topk.py`；核心稀疏注意力则通过 `vllm/v1/attention/backends/mla/` 下的 `flashattn_mla_sparse.py` 与 `flashinfer_mla_sparse.py` 适配多代 GPU。

## 5. 最小可验证 PyTorch 参考实现与数值不变量

下面的独立脚本完整实现了 MQA 键共享的 `LightningIndexer`、吸收态跨头共享 gather 的 `SparseMLAAttention` 以及 Stage 1 / Stage 2 两阶段 KL 对齐损失，并内置三项核心数值不变量自检：

1. **$k = L$ 稠密等价性**：当选中数等于序列长度时，稀疏路径与全稠密 MQA-MLA 输出完全一致；
2. **严格因果隔离**：扰动任意未来位置 $s > t$ 的输入隐状态，对前缀位置 $\le t$ 的索引打分与注意力输出产生零变化；
3. **Stage 2 梯度严格解耦**：主语言建模损失 $\mathcal{L}_{\mathrm{LM}}$ 反向传播后 `indexer` 全部参数梯度为 `None`；选中集 KL 损失 $\mathcal{L}^I$ 反向传播后主 MLA 全部参数梯度为 `None`，且 `indexer` 获得有限非零梯度。

（为突出算法与梯度边界，最小实现省略了生产代码中的非交错 partial RoPE、Hadamard 旋转与块级 FP8 量化细节。）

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
5. Jingyang Yuan, Huazuo Gao, Damai Dai, et al. **[Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)**. ACL 2025 (arXiv:2502.11089). — 分析稀疏注意力 Kernel 在 GPU 上为何要求同一 KV 条目跨查询头共享的硬件对齐依据。
6. Noam Shazeer. **[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)**. arXiv:1911.02150, 2019. — Multi-Query Attention（MQA）原始论文，阐述单键值头共享对解码阶段显存带宽瓶颈的缓解机制。
7. DeepSeek-AI. **[FlashMLA: Efficient Multi-head Latent Attention Kernels](https://github.com/deepseek-ai/FlashMLA)** (主干 commit `98cea9223f`, 2026-12-02; V3.2 Hopper 656B 布局 commit `ba89a3466e`). — Token 级稀疏 MLA Prefill/Decode 算子接口及 FP8 压缩 KV 缓存字节排布的一手代码依据。
8. DeepSeek-AI. **[DeepGEMM: Clean and Efficient BLAS Kernel Library on GPU](https://github.com/deepseek-ai/DeepGEMM)** (主干 commit `09e7d8e7ed`, 2026-11-26). — Hopper/Blackwell 上 Lightning Indexer 专用 `fp8_mqa_logits` / `fp8_fp4_paged_mqa_logits` 融合算子实现。
9. SGLang & vLLM Contributors. **[SGLang DSA Backend](https://github.com/sgl-project/sglang)** (`9f2ac72f7e`, 2026-12-11) 与 **[vLLM Sparse Attention Indexer](https://github.com/vllm-project/vllm)** (`479741e5b4`, 2026-12-11). — 主流推理框架中 DSA Indexer、Radix Top-$k$、DCP 分布式索引归并与稀疏 MLA 后端的生产集成参考。
