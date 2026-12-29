---
title: "DeepSeek MTP 与 DSpark 投机解码对比：链式自回归与块扩散机制"
subtitle: "分析串行起草瓶颈、顺序链式 MTP、DFlash 单步块扩散、DSpark 半自回归修正与置信度动态验证调度"
date: "2026-12-10"
updated: "2026-12-29"
category: "inference"
keywords: ["投机解码", "MTP", "Block Diffusion", "DSpark", "SGLang"]
summary: "常规投机解码与 DeepSeek MTP 仍按 token 串行起草，草稿延迟随草稿长度线性增长。本文结合 DeepSeek-V3、DFlash、DSpark 论文及 SGLang/vLLM 主干源码，对比顺序链式 MTP、单步块扩散并行起草、半自回归顺序修正与前缀存活概率动态验证调度。"
featured: false
---

在自回归解码阶段，大语言模型每生成一个 token，都要把全部模型权重从 HBM 搬运到片上计算单元。在中小并发下，这一过程受显存带宽限制，Tensor Core 大量闲置。**投机解码（Speculative Decoding）**用低成本草稿机制提前提出 $K$ 个候选 token，再让目标大模型在一次前向传播中并行验证这 $K + 1$ 个位置。在几乎不变的权重访存代价下，单步前向即可产出多个 token。

不同投机路线在草稿生成方式、模块挂载方式与验证窗口调度上差异明显。**DeepSeek MTP（Multi-Token Prediction）**把顺序预测模块直接内置在目标模型中，沿因果链逐位起草。**DFlash** 采用离散掩码**块扩散（Block Diffusion）**，将目标模型的多层隐藏态作为上下文 KV 注入轻量草稿模型，在单次前向中并行生成整块草稿。**DSpark** 在 DFlash 并行主干之上补齐轻量顺序修正头，并结合置信度头与实测硬件吞吐曲线动态调度验证长度。

本文对照 DeepSeek-V3、DFlash 与 DSpark 的公开论文，并核验上游 [`sgl-project/sglang`](https://github.com/sgl-project/sglang) 提交 `371db3c` 与 [`vllm-project/vllm`](https://github.com/vllm-project/vllm) 提交 `a1c1b8a` 的主干源码（均核验于 2026-12-10）。下文分析两条技术路线的原理差异、数学边界与生产部署权衡。

## 1. 投机解码的无损数学基础与串行起草瓶颈

### 1.1 拒绝采样如何保证输出分布严格无损

设当前前缀为 $x_{<t}$。目标模型的条件概率分布记为 $p(\cdot \mid x_{<t})$，草稿机制给出的分布记为 $q(\cdot \mid x_{<t})$。草稿阶段提出 $K$ 个候选 token $\hat{y}_1, \dots, \hat{y}_K$ 后，目标模型在一次前向传播中并行算出全部 $K + 1$ 个位置的真实分布 $p_1, \dots, p_{K+1}$。

按照 Leviathan 等人与 Chen 等人提出的**投机拒绝采样**规则，验证器从 $j = 1$ 到 $K$ 顺序检查每个草稿 token $\hat{y}_j$：

1. 抽取随机数 $u_j \sim \mathcal{U}(0, 1)$。若满足以下概率比条件，验证器接受 $\hat{y}_j$ 并继续检查位置 $j + 1$：
   $$
   u_j \le \min\!\left(1,\; \frac{p_j(\hat{y}_j)}{q_j(\hat{y}_j)}\right)
   $$
2. 若在位置 $j$ 发生首次拒绝，验证器丢弃 $\hat{y}_j, \dots, \hat{y}_K$，从归一化残差分布中重采样修正 token $y_j$ 并结束本轮：
   $$
   p'_j(x) = \frac{\max\!\left(0,\; p_j(x) - q_j(x)\right)}{\sum_{v \in \mathcal{V}} \max\!\left(0,\; p_j(v) - q_j(v)\right)}
   $$
3. 若全部 $K$ 个草稿均被接受，目标模型已经算出第 $K + 1$ 个位置的分布 $p_{K+1}$。验证器直接从中采样一个额外奖励位 Bonus Token $y_{K+1} \sim p_{K+1}$。

该规则保证每个输出位置的边际概率严格等于目标模型分布 $p_j(x)$，不损失生成质量。设草稿在第 $i$ 个位置上的条件接受概率为 $\alpha_i$，单轮验证的期望产出 token 数为：

$$
\mathbb{E}[N_{\text{out}}] = 1 + \sum_{j=1}^{K} \prod_{i=1}^{j} \alpha_i
$$

当各位置接受率近似为常数 $\alpha$ 时，上式简化为几何级数 $\frac{1 - \alpha^{K+1}}{1 - \alpha}$。

### 1.2 串行起草延迟为何限制加速上限

投机解码的单步端到端耗时由草稿生成和目标验证两部分构成：

$$
T_{\text{step}}(K) = T_{\text{draft}}(K) + T_{\text{verify}}(K + 1)
$$

在 Memory-Bound 区间内，目标验证一次并行前向可同时处理 $K + 1$ 个 token，因此 $T_{\text{verify}}(K + 1)$ 在小 $K$ 范围内增长平缓。但传统投机方法在起草阶段仍采用**自回归串行解码**，包括独立小模型、EAGLE 系列以及多步展开的 MTP。每预测一个候选 token，草稿模型都要执行一次独立前向，导致 $T_{\text{draft}}(K) \approx K \cdot t_{\text{draft}}$ 随草稿长度 $K$ 线性放大。

当系统拉长草稿窗口到 $K = 7$ 或 $K = 15$ 以追求更高单步产出时，串行起草会触发连续多次小算子 Kernel Launch 与草稿权重读取。新增的起草延迟会迅速抵消并行验证带来的加速收益。消除这一串行起草瓶颈，是块扩散投机路线的核心动机。

## 2. DeepSeek MTP：内置顺序链式多 token 预测

### 2.1 与 Meta 原始 MTP、Medusa 和 EAGLE 的路线分化

在 DeepSeek-V3 之前，多 token 预测与特征级投机已经形成三条主要分支。

**Meta 原始 MTP**（Gloeckle et al., 2024）在共享 Transformer 主干之上挂载 $n$ 个彼此独立的并行输出头，同时预测 $t_{i+1}, \dots, t_{i+n}$。它在预训练阶段提供更密集的监督信号。由于各预测头之间缺少因果串联，并行预测长程后缀时容易丢失 token 间依赖。

**Medusa**（Cai et al., 2024）在冻结的目标模型顶层隐藏态上外接多个独立 MLP 预测头。推理时，引擎通过 Tree Attention 同时验证多个候选组合，弥补独立预测头之间的联合分布失配。

**EAGLE 与 EAGLE-3**（Li et al., 2024, 2025）将自回归起草前移到特征层，把目标模型的隐藏态与前移一位的 token 嵌入共同输入单层轻量草稿模型。推理时，引擎连续运行同一个草稿模型 $K$ 步，并共享同一份草稿 KV Cache。这种设计降低了单步成本，但起草过程仍属于 $\mathcal{O}(K)$ 串行执行。

### 2.2 DeepSeek-V3 顺序链式结构与数学定义

DeepSeek-V3 在预训练阶段引入**顺序链式 MTP（Sequential Multi-Token Prediction）**，在每个预测深度 $k \in \{1, \dots, D\}$ 上保留完整因果链。主干模型与全部 MTP 模块共享词嵌入矩阵 $\operatorname{Emb}(\cdot)$ 与输出投影头 $\operatorname{OutHead}(\cdot)$。每个 MTP 模块 $k$ 仅包含两层 `RMSNorm`、一个线性投影矩阵 $M_k \in \mathbb{R}^{d \times 2d}$ 以及单层 Transformer Block $\operatorname{TRM}_k$。

对于长度为 $T$ 的输入序列与第 $i$ 个位置，第 $k$ 个 MTP 模块先取上一深度输出的隐藏态 $\mathbf{h}_i^{k-1}$。当 $k = 1$ 时，$\mathbf{h}_i^0$ 即主干模型末层输出。模块将 $\mathbf{h}_i^{k-1}$ 与第 $i + k$ 个 token 的嵌入分别做归一化后拼接，再投影回隐藏维度 $d$：

$$
\mathbf{h'}_i^k = M_k \left[\operatorname{RMSNorm}(\mathbf{h}_i^{k-1}) \; ; \; \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k}))\right]
$$

随后，模块将切片序列 $\mathbf{h'}_{1:T-k}^k$ 送入该深度的单层 Transformer Block，再经共享输出头计算第 $i + k + 1$ 位置的词表概率分布：

$$
\mathbf{h}_{1:T-k}^k = \operatorname{TRM}_k\!\left(\mathbf{h'}_{1:T-k}^k\right), \qquad P_{i+k+1}^k = \operatorname{OutHead}(\mathbf{h}_i^k)
$$

训练期对每个深度 $k$ 计算交叉熵损失 $\mathcal{L}_{\text{MTP}}^k$，再按权重 $\lambda$ 汇总为附加训练目标。由于序列末尾包含结束符，有效标签位置覆盖 $2 + k$ 到 $T + 1$：

$$
\mathcal{L}_{\text{MTP}}^k = -\frac{1}{T}\sum_{i=2+k}^{T+1} \log P_i^k[t_i], \qquad \mathcal{L}_{\text{MTP}} = \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}_{\text{MTP}}^k
$$

这种链式拼接将主干上下文表征与前一步 token 嵌入逐级传入下一深度。它既在预训练期迫使主干网络提前规划后续语义，又避免了独立多头预测导致的局部模式割裂。

### 2.3 推理侧自投机用法、多步展开与 PD 分离代价

在推理阶段，如果关闭投机加速，服务引擎可直接移除 MTP 模块，仅加载主干权重。启用投机解码时，MTP 模块不依赖外部草稿模型，也无需单独维护异构 Draft Checkpoint，因为它已在完整预训练语料上与主干联合优化。DeepSeek-V3 技术报告披露，在 $D = 1$ 的生产配置下，MTP 模块预测第 2 个 token 的接受率为 85%–90%，端到端生成吞吐 TPS 提升约 1.8 倍。

当需要向后投机 $K > 1$ 步时，工程实现有两种常见路径，但都绕不开串行约束。

#### 多模块级联（$D = K$ 个独立 MTP 模块）

每个 MTP 模块各自维护独立的权重与 KV Cache。Prefill 阶段必须先跑完主干得到 $\mathbf{h}^0$，再依次串行执行模块 $1 \to \cdots \to K$ 的 Prefill。随着 $K$ 增大，系统调度开销与 KV 显存碎片随之攀升。这也是 DeepSeek-V3 生产版本仅保留 $D = 1$ 个 MTP 模块的主要原因。

#### 单模块自回归展开（复用 MTP-1 迭代 $K$ 步）

在 SGLang 与 vLLM 等推理引擎中，常见做法是只加载 1 个 MTP 层。SGLang 通过 `NEXTN` 别名将该模式路由至 `EAGLE` Worker。执行时，引擎把前一步草稿输出的特征与采样 token 喂回同一层，循环迭代 $K$ 次。该做法只占 1 份草稿 KV Cache，但起草阶段仍需串行执行 $K$ 次前向，延迟依然按 $\mathcal{O}(K)$ 增长。

在 **Prefill-Decode（PD）分离**架构中，MTP 还会增加跨节点状态交接开销。如果把 MTP Prefill 放在 P 节点执行，P 节点必须额外挂载 `OutHead` 采样出首 token 来构造 $\operatorname{Emb}(t_{i+1})$，再把主干 KV、MTP KV 与首个草稿一起传给 D 节点。如果推迟到 D 节点再算 MTP Prefill，P 节点就必须把整段序列的主干末层隐藏态全量跨机发给 D 节点，显著抬高网络带宽开销。

## 3. 为什么 DFlash 与 DSpark 被称为「扩散模型的投机」

展开对比之前，先区分两个容易混用的概念。**DFlash**（Chen et al., 2026）在论文中正式定义了基于 **Block Diffusion** 的投机解码。**DSpark**（Cheng et al., 2026）继承 DFlash 的并行块扩散主干，并在其上叠加半自回归顺序修正头与置信度动态验证调度。两者常被统称为「基于扩散思想的投机」，是因为草稿阶段采用了离散掩码扩散的并行去噪方式。

![DeepSeek MTP 链式串行起草与 DFlash/DSpark 块扩散半自回归起草架构对照](./assets/mtp-vs-block-diffusion-drafting.svg)

### 3.1 目标特征 KV 注入与单步块扩散并行起草（DFlash）

图像生成中的连续扩散模型通常需要数十步迭代去噪。如果将其直接搬到文本投机解码上，速度反而慢于自回归。DFlash 借鉴**离散掩码块扩散**，将起草压缩到**单次前向传播**内完成，依赖两项核心设计。

#### 被动上下文 KV 注入（Target Context KV Injection）

DFlash 使用独立且轻量的草稿网络，例如 5 层 Transformer。草稿网络不把历史上下文 token 重新过一遍前向，而是从冻结的目标模型中均匀抽取若干层的隐藏态。系统将这些隐藏态拼接，经线性投影与 `RMSNorm` 映射到草稿隐空间，直接作为被动 Key 与 Value $K_{\text{ctx}}, V_{\text{ctx}}$ 注入草稿网络的每一层。历史上下文只充当 KV，不进入 Query 矩阵，大幅削减草稿侧注意力计算量。

#### 锚点与 `[MASK]` 块双向并行去噪

设块大小为 $B$，包含 1 个锚点与 $\gamma = B - 1$ 个待测草稿位。草稿输入由上一轮目标模型验证产出的干净 **Anchor Token** 与紧随其后的 $\gamma$ 个 `[MASK]` 占位符拼成。在草稿网络内部，这 $B$ 个位置执行**非因果双向注意力**，同时交叉关注已注入的目标上下文 $K_{\text{ctx}}, V_{\text{ctx}}$。草稿模型只需执行一次前向传播，即可同步输出整块 $\gamma$ 个位置的隐藏表征 $\mathbf{H}_{1:\gamma}$ 与候选 token。

DFlash 被称为「扩散模型的投机」，并非因为它在推理时执行多步高斯加噪或去噪。它移除了块内自回归因果掩码，从全 `[MASK]` 占位块出发，借助双向注意力一次并行还原出整块候选 token。草稿前向次数由此从 $\mathcal{O}(K)$ 降为 $\mathcal{O}(1)$。块长放大至 8 或 16 时，起草延迟几乎不随长度增长。DFlash 论文报告，在多种目标模型与评测任务上可获得超过 6 倍的无损加速，较自回归草稿基线 EAGLE-3 最高提升 2.5 倍。

### 3.2 纯并行块扩散的结构性短板：条件独立假设与后缀衰减

纯并行块扩散消除了起草阶段的串行延迟，但引入了新的分布误差。当草稿模型在单次前向中独立预测 $\gamma$ 个掩码位置时，它隐式假设块内各草稿 token 在给定历史 $x$ 下条件独立：

$$
q(y_1, y_2, \dots, y_\gamma \mid x) = \prod_{j=1}^{\gamma} q_j(y_j \mid x)
$$

自然语言和代码存在大量局部多峰分支。例如某段前缀之后既可以接 `in order to`，也可以接 `so that`。如果位置 1 采样到了 `in`，位置 2 在看不到 `in` 的情况下独立采样到了 `that`，拼出的 `in that` 就会被目标模型拒绝。随着块内偏移 $j$ 增大，条件独立带来的**多峰碰撞**不断累积，导致后半段草稿接受率急剧下滑。DSpark 论文将这一现象命名为**后缀衰减（Suffix Decay）**。

## 4. DSpark 的半自回归演进与置信度动态验证调度

纯并行块扩散面临两个现实瓶颈。第一是上述条件独立引发的后缀衰减。第二是在高并发在线服务中，对所有请求统一验证固定长块，会把 GPU 验证算力浪费在极易被拒绝的尾部槽位上。DSpark（Cheng et al., 2026）分别在模型结构与验证调度层面解决这两个问题。

### 4.1 半自回归结构：用极轻量顺序头修复块内依赖

退回完整 Transformer 层的逐位自回归，会让起草延迟回到 $\mathcal{O}(K)$。放弃块内依赖建模，则会保留后缀衰减并压低有效接受长度。DSpark 选择了折中的**半自回归（Semi-Autoregressive）**结构，将起草拆为两步。

#### 并行主干提取块特征（$\mathcal{O}(1)$ Pass）

草稿模型沿用 DFlash 的目标特征 KV 注入与非因果块扩散主干，单次前向即可产出全部 $\gamma$ 个候选位置的上下文表征 $\mathbf{H}_{1:\gamma}$。

#### 轻量顺序修正头（Lightweight Sequential Module）

在主干输出之上，DSpark 串联一个计算开销极小的顺序模块，包括低秩 Markov Logit 修正头、门控顺序层或紧凑 RNN 头。上游 SGLang 的 `dspark_config.py` 已支持 `vanilla`、`gated`、`rnn` 与 `rnn_hidden` 四种类型及 `--markov-rank` 配置。该模块从左到右扫描 $j = 1, \dots, \gamma$，把已采样的前序草稿 token $\hat{y}_{<j}$ 融合进当前步表征 $\mathbf{H}_j$，生成修正后的条件分布 $q(\hat{y}_j \mid \mathbf{H}_j, \hat{y}_{<j})$。

重计算的多层 Transformer 注意力与 KV 读取只执行 1 次，顺序扫描只运行在极窄的修正头上。这一设计几乎不增加端到端延迟，却能把块内局部语法和词组搭配约束在同一分支上，从而提高后半段草稿的接受率。

### 4.2 置信度头与负载感知动态验证预算（Confidence-Scheduled Verification）

即使草稿质量提升，不同请求在不同生成位置上的可预测性仍存在明显差异。模板化代码或重复句式的后 6 个 token 几乎必中，而开放式推理或逻辑转折点在第 2 个 token 就可能分叉。在高并发下强行采用静态固定验证长度，会引发严重的**验证浪费**。

![固定验证长度与 DSpark 置信度全局 Top-Budget 动态裁剪及 Roofline 吞吐权衡示意图](./assets/dspark-confidence-dynamic-budgeting.svg)

DSpark 在草稿模型中额外引入轻量的 **Confidence Head**，为批次内每条请求 $r \in \{1, \dots, R\}$ 与每个草稿偏移 $i \in \{1, \dots, \gamma\}$ 直接估计条件接受概率 $c_{r,i} \in [0, 1]$。工程部署时还可叠加逐位置温度缩放 STS 校准概率偏差。由此定义位置 $j$ 的**累积前缀存活概率**：

$$
a_{r,j} = \prod_{i=1}^{j} c_{r,i}
$$

它表示前 $j - 1$ 个草稿全部通过验证，且第 $j$ 个草稿也被接受的联合概率。若调度器本步为请求 $r$ 验证前 $l_r \in \{0, \dots, \gamma\}$ 个草稿 token，则加上锚点后共向目标模型提交 $l_r + 1$ 个位置，该请求的期望有效产出为：

$$
\mathbb{E}[\text{accepted}_r(l_r)] = 1 + \sum_{j=1}^{l_r} a_{r,j}
$$

接着，DSpark 引入绑定具体硬件和部署拓扑的实测吞吐曲线 **$\operatorname{SPS}(N_{\text{verify}})$（Steps Per Second）**，刻画目标模型单步验证 $N_{\text{verify}} = R + B$ 个 token 时的步频。其中 $B = \sum_{r=1}^{R} l_r$ 是全批次额外草稿验证总预算。调度器每一步求解以下期望系统吞吐最大化问题：

$$
\max_{B} \; \operatorname{SPS}(R + B) \cdot \sum_{r=1}^{R} \left(1 + \sum_{j=1}^{l_r(B)} a_{r,j}\right)
$$

因为 $c_{r,i} \in [0, 1]$，每条请求内部的存活概率序列 $a_{r,1} \ge a_{r,2} \ge \cdots \ge a_{r,\gamma}$ 必然**单调不增**。给定任意总预算 $B$，调度器只需将全批次所有 $(r, j)$ 槽位按 $a_{r,j}$ 降序排列并截取前 $B$ 个。选出的槽位在每条请求内必然构成一段合法的连续前缀 $1, \dots, l_r(B)$，并严格达到当前预算 $B$ 下的最大期望接受总量。

> [!IMPORTANT] Roofline 视角下的双区间自适应行为
> 在低并发的 Memory-Bound 区间，目标模型权重搬运占主导，增加验证 token 数几乎不拉低 $\operatorname{SPS}(R + B)$。优化器会自动分配宽松预算 $B$，保留较长验证窗口以最大化单用户生成速度 TPS。
>
> 在高并发的 Compute-Bound 区间，批次总验证 token 越过 Roofline 算力拐点后，GEMM 与 Attention 算力饱和，$\operatorname{SPS}(R + B)$ 随 $B$ 陡峭下降。静态长窗口验证会把大量 FLOPs 耗在存活率低于 0.2 的尾部槽位上，造成系统总吞吐塌缩。DSpark 则自动收紧预算 $B$，先剪除高熵请求的低存活尾部，把算力留给高确定性请求，守住高并发下的吞吐与延迟帕累托前沿。

DSpark 论文披露，将该机制部署到 DeepSeek-V4 线上真实流量服务后，在同等系统总吞吐下，相比成熟的 MTP-1 生产基线可将单用户生成速度提升 **60%–85%**。在严格交互延迟约束下，它还拓宽了此前静态投机无法覆盖的高并发吞吐区间。

## 5. 三维度系统对照与上游推理引擎工程落点

### 5.1 核心机制三维对照表

下表从草稿生成方式、模型与显存管理、验证调度边界三个维度，对照 DeepSeek MTP、EAGLE-3、DFlash 与 DSpark 的核心差异：

| 对比维度 | DeepSeek MTP | EAGLE-3 | DFlash | DSpark |
| :--- | :--- | :--- | :--- | :--- |
| **草稿生成方式** | 内置顺序链式自回归（单步或多步串行展开） | 特征层自回归（单模型循环 $K$ 步串行起草） | 非因果块扩散，单次前向并行输出整块 | **半自回归**：块扩散并行主干 + 轻量顺序修正头 |
| **起草前向复杂度** | $\mathcal{O}(K)$ 串行 | $\mathcal{O}(K)$ 串行 | $\mathcal{O}(1)$ 并行 | $\mathcal{O}(1)$ 主干 + 极轻量顺序头扫描 |
| **块内依赖建模** | 完整因果链，无后缀独立误差 | 完整因果链 | 条件独立假设，存在明显后缀衰减 | 顺序修正头补齐局部依赖，缓解后缀衰减 |
| **权重与 KV 管理** | 与主干联合训练发布，零外部模型，共享 Emb/OutHead | 独立单层草稿权重，维护 1 份草稿 KV Cache | 独立轻量草稿权重（如 5 层），依赖多层目标隐藏态 KV 注入 | 独立轻量草稿 + 顺序修正头 + Confidence Head，需目标 KV 注入 |
| **验证窗口调度** | 固定静态长度（如 MTP-1 固定验证 1 个草稿） | 通常固定深度或静态树拓扑 | 固定块长 $B$ 并行验证 | **Confidence-Scheduled Ragged Verify**，联合 SPS 曲线按请求动态裁剪 |
| **高并发算力表现** | MTP-1 额外验证负载小且稳健，但单请求上限受限 | 长链或大树在高并发 Compute-Bound 易浪费验证算力 | 固定长块在高并发下验证浪费明显 | 自动收缩低存活后缀，兼顾低并发单流速度与高并发吞吐 |

### 5.2 SGLang 与 vLLM 上游主干工程实现核验

截至 **2026-12-10**，两大主流开源推理引擎均已将 MTP、DFlash 与 DSpark 纳入原生投机解码执行栈。

#### SGLang（`sgl-project/sglang` 主干 `371db3c`）

在算法抽象层，`python/sglang/srt/speculative/spec_info.py` 的 `SpeculativeAlgorithm` 枚举同时内置 `EAGLE`、`EAGLE3`、`FROZEN_KV_MTP`、`DFLASH` 与 `DSPARK`。其中 `NEXTN` 作为保留别名路由至 `EAGLE`，用于承载 DeepSeek MTP。`is_dflash_family()` 将 `DFLASH` 与 `DSPARK` 归为同一家族，共同开启整块验证 `uses_block_verify()`、请求级变长验证 `supports_ragged_verify()` 以及 `supports_decode_radix_cache()`。因此在 PD 分离的 Decode 节点上，DSpark 可与 SGLang 的基数树前缀缓存协同工作，前缀树结构与路径锁机制见 [SGLang RadixAttention 与 Radix KV Cache 原理与实现](/post/sglang-radix-kv-cache)。

完整的 DSpark 调度组件位于 `dspark_components/` 目录。`dspark_kv_inject.py` 中的 `TargetHiddenKvInjector` 负责把 Prefill 与 Decode 阶段的目标隐藏态写入草稿池。它支持与目标共享物理槽位 ID，也支持独立虚拟 ID 或滑窗环形缓冲区。`dspark_schedule.py` 中的 `compute_sort_survival` 基于 `torch.cumprod`，与 `ScheduleVerifyLensTopk` 共同在设备端完成存活概率累乘、`survival_eps` 阈值过滤与全局 Top-Budget 截断，并提供 Triton GPU Kernel、NPU Kernel 与 CPU 精确参考实现。

`dspark_sps.py` 与 `dspark_planner.py` 提供 `SpsCostTable` 以及按 `(bs, total_tokens)` 拆解的 `SpsAdditiveCostTable` 查表模型，并处理两项关键细节。第一，引擎通过 `--speculative-dspark-confidence-sts-path` 加载逐位置温度缩放表校准置信度。第二，在紧凑 CUDA Graph 捕获模式 `RaggedVerifyMode.COMPACT` 下，`plans_verify_budget()` 会检查裁剪后的批次总 token 是否仍落在与全块相同的 CUDA Graph 档位 `_compact_graph_tier`。例如单请求 `bs=1` 时，裁短预算仍会回放同一个 Graph 档位，只是把真实草稿换成了无效 Padding，调度器因此直接跳过裁剪并执行全块验证。

#### vLLM（`vllm-project/vllm` 主干 `a1c1b8a`）

`vllm/config/speculative.py` 中的 `SpeculativeMethod` 同样原生区分了 `MTPModelTypes`、`DFlashModelTypes`（`dflash`）与 `DSparkModelTypes`（`dspark`）。其中 `MTPModelTypes` 已覆盖 `deepseek_mtp`、`qwen3_next_mtp`、`gemma4_mtp`、`glm5_next_mtp` 等近 30 种原生 MTP 架构。

模型执行层已经为 DeepSeek-V4、Qwen3 与 Gemma 4 提供对应的 `dspark` 与 `dflash` 专用执行路径，包括 `vllm/models/deepseek_v4/nvidia/dspark.py`、`vllm/model_executor/models/qwen3_dspark.py` 与 `vllm/model_executor/models/gemma4_dspark.py`。同时，它也配套支持面向非因果块扩散注意力的专用稀疏 MLA 算子。

### 5.3 生产部署选型建议

| 业务与硬件场景 | 推荐路线 | 工程决策依据 |
| :--- | :--- | :--- |
| **低并发交互、代码补全、追求低 TPOT / 高单用户 TPS** | **DSpark**（次选 DFlash） | 单步块扩散消除 $\mathcal{O}(K)$ 起草延迟，半自回归修正头拉长有效接受长度。在 Memory-Bound 区间调度器自动放开验证窗口，单流提速幅度最大 |
| **中高并发、显存紧张、追求低运维成本与零额外训练** | **DeepSeek MTP（MTP-1）** | 随目标模型原生发布，无需训练或维护独立草稿权重与 KV 注入链路。固定验证 1 个草稿 token 对高并发算力扰动最小，适合作为稳健基线 |
| **高并发大 Batch + 严格交互延迟（SLA）约束** | **DSpark** | 静态长块投机在此区间易触发验证浪费和吞吐塌缩。DSpark 借助 Confidence Head、SPS 曲线与 Ragged Verify 动态剪尾，兼顾交互速度与集群总吞吐 |

## 6. 最小可验证参考实现：无损拒绝采样与动态预算调度

下面的 `dspark_budget_sim.py` 仅使用 Python 标准库，实现两部分核心机制并内置不变量自检：

1. `speculative_verify_step` 实现无损投机拒绝采样验证，严格按 $\min(1, p/q)$ 与残差重采样执行，并通过解析校验确认单步输出分布与目标分布 $p$ 恒等（误差 $< 10^{-12}$）。
2. `optimize_batch_budget` 对比固定窗口验证与 DSpark 全局 Top-Budget 动态裁剪，对齐 SGLang `dspark_schedule.py` 与 `dspark_planner.py` 的核心逻辑，并在低并发（Memory-Bound）与高并发（Compute-Bound）两种负载下评测有效系统吞吐。

```python title="dspark_budget_sim.py"
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


def speculative_verify_step(
    target_probs: Sequence[Sequence[float]],
    draft_probs: Sequence[Sequence[float]],
    draft_tokens: Sequence[int],
    rng: random.Random,
) -> list[int]:
    """无损投机解码拒绝采样验证。

    Args:
        target_probs: 长度为 K + 1 的目标模型分布列表 [p_1, ..., p_{K+1}]。
        draft_probs: 长度为 K 的草稿分布列表 [q_1, ..., q_K]。
        draft_tokens: 长度为 K 的草稿 token 索引列表。
        rng: 随机数生成器。

    Returns:
        本轮最终输出 token 列表，长度范围为 [1, K + 1]。
    """
    k = len(draft_tokens)
    assert len(draft_probs) == k and len(target_probs) == k + 1

    accepted: list[int] = []
    for j in range(k):
        tok = draft_tokens[j]
        p_j = target_probs[j]
        q_j = draft_probs[j]
        q_tok = max(q_j[tok], 1e-12)
        accept_prob = min(1.0, p_j[tok] / q_tok)

        if rng.random() <= accept_prob:
            accepted.append(tok)
            continue

        # 首次拒绝：从归一化残差分布 norm(max(0, p_j - q_j)) 重采样
        residual = [max(0.0, p - q) for p, q in zip(p_j, q_j)]
        z = sum(residual)
        if z <= 0.0:
            # 数值退化保护（理论上仅在 p_j == q_j 时出现，此时不会进入拒绝分支）
            probs = p_j
        else:
            probs = [r / z for r in residual]
        resampled = _sample_categorical(probs, rng)
        accepted.append(resampled)
        return accepted

    # 全部 K 个草稿通过，采样第 K + 1 个奖励 token
    bonus = _sample_categorical(target_probs[k], rng)
    accepted.append(bonus)
    return accepted


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for idx, prob in enumerate(probs):
        acc += prob
        if r <= acc:
            return idx
    return len(probs) - 1


def analytical_marginal_after_rejection(
    p: Sequence[float], q: Sequence[float]
) -> list[float]:
    """解析计算单步投机拒绝采样的输出边际分布，用于验证严格无损性。"""
    residual = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
    reject_mass = sum(residual)  # 等于 1 - sum_x min(p(x), q(x))
    out: list[float] = []
    for pi, qi, ri in zip(p, q, residual):
        direct_accept = qi * min(1.0, pi / max(qi, 1e-12))
        via_resample = reject_mass * (ri / reject_mass) if reject_mass > 0.0 else 0.0
        out.append(direct_accept + via_resample)
    return out


def compute_prefix_survival(confidences: Sequence[Sequence[float]]) -> list[list[float]]:
    """计算每条请求逐位置累积前缀存活概率 a_{r,j} = prod_{i<=j} c_{r,i}。"""
    survival: list[list[float]] = []
    for row in confidences:
        prod = 1.0
        s_row: list[float] = []
        for c in row:
            assert 0.0 <= c <= 1.0, f"Invalid confidence: {c}"
            prod *= c
            s_row.append(prod)
        survival.append(s_row)
    return survival


def schedule_ragged_verify_lens(
    survival_probs: Sequence[Sequence[float]],
    budget: int,
    survival_eps: float = 0.0,
) -> list[int]:
    """全局按前缀存活概率降序截取前 budget 个槽位，得到每条请求的合法连续前缀长度。"""
    num_reqs = len(survival_probs)
    lens = [0] * num_reqs
    if budget <= 0 or num_reqs == 0:
        return lens

    candidates: list[tuple[float, int, int]] = []
    for r, row in enumerate(survival_probs):
        for j, prob in enumerate(row):
            if prob >= survival_eps:
                candidates.append((prob, r, j))

    # 存活概率降序，平局按位置优先再按请求索引保证确定性且不破坏同请求前缀顺序
    candidates.sort(key=lambda item: (-item[0], item[2], item[1]))
    for _prob, r, _j in candidates[:budget]:
        lens[r] += 1
    return lens


@dataclass(frozen=True)
class RooflineSpsModel:
    """简化 Roofline 硬件步频模型（Steps Per Second vs total_verify_tokens）。

    在 knee_tokens 以下受显存带宽主导，单步时间增长极慢；
    超过 knee_tokens 后进入算力受限区间，单步时间随验证 token 数线性攀升。
    """

    base_step_ms: float = 12.0
    knee_tokens: int = 32
    mem_slope_ms_per_tok: float = 0.04
    compute_slope_ms_per_tok: float = 0.45

    def sps(self, total_verify_tokens: int) -> float:
        mem_part = min(total_verify_tokens, self.knee_tokens) * self.mem_slope_ms_per_tok
        comp_part = max(0, total_verify_tokens - self.knee_tokens) * self.compute_slope_ms_per_tok
        step_sec = (self.base_step_ms + mem_part + comp_part) / 1000.0
        return 1.0 / step_sec


def evaluate_plan(
    survival_probs: Sequence[Sequence[float]],
    verify_lens: Sequence[int],
    hw: RooflineSpsModel,
) -> tuple[float, float]:
    """返回 (期望有效总吞吐 TPS, 平均单请求接受长度)。"""
    num_reqs = len(survival_probs)
    total_verify_tokens = sum(l + 1 for l in verify_lens)
    expected_tokens = sum(
        1.0 + sum(survival_probs[r][: verify_lens[r]]) for r in range(num_reqs)
    )
    tps = hw.sps(total_verify_tokens) * expected_tokens
    return tps, expected_tokens / num_reqs


def optimize_batch_budget(
    confidences: Sequence[Sequence[float]],
    hw: RooflineSpsModel,
    survival_eps: float = 0.01,
) -> tuple[int, list[int], float]:
    """联合硬件 SPS 曲线搜索最优批次草稿验证预算 B。"""
    survival = compute_prefix_survival(confidences)
    max_budget = sum(len(row) for row in survival)

    best_budget = 0
    best_lens = [0] * len(survival)
    best_tps = -1.0

    for budget in range(max_budget + 1):
        lens = schedule_ragged_verify_lens(survival, budget, survival_eps=survival_eps)
        tps, _ = evaluate_plan(survival, lens, hw)
        if tps > best_tps:
            best_tps = tps
            best_budget = budget
            best_lens = lens

    return best_budget, best_lens, best_tps


def _run_self_checks() -> None:
    # 1. 验证投机拒绝采样的解析无损不变量
    p = [0.55, 0.25, 0.15, 0.05]
    q = [0.30, 0.45, 0.15, 0.10]
    marginal = analytical_marginal_after_rejection(p, q)
    for pi, mi in zip(p, marginal):
        assert math.isclose(pi, mi, abs_tol=1e-12), f"Lossless check failed: {pi} vs {mi}"

    rng = random.Random(42)
    out = speculative_verify_step([p, p, p], [q, q], [0, 1], rng)
    assert 1 <= len(out) <= 3

    hw = RooflineSpsModel()

    # 2. 低并发（Memory-Bound，Batch=2）：放宽窗口，充分利用剩余带宽
    low_batch_conf = [
        [0.97, 0.96, 0.95, 0.92, 0.91, 0.88],
        [0.92, 0.83, 0.71, 0.52, 0.39, 0.36],
    ]
    low_survival = compute_prefix_survival(low_batch_conf)
    low_b, low_lens, low_dspark_tps = optimize_batch_budget(low_batch_conf, hw)
    low_static_tps, _ = evaluate_plan(low_survival, [6, 6], hw)
    assert sum(low_lens) == low_b and low_dspark_tps >= low_static_tps

    # 3. 高并发（Compute-Bound，Batch=12 混合难易请求）：剪除低存活尾段，避免算力塌缩
    high_batch_conf = (
        [[0.97, 0.96, 0.95, 0.92, 0.91, 0.88]] * 4
        + [[0.92, 0.83, 0.71, 0.52, 0.39, 0.36]] * 4
        + [[0.61, 0.36, 0.36, 0.38, 0.33, 0.50]] * 4
    )
    high_survival = compute_prefix_survival(high_batch_conf)
    high_b, high_lens, high_dspark_tps = optimize_batch_budget(high_batch_conf, hw)
    high_static_tps, _ = evaluate_plan(high_survival, [6] * len(high_batch_conf), hw)
    high_mtp1_tps, _ = evaluate_plan(high_survival, [1] * len(high_batch_conf), hw)

    assert high_b < 6 * len(high_batch_conf), "High batch should prune tail slots"
    assert high_dspark_tps > high_static_tps, "DSpark must beat static long block at high batch"
    assert high_dspark_tps > high_mtp1_tps, "DSpark ragged budget should beat uniform MTP-1"

    print(
        f"[Low Batch=2]   Static(L=6)={low_static_tps:.1f} TPS | "
        f"DSpark(B={low_b}, lens={low_lens})={low_dspark_tps:.1f} TPS"
    )
    print(
        f"[High Batch=12] Static(L=6)={high_static_tps:.1f} TPS | "
        f"MTP-1(L=1)={high_mtp1_tps:.1f} TPS | "
        f"DSpark(B={high_b}, lens={high_lens})={high_dspark_tps:.1f} TPS"
    )


if __name__ == "__main__":
    _run_self_checks()
```

运行该脚本可观察到两类负载下的策略分化。在低并发（`Batch=2`）的 Memory-Bound 区间内，调度器保留绝大部分草稿槽位以冲高单步接受长度。当并发升至 `Batch=12` 并越过 Roofline 算力拐点后，静态 `L=6` 全量验证会因总验证 token 过多而明显拉低吞吐。DSpark 动态裁剪只保留高存活槽位，将算力集中投向易预测请求，同时胜出静态长块与均匀 MTP-1。

## 参考文献

1. Yaniv Leviathan, Matan Kalman, Yossi Matias. **[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)**. ICML 2023 / arXiv:2211.17192, 2023. — 奠定投机解码无损拒绝采样与期望加速比的数学框架。
2. Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper. **[Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)**. arXiv:2302.01318, 2023. — 同步提出无损投机采样算法并在大模型解码场景验证吞吐收益。
3. Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, Tri Dao. **[Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)**. ICML 2024 / arXiv:2401.10774, 2024. — 提出冻结主干外接独立解码头与树状注意力验证方案。
4. Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang. **[EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)**. ICML 2024 / arXiv:2401.15077, 2024; 以及 **[EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840)**. arXiv:2503.01840, 2025. — 提出特征层自回归起草与多层特征融合，代表串行草稿模型的强基线。
5. Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve. **[Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)**. ICML 2024 / arXiv:2404.19737, 2024. — Meta 原始独立并行多头 MTP 训练方法，用于对照 DeepSeek 顺序链式设计。
6. DeepSeek-AI et al. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — 提出保留因果链的顺序 MTP 模块、共享嵌入/输出头结构与推理侧自投机加速实测（85%–90% 接受率，约 1.8 倍 TPS 提升）。
7. Jian Chen, Yesheng Liang, Zhijian Liu. **[DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)**. arXiv:2602.06036, 2026. — 提出基于离散掩码块扩散与目标上下文 KV 注入的单步并行起草架构。
8. Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, et al. (Peking University & DeepSeek-AI). **[DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147)**. arXiv:2607.05147, 2026. — 提出块扩散主干加轻量顺序修正头的半自回归架构、前缀存活置信度头与负载感知验证调度。
9. SGLang Team. **[sgl-project/sglang — `speculative/` & `dspark_components/` Source (`371db3c`)](https://github.com/sgl-project/sglang/tree/371db3c1e15260ebc39ac9b74c71bf67fc28300d/python/sglang/srt/speculative)**. GitHub Repository, verified 2026-12-10. — 本文核验的 SGLang 上游主干基线，涵盖 `spec_info.py`、`dspark_components/` 与 Triton `dspark_schedule.py`。
10. vLLM Team. **[vllm-project/vllm — `speculative.py` & DSpark/DFlash/MTP Models (`a1c1b8a`)](https://github.com/vllm-project/vllm/blob/a1c1b8a0166baf6364a48a3df705a2cabd86bb70/vllm/config/speculative.py)**. GitHub Repository, verified 2026-12-10. — 本文核验的 vLLM 上游主干基线，涵盖 `MTPModelTypes`、`DFlashModelTypes` 与 `DSparkModelTypes` 支持矩阵。
