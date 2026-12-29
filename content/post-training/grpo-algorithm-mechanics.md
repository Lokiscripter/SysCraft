---
title: "GRPO 算法机制与工程实现：去 Critic advantage 估计与 k3 KL 约束"
subtitle: "组内相对 advantage 的统计性质、非对称裁剪边界、Schulman k3 KL 推导与原始目标偏差"
date: "2026-12-03"
updated: "2026-12-29"
category: "post-training"
keywords: ["GRPO", "PPO", "策略梯度", "KL 散度"]
summary: "GRPO 用同一 prompt 下的组内采样均值替代 PPO 的 Critic 网络，并将 KL 惩罚从 reward 侧移入损失函数。本文推导其目标函数、组内 advantage 的统计边界、非对称 clip 行为、Schulman k3 KL 的值与梯度差异，并给出 FP32 数值安全的 PyTorch 实现。"
featured: false
---

在大语言模型的强化学习后训练中，经典 RLHF-PPO 同时面对两类耦合瓶颈：**模型与优化器显存开销翻倍**，以及**稀疏终局 reward 下的价值估计偏差**。数学推理与代码生成等任务只在序列末尾提供结果反馈（Outcome Reward）。在这类任务里维护与 Actor 同量级的逐 token Critic 网络，不仅会显著推高显存与算力成本，早期状态 baseline 误差和 GAE 自举（bootstrapping）偏差还会干扰策略更新方向。

DeepSeekMath 提出的 **GRPO（Group Relative Policy Optimization）** 去掉了独立的 Critic 网络。算法对同一条 prompt 并行采样 $G$ 条轨迹，利用组内相对 reward 构造 baseline（基线），再把 KL 正则项从 reward 侧移入策略损失函数。本文围绕 GRPO 的算法机制、统计细节与单步张量实现展开推导。

## 1. 从 PPO 到 GRPO：去掉 Critic 省下什么

对照经典 RLHF-PPO 与原始 GRPO 的训练架构，可以看到两处结构改动。第一，组内归一化替代了 Value Model 与 GAE 路径。第二，冻结 Reference Model 的输出不再混入逐 token reward，而是直接进入 Actor Loss 侧参与 KL 正则化。

![PPO 与 GRPO 训练架构对比：去 Critic、组内归一化 advantage 与 Loss 侧 KL 约束](./assets/grpo-vs-ppo-architecture.svg)

工程讨论常把 GRPO 的显存收益概括为「省掉一半」。严格来说，这指的是**可训练模型的未分片静态显存**，不含前向激活、KV Cache、冻结模型以及权重同步峰值。以常见的 BF16 权重/梯度加 FP32 主权重和 Adam 一/二阶动量为例（若梯度保留 FP32 则为 $18N$ 字节），单个 $N$ 参数可训练模型的静态状态约 **$16N$ 字节**（$2N + 2N + 4N + 8N$）。冻结模型在 BF16 推理下仅占约 $2N$ 字节：

| 对比维度 | 典型 RLHF-PPO 配置 | 原始 GRPO 配置 |
| :--- | :--- | :--- |
| 可训练静态状态（未分片） | Actor + 同规模 Critic，约 $32N$ 字节 | 仅 Actor，约 $16N$ 字节 |
| advantage 与 baseline 构造 | 逐 token $V_\phi(q, o_{<t})$ 配合 GAE($\gamma, \lambda$) | 同一 prompt 下 $G$ 条采样的组内归一化 reward |
| KL 约束位置 | 混入逐 token reward $r_t = R_{\text{eos}}\mathbf{1}[t=T] - \beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$ 再做 GAE | 在最大化目标 $\mathcal{J}$ 中减 $\beta\widehat{D}_{\text{KL}}$（最小化 Loss $\mathcal{L}=-\mathcal{J}$ 中加 $+\beta\widehat{D}_{\text{KL}}$） |
| 主要计算权衡 | 通常每条 prompt 采 1 条轨迹，但需联合更新 Actor 与 Critic | 每条 prompt 采样 $G$ 条轨迹，长 CoT 下 rollout 生成耗时占比显著上升 |

去掉 Critic 省下了约一半可训练参数与优化器静态显存，同时省去了全部 Critic 前反向计算。若任务用规则校验器（Rule-based Verifier，如数学答案比对或代码单测）替代神经 Reward Model，还能再省去一份冻结模型显存。

作为交换，GRPO 在 rollout 阶段将单条 prompt 的采样量放大到 $G$ 条（常见 $G \in [8, 64]$）。当推理引擎（vLLM / SGLang）开启 Prefix Caching，且权重版本一致、prompt token 前缀完全相同并命中缓存时，同组 $G$ 条轨迹可以共享 prompt prefill 阶段的 KV Cache。分叉后的 $G$ 路 decode 仍需独立生成，跨权重版本也通常需要重做 prefill。该方案用可控的推理开销换取了训练显存下降与系统简化。

> [!IMPORTANT] KL 位置迁移的工程意义
> 标准 RLHF-PPO 与原始 DeepSeekMath GRPO **都会**同时使用概率比裁剪（clip）与相对参考策略 $\pi_{\text{ref}}$ 的 KL 约束，差异在于 KL 的注入位置。PPO 把逐 token 的有符号对数比惩罚混入 reward $r_t$ 再做 GAE，会改变 Value Model 需要拟合的累积 return 分布。GRPO 把 KL 移到 Loss 侧后，reward 只反映任务结果本身，避免了 KL 波动污染组内 advantage 归一化。

## 2. GRPO 目标函数与张量数据流

对从数据分布 $P(Q)$ 中采样的查询 $q$，GRPO 先由行为策略 $\pi_{\theta_{\text{old}}}$ 生成一组 $G$ 条轨迹 $\{o_1, \dots, o_G\}$，并最大化目标函数 $\mathcal{J}_{\text{GRPO}}(\theta)$（梯度下降时最小化 $\mathcal{L}_{\text{GRPO}}(\theta) = -\mathcal{J}_{\text{GRPO}}(\theta)$）：

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\left( r_{i,t}(\theta)\hat{A}_{i,t},\; \operatorname{clip}\big(r_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon\big)\hat{A}_{i,t} \right) - \beta \widehat{D}_{i,t} \right) \right]
$$

为避免 reward 与概率比符号冲突，全文固定以下记号：

- $R_i$ 表示第 $i$ 条轨迹的标量任务 reward。
- $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ 表示第 $i$ 条轨迹第 $t$ 个 token 的逐 token 重要性采样比。
- $\hat{A}_{i,t}$ 表示第 $i$ 条轨迹第 $t$ 个 token 的组内相对 advantage（Outcome 监督下整条序列共享 $\hat{A}_{i,t} = \hat{A}_i$）。
- $\varepsilon$ 表示信任域裁剪阈值（常见 $0.2$）。
- $\beta$ 表示 KL 正则系数。
- $\widehat{D}_{i,t}$ 表示当前策略 $\pi_\theta$ 相对参考策略 $\pi_{\text{ref}}$ 的逐 token Schulman k3 KL 样本估计值。

将上述目标映射到单步训练的张量计算图（batch size 为 $B$、组大小为 $G$、最大补全长度为 $T$），完整数据依赖如下：

![单步 GRPO 的张量数据流与目标函数计算图](./assets/grpo-objective-dataflow.svg)

实现该计算图时有两个边界需要注意。

第一是行为策略 `old_logprobs` 的口径对齐。多步更新所需的 $\log \pi_{\theta_{\text{old}}}$ 可以直接保存 rollout 引擎输出的采样 logprob，也可以在训练侧用旧权重对轨迹做一次前向重算。采用训练侧重算的前提是权重版本、采样温度以及 `top-p` / `top-k` 截断分布与 rollout 侧保持一致，且训推数值偏差受控。类似 veRL 等框架在异步或存在训推差异时，还会进一步区分 rollout logprobs、proximal old logprobs 与 current logprobs。

第二是掩码与归约粒度。训练器在 `[B, G, T]` 网格上逐 token 计算 $\mathcal{J}_{\text{clip}}$ 与 $\widehat{D}_{\text{KL}}(k_3)$，然后通过 `response_mask` 过滤掉 prompt 与 padding 位置。原始 GRPO 按单条回复长度 $\frac{1}{|o_i|}$ 做逐响应平均，DAPO 则改为全局有效 token 平均。

## 3. 组内相对 advantage：为什么不能直接用原始 reward，以及统计边界

### 3.1 Baseline 的作用与「含自身均值」的统计细节

如果直接把未中心化的原始 reward $R_i$ 代入 REINFORCE 策略梯度 $\nabla_\theta \mathcal{J}(\theta) = \mathbb{E}_{o \sim \pi_\theta}\big[R(q, o)\,\nabla_\theta \log \pi_\theta(o \mid q)\big]$，期望虽然无偏，但在大模型训练中会引发两个实际问题。第一，当同批样本 reward 全部为正（例如 Reward Model 输出落在 $[0.4, 0.9]$）时，每条未裁剪轨迹前面的系数都是正数，缺少对低质量样本施加负向抑制的对比信号，在共享参数与词表概率归一化约束下梯度信噪比显著恶化。第二，不同 prompt 之间的 reward 均值与量纲差异会放大梯度估计方差。

策略梯度定理指出，减去任意**仅依赖 prompt $q$、与当前采样轨迹 $o_i$ 条件独立**的 baseline 函数 $b(q)$，期望梯度保持严格无偏：

$$
\mathbb{E}_{o \sim \pi_\theta(\cdot \mid q)} \big[ b(q)\,\nabla_\theta \log \pi_\theta(o \mid q) \big] = b(q) \sum_o \pi_\theta(o \mid q) \frac{\nabla_\theta \pi_\theta(o \mid q)}{\pi_\theta(o \mid q)} = b(q)\,\nabla_\theta \underbrace{\sum_o \pi_\theta(o \mid q)}_{= 1} = 0
$$

这里有一个容易混淆的统计边界：GRPO 使用的组内均值 $\bar{R}_q = \frac{1}{G}\sum_{j=1}^G R_j$ **包含了当前轨迹自身的 reward $R_i$**。因此它并不满足「与 $o_i$ 独立」的条件，不能直接套用上面的恒等式。把自身项拆出来，可以得到精确的代数关系：

$$
R_i - \bar{R}_q = R_i - \frac{1}{G}\sum_{j=1}^{G} R_j = \frac{G-1}{G}\left(R_i - \bar{R}_{-i}\right), \qquad \bar{R}_{-i} = \frac{1}{G-1}\sum_{j \ne i} R_j
$$

当 $G > 1$ 且组内 $G$ 条轨迹独立同分布采样时，留一均值 $\bar{R}_{-i}$（即 **RLOO**，REINFORCE Leave-One-Out）才与 $o_i$ 严格独立，并直接满足 baseline 无偏定理。在**未做标准差除法、未做长度归一化的 on-policy REINFORCE** 中，减去含自身均值 $\bar{R}_q$ 得到的期望梯度严格等于原始期望 reward 梯度的 $\frac{G-1}{G}$ 倍，方向不变，仅差一个常数缩放因子。一旦 GRPO 进一步除以依赖整组随机样本的标准差 $\sigma_q$、按 $\frac{1}{|o_i|}$ 做序列平均并叠加 clip，它就不再是原始期望 reward 梯度的严格无偏估计，而是一个面向低方差和尺度稳定的工程代理目标。

### 3.2 组内归一化与监督粒度

在 Outcome Supervision（DeepSeekMath §4.1.2）下，GRPO 对组内 reward 做标准化，并将所得标量广播至该回答的全部有效输出 token：

$$
\hat{A}_{i,t} = \hat{A}_i = \frac{R_i - \bar{R}_q}{\sigma_q + \delta}, \qquad \bar{R}_q = \frac{1}{G}\sum_{j=1}^G R_j,\quad \sigma_q = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \bar{R}_q)^2}
$$

其中 $\delta$ 为防除零小常数（如 `1e-8`）。若任务配备了过程 reward 模型（Process Supervision，DeepSeekMath §4.1.3），训练器先把同组所有轨迹的各步过程 reward 合并做均值与标准差归一化，再把结束位置满足 $\text{index}(j) \ge t$ 的全部后续步骤归一化 reward 累加作为第 $t$ 个 token 的 $\hat{A}_{i,t}$。

以二值可验证 reward（对 `1`、错 `0`）且 $G=4$ 为例。若组内 1 条答对、3 条答错，则 $\bar{R}_q = 0.25$，总体标准差 $\sigma_q \approx 0.433$。答对轨迹获得 $\hat{A} \approx +1.73$，三条答错轨迹各得 $\hat{A} \approx -0.58$。组内 advantage 之和为 $0$，各轨迹再分别乘以自身的 score 向量 $\nabla_\theta \log \pi_\theta$ 决定参数更新。

> [!WARNING] 零标准差退化（Zero-Std Degeneracy）
> 当一道题过难（$G$ 条全错）或过易（$G$ 条全对）时，组内所有样本满足 $R_i - \bar{R}_q = 0$，策略代理项（surrogate）的 advantage $\hat{A}_i$ 全部归零。此时策略任务梯度消失（若启用 $\beta > 0$，KL 正则项仍会产生梯度），但系统已付出完整的 rollout 与前向开销。在可验证推理任务中，随着训练推进全对组比例上升，有效任务梯度 batch size 会随之缩水。**DAPO** 通过 Dynamic Sampling 过滤组内正确率为 $0$ 或 $1$ 的样本组以维持有效梯度密度（对连续 reward 而言，过滤需检查 reward 离散度，而非仅看二值正确率）。

## 4. 重要性采样与非对称 Clip：多步复用的前提与失效边界

### 4.1 为什么需要重要性采样

大模型 RL 的 rollout 生成代价高昂。训练器通常用旧策略 $\pi_{\theta_{\text{old}}}$ 采集一批轨迹，再切分为多个 mini-batch 做多步梯度更新（$K$ 个 epoch，每个 epoch 往往包含多个 optimizer step）。仅在首步更新之前（且训推采样口径严格一致时）满足 $\pi_\theta = \pi_{\theta_{\text{old}}}$。从第二步更新起，参数已经变化，而样本仍采自旧分布 $\pi_{\theta_{\text{old}}}$。

在支撑集覆盖条件 $\pi_\theta \ll \pi_{\theta_{\text{old}}}$ 满足时，轨迹级重要性采样给出分布偏移的无偏修正：

$$
\mathbb{E}_{o \sim \pi_\theta(\cdot \mid q)}[f(o)] = \mathbb{E}_{o \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)}\!\left[ \frac{\pi_\theta(o \mid q)}{\pi_{\theta_{\text{old}}}(o \mid q)}\, f(o) \right]
$$

在自回归序列里，完整轨迹概率比是所有生成步的连乘 $\prod_{t=1}^{|o_i|} \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$，长轨迹上的连乘方差可能呈指数级增长。PPO 与 GRPO 改在旧前缀分布上使用**逐 token 代理比** $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$。在固定 advantage、未裁剪的局部代理目标下，该代理于 $\theta = \theta_{\text{old}}$ 处的一阶梯度与 on-policy 形式一致，同时避免了长序列连乘方差爆炸。后续 **GSPO** 进一步采用序列级几何平均比作为替代代理，以缓解 MoE 等场景下的 token 级方差问题。

### 4.2 比值方向与 off-policy 失效

按定义 $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$。当 $r_{i,t} > 1$ 时，当前策略 $\pi_\theta$ 在该前缀下比采样时的旧策略更倾向于输出该 token。当 $r_{i,t} < 1$ 时，$\pi_\theta$ 比旧策略更不倾向于输出该 token。

一旦 $\pi_\theta$ 相对 $\pi_{\theta_{\text{old}}}$ 漂移较大，即使满足绝对连续条件，有限样本下的重要性修正仍会迅速退化，原因有两点。

第一，权重方差随卡方散度放大。重要性权重本身的方差为 $\operatorname{Var}_{\pi_{\text{old}}}(r) = \mathbb{E}_{\pi_{\text{old}}}[r^2] - 1 = D_{\chi^2}(\pi_\theta \| \pi_{\theta_{\text{old}}})$（完整梯度估计的方差还会进一步耦合 advantage 与 score 函数）。若某 token 处 $\pi_{\theta_{\text{old}}} = 0.01$ 而 $\pi_\theta$ 升至 $0.80$，单点比值就达到 $80$，极少数离群样本足以主导整个 batch 的梯度。此外，单个被采样 token 上观测到 $r_{i,t} \approx 1$ 也不能说明两策略在整条词表分布上接近。

第二，支撑覆盖会失效。旧策略极少采到的高 reward 区域无法在离线样本中提供有效学习信号。

### 4.3 非对称悲观下界裁剪（$\min$）的真实行为

GRPO 沿用 PPO 的悲观下界代理目标 $\tilde{J}_{i,t} = \min\big(r_{i,t}\hat{A}_i,\; \operatorname{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\big)$。**$\min$ 并非把 $r_{i,t}$ 双向对称截断，而是随 $\hat{A}_i$ 符号翻转的单侧非对称裁剪**：

| advantage 符号 | 比值区间 | 生效分支 | $\frac{\partial \tilde{J}_{i,t}}{\partial r_{i,t}}$（未加权单 token 代理） | 优化含义 |
| :--- | :--- | :--- | :--- | :--- |
| $\hat{A}_i > 0$（正 advantage） | $r_{i,t} > 1 + \varepsilon$ | 裁剪项 $(1+\varepsilon)\hat{A}_i$ | **$0$（截断）** | 概率已较旧策略提升超阈值，停止继续放大 |
| $\hat{A}_i > 0$（正 advantage） | $r_{i,t} < 1 - \varepsilon$ | 未裁剪项 $r_{i,t}\hat{A}_i$ | **$\hat{A}_i > 0$（保留）** | 好 token 概率反而被改低，保留梯度将其拉回 |
| $\hat{A}_i < 0$（负 advantage） | $r_{i,t} < 1 - \varepsilon$ | 裁剪项 $(1-\varepsilon)\hat{A}_i$ | **$0$（截断）** | 概率已较旧策略压低超阈值，停止继续压低 |
| $\hat{A}_i < 0$（负 advantage） | $r_{i,t} > 1 + \varepsilon$ | 未裁剪项 $r_{i,t}\hat{A}_i$ | **$\hat{A}_i < 0$（保留）** | 差 token 概率反而被改高，保留梯度将其压回 |

clip **存在明确的边界**。它只截断沿 advantage 方向继续扩大偏移的激励，**并不对梯度步长提供硬上限**。例如当 $\hat{A}_i < 0$ 且 $r_{i,t} > 1+\varepsilon$ 时，未裁剪分支生效，$\frac{\partial \tilde{J}_{i,t}}{\partial \log \pi_\theta} = r_{i,t}\hat{A}_i$ 仍可能很大。同时 clip 既不约束未采样动作的概率变化，也不等价于全局 KL 上界。

在多步更新中，一旦新旧策略偏移过大，大量 token 会进入零梯度裁剪区或产生离群大梯度。除了限制 `ppo_epochs` 和异步 staleness，工程上还可监测**当前策略与行为策略 $\pi_{\theta_{\text{old}}}$ 之间的近似 KL 或 $r_{i,t}$ 尾部分位数**，超阈值时提前终止本轮 mini-epoch（Early Stopping）。这种短期约束与下文相对 $\pi_{\text{ref}}$ 的长期正则化分工明确，互不替代。

## 5. Schulman k3 KL 估计量：值、梯度与分子分母约定

先区分两个锚点策略的职责。$\pi_{\theta_{\text{old}}}$ 是短期行为策略，负责生成本轮 rollout 数据、计算重要性采样比 $r_{i,t}$，并受 clip 与单轮更新步数约束。$\pi_{\text{ref}}$ 是长期参考策略，通常初始化为 SFT 或基座权重并在单轮更新内部冻结，防止策略偏离基座语言分布过远。在 DeepSeekMath Algorithm 1 与 DeepSeek-R1-Zero 等多轮迭代流程中，外层循环会按周期将 $\pi_{\text{ref}}$ 刷新为最新策略。

GRPO 在 Loss 中采用的逐 token KL 估计量来自 John Schulman 的 **k3 估计量**（DeepSeekMath Eq. 4）：

$$
\widehat{D}_{i,t} = u_{i,t} - \log u_{i,t} - 1, \qquad u_{i,t} = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} = \exp\big(\log \pi_{\text{ref}} - \log \pi_\theta\big)
$$

理解 k3 需要把估计值本身的性质与直接反向传播得到的梯度性质分开分析。

#### 逐点非负与方差边界

由凸不等式 $\log u \le u - 1$（$u > 0$）可知，恒有 $\widehat{D}_{i,t} \ge 0$，且当且仅当被采样 token 满足 $\pi_\theta(o_{i,t} \mid q, o_{i,<t}) = \pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})$ 时取等号。当两策略接近时（$u \approx 1$ 附近 $\widehat{D}_{i,t} \approx \frac{1}{2}(\log u)^2$，对比朴素估计量 $k_1 = \log\frac{\pi_\theta}{\pi_{\text{ref}}} = -\log u$），k3 的值估计方差通常更低。但当个别采样 token 出现 $\pi_\theta \ll \pi_{\text{ref}}$（$u \gg 1$）时，k3 的重尾方差可能高于 $k_1$，且值方差低本身也不等价于梯度噪声更低。

#### 固定前缀下的无偏值估计

在固定前缀、支撑集相容、无数值截断且 token 严格采自 $o_{i,t} \sim \pi_\theta(\cdot \mid q, o_{i,<t})$ 的前提下，因为 $\mathbb{E}_{o_{i,t} \sim \pi_\theta}[u_{i,t}] = \sum_x \pi_\theta(x)\frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)} = 1$，可直接推出：

$$
\mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\widehat{D}_{i,t}\right] = 1 - \mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\log\frac{\pi_{\text{ref}}}{\pi_\theta}\right] - 1 = \mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\log\frac{\pi_\theta}{\pi_{\text{ref}}}\right] = D_{\text{KL}}\big(\pi_\theta \| \pi_{\text{ref}}\big)
$$

#### 固定样本反传对应反向 KL 梯度

把已采样 token 当作常数直接对 $\theta$ 求导，得到 $\nabla_\theta \widehat{D}_{i,t} = (1 - u_{i,t})\nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})$。在固定前缀且 $o_{i,t} \sim \pi_\theta$ 条件下取期望（利用 $\mathbb{E}_{\pi_\theta}[\nabla_\theta \log \pi_\theta] = 0$）：

$$
\mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\nabla_\theta \widehat{D}_{i,t}\right] = -\mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\frac{\pi_{\text{ref}}}{\pi_\theta}\nabla_\theta \log \pi_\theta\right] = -\mathbb{E}_{o_{i,t} \sim \pi_{\text{ref}}}\!\left[\nabla_\theta \log \pi_\theta\right] = \nabla_\theta D_{\text{KL}}\big(\pi_{\text{ref}} \| \pi_\theta\big)
$$

因此，**k3 的期望值是 $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$，但固定样本直接反传的期望梯度实际对应 $\nabla_\theta D_{\text{KL}}(\pi_{\text{ref}} \| \pi_\theta)$**。这一结果省略了对采样分布 $\pi_\theta$ 求导产生的 score-function 项。在完整序列目标中，序列长度加权与多步 off-policy 采样还会引入进一步偏离。

> [!WARNING] 分子分母写反的真实后果与数值实现要点
> 常见错误是把 k3 写成 $v - \log v - 1$，其中 $v = \frac{\pi_\theta}{\pi_{\text{ref}}}$。单看逐点导数 $\nabla_\theta (v - \log v - 1) = (v - 1)\nabla_\theta \log \pi_\theta$，它与 $(1 - u)\nabla_\theta \log \pi_\theta$ 在 $\pi_\theta > \pi_{\text{ref}}$ 或 $\pi_\theta < \pi_{\text{ref}}$ 时其实**同号**，并非逐点方向翻转。真正的错误在于**期望目标和梯度权重完全失真**：样本来自 $\pi_\theta$ 时，其期望不再等于 $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$，且当 $\pi_\theta \gg \pi_{\text{ref}}$ 时惩罚权重按 $\pi_\theta/\pi_{\text{ref}}$ 线性暴涨，反之被压缩。
>
> 代码实现务必写成 `log_u = ref_logprobs - cur_logprobs`，在 **FP32** 下使用 `torch.expm1(log_u) - log_u` 减轻近零精度消减，并对极端长尾 token 设置上溢保护阈值。注意 `exp(20)` 在 FP16 中已经溢出为 `inf`，因此 KL 与比值计算不应停留在 FP16。

在超参实践中，$\beta$ 的取值高度依赖任务与 reward 形态。**DeepSeek-R1-Zero** 在纯可验证推理训练中使用了很小的 $\beta = 0.001$，**DAPO** 进一步将 $\beta$ 设为 `0` 以避免长思维链探索受限于初始 SFT 分布。在多 mini-batch 的 off-policy 更新中，由于样本采自 $\pi_{\theta_{\text{old}}} \ne \pi_\theta$，未修正的 k3 存在 off-policy 偏差，即使叠加截断后的重要性权重也不能保证严格无偏。

## 6. 数值安全的 PyTorch 实现与原始 GRPO 的已知偏差

下面的 `compute_grpo_loss` 演示了一个兼顾混精安全、padding 防 `NaN`、空响应过滤与两种归约方式的最小实现：

```python title="grpo_loss.py"
import torch


def compute_grpo_loss(
    cur_logprobs: torch.Tensor,   # [B, G, T], 当前策略 pi_theta 的逐 token logprob（保留梯度）
    old_logprobs: torch.Tensor,   # [B, G, T], 行为策略 pi_old 的逐 token logprob
    ref_logprobs: torch.Tensor,   # [B, G, T], 冻结参考策略 pi_ref 的逐 token logprob
    rewards: torch.Tensor,        # [B, G],    每条轨迹的终局标量奖励 R_i
    response_mask: torch.Tensor,  # [B, G, T], 有效回答 token 为 1/True，Prompt 与 Padding 为 0/False
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,   # DAPO Clip-Higher 可适当调大（如 0.28）
    kl_beta: float = 0.04,
    adv_eps: float = 1e-8,
    log_diff_clamp: float = 20.0, # FP32 数值防溢安全阀（超出范围会截断梯度）
    token_level_norm: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """计算单步 GRPO 标量损失（在 FP32 下完成统计、指数与掩码归约）。"""
    mask_bool = response_mask > 0
    mask = mask_bool.to(dtype=torch.float32)
    seq_lens = mask.sum(dim=-1)          # [B, G]
    valid_seq = seq_lens > 0             # [B, G]
    if not valid_seq.any():
        raise ValueError("Batch contains no valid response tokens.")

    # 显式 detach 上游常量并升至 FP32，避免 FP16 下 exp/sum 溢出与 adv_eps 下溢为 0
    cur_lp = cur_logprobs.float()
    old_lp = old_logprobs.detach().float()
    ref_lp = ref_logprobs.detach().float()
    rew = rewards.detach().float()

    # 1. 仅在有效轨迹上计算组内均值与总体标准差；空响应、G_valid <= 1 或同奖组显式清零
    #    注意：FP32 下如 [0.9, 0.9, 0.9] 的均值舍入误差可达 ~6e-8，需用极差/标准差阈值显式置零
    valid_count = valid_seq.float().sum(dim=-1, keepdim=True)  # [B, 1]
    safe_count = valid_count.clamp_min(1.0)
    r_valid = torch.where(valid_seq, rew, torch.zeros_like(rew))
    mean_r = r_valid.sum(dim=-1, keepdim=True) / safe_count
    sq_diff = torch.where(valid_seq, (rew - mean_r) ** 2, torch.zeros_like(rew))
    std_r = (sq_diff.sum(dim=-1, keepdim=True) / safe_count).sqrt()

    r_max = torch.where(valid_seq, rew, torch.full_like(rew, float("-inf"))).amax(dim=-1, keepdim=True)
    r_min = torch.where(valid_seq, rew, torch.full_like(rew, float("inf"))).amin(dim=-1, keepdim=True)
    has_signal = valid_seq & (valid_count > 1.0) & ((r_max - r_min) > 1e-6) & (std_r > 1e-6)
    advantages = torch.where(
        has_signal,
        (rew - mean_r) / (std_r + adv_eps),
        torch.zeros_like(rew),
    ).unsqueeze(-1)  # [B, G, 1]

    # 2. 先按 mask 清洗 Padding 位置，防止 (-inf) - (-inf) 产生 NaN 后穿透 * mask
    zeros = torch.zeros_like(cur_lp)
    cur_safe = torch.where(mask_bool, cur_lp, zeros)
    old_safe = torch.where(mask_bool, old_lp, zeros)
    ref_safe = torch.where(mask_bool, ref_lp, zeros)

    # 3. 逐 token 重要性采样比与非对称悲观下界裁剪
    log_ratio = (cur_safe - old_safe).clamp(-log_diff_clamp, log_diff_clamp)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)
    surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)

    # 4. Schulman k3 KL: u = pi_ref / pi_theta，用 expm1(log_u) - log_u 减轻近零消减
    if kl_beta > 0.0:
        log_u = (ref_safe - cur_safe).clamp(-log_diff_clamp, log_diff_clamp)
        kl_k3 = torch.expm1(log_u) - log_u
    else:
        kl_k3 = zeros

    per_token_loss = -(surrogate - kl_beta * kl_k3) * mask

    # 5. 归约方式：原始 GRPO 先按单条回复 1/|o_i| 平均，再按组、按有效 Prompt 等权平均
    valid_tokens = mask.sum().clamp_min(1.0)
    if token_level_norm:
        # 多卡数据并行场景下需先对全局有效 token 数做 All-Reduce，确保跨卡等权
        loss = per_token_loss.sum() / valid_tokens
    else:
        seq_loss = torch.where(
            valid_seq,
            per_token_loss.sum(dim=-1) / seq_lens.clamp_min(1.0),
            torch.zeros_like(seq_lens),
        )
        valid_prompt = valid_count.squeeze(-1) > 0
        prompt_loss = torch.where(
            valid_prompt,
            seq_loss.sum(dim=-1) / safe_count.squeeze(-1),
            torch.zeros_like(safe_count.squeeze(-1)),
        )
        loss = prompt_loss.sum() / valid_prompt.float().sum()

    with torch.no_grad():
        clipped = ((ratio > 1.0 + clip_eps_high) & (advantages > 0)) | (
            (ratio < 1.0 - clip_eps_low) & (advantages < 0)
        )
        multi_sample_groups = valid_count.squeeze(-1) > 1.0
        zero_std_frac = (
            (std_r.squeeze(-1)[multi_sample_groups] < 1e-6).float().mean().item()
            if multi_sample_groups.any()
            else 0.0
        )
        metrics = {
            "loss": loss.item(),
            "kl_ref_mean": (kl_k3 * mask).sum().item() / valid_tokens.item(),  # kl_beta=0 时为 0（未计算）
            "clip_frac": (clipped.float() * mask).sum().item() / valid_tokens.item(),
            "zero_std_frac": zero_std_frac,  # 有效组内 std < 1e-6 的近零比例
        }
    return loss, metrics
```

将这套实现投入长思维链训练后，原始 DeepSeekMath GRPO 目标函数隐含的三类结构性偏差会显现出来。后续 **DAPO** 与 **Dr. GRPO** 正是针对这三类偏差提出修正：

| 原始 GRPO 偏差来源 | 机制根因与表现 | 代表性工程修正 |
| :--- | :--- | :--- |
| **长度偏差（Length Bias）** | 目标函数先除以单条回复长度 $\frac{1}{|o_i|}$ 再做组内平均：对正 advantage 样本，短回复的单 token 权重更高，对负 advantage 样本，**越长的错误回答单 token 惩罚越小**，容易诱发冗长错误输出 | **DAPO** 改为全局有效 token 等权平均（缓解逐响应 $\frac{1}{|o_i|}$ 降权，但分母仍依赖批内总长度，分布式训练需对齐全局有效 token 数），**Dr. GRPO** 改用固定最大长度常数归一化 |
| **难度加权偏差（Difficulty Bias）** | 除以组内 $\sigma_q$ 会改变不同难度题目的相对梯度权重（对固定 $G$ 的二值 reward，最小非零总体标准差为 $\frac{\sqrt{G-1}}{G}$，几乎全对或全错的异质组被放大，整体难度权重还取决于异质组的出现概率） | **Dr. GRPO** 去掉标准差除法，直接使用 $\hat{A}_i = R_i - \bar{R}_q$ |
| **低概率探索受限** | 对称裁剪上限 $1+\varepsilon$ 给每个 token 留出的绝对概率增长空间是 $\varepsilon \pi_{\theta_{\text{old}}}$，原本概率很低的探索性 token 绝对上升幅度非常小，在 DAPO 实验中容易伴随策略熵快速下降 | **DAPO** 采用非对称 **Clip-Higher**（如 $\varepsilon_{\text{low}}=0.2, \varepsilon_{\text{high}}=0.28$），经验上有助于维持策略熵与探索能力 |

实际排障与调优 GRPO 时，应将四组指标拆开监控：用 `zero_std_frac` 观察题目难度分布是否失衡，用 `clip_frac` 与当前/旧策略的近似 KL 跟踪单批 off-policy 漂移，用 `kl_ref_mean` 跟踪相对参考模型的长期偏离，并按正负样本分别统计平均响应长度以尽早发现刷长度行为。

## 参考文献

1. Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. **[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)**. arXiv:2402.03300, 2024. — 提出 GRPO 目标函数、Outcome / Process 监督下的组内归一化优势估计以及 Loss 侧 k3 KL 正则化。
2. DeepSeek-AI. **[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)**. arXiv:2501.12948, 2025. — 大规模可验证推理任务上的 GRPO 实践（含 DeepSeek-R1-Zero 的超参设置与周期刷新 $\pi_{\text{ref}}$ 流程）。
3. John Schulman. **[Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)**. Personal Blog, 2020. — 系统推导 $k_1$、$k_2$、$k_3$ 等蒙特卡洛 KL 估计量的无偏性与方差性质。
4. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. **[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)**. arXiv:1707.06347, 2017. — 提出重要性采样比裁剪与悲观下界代理目标（PPO-Clip）。
5. John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan, Pieter Abbeel. **[High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)**. arXiv:1506.02438, 2015. — 广义优势估计（GAE），经典 PPO 中基于 Critic 的优势估计基线。
6. Long Ouyang, Jeff Wu, Xu Jiang, et al. **[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)**. NeurIPS 2022 / arXiv:2203.02155, 2022. — 确立大语言模型 RLHF-PPO 中将逐 token KL 惩罚混入奖励侧的经典实现范式。
7. Arash Ahmadian, Chris Cremer, Matthias Gallé, et al. **[Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740)**. ACL 2024 / arXiv:2402.14740, 2024. — 分析 LLM 强化学习中留一均值基线（RLOO）的无偏性与方差特性。
8. Qiying Yu, Zheng Zhang, Ruofei Zhu, et al. **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**. arXiv:2503.14476, 2025. — 针对原始 GRPO 提出 Clip-Higher、Dynamic Sampling、Token-Level Policy Gradient Loss 及去除 KL 约束（$\beta = 0$）等改进。
9. Zichen Liu, Changyu Chen, Wenjun Li, et al. **[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)**. arXiv:2503.20783, 2025. — 剖析原始 GRPO 的长度偏差与标准差难度加权偏差，提出去标准差与固定常数长度归一化的 Dr. GRPO。
10. Chujie Zheng, Shixuan Liu, Mingze Li, et al. (Qwen Team). **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — 提出序列级几何平均重要性采样比（GSPO），缓解 MoE 等场景下的 token 级重要性采样方差问题。
11. Guangming Sheng, Chi Zhang, Zilingfeng Ye, et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256, 2024. — 开源实现见 [verl-project/verl](https://github.com/verl-project/verl)，涵盖分布式 PPO / GRPO 与 rollout / old / current logprobs 口径拆分实践。
