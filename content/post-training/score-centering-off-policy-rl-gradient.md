---
title: "Score Centering：消除训推失配与异步 RL 中的 Mean-Score Drift"
subtitle: "Mean-Score Drift 数学推导、Top-k 尾部重标定、Sampler–Learner KL 正则与 verl / Megatron-Core 分布式实现"
date: "2026-12-14"
updated: "2026-12-29"
category: "post-training"
keywords: ["Score Centering", "Off-Policy", "GRPO", "verl", "策略梯度"]
summary: "量化、算子差异与异步 staleness 会让采样分布偏离训练策略，导致策略梯度在每个中间前缀产生 Mean-Score Drift。本文推导 Score Centering 的加性去偏公式、Top-k 尾部重标定与蒙特卡洛近似，说明其与重要性采样及 Sampler–Learner KL 正则的组合边界，并给出 verl 与 Megatron-Core 分布式实现。"
featured: false
---

大语言模型的 RL 后训练通常由低精度或异步推理引擎生成 rollout，再由高精度训练框架更新参数。即使两边名义上加载同一份权重，FP8 / INT8 / INT4 KV Cache 量化、注意力和 GEMM 算子的归约顺序差异、稀疏 MoE 路由分歧，以及异步流水线的权重 staleness，都会使采样分布 $q(\cdot \mid h_t)$ 偏离训练策略分布 $p_\theta(\cdot \mid h_t)$。

常规系统用乘性重要性采样（Importance Sampling，IS）加比率裁剪或掩码处理这类偏移，代表方案包括 TIS、MIS / IcePop、PPO-Clip，以及先用拒绝采样收紧偏差上界的 [Selective Importance Sampling（SIS）](/post/selective-importance-sampling-off-policy-rl)。论文 *Score Centering Stabilizes Off-policy Reinforcement Learning*（`arXiv:2609.20807`）指出，一旦截断或掩码离群比率，期望零均值条件就会失效，Mean-Score Drift 会重新出现并跨步累积。为此，论文提出了与 IS 正交的加性修正方法 **Score Centering（SC）**。

概念边界需要先明确：**Score Centering 不是 Reward Baseline，也不是 GRPO 的组内 advantage 去均值**。Reward Baseline 从标量 reward 中减去均值。Score Centering 则在每个生成前缀 $h_t = (x, y_{<t})$ 上，从策略梯度向量中减去采样分布 $q$ 下的平均 score 向量，从而精确消去与 token 质量无关的漂移项。

## 1. 训推失配为何引发 Mean-Score Drift

### 1.1 On-Policy 零均值恒等式失效

固定当前生成前缀 $h_t = (x, y_{<t})$。记词表 $\mathcal{V}$ 中候选 token $v$ 在训练策略和采样策略下的条件概率分别为 $p_v := p_\theta(v \mid h_t)$ 和 $q_v := q(v \mid h_t)$。定义 token $v$ 的 score function，即对数概率对参数的梯度：

$$
s_v := \nabla_\theta \log p_\theta(v \mid h_t)
$$

当训练严格处于 on-policy 状态、即 $q = p_\theta$ 时，score 向量在全词表上的期望恒为零：

$$
\mathbb{E}_{v \sim p_\theta(\cdot \mid h_t)}[s_v]
= \sum_{v \in \mathcal{V}} p_v \frac{\nabla_\theta p_v}{p_v}
= \nabla_\theta \sum_{v \in \mathcal{V}} p_v
= \nabla_\theta 1 = \mathbf{0}
$$

这条恒等式带来两条性质。若任务 reward 恒为常数，on-policy 策略梯度的期望在每个前缀处都严格为零。同时，减去任意只依赖前缀 $h_t$ 的 baseline $b(h_t)$ 也不会引入梯度偏差。

一旦存在训推失配（Training-Inference Mismatch，TIM）或异步权重 staleness，$q \neq p_\theta$ 成立。样本 $y_t$ 采自 $q$，但梯度对 $p_\theta$ 求导。此时采样分布下的平均 score 向量一般不为零：

$$
\bar{s}_q(h_t)
:= \mathbb{E}_{v \sim q(\cdot \mid h_t)}[s_v]
= \sum_{v \in \mathcal{V}} q_v \nabla_\theta \log p_v
= -\nabla_\theta H\big(q(\cdot \mid h_t),\, p_\theta(\cdot \mid h_t)\big)
= -\nabla_\theta D_{\mathrm{KL}}\big(q(\cdot \mid h_t) \,\|\, p_\theta(\cdot \mid h_t)\big)
\neq \mathbf{0}
$$

因为 $\nabla_\theta q = \mathbf{0}$，$\bar{s}_q(h_t)$ 严格等于以采样器 $q$ 为教师的交叉熵损失的负梯度，也等于前向 KL 散度 $D_{\mathrm{KL}}(q \| p_\theta)$ 的负梯度。在 softmax logit 空间中，记 logits 为 $\mathbf{z}_t \in \mathbb{R}^{|\mathcal{V}|}$，利用 $\nabla_{\mathbf{z}_t} \log p_v = \mathbf{e}_v - \mathbf{p}_\theta$ 可得：

$$
\bar{s}_{q,\mathbf{z}}(h_t) = \mathbb{E}_{v \sim q}[\mathbf{e}_v - \mathbf{p}_\theta] = \mathbf{q} - \mathbf{p}_\theta \neq \mathbf{0}
$$

### 1.2 协方差分解与反馈放大环

记轨迹在位置 $t$ 的 advantage 或 reward 权重为 $A$，在结果监督下整条轨迹共享同一个标量 $A$。对固定前缀 $h_t$，应用协方差恒等式 $\mathbb{E}[AB] = \mathbb{E}[A]\mathbb{E}[B] + \operatorname{Cov}(A, B)$，可将未修正策略梯度在 $q$ 下的条件期望拆为两项：

$$
\mathbb{E}_q\!\big[A\, s_{y_t} \mid h_t\big]
= \underbrace{\mathbb{E}_q[A \mid h_t]\;\bar{s}_q(h_t)}_{\text{Mean-Score Drift（漂移项）}}
\;+\;
\underbrace{\operatorname{Cov}_q(A,\, s_{y_t} \mid h_t)}_{\text{Signal（学习信号）}}
$$

第一项是漂移项 $\mathbb{E}_q[A \mid h_t]\,\bar{s}_q(h_t)$。它只依赖前缀条件平均 advantage $V^q(h_t) := \mathbb{E}_q[A \mid h_t]$ 与分布差 $\bar{s}_q(h_t)$，与当前步各个候选 token 的质量差异无关。第二项是学习信号 $\operatorname{Cov}_q(A, s_{y_t} \mid h_t)$。它度量前缀 $h_t$ 下候选 token 选择与最终 reward 之间的协方差，只有这一项能区分哪些 token 有助于提高 reward。

离线 SFT 可以直接训练其他模型生成的数据，但在线 RL 对微小数值失配高度敏感。`arXiv:2609.20807` §3 用 Qwen3-1.7B 在 Countdown 任务上验证了这一反差。在离线训练中，只有非负 reward $+1/0$ 保持稳定。在在线 TIM 训练中，$+1/0$ 反而最早崩溃，组内中心化 reward 维持得更久。根因出在漂移项的符号与在线反馈回路。

在正期望前缀 $V^q(h_t) > 0$ 上，梯度上升沿 $+\,V^q(h_t)\big(-\nabla_\theta D_{\mathrm{KL}}(q \| p_\theta)\big)$ 移动，相当于以 $V^q(h_t)$ 为权重将训练器 $p_\theta$ 向有偏采样器 $q$ 蒸馏。离线蒸馏的教师分布固定，训练会收敛到最大似然解。在线 RL 的采样器是训练器的有偏副本，每步权重同步后教师随学生一起漂移，偏差在反馈回路中逐轮叠加。

在负期望前缀 $V^q(h_t) < 0$ 上，漂移项翻转符号，变为 $+\,|V^q(h_t)|\big(+\nabla_\theta D_{\mathrm{KL}}(q \| p_\theta)\big)$。梯度上升直接最大化 $D_{\mathrm{KL}}(q \| p_\theta)$，把 $p_\theta$ 的概率质量推离采样器支撑集。$D_{\mathrm{KL}}(q \| p_\theta)$ 增大后，下一轮的 $\|\bar{s}_q(h_t)\|$ 继续放大，最终诱发梯度尖峰、熵崩塌和 reward 骤降。

GRPO 在根节点 prompt $x$ 处（即 $t=0$）令组内 advantage 求和为零，机制见 [GRPO 算法机制与工程实现](/post/grpo-algorithm-mechanics)。这确实比纯 $+1/0$ 缩小了漂移量级，但无法消除中间前缀漂移。漂移发生在每一个 $t > 0$ 的中间前缀 $h_t$ 上。已经走向正确思路的前缀满足 $V^q(h_t) > 0$，已经写错关键步骤的前缀满足 $V^q(h_t) < 0$。在携带学习信号的中间前缀上，漂移项依然非零。

### 1.3 最小数值反例：同成功率候选为何偏向采样器

假设前缀 $h$ 后只有 $a$、$b$ 两个同义连词，例如「因此」与「所以」，两者后续答对概率都是 $75\%$。训练器对两者没有偏好，采样器因量化或权重滞后偏向 $a$：

$$
p(a \mid h) = p(b \mid h) = 0.5, \qquad q(a \mid h) = 0.75,\quad q(b \mid h) = 0.25
$$

设同组 32 条轨迹中 16 对、16 错，组内中心化 advantage 为 $A \in \{+1, -1\}$，整组均值为 $0$。其中 16 条轨迹经过前缀 $h$，含 12 对、4 错，因此前缀条件平均 advantage 为 $V^q(h) = (12 - 4)/16 = 0.5 > 0$。无论选择 $a$ 还是 $b$，条件期望 advantage 都是 $0.75(+1) + 0.25(-1) = 0.5$。

固定 $z_b$，对 logit $z_a$ 求偏导：

$$
s_a = \frac{\partial \log p_a}{\partial z_a} = 1 - p_a = +0.5, \qquad s_b = \frac{\partial \log p_b}{\partial z_a} = -p_a = -0.5
$$

按采样次数计算未修正策略梯度对 $z_a$ 的条件期望：

- $a$ 被采中 12 次，含 9 对、3 错，平均贡献为 $\frac{9 - 3}{16} \times (+0.5) = +0.1875$。
- $b$ 被采中 4 次，含 3 对、1 错，平均贡献为 $\frac{3 - 1}{16} \times (-0.5) = -0.0625$。
- 两项合计为 $\mathbb{E}_q[A s \mid h] = +0.125 > 0$。

代入分解式交叉核对：$\bar{s}_q(h) = 0.75 \times 0.5 + 0.25 \times (-0.5) = +0.25$，漂移项 $V^q(h)\,\bar{s}_q(h) = 0.5 \times 0.25 = +0.125$，协方差信号 $\operatorname{Cov}_q(A, s \mid h) = 0$。尽管 $a$ 和 $b$ 的成功率相同且整组 advantage 均值为零，未修正更新仍把 $p_\theta$ 推向采样器的偏好方向。

## 2. Score Centering 数学推导与采样器信任域

### 2.1 加性去偏公式与标量 surrogate loss

Score Centering 的修正方式是确定性的。在每个生成位置 $h_t$，从实际采样 token 的 score 向量中减去采样分布 $q$ 下的平均 score 向量 $\bar{s}_q(h_t)$：

$$
\tilde{s}_{y_t} := s_{y_t} - \bar{s}_q(h_t) = \nabla_\theta \log p_\theta(y_t \mid h_t) - \sum_{v \in \mathcal{V}} q(v \mid h_t)\,\nabla_\theta \log p_\theta(v \mid h_t)
$$

中心化后的 score 向量满足两条性质。首先，条件期望漂移严格归零：$\mathbb{E}_{y_t \sim q}[\tilde{s}_{y_t} \mid h_t] = \bar{s}_q(h_t) - \bar{s}_q(h_t) = \mathbf{0}$。其次，协方差学习信号完整保留：

$$
\mathbb{E}_{y_t \sim q}\!\big[A\,\tilde{s}_{y_t} \mid h_t\big]
= \mathbb{E}_q[A \mid h_t]\,\underbrace{\mathbb{E}_q[\tilde{s}_{y_t} \mid h_t]}_{=\,\mathbf{0}} + \operatorname{Cov}_q(A, \tilde{s}_{y_t} \mid h_t)
= \operatorname{Cov}_q(A, s_{y_t} \mid h_t)
$$

回到 §1.3 的连词例子。此时 $\tilde{s}_a = 0.5 - 0.25 = +0.25$，$\tilde{s}_b = -0.5 - 0.25 = -0.75$，因此 $\mathbb{E}_q[A\tilde{s} \mid h] = \frac{6 \times 0.25 + 2 \times (-0.75)}{16} = 0$。采样器的虚假偏好被精确抵消。当 $p_\theta = q$ 时，$\bar{s}_q = \mathbf{0}$，Score Centering 自动退化为恒等无操作。

在自动微分框架中，使用 `stop_gradient`（记为 $\operatorname{sg}[\cdot]$）可将 Score Centering 写成等价的最小化标量 surrogate loss：

$$
\mathcal{L}_t^{\mathrm{SC}}(\theta)
= -A_t \left(\log p_\theta(y_t \mid h_t) - \sum_{v \in \mathcal{V}} \operatorname{sg}\big[q(v \mid h_t)\big]\,\log p_\theta(v \mid h_t)\right)
$$

对 $\theta$ 求负梯度 $-\nabla_\theta \mathcal{L}_t^{\mathrm{SC}}(\theta)$ 恰好还原 $A_t(s_{y_t} - \bar{s}_q)$。在 logit 空间求梯度上升方向时，$\mathbf{p}_\theta$ 项发生代数抵消：

$$
-\nabla_{\mathbf{z}_t}\mathcal{L}_t^{\mathrm{SC}}(\theta)
= A_t \big((\mathbf{e}_{y_t} - \mathbf{p}_\theta) - (\mathbf{q} - \mathbf{p}_\theta)\big)
= A_t \big(\mathbf{e}_{y_t} - \mathbf{q}(\cdot \mid h_t)\big)
$$

![训推失配下的 Mean-Score Drift 形成路径与 Score Centering 加性去偏机制](./assets/score-centering-drift-mechanism.svg)

下表区分了三类常被混淆的去偏与降方差机制：

| 机制 | 操作对象与形式 | On-Policy 作用 | Off-Policy ($q \neq p_\theta$) 作用 | 是否需要 Critic |
| :--- | :--- | :--- | :--- | :---: |
| **Reward Baseline / GRPO 组去均值** | 标量 advantage $A_i = R_i - \bar{R}_{\text{group}}$ | 降低方差，不改期望方向 | 只令根节点均值近零，无法消除中间前缀漂移 | 否（状态价值 baseline $V^q(h_t)$ 需要） |
| **Importance Sampling（IS / TIS / MIS）** | 随机乘性权重 $w(r_{y_t}) s_{y_t}$ | 恒为 $1$（无操作） | 精确 IS 可去偏但方差易发散，截断或掩码后重新引入漂移 | 否 |
| **Score Centering（SC）** | 确定性加性修正 $s_{y_t} - \mathbb{E}_q[s_v]$ | 恒为 $0$（无操作） | 精确消除每个前缀的均值漂移，保留 $\operatorname{Cov}_q(A, s_{y_t})$ | 否 |

> [!NOTE] 与精确状态价值 baseline 的联系
> 如果存在理想的逐前缀 Critic $V^q(h_t) = \mathbb{E}_q[A \mid h_t]$，使用 $A - V^q(h_t)$ 也能在期望上令漂移项归零。但在长思维链任务中，训练高精度逐 token Critic 开销大，且会引入自举误差。Score Centering 直接对离散词表的下一 token 分布显式求和，无需训练 Critic 就获得了与理想前缀 baseline 等价的零漂移期望更新。

### 2.2 与重要性采样的正交组合（Weighted Score Centering）

未截断的精确 token 级重要性采样权重 $r_v = p_v / q_v$ 同样满足 $\mathbb{E}_q[r_v s_v] = \sum_v p_v s_v = \mathbf{0}$。但它的方差随卡方散度放大，稀有 token 处 $q_v \approx 0$ 会让单点比值急剧飙升。因此工程实现常对 $r_v$ 施加截断或掩码函数 $w_v = f(r_v)$。

常见规则有三类。Truncated IS（TIS）取 $f_{\mathrm{TIS}}(r) = \min(r, C)$，论文默认 $C = 2.0$。Masked IS（MIS / IcePop）取 $f_{\mathrm{MIS}}(r) = r \cdot \mathbb{I}[r \in [C_{\min}, C_{\max}]]$，论文默认区间为 $[0.5, 5.0]$。PPO-Clip 的等价权重按 advantage 符号在未裁剪区取 $w = r$，触发裁剪或 dual-clip 时取 $w = 0$。

只要 $f(r) \neq r$，加权平均 score 向量 $\sum_v q_v w_v s_v$ 就会重新偏离零，漂移随之复发。反过来，纯 Score Centering 能把漂移归零，但剩余学习信号仍是采样分布下的协方差 $\operatorname{Cov}_q(A, s_{y_t})$，而不是目标分布下的 $\operatorname{Cov}_{p_\theta}(A, s_{y_t})$。在高异步 staleness 下，这种协方差分布偏差会拖慢甚至破坏收敛。

IS 是乘性修正，SC 是加性修正，两者可以正交组合。做法是先对 score 乘上截断或掩码权重 $w_v = f(r_v)$，再减去该加权 score 在 $q$ 下的期望，对应 `arXiv:2609.20807` Eq. 9：

$$
g_t^{\mathrm{WSC}}(\theta)
= A_t \left(w_{y_t}\, s_{y_t} - \sum_{v \in \mathcal{V}} q_v\, w_v\, s_v\right)
$$

对应的最小化标量 surrogate loss 为：

$$
\mathcal{L}_t^{\mathrm{WSC}}(\theta)
= -A_t \left(\operatorname{sg}[w_{y_t}]\,\log p_\theta(y_t \mid h_t) - \sum_{v \in \mathcal{V}} \operatorname{sg}[q_v w_v]\,\log p_\theta(v \mid h_t)\right)
$$

两个极端情形验证了该公式的自洽性。令 $f(r) \equiv 1$ 时，公式退化为纯 Score Centering。令 $f(r) = r$ 即无截断精确 IS 时，$q_v w_v = p_v$，中心化项 $\sum_v p_v s_v = \mathbf{0}$ 自动消失。

这种组合将方差控制与漂移消除分开。TIS / MIS / PPO-Clip 限制离群比率方差并把协方差分布拉近 $p_\theta$，Score Centering 则清零截断或掩码残留的加权漂移。

### 2.3 Logit 饱和缺失与 Sampler–Learner KL 正则

回到 §2.1 推导的纯 SC logit 空间上升方向：

$$
-\nabla_{\mathbf{z}_t}\mathcal{L}_t^{\mathrm{SC}}(\theta) = A_t(\mathbf{e}_{y_t} - \mathbf{q})
$$

公式右侧消去了训练器自身的概率 $\mathbf{p}_\theta$。在长程或多步异步训练中，这会带来一个副作用：训练器失去了 softmax 自饱和刹车机制。

在普通 on-policy 梯度 $A_t(\mathbf{e}_{y_t} - \mathbf{p}_\theta)$ 中，一旦好动作的概率 $p_\theta(y_t)$ 升至 $0.99$，推动系数 $1 - p_\theta(y_t)$ 会自动降到 $0.01$。在纯 SC 中，即使 $p_\theta(y_t)$ 已经远高于滞后采样器的 $q(y_t)$，只要同一批滞后数据还在参与更新，梯度仍按恒定的 $1 - q(y_t)$ 持续外推。策略因此容易相对行为策略 $q$ 过冲发散。

把 $\mathbb{E}_{v \sim q}[\log p_\theta(v \mid h_t)] = -D_{\mathrm{KL}}(q \| p_\theta) - H(q)$ 代入最小化损失 $\mathcal{L}_t^{\mathrm{SC}}(\theta)$，可以直接看出 SC 与 KL 正则的符号差别：

$$
\mathcal{L}_t^{\mathrm{SC}}(\theta)
= -A_t \log p_\theta(y_t \mid h_t)
\;-\; A_t\, D_{\mathrm{KL}}\big(\operatorname{sg}[q(\cdot \mid h_t)] \,\|\, p_\theta(\cdot \mid h_t)\big)
+ \mathrm{const}(\theta)
$$

> [!WARNING] 区分随 advantage 变号的 SC 项与恒正的无权 KL 正则
> 上式中的 $-A_t D_{\mathrm{KL}}(q \| p_\theta)$ 随 advantage 变号。当 $A_t > 0$ 时它推离 $q$ 以抵消向采样器的隐式蒸馏，当 $A_t < 0$ 时它拉向 $q$ 以抵消负样本的反向 KL 排斥。该项只负责零漂移去偏，无法构成始终将 $p_\theta$ 锚定在 $q$ 附近的信任域。高 staleness 下需单独叠加不乘 $A_t$ 的恒正 Sampler–Learner KL 项。

为了在异步高 staleness 下恢复信任域，两项后续公开工作都在 SC 之上叠加了**不乘 advantage $A_t$、系数恒正的 Sampler–Learner KL 正则**。该正则直接锚定当前采样器 $q$，不需要额外维护静态参考模型 $\pi_{\mathrm{ref}}$。

#### Regularized Score Centering（RSC，`arXiv:2611.21791`）

RSC 在 SC 或 SC + TIS 目标上叠加反向 KL 惩罚 $\beta D_{\mathrm{KL}}(p_\theta(\cdot \mid h_t) \| q(\cdot \mid h_t))$。论文理论分析指出，在固定逐 token 对数比半径约束下，无 KL 正则的 SC 为控制长度为 $H$ 的序列概率比，需要半径 $r = O(1/H)$，收敛轮次随序列长度线性增长至 $O(H\log(N/\epsilon))$。

加入反向 KL 惩罚后，目标差距直接约束策略距离，从而消除了收敛轮次对序列长度的线性恶化。在 AppWorld、BabyAI、WebShop 与异步 SWE 等长程智能体基准上，该方法取得了更高的样本效率。

#### Tinker `StableReinforce`（Thinking Machines Lab 公开文档）

Tinker 平台的 `loss_fn="stable_reinforce"` 在采样端通过 `record_stability_info=True` 记录服务端 provenance 信息，并在训练端叠加无权前向 KL 项 $\beta \widehat{D}_{\mathrm{KL}}(q \| p_\theta)$，默认 `kl_coeff = 0.01` 且无需参考模型。平台提供两种单样本估计器。

默认的 `k1` 估计器定义为 $\widehat{D}_{\mathrm{KL}} = \log q(y_t) - \log p_\theta(y_t)$，梯度为 $-\beta \nabla_\theta \log p_\theta(y_t)$。它的梯度权重恒定，不会因 $q(y_t)$ 极小而爆炸，适合强量化或高滞后场景。

`k3` 即 Schulman 估计量，令 $r_t = p_\theta(y_t) / q(y_t)$，定义为 $\widehat{D}_{\mathrm{KL}} = r_t - 1 - \log r_t \ge 0$，梯度为 $\beta(r_t - 1)\nabla_\theta \log p_\theta(y_t)$。它在 $p_\theta = q$ 时单步梯度方差为零，但当 $p_\theta \gg q$ 时，线性因子 $r_t$ 会迅速放大梯度。

此处需要明确证据边界：Tinker 公开文档披露了 `record_stability_info=True`、`SampledProvenanceSpan` 与 `k1` / `k3` Sampler–Learner KL 的接口和公式，但**并未公开其服务端去偏项的具体近似算法**。

## 3. 可计算近似：Top-k 尾部重标定与蒙特卡洛估计

### 3.1 全词表存储瓶颈与 Top-k + Tail 尾部消去

直接计算全词表精确 Score Centering 会触发严重的存储与通信瓶颈。`arXiv:2609.20807` §6.1 给出了量化估算。Qwen3 词表规模约为 $152\text{K}$，以 FP32 保存单个 token 的全词表对数概率需要约 `608 KB`。一个包含 `1024` 条轨迹、每条 `32K` token 的批次，仅保存采样器全词表分布就需要约 **`20 TB`** 内存与传输带宽。

论文提出了 **Top-$k$ + Tail 尾部重标定近似**。推理引擎在每个解码步仅回传概率最高的 $k$ 个 token 集合 $H$（默认 $k = 128$）及其**未重新归一化**的对数概率 $\log q_v$，外加实际采样 token $y_t$ 的标量对数概率 $\log q_{y_t}$。即使 $y_t \notin H$，也必须保存 $\log q_{y_t}$。对于未记录的长尾集合 $T = \mathcal{V} \setminus H$，算法借用训练器尾部形状并按尾部总质量比 $\rho$ 重标定，构造近似采样分布 $\hat{q}$：

$$
\hat{q}_v =
\begin{cases}
q_v, & v \in H \\
\rho\, p_v, & v \in T
\end{cases}
\qquad
\rho = \frac{\max\!\big(1 - \sum_{v \in H} q_v,\; \varepsilon\big)}{\max\!\big(1 - \sum_{v \in H} p_v,\; \varepsilon\big)}
$$

其中 $\varepsilon = 10^{-6}$ 用于防止除零。在尾部集合 $T$ 上，所有十几万个 token 共享同一个常数重要性比 $\hat{r}_v = p_v / \hat{q}_v = 1/\rho$。记尾部等效缩放因子 $\alpha := \rho\, f(1/\rho)$，利用训练器全词表零均值恒等式 $\sum_{v \in T} p_v s_v = -\sum_{v \in H} p_v s_v$，全词表加权期望立即坍缩为仅对 $k$ 个头部 token 求和，见 `arXiv:2609.20807` Eq. 11–12：

$$
\begin{aligned}
\mathbb{E}_{\hat{q}}[\hat{w}_{y_t} s_{y_t}]
&= \sum_{v \in H} q_v w_v s_v + \alpha \sum_{v \in T} p_v s_v \\
&= \sum_{v \in H} q_v w_v s_v + \alpha \left(\underbrace{\sum_{v \in \mathcal{V}} p_v s_v}_{=\,\mathbf{0}} - \sum_{v \in H} p_v s_v\right) \\
&= \sum_{v \in H} \big(q_v w_v - \alpha\, p_v\big)\, s_v
\end{aligned}
$$

对应的通用 Top-$k$ + Tail 标量 surrogate loss 写为：

$$
\mathcal{L}_t^{\mathrm{WSC\text{-}top}k}(\theta)
= -A_t \left(\operatorname{sg}[w_{y_t}]\,\log p_\theta(y_t \mid h_t) - \sum_{v \in H} \operatorname{sg}\big[q_v w_v - \alpha\, p_v\big]\,\log p_\theta(v \mid h_t)\right)
$$

> [!TIP] SC + TIS 的无除零数值安全写法
> 当权重规则为 TIS 即 $f(r) = \min(r, C)$ 时，直接计算 $1/\rho$ 与 $p_v / q_v$ 在极低概率处容易上溢。改用恒等变形：
> $$\alpha = \rho \min\!\left(\frac{1}{\rho},\, C\right) = \min(\rho C,\, 1), \qquad q_v w_v = q_v \min\!\left(\frac{p_v}{q_v},\, C\right) = \min(p_v,\, C q_v)$$
> 该写法全程消除 $1/\rho$ 与 $p_v / q_v$ 除法，且 $\alpha$ 严格落在 $[0, 1]$ 内。当 $C \to \infty$ 时，$\alpha \to 1$ 且 $q_v w_v \to p_v$，残差精确归零。官方仓库 [`martin-marek/score-centering`](https://github.com/martin-marek/score-centering)（核对 commit `fdca22b`，`losses.py`）则统一在对数域通过 `log_mass(log_p, log_q, ...)` 计算 $\log(q \cdot w(p/q))$，同样规避了比值溢出。

关于近似误差与耗时，`arXiv:2609.20807` §6.4 与 §6.1 报告了两组实测数据。在质量覆盖与消融方面，$k = 128$ 时头部平均覆盖超过 `99.9%` 的采样器概率质量。即便在最严苛的 30B INT8 W/A + INT4 KV 场景下，平均覆盖率也达到 `99.45%`，最差批次为 `95.8%`。$k = 32$ 与 $k = 128$ 在所有测试设置中均与全词表精确 SC 持平。

在额外耗时方面，作者在 `models/topk.py` 中用自定义 JAX 解码器配合 32 步环形缓冲压缩，在匹配硬件上将 0.6B 与 30B 模型在 $k = 128$ 下的总耗时增量控制在基线的 `1%` 以内。需注意，该 `< 1%` 结论尚未在 vLLM 或 SGLang 上直接复测，实际吞吐仍取决于推理引擎的 top-$k$ 序列化与网络传输实现。

### 3.2 截断采样支持集对齐与独立蒙特卡洛（MC-M）近似

Top-$k$ + Tail 依赖一条前提：推理引擎未截断采样空间，即 `top_p = 1.0, top_k = -1`，因此尾部可用训练器全词表分布近似。一旦线上开启 `top_p < 1.0` 或有限 `top_k`，采样器在截断支持集 $S$ 之外的概率严格为 $0$，继续沿用全词表尾部模型会引入偏差。工程上有两条应对路径。

#### 路径 A：完整支持集回执与重归一化（`verl` 实现）

开源 [`verl-project/verl`](https://github.com/verl-project/verl)（核对主干 commit `6e278ed7f1`，`verl/trainer/ppo/score_centering.py`）没有依赖「头部概率和接近 1」做启发式猜测，而是引入推理引擎签发的逐 token 布尔回执 `rollout_support_complete`。

当 vLLM 或 SGLang 1.0.0 确认返回的候选集合已完整覆盖截断支持集 $S$ 时，训练侧调用 `score_centering_support_correction`。该函数将训练策略在 $S$ 上重归一化为 $p^S = p / p(S)$，计算精确支持集残差 $\operatorname{sg}[q w - (\sum_S q w)p^S]\log p^S$，同时从被采样 token 的对数概率中减去 $\log p(S)$。若缺少完整覆盖回执，系统自动回退到标准全词表 Top-$k$ + Tail 近似，不把不完整截断集合当作完整支持集处理。

#### 路径 B：独立辅助样本蒙特卡洛估计（MC-$M$）

`arXiv:2611.21791` 的 RSC 实验采用了另一条无需回传 top-$k$ 概率向量的路径。在每个解码前缀 $h_t$，采样器从同一截断后行为分布 $q_{\mathrm{eff}}(\cdot \mid h_t)$ 中，与实际采样动作 $y_t$ **严格独立地**额外抽取 $M$ 个辅助 token $b_{t,1}, \dots, b_{t,M} \stackrel{\text{i.i.d.}}{\sim} q_{\mathrm{eff}}(\cdot \mid h_t)$，构造无偏估计量：

$$
\mathcal{L}_t^{\mathrm{SC\text{-}MC\text{-}}M}(\theta)
= -A_t \left(\log p_\theta(y_t \mid h_t) - \frac{1}{M}\sum_{m=1}^{M} \log p_\theta(b_{t,m} \mid h_t)\right)
$$

展开 $\log p_\theta(v \mid h_t) = z_{t,v} - \log Z(\mathbf{z}_t)$ 后，配分函数对数 $\log Z(\mathbf{z}_t)$ 一正一负精确抵消：

$$
\log p_\theta(y_t \mid h_t) - \frac{1}{M}\sum_{m=1}^{M} \log p_\theta(b_{t,m} \mid h_t)
= z_{t, y_t} - \frac{1}{M}\sum_{m=1}^{M} z_{t, b_{t,m}}
$$

对纯 SC 而言，该写法具备三项系统特性。第一，它对任意 `top_p`、`top_k`、`min_p` 截断采样均保持零偏差，无需掩码重放。第二，每个 token 只需回传 $M$ 个整数 ID，总计 `4M` 字节。以 $M=8$ 为例，单 token 载荷仅占 `32 B/token`，相比 Top-128 的 `1024 B/token` 缩小超过一个数量级。第三，纯 SC 项本身无需执行全词表 softmax。

它的代价是引入额外的蒙特卡洛方差。记条件 score 协方差为 $\Sigma_q$，条件方差增加 $\frac{\mathbb{E}[A_t^2 \mid h_t]}{M}\Sigma_q$，总方差约放大 $1 + 1/M$ 倍，例如 $M = 8$ 时增加约 $12.5\%$。此外，若要叠加依赖 $q_v$ 的 TIS 或 MIS 权重，采样器仍需附带回传辅助样本的采样概率。

> [!WARNING] MC-$M$ 的独立性约束
> 辅助样本 $b_{t,1:M}$ 必须与实际执行的 $y_t$ 及轨迹 advantage $A_t$ 条件独立，严禁把 $y_t$ 混入辅助集合。如果误设 $b_{t,1} = y_t$，差值会收缩为 $\frac{M-1}{M}\big(\log p_\theta(y_t) - \frac{1}{M-1}\sum_{m \ge 2}\log p_\theta(b_{t,m})\big)$，带来系统性的 $1 - 1/M$ 梯度缩放偏差，在 $M=1$ 时梯度直接归零。采样器应使用独立随机抽样生成辅助集合，并与 $y_t$ 分字段存储。

| 对比维度 | 全词表精确 SC | Top-$k$ + Tail（`arXiv:2609.20807`） | 独立辅助样本 MC-$M$（`arXiv:2611.21791`） |
| :--- | :--- | :--- | :--- |
| **每 token 回传载荷** | $|\mathcal{V}| \times 4\text{ B} \approx 608\text{ KB}$（$152\text{K}$ 词表） | $8k\text{ B}$（$k=128$ 约 `1 KB`，$k=32$ 约 `256 B`） | $4M\text{ B}$（仅 ID，$M=8$ 约 `32 B`，$M=32$ 约 `128 B`） |
| **数学偏差** | 严格为 $0$ | 尾部近似引入极微偏差，截断采样需支持集对齐 | 全词表与任意截断采样下均严格为 $0$ |
| **梯度方差** | 基准（$1.0\times$） | 基准（确定性头部求和） | 约 $(1 + 1/M)\times$（随 $M$ 增大收敛至基准） |
| **训练侧词表开销** | 全词表 softmax + 反传 | 需全词表归一化求 $\log Z$（可用序列分块压低显存） | 纯 SC 项抵消 $\log Z$，叠加 KL 或 TIS 时仅主项算常规 CE |
| **与 TIS / MIS 组合** | 原生支持 | 原生零方差支持（直接用头部 $q_v$ 算 $w_v$） | 需额外回传辅助样本 $\log q(b_{t,m})$ |

## 4. 开源 RL 栈工程集成：verl、Megatron-Core 与 ChunkLoss

把 Score Centering 接入分布式 RL 引擎时，难点不在损失公式，而在采样器载荷传输、张量并行 TP 词表分片下的稀疏 log-prob 归约，以及长序列 FP32 词表激活显存控制。

![Top-k 尾部重标定近似与 Vocab-Parallel 分块前反向集成数据流](./assets/score-centering-topk-vocab-parallel-flow.svg)

### 4.1 通信与显存分析：Vocab-Parallel 稀疏 Log-Prob 与序列分块

在 Megatron-LM 和 Megatron-Core 中，LM Head 输出的词表分片 logits 形状为 `[N, V_local]`，其中 $V_{\text{local}} = |\mathcal{V}|/\text{TP}$。如果直接对整段长序列做常规 `log_softmax` 再 `gather` 头部 $k$ 个 token，autograd 会把整张 FP32 概率表保留到反向结束。以 $N = 32{,}768$、$V_{\text{local}} = 37{,}984$（对应 $V=151{,}936,\ \text{TP}=4$）计算，单张 FP32 词表张量就占用 **`4.64 GiB`** 显存。

#### 有界 FP32 工作区与 3-AR 前向 / 0-AR 反向

[`verl-project/verl`](https://github.com/verl-project/verl)（PR `#8010` 合并 `8718ca30a3`，主干 `6e278ed7f1`）在 `verl/trainer/ppo/score_centering.py` 中实现了自定义分块算子 `_TopKLogProbsFromLogits`，同时压低显存与 TP 通信。

前向按 `TOPK_LOG_PROB_CHUNK_SIZE = 4096` 沿序列轴切块。算子每块将本地 logits 升宽到 FP32 完成归约，随即释放临时缓冲区。反向仅保存原始低精度 `logits`、`token_ids` 以及每行 2 个标量 `maxima` 和 `denominators`，从而把额外 FP32 工作区封顶在 `chunk_size × V_local × 4 B`。

每个前向序列块执行 3 次小体积 TP All-Reduce。第 1 次执行 `MAX` 归约求全局行最大值 $m$。第 2 次执行 `SUM` 归约拼出跨分片的 $k$ 个目标 logits，非本 rank 持有位置置零。第 3 次执行 `SUM` 归约求全局分母 $Z = \sum_v \exp(z_v - m)$，算出在所有 TP rank 上完全复制的 `train_head_log_probs`。

反向遍历同等大小的序列块，用保存的 `(maxima, denominators)` 瞬时重算局部概率 $p_{\text{local}}$。因为上游梯度 $g \in \mathbb{R}^{N_{\text{chunk}} \times k}$ 在各 TP rank 上完全一致，各 rank 直接原地算出本地词表分片梯度，反向通信次数为 0：

$$
\frac{\partial \mathcal{L}}{\partial z_{\text{local}}}
= -p_{\text{local}} \sum_{j=1}^{k} g_j + \operatorname{scatter\_add}\!\big(g_{\text{owned}}\big)
$$

#### 与 RL ChunkLoss 协同

如果训练栈进一步采用 [RL ChunkLoss 设计与实现](/post/rl-chunkloss-design) 连同原始 BF16 `logits` 一并消除，让尾 PP Stage 不物化全序列 `[N, V_local]` logits，两种分块策略可以直接衔接。

在 ChunkLoss Level 1 分块前向模式下，引擎在每个 `hidden_states` 序列块内运行 LM Head 和 `score_centering_logits_processor`，逐块产出标量 `log_probs` 与 `sc_correction` 后沿序列轴拼接。

在 ChunkLoss Level 2 两遍提前反向模式下，Bypass 模式的 Score Centering 损失写作 $\mathcal{L} = f(\boldsymbol{\ell}, \mathbf{c}_{\mathrm{sc}})$。Pass A 在 `no_grad` 下分块前向，收集全量标量 `log_probs` 与 `sc_correction` 并构造人造叶子，再运行无改动 `ppo_loss` 反向拿到两路逐 token 梯度系数 `(coeff_logp, coeff_sc)`。Pass B 逐块带梯度重算 `hidden_chunk → logits_chunk → (logp, sc_correction)`，对人造标量 $\sum (c_t^\ell \hat{\ell}_t + c_t^{\mathrm{sc}} \hat{c}_{\mathrm{sc},t})$ 立即反向并释放该块全部词表张量。

### 4.2 开源生态支持现状与工程检查清单

多个开源 LLM RL 框架已合入 Score Centering，均以 `arXiv:2609.20807` 的 Top-$k$ + Tail 为核心基线：

| 开源项目 | 核验记录 | 核心实现与配置特征 |
| :--- | :--- | :--- |
| **`martin-marek/score-centering`** | commit `fdca22b` | 论文官方 JAX 实现。`losses.py` 对 `hidden` 按 `chunk=128` 做 `jax.checkpoint` 重算，支持纯 SC 与任意比率型 IS。`models/topk.py` 用 32 步环形缓冲做局部加全局两级精确 top-$k$ 采集。 |
| **`verl-project/verl`** | PR `#8010` (`8718ca30a3`)<br />main `6e278ed7f1` | V1 Trainer Bypass 模式内置 `bypass_pg_sc`、`bypass_pg_token_tis_sc`、`bypass_pg_token_icepop_sc` 与 `bypass_ppo_clip_sc`。支持 FSDP / VeOmni / Megatron、`vLLM` 与 `SGLang 1.0.0`、`rollout_support_complete` 自动支持集对齐、Triton/TileLang 融合核，以及 `topk_log_probs=128`。 |
| **`THUDM/slime`** | PR `#2405` (`4c4adbbf3d`) | 面向 Megatron-LM + SGLang 合入 Score Centering，支持与 TIS 组合，并在非末 PP Stage 跳过回放张量加载。 |
| **`PrimeIntellect-ai/prime-rl`** | PR `#4176` (`735496e36f`) | 结合有界采样掩码重放与 IcePop + Score Centering，用于大规模异步 MoE RL 训练。 |

在分布式系统上线前，逐项核查以下四条配置与监控项：

1. 强制开启 Bypass 二策略口径，设置 `bypass_mode=true`。Score Centering 消除的是训练策略 $p_\theta$ 与实际采样器 $q$ 之间的偏移，不能用训练引擎重放出的 `old_log_probs` 冒充 $q$。
2. 禁止对 Top-$k$ 概率做局部重归一化。推理引擎必须返回经全词表或完整采样支持集归一化后的原始 `topk_log_probs`。如果误对 $k$ 个候选重新做 `softmax`，会导致 $1 - \sum_{v\in H} q_v \equiv 0$，使尾部重标定失效。
3. 确认 `temperature > 0` 并核对 `label` 移位对齐。SGLang 在极小温度下会退化为贪心解码，同时第 $r$ 个 response token 的采样器 top-$k$ 必须严格对齐预测它的第 `prompt_len - 1 + r` 行 logits。
4. 持续监控核心指标。重点观察 `sc_sampler_head_mass`：$k=128$ 时正常应 `> 0.99`，超过 `1.0001` 说明存在重复 token ID 或错误归一化。对比 `sc_train_head_mass`，若它远低于前者，优先排查序列错位、截断采样未对齐或严重 TIM。同时跟踪 `sc_support_aligned`、`sc_sampler_tail_mass`、`tis/capped_fraction` 与实时 `sampler_trainer_kl`。

## 5. 方法对比、公开实证与局限边界

### 5.1 与主流 Off-Policy RL 稳定化方法对照

| 方法 | 核心修正形态 | 消除 Mean-Score Drift？ | 方差与额外通信 | 适用区间与组合关系 |
| :--- | :--- | :---: | :--- | :--- |
| **普通 GRPO / PPO** | 乘性比率 + 非对称裁剪 | 否（裁剪与中间前缀破坏零均值） | 无额外 top-$k$ 载荷 | 同步或极轻度 TIM |
| **TIS / MIS (IcePop)** | 截断或区间掩码乘性 IS | 否（截断或掩码重引漂移） | 无额外 top-$k$ 载荷，方差可控 | 轻中度 TIM，建议与 SC 叠加 |
| **[SIS](/post/selective-importance-sampling-off-policy-rl)** | 乘性路径上的逐 token 拒绝采样（收紧累计对数偏差上界 $D_{\mathrm{SIS}} \le D$） | 否（拒绝分支仍走截断 IS） | 需 Proposal Top-$K$（$K \approx 10$） | 多 mini-batch 复用与中高 staleness，与加性 SC 正交 |
| **纯 Score Centering** | 加性减除 $\mathbb{E}_q[s_v]$（Top-$k$ + Tail 或 MC-$M$） | **是**（精确或近零） | $8k$ B/tok（Top-$k$）或 $4M$ B/tok（MC-$M$） | 强量化（FP4/INT4 KV）、算子差异与轻中度异步 |
| **SC + TIS / MIS** | 先乘性加权再加性中心化 $\mathbb{E}_q[w_v s_v]$ | **是** | 同上 | **重度异步 staleness** 与量化混合失配的首选组合 |
| **RSC / StableReinforce** | SC（加可选 TIS）+ 无权 Sampler–Learner KL | **是**（且恢复信任域） | 同上（无静态 $\pi_{\mathrm{ref}}$ 显存） | 超长程多轮 Agentic RL 与高滞后异步流水线 |

### 5.2 公开论文实证汇总

在原始论文 **`arXiv:2609.20807`** 中，作者用统一的基础目标隔离各修正项的独立作用。所有对比方法共享 group-centered REINFORCE，不除组内标准差也不做 PPO 裁剪，每条 prompt 采 8 条回复，优化器使用固定学习率 $10^{-2}$ 的 SGD，SC 默认取 $k = 128$。

第一组实验检验受控权重扰动，使用 Qwen3-0.6B-Instruct 在 Countdown 上跑 3 seeds 的 held-out 验证。作者向采样器权重注入固定高斯扰动 $\Delta\theta \sim \mathcal{N}(0, \sigma^2)$，取 $\sigma \in \{0.01, 0.02, 0.05\}$。随着 $\sigma$ 增大，对比方法的坍塌步数依次提前。例如 DPPO 约在第 160、80、20 步崩溃，TIS 在后两档噪声下约在第 180、40 步崩溃。在最大噪声档下，只有 SC 及其与 TIS / MIS 的组合保持稳定。

第二组实验检验量化与高 staleness，同样使用 Qwen3-0.6B-Instruct 在 Countdown 上跑 3 seeds 并记录训练采样准确率。仅对采样器做 INT8 权重、激活与 KV 量化而训练器保持 BF16 时，纯 SC、SC + TIS 与 SC + MIS 表现最好。在采样器**每 64 个训练步才同步一次**的极端滞后设置下，SC + TIS 与 SC + MIS 显著高于纯 SC 和纯 IS。这印证了高 staleness 下的分工：IS 矫正剩余协方差分布，SC 消除截断漂移。

第三组实验在 INTELLECT-2 数学上测试 Qwen3-30B-A3B-Base 的递进量化。最大长度设为 1024，未开启 MoE Router Replay，指标为平滑训练采样准确率：

| 采样器量化配置 | 约 800 步时论文公开观察（训练采样准确率） |
| :--- | :--- |
| **FP8 W/A + FP8 KV**（单 seed） | 失配较轻，未修正 PG 同样稳定在约 `58%`，各强方法曲线接近 |
| **FP8 W/A + FP4 KV**（主方法 3–5 seeds） | PG 在 200 步内崩溃，MIS 后期崩溃，**SC 约 `52%`** 与 TIS 约 `51%` 保持稳定 |
| **INT8 W/A + INT4 KV**（主方法 3–4 seeds） | **SC 达到约 `30%`**，TIS 约 `12%`，其余方法结束时均低于 `5%` |

后续工作 **`arXiv:2611.21791`** 的 RSC 将 SC + TIS 与反向 KL 正则结合，在长程多轮智能体与异步软件工程任务上评估。RSC + TIS 在全部 6 项智能体基准上取得最高评测成绩，其中 AppWorld 提升 `14.3%`，BabyAI 达到最强对比方法的 `9.9×`。

### 5.3 局限性与不适用边界

引入 Score Centering 前需要考虑五条工程与理论边界。

第一，采样器侧存在额外工程契约。推理引擎必须按解码步回传 top-$k$ 候选及 `rollout_support_complete` 回执，或回传独立辅助样本。这增加了跨进程序列化、缓冲存储与序列对齐的复杂度。

第二，纯 SC 不改变协方差的采样分布。当策略滞后数十步时，$\operatorname{Cov}_q(A, s)$ 与 $\operatorname{Cov}_{p_\theta}(A, s)$ 差异扩大，单独使用纯 SC 仍会退化，必须组合 TIS / MIS 或 Sampler–Learner KL。

第三，加性去偏无法恢复零支撑区域。如果采样器因量化退化或分布坍塌采不到高 reward 轨迹，Score Centering 只能防止漂移破坏现有能力，无法替代探索或更高精度的采样策略。

第四，纯 SC 缺少 logit 饱和约束。在高异步或大步长更新下，策略可能相对采样器过冲，需配合无权 Sampler–Learner KL（`kl_coeff` 常从 `0.01` 起测）或合理的权重同步频率。

第五，原论文实证具有代理性质。`arXiv:2609.20807` 的主体消融有意用 512 / 1024 短序列加人为放大的极端失配，作为轻度失配加超长程训练的代理。生产长思维链训练仍应优先对齐训推精度、保持高频权重同步，并按需开启 MoE Router Replay。

## 6. 最小可验证参考实现与数值测试

### 6.1 PyTorch 核心原语（Top-k + Tail、MC-M 与分块 Vocab-Parallel）

下面的独立模块实现了三组核心原语。`topk_score_centering_loss` 支持纯 SC 与无除零 SC + TIS，严格隔离梯度。`mc_score_centering_loss` 实现独立辅助样本的 $\log Z$ 抵消及 `k1` / `k3` 无权前向 KL。`VocabParallelTopKLogProbs` 实现遵循 `verl` 模式的序列分块 3-AR 前向与 0-AR 反向自定义算子。

```python title="score_centering_core.py"
from __future__ import annotations

import math
from typing import Literal

import torch
import torch.distributed as dist


def topk_score_centering_loss(
    logp: torch.Tensor,          # [B, T] 训练策略对采样 token y_t 的 log_prob（需梯度）
    logq: torch.Tensor,          # [B, T] 采样策略对 y_t 的 log_prob（即使 y_t 不在 top-k 也需提供）
    head_logp: torch.Tensor,     # [B, T, K] 训练策略对采样器 top-K 候选的 log_prob（需梯度）
    head_logq: torch.Tensor,     # [B, T, K] 采样器未重归一化的 top-K log_prob
    advantages: torch.Tensor,    # [B, T] 优势 A_t
    response_mask: torch.Tensor, # [B, T] 有效 response token 掩码
    tis_cap: float | None = 2.0, # None -> 纯 SC；正有限值 -> 无除零 SC + TIS
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Top-K + Tail Score Centering（支持纯 SC 与 SC + TIS 组合，在 FP32/FP64 下计算）。"""
    if tis_cap is not None and (not math.isfinite(tis_cap) or tis_cap <= 0.0):
        raise ValueError(f"tis_cap must be positive and finite or None, got {tis_cap}")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must be in (0, 1), got {eps}")

    valid = response_mask > 0
    dtype = torch.float64 if logp.dtype == torch.float64 else torch.float32
    lp = logp.to(dtype).masked_fill(~valid, 0.0)
    lq = logq.detach().to(dtype).masked_fill(~valid, 0.0)
    adv = advantages.detach().to(dtype).masked_fill(~valid, 0.0)
    hp = head_logp.to(dtype).masked_fill(~valid.unsqueeze(-1), 0.0)
    hq = head_logq.detach().to(dtype).masked_fill(~valid.unsqueeze(-1), 0.0)

    valid_tokens = valid.float().sum().clamp_min(1.0)
    metrics: dict[str, float] = {}

    # 1. 主项 detached 权重：纯 SC 恒为 1；SC+TIS 使用截断比率 min(p/q, C)
    if tis_cap is None:
        weight = torch.ones_like(lp)
    else:
        log_ratio = lp.detach() - lq
        weight = log_ratio.clamp_max(math.log(tis_cap)).exp()
        metrics["tis/weight_mean"] = (weight.masked_fill(~valid, 0.0).sum() / valid_tokens).item()
        metrics["tis/capped_fraction"] = (
            ((log_ratio > math.log(tis_cap)) & valid).float().sum() / valid_tokens
        ).item()

    # 2. 头部残差严格在 no_grad 下计算，禁止梯度流入 rho / alpha / residual
    with torch.no_grad():
        p_head = hp.exp().masked_fill(~valid.unsqueeze(-1), 0.0)
        q_head = hq.exp().masked_fill(~valid.unsqueeze(-1), 0.0)
        p_mass = p_head.sum(dim=-1)
        q_mass = q_head.sum(dim=-1)
        if ((p_mass > 1.0001) & valid).any() or ((q_mass > 1.0001) & valid).any():
            raise ValueError("Head probability mass > 1.0001; check duplicate IDs or renormalization.")

        rho = (1.0 - q_mass).clamp_min(eps) / (1.0 - p_mass).clamp_min(eps)
        if tis_cap is None:
            residual = q_head - rho.unsqueeze(-1) * p_head
        else:
            # 无除零变形：alpha = min(rho * C, 1), q_v * w_v = min(p_v, C * q_v)
            alpha = (rho * tis_cap).clamp_max(1.0)
            qw = torch.minimum(p_head, tis_cap * q_head)
            residual = qw - alpha.unsqueeze(-1) * p_head
        residual = residual.masked_fill(~valid.unsqueeze(-1), 0.0)

    # 3. L = -A * (sg[w_y] * log p(y) - sum_{v in H} sg[residual_v] * log p(v))
    correction = (residual * hp).sum(dim=-1)
    per_token_loss = (-adv * weight * lp + adv * correction).masked_fill(~valid, 0.0)

    metrics["sc/sampler_head_mass"] = (q_mass.masked_fill(~valid, 0.0).sum() / valid_tokens).item()
    metrics["sc/train_head_mass"] = (p_mass.masked_fill(~valid, 0.0).sum() / valid_tokens).item()
    metrics["sc/correction_abs_mean"] = (
        correction.detach().abs().masked_fill(~valid, 0.0).sum() / valid_tokens
    ).item()
    return per_token_loss, metrics


def mc_score_centering_loss(
    sampled_logits: torch.Tensor,   # [B, T] 实际采样 token 的原始 logit（需梯度）
    shadow_logits: torch.Tensor,    # [B, T, M] M 个独立辅助样本的原始 logit（需梯度）
    advantages: torch.Tensor,       # [B, T]
    response_mask: torch.Tensor,    # [B, T]
    logp: torch.Tensor | None = None,
    logq: torch.Tensor | None = None,
    kl_coeff: float = 0.01,
    kl_estimator: Literal["k1", "k3"] = "k1",
) -> tuple[torch.Tensor, dict[str, float]]:
    """独立辅助样本 MC-M Score Centering + 可选无权 Sampler-Learner 前向 KL。"""
    if kl_coeff < 0.0:
        raise ValueError(f"kl_coeff must be >= 0, got {kl_coeff}")

    valid = response_mask > 0
    dtype = torch.float64 if sampled_logits.dtype == torch.float64 else torch.float32
    adv = advantages.detach().to(dtype).masked_fill(~valid, 0.0)
    z_y = sampled_logits.to(dtype).masked_fill(~valid, 0.0)
    z_b_mean = shadow_logits.to(dtype).mean(dim=-1).masked_fill(~valid, 0.0)

    # 配分函数对数 log Z(z_t) 在 (z_y - mean(z_b)) 中精确抵消
    total_loss = -adv * (z_y - z_b_mean)
    valid_tokens = valid.float().sum().clamp_min(1.0)
    metrics: dict[str, float] = {
        "sc/mc_logit_gap_abs_mean": (
            (z_y - z_b_mean).detach().abs().masked_fill(~valid, 0.0).sum() / valid_tokens
        ).item(),
    }

    if kl_coeff > 0.0:
        if logp is None or logq is None:
            raise ValueError("logp and logq are required when kl_coeff > 0.")
        lp = logp.to(dtype).masked_fill(~valid, 0.0)
        lq = logq.detach().to(dtype).masked_fill(~valid, 0.0)
        log_r = (lp - lq).clamp(-20.0, 20.0)
        if kl_estimator == "k1":
            kl_term = -log_r
        elif kl_estimator == "k3":
            kl_term = torch.expm1(log_r) - log_r
        else:
            raise ValueError(f"Unsupported kl_estimator: {kl_estimator!r}")
        total_loss = total_loss + kl_coeff * kl_term
        metrics["kl/sampler_learner"] = (
            kl_term.detach().masked_fill(~valid, 0.0).sum() / valid_tokens
        ).item()

    return total_loss.masked_fill(~valid, 0.0), metrics


class VocabParallelTopKLogProbs(torch.autograd.Function):
    """分块 VocabParallel 稀疏 log-prob 算子（前向 3 次 all-reduce，反向 0 通信）。"""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,          # [N, V_local]
        token_ids: torch.Tensor,       # [N, K] 全局 token ID
        chunk_size: int = 4096,
        tp_group: dist.ProcessGroup | None = None,
    ) -> torch.Tensor:
        n, vocab_local = logits.shape
        world = dist.get_world_size(tp_group) if tp_group is not None else 1
        rank = dist.get_rank(tp_group) if tp_group is not None else 0
        vocab_start = rank * vocab_local
        chunk_size = chunk_size if chunk_size > 0 else max(n, 1)

        ids = token_ids.long()
        if ((ids < 0) | (ids >= vocab_local * world)).any():
            raise ValueError("Token ID outside global vocabulary range.")

        out = torch.empty(ids.shape, device=logits.device, dtype=torch.float32)
        maxima = torch.empty((n, 1), device=logits.device, dtype=torch.float32)
        denoms = torch.empty((n, 1), device=logits.device, dtype=torch.float32)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            row_max = work.max(dim=-1, keepdim=True).values
            if world > 1:
                dist.all_reduce(row_max, op=dist.ReduceOp.MAX, group=tp_group)

            local_ids = ids[start:end] - vocab_start
            owned = (local_ids >= 0) & (local_ids < vocab_local)
            safe_ids = local_ids.clamp(0, vocab_local - 1)
            gathered = work.gather(-1, safe_ids).masked_fill(~owned, 0.0)
            if world > 1:
                dist.all_reduce(gathered, op=dist.ReduceOp.SUM, group=tp_group)

            work.sub_(row_max).exp_()
            denom = work.sum(dim=-1, keepdim=True)
            if world > 1:
                dist.all_reduce(denom, op=dist.ReduceOp.SUM, group=tp_group)

            out[start:end] = (gathered - row_max) - denom.log()
            maxima[start:end] = row_max
            denoms[start:end] = denom
            del work

        ctx.save_for_backward(logits, ids, maxima, denoms)
        ctx.chunk_size = chunk_size
        ctx.vocab_start = vocab_start
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        logits, ids, maxima, denoms = ctx.saved_tensors
        n, vocab_local = logits.shape
        grad_logits = torch.empty_like(logits)

        for start in range(0, n, ctx.chunk_size):
            end = min(start + ctx.chunk_size, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            work.sub_(maxima[start:end]).exp_().div_(denoms[start:end])

            g = grad_output[start:end].float()
            work.mul_(-g.sum(dim=-1, keepdim=True))
            local_ids = ids[start:end] - ctx.vocab_start
            owned = (local_ids >= 0) & (local_ids < vocab_local)
            safe_ids = local_ids.clamp(0, vocab_local - 1)
            work.scatter_add_(-1, safe_ids, g.masked_fill(~owned, 0.0))
            grad_logits[start:end] = work.to(logits.dtype)
            del work

        return grad_logits, None, None, None
```

### 6.2 数值不变量离线验证（无 GPU / 纯 NumPy 可运行）

下面的独立验证脚本构造可控失配分布 $q \neq p_\theta$，无需 PyTorch 或 GPU 即可验证四条数学不变量：

1. 在常数非负 reward（$A \equiv +1.0$）和常数负 reward（$A \equiv -3.0$）下，普通策略梯度存在显著 Mean-Score Drift（`> 0.1`），精确 Score Centering 与 SC + TIS 的期望梯度漂移归零（`< 1e-12`）。
2. Top-$k$ + Tail 的梯度近似误差随 $k$ 增大单调递减并在 $k = V$ 时归零，且在相同 $k$ 下优于丢弃尾部的朴素截断。
3. 通过中心有限差分与解析反传交叉验证，stop-gradient 标量损失 $\mathcal{L}^{\mathrm{WSC\text{-}top}k}$ 的反向梯度与解析公式 $A\big(w(r_{y_t}) s_{y_t} - \sum_{v \in H}(q_v w_v - \alpha p_v) s_v\big)$ 逐元素一致。
4. 模拟 `TP = 4` 分片下的 3-AR 前向与 0-AR 反向，Vocab-Parallel 分块算子的输出和梯度与单卡全词表参考严格对齐。

<details><summary>展开查看完整 NumPy 数值验证脚本（可直接执行 python3 verify_score_centering.py）</summary>

```python title="verify_score_centering.py"
from __future__ import annotations

import numpy as np


def log_softmax(z: np.ndarray) -> np.ndarray:
    m = np.max(z, axis=-1, keepdims=True)
    shifted = z - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def wsc_topk_loss_and_grad(
    z_train: np.ndarray,
    logq_all: np.ndarray,
    y_idx: int,
    head_ids: np.ndarray,
    advantage: float,
    tis_cap: float | None = None,
    eps: float = 1e-6,
    with_tail_model: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """返回 (标量损失, 标量损失对 z_train 的精确反传梯度, 直接按解析 score 公式算出的梯度)。"""
    logp_all = log_softmax(z_train)
    p_all = np.exp(logp_all)
    q_all = np.exp(logq_all)

    # Detached 权重与残差系数（严格视作常数）
    if tis_cap is None:
        w_y = 1.0
    else:
        w_y = float(np.exp(min(logp_all[y_idx] - logq_all[y_idx], np.log(tis_cap))))

    p_head = p_all[head_ids]
    q_head = q_all[head_ids]
    if with_tail_model:
        rho = max(1.0 - float(q_head.sum()), eps) / max(1.0 - float(p_head.sum()), eps)
        if tis_cap is None:
            residual = q_head - rho * p_head
        else:
            alpha = min(rho * tis_cap, 1.0)
            residual = np.minimum(p_head, tis_cap * q_head) - alpha * p_head
    else:
        # 对照组：丢弃尾部的朴素截断（会破坏零均值恒等式）
        if tis_cap is None:
            residual = q_head
        else:
            residual = np.minimum(p_head, tis_cap * q_head)

    # 1. Stop-gradient 标量损失 L = -A * (w_y * log p(y) - sum_{v in H} residual_v * log p(v))
    correction = float(np.sum(residual * logp_all[head_ids]))
    loss = -advantage * (w_y * float(logp_all[y_idx]) - correction)

    # 2. 对标量损失反向求导 dL/dz（利用 d(log p_v)/dz = e_v - p）
    #    dL/d(logp_v) 在 y_idx 处为 -A * w_y，在 head_ids 处累加 +A * residual
    d_logp = np.zeros_like(z_train)
    d_logp[y_idx] += -advantage * w_y
    np.add.at(d_logp, head_ids, advantage * residual)
    grad_from_loss = d_logp - float(np.sum(d_logp)) * p_all

    # 3. 直接按解析公式计算梯度下降方向 -A * (w_y * s_y - sum_{v in H} residual_v * s_v)
    eye = np.eye(z_train.shape[0], dtype=np.float64)
    scores = eye - p_all[None, :]  # scores[v] = d(log p_v)/dz
    analytic_ascent = advantage * (w_y * scores[y_idx] - np.sum(residual[:, None] * scores[head_ids], axis=0))
    grad_analytic = -analytic_ascent

    return loss, grad_from_loss, grad_analytic


def verify_all() -> None:
    rng = np.random.default_rng(2026)
    V = 64
    z_train = rng.normal(0.0, 1.5, size=V)
    # 模拟重度量化或陈旧策略偏移：q != p_theta
    z_samp = z_train + rng.normal(0.0, 0.8, size=V)
    logq_all = log_softmax(z_samp)
    q_all = np.exp(logq_all)
    all_ids = np.arange(V)

    # --- 验证 1：常数非负/负奖励下，普通 PG 存在显著漂移，精确 SC 与 SC+TIS 严格归零 ---
    for adv in (+1.0, -3.0):
        # 普通 PG（无 centering）
        p_all = np.exp(log_softmax(z_train))
        pg_expected_grad = np.zeros(V)
        for y in range(V):
            e_y = np.zeros(V)
            e_y[y] = 1.0
            pg_expected_grad += q_all[y] * (-adv * (e_y - p_all))
        pg_drift = float(np.max(np.abs(pg_expected_grad)))
        assert pg_drift > 0.05, f"Expected non-zero PG drift, got {pg_drift}"

        for tis_cap in (None, 2.0):
            sc_expected_grad = np.zeros(V)
            for y in range(V):
                _, g_loss, g_analytic = wsc_topk_loss_and_grad(
                    z_train, logq_all, y, all_ids, advantage=adv, tis_cap=tis_cap
                )
                assert np.max(np.abs(g_loss - g_analytic)) < 1e-13
                sc_expected_grad += q_all[y] * g_loss
            sc_drift = float(np.max(np.abs(sc_expected_grad)))
            assert sc_drift < 1e-12, f"Expected zero SC drift (cap={tis_cap}), got {sc_drift}"

    # --- 验证 2：Top-k + Tail 误差随 k 单调收敛，且显著优于丢弃尾部的朴素截断 ---
    sorted_ids = np.argsort(-q_all)
    tail_errors: list[float] = []
    for k in (4, 16, 32, V):
        head = sorted_ids[:k]
        exp_grad_tail = np.zeros(V)
        exp_grad_naive = np.zeros(V)
        for y in range(V):
            _, g_t, _ = wsc_topk_loss_and_grad(z_train, logq_all, y, head, advantage=1.0, tis_cap=2.0, with_tail_model=True)
            _, g_n, _ = wsc_topk_loss_and_grad(z_train, logq_all, y, head, advantage=1.0, tis_cap=2.0, with_tail_model=False)
            exp_grad_tail += q_all[y] * g_t
            exp_grad_naive += q_all[y] * g_n
        err_tail = float(np.linalg.norm(exp_grad_tail))
        err_naive = float(np.linalg.norm(exp_grad_naive))
        tail_errors.append(err_tail)
        if k < V:
            assert err_tail < err_naive, f"Tail model should beat naive truncation at k={k}"
    assert all(tail_errors[i] >= tail_errors[i + 1] - 1e-12 for i in range(len(tail_errors) - 1))
    assert tail_errors[-1] < 1e-12

    # --- 验证 3：中心有限差分校验 stop-gradient 标量损失的反向梯度 ---
    head_k = sorted_ids[:16]
    y_test = int(sorted_ids[20])  # 故意选取落在 top-k 之外的尾部 token
    _, g_loss, g_analytic = wsc_topk_loss_and_grad(
        z_train, logq_all, y_test, head_k, advantage=-1.5, tis_cap=2.0
    )
    assert np.max(np.abs(g_loss - g_analytic)) < 1e-13

    # 冻结 detached 系数后对标量损失做有限差分，校验自动微分等价性
    logp0 = log_softmax(z_train)
    p0 = np.exp(logp0)
    w_y_fixed = float(np.exp(min(logp0[y_test] - logq_all[y_test], np.log(2.0))))
    rho0 = max(1.0 - float(q_all[head_k].sum()), 1e-6) / max(1.0 - float(p0[head_k].sum()), 1e-6)
    alpha0 = min(rho0 * 2.0, 1.0)
    res_fixed = np.minimum(p0[head_k], 2.0 * q_all[head_k]) - alpha0 * p0[head_k]

    def frozen_loss(z: np.ndarray) -> float:
        lp = log_softmax(z)
        return -(-1.5) * (w_y_fixed * float(lp[y_test]) - float(np.sum(res_fixed * lp[head_k])))

    h_step = 1e-6
    g_fd = np.zeros(V)
    for i in range(V):
        e = np.zeros(V)
        e[i] = h_step
        g_fd[i] = (frozen_loss(z_train + e) - frozen_loss(z_train - e)) / (2.0 * h_step)
    assert np.max(np.abs(g_fd - g_loss)) < 1e-8

    # --- 验证 4：模拟 TP=4 词表分片 3-AR 前向 + 0-AR 反向与单卡严格等价 ---
    tp = 4
    v_local = V // tp
    shards = [z_train[r * v_local : (r + 1) * v_local] for r in range(tp)]
    # 3-AR forward: global max, gathered head logits, global denom
    global_max = max(float(np.max(s)) for s in shards)
    gathered = np.zeros(len(head_k), dtype=np.float64)
    denom = 0.0
    for r, s in enumerate(shards):
        local_ids = head_k - r * v_local
        owned = (local_ids >= 0) & (local_ids < v_local)
        safe = np.clip(local_ids, 0, v_local - 1)
        gathered += np.where(owned, s[safe], 0.0)
        denom += float(np.sum(np.exp(s - global_max)))
    tp_head_logp = (gathered - global_max) - np.log(denom)
    assert np.max(np.abs(tp_head_logp - logp0[head_k])) < 1e-13

    # 0-AR backward
    grad_out = rng.normal(0.0, 1.0, size=len(head_k))
    grad_shards = []
    for r, s in enumerate(shards):
        p_local = np.exp(s - global_max) / denom
        g_local = -p_local * float(np.sum(grad_out))
        local_ids = head_k - r * v_local
        owned = (local_ids >= 0) & (local_ids < v_local)
        np.add.at(g_local, local_ids[owned], grad_out[owned])
        grad_shards.append(g_local)
    tp_grad = np.concatenate(grad_shards)
    ref_d_logp = np.zeros(V)
    np.add.at(ref_d_logp, head_k, grad_out)
    ref_grad = ref_d_logp - float(np.sum(ref_d_logp)) * p0
    assert np.max(np.abs(tp_grad - ref_grad)) < 1e-13

    print(
        "PASS: zero-drift (<1e-12), top-k monotonic convergence "
        f"{[round(x, 6) for x in tail_errors]}, FD/analytic match, and TP=4 equivalence verified."
    )


if __name__ == "__main__":
    verify_all()
```

</details>

## 参考文献

1. Martin Marek, Max Ryabinin. **[Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807)**. arXiv:2609.20807, 2026. — 揭示训推失配下的 Mean-Score Drift 反馈机制，提出加性 Score Centering、Top-$k$ + Tail 尾部重标定近似及与 TIS / MIS 的正交组合。
2. Martin Marek. **[martin-marek/score-centering](https://github.com/martin-marek/score-centering)** (commit `fdca22b`). GitHub, 2026. — 论文官方 JAX 实现，含 `losses.py` 对数域 `log_mass`、序列分块重算与 `models/topk.py` 分布式环形缓冲 top-$k$ 采集。
3. Hao Bai, Chenlu Ye, Xuanchang Zhang, Aviral Kumar, Tong Zhang. **[Regularized Score Centering](https://arxiv.org/abs/2611.21791)**. arXiv:2611.21791, 2026. — 提出在 Score Centering 上叠加反向 KL 正则（RSC），消除收敛轮次对序列长度的线性依赖，并采用独立辅助样本蒙特卡洛估计验证长程智能体与异步 SWE 任务。
4. Thinking Machines Lab. **[StableReinforce (Alpha) — Tinker Documentation](https://tinker-docs.thinkingmachines.ai/tinker/losses/stable-reinforce/)**. Tinker SDK Docs, 2026. — 公开 `loss_fn="stable_reinforce"`、`record_stability_info=True` 采样 provenance 机制与无参考模型的 Sampler–Learner 前向 KL 正则（`k1` / `k3` 估计器）。
5. verl Contributors. **[verl-project/verl: Score Centering for Bypass-Mode RL](https://github.com/verl-project/verl/pull/8010)** (PR `#8010` / `verl/trainer/ppo/score_centering.py`, commit `6e278ed7f1`). GitHub, 2026. — 开源分布式实现，涵盖分块 Vocab-Parallel 稀疏 log-prob 算子、vLLM/SGLang 截断采样支持集自动对齐与 TIS / IcePop / PPO-Clip 组合。
6. THUDM. **[THUDM/slime: Support Score Centering](https://github.com/THUDM/slime/pull/2405)** (PR `#2405`). GitHub, 2026. — 面向 Megatron-LM + SGLang 栈的 Score Centering 集成实现。
7. Prime Intellect. **[PrimeIntellect-ai/prime-rl: Bounded Sampling Replay with IcePop Score Centering](https://github.com/PrimeIntellect-ai/prime-rl/pull/4176)** (PR `#4176`). GitHub, 2026. — 面向大规模异步 MoE RL 的截断采样掩码重放与 Score Centering 集成实现。
8. Guangming Sheng, Chi Zhang, Zilingfeng Ye, et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256, 2024. — `verl` 分布式 RL 架构基线，定义 Bypass 与 Decoupled off-policy 修正框架。
