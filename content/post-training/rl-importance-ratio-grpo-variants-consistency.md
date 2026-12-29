---
title: "从 logprob、重要性采样到训推一致：GRPO 变种算法与 Bitwise 对齐拆解"
subtitle: "从策略梯度推导引出 logprob、baseline 与 advantage，按双重 Importance Ratio 梳理 DAPO/GSPO/SAPO/CISPO/DPPO/CPPO、TIS/MIS/RS/IcePop/KPop 与逐比特对齐边界"
date: "2026-12-17"
updated: "2026-12-29"
category: "post-training"
keywords: ["GRPO", "Importance Sampling", "Off-Policy", "训推一致性", "CISPO"]
summary: "大语言模型 RL 后训练为什么必须围绕 logprob 构造损失，梯度失稳又为何频发？本文从策略梯度定理与 baseline 降方差推导出发，说明 logprob 的数学来源与分布式计算口径，再将总概率比分解为「训推偏移比」与「策略更新比」，逐一分析主流 GRPO 变种、TIS/MIS/RS/IcePop/KPop 矫正曲线与 Bitwise 对齐边界。"
featured: false
---

大语言模型强化学习（RL）后训练的优化链路，起点是策略梯度定理引出的逐 token 对数概率（`logprob`），工程分水岭是由它构成的重要性采样比率（Importance Ratio）。

在长思维链、稀疏混合专家（MoE）和异步多轮 Agent 流水线中，采样分布与更新分布的偏离有两个独立来源。第一是推理引擎与训练框架的数值与实现差异；第二是多步样本复用和异步权重滞后带来的新旧策略差异。只观察单一比率时，很难区分梯度发散源于策略步长过大，还是引擎计算口径失配。

本文先从策略梯度定理推导出发，说明 RL 损失为何离不开 `logprob`、baseline 与 advantage，并交代 `logprob` 的数值稳定实现、词表并行通信与四类张量口径；第 2 节用双重 Importance Ratio 分解把现有方法划为两条线；第 3 节分析约束策略更新比的主流 GRPO 变种（GRPO、DAPO、GSPO、SAPO、CISPO、DPPO、CPPO）；第 4 节分析矫正训推偏移比的方法（TIS、MIS、RS、IcePop、KPop）及其权重曲线；第 5–6 节讨论 Bitwise 训推对齐的现状、边界与选型。

---

## 1. 从策略梯度推导到 `logprob`：RL 损失的数学来源与工程口径

### 1.1 为什么 RL Loss 离不开 `logprob`：从策略梯度定理推导

有监督微调（SFT）给定离线固定的目标序列 $y^* = (y_1^*, \dots, y_T^*)$，直接最小化逐 token 交叉熵 $-\sum_{t=1}^{T} \log \pi_\theta(y_t^* \mid x, y_{<t}^*)$。由于训练目标和输入前缀都来自静态数据集，反向传播梯度可以直接沿 Softmax 与 logits 流回网络权重 $\theta$。

强化学习的优化目标不同：策略必须最大化自身采样分布下的期望 return（在单轮 LLM Outcome Reward 场景中即整条 response 的终局 reward）。记完整轨迹为 $\tau = (s_1, a_1, \dots, s_T, a_T, s_{T+1})$，轨迹发生概率为 $P_\theta(\tau)$，轨迹总 return 为 $R(\tau)$，目标函数写作：

$$
J(\theta) = \mathbb{E}_{\tau \sim P_\theta(\tau)}\big[R(\tau)\big] = \sum_{\tau} P_\theta(\tau)\, R(\tau)
$$

映射到语言模型场景时，状态 $s_t = (x, y_{<t})$ 是 prompt 与已生成前缀，动作 $a_t = y_t$ 是第 $t$ 步生成的 token。单轮纯文本生成中，状态转移是确定性拼接，整条 response 的轨迹概率展开为自回归连乘 $P_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{<t})$；多轮 Agent 或工具调用场景下，轨迹概率还要乘上外部沙箱或工具返回观测的环境转移概率：

$$
P_\theta(\tau) = p(s_1) \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)\, P_{\mathrm{env}}(s_{t+1} \mid s_t, a_t)
$$

直接对 $J(\theta)$ 做反向传播会被两条障碍阻断。第一，从词表分布中抽取离散 token $y_t \sim \pi_\theta(\cdot \mid x, y_{<t})$ 是不可微的采样操作，梯度无法穿过采样节点回传。第二，reward 函数 $R(\tau)$（如数学答案校验器、代码单测结果或外部评测脚本）与环境转移 $P_{\mathrm{env}}$ 通常是黑盒、不可微甚至完全未知的。策略梯度定理（Williams, 1992；Sutton et al., 1999）通过四步变换绕开这两条障碍，也由此引出 `logprob`。

首先假定 reward $R(\tau)$ 不直接显式依赖参数 $\theta$（仅通过采样轨迹 $\tau$ 间接依赖），将梯度算子推入有限长度离散轨迹求和内部（连续动作空间下将求和换为积分）：

$$
\nabla_\theta J(\theta) = \sum_{\tau} \nabla_\theta P_\theta(\tau)\, R(\tau)
$$

此时求和号前的权重是概率梯度 $\nabla_\theta P_\theta(\tau)$ 而非概率分布，无法通过蒙特卡洛采样估计，而穷举 $|\mathcal{V}|^T$ 条可能轨迹在计算上不可行。

第二步引入 **Log-Derivative Trick（亦称 Score Function 恒等式）**。对任意满足 $P_\theta(\tau) > 0$ 的轨迹，分子分母同乘 $P_\theta(\tau)$，利用 $\frac{\nabla_\theta P_\theta(\tau)}{P_\theta(\tau)} = \nabla_\theta \log P_\theta(\tau)$ 将求和权重还原回概率分布：

$$
\nabla_\theta J(\theta)
= \sum_{\tau} P_\theta(\tau)\,\frac{\nabla_\theta P_\theta(\tau)}{P_\theta(\tau)}\, R(\tau)
= \sum_{\tau} P_\theta(\tau)\,\nabla_\theta \log P_\theta(\tau)\, R(\tau)
= \mathbb{E}_{\tau \sim P_\theta(\tau)}\!\left[\nabla_\theta \log P_\theta(\tau)\, R(\tau)\right]
$$

求和由此变回 $P_\theta(\tau)$ 下的期望，可以通过在当前策略下采样 rollout 轨迹做蒙特卡洛无偏估计。

第三步将轨迹概率 $P_\theta(\tau)$ 取自然对数，把连乘拆成连加：

$$
\log P_\theta(\tau)
= \log p(s_1) + \sum_{t=1}^{T} \log \pi_\theta(a_t \mid s_t) + \sum_{t=1}^{T} \log P_{\mathrm{env}}(s_{t+1} \mid s_t, a_t)
$$

对 $\theta$ 求梯度时，初始状态分布 $p(s_1)$（即 prompt 数据分布）与环境转移概率 $P_{\mathrm{env}}(s_{t+1} \mid s_t, a_t)$ 都不含策略参数 $\theta$，对应偏导恒为零：$\nabla_\theta \log p(s_1) = \mathbf{0}$ 且 $\nabla_\theta \log P_{\mathrm{env}}(\cdot) = \mathbf{0}$。所有未知的环境动力学都在求导中自动消去，只剩下模型自身生成动作的 `logprob` 梯度：

$$
\nabla_\theta J(\theta)
= \mathbb{E}_{\tau \sim P_\theta(\tau)}\!\left[\left(\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right) R(\tau)\right]
$$

落到大语言模型自回归生成上（$s_t = (x, y_{<t})$，$a_t = y_t$），上式写作：

$$
\nabla_\theta J(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\!\left[\left(\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right) R(x, y)\right]
$$

这也直接解释了多轮 Agent RL 的掩码逻辑：交互历史里拼入的工具输出与环境观测 token 属于 $P_{\mathrm{env}}$，对 $\theta$ 的梯度为零，因此训练框架只对模型自己生成的 token 置 `response_mask = 1`，把 prompt 和环境返回 token 全部屏蔽。

第四步是将梯度公式转成自动微分框架可以反传的标量损失。PyTorch、Megatron 等框架执行的是梯度下降（最小化 Loss），而强化学习需要梯度上升（最大化 $J(\theta)$）。在采样得到 $N$ 条轨迹 $\{(x_i, y_i)\}_{i=1}^{N}$ 后，用标量权重 $A_{i,t}$（在最原始的 REINFORCE 中即 $R(x_i, y_i)$）构造 **surrogate loss**：

$$
\mathcal{L}_{\mathrm{PG}}(\theta)
= -\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{T_i} \operatorname{sg}\!\big[A_{i,t}\big]\,\log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})
$$

其中 $\operatorname{sg}[\cdot]$ 表示 stop-gradient（如 `.detach()`），阻断反向梯度流向 reward 或 advantage 估计值。对 $\mathcal{L}_{\mathrm{PG}}(\theta)$ 求导正好得到 $-\widehat{\nabla_\theta J(\theta)}$，最小化该标量损失等价于沿估计策略梯度方向更新参数。需要注意的是，$\mathcal{L}_{\mathrm{PG}}(\theta)$ 的数值本身并不衡量模型效果好坏，即使策略 reward 持续上升，这个 surrogate loss 值也可能震荡甚至增大；它的唯一职责是在反向传播中生成正确的策略梯度。

把 $\mathcal{L}_{\mathrm{PG}}(\theta)$ 与 SFT 交叉熵 $\mathcal{L}_{\mathrm{SFT}}(\theta) = -\frac{1}{N}\sum_{i,t}\log \pi_\theta(y_{i,t}^* \mid x_i, y_{i,<t}^*)$ 对照，两者的形式高度一致：SFT 等价于在离线标准答案上固定 $A_{i,t} \equiv +1$ 的特例，一律抬高示范 token 的 `logprob`；RL 则在模型自采样轨迹上用带正负号的 $A_{i,t}$ 动态加权——$A_{i,t} > 0$ 时推高对应 token 的 `logprob`，$A_{i,t} < 0$ 时压低对应 token 的 `logprob`。正是这一正负号翻转，带来了第 2.3 节将要分析的负 advantage 词表扩散噪声。

### 1.2 Baseline 无偏降方差与 Advantage：从 REINFORCE 到 PPO / GRPO

直接把原始 reward $R(\tau)$ 代入策略梯度（纯 REINFORCE）在数学上无偏，但在大模型训练中面临两个现实缺陷。第一是蒙特卡洛方差极高：不同 prompt 难度与随机采样路径带来的 reward 跨度极大，有限 batch 下的梯度方向剧烈抖动。第二是全正 reward 缺陷：当 Reward Model 或校验器只输出非负分数（例如 $R \in [0.4, 0.9]$ 或二值 $0/1$）时，所有非零 reward 轨迹前面的系数都为正，梯度会同时试图推高高分与低分轨迹的 `logprob`，只能靠 Softmax 归一化间接挤压差动作，导致信噪比低、收敛慢。

解决思路是从 reward 中减去一个 **baseline（基线）**，把更新信号从「绝对 reward 高低」转为「相对平均水平好多少」。对时间步 $t$，固定历史前缀 $(x, y_{<t})$，任取一个**不依赖当前动作 $y_t$** 的 baseline 函数 $b(x, y_{<t})$（在序列级 Outcome Reward 场景下常取仅依赖 prompt 的 $b(x)$）。在严格 on-policy 条件 $y_t \sim \pi_\theta(\cdot \mid x, y_{<t})$ 下，baseline 项对期望梯度的贡献严格为零：

$$
\begin{aligned}
\mathbb{E}_{y_t \sim \pi_\theta(\cdot \mid x, y_{<t})}\!\left[\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\, b(x, y_{<t})\right]
&= b(x, y_{<t}) \sum_{y_t \in \mathcal{V}} \pi_\theta(y_t \mid x, y_{<t})\,\frac{\nabla_\theta \pi_\theta(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} \\
&= b(x, y_{<t})\,\nabla_\theta\!\left(\sum_{y_t \in \mathcal{V}} \pi_\theta(y_t \mid x, y_{<t})\right) \\
&= b(x, y_{<t})\,\nabla_\theta(1) = \mathbf{0}
\end{aligned}
$$

对前缀 $(x, y_{<t})$ 再取外层期望，整体 baseline 项依然为零。因此将 $R$ 替换为 $R - b$ 严格保持期望梯度无偏，同时把梯度权重中心化到零附近，大幅压低方差。这里隐含一条关键前提：上述归零证明依赖采样分布与求导分布完全一致（$y_t \sim \pi_\theta$）。一旦存在训推失配或异步滞后使采样分布 $q \neq \pi_\theta$，$\mathbb{E}_{y_t \sim q}[\nabla_\theta \log \pi_\theta] \neq \mathbf{0}$，零均值性质失效并引发跨步累积的 Mean-Score Drift（详见 [Score Centering](/post/score-centering-off-policy-rl-gradient) 第 1 节）。

进一步利用因果性，第 $t$ 步的动作 $a_t$ 只能影响当前及未来的累积 return $G_t = \sum_{k=t}^{T} \gamma^{k-t} r_k$，与过去的 reward $r_1, \dots, r_{t-1}$ 无关（历史 reward 对当前步梯度期望同样为零）。将动作价值 $Q^\pi(s_t, a_t)$ 减去状态价值 $V^\pi(s_t)$，就得到 **advantage（优势函数）**：

$$
A^\pi(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t), \qquad
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim P_\theta(\tau)}\!\left[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, A^\pi(s_t, a_t)\right]
$$

$A^\pi(s_t, a_t)$ 度量动作 $a_t$ 相比当前状态平均水平高出多少：大于零时沿增大 `logprob` 方向更新，小于零时沿压低 `logprob` 方向更新。围绕如何构造低方差 baseline，大语言模型 RL 演化出两条主流实现路线。

第一条路线是 **Actor-Critic / PPO**（Schulman et al., 2015, 2017）。系统额外训练一个与 Actor 同量级的 Critic 网络 $V_\phi(s_t)$ 作为逐 token baseline，利用时序差分误差 $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$ 和 GAE（Generalized Advantage Estimation）计算 $A_t$。Critic 拟合准确时方差较低，但会令可训练参数与优化器静态显存翻倍，且在长思维链稀疏终局 reward 下容易引入 Critic 自举偏差。

第二条路线是 **无 Critic 的组内 baseline / GRPO**（DeepSeekMath）。对同一条 prompt $x$ 并行采样 $G$ 条轨迹 $\{y_1, \dots, y_G\}$，直接用组内平均 reward $\bar{R}_G = \frac{1}{G}\sum_{j=1}^{G} R_j$ 作为经验 baseline 并按组内标准差 $\sigma_G$ 标准化，得到组内相对 advantage $\hat{A}_i = (R_i - \bar{R}_G) / (\sigma_G + \delta)$。该方案省去独立 Critic 网络的显存与计算开销；关于含自身均值 $\bar{R}_G$ 与严格无偏留一 baseline RLOO（$\bar{R}_{-i}$）之间的 $\frac{G-1}{G}$ 精确代数关系，可参见 [GRPO 算法机制与工程实现](/post/grpo-algorithm-mechanics) 第 3 节。

![从策略梯度推导引出 logprob、baseline 降方差与重要性采样比率的完整链路图](./assets/rl-policy-gradient-to-logprob-flow.svg)

至此，整个推导链在 on-policy 设定（$y \sim \pi_\theta$）下已经闭合：RL 损失必须围绕 $\log \pi_\theta$ 构造，是因为 Log-Derivative Trick 借 `logprob` 消去了不可微采样与未知环境转移，再借 baseline 与 advantage 压低方差并定出正负更新方向。下一步只要复用旧轨迹做多 mini-batch 更新，或把采样交给独立推理引擎，同分布假设就被打破，必须把上述梯度升级为第 2 节的重要性采样比率 $\frac{\pi_\theta}{\mu_{\theta_{\mathrm{old}}}} = \exp(\log \pi_\theta - \log \mu_{\theta_{\mathrm{old}}})$。在这之前，我们先厘清工程上如何稳定、分布式地算出 `logprob`，以及分布式 RL 框架需要维护哪几组 `logprob` 张量。

### 1.3 `logprob` 的数值稳定实现、词表并行与采样口径

在自回归语言模型中，给定 prompt $x$ 与已生成前缀 $y_{<t} = (y_1, \dots, y_{t-1})$，策略 $\pi_\theta$ 在第 $t$ 步输出全词表未归一化分数（logits）$\mathbf{z}_t \in \mathbb{R}^{|\mathcal{V}|}$，经 Softmax 转为词表条件概率。采样 token $y_t$ 的**对数概率（`logprob`）**定义为：

$$
\log \pi_\theta(y_t \mid x, y_{<t}) = z_{t, y_t} - \log \sum_{v \in \mathcal{V}} \exp(z_{t, v})
$$

离散概率满足 $0 < \pi_\theta(y_t \mid x, y_{<t}) \le 1$，因此 token 级 `logprob` 恒小于或等于 $0$；值越接近 $0$ 置信度越高，趋向负无穷表示生成该 token 的概率极低。整条 response $y = (y_1, \dots, y_T)$ 的序列级对数似然等于各 token 之和：

$$
\log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t})
$$

在阅读框架源码时还需区分张量形状：全词表 `log_softmax` 输出形状为 `[B, S, V]`，而按实际采样 token ID（`labels`）做 `gather` 后得到的目标 token `logprob` 形状为 `[B, S]`（或仅保留 response 区间的 `[B, R]`）。除了 1.1 节证明的策略梯度数学需求，工程上始终在 `logprob` 空间而非原始概率 $p$ 上运算还有两项直接收益：一是防止长序列浮点下溢——数千至数万 token 的概率连乘 $\prod_{t=1}^T p_t$ 会在低精度下迅速归零，取对数后转为加法，数值范围稳定，并直接给出平均负对数似然（$\mathrm{NLL} = -\frac{1}{T}\sum_t \log p_t$）和困惑度（$\mathrm{PPL} = e^{\mathrm{NLL}}$）；二是稳定计算比率与 KL——用对数差取指数 $\exp(\log p - \log q)$ 替代两个极小数直接相除，并在 `exp` 前对差值做截断（例如 `clamp(-20, 20)`）防止上溢产生 `Inf` 或 `NaN`。

单卡计算目标 token 的 `logprob` 时，必须使用减最大值的 `log_softmax`（Log-Sum-Exp），不要先算 `softmax` 再取 `log`。后者会让尾部极小概率在低精度下溢为 $0$，随后在 `log(0)` 处产生 $-\infty$ 并破坏反向梯度。此外，自回归模型在位置 $t$ 的 logits 预测位置 $t+1$ 的 token，因此必须做一位错位对齐（最后一个 prompt 位置预测第一个 response token），并用 `response_mask` 屏蔽 prompt、工具返回观测和 padding 位置。

在张量并行（Tensor Parallelism）切分词表时，每张卡只持有形状为 `[B, S, V / tp]` 的局部 logits。如果用 `all_gather` 拼回完整词表，通信量和临时显存都会达到 $O(B \cdot S \cdot V)$。Megatron-Core 与 `verl` 采用 `vocab_parallel_cross_entropy`，利用「one-hot 标签下交叉熵等于 $-\log P(y_t)$」的恒等式（取负号即得 `logprob`），用三次 $O(B \cdot S)$ 标量通信替代全词表聚集：

1. 各卡求局部 logits 最大值，执行 `all_reduce(MAX)` 得到全局最大值 $m = \max_v z_v$。
2. 本地 logits 减去 $m$ 得 $\hat{z}_v = z_v - m$；持有目标 token $y_t$ 的卡取出 $\hat{z}_{y_t}$，其余卡置 $0$，经 `all_reduce(SUM)` 取回目标值。
3. 各卡累加局部 $\sum \exp(\hat{z}_v)$，经 `all_reduce(SUM)` 得到全局分母 $S$。
4. 前向返回 $-(\log S - \hat{z}_{y_t}) = \log P(y_t)$，并在融合算子内缓存归一化概率；反向直接计算 $\mathrm{softmax} - \mathbf{e}_{y_t}$，无需跨卡通信。

> [!WARNING] 温度缩放与 Top-p / Top-k 采样截断失配
> 采样变换层容易引入隐性口径误差。推理引擎生成轨迹时，常先将 logits 除以采样温度 $T$，再执行 `top-p` 或 `top-k` 截断并重归一化。如果训练框架只做温度缩放而在全词表上算 `log_softmax`，或者推理引擎返回截断前的 `logprob` 而实际从截断后分布采样，两侧分布就会出现固定偏差。这类误差属于采样器定义差异，无法靠算子确定性消除。工程上必须对齐两侧温度，并明确 `rollout_log_prob` 对应截断前还是截断后分布。

### 1.4 LLM RL 维护的四类 `logprob` 与两种锚定模式

分布式 RL 框架（如 `verl`）在一次迭代中最多维护四组逐 token `logprob` 张量，形状均为 `[B, R]`，仅在有效 response 区间参与损失计算：

| 变量名 | 数学记号 | 计算来源与权重版本 | 用途 |
| :--- | :--- | :--- | :--- |
| **`rollout_log_prob`** | $\log \mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})$ | 推理引擎（vLLM / SGLang）采样时记录，权重 $\theta_{\mathrm{old}}$ | 表示真实采样分布 $\mu$，用于计算训推偏移比 $\rho_t^{\mathrm{mismatch}}$ 或作为 Bypass 锚点 |
| **`old_log_prob`** | $\log \pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})$ | 训练框架（FSDP / Megatron）更新前用 $\theta_{\mathrm{old}}$ 重算（无梯度） | 作为 Decoupled 模式下计算策略更新比 $r_t^{\mathrm{policy}}$ 的同引擎锚点 |
| **`cur_log_prob`** | $\log \pi_\theta(y_t \mid x, y_{<t})$ | 训练框架在每次 mini-batch 前向实时计算（带梯度） | 构造当前策略更新比与反向策略梯度 $\nabla_\theta \log \pi_\theta$ |
| **`ref_log_prob`** | $\log \pi_{\mathrm{ref}}(y_t \mid x, y_{<t})$ | 冻结参考模型（通常为 SFT 起点）前向计算（无梯度） | 计算相对参考模型的 KL 正则项（如 Schulman $k_3$ 估计，DAPO 等任务可关闭） |

按是否保留训练侧重算的 `old_log_prob`，`verl` 的 Rollout Correction 架构划分出两种锚定模式。在 **Decoupled 模式（三策略）**下，系统同时维护 $\mu_{\theta_{\mathrm{old}}} \to \pi_{\theta_{\mathrm{old}}} \to \pi_\theta$，先用 $\pi_{\theta_{\mathrm{old}}} / \mu_{\theta_{\mathrm{old}}}$ 矫正引擎差异，再用 $\pi_\theta / \pi_{\theta_{\mathrm{old}}}$ 执行 PPO / GRPO 裁剪；这样能把两类误差彼此隔离，代价是多做一次训练侧旧权重前向计算。在 **Bypass 模式（二策略）**下，系统直接令 `old_log_prob = rollout_log_prob`，跳过旧权重重算并将目标函数直接锚定到采样分布 $\mu_{\theta_{\mathrm{old}}}$，既省去一次整批前向开销，也满足 DPPO、CPPO 锚定真实行为分布的前置要求。

---

## 2. 重要性采样与双重 Importance Ratio 分解

### 2.1 为何 LLM RL 难以保持严格 On-Policy

第 1 节推导的策略梯度定理要求轨迹采自当前求导的策略 $\pi_\theta$。但在大模型后训练中，生成长思维链或多轮工具调用常占去 `70%` 以上的壁钟时间。工程上常用两种方式摊薄采样成本：把同一批轨迹切分成多个 mini-batch 做多步或多 epoch 更新；使用异步或半异步流水线，让推理节点在训练更新期间继续消费旧版本权重。此外，推理和训练通常运行在两套不同引擎上。

只要采样分布 $q$ 与目标更新分布 $p_\theta$ 不一致，训练就进入 **Off-Policy** 状态。在支撑集条件 $p_\theta \ll q$ 成立时，**重要性采样（Importance Sampling，IS）**通过密度比对样本重加权，将期望无偏地迁回目标分布：

$$
\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[f(x, y)\big]
= \mathbb{E}_{y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)}\, f(x, y)
\right]
$$

### 2.2 双重 Importance Ratio 分解

在 Decoupled 三策略模式下，引入训练引擎在旧权重 $\theta_{\mathrm{old}}$ 上重算的分布 $\pi_{\theta_{\mathrm{old}}}$，可将总 token 级概率比分解为两个独立因子之积：

$$
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
\;=\;
\underbrace{
\frac{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
}_{\rho_t^{\mathrm{mismatch}}\text{（训推偏移比）}}
\;\times\;
\underbrace{
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
}_{r_t^{\mathrm{policy}}\text{（策略更新比）}}
$$

左侧的**训推偏移比 $\rho_t^{\mathrm{mismatch}}$**在两侧名义上加载同一份权重 $\theta_{\mathrm{old}}$（异步场景下若直接对比当前训练快照与旧推理快照，则会混入权重滞后）。它的差异来自浮点精度（如 FP8 / FP4 对 BF16）、GEMM 分块与 FlashAttention 归约顺序、张量或词表并行切分，以及 MoE 离散路由切换。即使严格单步同步更新（$\theta = \theta_{\mathrm{old}}$），只要未做底层逐比特对齐，该项仍不等于 $1$。

右侧的**策略更新比 $r_t^{\mathrm{policy}}$**完全在训练引擎内部计算。它的差异来自多 mini-batch 连续更新、多 epoch 样本复用或异步队列的权重滞后（staleness），反映参数从 $\theta_{\mathrm{old}}$ 移动到 $\theta$ 的真实步长。

![双重 Importance Ratio 分解图：左侧映射训推偏移矫正方法，右侧映射新旧策略信任域算法](./assets/rl-two-ratio-decomposition-map.svg)

在 Bypass 二策略模式下，系统跳过 $\pi_{\theta_{\mathrm{old}}}$ 重算，两个因子合并为单一比率 $\pi_\theta / \mu_{\theta_{\mathrm{old}}}$。此时所有裁剪与矫正方法直接作用于行为分布 $\mu_{\theta_{\mathrm{old}}}$。

### 2.3 朴素 Token 级比率在长思维链与 MoE 下的四类失效模式

理论上，序列级重要性权重等于全部 token 比率连乘 $\prod_{t=1}^{T} w_t$。但在长序列上，连乘方差随长度指数增长，有效样本量（ESS）会坍缩到极少数离群轨迹。主流框架因此改用逐 token 比率代理，却在长思维链与 MoE 下暴露出四个问题。

首先是**优化粒度与 reward 粒度错位**。Outcome Reward 只给整条序列一个标量 reward，而逐 token 比率仅在 $\pi_\theta \approx \mu_{\theta_{\mathrm{old}}}$ 附近构成序列目标的一阶近似（推导见 [MoE 强化学习中的 Routing Replay（R2 / R3）](/post/moe-rl-routing-replay-r2-r3) 第 1 节）。偏移一旦累积，一阶近似误差会沿数千 token 持续放大。

其次是**比率空间对绝对概率失明**。概率比 $r_t = p / p_{\mathrm{old}}$ 强烈依赖分母 $p_{\mathrm{old}}$ 的量级。一个稀有反思词概率从 $10^{-5}$ 升至 $10^{-3}$，移动的概率质量只有 $0.00099$，比率却高达 $100$，极易触发裁剪而被丢弃。相反，一个高置信 token 概率从 $0.99$ 跌至 $0.80$，移动的概率质量高达 $0.19$，比率却为 $0.808$，刚好落在常规 $[0.8, 1.2]$ 裁剪窗内未被拦截。

第三是**负 advantage 更新的词表扩散噪声**。Softmax 的 `logprob` 梯度为 $\nabla_{\mathbf{z}_t} \log p_{y_t} = \mathbf{e}_{y_t} - \mathbf{p}$。正 advantage（$\hat{A} > 0$）集中抬高单个采样 token 的 logit；负 advantage（$\hat{A} < 0$）压低采样 token 的同时，会按概率 $\mathbf{p}$ 抬高大量未采样词表 token。高置信 token 遭到大幅负更新，或训推偏移比引入非零均值漂移时（详见 [Score Centering](/post/score-centering-off-policy-rl-gradient) 第 1 节），模型容易发生熵坍缩或 reward 骤降。

第四是**MoE 离散 Top-$k$ 路由翻转**。深层 MoE 的门控分数在 Top-$k$ 边界处不连续，$10^{-3}$ 量级的数值误差即可让部分 token 切换激活专家，经多层残差累加后形成极端的比率长尾尖峰。

---

## 3. 约束「策略更新比」：主流 GRPO 变种演进

2024 至 2026 年，围绕策略更新比 $r_t^{\mathrm{policy}}$（及 Bypass 模式下的总比率），主流团队的算法改进沿五步演进：对称硬裁剪（GRPO）→ 非对称裁剪与样本归一化修复（DAPO）→ 序列级几何平均对齐（GSPO）→ 平滑软门控与保梯度截断（SAPO / CISPO）→ 概率空间散度与前缀预算信任域（DPPO / CPPO）。

### 3.1 主流 GRPO 变种横向对照

| 算法 | 提出机构与代表模型 | 度量形式 | 信任域与超界梯度行为 | 损失聚合方式 | 解决的核心问题 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GRPO** | DeepSeek（DeepSeekMath / R1） | Token 级比率 $r_{i,t}$ | 对称硬裁剪 $[1-\varepsilon, 1+\varepsilon]$；超界**梯度置零** | 先逐序列平均，再跨组平均 | 去除 Critic 显存与 GAE 自举偏差 |
| **DAPO** | ByteDance Seed | Token 级比率 $r_{i,t}$ | 非对称硬裁剪 $[1-\varepsilon_{\mathrm{low}}, 1+\varepsilon_{\mathrm{high}}]$（Clip-Higher）；超界置零 | 按组内总有效 token 数归一化 | 熵坍缩、全零 advantage 空组、长序列梯度稀释、截断 reward 噪声 |
| **GSPO** | Alibaba Qwen（Qwen3） | 序列几何平均比率 $s_i(\theta)$ | 序列级硬裁剪 $[1-\varepsilon, 1+\varepsilon]$；超界**整条序列置零** | 序列级平均 | 对齐优化单位与 reward 单位，压低长链与 MoE token 方差 |
| **SAPO** | Alibaba Qwen（Qwen3-VL） | Token 级比率 $r_{i,t}$ | 非对称温度 Sigmoid 软门控（$\tau_{\mathrm{neg}} > \tau_{\mathrm{pos}}$）；**连续衰减不归零** | 组内平均（局部逼近序列一致） | 避免硬裁剪丢弃全部信号，抑制负样本高方差 |
| **CISPO** | MiniMax（MiniMax-M1 / M4） | Token 级比率 $r_{i,t}$ | $\operatorname{sg}[\operatorname{clip}(r_{i,t})]$（M4 仅保留单侧上界 $c$）；**封顶权重、不置零梯度** | 按组内总有效 token 数归一化 | 保留稀有反思词与长程探索信号（依赖低训推偏移） |
| **DPPO** | Sea AI Lab & NUS | 逐 Token Binary-KL / Binary-TV | 概率空间散度掩码 + 安全方向豁免 + 宽松 TIS 上界 $C$ | Token / 序列级皆可（需 Bypass 锚定 $\mu$） | 消除比率裁剪对绝对概率失明，放行稀有词并拦截高置信跳变 |
| **CPPO** | Tencent Hunyuan | 位置加权 Binary-TV + 前缀累积预算 | 按自回归位置动态收缩有效阈值 $c_t$ + 安全方向豁免 | Token / `seq-mean-token-sum-norm` | 防止早期 token 偏移沿自回归链条级联放大 |

### 3.2 GRPO 与 DAPO：去 Critic 与长思维链修复

DeepSeekMath（`arXiv:2402.03300`）与 DeepSeek-R1（`arXiv:2501.12948`）采用无 Critic 的组内相对 advantage 估计（目标函数、组内方差统计性质与 Schulman $k_3$ KL 推导见 [GRPO 算法机制与工程实现](/post/grpo-algorithm-mechanics)）。ByteDance Seed 在 **DAPO**（`arXiv:2503.14476`）中指出，原始 GRPO 直接用于长思维链推理会遇到四处瓶颈，并给出四项对应修改。

第一项是 **Clip-Higher（非对称裁剪）**，把对称阈值 $\varepsilon$ 拆为 $\varepsilon_{\mathrm{low}}$ 和 $\varepsilon_{\mathrm{high}}$（典型值 $\varepsilon_{\mathrm{low}}=0.2, \varepsilon_{\mathrm{high}}=0.28$）。放宽上界让低概率探索词在正 advantage 下获得更大上升空间，延缓熵坍缩；维持较紧下界则控制负向惩罚幅度。

第二项是 **Token 级策略梯度损失**。原始 GRPO 先按单条 response 长度 $\frac{1}{|o_i|}$ 平均再跨组平均，导致长 response 中每个 token 的梯度权重被稀释，冗长重复输出难以及时受罚。DAPO 改为按组内总有效 token 数 $\frac{1}{\sum_{i=1}^G |o_i|}$ 统一归一化。

第三项是 **Dynamic Sampling（动态采样）**。同一 prompt 的 $G$ 条 response 全对或全错时，组内标准差为 $0$，advantage 全零且无有效任务梯度。DAPO 通过过采样过滤准确率等于 $0$ 或 $1$ 的空组，确保每个训练 batch 携带非零梯度。

第四项是**移除参考模型 KL 惩罚与引入软超长惩罚**。长思维链训练允许策略较大幅度偏离 SFT 起点，DAPO 移除显式 KL 正则，并对接近最大长度 $L_{\max}$ 的 response 在缓冲区 $L_{\mathrm{cache}}$ 内施加线性软惩罚（length reward）：

$$
R_{\mathrm{length}}(y) =
\begin{cases}
0, & |y| \le L_{\max} - L_{\mathrm{cache}} \\
\dfrac{(L_{\max} - L_{\mathrm{cache}}) - |y|}{L_{\mathrm{cache}}}, & L_{\max} - L_{\mathrm{cache}} < |y| \le L_{\max} \\
-1, & |y| > L_{\max}
\end{cases}
$$

### 3.3 GSPO 与 SAPO：序列级几何平均与平滑软门控

Qwen 团队在 **GSPO（Group Sequence Policy Optimization，`arXiv:2507.18071`）** 中将优化粒度与 Outcome Reward 对齐到序列级。为了避免原始连乘 $\prod_t r_{i,t}$ 随长度指数发散，GSPO 用长度归一化的序列几何平均比率替换逐 token 比率：

$$
s_i(\theta)
= \left(\frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\mathrm{old}}}(y_i \mid x)}\right)^{\frac{1}{|y_i|}}
= \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid x, y_{i,<t})}\right)
$$

并直接在序列维度执行裁剪：

$$
\mathcal{J}_{\mathrm{GSPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}}
\left[\frac{1}{G}\sum_{i=1}^{G} \min\!\Big(s_i(\theta)\hat{A}_i,\; \operatorname{clip}\big(s_i(\theta), 1-\varepsilon, 1+\varepsilon\big)\hat{A}_i\Big)\right]
$$

$s_i(\theta)$ 等于新旧策略在序列 $y_i$ 上困惑度比值的倒数。同一序列内所有 token 共享标量权重 $s_i(\theta)$，从而平滑单个 token 的 MoE 路由波动，使 GSPO 在 MoE 模型上比原始 GRPO 更稳定。由于序列几何平均的波动远小于单 token 比率，GSPO 的裁剪阈值通常设在 $10^{-4}$ 量级，不能沿用 PPO 的 $0.2$。

GSPO 仍保留硬裁剪的「全留或全弃」特征：只要序列中少量极端偏移 token 拉偏了 $s_i(\theta)$，整条轨迹其余近 on-policy token 的梯度也会被归零。Qwen 团队在 **SAPO（Soft Adaptive Policy Optimization，`arXiv:2511.20347`）** 中用连续可微的 Sigmoid 门控替代硬裁剪：

$$
\mathcal{J}_{\mathrm{SAPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}}
\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} f_{i,t}\big(r_{i,t}(\theta)\big)\,\hat{A}_{i,t}\right]
$$

$$
f_{i,t}(r) = \frac{4}{\tau_{i,t}}\,\sigma\!\big(\tau_{i,t}(r - 1)\big), \qquad
\tau_{i,t} =
\begin{cases}
\tau_{\mathrm{pos}}, & \hat{A}_{i,t} > 0 \\
\tau_{\mathrm{neg}}, & \hat{A}_{i,t} \le 0
\end{cases}
$$

对 $f_{i,t}(r)$ 求导得到有效梯度权重 $f'_{i,t}(r) = 4\sigma(\tau_{i,t}(r-1))\big(1-\sigma(\tau_{i,t}(r-1))\big) \in (0, 1]$。在 $r = 1$ 处权重等于 $1$；当 $r$ 偏离 $1$ 时，权重沿钟形曲线平滑衰减而不骤降为零。设置非对称温度 $\tau_{\mathrm{neg}} > \tau_{\mathrm{pos}}$（论文典型值 $\tau_{\mathrm{pos}}=1.0, \tau_{\mathrm{neg}}=1.05$），可让高方差负 advantage token 衰减得更快。在小步长与低序列内方差假设下，SAPO 局部逼近序列级一致更新，在 Qwen3-VL 等 MoE 与稠密模型上无需路由回放即可稳定训练。

### 3.4 CISPO：封顶权重而不置零梯度

MiniMax-M1（`arXiv:2506.13585`）提出、MiniMax-M4（`arXiv:2612.11484`）在 28 个领域专家 RL 中沿用的 **CISPO（Clipped Importance Sampling-weight Policy Optimization）** 不裁剪目标函数内的梯度路径，只截断 stop-gradient 的 IS 权重：

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\mathrm{old}}}
\left[\frac{1}{\sum_{i=1}^G |y_i|}
\sum_{i=1}^{G}\sum_{t=1}^{|y_i|}
\operatorname{sg}\!\Big[\operatorname{clip}\big(r_{i,t}(\theta),\, 1-\varepsilon_{\mathrm{low}}^{\mathrm{IS}},\, 1+\varepsilon_{\mathrm{high}}^{\mathrm{IS}}\big)\Big]\,
\hat{A}_{i,t}\,\log \pi_\theta(y_{i,t} \mid x, y_{i,<t})\right]
$$

MiniMax-M4 的实践去掉了下界裁剪，只保留单侧上界 $\operatorname{sg}[\min(r_{i,t}(\theta), c)]$。相比 PPO / DAPO 在关键反思词（如 `Wait`、`However`）超过 $1 + \varepsilon$ 后直接置零梯度，CISPO 只限制权重幅度，保留梯度方向。如 [MiniMax-M4 后训练与 RL 设计](/post/minimax-m4-rl-mopd-forge) 第 2.1 节所述，CISPO 的无停步特性以**低训推偏移和低权重滞后**为前提；若直接用于未对齐的高滞后异步框架，发散速度可能快于硬裁剪方法。

### 3.5 DPPO（Binary-KL / Binary-TV）：从比率空间切回概率散度空间

Sea AI Lab 与新加坡国立大学在 **DPPO（Divergence Proximal Policy Optimization，`arXiv:2602.04879`）** 中回到 TRPO 的原始约束：限制新旧策略分布之间的散度 $D(\mu \| \pi_\theta)$。PPO 的比率裁剪只是基于单样本概率比的近似，带来了第 2.3 节所述的「稀有 token 过约束、高概率 token 欠约束」问题。

全词表散度需要保存或通信完整词表概率，显存开销过大。DPPO 在每个采样位置将词表塌缩为二元伯努利分布（采样 token $y_t$ 对其余所有 token）。记 $p = \pi_\theta(y_t \mid x, y_{<t})$、$p_{\mathrm{old}} = \mu(y_t \mid x, y_{<t})$，DPPO 在截断 IS 的 REINFORCE 目标上叠加**方向性散度掩码 $M_t \in \{0, 1\}$**：

$$
\mathcal{L}_{\mathrm{DPPO}}(\theta)
= -\mathbb{E}\Big[\operatorname{sg}\!\big(\min(r_t,\, C)\big)\,\hat{A}_t\,\log \pi_\theta(y_t \mid x, y_{<t})\, M_t\Big]
$$

第一种变体 **Binary-KL（`dppo_kl`）**计算伯努利 KL 散度：

$$
D_{\mathrm{KL}}^B(p_{\mathrm{old}} \| p)
= p_{\mathrm{old}} \log\frac{p_{\mathrm{old}}}{p}
+ (1 - p_{\mathrm{old}}) \log\frac{1 - p_{\mathrm{old}} + \epsilon}{1 - p + \epsilon}
$$

由于散度本身不含方向，DPPO 显式豁免朝行为策略 $\mu$ 回退的安全更新方向：

$$
M_t^{\mathrm{KL}} =
\begin{cases}
\mathbf{1}\!\left[D_{\mathrm{KL}}^B \le \delta_{\mathrm{high}}\right] \lor \mathbf{1}\!\left[p \le p_{\mathrm{old}}\right], & \hat{A}_t > 0 \\
\mathbf{1}\!\left[D_{\mathrm{KL}}^B \le \delta_{\mathrm{low}}\right] \lor \mathbf{1}\!\left[p \ge p_{\mathrm{old}}\right], & \hat{A}_t \le 0
\end{cases}
$$

其典型阈值 $\delta \approx 0.05$，对高概率 token 上的大幅下跌（尤其是负 advantage 压低高置信 token）高度敏感，偏重稳定性。

第二种变体 **Binary-TV（`dppo_tv`）**直接按有符号概率差 $\Delta_t = p - p_{\mathrm{old}}$（与二元总变差同阶）判定：

$$
M_t^{\mathrm{TV}} =
\begin{cases}
\mathbf{1}\!\left[\Delta_t \le \delta_{\mathrm{high}}\right], & \hat{A}_t > 0 \\
\mathbf{1}\!\left[\Delta_t \ge -\delta_{\mathrm{low}}\right], & \hat{A}_t \le 0
\end{cases}
$$

其典型阈值 $\delta \approx 0.15\text{–}0.20$，直接限制允许移动的绝对概率质量。当概率从 $10^{-5}$ 升至 $10^{-3}$ 时，$\Delta_t \approx 10^{-3} \ll 0.15$，探索信号得以保留。

落地 DPPO 有三条硬性要求：第一，**启用 Bypass 模式，让信任域直接锚定采样分布 $\mu$**，锚定训练侧重算的 $\pi_{\theta_{\mathrm{old}}}$ 会遗漏训推偏移；第二，**将内部 TIS 上界 $C$ 调大（如 $C \ge 20$）**，不要沿用 PPO dual-clip 默认的 `3.0`，否则会压低稀有探索 token；第三，不要把 PPO 的 `0.2` 或 GSPO 的 `3e-4` 阈值直接套用到 DPPO-KL。

### 3.6 CPPO：面向自回归链条的累积前缀散度预算

即使改用 Binary-TV 或 Binary-KL，逐 token 统一阈值仍假定第 5 个 token 与第 5000 个 token 相互独立且额度相同。腾讯混元团队在 **CPPO（Cumulative Prefix-divergence Policy Optimization，`arXiv:2606.10968`，对应 `verl` 上游 PR #6731）** 中指出，自回归生成具有前缀不对称性：早期 token 偏移会改变后续全部条件历史分布，将单步误差逐级放大。

CPPO 保留 DPPO-TV 的损失形式与安全方向豁免，只将静态阈值 $\delta$ 替换为**位置加权与前缀累积预算共同决定的动态阈值 $c_t$**（掩码全部在 `no_grad` 下计算），具体按四步算出：

1. 计算 token 级 Binary-TV 与线性递减位置权重。对有效长度 $R$ 中的第 $\mathrm{pos}_t \in \{1, \dots, R\}$ 个 token，赋予前端更高、尾端更低的权重 $w_t \in [w_{\min}, 1]$（默认 $w_{\min} = 0.8$）：
   $$
   D_t = \left|\pi_\theta(y_t \mid x, y_{<t}) - \mu(y_t \mid x, y_{<t})\right|, \qquad
   w_t = w_{\min} + (1 - w_{\min}) \cdot \frac{R - \mathrm{pos}_t}{\max(R - 1,\, 1)}
   $$
2. 沿因果前缀累加加权散度 $Z_t = w_t D_t$。在位置 $t$ 仅累加严格位于其前的历史 $1, \dots, t-1$（首位置为 $0$）：
   $$
   S_{t-1} = \sum_{i < t} Z_i, \qquad W_{t-1} = \sum_{i < t} w_i
   $$
3. 按单条序列自身散度分布的 $q$ 分位数（默认 $q = 0.9, k = 1.0, \delta_{b,\min} = 0.02$）校准步均预算，再扣除前缀已消耗散度得到当前有效上限（不超过静态上限 $\delta$）：
   $$
   \delta_b^{\mathrm{seq}} = \operatorname{clamp}\!\Big(k \cdot \operatorname{quantile}_q(D_{1:T}),\; \delta_{b,\min},\; 5\,\delta_{b,\min}\Big), \qquad
   c_t = \min\!\Big(\delta,\; \delta + \delta_b^{\mathrm{seq}} W_{t-1} - S_{t-1}\Big)
   $$
4. 执行方向性保留判定。记 $r_t = \pi_\theta(y_t \mid x, y_{<t}) / \mu(y_t \mid x, y_{<t})$，朝行为策略 $\mu$ 回退的更新恒保留，向外拉的更新须落在剩余预算内：
   $$
   \operatorname{keep}(t) \iff \hat{A}_t(r_t - 1) \le 0 \;\lor\; Z_t \le c_t
   $$

CPPO 不增加额外前向计算，可直接替换 DPPO-TV 的掩码函数。令 $w_{\min} = 1.0$ 即退化为纯前缀预算版 DPPO-TV；继续放宽 $\delta_{b,\min}$ 使 $c_t \equiv \delta$ 则还原为标准 DPPO-TV。

---

## 4. 矫正「训推偏移比」：TIS、MIS、RS、IcePop 与 KPop

接下来看双重分解式的左侧因子 $\rho_t^{\mathrm{mismatch}} = \pi_{\theta_{\mathrm{old}}} / \mu_{\theta_{\mathrm{old}}}$（Bypass 模式下为总比率 $\pi_\theta / \mu_{\theta_{\mathrm{old}}}$）。2025 年中，Yao 等人在 *Your Efficient RL Framework Secretly Brings You Off-Policy RL Training* 中实测发现：即使在同步单步设定下，将 vLLM / SGLang 推理与 FSDP / Megatron 训练拼接使用，引擎间的数值差异仍会让训练变成隐性 off-policy 并导致崩溃。随后 Liu、Li 等人在 *When Speed Kills Stability* 中用 $D_{\mathrm{TV}}$（方向偏差）和 $\chi^2$ 散度（方差爆炸）刻画了该机制。社区围绕这一问题发展出 **TIS、MIS、RS、IcePop、KPop** 五类方法，并在 `verl` 的 `rollout_correction` 模块中实现为可组合组件。

下图对比了这五类方法在三个维度上的精确行为：左图给出 Token 级权重曲线 $w(\rho_t)$ 及其截断点；右上展示序列级几何均值拒绝采样（RS）；右下在 $(p_{\mathrm{roll}}, p_{\mathrm{train}})$ 空间精确对比 KPop 对称二元 KL 接受域与 IcePop 固定比率带。

![TIS、MIS、RS、IcePop 与 KPop 有效权重曲线、序列几何均值过滤与概率空间接受域对照图](./assets/rl-tis-mis-rs-icepop-kpop-curves.svg)

### 4.1 TIS、MIS 与 RS：封顶、置零与序列拒绝采样

在 `verl` 的 `rollout_correction` 流水线中，系统先计算对数比 $\log \rho_t = \log \pi_{\mathrm{train}}(y_t) - \log \mu_{\mathrm{rollout}}(y_t)$ 并截断到 `[-20, 20]`，再拆为三条正交操作。

第一条操作是 **TIS（Truncated Importance Sampling，截断重要性采样）**，对权重施加单侧上界 $w_t^{\mathrm{TIS}} = \operatorname{sg}[\min(\rho_t, C)]$（典型 $C = 2.0$）并乘入损失。如上图左栏红棕色折线所示，$\rho_t \le C$ 时权重沿 $w = \rho_t$ 上升；$\rho_t > C$ 时折平为常数 $C$，梯度方向保留、幅度封顶。TIS 保持 **100% 样本利用率**，以少量截断偏差换取二阶矩下降，适合以吞吐优先的异步 RL。粒度上，Sequence-TIS（截断 $\prod_t \rho_t$）在长序列下方差极大，工程通常选用 **Token-TIS**。

第二条操作是 **MIS（Masked Importance Sampling，掩码重要性采样）**。当训推偏移或权重滞后较大时，仅把离群权重封顶到 $C$ 仍可能残留错误方向梯度。如上图左栏灰绿色折线所示，MIS 在 $\rho_t \le C$ 段同样沿 $w = \rho_t$ 上升，但在 $\rho_t > C$ 处**垂直跳变置 $0$**，直接丢弃超界 token（或整条序列），用少量样本损失换取尾部安全。

第三条操作是 **RS（Rejection Sampling，拒绝采样）与 Token Veto**，直接改写二值 `response_mask`，只保留比率落在双侧区间 $[\tau_{\mathrm{low}}, \tau_{\mathrm{high}}]$（常见对称形式 $[1/\varepsilon, \varepsilon]$）内的样本，可与 token 级 IS 权重正交叠加：

- **Token-RS**：逐 token 过滤，会在序列内部留下局部空洞。
- **Sequence-RS**：按连乘比率 $\exp(\sum_t \log \rho_t)$ 整条判定，长序列下过于敏感。
- **Geometric-RS（`geo_rs`）**：如上图右上栏所示，先计算整条轨迹的几何平均比率 $\bar{\rho}_{\mathrm{geo}} = \exp\!\big(\frac{1}{T}\sum_t \log \rho_t\big)$，落入区间则整条保留（`mask = 1`），越界则整条置零（`mask = 0`），既保持轨迹完整又避免长度指数放大。
- **Token Veto（否决安全阀）**：独立于 IS 和 RS 的兜底开关；只要序列内任意单个 token 出现极低比率（如 $\rho_t < 10^{-4}$），系统直接否决整条轨迹，防止跨模式乱码污染梯度。

监控侧，相比一阶均值 `kl`，二阶矩指标 **$\chi^2$ 散度**能更早暴露 IS 方差失控：

$$
\chi^2_{\mathrm{token}} = \mathbb{E}\big[\rho_t^2\big] - 1, \qquad
\widehat{D}_{\mathrm{KL}}^{(k_3)} = \mathbb{E}\big[\rho_t - \log \rho_t - 1\big]
$$

工程上，$\chi^2_{\mathrm{token}} < 1$ 时 Token-TIS 方差受控；一旦 $\chi^2_{\mathrm{token}} \gg 1$，说明权重分布已被极少数离群样本主导，此时应启用 Geometric-RS / Token Veto 或降低异步权重滞后，不要盲目调大上界 $C$。

### 4.2 IcePop 与 KPop：从双侧固定比率窗到对称二元 KL 滤波

蚂蚁集团（inclusionAI）在万亿参数 MoE 模型 **Ring-1T**（`arXiv:2510.18855`）的 RL 训练中观察到，长思维链下原始 GRPO 常在约 200 步出现梯度范数爆炸和 reward 归零。团队提出 **IcePop**，将训推偏移比 $k_{i,t} = \pi_{\mathrm{train}}(y_{i,t}) / \pi_{\mathrm{infer}}(y_{i,t})$ 与策略更新比 $r_{i,t}$ 分离，在 GRPO 裁剪项外再乘一层双侧硬掩码（属于双侧 Token-MIS）：

$$
\mathcal{M}_{\mathrm{IcePop}}(k_{i,t}) =
\begin{cases}
k_{i,t}, & k_{i,t} \in [\alpha, \beta] \quad (\text{默认 } \alpha = 0.5,\; \beta = 5.0) \\
0, & \text{otherwise}
\end{cases}
$$

如上图左栏蓝色曲线所示，IcePop 在 $[\alpha, \beta]$ 内保留 $w = \rho_t$，在 $\rho_t < \alpha$ 和 $\rho_t > \beta$ 两侧均跳变置 $0$。一旦两侧对同一 token 的概率估计差距超过固定倍数，即视为已被引擎分歧或 MoE 路由翻转污染，直接置零隔离。

蚂蚁集团与新加坡国立大学在后续工作 **KPop**（*Taming Training–Inference Mismatch in Reinforcement Learning with Adaptive Masking Regions*，2026，用于 Ring-2.6-1T）中指出，IcePop 和传统 MIS 共有的缺陷在于**固定比率窗 $[\alpha, \beta]$ 对绝对概率尺度失明**。

KPop 保留外层原始 IS 权重 $\rho_t = p_{\mathrm{train}} / p_{\mathrm{roll}}$，但把准入条件替换为选中 token 上的**对称二元 KL 散度**：

$$
\operatorname{keep}_{\mathrm{KPop}}(t) \iff
\max\!\Big(
D_{\mathrm{KL}}^B(p_{\mathrm{train}} \| p_{\mathrm{roll}}),\;
D_{\mathrm{KL}}^B(p_{\mathrm{roll}} \| p_{\mathrm{train}})
\Big) \le \phi
$$

其中 $D_{\mathrm{KL}}^B(a \| b) = a \log \frac{a}{b} + (1 - a)\log\frac{1-a}{1-b}$。在 $p_{\mathrm{train}} \approx p_{\mathrm{roll}} \approx p$ 附近做二阶泰勒展开，可得：

$$
D_{\mathrm{KL}}^B \approx \frac{p}{2(1 - p)}\,(\log \rho)^2
$$

系数 $\frac{p}{2(1-p)}$ 随 token 概率 $p$ 单调剧增，直接决定了上图右下栏的几何差异：在低概率探索 token（如 $p = 0.01$）上，系数仅约 $0.005$，即使 $\rho$ 波动数倍，二元 KL 依然很小，KPop 接受域宽于 IcePop 扇形带，避免误删稀有探索词；在高置信确定 token（如 $p = 0.90$）上，系数升至 $4.5$（增大近三个数量级），IcePop 扇形带仍允许 $p_{\mathrm{train}}$ 跌到 $0.45$，而 KPop 接受域贴紧对角线（如 $\phi = 0.08$ 时仅允许 $[0.76, 0.98]$），直接拦截高置信失配。

> [!IMPORTANT] KPop 实现与组合的两条工程约束
> 1. 非有限值必须强制拒收：若输入 `logprob` 异常或概率逼近 $0/1$ 边界导致任一方向二元 KL 出现 `NaN` / `Inf`，判定逻辑必须直接输出 `reject` 并单独统计 `bad_kl_ratio`。不要静默替换为 `0`，否则异常 token 会被误判为零失配而放行。
> 2. 不要将 KPop 与 DPPO / CPPO 叠加：KPop 执行**对称**二元 KL 过滤，不论方向、超界即拒；DPPO 与 CPPO 则依赖「豁免朝行为策略回退的安全更新方向」。两者叠加会让 KPop 提前抹掉 DPPO / CPPO 的安全方向豁免，同时造成外层 IS 权重与算法内部 TIS 的重复加权。

### 4.3 与站内其余三类训推矫正路线的分工

除上述乘性加权与滤波方案外，Syscrafts 后训练栏目还讨论了另外三条互补路线：

| 路线 | 代表方法与站内文章 | 作用机理 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **乘性加权 / 滤波** | TIS / MIS / RS / IcePop / KPop（本文第 4 节） | 对 $\rho_t$ 封顶、按比率窗或对称二元 KL 硬过滤 | 改动最小、零额外前向，通用开源 baseline |
| **分布对齐重采样** | [Selective Importance Sampling（SIS）](/post/selective-importance-sampling-off-policy-rl) | 基于 Top-$K$ 局部包络做逐 token 拒绝采样，将通过检验的 token 转为权重 $1$ 的 on-policy 样本，其余交下游 IS / 裁剪 | 不丢弃样本、兼顾高权重滞后与低偏差，可叠加 DPPO / CPPO |
| **加性梯度去偏** | [Score Centering（SC）](/post/score-centering-off-policy-rl-gradient) | 在每个中间前缀 $h_t$ 从得分向量减去采样分布平均得分 $\bar{s}_q(h_t)$，消除 Mean-Score Drift | 与乘性 IS 正交，修补截断或掩码后残留的跨步反馈漂移 |
| **稀疏结构锁定** | [MoE Routing Replay（R2 / R3）](/post/moe-rl-routing-replay-r2-r3) | 记录推理或旧策略的离散 Top-$k$ 专家 ID，在训练前反向强制回放 | 针对深层高稀疏 MoE 的离散路由翻转，直接切断级联误差 |

---

## 5. 训推 Bitwise 对齐：现状、工程意义与边界

算法侧矫正是在允许引擎失配的前提下修补梯度。2025 年下半年至 2026 年，另一条系统路线逐步落地：**通过 batch-invariant 确定性算子与训推共享内核，让推理引擎与训练框架在同权重下产出逐比特一致（Bitwise Identical）的 `logprob`**。

### 5.1 三个递进概念与非确定性的根因

工程上常混淆「确定性」「Batch Invariance」和「整网训推一致」，三者实际是逐层包含的关系。最底层的**单算子确定性（Determinism）**指完全相同的输入张量与形状在同一硬件上重复执行时输出逐比特一致。往上一层的 **Batch Invariance** 要求即使 batch size 变化、请求在 batch 中的顺序变化，或序列长度因 Chunked Prefill 与自动前缀缓存（APC）命中而变化，只要某个 token 的前置上下文相同，输出仍逐比特一致——例如同一条 prompt 首次完整 Prefill 与二次命中前缀缓存只算尾部增量 token，两条路径对尾部相同 token 的输出必须二进制相同。最高层的**整网训推 Bitwise 对齐**则跨越推理引擎（Continuous Batching、Paged/Radix KV Cache、解码图）与训练框架（序列打包、激活重计算、分布式并行切分），使整网前向在同权重下满足 `train-infer KL == 0` 且逐 token 最大概率差为 `0`。

Thinking Machines Lab（Horace He 等，2025 年 9 月）在 *Defeating Nondeterminism in LLM Inference* 中指出，现代 LLM 前向算子大多不使用非确定性原子加，固定输入形状下本身可复现；破坏一致性的直接原因是**算子随运行时形状动态切换切分与归约顺序**。浮点数加法不满足结合律（$(a + b) + c \neq a + (b + c)$），以下四类常见优化会改变同一 token 的累加顺序：

- 矩阵乘动态 Split-K / Stream-K 切分：batch size 变化会触发 GEMM 选择不同的 $K$ 轴切分块或核间归约划分。
- 归一化与 Softmax 长度阈值切换：不同序列长度落入不同 kernel 模板，导致分段归约块大小或精度补偿步数变化。
- 注意力 Split-KV 与 KV Cache 布局差异：Prefill、Chunked Prefill 与 Decode 阶段对 KV 块采用不同的分块归约边界。
- 运行时地址依赖优化：部分稀疏或 PagedAttention 内核按物理显存页地址顺序搬运 KV 块，使归约顺序随内存分配状态漂移。

### 5.2 开源生态与旗舰工程实践

Batch-invariant 算子与逐比特对齐已从实验原型进入主流推理库和大规模训练栈。

开源社区方面，Thinking Machines Lab 开源了 `batch_invariant_ops`，改造了三类归约算子：RMSNorm（单核单行数据并行归约）、Matmul（固定分块、禁用动态 Split-K / Stream-K）与 Attention（固定 Split-KV 块长与确定性 KV 写入顺序）。在温度为 $0$ 时，该实现跑满 1000 次无分歧，算子耗时增加约 `~20%`。随后 **vLLM**、**SGLang** 与 **FlashInfer** 陆续合入确定性注意力与 batch-invariant 执行模式，供开源 RL 栈按需开启。

在百万上下文稀疏 MoE 上，**DeepSeek-V4**（`arXiv:2606.19348`）在 RL rollout 中直接采用原生 FP4 量化权重与定制 batch-invariant 算子库（覆盖混合注意力 CSA/HCA 与 MoE 路由块），实现前向 `train-infer KL = 0`。为保住训练吞吐，方案只强制前向逐比特一致，反向沿用高效代理算子，不追求逐比特量化导数。

**MiniMax-M4 / Forge V2.0**（`arXiv:2612.11484` §5.4）将逐比特训推对齐设为 2.74T 模型默认配置，采用「保推理优先」原则：对占壁钟主体的重算子（如 `MegaMoE`），训练侧直接调用推理内核；对推理占比极低的轻量算子（如 `RMSNorm`），推理侧镜像训练实现，同时锁定 `split-k=1` GEMM 与固定归约树 TP All-Reduce。实测数据（详见 [MiniMax-M4 后训练与 RL 设计](/post/minimax-m4-rl-mopd-forge) 第 5.4 节）显示，推理效率为 `97.25%`，训练效率为 `87.50%`，端到端仅损失 `4.36%` 吞吐即清零同权重数值失配。

### 5.3 Bitwise 对齐能解决什么，解决不了什么

放回双重 Importance Ratio 坐标系后，Bitwise 对齐的作用范围与边界都很明确：

![训推 Bitwise 对齐的适用边界与现代 RL 分层架构](./assets/rl-bitwise-boundary-evolution.svg)

Bitwise 对齐主要解决四类同权重引擎问题。第一，它能**清零同权重 Step-0 的 $\rho_t^{\mathrm{mismatch}}$**，消除引擎间数值分歧，让 CISPO 这类对底层偏移敏感、无下界停步的算法稳定跑满长程训练，减少 IS 截断调参负担。第二，它能**消除 APC 命中与 Chunked Prefill 导致的同前缀漂移**，让多轮 Agent 与共享前缀组采样中命中缓存与完整 Prefill 产出相同的激活和 logits。第三，在同步单步 RL 中，当 $\mu_{\theta_{\mathrm{old}}} \equiv \pi_{\theta_{\mathrm{old}}}$ 逐比特成立时，训练框架可直接复用 `rollout_log_prob`，**省去一次整批 `old_log_prob` 前向重算**，同时消除同权重下的 MoE 边界路由翻转。第四，它能在**排障时隔离系统变量**：训练出现 reward 骤降或熵坍缩时，团队可以排除框架数值差异与通信归约序，直接定位算法超参、reward 函数或数据问题。

另一方面，四类结构性偏差超出了 Bitwise 对齐的能力范围。最根本的限制是**异步 / 半异步流水线的权重滞后（$\theta_{\mathrm{roll}} \neq \theta_{\mathrm{train}}$）**：为了维持高吞吐，大规模 RL（包括 Forge V2.0 的半异步滑动窗口及全异步框架）都允许推理节点消费滞后 $1\text{–}k$ 步的权重，权重版本一旦不同，即使每个算子逐比特确定，$r_t^{\mathrm{policy}} \neq 1$ 依然存在。其次，在严格同步框架中进行**多 mini-batch 与多 epoch 样本复用**时，从第 2 个 mini-batch 起策略参数已经改变，仍需信任域约束。第三，许多团队使用**异构精度（FP8 / FP4 / INT4 KV Cache 推理配合 BF16 训练）或投机解码草稿模型**，在快速迭代的开源多模型栈（vLLM / SGLang + `verl`）中维护全算子逐比特一致，除 `5%–20%` 不等的算子吞吐税外，还会带来持续的跨仓库内核同步成本。第四，**采样截断偏差与跨模型策略蒸馏**不在前向算子对齐范围内：`top-p` / `top-k` 截断引发的重归一化偏差属于采样器定义问题，而多教师在线策略蒸馏（MOPD，详见 [在线策略蒸馏到多教师 MOPD](/post/mopd-multi-teacher-on-policy-distillation)）中师生参数本身不同，分布差是学习信号本身，不应也不能靠算子对齐消除。

---

## 6. 工程选型与演进方向

结合上述算法机制与系统边界，不同资源条件的团队可按以下矩阵选型：

| 团队与系统形态 | 推荐底层策略（处理 $\rho_t^{\mathrm{mismatch}}$） | 推荐算法信任域（约束 $r_t^{\mathrm{policy}}$） | 核心取舍 |
| :--- | :--- | :--- | :--- |
| **全栈自研大模型团队**（统一模型与内核栈） | 端到端低精度 QAT + 保推理优先的 Bitwise 对齐（端到端损耗 `< 5%`） | CISPO 或 SAPO + 轻量半异步窗口控制 | 用一次性内核投入换取简洁算法目标与干净归因 |
| **开源多模型实验平台**（vLLM / SGLang + `verl`） | 对齐温度与截断口径、按需开启 MoE R3 路由回放，配合 Token-TIS / KPop 或 SIS + Score Centering | DAPO（稳健 baseline）或 DPPO-KL / CPPO（Bypass 模式，高权重滞后优先） | 避开全算子逐比特维护成本，用算法层吸收残余偏移与异步滞后 |
| **高稀疏 MoE 长思维链 RL** | R3 路由回放或 KPop 对称二元 KL（不与 DPPO / CPPO 混用）；开启 Geometric-RS / Token Veto | GSPO / SAPO 或 DPPO-KL（`clip_ratio_c >= 20`） | 优先压制离散路由跳变与高置信负更新方差，避免固定比率窗误杀探索词 |

从 2025 至 2026 年的公开工作看，后训练 RL 在数值一致性与算法信任域之间正收敛到四条具体做法。

第一是系统对齐与算法信任域分层配合。Bitwise 对齐以低于 `5%` 的吞吐税清掉同权重引擎噪声；算法信任域处理异步权重滞后、多步样本复用和探索-利用权衡。两层解决双重比率中的不同因子，互相补充。

第二是训推内核同源与端到端低精度 QAT。DeepSeek-V4 与 MiniMax-M4 从预训练或中间训练阶段起贯通统一块缩放低精度 QAT 与共享前向内核，避免在后训练阶段用 BF16 模拟 FP4 / FP8 再事后修补误差，让训练前向、RL rollout 与线上 Serving 共用同一套数值契约。

第三是信任域度量从固定比率转向概率空间散度。GRPO 和 IcePop 依赖固定比率区间，对绝对概率尺度失明且超界硬归零；DPPO / KPop 引入二元散度，CPPO 加入自回归前缀累积预算，SAPO 采用非对称平滑软门控，Score Centering 补充加性梯度去偏，整体转向概率尺度感知、连续可微且区分更新方向的约束。

第四是监督信号向稠密在线反馈扩展。稀疏终局 reward 在数万 token 序列上会放大策略梯度方差，提高系统对微小数值偏移的敏感度；多教师在线策略蒸馏（MOPD）与 Hybrid OPD + RLVR 提供逐 token 稠密反馈，从监督源头降低梯度方差，与低方差信任域配合支撑更大规模的算力扩展。

---

## 参考文献

1. Ronald J. Williams. **[Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696)**. Machine Learning, 8(3–4):229–256, 1992. — 提出 REINFORCE 与 Log-Derivative Trick，奠定无模型策略梯度与 baseline 降方差基础，对应第 1.1–1.2 节。
2. Richard S. Sutton, David A. McAllester, Satinder P. Singh, and Yishay Mansour. **[Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)**. NeurIPS 1999. — 确立策略梯度定理，证明策略梯度不依赖环境状态转移导数，对应第 1.1 节。
3. John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan, and Pieter Abbeel. **[High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)**. arXiv:1506.02438, 2015. — 提出 GAE（Generalized Advantage Estimation），确立基于 Critic 网络 $V_\phi$ 的低方差 advantage 与 baseline 估计，对应第 1.2 节。
4. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. **[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)**. arXiv:1707.06347, 2017. — 提出基于重要性采样比率裁剪的 PPO-Clip 信任域 surrogate objective，对应第 1.2 节与第 2–3 节。
5. Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. **[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)**. arXiv:2402.03300, 2024. — 提出 GRPO 算法与组内相对 advantage 估计，是本文无 Critic 策略梯度演进起点。
6. DeepSeek-AI. **[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)**. arXiv:2501.12948, 2025. — 验证 GRPO 在长思维链可验证 reward 强化学习（RLVR）中的大规模扩展。
7. Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, et al. (ByteDance Seed & Tsinghua AIR). **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**. arXiv:2503.14476, 2025. — 提出 Clip-Higher、Token 级策略梯度损失、动态采样与软超长惩罚，对应第 3.2 节。
8. MiniMax Team. **[MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)**. arXiv:2506.13585, 2025. — 提出 CISPO 的 stop-gradient 截断重要性权重目标，对应第 3.4 节。
9. Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, Rui Men, An Yang, Jingren Zhou, and Junyang Lin (Qwen Team). **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — 提出基于序列几何平均比率的 GSPO 算法，对应第 3.3 节。
10. Chang Gao, Chujie Zheng, Xiong-Hui Chen, Kai Dang, Shixuan Liu, Bowen Yu, An Yang, Shuai Bai, Jingren Zhou, and Junyang Lin (Qwen Team). **[Soft Adaptive Policy Optimization](https://arxiv.org/abs/2511.20347)**. arXiv:2511.20347, 2025. — 提出带非对称温度的平滑 Sigmoid 软门控 SAPO 算法，对应第 3.3 节。
11. Penghui Qi, Xiangxin Zhou, Zichen Liu, Tianyu Pang, Chao Du, Min Lin, and Wee Sun Lee (Sea AI Lab & NUS). **[Rethinking the Trust Region in LLM Reinforcement Learning](https://arxiv.org/abs/2602.04879)**. arXiv:2602.04879, 2026. — 分析比率裁剪的概率尺度缺陷，提出基于 Binary-KL / Binary-TV 的 DPPO 散度信任域，对应第 3.5 节。
12. Renjie Mao, Xiangxin Zhou, Lvfang Tao, Yixin Ding, Yu Shi, Yongguang Lin, Yuheng Wu, Honglin Zhu, Qian Qiu, and Wenxi Zhu (Tencent Hunyuan). **[Beyond Uniform Token-Level Trust Region in LLM Reinforcement Learning](https://arxiv.org/abs/2606.10968)**. arXiv:2606.10968, 2026. — 提出位置加权与前缀累积散度预算算法 CPPO（上游实现见 [`verl-project/verl#6731`](https://github.com/verl-project/verl/pull/6731)），对应第 3.6 节。
13. Feng Yao, Liyuan Liu, Dinghuai Zhang, Chengyu Dong, Jingbo Shang, and Jianfeng Gao. **[Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl)**. Technical Blog, 2025. — 揭示推理与训练引擎解耦导致的隐性 off-policy 问题并提出 Token-TIS 矫正，对应第 4.1 节。
14. Jiacai Liu, Yingru Li, Yuqian Fu, Jiawei Wang, Qian Liu, and Yu Shen. **[When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch](https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Inference-Training-Mismatch-271211a558b7808d8b12d403fd15edda)**. Technical Blog, 2025. — 从 $D_{\mathrm{TV}}$ 与 $\chi^2$ 散度刻画训推失配崩溃机理并提出 MIS，对应第 4.1 节。
15. verl Contributors. **[Rollout Correction in verl](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)**. verl Official Documentation, 2025–2026. — 定义 Decoupled 与 Bypass 双模式及正交的 `rollout_is` / `rollout_rs` / Token Veto 流水线，对应第 1.4 节与第 4.1 节。
16. Ling Team (inclusionAI / Ant Group). **[Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model](https://arxiv.org/abs/2510.18855)**. arXiv:2510.18855, 2025. — 在万亿参数 MoE 模型 Ring-1T 中提出双侧跨引擎比率掩码 IcePop，对应第 4.2 节。
17. Jia Guo, Yan Sun, Zhenyu Huang, Zihao Wang, Zujie Wen, Zhiqiang Zhang, Jun Zhou, and Stanley Kok (Ant Group & NUS). **[KPop: Taming Training–Inference Mismatch in Reinforcement Learning with Adaptive Masking Regions](https://ringtech.notion.site/kpop)**. Technical Report, 2026. — 提出基于对称二元 KL 散度的自适应滤波方法 KPop（应用于 Ring-2.6-1T），对应第 4.2 节。
18. Horace He and Thinking Machines Lab. **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Thinking Machines Lab Blog, 2025. — 定位动态 batch size 改变浮点归约序的根因，并提出 RMSNorm / Matmul / Attention 的 batch-invariant 算子方案，对应第 5.1–5.2 节。
19. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — 披露原生 FP4 推理对齐、batch-invariant 定制算子库及「前向逐比特确定 + 反向代理梯度」取舍，对应第 5.2 节。
20. MiniMax Team. **[MiniMax-M4 Technical Report](https://arxiv.org/abs/2612.11484)**. arXiv:2612.11484, 2026. — 披露 2.74T 模型中 CISPO、端到端 FP4 QAT 与 Forge V2.0 保推理优先逐比特对齐（`95.64%` 端到端效率）的生产实践，对应第 3.4 节与第 5.2 节。
