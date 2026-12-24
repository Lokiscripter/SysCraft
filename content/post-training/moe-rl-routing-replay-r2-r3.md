---
title: "MoE 强化学习中的 Routing Replay（R2 / R3）：数学根因、偏置权衡与训推工程实现"
subtitle: "从一阶近似失效与离散 Top-k 路由翻转出发，拆解 R2/R3 机制、门控梯度流向与 verl/Megatron/vLLM/SGLang/slime 落地细节"
date: "2026-12-16"
updated: "2026-12-16"
category: "post-training"
keywords: ["Router Replay", "MoE", "训推一致性", "verl", "Off-Policy"]
summary: "MoE 模型在 RL 后训练中对训推数值漂移与参数滞后高度敏感，微小门控扰动即可触发离散 Top-k 专家切换并放大重要性采样方差。本文拆解 R2 与 R3 的数学机制、反向门控梯度流向与偏置-方差权衡，并结合 Megatron-LM、verl、vLLM、SGLang 与 slime 源码分析工程实现。"
featured: false
---

在混合专家（Mixture-of-Experts，MoE）大语言模型的强化学习后训练中，生成轨迹（Rollout）通常由 vLLM 或 SGLang 执行，参数更新则交由 Megatron-LM 或 FSDP/VeOmni 完成。即便两侧加载完全相同的权重检查点，低精度量化（FP8/BF16）、算子归约顺序与并行切分的微小差异，也会在路由器（Router）的离散 Top-$k$ 选路边界上被迅速放大。

对稠密模型而言，单层 $10^{-3}$ 量级的数值误差通常只造成连续的微小概率偏移；但在深层 MoE 模型中，同样的扰动足以让部分 token 在前几层切换激活专家，经残差流逐层放大后，最终导致训练侧与推理侧的对数概率剧烈分叉、重要性采样（Importance Sampling，IS）比值出现长尾尖峰，进而触发熵坍缩或奖励骤降。

为了压制稀疏路由引入的分布失配，社区先后发展出两类 **Routing Replay（路由回放）** 机制：**Vanilla Routing Replay（R2）** 在训练引擎内记录旧策略的选路并在多步更新中复现，主要用于消除参数滞后引起的专家漂移；**Rollout Routing Replay（R3）** 进一步在推理引擎采样阶段记录每个 token 的实际激活专家 ID，并在训练前向与激活重计算反向中强制回放，直接闭合训推两侧的离散路由差异。

在 Syscrafts 的后训练专题中，本文与 [GRPO 算法机制](#/post/grpo-algorithm-mechanics)、[Selective Importance Sampling（SIS）](#/post/selective-importance-sampling-off-policy-rl)、[Score Centering](#/post/score-centering-off-policy-rl-gradient) 以及 [MiniMax-M4 与 Forge V2.0 的比特级训推对齐](#/post/minimax-m4-rl-mopd-forge) 互为补充：后几篇分别从损失裁剪、拒绝采样、梯度中心化与底层确定性内核切入，本文则聚焦 **MoE 稀疏路由层** 的对齐机制、优化偏置与跨框架分布式落地。

## 1. 理论根因：Token 级代理为何在 MoE 上失效

### 1.1 序列级目标的一阶近似与双源误差分解

设模型参数为 $\theta$，训练引擎中的策略分布为 $\pi_\theta$，推理引擎使用旧权重 $\theta_{\mathrm{old}}$ 执行采样的策略分布为 $\mu_{\theta_{\mathrm{old}}}$。给定提示词 $x \sim \mathcal{D}$、完整回复 $y = (y_1, \dots, y_{|y|})$ 以及序列级标量奖励 $R(x, y)$，强化学习的真实优化目标是最大化期望序列奖励：

$$
\mathcal{J}^{\mathrm{seq}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big]
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)}\, R(x, y)
\right]
$$

对 $\theta$ 求梯度，得到精确的序列级重要性采样策略梯度：

$$
\nabla_\theta \mathcal{J}^{\mathrm{seq}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)}\, R(x, y)
\sum_{t=1}^{|y|} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

在长思维链场景下，序列级概率比 $\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)} = \prod_{t=1}^{|y|} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}$ 会随序列长度呈指数级发散或坍缩，直接优化在数值上极不稳定。主流算法（REINFORCE、PPO、[GRPO](#/post/grpo-algorithm-mechanics)）因此改用 Token 级代理目标：

$$
\mathcal{J}^{\mathrm{token}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\sum_{t=1}^{|y|}
\operatorname{sg}\!\left[
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
\right]
R(x, y)\, \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

其中 $\operatorname{sg}[\cdot]$ 表示停止梯度（stop-gradient）。论文 *Stabilizing Reinforcement Learning with LLMs: Formulation and Practices*（`arXiv:2512.01374`）指出，**$\mathcal{J}^{\mathrm{token}}(\theta)$ 是 $\mathcal{J}^{\mathrm{seq}}(\theta)$ 在 $\pi_\theta \approx \mu_{\theta_{\mathrm{old}}}$ 附近的一阶近似**：求导后可得

$$
\nabla_\theta \mathcal{J}^{\mathrm{token}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\sum_{t=1}^{|y|}
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}\,
R(x, y)\, \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

当且仅当 $\pi_\theta = \mu_{\theta_{\mathrm{old}}}$ 时，序列级比值与所有 Token 级比值同时等于 $1$，$\nabla_\theta \mathcal{J}^{\mathrm{token}}(\theta) = \nabla_\theta \mathcal{J}^{\mathrm{seq}}(\theta)$ 严格成立。一旦两者偏离，一阶近似误差会随序列长度累积。为定位偏离来源，可引入「训练引擎在旧权重 $\theta_{\mathrm{old}}$ 下重算的策略」$\pi_{\theta_{\mathrm{old}}}$，将单步 Token 级 IS 比值分解为两项乘积：

$$
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
= \underbrace{\frac{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}}_{\text{训推差异（Training-Inference Discrepancy）}}
\;\times\;
\underbrace{\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}}_{\text{策略滞后（Policy Staleness）}}
$$

这一分解给出了两个独立的误差源：

1. **训推差异（$\pi_{\theta_{\mathrm{old}}} / \mu_{\theta_{\mathrm{old}}}$）**：权重完全相同，但推理引擎与训练引擎的浮点格式（如 FP8 vs. BF16）、GEMM 分块、FlashAttention 变体、并行归约顺序不同，使同输入产出不同的 logits。即便采用严格单步 on-policy 更新（$\theta = \theta_{\mathrm{old}}$），这一项仍然非 $1$。
2. **策略滞后（$\pi_\theta / \pi_{\theta_{\mathrm{old}}}$）**：同一批 Rollout 切分为多个 mini-batch 做多步更新，或异步流水线消费旧版本权重生成的轨迹，使当前参数 $\theta$ 偏离采样时的 $\theta_{\mathrm{old}}$。

### 1.2 MoE 离散 Top-k 切换的残差级联放大

把稀疏专家路由显式写进条件概率后，上述比值分解会暴露 MoE 特有的非平滑断裂。记位置 $t$ 在全部 $L$ 层 MoE 中激活的专家索引集合分别为推理侧 $e^{\mu}_{\mathrm{old}, t}$、训练侧旧策略 $e^{\pi}_{\mathrm{old}, t}$ 与训练侧当前策略 $e^{\pi}_{t}$：

$$
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
= \underbrace{
\frac{\pi_{\theta_{\mathrm{old}}}\!\left(y_t \mid x, y_{<t},\, e^{\pi}_{\mathrm{old}, t}\right)}
{\mu_{\theta_{\mathrm{old}}}\!\left(y_t \mid x, y_{<t},\, e^{\mu}_{\mathrm{old}, t}\right)}
}_{\text{训推数值 + 路由差异}}
\;\times\;
\underbrace{
\frac{\pi_\theta\!\left(y_t \mid x, y_{<t},\, e^{\pi}_{t}\right)}
{\pi_{\theta_{\mathrm{old}}}\!\left(y_t \mid x, y_{<t},\, e^{\pi}_{\mathrm{old}, t}\right)}
}_{\text{参数滞后 + 专家漂移}}
$$

在每个 MoE 层 $\ell$，路由器对归一化后的隐藏状态 $h_t^{(\ell)}$ 线性投影得到门控得分 $g_t^{(\ell)} = W_{\mathrm{gate}}^{(\ell)} h_t^{(\ell)} \in \mathbb{R}^{E}$，再通过离散的 $\operatorname{TopK}(\cdot, k)$ 选出 $k$ 个专家参与计算。这个算子在「第 $k$ 名与第 $k+1$ 名专家得分接近」的区域是不连续的：

- **第一步触发**：假设训练侧与推理侧仅因 BF16 舍入或并行归约顺序存在 $10^{-3}$ 量级的门控 logit 扰动，只要第 $k$ 名与第 $k+1$ 名专家的得分差小于该扰动，该 token 就会在层 $\ell$ 发生离散专家翻转（$e^{\pi, (\ell)}_{\mathrm{old}, t} \neq e^{\mu, (\ell)}_{\mathrm{old}, t}$）。
- **逐层残差级联**：一旦第 $\ell$ 层换掉了其中一个专家，该 token 的残差输出 $h_t^{(\ell+1)}$ 就会引入与两个专家输出差成正比的有限幅度跳变——这一跳变往往比原始数值噪声高出一个数量级，从而在第 $\ell+1, \dots, L$ 层诱发更多路由翻转。
- **双源叠加失效**：在 *Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers*（`arXiv:2510.11370`）的实测中，即便输入与权重完全一致，MoE 路由在训推两端（甚至不同 batch 切分下）也会出现明显的专家分歧；进入多步 off-policy 更新后，门控权重自身的更新又叠加出第二层翻转（$e^{\pi}_{t} \neq e^{\pi}_{\mathrm{old}, t}$），使大量 token 的有效子网络结构发生跳变，最终击穿 Token 级一阶近似的有效区间。

## 2. R2 与 R3 机制拆解：消除哪一类漂移，付出什么代价

Routing Replay 的核心做法很直接：**在前向与反向计算中覆盖 $\operatorname{TopK}$ 选出的离散专家索引，强制模型沿固定子网络路径计算条件概率**。根据「记录谁的路由索引」以及「何时回放」，工程上形成 **R2** 与 **R3** 两种模式。

![标准动态路由、Vanilla Routing Replay（R2）与 Rollout Routing Replay（R3）的作用范围及偏置-方差权衡对照](./assets/moe-routing-mismatch-r2-r3-mechanism.svg)

### 2.1 三种路由模式逐项对比

| 对比维度 | 无回放（动态路由） | Vanilla Routing Replay（R2） | Rollout Routing Replay（R3） |
| :--- | :--- | :--- | :--- |
| **提出 / 系统化出处** | 标准 PPO / GRPO | GSPO 基线（`arXiv:2507.18071`）；系统分析见 `arXiv:2512.01374` | `arXiv:2510.11370`（Ma et al.）；系统分析见 `arXiv:2512.01374` |
| **Rollout 阶段路由** | 推理动态路由 $e^{\mu}_{\mathrm{old}, t}$ | 推理动态路由 $e^{\mu}_{\mathrm{old}, t}$（不回传） | 推理动态路由 $e^{\mu}_{\mathrm{old}, t}$，并捕获返回 `[T-1, L, K]` |
| **训练侧 `old_log_prob` 阶段** | 训练动态路由 $e^{\pi}_{\mathrm{old}, t}$ | 训练动态路由 $e^{\pi}_{\mathrm{old}, t}$，并执行 **`RECORD`** 缓存 | 执行 **`REPLAY_FORWARD`**，强制回放推理路由 $e^{\mu}_{\mathrm{old}, t}$ |
| **Actor 更新前向 / 重计算反向** | 训练动态路由 $e^{\pi}_{t}$ | 执行 **`REPLAY_FORWARD` / `REPLAY_BACKWARD`**，回放 $e^{\pi}_{\mathrm{old}, t}$ | 执行 **`REPLAY_FORWARD` / `REPLAY_BACKWARD`**，回放 $e^{\mu}_{\mathrm{old}, t}$ |
| **消除的误差因子** | 无 | 消除**策略滞后**中的路由翻转（令 $e^{\pi}_{t} \equiv e^{\pi}_{\mathrm{old}, t}$） | 同时消除**训推差异**与**策略滞后**中的路由翻转（令 $e^{\pi}_{\mathrm{old}, t} = e^{\pi}_{t} \equiv e^{\mu}_{\mathrm{old}, t}$） |
| **残余分布差异** | 训推数值 + 训推路由 + 参数滞后 + 路由滞后 | 训推数值 + **训推路由** + 连续参数滞后 | 训推数值（仅连续算子误差）+ 连续参数滞后 |
| **额外系统复杂度** | 无 | 仅修改训练引擎（无需改动推理引擎与轨迹传输） | 需推理引擎返回 `routed_experts`，并贯穿 Buffer/Packing/CP/SP/PP 对齐 |
| **引入的优化偏置** | 无（但方差极高） | 仅在多步 off-policy 更新（$\theta \neq \theta_{\mathrm{old}}$）时引入偏置 | Step 0 即锁定推理专家（若存在严重训推偏移或高 staleness，偏置累积更快） |

两者的分工边界可以从上面的分解式一眼看清：

- **R2 治「多步滞后」不治「训推失配」**：在单步严格 on-policy 训练（1 个 mini-batch 即同步权重）里，根本不存在 $\theta \neq \theta_{\mathrm{old}}$ 的多步参数滞后，此时 R2 几乎不起作用；而在多 mini-batch / 多 epoch 的 off-policy 训练里，R2 把训练引擎首次算出的 $e^{\pi}_{\mathrm{old}, t}$ 锁住，能防止后续更新步里的专家切换，却对推理侧 $e^{\mu}_{\mathrm{old}, t}$ 与训练侧 $e^{\pi}_{\mathrm{old}, t}$ 之间的初始裂缝无能为力。
- **R3 同时收紧「训推路由」与「滞后路由」**：R3 从源头把推理引擎实际走过的专家路径 $e^{\mu}_{\mathrm{old}, t}$ 带回训练侧，即便在 Step 0 也能让训练侧激活与推理侧完全一致的专家集合，大幅压低训推 KL 与 IS 尾端尖峰。

`arXiv:2512.01374` 在 30B MoE 模型（数十万 GPU 小时规模）上的系统实验验证了这一边界：在严格 on-policy 设定下，基础策略梯度配合 IS 修正与 R3 即可获得很高的稳定性；一旦引入多步 off-policy 更新来提高吞吐，将比率裁剪（Clipping）与 Routing Replay 结合使用成为压制策略滞后失稳的关键手段。

### 2.2 常见误解澄清：R2/R3 并不冻结 Router 门控梯度

工程讨论中常把 Routing Replay 简称为「冻住 Router」，这种说法容易引起误解：**R2 和 R3 冻结的只是离散专家索引 `top_indices`，并未切断门控权重 $W_{\mathrm{gate}}$ 的反向梯度**。

查阅 `NVIDIA/Megatron-LM` 主干源码 [`megatron/core/transformer/moe/router_replay.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/router_replay.py) 与 [`moe_utils.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/moe_utils.py)，回放路径的核心实现仅两行：

```python title="megatron/core/transformer/moe/router_replay.py (excerpt)"
elif self.router_replay_action == RouterReplayAction.REPLAY_FORWARD:
    top_indices = self.target_topk_idx.to(scores.device)
    # 不再调用 torch.topk，而是直接按回放索引从当前可微 scores 中 gather 概率
    probs = scores.gather(1, top_indices)
    return probs, top_indices
```

因为 `scores` 仍然由当前参数 $W_{\mathrm{gate}}$ 实时前向算出且保留在 autograd 计算图中，`scores.gather(1, top_indices)` 只是把索引选择替换成了外部常量。不同门控激活形式下的梯度流向略有差异：

| 门控得分配置（Megatron-LM `moe_utils.py`） | 回放前向计算路径 | 反向传播对 $W_{\mathrm{gate}}$ 的梯度覆盖范围 |
| :--- | :--- | :--- |
| **`softmax` + `use_pre_softmax=True`** | 先对全专家 logits 做 `softmax` 得 `scores`，再 `gather(scores, top_indices)` | **全部 $E$ 个专家列均收到梯度**（经全局 softmax Jacobian：正负竞争推拉选中与未选中专家） |
| **`softmax` + `use_pre_softmax=False`**（Post-Softmax） | 先 `gather(logits, top_indices)`，再仅在 $k$ 个选中专家上做 `softmax` | **仅回放的 $k$ 个专家列收到门控梯度**，其余 $E-k$ 个专家的门控梯度为 $0$ |
| **`sigmoid`**（如 DeepSeek-V3 风格） | `scores = sigmoid(logits)`，跳过 `scores + expert_bias` 排序，直接 `gather(scores, top_indices)` 并归一化 | **仅回放的 $k$ 个专家列收到门控梯度**，其余 $E-k$ 个专家的门控梯度为 $0$ |

> [!IMPORTANT] 真正被屏蔽的梯度来自哪里？
> 在上述三种配置中，$W_{\mathrm{gate}}$ 都继续接收有效梯度并演化，因此在下一轮 Rollout 中路由选择依然会更新。Routing Replay 真正阻断的是**「当前策略 $\pi_\theta$ 本应新选中的专家 $e \in e^{\pi}_t \setminus e^{\mathrm{replay}}_t$」的专家 MLP 权重梯度**（以及在 post-softmax/sigmoid 下这部分专家的门控梯度）。这正是回放偏置的精确物理来源。

### 2.3 偏置-方差权衡、失效边界与 2026 演进方向

锁定离散专家路径本质上是一笔典型的**偏置-方差交易（Bias-Variance Trade-off）**：

1. **低滞后区（Step 0 或少量 mini-batch）**：真实路由切换率低（大多源自数值抖动而非策略真实演化），此时 R3 消除了离散跳变造成的巨大方差，引入的偏置微乎其微，收益远大于代价。
2. **高滞后或严重训推偏移区（大步长、多 epoch、深度异步 RL）**：参数 $\theta$ 偏离 $\theta_{\mathrm{old}}$ 较远后，当前策略 $\pi_\theta$ 在越来越多位置上原生希望切换到新专家。继续强行回放陈旧的 $e^{\mu}_{\mathrm{old}, t}$ 会带来两类负面效应：
   - **梯度方向偏置**：新专家的 MLP 权重完全收不到反向更新，训练梯度与真实 $\nabla_\theta \log \pi_\theta$ 的余弦相似度随翻转率单调下滑；
   - **极端权重-索引错配**：在极少数位置上，推理侧记录的旧专家在当前训练器中的实时门控概率可能已跌至极低值，按该旧索引强行 `gather` 后，一方面使归一化后的组合权重失真，另一方面令反向梯度落到几乎已被策略放弃的专家分支上。

围绕这一偏置上限，2026 年的后续研究沿三个方向推进：

- **选择性过滤替代无条件回放（RDC）**：*Router Drift Control*（`arXiv:2610.21682`）直接量化了 R3 丢失原生训练专家贡献所带来的梯度偏置，转而把「Rollout 与训练侧的路由分歧度」作为 off-policy staleness 信号，在序列级别拒绝高漂移轨迹，保留低漂移样本的原生路由与无偏梯度。在异步 RL 中，RDC + TIS 在 AIME 2024/2025 上比单用 R3 提升 4.5 个百分点。
- **预测式路由回放（PR2）**：*PR2: Predictive Routing Replay*（`arXiv:2606.00395`）为每个路由器挂接轻量演化预测器，在 Rollout 阶段按预测后的短期演化分布选路并在训练侧回放，试图在保持训推一致的同时让梯度提前流向即将活跃的新专家。
- **回放轨迹驱动的动态负载均衡（ReLibra / RoutePack / Rollout-Driven EPLB）**：一旦系统已经为了 R3 捕获了完整的 `[T, L, K]` 路由轨迹，训练引擎在 micro-batch 启动前就已**精确预知**每个专家的 token 负载，不必再靠历史步统计盲猜。*ReLibra*（`arXiv:2605.08639`）、*RoutePack*（`arXiv:2608.12146`）以及 [MiniMax Forge V2.0 §5.4](#/post/minimax-m4-rl-mopd-forge) 的 Rollout-Driven EPLB 都利用这份先验做跨节点专家重排与节点内热点专家动态复制，反过来带来 15%–60% 级别的 MoE 训练吞吐提升。

## 3. 端到端工程实现：从推理捕获到 Megatron / verl / slime 分布式回放

把 R3 真正接入百卡至千卡级 RL 系统，难点不在两行 `scores.gather(1, top_indices)`，而在于**推理引擎、轨迹缓冲区与 4D 并行训练引擎之间的索引契约对齐**。哪怕多出一个 token、少算一层稠密层，或者 Context Parallel 切分顺序差了一步，回放就会把错误的专家索引张冠李戴到整条序列上，比不开启 R3 更早训崩。

![MoE R3 端到端数据流：推理引擎 routed_experts 捕获、轨迹打包与 Megatron/verl 分布式回放管线](./assets/moe-r3-rollout-trainer-pipeline.svg)

### 3.1 推理引擎侧捕获：vLLM 与 SGLang 的张量布局与前缀缓存约束

在推理侧，**vLLM** 与 **SGLang** 都已在上游主干原生支持 R3 所需的专家路由捕获，但在接口形态与缓存语义上存在值得注意的细节：

1. **vLLM（`--enable-return-routed-experts` / `AuxOutputConfig`）**：
   - **输出契约**：开启后每条完成请求在 `CompletionOutput.routed_experts`（离线）或 base64 编码 `.npy`（HTTP `/v1/*completions`、`/inference/v1/generate`）中返回形状为 **`(num_tokens - 1 - routed_experts_prompt_start, num_layer_visits, num_experts_per_tok)`** 的数组。数据类型在专家数 $\le 256$ 时为 `uint8`，超过 256 时为 `uint16`，存储逻辑专家 ID。
   - **尾 token 少一行（`len - 1`）**：最后一个采样出的 token 不会再送入下一次模型前向，因此天然没有路由记录。训练侧拼装完整序列时，必须在末尾补一行占位（例如 `verl` 在 `router_replay_utils.py` 中对 `route_len == input_len - 1` 自动追加一行全零占位，且该末尾位置不进入 `response_mask` 损失）。
   - **Prefix Caching 必须开启且与行存储绑定**：早期版本曾要求关闭前缀缓存；当前 vLLM 主干（`docs/training/rollout_artifacts/routed_experts.md`）要求**必须开启 Prefix Caching**，由 `aux_output_connector` 在 TP Rank 0 主机内存中按 KV 块哈希缓存路由行。多轮 Agent 场景通过 `routed_experts_prompt_start` 跳过客户端已持有的历史前缀，并建议按 Session ID 做一致性哈希亲和路由，避免换副本触发整段重算；大规模异步集群还可通过 `object_key_prefix` 把路由行直接写入共享对象存储（如 Mooncake），借助 `cache_salt` 与 `AuxSampleReleaser` 在同组 GRPO 样本或分叉轨迹间复用前缀路由。
   - **混合注意力与混合稠密/MoE 边界**：对含 Gated Delta Net + 全注意力的多 KV 组混合架构（如 Qwen3.5），需 vLLM `>= 0.22.0` 以保证捕获缓冲区尺寸正确（`verl` PR `#6922` 在启动期直接做版本门禁）；若启用 `compact_layers: true`，稠密层不占行，否则稠密层行填 `0` 并按绝对 `decoder_layer` 索引。

2. **SGLang（`--enable-return-routed-experts` + 请求级 `return_routed_experts`）**：
   - **共享专家列裁剪与 DP/A2A 还原**：`python/sglang/srt/state_capturer/routed_experts.py` 中的 `RoutedExpertsCapturer` 在设备端缓冲中会预留融合共享专家列（`device_topk_size = topk_size + num_shared_columns`），回传主机缓冲与用户输出时统一截断为 `[:topk_size]`；在启用 DP-Attention 或分散式 All-to-All 后端时，先经 `attn_tp_all_gather_into_tensor` 在 attention-TP 组内拼齐当前 DP rank 的本地行再读出（PR `#48691`）。
   - **Pipeline Parallel 中继与重 Prefill 复用**：在 PP > 1 场景下，各 Stage 通过 `PP_ROUTED_EXPERTS_KEY` 把本 Stage 负责层的路由行随激活接力传给下一级，最终由 I/O Rank 汇总完整层维；同时支持在会话重新 Prefill 时复用首次计算的路由记录（PR `#46209`），保持多轮轨迹内的路由一致。

### 3.2 路由元数据开销：存储格式、内存账本与 KV Cache 占比

每条长度 $T$ 的序列需要记录 `[T - 1, L_moe, K]` 个逻辑专家 ID。选择紧凑整型（$E \le 256$ 用 `uint8` 占 1 字节，$E > 256$ 用 `uint16` 占 2 字节）还是直接按 PyTorch 索引默认 `int64`（8 字节）常驻显存，开销相差 **4–8 倍**：

| 模型与存储格式 | 单 Token 字节数 | 单条 32K 序列 | 单条 128K 序列 | 全局 8M-Token RL Batch |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B**（48 层，128 专家，$K=8$，`uint8`） | `384 B/tok` | `12.00 MiB` | `48.00 MiB` | `3.00 GiB` |
| **DeepSeek-V3**（58 MoE 层，256 专家，$K=8$，`uint8`） | `464 B/tok` | `14.50 MiB` | `58.00 MiB` | `3.62 GiB` |
| **64 层 384 专家 MoE**（$K=8$，`uint16`） | `1024 B/tok` | `32.00 MiB` | `128.00 MiB` | `8.00 GiB` |
| **64 层 MoE 未压缩 `int64`**（训练索引默认 dtype） | `4096 B/tok` | `128.00 MiB` | `512.00 MiB` | **`32.00 GiB`** |

横向对照 KV Cache 可以直接看出这一负载的量级：以 Qwen3-30B-A3B 为例，BF16 KV Cache 约占 `96 KiB/tok`，而 `uint8` 路由索引仅占 `384 B/tok`，**只有 KV Cache 体积的 `0.4%`**（与 vLLM 官方文档测算一致）。只要推理侧与传输总线严格保持 `uint8`/`uint16`，仅在训练单层执行 `gather` 前就地转为 `int64`/`int32`，路由元数据本身不会成为主机内存瓶颈；真正容易踩坑的是把整批全层 `int64` 张量提前复制到每个 Pipeline Stage 的 HBM 上。

### 3.3 训练内核侧 Hook：Megatron-LM 原生 `RouterReplay` 状态机

早期 `verl` 通过运行时猴子补丁（`router_replay_patch.py`）替换 `TopKRouter.routing` 来接入回放；目前 `NVIDIA/Megatron-LM` 主干已在 `megatron/core/transformer/moe/router_replay.py` 中原生内建了完整的 `RouterReplay` 基础设施，通过 `TransformerConfig.moe_enable_routing_replay=True` 开启：

- **三态状态机（`RouterReplayAction`）**：
  - `RECORD`：正常执行 `default_compute_topk` 并将 `top_indices` 写入 `recorded_topk_idx`（供 R2 的 `old_log_prob` 阶段使用）；
  - `REPLAY_FORWARD`：读取 `target_topk_idx` 并在可微 `scores` 上执行 `scores.gather(1, top_indices)`；同时在 `set_target_indices` 阶段把该张量压入 `replay_backward_list` 队列；
  - `REPLAY_BACKWARD`：当启用激活重计算（Activation Recomputation，例如 `recompute_granularity=full` 或选择性 `moe` 重计算）时，反向传播会重新执行 MoE 路由前向，此时从 `replay_backward_list.pop(0)` 按 FIFO 顺序弹出对应 micro-batch 的目标索引，确保反向重算出的专家路径与前向逐 token 一致。
- **CUDA Graph 与异步调度兼容（PR `#7310`）**：支持为所有 MoE 层绑定连续静态 GPU 缓冲区（`set_global_static_buffers`），并在异步记录模式下采用双缓冲 `[2, max_tokens, num_layers, topk]` 避免 D2H 拷贝竞争。
- **序列分块与选择性 MoE 重计算兼容（`ChunkedRouterReplay`，PR `#8463`）**：当超长序列在单层内按 chunk 多次调用 `MoELayer.forward` 时，原单次调用假设会因行数不匹配报错；`ChunkedRouterReplay` 按每个 chunk 的 token 切片将子索引显式绑定到单次 `MoELayer.forward(replay_topk_idx=...)` 调用上，即便 autograd 乱序重算被 checkpoint 的 chunk，也能精准复现各自路由。

### 3.4 分布式对齐：verl（Megatron / VeOmni）与 slime 的工程差异

把 `[T, L, K]` 的全局路由索引送入开启了 Sequence Packing（THD）、TP/SP、CP、EP 与 PP/VPP 的训练集群时，所有框架都必须遵守一条铁律：**路由索引张量的打包、填充、量化对齐与切分映射，必须与 `input_ids` 完全同构**。

1. **`verl`（核对主干 commit `91b5caeb`，2026-12-15）**：
   - **配置统一化**：通过 `RouterReplayConfig(mode="disabled" | "R2" | "R3")` 配置训练引擎（`actor.megatron.router_replay.mode` 或 `actor.veomni.router_replay.mode`），R3 模式下同步开启 `rollout.enable_rollout_routing_replay=True`。
   - **THD 打包、CP 双布局与 SP 同步**：在 `verl/workers/engine/megatron/utils/router_replay_utils.py` 中，`set_router_replay_data` 复用与模型完全相同的 `preprocess_thd_engine`、`quant_align_size` 与 `_context_parallel_layout`（严格同步 `zigzag` 与 `contiguous` 两种 CP 布局——两种切分格局的对齐细节参见 [CP 与 Sequence Packing 下的 LogP 显存优化](#/post/verl-cp-packing-logp-memory-opt)），随后调用 `scatter_to_sequence_parallel_region` 把路由行精准散射到各 SP rank。R2 录制路径则反向执行 `gather_from_sequence_parallel_region`（`merge_router_topk_indices`）拼回完整序列。
   - **VPP 乱序重排与混合层/MTP 隔离**：开启 Interleaved 1F1B（VPP）时，同一 GPU 交替执行多个不连续的虚拟流水级，`reorder_and_merge_vpp_layers` 依赖 Megatron 的 `get_schedule_table` 重建 `(microbatch_id, model_chunk_id)` 映射表，将乱序录制的分块按物理层序重排合并；同时 `iter_model_routers` 仅遍历 `decoder` 下的 `TopKRouter`，既通过 `is_moe_layer` 兼容稠密/MoE 混合层（VeOmni 侧亦在 PR `#9200` 补齐按绝对 `decoder_layer` 索引），又屏蔽了从 1 重新编号的 MTP 层以防层号冲突。
   - **局部缺失容错（`replay_mask`）**：当多轮工具调用（PR `#8721`）或部分前缀命中导致某些 token 缺失推理路由时，`verl` 在 `get_replay_topk` 中支持逐 token `replay_mask`：
     ```python title="verl/workers/engine/megatron/patch/router_replay_patch.py (excerpt)"
     if replay_mask is not None:
         _, native_indices = default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
         indices = torch.where(replay_mask.to(scores.device).bool().unsqueeze(-1), indices, native_indices)
     return scores.gather(1, indices), indices
     ```
     在 VeOmni/FSDP 引擎侧（`verl/workers/engine/veomni/utils/router_replay.py`），无记录的 padding 行或尾行以全零到达，引擎直接检测 top-$k$ 行内是否存在重复专家 ID 来自动回退原生路由（因此显式拒绝 `topk=1`）。

2. **`THUDM/slime`（核对主干 commit `8ec3d9ed`，2026-12-04）**：
   - **防御式路由校验**：`slime/utils/routed_experts.py` 的 `validate_routed_experts_tensor` 在进入训练前做三道强校验——检查形状 `(len(tokens) - 1, num_layers, topk)`、检测 SGLang PP 漏聚导致的整层全零或局部前缀缓存空洞（仅允许极少量全层缺失行）、以及在转换为 `int64` 后校验所有专家 ID 严格落在 `[0, num_experts - 1]`（规避 `uint8` 对 256 专家溢出误判）。
   - **磁盘懒加载预取与单层 Pinned CPU 压缩**：面向超长序列与大 batch，`slime` 将 `routed_experts` 以 `TensorRef` 存盘，由 `RoutedExpertsMicrobatchPrefetcher` 后台线程池按 micro-batch 窗口预取并仅读取本 CP/TP rank 拥有的行；在内存侧对非连续层视图做紧凑拷贝（pinned CPU memory），防止每个 PP Stage 因视图引用意外锁住整份全层大张量，并由 `RoutingReplay.assert_all_consumed()` 在每步结束校验前向与重计算反向的弹出次数完全相等。
   - **Top-$k$ 列序对齐**：`slime/utils/routing_replay.py` 还捕获了一个容易被忽略的细节——SGLang 的确定性有偏 Top-$k$ 使用 `torch.topk(..., sorted=False)`，而 Megatron 默认 `sorted=True`；即便选出的专家集合完全相同，MoE combine 阶段按列序累加 BF16 激活也会引入微小舍入差异，因此在对齐桥接路径中显式对齐了 `sorted=False` 语义。

下表汇总五个上游开源项目的 R2/R3 关键接口与工程特性：

| 开源项目（核对版本） | 角色 | 核心配置 / 接口 | 关键工程特性 |
| :--- | :--- | :--- | :--- |
| **`vllm-project/vllm`**（`main`，PR `#28284` / `#33013` / `#71296`） | Rollout 捕获 | `--enable-return-routed-experts`、`AuxOutputConfig`、`routed_experts_prompt_start` | 绑定 Prefix Caching 的主机行存储、`uint8`/`uint16`、Mooncake 共享对象存储 + `cache_salt` 复用 |
| **`sgl-project/sglang`**（`main`，`bed301a5` / PR `#46209` / `#48691`） | Rollout 捕获 | `--enable-return-routed-experts`、请求字段 `return_routed_experts` | `RoutedExpertsCapturer`、裁剪共享专家列、DP-Attention/A2A 还原、PP 接力与重 Prefill 复用 |
| **`NVIDIA/Megatron-LM`**（`main`，PR `#7310` / `#8463`） | 训练内核 | `TransformerConfig.moe_enable_routing_replay`、`RouterReplay`、`ChunkedRouterReplay` | 三态状态机（`RECORD` / `REPLAY_FORWARD` / `REPLAY_BACKWARD`）、保留门控梯度、双缓冲静态 GPU 缓冲与分块重计算 |
| **`verl-project/verl`**（`main` `91b5caeb`） | RL 编排 | `actor.<engine>.router_replay.mode`（`R2`/`R3`）、`rollout.enable_rollout_routing_replay` | Megatron 与 VeOmni 双引擎、THD + CP（`zigzag`/`contiguous`）+ SP + VPP 对齐、`replay_mask` 局部回退 |
| **`THUDM/slime`**（`main` `8ec3d9ed`） | RL 编排 | `--use-rollout-routing-replay`、`RoutingReplay`、`validate_routed_experts_tensor` | 强完整性校验、磁盘 `TensorRef` 异步预取、PP 层视图压缩、消费计数断言与 `sorted=False` 列序对齐 |

## 4. 与 Syscrafts 后训练稳定性方案的协同与选型边界

训推失配与 off-policy 漂移贯穿整个 RL 系统栈，不同方法作用在完全不同的层次。把 Routing Replay 放回 Syscrafts 后训练系列的全景图中，各方案的定位与互补关系一目了然：

| 稳定化路线 | 作用层级 | 解决的主要误差源 | 典型代价 / 副作用 | 与 R2 / R3 的组合关系 |
| :--- | :--- | :--- | :--- | :--- |
| **比特级训推对齐**（如 [Forge V2.0 §5.4](#/post/minimax-m4-rl-mopd-forge)、Batch-Invariant Kernel、FP16 `arXiv:2510.26788`） | 底层算子与浮点格式 | 根除 Step-0 训推数值差（连带消除 Step-0 路由翻转） | 自研内核维护成本高；端到端吞吐损耗约 4%–15%（FP16 需关注溢出缩放） | 若已实现全链路比特对齐，Step-0 无需 R3；多步 off-policy 仍可按需评估 R2 |
| **Routing Replay（R2 / R3）** | MoE 路由层 | 消除 MoE 离散 Top-$k$ 专家切换引起的非平滑概率跳变 | 需采集/对齐 `[T-1, L, K]` 元数据；高 staleness 下引入梯度偏置 | **MoE RL 的基础结构对齐层**，可与下游所有损失/梯度修正方法正交叠加 |
| **序列级 IS 与裁剪**（GSPO、CISPO、TIS、MIS、IcePop） | 策略损失层 | 抑制长尾 IS 比值与极端低概率 token 梯度爆炸 | 截断或掩码破坏零均值条件，或丢弃高价值 off-policy 信号 | `arXiv:2512.01374` 实证：多步 off-policy 下 **Clip + R2/R3** 互补；极高 staleness 可配 RDC 过滤 |
| **Selective Importance Sampling（[SIS](#/post/selective-importance-sampling-off-policy-rl)）** | 样本权重层 | 通过 Top-$K$ 拒绝采样把包络内 off-policy token 转为精确 on-policy | 需缓存/回传词表 Top-$K$ 概率；依赖提议-目标支撑集接近 | **强互补**：R3 先压低 MoE 路由跳变导致的概率尖峰，直接抬高 SIS 拒绝采样的接受率 |
| **Score Centering（[SC](#/post/score-centering-off-policy-rl-gradient)）** | 梯度去偏层 | 加性消去残余训推失配与裁剪带来的 Mean-Score Drift | 需在词表维计算采样分布期望 score（或 Top-$K$ 重标定近似） | **正交叠加**：R3 消除离散路由尖峰，SC 清除连续算子误差与异步滞后留下的均值漂移 |

结合上述机理与实证边界，在开源栈（`verl` / `slime` + `vLLM` / `SGLang` + `Megatron-LM`）落地 MoE RL 时，可按以下决策顺序推进：

1. **先打通基础观测与最小对齐**：无论是否开启回放，先在训练日志中持续监控训推 `k3_KL`、`p99 |r - 1|` 与 `router_dtype=fp32`（`verl` 官方 Qwen3-30B-A3B 示例脚本默认强制开启 `moe_router_dtype=fp32`）。若仍采用 BF16 门控，单层路由舍入噪声会显著放大。
2. **标准同步或轻度 Off-Policy MoE RL（1–4 mini-batch）优先开 R3**：只要推理侧（vLLM / SGLang）与训练侧已就绪，R3 能以不足 0.5% 的 KV 级主机内存开销，同时压低 Step-0 训推路由分歧与步内专家漂移，性价比高于重写全套比特对齐内核。
3. **仅改训练侧、暂不动推理集群时，用 R2 + 损失侧纠偏兜底**：在老版本推理引擎不支持 `return_routed_experts`、或受限于 PD 分离跨引擎前缀传输成本时，可先启用纯训练侧的 R2 稳定多步更新，同时配合 TIS/MIS、SIS 或 Score Centering 兜底 Step-0 训推差。
4. **深度异步、高 staleness 下警惕盲目锁死 R3**：一旦异步滞后导致原生路由翻转率居高不下，强制回放陈旧专家会累积明显的梯度偏置。此时应缩短权重同步周期、结合高漂移轨迹过滤（如 RDC 思路）或适度放松回放，同时在损失/梯度侧由 SIS 与 Score Centering 接管残余 off-policy 偏差。

## 参考文献

1. Wenhan Ma, Hailin Zhang, Liang Zhao, Yifan Song, Yudong Wang, Zhifang Sui, and Fuli Luo. **[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)**. arXiv:2510.11370, 2025. — 提出 Rollout Routing Replay（R3），系统分析 MoE 训推路由分歧及对齐方法。
2. Chujie Zheng, Kai Dang, Bowen Yu, Mingze Li, Huiqiang Jiang, Junrong Lin, et al. **[Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374)**. arXiv:2512.01374, 2025. — 建立 Token 级目标作为序列级目标一阶近似的理论框架，给出训推差异与策略滞后双源分解，并在 30B MoE 上系统对比 R2 与 R3。
3. Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, et al. **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — 引入 GSPO 序列级重要性比，并首次将 Vanilla Routing Replay（R2）作为 MoE GRPO 稳定化基线展开讨论。
4. Liangyao Jin, Zhixin Wang, Liming Liu, Mingjun Zhang, Zhengzhou Zhu, Fangcheng Fu, et al. **[Router Drift Control: Mitigating Off-Policy Degradation in Mixture-of-Experts Reinforcement Learning](https://arxiv.org/abs/2610.21682)**. arXiv:2610.21682, 2026. — 定量分析 R3 丢失训练侧新选专家所引入的梯度偏置，并提出序列级路由漂移过滤方法 RDC。
5. Daize Dong, Junlin Chen, Haolong Jia, Jiang Liu, Jiawei Wu, Huanwei Di, et al. **[PR2: Predictive Routing Replay for MoE-Based LLM Reinforcement Learning](https://arxiv.org/abs/2606.00395)**. arXiv:2606.00395, 2026. — 针对静态路由回放的路由器陈旧问题，提出基于短期演化预测器的预测式路由回放。
6. Chao Jin, Xinming Wei, Yinmin Zhong, Chengxu Yang, Bingyang Wu, Ruidong Zhu, et al. **[ReLibra: Routing-Replay-Guided Load Balancing for MoE Training in Reinforcement Learning](https://arxiv.org/abs/2605.08639)**. arXiv:2605.08639, 2026. — 利用 R3 已知路由轨迹实现 micro-batch 级跨节点专家重排与节点内热点复制。
7. Penghui Qi, Zichen Liu, Xiangxin Zhou, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. **[Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/abs/2510.26788)**. arXiv:2510.26788, 2025. — 从浮点尾数精度角度分析 BF16 舍入误差引发的训推失配与 FP16 对齐方案。
8. NVIDIA Megatron-LM Team. **[Megatron-LM `router_replay.py` & `moe_utils.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/router_replay.py)**. GitHub（核对主干含 PR `#7310`、PR `#8463`）, 2026. — 原生 `RouterReplay`、`ChunkedRouterReplay` 与 `scores.gather(1, top_indices)` 可微门控回放实现。
9. verl Team. **[verl Router Replay Examples & Megatron/VeOmni Implementation](https://github.com/verl-project/verl/tree/main/examples/router_replay)**. GitHub（核对主干 commit `91b5caeb`）, 2026. — `RouterReplayConfig`（R2/R3）、THD/CP/SP/VPP 分布式对齐及 `replay_mask` 局部回退实现。
10. vLLM Team. **[Routed Experts Return (MoE Routing Replay / R3)](https://github.com/vllm-project/vllm/blob/main/docs/training/rollout_artifacts/routed_experts.md)**. GitHub（PR `#28284` / `#33013` / `#71296`）, 2026. — `--enable-return-routed-experts` 输出格式、Prefix Caching 主机行存储与 Mooncake 共享对象存储规范。
11. SGLang Team. **[SGLang `RoutedExpertsCapturer`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/state_capturer/routed_experts.py)**. GitHub（commit `bed301a5`、PR `#46209` / `#48691`）, 2026. — 推理端路由捕获、共享专家列裁剪、DP-Attention/A2A 还原与 PP 接力实现。
12. THUDM slime Team. **[slime `routing_replay.py` & `routed_experts.py`](https://github.com/THUDM/slime/blob/main/slime/utils/routing_replay.py)**. GitHub（核对主干 commit `8ec3d9ed`）, 2026. — 路由完整性校验、磁盘 `TensorRef` 懒预取、PP 视图压缩与 `sorted=False` 列序对齐实现。
