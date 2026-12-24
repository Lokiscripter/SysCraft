---
title: "Selective Importance Sampling（SIS）：用拒绝采样收紧 Off-Policy RL 的梯度偏差"
subtitle: "从 Top-K 包络近似与误差上界推导，到 verl 双模式两层修正、ChunkLoss 协同与 PyTorch 实现"
date: "2026-12-10"
updated: "2026-12-10"
category: "post-training"
keywords: ["SIS", "GRPO", "verl", "Off-Policy", "策略梯度"]
summary: "样本复用与异步 Rollout 让大模型强化学习难以避免 off-policy 漂移，传统重要性采样配合裁剪靠舍弃高偏离样本换取稳定。本文拆解 SIS 的逐 token 拒绝采样原理、Top-K 包络误差界，以及基于 verl 的两层修正、Decoupled/Bypass 双模式与 ChunkLoss 协同落地细节。"
featured: false
---

在大语言模型的强化学习后训练中，生成长思维链或执行多轮工具调用占据了绝大部分步时。为了提升集群吞吐，训练系统普遍采用样本复用（同一批 Rollout 切分为多个 mini-batch 连续更新）与异步 Rollout 流水线。只要生成数据的行为策略滞后于当前正在更新的目标策略，训练样本就处于 off-policy 状态。

常规解法是在策略梯度中引入重要性采样（Importance Sampling，IS）并叠加比率裁剪（Clipping），但这套组合在长序列与高 staleness 下容易在方差失控与丢弃学习信号之间顾此失彼。论文 *Turning Off-Policy Tokens On-Policy: A Plug-in Approach for Improving LLM Alignment*（`arXiv:2607.04728`）提出的 **Selective Importance Sampling（SIS）** 改变了处理顺序：先在 token 粒度用拒绝采样把一部分样本转换为等价的 on-policy 样本（权重直接置为 $1$），仅把未能通过检验的剩余 token 交给原有 IS 与裁剪机制。

本文系统梳理 SIS 的数学推导与理论边界，并结合开源 [`verl-project/verl`](https://github.com/verl-project/verl)（核对主干 commit `24385f9`，2026-12-09）与 vLLM / SGLang 架构，拆解两层 off-policy gap 正交分解、三策略与三类 Top-K 的边界、Decoupled 与 Bypass 双模式落地以及与 ChunkLoss 的协同设计。

## 1. 异步与样本复用 RL 中 IS + Clip 的两难

在自回归生成场景下，给定提示词 $x$ 与由行为策略 $\pi_{\mathrm{prop}}$ 采样的完整回答 $y = (y_1, \dots, y_T)$，若希望用旧样本无偏估计当前策略 $\pi_\theta$ 下的期望梯度，理论上需要使用序列级重要性采样比：

$$
w(\theta) = \prod_{t=1}^{T} w_t(\theta), \qquad w_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\mathrm{prop}}(y_t \mid x, y_{<t})}
$$

将这一定义直接投入大规模长序列训练时，三类问题会接连暴露：

| 机制问题 | 数学与系统根因 | 训练侧直接后果 |
| :--- | :--- | :--- |
| **序列级连乘方差爆炸** | $T$ 个逐 token 比值相乘，轻微的单步偏移在数千 token 上呈指数放大或衰减 | 极少数离群轨迹主导整个 batch 梯度，有效样本量（ESS）迅速归零 |
| **Token 级代理引入偏差** | 工程框架用逐 token 权重 $w_t(\theta)$ 替代连乘 $w(\theta)$；当 $w_t \not\approx 1$ 时，两者差距随累计偏移放大 | 异步步数越多、多步复用越深，梯度方向偏离真实策略梯度越远 |
| **比率裁剪丢弃学习信号** | PPO / GRPO / DAPO 对超出 $[1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}]$ 的优势同向样本直接截断梯度（详见 [GRPO 算法机制与工程实现](#/post/grpo-algorithm-mechanics)） | 靠压制高偏移 token 换取训练不崩溃，但高价值的新探索信号同步被截断 |

后续的各类稳定化变体——例如 DAPO 的非对称 Clip-Higher、GSPO 的序列级几何平均比率、CISPO 的截断重要性权重——都在调整「如何使用比值 $w_t(\theta)$」。只要大多数 token 仍处于 $w_t \neq 1$ 的状态，token 级近似带来的累计偏差依然存在。SIS 选择在进入裁剪与聚合之前，先缩减需要修正的 off-policy token 比例。

## 2. SIS 核心原理、Top-K 包络与理论边界

### 2.1 Token 级拒绝采样：将部分样本转为 On-Policy

经典拒绝采样（Rejection Sampling）解决的是「目标分布 $p$ 难直接采样，但提议分布 $q$ 已有样本」的问题：只要存在常数 $M$ 满足 $p(v) \le M q(v)$ 对支持集内所有 $v$ 成立，就对每个来自 $q$ 的样本 $v$ 以概率 $\frac{p(v)}{M q(v)}$ 接受；所有被接受的样本严格服从目标分布 $p$。

SIS 将这一过程逐位置映射到自回归解码的每个 token 上：

- **提议分布（Proposal）**：产出该批数据的旧策略 $\pi_{\mathrm{prop}}(\cdot \mid x, y_{<t})$（在标准三策略模式下为重放得到的 $\pi_{\mathrm{old}}$，在 Bypass 二策略模式下为推理侧 $\pi_{\mathrm{rollout}}$）；
- **目标分布（Target）**：当前正在更新的策略 $\pi_\theta(\cdot \mid x, y_{<t})$。

对位置 $t$（固定前缀 $x, y_{<t}$），精确包络常数定义为全词表 $\mathcal{V}$ 上的最大概率比（论文 Eq. 7）：

$$
M_t = \max_{v \in \mathcal{V}} \frac{\pi_\theta(v \mid x, y_{<t})}{\pi_{\mathrm{prop}}(v \mid x, y_{<t})}
$$

对实际采样得到的 token $y_t$，以概率 $p_t^{\mathrm{acc}} = w_t(\theta) / M_t$ 独立抽取伯努利随机变量（论文 Eq. 8）：

$$
z_t \sim \mathrm{Bernoulli}\!\left(\frac{w_t(\theta)}{M_t}\right)
$$

据此构造修正后的逐 token 重要性权重（论文 Eq. 10）：

$$
\widetilde{w}_t(\theta) =
\begin{cases}
1, & z_t = 1 \quad \text{（接受：转为 on-policy，移除 IS 修正）} \\
w_t(\theta), & z_t = 0 \quad \text{（拒绝：保留原始 IS，交下游裁剪/聚合）}
\end{cases}
$$

**Proposition 1（接受分支的精确 On-Policy 性质，论文 Eq. 9）**：在固定前缀 $x, y_{<t}$ 且 $y_t \sim \pi_{\mathrm{prop}}(\cdot \mid x, y_{<t})$ 的条件下，由贝叶斯公式可直接验证：

$$
\mathbb{P}(y_t = v \mid z_t = 1) = \frac{\pi_{\mathrm{prop}}(v \mid x, y_{<t}) \cdot \frac{\pi_\theta(v \mid x, y_{<t})}{M_t\,\pi_{\mathrm{prop}}(v \mid x, y_{<t})}}{\sum_{u \in \mathcal{V}} \pi_{\mathrm{prop}}(u \mid x, y_{<t}) \cdot \frac{\pi_\theta(u \mid x, y_{<t})}{M_t\,\pi_{\mathrm{prop}}(u \mid x, y_{<t})}} = \pi_\theta(v \mid x, y_{<t}), \qquad \forall\, v \in \mathcal{V}
$$

这一结论说明：**接受判定不是丢弃样本，也不是启发式滤噪**。对通过检验的 token 而言，其条件分布已严格等于当前策略 $\pi_\theta$，将其权重置为 $1$ 不引入条件分布偏差；未通过检验的 token 保留原比值 $w_t(\theta)$，确保全部样本继续参与训练，不浪费 Rollout 算力。

![SIS 逐 Token 拒绝采样与 Top-K 包络估算流水线](./assets/sis-rejection-sampling-flow.svg)

### 2.2 Top-K 局部包络近似与低开销实现

现代大语言模型的词表规模 $|\mathcal{V}|$ 通常在 $10^5$ 量级。如果为了计算精确包络 $M_t$ 而把旧策略的全词表概率缓存进训练批次，显存与跨节点通信开销将完全不可接受。

由于语言模型在绝大多数位置上的概率质量高度集中在头部少数候选上，SIS 只在提议分布的 Top-$K$ 集合 $\mathcal{V}_K = \mathrm{TopK}(\pi_{\mathrm{prop}}(\cdot \mid x, y_{<t}), K)$ 内计算近似包络（论文 Algorithm 1）：

$$
\widehat{M}_t = \max_{v \in \mathcal{V}_K} \frac{\pi_\theta(v \mid x, y_{<t})}{\pi_{\mathrm{prop}}(v \mid x, y_{<t})}
$$

同时施加一条严格的集合成员约束：

- **仅当 $y_t \in \mathcal{V}_K$** 时，该位置才允许以概率 $\min\!\big(1,\, w_t(\theta)/\widehat{M}_t\big)$ 被接受；
- **当 $y_t \notin \mathcal{V}_K$** 时，强制令 $z_t = 0$，直接保留原比值 $w_t(\theta)$。

> [!WARNING] 必须按 Token ID 显式检查集合成员关系
> 工程实现中不能因为观测到 $w_t \le \widehat{M}_t$ 就跳过 $y_t \in \mathcal{V}_K$ 判断。$\widehat{M}_t$ 只在局部集合 $\mathcal{V}_K$ 上构成合法包络，尾部 token 即使偶然满足 $w_t \le \widehat{M}_t$，也不满足截断拒绝采样的条件概率恒等式。代码必须对 `sis_topk_token_ids` 与 `sampled_token_ids` 做精确 ID 匹配。

**Proposition 2（Top-$K$ 近似的总变差误差界）**：在 Algorithm 1 下，被接受 token 实际服从限制在 $\mathcal{V}_K$ 上的条件目标分布 $\hat{\pi}_\theta(v \mid x, y_{<t}) = \pi_\theta(v \mid x, y_{<t},\, v \in \mathcal{V}_K)$。它与真实目标分布 $\pi_\theta$ 之间的总变差距离恰好等于目标策略落在 $\mathcal{V}_K$ 之外的尾部概率质量：

$$
D_{\mathrm{TV}}\!\left(\hat{\pi}_\theta(\cdot \mid x, y_{<t}) \,\|\, \pi_\theta(\cdot \mid x, y_{<t})\right) = \xi_K = \sum_{v \notin \mathcal{V}_K} \pi_\theta(v \mid x, y_{<t})
$$

在计算开销上，SIS **不增加任何额外的模型前向传播**：

1. **Proposal 侧**：在已有旧策略重放（或 Bypass 下的推理采样）中顺带提取每个有效位置的 Top-$K$ token ID 与对数概率。
2. **Target 侧**：在 Actor 更新前向中，交叉熵算子已经产出目标 token 的归一化对数概率 $\log \pi_\theta(y_t)$。由此反推该位置的配分函数对数：
   $$
   \log Z_t = \mathrm{logit}_\theta(y_t) - \log \pi_\theta(y_t)
   $$
   随后只需按缓存的 Top-$K$ 索引从当前 `logits` 中做一次 $O(B \cdot T \cdot K)$ 的 `gather`，减去 $\log Z_t$ 即可得到精确的 $\log \pi_\theta(v_k)$，无需对全词表再次执行 `log_softmax`。

### 2.3 为什么有效：累计对数偏差与梯度误差上界

记单个 token 位置的对数策略梯度（score function）为 $s_t = \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})$。对比两条梯度估计量：

- 序列级真实 off-policy 梯度：$g_{\mathrm{seq}} = A(x, y)\left(\prod_{j=1}^{T} w_j(\theta)\right)\sum_{t=1}^{T} s_t$；
- 实践中使用的 token 级代理梯度：$g_{\mathrm{tok}} = A(x, y)\sum_{t=1}^{T} w_t(\theta)\, s_t$。

两者的范数差距 $E = \|g_{\mathrm{seq}} - g_{\mathrm{tok}}\|$ 度量了 token 级近似引入的梯度偏差。

**Theorem 1（误差由累计对数偏差指数控制，论文 Eq. 13）**：对长度为 $T$ 的序列，记累计对数重要性偏差为 $D = \sum_{t=1}^{T} |\log w_t(\theta)|$，则有：

$$
E \le |A(x, y)|\,\big(e^{D} - 1\big)\sum_{t=1}^{T}\|s_t\|
$$

该不等式的证明思路直接：将权重差分解为 $\prod_{j} w_j - w_t = w_t\big(\prod_{j \neq t} w_j - 1\big)$，并利用初等不等式 $|e^{u} - 1| \le e^{|u|} - 1$ 放缩连乘项。上界对 $D$ 呈指数敏感——在长序列或高异步 staleness 下，即便每个 token 仅偏离一点，求和后的 $D$ 也会迅速膨胀，导致 token 级近似失真。

**Proposition 3（SIS 严格收紧上界，论文 Eq. 14）**：将代理梯度中的 $w_t(\theta)$ 替换为 SIS 权重 $\widetilde{w}_t(\theta)$ 后，被接受位置满足 $|\log \widetilde{w}_t(\theta)| = |\log 1| = 0$，对应的累计对数偏差降为：

$$
D_{\mathrm{SIS}} = \sum_{t=1}^{T} |\log \widetilde{w}_t(\theta)| = \sum_{t=1}^{T}(1 - z_t)\,|\log w_t(\theta)| \le D
$$

因为 $u \mapsto e^u - 1$ 单调递增，立即得到：

$$
E_{\mathrm{SIS}} \le |A(x, y)|\,\big(e^{D_{\mathrm{SIS}}} - 1\big)\sum_{t=1}^{T}\|s_t\| \le |A(x, y)|\,\big(e^{D} - 1\big)\sum_{t=1}^{T}\|s_t\|
$$

普通 token 级 IS 在每个位置都累积近似误差，而 SIS 通过拒绝采样把高比例 token 的对数偏差贡献精确归零，从而在指数项内部直接压缩 $D$。

### 2.4 理论边界与论文公开实证

在把 SIS 投入生产系统前，需要明确四条理论假设与边界：

1. **并非整体无偏估计**：SIS 只保证接受分支在给定前缀下严格（或在 Top-$K$ 截断意义下近似）服从 $\pi_\theta$；拒绝分支仍沿用 token 级 IS，整体梯度估计依然有偏，其数学保证是**误差上界严格收紧**。
2. **前缀分布仍来自旧策略**：Proposition 1 仅在固定前缀 $y_{<t}$ 下成立，整条轨迹的前缀仍采自 $\pi_{\mathrm{prop}}$；当策略漂移极大、轨迹早段分布已大幅变化时，SIS 无法凭空恢复未探索区域的支撑覆盖。
3. **上界依赖梯度范数有界**：Theorem 1 是最坏情况上界，隐含 $\|s_t\|$ 有界；对于词表尾部极低概率 token 的大梯度范数，仍需依赖下游裁剪或梯度范数裁切兜底。
4. **截断采样下的支持集一致性**：若推理阶段启用了 `top_k` 或 `top_p` 截断采样，而训练侧未复现相同截断支持集，则 $\pi_{\mathrm{prop}}$ 与 $\pi_\theta$ 的归一化分母不一致，会导致 $w_t$ 与 $\widehat{M}_t$ 同时失真。

在原论文（`arXiv:2607.04728v2`）的公开实验中，作者在密集模型（Qwen3-8B-Base、Qwen3-14B-Base、Llama-3.2-3B-Instruct）与 MoE 模型（Qwen3-30B-A3B-Base）上，使用 FSDP + vLLM 架构对比了 GRPO、DAPO 与 GSPO 叠加 SIS 的效果（仅替换重要性比值，超参一致）：

| 模型与任务基准 | 基线算法 | 基线均值 | 叠加 SIS 均值 | 绝对变化 $\Delta$ |
| :--- | :--- | :---: | :---: | :---: |
| Qwen3-8B-Base · 数学推理（4 项均值） | GRPO | `49.05` | `52.59` | `+3.54` |
| Qwen3-8B-Base · 数学推理（4 项均值） | DAPO | `51.24` | `55.14` | `+3.90` |
| Qwen3-8B-Base · 数学推理（4 项均值） | GSPO | `52.44` | `53.54` | `+1.10` |
| Qwen3-30B-A3B-Base（MoE）· 数学推理 | GRPO | `51.29` | `57.66` | `+6.37` |
| Qwen3-30B-A3B-Base（MoE）· 数学推理 | DAPO | `53.34` | `58.12` | `+4.78`（论文表按分项舍入记 `+4.76`） |
| Qwen3-8B-Base · Agentic Search（6 项均值） | DAPO | `44.59` | `47.64` | `+3.05` |
| Qwen3-14B-Base · Agentic Search（6 项均值） | DAPO | `48.11` | `49.86` | `+1.75` |

其余几项对工程选型很有参考价值的公开实证（均见 `arXiv:2607.04728v2` §4 与 Appendix D）：

- **与稳定化技巧横向对比（Table 2，Qwen3-8B-Base 数学）**：在 GRPO 基线（`49.05`）上，无裁剪纯 SIS（`51.81`，相对 `+5.63%`）即可超过 DAPO Clip-Higher（`51.24`），而 DAPO + SIS 达到 `55.14`（相对 GRPO `+12.4%`），高于 GSPO（`52.44`）与 CISPO（`54.44`）。
- **高 staleness 与 MoE 路由失配（Table 8 & Fig. 4）**：将单批 Rollout 复用步数 $N$ 从 $4$ 提至 $16$ 时，SIS 在各档 staleness 下持续高于基线；在 Qwen3-30B-A3B-Base MoE 训练中，原生 DAPO 出现熵塌缩与梯度尖峰，SIS 与 Rollout Routing Replay（R3）叠加后稳定性与精度同时最优。
- **Top-$K$ 敏感度与步时开销（Table 3 & Appendix D.3）**：扫描 $K \in \{10, 50, 100\}$ 时平均分波动不超过约 $1$ 分；在 8×A800-80GB 上，Qwen3-8B-Base（batch 512，每条 8 路响应，长度 4096）的单步 SIS 额外耗时约 `5.2 s`（占 `465–499 s` 步时的约 `1%`），且在 $K=10/50/100$ 之间几乎不变，增大 $K$ 主要增加缓存显存而非计算耗时。
- **接受率与涌现语义（§4.4 & Appendix D.2）**：数学推理上接受率保持在高位，Agentic Search 因多轮工具调用引入更大分布漂移而相对偏低但仍高于 `0.6`；词频对比显示，被接受的多为数学推理核心 token（如 `frac`），被拒绝的偏向格式残留与异常符号，这种选择性由概率比机制自动涌现，而非人工规则。

## 3. 在开源 `verl` + `vLLM`/`SGLang` 架构中的工程落地

将 SIS 从论文公式落入真实分布式 RL 框架时，最容易踩坑的地方不在拒绝采样本身，而在**多策略分层口径、Top-K 数据链路与损失函数挂载点**。以下工程设计以开源 [`verl-project/verl`](https://github.com/verl-project/verl)（主干 commit `24385f9`，2026-12-09）的 `Rollout Correction` 与策略损失体系为基准展开。

### 3.1 两层 Off-Policy Gap 的正交分解

在分布式 RL 系统中，训练侧当前策略 $\pi_\theta$ 与推理侧采样策略 $\pi_{\mathrm{rollout}}$ 之间的总偏差，来源于两个性质完全不同的物理过程。借助训练前重放得到的冻结旧策略 $\pi_{\mathrm{old}}$，总重要性比值可正交分解为两段：

$$
\frac{\pi_\theta}{\pi_{\mathrm{rollout}}}
\;=\;
\underbrace{\frac{\pi_\theta}{\pi_{\mathrm{old}}}}_{\text{内层 Gap：多 mini-batch 更新与异步陈旧度（SIS）}}
\;\times\;
\underbrace{\frac{\pi_{\mathrm{old}}}{\pi_{\mathrm{rollout}}}}_{\text{外层 Gap：训推引擎精度 / MoE 路由差异（Rollout Correction）}}
$$

在 `verl` 的实现中，这两层分工明确、生效位置不同：

- **外层 Rollout Correction（`verl/trainer/ppo/rollout_corr_helper.py`）**：修正 $\pi_{\mathrm{old}} / \pi_{\mathrm{rollout}}$ 之间的训推数值与后端差异。在 Decoupled 模式下，该比值在同一批数据内是静态的，Trainer（`verl/trainer/ppo/v1/trainer_base.py` 调用 `compute_rollout_correction_and_add_to_batch`）一次性算出外部权重 `rollout_is_weights`（如 Token/Sequence **TIS** 截断、`"lower_upper"` 双边归零的 **IcePop**）以及可选的拒绝采样掩码（**RS**，如 `token_k1` / `geo_mean_k1` / `seq_mean_k3`）。
- **内层 SIS（Actor Loss Forward 内部）**：修正 $\pi_\theta / \pi_{\mathrm{prop}}$ 之间随每个 mini-batch 梯度步动态拉大的漂移。因为 $\pi_\theta$ 每更新一步都会变化，Trainer 侧不可能静态预计算 $w_t$ 与 $\widehat{M}_t$，**SIS 的接受判定与 ratio 替换必须嵌入 Actor 的策略损失前向中执行**。

因此，SIS 在配置架构上应作为**独立开关**（例如挂在 `algorithm.sis` 下），而不是塞进 `rollout_is` 的枚举值中。两层机制互不替代，可以独立启停或正交叠加。

![两层 Off-Policy Gap 分解与 verl Decoupled（三策略）vs Bypass（二策略）数据流对照](./assets/sis-three-policy-modes.svg)

### 3.2 三策略 × 三类 Top-K：避免口径混淆

工程落地中最容易混淆两组概念：一是混用不同阶段的「旧策略」，二是混用三类用途各异的 `top_k`。下表给出清晰划界：

| 策略名称 | `verl` 对应张量 | 产出阶段与含义 | 在 SIS 中的角色 |
| :--- | :--- | :--- | :--- |
| $\pi_{\mathrm{rollout}}$ | `rollout_log_probs` | 推理引擎（vLLM / SGLang）生成采样时的行为策略 | Bypass 模式下担任 Proposal |
| $\pi_{\mathrm{old}}$ | `old_log_probs` | 训练引擎经 `compute_log_prob` 重放得到的冻结锚点策略 | Decoupled（Non-Bypass）模式下担任 Proposal |
| $\pi_\theta$ | Actor 前向 `log_probs` | 当前正在更新的策略，随每个 mini-batch 变化 | 始终担任 Target |

与之独立的是三类 Top-K 概念：

| Top-K 类型 | 配置与生效阶段 | 物理作用 | 彼此关系与约束 |
| :--- | :--- | :--- | :--- |
| **① 推理采样截断 `top_k` / `top_p`** | Rollout 引擎 `SamplingParams` | 限制解码时的候选词表空间 | 独立于 SIS；若开启截断（`top_k > 0` 或 `top_p < 1.0`），训练侧必须对齐支持集 |
| **② 支持集对齐掩码 Top-K** | 训练侧重放与更新前向（Sampling Support Mask） | 在训练 logits 上复现推理阶段的截断支持集，消除分母不一致 | 候选数须覆盖推理采样空间；若启用，SIS 的 Top-K 必须在**掩码重归一化后的分布**上计算 |
| **③ SIS 包络估算 Top-K** | `algorithm.sis.top_k`（推荐 `10`） | 定义集合 $\mathcal{V}_K$，估算局部包络 $\widehat{M}_t$ | 仅影响近似误差 $\xi_K$ 与缓存体积，与采样空间无关 |

**为什么必须额外缓存 Proposal Top-K，而 Target Top-K 不落 Batch？**

常规训练批次中的 `old_log_probs` 与 `rollout_log_probs` 都是标量张量 `[B, T]`，仅记录了被采样的单个 token $y_t$ 的 logprob，事后无法恢复词表级前 $K$ 候选的分布。因此批次中必须新增三个 Proposal 侧字段：

- `sis_topk_token_ids`（`[B, T, K]`，`int64`）：每个响应位置的 Proposal Top-$K$ 候选 token ID；
- `sis_topk_proposal_log_probs`（`[B, T, K]`，`float32`）：Proposal 策略在这些候选 ID 上的 logprob；
- `sis_topk_lengths`（`[B, T]`，`int32`）：每个位置实际有效的 Top-$K$ 长度（用于兼容 EOS、推理返回条目不足或非生成位置补零）。

相反，Target 策略 $\pi_\theta$ 的 Top-$K$ logprob **不需要写入批次**：在 Actor 训练前向中，直接拿当前 `logits` 按 `sis_topk_token_ids` 做瞬时 `gather` 并减去 $\log Z_t$，用完即释。

### 3.3 Decoupled（三策略）vs Bypass（二策略）模式适配

检视 `verl/trainer/ppo/v1/trainer_base.py`（`_compute_old_log_prob`）与 `verl/trainer/ppo/core_algos.py`（`compute_policy_loss_bypass_mode`），开源 `verl` 将 off-policy 训练清晰划分为两种运行模式，SIS 需要分别对接其数据链路：

#### 模式 A：Decoupled（Non-Bypass 三策略模式）

1. **Proposal Top-K 采集**：`trainer_base.py` 调用 `actor_rollout_wg.compute_log_prob(batch)` 计算 `old_log_probs`。在同一份 `logits` 上顺带采集 Top-$K$ 写入 `sis_topk_*` 字段（若开启了截断采样支持集对齐，则在 mask 后的分布上采集），推理引擎无需返回额外 top-logprobs。
2. **外层修正共存**：若配置了 `rollout_is`（如 Token/Seq TIS 或 IcePop）与 `rollout_rs`，Trainer 照常对 $\pi_{\mathrm{old}} / \pi_{\mathrm{rollout}}$ 算出静态 `rollout_is_weights` 与更新后的 `response_mask`。
3. **内层 Loss 执行**：在 `verl/workers/utils/losses.py` 的 `ppo_loss` 中调用 `compute_sis_acceptance`，将 `sis_accepted` 传入 `compute_policy_loss_vanilla`（PPO / GRPO / DAPO）或 `compute_policy_loss_gspo` 内部替换 log-ratio；外层静态 `rollout_is_weights` 照旧乘在 `pg_losses` 外部，两层各司其职、无重复计算。

#### 模式 B：Bypass（二策略直连模式）

在 `bypass_mode=True` 下，`trainer_base.py` 跳过 `compute_log_prob` 重放，直接将 `data["old_log_probs"] = data.pop("rollout_log_probs")`，系统从三策略退化为二策略（$\pi_{\mathrm{rollout}}$ 与 $\pi_\theta$）。此时 SIS 的 Proposal 自动切换为 $\pi_{\mathrm{rollout}}$，需要处理两处关键差异：

1. **推理引擎带回 Proposal Top-K**：由于不再做旧策略重放，必须由推理后端在解码时直接返回 Top-$K$ logprob：
   - **vLLM**：在 `SamplingParams(logprobs=k)` 中传入正整数 `k`，输出 `output.logprobs` 为逐位置 `token_id -> Logprob` 字典（按 OpenAI 语义始终包含已采样 token 及最多 `k` 个头部候选）；
   - **SGLang**：在请求体中设置 `"return_logprob": True, "top_logprobs_num": k, "logprob_start_len": -1`，从 `meta_info["output_top_logprobs"]` 解析逐位置 `[logprob, token_id, token_text]` 列表。
   若同时需要支持集对齐掩码，推理接口请求数量取 $\max(K_{\mathrm{sis}}, K_{\mathrm{mask}})$ 共用一次返回，但落入 batch 时两者字段保持语义分离；无掩码场景下优先走紧凑数组序列化而非逐 token Python dict，避免 $O(B \cdot T \cdot K)$ 序列化成为 CPU 瓶颈。
2. **按 `loss_type` 防止 Double Counting**：`verl` 的 `compute_policy_loss_bypass_mode` 根据 `loss_type` 分发到两条路径：
   - **`loss_type="ppo_clip"`**：`verl` 源码显式传入 `rollout_is_weights=None`（因 PPO 内部比值 $\pi_\theta / \pi_{\mathrm{rollout}}$ 已承担 IS 修正）。接入 SIS 时只需把 `sis_accepted` 透传进 `compute_policy_loss_vanilla` 替换内部 log-ratio，并保留 `effective_mask`（来自在线 RS 过滤）。
   - **`loss_type="reinforce"`**：`compute_policy_loss_reinforce` 的目标为 $-\mathbb{E}[w_{\mathrm{is}} \cdot \log \pi_\theta \cdot A]$，没有内部 PPO ratio 可替换。此时应通过 `compute_sis_reinforce_weights` 将 SIS 有效权重（接受位置为 $1$，拒绝位置为截断后的 $w_t$）直接构造为 detached `rollout_is_weights`，切勿在外部权重上再次叠乘原始比值导致重复加权。

### 3.4 为什么必须在 Policy Loss 内部替换 Log-Ratio

一个常见的错误实现是在策略损失算完后，对 `pg_losses` 事后乘一个修正系数，或者直接把接受位置的 `ratio` 写死为常量 `1.0`。这两种做法都会破坏梯度或算法语义：

1. **接受分支必须保留梯度通道（对齐论文 Eq. 40）**：对接受的 on-policy token，前向需要 $\widetilde{w}_t = 1$，但反向传播仍然必须对 $\log \pi_\theta(y_t)$ 求导以更新策略参数。如果直接写成常量 `1.0` 或 `ratio.detach()`，梯度会在该位置归零，等价于把高置信度的好样本全部丢弃。正确写法是在对数域采用直通停止梯度（stop-gradient）：
   $$
   \log \widetilde{w}_t(\theta) =
   \begin{cases}
   \log \pi_\theta(y_t) - \mathrm{sg}\big[\log \pi_\theta(y_t)\big], & z_t = 1 \\
   \log \pi_\theta(y_t) - \mathrm{sg}\big[\log \pi_{\mathrm{prop}}(y_t)\big], & z_t = 0
   \end{cases}
   $$
   当 $z_t = 1$ 时，前向 $\log \widetilde{w}_t = 0$、$\exp(\log \widetilde{w}_t) = 1$，而反向 $\frac{\partial \exp(\log \widetilde{w}_t)}{\partial \log \pi_\theta} = 1$，严格还原标准 on-policy 策略梯度 $\hat{A}_t \nabla_\theta \log \pi_\theta(y_t)$。
2. **裁剪区间与序列聚合语义统一**：
   - 在 **GRPO / DAPO**（`compute_policy_loss_vanilla`）中，将 $\log \widetilde{w}_{i,t}$ 代入 `ratio = torch.exp(...)` 后，接受位置的 `ratio` 恒为 $1$，天然落在裁剪区间 $[1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}]$ 内部，不会误触发裁剪，而拒绝位置照常接受非对称悲观下界约束（论文 Eq. 15 与 Eq. 39）：
     $$
     \mathcal{J}_{\mathrm{GRPO}}^{\mathrm{SIS}}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, \{y_i\}_{i=1}^G \sim \pi_{\mathrm{prop}}} \left[ \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\Big(\widetilde{w}_{i,t}(\theta)\hat{A}_i,\; \mathrm{clip}\big(\widetilde{w}_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon\big)\hat{A}_i\Big) - \beta \widehat{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}}) \right]
     $$
   - 在 **GSPO**（`compute_policy_loss_gspo`）中，序列级几何平均比率先对所有有效 token 的对数比求均值 `negative_approx_kl_seq = sum(log_ratio * mask) / seq_lens`。只有把替换放在求和之前，接受 token 才会向序列平均贡献 $0$（论文 Eq. 40），从而真实收缩整条序列的偏移量；事后乘权重完全无法消除高漂移 token 对序列几何平均的污染。
3. **监控指标分离**：`actor/ppo_kl` 应继续用未经 SIS 替换的原始 `raw_log_ratio = log_prob - old_log_prob` 上报，以真实反映新旧策略的物理漂移；另行上报 `actor/sis_adjusted_ppo_kl` 观察残余拒绝分支的偏移。

## 4. 系统工程边界、ChunkLoss 协同与线上观测

### 4.1 与 RL ChunkLoss 及并行切分的协同

在大词表（$128\text{K}$–$256\text{K}$）与长思维链场景下，尾 PP Stage 往往需要开启分块头计算以规避全量 `logits` 引发的 OOM（完整架构参见 [RL ChunkLoss 设计与实现](#/post/rl-chunkloss-design)）。SIS 与 ChunkLoss 天然正交，且与 Level 2（两遍提前反向）配合时几乎不增加额外计算：

1. **Decoupled 模式重放阶段（`compute_log_prob`，`forward_only=True`）**：启用 ChunkLoss Level 1，逐块执行 LM Head 后在每个 chunk 内计算该块的 `old_log_probs` 与 Proposal Top-$K$（`sis_topk_token_ids`、`sis_topk_proposal_log_probs`），再沿序列轴拼接，全程不物化整条序列的词表维 `logits`。
2. **Actor 训练阶段与 ChunkLoss Level 2 协同**：
   - **Pass A（`no_grad` 分块前向 + 叶子求导）**：驱动器将 `sis_topk_token_ids` 放入 `logits_processor_args`，沿 packed 序列轴与 `hidden_states` 同步切块。每块算出局部 `logits_chunk` 后，顺带用 $\log Z_t = \mathrm{logit}_\theta(y_t) - \log \pi_\theta(y_t)$ 完成 $O(s_{\mathrm{chunk}} \cdot K)$ 瞬时 gather 并立即释放 `logits_chunk`。拼接解包得到全量 `log_probs` 与 `sis_topk_target_log_probs` 后，在 `no_grad` 下运行 `compute_sis_acceptance` 产出 `sis_accepted`，再在人造叶子 `leaf_log_probs` 上执行含 `apply_sis_log_ratio` 的 `ppo_loss` 并反向求导，拿到精确的逐 token 梯度系数 `coeff_logp`。
   - **Pass B（逐块重算 + 提前反向）**：`sis_accepted` 的分支选择与梯度语义已经完整编码进了常数张量 `coeff_logp`（接受位置得到 on-policy 系数，拒绝位置得到裁剪后 IS 系数）。因此 **Pass B 只需运行最小可微子图 `logp_entropy_fn`，完全无需重复执行 Top-K gather 与 SIS 判定**。
3. **融合算子互斥边界（`use_fused_kernels`）**：`verl` 的融合线性交叉熵（如 `verl/workers/engine/fused_lm_head.py` 与 Triton/Liger 后端）在内核内直接归约得到标量 `log_probs`，不向外暴露可 gather 的词表维 `logits`。当 `algorithm.sis.enable=True` 与 `use_fused_kernels=True` 同时开启时，系统必须在配置校验期直接报错拦截，引导切回非融合路径或 ChunkLoss 路径。
4. **Megatron TP / PP 词表并行采集**：在词表按 TP 切分的情况下，Target Top-$K$ gather 将全局 `sis_topk_token_ids` 映射到本地词表分片区间 `[vocab_start, vocab_end)`，命中分片取出对应 logit、未命中置零，经一次轻量 TP `all_reduce`（体积仅 `B × T × K × 4 B`）即聚齐完整 Top-$K$ logits；末 PP Stage 产出后按需广播至其他 PP Stage。

### 4.2 Agent 多轮对齐与 Fail-Fast 守卫

在多轮工具调用（Agentic RL）场景下，单条轨迹交错包含模型生成 turn 与环境/工具返回 turn。拼接序列时，非推理 turn 没有解码步骤，也没有 Top-$K$ 概率分布：

- 所有非推理 turn（以及 Prompt 与尾部 Padding）在 `sis_topk_lengths` 中必须显式置为 `0`，同时 `response_mask` 为 `0`；
- 序列拼接与裁剪必须同步操作 `token_ids`、`response_mask` 与 `sis_topk_*` 字段，避免因偏移一位导致 token ID 匹配全部落空；
- 计算 `topk_log_ratio` 与 `raw_log_ratio` 前先对无效槽位清零，杜绝 `(-inf) - (-inf)` 产生 `NaN` 穿透掩码。

上线前建议在启动校验与数据入口设置 4 条 **Fail-Fast** 守卫，严禁静默降级为普通 IS：

| 异常触发条件 | 建议处置 | 风险说明 |
| :--- | :--- | :--- |
| `algorithm.sis.enable=True` 且 `top_k <= 0` | 启动期抛 `ValueError` | 无有效包络集合，无法定义 $\widehat{M}_t$ |
| 推理启用截断采样（`top_k > 0` 或 `top_p < 1.0`）但未开启支持集对齐掩码 | 启动期抛 `ValueError` | 训推分布支持集不一致，包络与概率比双双失真 |
| `algorithm.sis.enable=True` 且 `use_fused_kernels=True` | 启动期抛 `ValueError` | 融合头不物化词表 logits，无法 gather Target Top-$K$ |
| 训练批次缺失 `sis_topk_token_ids` / `sis_topk_proposal_log_probs` / `sis_topk_lengths` | 运行期入口抛 `KeyError` / `ValueError` | 防止因上游数据链路遗漏导致静默退回非 SIS 路径 |

### 4.3 核心监控指标与排障参考

将 SIS 监控指标统一挂在 `sis/` 命名空间下，在 `compute_sis_acceptance` 内 `detach()` 后上报，可与 `verl` 原生 `actor/*`、`rollout_corr/*` 面板联合诊断：

| 指标名称 | 定义与口径 | 健康参考与异常排查 |
| :--- | :--- | :--- |
| `sis/accept_ratio` | 有效响应 token 中 $z_t = 1$ 的占比 | 最核心的健康指标。数学推理常见 `0.85–0.95`，多轮 Agent 常见 `0.55–0.85`；**持续骤降**说明异步 staleness 加剧、MoE 路由漂移扩大，或 `top_k` 过小 |
| `sis/in_vk_ratio` | 有效 token 满足 $y_t \in \mathcal{V}_K$ 的占比 | 若明显偏低，说明 Top-$K$ 覆盖不足或序列索引错位；优先排查 padding 对齐，再评估适度增大 `sis.top_k` |
| `sis/m_hat_mean` | 截断保护后 $\widehat{M}_t$ 在有效 token 上的均值 | 理想值接近 `1`；由于包含逐位置 `max` 再求均值，偶发单步尖刺属重尾正常现象，应看滑动趋势 |
| `sis/tilde_w_mean` / `max` | 修正后有效权重 $\widetilde{w}_t$ 的均值与批内最大值 | 均值应围绕 `1` 波动；最大值只可能来自拒绝分支，若持续处于高位，需核查外层 `rollout_is_threshold`（TIS / IcePop）或缩小复用步数 |
| `sis/log_imp_dev_mean` vs `sis/log_imp_dev_sis_mean` | 有效 token 平均 $|\log w_t|$（$D$）与 $(1-z_t)|\log w_t|$（$D_{\mathrm{SIS}}$） | 同一训练步并行打出，无需额外跑对照组；后者应**严格小于**前者，两者差值直接量化 SIS 压缩掉的偏差 |
| `actor/sis_adjusted_ppo_kl` vs `actor/ppo_kl` | 修正后仅由拒绝分支贡献的 KL 近似 vs 原始漂移 KL | 联合对照可判断策略本身是否漂移过快，以及 SIS 吸收了多大比例的分布偏移 |

> [!TIP] 与外层 TIS / IcePop / RS 共存时的调参优先级
> 当同时开启 SIS 与外层 Rollout Correction（如 Token-TIS 或 IcePop + RS）时，需同步关注 `rollout_corr/rollout_rs_masked_fraction` 与 `sis/accept_ratio`。如果外层过滤与内层拒绝叠加导致有效更新样本过少，优先放宽外层 `rollout_is_threshold` / `rollout_rs_threshold` 或降低异步 staleness，而不是盲目调大 `sis.top_k`。

## 5. 最小可验证 PyTorch 核心实现

下面的独立模块实现了 SIS 的三项核心原语：`compute_sis_acceptance`（FP32 对数域包络估算、ID 成员校验、变长 Top-K 与非推理 turn 安全清洗、监控指标打点）、`apply_sis_log_ratio`（用于 GRPO / DAPO / GSPO 与 Bypass PPO-Clip 的梯度安全 ratio 替换）以及 `compute_sis_reinforce_weights`（用于 Bypass REINFORCE 的防重复加权构造）。

```python title="sis_core.py"
from __future__ import annotations

import torch


@torch.no_grad()
def compute_sis_acceptance(
    sampled_token_ids: torch.Tensor,            # [B, T], int64: 实际采样的 response token id
    target_log_probs: torch.Tensor,             # [B, T], 当前策略 pi_theta 对 y_t 的 logprob
    proposal_log_probs: torch.Tensor,           # [B, T], proposal (pi_old 或 pi_rollout) 对 y_t 的 logprob
    sis_topk_token_ids: torch.Tensor,           # [B, T, K], int64: proposal Top-K 候选 token ids
    sis_topk_proposal_log_probs: torch.Tensor,  # [B, T, K], proposal 对 Top-K 候选的 logprobs
    sis_topk_target_log_probs: torch.Tensor,    # [B, T, K], target 在同一批 Top-K id 上 gather 的 logprobs
    sis_topk_lengths: torch.Tensor,             # [B, T], int32/int64: 有效 Top-K 长度（非推理 turn 为 0）
    response_mask: torch.Tensor,                # [B, T], bool/0-1: 有效响应 token 掩码
    log_ratio_clamp: float = 20.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """在 FP32 log 域执行 Token 级 SIS 拒绝采样判定，返回 detached 接受掩码与监控指标。"""
    if sis_topk_token_ids.ndim != 3 or sis_topk_token_ids.shape[-1] <= 0:
        raise ValueError("sis_topk_token_ids must have shape [B, T, K] with K > 0.")
    bsz, seq_len, top_k = sis_topk_token_ids.shape
    expected_2d = (bsz, seq_len)
    if (
        sampled_token_ids.shape != expected_2d
        or target_log_probs.shape != expected_2d
        or proposal_log_probs.shape != expected_2d
        or sis_topk_lengths.shape != expected_2d
        or response_mask.shape != expected_2d
    ):
        raise ValueError("Shape mismatch among 2D SIS input tensors.")
    if (
        sis_topk_proposal_log_probs.shape != (bsz, seq_len, top_k)
        or sis_topk_target_log_probs.shape != (bsz, seq_len, top_k)
    ):
        raise ValueError("Shape mismatch among 3D Top-K log-prob tensors.")

    mask_bool = response_mask > 0
    k_idx = torch.arange(top_k, device=sis_topk_token_ids.device)
    valid_k_mask = k_idx.view(1, 1, top_k) < sis_topk_lengths.unsqueeze(-1)
    has_valid_k = sis_topk_lengths > 0

    # 1. 严格基于 token id 判定 y_t 是否落入 proposal Top-K 集合 V_K
    in_vk = ((sis_topk_token_ids == sampled_token_ids.unsqueeze(-1)) & valid_k_mask).any(dim=-1)
    eligible = mask_bool & has_valid_k & in_vk

    # 2. 先清洗无效槽位再做减法，防止 (-inf) - (-inf) 产生 NaN；在 FP32 log 域求局部包络 log(M_hat_t)
    zeros_3d = torch.zeros_like(sis_topk_target_log_probs, dtype=torch.float32)
    tgt_topk_safe = torch.where(valid_k_mask, sis_topk_target_log_probs.float(), zeros_3d)
    prop_topk_safe = torch.where(valid_k_mask, sis_topk_proposal_log_probs.float(), zeros_3d)
    topk_log_ratio = tgt_topk_safe - prop_topk_safe
    neg_inf = torch.full_like(topk_log_ratio, float("-inf"))
    log_m_hat_raw = torch.where(valid_k_mask, topk_log_ratio, neg_inf).amax(dim=-1)
    zeros_2d = torch.zeros_like(log_m_hat_raw)
    safe_log_m_hat = torch.where(
        mask_bool & has_valid_k,
        log_m_hat_raw.clamp(-log_ratio_clamp, log_ratio_clamp),
        zeros_2d,
    )

    # 3. 计算接受概率 p_acc = 1[y_t in V_K] * min(1, exp(log w_t - log M_hat_t))
    tgt_safe = torch.where(mask_bool, target_log_probs.float(), zeros_2d)
    prop_safe = torch.where(mask_bool, proposal_log_probs.float(), zeros_2d)
    raw_log_ratio = tgt_safe - prop_safe
    log_accept_prob = (raw_log_ratio - safe_log_m_hat).clamp(max=0.0)
    accept_prob = torch.where(eligible, torch.exp(log_accept_prob).clamp(0.0, 1.0), zeros_2d)

    # 4. Bernoulli 采样（全过程在 no_grad 下完成，随机性不进入计算图）
    sis_accepted = (torch.rand_like(accept_prob) < accept_prob) & eligible

    # 5. 监控指标（仅统计有效 response token）
    mask_f = mask_bool.float()
    valid_tokens = mask_f.sum().clamp(min=1.0)
    safe_raw_log_ratio = raw_log_ratio.clamp(-log_ratio_clamp, log_ratio_clamp)
    raw_w = torch.exp(safe_raw_log_ratio)
    tilde_w = torch.where(sis_accepted, torch.ones_like(raw_w), raw_w)
    sis_adj_log_ratio = torch.where(sis_accepted, zeros_2d, safe_raw_log_ratio)

    abs_dev = safe_raw_log_ratio.abs()
    abs_dev_sis = torch.where(sis_accepted, zeros_2d, abs_dev)
    masked_tilde_w = torch.where(mask_bool, tilde_w, zeros_2d)

    metrics = {
        "sis/accept_ratio": (sis_accepted.float() * mask_f).sum().item() / valid_tokens.item(),
        "sis/in_vk_ratio": (in_vk.float() * mask_f).sum().item() / valid_tokens.item(),
        "sis/m_hat_mean": (torch.exp(safe_log_m_hat) * mask_f).sum().item() / valid_tokens.item(),
        "sis/tilde_w_mean": (tilde_w * mask_f).sum().item() / valid_tokens.item(),
        "sis/tilde_w_max": masked_tilde_w.amax().item() if mask_bool.any() else 0.0,
        "sis/log_imp_dev_mean": (abs_dev * mask_f).sum().item() / valid_tokens.item(),
        "sis/log_imp_dev_sis_mean": (abs_dev_sis * mask_f).sum().item() / valid_tokens.item(),
        "actor/sis_adjusted_ppo_kl": (-sis_adj_log_ratio * mask_f).sum().item() / valid_tokens.item(),
    }
    return sis_accepted, metrics


def apply_sis_log_ratio(
    log_prob: torch.Tensor,      # [B, T], 当前策略 log pi_theta(y_t)（保留梯度）
    old_log_prob: torch.Tensor,  # [B, T], proposal 策略 log pi_prop(y_t)
    sis_accepted: torch.Tensor,  # [B, T], bool, detached
) -> torch.Tensor:
    """在策略损失内部构造 SIS 修正后的有效 log-ratio（对齐论文 Eq. 40）。

    - 接受分支：log_prob - sg[log_prob]，前向严格为 0（ratio == 1），反向对 log_prob 导数为 1；
    - 拒绝分支：log_prob - sg[old_log_prob]，保留原始重要性采样比。
    """
    on_policy_log_ratio = log_prob - log_prob.detach()
    off_policy_log_ratio = log_prob - old_log_prob.detach()
    return torch.where(sis_accepted, on_policy_log_ratio, off_policy_log_ratio)


def compute_sis_reinforce_weights(
    log_prob: torch.Tensor,
    rollout_log_prob: torch.Tensor,
    sis_accepted: torch.Tensor,
    response_mask: torch.Tensor,
    is_threshold: float = 2.0,
    log_ratio_clamp: float = 20.0,
) -> torch.Tensor:
    """Bypass + REINFORCE 模式（无内部 PPO ratio）：构造 detached 有效权重，避免重复加权。"""
    with torch.no_grad():
        mask_bool = response_mask > 0
        zeros = torch.zeros_like(log_prob, dtype=torch.float32)
        tgt_safe = torch.where(mask_bool, log_prob.float(), zeros)
        prop_safe = torch.where(mask_bool, rollout_log_prob.float(), zeros)
        log_ratio = (tgt_safe - prop_safe).clamp(-log_ratio_clamp, log_ratio_clamp)
        truncated_w = torch.exp(log_ratio).clamp(max=is_threshold)
        eff_w = torch.where(sis_accepted, torch.ones_like(truncated_w), truncated_w)
        return torch.where(mask_bool, eff_w, zeros)
```

<details><summary>展开查看数值不变量与边界单元测试（验证接受分支梯度、尾部拒绝、非推理 turn padding 与 D_SIS ≤ D）</summary>

```python title="test_sis_core.py"
import math
import torch

from sis_core import (
    apply_sis_log_ratio,
    compute_sis_acceptance,
    compute_sis_reinforce_weights,
)


def test_sis_invariants() -> None:
    torch.manual_seed(42)

    # 构造覆盖 5 类位置的样本：[0] 同分布必接受，[1] 偏移候选，[2] 落于 V_K 外必拒绝，
    # [3] Agent 非推理 turn（topk_len=0）必拒绝，[4] Padding（含 -inf 防 NaN）
    sampled_ids = torch.tensor([[10, 20, 99, 30, 0]], dtype=torch.long)
    target_lp = torch.tensor([[-0.5, -1.2, -2.0, -0.8, float("-inf")]], dtype=torch.float32)
    proposal_lp = torch.tensor([[-0.5, -0.9, -1.8, -0.6, float("-inf")]], dtype=torch.float32)
    topk_ids = torch.tensor([[[10, 11, 12], [20, 21, 22], [31, 32, 33], [30, 31, 32], [0, 1, 2]]])
    topk_prop = torch.tensor([[
        [-0.5, -1.5, -2.0],
        [-0.9, -1.1, -2.5],
        [-0.4, -1.2, -2.0],
        [-0.6, -1.0, -2.0],
        [float("-inf"), float("-inf"), float("-inf")],
    ]])
    topk_tgt = torch.tensor([[
        [-0.5, -1.5, -2.0],
        [-1.2, -0.5, -2.5],
        [-0.2, -1.2, -2.0],
        [-0.8, -1.0, -2.0],
        [float("-inf"), float("-inf"), float("-inf")],
    ]])
    topk_lens = torch.tensor([[3, 3, 3, 0, 0]], dtype=torch.int32)
    resp_mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)

    accepted, metrics = compute_sis_acceptance(
        sampled_ids, target_lp, proposal_lp,
        topk_ids, topk_prop, topk_tgt, topk_lens, resp_mask,
    )
    assert bool(accepted[0, 0]) is True
    assert bool(accepted[0, 2]) is False  # y_t not in V_K
    assert bool(accepted[0, 3]) is False  # non-inference turn (topk_len=0)
    assert bool(accepted[0, 4]) is False  # padding
    assert all(math.isfinite(v) for v in metrics.values())
    assert metrics["sis/log_imp_dev_sis_mean"] <= metrics["sis/log_imp_dev_mean"] + 1e-12

    # 验证 apply_sis_log_ratio 前向比值与反向梯度不变量
    lp_grad = torch.tensor([[-0.5, -1.2, -2.0, -0.8, 0.0]], requires_grad=True)
    old_lp = torch.tensor([[-0.5, -0.9, -1.8, -0.6, 0.0]])
    forced_acc = torch.tensor([[True, False, False, False, False]])
    adv = torch.tensor([[1.5, 2.0, -1.0, 0.5, 0.0]])

    eff_ratio = torch.exp(apply_sis_log_ratio(lp_grad, old_lp, forced_acc))
    assert math.isclose(eff_ratio[0, 0].item(), 1.0, abs_tol=1e-6)
    assert math.isclose(eff_ratio[0, 1].item(), math.exp(-0.3), rel_tol=1e-6)

    loss = (-(eff_ratio * adv) * resp_mask.float()).sum()
    loss.backward()
    assert lp_grad.grad is not None
    assert math.isclose(lp_grad.grad[0, 0].item(), -1.5, abs_tol=1e-6)
    assert math.isclose(lp_grad.grad[0, 1].item(), -math.exp(-0.3) * 2.0, rel_tol=1e-6)

    rf_w = compute_sis_reinforce_weights(lp_grad, old_lp, forced_acc, resp_mask, is_threshold=2.0)
    assert math.isclose(rf_w[0, 0].item(), 1.0, abs_tol=1e-6)
    assert math.isclose(rf_w[0, 1].item(), math.exp(-0.3), rel_tol=1e-6)
    assert rf_w[0, 4].item() == 0.0
```

</details>

## 参考文献

1. Yu Li, Xiuyu Li, Mingyang Yi, Jiaxing Wang, Liangxu Zhang, Zhaolong Xing, Zhen Chen. **[Turning Off-Policy Tokens On-Policy: A Plug-in Approach for Improving LLM Alignment](https://arxiv.org/abs/2607.04728)**. arXiv:2607.04728v2, 2026. — 提出 Selective Importance Sampling（SIS）、Top-$K$ 包络近似（Algorithm 1）、Proposition 1–3、Theorem 1、stop-gradient 替换形式（Eq. 40）及密集/MoE 实验评估。
2. Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. **[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)**. arXiv:2402.03300, 2024. — 提出 GRPO 目标函数与组内相对优势估计，是 SIS 插件接入的核心基线之一。
3. Qiying Yu, Zheng Zhang, Ruofei Zhu, et al. **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**. arXiv:2503.14476, 2025. — 提出 Clip-Higher、Dynamic Sampling 与 Token-Level Loss，与 SIS 组合可叠加收益。
4. Chujie Zheng, Shixuan Liu, Mingze Li, et al. (Qwen Team). **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — 提出序列级几何平均重要性比值（GSPO），对应本文在序列聚合前替换对数比的设计分析。
5. Guangming Sheng, Chi Zhang, Zilingfeng Ye, et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)** & **[verl-project/verl](https://github.com/verl-project/verl)**. EuroSys 2025 / GitHub（本文源码核对基于主干 commit `24385f9`，2026-12-09）. — 提供 `verl/trainer/ppo/core_algos.py`、`rollout_corr_helper.py`、`v1/trainer_base.py` 与 `workers/utils/losses.py` 的 Decoupled / Bypass 双模式与 Rollout Correction 实现依据。
6. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)** & **[vLLM Documentation](https://docs.vllm.ai/)**. SOSP 2023. — vLLM `SamplingParams(logprobs=k)` 推理侧 Top-$K$ logprob 接口规范来源。
7. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, et al. **[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)** & **[SGLang Documentation](https://docs.sglang.ai/)**. NeurIPS 2024. — SGLang `return_logprob` 与 `top_logprobs_num` 推理侧 Top-$K$ logprob 接口规范来源。
