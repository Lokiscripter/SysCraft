---
title: "在线策略蒸馏（OPD）到多教师 MOPD：主流方法谱系、Delta OPD 与分布式系统"
subtitle: "从标准反向 KL 策略梯度、Delta OPD（OPD²）与 ExOPD，到 MiMo-V2-Flash / GLM-5 / DeepSeek-V4 / Kimi K3 / MiniMax-M4 的多教师收口与工程拓扑"
date: "2026-12-16"
updated: "2026-12-16"
category: "post-training"
keywords: ["MOPD", "On-Policy Distillation", "KL 散度", "Async RL", "训推一致性"]
summary: "梳理大语言模型后训练中主流且已进入旗舰落地的在线策略蒸馏体系：从标准反向 KL 策略梯度与 Qwen3 强到弱蒸馏，到 MiMo-V2-Flash、GLM-5、DeepSeek-V4、Kimi K3 与 MiniMax-M4 的多教师收口（MOPD），深入拆解剥离教师底座先验的 Delta OPD（OPD²）与 ExOPD，以及 Hybrid OPD+RLVR、OPSD 与分布式打分系统设计。"
featured: false
---

大语言模型后训练进入长思维链与多领域 Agent 阶段后，单一训练池同时优化数学推理、软件工程、工具调用与通用对话的摩擦迅速放大。业界在 2025 至 2026 年间逐步收敛到一条清晰的主线：以**在线策略蒸馏（On-Policy Distillation，OPD）**替代高暴露偏差的离线 SFT 蒸馏，并在旗舰模型上进一步演进为**多教师在线策略蒸馏（Multi-Teacher On-Policy Distillation，MOPD）**——先按垂直领域并行训练强化学习专家，再通过学生自采样轨迹上的逐 token 反向 KL 监督，将各专家能力收口到统一模型中。

与此同时，随着 OPD 被推广到更广泛的强推理学生压缩与跨代迁移场景，标准 OPD「强制学生拟合教师全部分布」的局限暴露出来，催生了以 **Delta OPD（$\text{OPD}^2$）** 和 **ExOPD** 为代表的增量信号变体，以及 **Hybrid OPD + RLVR**、**上下文自蒸馏（OPSD）** 等工程组合方案。本文只聚焦已被主流旗舰模型训练采纳或具备明确工程共识的核心方法，按「标准单教师 OPD → 旗舰多教师 MOPD → Delta OPD 增量迁移 → 混合与自蒸馏变体 → 分布式系统与开源生态」的脉络展开拆解。

> [!NOTE] 与站内关联文章的分工
> 本站已在 [MiniMax-M4 后训练与 RL 体系拆解](#/post/minimax-m4-rl-mopd-forge) 中完整剖析了单个旗舰模型的端到端工程细节（包括 28 专家配置、CISPO、FP4 量化死区、Muon $\beta = 0.80$、分阶段视界扩展实测曲线以及 Forge V2.0 的 Delta-RDMA 热切换）。本文不重复该单一模型案例，而是立足**跨实验室的主流 OPD / MOPD 方法谱系、Delta OPD 数学机制与通用分布式系统设计**，并在关键机制处与 M4 及站内异步 RL 文章交叉对照。

---

## 1. 标准单教师 OPD：反向 KL 目标、三档估计粒度与失效前提

### 1.1 为何离线蒸馏、混合 RL 与参数合并先后撞墙

在 OPD 与 MOPD 普及之前，后训练阶段迁移或整合能力主要依赖离线监督蒸馏（Off-Policy KD / SFT）、多域混合强化学习（Mixed RL）与参数合并（Parameter Merging）。三者在长程多领域任务中各自存在明确瓶颈：

| 路线 | 数据来源与优化方式 | 核心瓶颈 | 工程表现 |
| :--- | :--- | :--- | :--- |
| **离线蒸馏 / SFT** | 教师预先生成静态轨迹 $y \sim \pi_E$，最小化交叉熵 / 前向 KL | **暴露偏差（Exposure Bias）**：学生只在教师前缀上训练，从未见过自身失误后的纠错状态；前向 KL 迫使学生铺平覆盖多模态分布 | 推理期一步偏离即误差累积；容易冲淡通用指令遵循与既有能力 |
| **多域混合 RL（Mixed RL）** | 多领域提示词混入同一 RL 池联合采样与更新 | **跨域梯度干扰 + 系统步调耦合**：不同领域奖励尺度、稀疏度与沙箱延迟跨度大，慢任务拖累全池 | 数学、代码与写作容易出现「跷跷板」退化；单域沙箱故障波及全局 |
| **参数合并（Param-Merge）** | 独立训练专家后在权重空间线性加权或任务算术融合 | RL 演化后参数偏离同一线性连通域，直接加权破坏内部表征与 MoE 路由配合 | 效果高度依赖合并系数与基准，稳定性差 |
| **在线策略蒸馏（OPD / MOPD）** | 学生在线采样自身轨迹 $y \sim \pi_{\mathrm{roll}}$，由冻结教师在学生访问状态上给出逐 token 反向 KL 监督 | 在学生真实访问的状态分布上提供**稠密 token 级信号**，天然解耦各域沙箱与奖励尺度 | 兼顾 on-policy 低遗忘特性与高样本效率，多域合并损耗小 |

小米 LLM-Core 团队在 `arXiv:2606.30406` 中基于 `Qwen3-30B-A3B` 对这四条路线做了同条件横向对比：MOPD 取得 `0.937` 的归一化综合分，且数学、代码与指令遵循三个领域分别落在 `[0.91, 0.95]` 极窄区间内（极差仅 `0.044`）；相比之下，Mix-RL 综合分为 `0.882`，Task Arithmetic 合并为 `0.857`（数学仅恢复 `73%`），线性权重平均跌至 `0.328`，Cascade RL（`0.57–0.98`）与 Off-Policy SFT（`0.65–1.01`）则在跨领域间出现剧烈失衡。

### 1.2 从 GKD 到逐 Token 反向 KL 优势：标准单教师 OPD 配方

给定提示词 $x$ 与学生策略 $\pi_\theta$ 在第 $t$ 步的上下文前缀 $h_t = (x, y_{<t})$，记学生与冻结教师在词表 $\mathcal{V}$ 上的条件分布分别为 $p_t(v) = \pi_\theta(v \mid h_t)$ 与 $q_t(v) = \pi_E(v \mid h_t)$。

**GKD（Generalized Knowledge Distillation，`arXiv:2306.13649`，Google DeepMind，ICLR 2024）** 确立了现代在线蒸馏的基础框架：让学生在自采样轨迹上对齐教师分布，并统一了三类散度选择：

- **前向 KL（$D_{\mathrm{KL}}(q_t \| p_t)$）**：以教师分布加权，呈均值覆盖（mass-covering）特性；当学生容量有限时，容易在多个模式间的低概率谷底分配无效质量。
- **反向 KL（$D_{\mathrm{KL}}(p_t \| q_t)$）**：以学生分布加权，呈模式搜寻（mode-seeking）特性；学生集中锁定教师的高概率模式并压低教师不认可的 token，生成质量更稳，也是当前后训练的绝对主流。
- **广义 Jensen-Shannon 散度（Generalized JSD）**：用插值系数 $\beta \in (0, 1)$ 折中前向与反向 KL，适合师生容量跨度较大的压缩任务。

在后训练场景下，反向 KL 的工程吸引力不仅来自模式搜寻特性，更在于它与**策略梯度（Policy Gradient）的精确数学等价性**。对单步反向 KL 求关于学生参数 $\theta$ 的梯度：

$$
\begin{aligned}
\nabla_\theta D_{\mathrm{KL}}\!\left(p_t \,\|\, q_t\right)
&= \nabla_\theta \sum_{v \in \mathcal{V}} p_t(v) \Big(\log p_t(v) - \log q_t(v)\Big) \\
&= \sum_{v \in \mathcal{V}} \nabla_\theta p_t(v) \Big(\log p_t(v) - \log q_t(v)\Big) + \underbrace{\sum_{v \in \mathcal{V}} p_t(v) \nabla_\theta \log p_t(v)}_{=\,\nabla_\theta \sum_v p_t(v) \,=\, \mathbf{0}} \\
&= \mathbb{E}_{v \sim p_t}\!\Big[\big(\log p_t(v) - \log q_t(v)\big)\,\nabla_\theta \log p_t(v)\Big]
\end{aligned}
$$

依托得分函数零均值恒等式 $\sum_{v \in \mathcal{V}} p_t(v) \nabla_\theta \log p_t(v) = \mathbf{0}$，记逐 token 对数概率差为 $\Delta_t(v) = \log q_t(v) - \log p_t(v)$，**最小化反向 KL 的负梯度**严格等价于以 $\operatorname{sg}[\Delta_t(y_t)]$ 为 token 级优势的策略梯度更新：

$$
-\nabla_\theta D_{\mathrm{KL}}\!\left(p_t \,\|\, q_t\right)
= \mathbb{E}_{y_t \sim \pi_\theta(\cdot \mid h_t)}\!\Big[\operatorname{sg}\!\big(\log \pi_E(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)\big)\,\nabla_\theta \log \pi_\theta(y_t \mid h_t)\Big]
$$

这条恒等式直接催生了两大高影响力的主流单教师 OPD 实践：

1. **逐 Token 反向 KL 优势接入标准 RL 引擎（Thinking Machines Lab OPD，2025-10）**：无需重写底层训练管线，直接将采样 token 处的 $\hat{A}_t = \operatorname{sg}[\log \pi_E(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)]$ 填入 PPO / GRPO / CISPO 的优势数组。相比整条轨迹仅有一个 `0/1` 结果反馈的稀疏 RL，逐 token 稠密监督不仅大幅减少所需梯度步数，还不再需要 GRPO 对每条提示词采样一大组响应来算组内相对优势——正如 GLM-5（`arXiv:2602.15763` §3.5）所采用的工程配置，OPD 阶段可直接把 `group_size` 降至 `1`、将 `batch_size` 扩至 `1024` 以拉满数据吞吐。
2. **Qwen3 两阶段强到弱在线蒸馏（`arXiv:2505.09388`）**：Qwen3 将旗舰模型的思考与非思考双模式压缩至 `0.6B–8B` 轻量系列时，先以离线蒸馏（Off-Policy Logits 对齐）打底，再用在线策略蒸馏做第二阶段对齐。官方技术报告 Table 21 在 `Qwen3-8B`（数学与代码任务）上给出了算力与精度的实测对照：

| `Qwen3-8B` 后训练配方（同一起点） | GPU 小时 | AIME'24（pass@64） | AIME'25（pass@64） | MATH500 | LiveCodeBench v5 | GPQA-Diamond |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Off-Policy Distillation 起点** | — | `55.0` (`90.0`) | `42.8` (`83.3`) | `92.4` | `42.0` | `55.6` |
| **+ 直接强化学习（RL）** | `17,920` | `67.6` (`90.0`) | `55.5` (`83.3`) | `94.8` | `52.9` | `61.3` |
| **+ 在线策略蒸馏（OPD）** | **`1,800`（`~1/10`）** | **`74.4` (`93.3`)** | **`65.5` (`86.7`)** | **`97.0`** | **`60.3`** | **`63.3`** |

实测不仅体现出约 `10×` 的算力效率优势，更关键的是 pass@64 的分化：直接 RL 消耗近 1.8 万 GPU 小时后，AIME'24/25 的 pass@64 与起点完全持平（`90.0` / `83.3`），说明纯 RL 主要在既有探索空间内锐化采样概率；而 OPD 借助更强教师的逐 token 概率指导，把 pass@64 推升至 `93.3` / `86.7`，实质性拓展了小模型的推理边界。

### 1.3 三档梯度估计粒度与标准 OPD 的失效前提

在工程落地中，上述反向 KL 梯度主要按三种粒度估计，其取舍直接决定了通信带宽与训练稳定性：

1. **单样本蒙特卡洛（1-Sample MC + 优势裁剪）**：仅在学生采样到的单个 token $y_t$ 上计算标量优势 $\hat{A}_t = \operatorname{clip}(\operatorname{sg}[\log q_t(y_t) - \log p_t(y_t)], -c_A^-, c_A^+)$。每 token 只需从教师池回传 1 个标量，被 Thinking Machines Lab、MiMo-V2-Flash、GLM-5、Kimi K3 与 MiniMax-M4 广泛采用。
2. **Top-$K$ 截断反向 KL**：在学生高概率集合 $S_t = \operatorname{TopK}(p_t, K)$ 上汇总反向 KL 梯度，折中通信体积与方差。Kimi K3（§4.1.3）与 MiniMax-M4（§3.1）均报告在「同源 SFT 起步 + 大 batch」的设定下，Top-$K$ 相比单样本标量并未带来明显的收敛速度或终局精度增益；但在跨家族、弱学生或低重合场景下，Top-$K$ 仍能有效压低采样方差。
3. **全词表精确反向 KL（Full-Vocab KL）**：在全部 $|\mathcal{V}|$ 个 token 上精确求和并求导（DeepSeek-V4 §5.1.2 采用）。零采样方差，能把教师对所有未采样替代词的概率判断完整传给学生，代价是必须配合专门的隐状态缓存与融合算子绕过全词表 logits 通信墙（详见第 5.1 节）。

> [!WARNING] 实现 Top-K 反向 KL 时的 `+1` 尾部泄漏陷阱
> 若直接对未归一化的截断求和 $\widetilde{D}_{\mathrm{KL}}^{(S_t)}(p_t \| q_t) = \sum_{v \in S_t} p_t(v)(\log p_t(v) - \log q_t(v))$ 自动求导，偏导会产生一个常数项 $+1$：$\frac{\partial}{\partial p_t(v)}[p_t(v)(\log p_t(v) - \log q_t(v))] = \log p_t(v) - \log q_t(v) + 1$。在全词表下，常数 $+1$ 因 $\sum_{v \in \mathcal{V}} \nabla_\theta p_t(v) = \mathbf{0}$ 精确消去；但在截断集合 $S_t \subsetneq \mathcal{V}$ 上，$\sum_{v \in S_t} \nabla_\theta p_t(v) \neq \mathbf{0}$，残留的 $+1$ 会产生把概率质量从 $S_t$ 强行推向词表尾部的虚假梯度，且在 $p_t \approx q_t$ 时足以反转主梯度方向。正确实现应使用 **stop-gradient 得分函数形式** $-\sum_{v \in S_t} \operatorname{sg}[p_t(v)\Delta_t(v)] \nabla_\theta \log p_t(v)$，或在 $S_t$ 上显式重归一化（亦可将剩余尾质量合并为单个尾部桶）。

为什么单样本 OPD 在同源旗舰收口时收敛稳定，换到异源教师或强推理学生上却常常停滞甚至倒退？机理研究 *Rethinking On-Policy Distillation*（`arXiv:2604.13016`）把标准 OPD 生效的条件归结为两条前提，正好串起了后续 MOPD 与 Delta OPD 的设计动机：

1. **思维模式一致性（支撑集重合）**：记同一学生前缀 $h_t$ 下师生 Top-$K$ 候选词的交集为 $\mathcal{O}_t = S_t \cap T_t$。在正常收敛的 OPD 中，极少数重合词 $\mathcal{O}_t$ 承载了 `97%–99%` 的概率质量，反向 KL 不断抬升教师偏好的重合词并把边缘非重合词挤出 Top-$K$，形成正向收敛飞轮。反之，如果师生推理习惯迥异、初始重合率过低，学生采样几乎落不到教师的高概率区，必须先用少量离线 SFT 冷启动拉齐支撑集——这也是旗舰 MOPD 严格要求**全部领域专家从同一份 SFT 权重出发**的根本原因。
2. **真实增量能力（Information Gain）与分布冲突**：即便思维模式一致，标准 OPD 本质上只做一件事——把 $\pi_\theta$ 拉向 $\pi_E$ 的局部条件分布。论文的弱到强反向蒸馏实验表明，用同源未强化的 7B 教师去蒸馏已经过 RL 强化的 1.5B 学生，反而会抹掉 1.5B 已学到的 RL 增益；而当学生本身已具备强推理能力、教师底座先验与学生不一致时，强行拟合教师全分布还会损伤学生原有强项——这正是第 3 节 **Delta OPD（$\text{OPD}^2$）** 重点解决的问题。

![主流 OPD 方法谱系对照：标准单教师 OPD、Delta OPD（OPD²）与多教师 MOPD 的信号流与失效对策](./assets/mopd-paradigm-flywheel-dynamics.svg)

---

## 2. 多教师在线策略蒸馏（MOPD）：2026 主流旗舰「先扩后收」范式

### 2.1 形式化目标与规模化落地中的两类工程边界

当后训练目标从「单教师压缩」变为「整合多个垂直领域 RL 专家」时，便自然演进为 **MOPD（Multi-Teacher On-Policy Distillation）**。标准三阶段工作流为：**通用 SFT 打底 → $N$ 个领域专家从同一 SFT 权重并行执行各自最适配的 RL（RLVR、沙箱 Agent RL、Rubric GRM 等）→ 冻结全部专家充当教师，单一学生模型在线采样并按域路由至对应教师 $\pi_{E_d}$ 打分收口**：

$$
\mathcal{L}_{\mathrm{MOPD}}(\theta)
= \sum_{d=1}^{N} w_d \, \mathbb{E}_{x \sim \mathcal{D}_d,\; y \sim \pi_{\mathrm{roll}}(\cdot \mid x)}
\left[
\frac{1}{|y|} \sum_{t=1}^{|y|}
\widehat{D}_{\mathrm{KL}}\!\Big(\pi_\theta(\cdot \mid x, y_{<t}) \,\Big\|\, \pi_{E_d}(\cdot \mid x, y_{<t})\Big)
\right]
$$

将这套公式推到百亿至万亿参数、十万 token 级长程 Agent 轨迹与半异步大集群时，工业实践反复遇到两类必须显式治理的缩放边界：

- **长程上下文漂移与分阶段视界扩展**：在长程多轮工具调用或超长思维链任务中，训练初期学生在前几轮产生微小偏差，经环境反馈放大后把尾段推入冻结教师从未见过的分布外（OOD）区域。教师在 OOD 尾段给出的 log-prob 带有系统性上下文偏置，在逐 token 平均下会直接淹没干净前缀的梯度。**MiniMax-M4**（`arXiv:2612.11484`）在工业规模上验证了**分阶段视界扩展（Staged Horizon Expansion）**的实效：前缀阶段将 Rollout 与教师打分截断至 `32K`，仅消耗 `10%–15%` 的全长算力就追平 `80%` 以上差距；随后按域按需扩窗至 `64K / 128K+`，在不足 `40%` 的全长算力内追平或略超单域专家，而从头训全长耗费超过 `2.5×` 算力仍未达标（详细基准曲线与机理见 [MiniMax-M4 拆解 §3.3](#/post/minimax-m4-rl-mopd-forge)）。
- **多域有效 Token 梯度占比失真与半异步稳定化**：在 token 级平均损失下，配置文件里的提示词采样权重 $w_d^{\mathrm{prompt}}$ 并不等于反向传播的真实梯度份额 $w_d^{\mathrm{grad}}$。单条提示词贡献的有效训练 token 期望为 $\bar{L}_d^{\mathrm{eff}} = \bar{L}_d^{\mathrm{raw}} \cdot r_d^{\mathrm{keep}} \cdot r_d^{\mathrm{trunc}}$（原始均值长度 × 沙箱/超时过滤留存率 × 截断保留比），真实梯度份额满足 $w_d^{\mathrm{grad}} \propto w_d^{\mathrm{prompt}} \cdot \bar{L}_d^{\mathrm{eff}}$。当数千 token 的短链数学与数十万 token 的软件仓库任务以相近提示词比例混训时，长轨迹领域会自然挤占绝大多数梯度预算并引发短域遗忘，因此必须按 $\bar{L}_d^{\mathrm{eff}}$ 的滑动均值动态反比校准采样权，或在损失层按域分桶归一化。此外，MOPD 仍运行在推理策略 $\pi_{\mathrm{roll}}$ 与训练策略 $\pi_\theta$ 分离的半异步回路中，需要配合双侧重要性采样过滤（如 MiMo-V2-Flash Eq. 8、GLM-5 与站内 [SIS](#/post/selective-importance-sampling-off-policy-rl) / [Score Centering](#/post/score-centering-off-policy-rl-gradient)）或系统侧比特级训推对齐 + 优化器调参（如 [MiniMax-M4 §3.2 & §5.4](#/post/minimax-m4-rl-mopd-forge) 将 Muon 动量 $\beta$ 从 `0.95` 降至 `0.80`）。

### 2.2 五大旗舰模型 MOPD 落地全景与主流方法对照

2026 年公开技术报告的五大主流旗舰 MoE 模型均已将 OPD / MOPD 作为后训练收口核心，但各自在教师组织方式、监督粒度与系统解耦上形成了清晰的技术分支：

1. **MiMo-V2-Flash（小米 LLM-Core，`arXiv:2601.02780`；专项方法论文 `arXiv:2606.30406`）**
   - **定位**：较早将「通用 SFT → 领域 RL 专家 → MOPD」三阶段范式公开落地到旗舰 MoE（309B 总参 / 15B 激活，5:1 SWA+Global 混合注意力与 MTP）的工业级方案。
   - **关键配方**：采用训练-推理双侧重要性采样权重 $w_t(\theta)$ 丢弃训推比率落在 $[\epsilon_{\mathrm{low}}, \epsilon_{\mathrm{high}}]$ 之外的失配 token（Eq. 8），并**默认将单样本 MOPD 优势与结果奖励模型（ORM / GRPO）优势直接相加**（Eq. 9，见第 4.1 节）。
   - **实测效果（Table 7）**：MOPD 收口后，AIME 2025 从 `89.3` 升至 `94.1`（超过最佳 RL 教师 `93.9`），HMMT Feb. 2025 从 `76.9` 升至 `84.4`（超教师 `82.6`），LiveCodeBench 从 `77.5` 升至 `83.2`（超教师 `82.6`），SWE-Bench Verified 从 `67.8` 升至 `73.4`（紧贴教师 `74.2`），Tau2-Bench 从 `75.9` 升至 `80.3`（超教师 `79.6`），同时 MMLU-Pro（`84.7 → 84.9`）等通用基准保持稳步提升。

2. **GLM-5（智谱，`arXiv:2602.15763` §3.5）**
   - **定位**：744B 参数 DSA 稀疏注意力模型，面对顺序多阶段 RL（Reasoning RL → Agentic RL → General RL）中后段覆盖前段能力的累积退化，在末端引入 **On-Policy Cross-Stage Distillation（跨阶段在线策略蒸馏）**。
   - **关键配方**：以前序各阶段（SFT、Reasoning RL、General RL）的终态 checkpoint 充当教师集合，按比例混合对应阶段的 RL 提示词池，直接复用 `THUDM/slime` 异步框架的 GRPO 管线，仅把优势替换为 $\hat{A}_{i,t} = \operatorname{sg}[\log(\pi_{\theta_{\mathrm{teacher}}}^{\mathrm{infer}}(y_{i,t} \mid x, y_{i,<t}) / \pi_\theta^{\mathrm{train}}(y_{i,t} \mid x, y_{i,<t}))]$（Eq. 2），并将 `group_size` 设为 `1`、`batch_size` 设为 `1024`。报告同时指出未来会将教师打分后端从推理引擎迁回训练引擎（统一采用 MLA 的 MQA 推理模式），以进一步消除教师-学生后端算子口径差。

3. **DeepSeek-V4（`arXiv:2606.19348` §5.1.2 & §5.2.2）**
   - **定位**：1.6T-A49B（Pro）/ 284B-A13B（Flash）百万上下文 CSA/HCA 模型（架构拆解见 [DeepSeek-V4 混合注意力机制拆解](#/post/deepseek-v4-csa-hca-hybrid-attention)），后训练阶段彻底以多教师 OPD 取代前代 V3.2 的 Mixed RL。
   - **关键配方**：先独立培养超过 10 个领域专家（覆盖数学、代码、Agent、指令遵循与 `Non-think / Think High / Think Max` 三档推理强度，并用 Actor 自身兼任 Rubric GRM、配合十万并发 DSec 沙箱）；收口阶段明确**放弃单样本 MC，采用全词表精确反向 KL**（$\mathcal{L}_{\mathrm{OPD}}(\theta) = \sum_{i=1}^N w_i D_{\mathrm{KL}}(\pi_\theta \| \pi_{E_i})$）以规避大词表下的高梯度方差，并配套「末层隐状态缓存 + 按教师排序分批加载 LM Head + TileLang 融合精确 KL 算子」打通万亿级全词表蒸馏的系统瓶颈。

4. **Kimi K3（月之暗面，`arXiv:2607.24653` §4.1.3 & §4.1.4）**
   - **定位**：2.8T-A104B 原生多模态百万上下文 MoE（KDA + Attention Residuals + Stable LatentMoE），采用「SFT → 领域×推理强度并行 RL 专家 → MOPD 收口」三阶段体系。
   - **关键配方**：先在多领域与三档推理强度 $e \in \{\mathrm{low}, \mathrm{high}, \mathrm{max}\}$ 上独立训练共 9 个 RL 专家 $\pi_{\mathrm{teacher}}^{(d, e)}$，随后用带对称裁剪的单采样 token 优势收口：
     $$
     r_{\mathrm{opd}}^{d}(y_t \mid e, x, y_{<t})
     = \operatorname{clip}\!\left(
       \operatorname{sg}\!\left(\log \frac{\pi_{\mathrm{teacher}}^{(d,e)}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid e, x, y_{<t})}\right),
       -R_{\max}, R_{\max}
     \right)
     $$
     这一逐 token 稠密奖励无需等待完整轨迹结束即可打分，天然兼容长程任务的 Partial Rollout 训练；团队同样测试了 Top-$K$ 蒸馏目标，但在其配置下未观察到相对单样本的显著优势。同时全程在 SFT、RL 与 MOPD 中执行 MXFP4 权重 / MXFP8 激活的 QAT，且 rollout 与训练共享同一量化方案以消除训推失配。

5. **MiniMax-M4（`arXiv:2612.11484` §3 & §5）**
   - **定位**：2.74T 参数、28 领域专家多轮滚动「先扩后收」体系。
   - **关键配方**：依托严格同源 SFT 起步与全链路比特级训推一致，采用极简裁剪单采样标量优势直接代入 CISPO，主要工程设计集中在 **Muon $\beta = 0.80$ 抑制半异步动量过冲**、**32K → 64K/128K+ 分阶段视界扩展** 以及 **Forge V2.0 的 40 教师 Delta-RDMA 10 秒热切换**（详参 [MiniMax-M4 后训练与 RL 体系拆解](#/post/minimax-m4-rl-mopd-forge)）。

将上述主流单教师、多教师旗舰与增量/自蒸馏方法置于同一张对照表，可以对照看出整个技术谱系的定位与取舍：

| 方法 / 旗舰模型 | 教师形态 | 核心监督目标 / 优势定义 | 监督回传粒度 | 核心解决的问题与典型场景 |
| :--- | :--- | :--- | :--- | :--- |
| **GKD** (`2306.13649`) | 单教师 | Forward / Reverse KL / 广义 JSD | 全词表分布 | 奠定学生自采样克服暴露偏差的基础范式 |
| **Qwen3 OPD** (`2505.09388`) | 单旗舰教师 | Off-Policy Logits + On-Policy KL | 词表 logits 对齐 | 强到弱压缩（0.6B–8B），`~1/10` RL 算力且提升 pass@64 |
| **Thinking Machines OPD** (`2025-10`) | 单教师 | $\log \pi_T - \log \pi_\theta$ 直接入 RL 优势 | 单采样 token 标量 | 极简接入既有 RL 框架，高样本效率与防遗忘 |
| **MiMo-V2-Flash / MOPD** (`2601.02780` / `2606.30406`) | 多领域 RL 专家 | 反向 KL 优势 **+ $\alpha \hat{A}_{\mathrm{ORM}}$** + 双侧 IS 过滤 | 单采样 token 标量 | 309B-A15B 多域专家合并，多项基准反超最佳单域教师 |
| **GLM-5 跨阶段 OPD** (`2602.15763`) | 前序阶段终态模型 | $\log(\pi_T^{\mathrm{infer}} / \pi_\theta^{\mathrm{train}})$，`group_size=1` | 单采样 token 标量 | 744B 顺序多阶段 RL 末端快速恢复遗忘能力（`slime`） |
| **DeepSeek-V4 OPD** (`2606.19348`) | 10+ 领域×档位专家 | 加权全词表反向 KL $\sum_i w_i D_{\mathrm{KL}}(\pi_\theta \| \pi_{E_i})$ | **全词表精确 KL**（隐状态缓存） | 1.6T / 1M 彻底取代 Mixed RL，零采样方差、抗多域高熵波动 |
| **Kimi K3 MOPD** (`2607.24653`) | 9 专家（3 域 × 3 档） | 对称裁剪单样本 $\log(\pi_T^{(d,e)} / \pi_\theta)$ | 单采样 token 标量 | 2.8T / 1M 兼容 Partial Rollout 与 MXFP4/FP8 一致 QAT |
| **MiniMax-M4 MOPD** (`2612.11484`) | 28–40 领域专家 | 裁剪单样本对数差代入 CISPO | 单采样 token 标量 | 2.74T 多轮滚动收口 + Muon $\beta=0.80$ + 分阶段扩窗 + Delta 热切换 |
| **Delta OPD ($\text{OPD}^2$)** (`2607.15161`) & **ExOPD** (`2602.12125`) | **$T_{\mathrm{post}} + T_{\mathrm{base}}$ 双模型** | 剥离底座的增量信号 $\log \pi_{T_{\mathrm{post}}} - \log \pi_{T_{\mathrm{base}}}$ + 中心化/门控或外推 | Top-$K$ 中心化标量 / 双标量 | 强推理学生提分、跨代/跨底座迁移，避免标准 OPD 拉偏底座先验 |
| **OPSD** (`2601.18734`) | **单模型特权上下文** | $\pi_\theta(\cdot \mid x, y^\star)$ 指导 $\pi_\theta(\cdot \mid x)$ | 逐 token 反向 KL | 零额外教师显存，利用已有参考解实现 `4–8×` 相对 GRPO 效率 |

对照表中最主要的工程分叉在于 DeepSeek-V4 与其他四家旗舰的选择：MiMo-V2-Flash、GLM-5、Kimi K3 与 MiniMax-M4 均依托「同源基座 + 训推对齐/IS 过滤 + 大 batch」把教师回传压到单采样标量，把算力与带宽留给更多教师并发与更长上下文；DeepSeek-V4 则投入末层隐状态缓存与 TileLang 融合算子换取零采样方差的全词表反向 KL，在异构专家分布跨度更大时具备更强稳定性。

---

## 3. Delta OPD（$\text{OPD}^2$）与隐式奖励外推：只迁移后训练净增量

### 3.1 为何标准 OPD 在强推理学生或异源底座上反而掉点

在前述五大旗舰 MOPD 中，学生与领域专家来自**同一份预训练基座与同一份 SFT 权重**，二者在基础语言先验、表达习惯与分词偏好上高度一致。但一旦跳出这一闭环——例如拿更强的外部或新版推理模型去蒸馏一个**本身已经过强推理后训练**的小模型（如 `Qwen3-4B/8B Thinking` 或 `Gemma-4-E4B-it`）——标准 OPD 会频繁出现反直觉的性能倒退。

根源在于标准 OPD 的目标 $\log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)$ 迫使学生直接拟合教师的**完整条件分布** $\pi_{T_{\mathrm{post}}}$。但任何一个完成指令/推理后训练的教师模型，其输出分布都同时混杂了两部分信息：

1. **预训练底座先验与风格偏好（$\pi_{T_{\mathrm{base}}}$）**：词表倾向、句式风格、不同规模预训练形成的知识边界；
2. **后训练推理净增量（Post-Training Delta）**：教师在 SFT 与 RL 阶段真正学到的推理拆解、回溯验证与解题策略。

当学生已经具备较强的推理能力或拥有不同的底座分布时，强行令 $\pi_\theta \to \pi_{T_{\mathrm{post}}}$ 等于一边教学生解题，一边把学生的底座流形拽向教师的预训练先验。NAVER AI Lab 在 *On-Policy Delta Distillation*（`arXiv:2607.15161`）中的实测直接印证了这一现象：在 Qwen3 思考模式（Thinking Mode）的 7 项数学基准均值上，标准 OPD 使 `Qwen3-1.7B` 从 `59.2` 跌至 `57.1`、`Qwen3-4B` 从 `73.3` 跌至 `70.9`、`Qwen3-8B` 从 `73.7` 跌至 `72.2`；在 `Gemma-4-E4B-it` 上，标准 OPD 更使代码基准均分从 `55.2` 降至 `36.9`。

### 3.2 Delta Signal、隐式奖励恒等式与两类主流实现

要只迁移教师后训练阶段学到的推理净增量、剥离教师的预训练先验，最直接的数学工具来自 **KL 约束强化学习的最优策略恒等式**。对于目标 $\max_\pi \mathbb{E}_{y \sim \pi}[r(x, y)] - \beta D_{\mathrm{KL}}(\pi \| \pi_{\mathrm{base}})$，最优后训练策略满足 $\pi^*(y \mid x) \propto \pi_{\mathrm{base}}(y \mid x)\exp(r(x, y)/\beta)$。取对数并展开到逐 token 维度，教师在后训练期间获得的**隐式奖励（Implicit Reward）**正好与后训练教师和其对应预训练底座的对数概率差成正比：

$$
R_t^{\Delta}(y_t \mid h_t) = \log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(y_t \mid h_t)
$$

但是，**直接把原始 $R_t^{\Delta}$ 当作策略梯度优势送进训练并不收敛**。原因很直观：$R_t^{\Delta}$ 中完全不含学生概率 $\pi_\theta$。无论学生对某个高增量 token 的概率已经涨到 `0.95` 还是 `0.99`，只要 $R_t^{\Delta} > 0$，梯度仍会继续把它推向 `1.0`，最终使学生坍缩成指向最大 delta 词的 one-hot 尖峰分布，既没有 $\pi_\theta = \pi_{T_{\mathrm{post}}}$ 的合法不动点，也容易引发训练后期发散。

围绕「如何给 Delta 信号构造稳定收敛点」，当前社区形成了两种代表性主流实现：

#### 1. $\text{OPD}^2$（On-Policy Delta Distillation，NAVER AI Lab，`arXiv:2607.15161`）

$\text{OPD}^2$ 通过**期望中心化（Expectation Centering）**与**方向一致门控（Joint Conditioning）**两步，既保留纯 Delta 奖励，又严格恢复不动点：

- **第一步：在学生分布下做期望中心化**。在策略梯度中，减去仅依赖前缀状态 $h_t$ 的基线不改变期望梯度方向，却能把单步信号校准为零均值优势。对标准 OPD 信号与 Delta 信号分别减去当前学生分布（工程实现中截断到学生 Top-$K$，默认 $K = 1024$ 以控制显存）下的条件期望：
  $$
  A_t^{\mathrm{OPD}} = \Big(\log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)\Big) - \mathbb{E}_{\tilde{y}_t \sim \pi_\theta(\cdot \mid h_t)}\!\Big[\log \pi_{T_{\mathrm{post}}}(\tilde{y}_t \mid h_t) - \log \pi_\theta(\tilde{y}_t \mid h_t)\Big]
  $$
  $$
  A_t^{\Delta} = R_t^{\Delta}(y_t \mid h_t) - \mathbb{E}_{\tilde{y}_t \sim \pi_\theta(\cdot \mid h_t)}\!\Big[\log \pi_{T_{\mathrm{post}}}(\tilde{y}_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(\tilde{y}_t \mid h_t)\Big]
  $$
- **第二步：与标准 OPD 更新方向联合门控**。只有当 Delta 优势 $A_t^{\Delta}$ 与标准 OPD 优势 $A_t^{\mathrm{OPD}}$ **符号一致**时才放行更新，冲突时直接置零：
  $$
  A_t^{D^2} =
  \begin{cases}
  A_t^{\Delta}, & \text{if } A_t^{\Delta} \cdot A_t^{\mathrm{OPD}} > 0 \\
  0, & \text{otherwise}
  \end{cases}
  $$
  这扇门控同时解决了两个核心问题：（1）当学生已逼近教师（$\pi_\theta \to \pi_{T_{\mathrm{post}}}$）时，$A_t^{\mathrm{OPD}} \to 0$，门控自动关闭，防止 Delta 信号把学生推过头；（2）当教师在某 token 上纯粹因为预训练先验差异给出与推理增量相反的推力时，异号项被过滤，只保留既属于教师后训练净增量、又尚未被学生追平的「共同下降方向」。随后 $A_t^{D^2}$ 直接接入标准 GRPO / PPO 裁剪目标（官方在 100 步短程蒸馏中直接设参考 KL 系数 $\beta = 0$，无需额外参考模型约束）。

#### 2. ExOPD / G-OPD（Reward Extrapolation OPD，`arXiv:2602.12125`）

ExOPD 从广义 KL 约束 RL 的视角出发，指出标准 OPD 等价于隐式奖励权重与 KL 正则权重为 `1:1` 的特例；通过引入教师底座 $\pi_{T_{\mathrm{base}}}$ 与外推系数 $\lambda > 1$（实测常用 $\lambda = 1.25$），将逐 token 优势写为：

$$
A_t^{\mathrm{ExOPD}}
= \lambda \Big(\log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(y_t \mid h_t)\Big)
- \Big(\log \pi_\theta(y_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(y_t \mid h_t)\Big)
$$

当 $\lambda = 1$ 时，$\log \pi_{T_{\mathrm{base}}}$ 正负抵消，公式精确退化为标准 OPD；当 $\lambda > 1$ 时，等价于在标准 OPD 之外叠加 $(\lambda - 1) R_t^{\Delta}$ 的奖励外推项，而公式末尾的 $-\log \pi_\theta$ 项为策略提供了天然的熵正则与收敛锚点。在多专家融合与推理蒸馏中，ExOPD 借助 $\lambda > 1$ 的外推能力有机会让模型小幅超越单一教师，但在强思考学生上的稳健性弱于带方向门控的 $\text{OPD}^2$。

### 3.3 实测效果与双教师服务的工程权衡

`arXiv:2607.15161` 在 `Qwen3`（1.7B / 4B / 8B，涵盖非思考与思考双模式，教师为对应 `Qwen3-4B / 30B-A3B` 及底座）与 `Gemma-4-E4B-it`（教师 `Gemma-4-31B-it`，底座 `Gemma-4-31B`）上，使用统一 100 步短程多域数据（Math / Science / Code 1:1:1）对比了标准 OPD、ExOPD（$\lambda=1.25$）与 $\text{OPD}^2$：

| 模型与模式 | 指标维度 | 原始基线 | + 标准 OPD | + ExOPD ($\lambda=1.25$) | + **$\text{OPD}^2$ (Delta OPD)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen3-4B（Non-Think）** | Math / Code / Science 均值 | `45.8 / 22.1 / 40.0` | `64.0 / 31.4 / 47.2` | `66.4 / 37.2 / 47.8` | **`70.3 / 40.1 / 50.5`** |
| **Qwen3-1.7B（Think）** | Math / Code / Science 均值 | `59.2 / 29.3 / 40.1` | `57.1 / 32.4 / 41.7`（Math 掉点） | `58.4 / 37.1 / 42.2` | **`62.7 / 40.4 / 43.4`** |
| **Qwen3-4B（Think）** | Math / Code / Science 均值 | `73.3 / 48.7 / 51.3` | `70.9 / 46.4 / 48.4`（三域全退化） | `72.3 / 49.2 / 49.0` | **`74.8 / 50.8 / 51.5`** |
| **Qwen3-8B（Think）** | Math / Code / Science 均值 | `73.7 / 50.8 / 53.0` | `72.2 / 50.7 / 50.9`（三域全退化） | `73.6 / 54.0 / 52.0` | **`75.9 / 57.8 / 54.6`** |
| **Gemma-4-E4B-it（Think）** | Math / Code / Science 均值 | `60.6 / 55.2 / 47.0` | `58.9 / 36.9 / 39.0`（三域大幅退化） | `65.3 / 45.1 / 47.3` | **`67.8 / 49.5 / 48.8`** |

表中数据（直接取自 `arXiv:2607.15161` Tables 2–7）反映出 Delta 信号的实际作用：在非思考模式下，`Qwen3-4B + OPD²` 的 Math 均分（`70.3`）已超过 `Qwen3-8B + ExOPD`（`67.8`）；而在已经过强推理微调的思考模式与 `Gemma-4-E4B-it` 上，标准 OPD 几乎全线掉点（`Gemma-4-E4B-it` Code 均值从 `55.2` 跌至 `36.9`），$\text{OPD}^2$ 则在 Math（`Gemma-4-E4B-it` AIME24 从 `51.7` 升至 `69.2`，`Qwen3-8B` HMMT25 从 `44.3` 升至 `52.3`）与 Science 持续提分，同时最大程度守住原模型的强项代码能力。

在工程部署层面，Delta OPD 与 ExOPD 的主要额外开销在于**必须同时提供后训练教师 $\pi_{T_{\mathrm{post}}}$ 与其预训练底座 $\pi_{T_{\mathrm{base}}}$ 的前向打分**（$\text{OPD}^2$ 还需在 Top-$K = 1024$ 词表子集上汇总条件期望）。实际开销远小于直观想象的「训练时间翻倍」：`arXiv:2607.15161` Table 9 在 H100 8 卡节点上实测总壁钟时间，Qwen3-1.7B/4B/8B 相对标准 OPD 仅增加 **`+24%–28%`**（例如 8B 从 `7.6h` 增至 `9.6h`），`Gemma-4-E4B` 仅增加 **`+8%`**（`12.7h → 13.8h`），原因是 Rollout 自回归解码与学生反向传播占去了大部分时间，额外的 $T_{\mathrm{base}}$ 仅执行纯批处理 Prefill。

落地 Delta OPD 时有四点工程约束需要注意：

1. **严格配对底座与模板**：$T_{\mathrm{post}}$ 与 $T_{\mathrm{base}}$ 必须源自同一预训练主干、共享完全一致的词表，且打分时必须使用相同的聊天模板前缀（在 `naver-ai/opd2` 中两者统一走教师模板渲染）。
2. **双教师 Prefill 成本优化**：若采用全参数双副本，教师侧 Prefill 算力为标准 OPD 的 `2×`；若 $T_{\mathrm{post}}$ 与 $T_{\mathrm{base}}$ 通过 LoRA 或压缩 Delta 权重关联，可在同一推理池共享底座 KV 与权重存储，或将两个前向请求合批流水执行以摊薄显存与通信开销。
3. **跨底座迁移的参考锚定**：`arXiv:2607.15161` 在短程 100 步蒸馏中发现过长步数会导致过拟合，因此关闭了额外 KL 惩罚（$\beta = 0$）并早停；若将 Delta OPD 拓展到长周期多域蒸馏或跨家族大幅迁移，建议在学生侧显式保留面向初始学生权重 $\pi_{S_{\mathrm{ref}}}$ 的小系数 KL 正则项，防止学生漂离自身流形。
4. **Top-$K$ 期望归约就地完成**：在解耦教师池架构下，$\text{OPD}^2$ 的 Top-$K$ 期望中心化应直接在打分侧或与学生 logp 归约在同一节点完成，最终只向训练引擎回传单个标量 $A_t^{D^2}$，避免跨节点传输 `1024` 维浮点向量。

---

## 4. 主流工程组合变体：Hybrid OPD + RLVR 与上下文自蒸馏（OPSD）

在标准 OPD、MOPD 与 Delta OPD 之外，两条轻量且实用的组合路线也已进入主流后训练工具箱，分别回答「如何突破教师上限」与「没有更大教师怎么办」两个高频工程问题。

### 4.1 Hybrid OPD + RLVR：突破教师上限与打通跨专家组合

纯 OPD / MOPD 的理论能力上限原则上受限于教师策略的表现，且单域路由机制天然缺少同时调用多领域技能的监督信号。业界主流采用两种方式将 OPD 与可验证强化学习（RLVR / ORM）结合：

1. **同阶段优势加权融合**：**MiMo-V2-Flash**（`arXiv:2601.02780` §4.4，Eq. 9）把这一做法设为默认配置，将逐 token 反向 KL 优势与序列级结果奖励（如 GRPO 的组内优势 $\hat{A}_{\mathrm{ORM}}$）直接线性叠加：
   $$
   \hat{A}_{\mathrm{MOPD}, t}
   = \operatorname{sg}\!\left[\log \frac{\pi_{\mathrm{domain}_x}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})}\right]
   + \alpha \hat{A}_{\mathrm{ORM}}
   $$
   教师信号在早期充当稠密整形奖励，加速收敛并抑制遗忘；结果奖励则在后期允许学生探索出教师未覆盖的更优解法。MiMo-V2-Flash 在 AIME 2025（`94.1` vs 教师 `93.9`）与 HMMT Feb. 2025（`84.4` vs 教师 `82.6`）上反超各自最佳单域教师，正是混合监督收益的直接体现。
2. **阶段交替（MOPD 收口 + 轻量复合 RLVR 精修）**：当多领域专家收口完成后，针对需要同时串联代码修复、终端操作与专业分析的复合长程任务（呼应 [MiniMax-M4 §6.3](#/post/minimax-m4-rl-mopd-forge) 提出的跨专家组合能力边界），再补跑一轮小规模可验证混合 RL，用极少算力打通单一领域教师无法覆盖的跨技能衔接。

### 4.2 OPSD（On-Policy Self-Distillation）：零额外教师显存的上下文自蒸馏

若团队手头没有更强的外部大教师，却拥有带高质量标准解题过程 $y^\star$ 的推理数据集，**OPSD（On-Policy Self-Distillation，*Self-Distilled Reasoner*，`arXiv:2601.18734`）** 提供了一条无额外教师参数的实用路径：

- **核心机制**：单一模型 $\pi_\theta$ 同时扮演学生与教师，差异仅在输入上下文。**学生策略**只看原始问题 $x$，在线自采样轨迹 $y \sim \pi_\theta(\cdot \mid x)$；**条件教师策略**共享同一份权重（加 stop-gradient），在上下文中额外注入特权参考解 $y^\star$（提示模型理解参考解后再用自身方式作答），在学生自采样轨迹上给出条件概率 $\pi_\theta(y_t \mid x, y^\star, y_{<t})$ 并最小化逐 token 反向 KL。
- **优势与边界**：无需维护和部署任何独立大教师集群（零额外教师显存），且论文在多项数学推理基准上报告相对 GRPO 取得 **`4–8×` 的 token 效率提升**并优于离线 SFT 蒸馏。但 OPSD 的前提同样明确——要求模型自身已具备较强的上下文理解与「事后合理化（rationalization）」能力，且数据集必须提供高质量参考推理链或可验证解答；它更适合作为中小模型在强标注推理数据上的高效强化手段，不能替代旗舰 MOPD 的跨领域专家融合。

---

## 5. MOPD 分布式系统架构与开源框架生态

当教师数量扩展到 `10–40` 个、模型参数达百亿至万亿级且轨迹长度横跨数千到数十万 token 时，MOPD 的性能瓶颈从损失函数转向**多教师打分吞吐、跨节点通信带宽与集群 P/D 负载匹配**。

![MOPD 分布式多教师在线蒸馏系统拓扑：异构 P/D 学生推理池、解耦多教师 Prefill 池（含 Delta 双教师与隐状态缓存路径）与策略更新引擎](./assets/mopd-multi-teacher-system-topology.svg)

### 5.1 解耦多教师 Prefill 池与监督回传带宽账本

多教师打分主要有**共址时分复用（Co-located）**与**解耦多教师 Prefill 池（Disaggregated Teacher Pool）**两种部署形态。前者在中小集群（单机 8 卡至数十卡）下免去跨池空闲，但教师数量增多后权重换入换出迅速成为瓶颈；百卡以上规模普遍采用解耦打分池。**MOPD 相对普通 RL 的核心系统红利在于：冻结教师不执行任何自回归解码，也不挂载代码容器或桌面沙箱**，所有打分请求都是可打满计算密度的纯批处理 Prefill。

在解耦架构下，不同方法从打分池向训练引擎回传监督信号的通信账本差距极大。以词表大小 $|\mathcal{V}| = 128{,}000$、隐藏维度 $d = 7{,}168$、BF16（2 字节）为例，按单 token 核算各主流方案：

| 监督回传模式 | 单 token 原始通信 / 缓存量 | 单条 16K 序列体积 | 教师侧计算特征 | 代表方案与适用场景 |
| :--- | :---: | :---: | :--- | :--- |
| **单采样标量 $\log \pi_{E_d}(y_t)$** | **`4 B`**（FP32） | **`64 KB`** | 1× 教师 Prefill | 带宽压力几乎为零；MiMo-V2-Flash、GLM-5、Kimi K3、MiniMax-M4 |
| **Delta 双教师（$T_{\mathrm{post}} + T_{\mathrm{base}}$）** | **`4–8 B`**（标量对或池内归约后单标量） | **`64–128 KB`** | 2× 教师 Prefill（$T_{\mathrm{post}}$ + $T_{\mathrm{base}}$） | $\text{OPD}^2$ 建议在打分侧就地完成 Top-$K=1024$ 期望归约，避免跨网传 Top-$K$ 向量 |
| **Top-$K$ 稀疏分布（如 $K = 64$）** | **`384 B`**（64 × (4B ID + 2B logp)） | **`6 MB`** | 1× 教师 Prefill | 适合跨家族或低重合场景压低方差（需防 `+1` 尾部泄漏） |
| **全词表直传 Logits** | **`256 KB`**（128K × 2B） | **`4.0 GB`** | 1× 教师 Prefill | 跨节点直传与落盘均不可行 |
| **末层隐状态缓存 + 现场 LM Head** | **`14 KB`**（7168 × 2B） | **`224 MB`**（降 **18.3×**） | 1× 教师 Prefill + 按教师分批加载 Head + 融合 KL 核 | **DeepSeek-V4** §5.2.2 方案：严格等价全词表精确反向 KL，无采样方差 |

DeepSeek-V4 的设计值得单拎出来看：所有万亿级教师权重常态卸载在集中式分布式存储中，前向时采用 ZeRO 风格分片按需加载以缓解 I/O 与 DRAM 压力；仅缓存末层隐状态将全词表数据搬运压低了 `18.3×`；训练派发时**按教师编号对样本排序**，保证每个 mini-batch 中每个教师 LM Head 仅加载一次、设备显存中同时至多驻留 1 份教师 Head，全部加载与卸载在后台异步完成，最终由定制 TileLang 融合算子现场计算精确反向 KL。

### 5.2 倾斜流量下的多教师热切换、容错与异构 P/D 调度

在大规模多域 MOPD 集群中，还需应对三项高频系统挑战：

1. **多教师权重复用与热切换**：不同领域专家的请求速率与序列长度高度倾斜，静态独占副本会导致冷门专家卡空转，频繁整模型重载又会拖垮吞吐。主流解法有二：其一是**按教师排序微批（Teacher-Sorted Micro-Batching）**（DeepSeek-V4），把切换频率从逐请求压到每批一次；其二是当全部专家共享同一 SFT 基座时，推理实例常驻公共基座权重，切换专家仅拉取 **LoRA 适配器或压缩 Delta 权重**（MiniMax-M4 Forge V2.0 通过分布式内存池 + RDMA 将 3T 专家切换压至 10 秒以内，并配合 Windowed-FIFO 防止冷门专家阻塞队头，详参 [M4 拆解 §5.3](#/post/minimax-m4-rl-mopd-forge)）。
2. **可抢占 Rollout 与防长度偏置容错**：长程 Agent 轨迹在集群抢占或硬件故障中断后，**绝不能简单丢弃并从头重采样**。DeepSeek-V4（§5.2.3）指出了背后的数学陷阱：短序列比长序列更容易熬过中断存活下来，若把中断请求从头重跑，进入训练池的样本分布会系统性偏向短序列，诱导模型越训越短。因此需为每条生成请求维护 **token 级预写日志（WAL）**，抢占时持久化未完成请求的 KV Cache 与 WAL 以便断点续解；即便发生致命硬件故障，也能用 WAL 中已落盘的 token 重建 Prefill KV Cache，保住原始长度分布。
3. **三级自适应异构 P/D 调度**：多轮工具调用与教师打分属于典型的 Prefill 密集型负载（高并发下主要耗在组 batch 排队），而长思维链数学/算法推理则属于 Decode 密集型负载，且随着训练阶段和视界扩展推进，`P:D` 负载比持续漂移。现代后训练推理池正演进为按并发配置与准入策略划分的异构服务架构：
   - **组间任务感知路由**：划分 **Group A（Prefill 优化组）** 与 **Group B（Decode 优化组）**，结合历史长度/轮次先验与在线排队状态估算会话 $s$ 在候选组 $g$ 的预计剩余耗时 $\widehat{T}(s, g) = \sum_{r=1}^{\widehat{R}_s} (\widehat{Q}_P + \widehat{T}_P + \widehat{T}_{\mathrm{KV}} + \widehat{Q}_D + \widehat{T}_D)_{s,g,r}$，在模型版本与配额约束下原子预约路由。
   - **组内长尾隔离**：在相同物理硬件规格下，通过收紧调度并发与准入上限构造「低时延实例」提前承接高成本长尾会话，其余常规并发交给「高吞吐实例」，避免长尾会话直到批次末尾落单才被动加速。
   - **缓存感知动态迁移与角色切换**：在工具调用轮次边界评估重尾迁移时，必须同时计入目标节点增载、源节点减载与首次迁移的 KV 前缀重算代价，并设净收益门槛与冷却限流防震荡；持续趋势偏移时再触发组级 `P:D` 配比调整或原位角色热切换（万卡级预测式原位切换详见 [MiniMax-M4 §5.2](#/post/minimax-m4-rl-mopd-forge)）。

### 5.3 主流开源框架的 OPD / MOPD 实现现状

当前主流开源后训练代码库均已原生支持标准 OPD、多教师 MOPD 或 Delta OPD，选型时可直接对照下表切入：

| 开源项目 | 关键代码路径 | 支持方法与后端 | 工程接口特点 |
| :--- | :--- | :--- | :--- |
| **`THUDM/slime`** | [`examples/on_policy_distillation`](https://github.com/THUDM/slime/tree/main/examples/on_policy_distillation) | 标准 OPD / 跨阶段 MOPD（Megatron-LM + SGLang，GLM-5 实装） | 通过 `--use-opd`、`--opd-type`、`--opd-kl-coef` 正交注入优势估计器，支持异步 HTTP Server Rollout 与 `group_size=1` 高吞吐模式 |
| **`verl` / `verl-recipe`** | [`recipe/gkd/megatron/`](https://github.com/verl-project/verl-recipe)、`recipe/gkd/fsdp/` | GKD / OPD 及多教师扩展（Megatron & FSDP2） | 独立 recipe 子模块，可与 `verl` 原生 Sequence Packing、Context Parallelism 与 ChunkLoss 组合（见 [verl CP 与 Packing 优化](#/post/verl-cp-packing-logp-memory-opt)） |
| **`PrimeIntellect-ai/prime-rl`** | [`docs/algorithms.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/algorithms.md) | 原生一等 `type = "opd"`，按环境配置多教师 | 通过 `[orchestrator.train.env.algo]` 为各任务环境分别绑定独立 `teacher.name` 与 OpenAI 兼容 `base_url`，极低成本搭起解耦多教师打分池 |
| **`tinker-cookbook`** | [`tinker_cookbook/recipes/distillation`](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation) | 单教师 / 多教师 OPD 与离线蒸馏教学配方 | 配套聊天模板渲染、LoRA 学习率标定与反向 KL 采样闭环，适合快速验证算法动力学 |
| **`naver-ai/opd2`** | [`src/open_r1/opd2.py`](https://github.com/naver-ai/opd2)、`exopd.py`、`opd.py` | **$\text{OPD}^2$ (Delta OPD)** / **ExOPD** / 标准 OPD（基于 `open-r1` & `trl`） | 开箱提供 `OPD2Trainer`（Top-$K=1024$ 期望中心化 + 方向门控）与 `ExOPDTrainer`（`--exopd_lambda`），已附 Qwen3 与 Gemma-4 完整配置与 Docker 镜像 |

---

## 6. 工程选型指南与开放问题

把 OPD / MOPD 引入团队实际后训练管线时，按场景做精准匹配往往比堆砌复杂架构更有效：

1. **同源多领域专家收口（旗舰与主力模型）**：优先走 **MiMo-V2-Flash / Kimi K3 / MiniMax-M4 路线**——全部专家从同一份 SFT 权重出发，收口采用**裁剪单采样标量反向 KL**，带宽开销最低；若目标是修复顺序多阶段 RL 遗忘，采用 **GLM-5 跨阶段 OPD**（`slime` + `group_size=1`）；仅当多教师分布跨度极大且团队具备融合算子研发能力时，再投入 **DeepSeek-V4 路线**（隐状态缓存 + 按教师排序 + 全词表精确 KL）。
2. **强推理学生提分 / 跨代或异源底座蒸馏**：避免直接裸跑标准 OPD（容易拉偏底座先验并损伤原模型强项），优先采用 **Delta OPD（$\text{OPD}^2$）** 或 **ExOPD**，用 $T_{\mathrm{post}} - T_{\mathrm{base}}$ 剥离教师先验；若师生初始思维模式差异大，先补短程离线 SFT 冷启动再切入 OPD。
3. **突破教师上限或无外部大教师**：需要反超单一教师或补齐跨领域组合能力时，采用 **Hybrid OPD + RLVR**（同阶段叠加 $\alpha \hat{A}_{\mathrm{ORM}}$ 或收口后补轻量复合 RL）；若没有外部大教师但手头有带高质量参考解的数据集，可用零额外教师显存的 **OPSD** 替代纯 GRPO 提升样本效率。
4. **长程与半异步上线排障四件套**：（a）轨迹超长且尾段退化 → 切入**分阶段视界扩展**（先短前缀再按需扩窗）；（b）短链领域分数回落 → 立即核查**有效 token 梯度占比**并按 $\bar{L}_d^{\mathrm{eff}}$ 反比动态校准采样权；（c）未做全栈比特对齐的异步集群 → 配合双侧 IS 过滤 / SIS / Score Centering，并留意下调 Muon 动量与调整 AdamW $\varepsilon$；（d）教师数 $\le 4$ 时采用静态副本或按教师微批排序即可，不必过早引入 Delta 热切换与复杂动态迁移。

最后，围绕主流 OPD / MOPD 范式，仍有三个尚未完全收敛的工程与算法问题值得持续跟踪：

- **Delta 信号与多教师 MOPD 的结合边界**：目前 $\text{OPD}^2$ 与 ExOPD 主要在单教师强到弱场景完成充分验证；当 $N$ 个领域专家各自带有不同程度的 RL 风格偏移时，把各专家的 $\log \pi_{E_d} - \log \pi_{\mathrm{SFT}}$ 增量信号引入多教师 MOPD 是否能进一步减少跨域干扰、甚至支持异源家族专家混拼，仍待大规模实验检验。
- **跨专家组合能力的自然涌现上限**：当前主流 MOPD 仍以「单条轨迹路由给单个领域教师」为主。面对同时串联多领域技能的复杂长程任务，单靠共享基座泛化与收口后轻量混合 RL 之间该如何分配算力，尚未形成统一缩放规律（详见 [MiniMax-M4 §6.3](#/post/minimax-m4-rl-mopd-forge)）。
- **激活参数固定下的专家数量缩放律**：当垂直专家从 9–10 个（Kimi K3 / DeepSeek-V4）扩至 28–40 个（MiniMax-M4）乃至上百个，在固定激活参数容量下，统一学生何时会遇到表示容量拥挤与边际折损，仍需更多跨规模实测数据支撑。

---

## 参考文献

1. Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, and Olivier Bachem. **[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)**. ICLR 2024 / arXiv:2306.13649. — 提出 GKD 框架与前向 KL / 反向 KL / 广义 JSD 在线策略蒸馏目标，解决离线蒸馏的暴露偏差。
2. Qwen Team. **[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)**. arXiv:2505.09388, 2025. — 披露 Qwen3 两阶段强到弱在线蒸馏方案及 `Qwen3-8B` 相对直接 RL 约 `1/10` GPU 小时且提升 pass@64 的 Table 21 实测结果。
3. Kevin Lu and Thinking Machines Lab. **[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)**. Thinking Machines Lab: Connectionism, 2025-10-27. — 系统推广逐 token 反向 KL 优势（`log q - log p`）直接接入 RL 管线的实践并开源 [`tinker-cookbook`](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation)。
4. Xiaomi LLM-Core Team (Bangjun Xiao et al.). **[MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780)**. arXiv:2601.02780, 2026. — 在 309B-A15B 旗舰 MoE 上公开落地三阶段 MOPD、双侧 IS 过滤与默认叠加 ORM 优势的混合公式（Eq. 7–9 及 Table 7 实测）。
5. Siyan Zhao, Zhihui Xie, Mengchen Liu, Jing Huang, Guan Pang, Feiyu Chen, and Aditya Grover. **[Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734)**. arXiv:2601.18734, 2026. — 提出 OPSD（单模型注入特权参考解充当条件教师的在线自蒸馏），实现零额外教师显存与 `4–8×` 相对 GRPO 的 token 效率提升。
6. Wenkai Yang, Weijie Liu, Ruobing Xie, Kai Yang, Saiyong Yang, and Yankai Lin. **[Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation](https://arxiv.org/abs/2602.12125)**. arXiv:2602.12125, 2026. — 提出广义 OPD 与 ExOPD，利用教师与底座对数概率差的外推系数 $\lambda > 1$ 实现奖励外推。
7. GLM-5 Team (Aohan Zeng, Xin Lv, Zhenyu Hou, et al.). **[GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)**. arXiv:2602.15763, 2026. — 介绍 744B 模型在 `THUDM/slime` 异步框架下落地 On-Policy Cross-Stage Distillation（§3.5，`group_size=1`、`batch_size=1024`）以消除多阶段 RL 遗忘。
8. Yaxuan Li, Yuxin Zuo, Bingxiang He, Jinqian Zhang, Chaojun Xiao, Cheng Qian, Tianyu Yu, Huan-ang Gao, Wenkai Yang, Zhiyuan Liu, and Ning Ding. **[Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016)**. arXiv:2604.13016, 2026. — 揭示思维模式一致性、真实信息增益、重合词承载 97%–99% 概率质量及离线 SFT 冷启动等标准 OPD 失效机理。
9. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — 披露 10+ 领域专家与全词表精确反向 KL 多教师 OPD 取代 Mixed RL 的体系（§5.1.2），以及末层隐状态缓存、按教师排序加载 LM Head、TileLang 融合 KL 算子与 WAL 可抢占 Rollout（§5.2.2–5.2.3）。
10. Wenhan Ma, Jianyu Wei, Liang Zhao, Hailin Zhang, Bangjun Xiao, Lei Li, Qibin Yang, Bofei Gao, Yudong Wang, Rang Li, Jinhao Dong, Zhifang Sui, and Fuli Luo. **[MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406)**. arXiv:2606.30406, 2026. — 在 `Qwen3-30B-A3B` 上系统消融 MOPD 对比 Mix-RL、Cascade RL、Off-Policy SFT 与 Param-Merge 的综合优势与能力保留率。
11. Byeongho Heo, Jaehui Hwang, Sangdoo Yun, and Dongyoon Han (NAVER AI Lab). **[On-Policy Delta Distillation](https://arxiv.org/abs/2607.15161)**. arXiv:2607.15161, 2026（开源实现 [`naver-ai/opd2`](https://github.com/naver-ai/opd2)）. — 提出 Delta Signal（$\log \pi_{T_{\mathrm{post}}} - \log \pi_{T_{\mathrm{base}}}$）、期望中心化与方向一致门控构成的 $\text{OPD}^2$，在 Qwen3 双模式与 Gemma-4 上显著优于标准 OPD 与 ExOPD。
12. Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**. arXiv:2607.24653, 2026. — 披露 2.8T-A104B 模型的 9 领域×推理强度专家 MOPD 收口公式（§4.1.3 Eq. 15）、Partial Rollout 兼容性与 MXFP4/MXFP8 一致 QAT（§4.1.4）。
13. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)**. arXiv:2612.11484, 2026. — 披露 2.74T 规模 28 专家先扩后收、单标量 CISPO-MOPD、Muon $\beta = 0.80$、分阶段视界扩展与 Forge V2.0 Delta 热切换，详见本站 [MiniMax-M4 后训练与 RL 体系拆解](#/post/minimax-m4-rl-mopd-forge)。
14. 开源后训练框架代码库：[**THUDM/slime**](https://github.com/THUDM/slime/tree/main/examples/on_policy_distillation)、[**verl-project/verl-recipe**](https://github.com/verl-project/verl-recipe)、[**PrimeIntellect-ai/prime-rl**](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/algorithms.md)、[**thinking-machines-lab/tinker-cookbook**](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation) 与 [**naver-ai/opd2**](https://github.com/naver-ai/opd2)。 — 本文第 5.3 节开源实现核对依据。
