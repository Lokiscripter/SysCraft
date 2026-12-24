---
title: "MiniMax-M4 后训练与 RL 体系拆解：先扩后收、MOPD 收敛与 Forge V2.0 工程设计"
subtitle: "从 28 个领域专家并行强化学习与 MOPD 蒸馏动力学，到 MSynth/Mill 任务精炼和万卡集群调度权衡"
date: "2026-12-16"
updated: "2026-12-16"
category: "post-training"
keywords: ["MOPD", "CISPO", "Async RL", "训推一致性", "Muon"]
summary: "MiniMax-M4 在 2.74T 参数与 1M 上下文规模下，用预训练 21% 的算力完成多领域强化学习。本文按范式拓扑、优化数值、任务合成与集群引擎四条主线，拆解 28 专家先扩后收、CISPO、FP4 与 Muon 稳态修复、MOPD 分阶段视界扩展、MSynth/Mill 自动精炼及 Forge V2.0 协同调度，并评估各模块向中小集群迁移的边界。"
featured: false
---

MiniMax-M4 是原生多模态混合专家（MoE）模型。它的总参数量为 2.74T，单 token 激活参数量为 66B，上下文窗口为 1M token。技术报告（`arXiv:2612.11484`）披露，中间训练消耗预训练算力的 20%，后训练强化学习（RL）消耗 21%。整个训练过程没有出现 loss spike，综合基准得分随 RL 算力增加继续上升。

在 3T 参数、1M 上下文与万卡异构集群下扩展 Agent RL，系统会撞上四道耦合的工程墙：

1. **跨域调度冲突**：不同领域的轨迹长度、沙箱形态、工具协议与迭代周期差异很大。把它们混在同一个训练池里，慢任务会拖垮整条流水线。
2. **低精度与在线数值失稳**：FP4 量化死区、未采样词表残差与归一化动量过冲，会在在线 Rollout 反馈回路中逐轮放大。
3. **验证器失真与作弊漏洞**：任务池扩大后，脆弱测试引发假阴性（FN），弱测试与环境泄漏引发假阳性（FP）。两类错误都会污染策略梯度。
4. **长尾多轮交互造成集群气泡**：权重更新后的全量重填（reprefill）、P/D 负载漂移、极端长尾会话与多教师并发打分，都会压低单卡利用率。

本文综合 MiniMax-M4 技术报告第六章与官方博客 *Forge V2.0* 的公开内容，按工程学习路径重组为六部分：范式拓扑、专家 RL 数值与预算控制、MOPD 蒸馏动力学、任务合成与防作弊、Forge/AFlow 集群引擎、迁移边界评估。每部分先给出机制与实测数据，再讨论前提条件与失效边界。

> [!NOTE] 本文术语约定
> 全文对核心对象使用固定名称。「轨迹」指一次完整的多轮 Rollout 交互序列。「staleness」指采样策略与当前训练策略之间的版本滞后。「领域专家」指各赛道独立 RL 训出的垂类策略，在蒸馏阶段称为「教师专家」。「学生策略」指 MOPD 阶段被统一训练的单一主模型。「推理档位」指 `low`、`medium`、`high`、`xhigh`、`max` 五级推理预算控制。

---

## 1. 先扩后收（Scale-Out-Then-Scale-In）：为何放弃单一大一统 RL

### 1.1 中间训练铺底与 28 专家组合结构

M4 在 24K 长度的预训练阶段就从头启用稀疏注意力 MSA2。随后的中间训练分为三个阶段。Stage 1 用 YaRN 把上下文扩至 192K，并引入多领域 Agent 轨迹，同时保留高比例自然文档防止遗忘。Stage 2 把上下文扩至 1M，并从该阶段起开启贯穿 SFT 与 RL 的量化感知训练（QAT）。Stage 3 在 ChatML 格式的轨迹混合数据上执行 SFT，产出所有 RL 赛道共享的冷启动权重。

进入后训练后，M4 放弃了「单一大池混训所有任务」的做法，改为两阶段「先扩后收」架构：

1. **Scale Out（横向扩展）**：团队从同一份 SFT 权重出发，在多套异构集群上并行训练 28 个垂直领域专家。每个赛道按任务族、沙箱、Agent Harness 与奖励函数独立迭代。
2. **Scale In（纵向收口）**：团队冻结 28 个领域专家作为教师，用多教师在线策略蒸馏（MOPD）把全部专长合并回单个统一模型。
3. **多轮滚动放大**：报告列出的 28 个专家只是最终交付快照。开发过程中运行了多轮「专家迭代 → MOPD 合并 → 用合并后的模型启动下一轮专家训练」的循环。

![MiniMax-M4 先扩后收后训练全景与 RL 算力扩展曲线（引自技术报告 Figure 2）](./assets/m4-rl-01-scale-out-scale-in.webp)

这 28 个领域专家覆盖 7 个以上垂直方向，其中编程、终端与桌面代理占三分之二以上：

| 领域大类 | 代表性专家赛道 | 专家数量 |
| :--- | :--- | :---: |
| **Coding** | Issue 修复、仓库级生成、代码迁移、代码质量优化、机器学习、GPU/CUDA 算子优化、算法与底层性能工程、Agent 行为对齐 | 9 |
| **Terminal Use & Agent** | 复杂 Shell 工作流、命令行工具链与 Linux 运维、企业自动化、专业知识交付、深度研究、商业模拟 | 6 |
| **Computer Use** | GUI 视觉定位、通用桌面操作、办公软件、创意软件 | 4 |
| **Design & Artifacts** | 3D 建模与代码生成视频、游戏开发、矢量图形（SVG）、Web 开发 | 2 |
| **Science** | 数学与科学解题、跨学科专家知识 | 2 |
| **Finance** | 权益研究、财务建模与估值、并购尽调、财税审计合规、量化与风险建模 | 2 |
| **Cybersecurity** | 代码审计、漏洞修复、逆向工程、威胁狩猎、Web3 安全、密码分析 | 1 |
| **Other Specialized Domains** | 法律与咨询、模拟与数字电路工程 | 2 |
| **合计** | **7+ 垂直领域** | **28** |

### 1.2 工程思考：先扩后收化解的不仅是梯度冲突，更是系统节奏失配

很多讨论把分域训练归因于「缓解多任务梯度冲突」。从集群调度看，更直接的推力来自**系统节奏与环境形态的解耦**：

- **轨迹长度跨度超过两个数量级**：技术报告 Figure 17 显示，AutomationBench 的输出长度在 6K–12K，DeepSWE v1.1 在 80K–140K，ProgramBench 达到 800K–2,400K token。若把三者混入同一大 batch，超长代码会话会持续卡住短任务，显存与并行切分无法兼顾。
- **沙箱与判分依赖不可通约**：数学题无状态且秒级判分。桌面代理要挂载完整虚拟机与截图流。网络安全需要多容器内网攻防靶场。强行耦合在单一大任务里，任一赛道环境异常都会拖累全集群回滚。
- **热插拔缩小试错半径**：业务团队可在独立小集群验证新环境和新奖励。某赛道产出更强专家后，下一轮 MOPD 直接替换教师即可，不必推翻综合模型重训。

这套范式同时引入两个明确代价：

> [!WARNING] 先扩后收的结构性代价
> 1. **跨领域组合能力上限未明**：MOPD 阶段每条轨迹只路由给单个对应领域的教师打分。如果复杂任务要求同时串起多个垂类技能（如「桌面操作 + 代码重构 + 财务核算」），单教师逐域蒸馏未必能自然合成单一专家都不具备的跨域策略。
> 2. **系统复杂度后移到收口阶段**：专家扩至 28 个甚至 40 个以上后，如何避免 40 份 3T 权重占满显存，以及如何防止长轨迹领域挤占梯度预算，成为新的系统瓶颈。这也是 Forge V2.0 必须单建 Checkpoint Service 与 Delta 热切换的直接动因。

---

## 2. 领域专家 RL：CISPO、低精度数值死区与多档推理控制

单赛道专家 RL 在目标函数上很克制，没有引入 Critic 网络或复杂奖励模型。团队把工程重心放在一个基础算法（CISPO），以及三处容易在 3T / FP4 规模下引发训练崩塌的底层细节。

### 2.1 CISPO 目标函数与主流策略梯度变体对照

M4 沿用 MiniMax-M1 提出的 **CISPO（Clipped Importance Sampling Policy Optimization）** 作为专家 RL 目标。给定提示词 $x$ 和行为策略 $\pi_{\mathrm{roll}}$ 采样的 $G$ 条轨迹 $\{y_i\}_{i=1}^G$，目标函数为（论文 Eq. 21–22）：

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\mathrm{roll}}(\cdot \mid x)}
\left[
\frac{1}{\sum_{i=1}^G |y_i|}
\sum_{i=1}^G \sum_{t=1}^{|y_i|}
\operatorname{sg}\!\left[\min\!\big(r_{i,t}(\theta),\, c\big)\right]
A_{i,t} \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})
\right]
$$

其中逐 token 重要性采样比率 $r_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\mathrm{roll}}(y_{i,t} \mid x, y_{i,<t})}$。$A_{i,t}$ 是优势估计，$c$ 是权重上界，$\operatorname{sg}[\cdot]$ 表示停止梯度（stop-gradient）。

将 CISPO 与主流无 Critic 策略梯度算法并排对照，可看清它的取舍边界。前置推导见 [GRPO 算法机制与工程实现](#/post/grpo-algorithm-mechanics) 与 [Selective Importance Sampling（SIS）](#/post/selective-importance-sampling-off-policy-rl)。

| 算法 | 比率处理方式 | 超出裁剪界时的梯度行为 | 长度聚合方式 | 对系统侧一致性的依赖 |
| :--- | :--- | :--- | :--- | :--- |
| **PPO / 原始 GRPO** | 双侧裁剪 $\min(rA, \operatorname{clip}(r, 1-\varepsilon, 1+\varepsilon)A)$ | **梯度置零**（丢弃该 token 更新） | 原始 GRPO 为序列均值，DAPO 改为总 token 均值 | 中（靠硬裁剪挡住极端偏移） |
| **DAPO** | 非对称双侧裁剪（Clip-Higher 放宽上界 $\varepsilon_{\mathrm{high}}$） | 超出新界后**仍置零** | 组内总 token 归一化 | 中（放宽探索但仍依赖裁剪兜底） |
| **SIS + GRPO** | 先按 Top-K 包络做拒绝采样转回权重 1，未通过者交下游 IS/裁剪 | 接受分支保留精确梯度，拒绝分支按原 IS/裁剪 | 兼容 token 级归一化 | 低（允许推理引擎存在 TIM 与高 staleness） |
| **CISPO（M4）** | **单侧上界截断 + `stop_gradient`**，无下界裁剪 | **永不置零梯度**，仅把梯度系数封顶在 $c$ | 组内总 token 归一化（$\frac{1}{\sum |y_i|}$） | **高**（强依赖比特对齐与低 staleness） |

**工程判断**：长链 Agent RL 选用 CISPO，核心原因在于「封顶而不置零」。在百轮工具调用或长思维链中，决定成败的关键反思词（例如切换调试假设）在旧策略下概率往往很低。策略微调一两步后，这些 token 的比率 $r_{i,t}$ 很容易冲过 PPO/GRPO 的 $1 + \varepsilon$ 阈值。PPO 会把它们的梯度直接清零，切断探索信号。CISPO 通过 $\operatorname{sg}[\min(r_{i,t}, c)]$ 限制系数幅度，但保留梯度方向。

这套简化也有硬前提：**CISPO 没有下界保护，且在 $r_{i,t} > c$ 时不会停步**。如果把 CISPO 搬到未做训推对齐、异步滞后很高的开源框架上，离群样本会把策略持续推偏，发散速度比 PPO-Clip 更快。CISPO 在 M4 上跑稳，依赖第五节拆解的比特级训推对齐与半异步滑动窗口。

### 2.2 端到端 FP4 QAT 与「亚网格更新死区」

为了让训练前向、RL Rollout 与线上部署共享一致的低精度行为，M4 从 1M 中间训练起一直贯穿 SFT 与 RL 执行 QAT：

- **FP4 范围**：384 个路由 MoE 专家的全部线性层、MSA2 Indexer 的 Q/K 投影采用 1D 块缩放 FP4 量化，不使用随机 Hadamard 变换（RHT）。前向算子将逐 token 缩放与 FP4 打包融合，减少中间显存读写。
- **FP8 范围**：注意力投影、共享专家与 MSA2 主分支采用 FP8 E4M3，其中主分支 qkv 不做块缩放。
- **反向精度**：线性层反向把前向量化后的操作数反量化为 BF16 执行 GEMM，保持反向梯度与量化前向一致。MSA2 反向复用 log-sum-exp 与缩放统计量，重放前向的 FP8 舍入。

团队首次把 RL 切到 FP4 时，发现**训练早期分数上升缓慢**。逐层排查确认，根因是「亚网格更新死区」：

- RL 阶段学习率很小（预训练峰值 $2 \times 10^{-5}$，RL 更低）。
- 单步更新作用在 FP32 主权重上的增量 $|\Delta w|$，小于 NVFP4 量化网格半宽 $\frac{1}{2}\Delta_{\mathrm{FP4}}$。
- 当训练从预量化权重冷启动时，权重初始就落在网格点上。FP32 主权重虽有微调，同步到 Rollout 引擎时却被舍入回原 4-bit 码字。384 个专家在推理侧几乎没有变化，Rollout 策略随之停滞。

M4 采用两项修复，并按各领域的实测结果独立开关：

1. **高精度 SFT 主权重初始化**：从高精度 FP32/BF16 SFT 主权重起步，保留参数与量化网格边界之间的亚网格余量，让小步更新更容易触发码字翻转。
2. **权重同步期启用随机舍入（Stochastic Rounding，SR）**：将 FP32 主权重同步为 FP4 时，按距上下网格点的比例随机取整，保证期望无偏：$\mathbb{E}[\mathrm{SR}(w + \Delta w)] = w + \Delta w$。

**工程思考**：MiniMax 按赛道实测收益独立开关 SR，而不是全局开启。原因很清楚：SR 把确定性的「更新死区偏置」换成了零均值的「权重舍入噪声」。对前期已越过死区或对输出格式敏感的赛道，额外权重抖动会扰动采样 log-prob。另外，SR 与比特级训推对齐存在时序约束。SR 必须在**权重同步边界**执行一次并固化给该步训练前向与 Rollout 共用，不能放进前向算子内每次独立抽样，否则会破坏训推比特一致。

### 2.3 AdamW $\varepsilon$ 阻尼：为何极小 $\varepsilon$ 会放大词表残差

M4 全流程使用混合优化器：主干二维权重矩阵用 Muon，词嵌入（Embedding）、归一化层（Norm）和输出头（LM Head）用 AdamW。团队发现，如果把预训练或 SFT 的极小稳定常数 $\varepsilon$（如 $10^{-15}$）带进在线 RL，LM Head 与 Norm 会持续漂移，进而诱发复读循环。

这个失效可以直接从 LM Head 的逐行梯度导出（论文 Eq. 23–24）。记词表中第 $k$ 个 token 对应的 LM Head 行向量为 $w_k \in \mathbb{R}^d$，位置 $t$ 的末层隐状态为 $h_t \in \mathbb{R}^d$。略去重要性权重与归一化系数，单 token 损失 $-A_t \log \pi_\theta(y_t \mid x, y_{<t})$ 对 $w_k$ 的梯度为：

$$
g_{t,k} = -A_t \Big(\mathbb{1}[y_t = k] - \pi_\theta(k \mid x, y_{<t})\Big) h_t
$$

采样词与未采样词的梯度形态高度不对称：

- **唯一采样词（$k = y_t$）**：收到完整的直接监督 $-A_t(1 - \pi_\theta(y_t))h_t$。
- **其余约 20 万个未采样词（$k \neq y_t$）**：只收到微小的 softmax 残差 $A_t \pi_\theta(k \mid x, y_{<t}) h_t$。单个低概率词的残差极小，但它覆盖几乎整张词表。

记步骤 $s$ 的批次聚合梯度为 $\bar{g}_k^{(s)}$，AdamW 的步长为：

$$
\Delta w_k^{(s)} = -\eta_s \frac{\hat{m}_k^{(s)}}{\sqrt{\hat{v}_k^{(s)}} + \varepsilon}
$$

当 $\varepsilon = 10^{-15}$ 时，即使某一行只收到纯残差噪声，依然满足 $\sqrt{\hat{v}_k^{(s)}} \gg \varepsilon$。分母把微小残差除以它自身的 RMS，将其放大为接近满额的学习率步长。大量无关词表行和下游 Norm 参数因此持续偏移。

**修复方法直接且零额外开销**：将 AdamW 的 $\varepsilon$ 上调到「背景残差噪声」与「有效梯度信号」之间（*Forge V2.0* 博客示例为 $1 \times 10^{-7}$）。当 $\sqrt{\hat{v}_k^{(s)}} \ll \varepsilon$ 时，分母由 $\varepsilon$ 主导，残差更新被自动压低。当 $\sqrt{\hat{v}_k^{(s)}} \gg \varepsilon$ 时，正常采样词仍保留标准自适应缩放。

**工程思考**：把这个现象与 [Score Centering](#/post/score-centering-off-policy-rl-gradient) 对照，能看到两者的关联。在严格 on-policy 且前缀条件平均优势为零的前提下，未采样词残差的期望本应抵消。但在有限 batch 采样、中间前缀 $V^q(h_t) \neq 0$ 与半异步偏移下，残差无法抵消，被极小 $\varepsilon$ 放大成词表漂移。调高 $\varepsilon$ 相当于在优化器端加一道低幅值软阈值门。使用时的边界很明确：若 $\varepsilon$ 设得过高，极低频但合法的特殊工具 token 也会被抑制更新，需结合梯度幅值分位数标定窗口。

### 2.4 多档推理预算控制与防「短思多轮」作弊

M4 支持 `low`、`medium`、`high`、`xhigh`、`max` 五档推理预算。起点参考了 [DeepSeek-V4.1-Flash](#/post/deepseek-v4-1-flash-ced-architecture) 的档位指数惩罚：用标量 $b \in \mathcal{B}$ 表示目标推理档位，对同一 $(x, b)$ 采样组 $\mathcal{G}_{x,b} = \{y_{b,j}\}_{j=1}^{M_b}$ 计算组内优势，并对低档位施加更高的长度惩罚系数（论文 Eq. 26）：

$$
k(b) = k_0 \exp\!\left(-\frac{b - b_{\min}}{\tau}\right), \qquad \tau = \lambda \Delta b
$$

团队在多轮 Agent 场景中发现，**只惩罚思考 token 长度会诱发 Reward Hacking**。模型会刻意压短单轮思考，转而发起更多次工具调用与试错轮次来补足推理。单轮思考看似变短，总交互轮次却居高不下，轨迹高度碎片化。

为此，M4 在效率惩罚上叠加三层设计（论文 Eq. 28–31）：

1. **思考长度 + 交互轮次联合惩罚**：同时对总思考 token 数 $\ell_{b,j}$ 与交互轮次 $n_{b,j}$ 计费。模型被迫在单轮内完成更完整的规划与实现，而不是仓促提交再反复修补。
2. **子组低分位基线（Subgroup Lower-Quantile Baseline）**：Agent 轨迹呈重尾分布。采用绝对惩罚时，长尾轨迹会全部撞上封顶值 $C_{\max}$，彼此惩罚相等，压缩长尾的梯度随之消失。M4 在每个 $(x, b)$ 子组内先计算低分位数 $q_{x,b}^\ell = Q_{\rho_\ell}(\{\ell_{b,j}\})$ 与 $q_{x,b}^n = Q_{\rho_n}(\{n_{b,j}\})$，只对超出基线的部分扣分：
   $$
   r_{b,j}^{\mathrm{eff}} = -\min\!\left(C_{\max},\; k(b)\left(\frac{[\ell_{b,j} - q_{x,b}^\ell]_+}{L_{\mathrm{norm}}} + \gamma \frac{[n_{b,j} - q_{x,b}^n]_+}{N_{\mathrm{norm}}}\right)\right)
   $$
   减去子组基线后，惩罚饱和被推迟，重尾区间恢复了有效的梯度排序。
3. **正负样本序保持上限**：定义塑形奖励 $\tilde{R}_{b,j} = R_{b,j} + r_{b,j}^{\mathrm{eff}}$，强制 $C_{\max}$ 严格小于正负样本的任务奖励间隔。在二元奖励 $R \in \{0, 1\}$ 下，令 $C_{\max} < 1$ 即可确保：
   $$
   \min_{(b,j):\, R_{b,j} = 1} \tilde{R}_{b,j} > \max_{(b',j'):\, R_{b',j'} = 0} \tilde{R}_{b',j'}
   $$
   效率惩罚只调整正确组内部与错误组内部的相对排序，绝不让「短而错」的轨迹反超「长而对」的轨迹。

![思考长度与交互轮次联合惩罚对训练动态及 DeepSWE v1.1 帕累托前沿的改进（引自技术报告 Figure 16）](./assets/m4-rl-02-joint-effort-penalty.webp)

实测曲线验证了这一转向（见上图）。加入轮次惩罚后，每条轨迹的平均交互轮次从约 110 轮降至 55 轮左右。单轮输出从约 900 token 升至 1,250 token，但总输出长度缩短约 20%，训练奖励同步升高。在 DeepSWE v1.1 的 mini-SWE-agent 与 OpenCode 评测上，联合惩罚在全部五个档位用约 80% 的输出 token 拿到更高的 Pass@1。

> [!TIP] 迁移落地边界：连续 Rubric 奖励下的 $C_{\max}$ 风险
> 二元奖励（0/1）下设置 $C_{\max} < 1$ 就能锁死正负序。但在 Cowork、Finance 等连续 Rubric 赛道，不同质量档次的分差可能只有 $0.1$ 或 $0.2$。如果 $C_{\max}$ 不随局部奖励分差同步缩放，模型仍可能为了省 token 主动放弃高分要点。此外，技术报告 Figure 28 显示推理档位的投入产出比因领域而异：从 `low` 升至 `max` 时，Code++ 用 1.5× token 换取 +18.3 分，OSWorld 用 1.9× token 换取 +10.6 分，Frontier Finance 却用了 **5.7× token** 才换来 +7.4 分。开放式研究与金融任务上的预算弹性远弱于代码任务。

---

## 3. 多教师在线蒸馏（MOPD）：把 28 个专家收口到单一策略的动力学

训练完 28 个领域专家后，如何低成本无损合回单个 2.74T 模型，决定了先扩后收的成败。M4 的 MOPD 损失形式非常简单，真正的决定性设计落在**优化器动量动力学**与**视界课程调度**两处。

### 3.1 极简采样 Token 监督：为何不用全词表 Logits 或 Top-K 匹配

MOPD 阶段，学生策略在环境中在线 Rollout 生成轨迹 $\{y_i\}_{i=1}^G \sim \pi_{\mathrm{roll}}(\cdot \mid x)$。对属于领域 $d$ 的轨迹，系统仅路由给对应冻结教师 $E_d$。教师在同一完整上下文 $(x, y_{<t})$（含历史输出、工具返回与环境观测）上执行单次批处理 Prefill，算出采样 token $y_t$ 处的对数概率差（论文 Eq. 32–34）：

$$
\Delta_t^{(d)} = \log \pi_{E_d}(y_t \mid x, y_{<t}) - \log \pi_{\mathrm{roll}}(y_t \mid x, y_{<t})
$$

$$
A_t^{(d)} = \operatorname{clip}\!\Big(\Delta_t^{(d)},\; -c_A^-,\, c_A^+\Big)
$$

系统直接把 $A_t^{(d)}$ 代入完全相同的 CISPO 损失，不做优势归一化或中心化，也不叠加任务结果奖励：

$$
\mathcal{L}_{\mathrm{MOPD}}(\theta)
= -\mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\mathrm{roll}}(\cdot \mid x)}
\left[
\frac{1}{\sum_{i=1}^G |y_i|}
\sum_{i=1}^G \sum_{t=1}^{|y_i|}
\operatorname{sg}\!\left[\min\!\big(r_{i,t}(\theta),\, c\big)\right]
A_{i,t}^{(d)} \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})
\right]
$$

这一配方带来三项直接工程收益：

1. **教师无需挂载沙箱集群**：冻结教师不执行 Rollout，只做纯前向批处理 Prefill 打分。
2. **省去 20 万词表全量 Logits 通信**：3T 规模下传输 `[B, T, V]` 或 Top-K 概率张量的显存与带宽开销很高。消融实验表明，在大 batch、数值对齐与同源强基座下，Top-K logit 匹配或优势归一化的额外收益有限。
3. **超过 97% 的生成 token 转化为有效梯度**：MOPD 不需要任务级环境判分，也不会因组内全对或全错丢失对比信号，无报错轨迹全部进入逐 token 更新。

**工程思考**：单采样 token 监督为何在数学上有效？计算梯度期望 $\mathbb{E}_{y_t \sim \pi_\theta}\big[(\log \pi_E(y_t) - \log \pi_\theta(y_t))\nabla_\theta \log \pi_\theta(y_t)\big]$。由于得分函数期望恒为零（$\mathbb{E}_{y_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y_t)] = \mathbf{0}$），该式正是**反向 KL 散度负梯度** $-\nabla_\theta D_{\mathrm{KL}}(\pi_\theta \| \pi_E)$ 的单样本蒙特卡洛无偏估计。

这里存在一个**隐性前提**：M4 的学生策略与 28 个教师都来自**同一份 SFT 权重**，二者在词表支撑集上高度重叠，单样本估计方差较小。若把该公式直接搬到跨架构异源蒸馏（例如用闭源大模型蒸馏弱基座小模型），支撑集偏离会让单样本反向 KL 迅速发生模式坍塌。异源场景仍需使用 Top-K 匹配或前向 KL。

### 3.2 Muon 在半异步 MOPD 中的动量过冲：为何必须将 $\beta$ 从 0.95 降至 0.80

在 [Muon 优化器原理与分布式设计](#/post/muon-optimizer-theory-and-distributed-design) 中我们讨论过，Muon 用 Newton-Schulz 将活跃奇异值拉齐到 1 附近，在低信噪比 RL 阶段会放大尾部噪声子空间。MiniMax-M4 是目前首个在 3T 规模 FP4 RL 与 MOPD 中明确保留 Muon 并公开定量诊断的报告。

M4 团队追踪教师-学生平均对数概率差 $\Delta_t^{(d)}$ 时发现：沿用预训练默认动量 $\beta = 0.95$，前 20 步会出现剧烈下挫（跌至 $-0.10$ 附近），最终卡在 $-0.060$ 的较差平台。将动量降为 $\beta = 0.80$ 后，早期过冲大幅收敛，稳态平台升至 $-0.048$。继续降至 $\beta = 0.50$ 则不再带来额外收益。

![不同 Muon 动量系数在 MOPD 阶段的教师-学生对数概率差演化曲线（引自技术报告 Figure 18）](./assets/m4-rl-03-muon-beta-mopd.webp)

论文把单步随机梯度拆成三项来定位根因（Eq. 35）：

$$
g_s = \mu_s^{\mathrm{signal}} + \mu_s^{\mathrm{bias}} + \xi_s
$$

其中 $\mu_s^{\mathrm{signal}}$ 是随策略变化的学习信号，$\mu_s^{\mathrm{bias}}$ 是微弱的系统性算子或工程偏置，$\xi_s$ 是零均值采样噪声。因为 Newton-Schulz 把每步更新的谱范数锁定在 1 附近，大动量 $\beta = 0.95$ 会触发两类叠加失效：

1. **压低噪声底噪反放大弱偏置，并拉大随机游走位移**：在缺乏强任务信号的中性层（如部分 Router 或无关专家），$\beta = 0.95$ 把各向同性噪声 $\xi_s$ 平滑得过低。经过谱归一化后，微弱的持久偏置 $\mu_s^{\mathrm{bias}}$ 反而凸显出来，被放大成连贯的参数漂移。同时，高时间自相关性使相邻步骤的随机方向难以抵消。将 $\beta$ 从 0.95 降至 0.80，纯噪声矩阵的 100 步理论位移比值为 $0.466\times$。M4 在全部 64 层 Router 上实测的位移比值为 **$0.464\times$**，与理论高度一致。
2. **半异步分布漂移下的不可逆过冲**：离线 SFT 的数据分布固定，优化器冲过最优点后，下一批样本会立刻给出恢复梯度。在线 MOPD 中，动量惯性叠加半异步滞后一旦把学生推入劣化输出区间，教师只对学生新访问到的劣化前缀打分，缺少把参数拉回正常区间的恢复力。

为何 $\beta = 0.80$ 恰好落在拐点，再降到 $0.50$ 就没有增益？原因在 Muon 的 **Nesterov 前瞻公式**（Eq. 36）。记一阶动量 $m_s = \beta m_{s-1} + (1 - \beta) g_s$，送入正交化的前瞻矩阵为：

$$
u_s = (1 - \beta) g_s + \beta m_s = (1 - \beta^2) g_s + \beta^2 m_{s-1}
$$

当前步梯度 $g_s$ 的线性权重是 $1 - \beta^2$，而非标准动量的 $1 - \beta$。按稳态独立同分布噪声 $\operatorname{Var}(m_{s-1}) = \frac{1-\beta}{1+\beta}\sigma^2$，当前步梯度在 $u_s$ 中的方差能量占比为：

$$
\text{VarShare}_{\mathrm{cur}}(\beta)
= \frac{(1 - \beta^2)^2}{(1 - \beta^2)^2 + \beta^4 \frac{1 - \beta}{1 + \beta}}
$$

把三个实验值代入，并用下方的独立脚本校验零初始化 100 步纯噪声位移：

| Muon 动量 $\beta$ | 当前步线性权重 $1 - \beta^2$ | 当前步方差能量占比 | 100 步零初始化纯噪声位移（及相对 $\beta=0.95$ 比值） | MOPD 稳态 Logprob Gap（实测） |
| :---: | :---: | :---: | :---: | :---: |
| **`0.95`** | `9.75%` | `31.28%` | `50.043`（`1.000×`） | `-0.060`（前 20 步深跌至 `-0.10`） |
| **`0.80`** | `36.00%` | **`74.01%`** | **`23.313`（`0.466×`，实测 64 层 Router 为 `0.464×`）** | **`-0.048`** |
| **`0.50`** | `75.00%` | `96.43%` | `13.035`（`0.260×`） | `-0.048`（无额外平台增益） |

在 $\beta = 0.80$ 时，Nesterov 前瞻已把 74.0% 的方差能量分给当前步梯度，切断了过长惯性带来的过冲与位移累积，同时保留了基础平滑能力。继续降至 $\beta = 0.50$ 接近无动量，无法再抬高稳态上限。

<details>
<summary>展开查看 Muon Nesterov 方差占比与 100 步纯噪声位移校验脚本</summary>

```python title="verify_muon_nesterov_mopd.py"
import numpy as np


def analyze_muon_nesterov(beta: float, steps: int = 100) -> tuple[float, float, float]:
    """计算 Muon Nesterov 前瞻下的当前步权重、方差能量占比与 T 步零初始化纯噪声位移。"""
    linear_w = 1.0 - beta**2
    var_cur = linear_w**2
    var_hist = (beta**4) * (1.0 - beta) / (1.0 + beta)
    var_share = var_cur / (var_cur + var_hist)

    # 精确计算从 m_0 = 0 起步的有限步权重矩阵 W[s, k] (s = 1..steps, k = 1..s)
    # m_s = (1 - beta) * sum_{k=1}^s beta^{s-k} g_k
    # u_s = (1 - beta) g_s + beta m_s = (1 - beta^2) g_s + beta*(1 - beta) sum_{k=1}^{s-1} beta^{s-k} g_k
    W = np.zeros((steps, steps), dtype=np.float64)
    for s in range(steps):
        W[s, s] = 1.0 - beta**2
        for k in range(s):
            W[s, k] = (beta ** (s - k + 1)) * (1.0 - beta)

    # 归一化各步方向 u_s / ||u_s||，高维下相邻步余弦期望近似等于权重向量内积
    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
    U = W / row_norms
    corr = U @ U.T
    rms_disp = float(np.sqrt(np.sum(corr)))
    return linear_w, var_share, rms_disp


if __name__ == "__main__":
    results = {b: analyze_muon_nesterov(b, steps=100) for b in (0.95, 0.80, 0.50)}
    base_disp = results[0.95][2]
    for b, (lw, vs, disp) in results.items():
        print(
            f"beta={b:.2f} | linear_w={lw*100:5.2f}% | var_share={vs*100:5.2f}% "
            f"| 100-step RMS={disp:6.3f} ({disp/base_disp:.3f}x)"
        )
```

</details>

把第 2.2 节的 FP4 死区、第 2.3 节的 AdamW $\varepsilon$ 与本节的 Muon $\beta$ 放在一起，能看清 M4 数值稳定化的全貌。三者分别作用在路由专家、词表输出头与主干二维矩阵，共同根因都是在在线策略反馈回路中照搬了预训练默认超参。

![3T FP4 在线 RL 与 MOPD 的三类底层数值失稳机制与定点修复路径](./assets/m4-rl-04-optimizer-numerics-triad.svg)

### 3.3 分阶段视界扩展（Staged Horizon Expansion）：为何从头训全长既慢又低

M4 的长程领域专家常运行在 192K 甚至 512K 上下文。直觉上，蒸馏应当从头就在全长轨迹上对齐教师。实验结果正好相反：**从第一步起做全长 MOPD，算力耗费超过 2.5 倍，最终分数却依然低于领域专家**。

根因是长链在线蒸馏特有的**上下文漂移（Context Drift）**：

1. 训练初期，学生在前几轮交互就会产生微小动作偏差。
2. 偏差经过环境反馈逐轮放大，轨迹后半段滑出冻结教师熟悉的分布（OOD）。
3. 教师在 OOD 后半段给出的 log-prob 带有**系统性上下文偏置**，而不是零均值随机噪声。
4. 在 token 级平均聚合下，几十万 token 的漂移尾部淹没了前半段干净前缀的梯度，把学生锁死在较低平台。

M4 改用**分阶段视界扩展（Staged Horizon Expansion）**：

- **前缀阶段**：把学生 Rollout 与教师打分同步截断到较短前缀（如 32K）。此时学生状态贴近教师分布，教师打分校准准确。同时避开重尾生成与超长 Prefill，单位 GPU 小时能完成更多次有效更新。
- **按需扩窗**：前缀阶段收敛后，逐域评估是否需要扩展视界。仅在任务依赖尾段验证或收尾动作时，才扩至 64K 或 128K 以上。由于学生已掌握前半段轨迹，延展后的长轨迹仍停留在教师分布附近，极少步数就能补齐尾段行为。

![分阶段视界扩展与从头全长 MOPD 在三项基准上的算力-分数曲线对比（引自技术报告 Figure 19）](./assets/m4-rl-05-staged-horizon-mopd.webp)

数据对比很直观（见上图）。在 DeepSWE v1.1、ProgramBench 和 AutomationBench 上，前缀阶段仅用全长预算的 **10%–15%**，就追平了 **80% 以上** 的差距。扩窗后，学生在不到 **40%** 的全长算力内达到或略微超过单个领域专家的水平。从头全长训练消耗超过 **2.5×** 算力后，在 DeepSWE v1.1 与 ProgramBench 上仍未追平专家线。

### 3.4 专家配比与自适应多阶段工作流

多教师混训存在一层容易被忽略的配比失真：**提示词采样权重不等于实际梯度占比**。环境故障、打分超时、序列截断、样本过滤以及不同领域的轨迹长度差异，都会在 token 级聚合中扭曲各领域的真实贡献。

M4 把 MOPD 编排为自适应多阶段工作流，而非静态配比跑到底：

- 每个阶段启动时，根据四项信号设定入口权重：专家域内提升、专家 OOD 表现、专家 token 效率、学生吸收该专家所需的梯度预算。难吸收的高价值专家多给 token，易迁移的专家控制占比。
- 运行期间持续监控基准分、逐域与逐档位 logprob gap、轨迹留存率与有效训练 token 占比，据此触发换段、调权与扩窗。
- 由于教师仅执行前向打分，外部赛道一旦训出升级版专家，可在相邻阶段直接切入替换，无需重启蒸馏。

---

## 4. MSynth 与 Mill：把防 Reward Hacking 变成自动流水线

大规模 RL 走到中后期，卡住进度的通常不是损失函数，而是**高信噪比可验证任务的供给速度**。如果验证器存在漏洞，增加算力只会把模型训出各种作弊捷径。M4 用 **MSynth** 与 **Mill** 把任务构建和验证器审计做成了无人工瓶颈的自动流水线。

### 4.1 标准化 Harbor 三元组与「1 条主干 + 3 条定向回流」

MSynth 把 Coding、Cowork、Computer Use 与 Cybersecurity 四个领域的任务统一封装为 **Harbor 格式**三元组 `(Query, World, Verifier)`：

- **Query**：自然语言描述的用户目标，不透露实现细节。
- **World**：隔离且可复现的执行环境（容器镜像、工作区快照、多操作系统虚拟桌面或多服务靶场网络）。
- **Verifier**：Rollout 期间对策略严格隐藏的可执行断言、测试套件或细粒度评分标准（Rubric）。

在数据源供给上，MSynth 组合了「1 条宽覆盖主干 + 3 条缺口定向通道」：

| 流水线通道 | 数据来源 | 关键处理与防泄漏手段 | 解决的瓶颈 |
| :--- | :--- | :--- | :--- |
| **标准主干流水线** | 多语言 GitHub 仓库与已合并 PR 数据湖 | 随机化工作区路径防目录过拟合。多沙箱复跑剔除不稳定测试，分离确定性 F2P / M2P / P2P。清理 Git 未来历史并用双容器隔离判分 | 规模化产出基础可运行任务池 |
| **定向通道 1：弱项合成** | 评测暴露的薄弱类别与低频语言生态 | 按任务画像检索数据湖中的多文件重构、性能优化、代码迁移等稀疏 PR | 补齐自然 PR 分布下的长尾能力缺口 |
| **定向通道 2：线上失败模式挖掘** | 脱敏线上轨迹（无容器快照） | 抽象为文本失败种子 → 匹配公有仓库触发条件 → 构造含 trap 的任务 → **目标模型触发校准**（若当前策略复跑不复现该错误则直接丢弃，不人为加难） | 把外部黑盒 Harness 暴露的真实故障转为可验证任务 |
| **定向通道 3：工作区快照回放** | 经合规授权的内部开发反馈快照 | 直接还原初始快照为容器镜像，清洗敏感或泄题产物，重建行为与回归测试 | 保留日志无法还原的本地依赖树与构建环境 |

团队给出了一条明确的经验约束：**不要单独用窄口径定向批次做 RL 训练**。窄批次会引发分布偏移，导致通用编程能力退化。所有通过 Mill 检验的定向任务，必须与标准主干池混合共训。

### 4.2 Mill 四阶段精炼循环：用「信息隔离」同时压低 FN 与 FP

上游自动构建的 Harbor 候选任务仍会残留两类缺陷：规范歧义或过脆断言引发的**假阴性（FN，正确解被误拒）**，以及弱测试、Git 历史残留或篡改测试引发的**假阳性（FP，错误或捷径解混过关）**。

所有候选任务进入 RL 池前，都必须经过 **Mill** 四阶段精炼循环。Mill 固定上游问题陈述（`instruction.md`）和基础镜像（`environment/`）作为锚点，只允许编辑验证器（`tests/`）和证明材料（`traps/`、`alternatives/`）。仅当参考补丁违背规范时，才允许受控修正 `solution/`。

![Mill 四阶段上下文隔离自动精炼循环架构（引自技术报告 Figure 15）](./assets/m4-rl-06-mill-refinement-loop.webp)

Mill 的关键设计不是堆叠多 Agent，而是**在 Author、Solver、Reviewer 之间强制切断信息共享**：

1. **阶段 1 · 需求驱动编写（Author）**：Author 先进入盲写模式，只看问题陈述与基础仓库，拆解显式和隐式需求并写出独立替代解（alternative）。随后再打开原始测试和参考补丁，修改或补齐行为测试、恢复未受影响的回归测试，并为每条关键需求构造单个违规陷阱补丁（single-requirement traps）。
2. **阶段 2 · 机械验证门禁（Mechanical Gate，无 Agent）**：Harbor Oracle 执行四项确定性校验：参考解跑两次均通过（`= 1`）、空操作必失败（`= 0`）、所有陷阱必失败（`= 0`，压低 FP）、所有替代解必通过（`= 1`，压低 FN）。任一项不匹配即退回 Author 现场修复。
3. **阶段 3 · 盲测 Rollout 审计（Solver × N + Reviewer）**：多个对验证器不可见的 Solver 独立解题。独立的 Reviewer 逐条重放审计，且**看不到 traps、alternatives 与 Author 报告**。Reviewer 对照缺陷与作弊清单（含未来 Git 历史、残留构建产物、外网访问、篡改测试脚本等），把每次尝试判为 `correct`、`FN` 或 `FP`。
4. **阶段 4 · 规则状态机路由（Controller，无 Agent）**：规则控制器在有限轮次内给出判定：`clean` 直接入池、`usable` 留作兜底备份并继续重试、`disputed` 带审计记录开新 Author 沙箱重修、`unsolvable` 直接拒收。入池前还会滤除持续无解的任务。

**工程思考**：Mill 化解的是「单 Agent 写测试天然过拟合参考补丁」的结构性偏差。如果 Author 一开始就看参考补丁，测试会绑死内部函数名与实现路径（推高 FN）。如果 Reviewer 能看到 Author 的报告和 trap，Reviewer 会复制 Author 的盲区（推高 FP）。哪怕小团队没有万卡集群，把「先盲写替代解 + 机械门禁验 trap/alternative」搬进自有数据清洗管线，也能直接压缩验证器噪声。

Mill 的边界同样清晰：**机械门禁依赖客观可执行的退出码**。在 Coding、Kernel 与 Cybersecurity 赛道，陷阱和替代解都能自动判分。但到了金融报告、前端设计、开放式办公交付物等依赖 Rubric 和裁判模型（Judge Model）的领域，Reviewer 与策略模型共享同源盲区，自动审计的防作弊上限会明显收窄。

---

## 5. Forge V2.0 与 AFlow：面向 3T / 1M / 万卡规模的 RL 基础设施

2.74T 参数、1M 上下文、40 多种外部 Harness 与 40 多个教师模型并发打分，远超常规同步 RL 框架的承载能力。MiniMax 把原 Forge V1.0 重构为 **Forge V2.0（底层资源调度与训练推理引擎）** 与 **AFlow（零侵入 Agent 执行层）**。

### 5.1 总体拓扑、EPD 解耦与单轮迭代时间轴

Forge V2.0 保留 Rollout 与 Trainer **共址（Colocated）** 在同一加速器池的架构，避免静态拆池的算力闲置。同时，它在 Rollout 内部彻底执行 **EPD（Encode–Prefill–Decode）** 解耦：

- **Encoder Nodes**：独立视觉编码器节点池，在推理与训练间共享。
- **Prefill / Regular Decode Nodes**：支持在线原位热切换 P/D 角色。
- **Fast MegaEngine Nodes**：Decode 层的低延迟快车道，专跑重尾长轨迹。
- **Expert Nodes（仅 OPD）**：由 Expert Scheduler 调度，通过按需权重切换让多个冻结教师时分复用同一批实例。
- **统一存储与热备平面**：Checkpoint Service 统一管理分布式 DRAM/SSD Storage Pool（存放视觉特征、全局前缀 KV Cache、权重与训练状态）与可抢占 Standby Node Pool。

![Forge V2.0 与 AFlow 万卡级后训练基础设施总体架构（引自技术报告 Figure 20）](./assets/m4-rl-07-forge-architecture.webp)

追踪单轮 RL / OPD 迭代时间轴，可以看清各个角色如何无缝衔接：

![单轮 RL 与 OPD 迭代中的节点角色切换与半异步重叠时间轴（引自技术报告 Figure 21）](./assets/m4-rl-08-iteration-timeline.webp)

1. **全量重填开局（Reprefill）**：每轮权重同步使上一轮 KV Cache 全部失效。所有 Rollout 节点先切为 Prefill 角色，全速重填在途轨迹的累计上下文。
2. **稳态生成与快车道分流**：重填结束后，调度器按负载预测动态调整 P/D 比例，并将预测出的长尾轨迹提前导流至 Fast MegaEngine。
3. **半异步训练与尾段排空**：滑动窗口凑满一个训练 batch 后，主节点池立即切入 Trainer 启动更新。纯 RL 保留极少数节点继续运行 Fast MegaEngine 排空长尾。OPD 模式下，全部学生节点切去训练，残余长尾迁移至轻载的 Expert Nodes 上运行 Fast MegaEngine。
4. **权重同步（WS）**：训练步结束后由 Checkpoint Service 广播新权重，全池切回 Prefill 开启下一轮。

### 5.2 预测式调度与半异步快车道：把 RL 当作全局受控系统

传统在线推理采用**被动反应式** P/D 扩缩容：等队列堆起来再切角色。这是开放世界服务的思路，因为系统无法预知外部请求何时到达。

Forge V2.0 利用了 RL Rollout 的结构优势：**RL Rollout 是全局受控系统**。框架控制总并发数，精确掌握每个会话的当前轮次、正在运行的工具与已累积上下文。工具调用一结束，会话要么立刻进入下一轮 Prefill，要么直接退出。

![AFlow 全局会话表、统一轨迹预测器与 Forge RL Scheduler 的预测式协同调度（引自技术报告 Figure 22）](./assets/m4-rl-09-predictive-scheduling.webp)

AFlow 与 Forge 据此协同实现前瞻调度：

- **状态追踪与预测（AFlow）**：Global Session Table 实时记录所有外部 Harness 与沙箱的会话状态。Unified Trajectory Predictor 预测每条工具调用的剩余耗时、返回 token 数，以及后续剩余轮次与生成长度，生产环境每 **5 秒** 上报一次。
- **前瞻成本求解（Forge）**：RL Scheduler 结合在线采集的 Prefill/Decode 性能表、HBM KV 容量上限与 P/D 切换代价，在未来时间窗内求解最优 P/D 配比。短时毛刺由队列吸收，持续波峰则**提前切换角色**。
- **5–10 秒原位 P/D 热切换**：启动阶段在预留虚拟地址空间内提前捕获 Prefill 与 Decode 两套执行图和运行状态。切换时只按需映射当前活跃角色的物理显存，几乎没有权重通信与重分片之外的额外开销，在途请求保留前缀无缝续跑。

相比固定 P/D 配比，预测式调度把有效 Rollout 吞吐提升了 **51%**。相比被动反应式切换，吞吐提升 **13%**。

针对少数极端长尾轨迹，Forge 组合 **Windowed-FIFO + Fast MegaEngine 半异步快车道**：

- **拆出少量快车道为何不拖慢训练**：RL 的全局训练 batch size 由算法约束固定。线性增加训练节点会推高流水线气泡与通信占比，训练吞吐边际收益递减。划出一小片节点在训练期排空长尾，对训练步时的影响微乎其微。
- **Fast MegaEngine 内核设计（技术报告 §3.3.5）**：面向小 batch 低延迟解码，采用 8 路张量并行。每层由两个持久化巨核（Attention 侧 + MoE 侧）构成，68 层共 136 个核通过早期依赖启动串联，不调集合通信库也不与主机同步。TP All-Reduce 拆成 Reduce-Scatter + All-Gather，靠向对端映射显存写入 16 字节带 epoch 标记的记录完成。同时**专派 Rank 0 运行 MSA2 的 2 层前瞻 Indexer**，在第 $n$ 层内提前选出第 $n+1$ 层的 top-128 块 ID 并推给计算卡预取 KV。
- **量化收益**：配合 DSpark 投机解码（接受长度 5），Fast MegaEngine 单请求解码超过 **835 tok/s**，32 并发总吞吐达 **4,550 tok/s**。在长程 Agent 生产负载上，长尾轨迹推理耗时减少约 **60%**，端到端 Rollout 提速 **1.2×–1.3×**。在不损失吞吐的前提下，**P90 staleness 降低 37%，P99 staleness 降低 68%**。

### 5.3 Checkpoint Service 与 Delta-Based 专家热切换

单次 MOPD 实验可能并发运行 40 个以上领域专家。由于各领域流量高度倾斜，为每个专家独占实例会造成大面积闲置。但要时分复用共享实例，3T 模型每次从共享文件系统重读权重需要 100 秒以上，I/O 停顿会直接抵消复用收益。

Forge 通过 **Checkpoint Service** 将「多级存储管理（共享文件系统 / 主机 DRAM / 加速器 HBM）」与「跨框架权重转换与重分片」合入统一平面，支撑两项核心能力：

1. **Delta-Based 专家热切换**：所有领域专家都微调自同一份基础 SFT 权重，两两之间的权重差值高度稀疏。系统预计算并压缩权重增量（Delta）常驻分布式内存池，压缩后仅占完整 Checkpoint 体积的 **1%–10%**。切换时目标实例通过 RDMA 拉取压缩 Delta 并在加速器片上直接解压叠加，把 3T 模型的专家切换耗时压到 **10 秒以内**。
2. **双模式专家调度（Normal vs. Blocking）**：常态下，Expert Scheduler 仅在候选专家队列深度大幅超过当前常驻专家时才触发切换，摊薄切换成本。当 Windowed-FIFO 队头某条未打分轨迹阻塞下一训练 batch 时，调度器立即切入**阻塞模式（Blocking Mode）**，抢占实例加载阻塞队头的专家，优先疏通训练窗口。

![MOPD 中常规最大队列调度与 Windowed-FIFO 阻塞抢占式专家热切换机制（引自技术报告 Figure 24）](./assets/m4-rl-10-delta-expert-hotswap.webp)

### 5.4 比特级训推对齐与四大双向协同优化

#### 路线对照：比特级训推对齐（系统优先）vs. 梯度纠偏（算法优先）

Forge V2.0 将「训练前向与 Rollout 前向逐比特一致」设为日常生产默认配置，实现分两步：

1. **强制 Batch Invariance**：消除 batch size、分块和并行切分引发的归约顺序差异，例如采用 `split-k=1` GEMM 与固定归约树的 TP All-Reduce。
2. **逐模块对齐并坚持「保推理优先」**：Rollout 占据 RL 端到端壁钟主体。对 MoE 这类推理重算子，保留推理侧 `MegaMoE` 内核，由训练侧直接调用。对 `RMSNorm` 这类推理耗时占比很低的轻量算子，让推理侧镜像训练实现，并用定制融合胶水核摊薄布局转换开销。

即使同时开启 Fast MegaEngine 与 Tree-MSA，这套生产级比特对齐仍保持了高吞吐：

| 阶段 | 对齐后 / 未对齐 效率比 | 工程含义 |
| :--- | :---: | :--- |
| **训练（Training）** | `87.50%` | 承担主要让步（调用推理侧算子与确定性归约） |
| **推理（Rollout）** | `97.25%` | 几乎无损，保护占壁钟主体的生成阶段 |
| **端到端（End-to-End）** | **`95.64%`** | 用 4.36% 端到端吞吐代价，换取零 TIM 数值漂移 |

将这条路线与本站此前拆解的 [SIS](#/post/selective-importance-sampling-off-policy-rl) 和 [Score Centering](#/post/score-centering-off-policy-rl-gradient) 对比，可以看出社区治理 Off-Policy Gap 的两条工程路径：

![训推失配与异步 Off-Policy 的两条治理路线对照：Forge V2.0 系统优先消除 vs. verl 算法优先兜底](./assets/m4-rl-11-offpolicy-alignment-comparison.svg)

**工程判断**：比特对齐并非所有团队的最优解。Forge V2.0 把端到端损耗压到 4.36%，前提是 MiniMax 自主掌控 M4 架构、自研推理内核与训练栈。如果团队运行基于开源 vLLM / SGLang + verl 的多模型实验平台，模型与引擎版本频繁变动，维护全算子比特一致的人力开销很高。更务实的方案是：**先对齐漂移最大、改造成本最低的两处（MoE Router / Indexer top-k 逻辑与量化布局），残余微小数值差与异步滞后交给 Score Centering 或 SIS 在损失侧兜底**。

#### 四大双向训推协同优化

除数值对齐外，Forge V2.0 围绕「训练消费刚刚产出的 Rollout 轨迹」的双向联动，把推理期结构化元数据直接送入训练，再把训练侧更新的状态回馈给下一轮推理：

**1. Tree-MSA：前缀共享树训练与主路径优先打包**

多轮 Agent 发生上下文压缩、历史重写或子 Agent 调用时，同一轨迹的多次调用共享很长的前缀。把每次调用展开成独立线性样本，会反复重算共享前缀。

Tree-MSA 沿 MSA2 的 16-token KV 块边界把同轨迹调用合并为一棵前缀树，用树注意力掩码限制每个分支只访问自身祖先路径。前向后再按位置映射还原计算各调用损失，与独立样本训练保持严格数学等价。

当整棵前缀树超过单行最大容量 $M$ 时，Tree-MSA 采用**主路径优先（Main-Path-First / Heavy-Path-First）打包**：优先把最长的演进主干及其深层分叉放进主行，仅把靠近根节点的浅层短分支切到次行。相比按到达顺序打包，这大幅减少了跨行深层前缀复制，并在次行留出连续空闲空间。底层的 MSA2 Indexer 同步受树掩码约束，Context Parallelism 按每个查询的实际可见祖先面积而非物理下标重平衡各卡计算量。在 AutomationBench 上，Tree-MSA 保持奖励曲线完全重合，后期单步训练加速达 **1.77×**。

![Tree-MSA 前缀共享树训练与主路径优先容量感知打包机制（引自技术报告 Figure 25）](./assets/m4-rl-12-tree-msa-packing.webp)

**2. Rollout-Driven EPLB：用刚采样的路由轨迹精准平衡训推双方**

预训练的专家负载均衡（EPLB）只能用历史步统计外推未来负载。而在 RL 中，第 $n-1$ 步 Rollout 记录的逐 token 专家路由统计，就是即将执行的第 $n-1$ 步训练 batch 的**精确负载**，也是第 $n$ 步 Rollout 热点专家的强先验。

Forge 据此实现三层联动负载均衡：

- **训练侧跨节点 Expert Shuffle（每 mini-batch）**：训练开始前，按 Rollout 路由计数把过载节点的热点专家与冷专家跨节点对调，参数与优化器状态同步迁移，步内保持固定。
- **训练侧节点内 Expert Duplication（逐层临时缓冲）**：遇到单层局部热点时，通过节点内高带宽互联把热点专家权重流式复制到同节点对等卡的**每层复用临时缓冲区**。该缓冲区用完立即交由下一层复用，不增加常驻参数或优化器显存。
- **推理侧 Rollout EPLB（每步常驻副本）**：推理侧无优化器状态负担，在权重同步进入第 $n$ 步时直接按第 $n-1$ 步路由统计重排跨节点专家与冗余副本。

相比无 EPLB 基线，三层联动将训练效率提高约 **15%**，Decode 吞吐提高 **18%**，小 EP 下 Prefill 吞吐提高 **6%**。

![Rollout 路由统计驱动的跨节点 Expert Shuffle、节点内临时复制与推理侧常驻副本三层联动（引自技术报告 Figure 26）](./assets/m4-rl-13-rollout-driven-eplb.webp)

**3. DSpark 在线协同训练与 Rollout Anchor Replay（RAR）**

M4 用 5 层稠密 [DSpark](#/post/dspark-block-diffusion-vs-mtp-speculative-decoding) 草稿模型加速 Rollout 投机解码，且草稿损失梯度不反传至主干。如果 RL 期间冻结 DSpark，主策略漂移会让 Coding RL 的期望接受长度（EAL，含 bonus token）从前 10 步均值 **4.42** 跌至末 10 步均值 **4.23**（下降约 0.2）。

团队最初直接开启每步联合训练并同步 DSpark，结果 EAL 曲线几乎与冻结基线重合。排查数据分布后找到原因：**投机草稿最常在主策略高熵位置被拒绝，而每次拒绝位置又立刻成为下一块草稿的起始锚点（anchor）**。真实 Rollout 锚点高度偏向高熵难位置，而非沿序列均匀分布。均匀采样锚点训练，把大部分监督预算浪费在原本就高接受率的低熵位置上。

团队由此提出 **Rollout Anchor Replay（RAR）**：Rollout 期记录真实投机锚点位置，训练期只在这些真实锚点位置上采样监督。在相同锚点预算下，开启 RAR 后 EAL 全程稳定在 **4.4–4.6**，止住了投机效率衰减。

![Coding RL 期间冻结草稿模型、无 RAR 联合训练与开启 RAR 联合训练的 DSpark 期望接受长度对比（引自技术报告 Figure 27）](./assets/m4-rl-14-dspark-rar.webp)

**4. Shared Vision Encoder：消除多模态 RL 的视觉重复计算**

当 ViT 与投影层在 RL 期间冻结且图像预处理满足比特对齐时，Rollout 与训练算出的视觉特征完全相同。Forge 将视觉编码器拆成共享节点池：Rollout 算出的 ViT Embeddings 写入全局 Storage Pool，同时供多轮 Prefill 与 Trainer 复用。发生缓存未命中时，Trainer 把共享编码器池当作 Pipeline Stage 0 之前的远程流水级，按 micro-batch 异步编码并通过 RDMA 流式推入。这一设计把原始图像张量与 ViT 激活移出训练卡 HBM，消除异构视觉计算对语言模型流水线并行的平衡破坏，在多模态 RL 上提升端到端吞吐平均 **4.6%**（高视觉负载场景达 5%–10%）。

### 5.5 分级在线容错与 AFlow 零侵入接入

万卡 RL 的容错难度高于预训练。策略权重每步都在变，无法同步落盘。长程 Agent 轨迹已在沙箱里跑了几十分钟，单进程崩溃不能导致整批作废。Forge 按「压低丢失进度、压低恢复代价、不养闲置热备卡」原则搭建了四道机制：

1. **每轮异步快照**：训练步结束即异步持久化模型与优化器状态，与权重同步和 Rollout 并行执行，丢失进度封顶在 **1 轮** 以内。落盘完成后立即释放主机内存副本，动态挂载给 Rollout 充当 **L3 KV Cache 池**。
2. **HBM 常驻句柄热恢复（约 7 秒原地拉起）**：每次权重同步后，推理引擎将物理 HBM 权重句柄按引用交给本地轻量守护进程（不拷贝数据）。推理进程崩溃重启后直接认领原句柄，**约 7 秒**即可恢复服务。跨节点重建则从 Checkpoint Service 内存平面拉取，含故障检测在内端到端低于 1 分钟。故障切换期间沙箱不断连，在途请求保留已生成前缀无缝迁移。
3. **分级故障分发**：底层硬件健康探针区分瞬态软件崩溃与整机硬件故障（如不可纠正 ECC 或网卡损坏）。瞬态故障就地快启，硬件故障隔离坏机并在线换入热备节点，不重启整个任务。
4. **可抢占热备节点池**：常态下热备节点作为低优先级 Rollout Worker 参与生成，并把自身 DRAM/SSD 并入全局存储池。当高优任务抢占或某 RL 任务节点故障时，热备节点安全迁出在途请求，秒级拉取实时状态接管，做到在线高可用且零闲置热备。

在任务编排侧，**AFlow** 通过兼容 OpenAI / Anthropic 协议的推理网关（Inference Gateway），把 Claude Code、Codex、OpenCode、MiniMax Code 等 40 多种外部黑盒 Harness-任务组合与数百万沙箱**零代码修改**接入训练。网关透明注入采样预算与轨迹 ID，并将黑盒 Harness 发出的混合请求拆分为主对话轮、上下文压缩和辅助摘要，对辅助调用屏蔽策略梯度更新，保证训练与真实部署协议完全一致。

---

## 6. 工程复盘与迁移判断：什么值得直接复用，什么有规模门槛

### 6.1 实测结果检验：开源领先与坦诚短板

结合技术报告 §6.5 的评测数据与 §7 的局限说明，可以客观评估 M4 后训练体系的真实水平与边界：

- **开源第一梯队表现**：在 30 项基准中，MiniMax-M4 在 27 项拿到开源权重最高分，覆盖 Agentic Coding（FrontierCode-AA 2.0 `33.0`、SWE-Marathon v1.2 `44.0`、ProgramBench `40.0`）、Research & Systems Engineering（FrontierCS 2 `46.6`、Posttrain Bench v1.2 `38.2`、RSI-Infra Bench `22.5`）、桌面代理（OSWorld v2.1 `80.0`）、电路工程（Razavi-Bench `94.3`）以及全部 7 项金融基准（Finance Agent v2 `66.7`、Frontier Finance `64.1`、YC-Bench `USD 2.9M`）。
- **与顶级闭源模型的差距仍在**：在长程复杂软件工程上，M4 仍明显落后于头部闭源模型，例如 SWE-Marathon v1.2（`44.0` vs Claude Fable 5.2 `73.3`）、Frontier SWE-v2（`38.8` vs `69.9`）、FrontierCode-AA 2.0（`33.0` vs `48.8`）。
- **作者自述的四处后训练短板**：推理档位与实际任务难度的匹配仍不够准（如金融任务 5.7× token 仅换 +7.4 分）。专家级任务对细粒度约束的执行可靠性不足。产出交付物与模型自我陈述之间存在不一致。模型在复杂环境中主动制定探索目标的能力仍需加强。

### 6.2 不同集群规模的技术栈迁移矩阵

学习大厂技术报告时，最需要区分「通用算法与数据规律」和「万卡 / 3T 参数强绑定优化」。按工程投入产出比分层，M4 后训练体系的技术可分为三个梯队：

| 迁移梯队 | 技术模块 | 核心收益与原因 | 推荐落地的集群与团队规模 |
| :--- | :--- | :--- | :--- |
| **第一梯队：立即可复用**（改动小，收益直接） | **1. 思考长度 + 轮次联合惩罚 + 子组低分位基线 + $C_{\max}$ 保序** | 封死「短思多轮」作弊，避开重尾惩罚饱和，省约 20% token 且抬升帕累托前沿 | 任意规模多轮 Agent RL（8 卡起） |
| | **2. AdamW $\varepsilon \approx 10^{-7}$ 噪声门 + Muon $\beta = 0.80$** | 压制未采样词表残差放大与归一化动量过冲，几乎零工程成本 | 任意采用 AdamW/Muon 的在线 RL 与 OPD |
| | **3. MOPD 分阶段视界扩展（短前缀 → 按需扩窗）** | 规避早期 OOD 尾段偏置，省 60% 以上算力且上限高于全长直训 | 任意长上下文在线蒸馏（OPD/MOPD） |
| | **4. Rollout Anchor Replay（RAR）** | 仅改锚点采样分布，止住投机草稿模型在 RL 中的接受长度衰减 | 所有开启投机解码的在线 RL 流水线 |
| | **5. Mill 上下文隔离思路（先盲写替代解 + 机械门禁验 trap）** | 大幅压低合成测试套件的 FN/FP，防止验证器污染训练 | 所有构建 Coding / Tool-Use 验证集的团队 |
| | **6. AFlow 式 API 网关解耦黑盒 Harness** | 零侵入兼容多套外部 Agent，隔离压缩/摘要等辅助请求 | 所有多 Harness Agent RL 团队 |
| **第二梯队：按需引入**（中等工程量，出现瓶颈再上） | **7. Tree-MSA 主路径优先前缀树打包** | 上下文压缩与多分支交互频繁时，训练步提速可达 1.7× 以上 | 百卡级长上下文多轮 Agent RL |
| | **8. Rollout-Driven EPLB** | 复用刚生成的路由轨迹指导训练与下一轮 Rollout，综合提效 15%–18% | 百卡以上大 MoE 模型 RL |
| | **9. 半比特对齐（先对齐 Router/Indexer/量化布局 + 算法侧 SC/SIS 兜底）** | 规避全栈重写内核的高维护成本，同时压住主要 TIM 漂移源 | 基于 verl + vLLM/SGLang 的中大型团队 |
| **第三梯队：强规模绑定**（万卡与多专家才具正 ROI，中小规模慎盲抄） | **10. 虚拟地址预捕获的 5–10 秒预测式 P/D 热切换** | 依赖大节点池拆 P/D 并摊薄切换代价，且需训练准确轨迹预测器 | 千卡至万卡级多轮 RL 集群 |
| | **11. Checkpoint Service + 40 教师 Delta RDMA 热切换** | 仅当并发教师数远超可用打分实例数且单模型达万亿级时才有必要 | 万亿参数多专家 MOPD 集群 |
| | **12. 定制持久化巨核 Fast MegaEngine + 专卡 Indexer** | 强绑定单一模型架构（MSA2 2 层前瞻），底层内核维护成本极高 | 拥有专职底层内核团队的旗舰自研模型 |

### 6.3 值得继续追问的四个开放问题

拆完整个体系后，有四个报告尚未给出完整答案、却直接决定后续路线的问题值得持续跟踪：

1. **MOPD 能否自然涌现跨专家组合能力？** 单领域专家在各自垂直赛道表现突出，但 MOPD 阶段每条轨迹只由单个对应领域专家打分。当真实任务需要同时串起「桌面 GUI 操作 + 底层 C++ 调试 + 财务口径核对」时，MOPD 收口后的统一模型到底靠共享基座自然泛化，还是必须补一轮「多领域复合任务混合 RL」来打通跨技能衔接？
2. **跨异构硬件维护全链路比特一致的长期摩擦有多大？** M4 强调在国产加速器（如 Ascend 950DT）与 NVIDIA 集群之间混合训练和部署。每次通信库、矩阵乘分块策略或注意力内核升级，比特对齐都要全链路回归。算法侧去偏路线（Score Centering、SIS）虽牺牲部分样本效率，但在异构算力和快速架构试错期更有弹性。两类方案的长期总拥有成本（TCO）拐点在哪里，仍需更多实测数据。
3. **非客观领域的验证器自举上限怎么破？** MSynth + Mill 在 Coding 与 Cybersecurity 效果扎实，因为单需求陷阱和替代解都能靠确定性测试校验。但在开放式研究、前端审美和金融尽调中，Verifier 高度依赖 Rubric 与 Judge Model。当策略模型追平甚至超过 Judge/Reviewer 时，如何避免同源模型互相放水引发 FP 隐性回升，是下一阶段数据合成的核心难题。
4. **FP4 在线 RL 推进到更长步数后是否需要动态精度退火？** M4 用高精度主权重初始化与同步期随机舍入解决了早期亚网格停滞。但随着 RL 算力继续向 Figure 2 右侧的未探索区间扩展，梯度信噪比进一步降低、步长继续收敛时，4-bit 量化网格噪声是否会成为最终精度的硬下界，还是要在末期切回 FP8/BF16 做短程精调，报告目前没有给出消融结果。

---

## 参考文献

1. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)**. arXiv:2612.11484 / [GitHub Technical Report](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf), 2026. — 本文主要拆解对象，涵盖第六章 MSynth/Mill、28 领域专家 RL、MOPD、Forge 与评测结果，以及第二/三/五章的 MSA2、Muon、QAT、DSpark 与 Fast MegaEngine 底层背景。
2. MiniMax AI. **[Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)**. Hugging Face Blog / MiniMax Blog, 2026-12-04. — 补充披露比特级训推对齐效率表（95.64% 端到端）、AdamW $\varepsilon = 10^{-7}$ 实测取值、Fast MegaEngine 吞吐指标与 AFlow 生产规模。
3. MiniMax. **[MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)**. arXiv:2506.13585, 2025. — CISPO 裁剪重要性采样目标函数的原始出处。
4. Aili Chen, Aonian Li, Baichuan Zhou, et al. **[The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence](https://arxiv.org/abs/2605.26494)**. arXiv:2605.26494, 2026. — Forge V1.0 原生 Agent RL 框架与前缀树合并思想的前代基线。
5. Wenhan Ma, Jianyu Wei, Liang Zhao, et al. **[MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406)**. arXiv:2606.30406, 2026. — 多教师在线策略蒸馏合并领域专家的核心方法文献。
6. Jiaqi Wang, Wenhao Zhang, Weijie Shi, Yaliang Li, and James Cheng. **[TCOD: Exploring Temporal Curriculum in On-Policy Distillation for Multi-Turn Autonomous Agents](https://arxiv.org/abs/2604.24005)**. arXiv:2604.24005, 2026. — 多轮自主 Agent 在线蒸馏中时间/视界课程（分阶段视界扩展）的相关研究。
7. Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, et al. **[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)**. ICLR, 2024. — 在线策略蒸馏（GKD / OPD）克服暴露偏差的基础论文。
8. DeepSeek-AI. **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)**. arXiv:2609.19969, 2026. — M4 多档推理预算指数惩罚与 DSpark 梯度隔离设计直接参考的技术报告。
9. Xin Cheng, Xingkai Yu, Chenze Shao, et al. **[DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147)**. arXiv:2607.05147, 2026. — M4 用于加速长尾 Rollout 解码并结合 RAR 在线协同训练的 5 层稠密草稿模型。
10. Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. **[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)**. arXiv:2502.16982, 2025. — Muon 在大规模 LLM 中按 $0.2\sqrt{\max(m, n)}$ 匹配更新 RMS 缩放的工程基础。
11. Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. **[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)**. arXiv:2402.03300, 2024. — 组内相对优势估计（GRPO）的原始出处。
12. Harbor Framework Team. **[Harbor: A Framework for Evaluating and Optimizing Agents and Models in Container Environments](https://github.com/harbor-framework/harbor)**. GitHub, 2026. — MSynth 与 Mill 统一采用的 `(Query, World, Verifier)` 容器化 Agent 任务标准格式。
