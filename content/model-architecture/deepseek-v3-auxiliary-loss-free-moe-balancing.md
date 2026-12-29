---
title: "DeepSeek-V3 Auxiliary-Loss-Free 负载均衡：动态偏置更新与 Megatron-LM 实现"
subtitle: "传统辅助损失梯度干扰、动态偏置选路解耦、分布式步长同步、Node-Limited 路由与 Megatron-LM 实现"
date: "2026-12-18"
updated: "2026-12-29"
category: "model-architecture"
keywords: ["MoE", "负载均衡", "DeepSeek-V3", "Auxiliary-Loss-Free", "Megatron"]
summary: "传统 MoE 辅助损失会向路由器注入干扰梯度。本文结合 arXiv:2408.15664、DeepSeek-V3 技术报告与 Megatron-LM 主干源码，说明动态偏置选路解耦、全局步长更新、Node-Limited 路由机制，以及近千专家规模下的收敛边界。"
featured: false
---

大规模混合专家（MoE）模型把前馈网络拆成数十乃至数百个稀疏专家，每个 token 仅激活其中少数专家。路由器的分配结果同时影响训练吞吐与模型质量。一旦 token 集中到少数专家，未受训专家会浪费参数容量，专家并行（EP）中的过载卡也会拖慢每一步的同步耗时。

传统 MoE 通常在语言建模损失之外叠加辅助负载均衡损失，通过反向传播推动路由器均匀分配。这种做法会向路由器参数注入与主任务目标无关甚至冲突的梯度。训练者因此不得不在负载均衡与模型精度之间反复取舍。

为了解决这一矛盾，Wang 等人在 *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*（arXiv:2408.15664）中提出无辅助损失负载均衡策略。DeepSeek 团队随后在 *DeepSeek-V3 Technical Report*（arXiv:2412.19437）的 671B MoE 预训练中验证了该方案。下文结合这两篇论文与 `NVIDIA/Megatron-LM` 主干提交 `9271659`（2026-12-17）的源码，依次说明问题成因、双路径解耦、闭环同步更新、Megatron-Core 实现与近千专家下的收敛边界。

## 1. 路由坍缩与传统辅助损失的梯度干扰

### 1.1 负载失衡引发的两类瓶颈

标准稀疏 MoE 层先对每个输入 token $\mathbf{u}_t \in \mathbb{R}^{d}$ 计算专家亲和度，再选出得分最高的 $K$ 个路由专家执行前馈计算。若路由器缺少均衡约束，正反馈会迅速放大初始偏差。前期拿到更多 token 的专家获得更充分的梯度更新，表示质量提升更快，随后吸引更多 token 路由过来。

这种负载倾斜带来两类直接代价。

第一类代价是路由坍缩，即 Routing Collapse。大量 token 涌入少数热门专家，冷门专家长期收不到足够样本，模型有效容量退化为更小的子网络。

第二类代价是分布式长尾等待。在 EP 架构下，不同 GPU 持有互不重叠的专家子集，`All-to-All` Dispatch、Grouped GEMM 与 Combine 都存在同步栅栏。在不丢弃 token 的 dropless 训练模式下，没有容量因子截断溢出，整层的通信与计算耗时完全由负载最重的单张 GPU 决定。

为了量化单层负载均衡程度，arXiv:2408.15664 定义了最大违规度 $\mathrm{MaxVio}$（Maximal Violation）：

$$
\mathrm{MaxVio} = \frac{\max_{i} c_i - \bar{c}}{\bar{c}}
$$

这里 $c_i$ 表示第 $i$ 个专家实际收到的 token 数，$\bar{c} = \frac{1}{N} \sum_{i=1}^{N} c_i$ 表示完全均匀分配时的期望负载。$\mathrm{MaxVio}$ 越接近 $0$，各专家负载越均衡。在全量验证集上统计得到 $\mathrm{MaxVio}_{\mathrm{global}}$，在单个训练批次内统计得到 $\mathrm{MaxVio}_{\mathrm{batch}}$。

### 1.2 传统辅助损失的梯度项与权衡

Switch Transformer（arXiv:2101.03961）与 GShard 沿用的经典辅助负载均衡损失为：

$$
\mathcal{L}_{\mathrm{aux}} = \alpha N \sum_{i=1}^{N} f_i P_i
$$

这里 $N$ 为路由专家总数，$\alpha$ 为损失权重系数。设批次包含 $T$ 个 token，每 token 激活 $K$ 个专家，路由器线性层输出 logits 为 $\mathbf{z}_t \in \mathbb{R}^{N}$，经 Softmax 归一化后的路由概率为 $p_{i,t} = \mathrm{Softmax}_i(\mathbf{z}_t)$：

$$
f_i = \frac{1}{KT} \sum_{t=1}^{T} \mathbf{1}\!\left(\text{token } t \text{ selects expert } i\right), \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} p_{i,t}
$$

arXiv:2408.15664 与 DeepSeek-V3 论文将系数 $N$ 吸收进 $f_i$，写作 $f_i = \frac{N}{KT}\sum_{t=1}^{T}\mathbf{1}(\cdot)$ 与 $\mathcal{L}_{\mathrm{Balance}} = \alpha \sum_{i=1}^{N} f_i P_i$。两种写法数学完全等价。

由于指示函数 $\mathbf{1}(\cdot)$ 不可微，反向传播把 $f_i$ 视为常数，梯度仅经过 $P_i$ 传回路由器 logits $z_{j,t}$：

$$
\frac{\partial \mathcal{L}_{\mathrm{aux}}}{\partial z_{j,t}} = \frac{\alpha N}{T} \sum_{i=1}^{N} f_i \frac{\partial p_{i,t}}{\partial z_{j,t}} = \frac{\alpha N}{T} \, p_{j,t}\!\left(f_j - \sum_{i=1}^{N} p_{i,t} f_i\right)
$$

上式直接说明了辅助损失为何损害模型精度。路由器参数收到的总梯度是 $\frac{\partial \mathcal{L}_{\mathrm{LM}}}{\partial z_{j,t}} + \frac{\partial \mathcal{L}_{\mathrm{aux}}}{\partial z_{j,t}}$。只要专家 $j$ 的当前负载比例 $f_j$ 高于概率加权均值 $\sum_i p_{i,t} f_i$，辅助损失梯度就会对批次内的**每一个 token** 施加负向推力。它强行压低该专家的 logit，哪怕某个 token 在语义上最匹配该专家。

因此，设置系数 $\alpha$ 会面临两难权衡。$\alpha$ 偏大时，均衡约束压过语言建模梯度，路由决策偏离语义最优，验证集困惑度上升。$\alpha$ 偏小时，均衡推力无法抑制正反馈，训练中会出现路由坍缩并导致 $\mathrm{MaxVio}$ 飙升。

另一类无辅助损失方案是 Expert Choice（arXiv:2202.09368），改为由每个专家在序列或块内反向挑选固定数量的 Top-$C$ token。该方案能保证严格负载均衡，却破坏了自回归语言模型的因果约束：前序 token 能否入选某个专家，取决于同一序列内后续 token 的打分。arXiv:2408.15664 附录 D 证明，稀疏比为 $R = K/N$ 的单层 Expert Choice 每 token 理论信息泄露下界超过 $K \log_2 \frac{1-R}{R}$ bit。在 9 层、16 选 2 的配置下，每 token 泄露超过 50 bit，导致训练损失虚低并损害泛化能力。

| 负载均衡方案 | 专家负载均衡度 | 是否引入路由器干扰梯度 | 是否存在未来 token 泄露 |
| :--- | :---: | :---: | :---: |
| 强辅助损失（大 $\alpha$） | 均衡 | 强干扰 | 无 |
| 弱辅助损失（小 $\alpha$） | 失衡 | 弱干扰 | 无 |
| Expert Choice（专家选 token） | 严格均衡 | 无 | 存在泄露 |
| Auxiliary-Loss-Free（动态偏置） | 均衡 | 无 | 无 |

## 2. 路由选择与输出加权的双路径解耦

### 2.1 动态偏置只参与选路，不参与输出加权

DeepSeek-V3 在包含细粒度路由专家与共享专家的 DeepSeekMoE 架构上落地 Auxiliary-Loss-Free 策略。该策略把「选哪些专家」与「给选中专家分配多大权重」拆成两条独立路径。

设第 $t$ 个 token 的 MoE 层输入为 $\mathbf{u}_t \in \mathbb{R}^{d}$，层内包含 $N_s$ 个共享专家与 $N_r$ 个路由专家，第 $i$ 个路由专家的门控质心向量为 $\mathbf{e}_i \in \mathbb{R}^{d}$。DeepSeek-V3 在 arXiv:2412.19437 式 12–16 中定义的前向计算如下：

$$
s_{i,t} = \mathrm{Sigmoid}\!\left(\mathbf{u}_t^{\top}\mathbf{e}_i\right)
$$

$$
g'_{i,t} = \begin{cases}
s_{i,t}, & s_{i,t} + b_i \in \mathrm{Topk}\!\left(\{s_{j,t} + b_j \mid 1 \le j \le N_r\},\, K_r\right) \\
0, & \text{otherwise}
\end{cases}
$$

$$
g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}, \qquad \mathbf{h}'_t = \mathbf{u}_t + \sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(\mathbf{u}_t) + \sum_{i=1}^{N_r} g_{i,t}\,\mathrm{FFN}^{(r)}_i(\mathbf{u}_t)
$$

工程实现还会将归一化后的路由权重 $g_{i,t}$ 乘以常数缩放因子 `routed_scaling_factor`，DeepSeek-V3 将其设为 $2.5$，用于平衡路由分支与共享专家分支的输出幅值。

上述公式依赖两项约束来实现不伤精度的负载均衡。

第一项约束是偏置 $b_i$ 仅进入 `TopK` 索引选择，不混入加权系数 $g_{i,t}$。路由器用 $s_{i,t} + b_i$ 选出 $K_r$ 个专家索引后，随即回到未加偏置的原始 $s_{i,t}$ 张量中取出对应分数再做归一化。专家偏置仅调节候选专家跨过 Top-$K_r$ 门槛的难易程度，不改变选中专家对残差流的加权贡献。

第二项约束是偏置 $b_i$ 脱离反向计算图。$b_i$ 不作为可微参数接受梯度更新。路由器质心 $\mathbf{e}_i$ 收到的梯度只来自主任务语言建模损失，以及第 3.3 节系数极小的单序列辅助项。

> [!WARNING] 实现核对：偏置加在 Sigmoid 分数上，而非线性层 logits 上
> 不少二次解读会把选路公式误写为 `logits + expert_bias`。对照 arXiv:2408.15664 式 3、arXiv:2412.19437 式 16 以及 `NVIDIA/Megatron-LM` 的 `topk_routing_with_score_function` 源码，标准做法是先算 `scores = sigmoid(logits.float())`，再在 $(0, 1)$ 区间内计算 `scores_for_routing = scores + expert_bias`。因为 $s_{i,t} \in (0, 1)$ 尺度固定，统一步长 $\gamma = 0.001$ 在各层才有一致的更新幅度。若直接加在无界 logits 上，不同层的 logit 方差差异会让固定步长难以适配。

下图对比了传统辅助损失向路由器注入干扰梯度的路径，以及 Auxiliary-Loss-Free 将选路与加权解耦后的双路径结构：

![传统辅助损失梯度干扰路径与 Auxiliary-Loss-Free 路由选择和加权解耦对比](./assets/aux-loss-free-routing-decoupling.svg)

### 2.2 改用 Sigmoid 门控并后置局部归一化

DeepSeek-V2 仍采用 Softmax 门控。arXiv:2408.15664 与 DeepSeek-V3 将门控函数改为 Sigmoid，并在选出 Top-$K_r$ 之后对入选分数做局部归一化。这项改动与动态偏置直接配合，带来三点效果。

第一，Sigmoid 解除全专家之间的零和竞争。Softmax 在全部 $N_r$ 个专家上做指数归一化。单个专家的 logit 升高会同步压低其余所有专家的得分，强化头部集中。Sigmoid 把每个专家独立映射到 $(0, 1)$，单专家得分变化不会压低其他专家分数。

第二，独立打分降低偏置调节的耦合敏感度。arXiv:2408.15664 附录 C 显示，在 Softmax 门控下，任意两个专家的分数差值都受其余专家牵连。实验因此改用线性步长 $b_i + \gamma e_i$ 才稳住负载，且同等均衡水平下 Softmax 基线的验证集困惑度高于 Sigmoid 基线。

第三，后置局部归一化稳住输出尺度。只在选出的 $K_r$ 个专家上计算 $g_{i,t} = g'_{i,t} / \sum_j g'_{j,t}$，既保留了选路阶段的独立打分，又让路由分支权重和保持为 $1$，再乘以 `routed_scaling_factor`。这避免了激活幅值随专家打分均值漂移。

下表汇总 arXiv:2408.15664 的 1B / 3B 消融与 arXiv:2412.19437 §4.5.2 的 15.7B / 228.7B 消融，展示去除辅助损失梯度干扰后的精度与均衡收益：

| 模型规模与训练量 | 对比方案 | 验证集指标（越低越好） | 负载均衡或下游基准表现 |
| :--- | :--- | :---: | :--- |
| 1B MoE（64 选 6，100B tokens，arXiv:2408.15664） | Aux-Loss（$\alpha=10^{-3}$） | PPL `9.56` | $\mathrm{MaxVio}_{\mathrm{global}} = 0.72$ |
| 1B MoE（64 选 6，100B tokens，arXiv:2408.15664） | Auxiliary-Loss-Free（$\gamma=10^{-3}$） | **PPL `9.50`** | **$\mathrm{MaxVio}_{\mathrm{global}} = 0.04$** |
| 3B MoE（64 选 6，200B tokens，arXiv:2408.15664） | Aux-Loss（$\alpha=10^{-3}$） | PPL `7.97` | $\mathrm{MaxVio}_{\mathrm{global}} = 0.52$ |
| 3B MoE（64 选 6，200B tokens，arXiv:2408.15664） | Auxiliary-Loss-Free（$\gamma=10^{-3}$） | **PPL `7.92`** | **$\mathrm{MaxVio}_{\mathrm{global}} = 0.04$** |
| 15.7B / 2.4B 激活（1.33T tokens，DeepSeek-V3 Table 5） | 纯 Aux-Loss 基线 vs Aux-Loss-Free | Pile BPB `0.727 → 0.724` | BBH `37.3 → 39.3`，GSM8K `27.1 → 29.6` |
| 228.7B / 20.9B 激活（578B tokens，DeepSeek-V3 Table 5） | 纯 Aux-Loss 基线 vs Aux-Loss-Free | Pile BPB `0.656 → 0.652` | HumanEval `40.2 → 46.3`，GSM8K `70.7 → 74.5`，MATH `37.2 → 39.6` |

## 3. 闭环动态更新、分布式同步与配套约束

### 3.1 单步闭环时序：Micro-Batch 累加与 Global Batch 同步

为满足自回归因果约束，第 $t$ 步路由使用的偏置 $\mathbf{b}^{(t)}$ 只能由历史步的统计结果更新，不能读取当前序列或当前批次的未来 token 分布。在含梯度累积与多维并行的分布式训练中，每个 global batch 执行四步闭环：

1. 每个 micro-batch 前向阶段，路由器统计本卡各专家收到的 token 数，在 `torch.no_grad()` 下累加到 `local_tokens_per_expert`。
2. 全部 micro-batch 完成前向、反向与梯度同步后，将所有 MoE 层的 `local_tokens_per_expert` 堆叠为 `[num_moe_layers, num_experts]` 张量，执行一次批量 `All-Reduce` 求和得到全局计数 $c_i$。
3. 计算每层均值 $\bar{c} = \frac{1}{N_r} \sum_{i=1}^{N_r} c_i$ 与负载偏差 $e_i = \bar{c} - c_i$，按符号固定步长更新偏置：
   $$
   b_i^{(t+1)} = b_i^{(t)} + \gamma \cdot \mathrm{sign}(e_i)
   $$
   专家过载时 $c_i > \bar{c}$ 且 $e_i < 0$，偏置减小 $\gamma$ 以降低下一步入选概率。专家欠载时 $c_i < \bar{c}$ 且 $e_i > 0$，偏置增大 $\gamma$ 以提高下一步入选概率。
4. 将所有 MoE 层的 `local_tokens_per_expert` 清零供下一 global batch 使用，新偏置 $\mathbf{b}^{(t+1)}$ 在下一步前向生效。

#### 为什么不在每个 Micro-Batch 更新偏置

单个 micro-batch 的样本量较小，领域分布波动大，逐 micro-batch 更新会让偏置跟随采样噪声剧烈抖动。高频同步还会按梯度累积步数成倍放大全局 `All-Reduce` 次数。同时，它也会破坏同一 global batch 内前向传播与激活重计算的一致性。

#### 为什么 All-Reduce 覆盖 TP × DP × CP

DP 与 CP 域的各 rank 处理不同样本或序列片段，必须求和汇总。启用 Sequence Parallelism（SP）时，TP 域内不同 rank 也各自持有序列的不同切片。路由器只见到本地切片的 token，因此必须将 TP 纳入归约组 `tp_dp_cp_group`。即使未启用 SP，TP 域内各 rank 看到相同 token，跨 TP 求和也只是把每个 $c_i$ 与总 token 数同时乘以 `TP` 倍。这不改变 $\mathrm{sign}(\bar{c} - c_i)$ 的正负号，同一通信域可兼容两种配置。

arXiv:2408.15664 第 4.3 节在 1B 模型上对比了三种更新规则。加性符号步长 $\gamma \cdot \mathrm{sign}(e_i)$ 取得 `9.50` 的验证集困惑度。按偏差幅值线性更新 $b_i + \gamma e_i$ 在 $\gamma \in \{10^{-2}, 10^{-3}, 10^{-4}\}$ 下为 `9.51`–`9.53`，乘性偏置 $s_{i,t} \cdot b_i$ 为 `9.52`–`9.54`。加性符号步长指标略优，且不受 global batch size 量纲变化影响，更易跨集群规模复用。

下图展示了单个 global batch 内的偏置累加、跨卡同步、更新与清零闭环，以及末段冻结和序列级辅助损失在链路中的位置：

![Auxiliary-Loss-Free 分布式训练单步偏置更新闭环与末段冻结时序](./assets/aux-loss-free-megatron-update-loop.svg)

### 3.2 数值精度维护与训练末段冻结（$\gamma = 0.001 \to 0$）

在 BF16/FP8 混合精度训练中，偏置更新有两项必须守住的数值与调度约束。

#### 保持 `expert_bias` 为 FP32

BF16 只有 7 位尾数。当 $|b_i|$ 达到 $0.25$ 以上时，相邻可表示浮点数的间距（ULP）升至 $2^{-9} \approx 0.00195$，已经大于步长 $\gamma = 0.001$。如果 Megatron 的 `Float16Module` 等混合精度封装把 `expert_bias` 转为 BF16，单步增量 $\pm 0.001$ 会被舍入归零，负载均衡反馈会直接失效。同样，`local_tokens_per_expert` 必须使用 `int64` 累加，避免大 global batch 或浮点转换带来精度损失。

#### 训练末段将 $\gamma$ 置零冻结偏置

arXiv:2408.15664 的步长消融显示，$\gamma = 0.0001$ 会导致前期均衡收敛偏慢，$\gamma = 0.01$ 会在训练后期因符号反复翻转引发负载震荡。DeepSeek-V3 在 arXiv:2412.19437 §4.2 中给出了 14.8T token 预训练的两段调度。

在前 14.3T tokens，训练器设置 $\gamma = 0.001$，持续跟踪数据分布变化并维持全局均衡。

最后 500B tokens 进入两段恒定低学习率退火期，先以 $2.2 \times 10^{-5}$ 训练 333B tokens，再以 $7.3 \times 10^{-6}$ 训练 167B tokens。此阶段训练器将 $\gamma$ 设为 `0.0`，冻结 `expert_bias` 不再更新。路由器与专家权重随后在固定的选路边界下完成最终收敛，避免把训练尾声的路由抖动带入推理部署。

### 3.3 互补序列级辅助损失（Complementary Sequence-Wise Loss）

Auxiliary-Loss-Free 按全局批次统计负载，属于 **batch-wise** 均衡策略。DeepSeek-V3 报告 §4.5.3 指出，相比传统 sequence-wise 辅助损失，batch-wise 均衡约束更宽松。它不强迫每条单序列内部均匀打散到所有专家，因而允许不同专家对数学、代码、多语种等领域形成清晰分工。在 DeepSeek-V3 的 1B 与 3B 对照实验中，同批级均衡度下，batch-wise 辅助损失与 Auxiliary-Loss-Free 取得相同的验证集 loss。1B 规模均为 `2.253`，低于 seq-wise 的 `2.258`。3B 规模均为 `2.080`，低于 seq-wise 的 `2.085`。这说明放宽单序列硬均匀约束本身就是质量提升的重要来源。

不过，纯 batch-wise 均衡存在单序列边角风险。如果单条长序列高度同质，例如包含大段重复代码或单一模板文本，全局批次平均虽已均衡，单条序列内仍可能把绝大多数 token 集中到极少数专家。为此，DeepSeek-V3 在 arXiv:2412.19437 式 17–20 中保留了一项极小权重的互补序列级均衡损失，即 Complementary Sequence-Wise Balance Loss：

$$
\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad f_i = \frac{N_r}{K_r T}\sum_{t=1}^{T}\mathbf{1}\!\left(s_{i,t} \in \mathrm{Topk}\!\left(\{s_{j,t} \mid 1 \le j \le N_r\},\, K_r\right)\right)
$$

$$
s'_{i,t} = \frac{s_{i,t}}{\sum_{j=1}^{N_r} s_{j,t}}, \qquad P_i = \frac{1}{T}\sum_{t=1}^{T} s'_{i,t}
$$

实现这项补充损失需要注意三个细节。

第一，系数 $\alpha$ 仅设为 `0.0001`，比常规辅助损失低 1–2 个数量级，只抑制极端单序列偏斜，不抢占主语言建模梯度。

第二，计算必须基于未加偏置的原始亲和度 $s_{i,t}$。式 18 的指示函数与式 19 的全专家归一化分数都不引入 $b_i$，避免动态偏置混入辅助损失梯度。

第三，在线推理仍需应对单域流量突发。因为 batch-wise 均衡鼓励专家按领域专精，线上遇到单一领域请求高峰时仍会出现局部热点。DeepSeek-V3 在推理侧部署冗余专家（Redundant Experts）来吸收域偏移。

### 3.4 与 Group-Limited / Node-Limited Routing 的叠加方式

当路由专家跨多台节点部署时，单靠专家级均衡还不够。如果单个 token 选出的 8 个专家落在 8 个不同节点上，跨节点 InfiniBand（IB）流量会成为 `All-to-All` 瓶颈。DeepSeek-V3 在选路阶段将 Auxiliary-Loss-Free 与 **Node-Limited Routing**（通用名为 Group-Limited TopK）直接串联，共分五步：

1. 按 Auxiliary-Loss-Free 计算带偏置的选路分数 $\tilde{s}_{i,t} = \mathrm{Sigmoid}(\mathbf{u}_t^{\top}\mathbf{e}_i) + b_i$。
2. 按物理拓扑把 $N_r$ 个专家均分为 `num_groups` 组。Node-Limited 模式下该值等于 EP 节点数，DeepSeek-V2 的 Device-Limited 模式下等于 EP GPU 数。
3. 在每个组内取出最高的 $K_r / M$ 个带偏置分数求和作为组得分，其中 $M = \text{group\_topk}$ 为每 token 允许访问的最大组数。
4. 选出组得分最高的 $M$ 个组，把其余组内所有专家的选路分数屏蔽为 $-\infty$。
5. 在保留候选专家中执行最终 Top-$K_r$，再回到**原始无偏置 Sigmoid 分数** $s_{i,t}$ 上提取路由权重并归一化。

DeepSeek-V3 拥有 671B 总参数和 256 个路由专家，按 EP=64 跨 8 节点部署，每节点放置 32 个专家。其路由配置为 `num_groups = 8`、`group_topk = 4` 与 `topk = 8`。每组取最高的 $8 / 4 = 2$ 个分数求和，每个 token 最多发往 4 个节点。这一比例直接匹配 H800 集群带宽：节点内 NVLink 带宽为 160 GB/s，约为节点间 50 GB/s IB 带宽的 $3.2\times$。限制跨节点扇出不超过 4，并在目标节点内经 NVLink 转发到具体 GPU，可以把跨节点 IB 流量控制在 DualPipe 计算与 `All-to-All` 通信重叠预算之内。由于分组选路直接作用在 $\tilde{s}_{i,t} = s_{i,t} + b_i$ 上，长期负载偏低的节点组会因 $b_i$ 递增而抬高组得分，不会因分组屏蔽长期得不到路由样本。

## 4. Megatron-LM 上游实现与规模演进边界

### 4.1 Megatron-LM 主干配置项与源码锚点

核对 `NVIDIA/Megatron-LM` 主干提交 `9271659`（2026-12-17），Megatron-Core 已原生合入 DeepSeek-V3 风格的 Auxiliary-Loss-Free 负载均衡、互补序列级辅助损失与 Group-Limited Routing。下表汇总关键配置项与源码位置：

| 机制 / 参数 | Megatron-LM（`9271659`）配置项 | 源码锚点与约束 |
| :--- | :--- | :--- |
| 开启动态专家偏置 | `moe_router_enable_expert_bias=True` | `transformer_config.py` 校验 `moe_router_score_function` 必须为 `"sigmoid"` 或 `"sqrtsoftplus"`，禁止与 `"softmax"` 联用 |
| 偏置更新步长 $\gamma$ | `moe_router_bias_update_rate=1e-3` | 默认 `1e-3`（对齐 DeepSeek-V3），训练末段可置 `0.0` 或设 `router.frozen_expert_bias = True` 冻结 |
| 门控打分函数 | `moe_router_score_function="sigmoid"` | `moe_utils.py::topk_routing_with_score_function` 强制转 FP32 计算 `sigmoid` 与 Top-$K$ 归一化 |
| 路由缩放因子 | `moe_router_topk_scaling_factor=2.5` | Top-$K$ 局部归一化后再乘以缩放因子（DeepSeek-V3 为 `2.5`） |
| 路由器数值精度 | `moe_router_dtype="fp32"` | 路由线性投影与专家输出加权汇总保持 FP32，`expert_bias` 另由 `_maintain_float32_expert_bias()` 保护 |
| 分组 / 节点受限路由 | `moe_router_num_groups=8`、`moe_router_group_topk=4` | `moe_utils.py::group_limited_topk` 对每组取 `topk // group_topk` 之和作为组得分 |
| 互补序列级辅助损失 | `moe_router_load_balancing_type="seq_aux_loss"`、`moe_aux_loss_coeff=1e-4` | `router.py::_apply_seq_aux_loss` 基于未加偏置的 `compute_routing_scores_for_aux_loss` 计算，纯无辅助损失模式设为 `"none"` |
| 全局偏置同步更新 | `finalize_model_grads()` → `_update_router_expert_bias()` | `finalize_model_grads.py` 在梯度同步后跨 `tp_dp_cp_group` 合并所有 MoE 层执行单次 `all_reduce`，再由 `reset_model_temporary_tensors()` 清零计数 |

### 4.2 关键代码路径说明

在 Megatron-Core 中，Auxiliary-Loss-Free 的完整生命周期横跨三个文件。`moe_utils.py` 负责选路解耦与全局偏置更新算子。`router.py` 负责 FP32 缓冲区保护与 micro-batch 计数累加。`finalize_model_grads.py` 负责在 global batch 边界执行跨层批量同步。

#### 1. 选路与加权解耦 + Group-Limited TopK（`moe_utils.py`）

下面的精炼代码提取自 `NVIDIA/Megatron-LM` 提交 `9271659` 中 `group_limited_topk` 与 `topk_routing_with_score_function` 的核心路径：

```python title="megatron/core/transformer/moe/moe_utils.py (commit 9271659, excerpt)"
from typing import Optional, Tuple
import torch


def group_limited_topk(
    scores: torch.Tensor,
    topk: int,
    num_tokens: int,
    num_experts: int,
    num_groups: int,
    group_topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # 每组取 top-(topk // group_topk) 分数之和作为组得分（DeepSeek-V3: 8/4 = top-2）
    group_scores = (
        scores.view(num_tokens, num_groups, -1)
        .topk(topk // group_topk, dim=-1)[0]
        .sum(dim=-1)
    )
    group_idx = torch.topk(group_scores, k=group_topk, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)

    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_tokens, num_groups, num_experts // num_groups)
        .reshape(num_tokens, -1)
    )
    masked_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))
    probs, top_indices = torch.topk(masked_scores, k=topk, dim=-1)
    return probs, top_indices


def sigmoid_routing_with_expert_bias(
    logits: torch.Tensor,
    topk: int,
    expert_bias: Optional[torch.Tensor] = None,
    num_groups: Optional[int] = None,
    group_topk: Optional[int] = None,
    scaling_factor: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_tokens, num_experts = logits.shape
    scores = torch.sigmoid(logits.float())

    if expert_bias is not None:
        # 选路路径：偏置仅加在 Sigmoid 分数上用于决定 Top-K 索引
        scores_for_routing = scores + expert_bias.float()
        if group_topk:
            _, top_indices = group_limited_topk(
                scores_for_routing, topk, num_tokens, num_experts, num_groups, group_topk
            )
        else:
            _, top_indices = torch.topk(scores_for_routing, k=topk, dim=1)
        # 权重路径：用选出的索引取回未加偏置的原始 Sigmoid 分数
        scores = torch.gather(scores, dim=1, index=top_indices)
    else:
        scores, top_indices = torch.topk(scores, k=topk, dim=1)

    probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
    if scaling_factor:
        probs = probs * scaling_factor
    return probs.type_as(logits), top_indices
```

#### 2. FP32 偏置保护与微批次累加（`router.py`）

在 `TopKRouter` 中，`local_tokens_per_expert` 注册为非持久化 `int64` buffer，设 `persistent=False` 不写入 checkpoint。`expert_bias` 注册为持久化 `float32` buffer，随 checkpoint 保存以支持断点续训和推理加载。以下片段展示了精度保护与 CUDA Graph 安全的微批次累加逻辑：

```python title="megatron/core/transformer/moe/router.py (commit 9271659, excerpt)"
from typing import Optional
import torch


def maintain_float32_expert_bias(router: torch.nn.Module) -> None:
    # Float16Module 在混合精度下会转换浮点 buffer；前向与 checkpoint 读写前须恢复 FP32
    if hasattr(router, "expert_bias") and router.expert_bias is not None:
        if router.expert_bias.dtype != torch.float32:
            router.expert_bias.data = router.expert_bias.data.to(torch.float32)


def accumulate_local_tokens(
    router: torch.nn.Module,
    routing_map: torch.Tensor,
    padding_mask: Optional[torch.Tensor] = None,
) -> None:
    # 仅在训练且启用梯度时累加，防止评估阶段或激活重计算（recompute）重复计数
    if router.enable_expert_bias and torch.is_grad_enabled():
        with torch.no_grad():
            if routing_map.dtype != torch.bool:
                # 固定形状统计，避免 nonzero 触发 host sync，兼容 CUDA Graph
                expert_indices = routing_map.reshape(-1).to(torch.long)
                token_counts = torch.ones_like(
                    expert_indices, dtype=router.local_tokens_per_expert.dtype
                )
                if padding_mask is not None:
                    flat_mask = padding_mask.reshape(-1)
                    valid = (~flat_mask).unsqueeze(-1).expand(-1, routing_map.shape[-1])
                    token_counts = token_counts * valid.reshape(-1).to(token_counts.dtype)
                invalid_routes = expert_indices < 0
                expert_indices = expert_indices.masked_fill(invalid_routes, 0)
                token_counts = token_counts.masked_fill(invalid_routes, 0)
                router.local_tokens_per_expert.scatter_add_(0, expert_indices, token_counts)
            else:
                if padding_mask is not None:
                    routing_map = routing_map & (~padding_mask.reshape(-1)).unsqueeze(-1)
                router.local_tokens_per_expert += routing_map.sum(dim=0)
```

`torch.is_grad_enabled()` 是关键守卫。开启激活重计算时，首次前向与重计算前向中只有一侧处于 `grad_enabled` 上下文，而评估阶段运行在 `torch.no_grad()` 下。这一条件同时防止同一 micro-batch 被重复累加两次，并跳过评估期的无效计数。

#### 3. 跨层合并同步与精确整数符号判定（`finalize_model_grads.py` & `moe_utils.py`）

在 `finalize_model_grads()` 完成 DP、SP 与 Embedding 梯度归约后，Megatron-Core 收集所有处于训练态且未冻结的 MoE 路由器。它执行单次 `all_reduce` 更新偏置，最后统一清零计数器：

```python title="megatron/core/distributed/finalize_model_grads.py & moe_utils.py (commit 9271659, excerpt)"
from typing import List, Optional
import torch


def get_updated_expert_bias(
    tokens_per_expert: torch.Tensor,
    expert_bias: torch.Tensor,
    expert_bias_update_rate: float,
    tp_dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> torch.Tensor:
    with torch.no_grad():
        torch.distributed.all_reduce(tokens_per_expert, group=tp_dp_cp_group)
        num_experts = tokens_per_expert.shape[-1]
        total_tokens = tokens_per_expert.sum(dim=-1, keepdim=True)
        # 用整数乘法替代浮点除法：c_i < total / N 等价于 c_i * N < total
        update_direction = torch.sign(total_tokens - tokens_per_expert * num_experts)
        return (
            expert_bias
            + update_direction.to(dtype=expert_bias.dtype) * expert_bias_update_rate
        )


def update_router_expert_bias(
    model_chunks: List[torch.nn.Module],
    update_rate: float,
    tp_dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> None:
    tokens_list, bias_list = [], []
    for chunk in model_chunks:
        for module in chunk.modules():
            # 跳过稠密层、冻结偏置层以及在线蒸馏中的 eval 模式 teacher
            if (
                hasattr(module, "expert_bias")
                and module.training
                and module.expert_bias is not None
                and not getattr(module, "frozen_expert_bias", False)
            ):
                tokens_list.append(module.local_tokens_per_expert)
                bias_list.append(module.expert_bias)

    if not bias_list:
        return

    stacked_tokens = torch.stack(tokens_list, dim=0)
    stacked_bias = torch.stack(bias_list, dim=0)
    updated_bias = get_updated_expert_bias(
        stacked_tokens, stacked_bias, update_rate, tp_dp_cp_group=tp_dp_cp_group
    )
    for bias, new_bias in zip(bias_list, updated_bias):
        bias.copy_(new_bias)
    for tokens in tokens_list:
        tokens.zero_()
```

这段实现包含两个实用的工程优化。

第一，全层堆叠成单次归约。如果模型包含 58 个 MoE 层，逐层调用 `all_reduce` 会产生 58 次小张量集合通信启动延迟。用 `torch.stack` 拼成 `[num_moe_layers, num_experts]` 后，仅需一次 `all_reduce` 即可完成全层同步。

第二，用整数乘法替代浮点除法做符号判定。`total_tokens - tokens_per_expert * num_experts` 全程在 `int64` 中完成，避免浮点除法 `total / N` 带来的舍入误差，防止完全均衡的专家误触发 $\pm \gamma$ 抖动。

实际训练时，建议持续监控三项指标：

1. 各层 $\mathrm{MaxVio}_{\mathrm{batch}}$ 预热后应稳定在 `0.2–0.3` 以下。若持续高于 `0.5`，应排查 `expert_bias` 是否被意外转为 BF16 或 $\gamma$ 设置过小。
2. 跟踪 `expert_bias` 的标准差与极值范围，确认偏置未随训练步数单调发散。
3. 启用互补序列级辅助损失时，确认其数值贡献远小于主语言建模损失。

### 4.3 规模演进边界：从固定步长偏置到 Quantile Balancing

Auxiliary-Loss-Free 在 64 至 256 个路由专家规模下表现稳健，但它属于一阶符号控制器。公式 $b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}(\bar{c} - c_i)$ 只利用偏差方向，丢弃了偏差幅值，且所有层共用同一个步长 $\gamma$。

当架构扩展到近千专家与更高稀疏度时，固定步长试错会遇到收敛边界。例如 Kimi K3 配置了 896 个路由专家，每 token 激活 16 个，稀疏度达到 56。单专家期望负载占比降至 $K/N \approx 1.8\%$，路由分配对偏置微小变化更加敏感。此时过小的 $\gamma$ 会让冷门专家长期追不上均衡线，过大的 $\gamma$ 则在均衡点附近引发持续过冲与负载震荡。

沿着「选路与权重解耦」这一思路，Kimi K3 提出 **Quantile Balancing**，简称 QB。前向执行 Top-$(K+1)$，读取每个 token 的第 $K+1$ 名入选门槛 $\alpha_i$。训练器再在分布式可加直方图上执行一次 `all_reduce`，估算所有专家余量 $s_{i,j} - \alpha_i$ 的 $(1 - K/N)$ 分位数。这样就能一步解析求解下一轮偏置，省去步长超参 $\gamma$ 的调优。目前 `NVIDIA/Megatron-LM` 提交 `9271659` 已在同一份 `finalize_model_grads.py` 中实现 `_update_router_expert_bias_with_quantile`，并在 `moe_utils.py` 中与 `moe_router_enable_expert_bias` 并列维护。Quantile Balancing 的完整推导、分布式直方图估计及近千专家下的配合机制，见 [Latent MoE 结构设计与训练稳定性分析](/post/latent-moe-architecture-and-stability)。

## 参考文献

1. Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai. **[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)**. arXiv:2408.15664, 2024. — 提出 Auxiliary-Loss-Free 动态偏置更新策略、$\mathrm{MaxVio}$ 指标、步长与更新规则消融，以及 Expert Choice 未来 token 泄露分析。
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — 对应本文第 2–3 节的 Sigmoid 归一化门控、互补序列级均衡损失（$\alpha=0.0001$）、Node-Limited Routing、前 14.3T token $\gamma=0.001$ 与末段 500B token $\gamma=0$ 训练调度及 15.7B/228.7B 消融实验。
3. William Fedus, Barret Zoph, Noam Shazeer. **[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)**. JMLR 2022 / arXiv:2101.03961, 2021. — 经典 MoE 辅助负载均衡损失 $\mathcal{L}_{\mathrm{aux}} = \alpha N \sum_i f_i P_i$ 的标准定义。
4. Yanqi Zhou, Tao Lei, Hanxiao Liu, Nan Du, Yanping Huang, Vincent Zhao, Andrew M. Dai, Zhifeng Chen, Quoc V. Le, James Laudon. **[Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368)**. NeurIPS 2022 / arXiv:2202.09368, 2022. — 专家选 token 路由方案，作为无辅助损失路线的因果性对照。
5. NVIDIA. **[Megatron-LM (`router.py`, `moe_utils.py`, `finalize_model_grads.py`)](https://github.com/NVIDIA/Megatron-LM/tree/92716597b685888ba06158362f931e46a83f7533)**. Commit `9271659`, 2026-12-17. — 本文第 4 节核对的上游开源实现锚点。
6. Syscrafts. **[Latent MoE 结构设计与训练稳定性分析](/post/latent-moe-architecture-and-stability)**. 2026. — 延伸阅读 Kimi K3 Quantile Balancing 在近千专家下对固定步长偏置更新的演进。
