---
title: "异步 RL 系统架构演进全景：verl、AReaL、ROLL、NeMo-RL 与 Miles 深度拆解"
subtitle: "从长尾空泡、共卡近似 Partial Rollout 异步、Bypass Mode 与 Missing Old Logits 修正出发，拆解五大开源框架的异步执行流"
date: "2026-12-23"
updated: "2026-12-23"
category: "post-training"
keywords: ["Async RL", "verl", "Off-Policy", "GRPO", "训推一致性"]
summary: "长思维链推理与多轮 Agentic RL 让 Rollout 呈现严重长尾分布，传统同步共卡架构在单条慢轨迹上产生大量 GPU 闲置空泡。本文系统梳理从共卡近似 Partial Rollout 异步到分离式全异步的演进逻辑、多版本轨迹下为何需要 Bypass Mode 及 Missing Old Logits 修正，并基于最新上游源码拆解 verl、AReaL、ROLL、NeMo-RL 与 Miles 五大开源框架。"
featured: false
---

在大语言模型强化学习（RLHF / RLVR / Agentic RL）中，推理采样（Rollout）耗时通常占单步总时长的 $70\%$ 到 $90\%$ 以上。当输出长度从几百 token 扩展到数万 token 的长思维链，或进入包含工具调用与容器沙箱的多轮 Agent 交互时，传统同步共卡（Synchronous Colocated）架构会迅速撞上长尾空泡与集群扩展壁垒。

近一年多来，开源社区围绕异步 RL 演进出五条代表性工程路线：`verl`、`AReaL`、`ROLL`、`NeMo-RL` 以及承袭 `Slime` 架构的 `Miles`。本文先拆解长尾空泡、共卡异步的近似 Partial Rollout 本质、流控 staleness 以及多版本轨迹下的 Bypass Mode 与 Missing Old Logits 修正，再结合最新开源主线源码逐一剖析五大框架的异步执行流，最后给出横向对照与选型清单。

## 1. 为什么同步共卡 RL 会在长尾场景下失速

### 1.1 三组正交概念与四象限部署拓扑

讨论异步 RL 之前，需要先区分三组常被混用的概念：

- **共卡（Colocated）与分离（Disaggregated）**：描述物理资源布局。共卡指训练引擎与推理引擎分时复用同一组 GPU；分离指训练与推理各自独占独立 GPU 池，通过网络交换轨迹与模型权重。
- **同步（Synchronous）与异步（Asynchronous）**：描述执行时序依赖。同步要求第 $k+1$ 步的 Rollout 必须等待第 $k$ 步训练和权重更新全部结束；异步允许轨迹生成跨越单步批次边界持续推进（既可以是分离池的训推并行，也可以是共卡池的水位超发 + Partial Rollout 跨步续写）。
- **On-Policy 与 Off-Policy**：描述采样策略 $\pi_{\text{rollout}}$ 与更新策略 $\pi_\theta$ 的分布是否一致。异步必然引入 Off-Policy 滞后，但 Off-Policy 不一定来自异步——例如同步共卡的 GRPO 若在单个全局 Batch 内执行多轮 mini-batch 更新，从第二个 mini-batch 起策略已经偏离采样分布。

| 部署拓扑 | 同步（屏障阻塞） | 异步（跨步流式 / 并发） |
| :--- | :--- | :--- |
| **共卡（分时复用）** | 吞吐稳健、策略最新（$\tau=0$）；受长尾空泡与显存切换约束，大集群扩展性弱 | **近似 Partial Rollout 异步**（如 verl `colocate_async`）：训推仍分时交替，但通过水位超发 + 满批截断 + 跨版本续写大幅削平长尾空泡，且无需静态拆卡配比 |
| **分离（独立资源池）** | 训推互等空泡极大，实际生产很少采用 | **全异步分离**：训推按负载比例独立扩缩容并真正并发重叠，大集群吞吐高；需要反压流控、跨集群权重同步与 Off-Policy 修正托底 |

### 1.2 长尾空泡量化与演进阶段

同步共卡失速的直接原因是**长尾空泡（Straggler Bubble）**。设单步全局 Batch 包含 $N$ 条轨迹，第 $i$ 条轨迹的生成时长为 $T_i$，训练耗时为 $T_{\text{train}}$，权重重排与卸载/加载切换耗时为 $T_{\text{reshard}}$。在同步屏障下，单步总耗时由最慢那条轨迹决定：

$$
T_{\text{step}}^{\text{sync}} = \max_{1 \le i \le N} T_i + T_{\text{train}} + T_{\text{reshard}}
$$

记所有轨迹的平均生成时长为 $\bar{T} = \frac{1}{N}\sum_{i=1}^{N} T_i$，最大耗时为 $T_{\max} = \max_i T_i$。在 Rollout 阶段内部，即使所有请求满并发启动，推理集群的有效利用率上界也只有 $\bar{T} / T_{\max}$，对应的长尾闲置空泡占比为：

$$
\text{Bubble}_{\text{tail}} = 1 - \frac{\bar{T}}{T_{\max}}
$$

在长思维链数学推理与代码沙箱 Agent 任务中，中位响应长度往往只有 $2\text{K}$–$4\text{K}$ tokens，而极少数困难样本会触发 $32\text{K}$ tokens 或数分钟环境超时。此时 $T_{\max}$ 可达 $\bar{T}$ 的 $5$–$10$ 倍，意味着 $80\%$ 以上的 GPU 在等待最后几条轨迹收尾。更棘手的是，**单靠增加共卡 GPU 数量无法缩短单条自回归长序列的解码延迟**，反而会让更多卡一起干等。

![同步共卡、One-Step Off-Policy 与全异步 Partial Rollout 的执行时间线与空泡对比](./assets/async-rl-paradigm-evolution.svg)

为了消化上述空泡，工业界异步 RL 架构沿着四类递进形态演进：

1. **同步共卡基线**：整池串行执行 Rollout → Reshard → Train，零 staleness（$\tau = 0$），但完整承受长尾空泡与权重切换开销。
2. **共卡异步（近似 Partial Rollout 异步，如 `verl` `colocate_async`）**：不拆分物理 GPU 池，依然保持「Rollout 阶段 → 切换 → Train 阶段」的分时交替，但推理池在途维持多倍水位（如 `watermark_batches = 2`），一旦凑够一个训练 Batch 就立刻中断其余未完成长尾请求，保留已生成前缀与 `rollout_log_probs` 转入训练，等权重更新后再用新权重续写。
3. **One-Step Off-Policy 分离**：将 GPU 拆为 Rollout 池与 Trainer 池，让第 $k+1$ 步推理与第 $k$ 步训练重叠。这种改动侵入性最小，能把 $T_{\text{train}}$ 隐藏在 Rollout 后面，但批次级长尾等待依然存在，且强制固定 1 步滞后。
4. **全异步流式分离 + Partial Rollout**：推理池持续逐样本或逐组向数据平面投递已完成轨迹，训练池按 mini-batch 消费并定期同步权重；遇到跨权重更新的长尾轨迹时，直接中断并保留已生成前缀，权重刷新后通过 KV Prefill 续写，同时消除批次尾部屏障与训推串行等待。

### 1.3 共卡模式下的异步：本质上是近似 Partial Rollout 的异步

很多工程师第一次接触「共卡异步（如 `verl` V1 的 `colocate_async`）」时会疑惑：训练和推理共用同一批 GPU，硬件上根本无法在同一时刻并发跑前反向梯度和自回归解码，为什么它还叫“异步”，而且在长思维链任务上往往能拿到接近分离式全异步的端到端加速？

拆开执行时间线就能看清，**共卡模式下的异步，本质上是一种近似 Partial Rollout 的异步**：它并没有靠物理拆卡去隐藏 $T_{\text{train}}$，而是靠**「水位超发 + 满批即截断 + 跨步 Partial Rollout 续写」**把单步 Rollout 的等待时间从“最慢一条长尾的 $100\%$ 分位”压低到了“超发池的中位数附近”。

```mermaid
%% caption: 共卡异步（colocate_async）执行周期：通过水位超发与满批截断实现近似 Partial Rollout 异步
flowchart LR
    A["1. 水位超发 Rollout<br/>在途保持 W × B 组 (如 2B)<br/>当前权重 v_k"] --> B{"已有 B 组完成?"}
    B -- "否：持续补充空槽" --> A
    B -- "是：立刻截断长尾" --> C["2. Abort & Sleep<br/>保留未完成长尾前缀与逐 token log_probs<br/>释放推理 KV Cache"]
    C --> D["3. 同池 Train Step<br/>用已凑齐的 B 组更新参数<br/>权重 v_k → v_k+1"]
    D --> E["4. Wake & Weight Sync<br/>原地唤醒推理副本并同步 v_k+1<br/>重建前缀 KV Prefill"]
    E --> F["5. 跨版本续写 + 新样本补位<br/>上轮长尾在 v_k+1 下续写完成<br/>与新派发 prompt 共同凑下一批 B"]
    F --> B
```

从统计顺序上可以直观量化这一收益。设单步训练需要 $B$ 个 prompt group：
- 在**同步共卡**下，推理池只派发 $B$ 组，必须等到第 $B$ 慢（最大值 $T_{(B:B)}$）全部解码结束才释放屏障，因此尾部大量 GPU 在陪跑最后几条超长样本；
- 在**共卡异步**下，推理池维持 $M = W \cdot B$ 组在途（典型水位 $W = 2$）。一旦最先完成的 $B$ 组凑满训练批量，控制器立刻向推理引擎下发 `abort` 信号，切入训练阶段。单步 Rollout 耗时从批内最大值 $T_{(B:B)}$ 退化为顺序统计量 $T_{(B:WB)}$（当 $W=2$ 时约等于中位数 $T_{\text{p50}}$），原本长达数分钟的长尾尾巴被**切分到多个训练步里分期解码完**。

`verl` 官方在 4 节点 Qwen3.5-35B-A3B（DAPO-Math-17k，最大响应长度 $32\text{K}$）上的 150 步实测非常能说明问题：同样 4 节点预算下，同步共卡 `sync` 耗时 $22.79\text{ h}$（$12{,}053\text{ tok/s}$）；**共卡异步 `colocate_async` 仅靠 4 节点混合池就把耗时压到 $14.72\text{ h}$（$-35.4\%$，吞吐 $18{,}852\text{ tok/s}$，$+56.4\%$）**，几乎追平「2 节点训练 + 2 节点独立推理」的 `separate_async`（$14.10\text{ h}$ / $18{,}829\text{ tok/s}$）。

因此，理解共卡异步必须抓住它与全异步分离的三点关键差异与共性：

1. **收益来源聚焦在「削平长尾」而非「隐藏训练」**：单步时间线仍然是串行的 `Rollout（截断）→ Sleep/Switch → Train → Wake/Update`，所以当 $T_{\text{train}}$ 占比很高（例如超大 Batch 或多轮 PPO Epoch）时，它无法像分离式架构那样把训练耗时隐藏在推理后面；但在 Rollout 占 $75\%$–$90\%$ 的长思维链场景下，削平长尾本身就已经吃掉了大部分空泡，同时彻底规避了分离式架构最头疼的「静态训推卡数配比失衡」问题。
2. **天然不会出现无界超发**：在 `colocate_async` 中，只有当训练循环阻塞在 `sample()` 等待凑批时推理副本才处于唤醒态，一旦凑够 $B$ 组推理立即休眠，推理侧不可能无限跑在训练侧前面，因此也不需要像 `separate_async` 那样额外维护 `max_outstanding_batches` 反压上限。
3. **同样会产出多版本拼接轨迹，直接触发 `old_log_prob` 失准问题**：虽然物理上是共卡、权重每步都同步（`parameter_sync_step = 1`），但那些被截断的长尾轨迹横跨了 $v_k \to v_{k+1} \to \dots$ 多份权重分段续写（`trajectory_spans >= 2`）。**只要开启了共卡异步或分离式 Partial Rollout，单条轨迹就不再属于某一个单一权重版本**——这也直接引出了下文 2.4 节关于 **Bypass Mode** 与 **Missing Old Logits** 的核心算法问题。

## 2. 异步 RL 系统的四个核心设计维度

尽管五大开源框架在模块命名与通信栈上各有侧重，它们的异步设计都围绕四个共同问题展开：流控与 staleness 界限、Partial Rollout 拼接、权重同步传输，以及 Off-Policy 与多版本轨迹下的 `old_log_prob` 数值修正。

### 2.1 解耦、流控与 staleness 界限

解耦推理与训练后，系统会立即面临一对相反的失效模式：

- **Strict FIFO 队头阻塞**：若训练端严格要求 step $k$ 的全部样本就绪后才开始消费，step $k$ 中哪怕只有 1 个 prompt group 卡在沙箱超时或长尾解码，后续早已完成的 step $k+1, k+2$ 也全部被堵住。
- **推理无界超前与内存膨胀**：在分离式架构下，若推理端不受训练消费进度反压，训练端一旦稍慢，推理池就会不断派发新 epoch，导致队列中堆积大量过期轨迹，既撑爆宿主机内存，又因为策略版本差（Staleness）过大导致训练发散。

工程上通常把**样本级消费窗口**与**版本级反压闸门**组合使用：

- **可扩张的水位滑动窗口（Watermark Sliding Window）**：为每个派发的 prompt group 分配全局单调递增的水位编号，维护最大连续已消费游标 $\text{cursor}$ 与稀疏已消费集合。正常情况下，训练端在窗口 $[\text{cursor}+1,\; \text{cursor}+1+\alpha G)$（$G$ 为单步组数，系数 $\alpha \approx 1.2$）内按顺序挑选就绪样本；当窗口内未消费组数少于 $G$（结构性饥饿）时，窗口向右动态扩张并限制不超过已派发上限，从而绕过慢样本且不产生来回震荡，直到慢样本完成后游标前进再重置窗口。
- **Staleness 双上界门控（Staleness Backpressure）**：定义轨迹 staleness $\tau = v_{\text{train}} - v_{\text{rollout}}$，其中 $v_{\text{train}}$ 是当前训练器参数版本，$v_{\text{rollout}}$ 是样本采样时所用的策略版本。无论采用类似 Timely Dataflow 的多上游进度前沿约束 $\text{frontier} = \min(\text{source}, \text{capability}, \text{training})$，还是采用 `AReaL` / `verl` 的在途会话水位与 `max_off_policy_threshold`，目标都是保证所有进入梯度的轨迹满足 $\tau \le \tau_{\max}$，并在超界时明确选择**丢弃重试（drop/retry）**还是**阻塞等待（wait）**。

### 2.2 Partial Rollout 与多版本轨迹拼接

仅仅放宽批次顺序，仍无法解决「单条超长轨迹在权重同步或共卡切换瞬间还没生成完」的问题。如果每次权重同步都等所有在途请求自然结束，系统又会退化回长尾等待；如果直接丢弃未完成请求，长推理链的算力会被白白浪费，还会引入**长度偏差（Length Bias）**——只有短样本能活下来，模型逐渐丧失深度推理能力。

**Partial Rollout（可中断续写）** 打破了这个两难：

1. 触发权重同步（或共卡异步凑够训练批）时，控制面向推理引擎发出 `abort` 或 `pause_generation` 信号。
2. 推理引擎保留每条未完成轨迹**已生成的 token 序列与逐 token 采样 logprob** $\log \mu_{\text{rollout}}^{(v_k)}(a_t \mid s_t)$，释放显存中的旧 KV Cache。
3. 训练器完成更新并将新权重 $v_{k+1}$ 同步到推理引擎。
4. 推理引擎把保留前缀重新送入 Prefill 重建 KV Cache，用新权重 $v_{k+1}$ 续写剩余 token，并记录新段的 $\log \mu_{\text{rollout}}^{(v_{k+1})}(a_t \mid s_t)$。

这种机制用一次相对廉价的 Prefill 计算，换取了长尾解码零浪费与同步零等待。代价是单条轨迹内部可能跨越多个策略版本（`trajectory_spans > 1`），因此训练端必须逐 token 保留真实采样时的 `rollout_log_probs`，不能把整条轨迹当成单一版本的产物。

### 2.3 权重同步传输路径：从全量 NCCL 到稀疏 Delta 与 P2P RDMA

在共卡架构下，权重同步大多在同一节点内完成；而在分离式异步架构中，权重必须跨节点从训练集群流向推理集群，模型规模达到百亿至万亿参数（尤其是 MoE）时，同步本身就会成为瓶颈。当前主流传输机制已经演进出四条路径：

1. **单发送者全量广播（All-Gather + Rank 0 NCCL Broadcast）**：训练端先聚合完整权重再由 Rank 0 广播给所有推理 Worker。优点是实现简单，缺点是受限于 Rank 0 单点带宽，且每个推理 Worker 都会收到全量参数，哪怕它在 EP/PP/TP 下只需要其中一小块。
2. **分片稀疏增量同步（`delta_sharded`）**：RL 单步更新非常稀疏，常规学习率下超过 $97\%$–$99\%$ 的 BF16 权重字节在相邻两步之间完全不变。每个训练 Rank 仅对本地分片与 pinned CPU 快照做逐字节无损 diff，只收集并广播发生变化的 `(position, value)` 稀疏补丁，实测可在各规模模型上带来数倍至二十余倍的流量压缩。
3. **分片点对点直写（`sharded_p2p` / P2P RDMA）**：完全取消训练端 All-Gather 与跨集群 NCCL 组。每个推理 Worker 预先上报自身持有的 TP/PP/EP 分片布局（`RolloutLayout`），所有训练 Rank 并行通过 NIXL/UCX 或 RDMA 单边写入直接把目标分片推入推理显存缓冲。在 Qwen3-235B-A22B 上，verl 的 `sharded_p2p` 将单次同步从全量 NCCL 的 $21.7\text{ s}$ 压到 $6.35\text{ s}$；Miles 则借 P2P RDMA 将万亿参数模型同步控制在秒级。
4. **同机零拷贝（CUDA IPC）**：共卡或同节点混合部署时，通过 `torch_memory_saver` 或 CUDA IPC 句柄在 GPU 显存间直接传递权重指针，跳过主机内存中转。

### 2.4 为什么多版本轨迹需要 Bypass Mode：Missing Old Logits 问题与修正谱系

异步 RL（**包括共卡异步 `colocate_async` 和分离式全异步**）最容易踩的算法坑，是沿用同步框架的默认习惯——把完整轨迹送进 Trainer 后，用训练侧当前权重做一遍前向来重算 `old_log_prob`。

在同步 On-Policy 模式下，整批样本都由同一份冻结权重生成，Trainer 重算得到的 `old_log_prob` 至少在参数版本上与采样一致（仅存在推理引擎与训练引擎之间的算子/精度数值失配）。但在开启了 **Partial Rollout**（无论是共卡异步还是分离全异步）之后，这个假设彻底失效：

- **单条轨迹由多份权重分段拼装而成**：前半段 token $1\dots m$ 来自权重 $v_k$ 下的推理引擎分布 $\mu_{v_k}$，中断续写后的 token $m+1\dots T$ 来自 $v_{k+1}$（甚至更晚的 $v_{k+2}$）下的分布 $\mu_{v_{k+1}}$。
- **训练侧用单一权重走一遍前向算出来的 `old_log_prob` 必然不准**：此时训练器上驻留的是已经推进到 $v_{\text{async}}$（甚至最新 $\theta$）的单一权重，历史上生成前半段的权重 $v_k$ 早已在训练侧被覆盖丢弃。用一份单一且更晚的训练权重去给整条多版本拼接轨迹重算 `old_log_prob`，既还原不了每段生成时真实的策略分布，也无法将「引擎数值失配」与「策略版本陈旧」区分开。
- **因此，对于分段拼接的多版本轨迹，只有 Rollout 引擎在生成每个 token 的当下实录下来的 `rollout_log_probs`（即 $\mu_{\text{old}}$）才是唯一准确的行为策略概率。**

![多版本 Partial Rollout 轨迹拼接与 Decoupled / Bypass 三策略修正机制](./assets/async-rl-staleness-three-policy-correction.svg)

为了精确剖析这一失效机制，Guan 等人在 ***Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction***（`arXiv:2605.12070`，2026）中把这一现象系统形式化为 **Missing Old Logits（历史训练侧 Logits 缺失）问题**。

按现代异构 RL 的理想分解（参见站内 [从 logprob、重要性采样到训推一致](/post/rl-importance-ratio-grpo-variants-consistency) 与 [Selective Importance Sampling（SIS）](/post/selective-importance-sampling-off-policy-rl)），设 $\mu_{\text{old}}$ 为推理引擎在采样版本 $\text{old}$ 下的真实采样分布，$\pi_{\text{old}}$ 为**同一历史版本 $\text{old}$** 在训练引擎下的前向分布，$\pi_\theta$ 为当前待更新策略。总重要性采样比率应当干净地拆成语义完全不同的两项：

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\mu_{\text{old}}(a_t \mid s_t)} = \underbrace{\frac{\pi_{\text{old}}(a_t \mid s_t)}{\mu_{\text{old}}(a_t \mid s_t)}}_{r_d\text{（同版本训推数值失配比）}} \times \underbrace{\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}}_{r_s\text{（同引擎策略陈旧更新比）}}
$$

这两项在优化中承担完全不同的职责，因此约束形式也截然不同（在统一 Masked Importance Sampling 视角下）：

$$
\mathrm{MIS}_t = \underbrace{M_{[1/c,\, c]}(r_d)}_{\text{对称严格滤波，隔离算子/精度噪声}} \cdot \underbrace{\Big(\mathbb{I}\{\hat{A}_t \ge 0\}\mathbb{I}\{r_s \le 1+\epsilon_{\text{high}}\} + \mathbb{I}\{\hat{A}_t < 0\}\mathbb{I}\{r_s \ge 1-\epsilon_{\text{low}}\}\Big)}_{\text{按优势符号非对称 PPO 裁剪，约束策略步长}}
$$

**一旦进入异步更新或 Partial Rollout，真正的历史训练侧 $\pi_{\text{old}}$ 往往已经缺失（Missing Old Logits）**。如果像许多现有框架的默认 Decoupled 实现那样，直接拿训练侧当前或窗口起始权重前向算出一个 $\pi_{\text{async}}$（满足版本序 $\theta \ge \text{async} \ge \text{old}$）去顶替缺失的 $\pi_{\text{old}}$：

- 表面上乘积 $(\pi_{\text{async}} / \mu_{\text{old}}) \cdot (\pi_\theta / \pi_{\text{async}}) = \pi_\theta / \mu_{\text{old}}$ 在代数上仍然恒等，但**两个因子的物理语义已经发生串扰（Semantic Entanglement）**：
  - 原本只该衡量同版本引擎差异的 $r_d^{\text{proxy}} = \pi_{\text{async}} / \mu_{\text{old}}$ 混入了跨版本策略漂移（尤其在 Partial Rollout 的早期分段上偏差最大），导致严格的对称训推掩码 $M_{[1/c, c]}$ 误杀大量本来有用的陈旧 token，或者被迫放宽阈值 $c$ 从而把高方差数值噪声放进梯度；
  - 原本负责约束陈旧更新幅度的 $r_s^{\text{proxy}} = \pi_\theta / \pi_{\text{async}}$ 则严重低估了真实滞后——在首个 mini-batch 上甚至恒等于 $1$，直接让 PPO 的非对称信任域裁剪形同虚设；
- 论文的 **Proposition 1** 进一步证明：即便在概率空间做线性插值（`linear_prox`: $\pi_{\text{prox}} = \alpha \mu_{\text{old}} + (1-\alpha)\pi_\theta$）或对数线性插值（如 A-3PO），也只是对单一总比率 $r_t(\theta) = \pi_\theta / \mu_{\text{old}}$ 的有效裁剪边界做了重参数化，**并不能真正还原缺失的 $\pi_{\text{old}}$**。

```mermaid
%% caption: 多版本 Partial Rollout 触发 Missing Old Logits 的失效链路与三类工程修复路线
flowchart TD
    T["多版本 Partial Rollout 轨迹<br/>段 1: μ(v_k) 已记录 rollout_logp + 段 2: μ(v_k+1)"] --> Q{"如何构造 old_log_prob ?"}
    Q -- "传统做法：训练侧用 π_async 重算" --> F["Missing Old Logits 语义串扰<br/>r_d 混入版本滞后、r_s 低估 staleness<br/>多付一遍前向 + CPU 权重拷贝"]
    Q -- "工程主流：Bypass Mode" --> B["令 π_old ≡ μ_old (rollout_log_probs)<br/>跳过失真的训练侧 old_logp 前向<br/>直接对 r = π_θ / μ_old 做 Clip / TIS / CISPO"]
    Q -- "精确解耦 (arXiv:2605.12070)" --> E["恢复真实历史 π_old<br/>1) 历史权重 Snapshot 切换<br/>2) 独立 Old-Logit Model 重叠<br/>3) 同步前中断抢占算完再更新"]
    Q -- "低开销近似解耦 (arXiv:2605.12070)" --> W["Revised PPO-EWMA<br/>staleness 自适应衰减 β_prox ≈ W/(W+2)<br/>掩码有效率 ρ_t 低于 τ 时自动重置 θ_prox ← θ"]
```

看清这个机理，就能完全理解**为什么在共卡异步（`colocate_async`）与多版本 Partial Rollout 场景下，工程上高度推荐启用 Bypass Mode**：

1. **为什么优先选 Bypass Mode（`bypass_mode=True` / `use_rollout_log_probs=True`）**：
   既然单条轨迹跨越多份权重导致训练侧单次前向根本算不出准确的 $\pi_{\text{old}}$，继续在 Trainer 侧重算 `old_log_prob` 不仅白白多花一遍完整前向（在 `verl` `separate_async` 的 $N$ 个 mini-batch 下还要额外做 $N$ 次 `save_model_to_cpu` 和 $2(N-1)$ 次 `restore_model_from_cpu` 权重来回倒腾），还会引入上述语义串扰。启用 **Bypass Mode** 直接令 $\pi_{\text{old}} \equiv \mu_{\text{old}} = \pi_{\text{rollout}}$，跳过失真的训练侧 `old_log_prob` 重算，确保分母严格锚定在每一段生成时推理引擎实录的精确概率上，把总比率 $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \mu_{\text{old}}(a_t \mid s_t)$ 直接送入 PPO/GRPO 裁剪、TIS/RS、CISPO 或 [Score Centering](/post/score-centering-off-policy-rl-gradient)（对 MoE 再叠加 [Rollout Routing Replay（R3）](/post/moe-rl-routing-replay-r2-r3) 抑制专家路由翻转）。

> [!IMPORTANT]
> 直接复用 `rollout_log_probs` 作为分母（Bypass Mode）**不会**省掉训练时的带梯度前向传播。Trainer 依然必须执行一次完整前向来计算带梯度的分子 $\log \pi_\theta(a_t \mid s_t)$；省掉的是额外为失真 $\pi_{\text{old}}$ 做的那一遍无梯度前向以及 CPU 权重快照倒腾，同时保证多版本拼接轨迹的分母忠实于真实采样分布。

2. **如果既想消除语义串扰，又想保留 $r_d$（训推失配滤波）与 $r_s$（策略步长裁剪）的严格解耦怎么办？**
   Bypass Mode 的代价在于把 $r_d$ 和 $r_s$ 合并进了同一个总比率 $r_t(\theta)$，两者共享同一套阈值。`arXiv:2605.12070` 对「超越 Bypass、真正修复 Missing Old Logits」给出了两条系统路线并实测了性能-开销权衡：
   - **路线 A：三种精确获取真实 $\pi_{\text{old}}$ 的系统策略**：
     1. *历史权重快照追踪（Snapshot-based version tracking）*：在宿主机保留历史权重快照，按每段轨迹的实际版本切回计算精确 $\pi_{\text{old}}$。精度最高，但在多版本 Partial Rollout 下 I/O 与切换代价极重——在 Qwen3-30B-A3B 上需额外占用 $76.4\text{ GB}$ CPU 内存、单次切换延迟 $14.2\text{ s}$、额外耗时达 $150\text{ s}$。
     2. *独立 Old-Logit 模型（Dedicated old-logit model）*：划出专门资源运行独立前向副本与主训练重叠，可减少主路径争用，但收益强依赖卡数切分比（论文实测 $1:2$ 配比可缩短 $-6.8\%$ 耗时，$1:3$ 反增 $+7.17\%$）。
     3. *Partial Rollout 中断同步法（Synchronization via partial rollout interruption）*：在权重由 $v \to v+1$ 更新前中断推理，借 Ray 调度把刚停下的资源临时切给训练侧，趁版本 $v$ 还在显存里立刻把已生成分段的精确 $\pi_v$ 算完再换新权重。省去历史权重存储，但引入同步停顿与资源重配置开销。
   - **路线 B：低开销近似解耦——Revised PPO-EWMA**：
     维护一份参数指数滑动平均锚点 $\theta_{\text{prox}}^{(t)}$ 作为 $\pi_{\text{prox}}$ 替代缺失的 $\pi_{\text{old}}$（令 $r_d = \pi_{\text{prox}}/\mu_{\text{old}},\; r_s = \pi_\theta/\pi_{\text{prox}}$），并引入两项面向异步滞后的关键改进：① 根据期望陈旧窗口 $W_{\text{stale}}$ 设定自适应衰减 $\beta_{\text{prox}} \approx W_{\text{stale}} / (W_{\text{stale}} + 2)$，让参考锚点居中跟踪异步版本窗；② 监控 Train-Infer Mask 有效保留比例 $\rho_t$，一旦参考锚点滞后过远导致 $\rho_t < \tau$（论文默认 $\tau = 0.9$），立刻执行自动重置 $\theta_{\text{prox}}^{(t)} \leftarrow \theta^{(t)}$ 防止掩码坍塌。在 Qwen3-4B 与 Qwen3-30B-A3B（$\tau^2$-Bench 与 VitaBench）上，Revised PPO-EWMA 全面优于伪解耦 Decoupled PPO 与 `linear_prox`，效果逼近理想 Snapshot，而 30B MoE 上的 CPU 占用仅 $15.2\text{ GB}$（vs Snapshot $76.4\text{ GB}$）、额外耗时压低到 $34\text{ s}$（vs $150\text{ s}$）。

下表汇总了异步与 Partial Rollout 场景下四种 `old_log_prob` 方案的工程权衡：

| 方案 | 分母 / 锚点构造 | 多版本轨迹语义准确性 | 额外显存 / 耗时开销 | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **训练侧重算 $\pi_{\text{async}}$（伪 Decoupled）** | 用当前/窗口初训练权重重算 `old_logp` | **失真**（Missing Old Logits 引发 $r_d$/$r_s$ 串扰） | 高（多一遍无梯度前向 + CPU 权重来回拷贝） | 仅适合严格同步 $\tau=0$；**异步 Partial Rollout 下应避免** |
| **Bypass Mode（两策略锚定）** | $\pi_{\text{old}} \equiv \mu_{\text{old}}$（直用 `rollout_log_probs`） | **行为概率严格准确**；但 $r_d$ 与 $r_s$ 合用单比率约束 | **最低（零额外前向、零快照拷贝）** | **共卡异步 `colocate_async`、高吞吐分离全异步的默认首选** |
| **Revised PPO-EWMA（近似解耦）** | EWMA 权重 $\theta_{\text{prox}}$（$\beta \approx \frac{W}{W+2}$ + 掩码重置） | 近似居中锚定版本窗，保留双约束解耦收益 | 中低（1 份轻量代理权重，无多版本频繁切换） | 高 staleness Agentic RL、MoE 训推失配显著且需双阈值独立调控 |
| **精确 Old-Logit 恢复（Snapshot / 独立模型 / 中断同步）** | 按分段真实历史权重 $v_k$ 还原精确 $\pi_{\text{old}}$ | **严格精确**（完全恢复理想双因子分解） | 极高（大量 CPU 快照内存 / 独立卡池 / 同步停顿） | 算法基准对照实验、对偏差极度敏感的小规模精确消融 |

在 **Decoupled 三策略模式**（如精确 $\pi_{\text{old}}$ 或 PPO-EWMA $\pi_{\text{prox}}$）下，结合截断重要性采样（TIS）与拒绝采样掩码 $M_t \in \{0, 1\}$ 的通用策略梯度目标为：

$$
w_t = \min\!\left(\frac{\pi_{\text{anchor}}(a_t \mid s_t)}{\mu_{\text{old}}(a_t \mid s_t)},\; C_{\max}\right), \qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{anchor}}(a_t \mid s_t)}
$$

$$
\mathcal{L}_{\text{async}}(\theta) = -\mathbb{E}\!\left[M_t \cdot \mathrm{sg}(w_t) \cdot \min\!\big(r_t(\theta)\hat{A}_t,\; \mathrm{clip}(r_t(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_t\big)\right]
$$

当切换为 **Bypass 两策略模式**（`old_logp=None`，令 $\pi_{\text{anchor}} \equiv \mu_{\text{old}}$）时，$w_t \equiv 1$，更新比率退化为 $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \mu_{\text{old}}(a_t \mid s_t)$。下面是一段最小可验证的 PyTorch 损失计算骨架，统一覆盖 Decoupled（精确/EWMA 锚点）与 Bypass 两种模式中梯度流与掩码的精确边界：

```python title="async_rollout_correction_loss.py"
import torch


def async_ppo_loss(
    new_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    old_logp: torch.Tensor | None = None,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    tis_cap: float = 2.0,
    rs_bounds: tuple[float, float] = (0.5, 2.0),
) -> torch.Tensor:
    """Compute decoupled (3-policy) or bypass (2-policy) async PPO/GRPO loss."""
    # Bypass mode (old_logp is None): anchor directly on rollout_logp to avoid
    # Missing Old Logits corruption across multi-version partial rollouts.
    anchor_logp = rollout_logp.detach() if old_logp is None else old_logp.detach()
    # Importance ratio between behavior policy and proximal anchor (stop-grad)
    log_is = (anchor_logp - rollout_logp.detach()).clamp(-20.0, 20.0)
    is_ratio = torch.exp(log_is)
    is_weight = is_ratio.clamp(max=tis_cap)

    # Rejection-sampling mask excludes extreme off-policy tokens
    rs_low, rs_high = rs_bounds
    valid_mask = response_mask * (is_ratio >= rs_low) * (is_ratio <= rs_high)

    # Policy update ratio carries gradients exclusively through new_logp
    log_ratio = (new_logp - anchor_logp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * advantages
    surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * advantages

    token_loss = -is_weight * torch.minimum(surr1, surr2)
    denom = valid_mask.sum().clamp_min(1.0)
    return (token_loss * valid_mask).sum() / denom
```

## 3. 五大开源异步 RL 框架架构与流程拆解

下面基于 2026 年 12 月核验的五大开源仓库主线实现，逐一拆解它们的异步控制面、数据平面、Partial Rollout 与权重同步流程。

### 3.1 verl：从 One-Step Off、Fully Async 到 V1 TransferQueue 异步架构

`verl`（`volcengine/verl`）的异步演进路径最完整，清晰记录了开源社区从「单控制器同步循环」过渡到「数控分离流式引擎」的全过程：

1. **Async Server 与 `AgentLoop`（PR #1138 / #2124）**：先将推理侧从 SPMD 批量阻塞改为异步 HTTP/AsyncLLM Server，再抽象出 `AgentLoopBase` / `AgentLoopManager`，在保持共卡训练循环不变的前提下支持多轮工具调用与请求级负载均衡。
2. **One-Step Off-Policy（PR #2231）**：最小侵入地把 Rollout 与 Trainer 拆到不同资源池，通过一步错位把训练耗时重叠进下一轮推理，但仍受批次长尾拖累。
3. **V0 `fully_async_policy`（PR #2981，现归档于 `verl-recipe`）**：拆分为 `Rollouter`、`MessageQueue`、`Trainer`、`ParameterSynchronizer` 四个角色，仅用三个核心旋钮覆盖从同步到全异步的四种运行态：
   - `trigger_parameter_sync_step = 1, staleness_threshold = 0`：分离式 On-Policy 流水线；
   - `trigger_parameter_sync_step > 1, staleness_threshold = 0`：流式多 mini-batch 本地更新，同步边界仍存在首尾空等；
   - `staleness_threshold > 0, partial_rollout = False`：允许预生成陈旧样本消除首批等待，但同步时仍等待在途长尾；
   - `staleness_threshold > 0, partial_rollout = True`：参数同步时打断在途生成并在同步后恢复，基本消除长尾等待。
4. **主线 V1 Async Trainer + `TransferQueue`（PR #5401 与 `docs/advance/v1_async_trainer.md`）**：在最新 `main` 中，V0 `MessageQueue` 与独立 recipe 已收敛进统一入口 `verl.trainer.main_ppo`，由 **TransferQueue** 替代旧消息队列承担分布式张量存储，消除单控制器的宿主机内存与序列化瓶颈。

![verl V1 异步训练架构：StreamingDataloaderAsync、TransferQueue、Partial Rollout 与 CheckpointEngine 流程](./assets/async-rl-verl-flow.svg)

`verl` V1 异步架构有四个鲜明工程特性：

- **双模式统一与混合 GPU 借调**：统一支持 `colocate_async`（共卡水位超发 + Partial Rollout 近似异步，保持 `parameter_sync_step = 1` 且无需拆分独立推理池）与 `separate_async`（独立推理池 + 训练池）。在 `separate_async` 中，还可以开启 `hybrid_rollout.enable_switch=True`，当训练端步末等待样本超时时，把训练卡上的混合副本临时借给推理侧加速产出，并根据自适应阈值 `switch_threshold_ratio` 在缓冲区达标后收回训练。
- **CPU 侧水位控制面 `StreamingDataloaderAsync`**：作为独立 CPU Ray Actor 管理 `StatefulDataLoader` 与 TransferQueue 元数据，以在途未完成会话槽位计算水位（`watermark_batches`）；在 `colocate_async` 下因推理只在 `sample()` 阻塞期间唤醒而天然不会无界超发，在 `separate_async` 下则额外用 `max_outstanding_batches` 封顶未消费组数，防止推理跑太快导致陈旧样本堆积与内存膨胀。
- **内建 Partial Rollout 与 Bypass / Decoupled 修正**：`FullyAsyncLLMServerClient` 在中断时自动保留已生成 token 与 logprob 并在负载节点重算 KV 后续写；`max_off_policy_threshold`（默认 `8` 个模型版本）配合 `max_off_policy_strategy` 支持整组淘汰（`drop`）或阻塞等待（`wait`）。在 `separate_async` 若走训练侧重算 $\pi_{\text{old}}$，框架需在 $N$ 个 mini-batch 之间反复执行 $N$ 次 `save_model_to_cpu` 与 $2(N-1)$ 次 `restore_model_from_cpu` 以维持窗口内 $\pi_{\text{old}}$ 一致——而在多版本 Partial Rollout 下，直接开启 `algorithm.rollout_correction.bypass_mode=True` 既能跳过上述 CPU 权重倒腾，又能规避 2.4 节指出的 Missing Old Logits 语义失准。
- **可插拔 `CheckpointEngine`**：统一支持全量 `nccl`、分片稀疏无损同步 `delta_sharded` 与基于 NIXL/HIXL 的零 All-Gather 分片直写 `sharded_p2p`。

```yaml title="verl_v1_separate_async.yaml"
trainer:
  v1:
    trainer_mode: separate_async    # sync | colocate_async | separate_async
    mini_batch_mode: fixed_sample
    separate_async:
      parameter_sync_step: 4        # train_batch_size = 4 * ppo_mini_batch_size
      watermark_batches: 2          # steady-state in-flight session target
      max_outstanding_batches: 4    # cap queued + in-flight groups (< threshold)
      hybrid_rollout:
        enable_switch: true         # lend trainer GPUs to rollout when idle
        switch_threshold_ratio: 0.4
    sampler:
      max_off_policy_threshold: 8
      max_off_policy_strategy: drop # drop | wait
actor_rollout_ref:
  rollout:
    checkpoint_engine:
      backend: sharded_p2p          # nccl | delta_sharded | sharded_p2p
algorithm:
  rollout_correction:
    bypass_mode: true               # anchor pi_old = pi_rollout (skip old_logp fwd)
```

### 3.2 AReaL：Staleness 感知控制器、可中断 Partial Rollout 与解耦 PPO

`AReaL`（`inclusionAI/AReaL`，论文 `arXiv:2505.24298`）是最早把「全异步分离 + 可中断多版本 Partial Rollout + 解耦 PPO 目标」系统化落地并在大规模长思维链推理上验证吞吐收益的开源系统。

![AReaL 全异步架构：StalenessManager、可中断 Pause-Resume 推理池、Replay Buffer 与解耦 PPO 流程](./assets/async-rl-areal-flow.svg)

在 `AReaL` 的最新代码结构（`areal/infra/controller/rollout_controller.py`、`areal/infra/staleness_manager.py`、`areal/engine/sglang_remote.py`）中，整条异步数据流围绕三个核心设计展开：

- **显式双约束容量门控（`StalenessManager`）**：`RolloutController` 不会盲目向推理集群塞满请求，而是每次派发前向 `StalenessManager.get_capacity()` 申请配额，同时受最大并发度 $C_{\max}$ 与最大允许 staleness $\eta$（`max_staleness`）约束：

$$
C = \min\!\Big(C_{\max} - N_{\text{run}},\;\; (\eta + v + 1) B - (N_{\text{acc}} + N_{\text{run}})\Big)
$$

  其中 $v$ 是推理引擎当前权重版本，$B$ 是训练端单步消费批量 `consumer_batch_size`，$N_{\text{run}}$ 和 $N_{\text{acc}}$ 分别是正在执行与已被接收的轨迹总数。这个公式保证了只要按配额派发，样本在被训练器消费时的滞后步数天然受 $\eta$ 上界约束。此外，源码中专门实现了 `on_version_recovered(version)`：断点续训时权重版本直接从 $0$ 跳到恢复版本号 $v$，如果不把 $N_{\text{acc}}$ 同步校准为 $v \cdot B$，容量公式会瞬间放大 $v \cdot B$ 个名额引发洪峰式超发与 staleness 失控。
- **可中断的 Pause-Resume 推理引擎（`RemoteInfEngine`）**：当 `TrainController` 完成一步参数更新并通过分布式通信（NCCL / `awex`）准备广播新权重时，推理端调用 `pause_generation()` / `abort_all_requests()` 暂停在途解码，保留所有未完成样本已产出的 token 与逐 token `log_probs`；权重更新完毕后，对保留前缀重新 Prefill 并继续生成。一条超长推理轨迹可以无缝跨越 $v_k, v_{k+1}, \dots$ 多个权重版本完成，既消除长尾空泡，也不丢失长序列训练信号。
- **Replay Buffer 与解耦 PPO（Decoupled PPO）**：已完成的轨迹与奖励进入本地/分布式 Replay Buffer，由 `TrainController` 异步拉取。为了应对多版本轨迹带来的高 off-policy 漂移，`AReaL` 在训练端将行为策略 $\pi_{\text{behav}}$（Rollout 记录的真实概率）与近端策略 $\pi_{\text{prox}}$（训练窗口快照）解耦，用截断重要性权重校正 $\pi_{\text{prox}} / \pi_{\text{behav}}$，同时保留标准 PPO 信任域裁剪约束 $\pi_\theta / \pi_{\text{prox}}$。

```python title="areal_staleness_gate.py"
from dataclasses import dataclass


@dataclass
class RolloutCounters:
    running: int = 0
    accepted: int = 0


class StalenessGate:
    """Minimal mirror of AReaL's StalenessManager admission formula."""

    def __init__(self, max_concurrent: int, consumer_bs: int, max_staleness: int) -> None:
        self.max_concurrent = max(1, max_concurrent)
        self.consumer_bs = max(1, consumer_bs)
        self.max_staleness = max_staleness
        self.stats = RolloutCounters()

    def on_version_recovered(self, version: int) -> None:
        # Prevent submission bursts when resuming from checkpoint version > 0
        self.stats.accepted = version * self.consumer_bs

    def get_capacity(self, current_version: int) -> int:
        concurrency_cap = self.max_concurrent - self.stats.running
        in_system = self.stats.accepted + self.stats.running
        staleness_cap = (self.max_staleness + current_version + 1) * self.consumer_bs - in_system
        return min(concurrency_cap, staleness_cap)
```

### 3.3 ROLL 与 ROLL Flash：样本级流式调度与多环境 Agentic 异步池

`ROLL`（`alibaba/ROLL`，主论文 `arXiv:2506.06122`）及其异步扩展 **ROLL Flash**（`arXiv:2510.11345`）聚焦于**同时覆盖 RLVR 推理与多环境 Agentic RL** 的细粒度异步调度。相比以整批对话为调度单位的传统框架，ROLL 把异步粒度直接下沉到了**单样本（Prompt / Sample）与单环境实例（Env）**级别。

![ROLL 与 ROLL Flash 异步架构：多环境 TrajEnvManager、事务型 ReplayBuffer 与灵活部署训练器流程](./assets/async-rl-roll-flow.svg)

阅读 `alibaba/ROLL` 源码（`roll/distributed/scheduler/generate_scheduler.py`、`roll/pipeline/agentic/env_manager/traj_env_manager.py`、`docs_roll/.../async_training.md`）可以看到四条关键设计：

- **环境粒度无屏障并发（`TrajEnvManager`）**：在多轮 Agent 任务（如代码、游戏、GUI、工具调用）中，不同环境实例的交互轮数与工具执行耗时差异极大。`ROLL` 为每个环境实例独立运行 `run_rollout_loop()`，环境之间不设同步屏障；同时支持通过 `tags`、`num_groups_partition` 与 `max_env_num_per_worker` 在同一个集群里按比例混部多类异构环境。同步与异步的唯一边界在于 `rollout_scheduler.get_batch()` 返回后，`TrajEnvManager` 是暂停退出还是继续向后跑。
- **事务型 Epoch `ReplayBuffer`**：在 `GenerateScheduler` 中，`ReplayBuffer` 按派发起始步 `start_step` 将在途与已完成的 `ExperienceItem` 组织成 `ItemsGroup`，暴露清晰的事务接口：`begin()` 绑定新 prompt、`commit()` 提交通过过滤的样本、`abort()` 丢弃失败或被拒样本、`advance_step()` 推进全局步数并触发 `gc()` 回收超期旧组。整个系统的异步超前程度由单一核心参数 `async_generation_ratio` 控制（$0$ 表示严格同步，正整数 $r_{\text{async}}$ 表示允许推理池超前生成 $r_{\text{async}}$ 步的数据）。
- **流式奖励、样本过滤与 `TransferQueue` 接入**：奖励计算通过独立 `RewardScheduler` 与推理并行执行，并可接入 `rollout_filtering` 在样本级动态淘汰无效组（如全对/全错零方差组）。自 2026 年中旬起（`PR #463`），ROLL 还引入了基于 `TransferQueue` 的 `RemoteBatch` 抽象，无缝兼容原有 `DataProto` 接口，缓解大批量轨迹跨节点传输开销。
- **灵活的资源映射与 Off-Policy 变体库**：每个角色（`actor_train`、`actor_infer`、`reward`）通过 `device_mapping` 显式声明物理 GPU 列表，可一键在共卡与分离之间切换；训练端原生提供 `pg_variant` 切换 `tis`、`cispo`、`topr`、`kimi15`、`ppo` 等多种 Off-Policy 梯度修正算法，并支持 MoE Router Replay。

```yaml title="roll_flash_async_agentic.yaml"
async_generation_ratio: 1           # 0 = sync; >= 1 enables ahead async rollout
rollout_batch_size: 128
adv_estimator: grpo
pg_variant: cispo                   # vanilla | tis | cispo | topr | ppo

train_env_manager:
  max_env_num_per_worker: 16
  num_env_groups: 128
  group_size: 8
  tags: [FrozenLake, Sokoban]
  num_groups_partition: [64, 64]

actor_train:
  strategy_args: { strategy_name: megatron_train }
  device_mapping: "list(range(0, 16))"
actor_infer:
  strategy_args: { strategy_name: sglang }
  device_mapping: "list(range(16, 24))"
```

### 3.4 NeMo-RL：SingleControllerActor、TransferQueue 数据面与可插拔采样器

NVIDIA 的 `NeMo-RL`（`NVIDIA-NeMo/RL`）在 2026 年完成了从早期 `async_grpo` 到 **`SingleControllerActor` + `TransferQueue (TQ)` 数据平面** 的彻底重构。它的架构哲学非常鲜明：**控制流极简集中，数据流完全分布式直连**。

![NeMo-RL SingleControllerActor 架构：TransferQueue 数据面、TQReplayBuffer 与五种可插拔 staleness 采样器流程](./assets/async-rl-nemo-rl-flow.svg)

查阅 `nemo_rl/data_plane/README.md`、`nemo_rl/algorithms/single_controller.py` 与 `nemo_rl/algorithms/async_utils/staleness_sampler.py`，可以看到四个工程亮点：

- **控制面与数据面严格分层（`DataPlaneClient`）**：`SingleControllerActor` 内并发运行 Rollout Pump 与 Train Pump，但**从不经手大体积张量**。推理侧（异步分离式 vLLM，可选 PD 分离）经 `RolloutReassembler` 将变长（jagged）轨迹按 `(sample_key, field)` 写入 `TransferQueue`（支持 `simple` 内存、`mooncake_cpu` RDMA + GDR 与 `nixl` 后端，并可选本地 NVMe SSD 溢出）；控制器仅持有轻量的 `KVBatchMeta`（键列表、真实非填充长度 `sequence_lengths`、过滤标签 `tags`）。
- **免 I/O 长度均衡预分片与跨 Rank 序列对齐**：控制器仅凭 `KVBatchMeta.sequence_lengths` 调用 `preshard.shard_meta_for_dp()` 完成各 DP Rank 的序列打包均衡，同时在 `extra_info` 中盖章全局对齐长度 `global_forward_pad_seqlen`（防止各 DP Rank 局部填充长度不一导致 MoE All-to-All 或 Context Parallel 集合通信卡死）。随后每个 DP 副本组的 leader 直接从 TQ 拉取自己的列并向同组 TP/CP/PP 广播，实现零中心热点。
- **五种可插拔 `PromptGroupSampler` staleness 契约**：NeMo-RL 没有把准入控制（admission）、挑选策略（selection）和过期淘汰（eviction）散落到不同循环里，而是封装进统一的 `PromptGroupSampler` 协议（并支持 `module:ClassName` 外部扩展），将全站所有异步调度行为收敛为五种语义清晰的内建采样器：

| 采样器类 | 准入控制（Rollout Pump） | 消费挑选（Train Pump） | 过期与长尾处理 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `InOrderSampler` | 门控（每步放行固定批） | 严格匹配 `target_step == v_train` | 按 `target_step` 淘汰 | 精确复现与受控步间对照实验 |
| `WeightFifoSampler` | 门控（受限前瞻窗口） | 优先排空窗口内最旧 `start_weight` | 超出版本窗口即淘汰 | 希望严格按权重版本先进先出消耗 |
| `ReadyFirstSampler` | 门控（最多超前 $\tau_{\max}$ 批） | 跨版本先就绪先训练（mixed-version） | 超窗淘汰，规避单版本长尾 | 平衡高吞吐与严格门控滞后上界 |
| `WindowedSampler` | **无门控**（推理泵持续过采样） | 从 $[v_{\text{train}}-\tau_{\max}, v_{\text{train}}]$ 窗口任选（可最新优先） | 滑出窗口直接淘汰并清理 DP 行 | 推理极度充裕、追求最低等待时间 |
| `QueueRecycleSampler` | 预取下一批（对标 Miles 语义） | 完成顺序 FIFO 出队 | 出队时严格按年龄拒绝并回收 prompt 重试 | 追求高利用率且不浪费困难 prompt |

- **解耦 Refit 与全栈可观测性**：训练引擎（Megatron-Core 或 AutoModel）完成参数更新后通过 `nccl-reshard-refit` 同步到 vLLM 推理池；`MetricsDataPlaneClient` 则把全集群每步的数据面占比 `frac_of_step`、分操作耗时（`put/get/clear`）与编解码打包开销直接汇报到监控面板，方便定位数据面是否成为真正瓶颈。

```yaml title="nemo_rl_single_controller_tq.yaml"
data_plane:
  enabled: true
  impl: transfer_queue
  backend: mooncake_cpu             # simple | mooncake_cpu
  storage_capacity: 1000000
  mooncake_cpu:
    use_gdr: true                   # GPUDirect RDMA staging
    ssd_offload:
      enabled: true
      offload_threshold: 0.8

async_rl:
  enabled: true
  sampler:
    name: ready_first               # in_order | weight_fifo | ready_first | windowed | queue_recycle
    max_staleness_versions: 2
```

### 3.5 Miles（及 Slime 演进脉络）：SGLang 粘性路由、持续生成池与万亿参数 P2P 同步

`Miles`（`radixark/miles`，技术报告 `arXiv:2609.08368`）分支自清华大学与智谱生态的 `Slime`（`THUDM/slime`），并将后者的轻量三层骨架演进为面向万亿参数 MoE 与多轮 Agent 生产的企业级全异步 RL 框架。

理解 `Miles` 需要先看 `Slime` 奠定的三模块底座：
- **Training System**（`RayTrainGroup` → `MegatronTrainRayActor` / `FSDPTrainRayActor`），
- **Data Buffer**（`RolloutDataSourceWithBuffer` 管理 `Sample` 生命周期与部分采样回填），
- **Rollout System**（`RolloutManager` + `SGLangEngine` 集群 + SGLang Router）。

在早期 `Slime` 的 `train_async.py` 中，异步主要表现为「提前拉起下一轮 `rollout_manager.generate.remote(rollout_id + 1)` 与当前训练重叠」，遇到权重更新周期时仍需等待预取任务 `ray.get()` 结束再调用 `update_weights()`。在此基础上，`Miles` 构建了完整的 **`FullyAsyncRolloutFn`（`--fully-async`）** 与生产级容错传输链路：

![Miles（承袭 Slime 架构）全异步流程：Miles/SGLang 粘性路由、FullyAsyncRolloutFn、DefaultDataBuffer 与 P2P RDMA 权重同步](./assets/async-rl-miles-flow.svg)

`Miles` 异步流水线的五个关键工程机制包括：

- **持久化后台生产池与样本级回填（`FullyAsyncRolloutFn` + `SubmissionScheduler`）**：后台常驻协程 `_worker_loop()` 通过 `SubmissionScheduler`（默认 `sample` 级回填）让推理集群始终维持满载的在途 prompt group；训练主循环每步只调用 `_drain()` 从缓冲拉取已经完成的组，使单步墙钟时间从 $T_{\text{rollout}} + T_{\text{train}}$ 逼近 $\max(T_{\text{rollout}}, T_{\text{train}})$。
- **两阶段过滤缓冲（`DefaultDataBuffer`）**：清晰区分入队判定与出队判定——
  - **入队（`put`）时**：直接裁决结果已确定的样本（被中止的 `ABORTED` 组、缺失奖励组、以及未通过 `--dynamic-sampling-filter-path` 的组）；
  - **出队（`get`）时**：结合训练器此刻的 `weight_version` 校验 `--max-weight-staleness`，对超期或被中止的组按 `--async-unused-samples-handler` 决定丢弃（`drop`）还是放回 `_retry_buffer` 回收重试（`retry`）。多策略训练场景则通过 `DefaultMultiDataBuffer` 为每个策略维护独立缓冲。
- **SGLang 粘性路由与无感容错（`MilesRouter`）**：在多轮 Agent 与容器沙箱场景下（参见站内 [Harbor 与 Agentic RL 接入生态](/post/harbor-agentic-rl-harness-ecosystem) 与 [Agentic RL 中的轨迹压缩与分叉](/post/agentic-rl-trajectory-compaction-branching)），路由层兼顾 RadixAttention 前缀缓存亲和性与负载均衡；后台健康探针连续检测失败后会立即隔离故障引擎（`dead_workers`），并由控制器原地拉起替换实例，无需中断整场训练。
- **TITO 与 MoE R3 数值对齐**：全链路采用 Token-in-Token-out（TITO）杜绝多轮对话反复 tokenize/detokenize 造成的 token ID 漂移；在推理侧直接采集 MoE 专家路由索引（`rollout_routed_experts`）供训练侧 Rollout Routing Replay（R3）回放，并支持 MXFP8 / NVFP4 低精度训练与 Score Centering。
- **万亿参数级 P2P RDMA 权重同步**：除了承袭自 Slime 的共卡 CUDA IPC / 张量直拷与分布式 NCCL 广播外，Miles 为分离式大规模集群打造了 P2P RDMA 权重传输路径，可将万亿参数模型（如 Kimi / DeepSeek 级别 MoE）的跨集群权重刷新压缩到数秒内完成，并在加载新权重后调用 `flush_cache()` 清理旧前缀缓存。

## 4. 五大框架横向对比与工程选型指南

将五个框架放到同一张架构维度矩阵中，可以直观看到社区在控制面、数据平面、Partial Rollout 与权重同步上的收敛与分化：

| 对比维度 | `verl`（V1 主线） | `AReaL` | `ROLL` / `ROLL Flash` | `NeMo-RL`（SC + TQ） | `Miles`（承袭 `Slime`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **控制面拓扑** | `V1 Async Trainer` + CPU Actor `StreamingDataloaderAsync` | `RolloutController` + `StalenessManager` + `TrainController` | `GenerateScheduler` / `TrajEnvManager`（无跨环境屏障） | `SingleControllerActor` 驱动并发 Rollout/Train 双泵 | `train_async` + 持久化 `FullyAsyncRolloutFn` 协程 |
| **数据平面 / 队列** | `TransferQueue`（`Simple` / `Mooncake` / `RayRDT`）替代 V0 `MessageQueue` | 内存 / 分布式 Replay Buffer | 事务型 `ReplayBuffer`（`ItemsGroup`）+ TQ `RemoteBatch` | `DataPlaneClient` + `TransferQueue`（`Simple` / `Mooncake` / `NIXL` + SSD） | `DefaultDataBuffer` / `DefaultMultiDataBuffer`（支持自定义） |
| **Partial Rollout** | 内建 `FullyAsyncLLMServerClient` 中断保留前缀 + KV 重建续写（共卡/分离统一） | 原生 `pause_generation()` / `abort` 跨权重续写（代表范式） | 环境级独立流转 + 动态样本级过采样与淘汰 | `RolloutReassembler` 断行裁剪与恢复 + 异步流式重组 | 支持中止/取消重入与样本级回填（`retry` / `drop`） |
| **Staleness 控制** | `watermark_batches` + `max_outstanding_batches` + `max_off_policy_threshold`（`drop`/`wait`） | 精确容量公式 $(\eta+v+1)B - (N_{\text{acc}}+N_{\text{run}})$ | `async_generation_ratio` + `advance_step` Epoch GC | 5 种可插拔 `PromptGroupSampler`（`InOrder` / `WeightFifo` / `ReadyFirst` / `Windowed` / `QueueRecycle`） | `--max-weight-staleness` 出队校验 + 容量因子 + `retry`/`drop` |
| **权重同步传输** | `CheckpointEngine`：`NCCL`、`delta_sharded`（稀疏）、`sharded_p2p`（NIXL/HIXL） | 分布式 NCCL / `awex` 异步权重交换 | 分布式 NCCL / 共卡原地更新 | `nccl-reshard-refit` 分片重排同步 | P2P RDMA（万亿参数秒级）、NCCL、共卡 CUDA IPC |
| **训推后端生态** | 训：FSDP / Megatron；推：vLLM / SGLang | 训：FSDP / Megatron；推：SGLang / vLLM | 训：Megatron / FSDP / DeepSpeed；推：vLLM / SGLang | 训：Megatron-Core / AutoModel；推：vLLM（支持 PD 分离） | 训：Megatron-LM / FSDP2 / TorchTitan；推：SGLang + Miles Router |
| **最适配场景** | 通用研究与生产、需要共卡/分离/混合借调统一实验平台 | 超长思维链推理、强长尾分布、高并发异步吞吐研究 | 多环境异构 Agentic RL、RLVR 流式混合任务 | NVIDIA 大集群全栈生产、需要定制采样策略与数据面可观测性 | 超大规模 MoE、高吞吐多轮 Agent 沙箱、低精度 FP8/FP4 RL |

> [!TIP]
> **开源生态正在两个底层组件上收敛**：其一是**数控分离的数据平面**——`TransferQueue` 已被 `verl`、`NeMo-RL` 与 `ROLL` 三大主流框架同时采用，用来消除单控制器的张量汇总与序列化瓶颈；其二是**零 All-Gather 的 P2P / 稀疏分片权重同步**——`verl` 的 `sharded_p2p` / `delta_sharded` 与 `Miles` 的 P2P RDMA 都在消除 Rank 0 单点瓶颈。

### 4.1 什么时候该用同步、共卡异步、一步异步还是全异步

并非所有 RL 任务都应该一上来就上全异步分离架构，按集群规模、长尾程度与训练占比可以按以下决策树推进：

1. **保持同步共卡**：集群规模较小（例如 $\le 32$ 卡）、单条最大响应长度 $\le 4\text{K}$ 且长尾比 $T_{\max} / \bar{T} < 2$。此时共卡分时复用省去了跨池通信与闲置配比难题，且严格 On-Policy 收敛最稳。
2. **优先尝试共卡异步（`colocate_async`，近似 Partial Rollout）**：当 Rollout 占绝对主导（$75\%$–$90\%$）且长尾比 $T_{\max} / \bar{T} \ge 3$，但不想在中小集群（如 1–8 节点）上折腾静态训推拆卡比例或跨节点权重同步时，直接开启 `verl` `colocate_async`（配 `watermark_batches = 2` 与 `bypass_mode = true`）往往就能以极低运维成本拿到 $30\%$–$40\%$ 端到端提速，几乎追平分离式吞吐。
3. **验证 One-Step Off 分离**：当 $T_{\text{train}}$ 占比升高到 $20\%$–$40\%$、希望先隐藏训练耗时并用固定 1 步滞后（`async_generation_ratio: 1` / `max_staleness = 1`）最小改动验证 Off-Policy 稳定性时采用。
4. **切换到全异步分离 + Partial Rollout**：当集群进入百卡至千卡、输出长度达到 $16\text{K}$–$64\text{K}$ 或多轮 Agent 沙箱长尾严重（$T_{\max} / \bar{T} \ge 4$）且单池切换与权重卸载成为瓶颈时，采用分离式资源池配合 Partial Rollout。如果训推耗时比例在训练中后期因为思维链拉长而发生漂移，优先利用 `verl` 的 `hybrid_rollout.enable_switch` 等弹性借调机制，或者根据步级监控动态调整 Rollout/Trainer 卡数配比。

### 4.2 训推卡数配比与 Staleness 训崩排查清单

在分离式全异步系统中，吞吐最优点出现在推理池与训练池的稳态处理速率匹配处：

$$
\frac{N_{\text{rollout}}}{T_{\text{rollout}}^{(1)}} \approx \frac{N_{\text{train}}}{T_{\text{train}}^{(1)}}
$$

其中 $T_{\text{rollout}}^{(1)}$ 与 $T_{\text{train}}^{(1)}$ 分别是单卡等效生产与消费一个全局 Batch 所需的时间。由于 RL 训练过程中响应长度往往先缩短再拉长，**推理池通常应占总卡数的 $60\%$–$80\%$**，并始终保持少量在途水位（例如 `watermark_batches = 2`）吸收短时波动。

当共卡异步或全异步训练出现 Reward 停滞、熵坍塌或梯度范数飙升时，建议按以下四步依次定位：

1. **优先核对 `bypass_mode` 与 Missing Old Logits**：只要启用了 Partial Rollout（含 `colocate_async`），务必确认训练端直接锚定推理侧实录的逐 token `rollout_log_probs`（开启 `bypass_mode=True`），或明确采用 `arXiv:2605.12070` 中的 Revised PPO-EWMA / 精确版本恢复，**严禁**对跨多份权重拼接的轨迹用单一训练权重 $\pi_{\text{async}}$ 重算 `old_log_prob`；同时抽查单条轨迹的 `abs(logp_train - logp_rollout)` 分位数。
2. **监控真实 staleness 与跨版本跨度**：同时观测平均 staleness、最坏 staleness（`trajectory_staleness_worst`）与单轨迹跨越的版本数（`trajectory_spans`）。一旦最坏 staleness 持续高于 `max_staleness`（常见安全区间为 $1$–$4$ 步），优先检查是否缺少反压（如 `max_outstanding_batches` 过大）或断点续训未重置计数器。
3. **检查长度偏差与拒绝采样比例**：如果采用直接丢弃超期样本（`drop`）而非 Partial Rollout 续写，统计被丢弃样本的平均长度是否远大于训练样本；同时检查 RS / Train-Infer 掩码的 token 丢弃率，若有效保留率 $\rho_t$ 跌破 $0.9$（丢弃率 $> 10\%$），说明 staleness 界限过宽、参考锚点滞后未重置或学习率过大。
4. **隔离 MoE 路由漂移与低精度失配**：在 MoE 或 FP8/FP4 训练下，先在 $\tau_{\max}=0$ 的同步基线验证单步训推 KL 散度，必要时叠加 R3（Router Replay）、TIS/RS 矫正与 Score Centering，再逐步放开 $\tau_{\max}$ 从 $1$ 增至 $2$–$4$。

## 参考文献

1. Volcengine verl Team. **[volcengine/verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/volcengine/verl)** (`main` 核验提交 `fd999d4aafc2`, 2026-12-23；含 `docs/advance/v1_async_trainer.md`、`docs/advance/delta_weight_sync.md`、`docs/advance/sharded_p2p_weight_sync.md`、`docs/data/transfer_queue.md`、`docs/algo/rollout_corr.md` 及 PR #2231 / #2981 / #5401). — 本文 `verl` 异步演进、V1 `colocate_async` / `separate_async` 与 `TransferQueue` 架构、混合借调与分片权重同步的一手源码依据。
2. Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, et al. **[AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298)**. arXiv:2505.24298, 2025；及开源仓库 **[inclusionAI/AReaL](https://github.com/inclusionAI/AReaL)**（`main` 核验提交 `16b011499d77`, 2026-12-23）. — 本文 `AReaL` staleness 容量控制公式、可中断 Pause-Resume Partial Rollout 与解耦 PPO 目标的来源。
3. Weixun Wang, Shaopan Xiong, Gengru Chen, Wei Gao, et al. **[Reinforcement Learning Optimization for Large-Scale Learning: An Efficient and User-Friendly Scaling Library (ROLL)](https://arxiv.org/abs/2506.06122)**. arXiv:2506.06122, 2025；及 Han Lu, Zichen Liu, Shaopan Xiong, Yancheng He, et al. **[Part II: ROLL Flash -- Accelerating RLVR and Agentic Training with Asynchrony](https://arxiv.org/abs/2510.11345)**. arXiv:2510.11345, 2025；开源仓库 **[alibaba/ROLL](https://github.com/alibaba/ROLL)**（`main` 核验提交 `344f0838734a`, 2026-12-09）. — 本文 `ROLL` 与 `ROLL Flash` 样本级事务缓冲、环境粒度无屏障异步池与 `RemoteBatch` 设计的依据。
4. NVIDIA NeMo-RL Team. **[NVIDIA-NeMo/RL: Scalable and Modular Post-Training Library](https://github.com/NVIDIA-NeMo/RL)**（`main` 核验提交 `3b6b87495a66`, 2026-12-23；含 `nemo_rl/data_plane/README.md`、`nemo_rl/algorithms/single_controller.py`、`nemo_rl/algorithms/async_utils/staleness_sampler.py`）. — 本文 `NeMo-RL` 单控制器双泵调度、`TransferQueue` 数据面与五种可插拔 `PromptGroupSampler` 契约的源码来源。
5. RadixArk & Miles Team. **[Miles v0.1: Production-Level Post-Training](https://arxiv.org/abs/2609.08368)**. arXiv:2609.08368, 2026；开源仓库 **[radixark/miles](https://github.com/radixark/miles)**（`main` 核验提交 `55a4cbd6a952`, 2026-12-23）与上游 **[THUDM/slime](https://github.com/THUDM/slime)**（`main` 核验提交 `7acc88139631`, 2026-12-18）. — 本文 `Miles` 承袭 `Slime` 架构演进、`FullyAsyncRolloutFn`、`DefaultDataBuffer`、粘性路由与万亿参数 P2P RDMA 权重同步的依据。
6. Zhenyu Han, Ansheng You, Haibo Wang, Kui Luo, et al. **[AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training](https://arxiv.org/abs/2507.01663)**. arXiv:2507.01663, 2025. — 本文数控分离与 `TransferQueue` 流式数据管理系统的核心论文参考。
7. Yinmin Zhong, Zili Zhang, Xiaoniu Song, Hanpeng Hu, et al. **[StreamRL: Scalable, Heterogeneous, and Elastic RL for LLMs with Disaggregated Stream Generation](https://arxiv.org/abs/2504.15930)**. arXiv:2504.15930, 2025. — 本文分离式流生成与异构弹性扩缩容思路的早期参考工作。
8. Yingru Li, Jiacai Liu, Jiawei Xu, Yuxuan Tong, Ziniu Li, et al. **[Trust Region Masking for Long-Horizon LLM Reinforcement Learning](https://arxiv.org/abs/2512.23075)**. arXiv:2512.23075, 2025. — 本文 `verl` Rollout Correction 框架中三策略分解、截断重要性采样（TIS）与拒绝采样（RS）的理论基础。
9. Zhong Guan, Yongjian Guo, Haoran Sun, Wen Huang, Shuai Di, Likang Wu, Xiong Jun Wu, Hongke Zhao. **[Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction](https://arxiv.org/abs/2605.12070)**. arXiv:2605.12070, 2026. — 本文 2.4 节 Missing Old Logits 语义串扰分析、插值代理等价性结论（Proposition 1）、三种精确历史 logits 获取路线与 Revised PPO-EWMA 近似修正方法的核心论文依据。
