---
title: "异步 RL 系统的 Dataflow 设计：从 Partial Rollout 到训推一致性"
subtitle: "拆解 GRPO / DAPO 大规模后训练中的长尾气泡、权重同步与数值偏差"
date: "2026-11-18"
updated: "2026-11-22"
category: "rl-infra"
keywords: ["GRPO", "Async RL", "Partial Rollout", "训推一致性"]
summary: "当 Reasoning 与 Agentic RL 的生成轨迹拉长到 32K 甚至 64K tokens，传统的同步 Colocated RL 循环会被最慢的那条轨迹锁死。本文梳理异步 Dataflow 调度、Partial Rollout 截断与训推数值一致性的核心权衡。"
featured: false
---

在面向长思维链（Long-CoT）与多轮工具调用（Agentic RL）的后训练系统中，吞吐瓶颈发生了根本转移：**Rollout 阶段耗时往往占单步总时间的 70% 以上**，且不同样本的输出长度呈高度重尾分布。

## 1. 为什么同步 On-Policy 循环在长轨迹下必然坍塌

在标准的同步 GRPO 循环中，Actor 推理引擎必须等待同一批 Prompt 下的全部 $G$ 条轨迹生成完毕，再统一交由 Verifier 打分并进入 Trainer 更新：

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q, \{o_i\}_{i=1}^G} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\left( r_{i,t}(\theta) \hat{A}_i,\; \text{clip}\big(r_{i,t}(\theta), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}\big) \hat{A}_i \right) \right]
$$

其中组内相对优势 $\hat{A}_i = \frac{R_i - \text{mean}(\{R_j\})}{\text{std}(\{R_j\})}$，重要性采样比 $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$。

假设 batch 内 95% 的轨迹在 4K tokens 结束，而 2% 的轨迹延伸至 32K tokens，那么在同步屏障（Barrier）前，超过 85% 的 Rollout GPU 都在空转等待那几条长尾巴。

## 2. 异步 Dataflow 与 Partial Rollout 调度

为了消除长尾气泡，工业界 RL Infra 普遍走向 **Disaggregated Async Dataflow** 架构：Rollout 池、Verifier/Sandbox 池与 Trainer 池解耦为持续流动的异步流水线，并引入 **Partial Rollout** 机制。

| 架构模式 | GPU 利用率 | 策略偏移度（Staleness） | 工程复杂度 | 核心风险 |
| :--- | :--- | :--- | :--- | :--- |
| 同步 Colocated | 低（受长尾锁死） | `0`（严格 On-Policy） | 低 | 长轨迹下 Rollout 空泡严重 |
| One-Step Async Pipeline | 中高 | `1` 步延迟 | 中 | 权重广播瞬间阻塞推理请求 |
| 全异步 + Partial Rollout | 极高（接近持续满载） | 可控上界 $\Delta v \le K$ | 高 | 跨版本 KV Cache 失效与重要性修正 |

### Partial Rollout 的关键边界条件

当某条长轨迹尚未生成 `<eos>` 时，恰好到达了策略版本切换窗口（版本从 $v$ 升至 $v+1$）：

1. **暂停并落盘中间轨迹**：保留已生成的 token 序列与对应的 `behavior_logprobs`。
2. **版本更新后继续续写**：用新权重 $v+1$ 对前缀做一次 Prefill 恢复 KV Cache，继续生成剩余部分。
3. **显式记录每段 token 的生成版本号**：训练计算 Importance Ratio 时，严格对齐分母上的行为策略 $\pi_{\text{behav}}$，并对超出最大陈旧度 $\Delta v > K$ 的样本触发丢弃或 Clip-Higher 保护。

```python
from dataclasses import dataclass

@dataclass
class TrajectoryChunk:
    prompt_id: str
    tokens: list[int]
    behavior_logprobs: list[float]
    policy_version: int
    is_finished: bool

def should_accept_sample(chunk: TrajectoryChunk, current_version: int, max_staleness: int = 2) -> bool:
    """控制异步 RL 队列中的最大策略陈旧度，防止梯度方向漂移。"""
    staleness = current_version - chunk.policy_version
    return staleness <= max_staleness and len(chunk.tokens) > 0
```

## 3. 训推一致性：被低估的隐性杀手

即使在同步模式下，很多 RL 训练到中期出现 Entropy 骤降或 Reward 震荡，根因往往不是算法超参，而是 **Rollout 引擎（vLLM / SGLang）与训练框架（Megatron / FSDP2）之间的 logprob 数值不一致**。

常见偏差来源按排查优先级排序：

1. **Tokenizer 与 Chat Template 边界差异**：特殊 token（如 `<think>`、`</think>`）前后是否多插入空格或换行，导致 Prefill 与 Train 的 token ID 错位。
2. **推理量化与算子精度不对称**：Rollout 开启 FP8 KV Cache 或不同版本的 FlashAttention 核，在长序列累积下使 $\log \pi_{\text{infer}} - \log \pi_{\text{train}}$ 出现系统性偏移。
3. **MoE Routing 边界翻转**：微小数值误差导致 Top-$k$ 门控在临界 token 处选了不同 Expert，瞬间放大重要性采样比 $r_{i,t}$。

> [!WARNING] 训推数值校验建议
> 在启动任何大规模 RL 实验前，先固定一条真实长轨迹，把推理引擎吐出的逐 token `logprobs` 和训练引擎前向重算的 `logprobs` 做全量 Diff。**中位绝对误差未压到 `1e-3` 量级以内，不要轻易归因给算法本身。**
