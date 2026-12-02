---
title: "从 FlashAttention 到 KV Cache 前缀复用：大模型推理的访存优化"
subtitle: "梳理 HBM 带宽墙、Online Softmax、MLA 压缩与 RadixAttention 前缀复用的工程主线"
date: "2026-11-09"
updated: "2026-11-15"
category: "inference-kernel"
keywords: ["FlashAttention", "KV Cache", "MLA", "RadixAttention"]
summary: "大模型推理优化看似门派众多：Kernel 融合、PagedAttention、RadixAttention 前缀缓存、MLA、PD 分离。如果回到硬件访存层次结构，它们其实都在解决同一个本质矛盾：算力过剩与 HBM 带宽稀缺。"
featured: false
---

在现代 GPU 上，FP16/BF16 Tensor Core 算力每两年翻倍，但 HBM 显存带宽的增长远慢于算力。结果是：**Prefill 阶段往往受限于算力（Compute-Bound），而 Decode 阶段几乎完全受限于 HBM 访存带宽（Memory-Bound）。**

## 1. 算术强度视角下的 Prefill 与 Decode

对于单次 Decode 步（batch size 为 $B$，历史上下文长度为 $S$），每生成一个新 token，都需要把全部权重与历史 KV Cache 从 HBM 搬进片上 SRAM。其算术强度（Arithmetic Intensity）为：

$$
\text{AI}_{\text{decode}} = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}} \approx \frac{2 B \cdot (N_{\text{params}} + 2 L d S)}{b \cdot (N_{\text{params}} + 2 L B d S)}
$$

当硬件的脊点算术强度（Ridge Point）达到 $\sim 295\text{ FLOPs/Byte}$（如 H100 SXM BF16 对比 3.35 TB/s HBM3 带宽）时，小 batch Decode 的算术强度往往只有个位数，Tensor Core 超过 90% 的周期都在等待数据搬运。

## 2. FlashAttention 的核心：用片上 SRAM 消除 $O(N^2)$ HBM 往返

标准 Attention 之所以慢，不是因为矩阵乘多，而是因为把 $N \times N$ 的中间注意力分数矩阵 $S = QK^\top$ 与 $P = \text{softmax}(S)$ 反复写回再读出 HBM。FlashAttention 通过分块（Tiling）与 Online Softmax，把 HBM 访问量压低到：

$$
\Theta\!\left(\frac{N^2 d^2}{M}\right)
$$

其中 $M$ 是片上 SRAM 容量。其精髓在于维护每个分块的局部最大值 $m_i$ 与归一化分母 $\ell_i$，使输出可以在线递推修正而无需看到完整一行：

```python
import triton
import triton.language as tl

@triton.jit
def online_softmax_update(m_prev, l_prev, acc_prev, s_block, v_block):
    """在片上 SRAM 内增量更新 Online Softmax 统计量，避免写回 HBM。"""
    m_curr = tl.maximum(m_prev, tl.max(s_block, axis=1))
    alpha = tl.exp(m_prev - m_curr)
    p_block = tl.exp(s_block - m_curr[:, None])

    l_curr = l_prev * alpha + tl.sum(p_block, axis=1)
    acc_curr = acc_prev * alpha[:, None] + tl.dot(p_block.to(v_block.dtype), v_block)
    return m_curr, l_curr, acc_curr
```

## 3. 结构级与系统级协同：MLA 与 RadixAttention 前缀缓存

如果说 FlashAttention 优化的是**单次计算内的访存路径**，那么模型侧的 **Multi-Head Latent Attention（MLA）** 与引擎侧基于基数树（Radix Tree）实现的 **RadixAttention 前缀缓存**，则是从源头削减必须搬运的字节总量：

| 优化层级 | 代表机制 | 直接缩减目标 | 对推理指标的主要收益 |
| :--- | :--- | :--- | :--- |
| 算子层（Kernel） | FlashAttention / FlashDecoding | 中间矩阵 HBM 读写 | 降低长上下文 TTFT 与显存峰值 |
| 结构层（Model） | GQA / MLA 低秩压缩 | 单 token KV Cache 体积 | 显著抬升最大并发 Batch Size |
| 缓存与调度层（KV Cache） | SGLang RadixAttention / vLLM Automatic Prefix Caching | 重复系统提示与多轮前缀计算 | Agentic 多轮调用 TTFT 降低 5x+ |
| 集群层（Serving） | Prefill-Decode 分离（PD Disagg） | 消除长 Prefill 对 Decode 的抢占 | 稳定 TPOT P99 尾延迟 |

### 为什么前缀 KV Cache 复用在 Agent 场景下价值倍增

在多轮 Agentic Workflow 与 RL Rollout 中，成百上千条请求共享同一段系统提示词、工具 Schema 与前几轮对话历史。SGLang 通过基数树（Radix Tree）数据结构组织和管理 KV Cache 块，并配合 LRU 淘汰策略，让新请求到达时只需沿着树做前缀匹配，即可零计算直接命中已有 KV 块，把 TTFT 从秒级压缩到数十毫秒。

## 4. 工程判断原则

做推理性能优化时，先用屋顶线（Roofline）定位当前算子落在左侧（带宽受限）还是右侧（算力受限）。**处于带宽受限区时，减少 1 字节的 HBM 访问，价值远大于省下 100 次片上浮点运算。**
