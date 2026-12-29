---
title: "算子确定性与 Batch Invariance 内核：浮点归约序、vLLM/SGLang 与 DeepSeek-V4 实现"
subtitle: "temperature=0 输出分叉的内核根因、RMSNorm、GEMM、Split-KV 与滑窗块并集偏差分析，以及开源推理栈与 RL 训推对齐实现"
date: "2026-12-23"
updated: "2026-12-29"
category: "hardware-kernel"
keywords: ["Batch Invariance", "FlashAttention", "vLLM", "SGLang", "训推一致性"]
summary: "即使将采样温度设为 0，大语言模型推理在 Continuous Batching 与前缀缓存下仍会出现输出分叉。本文给出确定性与 Batch Invariance 的四层定义和九项内核根因，分析 RMSNorm、GEMM、Split-KV 与滑窗块并集偏差，对比 Thinking Machines Lab、vLLM、SGLang、DeepSeek-V4 与 TBIK 实现，并讨论 RL 训推逐比特对齐下的 MoE 路由边界与吞吐权衡。"
featured: false
---

在贪婪解码 `temperature = 0` 下，把同一条 prompt 连续发给在线推理服务，返回文本仍可能出现分叉。很多排障结论将其归因于「GPU 并发执行加上浮点加法不满足结合律」。这个判断漏掉了关键环节。标准 Transformer 前向计算中很少存在竞争写入的 `atomicAdd`，只要两次调用的输入张量与 batch shape 完全一致，绝大多数 GPU 算子本身都是单次运行可复现的。

在线服务中 `temperature = 0` 失效的直接原因，是底层算子缺少 **Batch Invariance**。推理引擎会随并发流量动态拼批、按预算切分 Chunked Prefill，并在命中前缀缓存（Automatic Prefix Caching, APC / RadixAttention）后缩短本次送入算子的 Query 长度。一旦张量形状、切块边界或物理页表顺序变化，吞吐优先的内核就会切换分核策略、归约分块或累加模板。在 IEEE-754 浮点非结合律下，同一个逻辑 token 走过不同的归约树，在半精度下产生逐比特偏差。只要某一步 `argmax` 附近前两名候选 token 的 logit 差值小于这点舍入误差，自回归生成就会从此分叉。

> [!NOTE] 本文符号约定与上游核验基线
> 全文按单请求与批处理视角展开：$B$ 表示 batch size，$M$ 表示当前前向步的活跃 Query token 总数，$K$ 与 $N$ 分别表示矩阵乘的归约维与输出维。$L_{\mathrm{kv}}$ 表示注意力可见历史键值长度，$B_r, B_c$ 分别表示 FlashAttention 的 Query 与 KV 分块大小。
>
> 文中引用的框架开关、模块路径与实测数据均核验自公开一手基线：
> - Thinking Machines Lab 博客（2025-09-10）及 [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops)（`main` @ `f22b1fbe`，2025-11-04）。
> - [`vllm-project/vllm`](https://github.com/vllm-project/vllm)（`docs/features/batch_invariance.md` @ `bb010d53`，2026-12-17，以及 `vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`，2026-12-18）。
> - [`sgl-project/sglang`](https://github.com/sgl-project/sglang)（`docs/docs/advanced_features/deterministic_inference.mdx` 与 `python/sglang/srt/batch_invariant_ops/` @ `9d16b6be`，2026-12-22）。
> - DeepSeek-V4 技术报告（`arXiv:2606.19348`，2026-04-26）第 3.3 节。
> - TBIK 论文（`arXiv:2511.17826`，ICML 2026）及 [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility)（`main` @ `09ed20f0`，2026-05-29）。

---

## 1. 数值一致性的四个层级与触发场景

精度验收、服务回归和强化学习 RL 训推对齐经常共用「确定性」一词，但它们要求的约束强度不同。混淆不同层级，容易出现单算子复现测试全部通过、线上开启前缀缓存或运行分布式 RL 时却持续偏差的问题。

### 1.1 四层一致性定义与验收边界

在特定硬件平台上，从单算子到整网执行路径，数值一致性可分为四个递进层级：

![算子精度、单次运行确定性、Batch Invariance 与整网训推逐比特一致的四层递进关系与根因边界](./assets/determinism-batch-invariance-hierarchy.svg)

各层级的比较对象、前置条件与验收标准如下表所示：

| 层级 | 定义名称 | 比较对象与前置条件 | 验收标准 | 典型破坏源 |
| :--- | :--- | :--- | :--- | :--- |
| Level 0 | **算子精度（Precision）** | 指定 dtype、功能分支与输入范围，将算子输出与 FP32/FP64 参考实现对比 | 最大绝对/相对误差或余弦相似度满足阈值 | 低精度缩放溢出、缺少 Safe Softmax |
| Level 1 | **确定性计算（Run-to-Run Determinism）** | 固定输入张量数值、形状、初始状态与执行环境，对同一路径多次重复执行 | 各次输出**逐比特一致**（0 bit 差异） | 反向传播 `atomicAdd` 竞争、未定序异步归约 |
| Level 2 | **Batch Invariance** | 保持对应 token 的输入数值、可见前缀、位置与 Mask 语义等价，改变 batch size、样本槽位、分段长度或页表排布 | 对应 token 的输出张量**逐比特一致** | 动态 Split-K/Split-KV、按长度切模板、块级窗口并集跳过 |
| Level 3 | **训推一致性（Train-Infer Consistency）** | 模型权重与逻辑输入等价，对比推理引擎 Rollout 前向与训练框架前向的对应输出（尤其是 `log_prob`） | 对应 token 的 logits 与 `log_prob` 逐比特一致（$\mathrm{KL} = 0$） | TP/EP/CP 并行拓扑不一致、算子栈或精度差异、未对齐的 MoE 路由/专家核 |

> [!IMPORTANT] 算子边界与整网边界的分工
> Level 1 与 Level 2 属于**单算子契约**，可以在单算子单元测试中独立验证。Level 3 属于**整网系统契约**。即使每个单算子都满足 Batch Invariance，不同并行切分（例如训练 FSDP `TP=1`、推理 `TP=4`）、不同 Attention 实现，或未对齐的 MoE Router 与专家内核，仍会引发整网训推偏差。

### 1.2 暴露 Batch Invariance 问题的七类场景

在在线服务与 RL Rollout 中，同一个逻辑 token 会在七类常见场景下以不同的输入形状或内存布局进入算子：

| 场景类别 | 典型调用变化 | 比对对象与语义等价前提 |
| :--- | :--- | :--- |
| **batch 间拆分与合并** | batch size $B=8$ 拆成两次 $B=3$ 与 $B=5$ 调用 | 按样本索引还原对应关系，逐比特比对每个样本的输出 |
| **batch 样本位置置换** | 同一批中样本 A 与样本 B 交换槽位顺序 | 比较同一样本、同一逻辑位置的 token 输出 |
| **Chunked Prefill** | 单条 $7\text{K}$ 序列拆成 $4\text{K}$ 与 $3\text{K}$ 两段调用 | 后一段保留完整历史 KV，且位置编码与因果 Mask 等价 |
| **前缀缓存增量（APC / Radix）** | 首次全量输入 $384+16$ token，二次命中前 $384$ 缓存并仅输入末尾 $16$ 个 Query token | 比对末尾 $16$ 个对应 token 的输出 |
| **共享前缀、不同总长** | 请求 A（$377$ token）与请求 B（$458$ token）共享前 $256$ token，对比「先 A 后 B 复用缓存」与「直接全量算 B」 | 共同前缀 $256$ token 与后续 $202$ token 均需逐比特一致 |
| **上下文并行（CP）切分** | 对比 `CP=1` 全序列输入与 `CP=4` 下单 Rank 局部 KV 切片 | 还原全局 token 位置，且各 Rank 可见 KV 内容完全等价 |
| **KV 物理页表重排** | PagedAttention 中逻辑 KV 内容相同，但 `block_table` 物理页地址分别为升序与逆序/乱序 | 逻辑映射等价，检验物理寻址是否改变 KV 累加顺序 |

以前缀缓存 APC 为例。假设前缀缓存按 128 token 分页，用户连续两次发送相同 prompt `A + B + C`，其中 `A + B` 占满整数页，`C` 不足一页。第 1 次调用未命中缓存，算子接收整条序列 `A + B + C`，Query 长度为 $\operatorname{len}(A+B+C)$。第 2 次调用命中 `A + B` 缓存，推理引擎复用历史 KV 并只把未命中的 `C` 送入算子，Query 长度降为 $\operatorname{len}(C)$。

两次调用中，`C` 内每个 token 看到的可见 KV、位置索引与因果掩码完全相同，但送入 Attention 与 Linear 的第一维 $M$ 缩小了一个量级。Batch Invariance 要求：第 1 次输出末尾的 $\operatorname{len}(C)$ 个 token，与第 2 次全部 $\operatorname{len}(C)$ 个 token 的输出必须逐比特一致。

---

## 2. 浮点非结合律与 batch shape 改写归约树的机制

### 2.1 IEEE-754 舍入与最小可复现实验

IEEE-754 浮点数只保留有限位宽的尾数，FP32 为 23 位显式尾数，BF16 仅 7 位。每次加法都需要把较小操作数的尾数右移以对齐指数再舍入，因此浮点加法不满足结合律：

$$
(a \oplus b) \oplus c \neq a \oplus (b \oplus c)
$$

其中 $\oplus$ 表示带舍入的浮点加法。在 FP32 中取 $a = 10^{7}$、$b = -10^{7}$、$c = 0.25$。先算 $(a \oplus b) \oplus c$ 会得到 $0.25$。若先算 $a \oplus c$，指数差距过大会使 $c$ 在对齐尾数时被舍去，最终 $(a \oplus c) \oplus b$ 变为 $0.0$。

在大模型前向计算中，把这条性质放大为实际输出分叉的，是**归约树随 batch shape 动态切换**。下面这段 PyTorch 脚本把同一行输入分别放入 $M=1$ 小 batch 路径和 $M=2048$ 大矩阵乘路径调用 `torch.mm`，并对比第 0 行输出：

```python title="repro_batch_invariance_mm.py"
import torch


def check_mm_batch_invariance(device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> float:
    batch_size, dim = 2048, 4096
    a = torch.linspace(-10.0, 10.0, batch_size * dim, device=device, dtype=dtype).reshape(
        batch_size, dim
    )
    b = torch.linspace(-1.0, 1.0, dim * dim, device=device, dtype=dtype).reshape(dim, dim)

    # 路径 1：单条样本调用（M = 1，底层倾向启用 Split-K 或小 M 模板）
    out_single = torch.mm(a[:1], b)
    # 路径 2：大批量调用后切出第 0 行（M = 2048，底层切换为大 Tile 模板）
    out_batched = torch.mm(a, b)[:1]

    max_abs_diff = (out_single.float() - out_batched.float()).abs().max().item()
    bit_equal = torch.equal(out_single, out_batched)
    print(f"dtype={dtype}, bit_equal={bit_equal}, max_abs_diff={max_abs_diff:.6e}")
    return max_abs_diff
```

在标准 CUDA / cuBLAS 环境下，`out_single` 和 `out_batched` 计算的是同一行点积，却几乎总会打印 `bit_equal=False`，BF16 下的最大绝对误差可达 $10^{-2}$ 量级。这点偏差经过数十层残差、RMSNorm 与 Softmax 传递后，足以翻转贪婪解码的最高分 token。

### 2.2 三类九项算子根因分类法

单算子层面破坏 Batch Invariance 的根因遵循同一机制。**输入形状或物理布局改变后，内核会切换切分、模板或访存路径，使同一个 token 走过不同的浮点归约树。**

```mermaid
%% caption: 运行时 batch shape 与页表变化如何经由内核调度改写归约树并引发贪婪解码 token 翻转
flowchart LR
    A["动态 batch size / Chunked Prefill / APC / 页表排布"] --> B["内核自适应分派 (Tile / Split-K / Split-KV / 模板阈值)"]
    B --> C["同一 token 经历不同的浮点归约树与重缩放次数"]
    C --> D["IEEE-754 尾数舍入路径分叉 (ULP 级偏差)"]
    D --> E["多层残差与 Softmax 放大偏差"]
    E --> F["Argmax 边界翻转或 RL log_prob 偏移"]
```

落到具体内核排查点，触发项分布在三个层面，共九类：

| 编号 | 风险层面 | 具体内核行为 | 破坏逐比特一致性的机制 |
| :--- | :--- | :--- | :--- |
| **R1** | 切分与边界 | 归约起点或遍历顺序随形状/并行切分偏移 | 改变局部归约的起点与分段对齐方式（如 CP 局部 KV 切片） |
| **R2** | 切分与边界 | 归约轴分块大小（$B_K$ 或 $B_c$）随形状变化 | 改变分段累加边界，等价于重排加法括号 |
| **R3** | 切分与边界 | 核间（Inter-SM / Inter-CTA）基本块划分随形状动态调整 | 同一 token 归属的计算单元与调度拓扑变化 |
| **R4** | 切分与边界 | 核内（Intra-CTA / Warp）归约分段随形状变化 | 线程束内或片上缓冲区的分段归约顺序漂移 |
| **R5** | 切分与边界 | 跨核切分归约轴（Split-K / Split-KV / Split-Reduction） | 切分数随 batch size 动态增减，二次归并的输入项数与顺序随之改变 |
| **R6** | 算法与模板 | Softmax / ReduceSum 按实际调用长度切换归约模板 | 例如尾块长度 `< 512` 与 `>= 512` 落入两套求和算法，累加序不同 |
| **R7** | 算法与模板 | 逐块重缩放或数值补偿次数随参与块数变化 | 块级窗口并集多扫入一个全 `-inf` KV 块时，触发额外状态更新或补偿 |
| **R8** | 算法与模板 | 主内核按 $(M, N, K)$ 启发式切换模板 | 不同模板的指令排布、片上累加粒度或 Tensor Core 映射不同 |
| **R9** | 搬运与寻址 | 非连续页表的合并搬运按物理地址重排读取顺序 | `block_table` 非升序时合并 DMA 反转逻辑 KV 遍历顺序，改写累加序 |

R1–R8 来自**形状驱动的自适应分派**，R9 来自**物理地址驱动的搬运合并**。仅在固定序列长度下扫描不同 batch size 测不出 R6、R7 和 R9。测试集必须覆盖前缀缓存命中、尾块阈值、上下文并行和乱序页表。

---

## 3. 核心算子分析：RMSNorm、GEMM 与 Attention

Thinking Machines Lab 在 2025 年 9 月指出，标准 LLM 前向中执行跨元素归约的算子主要是三类：**RMSNorm**、**矩阵乘 GEMM / MatMul** 和 **Attention**。开启张量并行时，还需纳入 **All-Reduce / Reduce-Scatter**。只要将这几类算子的归约树固定为 batch-invariant 结构，整条前向链路就能实现逐比特 Batch Invariance。

### 3.1 RMSNorm 与 GEMM：从动态切分到固定归约序

![RMSNorm 动态切分归约与数据并行行归约对比，以及 GEMM 动态 Split-K 与固定分段顺序累加策略对比](./assets/batch-invariant-rmsnorm-gemm-strategies.svg)

#### RMSNorm 的 batch-invariant 策略

RMSNorm 对每个 token 向量 $\mathbf{x} \in \mathbb{R}^{D}$ 沿隐藏维计算均方根：

$$
\operatorname{RMS}(\mathbf{x}) = \sqrt{\frac{1}{D} \sum_{i=1}^{D} x_i^2 + \varepsilon}, \qquad \mathbf{y} = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})} \odot \mathbf{w}
$$

在默认吞吐策略下，batch size $B \ge 256$ 等大 batch 场景按数据并行分配 1 个 CTA 处理一行。解码步的 $B$ 远小于 SM 数量时，例如 H100 上 $B = 4$ 对比 132 个 SM，部分内核会切到 **Split-Reduction**，把同一行拆给多个 CTA 并行求平方和再归并。同一行在 $B=4$ 和 $B=256$ 下因此走了两棵不同的求和树。

batch-invariant 策略统一采用**数据并行行归属**，由 1 个 CTA 独占 1 行。CTA 内按固定向量宽和固定 Warp 归约树在 FP32 中累加 $\sum x_i^2$，完全不随 $B$ 改变。由于 RMSNorm 在整网总耗时中占比很低，小 batch 下放弃这部分 SM 并行度对端到端延迟影响极小。

#### GEMM 的固定分块与固定分段 Split-K

矩阵乘 $C_{mn} = \sum_{k=1}^{K} A_{mk} B_{kn}$ 占大模型计算主体，也是最常违反 Batch Invariance 的算子。传统 cuBLAS 会随活跃 token 数 $M$ 动态切换分块 $(B_M, B_N, B_K)$，并在小 $M$ 解码步启用 **Split-K** 或 **Stream-K**，把 $K$ 维拆给多个 SM 并行累加。

工程上主要有两条 batch-invariant GEMM 路线。第一条是**固定分块并禁用动态 Split-K**。Thinking Machines Lab 的 `batch_invariant_ops` 通过 `torch.Library` 拦截 `torch.mm` 与 `torch.addmm`，所有形状统一运行固定 $B_K$ 与固定内循环顺序的 Triton Persistent MatMul，内核吞吐比 cuBLAS 低约 20%。DeepSeek-V4 则用自研 **DeepGEMM** 替换 cuBLAS，在主路径关闭 Split-K，通过底层调度优化追平性能。

第二条是**固定分段数 $S$ 的双路径同序累加**。解码阶段的 `down_proj`、`o_proj` 属于大 $K$、小 $N$ 瘦矩阵，小 $M$ 下直接禁掉 Split-K 会造成大量 SM 闲置。vLLM PR `#75082`（`vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`）与 SGLang 的 `_segmented_matmul_kernel` / `_segment_reduce_kernel` 只针对这类 K-heavy 形状开启固定分段 Split-K。其他形状保持 `split_k = 1`，避免 Prefill 双累加器增加寄存器压力。无论 $M$ 大小，内核都将 $K$ 维固定划分为 $S$ 个等长段 $\mathcal{K}_0, \dots, \mathcal{K}_{S-1}$。

解码小 $M$ 路径采用两阶段 Split-K：第一阶段由多个 CTA 并行计算每段 $\mathcal{K}_s$ 的 FP32 局部和，第二阶段不使用原子加，严格按 $s = 0, 1, \dots, S-1$ 顺序求和。Prefill 大 $M$ 路径采用单阶段 Persistent Kernel，在核内显式编写外层 `for seg in range(S)` 与局部累加器 `seg_acc`，按同样顺序执行 `accumulator += seg_acc` 合并。

下面这段 Python 骨架展示了两条路径在数值和比特层面为何等价：

```python title="segmented_split_k_equivalence.py"
import torch


def prefill_single_pass_segmented(a: torch.Tensor, b: torch.Tensor, segments: int) -> torch.Tensor:
    """大 M 预填充：单 Kernel 内按固定 segments 分段累加，与解码 Split-K 归约序逐比特一致。"""
    k_dim = a.shape[1]
    assert k_dim % segments == 0
    seg_k = k_dim // segments
    acc = None
    for s in range(segments):
        sl = slice(s * seg_k, (s + 1) * seg_k)
        # 每段内部独立 FP32 累加，再按固定顺序 0..segments-1 合并
        seg_acc = torch.matmul(a[:, sl].float(), b[sl, :].float())
        acc = seg_acc if acc is None else acc + seg_acc
    return acc.to(a.dtype)


def decode_two_pass_split_k(a: torch.Tensor, b: torch.Tensor, segments: int) -> torch.Tensor:
    """小 M 解码：第一阶段并行计算 segments 份局部和，第二阶段按固定顺序 0..segments-1 归约。"""
    k_dim = a.shape[1]
    assert k_dim % segments == 0
    seg_k = k_dim // segments
    partials = [
        torch.matmul(a[:, s * seg_k : (s + 1) * seg_k].float(), b[s * seg_k : (s + 1) * seg_k, :].float())
        for s in range(segments)
    ]
    acc = partials[0]
    for s in range(1, segments):
        acc = acc + partials[s]
    return acc.to(a.dtype)
```

`SEGMENTS` 只依赖静态权重形状 $(N, K)$，不看运行时 batch size $M$。Decode 与 Prefill 因此固定在同一套加法括号序上：

$$
C_{mn} = \left(\cdots\left(\left(P_0 \oplus P_1\right) \oplus P_2\right) \cdots \oplus P_{S-1}\right), \qquad P_s = \sum_{k \in \mathcal{K}_s} A_{mk} B_{kn}
$$

### 3.2 Attention Split-KV：切分数策略与固定切块大小

Attention 满足 Batch Invariance 的难度高于 GEMM。Online Softmax 不仅沿 $K, V$ 维做乘加，还要在 KV 块之间递推维护滚动最大值 $m$、分母 $\ell$ 与重缩放系数 $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$。完整递推见站内 [Safe Softmax、Online Softmax 与 FlashAttention 分块推导](/post/online-softmax-flashattention-tiling-and-mask-nan)。

![Attention 切分数策略与固定切块大小 Split-KV 机制对比，以及 TBIK 跨张量并行维度统一二叉树归约拓扑](./assets/batch-invariant-attention-fixed-split.svg)

长上下文解码阶段，仅靠 batch 与 Head 维无法填满上百个 SM。FlashDecoding 这类内核因此引入 **Split-KV**，将 KV 序列分给多个线程块并行计算 Online Softmax，再由合并内核用 Log-Sum-Exp（LSE）汇总。不同切分策略的数值一致性差异很大。

#### 按切分数拆分（动态与固定切分数均会漂移）

传统 FlashDecoding 与 FlashInfer 平衡调度会根据当前并发 batch size $B$ 动态选取总切分数 $S_{\mathrm{splits}}$，例如 $B=1$ 切 16 份、$B=8$ 切 2 份。每份长度 $\lceil L_{\mathrm{kv}} / S_{\mathrm{splits}} \rceil$ 随 $B$ 变化，LSE 合并边界随之漂移。

即使把切分数 $S_{\mathrm{splits}}$ 固定为常量（Fixed Split-Count，例如固定切 4 份），也仍然不够。Thinking Machines Lab 给出了一个直接算例：当 $L_{\mathrm{kv}} = 1000$ 时，固定切 4 份会产生 4 个长度 250 的分片。只要可见总长因 Chunked Prefill 或前缀缓存变化，每片边界就会偏移，无法与按固定 $B_c$ 分块的 Prefill 对齐。

#### 固定切块大小（Fixed Split-Size）

Thinking Machines Lab、vLLM 与 SGLang 改为**锁定每片 KV 长度** $C_{\mathrm{kv}}$，例如每 256 token 划一片。长度 1000 始终拆成 `256 + 256 + 256 + 232`。无论 $B = 1$ 还是 $B = 64$，也不管前缀缓存命中多长，历史 KV 都在相同绝对偏移处切分，合并内核按固定块序归并部分 LSE 与输出。

#### 双内核同序波次填充（DeepSeek-V4）

完全放弃跨 SM Split-KV 会让解码尾波 Final Partially-Filled Wave 出现波次量化 Wave Quantization。DeepSeek-V4 技术报告第 3.3 节采用**双内核解码**。满载波次走单 SM 核独立计算整条序列以保吞吐。未填满的尾波走多 SM 核，借由 Hopper/Blackwell 线程块簇 Thread Block Cluster 的**分布式共享内存 DSMEM** 交换中间结果，同时让多 SM 核的累加顺序与单 SM 核逐比特一致，降低尾波延迟。

此外，开启 Prefix Caching（APC / RadixAttention）或 Chunked Prefill 时，Attention 需要同时读取缓存页表中的历史 KV 与当前步新算的 KV。如果内核把历史缓存与新 KV 拆成两段独立循环，只要命中缓存长度不是 $B_c$ 的整数倍，拼接处的 KV 块边界就会与全量 Prefill 错位。通用做法是**先把当前步新算的 $K, V$ 写回 KV Cache 页表，再让 Attention 内核按统一的绝对位置分块读取完整 KV**。

### 3.3 滑动窗口与前缀缓存边界：块级并集跳过、CP 偏移与页表寻址

关闭动态 Split-KV 并固定主循环模板后，Attention 算子仍存在四类容易遗漏的边界条件。其中最反直觉的一类出现在**滑动窗口注意力 Sliding Window Attention（SWA）叠加前缀缓存 APC** 时。

![滑动窗口注意力与前缀缓存叠加时，q=256 块级窗口并集遍历 3 个 KV 块与 q=1 增量调用遍历 2 个 KV 块引发同一 token 逐比特分叉的完整算例](./assets/sliding-window-block-union-divergence.svg)

看一组可直接手算的参数：总 KV 长度 $L_{\mathrm{kv}} = 2100$，滑动窗口大小 $512$，位置 $p$ 的 Query 可见区间为 $[p - 511, p]$，算子内部 Query 分块 $B_r = 256$、KV 分块 $B_c = 512$。长度 2100 的 KV 固定分成 5 块：Block 0 为 $[0, 512)$，Block 1 为 $[512, 1024)$，Block 2 为 $[1024, 1536)$，Block 3 为 $[1536, 2048)$，Block 4 为 $[2048, 2100)$。

聚焦末尾同一个 token，逻辑位置 $p = 2099$。它的单 token 窗口固定为 $[2099 - 511, 2099] = [1588, 2099]$。对比两次调用：

| 调用方式 | 当前 Query 块范围 | 块级窗口并集 | 并集起点所在 KV 块 | 跳过的 KV 块 | 实际遍历的 KV 块 | Token 2099 经历的块循环次数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Call A（全量 / 分块 Prefill，$q = 256$）** | $[1844, 2099]$ | $[1844 - 511, 2099] = [1333, 2099]$ | Block 2 $[1024, 1536)$ | Block 0, 1 | **Block 2, 3, 4** | **3 次** |
| **Call B（APC 缓存命中，$q = 1$）** | $[2099, 2099]$ | $[2099 - 511, 2099] = [1588, 2099]$ | Block 3 $[1536, 2048)$ | Block 0, 1, 2 | **Block 3, 4** | **2 次** |

Token 2099 在两次调用里的逻辑掩码完全相同，但 Call A 按整个 Query 块 $[1844, 2099]$ 的窗口并集判断是否跳过，将 Token 2099 拉进了 **Block 2** 的循环。

#### 块级窗口并集引发的两类误差

第一类误差来自全 `-inf` 块的额外状态更新或逐块补偿。在 Block 2 中，Token 2099 的注意力分数全被 Mask 为 $-\infty$，数学贡献为 0。但如果内核在每个遍历到的 KV 块上做逐块精度补偿、用 `-FLT_MAX` 等有限哨兵代替 $-\infty$，或无条件执行重缩放，3 块循环就会比 2 块循环多出一次 $10^{-6}$ 量级的扰动。最终导致 $O_A(2099) \neq O_B(2099)$。修复方法是关闭依赖迭代块数的逐块补偿，并确保标准 Online Softmax 遇到全 Mask 块时零副作用跳过，不改写 $(m, \ell, O)$ 状态，参见 [全 Mask NaN 防护机制](/post/online-softmax-flashattention-tiling-and-mask-nan)。

第二类误差来自跨块交界处的归约边界漂移。对于同一 Query 块中窗口恰好跨过 $1536$ 的其他 token，或切分改变了 KV 块起点的场景，有效键值会落入不同的 Online Softmax 迭代轮次。此时即便标准 Online Softmax 也会因浮点非结合律分叉。

#### 尾块长度触发 Softmax 归约模板切换（R6）

部分向量库会按当前块实际长度切换模板，例如 KV 块 `< 512` 走通用 ReduceSum、`>= 512` 走向量归约模板。两次调用只差 1 个 token，例如 `kv = 2047` 对比 `kv = 2048`（尾块 511 对比 512），共同前缀就会在最后一块落入两套求和算法。batch-invariant 模式下应固定内部归约块长，例如统一按 $256$ 分块，锁定单一模板。

#### 上下文并行（CP）下的局部 KV 起点偏移（R1/R2）

训练开启 `CP=4` 运行 $16384$ 长度序列时，Rank 1 负责全局 Query $[4096, 8192)$。若滑窗向前看 $2047$ 个 token，省通信的做法通常只拉取局部 KV $[2049, 8192)$。算子如果从局部下标 `0` 即全局 `2049` 起按 $B_c = 512$ 分块，块边界 `2049, 2561, ...` 会和 `CP=1` 的 `2048, 2560, ...` 整体错开 1 个 token。模型侧与算子侧需要配合：把局部 KV 起点向左补齐到全局 $B_c$ 整数倍 `2048`，将多取的 1 个 token 置为 Mask，并传入全局对齐偏移。

#### PagedAttention 非升序页表的合并搬运倒序（R9）

为减少 DMA 次数，部分 PagedAttention 内核会把相邻两个逻辑 KV 页合并为一次带 `srcStride` 的跨步搬运，取两页中较小的物理地址作为起点。硬件指令通常要求 `srcStride >= 0`。一旦 `block_table` 中出现逆序物理页 `addr1 > addr2`，合并搬运会先将后一个逻辑页搬进片上缓存，再搬前一个，反转 KV 累加顺序并造成约 $10^{-3}$ 量级的偶发误差。batch-invariant 模式下检测到 `addr1 > addr2` 时，放弃合并并按逻辑顺序分两次搬运即可。

---

## 4. 开源框架与内核方案：Thinking Machines Lab、vLLM、SGLang、DeepSeek-V4 与 TBIK

从 2025 年秋季原型落地到 2026 年底，vLLM、SGLang、DeepSeek-V4 与 TBIK 各自依据硬件和并行约束，实现了对应的 batch-invariant 内核方案。

### 4.1 Thinking Machines Lab 与 vLLM / SGLang 工程栈对比

![vLLM VLLM_BATCH_INVARIANT=1 与 SGLang --enable-deterministic-inference 端到端 batch-invariant 推理栈及其向 RL 训练回环的对齐接口](./assets/vllm-sglang-batch-invariant-stack.svg)

Thinking Machines Lab 在 2025 年 9 月开源了 `batch_invariant_ops`（`f22b1fbe`）。它通过 `torch.Library` 拦截 `torch.mm`、`torch.addmm`、`torch.log_softmax` 与 `torch.mean` 等算子，替换为 batch-invariant Triton 内核。在 vLLM 概念验证中，团队对 `Qwen3-235B-A22B-Instruct-2507` 在 `temperature = 0` 下采样 1000 次、每次生成 1000 token。默认内核产生了 **80 种**不同输出，最早在第 103 个 token 分叉。切换为 batch-invariant 内核后，全部 1000 次运行收敛为 **1 种**输出。

vLLM 与 SGLang 随后将该机制原生集成到主干，补齐了 CUDA Graph、量化、MoE、分布式集合通信和多硬件后端：

| 维度 | Thinking Machines Lab (`batch_invariant_ops`) | vLLM (`VLLM_BATCH_INVARIANT=1`) | SGLang (`--enable-deterministic-inference`) |
| :--- | :--- | :--- | :--- |
| **开启方式** | `with set_batch_invariant_mode():` 上下文管理器 | 环境变量 `VLLM_BATCH_INVARIANT=1`（跟踪议题 `#27433`） | 启动参数 `--enable-deterministic-inference`（跟踪议题 `#10278`） |
| **硬件支持** | NVIDIA CUDA（原型为主） | NVIDIA CC 8.0+、AMD Instinct（`gfx90a/942/950`）、Intel XPU（`TRITON_ATTN`） | NVIDIA（Hopper/Blackwell 及更早架构）、AMD ROCm（`triton`/`aiter`）、Ascend NPU、Intel XPU |
| **Attention 后端与前缀缓存** | 固定 Split-Size KV 概念验证 | FlashAttention / Triton 固定切块，视觉编码器在 Hopper FA3 下禁用 Split-KV，B200 回退 FA2 | 支持 `fa3`、`fa4`、`triton`、`flashinfer`、`ascend`、`intel_xpu`，**Radix Cache 确定性支持 `fa3`/`fa4`/`triton`/`ascend`**（`flashinfer` 暂不支持 Radix Cache 确定性） |
| **GEMM 与 CUDA Graph** | Triton 固定分块 Persistent MatMul | Ada/Hopper/Blackwell 调优表 + **Breakable CUDA Graphs**（`VLLM_USE_BREAKABLE_CUDAGRAPH=0` 可关）+ PR `#75082` 固定分段 Split-K + Humming WNA16 混合精度线性核 | 默认 DeepGEMM / Triton Segmented MatMul，SM100/103/107 + FlashInfer ≥ 0.7.4 启用 `mm_bf16(..., batch_invariant=True)` 与 MXFP8 batch-invariant 量化/矩阵乘，完整支持 CUDA Graph |
| **MoE 与 LoRA 适配** | 未覆盖 | LoRA shrink 固定 8 份 K-chunk 定序求和（无原子操作），MoE LoRA 拆分 shrink/expand 核 | SM100+ + FlashInfer ≥ 0.7.7 支持 batch-invariant BF16 `MoELayer`，`--rl-on-policy-target` 默认保留 Triton MoE Runner 以便与训练侧对齐 |
| **分布式通信（TP）** | 单卡为主 | 强制固定 Rank 累加序的自定义 All-Reduce（禁用 FlashInfer/AITER/QuickReduce AR，要求字节数为 16 的倍数）+ `reduce_scatter_batch_invariant`（All-to-All 后定序 FP32 求和） | 平台定制确定性 All-Reduce（如 AMD `deterministic_all_reduce.hip`）与确定性 Reduce-Scatter |
| **采样与 RL 对齐** | 演示贪婪解码 | 采样器、投机解码与 prompt `logprobs` 统一从连续 FP32 logits 计算 `log_softmax(logits.float())`，与 RL 训练器逐比特对齐，配套 `vllm-project/zero-mismatch-rl` | 支持非贪婪采样（`temperature > 0`）确定性，通过请求级 `sampling_seed`（默认 42）服务 GRPO 多样化可复现采样，集成 Slime / Miles |

下面是 vLLM 与 SGLang 启用 batch-invariant 推理和运行确定性验证的常用命令：

```bash title="launch_and_verify_batch_invariant.sh"
# 1. vLLM：开启 batch-invariant 在线服务（可按需设置 VLLM_USE_BREAKABLE_CUDAGRAPH=0 排查图捕获差异）
VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen3-8B --tensor-parallel-size 1

# 2. SGLang：开启确定性推理并选用同时支持 Radix Cache 与 CUDA Graph 的 FA3 后端
python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3-8B \
    --attention-backend fa3 \
    --enable-deterministic-inference

# 3. SGLang 内置三项确定性回归验证（目标：均输出 Unique samples: 1）
python3 -m sglang.test.test_deterministic --test-mode single --n-trials 50
python3 -m sglang.test.test_deterministic --test-mode prefix --n-trials 50
python3 -m sglang.test.test_deterministic --test-mode radix_cache
```

### 4.2 DeepSeek-V4 确定性内核库与反向无原子归约

DeepSeek-V4 技术报告（`arXiv:2606.19348`）第 3.3 节将 batch-invariant 与确定性内核库建设为预训练、后训练和推理共用的底座，同时解决**前向 Batch Invariance 开销**与**反向传播并发非确定性**两类问题：

```mermaid
%% caption: DeepSeek-V4 前向双内核波次调度与反向无原子缓冲区归约路径
flowchart TD
    subgraph FWD["前向 Batch Invariance 路径"]
        F1["解码请求波次调度"] --> F2{"是否满载波次?"}
        F2 -->|"满载波次"| F3["单 SM 序列内核 (高吞吐)"]
        F2 -->|"尾波未满"| F4["多 SM 簇协作内核 (Cluster DSMEM)"]
        F3 --> F5["严格相同的浮点累加序 -> 逐比特一致"]
        F4 --> F5
        F6["线性层矩阵乘"] --> F7["端到端 DeepGEMM 替代 cuBLAS (主路径无 Split-K)"]
    end
    subgraph BWD["反向确定性路径 (Determinism)"]
        B1["稀疏注意力反向 dK/dV"] --> B2["每 SM 独立累加缓冲区 -> 全局定序求和 (无 atomicAdd)"]
        B3["EP MoE 反向 Dispatch/Combine"] --> B4["单 Rank 内 token 顺序预处理 + 跨 Rank 缓冲区隔离"]
        B5["窄输出维小批量 GEMM (输出维=24)"] --> B6["Split-K 局部结果分存 -> 独立内核定序归约"]
    end
```

DeepSeek-V4 配合 TileLang 实现该内核库，其中 Host Codegen 用于降低启动开销，SMT 求解器用于做整数形式化分析以保证分块与地址变换准确。具体包含四项机制。

第一是 Attention 前向双内核同序解码。满载波次运行单 SM 核以保吞吐，未填满尾波运行多 SM 核并借助 Thread Block Cluster 的 DSMEM 交换局部状态。两条路径严格对齐浮点累加序，同时兼顾跨 batch 零漂移与 SM 利用率。

第二是用 DeepGEMM 替代 cuBLAS。系统不再依赖 cuBLAS 的启发式分派与默认 Split-K，通过定制调度使主路径在关闭 Split-K 时追平甚至超过常规 Split-K 吞吐。

第三是在稀疏注意力与 MoE 反向中消除 `atomicAdd` 竞争。常规稀疏注意力反向会对共享 KV 梯度做原子加，MoE 反向中跨 Rank 多 SM 并发写接收缓冲区也会引发写顺序竞争。DeepSeek-V4 分别改用「每 SM 独立缓冲 + 全局定序汇总」和「单 Rank 内 token 顺序预处理 + 跨 Rank 缓冲区隔离」，移除了反向传播里的并发写竞争。

第四是窄输出投影的确定性两阶段 Split-K。对于输出维仅 24 的窄投影矩阵乘，小 batch 下关闭 Split-K 会导致硬件大面积空转。内核把各 Split 局部和写入独立缓冲，再由后续归约核按固定顺序合并，同时保住并行度与逐比特可复现性。

### 4.3 跨张量并行维度对齐：TBIK 层次化二叉树归约

即使固定 TP 下的所有单算子都满足 Batch Invariance，RL 集群仍常见拓扑错位：**推理 Rollout 通常开启多卡张量并行（如 vLLM `TP = 4`）以降低解码延迟，训练端却常运行 `TP = 1` 的 FSDP**。

Attention `o_proj` 与 FFN `down_proj` 这类行切分线性层在张量并行下会将归约维 $K$ 切到多张卡上，各卡算出局部和后再通过 All-Reduce 跨卡求和。`TP = 1` 时整条 $K$ 维在单卡内累加，`TP = 4` 时四张卡各自算完 $K/4$ 再经 Ring 或 Tree All-Reduce 合并。由于加法结合顺序不同，输出必然逐比特分叉。

Zhang 等人在 **TBIK（Tree-Based Invariant Kernels，`arXiv:2511.17826`，ICML 2026）** 中提出了跨 TP 尺寸的对齐方案，对应 3.2 节配图下半部分。

TBIK 首先建立了统一的层次化二叉树归约契约。内核将行并行层的 $K$ 维切成固定叶块，例如 $B_K = 256$。无论 `TP = 1`、`2` 还是 `4`，卡内归约与跨卡定制 Tree All-Reduce 都走**同一棵平衡二叉树**，始终按 $(P_0 \oplus P_1) \oplus (P_2 \oplus P_3)$ 合并局部结果。

通过 `VLLM_BATCH_INVARIANT=1 VLLM_TP_INVARIANT=1` 集成到 vLLM 与 FSDP 后，TBIK 将 `tp = 1` 与 `tp = 4` 之间的概率偏差降至 `0.000000%`。2026 年 5 月，[`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility)（`09ed20f0`）加入了面向 Hopper `sm_90a` 的 **Warp-Specialized CUDA `wgmma` 后端**。该后端用 2 个消费者 Warpgroup 运行 `wgmma`、1 个生产者 Warpgroup 运行 `cp.async`，借助 CUTLASS `PipelineAsync` mbarrier 同步，同时保持「FP32 组累加 + BF16 平衡树归约」契约。在 H100 上，它将典型层吞吐从 Triton 版的 $175\text{–}178\text{ TFLOP/s}$ 提升至 **$293\text{–}371\text{ TFLOP/s}$**，提速 $1.65\times\text{–}2.11\times$。

---

## 5. RL 训推对齐、吞吐权衡与验证清单

### 5.1 为什么 Batch Invariance 还不够：RL 训推对齐的剩余缺口

在 GRPO、PPO 或在线策略蒸馏中，Rollout 引擎采样的 $\pi_{\text{rollout}}$ 与训练端重算的 $\pi_{\text{train}}$ 即使只差极小的浮点误差，也会把 on-policy 更新推向隐式 off-policy 更新。重要性采样比率漂移与裁剪分析见站内 [RL 重要性采样比率与 GRPO 变体一致性分析](/post/rl-importance-ratio-grpo-variants-consistency)。

开启 Batch Invariance 可以消除推理侧因并发负载、Chunked Prefill 和前缀缓存波动导致的 `log_prob` 抖动（缓存原理见 [SGLang RadixAttention 缓存机制](/post/sglang-radix-kv-cache)）。但要达到 **Level 3 训推逐比特一致**，还需要对齐以下四个环节。

#### 并行切分拓扑对齐

Rollout 与 Trainer 应采用一致的 TP/EP/CP 切分，并将 CP 局部 KV 起点按全局块边界对齐。如果两者必须采用不同的 TP 尺寸，则在行并行层启用 TBIK，统一卡内与跨卡归约树。

#### 前向算子栈与数学形式统一

训练前向与推理 Prefill / Decode 必须执行等价的 Attention 内核与投影路径，例如避免训练走未吸收多头投影、推理走权重吸收单头投影。单边开启 Batch Invariance 无法消除双边算法差异。

#### Log-Softmax 精度与内存连续性对齐

参照 vLLM 的做法，采样器返回的 `logprobs` 应基于连续 FP32 logits 计算 `log_softmax(logits.float())`，与训练侧损失口径严格一致。

#### MoE Router 与专家内核对齐（Bitwise 与 R3 的边界）

在 MoE 模型中，Router 门控处 $10^{-4}$ 量级的数值偏差就可能翻转 Top-$k$ 选出的专家并放大为 `log_prob` 尖刺。工程落地时应区分两种状态。

第一种状态是**已实现端到端 Bitwise 对齐**，覆盖 Router 门控 GEMM 与 Top-$k$ / 专家内核。同权重下，前序激活与门控 logits 本身已经逐比特一致，训练侧 Router 选出的专家与推理侧基本完全一致。此时**可以不开启 Rollout Routing Replay（R3）**，省去推理侧采集回传 `rollout_routed_experts` 与训练侧挂重放钩子的开销，也避开 R3 在部分框架中对前缀缓存或 Partial Rollout 抢占的限制。

第二种状态是**尚未做到全链路 Bitwise 对齐**。典型情况包括仅单边开启推理 Batch Invariance、推理采用 FP8/FP4 量化而训练采用 BF16，或 Router / MoE Runner 尚未对齐。微小误差仍会在 Top-$k$ 边界引发路由翻转，此时需要开启 **Rollout Routing Replay（R3）** 作为工程保护手段，详见站内 [MoE RL 路由重放 R2 与 R3 机制](/post/moe-rl-routing-replay-r2-r3)。另外，多步 off-policy 更新中权重变化 $\theta \neq \theta_{\mathrm{old}}$ 引起的路由漂移属于策略滞后问题，应由 **Vanilla Routing Replay（R2）** 处理，与同权重算子对齐正交。SGLang 的 `--rl-on-policy-target` 也服务于内核对齐：它在 `--moe-runner-backend auto` 下把推理侧固定为 Triton MoE Runner，防止框架自动切换到与 Triton 训练端数值不同的 FlashInfer 路径。

### 5.2 吞吐开销实测数据与分级启用策略

禁用动态 Split-K、固定归约块长、移除原子并发累加，是用一部分硬件自适应调度空间换取固定的归约树。公开可复现的实测数据展示了三阶段成本演进。

2025 年 9 月的 Thinking Machines Lab 原型中，固定分块 Triton MatMul 相比 cuBLAS 约有 **~20%** 吞吐损失。单卡 `Qwen3-8B` vLLM 压测包含 1000 条序列，每条输出 90–110 token。默认版本耗时 26 s，未优化确定性版升至 55 s，换用改进 Attention 核后降至 42 s，端到端开销为 **61.5%**。

同样在 2025 年 9 月的 SGLang LMSYS 官方基准中，团队在单卡 H200 `TP=1` 上测试 `Qwen3-8B` 并启用 `--enable-deterministic-inference`。接入优化后的 FlashInfer / FA3 batch-invariant 内核与 CUDA Graph 后，端到端延迟开销从 TML 的 61.5% 降至 **25%–45%**，平均 **34.35%**。其中 CUDA Graph 相对未开图的确定性模式提速 $\ge 2.79\times$，约 $2.8\times$。在 Slime / Miles 等分布式 RL 系统中，通常通过独立扩容 Rollout 推理池来消化这部分成本。

2026 年的硬件定向优化进一步缩小了差距。vLLM PR `#75082` 的固定分段 Split-K 降低了小 batch 解码 `down_proj` / `o_proj` 的 TPOT，例如单并发 Gemma-4-12B 从 13.83 ms 降至 13.40 ms。SGLang 在 SM100+ 上接入了 FlashInfer batch-invariant BF16/MXFP8/MoE 内核。TBIK 的 Hopper `wgmma` 后端相对 Triton 提速 $1.65\times\text{–}2.11\times$，DeepSeek-V4 则通过单 SM + 多 SM DSMEM 双内核压低尾波延迟。

![不同一致性层级的吞吐开销对比以及面向在线对话、评测回归与 On-Policy RL 三类场景的分级启用清单](./assets/batch-invariance-tradeoff-and-rollout-checklist.svg)

不同业务对确定性的敏感度不同，应按场景分级启用。

对于高并发在线对话服务，默认关闭 Batch Invariance，保留动态调度以获得最高吞吐与最低 TTFT/TPOT，仅在灰度排障、审计抽样或特定合规流量上按需开启。

对于模型评测、Agentic 基准与框架回归，启用 Level 2 Batch Invariance，即 `VLLM_BATCH_INVARIANT=1` 或 `--enable-deterministic-inference`。固定 `sampling_seed` 并选用 `fa3` 或 `triton` 等支持 Radix Cache 确定性的后端，将 `Unique samples == 1` 设为 CI 门禁。

对于 on-policy 强化学习与训推精度排查，推进 Level 3 全栈对齐。Rollout 与 Trainer 同步开启 batch-invariant 内核，对齐 TP/CP 或引入 TBIK，统一连续 FP32 `log_softmax` 并对齐 MoE Router 与专家内核。达到全链路 Bitwise 对齐后即可关闭 R3，若存在量化差异或未对齐内核再启用 R3，同时持续监控 $|\log \pi_{\text{rollout}} - \log \pi_{\text{train}}|$ 与重要性采样比率分布。

#### 新算子与存量算子的五项验收检查项

1. 验证开启与关闭 batch-invariant 开关时，算子输出均满足与参考实现的精度误差阈值。
2. 固定输入重复运行全部前向与反向分支，验证各次输出逐比特一致。
3. 覆盖 batch 拆分/合并、样本置换、Chunked Prefill、APC 增量命中以及共享前缀不同总长（含 511 vs 512 尾块阈值），验证 batch shape 不变性。
4. 覆盖 CP 局部 KV 起点偏移、PagedAttention 升序/逆序/乱序 `block_table` 以及不同 TP 尺寸下的归约等价性。
5. 对比训练前向、推理 Prefill 与推理 Decode 三条路径的对应 token 输出与 `log_prob`，确认逐比特一致或偏差落在受控预算内。

---

## 参考文献

1. Horace He and Thinking Machines Lab. **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Thinking Machines Lab Blog, September 10, 2025; companion repository [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops) (`main` @ `f22b1fbe`, 2025-11-04). — 指出 `temperature=0` 非确定性源于算子缺乏 Batch 一致性，给出 RMSNorm、MatMul 与固定 Split-Size Attention 实现及 1000 次采样实测（80 种收敛为 1 种）。
2. vLLM Contributors. **[Batch Invariance Documentation & Determinism Kernels (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/blob/bb010d53/docs/features/batch_invariance.md)** (`docs/features/batch_invariance.md` @ `bb010d53`, 2026-12-17; `vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`, 2026-12-18; tracking issue [#27433](https://github.com/vllm-project/vllm/issues/27433)). — `VLLM_BATCH_INVARIANT=1` 硬件矩阵、Breakable CUDA Graphs、固定分段 Split-K（PR `#75082`）、定序 All-Reduce/Reduce-Scatter 与连续 FP32 `log_softmax` 采样对齐实现。
3. SGLang Team (LMSYS). **[Towards Deterministic Inference in SGLang and Reproducible RL Training](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/)**. LMSYS Blog, September 22, 2025; upstream documentation [`docs/docs/advanced_features/deterministic_inference.mdx`](https://github.com/sgl-project/sglang/blob/9d16b6be/docs/docs/advanced_features/deterministic_inference.mdx) & [`python/sglang/srt/batch_invariant_ops/`](https://github.com/sgl-project/sglang/tree/9d16b6be/python/sglang/srt/batch_invariant_ops) (`main` @ `9d16b6be`, 2026-12-22; tracking issue [#10278](https://github.com/sgl-project/sglang/issues/10278)). — `--enable-deterministic-inference` 各 Attention 后端与 Radix Cache 兼容性、FlashInfer batch-invariant BF16/MXFP8/MoE 内核、种子化非贪婪采样及吞吐实测。
4. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, April 2026 (Section 3.3: *High-Performance Batch-Invariant and Deterministic Kernel Libraries*). — 单 SM 与多 SM 线程块簇 DSMEM 双内核同序解码、DeepGEMM 替代 cuBLAS 与反向无原子缓冲区归约设计。
5. Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, and Zirui Liu. **[Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](https://arxiv.org/abs/2511.17826)**. arXiv:2511.17826, November 2025 (ICML 2026); code repository [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility) (`main` @ `09ed20f0`, 2026-05-29). — 提出跨 TP 尺寸的树状不变内核 TBIK 及 Hopper `wgmma` Warp-Specialized 后端，消除 vLLM（`TP > 1`）与 FSDP（`TP = 1`）之间的概率偏差。
6. Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. **[Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](https://arxiv.org/abs/2506.09501)** (v1 preprint title: *Give Me FP32 or Give Me Death? Challenges and Solutions for Reproducible Reasoning*). arXiv:2506.09501, June/October 2025 (NeurIPS 2025 Oral). — 实证 batch size、卡数与精度格式如何经由浮点舍入序改变推理链与评测结果。
