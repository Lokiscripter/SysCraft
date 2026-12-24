---
title: "算子确定性与 Batch 一致性内核：从浮点归约序到 vLLM、SGLang 与 DeepSeek-V4 工程落地"
subtitle: "拆解 temperature=0 仍不确定的内核根因，分析 RMSNorm、GEMM、Split-KV 与滑窗前缀缓存块并集偏差，对比主流推理栈与 RL 训推对齐实践"
date: "2026-12-23"
updated: "2026-12-23"
category: "hardware-kernel"
keywords: ["Batch Invariance", "FlashAttention", "vLLM", "SGLang", "训推一致性"]
summary: "即使将采样温度设为 0，大语言模型推理在 Continuous Batching 与前缀缓存下仍会出现输出分叉。本文给出确定性与 Batch 一致性的四层定义与九项内核根因，拆解 RMSNorm、GEMM、Split-KV 和滑窗块并集偏差，对照 Thinking Machines Lab、vLLM、SGLang、DeepSeek-V4 与 TBIK 的内核实现，并讨论 RL 训推逐比特对齐下的 MoE 路由边界与开销权衡。"
featured: false
---

把采样温度设为 `temperature = 0`（贪婪解码），把同一条 Prompt 连续发给在线推理服务，返回文本依然可能分叉。很多排障结论会顺手归因给「GPU 并发执行 + 浮点加法不满足结合律」。这个说法漏掉了关键一环：标准 Transformer 前向计算里基本没有竞争写入的 `atomicAdd`，只要两次调用的输入张量与 batch shape 完全一致，绝大多数 GPU 算子本身是单次运行可复现的。

线上服务里 `temperature = 0` 失效的直接原因，是底层算子缺少 **Batch 一致性（Batch Invariance）**。推理引擎会随并发流量动态拼批、按预算切分 Chunked Prefill，并在命中前缀缓存（Automatic Prefix Caching, APC / RadixAttention）后缩短本次送入算子的 Query 长度。一旦张量形状、切块边界或物理页表顺序改变，追求高吞吐的内核就会切换分核策略、归约分块或累加模板。在 IEEE-754 浮点非结合律下，同一个逻辑 token 走过不同的归约树，在半精度下产生逐比特偏差；只要某一步 `argmax` 附近前两名候选词的 logit 差值小于这点舍入误差，自回归生成就会从此岔开。

> [!NOTE] 本文符号约定与上游核验基线
> 全文按单请求与批处理视角展开：$B$ 为 batch size，$M$ 为当前前向步的活跃 Query token 总数，$K$ 与 $N$ 分别为矩阵乘的归约维与输出维，$L_{\mathrm{kv}}$ 为注意力可见历史键值长度，$B_r, B_c$ 分别为 FlashAttention 的 Query 与 KV 分块大小。
>
> 文中引用的框架开关、模块路径与实测数据均核验自公开一手基线：Thinking Machines Lab 博客（2025-09-10）及 [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops)（`main` @ `f22b1fbe`，2025-11-04）；[`vllm-project/vllm`](https://github.com/vllm-project/vllm)（`docs/features/batch_invariance.md` @ `bb010d53`，2026-12-17；`vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`，2026-12-18）；[`sgl-project/sglang`](https://github.com/sgl-project/sglang)（`docs/docs/advanced_features/deterministic_inference.mdx` 与 `python/sglang/srt/batch_invariant_ops/` @ `9d16b6be`，2026-12-22）；DeepSeek-V4 技术报告（`arXiv:2606.19348`，2026-04-26）第 3.3 节；TBIK 论文（`arXiv:2511.17826`，ICML 2026）及 [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility)（`main` @ `09ed20f0`，2026-05-29）。

---

## 1. 现象与形式化定义：从算子精度到训推逐比特一致

精度验收、服务回归和强化学习（RL）训推对齐经常共用「确定性」这个词，但它们对应的约束强度并不一样。把不同层级混为一谈，很容易出现单算子复现测试全绿、线上开前缀缓存或跑分布式 RL 时却持续掉点的情况。

### 1.1 四层一致性谱系与验收边界

在特定硬件平台上，从单算子到整网执行路径，数值一致性可以拆成四个递进层级：

![从算子精度、单次运行确定性、Batch 一致性到整网训推逐比特一致的四层递进关系与根因边界](./assets/determinism-batch-invariance-hierarchy.svg)

各层级的比较对象、前置条件与验收口径如下：

| 层级 | 定义名称 | 比较对象与前置条件 | 验收标准 | 典型破坏源 |
| :--- | :--- | :--- | :--- | :--- |
| Level 0 | **算子精度（Precision）** | 指定 dtype、功能分支与输入范围，将算子输出与 FP32/FP64 参考实现对比 | 最大绝对/相对误差或余弦相似度满足阈值 | 低精度缩放溢出、缺少 Safe Softmax |
| Level 1 | **确定性计算（Run-to-Run Determinism）** | 固定输入张量数值、形状、初始状态与执行环境，对同一路径多次重复执行 | 各次输出**逐比特一致**（0 bit 差异） | 反向传播 `atomicAdd` 竞争、未定序异步归约 |
| Level 2 | **Batch 一致性（Batch Invariance）** | 保持对应 token 的输入数值、可见前缀、位置与 Mask 语义等价，改变 batch size、样本槽位、分段长度或页表排布 | 对应 token 的输出张量**逐比特一致** | 动态 Split-K/Split-KV、按长度切模板、块级窗口并集跳过 |
| Level 3 | **训推一致性（Train-Infer Consistency）** | 模型权重与逻辑输入等价，对比推理引擎 Rollout 前向与训练框架前向的对应输出（尤其是 `log_prob`） | 对应 token 的 logits 与 `log_prob` 逐比特一致（$\mathrm{KL} = 0$） | TP/EP/CP 并行拓扑不一致、算子栈或精度差异、未对齐的 MoE 路由/专家核 |

> [!IMPORTANT] 算子边界与整网边界的分工
> Level 1 与 Level 2 属于**单算子契约**，可以在单算子单元测试里独立验证；Level 3 属于**整网系统契约**。哪怕每个单算子都满足 Batch 一致性，只要训练框架与推理引擎用了不同的并行切分（例如训练 FSDP `TP=1`、推理 `TP=4`）、不同的 Attention 实现，或 MoE Router / 专家内核未对齐，整网训推依然会产生偏差。

### 1.2 Batch 一致性的七类典型触发场景

在线服务与 RL Rollout 中，同一个逻辑 token 会在七类常见场景下以不同的输入形状或内存布局进入算子：

| 场景类别 | 典型调用变化 | 比对对象与语义等价前提 |
| :--- | :--- | :--- |
| **Batch 间拆分与合并** | batch size $B=8$ 拆成两次 $B=3$ 与 $B=5$ 调用 | 按样本索引还原对应关系，逐比特比对每个样本的输出 |
| **Batch 样本位置置换** | 同一批中样本 A 与样本 B 交换槽位顺序 | 比较同一样本、同一逻辑位置的 token 输出 |
| **Chunked Prefill** | 单条 $7\text{K}$ 序列拆成 $4\text{K}$ 与 $3\text{K}$ 两段调用 | 后一段保留完整历史 KV，且位置编码与因果 Mask 等价 |
| **前缀缓存增量（APC / Radix）** | 首次全量输入 $384+16$ token；二次命中前 $384$ 缓存，仅输入末尾 $16$ 个 Query token | 比对末尾 $16$ 个对应 token 的输出 |
| **共享前缀、不同总长** | 请求 A（$377$ token）与请求 B（$458$ token）共享前 $256$ token，对比「先 A 后 B 复用缓存」与「直接全量算 B」 | 共同前缀 $256$ token 与后续 $202$ token 均需逐比特一致 |
| **上下文并行（CP）切分** | 对比 `CP=1` 全序列输入与 `CP=4` 下单 Rank 局部 KV 切片 | 还原全局 token 位置，且各 Rank 可见 KV 内容完全等价 |
| **KV 物理页表重排** | PagedAttention 中逻辑 KV 内容相同，但 `block_table` 物理页地址分别为升序与逆序/乱序 | 逻辑映射等价，检验物理寻址是否改变 KV 累加顺序 |

以前缀缓存（APC）为例。假设前缀缓存按 128 token 分页，用户连续两次发来相同的 Prompt `A + B + C`，其中 `A + B` 刚好占满整数页，`C` 不足一页：

- **第 1 次调用（缓存未命中）**：算子接收整条序列 `A + B + C`，Query 长度为 $\operatorname{len}(A+B+C)$。
- **第 2 次调用（缓存命中 `A + B`）**：推理引擎复用 `A + B` 的历史 KV，只把未命中的 `C` 送进算子，Query 长度降为 $\operatorname{len}(C)$。

两次调用里，`C` 中每个 token 看到的可见 KV、位置索引和因果掩码完全一样，但送入 Attention 与 Linear 的第一维 $M$ 变小了一个量级。Batch 一致性要求：第 1 次输出末尾的 $\operatorname{len}(C)$ 个 token，和第 2 次全部 $\operatorname{len}(C)$ 个 token 的输出必须逐比特相同。

---

## 2. 浮点非结合律之外：为什么 batch size 变化会改写归约树

### 2.1 IEEE-754 舍入与最小可复现实验

IEEE-754 浮点数只有有限位宽的尾数（FP32 为 23 位显式尾数，BF16 只有 7 位）。每次加法都要把较小操作数的尾数右移对齐指数再舍入，所以浮点加法不满足结合律：

$$
(a \oplus b) \oplus c \neq a \oplus (b \oplus c)
$$

其中 $\oplus$ 表示带舍入的浮点加法。看一个 FP32 算例：取 $a = 10^{7}$、$b = -10^{7}$、$c = 0.25$，先算 $(a \oplus b) \oplus c$ 得到 $0.25$；若先算 $a \oplus c$，指数差距过大导致 $c$ 在对齐尾数时直接被舍掉，$(a \oplus c) \oplus b$ 会变成 $0.0$。

在大模型前向里，把这条性质变成实际输出分叉的，是**归约树随 batch shape 动态切换**。下面这段 PyTorch 脚本把同一行输入分别放进 $M=1$（小批量/矩阵-向量风格）和 $M=2048$（大矩阵乘风格）里调用 `torch.mm`，直接对比第 0 行输出：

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

在标准 CUDA / cuBLAS 环境下，`out_single` 和 `out_batched` 算的是同一行点积，却几乎总会打印 `bit_equal=False`，BF16 下的最大绝对误差能到 $10^{-2}$ 量级。这点偏差穿过几十层残差、RMSNorm 和 Softmax 后，足够翻转贪婪解码的最高分 token。

### 2.2 三类九项算子根因分类法

单算子层面破坏 Batch 一致性的原因都有同一个机制：**输入形状或物理布局变了，触发不同的切分、模板或访存路径，同一个 token 走过了不同的浮点归约树**。

```mermaid
%% caption: 运行时 batch shape 与页表变化如何经由内核调度改写归约树并引发贪婪解码 token 翻转
flowchart LR
    A["动态 batch size / Chunked Prefill / APC / 页表排布"] --> B["内核自适应分派 (Tile / Split-K / Split-KV / 模板阈值)"]
    B --> C["同一 token 经历不同的浮点归约树与重缩放次数"]
    C --> D["IEEE-754 尾数舍入路径分叉 (ULP 级偏差)"]
    D --> E["多层残差与 Softmax 放大偏差"]
    E --> F["Argmax 边界翻转或 RL log_prob 偏移"]
```

落到具体的内核排查点，问题集中在三个层面、共九类触发项：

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

R1–R8 来自**形状驱动的自适应分派**，R9 来自**物理地址驱动的搬运合并**。只扫固定序列长度下的不同 batch size 测不出 R6、R7 和 R9，测试集必须把前缀缓存命中、尾块阈值、上下文并行和乱序页表都覆盖进去。

---

## 3. 核心算子逐层拆解：RMSNorm、GEMM 与 Attention

Thinking Machines Lab 在 2025 年 9 月指出，标准 LLM 前向里执行跨元素归约的算子主要是三类：**RMSNorm**、**矩阵乘（GEMM / MatMul）**和 **Attention**（开启张量并行时还有 **All-Reduce / Reduce-Scatter**）。只要把这几类算子的归约树固定为 batch-invariant 结构，整条前向链路就能做到逐比特 Batch 一致。

### 3.1 RMSNorm 与 GEMM：从动态切分到固定归约序

![RMSNorm 动态切分归约与数据并行行归约对比，以及 GEMM 动态 Split-K 与固定分段顺序累加策略对比](./assets/batch-invariant-rmsnorm-gemm-strategies.svg)

**1. RMSNorm 的 batch-invariant 策略**

RMSNorm 对每个 token 向量 $\mathbf{x} \in \mathbb{R}^{D}$ 沿隐藏维计算均方根：

$$
\operatorname{RMS}(\mathbf{x}) = \sqrt{\frac{1}{D} \sum_{i=1}^{D} x_i^2 + \varepsilon}, \qquad \mathbf{y} = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})} \odot \mathbf{w}
$$

- **默认吞吐策略（批相关）**：batch size $B$ 较大（如 $B \ge 256$）时，每个 CTA 负责一行，走数据并行；解码步的 $B$ 远小于 SM 数（如 H100 上 $B = 4$ 对比 132 个 SM）时，部分内核会切到 **Split-Reduction**，把同一行拆到多个 CTA 上并行求平方和再归并。同一行在 $B=4$ 和 $B=256$ 下走了两棵不同的求和树。
- **batch-invariant 策略**：统一采用**数据并行行归属（1 CTA 独占 1 行）**，CTA 内按固定向量宽和固定 Warp 归约树在 FP32 中累加 $\sum x_i^2$，不受 $B$ 影响。RMSNorm 在整网总耗时里占比很低，小批量下让出一点 SM 并行度对端到端延迟几乎没影响。

**2. GEMM 的 batch-invariant 策略与分段 Split-K 演进**

矩阵乘 $C_{mn} = \sum_{k=1}^{K} A_{mk} B_{kn}$ 占大模型算力的主体，也是最容易触发批不一致的地方。传统 cuBLAS 会按活跃 token 数 $M$ 动态切换分块 $(B_M, B_N, B_K)$，并在小 $M$ 解码步启用 **Split-K** 或 **Stream-K**，把 $K$ 维拆给多个 SM 并行累加。

目前工程上主要有两条 batch-invariant GEMM 路线：

1. **固定分块、禁用动态 Split-K（基础路线）**：Thinking Machines Lab 的 `batch_invariant_ops` 通过 `torch.Library` 拦截 `torch.mm` / `torch.addmm`，所有形状统一跑一套固定 $B_K$ 与内循环顺序的 Triton Persistent MatMul，内核吞吐比 cuBLAS 低约 20%。DeepSeek-V4 则用自研 **DeepGEMM** 替换 cuBLAS，主路径关闭 Split-K，靠底层调度优化追回性能。
2. **固定分段数 $S$ 的双路径同序累加（2026 年主流高性能路线）**：解码阶段的 `down_proj`、`o_proj` 属于大 $K$、小 $N$ 瘦矩阵，小 $M$ 时直接禁掉 Split-K 会让大量 SM 闲置。vLLM PR `#75082`（`vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`）与 SGLang（`_segmented_matmul_kernel` / `_segment_reduce_kernel`）采用**固定分段数 Split-K**，只针对这类 K-heavy 形状开启（其他形状保持 `split_k = 1` 以免 Prefill 双累加器带来额外寄存器压力）。无论 $M$ 大小，都将 $K$ 维固定划分为 $S$ 个等长段 $\mathcal{K}_0, \dots, \mathcal{K}_{S-1}$：
   - **解码小 $M$ 路径**：两阶段 Split-K，第一阶段每个 CTA 算一段 $\mathcal{K}_s$ 的 FP32 局部和，第二阶段不用原子加，严格按 $s = 0, 1, \dots, S-1$ 顺序求和。
   - **Prefill 大 $M$ 路径**：单阶段 Persistent Kernel 内部显式写外层 `for seg in range(S)` 和局部累加器 `seg_acc`，按同样顺序执行 `accumulator += seg_acc` 合并。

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

`SEGMENTS` 只依赖静态权重形状 $(N, K)$、不看运行时 batch size $M$，Decode 和 Prefill 因此锁死在同一套加法括号序上：

$$
C_{mn} = \left(\cdots\left(\left(P_0 \oplus P_1\right) \oplus P_2\right) \cdots \oplus P_{S-1}\right), \qquad P_s = \sum_{k \in \mathcal{K}_s} A_{mk} B_{kn}
$$

### 3.2 Attention Split-KV：切分数策略与固定切块大小

Attention 的批不一致比 GEMM 更隐蔽：Online Softmax 既沿 $K, V$ 维做乘加，又在 KV 块间递推维护滚动最大值 $m$、分母 $\ell$ 和重缩放系数 $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$（递推细节见站内 [Safe Softmax、Online Softmax 与 FlashAttention 分块推导](/post/online-softmax-flashattention-tiling-and-mask-nan)）。

![Attention 切分数策略与固定切块大小 Split-KV 机制对比，以及 TBIK 跨张量并行维度统一二叉树归约拓扑](./assets/batch-invariant-attention-fixed-split.svg)

长上下文解码时，单靠 Batch 和 Head 维填不满上百个 SM，FlashDecoding 这类内核因此引入了 **Split-KV**，把 KV 序列分给多个线程块并行算 Online Softmax，再由合并内核用 Log-Sum-Exp（LSE）汇总：

- **按切分数拆分（动态或固定切分数均会破坏一致性）**：传统 FlashDecoding / FlashInfer 平衡调度会根据当前并发 batch size $B$ 动态选总切分数 $S_{\mathrm{splits}}$（比如 $B=1$ 切 16 份、$B=8$ 切 2 份），每份长度 $\lceil L_{\mathrm{kv}} / S_{\mathrm{splits}} \rceil$ 随 $B$ 改变，LSE 合并边界跟着漂移。即便把切分数 $S_{\mathrm{splits}}$ 硬固定为常量（Fixed Split-Count，比如固定切 4 份），也仍然不够——Thinking Machines Lab 给过一个直观例子：当 $L_{\mathrm{kv}} = 1000$ 时，固定切 4 份会得到 4 个长度 250 的分片，一旦切分总长随 Chunked Prefill 或前缀缓存变化，每片边界依然偏移，无法与按固定 $B_c$ 分块的 Prefill 对齐。
- **固定切块大小（Fixed Split-Size，batch-invariant）**：Thinking Machines Lab、vLLM 与 SGLang 改为**锁定每片 KV 长度** $C_{\mathrm{kv}}$（例如每 256 token 划一片；长度 1000 永远拆成 `256 + 256 + 256 + 232`）。无论 $B = 1$ 还是 $B = 64$，也不管前缀缓存命中多长，历史 KV 都在相同的绝对偏移处切分，合并内核按固定块序归并部分 LSE 和输出。
- **双内核同序波次填充（DeepSeek-V4）**：完全放弃跨 SM Split-KV 会让解码尾波（Final Partially-Filled Wave）出现明显的波次量化（Wave Quantization）。DeepSeek-V4 技术报告第 3.3 节采用**双内核解码**：满载波次走单 SM 核独立算完整条序列保吞吐；未填满的尾波走多 SM 核，借由 Hopper/Blackwell 线程块簇（Thread Block Cluster）的**分布式共享内存（DSMEM）**交换中间结果，同时让多 SM 核的累加顺序与单 SM 核逐比特一致，压低尾波延迟。

另外，开启 Prefix Caching（APC / RadixAttention）或 Chunked Prefill 时，Attention 需要同时读「缓存页表里的历史 KV」和「当前步新算的 KV」。如果内核把历史缓存与新 KV 拆成两段独立循环，一旦命中缓存长度不是 $B_c$ 的整数倍，拼接处的 KV 块边界就会和全量 Prefill 对不上。通用做法是**先把当前步新算的 $K, V$ 写回 KV Cache 页表，再让 Attention 内核按统一的绝对位置分块读完整 KV**。

### 3.3 滑动窗口与前缀缓存陷阱：块级并集跳过、CP 边界与页表寻址

关掉动态 Split-KV、固定主循环模板之后，生产级 Attention 算子里还有四类容易漏掉的边界条件。最反直觉的一类出现在**滑动窗口注意力（Sliding Window Attention, SWA）叠加前缀缓存（APC）**时。

![滑动窗口注意力与前缀缓存叠加时，q=256 块级窗口并集遍历 3 个 KV 块与 q=1 增量调用遍历 2 个 KV 块引发同一 token 逐比特分叉的完整算例](./assets/sliding-window-block-union-divergence.svg)

看一组可直接手算的参数：总 KV 长度 $L_{\mathrm{kv}} = 2100$，滑动窗口大小 $512$（位置 $p$ 的 Query 可见区间为 $[p - 511, p]$），算子内部 Query 分块 $B_r = 256$、KV 分块 $B_c = 512$。长度 2100 的 KV 固定分成 5 块：

- Block 0：$[0, 512)$；Block 1：$[512, 1024)$；Block 2：$[1024, 1536)$；Block 3：$[1536, 2048)$；Block 4：$[2048, 2100)$。

盯着末尾同一个 token——逻辑位置 $p = 2099$，它的单 token 窗口固定是 $[2099 - 511, 2099] = [1588, 2099]$。对比两次调用：

| 调用方式 | 当前 Query 块范围 | 块级窗口并集 | 并集起点所在 KV 块 | 跳过的 KV 块 | 实际遍历的 KV 块 | Token 2099 经历的块循环次数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Call A（全量 / 分块 Prefill，$q = 256$）** | $[1844, 2099]$ | $[1844 - 511, 2099] = [1333, 2099]$ | Block 2 $[1024, 1536)$ | Block 0, 1 | **Block 2, 3, 4** | **3 次** |
| **Call B（APC 缓存命中，$q = 1$）** | $[2099, 2099]$ | $[2099 - 511, 2099] = [1588, 2099]$ | Block 3 $[1536, 2048)$ | Block 0, 1, 2 | **Block 3, 4** | **2 次** |

Token 2099 在两次调用里的逻辑掩码完全一样，但 Call A 按整个 Query 块 $[1844, 2099]$ 的窗口并集做跳过判断，顺带把 Token 2099 拉进了 **Block 2** 的循环。多跑这一轮会经由两条路径破坏逐比特一致：

1. **全 `-inf` 块的额外状态更新或逐块补偿**：在 Block 2 里，Token 2099 的注意力分数全被 Mask 成 $-\infty$（数学贡献为 0）。但如果内核在每个遍历到的 KV 块上都做一次逐块精度补偿、用有限哨兵（如 `-FLT_MAX`）代替 $-\infty$，或无条件重缩放，3 块循环就会比 2 块循环多出一次 $10^{-6}$ 量级的扰动，导致 $O_A(2099) \neq O_B(2099)$。根治方式是关闭依赖迭代块数的逐块补偿，并保证标准 Online Softmax 遇到全 Mask 块时零副作用跳过（不改写 $(m, \ell, O)$ 状态，参见 [全 Mask NaN 防护机制](/post/online-softmax-flashattention-tiling-and-mask-nan)）。
2. **跨块交界处的实际归约边界漂移**：对于同一 Query 块里窗口恰好跨过 $1536$ 的其他 token，或切分改变了 KV 块起点的场景，有效键值会落进不同的 Online Softmax 迭代轮次，即便标准 Online Softmax 也会因浮点非结合律分叉。

除块级窗口并集外，Attention 落地时还要防住另外三类边界问题：

1. **尾块长度触发 Softmax 归约模板切换（对应 R6）**：部分向量库会按当前块实际长度切模板，比如 KV 块 `< 512` 走通用 ReduceSum、`>= 512` 走向量归约模板。两次调用只差 1 个 token（例如 `kv = 2047` 对比 `kv = 2048`，尾块 511 对比 512），共同前缀就在最后一块落进两套求和算法。batch-invariant 模式下应固定内部归约块长（如统一按 $256$ 分块），锁死单一模板。
2. **上下文并行（CP）下的局部 KV 起点偏移（对应 R1/R2）**：训练开 `CP=4` 跑 $16384$ 长度序列时，Rank 1 负责全局 Query $[4096, 8192)$。若滑窗向前看 $2047$ 个 token，省通信的做法往往只拉局部 KV $[2049, 8192)$。算子若从局部下标 `0`（全局 `2049`）起按 $B_c = 512$ 分块，边界（`2049, 2561, ...`）会和 `CP=1`（`2048, 2560, ...`）整体错开 1 个 token。需要模型侧与算子侧配合：把局部 KV 起点向左补齐到全局 $B_c$ 整数倍（本例为 `2048`），多取的 1 个 token 置为 Mask，并传入全局对齐偏移。
3. **PagedAttention 非升序页表引发的合并搬运倒序（对应 R9）**：为了省 DMA 次数，有些 PagedAttention 内核会把相邻两个逻辑 KV 页合并成一次带 `srcStride` 的跨步搬运，取两页中较小的物理地址做起点。硬件指令通常要求 `srcStride >= 0`，一旦 `block_table` 里出现逆序物理页（`addr1 > addr2`），合并搬运会先把后一个逻辑页搬进片上缓存、再搬前一个，反转 KV 累加顺序，造成约 $10^{-3}$ 量级的偶发误差。batch-invariant 模式下只要检测到 `addr1 > addr2`，放弃合并、按逻辑顺序分两次搬运即可。

---

## 4. 主流框架与内核方案：Thinking Machines Lab、vLLM、SGLang、DeepSeek-V4 与 TBIK

从 2025 年秋季原型落地到 2026 年底，vLLM、SGLang、DeepSeek-V4 与 TBIK 各自按自身硬件和并行约束，落出了各自的 batch-invariant 内核方案。

### 4.1 Thinking Machines Lab 与 vLLM / SGLang 工程栈对比

![vLLM VLLM_BATCH_INVARIANT=1 与 SGLang --enable-deterministic-inference 端到端 batch-invariant 推理栈及其向 RL 训练回环的对齐接口](./assets/vllm-sglang-batch-invariant-stack.svg)

Thinking Machines Lab 在 2025 年 9 月开源了 `batch_invariant_ops`（`f22b1fbe`），核心做法是用 `torch.Library` 透明拦截 `torch.mm`、`torch.addmm`、`torch.log_softmax`、`torch.mean` 等算子并换为 batch-invariant Triton 内核。在 vLLM 概念验证中（`Qwen3-235B-A22B-Instruct-2507`，`temperature = 0`，1000 次采样各生成 1000 token），默认内核产生了 **80 种**不同输出（最早在第 103 个 token 分叉），切到 batch-invariant 内核后全部收敛为 **1 种**。

vLLM 与 SGLang 随后把这套思路原生集成进了主干，补齐了 CUDA Graph、量化、MoE、分布式集合通信和多硬件后端：

| 维度 | Thinking Machines Lab (`batch_invariant_ops`) | vLLM (`VLLM_BATCH_INVARIANT=1`) | SGLang (`--enable-deterministic-inference`) |
| :--- | :--- | :--- | :--- |
| **开启方式** | `with set_batch_invariant_mode():` 上下文管理器 | 环境变量 `VLLM_BATCH_INVARIANT=1`（跟踪议题 `#27433`） | 启动参数 `--enable-deterministic-inference`（跟踪议题 `#10278`） |
| **硬件支持** | NVIDIA CUDA（原型为主） | NVIDIA CC 8.0+、AMD Instinct（`gfx90a/942/950`）、Intel XPU（`TRITON_ATTN`） | NVIDIA（Hopper/Blackwell 及更早架构）、AMD ROCm（`triton`/`aiter`）、Ascend NPU、Intel XPU |
| **Attention 后端与前缀缓存** | 固定 Split-Size KV 概念验证 | FlashAttention / Triton 固定切块；视觉编码器在 Hopper FA3 下禁用 Split-KV，B200 回退 FA2 | 支持 `fa3`、`fa4`、`triton`、`flashinfer`、`ascend`、`intel_xpu`；**Radix Cache 确定性支持 `fa3`/`fa4`/`triton`/`ascend`**（`flashinfer` 暂不支持 Radix Cache 确定性） |
| **GEMM 与 CUDA Graph** | Triton 固定分块 Persistent MatMul | Ada/Hopper/Blackwell 调优表 + **Breakable CUDA Graphs**（`VLLM_USE_BREAKABLE_CUDAGRAPH=0` 可关）+ PR `#75082` 固定分段 Split-K + Humming WNA16 混合精度线性核 | 默认 DeepGEMM / Triton Segmented MatMul；SM100/103/107 + FlashInfer ≥ 0.7.4 启用 `mm_bf16(..., batch_invariant=True)` 与 MXFP8 batch-invariant 量化/矩阵乘；完整支持 CUDA Graph |
| **MoE 与 LoRA 适配** | 未覆盖 | LoRA shrink 固定 8 份 K-chunk 定序求和（无原子操作）；MoE LoRA 拆分 shrink/expand 核 | SM100+ + FlashInfer ≥ 0.7.7 支持 batch-invariant BF16 `MoELayer`；`--rl-on-policy-target` 默认保留 Triton MoE Runner 以便与训练侧对齐 |
| **分布式通信（TP）** | 单卡为主 | 强制固定 Rank 累加序的自定义 All-Reduce（禁用 FlashInfer/AITER/QuickReduce AR，要求字节数为 16 的倍数）+ `reduce_scatter_batch_invariant`（All-to-All 后定序 FP32 求和） | 平台定制确定性 All-Reduce（如 AMD `deterministic_all_reduce.hip`）与确定性 Reduce-Scatter |
| **采样与 RL 对齐** | 演示贪婪解码 | 采样器、投机解码与 Prompt `logprobs` 统一从连续 FP32 logits 计算 `log_softmax(logits.float())`，与 RL 训练器逐比特对齐；配套 `vllm-project/zero-mismatch-rl` | 支持非贪婪采样（`temperature > 0`）确定性，通过请求级 `sampling_seed`（默认 42）服务 GRPO 多样化可复现采样；集成 Slime / Miles |

下面是 vLLM 与 SGLang 启用 batch-invariant 推理和跑确定性验证的常用命令：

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

DeepSeek-V4 技术报告（`arXiv:2606.19348`）第 3.3 节把 batch-invariant 与确定性内核库做成了预训练、后训练和推理共用的底座，同时处理了**前向 Batch Invariance 开销**和**反向传播并发非确定性**两类问题：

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

配合 TileLang（用 Host Codegen 降低启动开销，用 SMT 求解器做整数形式化分析保障分块与地址变换准确），DeepSeek-V4 的设计落在四个点上：

1. **双内核同序解码（Attention Forward）**：单 SM 核跑满载波次，多 SM 核借由 Thread Block Cluster 的 DSMEM 跑尾波，两条路径严格对齐累加序，兼顾零批漂移与 SM 利用率。
2. **DeepGEMM 替代 cuBLAS**：不再依赖 cuBLAS 的启发式分派和默认 Split-K，靠定制调度让主路径在不开 Split-K 时追平甚至超过常规 Split-K 性能。
3. **稀疏注意力与 MoE 反向消除 `atomicAdd` 竞争**：常规稀疏注意力反向会对共享 KV 梯度做原子加，MoE 反向里跨 Rank 多 SM 并发写接收缓冲区也会产生写顺序竞争。DeepSeek-V4 分别改用「每 SM 独立缓冲 + 全局定序汇总」和「单 Rank 内 token 顺序预处理 + 跨 Rank 缓冲区隔离」，拿掉反向传播里的并发写竞争。
4. **窄输出投影的确定性两阶段 Split-K**：对于输出维只有 24 的窄投影矩阵乘，小批量下不开 Split-K 会让硬件大面积空转；内核把各 Split 局部和写到独立缓冲，再由后续归约核按固定顺序合并，保住并行度也保住逐比特可复现。

### 4.3 跨张量并行维度对齐：TBIK 层次化二叉树归约

哪怕固定 TP 下的所有单算子都满足 Batch 一致性，RL 集群里还存在一个常见拓扑错位：**推理 Rollout 通常开多卡张量并行（如 vLLM `TP = 4`）压低解码延迟，训练端却常跑 FSDP（`TP = 1`）**。

行切分线性层（Attention `o_proj` 与 FFN `down_proj`）在张量并行下会把归约维 $K$ 切到多张卡上，各卡算出局部和后再通过 All-Reduce 跨卡求和。`TP = 1` 时整条 $K$ 维在单卡内累加，`TP = 4` 时四张卡各自算完 $K/4$ 再经 Ring 或 Tree All-Reduce 合并——加法结合顺序不同，输出必然逐比特分叉。

Zhang 等人在 **TBIK（Tree-Based Invariant Kernels，`arXiv:2511.17826`，ICML 2026）** 中给出了跨 TP 尺寸的对齐方案（见 3.2 节配图下半部分）：

- **统一的层次化二叉树归约契约**：把行并行层的 $K$ 维切成固定叶块（例如 $B_K = 256$），不管 `TP = 1`、`2` 还是 `4`，卡内归约和跨卡定制 Tree All-Reduce 都走**同一棵平衡二叉树**，始终按 $(P_0 \oplus P_1) \oplus (P_2 \oplus P_3)$ 合并局部结果。
- **Hopper `wgmma` 加速**：TBIK 集成到 vLLM 与 FSDP（`VLLM_BATCH_INVARIANT=1 VLLM_TP_INVARIANT=1`）后，`tp = 1` 与 `tp = 4` 之间的概率偏差降到 `0.000000%`。2026 年 5 月，[`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility)（`09ed20f0`）又补上了面向 Hopper（`sm_90a`）的 **Warp-Specialized CUDA `wgmma` 后端**——2 个消费者 Warpgroup 跑 `wgmma`、1 个生产者 Warpgroup 跑 `cp.async`，用 CUTLASS `PipelineAsync` mbarrier 同步并维持同样的「FP32 组累加 + BF16 平衡树归约」契约，在 H100 上将典型层吞吐从 Triton 版的 $175\text{–}178\text{ TFLOP/s}$ 提到 **$293\text{–}371\text{ TFLOP/s}$**（提速 $1.65\times\text{–}2.11\times$）。

---

## 5. 从推理一致到 RL 训推一致：性能权衡与落地清单

### 5.1 为什么 Batch 一致性还不够：RL 训推对齐的剩余缺口

在 GRPO、PPO 或在线策略蒸馏里，Rollout 引擎采样的 $\pi_{\text{rollout}}$ 与训练端重算的 $\pi_{\text{train}}$ 哪怕差出很小一截浮点误差，也会把 On-Policy 更新悄悄推成隐式 Off-Policy 更新（重要性采样比率漂移与截断分析见站内 [RL 重要性采样比率与 GRPO 变体一致性分析](/post/rl-importance-ratio-grpo-variants-consistency)）。

开启 Batch 一致性能消掉推理侧因并发负载、Chunked Prefill 和前缀缓存（见 [SGLang RadixAttention 缓存机制](/post/sglang-radix-kv-cache)）波动带来的 `log_prob` 抖动，但要真正跑到 **Level 3 训推逐比特一致**，还有四件事要对齐：

1. **并行切分拓扑对齐**：要么让 Rollout 与 Trainer 采用一致的 TP/EP/CP 切分（并把 CP 局部 KV 起点按全局块边界对齐），要么在行并行层上 TBIK，统一卡内与跨卡归约树。
2. **前向算子栈与数学形式统一**：训练前向与推理 Prefill / Decode 要走等价的 Attention 内核与投影路径（例如避免训练走未吸收多头投影、推理走权重吸收单头投影），否则单边 Batch Invariance 也抹不掉双边算法差异。
3. **Log-Softmax 精度与内存连续性对齐**：如 vLLM 的做法，采样器返回的 `logprobs` 应基于连续 FP32 logits 计算 `log_softmax(logits.float())`，与训练侧损失口径一致。
4. **MoE Router 与专家内核对齐（以及 Bitwise 与 R3 的边界）**：在 MoE 模型里，Router 门控处 $10^{-4}$ 级的数值偏差就可能翻转 Top-$k$ 选出的专家并放大为 `log_prob` 尖刺，但这里要区分两种工程状态：
   - **已实现端到端 Bitwise 对齐（含 Router 门控 GEMM 与 Top-$k$ / 专家内核对齐）**：同权重下，前序激活与门控 logits 本身已经逐比特一致，训练侧 Router 选出的专家与推理侧基本完全一致，**实际落地时可以不开启 Rollout Routing Replay（R3）**。这能直接省掉推理侧采集/回传整批 `rollout_routed_experts` 与训练侧挂重放钩子的开销，也避开 R3 在部分栈上对前缀缓存或 Partial Rollout 抢占的限制。
   - **尚未做到全链路 Bitwise 对齐**（例如只单边开了推理 Batch 一致性、推理走 FP8/FP4 量化而训练走 BF16，或 Router / MoE Runner 还没对齐）：微小误差仍会在 Top-$k$ 边界触发路由翻转，这时需要开启 **Rollout Routing Replay（R3）** 作为工程兜底（详见站内 [MoE RL 路由重放 R2 与 R3 机制](/post/moe-rl-routing-replay-r2-r3)）。另外，多步 Off-Policy 更新（$\theta \neq \theta_{\mathrm{old}}$）下权重本身变化引起的路由漂移属于策略滞后问题，那是 **Vanilla Routing Replay（R2）** 处理的维度，与同权重算子对齐正交。SGLang 的 `--rl-on-policy-target` 也是为了对齐内核栈——在 `--moe-runner-backend auto` 下把推理侧固定在 Triton MoE Runner，避免自动切到与 Triton 训练端数值不同的 FlashInfer 路径。

### 5.2 吞吐开销实测画像与分级落地建议

禁用动态 Split-K、固定归约块长、去掉原子并发累加，是用一部分硬件自适应调度空间换确定的归约树。公开可复现的实测数据能直接看出这部分成本的变化：

- **早期通用原型（Thinking Machines Lab, 2025-09）**：固定分块 Triton MatMul 相比 cuBLAS 约有 **~20%** 吞吐损失；在单卡 `Qwen3-8B` vLLM 端到端压测（1000 条序列，输出 90–110 token）中，总耗时从默认 26 s 升至未优化确定性版的 55 s，换用改进 Attention 核后降到 42 s（端到端开销 **61.5%**）。
- **主流开源服务栈（SGLang LMSYS 官方基准, 2025-09）**：在 `Qwen3-8B`（`TP=1`，H200）上启用 `--enable-deterministic-inference`，对比上述 TML 61.5% 的开销，SGLang 接入优化后的 FlashInfer / FA3 batch-invariant 内核与 CUDA Graph（CUDA Graph 相对未开图的确定性模式提速 $\ge 2.79\times$，约 $2.8\times$）后，端到端延迟开销落在 **25%–45%**，平均 **34.35%**。在 Slime / Miles 等分布式 RL 系统里，通常通过独立扩容 Rollout 推理池消化这部分成本。
- **硬件协同内核优化（2026 年进展）**：vLLM PR `#75082` 的固定分段 Split-K 改善了小批量解码 `down_proj` / `o_proj` 的 TPOT（如单并发 Gemma-4-12B 从 13.83 ms 降至 13.40 ms），SGLang 在 SM100+ 上接入了 FlashInfer batch-invariant BF16/MXFP8/MoE 内核，TBIK 的 Hopper `wgmma` 后端相对 Triton 提速 $1.65\times\text{–}2.11\times$，DeepSeek-V4 则用单 SM + 多 SM DSMEM 双内核压低尾波延迟。

![不同一致性层级的吞吐开销谱系以及面向生产对话、评测回归与 On-Policy RL 三类场景的分级落地决策清单](./assets/batch-invariance-tradeoff-and-rollout-checklist.svg)

不同业务对确定性的敏感度差别很大，按场景分级开启更划算：

1. **生产高并发对话服务（默认关闭 BI）**：保留默认动态调度以换取最高吞吐与最低 TTFT/TPOT；只在灰度排障、审计抽样或特定合规流量上按需开启。
2. **模型评测、Agentic 基准与框架回归（开启 Level 2 Batch Invariance）**：启用 `VLLM_BATCH_INVARIANT=1` 或 `--enable-deterministic-inference`，固定 `sampling_seed` 与支持 Radix Cache 确定性的后端（如 `fa3` / `triton`），把 `Unique samples == 1` 设成 CI 门禁。
3. **On-Policy 强化学习与训推精度排查（推进 Level 3 全栈对齐）**：Rollout 与 Trainer 同步开启 batch-invariant 内核，对齐 TP/CP（或引入 TBIK）、统一 FP32 `log_softmax` 并对齐 MoE Router / 专家内核；做到全链路 Bitwise 对齐后即可免开 R3，若存在量化差异或未对齐内核再按需启用 R3 兜底，持续监控 $|\log \pi_{\text{rollout}} - \log \pi_{\text{train}}|$ 与重要性采样比率分布。

**新算子设计与存量算子排查的五项验收清单**：

- **精度门禁**：开启与关闭 batch-invariant 开关时，都满足与参考实现的误差阈值。
- **单次确定性门禁**：固定输入重复跑全部分支（含反向传播），输出逐比特一致。
- **Batch Shape 不变性门禁**：覆盖 Batch 拆分/合并、样本置换、Chunked Prefill、APC 增量命中以及共享前缀不同总长（含尾块阈值如 511 vs 512）。
- **拓扑与物理排布门禁**：覆盖 CP 局部 KV 起点偏移、PagedAttention 升序/逆序/乱序 `block_table` 以及不同 TP 尺寸下的归约等价性。
- **训推前向门禁**：对比训练前向、推理 Prefill 与推理 Decode 三条路径的对应 token 输出与 `log_prob`，确认逐比特一致或偏差落在受控预算内。

---

## 参考文献

1. Horace He and Thinking Machines Lab. **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Thinking Machines Lab Blog, September 10, 2025; companion repository [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops) (`main` @ `f22b1fbe`, 2025-11-04). — 指出 `temperature=0` 非确定性源于算子缺乏 Batch 一致性，给出 RMSNorm、MatMul 与固定 Split-Size Attention 实现及 1000 次采样实测（80 种收敛为 1 种）。
2. vLLM Contributors. **[Batch Invariance Documentation & Determinism Kernels (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/blob/bb010d53/docs/features/batch_invariance.md)** (`docs/features/batch_invariance.md` @ `bb010d53`, 2026-12-17; `vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`, 2026-12-18; tracking issue [#27433](https://github.com/vllm-project/vllm/issues/27433)). — `VLLM_BATCH_INVARIANT=1` 硬件矩阵、Breakable CUDA Graphs、固定分段 Split-K（PR `#75082`）、定序 All-Reduce/Reduce-Scatter 与连续 FP32 `log_softmax` 采样对齐实现。
3. SGLang Team (LMSYS). **[Towards Deterministic Inference in SGLang and Reproducible RL Training](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/)**. LMSYS Blog, September 22, 2025; upstream documentation [`docs/docs/advanced_features/deterministic_inference.mdx`](https://github.com/sgl-project/sglang/blob/9d16b6be/docs/docs/advanced_features/deterministic_inference.mdx) & [`python/sglang/srt/batch_invariant_ops/`](https://github.com/sgl-project/sglang/tree/9d16b6be/python/sglang/srt/batch_invariant_ops) (`main` @ `9d16b6be`, 2026-12-22; tracking issue [#10278](https://github.com/sgl-project/sglang/issues/10278)). — `--enable-deterministic-inference` 各 Attention 后端与 Radix Cache 兼容性、FlashInfer batch-invariant BF16/MXFP8/MoE 内核、种子化非贪婪采样及吞吐实测。
4. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, April 2026 (Section 3.3: *High-Performance Batch-Invariant and Deterministic Kernel Libraries*). — 单 SM 与多 SM 线程块簇 DSMEM 双内核同序解码、DeepGEMM 替代 cuBLAS 与反向无原子缓冲区归约设计。
5. Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, and Zirui Liu. **[Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](https://arxiv.org/abs/2511.17826)**. arXiv:2511.17826, November 2025 (ICML 2026); code repository [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility) (`main` @ `09ed20f0`, 2026-05-29). — 提出跨 TP 尺寸的树状不变内核 TBIK 及 Hopper `wgmma` Warp-Specialized 后端，消除 vLLM（`TP > 1`）与 FSDP（`TP = 1`）之间的概率偏差。
6. Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. **[Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](https://arxiv.org/abs/2506.09501)** (v1 preprint title: *Give Me FP32 or Give Me Death? Challenges and Solutions for Reproducible Reasoning*). arXiv:2506.09501, June/October 2025 (NeurIPS 2025 Oral). — 实证 batch size、卡数与精度格式如何经由浮点舍入序改变推理链与评测结果。
