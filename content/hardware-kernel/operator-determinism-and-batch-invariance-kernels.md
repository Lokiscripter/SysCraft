---
title: "算子确定性与 Batch 一致性内核：从浮点归约序到 vLLM、SGLang 与 DeepSeek-V4 工程落地"
subtitle: "拆解 temperature=0 仍不确定的内核根因，贯通 RMSNorm、GEMM、Split-KV 与滑窗前缀缓存块并集偏差，对照主流推理栈与 RL 训推对齐实践"
date: "2026-12-23"
updated: "2026-12-23"
category: "hardware-kernel"
keywords: ["Batch Invariance", "FlashAttention", "vLLM", "SGLang", "训推一致性"]
summary: "即使将采样温度设为 0，大语言模型推理在动态批处理与前缀缓存下仍会出现输出漂移。本文从形式化定义与三类九项内核根因出发，拆解 RMSNorm、GEMM、Split-KV 与滑窗注意力块并集偏差，系统梳理 Thinking Machines Lab、vLLM、SGLang、DeepSeek-V4 与 TBIK 的内核实现及 RL 训推对齐权衡。"
featured: false
---

将大语言模型的采样温度设为 `temperature = 0`（贪婪解码）后，把同一条 Prompt 连续发往在线推理服务，返回结果仍可能出现词元分叉。许多工程排障会把原因笼统归结为「GPU 并发执行 + 浮点加法不满足结合律」。这个解释只说对了一半：标准 Transformer 前向推理里几乎不依赖竞争写入的 `atomicAdd`，只要两次调用的输入张量与批形状（Batch Shape）完全一致，绝大多数 GPU 算子本身是单次运行可复现的。

导致 `temperature = 0` 在生产服务中失效的直接诱因，是算子缺少 **Batch 一致性（Batch Invariance）**。在线服务会随实时负载动态拼批、切分 Chunked Prefill，并在命中前缀缓存（Automatic Prefix Caching, APC / RadixAttention）后缩短单次调用的 Query 长度。当张量形状、切分块边界或物理页表排布发生变化时，高性能内核会自动切换分核策略、归约分块或累加模板。受 IEEE-754 浮点舍入非结合律约束，同一个逻辑 token 经过不同的归约树，最终在半精度下产生逐比特漂移；只要某一步 `argmax` 附近两个候选词的 logit 差值小于舍入误差，自回归生成就会从此走向完全不同的序列。

> [!NOTE] 本文符号约定与上游核验基线
> 全文以单请求或批处理视角展开：$B$ 表示批大小，$M$ 表示当前前向步的活跃 Query token 总数，$K$ 与 $N$ 分别表示矩阵乘法的归约维与输出维，$L_{\mathrm{kv}}$ 表示注意力可见历史键值长度，$B_r, B_c$ 分别表示 FlashAttention 的 Query 与 KV 分块大小。
>
> 文中引用的框架开关、模块路径与实测结论均核验自公开一手基线：Thinking Machines Lab 博客（2025-09-10）及 [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops)（`main` @ `f22b1fbe`，2025-11-04）；[`vllm-project/vllm`](https://github.com/vllm-project/vllm)（`docs/features/batch_invariance.md` @ `bb010d53`，2026-12-17；`vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`，2026-12-18）；[`sgl-project/sglang`](https://github.com/sgl-project/sglang)（`docs/docs/advanced_features/deterministic_inference.mdx` 与 `python/sglang/srt/batch_invariant_ops/` @ `9d16b6be`，2026-12-22）；DeepSeek-V4 技术报告（`arXiv:2606.19348`，2026-04-26）第 3.3 节；TBIK 论文（`arXiv:2511.17826`，ICML 2026）及 [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility)（`main` @ `09ed20f0`，2026-05-29）。

---

## 1. 现象与形式化定义：从算子精度到训推逐比特一致

讨论「确定性」之前，需要先区分工程团队在精度验收、服务回归和强化学习（RL）对齐中容易混用的四个层级。把不同层级的目标混为一谈，往往会导致算子侧已经满足单次复现、系统侧却在前缀缓存或分布式训练里持续掉点。

### 1.1 四层一致性谱系与验收边界

针对特定硬件平台上的单一算子或整网执行路径，数值一致性按约束强度可分为四个递进层级：

![从算子精度、单次运行确定性、Batch 一致性到整网训推逐比特一致的四层递进关系与根因边界](./assets/determinism-batch-invariance-hierarchy.svg)

各层级的比较对象、前置条件与验收口径如下表所示：

| 层级 | 定义名称 | 比较对象与前置条件 | 验收标准 | 典型破坏源 |
| :--- | :--- | :--- | :--- | :--- |
| Level 0 | **算子精度（Precision）** | 指定 dtype、功能分支与输入范围，将算子输出与 FP32/FP64 参考实现对比 | 最大绝对/相对误差或余弦相似度满足阈值 | 低精度缩放溢出、缺少 Safe Softmax |
| Level 1 | **确定性计算（Run-to-Run Determinism）** | 固定输入张量数值、配置、初始状态与执行环境，对同一路径多次重复执行 | 各次输出**逐比特一致**（0 bit 差异） | 反向传播 `atomicAdd` 竞争、未定序异步归约 |
| Level 2 | **Batch 一致性（Batch Invariance）** | 保持对应 token 的输入数值、可见前缀、位置与 Mask 语义等价，改变批大小、样本位置、分段长度或页表排布 | 对应 token 的输出张量**逐比特一致** | 动态 Split-K/Split-KV、按长度切模板、块级窗口并集跳过 |
| Level 3 | **训推一致性（Train-Infer Consistency）** | 模型权重与逻辑输入等价，对比推理引擎 Rollout 前向与训练框架前向的对应输出（尤其是 `log_prob`） | 对应 token 的 logits 与 `log_prob` 逐比特一致（$\mathrm{KL} = 0$） | TP/EP/CP 并行拓扑不一致、算子栈差异、MoE 路由跳变 |

> [!IMPORTANT] 算子边界与整网边界的分工
> Level 1 与 Level 2 属于**单算子契约**，可以在单算子单元测试中独立验收；Level 3 属于**整网系统契约**，即使所有单算子都满足 Batch 一致性，若训练框架与推理引擎采用不同的并行切分（例如训练用 FSDP `TP=1`、推理用 `TP=4`）、不同的 Attention 实现或不同的 MoE 路由重放策略，整网训推仍会出现数值偏差。

### 1.2 Batch 一致性的七类典型触发场景

在线推理与强化学习训练中，同一个逻辑 token 会在七类典型场景下以完全不同的输入形状进入底层算子：

| 场景类别 | 典型调用变化 | 比对对象与语义等价前提 |
| :--- | :--- | :--- |
| **Batch 间拆分与合并** | 批大小 $B=8$ 拆成两次 $B=3$ 与 $B=5$ 调用 | 按样本索引还原对应关系，逐比特比对每个样本的输出 |
| **Batch 样本位置置换** | 同一批中样本 A 与样本 B 交换槽位顺序 | 比较同一样本、同一逻辑位置的 token 输出 |
| **Chunked Prefill** | 单条 $7\text{K}$ 序列拆成 $4\text{K}$ 与 $3\text{K}$ 两段调用 | 后一段保留完整历史 KV，且位置编码与因果 Mask 等价 |
| **前缀缓存增量（APC / Radix）** | 首次全量输入 $384+16$ token；二次命中前 $384$ 缓存，仅输入末尾 $16$ 个 Query token | 比对末尾 $16$ 个对应 token 的输出 |
| **共享前缀、不同总长** | 请求 A（$377$ token）与请求 B（$458$ token）共享前 $256$ token，对比「先 A 后 B 复用缓存」与「直接全量算 B」 | 共同前缀 $256$ token 与后续 $202$ token 均需逐比特一致 |
| **上下文并行（CP）切分** | 对比 `CP=1` 全序列输入与 `CP=4` 下单 Rank 局部 KV 切片 | 还原全局 token 位置，且各 Rank 可见 KV 内容完全等价 |
| **KV 物理页表重排** | PagedAttention 中逻辑 KV 内容相同，但 `block_table` 物理页地址分别为升序与逆序/乱序 | 逻辑映射等价，检验物理寻址是否改变 KV 累加顺序 |

以前缀缓存（APC）场景为例，用户连续两次发送完全相同的 Prompt `A + B + C`（假设前缀缓存按 128 token 分页，`A + B` 占满整数页，`C` 不足一页）：

- **第 1 次调用（缓存未命中）**：算子接收完整序列 `A + B + C`，Query 长度为 $\operatorname{len}(A+B+C)$。
- **第 2 次调用（缓存命中 `A + B`）**：推理引擎直接复用 `A + B` 的历史 KV，仅把未命中的 `C` 送入算子，Query 长度骤降为 $\operatorname{len}(C)$。

虽然两次调用中属于 `C` 的每个 token 看到的可见 KV、位置索引与因果掩码完全相同，但送入 Attention 和 Linear 的张量第一维 $M$ 发生了数量级变化。Batch 一致性要求：第 1 次输出中末尾 $\operatorname{len}(C)$ 个 token 的结果，必须与第 2 次全部 $\operatorname{len}(C)$ 个 token 的输出逐比特一致。

---

## 2. 浮点非结合律之外：为什么批大小变化会改写归约树

### 2.1 IEEE-754 舍入与最小可复现实验

IEEE-754 浮点数使用有限位宽的尾数（FP32 为 23 位显式尾数，BF16 仅为 7 位显式尾数）表示实数。每次加法都需要把较小操作数的尾数右移对齐指数，并在末位舍入，因此浮点加法不满足结合律：

$$
(a \oplus b) \oplus c \neq a \oplus (b \oplus c)
$$

其中 $\oplus$ 表示带舍入的浮点加法。举一个极简数值算例：在 FP32 中取 $a = 10^{7}$、$b = -10^{7}$、$c = 0.25$，按 $(a \oplus b) \oplus c$ 计算得到 $0.25$；若先算 $a \oplus c$，由于指数相差过大，$c$ 在对齐尾数时被完全舍掉，$(a \oplus c) \oplus b$ 的结果会变成 $0.0$。

在大模型前向计算中，真正把这条性质放大的不是单次加法，而是**归约树结构随批形状动态切换**。下面这段最小 PyTorch 脚本演示了同一行输入在 $B=1$（矩阵-向量乘风格）与 $B=2048$（大矩阵乘风格）下调用 `torch.mm` 时的逐比特差异：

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

在标准 CUDA / cuBLAS 环境下运行上述脚本，`out_single` 与 `out_batched` 在数学上计算的是同一行点积，却几乎总会报告 `bit_equal=False`，最大绝对误差在 BF16 下可达 $10^{-2}$ 量级。这个误差经过数十层残差连接、RMSNorm 与 Softmax 放大后，足以翻转贪婪解码的最高分词元。

### 2.2 三类九项算子根因分类法

从单算子排障经验看，所有破坏 Batch 一致性的根因都可以收敛为一句话：**不同输入形状或物理排布触发了不同的切分、模板或访存决策，使同一 token 经历了不同的归约树**。下面的因果链展示了这一过程如何在运行时逐级放大：

```mermaid
%% caption: 运行时批形状与页表变化如何经由内核调度改写归约树并引发贪婪解码词元翻转
flowchart LR
    A["动态批大小 / Chunked Prefill / APC / 页表排布"] --> B["内核自适应分派 (Tile / Split-K / Split-KV / 模板阈值)"]
    B --> C["同一 token 经历不同的浮点归约树与重缩放次数"]
    C --> D["IEEE-754 尾数舍入路径分叉 (ULP 级偏差)"]
    D --> E["多层残差与 Softmax 放大偏差"]
    E --> F["Argmax 边界翻转或 RL log_prob 偏移"]
```

将内核实现拆解到工程检查点，风险集中在三个层面、共九类具体触发项：

| 编号 | 风险层面 | 具体内核行为 | 破坏逐比特一致性的机制 |
| :--- | :--- | :--- | :--- |
| **R1** | 切分与边界 | 归约起点或遍历顺序随形状/并行切分偏移 | 改变局部归约的起点与分段对齐方式（如 CP 局部 KV 切片） |
| **R2** | 切分与边界 | 归约轴分块大小（$B_K$ 或 $B_c$）随形状变化 | 改变分段累加边界，等价于重排加法括号 |
| **R3** | 切分与边界 | 核间（Inter-SM / Inter-CTA）基本块划分随形状动态调整 | 同一 token 归属的计算单元与调度拓扑变化 |
| **R4** | 切分与边界 | 核内（Intra-CTA / Warp）归约分段随形状变化 | 线程束内或片上缓冲区的分段归约顺序漂移 |
| **R5** | 切分与边界 | 跨核切分归约轴（Split-K / Split-KV / Split-Reduction） | 切分数随批大小动态增减，二次归并的输入项数与顺序随之改变 |
| **R6** | 算法与模板 | Softmax / ReduceSum 按实际调用长度切换归约模板 | 例如尾块长度 `< 512` 与 `>= 512` 落入两套求和算法，累加序不同 |
| **R7** | 算法与模板 | 逐块重缩放或数值补偿次数随参与块数变化 | 块级窗口并集多扫入一个全 `-inf` KV 块时，触发额外状态更新或补偿 |
| **R8** | 算法与模板 | 主内核按 $(M, N, K)$ 启发式切换模板 | 不同模板的指令排布、片上累加粒度或 Tensor Core 映射不同 |
| **R9** | 搬运与寻址 | 非连续页表的合并搬运按物理地址重排读取顺序 | `block_table` 非升序时合并 DMA 反转逻辑 KV 遍历顺序，改写累加序 |

前八项（R1–R8）来自**形状驱动的自适应决策**，第九项（R9）来自**运行时物理地址驱动的搬运优化**。这意味着单靠固定 batch size 测试无法覆盖所有风险，必须同时覆盖前缀缓存命中、尾块阈值、上下文并行和乱序页表。

---

## 3. 核心算子逐层拆解：RMSNorm、GEMM 与 Attention

Thinking Machines Lab 在 2025 年 9 月的专题分析中指出，标准大语言模型推理链路里真正执行跨元素归约的算子核心只有三类：**RMSNorm**、**矩阵乘法（GEMM / MatMul）**与 **Attention**（以及分布式并行时的 **All-Reduce / Reduce-Scatter**）。只要把这几类算子的归约树锁定为批无关结构，整条推理前向链就能达到逐比特 Batch 一致。

### 3.1 RMSNorm 与 GEMM：从动态切分到固定归约序

![RMSNorm 动态切分归约与数据并行行归约对比，以及 GEMM 动态 Split-K 与固定分段顺序累加策略对比](./assets/batch-invariant-rmsnorm-gemm-strategies.svg)

**1. RMSNorm 的批无关策略**

RMSNorm 对每个 token 向量 $\mathbf{x} \in \mathbb{R}^{D}$ 沿隐藏维计算均方根：

$$
\operatorname{RMS}(\mathbf{x}) = \sqrt{\frac{1}{D} \sum_{i=1}^{D} x_i^2 + \varepsilon}, \qquad \mathbf{y} = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})} \odot \mathbf{w}
$$

- **常规高性能做法（破坏一致）**：当批大小 $B$ 很大（例如 $B \ge 256$）时，每个 SM/CTA 负责一行，做数据并行；但当解码步的批大小 $B$ 远小于 GPU 的 SM 数量（例如 H100 上 $B = 4$ 而 SM 为 132）时，部分内核会启用 **Split-Reduction**，把同一行拆到多个 CTA 上并行求平方和再跨块归并。同一行在 $B=4$ 与 $B=256$ 下走了两棵不同的求和树。
- **批无关做法**：强制**严格的数据并行行归属（1 CTA 独占 1 行）**，在 CTA 内部按固定向量宽与固定 Warp 归约树在 FP32 中累加 $\sum x_i^2$，不受批大小 $B$ 影响。由于 RMSNorm 在整网总耗时中占比极低（通常不足几个百分点），小批量时牺牲少量 SM 并行度换取严格一致性几乎不抬高端到端延迟。

**2. GEMM 的批无关策略与分段 Split-K 演进**

矩阵乘法 $C_{mn} = \sum_{k=1}^{K} A_{mk} B_{kn}$ 占大模型推理算力的主体，也是批不一致的重灾区。传统 cuBLAS 库会根据矩阵行数 $M$（即当前步活跃 token 数）动态选择不同的分块尺寸 $(B_M, B_N, B_K)$，并在小 $M$ 解码步启用 **Split-K** 或 **Stream-K** 将 $K$ 维拆分到多个 SM 并行累加。

业界目前形成了两条成熟的批无关 GEMM 路线：

1. **固定分块、禁用动态 Split-K（基础路线）**：Thinking Machines Lab 的 `batch_invariant_ops` 与早期集成方案通过 `torch.Library` 拦截 `torch.mm` / `torch.addmm`，使用固定的 Triton Persistent MatMul 配置（锁定 $B_K$ 与内循环顺序），牺牲约 20% 的小批量峰值吞吐换取批无关性。DeepSeek-V4 则端到端用自研 **DeepGEMM** 替代 cuBLAS，在绝大多数场景放弃 Split-K 并通过底层调度优化补回性能损失。
2. **固定分段数 $S$ 的双路径同序累加（2026 年主流高性能路线）**：针对解码阶段 `down_proj`、`o_proj` 等大 $K$ 瘦矩阵（小 $M$ 时彻底禁用 Split-K 会导致严重波次量化与算力闲置），vLLM 在 PR `#75082`（`vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`）与 SGLang（`_segmented_matmul_kernel`）引入了**固定分段数 Split-K** 机制。无论 $M$ 大还是小，都将 $K$ 维固定划分为 $S$ 个等长段 $\mathcal{K}_0, \dots, \mathcal{K}_{S-1}$：
   - **解码小 $M$ 路径**：启动两阶段 Split-K，每个 CTA 计算一个段 $\mathcal{K}_s$ 的 FP32 局部和，第二个 Kernel 严格按 $s = 0, 1, \dots, S-1$ 的顺序汇总。
   - **预填充大 $M$ 路径**：单阶段 Persistent Kernel 内部显式写出外层 `for seg in range(S)` 与内层 `seg_acc` 局部累加器，最后按完全相同的顺序 `accumulator += seg_acc` 合并！

下面这段精简 Python 骨架展示了两条路径为何在数学与比特层面严格等价：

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

把 `SEGMENTS` 锁定为仅依赖权重维度 $(N, K)$ 的静态常量后，解码阶段得以重新享受 Split-K 带来的多 SM 并行加速，同时与预填充阶段保持完全一致的括号结合顺序：

$$
C_{mn} = \left(\cdots\left(\left(P_0 \oplus P_1\right) \oplus P_2\right) \cdots \oplus P_{S-1}\right), \qquad P_s = \sum_{k \in \mathcal{K}_s} A_{mk} B_{kn}
$$

### 3.2 Attention Split-KV：固定切分数与固定切块大小

Attention 算子的批不一致结构比 GEMM 更隐蔽，因为 Online Softmax 不仅在 $K, V$ 维做乘加，还会在每个 KV 块之间维护滚动最大值 $m$、分母 $\ell$ 与指数重缩放系数 $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$（完整递推推导见站内 [Safe Softmax、Online Softmax 与 FlashAttention 分块推导](/post/online-softmax-flashattention-tiling-and-mask-nan)）。

![Attention 固定切分数与固定切块大小 Split-KV 机制对比，以及 TBIK 跨张量并行维度统一二叉树归约拓扑](./assets/batch-invariant-attention-fixed-split.svg)

在长上下文解码阶段，单个 Query 对应极长的 KV Cache，仅靠 Batch 与 Head 维无法填满 GPU 上百个 SM，因此 FlashDecoding 等内核引入了 **Split-KV**，将 KV 序列拆给多个线程块并行做 Online Softmax，再由合并内核用 Log-Sum-Exp（LSE）汇总：

- **固定切分数（Fixed Split-Count，破坏 Batch 一致性）**：传统 FlashDecoding 根据当前并发请求数 $B$ 动态决定总切分数 $S_{\mathrm{splits}}$（例如 $B=1$ 时切 16 份，$B=8$ 时切 2 份），每份长度 $\lceil L_{\mathrm{kv}} / S_{\mathrm{splits}} \rceil$ 随 $B$ 剧烈变化。结果是同一条序列的 KV 被切在不同位置，每次 LSE 重缩放合并的分组边界完全改变，输出随之漂移。
- **固定切块大小（Fixed Split-Size，实现 Batch 一致性）**：Thinking Machines Lab、vLLM 与 SGLang 将切分策略改为**固定每块 KV 长度** $C_{\mathrm{kv}}$（例如固定每 256 个历史 token 划为一个 Split）。无论当前批大小 $B$ 是 1 还是 64，也无论前缀缓存命中的长度是多少，历史 KV 永远在相同的绝对偏移处切分，归并内核按固定块序合并部分 LSE 与部分输出，从而保证逐比特一致。
- **双内核同序波次填充（DeepSeek-V4 进阶方案）**：完全放弃跨 SM Split-KV 会造成解码尾波（Final Partially-Filled Wave）出现严重的波次量化（Wave Quantization），拖累 GPU 利用率。DeepSeek-V4 技术报告第 3.3 节为此提出**双内核批无关解码策略**：满载波次调用单 SM 内核独立算完整条序列以保吞吐；最后一个未填满的尾波调用多 SM 内核协作降低延迟，并利用 Hopper/Blackwell 线程块簇（Thread Block Cluster）内的**分布式共享内存（DSMEM）**高速交换中间结果，同时精心构造多 SM 内核的归约路径，使其累加序与单 SM 内核**逐比特完全一致**，把批无关解码的额外开销压到可忽略水平。

此外，在开启 Prefix Caching（APC / RadixAttention）或 Chunked Prefill 时，Attention 内核常需要同时读取「缓存页表中的历史 KV」与「当前步新计算的 KV」。如果内核把历史缓存与新 KV 拆成两段独立循环、导致某段长度不是 $B_c$ 的整数倍，就会在拼接处产生与全量 Prefill 不同的 KV 块边界。标准解法是**先将当前步新算出的 $K, V$ 统一写回 KV Cache 页表，再由 Attention 内核按统一的绝对位置分块读取完整 KV**。

### 3.3 滑动窗口与前缀缓存陷阱：块级并集跳过、CP 边界与页表寻址

即使关闭了动态 Split-KV 并固定了主循环模板，生产级 Attention 算子中仍有四类极易漏网的隐蔽边界会导致逐比特分叉。第一类也是最反直觉的一类，发生在**滑动窗口注意力（Sliding Window Attention, SWA）与前缀缓存（APC）叠加**的场景中。

![滑动窗口注意力与前缀缓存叠加时，q=256 块级窗口并集遍历 3 个 KV 块与 q=1 增量调用遍历 2 个 KV 块引发同一 token 逐比特分叉的完整算例](./assets/sliding-window-block-union-divergence.svg)

看一组完整可手算的参数：设总 KV 长度 $L_{\mathrm{kv}} = 2100$，滑动窗口大小为 $512$（逻辑位置 $p$ 的 Query 可见区间为 $[p - 511, p]$），算子内部 Query 分块 $B_r = 256$、KV 分块 $B_c = 512$。于是长度 2100 的 KV 序列被固定切为 5 个 KV 块：

- Block 0：$[0, 512)$；Block 1：$[512, 1024)$；Block 2：$[1024, 1536)$；Block 3：$[1536, 2048)$；Block 4：$[2048, 2100)$。

现在考察同一个末尾 token——逻辑位置 $p = 2099$，它的单 token 滑动窗口固定为 $[2099 - 511, 2099] = [1588, 2099]$。对比两次调用：

| 调用方式 | 当前 Query 块范围 | 块级窗口并集 | 并集起点所在 KV 块 | 跳过的 KV 块 | 实际遍历的 KV 块 | Token 2099 经历的块循环次数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Call A（全量 / 分块 Prefill，$q = 256$）** | $[1844, 2099]$ | $[1844 - 511, 2099] = [1333, 2099]$ | Block 2 $[1024, 1536)$ | Block 0, 1 | **Block 2, 3, 4** | **3 次** |
| **Call B（APC 缓存命中，$q = 1$）** | $[2099, 2099]$ | $[2099 - 511, 2099] = [1588, 2099]$ | Block 3 $[1536, 2048)$ | Block 0, 1, 2 | **Block 3, 4** | **2 次** |

Token 2099 在两次调用中的逻辑可见掩码完全一致，但在 Call A 中，由于算子按整个 Query 块 $[1844, 2099]$ 的窗口并集做跳过优化，Token 2099 被裹挟着多执行了 **Block 2** 的一轮计算。这一步为什么会破坏逐比特一致？存在两重机制：

1. **全 `-inf` 块的额外状态更新或逐块补偿**：在 Block 2 中，Token 2099 对应的所有注意力分数都被 Mask 为 $-\infty$（数学贡献为 0）。但如果内核在每个遍历到的 KV 块上都执行一次逐块精度补偿、有限哨兵初始化（如用 `-FLT_MAX` 而非精确 $-\infty$）或无条件重缩放，那么 3 块循环就会比 2 块循环多出 1 次 $10^{-6}$ 量级的数值扰动或状态更新，直接导致 $O_A(2099) \neq O_B(2099)$。处理这类问题的根治方式，是关闭依赖遍历块数的逐块补偿算法，并确保全 Mask 块在标准 Online Softmax 下严格执行零副作用跳过（不改写 $(m, \ell, O)$ 状态，参见 [全 Mask NaN 防护机制](/post/online-softmax-flashattention-tiling-and-mask-nan)）。
2. **跨块交界处的实际归约边界漂移**：对于同一 Query 块内窗口恰好跨越 $1536$ 的其他 token，或当调用切分改变 KV 块起点时，真实有效键值被拆进不同的 Online Softmax 迭代轮次，即使采用标准 Online Softmax 也会因浮点非结合律产生逐比特差异。

除块级窗口并集外，Attention 工程落地中还有三类高频隐藏陷阱需要一并治理：

1. **尾块长度触发 Softmax 归约模板切换（对应 R6）**：部分底层向量指令库会按当前块实际长度分派归约模板，例如 KV 块长度 `< 512` 走通用 ReduceSum 模板，`>= 512` 走高性能向量归约模板。当两次调用仅差 1 个 token（例如 `kv = 2047` 与 `kv = 2048`，尾块分别为 511 与 512）时，共同前缀在最后一个块落入不同模板，累加序立刻分叉。在批无关模式下，应固定 KV 内部归约块长（例如统一按 $256$ 分块），锁死底层单一归约模板。
2. **上下文并行（CP）下的局部 KV 起点偏移（对应 R1/R2）**：训练开启 `CP=4` 处理长度 $16384$ 的序列时，Rank 1 负责全局 Query 区间 $[4096, 8192)$。若滑动窗口向前看 $2047$ 个 token，为节省通信通常只拷贝局部 KV 区间 $[2049, 8192)$。如果算子直接从局部下标 `0`（对应全局 `2049`）开始按 $B_c = 512$ 切块，其分块边界（`2049, 2561, ...`）就会与 `CP=1` 从全局 `0` 建立的边界（`2048, 2560, ...`）整体错位 1 个 token。解决这一问题需要**模型侧与算子侧协同**：将局部 KV 起点向左对齐到全局 $B_c$ 整数倍（本例对齐到 `2048`），把多取的 1 个 token 置为 Mask，并传入全局对齐偏移量。
3. **PagedAttention 非升序页表引发的合并搬运倒序（对应 R9）**：为减少片外到片上的 DMA 搬运次数，某些稀疏或分页 Attention 算子会把相邻两个逻辑 KV 页合并为一次带 `srcStride` 的跨步搬运，并取两页中较小的物理地址作为起始偏移。由于硬件指令通常要求 `srcStride >= 0`，当 `block_table` 中物理页地址出现逆序（`addr1 > addr2`）时，合并搬运会先把后一个逻辑页搬入片上缓冲区，再搬前一个逻辑页，悄然翻转 KV 累加顺序，造成同一逻辑 KV 在不同页表分配历史下出现约 $10^{-3}$ 量级的偶发误差。修复方法很直接：在批无关模式下，检测到 `addr1 > addr2` 时放弃合并、改为按逻辑顺序分两次搬运。

---

## 4. 前沿框架与实验室方案：Thinking Machines Lab、vLLM、SGLang、DeepSeek-V4 与 TBIK

2025 年秋季至 2026 年底，Batch 一致性迅速从单点研究原型演进为推理引擎与前沿大模型的基础设施标配。不同团队针对各自硬件与业务约束，给出了清晰分层的工程实现。

### 4.1 Thinking Machines Lab 与 vLLM / SGLang 工程栈对比

![vLLM VLLM_BATCH_INVARIANT=1 与 SGLang --enable-deterministic-inference 端到端批无关推理栈及其向 RL 训练回环的对齐接口](./assets/vllm-sglang-batch-invariant-stack.svg)

Thinking Machines Lab 在 2025 年 9 月开源了 `batch_invariant_ops`（`f22b1fbe`），核心机制是通过 `torch.Library` 透明劫持 `torch.mm`、`torch.addmm`、`torch.log_softmax`、`torch.mean` 等算子，将不确定的后端替换为批无关 Triton 内核，在 vLLM 概念验证中把 1000 次并发采样的唯一输出种类从 18 种收敛为 1 种。

此后，vLLM 与 SGLang 将这套思路全面工程化，并推进到了 CUDA Graph、量化、MoE、分布式通信与多硬件平台：

| 维度 | Thinking Machines Lab (`batch_invariant_ops`) | vLLM (`VLLM_BATCH_INVARIANT=1`) | SGLang (`--enable-deterministic-inference`) |
| :--- | :--- | :--- | :--- |
| **开启方式** | `with set_batch_invariant_mode():` 上下文管理器 | 环境变量 `VLLM_BATCH_INVARIANT=1`（跟踪议题 `#27433`） | 启动参数 `--enable-deterministic-inference`（跟踪议题 `#10278`） |
| **硬件支持** | NVIDIA CUDA（原型为主） | NVIDIA CC 8.0+、AMD Instinct（`gfx90a/942/950`）、Intel XPU（`TRITON_ATTN`） | NVIDIA（Hopper/Blackwell 及更早架构）、AMD ROCm（`triton`/`aiter`）、Ascend NPU、Intel XPU |
| **Attention 后端与前缀缓存** | 固定 Split-Size KV 概念验证 | FlashAttention / Triton 固定切块；视觉编码器在 Hopper FA3 下禁用 Split-KV，B200 回退 FA2 | 支持 `fa3`、`fa4`、`triton`、`flashinfer`、`ascend`、`intel_xpu`；**Radix Cache 确定性支持 `fa3`/`fa4`/`triton`/`ascend`**（`flashinfer` 暂不支持 Radix Cache 确定性） |
| **GEMM 与 CUDA Graph** | Triton 固定分块 Persistent MatMul | Ada/Hopper/Blackwell 调优表 + **Breakable CUDA Graphs**（`VLLM_USE_BREAKABLE_CUDAGRAPH=0` 可关）+ PR `#75082` 固定分段 Split-K + Humming WNA16 混合精度线性核 | 默认 DeepGEMM / Triton Segmented MatMul；SM100/103/107 + FlashInfer ≥ 0.7.4 启用 `mm_bf16(..., batch_invariant=True)` 与 MXFP8 批无关量化/矩阵乘；完整支持 CUDA Graph |
| **MoE 与 LoRA 适配** | 未覆盖 | LoRA shrink 固定 8 份 K-chunk 定序求和（无原子操作）；MoE LoRA 拆分 shrink/expand 核 | SM100+ + FlashInfer ≥ 0.7.7 支持批无关 BF16 `MoELayer`；`--rl-on-policy-target` 默认保留 Triton MoE Runner 以便与训练侧对齐 |
| **分布式通信（TP）** | 单卡为主 | 强制固定 Rank 累加序的自定义 All-Reduce（禁用 FlashInfer/AITER/QuickReduce AR，要求字节数为 16 的倍数）+ `reduce_scatter_batch_invariant`（All-to-All 后定序 FP32 求和） | 平台定制确定性 All-Reduce（如 AMD `deterministic_all_reduce.hip`）与确定性 Reduce-Scatter |
| **采样与 RL 对齐** | 演示贪婪解码 | 采样器、投机解码与 Prompt `logprobs` 统一从连续 FP32 logits 计算 `log_softmax(logits.float())`，确保与 RL 训练器逐比特对齐；配套 `vllm-project/zero-mismatch-rl` | 支持非贪婪采样（`temperature > 0`）确定性，通过请求级 `sampling_seed`（默认 42）服务 GRPO 多样化可复现采样；深度集成 Slime / Miles |

下面给出 vLLM 与 SGLang 启用批无关推理及执行确定性验证的标准命令：

```bash title="launch_and_verify_batch_invariant.sh"
# 1. vLLM：开启批无关在线服务（可按需设置 VLLM_USE_BREAKABLE_CUDAGRAPH=0 排查图捕获差异）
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

DeepSeek-V4 技术报告（`arXiv:2606.19348`）第 3.3 节将「高性能批无关与确定性内核库」提升为核心基础设施设计目标，直接贯通预训练、后训练与推理全链路。与仅针对推理前向打补丁的做法不同，DeepSeek-V4 同时解决了**前向批无关性能损失**与**反向传播非确定性**两大工程难题：

```mermaid
%% caption: DeepSeek-V4 前向双内核波次调度与反向无原子缓冲区归约路径
flowchart TD
    subgraph FWD["前向批无关路径 (Batch Invariance)"]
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

结合其 TileLang 领域特定语言（结合 Host 代码生成降低启动开销，并用 SMT 求解器做形式化整数分析保障地址与分块变换的精确性），DeepSeek-V4 在四个关键点上建立了端到端确定性：

1. **双内核同序解码（Attention Forward）**：单 SM 核处理满载波次，多 SM 核借由 Thread Block Cluster 的 DSMEM 处理尾波，两条路径严格对齐累加序，兼顾零批漂移与高 SM 利用率。
2. **DeepGEMM 端到端替代 cuBLAS**：摒弃 cuBLAS 不可控的启发式分派与默认 Split-K，通过定制调度在非 Split-K 路径下追平甚至超过常规 Split-K 性能。
3. **稀疏注意力与 MoE 反向消除 `atomicAdd` 竞争**：常规稀疏注意力反向会对共享 KV 梯度做原子加，MoE 反向跨 Rank 多 SM 并发写入接收缓冲区也会产生写位次竞争。DeepSeek-V4 分别采用「每 SM 独立缓冲 + 全局定序汇总」与「单 Rank 内 token 顺序预处理 + 跨 Rank 缓冲区隔离」，彻底关闭反向传播的并发不确定性。
4. **超窄输出投影的确定性两阶段 Split-K**：对于输出维度仅为 24 的超窄投影矩阵乘，小批量下必须使用 Split-K 才能避免硬件极度空转；内核将各 Split 局部和写入独立缓冲，再由后续确定性归约核按固定次序合并，在保留加速比的同时守住逐比特可复现。

### 4.3 跨张量并行维度对齐：TBIK 层次化二叉树归约

即使单卡或固定 TP 下的所有算子都已满足 Batch 一致性，强化学习生产集群里仍存在一个天然的并行拓扑失配：**推理 Rollout 引擎通常开启多卡张量并行（例如 vLLM `TP = 4`）以压低单步解码延迟，而训练引擎往往采用 FSDP（`TP = 1`）**。

张量并行会在行切分线性层（Attention `o_proj` 与 FFN `down_proj`）沿归约维 $K$ 将权重分片到不同 GPU，每张卡各自算出局部矩阵乘结果后，再通过集合通信 All-Reduce 跨卡求和。当 `TP = 1` 时，整条 $K$ 维在一张卡内线性或按分块顺序累加；当 `TP = 4` 时，四张卡先各自求完 $K/4$ 的局部和，再通过 Ring 或 Tree All-Reduce 合并——两者的加法结合顺序截然不同，必然引入逐比特差异。

Zhang 等人在 **TBIK（Tree-Based Invariant Kernels，arXiv:2511.17826，ICML 2026）** 中提出了跨 TP 尺寸的根治思路（详见上文图 4 下半部分）：

- **统一的层次化二叉树归约契约**：将行并行层的 $K$ 维划分为固定粒度的叶块（例如每块 $B_K = 256$），无论部署在 `TP = 1`、`TP = 2` 还是 `TP = 4` 上，卡内归约与跨卡定制 Tree All-Reduce 严格遵循**同一棵平衡二叉树拓扑**，例如始终按 $(P_0 \oplus P_1) \oplus (P_2 \oplus P_3)$ 合并局部结果。
- **工程性能演进**：TBIK 最初在 Triton 中实现并集成到 vLLM 与 FSDP（`VLLM_BATCH_INVARIANT=1 VLLM_TP_INVARIANT=1`），验证了 `tp=1` 与 `tp=4` 之间 `0.000000%` 的概率偏差。随后开源仓库（`nanomaoli/llm_reproducibility` @ `09ed20f0`，2026-05）进一步引入了面向 NVIDIA Hopper（`sm_90a`）的 **Warp-Specialized CUDA `wgmma` 后端**——2 个消费者 Warpgroup 执行 `wgmma`、1 个生产者 Warpgroup 执行 `cp.async` 异步搬运，由 CUTLASS `PipelineAsync` mbarrier 协调并保持相同的「FP32 组累加 + BF16 平衡树归约」契约，在 H100 上将典型层吞吐从 Triton 版的 $175\text{–}178\text{ TFLOP/s}$ 提升至 **$293\text{–}371\text{ TFLOP/s}$**（提速 $1.65\times\text{–}2.11\times$）。

---

## 5. 从推理一致到 RL 训推一致：性能权衡与落地清单

### 5.1 为什么 Batch 一致性还不够：RL 训推对齐的剩余缺口

在 GRPO、PPO 或在线策略蒸馏等强化学习训练中，Rollout 引擎生成的采样概率 $\pi_{\text{rollout}}$ 与训练引擎重算的旧策略概率 $\pi_{\text{train}}$ 之间哪怕只有微小的浮点偏移，都会把理论上的 On-Policy 更新悄悄变成隐式 Off-Policy 更新（关于重要性采样比率漂移与截断策略的系统分析，见站内 [RL 重要性采样比率与 GRPO 变体一致性分析](/post/rl-importance-ratio-grpo-variants-consistency)）。

开启算子 Batch 一致性可以彻底消除推理侧随并发负载、Chunked Prefill 与前缀缓存（见 [SGLang RadixAttention 缓存机制](/post/sglang-radix-kv-cache)）波动带来的 `log_prob` 抖动，但要实现真正的 **Level 3 训推逐比特一致**，还必须同步补齐四道系统缺口：

1. **并行切分拓扑对齐**：要么让 Rollout 与 Trainer 使用一致的 TP/EP/CP 切分并把 CP 局部 KV 起点按全局块边界对齐，要么在行并行层引入 TBIK 统一卡内与跨卡归约树。
2. **前向算子栈与数学等价变换统一**：训练前向与推理 Prefill/Decode 需调用统一语义的 Attention 内核与矩阵吸收路径（例如避免训练走未吸收多头投影、推理走矩阵吸收单头投影），否则即使单边批无关，双边依然存在跨算法舍入差。
3. **Log-Softmax 精度与内存连续性对齐**：如 vLLM 实现所示，采样器返回的 `logprobs` 必须基于连续 FP32 logits 执行 `log_softmax(logits.float())`，并与训练器的损失计算口径完全一致。
4. **MoE 离散路由跳变锁定**：在稀疏混合专家（MoE）模型中，Router 门控处 $10^{-4}$ 级别的微小数值波动就可能改变 Top-$k$ 选中的专家编号，进而放大为剧烈的 `log_prob` 偏移。实践中通常将 Batch 一致性与 **Rollout Routing Replay（R2 / R3）** 联合启用（详见站内 [MoE RL 路由重放 R2 与 R3 机制](/post/moe-rl-routing-replay-r2-r3)），SGLang 也为此提供了 `--rl-on-policy-target` 以防止推理侧自动切到与训练侧数值不一致的 MoE Runner。

### 5.2 吞吐开销实测画像与分级落地建议

关闭动态 Split-K、固定归约块长与禁用原子并发累加，本质上是用**部分硬件自适应调度自由度**换取**确定的数值归约树**。公开可复现基准清晰勾勒了这一工程权衡的演进轨迹：

- **早期通用原型（Thinking Machines Lab, 2025-09）**：在完全禁用 Split-K、采用固定分块 Triton MatMul 时，矩阵乘与推理吞吐相对默认路径约有 **~20%** 以上的性能损失。
- **主流开源服务栈（SGLang LMSYS 官方基准, 2025-09）**：在 Qwen 系列模型上启用 `--enable-deterministic-inference`，早期最小原型开销高达 ~61.5%；接入优化后的 FlashInfer / FA3 批无关内核与 CUDA Graph（CUDA Graph 相对最小基线提速达 $2.8\times$）后，端到端延迟开销收敛至 **25%–45%**，平均约 **34.35%**。在 Slime / Miles 等分布式 RL 系统中，通常通过独立扩容 Rollout 推理池来吸收这部分吞吐成本。
- **新一代硬件协同优化（2026 年演进）**：vLLM 的固定分段 Split-K（PR `#75082`）、SGLang 的 SM100+ FlashInfer 批无关 BF16/MXFP8/MoE 内核、TBIK 的 Hopper `wgmma` Warp-Specialized 后端（相对 Triton 提速 $1.65\times\text{–}2.11\times$），以及 DeepSeek-V4 的单 SM + 多 SM DSMEM 双内核策略，正在把批无关开销持续压低到接近默认高性能内核的区间。

![不同一致性层级的吞吐开销谱系以及面向生产对话、评测回归与 On-Policy RL 三类场景的分级落地决策清单](./assets/batch-invariance-tradeoff-and-rollout-checklist.svg)

因此，工程团队无需在所有场景一刀切开启全栈确定性，建议按业务敏感度分级部署，并按五项验收门禁建立自动化回归：

1. **生产高并发对话服务（默认关闭 BI）**：优先保留默认动态调度以获取最高吞吐与最低 TTFT/TPOT；仅在灰度排障、审计抽样或特定高合规租户流量上按需开启批无关模式。
2. **模型评测、Agentic 基准与框架回归（开启 Level 2 批无关）**：启用 `VLLM_BATCH_INVARIANT=1` 或 `--enable-deterministic-inference`，固定 `sampling_seed` 与支持 Radix Cache 确定性的后端（如 `fa3` / `triton`），以 `Unique samples == 1` 作为 CI 准入门禁。
3. **On-Policy 强化学习与训推精度排查（推进 Level 3 全栈对齐）**：Rollout 与 Trainer 同步开启批无关内核，对齐 TP/CP（或引入 TBIK）、统一 FP32 `log_softmax` 并对 MoE 模型叠加 Routing Replay，监控 $|\log \pi_{\text{rollout}} - \log \pi_{\text{train}}|$ 与重要性采样比率分布。

**新算子设计与存量算子排查的五项验收清单**：

- **精度门禁**：开启与关闭批无关开关时，均需满足与参考实现的误差阈值。
- **单次确定性门禁**：固定输入重复执行全部功能分支（含反向传播），输出逐比特一致。
- **批形状不变性门禁**：覆盖 Batch 拆分/合并、样本置换、Chunked Prefill、APC 增量命中以及共享前缀不同总长（含尾块阈值如 511 vs 512）。
- **拓扑与物理排布门禁**：覆盖 CP 局部 KV 起点偏移、PagedAttention 升序/逆序/乱序 `block_table` 以及不同 TP 尺寸下的归约等价性。
- **训推前向门禁**：对比训练前向、推理 Prefill 与推理 Decode 三条路径的对应 token 输出与 `log_prob`，确认逐比特一致或偏差落在明确受控预算内。

---

## 参考文献

1. Horace He and Thinking Machines Lab. **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Thinking Machines Lab Blog, September 10, 2025; companion repository [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops) (`main` @ `f22b1fbe`, 2025-11-04). — 指出 `temperature=0` 非确定性的根源在于算子缺乏 Batch 一致性，并提出 RMSNorm、MatMul 与固定 Split-Size Attention 的批无关实现。
2. vLLM Contributors. **[Batch Invariance Documentation & Determinism Kernels (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/blob/bb010d53/docs/features/batch_invariance.md)** (`docs/features/batch_invariance.md` @ `bb010d53`, 2026-12-17; `vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`, 2026-12-18; tracking issue [#27433](https://github.com/vllm-project/vllm/issues/27433)). — 核验 `VLLM_BATCH_INVARIANT=1` 硬件矩阵、Breakable CUDA Graphs、固定分段 Split-K（PR `#75082`）、定序 All-Reduce/Reduce-Scatter 与连续 FP32 `log_softmax` 采样对齐机制。
3. SGLang Team (LMSYS). **[Towards Deterministic Inference in SGLang and Reproducible RL Training](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/)**. LMSYS Blog, September 22, 2025; upstream documentation [`docs/docs/advanced_features/deterministic_inference.mdx`](https://github.com/sgl-project/sglang/blob/9d16b6be/docs/docs/advanced_features/deterministic_inference.mdx) & [`python/sglang/srt/batch_invariant_ops/`](https://github.com/sgl-project/sglang/tree/9d16b6be/python/sglang/srt/batch_invariant_ops) (`main` @ `9d16b6be`, 2026-12-22; tracking issue [#10278](https://github.com/sgl-project/sglang/issues/10278)). — 核验 `--enable-deterministic-inference` 各 Attention 后端与 Radix Cache 兼容性、FlashInfer 批无关 BF16/MXFP8/MoE 内核、种子化非贪婪采样及吞吐实测数据。
4. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, April 2026 (Section 3.3: *High-Performance Batch-Invariant and Deterministic Kernel Libraries*). — 核验单 SM 与多 SM 线程块簇 DSMEM 双内核同序解码、DeepGEMM 替代 cuBLAS 及反向无原子缓冲区归约设计。
5. Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, and Zirui Liu. **[Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](https://arxiv.org/abs/2511.17826)**. arXiv:2511.17826, November 2025 (ICML 2026); code repository [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility) (`main` @ `09ed20f0`, 2026-05-29). — 提出跨 TP 尺寸的树状不变内核 TBIK 及 Hopper `wgmma` Warp-Specialized 后端，消除 vLLM（`TP > 1`）与 FSDP（`TP = 1`）间的概率偏差。
6. Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. **[Give Me FP32 or Give Me Death? Challenges and Solutions for Reproducible Reasoning](https://arxiv.org/abs/2506.09501)**. arXiv:2506.09501, June 2025 (NeurIPS 2025 Oral). — 系统实证批大小与卡数变化如何经由浮点舍入序改变推理链与评测结果。
