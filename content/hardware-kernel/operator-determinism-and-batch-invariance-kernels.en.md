---
title: "Operator Determinism and Batch-Invariant Kernels: From Floating-Point Reduction Order to vLLM, SGLang, and DeepSeek-V4"
subtitle: "Tracing why temperature=0 still diverges under dynamic batching, dissecting RMSNorm, GEMM, Split-KV, and sliding-window block-union pitfalls, and comparing serving stacks and RL alignment"
keywords: ["Batch Invariance", "FlashAttention", "vLLM", "SGLang", "Train-Infer Consistency"]
summary: "Even at temperature=0, LLM serving engines produce diverging completions under dynamic batching and prefix caching. This article defines four numerical consistency tiers and nine kernel root causes, breaks down RMSNorm, GEMM, Split-KV, and sliding-window block-union drift, compares Thinking Machines Lab, vLLM, SGLang, DeepSeek-V4, and TBIK kernels, and clarifies the MoE routing boundary under bitwise RL alignment."
sourceUpdated: "2026-12-23"
---

Even with greedy decoding (`temperature = 0`), sending the exact same prompt repeatedly to an online LLM serving endpoint can still yield diverging completions. Postmortems often blame GPU concurrency plus floating-point non-associativity. That misses the key step: standard Transformer forward passes rarely use racy `atomicAdd` instructions, and most GPU kernels are already bitwise reproducible run-to-run as long as the input tensors and batch shape stay identical.

What breaks `temperature = 0` in serving systems is the lack of **batch invariance**. Online engines vary batch sizes with live traffic, split long prompts via Chunked Prefill, and shorten the active query length when prefix caching (Automatic Prefix Caching, APC / RadixAttention) hits. Whenever tensor shapes, tile boundaries, or physical page-table layouts shift, throughput-oriented kernels switch core partitioning, reduction chunking, or summation templates. Under IEEE-754 non-associative rounding, the same logical token runs through a different reduction tree and drifts at the bit level; once the logit gap between the top two candidates near `argmax` falls below that rounding error, autoregressive generation forks onto a different trajectory.

> [!NOTE] Notation and Upstream Verification Baseline
> Throughout this note, $B$ denotes batch size, $M$ denotes the number of active query tokens in a forward step, $K$ and $N$ denote the reduction and output dimensions of a matrix multiplication, $L_{\mathrm{kv}}$ denotes visible KV history length, and $B_r, B_c$ denote FlashAttention query and KV tile sizes.
>
> Framework flags, module paths, and benchmark figures cited below were verified against primary upstream snapshots: Thinking Machines Lab blog (2025-09-10) and [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops) (`main` @ `f22b1fbe`, 2025-11-04); [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`docs/features/batch_invariance.md` @ `bb010d53`, 2026-12-17; `vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`, 2026-12-18); [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`docs/docs/advanced_features/deterministic_inference.mdx` and `python/sglang/srt/batch_invariant_ops/` @ `9d16b6be`, 2026-12-22); DeepSeek-V4 technical report (`arXiv:2606.19348`, 2026-04-26), Section 3.3; TBIK (`arXiv:2511.17826`, ICML 2026) and [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility) (`main` @ `09ed20f0`, 2026-05-29).

---

## 1. Symptoms and Formal Definitions: From Operator Precision to Bitwise Train-Inference Equality

Precision tests, serving regressions, and reinforcement learning (RL) train-inference alignment all reuse the word "determinism", but they enforce different constraints. Conflating those tiers leads to setups where single-kernel reproducibility tests pass while prefix-cached serving or distributed RL continues to drift.

### 1.1 Four Progressive Tiers and Acceptance Criteria

On a given hardware target, numerical consistency from a single kernel to a full training-serving stack breaks down into four tiers:

![Four progressive tiers of numerical consistency from operator precision and run-to-run determinism to batch invariance and full train-inference bitwise equality](./assets/determinism-batch-invariance-hierarchy.svg)

The comparison targets, preconditions, and acceptance criteria for each tier are summarized below:

| Tier | Definition | Comparison Target and Preconditions | Acceptance Criterion | Primary Failure Modes |
| :--- | :--- | :--- | :--- | :--- |
| Level 0 | **Numerical Precision** | Compare operator output against an FP32/FP64 golden reference for a given dtype, branch, and input range | Max absolute/relative error or cosine similarity within tolerance | Low-precision scaling overflow, missing Safe Softmax |
| Level 1 | **Run-to-Run Determinism** | Execute the exact same path repeatedly with fixed input values, shape, initial state, and environment | All runs are **bitwise identical** (0 bit diff) | Non-deterministic `atomicAdd` races in backward passes, unordered async reductions |
| Level 2 | **Batch Invariance** | Vary batch size, sample slot order, chunking, query length under prefix cache, or KV page order while keeping per-token input values and mask semantics equivalent | Corresponding token outputs are **bitwise identical** | Dynamic Split-K / Split-KV, length-thresholded templates, block-union skipping |
| Level 3 | **Train-Inference Consistency** | Compare rollout forward outputs against trainer forward outputs (especially `log_prob`) under identical weights and logical inputs | Corresponding logits and `log_prob` are bitwise identical ($\mathrm{KL} = 0$) | TP/EP/CP topology mismatch, diverging operator stacks or dtypes, unaligned MoE router/expert kernels |

> [!IMPORTANT] Operator Contract vs. Whole-Stack Contract
> Levels 1 and 2 are **operator-level contracts** that can be verified in isolation by unit tests. Level 3 is a **whole-stack system contract**: even when every individual kernel is batch-invariant, running the rollout engine and trainer with different parallel topologies (for example, FSDP at `TP = 1` vs. serving at `TP = 4`), different attention implementations, or unaligned MoE router/expert kernels still introduces train-inference mismatch.

### 1.2 Seven Canonical Scenarios That Expose Batch Invariance

In online serving and RL rollouts, the same logical token enters low-level kernels under seven recurring shape or layout perturbations:

| Scenario | Typical Invocation Perturbation | Comparison Target and Equivalence Precondition |
| :--- | :--- | :--- |
| **Batch Split / Merge** | Split $B = 8$ into two separate calls of $B = 3$ and $B = 5$ | Restore sample indexing and compare every sample bitwise |
| **Batch Slot Permutation** | Swap the positions of sample A and sample B inside the same batch | Compare outputs for the same sample and logical token index |
| **Chunked Prefill** | Split a $7\text{K}$-token prompt into $4\text{K}$ and $3\text{K}$ calls | Retain full KV history for the second chunk with identical positional and causal masks |
| **Prefix Cache Hit (APC / Radix)** | Full prefill of $384 + 16$ tokens vs. cache hit on first $384$ tokens with only $16$ query tokens computed | Compare outputs for the trailing $16$ tokens bitwise |
| **Shared Prefix, Different Total Length** | Prompt A ($377$ tokens) and Prompt B ($458$ tokens) share the first $256$ tokens; compare cached reuse of A's prefix for B vs. full recompute of B | Both the shared $256$-token prefix and trailing $202$ tokens must match bitwise |
| **Context Parallelism (CP) Sharding** | Compare unsharded `CP = 1` against per-rank local KV slices under `CP = 4` | Align global token positions with identical visible KV content |
| **Paged KV Physical Reordering** | Identical logical KV content mapped through ascending vs. reversed or shuffled `block_table` physical addresses | Verify that physical address order never alters logical KV accumulation order |

Take Automatic Prefix Caching (APC) as an example. Suppose prefix cache pages hold 128 tokens each, and a client submits the exact same prompt `A + B + C` twice, where `A + B` fills an integer number of pages and `C` is a partial trailing chunk:

- **Call 1 (cache miss)**: The operator receives the full sequence `A + B + C` with query length $\operatorname{len}(A + B + C)$.
- **Call 2 (cache hit on `A + B`)**: The engine reuses cached KV pages for `A + B` and passes only `C` as queries, reducing query length to $\operatorname{len}(C)$.

Every token in `C` sees the exact same historical KV entries, positional indices, and causal mask in both calls, yet the leading tensor dimension $M$ fed into Linear and Attention kernels drops by an order of magnitude. Batch invariance requires the trailing $\operatorname{len}(C)$ outputs of Call 1 to match all $\operatorname{len}(C)$ outputs of Call 2 bit for bit.

---

## 2. Beyond Floating-Point Non-Associativity: Why Batch Shape Rewrites the Reduction Tree

### 2.1 IEEE-754 Rounding and a Minimal Reproducible Experiment

IEEE-754 floating-point formats store finite significands (23 explicit mantissa bits in FP32, and only 7 in BF16). Every addition shifts the smaller operand's mantissa to align exponents and rounds the result, breaking associativity:

$$
(a \oplus b) \oplus c \neq a \oplus (b \oplus c)
$$

where $\oplus$ denotes rounded floating-point addition. As an FP32 example, let $a = 10^{7}$, $b = -10^{7}$, and $c = 0.25$. Evaluating $(a \oplus b) \oplus c$ returns $0.25$, whereas $(a \oplus c) \oplus b$ rounds $c$ completely away during exponent alignment with $a$ and returns $0.0$.

In LLM forward passes, what turns this rounding property into visible token divergence is **shape-dependent reduction-tree switching**. The PyTorch snippet below multiplies a single row (`M = 1`, small-batch / GEMV regime) and compares it against row 0 of a full batch (`M = 2048`, large-GEMM regime):

```python title="repro_batch_invariance_mm.py"
import torch


def check_mm_batch_invariance(device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> float:
    batch_size, dim = 2048, 4096
    a = torch.linspace(-10.0, 10.0, batch_size * dim, device=device, dtype=dtype).reshape(
        batch_size, dim
    )
    b = torch.linspace(-1.0, 1.0, dim * dim, device=device, dtype=dtype).reshape(dim, dim)

    # Path 1: single-row GEMV/small-M dispatch (often triggers Split-K or small-M tile)
    out_single = torch.mm(a[:1], b)
    # Path 2: large-batch GEMM dispatch followed by slicing row 0
    out_batched = torch.mm(a, b)[:1]

    max_abs_diff = (out_single.float() - out_batched.float()).abs().max().item()
    bit_equal = torch.equal(out_single, out_batched)
    print(f"dtype={dtype}, bit_equal={bit_equal}, max_abs_diff={max_abs_diff:.6e}")
    return max_abs_diff
```

Under standard CUDA / cuBLAS dispatch, `out_single` and `out_batched` compute the same mathematical dot products yet routinely print `bit_equal=False`, with BF16 max absolute differences reaching $10^{-2}$. Amplified through dozens of residual blocks, RMSNorm layers, and Softmax normalizations, that perturbation is enough to flip the greedy `argmax` token.

### 2.2 A Three-Layer Taxonomy of Kernel Root Causes

Every single-operator batch-invariance failure comes down to the same mechanism: **a change in input shape or physical layout triggers different tiling, template dispatch, or gather order, pushing the same token through a different floating-point reduction tree**.

```mermaid
%% caption: How dynamic batch shapes and page layouts rewrite kernel reduction trees and flip greedy decoding tokens
flowchart LR
    A["Dynamic Batch / Chunked Prefill / APC / Page Layout"] --> B["Adaptive Kernel Dispatch (Tile / Split-K / Split-KV / Threshold)"]
    B --> C["Different Reduction Tree and Rescale Count for Same Token"]
    C --> D["IEEE-754 Mantissa Rounding Divergence (ULP Drift)"]
    D --> E["Error Amplification Across Residual Blocks and Softmax"]
    E --> F["Argmax Token Flip or RL log_prob Drift"]
```

At the kernel audit level, the triggers fall into nine concrete failure modes across three layers:

| ID | Layer | Kernel Behavior | How Bitwise Equality Breaks |
| :--- | :--- | :--- | :--- |
| **R1** | Tiling and Boundaries | Reduction start offset or traversal order shifts with shape or sharding | Changes local block alignment and merge boundaries (e.g., CP local KV slices) |
| **R2** | Tiling and Boundaries | Reduction tile size ($B_K$ or $B_c$) changes with tensor shape | Moves partial-sum grouping boundaries, altering addition parenthesization |
| **R3** | Tiling and Boundaries | Inter-SM / inter-CTA work partitioning adapts to shape | Changes which compute units own and merge tiles for the same token |
| **R4** | Tiling and Boundaries | Intra-CTA / warp reduction segmentation varies with shape | Alters thread-lane accumulation order inside on-chip buffers |
| **R5** | Tiling and Boundaries | Cross-SM reduction splitting (Split-K / Split-KV / split-reduction) | Split count varies with batch size, changing the number and order of second-pass merges |
| **R6** | Algorithm and Templates | Softmax or ReduceSum switches templates across a length threshold | Tail lengths such as `< 512` vs. `>= 512` invoke different summation algorithms |
| **R7** | Algorithm and Templates | Per-block rescaling or numerical compensation count varies with visited blocks | Block-union skipping pulls an extra all-`-inf` KV block into the loop, adding state updates |
| **R8** | Algorithm and Templates | Heuristic GEMM/attention kernel dispatch switches templates by $(M, N, K)$ | Different templates use distinct instruction schedules and accumulation granularities |
| **R9** | Gather and Addressing | Coalesced DMA/gather reorders paged KV loads by physical address | Non-ascending `block_table` entries invert logical KV traversal and summation order |

Items R1–R8 stem from **shape-driven adaptive dispatch**, whereas R9 stems from **physical-address-driven gather coalescing**. Sweeping batch size at a fixed sequence length will miss R6, R7, and R9; test suites must explicitly cover prefix cache hits, tail-length thresholds, context parallelism, and non-monotonic page tables.

---

## 3. Core Operator Deep Dive: RMSNorm, GEMM, and Attention

As Thinking Machines Lab pointed out in September 2025, only three operator families perform cross-element reductions in a standard LLM forward pass: **RMSNorm**, **matrix multiplication (GEMM / MatMul)**, and **Attention** (plus **All-Reduce / Reduce-Scatter** under tensor parallelism). Locking the reduction trees of those primitives makes the entire forward pass bitwise batch-invariant.

### 3.1 RMSNorm and GEMM: From Dynamic Splitting to Fixed Reduction Order

![Comparison of batch-adaptive split-reduction failures versus strict data-parallel RMSNorm and fixed-tile or segment-matched Split-K GEMM strategies](./assets/batch-invariant-rmsnorm-gemm-strategies.svg)

**1. Batch-Invariant RMSNorm**

RMSNorm computes a root-mean-square reduction along the hidden dimension of each token vector $\mathbf{x} \in \mathbb{R}^{D}$:

$$
\operatorname{RMS}(\mathbf{x}) = \sqrt{\frac{1}{D} \sum_{i=1}^{D} x_i^2 + \varepsilon}, \qquad \mathbf{y} = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})} \odot \mathbf{w}
$$

- **Default throughput strategy (batch-variant)**: At large batch sizes ($B \ge 256$), assigning one CTA per row saturates GPU SMs cleanly. At tiny decode batch sizes ($B \ll \text{SM count}$, e.g., $B = 4$ on a 132-SM H100), some kernels switch to **split-reduction**, splitting a single row across multiple CTAs and merging partial sums. The same row then follows two different summation trees at $B = 4$ vs. $B = 256$.
- **Batch-invariant strategy**: Keep **strict data-parallel row ownership (1 CTA per row)** with a fixed vector width and fixed intra-CTA FP32 reduction tree regardless of $B$. Because RMSNorm represents only a small slice of end-to-end latency, giving up SM parallelism at tiny $B$ adds negligible wall-clock cost.

**2. Batch-Invariant GEMM and Segmented Split-K**

Matrix multiplication $C_{mn} = \sum_{k=1}^{K} A_{mk} B_{kn}$ accounts for most LLM compute and is the most common source of batch variance. Standard cuBLAS heuristics change tile sizes $(B_M, B_N, B_K)$ as active token count $M$ varies, and turn on **Split-K** or **Stream-K** at small $M$ to parallelize across $K$.

Two engineering designs are widely used in practice:

1. **Fixed-tile, no dynamic Split-K (baseline design)**: Thinking Machines Lab's `batch_invariant_ops` intercepts `torch.mm` / `torch.addmm` via `torch.Library` and runs a fixed-tile Triton persistent kernel with a locked $B_K$ and static inner loop across all shapes, losing roughly 20% kernel throughput vs. cuBLAS. DeepSeek-V4 replaces cuBLAS end-to-end with **DeepGEMM**, dropping Split-K on primary paths and recovering speed through custom scheduling.
2. **Fixed-segment Split-K matching single-pass prefill (2026 high-throughput design)**: For K-heavy, narrow-$N$ decode projections such as `down_proj` and `o_proj`, disabling Split-K at small $M$ leaves many SMs idle. vLLM PR `#75082` (`vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`) and SGLang (`_segmented_matmul_kernel` / `_segment_reduce_kernel`) introduce **fixed-segment Split-K**, enabled selectively on tuned K-heavy shapes (other shapes keep `split_k = 1` to avoid holding a second accumulator during prefill). Regardless of $M$, $K$ is partitioned into a fixed count of $S$ equal segments $\mathcal{K}_0, \dots, \mathcal{K}_{S-1}$:
   - **Small-$M$ decode path**: Two-pass Split-K where parallel CTAs compute each segment's FP32 partial sum and a second pass sums segments strictly in order $s = 0, 1, \dots, S - 1$ with no atomics.
   - **Large-$M$ prefill path**: Single-pass persistent kernel with an explicit outer `for seg in range(S)` loop and local `seg_acc` accumulator, merging into `accumulator += seg_acc` in the exact same order $0 \dots S - 1$.

The Python skeleton below illustrates why both paths match bit for bit:

```python title="segmented_split_k_equivalence.py"
import torch


def prefill_single_pass_segmented(a: torch.Tensor, b: torch.Tensor, segments: int) -> torch.Tensor:
    """Large-M prefill: single kernel with fixed-segment accumulation matching decode Split-K."""
    k_dim = a.shape[1]
    assert k_dim % segments == 0
    seg_k = k_dim // segments
    acc = None
    for s in range(segments):
        sl = slice(s * seg_k, (s + 1) * seg_k)
        # Accumulate each segment independently in FP32, then merge in fixed order 0..segments-1
        seg_acc = torch.matmul(a[:, sl].float(), b[sl, :].float())
        acc = seg_acc if acc is None else acc + seg_acc
    return acc.to(a.dtype)


def decode_two_pass_split_k(a: torch.Tensor, b: torch.Tensor, segments: int) -> torch.Tensor:
    """Small-M decode: pass 1 computes segment partials in parallel; pass 2 sums in order 0..segments-1."""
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

Because `SEGMENTS` depends only on static weight dimensions $(N, K)$ and never on runtime batch size $M$, decode and prefill follow the exact same parenthesization:

$$
C_{mn} = \left(\cdots\left(\left(P_0 \oplus P_1\right) \oplus P_2\right) \cdots \oplus P_{S-1}\right), \qquad P_s = \sum_{k \in \mathcal{K}_s} A_{mk} B_{kn}
$$

### 3.2 Attention Split-KV: Split-Count Schemes vs Fixed Split-Size

Attention is harder to make batch-invariant than GEMM because Online Softmax updates a running row maximum $m$, normalization denominator $\ell$, and exponential rescale factor $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$ across KV tiles (see [Safe Softmax, Online Softmax, and FlashAttention Tiling](/post/online-softmax-flashattention-tiling-and-mask-nan) for the full derivation).

![Comparison of split-count versus fixed split-size Split-KV attention and TBIK unified hierarchical binary tree reduction across TP sizes](./assets/batch-invariant-attention-fixed-split.svg)

During long-context decoding, batch and head dimensions alone leave many SMs idle, so FlashDecoding uses **Split-KV** to shard the KV sequence across multiple thread blocks and merges partial Log-Sum-Exp (LSE) states afterward:

- **Splitting by split-count (both dynamic and fixed split-count fail)**: Standard FlashDecoding and FlashInfer balanced scheduling pick the split count $S_{\mathrm{splits}}$ from active batch size $B$ (for example, 16 splits at $B = 1$ vs. 2 splits at $B = 8$), so chunk length $\lceil L_{\mathrm{kv}} / S_{\mathrm{splits}} \rceil$ shifts with $B$ and moves LSE merge boundaries. Even pinning $S_{\mathrm{splits}}$ to a constant (Fixed Split-Count, e.g., always 4 splits) is still insufficient: as Thinking Machines Lab illustrated, splitting a 1,000-token KV sequence into 4 even chunks produces four 250-token splits, so boundaries still move whenever visible length changes under Chunked Prefill or prefix caching and fail to match fixed-$B_c$ prefill tiles.
- **Fixed Split-Size (batch-invariant)**: Thinking Machines Lab, vLLM, and SGLang lock each split to a **fixed KV chunk length** $C_{\mathrm{kv}}$ (e.g., 256 tokens per split, turning length 1,000 into `256 + 256 + 256 + 232`). Whether $B = 1$ or $B = 64$, and regardless of cached prefix length, historical KV always splits at identical absolute offsets and merges in fixed order.
- **Dual-Kernel Decoding with DSMEM (DeepSeek-V4)**: Dropping cross-SM Split-KV altogether exposes decoding to wave quantization on the final partially-filled SM wave. DeepSeek-V4 (Section 3.3) solves this with a **dual-kernel decoding strategy**: full waves run on a single-SM kernel for throughput, while the final partial wave runs across multiple SMs using Hopper/Blackwell Thread Block Cluster **Distributed Shared Memory (DSMEM)** to exchange intermediates—with the multi-SM reduction order matched bit for bit to the single-SM kernel to keep tail-wave overhead low.

When Prefix Caching (APC / RadixAttention) or Chunked Prefill is enabled, attention must read both cached historical KV pages and newly computed KV tokens. Running two separate loops over cached and fresh KV misaligns tile boundaries whenever the cached prefix length is not a multiple of $B_c$. The standard fix is to **write newly computed $K, V$ into the paged KV cache before launching attention**, so every call traverses one unified KV timeline with identical tile offsets.

### 3.3 Sliding-Window and Prefix-Cache Pitfalls: Block-Union Skipping, CP Offsets, and Page-Table Order

Even after fixing Split-KV and locking core templates, four edge cases in production attention kernels can still cause bitwise divergence. The most counterintuitive arises when **Sliding-Window Attention (SWA)** combines with **Automatic Prefix Caching (APC)**.

![Step-by-step worked example showing how logical sliding window 1588 to 2099 iterates 3 KV blocks under q=256 prefill versus 2 KV blocks under q=1 APC prefix hit, causing bitwise divergence](./assets/sliding-window-block-union-divergence.svg)

Consider a concrete example: total KV length $L_{\mathrm{kv}} = 2100$, sliding window size $512$ (so a query at logical position $p$ attends to $[p - 511, p]$), query tile size $B_r = 256$, and KV tile size $B_c = 512$. The KV timeline divides into five fixed blocks:

- Block 0: $[0, 512)$; Block 1: $[512, 1024)$; Block 2: $[1024, 1536)$; Block 3: $[1536, 2048)$; Block 4: $[2048, 2100)$.

Track the trailing token at logical position $p = 2099$, whose individual sliding window is $[2099 - 511, 2099] = [1588, 2099]$, across two invocations:

| Invocation | Query Tile Range | Tile Window Union | KV Block Containing Union Start | Skipped KV Blocks | Iterated KV Blocks | Block Iterations for Token 2099 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Call A (Full / Chunked Prefill, $q = 256$)** | $[1844, 2099]$ | $[1844 - 511, 2099] = [1333, 2099]$ | Block 2 $[1024, 1536)$ | Blocks 0, 1 | **Blocks 2, 3, 4** | **3 iterations** |
| **Call B (APC Prefix Hit, $q = 1$)** | $[2099, 2099]$ | $[2099 - 511, 2099] = [1588, 2099]$ | Block 3 $[1536, 2048)$ | Blocks 0, 1, 2 | **Blocks 3, 4** | **2 iterations** |

Token 2099 has the exact same logical mask $[1588, 2099]$ in both calls, yet Call A skips KV blocks at the query-tile union granularity $[1333, 2099]$, pulling Token 2099 through **Block 2** as well. That extra loop breaks bitwise equality in two ways:

1. **Side effects on all-`-inf` masked blocks**: Every key in Block 2 is masked to $-\infty$ for Token 2099 and contributes zero mathematically. If the kernel applies per-block numerical compensation, initializes running maxima with finite sentinels (such as `-FLT_MAX` instead of exact $-\infty$), or runs an unconditional per-block rescale, the 3-block loop accumulates an extra $10^{-6}$-scale perturbation that the 2-block loop skips, yielding $O_A(2099) \neq O_B(2099)$. The fix is to disable iteration-count-dependent per-block compensation and ensure strict zero-side-effect handling on all-masked tiles (preserving $(m, \ell, O)$ verbatim; see [All-Masked NaN Guard Mechanics](/post/online-softmax-flashattention-tiling-and-mask-nan)).
2. **Shifted reduction boundaries for neighboring tokens**: For queries whose visible window straddles offset $1536$, or when chunking shifts KV tiling start offsets, active keys fall into different Online Softmax iterations and diverge through IEEE-754 non-associativity even under textbook Online Softmax.

Three more attention edge cases need explicit guards in deployment:

1. **Tail-length template switching in Softmax (R6)**: Vector libraries often dispatch different ReduceSum templates across a length threshold—for example, `< 512` vs. `>= 512`. Prompts of length `kv = 2047` and `kv = 2048` send tail tiles of 511 and 512 through different summation algorithms, causing identical prefixes to diverge. Pinning the internal KV reduction tile size (e.g., to `256`) locks a single template across all sequence lengths.
2. **Context Parallelism (CP) local KV start-offset shift (R1/R2)**: Under `CP = 4` on a $16384$-token sequence, Rank 1 owns global queries $[4096, 8192)$. With a backward window of $2047$ tokens, communication-saving implementations slice local KV to $[2049, 8192)$. Starting $B_c = 512$ tiling at local index `0` (global `2049`) shifts every block boundary (`2049, 2561, ...`) by 1 token relative to `CP = 1` (`2048, 2560, ...`). Both model and kernel must cooperate: pad local KV left to the nearest global $B_c$ boundary (`2048`), mask the padded token, and pass the aligned global offset.
3. **Coalesced DMA reordering on non-ascending page tables (R9)**: To reduce copy instructions, some paged attention kernels coalesce two adjacent logical KV pages into one strided load starting from `min(addr1, addr2)`. Because hardware strided copies require `srcStride >= 0`, whenever `block_table` places page 1 at a higher physical address than page 2 (`addr1 > addr2`), the coalesced copy loads page 2 ahead of page 1, reversing KV accumulation order and creating sporadic $\sim 10^{-3}$ drift purely from allocator history. Under batch-invariant mode, detect `addr1 > addr2` and fall back to two separate loads in logical order.

---

## 4. Mainstream Frameworks and Kernel Libraries: Thinking Machines Lab, vLLM, SGLang, DeepSeek-V4, and TBIK

From late 2025 through late 2026, vLLM, SGLang, DeepSeek-V4, and TBIK each shipped batch-invariant kernel designs tailored to their hardware targets and parallelism stacks.

### 4.1 Thinking Machines Lab and the vLLM / SGLang Serving Stacks

![End-to-end deterministic serving stacks comparing vLLM VLLM_BATCH_INVARIANT=1 and SGLang --enable-deterministic-inference feeding on-policy RL loops](./assets/vllm-sglang-batch-invariant-stack.svg)

Thinking Machines Lab released `batch_invariant_ops` (`f22b1fbe`) in September 2025, using `torch.Library` to intercept `torch.mm`, `torch.addmm`, `torch.log_softmax`, and `torch.mean` with batch-invariant Triton kernels. In their vLLM proof of concept (`Qwen3-235B-A22B-Instruct-2507`, `temperature = 0`, 1,000 completions of 1,000 tokens each), default kernels produced **80** distinct completions (first diverging at token 103), whereas batch-invariant kernels collapsed all 1,000 runs to **1** unique output.

vLLM and SGLang subsequently integrated native batch-invariant execution across CUDA Graphs, quantization, MoE layers, distributed collectives, and multiple accelerator backends:

| Dimension | Thinking Machines Lab (`batch_invariant_ops`) | vLLM (`VLLM_BATCH_INVARIANT=1`) | SGLang (`--enable-deterministic-inference`) |
| :--- | :--- | :--- | :--- |
| **Activation** | `with set_batch_invariant_mode():` context manager | Env var `VLLM_BATCH_INVARIANT=1` (tracking issue `#27433`) | CLI flag `--enable-deterministic-inference` (tracking issue `#10278`) |
| **Hardware Support** | NVIDIA CUDA (reference prototype) | NVIDIA CC 8.0+, AMD Instinct (`gfx90a/942/950`), Intel XPU (`TRITON_ATTN`) | NVIDIA (Hopper/Blackwell and earlier), AMD ROCm (`triton`/`aiter`), Ascend NPU, Intel XPU |
| **Attention & Prefix Caching** | Fixed split-size KV prototype | FlashAttention / Triton fixed chunking; vision encoder disables Split-KV on Hopper FA3 and falls back to FA2 on B200 | Supports `fa3`, `fa4`, `triton`, `flashinfer`, `ascend`, `intel_xpu`; **deterministic Radix Cache supported on `fa3`/`fa4`/`triton`/`ascend`** (not yet on `flashinfer`) |
| **GEMM & CUDA Graphs** | Fixed-tile Triton persistent matmul | Tuned BF16 tables on Ada/Hopper/Blackwell + **Breakable CUDA Graphs** (`VLLM_USE_BREAKABLE_CUDAGRAPH=0` opt-out) + PR `#75082` fixed-segment Split-K + Humming WNA16 linear | DeepGEMM / Triton segmented matmul; SM100/103/107 + FlashInfer ≥ 0.7.4 uses `mm_bf16(..., batch_invariant=True)` and batch-invariant MXFP8 quantization/GEMM; full CUDA Graph support |
| **MoE & LoRA** | Not covered | LoRA shrink splits K into 8 fixed chunks summed in fixed order (no atomics); separate MoE LoRA shrink/expand kernels | SM100+ + FlashInfer ≥ 0.7.7 runs batch-invariant BF16 `MoELayer`; `--rl-on-policy-target` preserves Triton MoE runner for trainer alignment |
| **Distributed TP Collectives** | Single-GPU focus | Custom All-Reduce with fixed rank summation order and fixed chunks (disables FlashInfer/AITER/QuickReduce AR; requires 16-byte multiple sizes) + `reduce_scatter_batch_invariant` (All-to-All + fixed-order FP32 sum) | Custom deterministic All-Reduce (e.g., AMD `deterministic_all_reduce.hip`) and deterministic Reduce-Scatter |
| **Sampling & RL Alignment** | Greedy decoding demo | Autoregressive, speculative, and prompt `logprobs` computed from contiguous FP32 logits (`log_softmax(logits.float())`) bit-for-bit aligned with RL trainers; companion `vllm-project/zero-mismatch-rl` | Deterministic non-greedy sampling (`temperature > 0`) via per-request `sampling_seed` (default `42`) for reproducible GRPO groups; integrated with Slime / Miles |

Standard launch and verification commands for both engines:

```bash title="launch_and_verify_batch_invariant.sh"
# 1. vLLM: launch batch-invariant server (set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to isolate graph capture)
VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen3-8B --tensor-parallel-size 1

# 2. SGLang: launch deterministic server with FA3 (supports Radix Cache + CUDA Graph + Chunked Prefill)
python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3-8B \
    --attention-backend fa3 \
    --enable-deterministic-inference

# 3. SGLang built-in determinism regression suite (expected: Unique samples: 1 for all modes)
python3 -m sglang.test.test_deterministic --test-mode single --n-trials 50
python3 -m sglang.test.test_deterministic --test-mode prefix --n-trials 50
python3 -m sglang.test.test_deterministic --test-mode radix_cache
```

### 4.2 DeepSeek-V4 Deterministic Kernel Libraries and Atomic-Free Backwards

Section 3.3 of the DeepSeek-V4 technical report (`arXiv:2606.19348`) builds a shared batch-invariant and deterministic kernel library across pre-training, post-training, and serving, addressing both **forward batch-invariance overhead** and **backward concurrency non-determinism**:

```mermaid
%% caption: DeepSeek-V4 forward dual-kernel wave routing and backward atomic-free buffer reduction paths
flowchart TD
    subgraph FWD["Forward Batch-Invariant Path"]
        F1["Decode Wave Scheduler"] --> F2{"Full SM Wave?"}
        F2 -->|"Full Wave"| F3["Single-SM Sequence Kernel (High Throughput)"]
        F2 -->|"Final Partial Wave"| F4["Multi-SM Cluster Kernel (Cluster DSMEM)"]
        F3 --> F5["Identical FP Accumulation Order -> Bitwise Equality"]
        F4 --> F5
        F6["Linear Projections"] --> F7["End-to-End DeepGEMM Replacing cuBLAS (No Split-K)"]
    end
    subgraph BWD["Backward Deterministic Path"]
        B1["Sparse Attention Backward dK/dV"] --> B2["Per-SM Accumulation Buffers -> Deterministic Global Sum"]
        B3["EP MoE Backward Dispatch/Combine"] --> B4["Within-Rank Token Pre-Processing + Cross-Rank Buffer Isolation"]
        B5["Narrow-Output Small-M GEMM (Out Dim = 24)"] --> B6["Separate Split-K Buffers -> Deterministic Reduce Kernel"]
    end
```

Built on TileLang (combining host codegen to lower launch latency with SMT-solver-assisted formal integer analysis for exact tiling and address transforms), DeepSeek-V4 covers four concrete mechanisms:

1. **Dual-Kernel Bitwise Decoding (Attention Forward)**: Full waves run on a single-SM sequence kernel for throughput, while the final partial wave runs across multiple SMs using Thread Block Cluster DSMEM with the exact same accumulation order as the single-SM path.
2. **DeepGEMM Replacing cuBLAS**: Drops cuBLAS heuristic dispatch and default Split-K end-to-end, using custom scheduling so non-Split-K matmuls match or surpass Split-K throughput on primary shapes.
3. **Atomic-Free Sparse Attention and MoE Backwards**: Conventional sparse-attention backward uses `atomicAdd` into shared KV gradient buffers, and distributed MoE backward hits write-order races when multiple SMs from different ranks write concurrently to a receiver buffer. DeepSeek-V4 replaces these with per-SM accumulation buffers plus deterministic global summation for attention backward, and within-rank token-order pre-processing plus cross-rank buffer isolation for EP MoE backward.
4. **Two-Pass Deterministic Split-K for Narrow Projections**: For narrow-output projections (output width 24) where small batches need Split-K to avoid severe SM idling, each split writes to an isolated slice and a follow-up kernel sums those slices in fixed order.

### 4.3 Aligning Across Tensor Parallel Sizes: TBIK Hierarchical Binary Tree Reduction

Even when every operator is batch-invariant at a fixed Tensor Parallel (TP) degree, RL clusters commonly run mismatched parallel layouts: **rollout engines use multi-GPU TP (`TP = 4` in vLLM) to cut decoding latency, while training engines often run FSDP at `TP = 1`**.

Under tensor parallelism, row-parallel layers (`o_proj` and `down_proj`) shard the reduction dimension $K$ across ranks, compute local partial matmuls, and sum them via All-Reduce. At `TP = 1`, the full $K$ dimension accumulates on one GPU; at `TP = 4`, four GPUs sum $K / 4$ slices locally before merging via Ring or Tree All-Reduce. Because those parenthesizations differ, outputs diverge bit for bit.

**TBIK (Tree-Based Invariant Kernels, `arXiv:2511.17826`, ICML 2026)** aligns reduction order across TP sizes (shown in the lower panel of the Section 3.2 diagram):

- **Unified Hierarchical Binary Tree Contract**: Partition the $K$ dimension of row-parallel layers into fixed leaf tiles (e.g., $B_K = 256$) and enforce the **exact same balanced binary tree reduction topology** both inside each GPU and across GPUs via custom Tree All-Reduce—always combining partials as $(P_0 \oplus P_1) \oplus (P_2 \oplus P_3)$ regardless of whether `TP = 1`, `2`, or `4`.
- **Hopper `wgmma` Acceleration**: Integrated into vLLM and FSDP (`VLLM_BATCH_INVARIANT=1 VLLM_TP_INVARIANT=1`), TBIK achieves `0.000000%` probability divergence across `tp = 1` and `tp = 4`. In May 2026, [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility) (`09ed20f0`) added a warp-specialized Hopper (`sm_90a`) CUDA `wgmma` backend—2 consumer warpgroups running `wgmma` overlapped with 1 producer warpgroup running `cp.async` via CUTLASS `PipelineAsync` mbarriers under the identical FP32-group + BF16 balanced-tree contract—lifting H100 matmul throughput from $175\text{–}178\text{ TFLOP/s}$ (Triton) to **$293\text{–}371\text{ TFLOP/s}$** ($1.65\times\text{–}2.11\times$ speedup).

---

## 5. From Inference Consistency to RL Train-Inference Alignment: Trade-Offs and Checklist

### 5.1 Why Batch Invariance Alone Is Not Enough for RL Train-Inference Alignment

In GRPO, PPO, and on-policy distillation, even small floating-point drift between rollout probabilities $\pi_{\text{rollout}}$ and trainer-recomputed probabilities $\pi_{\text{train}}$ quietly turns an on-policy update into an implicit off-policy update (for importance-ratio drift and clipping mechanics, see [RL Importance Ratio and GRPO Variants Consistency](/post/rl-importance-ratio-grpo-variants-consistency)).

Enabling batch-invariant kernels removes serving-side `log_prob` jitter caused by concurrent load, Chunked Prefill, and prefix caching (see [SGLang RadixAttention KV Cache](/post/sglang-radix-kv-cache)). Reaching **Level 3 bitwise train-inference equality**, however, requires closing four additional gaps:

1. **Parallel Topology Alignment**: Either match TP/EP/CP degrees between rollout and trainer (with global KV block alignment for CP slices), or adopt TBIK on row-parallel layers so `TP > 1` rollouts match `TP = 1` FSDP trainers bitwise.
2. **Unified Forward Kernels and Mathematical Formulations**: Trainer forward and inference prefill/decode paths must execute equivalent attention implementations and projection formulations (avoiding mismatches such as unabsorbed multi-head projections in training vs. weight-absorbed projections in inference).
3. **Log-Softmax Precision and Layout Alignment**: As vLLM enforces, sampler `logprobs` should be computed from contiguous FP32 logits via `log_softmax(logits.float())`, matching the trainer's loss computation verbatim.
4. **MoE Router and Expert Kernel Alignment (and the Bitwise vs. R3 Boundary)**: In Mixture-of-Experts models, $10^{-4}$-level perturbations at router gates can flip discrete Top-$k$ expert selections and trigger `log_prob` spikes, so two regimes should be separated clearly:
   - **End-to-end bitwise alignment achieved (including router gate GEMM and Top-$k$ / expert kernels)**: On identical weights, upstream activations and router logits already match bit for bit, so the trainer selects essentially the same experts as the rollout engine. **In practice, Rollout Routing Replay (R3) does not need to be enabled here**—avoiding the overhead of recording, transferring, and replaying `rollout_routed_experts` as well as R3's constraints around prefix caching and partial-rollout preemption in some stacks.
   - **Full bitwise alignment not yet in place** (e.g., batch invariance enabled only on the serving side, FP8/FP4 quantized rollouts paired with BF16 training, or unaligned router / MoE runners): Small numerical drift can still flip boundary experts, and **Rollout Routing Replay (R3)** remains a practical fallback (see [MoE RL Routing Replay R2 and R3](/post/moe-rl-routing-replay-r2-r3)). Separately, routing drift caused by weights actually changing across multi-step off-policy updates ($\theta \neq \theta_{\mathrm{old}}$) is a policy-staleness issue addressed by **Vanilla Routing Replay (R2)**, orthogonal to same-weight operator alignment. SGLang's `--rl-on-policy-target` serves the kernel-alignment side: under `--moe-runner-backend auto`, it keeps the Triton MoE runner active so rollout numerics match Triton-based trainers instead of switching to a diverging FlashInfer runner.

### 5.2 Measured Throughput Trade-Offs and Staged Rollout Guidance

Disabling dynamic Split-K, pinning reduction tiles, and removing atomic concurrency trade hardware scheduling flexibility for a fixed reduction tree. Public benchmarks quantify that cost directly:

- **Initial reference prototype (Thinking Machines Lab, Sept 2025)**: Fixed-tile Triton matmul lost roughly **~20%** kernel throughput vs. cuBLAS. On single-GPU `Qwen3-8B` vLLM serving (1,000 sequences, 90–110 output tokens), wall-clock time rose from 26 s (default vLLM) to 55 s (unoptimized deterministic vLLM), then dropped to 42 s with an improved attention kernel (**61.5%** end-to-end slowdown).
- **Production serving engines (SGLang LMSYS benchmark, Sept 2025)**: On `Qwen3-8B` (`TP = 1`, H200) with `--enable-deterministic-inference`, combining optimized FlashInfer / FA3 batch-invariant backends with CUDA Graphs (which yielded $\ge 2.79\times$, roughly $2.8\times$, speedup over deterministic mode without CUDA Graphs) brought end-to-end slowdown down from TML's 61.5% to **25%–45%** (average **34.35%**). RL frameworks such as Slime and Miles absorb this rollout cost by scaling disaggregated rollout worker pools independently.
- **Hardware-co-designed kernels (2026 improvements)**: vLLM PR `#75082` fixed-segment Split-K improves small-batch decode TPOT on K-heavy layers (e.g., Gemma-4-12B concurrency-1 TPOT dropping from 13.83 ms to 13.40 ms), SGLang adds SM100+ FlashInfer batch-invariant BF16/MXFP8/MoE kernels, TBIK's Hopper `wgmma` backend runs $1.65\times\text{–}2.11\times$ faster than Triton, and DeepSeek-V4's single-SM + multi-SM DSMEM dual-kernel design cuts final-wave decoding overhead.

![Throughput overhead spectrum across consistency tiers and staged rollout decision checklist for production chat, evaluation QA, and on-policy RL workloads](./assets/batch-invariance-tradeoff-and-rollout-checklist.svg)

Because workloads vary widely in determinism sensitivity, staging adoption by scenario is more practical than turning full determinism on everywhere:

1. **High-Throughput Production Chat (BI Off by Default)**: Keep dynamic Split-K/Split-KV for maximum tokens/s and lowest TTFT/TPOT; turn on batch invariance selectively for canary debugging, audits, or compliance-sensitive traffic.
2. **Evaluations, Agentic Benchmarks, and Framework QA (Level 2 Batch Invariance)**: Enable `VLLM_BATCH_INVARIANT=1` or `--enable-deterministic-inference`, pin `sampling_seed` with a Radix-Cache-compatible backend (`fa3` / `triton`), and gate CI on `Unique samples == 1`.
3. **On-Policy RL and Precision Debugging (Level 3 Full Alignment)**: Enable batch-invariant kernels across both rollout and trainer, align TP/CP (or deploy TBIK), enforce contiguous FP32 `log_softmax`, and align MoE router and expert kernels; once full bitwise alignment holds, R3 can remain off, keeping R3 as a fallback only when quantization gaps or unaligned kernels remain, while continuously monitoring $|\log \pi_{\text{rollout}} - \log \pi_{\text{train}}|$.

**Five-Point Verification Gate for New and Existing Operators**:

- **Precision gate**: Both BI-off and BI-on paths pass golden-reference accuracy thresholds.
- **Run-to-run determinism gate**: Repeated runs with fixed inputs across all forward and backward branches match bit for bit.
- **Batch-shape invariance gate**: Cover batch split/merge, slot permutation, Chunked Prefill, APC incremental hits, and shared-prefix varying lengths (including tail-length threshold pairs such as 511 vs. 512).
- **Topology and layout gate**: Cover CP local KV offset shifts, ascending vs. reversed/shuffled PagedAttention `block_table` layouts, and cross-TP reduction equivalence.
- **Train-inference forward gate**: Compare training forward, inference prefill, and inference decode outputs and `log_prob` bit for bit across equivalent tokens.

---

## References

1. Horace He and Thinking Machines Lab. **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Thinking Machines Lab Blog, September 10, 2025; companion repository [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops) (`main` @ `f22b1fbe`, 2025-11-04). — Identifies lack of batch invariance as the root cause of `temperature=0` nondeterminism, introduces batch-invariant RMSNorm, MatMul, and fixed split-size Attention, and reports the 1,000-trial Qwen3-235B experiment (80 unique completions collapsed to 1).
2. vLLM Contributors. **[Batch Invariance Documentation & Determinism Kernels (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/blob/bb010d53/docs/features/batch_invariance.md)** (`docs/features/batch_invariance.md` @ `bb010d53`, 2026-12-17; `vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`, 2026-12-18; tracking issue [#27433](https://github.com/vllm-project/vllm/issues/27433)). — Primary source for `VLLM_BATCH_INVARIANT=1` hardware support, Breakable CUDA Graphs, fixed-segment Split-K (PR `#75082`), fixed-order All-Reduce/Reduce-Scatter, and contiguous FP32 `log_softmax` sampler alignment.
3. SGLang Team (LMSYS). **[Towards Deterministic Inference in SGLang and Reproducible RL Training](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/)**. LMSYS Blog, September 22, 2025; upstream documentation [`docs/docs/advanced_features/deterministic_inference.mdx`](https://github.com/sgl-project/sglang/blob/9d16b6be/docs/docs/advanced_features/deterministic_inference.mdx) and [`python/sglang/srt/batch_invariant_ops/`](https://github.com/sgl-project/sglang/tree/9d16b6be/python/sglang/srt/batch_invariant_ops) (`main` @ `9d16b6be`, 2026-12-22; tracking issue [#10278](https://github.com/sgl-project/sglang/issues/10278)). — Primary source for `--enable-deterministic-inference` backend and Radix Cache compatibility, FlashInfer batch-invariant BF16/MXFP8/MoE kernels, seeded non-greedy sampling, and throughput benchmarks.
4. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, April 2026 (Section 3.3: *High-Performance Batch-Invariant and Deterministic Kernel Libraries*). — Primary source for dual-kernel Single-SM + Multi-SM Cluster DSMEM decoding, DeepGEMM replacing cuBLAS, and atomic-free deterministic backward buffer reductions.
5. Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, and Zirui Liu. **[Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](https://arxiv.org/abs/2511.17826)**. arXiv:2511.17826, November 2025 (ICML 2026); code repository [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility) (`main` @ `09ed20f0`, 2026-05-29). — Introduces Tree-Based Invariant Kernels (TBIK) and the Hopper `wgmma` warp-specialized CUDA backend for bitwise equivalence across TP sizes between vLLM and FSDP.
6. Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. **[Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](https://arxiv.org/abs/2506.09501)** (v1 preprint title: *Give Me FP32 or Give Me Death? Challenges and Solutions for Reproducible Reasoning*). arXiv:2506.09501, June/October 2025 (NeurIPS 2025 Oral). — Empirical study quantifying how batch size, GPU count, and precision formats alter reasoning traces and benchmark scores via floating-point rounding order.
