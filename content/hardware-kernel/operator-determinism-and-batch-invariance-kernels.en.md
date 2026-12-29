---
title: "Operator Determinism and Batch-Invariant Kernels: Floating-Point Reduction Order, vLLM, SGLang, and DeepSeek-V4"
subtitle: "Kernel causes of temperature=0 divergence, RMSNorm, GEMM, Split-KV, and sliding-window block-union drift, plus serving-stack and RL alignment designs"
keywords: ["Batch Invariance", "FlashAttention", "vLLM", "SGLang", "Train-Infer Consistency"]
summary: "Even at temperature=0, LLM serving engines produce diverging completions under dynamic batching and prefix caching. This article defines four numerical consistency levels and nine kernel root causes, analyzes RMSNorm, GEMM, Split-KV, and sliding-window block-union drift, compares Thinking Machines Lab, vLLM, SGLang, DeepSeek-V4, and TBIK, and explains the MoE routing boundary under bitwise RL alignment."
sourceUpdated: "2026-12-29"
---

Even with greedy decoding (`temperature = 0`), sending the same prompt repeatedly to an online LLM serving endpoint can still yield different outputs. Many postmortems blame GPU concurrency combined with floating-point non-associativity. That explanation misses a key step. Standard Transformer forward passes rarely use racy `atomicAdd` instructions. Most GPU kernels are bitwise reproducible run to run when input tensors and batch shapes stay identical.

What breaks `temperature = 0` in serving engines is the lack of **batch invariance**. Online engines vary batch sizes with live traffic and split prompts via Chunked Prefill. They also shorten active query length when prefix caching (Automatic Prefix Caching, APC / RadixAttention) hits. Whenever tensor shapes, tile boundaries, or physical page-table layouts change, throughput-oriented kernels switch core partitioning, reduction chunking, or summation templates. Under IEEE-754 non-associative rounding, the same logical token runs through a different reduction tree and drifts at the bit level. Once the logit gap between the top two candidates near `argmax` falls below that rounding error, autoregressive generation diverges.

> [!NOTE] Notation and Upstream Verification Baseline
> Throughout this note, $B$ denotes batch size, $M$ denotes active query token count in a forward step, $K$ and $N$ denote matrix multiplication reduction and output dimensions, $L_{\mathrm{kv}}$ denotes visible KV history length, and $B_r, B_c$ denote FlashAttention query and KV tile sizes.
>
> Framework flags, module paths, and benchmark figures cited below were verified against primary upstream snapshots:
> - Thinking Machines Lab blog (2025-09-10) and [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops) (`main` @ `f22b1fbe`, 2025-11-04).
> - [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`docs/features/batch_invariance.md` @ `bb010d53`, 2026-12-17, and `vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`, 2026-12-18).
> - [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`docs/docs/advanced_features/deterministic_inference.mdx` and `python/sglang/srt/batch_invariant_ops/` @ `9d16b6be`, 2026-12-22).
> - DeepSeek-V4 technical report (`arXiv:2606.19348`, 2026-04-26), Section 3.3.
> - TBIK (`arXiv:2511.17826`, ICML 2026) and [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility) (`main` @ `09ed20f0`, 2026-05-29).

---

## 1. Four Levels of Numerical Consistency and Trigger Scenarios

Precision tests, serving regressions, and reinforcement learning (RL) train-inference alignment all use the word "determinism", but they enforce different constraints. Mixing these levels produces setups where single-kernel reproducibility tests pass while prefix-cached serving or distributed RL still drifts.

### 1.1 Four Consistency Levels and Acceptance Criteria

On a given hardware target, numerical consistency from a single kernel to a full training-serving stack divides into four progressive levels:

![Four progressive levels of numerical consistency from operator precision and run-to-run determinism to batch invariance and full train-inference bitwise equality](./assets/determinism-batch-invariance-hierarchy.svg)

The comparison targets, preconditions, and acceptance criteria for each level appear below:

| Level | Definition | Comparison Target and Preconditions | Acceptance Criterion | Primary Failure Modes |
| :--- | :--- | :--- | :--- | :--- |
| Level 0 | **Numerical Precision** | Compare operator output against an FP32/FP64 golden reference for a given dtype, branch, and input range | Max absolute/relative error or cosine similarity within tolerance | Low-precision scaling overflow, missing Safe Softmax |
| Level 1 | **Run-to-Run Determinism** | Execute the exact same path repeatedly with fixed input values, shape, initial state, and environment | All runs are **bitwise identical** (0 bit diff) | Non-deterministic `atomicAdd` races in backward passes, unordered async reductions |
| Level 2 | **Batch Invariance** | Vary batch size, sample slot order, chunking, query length under prefix cache, or KV page order while keeping per-token input values and mask semantics equivalent | Corresponding token outputs are **bitwise identical** | Dynamic Split-K / Split-KV, length-thresholded templates, block-union skipping |
| Level 3 | **Train-Inference Consistency** | Compare rollout forward outputs against trainer forward outputs (especially `log_prob`) under identical weights and logical inputs | Corresponding logits and `log_prob` are bitwise identical ($\mathrm{KL} = 0$) | TP/EP/CP topology mismatch, diverging operator stacks or dtypes, unaligned MoE router/expert kernels |

> [!IMPORTANT] Operator Contract vs. Whole-Stack Contract
> Levels 1 and 2 are **operator-level contracts** that unit tests can verify in isolation. Level 3 is a **whole-stack system contract**. Even when every individual kernel is batch-invariant, train-inference mismatch still occurs if the rollout engine and trainer use different parallel topologies (such as FSDP `TP = 1` vs. serving `TP = 4`), different attention implementations, or unaligned MoE router/expert kernels.

### 1.2 Seven Scenarios That Expose Batch Invariance

In online serving and RL rollouts, the same logical token enters kernels under seven recurring shape or layout perturbations:

| Scenario | Typical Invocation Perturbation | Comparison Target and Equivalence Precondition |
| :--- | :--- | :--- |
| **Batch Split / Merge** | Split $B = 8$ into two separate calls of $B = 3$ and $B = 5$ | Restore sample indexing and compare every sample bitwise |
| **Batch Slot Permutation** | Swap the positions of sample A and sample B inside the same batch | Compare outputs for the same sample and logical token index |
| **Chunked Prefill** | Split a $7\text{K}$-token prompt into $4\text{K}$ and $3\text{K}$ calls | Retain full KV history for the second chunk with identical positional and causal masks |
| **Prefix Cache Hit (APC / Radix)** | Full prefill of $384 + 16$ tokens vs. cache hit on first $384$ tokens with only $16$ query tokens computed | Compare outputs for the trailing $16$ tokens bitwise |
| **Shared Prefix, Different Total Length** | Prompt A ($377$ tokens) and Prompt B ($458$ tokens) share the first $256$ tokens, compare cached reuse of A's prefix for B vs. full recompute of B | Both the shared $256$-token prefix and trailing $202$ tokens must match bitwise |
| **Context Parallelism (CP) Sharding** | Compare unsharded `CP = 1` against per-rank local KV slices under `CP = 4` | Align global token positions with identical visible KV content |
| **Paged KV Physical Reordering** | Identical logical KV content mapped through ascending vs. reversed or shuffled `block_table` physical addresses | Verify that physical address order never alters logical KV accumulation order |

Take Automatic Prefix Caching (APC) as an example. Suppose each prefix cache page holds 128 tokens, and a client sends prompt `A + B + C` twice. Here `A + B` fills whole pages and `C` is a partial tail. On Call 1 (cache miss), the operator receives the full sequence `A + B + C` with query length $\operatorname{len}(A + B + C)$. On Call 2 (cache hit on `A + B`), the engine reuses cached KV pages for `A + B` and passes only `C` as queries, lowering query length to $\operatorname{len}(C)$.

Every token in `C` sees the same historical KV entries, position indices, and causal mask across both calls. However, the leading dimension $M$ fed to Linear and Attention kernels drops by an order of magnitude. Batch invariance requires the trailing $\operatorname{len}(C)$ outputs of Call 1 to match all $\operatorname{len}(C)$ outputs of Call 2 bit for bit.

---

## 2. Floating-Point Non-Associativity and Shape-Driven Reduction Trees

### 2.1 IEEE-754 Rounding and a Minimal Reproducible Experiment

IEEE-754 floating-point formats store finite mantissas (23 explicit bits in FP32, and only 7 in BF16). Every addition shifts the smaller operand's mantissa to align exponents and rounds the result, breaking associativity:

$$
(a \oplus b) \oplus c \neq a \oplus (b \oplus c)
$$

Here $\oplus$ denotes rounded floating-point addition. In FP32, set $a = 10^{7}$, $b = -10^{7}$, and $c = 0.25$. Evaluating $(a \oplus b) \oplus c$ returns $0.25$. Evaluating $(a \oplus c) \oplus b$ rounds $c$ away during exponent alignment with $a$ and returns $0.0$.

In LLM forward passes, **shape-dependent reduction-tree switching** turns this rounding rule into visible token divergence. The PyTorch script below runs `torch.mm` on one row (`M = 1`, GEMV regime) and compares it with row 0 of a full batch (`M = 2048`):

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

Under standard CUDA and cuBLAS dispatch, `out_single` and `out_batched` evaluate the same dot products yet usually print `bit_equal=False`. BF16 max absolute differences can reach $10^{-2}$. After passing through dozens of residual blocks, RMSNorm layers, and Softmax normalizations, that error can flip the greedy `argmax` token.

### 2.2 A Three-Layer Taxonomy of Kernel Root Causes

Every single-operator batch-invariance failure shares one mechanism. **A change in input shape or physical layout triggers different tiling, template dispatch, or gather order, sending the same token through a different reduction tree.**

```mermaid
%% caption: How dynamic batch shapes and page layouts rewrite kernel reduction trees and flip greedy decoding tokens
flowchart LR
    A["Dynamic Batch / Chunked Prefill / APC / Page Layout"] --> B["Adaptive Kernel Dispatch (Tile / Split-K / Split-KV / Threshold)"]
    B --> C["Different Reduction Tree and Rescale Count for Same Token"]
    C --> D["IEEE-754 Mantissa Rounding Divergence (ULP Drift)"]
    D --> E["Error Amplification Across Residual Blocks and Softmax"]
    E --> F["Argmax Token Flip or RL log_prob Drift"]
```

At the kernel audit level, the triggers group into nine concrete failure modes across three layers:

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

Items R1–R8 stem from **shape-driven adaptive dispatch**, while R9 stems from **physical-address-driven gather coalescing**. Sweeping batch size at a fixed sequence length misses R6, R7, and R9. Test suites must cover prefix cache hits, tail-length thresholds, context parallelism, and non-monotonic page tables.

---

## 3. Core Operators: RMSNorm, GEMM, and Attention

Thinking Machines Lab showed in September 2025 that three operator families run cross-element reductions in a standard LLM forward pass: **RMSNorm**, **GEMM / MatMul**, and **Attention**. Tensor parallelism adds **All-Reduce / Reduce-Scatter**. Locking the reduction trees of those primitives makes the entire forward pass bitwise batch-invariant.

### 3.1 RMSNorm and GEMM: Dynamic Splitting vs. Fixed Reduction Order

![Comparison of batch-adaptive split-reduction failures versus strict data-parallel RMSNorm and fixed-tile or segment-matched Split-K GEMM strategies](./assets/batch-invariant-rmsnorm-gemm-strategies.svg)

#### Batch-Invariant RMSNorm

RMSNorm computes a root-mean-square reduction along the hidden dimension of each token vector $\mathbf{x} \in \mathbb{R}^{D}$:

$$
\operatorname{RMS}(\mathbf{x}) = \sqrt{\frac{1}{D} \sum_{i=1}^{D} x_i^2 + \varepsilon}, \qquad \mathbf{y} = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})} \odot \mathbf{w}
$$

Under default throughput heuristics, large batch sizes ($B \ge 256$) assign one CTA per row in data-parallel fashion. At small decode batches ($B \ll \text{SM count}$, such as $B = 4$ on a 132-SM H100), some kernels switch to **split-reduction** across CTAs. The same row then runs through two different summation trees at $B = 4$ and $B = 256$.

The batch-invariant strategy enforces **strict data-parallel row ownership (1 CTA per row)**. Each CTA uses a fixed vector width and a fixed intra-CTA FP32 reduction tree regardless of $B$. Because RMSNorm accounts for a tiny fraction of total latency, giving up SM parallelism at tiny $B$ adds negligible wall-clock overhead.

#### Fixed-Tile GEMM and Fixed-Segment Split-K

Matrix multiplication $C_{mn} = \sum_{k=1}^{K} A_{mk} B_{kn}$ dominates LLM compute and is the most frequent source of batch variance. Standard cuBLAS heuristics change tile sizes $(B_M, B_N, B_K)$ as active token count $M$ changes, and enable **Split-K** or **Stream-K** at small $M$ to parallelize across $K$.

Two batch-invariant GEMM designs are used in practice. The first uses **fixed tiles with dynamic Split-K disabled**. Thinking Machines Lab's `batch_invariant_ops` intercepts `torch.mm` and `torch.addmm` via `torch.Library`. It runs one fixed-tile Triton persistent kernel across all shapes, losing roughly 20% kernel throughput versus cuBLAS. DeepSeek-V4 replaces cuBLAS end to end with **DeepGEMM**, removing Split-K on primary paths and recovering speed with custom scheduling.

The second design uses **fixed-segment Split-K matched to single-pass prefill**. For K-heavy, narrow-$N$ decode projections such as `down_proj` and `o_proj`, disabling Split-K at small $M$ leaves many SMs idle. vLLM PR `#75082` (`vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`) and SGLang (`_segmented_matmul_kernel` and `_segment_reduce_kernel`) enable fixed-segment Split-K selectively on tuned K-heavy shapes. Other shapes keep `split_k = 1` to avoid a second accumulator during prefill. Regardless of $M$, both paths divide $K$ into $S$ fixed equal segments $\mathcal{K}_0, \dots, \mathcal{K}_{S-1}$.

On the small-$M$ decode path, a two-pass Split-K kernel computes each segment's FP32 partial sum in parallel CTAs. A second pass then sums segments strictly in order $s = 0, 1, \dots, S - 1$ without atomics. On the large-$M$ prefill path, a single-pass persistent kernel runs an explicit outer `for seg in range(S)` loop with `seg_acc`. It merges via `accumulator += seg_acc` in the same order $0 \dots S - 1$.

The Python skeleton below demonstrates why both paths match bit for bit:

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

Because `SEGMENTS` depends only on static weight dimensions $(N, K)$ and never on runtime batch size $M$, decode and prefill lock onto identical parenthesization:

$$
C_{mn} = \left(\cdots\left(\left(P_0 \oplus P_1\right) \oplus P_2\right) \cdots \oplus P_{S-1}\right), \qquad P_s = \sum_{k \in \mathcal{K}_s} A_{mk} B_{kn}
$$

### 3.2 Attention Split-KV: Split-Count Schemes vs. Fixed Split-Size

Attention is harder to keep batch-invariant than GEMM. Across KV tiles, Online Softmax updates a running row maximum $m$, denominator $\ell$, and rescale factor $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$. See [Safe Softmax, Online Softmax, and FlashAttention Tiling](/post/online-softmax-flashattention-tiling-and-mask-nan) for the full derivation.

![Comparison of split-count versus fixed split-size Split-KV attention and TBIK unified hierarchical binary tree reduction across TP sizes](./assets/batch-invariant-attention-fixed-split.svg)

During long-context decoding, batch and head dimensions alone leave many SMs idle. FlashDecoding therefore uses **Split-KV** to shard the KV sequence across multiple thread blocks and merges partial Log-Sum-Exp (LSE) states afterward. How those splits are chosen determines whether outputs stay bitwise identical.

#### Splitting by Split-Count

Standard FlashDecoding and FlashInfer balanced scheduling pick the split count $S_{\mathrm{splits}}$ from active batch size $B$ (for example, 16 splits at $B = 1$ versus 2 splits at $B = 8$). Chunk length $\lceil L_{\mathrm{kv}} / S_{\mathrm{splits}} \rceil$ changes with $B$ and shifts LSE merge boundaries.

Pinning $S_{\mathrm{splits}}$ to a constant (Fixed Split-Count, such as 4 splits) still fails. As Thinking Machines Lab illustrated, splitting a 1,000-token KV sequence into 4 chunks yields four 250-token splits. Whenever visible length changes under Chunked Prefill or prefix caching, chunk boundaries still drift and fail to match fixed-$B_c$ prefill tiles.

#### Fixed Split-Size

Thinking Machines Lab, vLLM, and SGLang instead lock each split to a **fixed KV chunk length** $C_{\mathrm{kv}}$, such as 256 tokens per split. Length 1,000 always splits into `256 + 256 + 256 + 232`. Whether $B = 1$ or $B = 64$, and regardless of cached prefix length, historical KV splits at identical absolute offsets and merges in fixed order.

#### Dual-Kernel Decoding With DSMEM (DeepSeek-V4)

Dropping cross-SM Split-KV altogether causes wave quantization on the final partially-filled SM wave. DeepSeek-V4 (Section 3.3) uses a **dual-kernel decoding strategy**. Full waves run on a single-SM kernel for high throughput. The final partial wave runs across multiple SMs using Hopper/Blackwell Thread Block Cluster **Distributed Shared Memory (DSMEM)** to exchange partial results. Its multi-SM accumulation order matches the single-SM kernel bit for bit, cutting tail-wave latency.

When Prefix Caching (APC / RadixAttention) or Chunked Prefill is active, attention reads both cached KV pages and newly computed KV tokens. Running two separate loops over cached and fresh KV misaligns tile boundaries whenever the cached prefix length is not a multiple of $B_c$. The standard fix writes **newly computed $K, V$ into the paged KV cache first**. Every call then scans one unified KV timeline with identical tile offsets.

### 3.3 Sliding-Window and Prefix-Cache Edge Cases: Block-Union Skipping, CP Offsets, and Page-Table Order

Even after fixing Split-KV and locking core templates, four attention edge cases can still break bitwise equality. The most counterintuitive occurs when **Sliding-Window Attention (SWA)** combines with **Automatic Prefix Caching (APC)**.

![Step-by-step worked example showing how logical sliding window 1588 to 2099 iterates 3 KV blocks under q=256 prefill versus 2 KV blocks under q=1 APC prefix hit, causing bitwise divergence](./assets/sliding-window-block-union-divergence.svg)

Consider a concrete example: total KV length $L_{\mathrm{kv}} = 2100$, sliding window size $512$ (a query at position $p$ attends to $[p - 511, p]$), query tile size $B_r = 256$, and KV tile size $B_c = 512$. The KV timeline divides into five fixed blocks: Block 0 $[0, 512)$, Block 1 $[512, 1024)$, Block 2 $[1024, 1536)$, Block 3 $[1536, 2048)$, and Block 4 $[2048, 2100)$.

Track the trailing token at position $p = 2099$, whose individual sliding window is $[2099 - 511, 2099] = [1588, 2099]$, across two calls:

| Invocation | Query Tile Range | Tile Window Union | KV Block Containing Union Start | Skipped KV Blocks | Iterated KV Blocks | Block Iterations for Token 2099 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Call A (Full / Chunked Prefill, $q = 256$)** | $[1844, 2099]$ | $[1844 - 511, 2099] = [1333, 2099]$ | Block 2 $[1024, 1536)$ | Blocks 0, 1 | **Blocks 2, 3, 4** | **3 iterations** |
| **Call B (APC Prefix Hit, $q = 1$)** | $[2099, 2099]$ | $[2099 - 511, 2099] = [1588, 2099]$ | Block 3 $[1536, 2048)$ | Blocks 0, 1, 2 | **Blocks 3, 4** | **2 iterations** |

Token 2099 keeps the exact same logical mask $[1588, 2099]$ in both calls. However, Call A skips KV blocks at the query-tile union $[1333, 2099]$, pulling Token 2099 through **Block 2** as well.

#### Two Divergence Paths From Block-Union Skipping

First, extra iterations on all-`-inf` blocks can introduce numerical side effects. Every key in Block 2 is masked to $-\infty$ for Token 2099 and contributes zero mathematically. Suppose the kernel applies per-block compensation, uses a finite sentinel like `-FLT_MAX` instead of $-\infty$, or runs unconditional rescaling. The 3-block loop then adds a $10^{-6}$-scale error that the 2-block loop skips, giving $O_A(2099) \neq O_B(2099)$. Disable iteration-count-dependent compensation and keep all-masked tiles strictly side-effect free so $(m, \ell, O)$ stays untouched (see [All-Masked NaN Guard Mechanics](/post/online-softmax-flashattention-tiling-and-mask-nan)).

Second, reduction boundaries shift for neighboring tokens. For queries whose window crosses offset $1536$, or whenever chunking shifts KV start offsets, active keys fall into different Online Softmax iterations. Even textbook Online Softmax then diverges through IEEE-754 non-associativity.

#### Tail-Length Template Switching in Softmax (R6)

Vector libraries often switch ReduceSum templates across a length threshold, such as `< 512` versus `>= 512`. Prompts of length `kv = 2047` and `kv = 2048` send tail tiles of 511 and 512 through different summation kernels, causing identical prefixes to diverge. Pinning the internal KV reduction tile size (for example, to `256`) locks one template across all lengths.

#### Context Parallelism Local KV Start-Offset Shift (R1/R2)

Under `CP = 4` on a $16384$-token sequence, Rank 1 owns global queries $[4096, 8192)$. With a backward window of $2047$ tokens, communication-saving code slices local KV to $[2049, 8192)$. Starting $B_c = 512$ tiling at local index `0` (global `2049`) shifts every block boundary (`2049, 2561, ...`) by 1 token relative to `CP = 1` (`2048, 2560, ...`). To keep alignment, pad local KV left to the nearest global $B_c$ boundary (`2048`), mask the extra token, and pass the aligned global offset.

#### Coalesced DMA Reordering on Non-Ascending Page Tables (R9)

To cut copy instructions, some paged attention kernels coalesce two adjacent logical KV pages into one strided load starting at `min(addr1, addr2)`. Hardware strided copies require `srcStride >= 0`. Whenever `block_table` places page 1 at a higher physical address than page 2 (`addr1 > addr2`), the coalesced copy loads page 2 before page 1. That reverses KV accumulation order and causes sporadic $\sim 10^{-3}$ drift from allocator history alone. In batch-invariant mode, detect `addr1 > addr2` and fall back to two separate loads in logical order.

---

## 4. Open-Source Frameworks and Kernel Libraries: Thinking Machines Lab, vLLM, SGLang, DeepSeek-V4, and TBIK

Between late 2025 and late 2026, vLLM, SGLang, DeepSeek-V4, and TBIK shipped batch-invariant kernel libraries tailored to their hardware targets and parallel topologies.

### 4.1 Thinking Machines Lab and the vLLM / SGLang Serving Stacks

![End-to-end deterministic serving stacks comparing vLLM VLLM_BATCH_INVARIANT=1 and SGLang --enable-deterministic-inference feeding on-policy RL loops](./assets/vllm-sglang-batch-invariant-stack.svg)

Thinking Machines Lab released `batch_invariant_ops` (`f22b1fbe`) in September 2025. It uses `torch.Library` to intercept `torch.mm`, `torch.addmm`, `torch.log_softmax`, and `torch.mean` with batch-invariant Triton kernels. Their vLLM benchmark tested `Qwen3-235B-A22B-Instruct-2507` at `temperature = 0` across 1,000 runs of 1,000 tokens each. Default kernels produced **80** distinct completions, diverging as early as token 103. Switching to batch-invariant kernels collapsed all 1,000 runs to **1** unique output.

vLLM and SGLang integrated native batch-invariant execution across CUDA Graphs, quantization, MoE layers, distributed collectives, and multiple accelerators:

| Dimension | Thinking Machines Lab (`batch_invariant_ops`) | vLLM (`VLLM_BATCH_INVARIANT=1`) | SGLang (`--enable-deterministic-inference`) |
| :--- | :--- | :--- | :--- |
| **Activation** | `with set_batch_invariant_mode():` context manager | Env var `VLLM_BATCH_INVARIANT=1` (tracking issue `#27433`) | CLI flag `--enable-deterministic-inference` (tracking issue `#10278`) |
| **Hardware Support** | NVIDIA CUDA (reference prototype) | NVIDIA CC 8.0+, AMD Instinct (`gfx90a/942/950`), Intel XPU (`TRITON_ATTN`) | NVIDIA (Hopper/Blackwell and earlier), AMD ROCm (`triton`/`aiter`), Ascend NPU, Intel XPU |
| **Attention & Prefix Caching** | Fixed split-size KV prototype | FlashAttention / Triton fixed chunking, vision encoder disables Split-KV on Hopper FA3 and falls back to FA2 on B200 | Supports `fa3`, `fa4`, `triton`, `flashinfer`, `ascend`, `intel_xpu`, **deterministic Radix Cache supported on `fa3`/`fa4`/`triton`/`ascend`** (not yet on `flashinfer`) |
| **GEMM & CUDA Graphs** | Fixed-tile Triton persistent matmul | Tuned BF16 tables on Ada/Hopper/Blackwell + **Breakable CUDA Graphs** (`VLLM_USE_BREAKABLE_CUDAGRAPH=0` opt-out) + PR `#75082` fixed-segment Split-K + Humming WNA16 linear | DeepGEMM / Triton segmented matmul, SM100/103/107 + FlashInfer ≥ 0.7.4 uses `mm_bf16(..., batch_invariant=True)` and batch-invariant MXFP8 quantization/GEMM, full CUDA Graph support |
| **MoE & LoRA** | Not covered | LoRA shrink splits K into 8 fixed chunks summed in fixed order (no atomics), separate MoE LoRA shrink/expand kernels | SM100+ + FlashInfer ≥ 0.7.7 runs batch-invariant BF16 `MoELayer`, `--rl-on-policy-target` preserves Triton MoE runner for trainer alignment |
| **Distributed TP Collectives** | Single-GPU focus | Custom All-Reduce with fixed rank summation order and fixed chunks (disables FlashInfer/AITER/QuickReduce AR, requires 16-byte multiple sizes) + `reduce_scatter_batch_invariant` (All-to-All + fixed-order FP32 sum) | Custom deterministic All-Reduce (e.g., AMD `deterministic_all_reduce.hip`) and deterministic Reduce-Scatter |
| **Sampling & RL Alignment** | Greedy decoding demo | Autoregressive, speculative, and prompt `logprobs` computed from contiguous FP32 logits (`log_softmax(logits.float())`) bit-for-bit aligned with RL trainers, companion `vllm-project/zero-mismatch-rl` | Deterministic non-greedy sampling (`temperature > 0`) via per-request `sampling_seed` (default `42`) for reproducible GRPO groups, integrated with Slime / Miles |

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

Section 3.3 of the DeepSeek-V4 technical report (`arXiv:2606.19348`) builds one shared batch-invariant and deterministic kernel library for pre-training, post-training, and serving. It addresses both **forward batch-invariance overhead** and **backward concurrency non-determinism**:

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

DeepSeek-V4 builds these kernels with TileLang, pairing host codegen for low launch latency with SMT-solver formal integer analysis for exact tiling and address transforms. Four concrete mechanisms cover forward and backward execution.

First, dual-kernel decoding handles Attention forward. Full SM waves execute on a single-SM kernel for peak throughput. The final partial wave runs across multiple SMs via Thread Block Cluster DSMEM with the exact same accumulation order as the single-SM path.

Second, DeepGEMM replaces cuBLAS end to end. It removes cuBLAS heuristic dispatch and default Split-K, using custom scheduling so non-Split-K matmuls match or beat Split-K throughput on primary shapes.

Third, atomic-free buffers remove races in sparse attention and MoE backwards. Standard sparse-attention backward uses `atomicAdd` on shared KV gradients. EP MoE backward also hits write races when multiple SMs across ranks write to one receiver buffer. DeepSeek-V4 replaces these with per-SM accumulation buffers plus deterministic global sums for attention, and within-rank token pre-processing plus cross-rank buffer isolation for EP MoE.

Fourth, narrow projections use two-pass deterministic Split-K. For projections with output width 24, small batches need Split-K to keep SMs busy. Each split writes to an isolated slice, and a second kernel sums those slices in fixed order.

### 4.3 Aligning Across Tensor Parallel Sizes: TBIK Hierarchical Binary Tree Reduction

Even when every kernel is batch-invariant at a fixed Tensor Parallel (TP) degree, RL clusters often run mismatched layouts. **Rollout engines use multi-GPU TP (`TP = 4` in vLLM) to lower decode latency, while trainers often run FSDP at `TP = 1`.**

Under tensor parallelism, row-parallel layers (`o_proj` and `down_proj`) shard the reduction dimension $K$ across ranks, compute local matmuls, and sum them with All-Reduce. At `TP = 1`, one GPU sums the full $K$ dimension. At `TP = 4`, four GPUs sum $K / 4$ slices locally before merging via Ring or Tree All-Reduce. Those different parenthesizations produce bitwise divergence.

**TBIK (Tree-Based Invariant Kernels, `arXiv:2511.17826`, ICML 2026)** aligns reduction order across TP sizes (shown in the lower panel of the Section 3.2 diagram).

TBIK defines a unified hierarchical binary tree contract. It partitions the $K$ dimension of row-parallel layers into fixed leaf tiles (such as $B_K = 256$). Both intra-GPU reduction and cross-GPU custom Tree All-Reduce follow the **exact same balanced binary tree**, combining partials as $(P_0 \oplus P_1) \oplus (P_2 \oplus P_3)$ across `TP = 1`, `2`, and `4`.

Integrated into vLLM and FSDP (`VLLM_BATCH_INVARIANT=1 VLLM_TP_INVARIANT=1`), TBIK reduces probability divergence between `tp = 1` and `tp = 4` to `0.000000%`. In May 2026, [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility) (`09ed20f0`) added a warp-specialized Hopper (`sm_90a`) CUDA `wgmma` backend. Two consumer warpgroups run `wgmma` overlapped with one producer warpgroup running `cp.async` via CUTLASS `PipelineAsync` mbarriers under the same FP32-group plus BF16 balanced-tree contract. On H100, throughput rose from $175\text{–}178\text{ TFLOP/s}$ (Triton) to **$293\text{–}371\text{ TFLOP/s}$** ($1.65\times\text{–}2.11\times$ speedup).

---

## 5. RL Train-Inference Alignment, Throughput Trade-Offs, and Verification Checklist

### 5.1 Why Batch Invariance Alone Is Not Enough for RL Train-Inference Alignment

In GRPO, PPO, and on-policy distillation, even small numerical drift between $\pi_{\text{rollout}}$ and $\pi_{\text{train}}$ shifts an on-policy update into an implicit off-policy update. See [RL Importance Ratio and GRPO Variants Consistency](/post/rl-importance-ratio-grpo-variants-consistency) for ratio drift and clipping mechanics.

Enabling batch-invariant kernels removes serving-side `log_prob` jitter caused by concurrent load, Chunked Prefill, and prefix caching (see [SGLang RadixAttention KV Cache](/post/sglang-radix-kv-cache)). Reaching **Level 3 bitwise train-inference equality**, however, requires four additional alignments.

#### Parallel Topology Alignment

Match TP, EP, and CP degrees between rollout and trainer, and align CP slices to global KV block boundaries. Alternatively, deploy TBIK on row-parallel layers so `TP > 1` rollouts match `TP = 1` FSDP trainers bitwise.

#### Unified Forward Kernels and Formulations

Trainer forward and inference prefill/decode paths must run equivalent attention implementations and projection formulations. Avoid mismatches such as unabsorbed multi-head projections during training versus weight-absorbed projections during inference, since single-sided batch invariance cannot erase algorithmic differences.

#### Log-Softmax Precision and Layout Alignment

Following vLLM's design, compute sampler `logprobs` from contiguous FP32 logits via `log_softmax(logits.float())` so they match the trainer's loss computation verbatim.

#### MoE Router and Expert Kernel Alignment (Bitwise vs. R3)

In Mixture-of-Experts models, $10^{-4}$-level perturbations at router gates can flip discrete Top-$k$ expert selections and cause `log_prob` spikes. Deployment should separate two regimes.

First, consider **end-to-end bitwise alignment** covering router gate GEMM, Top-$k$, and expert kernels. On identical weights, upstream activations and router logits already match bit for bit, so the trainer selects essentially the same experts as rollout. **Rollout Routing Replay (R3) is not needed here.** Skipping R3 saves recording, transfer, and replay overhead for `rollout_routed_experts`, and avoids R3 restrictions on prefix caching and partial-rollout preemption in some stacks.

Second, consider stacks where **full bitwise alignment is not yet in place**. Examples include serving-only batch invariance, FP8/FP4 rollouts with BF16 training, or unaligned MoE runners. Tiny drift can still flip boundary experts, so **Rollout Routing Replay (R3)** remains necessary (see [MoE RL Routing Replay R2 and R3](/post/moe-rl-routing-replay-r2-r3)). Separately, weight updates across multi-step off-policy steps ($\theta \neq \theta_{\mathrm{old}}$) cause policy-staleness routing drift. **Vanilla Routing Replay (R2)** handles that dimension, orthogonal to same-weight operator alignment. SGLang's `--rl-on-policy-target` aids kernel alignment under `--moe-runner-backend auto`. It keeps the Triton MoE runner active so rollout numerics match Triton trainers instead of switching to a diverging FlashInfer runner.

### 5.2 Measured Throughput Overhead and Staged Deployment

Disabling dynamic Split-K, pinning reduction tiles, and removing atomic concurrency trade hardware scheduling flexibility for a fixed reduction tree. Public benchmarks track how that overhead has dropped across three stages.

In Thinking Machines Lab's September 2025 prototype, fixed-tile Triton matmul lost roughly **~20%** kernel throughput versus cuBLAS. On single-GPU `Qwen3-8B` vLLM serving (1,000 sequences, 90–110 output tokens), default vLLM finished in 26 s. Unoptimized deterministic vLLM took 55 s, and an improved attention kernel lowered it to 42 s (**61.5%** end-to-end slowdown).

In SGLang's September 2025 LMSYS benchmark (`Qwen3-8B`, `TP = 1`, H200), `--enable-deterministic-inference` combined optimized FlashInfer / FA3 batch-invariant backends with CUDA Graphs. CUDA Graphs ran $\ge 2.79\times$ (roughly $2.8\times$) faster than deterministic mode without graphs, bringing end-to-end slowdown down from TML's 61.5% to **25%–45%** (average **34.35%**). RL systems like Slime and Miles absorb this cost by scaling disaggregated rollout worker pools independently.

Hardware-tuned kernels in 2026 narrowed the gap further. vLLM PR `#75082` fixed-segment Split-K improves small-batch decode TPOT on K-heavy layers (Gemma-4-12B concurrency-1 TPOT dropped from 13.83 ms to 13.40 ms). SGLang added SM100+ FlashInfer batch-invariant BF16/MXFP8/MoE kernels. TBIK's Hopper `wgmma` backend runs $1.65\times\text{–}2.11\times$ faster than Triton, and DeepSeek-V4's single-SM plus multi-SM DSMEM dual-kernel design cuts final-wave decoding overhead.

![Throughput overhead comparison across consistency levels and staged deployment checklist for online chat, evaluation QA, and on-policy RL workloads](./assets/batch-invariance-tradeoff-and-rollout-checklist.svg)

Because workloads differ in determinism sensitivity, stage rollout by use case.

For high-throughput online chat, leave batch invariance off by default to retain dynamic Split-K/Split-KV and peak tokens/s with lowest TTFT/TPOT. Enable it selectively for canary debugging, audits, or compliance traffic.

For evaluations, agentic benchmarks, and framework QA, enable Level 2 batch invariance (`VLLM_BATCH_INVARIANT=1` or `--enable-deterministic-inference`). Pin `sampling_seed` with a Radix-Cache-compatible backend (`fa3` or `triton`) and gate CI on `Unique samples == 1`.

For on-policy RL and precision debugging, adopt Level 3 full alignment. Enable batch-invariant kernels in both rollout and trainer, align TP/CP (or deploy TBIK), enforce contiguous FP32 `log_softmax`, and align MoE router and expert kernels. Once full bitwise alignment holds, keep R3 off. Use R3 only when quantization gaps or unaligned kernels remain, and monitor $|\log \pi_{\text{rollout}} - \log \pi_{\text{train}}|$ continuously.

#### Five Verification Gates for New and Existing Operators

1. Verify that both BI-off and BI-on paths pass golden-reference numerical precision thresholds.
2. Run repeated invocations with fixed inputs across all forward and backward branches and verify bitwise equality.
3. Verify batch-shape invariance across split/merge, slot permutation, Chunked Prefill, and APC incremental hits. Include shared-prefix varying lengths with tail-length pairs such as 511 vs. 512.
4. Verify topology and layout invariance across CP local KV offset shifts, ascending vs. reversed/shuffled PagedAttention `block_table` layouts, and cross-TP reduction equivalence.
5. Compare training forward, inference prefill, and inference decode outputs and `log_prob` bit for bit across equivalent tokens.

---

## References

1. Horace He and Thinking Machines Lab. **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Thinking Machines Lab Blog, September 10, 2025; companion repository [`thinking-machines-lab/batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops) (`main` @ `f22b1fbe`, 2025-11-04). — Identifies lack of batch invariance as the root cause of `temperature=0` nondeterminism, introduces batch-invariant RMSNorm, MatMul, and fixed split-size Attention, and reports the 1,000-trial Qwen3-235B experiment (80 unique completions collapsed to 1).
2. vLLM Contributors. **[Batch Invariance Documentation & Determinism Kernels (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/blob/bb010d53/docs/features/batch_invariance.md)** (`docs/features/batch_invariance.md` @ `bb010d53`, 2026-12-17; `vllm/model_executor/determinism/batch_invariant.py` @ `a795f1ef`, 2026-12-18; tracking issue [#27433](https://github.com/vllm-project/vllm/issues/27433)). — Primary source for `VLLM_BATCH_INVARIANT=1` hardware support, Breakable CUDA Graphs, fixed-segment Split-K (PR `#75082`), fixed-order All-Reduce/Reduce-Scatter, and contiguous FP32 `log_softmax` sampler alignment.
3. SGLang Team (LMSYS). **[Towards Deterministic Inference in SGLang and Reproducible RL Training](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/)**. LMSYS Blog, September 22, 2025; upstream documentation [`docs/docs/advanced_features/deterministic_inference.mdx`](https://github.com/sgl-project/sglang/blob/9d16b6be/docs/docs/advanced_features/deterministic_inference.mdx) and [`python/sglang/srt/batch_invariant_ops/`](https://github.com/sgl-project/sglang/tree/9d16b6be/python/sglang/srt/batch_invariant_ops) (`main` @ `9d16b6be`, 2026-12-22; tracking issue [#10278](https://github.com/sgl-project/sglang/issues/10278)). — Primary source for `--enable-deterministic-inference` backend and Radix Cache compatibility, FlashInfer batch-invariant BF16/MXFP8/MoE kernels, seeded non-greedy sampling, and throughput benchmarks.
4. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, April 2026 (Section 3.3: *High-Performance Batch-Invariant and Deterministic Kernel Libraries*). — Primary source for dual-kernel Single-SM + Multi-SM Cluster DSMEM decoding, DeepGEMM replacing cuBLAS, and atomic-free deterministic backward buffer reductions.
5. Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, and Zirui Liu. **[Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](https://arxiv.org/abs/2511.17826)**. arXiv:2511.17826, November 2025 (ICML 2026); code repository [`nanomaoli/llm_reproducibility`](https://github.com/nanomaoli/llm_reproducibility) (`main` @ `09ed20f0`, 2026-05-29). — Introduces Tree-Based Invariant Kernels (TBIK) and the Hopper `wgmma` warp-specialized CUDA backend for bitwise equivalence across TP sizes between vLLM and FSDP.
6. Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. **[Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](https://arxiv.org/abs/2506.09501)** (v1 preprint title: *Give Me FP32 or Give Me Death? Challenges and Solutions for Reproducible Reasoning*). arXiv:2506.09501, June/October 2025 (NeurIPS 2025 Oral). — Empirical study quantifying how batch size, GPU count, and precision formats alter reasoning traces and benchmark scores via floating-point rounding order.
