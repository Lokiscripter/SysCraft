---
title: "Why KDA Runs as Fast as GDN: Channel-Wise Gating, DPLR Specialization, and Chunkwise Parallel Kernel Analysis"
subtitle: "Tracing linear attention's memory management evolution, the numerical cost of channel-wise decay, Key-bound simplification, and WY / UT chunkwise matrixization"
keywords: ["KDA", "Linear Attention", "Gated DeltaNet", "Chunkwise Parallelism", "Tensor Core"]
summary: "Kimi Delta Attention (KDA) introduces channel-wise diagonal forget gating, which is inherently less hardware-friendly than scalar-gated Gated DeltaNet. This post traces linear attention from additive memory to the gated Delta rule, derives the numerical and compute bottlenecks of channel-wise decay under chunkwise parallelism, and breaks down how KDA uses Key binding and WY/UT transforms to pull the math back into Tensor Core GEMMs."
sourceUpdated: "2026-12-09"
---

A misconception frequently comes up in engineering discussions: "Kimi Delta Attention (KDA) is more hardware-friendly than Gated DeltaNet (GDN)." In fact, the opposite is true. KDA refines the forget gate from a single scalar shared per attention head into a channel-wise diagonal matrix $\operatorname{Diag}(\boldsymbol{\alpha}_t)$—a structure that is harder to parallelize in chunks than scalar gating and far more prone to numerical overflow.

KDA's real kernel contribution is not that channel-wise gating is intrinsically cheap. Instead, it imposes a set of algebraic constraints that bind every low-rank vector in a general Diagonal-Plus-Low-Rank (DPLR) transition matrix to the current Key. Those constraints eliminate two secondary chunking passes and three matrix multiplications from the chunkwise algorithm, pushing a channel-wise gated kernel to roughly $2\times$ the throughput of general DPLR up to 64K context—close to scalar-gated GDN.

To avoid conflicting transpose conventions across papers, this post adopts the shape convention of Kimi Linear and `flash-linear-attention` (`fla/ops/kda`) throughout: for a single head of sequence length $T$, key/query dimension $d_k$, and value dimension $d_v$ (commonly $d_k = d_v = d_h$), step-$t$ input column vectors satisfy $\mathbf{q}_t, \mathbf{k}_t \in \mathbb{R}^{d_k}$ and $\mathbf{v}_t \in \mathbb{R}^{d_v}$, the state matrix is $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ ($\mathbf{S}_0 = \mathbf{0}$), and output readout is $\mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t \in \mathbb{R}^{d_v}$.

## 1. The Hardware Bottleneck of Linear Attention: Why Per-Token Recurrence Starves GPUs

Standard Softmax Attention incurs two rigid costs at long context lengths: training and prefill compute all pairwise similarities with $O(T^2)$ complexity, while autoregressive decode must retain and stream a linearly growing KV cache at every token, leaving 1M-context decoding bottlenecked by memory bandwidth.

Linear attention breaks quadratic complexity by dropping Softmax and reordering matrix multiplication via associativity. For a causal sequence:

$$
\mathbf{o}_t = \sum_{j=1}^{t} (\mathbf{q}_t^\top \mathbf{k}_j)\,\mathbf{v}_j = \left(\sum_{j=1}^{t} \mathbf{k}_j \mathbf{v}_j^\top\right)^{\!\top} \mathbf{q}_t = \mathbf{S}_t^\top \mathbf{q}_t
$$

The bracketed state matrix $\mathbf{S}_t = \sum_{j=1}^{t} \mathbf{k}_j \mathbf{v}_j^\top \in \mathbb{R}^{d_k \times d_v}$ has fixed size independent of sequence length $T$ and can be updated incrementally like an RNN:

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top
$$

Asymptotically, training and prefill drop to $O(T)$ and per-step decode memory access drops to $O(1)$. Yet running this recurrence token-by-token on a GPU during training or prefill delivers abysmal hardware utilization due to two compounding bottlenecks:

1. **Strict sequential dependency along the sequence axis**: Step $t$ must wait for $\mathbf{S}_{t-1}$ to finish updating, preventing parallel unrolling across sequence length.
2. **Extremely low arithmetic intensity**: Each step performs only a rank-1 outer-product update (roughly $2 d_k d_v$ FLOPs), while reading and writing the entire state matrix $\mathbf{S} \in \mathbb{R}^{d_k \times d_v}$ (roughly $4 d_k d_v$ bytes in BF16). That yields an arithmetic intensity of just $\sim 0.5\text{ FLOP/Byte}$—far below the multi-hundred FLOP/Byte Roofline ridge point of modern GPU Tensor Cores. The operator is completely memory-bandwidth-bound and Tensor Cores sit idle.

For this reason, practical linear attention kernels rely on **chunkwise parallelism**: partition the sequence of length $T$ into chunks of fixed length $C$ (typically $C = 64$). Within each chunk, the recurrence is unrolled into dense matrix multiplications (GEMMs) that execute in parallel on Tensor Cores, while state matrices $\mathbf{S}_{[c]}$ are passed sequentially only across the $T/C$ chunk boundaries.

GDN, general DPLR, and KDA all share this chunkwise template. Where their efficiency diverges is **how intra-chunk parallelization handles the state decay term**.

## 2. Evolution of Memory Management: From Naive Accumulation to GDN and KDA

Early naive linear attention trailed Softmax Attention significantly on real language modeling tasks because of **finite-capacity interference**: with fixed degrees of freedom in $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$, endlessly accumulating outer products $\mathbf{k}_t \mathbf{v}_t^\top$ causes key-value associations to collide and prevents accurate retrieval. Research into managing this fixed-size memory matrix evolved along two complementary axes:

### 2.1 Complementarity of Forget Gating and the Delta Rule

- **Axis 1: Forget gating (decay) — bulk clearing of stale memory**. Introducing data-dependent decay coefficients lets the model attenuate outdated information before the state saturates. RetNet uses fixed scalar decay, Mamba-2 uses data-dependent scalar decay $\alpha_t \in (0, 1)$, and GLA (Gated Linear Attention) uses channel-wise diagonal decay $\operatorname{Diag}(\boldsymbol{\alpha}_t)$:
  $$
  \mathbf{S}_t = \operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top, \qquad \boldsymbol{\alpha}_t \in (0, 1)^{d_k}
  $$
- **Axis 2: The Delta rule — targeted error-correcting updates**. Decay alone cannot overwrite a specific key's value without disturbing unrelated memories. Drawing on Fast Weight Programmers and the classical Delta rule, DeltaNet first queries the old state with the current $\mathbf{k}_t$ to obtain the prediction $\mathbf{S}_{t-1}^\top \mathbf{k}_t$, then writes only the residual $\mathbf{v}_t - \mathbf{S}_{t-1}^\top \mathbf{k}_t$ scaled by step size $\beta_t \in (0, 1)$:
  $$
  \mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \left(\mathbf{v}_t - \mathbf{S}_{t-1}^\top \mathbf{k}_t\right)^\top = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
  $$
  Here $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ is a generalized Householder transformation that erases the old component along $\mathbf{k}_t$ before writing the new value.

The two mechanisms complement each other cleanly: forget gating quickly clears broad history, while the Delta rule precisely edits individual associations. Combining them yields **Gated DeltaNet (GDN)** (Yang et al., ICLR 2025):

$$
\mathbf{S}_t = \alpha_t \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
$$

In GDN, $\alpha_t \in (0, 1)$ is a scalar forget gate shared across each attention head, making the full update equivalent to online gradient descent with weight decay on the memory matrix.

### 2.2 KDA's Refinement and the 3:1 Hybrid Architecture Consensus

GDN's limitation is coarse forgetting granularity: the scalar $\alpha_t$ acts like a master switch—lowering $\alpha_t$ to clear one stale feature attenuates every feature channel in that head by the exact same factor.

**KDA (Kimi Delta Attention)**, introduced in Kimi Linear, refines scalar $\alpha_t$ into a channel-wise diagonal matrix $\operatorname{Diag}(\boldsymbol{\alpha}_t)$ ($\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$):

$$
\mathbf{S}_t = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
$$

Note that the multiplication order is non-commutative: because $\operatorname{Diag}(\boldsymbol{\alpha}_t)$ and the rank-1 projection $\mathbf{k}_t \mathbf{k}_t^\top$ do not commute, KDA explicitly defines **channel-wise decay first ($\tilde{\mathbf{S}}_{t-1} = \operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1}$), followed by a Delta error-correcting write on the decayed state**: $\mathbf{S}_t = \tilde{\mathbf{S}}_{t-1} + \beta_t \mathbf{k}_t (\mathbf{v}_t - \tilde{\mathbf{S}}_{t-1}^\top \mathbf{k}_t)^\top$.

The table below summarizes the core problem each linear attention variant addresses:

| Mechanism / Architecture | State Transition $\mathbf{S}_t = \mathbf{T}_t \mathbf{S}_{t-1} + \Delta_t$ | Primary Problem Addressed | Forget Granularity |
| :--- | :--- | :--- | :--- |
| Naive Linear Attention | $\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | Breaks $O(T^2)$ complexity and linearly growing KV cache | None |
| GLA | $\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | Data-dependent decay to mitigate finite-state saturation | Channel-wise |
| DeltaNet | $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | Targeted error-correcting overwrites for in-context retrieval | No bulk forgetting |
| Gated DeltaNet (GDN) | $\alpha_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | Combines bulk clearing with targeted updates | Per-head scalar |
| General DPLR (e.g., RWKV-7) | $(\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | Maximizes diagonal-plus-low-rank transition expressiveness | Channel-wise |
| KDA (Kimi Linear) | $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | Cuts kernel overhead while keeping channel-wise decay and Delta semantics | Channel-wise |

In production large-scale models, purely linear layers still cannot replace lossless retrieval (a fixed-size matrix is inevitably lossy compression), so mainstream architectures converge on a **3:1 hybrid ratio** (75% linear layers + 25% full attention layers):

- **Qwen3-Next** pairs 3 Gated DeltaNet layers with 1 Gated Full Attention layer featuring a sigmoid output gate (linear layers use causal Conv1D and Q/K L2 normalization; full attention uses the output gate to suppress attention sinks and massive activations).
- **Kimi Linear** pairs 3 KDA layers with 1 NoPE (no positional encoding) MLA layer (KDA's decay supplies implicit positional bias). According to the Kimi Linear paper, under identical pretraining recipes, the KDA hybrid reaches 51.0 on short-context MMLU-Pro—above the 47.9 GDN hybrid baseline and 47.2 full-MLA baseline—while cutting KV cache size by up to 75% and boosting decoding throughput by up to $6\times$ over full attention at 1M context.

## 3. Why Scalar Gating Is Cheap and Why Channel-Wise Gating Plus General DPLR Is Expensive

To see exactly what overhead KDA eliminates, we need to trace **cumulative decay** inside a chunkwise derivation.

Consider a single chunk of length $C$ with local indices $r \in \{1, \dots, C\}$. Let the per-step channel-wise log-decay be $\mathbf{g}_r = \log \boldsymbol{\alpha}_r \in (-\infty, 0]^{d_k}$, and define the intra-chunk prefix cumulative log-decay:

$$
\boldsymbol{\gamma}_r = \sum_{m=1}^{r} \mathbf{g}_m \in (-\infty, 0]^{d_k}, \qquad \boldsymbol{\Gamma}_r = \operatorname{Diag}\!\left(\exp(\boldsymbol{\gamma}_r)\right)
$$

When information written at position $j$ propagates to a later intra-chunk position $r$ ($1 \le j \le r \le C$), it is multiplied by the relative cumulative decay across $(j, r]$:

$$
\boldsymbol{\Gamma}_{j \to r} = \prod_{m=j+1}^{r} \operatorname{Diag}(\boldsymbol{\alpha}_m) = \boldsymbol{\Gamma}_r \boldsymbol{\Gamma}_j^{-1} = \operatorname{Diag}\!\left(\exp(\boldsymbol{\gamma}_r - \boldsymbol{\gamma}_j)\right)
$$

This produces the general intra-chunk weighted inner-product matrix (decayed Gram matrix):

$$
A_{r, j}^{qk} = \mathbf{q}_r^\top \boldsymbol{\Gamma}_{j \to r} \mathbf{k}_j = \sum_{d=1}^{d_k} q_{r, d} \, \exp\!\left(\gamma_{r, d} - \gamma_{j, d}\right) k_{j, d}, \qquad r \ge j
$$

![Comparison of GDN scalar gating, general DPLR, and KDA Key-bound specialization across state transitions, intra-chunk Gram construction, and hardware compute characteristics](./assets/kda-gating-dplr-comparison.svg)

Comparing the three columns in the diagram above makes the GPU kernel divergence between scalar and channel-wise gating immediately clear:

### 3.1 Why Scalar Gating (GDN) Adds Almost Zero Cost

In GDN, $\gamma_r$ is a scalar independent of the channel index $d$. Thus $\exp(\gamma_r - \gamma_j)$ pulls straight outside the channel summation $\sum_{d=1}^{d_k}$:

$$
A_{r, j}^{qk} = \exp(\gamma_r - \gamma_j) \sum_{d=1}^{d_k} q_{r, d} k_{j, d} \implies \mathbf{A}^{qk} = \operatorname{Tril}\!\left(\mathbf{Q}\mathbf{K}^\top\right) \odot \mathbf{D}_{\text{scalar}}
$$

Here $\mathbf{Q}\mathbf{K}^\top$ is a standard BF16/FP16 Tensor Core GEMM. The outer element-wise mask $\mathbf{D}_{\text{scalar}}$ satisfies $\gamma_r - \gamma_j \le 0$, so every entry lies strictly in $(0, 1]$: there is no need to factor it into $e^{\gamma_r} \cdot e^{-\gamma_j}$ and zero risk of reciprocal overflow.

### 3.2 Two "Hardware Taxes" of Channel-Wise Gating Combined with General DPLR

Once decay becomes a channel-wise vector $\boldsymbol{\gamma}_r \in \mathbb{R}^{d_k}$, $\exp(\gamma_{r, d} - \gamma_{j, d})$ sits trapped inside the channel inner product $\sum_d$ and can no longer be pulled outside the matrix multiply. This triggers two simultaneous penalties:

1. **Numerical stability tax ($1/\Gamma$ overflow and secondary chunking)**: Splitting the exponential into $\exp(\gamma_{r,d}) \cdot \exp(-\gamma_{j,d})$ to run two element-wise scalings and one full-chunk GEMM fails numerically when cumulative log-decay grows strongly negative (for instance, $\gamma_{j, d} = -30$ across 64 steps makes the reciprocal factor $1/\Gamma_{j,d} = \exp(-\gamma_{j,d}) = e^{30} \approx 10^{13}$, overflowing half-precision formats).
   GLA solved this by staying in log-space for $\boldsymbol{\gamma}_r$ and introducing **secondary chunking**: splitting each $C = 64$ chunk into $4$ sub-blocks (tiles) of length $B_s = 16$:
   - **Off-diagonal sub-blocks ($r$ in sub-block $p$, $j$ in sub-block $q$, with $p > q$)**: Choose the last position $m$ of sub-block $q$ as an anchor. Because $r > m \ge j$ and every step has $\mathbf{g}_t \le \mathbf{0}$, both $\gamma_{r, d} - \gamma_{m, d} \le 0$ and $\gamma_{m, d} - \gamma_{j, d} \le 0$ hold unconditionally. Both exponentials lie in $(0, 1]$, safely rewriting the sub-block as a half-precision Tensor Core GEMM:
     $$
     \mathbf{A}_{(p, q)}^{qk} = \left(\mathbf{Q}_{(p)} \odot e^{\boldsymbol{\gamma}_{(p)} - \boldsymbol{\gamma}_m}\right)\left(\mathbf{K}_{(q)} \odot e^{\boldsymbol{\gamma}_m - \boldsymbol{\gamma}_{(q)}}\right)^\top
     $$
   - **Diagonal sub-blocks ($p = q$, where $r$ and $j$ share the same 16-token tile)**: No single anchor separates all $r \ge j$ pairs, so the kernel must compute $\exp(\gamma_{r, d} - \gamma_{j, d})$ directly in FP32 registers without half-precision Tensor Cores, dragging down throughput.
2. **Extra compute and I/O tax of general DPLR**: In a general diagonal-plus-low-rank recurrence (such as RWKV-7),
   $$
   \mathbf{S}_t = \left(\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top\right)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top
   $$
   the low-rank vectors $\mathbf{a}_t, \mathbf{b}_t$ and the key vector $\mathbf{k}_t$ are mutually independent. Rewriting the update as $\mathbf{S}_r = \operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1} + \mathbf{a}_r \mathbf{z}_r^\top + \mathbf{k}_r \mathbf{v}_r^\top$ (with $\mathbf{z}_r^\top = -\mathbf{b}_r^\top \mathbf{S}_{r-1}$) reveals **two independent rank-1 write streams**, $\mathbf{a}_j \mathbf{z}_j^\top$ and $\mathbf{k}_j \mathbf{v}_j^\top$, running inside every chunk.
   Unrolling the intra-chunk recurrence and output requires building **4 separate** decayed Gram matrices—$\mathbf{A}^{ba}$, $\mathbf{A}^{bk}$, $\mathbf{A}^{qa}$, and $\mathbf{A}^{qk}$ (4 rounds of secondary chunking)—plus 3 extra GEMMs and their associated HBM intermediate traffic across the right-hand side, inter-chunk state update, and output accumulation.

> [!IMPORTANT] The Core Trade-Off
> Channel-wise gating delivers finer-grained memory control, but naively chunking it in general DPLR form forces you to pay both hardware taxes at once: secondary chunking with FP32 diagonal tiles, and 4 decayed Grams plus 3 redundant GEMMs caused by dual rank-1 write streams.

## 4. KDA's Algebraic Simplification and WY / UT Chunkwise Parallel Derivation

KDA breaks through this bottleneck by pulling the independent low-rank degrees of freedom of general DPLR back inside the structural constraint of the classical Delta rule.

### 4.1 Binding Low-Rank Vectors to Keys: Eliminating 2 Secondary Chunking Passes and 3 GEMMs

Expand KDA's state transition matrix:

$$
\mathbf{T}_t = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\operatorname{Diag}(\boldsymbol{\alpha}_t) = \operatorname{Diag}(\boldsymbol{\alpha}_t) - (\beta_t \mathbf{k}_t)(\mathbf{k}_t \odot \boldsymbol{\alpha}_t)^\top
$$

Comparing this against general DPLR $\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top$, KDA imposes two binding constraints:

$$
\mathbf{a}_t = \beta_t \mathbf{k}_t, \qquad \mathbf{b}_t = \mathbf{k}_t \odot \boldsymbol{\alpha}_t
$$

This binding collapses the two separate intra-chunk rank-1 streams into a single stream. At local chunk step $r \in \{1, \dots, C\}$, define the **net write vector (pseudo-value)** $\mathbf{u}_r \in \mathbb{R}^{d_v}$:

$$
\mathbf{u}_r^\top := \beta_r \left(\mathbf{v}_r^\top - \mathbf{k}_r^\top \operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1}\right)
$$

KDA's intra-chunk recurrence then reduces to **pure diagonal-decay accumulation with a single rank-1 stream**:

$$
\mathbf{S}_r = \operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1} + \mathbf{k}_r \mathbf{u}_r^\top
$$

Unrolling from the chunk entry state $\mathbf{S}_{[c]} := \mathbf{S}_{(c-1)C}$ to step $r$ immediately gives:

$$
\mathbf{S}_r = \boldsymbol{\Gamma}_r \mathbf{S}_{[c]} + \sum_{j=1}^{r} \boldsymbol{\Gamma}_{j \to r} \mathbf{k}_j \mathbf{u}_j^\top
$$

Notice that $\mathbf{b}_r^\top \boldsymbol{\Gamma}_{j \to r-1} = \mathbf{k}_r^\top \operatorname{Diag}(\boldsymbol{\alpha}_r)\boldsymbol{\Gamma}_{j \to r-1} = \mathbf{k}_r^\top \boldsymbol{\Gamma}_{j \to r}$. Substituting $\mathbf{S}_{r-1}$ back into the definition of $\mathbf{u}_r^\top$ aligns every factor and triggers a cascade of cancellations:

1. **Secondary chunking passes cut in half (4 $\to$ 2)**: General DPLR's $\mathbf{A}^{ba}$ and $\mathbf{A}^{bk}$ collapse into a single matrix $\mathbf{A}^{kk}$, while $\mathbf{A}^{qa}$ and $\mathbf{A}^{qk}$ merge into a single matrix $\mathbf{A}^{qk}$. Both secondary chunking work and FP32 diagonal tile cost drop by half.
2. **3 GEMMs eliminated**:
   - When solving for net writes $\mathbf{U}$, $\mathbf{v}_r$ enters the right-hand side directly as $\beta_r \mathbf{v}_r$, removing the $\mathbf{A}^{bk}\mathbf{V}$ GEMM required in general DPLR.
   - In the inter-chunk state update, $\tilde{\mathbf{A}}^\top \mathbf{Z}_{[c]} + \tilde{\mathbf{K}}^\top \mathbf{V}$ merges into one GEMM, $\tilde{\mathbf{K}}^\top \mathbf{U}$.
   - In the intra-chunk output accumulation, $\mathbf{A}^{qa}\mathbf{Z}_{[c]} + \mathbf{A}^{qk}\mathbf{V}$ merges into one GEMM, $\mathbf{A}^{qk}\mathbf{U}$.
3. **Semantic alignment**: Decoupling $\mathbf{a}_t, \mathbf{b}_t, \mathbf{k}_t$ in general DPLR drifts away from the Delta rule's error-correction semantics; Key binding saves compute while preserving exact erase-then-write updates.

### 4.2 WY Representation, UT Transform, and the Three-Stage Chunkwise Pipeline

Substituting $\operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1} = \boldsymbol{\Gamma}_r \mathbf{S}_{[c]} + \sum_{j=1}^{r-1} \boldsymbol{\Gamma}_{j \to r}\mathbf{k}_j \mathbf{u}_j^\top$ into the definition of $\mathbf{u}_r^\top$ and rearranging terms yields a unit lower-triangular linear system for the intra-chunk net write matrix $\mathbf{U}_{[c]} = [\mathbf{u}_1, \dots, \mathbf{u}_C]^\top \in \mathbb{R}^{C \times d_v}$:

$$
\left(\mathbf{I} + \mathbf{M}_{[c]}\right)\mathbf{U}_{[c]} = \operatorname{Diag}(\boldsymbol{\beta}_{[c]})\mathbf{V}_{[c]} - \operatorname{Diag}(\boldsymbol{\beta}_{[c]})\left(\mathbf{K}_{[c]} \odot e^{\boldsymbol{\gamma}}\right)\mathbf{S}_{[c]}
$$

Here $\boldsymbol{\gamma} = [\boldsymbol{\gamma}_1, \dots, \boldsymbol{\gamma}_C]^\top \in \mathbb{R}^{C \times d_k}$ stacks the intra-chunk cumulative log-decay row-wise (below, $\boldsymbol{\gamma}_C - \boldsymbol{\gamma}$ denotes broadcasting the final row $\boldsymbol{\gamma}_C$ and subtracting $\boldsymbol{\gamma}$), and $\mathbf{M}_{[c]} \in \mathbb{R}^{C \times C}$ is strictly lower-triangular (zeros on and above the diagonal):

$$
\left(\mathbf{M}_{[c]}\right)_{r, j} = \begin{cases} \beta_r\,\mathbf{k}_r^\top \operatorname{Diag}\!\left(e^{\boldsymbol{\gamma}_r - \boldsymbol{\gamma}_j}\right)\mathbf{k}_j, & r > j \\ 0, & r \le j \end{cases}
$$

Using the **Compact WY Representation** from numerical linear algebra for products of Householder transformations, define the unit lower-triangular inverse $\mathbf{T}_{[c]} = (\mathbf{I} + \mathbf{M}_{[c]})^{-1} \in \mathbb{R}^{C \times C}$. This completely decouples terms that depend on the incoming chunk state $\mathbf{S}_{[c]}$ from terms that depend solely on local chunk inputs:

$$
\mathbf{U}_{[c]} = \underbrace{\mathbf{T}_{[c]}\operatorname{Diag}(\boldsymbol{\beta}_{[c]})\mathbf{V}_{[c]}}_{\tilde{\mathbf{U}}_{[c]}} - \underbrace{\mathbf{T}_{[c]}\operatorname{Diag}(\boldsymbol{\beta}_{[c]})\left(\mathbf{K}_{[c]} \odot e^{\boldsymbol{\gamma}}\right)}_{\mathbf{W}_{[c]}}\mathbf{S}_{[c]}
$$

One more kernel detail matters greatly: **using the UT Transform to cut non-matmul FLOPs**. Building $\mathbf{W}_{[c]}$ row-by-row via naive WY recurrence produces many fragmented element-wise scalings and memory ops (non-matmul FLOPs) that drag down GPU throughput. Following Joffrain et al.'s UT transform and Comba's parameterization, the identity

$$
\left(\mathbf{I} + \operatorname{StrictTril}\!\left(\operatorname{Diag}(\boldsymbol{\beta})\mathbf{A}^{kk}\right)\right)^{-1}\operatorname{Diag}(\boldsymbol{\beta}) = \left(\operatorname{Diag}(\boldsymbol{\beta})^{-1} + \operatorname{StrictTril}(\mathbf{A}^{kk})\right)^{-1}
$$

absorbs the scalar step sizes $\boldsymbol{\beta}$ directly into the triangular inversion. In production kernels (such as `fla/ops/kda`), to avoid numerical singularity when $\beta_r \to 0$ blows up $\beta_r^{-1}$, the kernel keeps the unit lower-triangular matrix $\mathbf{T}_{[c]} = (\mathbf{I} + \mathbf{M}_{[c]})^{-1}$ in on-chip SRAM via blocked forward substitution (`solve_tril`, merging $16 \times 16$ sub-blocks in parallel), and fuses the $\boldsymbol{\beta}$ and $e^{\boldsymbol{\gamma}}$ scalings straight into the matrix-multiply loads that form $\tilde{\mathbf{U}}_{[c]}$ and $\mathbf{W}_{[c]}$ (`recompute_w_u`), minimizing non-matmul overhead.

![Dataflow comparison between per-token sequential recurrence and KDA's three-stage chunkwise parallel pipeline](./assets/kda-chunkwise-dataflow.svg)

As shown above, the full KDA chunkwise forward pass breaks cleanly into three stages:

1. **Stage 1: Parallel intra-chunk WY / UT preparation (fully parallel across all $T/C$ chunks)**. For every chunk in parallel, compute prefix log-decay $\boldsymbol{\gamma}_r$, build $\mathbf{A}_{[c]}^{kk}$ via secondary chunking, invert via `solve_tril` to obtain $\mathbf{T}_{[c]}$, and produce local matrices $\tilde{\mathbf{U}}_{[c]} \in \mathbb{R}^{C \times d_v}$ and $\mathbf{W}_{[c]} \in \mathbb{R}^{C \times d_k}$. This stage has zero dependency on past state $\mathbf{S}_{[c]}$.
2. **Stage 2: Inter-chunk state recurrence (only $T/C$ sequential steps, 2 dense GEMMs per chunk)**. Step sequentially over chunk index $c = 1, \dots, T/C$:
   $$
   \mathbf{U}_{[c]} = \tilde{\mathbf{U}}_{[c]} - \mathbf{W}_{[c]}\mathbf{S}_{[c]}, \qquad \mathbf{S}_{[c+1]} = \boldsymbol{\Gamma}_C \mathbf{S}_{[c]} + \underbrace{\left(\mathbf{K}_{[c]} \odot e^{\boldsymbol{\gamma}_C - \boldsymbol{\gamma}}\right)^\top}_{\tilde{\mathbf{K}}_{[c]}^\top}\mathbf{U}_{[c]}
   $$
   Notice that the exponent $\boldsymbol{\gamma}_C - \boldsymbol{\gamma}_j \le \mathbf{0}$ is non-positive for every $j \in \{1, \dots, C\}$, ruling out $1/\Gamma$ overflow. At $C = 64$, sequential depth drops to $1/64$ of token-by-token recurrence while each step turns from a rank-1 outer product into dense $[C, d_k] \times [d_k, d_v]$ GEMMs.
3. **Stage 3: Parallel intra-chunk output (fully parallel across all chunks)**. Once every chunk has its entry state $\mathbf{S}_{[c]}$ and net writes $\mathbf{U}_{[c]}$, compute $\mathbf{A}_{[c]}^{qk}$ via secondary chunking and produce the full chunk output with two dense GEMMs:
   $$
   \mathbf{O}_{[c]} = \left(\mathbf{Q}_{[c]} \odot e^{\boldsymbol{\gamma}}\right)\mathbf{S}_{[c]} + \mathbf{A}_{[c]}^{qk}\mathbf{U}_{[c]}
   $$

### 4.3 FLOPs Crossover Point and Lower-Bound Optimization for Diagonal Tiles

Using the single-head forward FLOP count from the Kimi Linear paper (with $d_k = d_v = d_h$ and chunk length $C$):

$$
\operatorname{FLOP}_{\text{KDA}}(T;\, C, d_h) = 6 T d_h^2 + 3 T C d_h + T C^2, \qquad \operatorname{FLOP}_{\text{FullAttn}}(T;\, d_h) \approx 2 T^2 d_h
$$

The $6 T d_h^2$ term corresponds directly to the three $[C, d_h] \times [d_h, d_h]$ dense GEMMs per chunk across Stages 2 and 3 ($\mathbf{W}\mathbf{S}$, $\tilde{\mathbf{K}}^\top \mathbf{U}$, and $\tilde{\mathbf{Q}}\mathbf{S}$, each costing $2 C d_h^2$ FLOPs across $T/C$ chunks), while $T C^2$ accounts for solving the $C \times C$ lower-triangular system.

Plugging in standard head dimensions gives the exact FLOP crossover against causal full attention:
- For $d_h = 128, C = 64$: solving $2 T^2 \cdot 128 = T(6 \cdot 128^2 + 3 \cdot 64 \cdot 128 + 64^2)$ places the crossover at $T = 496$ tokens.
- For $d_h = 64, C = 64$: the crossover is $T = 320$ tokens.

Beyond a few hundred tokens, KDA's theoretical compute advantage over full attention grows linearly with sequence length; in wall-clock GPU execution, Key binding keeps KDA roughly $2\times$ faster than general DPLR kernels up to 64K context.

> [!TIP] Eliminating the FP32 Fallback on Diagonal Tiles
> As noted earlier, the $16 \times 16$ diagonal sub-blocks in secondary chunking typically fall back to FP32 element-wise reductions to prevent $1/\Gamma$ overflow. Follow-up engineering practice applies a clean numerical range constraint: by bounding the single-step log-decay from below via a scaled sigmoid (e.g., $g_{\min} = -5$), cumulative log-decay inside any 16-token sub-block stays strictly within $(-80, 0)$. Since $e^{80} \approx 5.5 \times 10^{34}$ remains safely below the BF16 overflow limit ($\approx 3.4 \times 10^{38}$), reciprocal scaling never overflows, allowing even diagonal tiles to stay on the BF16 Tensor Core dense GEMM path.

## 5. Minimal Verifiable PyTorch Reference and Kernel Code Mapping

The script below implements two mathematically equivalent versions of single-head KDA: `naive_recurrent_kda` (token-by-token reference) and `chunkwise_kda` (three-stage WY/UT pipeline with $B_s = 16$ anchor-based secondary chunking). Even under extreme negative log-decay ($g \sim -12$ per step, accumulating to $-600$ over 64 steps—where naive $1/\Gamma$ overflows to `inf` even in FP64), the chunkwise implementation matches the recurrent reference closely:

```python title="kda_chunkwise_ref.py"
import torch


def naive_recurrent_kda(
    q: torch.Tensor,      # [T, dk]
    k: torch.Tensor,      # [T, dk]
    v: torch.Tensor,      # [T, dv]
    g: torch.Tensor,      # [T, dk], per-channel log-decay (<= 0)
    beta: torch.Tensor,   # [T],     delta step size in (0, 1)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token KDA reference (FP32 accumulation): S_t = (I - beta_t k_t k_t^T) Diag(exp(g_t)) S_{t-1} + beta_t k_t v_t^T."""
    q_f, k_f, v_f = q.float(), k.float(), v.float()
    g_f, b_f = g.float(), beta.float()
    T, dk = k_f.shape
    dv = v_f.shape[-1]

    state = torch.zeros((dk, dv), dtype=torch.float32, device=q.device)
    out = torch.empty((T, dv), dtype=torch.float32, device=q.device)

    for t in range(T):
        alpha_t = torch.exp(g_f[t])                           # [dk]
        decayed = alpha_t[:, None] * state                    # Diag(alpha_t) S_{t-1}
        pred = k_f[t] @ decayed                               # S_{t-1}^T Diag(alpha_t) k_t, [dv]
        state = decayed + b_f[t] * torch.outer(k_f[t], v_f[t] - pred)
        out[t] = q_f[t] @ state                               # o_t = S_t^T q_t

    return out, state


def _decayed_gram_secondary(
    x: torch.Tensor,          # [C, dk]
    y: torch.Tensor,          # [C, dk]
    gamma: torch.Tensor,      # [C, dk], intra-chunk cumsum of g (<= 0)
    sub_size: int = 16,
    strict_lower: bool = False,
) -> torch.Tensor:
    """Build decayed Gram matrix via secondary chunking: A[r, j] = sum_d x[r, d] exp(gamma[r, d] - gamma[j, d]) y[j, d]."""
    C = x.shape[0]
    if C % sub_size != 0:
        raise ValueError(f"chunk_size ({C}) must be divisible by sub_size ({sub_size}).")

    gram = torch.zeros((C, C), dtype=torch.float32, device=x.device)
    n_sub = C // sub_size
    tri_offset = -1 if strict_lower else 0
    diag_mask = torch.tril(
        torch.ones((sub_size, sub_size), dtype=torch.bool, device=x.device),
        diagonal=tri_offset,
    )

    for p in range(n_sub):
        r0, r1 = p * sub_size, (p + 1) * sub_size
        # 1. Off-diagonal sub-blocks (q < p): anchor at end of sub-block q so both exponents <= 0 (safe GEMM)
        for q_idx in range(p):
            c0, c1 = q_idx * sub_size, (q_idx + 1) * sub_size
            g_anchor = gamma[c1 - 1]                          # [dk]
            x_scaled = x[r0:r1] * torch.exp(gamma[r0:r1] - g_anchor[None, :])
            y_scaled = y[c0:c1] * torch.exp(g_anchor[None, :] - gamma[c0:c1])
            gram[r0:r1, c0:c1] = x_scaled @ y_scaled.T

        # 2. Diagonal sub-block (p == q): evaluate safe difference exp(gamma[r] - gamma[j]) directly to avoid 1/Gamma overflow
        g_sub = gamma[r0:r1]                                  # [sub_size, dk]
        diff = g_sub[:, None, :] - g_sub[None, :, :]          # [sub_size, sub_size, dk]
        safe_diff = torch.where(diag_mask[:, :, None], diff, torch.full_like(diff, -1e9))
        decay = torch.where(diag_mask[:, :, None], torch.exp(safe_diff), torch.zeros_like(diff))
        gram[r0:r1, r0:r1] = torch.einsum("rd,rjd,jd->rj", x[r0:r1], decay, y[r0:r1])

    return gram


def chunkwise_kda(
    q: torch.Tensor,          # [T, dk]
    k: torch.Tensor,          # [T, dk]
    v: torch.Tensor,          # [T, dv]
    g: torch.Tensor,          # [T, dk], per-channel log-decay (<= 0)
    beta: torch.Tensor,       # [T],     delta step size in (0, 1)
    chunk_size: int = 64,
    sub_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Three-stage chunkwise WY/UT parallel KDA (T must be divisible by chunk_size; production kernels zero-pad the tail)."""
    q_f, k_f, v_f = q.float(), k.float(), v.float()
    g_f, b_f = g.float(), beta.float()
    T, dk = k_f.shape
    dv = v_f.shape[-1]
    if T % chunk_size != 0:
        raise ValueError(f"Sequence length T ({T}) must be divisible by chunk_size ({chunk_size}).")

    n_chunks = T // chunk_size
    eye_c = torch.eye(chunk_size, dtype=torch.float32, device=q.device)

    # Stage 1 (parallel across all n_chunks in Triton): build WY/UT factors and decayed Grams
    u_tildes, w_mats, a_qks, gammas = [], [], [], []
    for c in range(n_chunks):
        s0, s1 = c * chunk_size, (c + 1) * chunk_size
        q_c, k_c, v_c = q_f[s0:s1], k_f[s0:s1], v_f[s0:s1]
        g_c, b_c = g_f[s0:s1], b_f[s0:s1]
        gamma = torch.cumsum(g_c, dim=0)                      # [C, dk], always <= 0

        a_kk = _decayed_gram_secondary(k_c, k_c, gamma, sub_size=sub_size, strict_lower=True)
        a_qk = _decayed_gram_secondary(q_c, k_c, gamma, sub_size=sub_size, strict_lower=False)

        # Unit lower-triangular inverse T = (I + StrictTril(Diag(beta) A_kk))^{-1}, numerically safe as beta -> 0
        tri_sys = eye_c + b_c[:, None] * a_kk
        t_inv = torch.linalg.solve_triangular(tri_sys, eye_c, upper=False, unitriangular=True)

        u_tilde = t_inv @ (b_c[:, None] * v_c)                # [C, dv]
        w_mat = t_inv @ ((b_c[:, None] * k_c) * torch.exp(gamma))  # [C, dk]

        u_tildes.append(u_tilde)
        w_mats.append(w_mat)
        a_qks.append(a_qk)
        gammas.append(gamma)

    # Stage 2 (sequential only along n_chunks = T / C): inter-chunk state propagation
    state = torch.zeros((dk, dv), dtype=torch.float32, device=q.device)
    chunk_states, u_nets = [], []
    for c in range(n_chunks):
        s0, s1 = c * chunk_size, (c + 1) * chunk_size
        k_c = k_f[s0:s1]
        gamma = gammas[c]
        gamma_end = gamma[-1]                                 # [dk]

        chunk_states.append(state)
        u_c = u_tildes[c] - w_mats[c] @ state                 # GEMM 1: [C, dk] @ [dk, dv]
        u_nets.append(u_c)

        k_decay_end = k_c * torch.exp(gamma_end[None, :] - gamma)  # exponents always <= 0, no overflow
        state = torch.exp(gamma_end)[:, None] * state + k_decay_end.T @ u_c  # GEMM 2

    # Stage 3 (parallel across all n_chunks in Triton): intra-chunk parallel output GEMMs
    outputs = []
    for c in range(n_chunks):
        s0, s1 = c * chunk_size, (c + 1) * chunk_size
        q_c = q_f[s0:s1]
        o_c = (q_c * torch.exp(gammas[c])) @ chunk_states[c] + a_qks[c] @ u_nets[c]
        outputs.append(o_c)

    return torch.cat(outputs, dim=0), state


if __name__ == "__main__":
    torch.manual_seed(0)
    T, dk, dv = 128, 32, 24
    q = torch.randn(T, dk) * 0.5
    k = torch.nn.functional.normalize(torch.randn(T, dk), dim=-1)
    v = torch.randn(T, dv) * 0.5
    g = -torch.abs(torch.randn(T, dk)) * 12.0  # extreme negative decay stress test
    beta = torch.sigmoid(torch.randn(T))

    o_ref, s_ref = naive_recurrent_kda(q, k, v, g, beta)
    o_chk, s_chk = chunkwise_kda(q, k, v, g, beta, chunk_size=64, sub_size=16)
    assert torch.allclose(o_ref, o_chk, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_ref, s_chk, atol=1e-4, rtol=1e-4)
```

If you want to map this derivation onto production Triton kernels, the `fla/ops/kda/` directory in `fla-org/flash-linear-attention` mirrors the modules above one-to-one:

- `fla/ops/kda/naive.py`: per-token recurrent reference (`naive_recurrent_kda`), used in unit tests to verify Triton kernel accuracy;
- `fla/ops/kda/wy_fast.py`: fast WY / UT recomputation kernels (e.g., `recompute_w_u_fwd`) that fuse $\boldsymbol{\beta}$ and log-decay scaling into matrix loads;
- `fla/ops/kda/chunk.py`: full forward and backward chunkwise Triton orchestration wiring secondary-chunked decayed Grams, blocked triangular inversion (`solve_tril`), inter-chunk state updates, and intra-chunk output GEMMs.

Returning to the opening question: KDA's kernel speed does not come from channel-wise gating itself—it comes from **trading unconstrained low-rank vectors for Key binding, which buys back the two secondary chunking passes and three redundant GEMMs that channel-wise gating would otherwise owe**. Seen from that angle, reading the kernel code of GLA, GDN, RWKV-7, and KDA reveals that they are all negotiating the same Roofline trade-off between state expressiveness and matrixization efficiency.

## References

1. Kimi Team, Yu Zhang, et al. **[Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)**. arXiv:2510.26692, 2025. — Introduces KDA channel-wise gated Delta rule, Key-bound specialized DPLR chunkwise parallel algorithm, FLOPs analysis, and the 3:1 KDA+MLA hybrid architecture.
2. Songlin Yang, Jan Kautz, Ali Hatamizadeh. **[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)**. ICLR 2025 / arXiv:2412.06464, 2024. — Proposes Gated DeltaNet (GDN) combining scalar forget gating with the Delta rule, together with a hardware-efficient chunkwise training algorithm.
3. Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. **[Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484)**. NeurIPS 2024 / arXiv:2406.06484, 2024. — Applies generalized Householder transformations and the WY representation to remove HBM I/O bottlenecks in sequence-parallel DeltaNet training.
4. Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. **[Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/abs/2312.06635)**. ICML 2024 / arXiv:2312.06635, 2024. — Introduces channel-wise data-dependent gating (GLA) and secondary chunking to prevent reciprocal cumulative-decay overflow.
5. Bo Peng, Ruichong Zhang, Daniel Goldstein, et al. **[RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456)**. arXiv:2503.14456, 2025. — Formulates general diagonal-plus-low-rank (DPLR) state evolution with independent low-rank vectors, serving as the general DPLR baseline in this post.
6. Jiaxi Hu, Yongqi Pan, Jusen Du, et al. **[Comba: Improving Bilinear RNNs with Closed-loop Control](https://arxiv.org/abs/2506.02475)**. arXiv:2506.02475, 2025. — Examines closed-loop control for bilinear RNNs and hardware-oriented triangular parameterization informing KDA's WY/UT simplification.
7. Thierry Joffrain, Tze Meng Low, Enrique S. Quintana-Ortí, Robert A. van de Geijn, Field G. Van Zee. **[Accumulating Householder Transformations, Revisited](https://dl.acm.org/doi/10.1145/1141885.1141886)**. ACM Transactions on Mathematical Software (TOMS), 32(2):169–179, 2006. — Introduces the UT transform ($\mathbf{I} - \mathbf{U}\mathbf{T}^{-1}\mathbf{U}^\top$) for efficiently aggregating sequential rank-1 Householder transformations into blocked matrix multiplications.
8. Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. **[Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)**. ICML 2020 / arXiv:2006.16236, 2020. — Establishes the equivalence between linear attention and fixed-state RNN recurrences.
9. Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. **[Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174)**. ICML 2021 / arXiv:2102.11174, 2021. — Analyzes finite-memory interference in linear attention through Fast Weight Programmers and introduces Delta error-correcting updates.
10. Songlin Yang, Yu Zhang, et al. **[Flash Linear Attention (`fla-org/flash-linear-attention`)](https://github.com/fla-org/flash-linear-attention)**. GitHub Repository. — Houses the official KDA reference implementation and Triton kernels (`fla/ops/kda/naive.py`, `wy_fast.py`, `chunk.py`).
