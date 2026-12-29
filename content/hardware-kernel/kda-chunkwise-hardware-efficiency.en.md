---
title: "Hardware-Efficient Kimi Delta Attention (KDA) with Channel-Wise Gating and Chunkwise Kernels"
subtitle: "Numerical and compute costs of channel-wise decay, Key-bound algebraic simplification, and WY / UT chunkwise matrixization"
keywords: ["KDA", "Linear Attention", "Gated DeltaNet", "Chunkwise Parallelism", "Tensor Core"]
summary: "Kimi Delta Attention (KDA) replaces scalar forget gates with channel-wise diagonal gating, which is harder to parallelize than Gated DeltaNet on its own. This article traces linear attention from additive memory to the gated Delta rule, derives the numerical and compute limits of channel-wise decay, and explains how KDA uses Key binding and WY/UT transforms to keep computation on Tensor Core GEMMs."
sourceUpdated: "2026-12-29"
---

Engineering discussions often repeat a misconception: "Kimi Delta Attention (KDA) is more hardware-friendly than Gated DeltaNet (GDN)." In fact, the opposite holds. KDA refines the forget gate from one scalar per attention head into a channel-wise diagonal matrix $\operatorname{Diag}(\boldsymbol{\alpha}_t)$. That form is harder to parallelize in chunks than scalar gating and more prone to numerical overflow.

KDA's kernel gain does not come from cheap channel-wise gating. Instead, KDA applies algebraic constraints that bind every low-rank vector in a general Diagonal-Plus-Low-Rank (DPLR) transition matrix to the current Key. Those constraints remove two secondary chunking passes and three matrix multiplications from the chunkwise algorithm. Up to 64K context, KDA reaches roughly $2\times$ the throughput of general DPLR kernels and approaches scalar-gated GDN.

To keep transpose conventions consistent across papers, this article follows Kimi Linear and `flash-linear-attention` (`fla/ops/kda`). Consider one head with sequence length $T$, key/query dimension $d_k$, and value dimension $d_v$ (often $d_k = d_v = d_h$). At step $t$, input column vectors are $\mathbf{q}_t, \mathbf{k}_t \in \mathbb{R}^{d_k}$ and $\mathbf{v}_t \in \mathbb{R}^{d_v}$. The state matrix is $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ ($\mathbf{S}_0 = \mathbf{0}$), and the readout is $\mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t \in \mathbb{R}^{d_v}$.

## 1. The Hardware Bottleneck of Linear Attention: Why Per-Token Recurrence Starves GPUs

Standard Softmax Attention incurs two rigid costs at long context lengths. Training and prefill compute all pairwise similarities with $O(T^2)$ complexity. Autoregressive decode must store and stream a linearly growing KV cache at every token, so 1M-context decoding becomes memory-bandwidth-bound.

Linear attention removes Softmax and reorders matrix multiplication by associativity to eliminate quadratic complexity. For a causal sequence:

$$
\mathbf{o}_t = \sum_{j=1}^{t} (\mathbf{q}_t^\top \mathbf{k}_j)\,\mathbf{v}_j = \left(\sum_{j=1}^{t} \mathbf{k}_j \mathbf{v}_j^\top\right)^{\!\top} \mathbf{q}_t = \mathbf{S}_t^\top \mathbf{q}_t
$$

The state matrix $\mathbf{S}_t = \sum_{j=1}^{t} \mathbf{k}_j \mathbf{v}_j^\top \in \mathbb{R}^{d_k \times d_v}$ has fixed size independent of $T$ and updates incrementally like an RNN:

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top
$$

Asymptotically, training and prefill drop to $O(T)$ and per-step decode memory drops to $O(1)$. Yet running this recurrence token by token on a GPU gives poor hardware utilization because of two compounding bottlenecks.

First, the sequence axis has a strict sequential dependency. Step $t$ must wait for $\mathbf{S}_{t-1}$ to finish updating, blocking parallel unrolling across tokens.

Second, arithmetic intensity is extremely low. Each step runs one rank-1 outer product (roughly $2 d_k d_v$ FLOPs) while reading and writing the full state $\mathbf{S} \in \mathbb{R}^{d_k \times d_v}$ (roughly $4 d_k d_v$ bytes in BF16). That yields about $0.5\text{ FLOP/Byte}$, far below the multi-hundred FLOP/Byte Roofline ridge point of modern GPU Tensor Cores. Memory bandwidth stalls the kernel while Tensor Cores sit idle.

Practical linear attention kernels therefore use **chunkwise parallelism**. The kernel splits a sequence of length $T$ into chunks of fixed length $C$ (typically $C = 64$). Inside each chunk, it unrolls the recurrence into dense GEMMs on Tensor Cores and passes state matrices $\mathbf{S}_{[c]}$ sequentially only across the $T/C$ chunk boundaries.

GDN, general DPLR, and KDA all share this chunkwise framework. Their kernel efficiency diverges in **how intra-chunk parallelization handles the state decay term**.

## 2. Evolution of Memory Management: From Naive Accumulation to GDN and KDA

Early naive linear attention trailed Softmax Attention on language modeling because of **finite-capacity interference**. With fixed degrees of freedom in $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$, summing outer products $\mathbf{k}_t \mathbf{v}_t^\top$ causes key-value pairs to collide and degrades retrieval. Subsequent designs addressed this limit along two complementary axes.

### 2.1 Complementarity of Forget Gating and the Delta Rule

#### Axis 1: Forget Gating (Decay)

Forget gating adds data-dependent decay coefficients so the model clears stale information before the state saturates. RetNet uses fixed scalar decay, Mamba-2 uses data-dependent scalar decay $\alpha_t \in (0, 1)$, and GLA (Gated Linear Attention) uses channel-wise diagonal decay $\operatorname{Diag}(\boldsymbol{\alpha}_t)$:

$$
\mathbf{S}_t = \operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top, \qquad \boldsymbol{\alpha}_t \in (0, 1)^{d_k}
$$

#### Axis 2: The Delta Rule

Decay alone cannot overwrite one key's value without attenuating unrelated memories. Drawing on Fast Weight Programmers and the classical Delta rule, DeltaNet queries the prior state with $\mathbf{k}_t$ to get $\mathbf{S}_{t-1}^\top \mathbf{k}_t$. It then writes only the residual $\mathbf{v}_t - \mathbf{S}_{t-1}^\top \mathbf{k}_t$ scaled by step size $\beta_t \in (0, 1)$:

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \left(\mathbf{v}_t - \mathbf{S}_{t-1}^\top \mathbf{k}_t\right)^\top = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
$$

Here $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ is a generalized Householder transformation. It erases the old component along $\mathbf{k}_t$ before writing the new value.

These two mechanisms complement each other. Forget gating clears stale history quickly, while the Delta rule edits individual associations precisely. Combining them yields **Gated DeltaNet (GDN)** (Yang et al., ICLR 2025):

$$
\mathbf{S}_t = \alpha_t \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
$$

In GDN, $\alpha_t \in (0, 1)$ is a scalar forget gate shared across each attention head. The update equals online gradient descent with weight decay on the memory matrix.

### 2.2 KDA Refinement and the 3:1 Hybrid Layer Ratio

GDN has coarse forgetting granularity. Because one scalar $\alpha_t$ scales the whole head, lowering $\alpha_t$ to erase one stale feature attenuates every channel in that head equally.

**KDA (Kimi Delta Attention)**, introduced in Kimi Linear, refines scalar $\alpha_t$ into a channel-wise diagonal matrix $\operatorname{Diag}(\boldsymbol{\alpha}_t)$ ($\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$):

$$
\mathbf{S}_t = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
$$

The multiplication order is non-commutative because $\operatorname{Diag}(\boldsymbol{\alpha}_t)$ and $\mathbf{k}_t \mathbf{k}_t^\top$ do not commute. KDA explicitly applies **channel-wise decay first ($\tilde{\mathbf{S}}_{t-1} = \operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1}$), then runs a Delta error-correcting write**: $\mathbf{S}_t = \tilde{\mathbf{S}}_{t-1} + \beta_t \mathbf{k}_t (\mathbf{v}_t - \tilde{\mathbf{S}}_{t-1}^\top \mathbf{k}_t)^\top$.

The table below compares the main problem addressed and forget granularity across linear attention variants:

| Mechanism / Architecture | State Transition $\mathbf{S}_t = \mathbf{T}_t \mathbf{S}_{t-1} + \Delta_t$ | Primary Problem Addressed | Forget Granularity |
| :--- | :--- | :--- | :--- |
| Naive Linear Attention | $\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | Breaks $O(T^2)$ complexity and linearly growing KV cache | None |
| GLA | $\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | Data-dependent decay to mitigate finite-state saturation | Channel-wise |
| DeltaNet | $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | Targeted error-correcting overwrites for in-context retrieval | No bulk forgetting |
| Gated DeltaNet (GDN) | $\alpha_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | Combines bulk clearing with targeted updates | Per-head scalar |
| General DPLR (e.g., RWKV-7) | $(\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | Maximizes diagonal-plus-low-rank transition expressiveness | Channel-wise |
| KDA (Kimi Linear) | $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | Cuts kernel overhead while keeping channel-wise decay and Delta semantics | Channel-wise |

In large models, a fixed-size state matrix remains lossy compression, so linear layers alone cannot replace exact retrieval. Several open-weight models therefore adopt a **3:1 hybrid ratio** (75% linear layers and 25% full attention layers).

Qwen3-Next pairs 3 Gated DeltaNet layers with 1 Gated Full Attention layer that includes a sigmoid output gate. The linear layers use causal Conv1D and Q/K L2 normalization, while the full-attention output gate suppresses attention sinks and massive activations.

Kimi Linear pairs 3 KDA layers with 1 NoPE (no positional encoding) MLA layer, using KDA decay for implicit positional bias. Under identical pretraining recipes in the Kimi Linear paper, the KDA hybrid reaches 51.0 on short-context MMLU-Pro. That score exceeds the 47.9 GDN hybrid and 47.2 full-MLA baselines. At 1M context, it cuts KV cache size by up to 75% and boosts decoding throughput by up to $6\times$ over full attention.

## 3. Why Scalar Gating Is Cheap and Why Channel-Wise Gating Plus General DPLR Is Expensive

To identify the overhead KDA removes, we trace **cumulative decay** through a chunkwise derivation.

Consider one chunk of length $C$ with local indices $r \in \{1, \dots, C\}$. Let the per-step channel-wise log-decay be $\mathbf{g}_r = \log \boldsymbol{\alpha}_r \in (-\infty, 0]^{d_k}$, and define the intra-chunk prefix cumulative log-decay:

$$
\boldsymbol{\gamma}_r = \sum_{m=1}^{r} \mathbf{g}_m \in (-\infty, 0]^{d_k}, \qquad \boldsymbol{\Gamma}_r = \operatorname{Diag}\!\left(\exp(\boldsymbol{\gamma}_r)\right)
$$

When a write at position $j$ propagates to a later intra-chunk position $r$ ($1 \le j \le r \le C$), it picks up the relative cumulative decay over $(j, r]$:

$$
\boldsymbol{\Gamma}_{j \to r} = \prod_{m=j+1}^{r} \operatorname{Diag}(\boldsymbol{\alpha}_m) = \boldsymbol{\Gamma}_r \boldsymbol{\Gamma}_j^{-1} = \operatorname{Diag}\!\left(\exp(\boldsymbol{\gamma}_r - \boldsymbol{\gamma}_j)\right)
$$

This yields the general intra-chunk weighted inner-product matrix (decayed Gram matrix):

$$
A_{r, j}^{qk} = \mathbf{q}_r^\top \boldsymbol{\Gamma}_{j \to r} \mathbf{k}_j = \sum_{d=1}^{d_k} q_{r, d} \, \exp\!\left(\gamma_{r, d} - \gamma_{j, d}\right) k_{j, d}, \qquad r \ge j
$$

![Comparison of GDN scalar gating, general DPLR, and KDA Key-bound specialization across state transitions, intra-chunk Gram construction, and hardware compute characteristics](./assets/kda-gating-dplr-comparison.svg)

Comparing the three columns above shows why scalar gating and channel-wise gating diverge on GPUs.

### 3.1 Why Scalar Gating (GDN) Adds Almost Zero Cost

In GDN, $\gamma_r$ is a scalar independent of channel index $d$. Thus $\exp(\gamma_r - \gamma_j)$ factors directly outside the channel sum $\sum_{d=1}^{d_k}$:

$$
A_{r, j}^{qk} = \exp(\gamma_r - \gamma_j) \sum_{d=1}^{d_k} q_{r, d} k_{j, d} \implies \mathbf{A}^{qk} = \operatorname{Tril}\!\left(\mathbf{Q}\mathbf{K}^\top\right) \odot \mathbf{D}_{\text{scalar}}
$$

Here $\mathbf{Q}\mathbf{K}^\top$ runs as a standard BF16/FP16 Tensor Core GEMM. Every entry of $\mathbf{D}_{\text{scalar}}$ satisfies $\gamma_r - \gamma_j \le 0$ and stays inside $(0, 1]$. The kernel never factors $e^{\gamma_r} \cdot e^{-\gamma_j}$, eliminating reciprocal overflow risk.

### 3.2 Two Hardware Costs of Channel-Wise Gating With General DPLR

Once decay becomes a channel-wise vector $\boldsymbol{\gamma}_r \in \mathbb{R}^{d_k}$, $\exp(\gamma_{r, d} - \gamma_{j, d})$ stays inside the channel dot product $\sum_d$ and cannot move outside the GEMM. This creates two hardware costs.

#### Numerical Stability Cost: 1/Γ Overflow and Secondary Chunking

Splitting the exponential into $\exp(\gamma_{r,d}) \cdot \exp(-\gamma_{j,d})$ to run two element-wise scalings plus one full-chunk GEMM fails numerically. When cumulative log-decay grows strongly negative (for instance, $\gamma_{j, d} = -30$ over 64 steps), the reciprocal $1/\Gamma_{j,d} = \exp(-\gamma_{j,d}) = e^{30} \approx 10^{13}$ overflows half-precision formats.

GLA solved this by staying in log-space for $\boldsymbol{\gamma}_r$ and adding **secondary chunking**. It partitions each $C = 64$ chunk into $4$ sub-blocks (tiles) of length $B_s = 16$.

For off-diagonal sub-blocks ($r$ in sub-block $p$, $j$ in sub-block $q$, with $p > q$), the kernel anchors at the last position $m$ of sub-block $q$. Because $r > m \ge j$ and every $\mathbf{g}_t \le \mathbf{0}$, both $\gamma_{r, d} - \gamma_{m, d} \le 0$ and $\gamma_{m, d} - \gamma_{j, d} \le 0$ hold. Both exponentials stay in $(0, 1]$, allowing a safe half-precision Tensor Core GEMM:

$$
\mathbf{A}_{(p, q)}^{qk} = \left(\mathbf{Q}_{(p)} \odot e^{\boldsymbol{\gamma}_{(p)} - \boldsymbol{\gamma}_m}\right)\left(\mathbf{K}_{(q)} \odot e^{\boldsymbol{\gamma}_m - \boldsymbol{\gamma}_{(q)}}\right)^\top
$$

For diagonal sub-blocks ($p = q$, where $r$ and $j$ share one 16-token tile), no single anchor separates all $r \ge j$ pairs. The kernel must evaluate $\exp(\gamma_{r, d} - \gamma_{j, d})$ directly in FP32 registers without half-precision Tensor Cores, lowering throughput.

#### Extra Compute and I/O Cost in General DPLR

In a general diagonal-plus-low-rank recurrence (such as RWKV-7):

$$
\mathbf{S}_t = \left(\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top\right)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top
$$

The low-rank vectors $\mathbf{a}_t, \mathbf{b}_t$ and the key $\mathbf{k}_t$ are mutually independent. Rewriting the update as $\mathbf{S}_r = \operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1} + \mathbf{a}_r \mathbf{z}_r^\top + \mathbf{k}_r \mathbf{v}_r^\top$ (with $\mathbf{z}_r^\top = -\mathbf{b}_r^\top \mathbf{S}_{r-1}$) produces **two independent rank-1 write streams**, $\mathbf{a}_j \mathbf{z}_j^\top$ and $\mathbf{k}_j \mathbf{v}_j^\top$, inside each chunk.

Unrolling the intra-chunk recurrence and output requires **4 separate** decayed Gram matrices: $\mathbf{A}^{ba}$, $\mathbf{A}^{bk}$, $\mathbf{A}^{qa}$, and $\mathbf{A}^{qk}$ (4 rounds of secondary chunking). It also adds 3 extra GEMMs and their HBM intermediate traffic across the right-hand side, inter-chunk state update, and output sum.

> [!IMPORTANT] The Core Trade-Off
> Channel-wise gating improves memory control. However, chunking it in general DPLR form incurs two hardware costs at once. It requires secondary chunking with FP32 diagonal tiles, plus 4 decayed Grams and 3 redundant GEMMs from dual rank-1 streams.

## 4. KDA's Algebraic Simplification and WY / UT Chunkwise Parallel Derivation

KDA reduces this cost by restricting the independent low-rank vectors of general DPLR back to the structure of the classical Delta rule.

### 4.1 Binding Low-Rank Vectors to Keys: Eliminating 2 Secondary Chunking Passes and 3 GEMMs

Expand KDA's state transition matrix:

$$
\mathbf{T}_t = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right)\operatorname{Diag}(\boldsymbol{\alpha}_t) = \operatorname{Diag}(\boldsymbol{\alpha}_t) - (\beta_t \mathbf{k}_t)(\mathbf{k}_t \odot \boldsymbol{\alpha}_t)^\top
$$

Compared with general DPLR $\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top$, KDA imposes two binding constraints:

$$
\mathbf{a}_t = \beta_t \mathbf{k}_t, \qquad \mathbf{b}_t = \mathbf{k}_t \odot \boldsymbol{\alpha}_t
$$

This binding merges the two intra-chunk rank-1 streams into one. At local chunk step $r \in \{1, \dots, C\}$, define the **net write vector (pseudo-value)** $\mathbf{u}_r \in \mathbb{R}^{d_v}$:

$$
\mathbf{u}_r^\top := \beta_r \left(\mathbf{v}_r^\top - \mathbf{k}_r^\top \operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1}\right)
$$

KDA's intra-chunk recurrence then becomes **pure diagonal-decay accumulation with one rank-1 stream**:

$$
\mathbf{S}_r = \operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1} + \mathbf{k}_r \mathbf{u}_r^\top
$$

Unrolling from the chunk entry state $\mathbf{S}_{[c]} := \mathbf{S}_{(c-1)C}$ to step $r$ gives:

$$
\mathbf{S}_r = \boldsymbol{\Gamma}_r \mathbf{S}_{[c]} + \sum_{j=1}^{r} \boldsymbol{\Gamma}_{j \to r} \mathbf{k}_j \mathbf{u}_j^\top
$$

Because $\mathbf{b}_r^\top \boldsymbol{\Gamma}_{j \to r-1} = \mathbf{k}_r^\top \operatorname{Diag}(\boldsymbol{\alpha}_r)\boldsymbol{\Gamma}_{j \to r-1} = \mathbf{k}_r^\top \boldsymbol{\Gamma}_{j \to r}$, substituting $\mathbf{S}_{r-1}$ back into $\mathbf{u}_r^\top$ produces three direct simplifications.

First, secondary chunking passes drop from 4 to 2. General DPLR's $\mathbf{A}^{ba}$ and $\mathbf{A}^{bk}$ collapse into one matrix $\mathbf{A}^{kk}$, while $\mathbf{A}^{qa}$ and $\mathbf{A}^{qk}$ merge into $\mathbf{A}^{qk}$. Both secondary chunking work and FP32 diagonal tile cost drop by half.

Second, the algorithm removes 3 GEMMs:

- Solving for net writes $\mathbf{U}$ places $\beta_r \mathbf{v}_r$ directly on the right-hand side, removing the $\mathbf{A}^{bk}\mathbf{V}$ GEMM.
- The inter-chunk state update merges $\tilde{\mathbf{A}}^\top \mathbf{Z}_{[c]} + \tilde{\mathbf{K}}^\top \mathbf{V}$ into one GEMM, $\tilde{\mathbf{K}}^\top \mathbf{U}$.
- The intra-chunk output sum merges $\mathbf{A}^{qa}\mathbf{Z}_{[c]} + \mathbf{A}^{qk}\mathbf{V}$ into one GEMM, $\mathbf{A}^{qk}\mathbf{U}$.

Third, Delta-rule semantics stay intact. Decoupling $\mathbf{a}_t, \mathbf{b}_t, \mathbf{k}_t$ in general DPLR drifts away from error-correcting writes. Key binding cuts compute while keeping exact erase-then-write updates.

### 4.2 WY Representation, UT Transform, and the Three-Stage Chunkwise Pipeline

Substitute $\operatorname{Diag}(\boldsymbol{\alpha}_r)\mathbf{S}_{r-1} = \boldsymbol{\Gamma}_r \mathbf{S}_{[c]} + \sum_{j=1}^{r-1} \boldsymbol{\Gamma}_{j \to r}\mathbf{k}_j \mathbf{u}_j^\top$ into $\mathbf{u}_r^\top$ and rearrange terms. This gives a unit lower-triangular linear system for the net write matrix $\mathbf{U}_{[c]} = [\mathbf{u}_1, \dots, \mathbf{u}_C]^\top \in \mathbb{R}^{C \times d_v}$:

$$
\left(\mathbf{I} + \mathbf{M}_{[c]}\right)\mathbf{U}_{[c]} = \operatorname{Diag}(\boldsymbol{\beta}_{[c]})\mathbf{V}_{[c]} - \operatorname{Diag}(\boldsymbol{\beta}_{[c]})\left(\mathbf{K}_{[c]} \odot e^{\boldsymbol{\gamma}}\right)\mathbf{S}_{[c]}
$$

Here $\boldsymbol{\gamma} = [\boldsymbol{\gamma}_1, \dots, \boldsymbol{\gamma}_C]^\top \in \mathbb{R}^{C \times d_k}$ stacks intra-chunk cumulative log-decay row by row (below, $\boldsymbol{\gamma}_C - \boldsymbol{\gamma}$ broadcasts the final row $\boldsymbol{\gamma}_C$ and subtracts $\boldsymbol{\gamma}$). Matrix $\mathbf{M}_{[c]} \in \mathbb{R}^{C \times C}$ is strictly lower-triangular with zeros on and above the diagonal:

$$
\left(\mathbf{M}_{[c]}\right)_{r, j} = \begin{cases} \beta_r\,\mathbf{k}_r^\top \operatorname{Diag}\!\left(e^{\boldsymbol{\gamma}_r - \boldsymbol{\gamma}_j}\right)\mathbf{k}_j, & r > j \\ 0, & r \le j \end{cases}
$$

Using the **Compact WY Representation** for products of Householder transformations, define the unit lower-triangular inverse $\mathbf{T}_{[c]} = (\mathbf{I} + \mathbf{M}_{[c]})^{-1} \in \mathbb{R}^{C \times C}$. This separates terms that depend on incoming state $\mathbf{S}_{[c]}$ from terms that depend only on local chunk inputs:

$$
\mathbf{U}_{[c]} = \underbrace{\mathbf{T}_{[c]}\operatorname{Diag}(\boldsymbol{\beta}_{[c]})\mathbf{V}_{[c]}}_{\tilde{\mathbf{U}}_{[c]}} - \underbrace{\mathbf{T}_{[c]}\operatorname{Diag}(\boldsymbol{\beta}_{[c]})\left(\mathbf{K}_{[c]} \odot e^{\boldsymbol{\gamma}}\right)}_{\mathbf{W}_{[c]}}\mathbf{S}_{[c]}
$$

GPU kernels also apply the **UT Transform** to cut non-matmul FLOPs. Building $\mathbf{W}_{[c]}$ row by row via naive WY recurrence creates many fragmented element-wise scalings and memory ops that slow the kernel. Following Joffrain et al.'s UT transform and Comba's parameterization, the identity

$$
\left(\mathbf{I} + \operatorname{StrictTril}\!\left(\operatorname{Diag}(\boldsymbol{\beta})\mathbf{A}^{kk}\right)\right)^{-1}\operatorname{Diag}(\boldsymbol{\beta}) = \left(\operatorname{Diag}(\boldsymbol{\beta})^{-1} + \operatorname{StrictTril}(\mathbf{A}^{kk})\right)^{-1}
$$

absorbs the scalar step sizes $\boldsymbol{\beta}$ into the triangular inversion. In open-source kernels (such as `fla/ops/kda`), $\beta_r \to 0$ would make $\beta_r^{-1}$ singular. The kernel therefore keeps the unit lower-triangular matrix $\mathbf{T}_{[c]} = (\mathbf{I} + \mathbf{M}_{[c]})^{-1}$ in SRAM via blocked forward substitution (`solve_tril`, merging $16 \times 16$ sub-blocks in parallel). It then fuses the $\boldsymbol{\beta}$ and $e^{\boldsymbol{\gamma}}$ scalings into the matrix-multiply loads that build $\tilde{\mathbf{U}}_{[c]}$ and $\mathbf{W}_{[c]}$ (`recompute_w_u`), minimizing non-matmul overhead.

![Dataflow comparison between per-token sequential recurrence and KDA's three-stage chunkwise parallel pipeline](./assets/kda-chunkwise-dataflow.svg)

As shown above, the KDA chunkwise forward pass runs in three stages.

#### Stage 1: Parallel Intra-Chunk WY / UT Preparation

This stage runs in parallel across all $T/C$ chunks with zero dependency on past state $\mathbf{S}_{[c]}$. For each chunk, the kernel computes prefix log-decay $\boldsymbol{\gamma}_r$, builds $\mathbf{A}_{[c]}^{kk}$ via secondary chunking, and inverts it via `solve_tril` to get $\mathbf{T}_{[c]}$. It then forms local matrices $\tilde{\mathbf{U}}_{[c]} \in \mathbb{R}^{C \times d_v}$ and $\mathbf{W}_{[c]} \in \mathbb{R}^{C \times d_k}$.

#### Stage 2: Inter-Chunk State Recurrence

This stage steps sequentially over chunk index $c = 1, \dots, T/C$ using 2 dense GEMMs per chunk:

$$
\mathbf{U}_{[c]} = \tilde{\mathbf{U}}_{[c]} - \mathbf{W}_{[c]}\mathbf{S}_{[c]}, \qquad \mathbf{S}_{[c+1]} = \boldsymbol{\Gamma}_C \mathbf{S}_{[c]} + \underbrace{\left(\mathbf{K}_{[c]} \odot e^{\boldsymbol{\gamma}_C - \boldsymbol{\gamma}}\right)^\top}_{\tilde{\mathbf{K}}_{[c]}^\top}\mathbf{U}_{[c]}
$$

The exponent $\boldsymbol{\gamma}_C - \boldsymbol{\gamma}_j \le \mathbf{0}$ is non-positive for every $j \in \{1, \dots, C\}$, preventing $1/\Gamma$ overflow. At $C = 64$, sequential depth drops to $1/64$ of token-by-token recurrence. Each step also turns from a rank-1 outer product into dense $[C, d_k] \times [d_k, d_v]$ GEMMs.

#### Stage 3: Parallel Intra-Chunk Output

Once every chunk has its entry state $\mathbf{S}_{[c]}$ and net writes $\mathbf{U}_{[c]}$, this stage runs in parallel across all chunks. The kernel builds $\mathbf{A}_{[c]}^{qk}$ via secondary chunking and computes the chunk output with two dense GEMMs:

$$
\mathbf{O}_{[c]} = \left(\mathbf{Q}_{[c]} \odot e^{\boldsymbol{\gamma}}\right)\mathbf{S}_{[c]} + \mathbf{A}_{[c]}^{qk}\mathbf{U}_{[c]}
$$

### 4.3 FLOPs Crossover Point and Lower-Bound Optimization for Diagonal Tiles

Using the single-head forward FLOP count from the Kimi Linear paper (with $d_k = d_v = d_h$ and chunk length $C$):

$$
\operatorname{FLOP}_{\text{KDA}}(T;\, C, d_h) = 6 T d_h^2 + 3 T C d_h + T C^2, \qquad \operatorname{FLOP}_{\text{FullAttn}}(T;\, d_h) \approx 2 T^2 d_h
$$

The $6 T d_h^2$ term covers the three $[C, d_h] \times [d_h, d_h]$ dense GEMMs per chunk in Stages 2 and 3 ($\mathbf{W}\mathbf{S}$, $\tilde{\mathbf{K}}^\top \mathbf{U}$, and $\tilde{\mathbf{Q}}\mathbf{S}$, each costing $2 C d_h^2$ FLOPs across $T/C$ chunks). The $T C^2$ term covers solving the $C \times C$ lower-triangular system.

Plugging in standard head dimensions gives the exact FLOP crossover against causal full attention:

- For $d_h = 128, C = 64$, solving $2 T^2 \cdot 128 = T(6 \cdot 128^2 + 3 \cdot 64 \cdot 128 + 64^2)$ places the crossover at $T = 496$ tokens.
- For $d_h = 64, C = 64$, the crossover is $T = 320$ tokens.

Beyond a few hundred tokens, KDA's theoretical compute advantage over full attention grows linearly with sequence length. In wall-clock GPU execution, Key binding keeps KDA roughly $2\times$ faster than general DPLR kernels up to 64K context.

> [!TIP] Eliminating the FP32 Fallback on Diagonal Tiles
> As noted earlier, the $16 \times 16$ diagonal sub-blocks in secondary chunking often fall back to FP32 element-wise reductions to prevent $1/\Gamma$ overflow. Later engineering practice applies a direct numerical bound. Bounding the single-step log-decay from below via a scaled sigmoid (e.g., $g_{\min} = -5$) keeps cumulative log-decay inside any 16-token sub-block within $(-80, 0)$. Because $e^{80} \approx 5.5 \times 10^{34}$ stays below the BF16 limit ($\approx 3.4 \times 10^{38}$), reciprocal scaling does not overflow, and diagonal tiles can stay on BF16 Tensor Core GEMMs.

## 5. Minimal Verifiable PyTorch Reference and Kernel Code Mapping

The script below implements two mathematically equivalent versions of single-head KDA: `naive_recurrent_kda` (token-by-token reference) and `chunkwise_kda` (three-stage WY/UT pipeline with $B_s = 16$ anchor-based secondary chunking). Even under extreme negative log-decay ($g \sim -12$ per step, accumulating to $-600$ over 64 steps, where naive $1/\Gamma$ overflows to `inf` in FP64), `chunkwise_kda` matches the recurrent reference closely:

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

In `fla-org/flash-linear-attention`, the `fla/ops/kda/` directory maps directly to the three modules derived above:

- `fla/ops/kda/naive.py` implements the per-token reference `naive_recurrent_kda` for Triton unit tests.
- `fla/ops/kda/wy_fast.py` implements fast WY / UT recomputation kernels (such as `recompute_w_u_fwd`) that fuse $\boldsymbol{\beta}$ and log-decay scaling into matrix loads.
- `fla/ops/kda/chunk.py` orchestrates forward and backward chunkwise Triton kernels across secondary-chunked decayed Grams, blocked triangular inversion (`solve_tril`), inter-chunk state updates, and intra-chunk output GEMMs.

When porting or tuning GLA, GDN, RWKV-7, or KDA Triton kernels, first test parity against `naive.py` under strong negative decay ($g \sim -12$ per step). Confirm no `inf` or `NaN` appears, then inspect element-wise fusion in `wy_fast.py` and the diagonal-tile precision path in `chunk.py`.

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
