---
title: "Attention Residuals (AttnRes): Depth-Wise Attention Aggregation and Block Implementation"
subtitle: "PreNorm residual dilution, Full AttnRes, Block AttnRes compression, cross-stage pipeline caching, and two-phase inference"
keywords: ["AttnRes", "Residual Connections", "Kimi K3", "Pipeline Parallelism", "Megatron"]
summary: "Standard PreNorm residuals sum layer outputs along depth with a fixed unit weight, causing hidden-state growth and early-layer dilution in deep networks. Based on arXiv:2603.15031, Kimi K3 (arXiv:2607.24653), and Megatron-LM source code, this article covers Full and Block AttnRes, cross-stage pipeline caching, two-phase inference, and ablation boundaries."
sourceUpdated: "2026-12-29"
---

Kimi K3 (2.78T total parameters, 104.2B active parameters, 93 layers) organizes information flow along three orthogonal axes. Across sequence length, it combines Kimi Delta Attention (KDA) with Gated MLA (see [Hardware-Efficient Kimi Delta Attention (KDA)](/post/kda-chunkwise-hardware-efficiency) for KDA chunkwise kernels). Across width, it uses Stable LatentMoE (see [Latent MoE Architecture Design and Training Stability](/post/latent-moe-architecture-and-stability)). Across depth, it replaces uniform residual addition with **Attention Residuals (AttnRes)**.

This article focuses on the depth axis. Sources include *Attention Residuals* (`arXiv:2603.15031`) and the *Kimi K3 Technical Report* (`arXiv:2607.24653`). Code references verify `MoonshotAI/Attention-Residuals` (commit `85e2231`) and `NVIDIA/Megatron-LM` (commit `09de1a2`). The sections below cover PreNorm bottlenecks, Full AttnRes, Block AttnRes, pipeline communication, two-phase inference, and ablation boundaries.

Throughout, we follow the sublayer notation of `arXiv:2603.15031`. Each token has hidden dimension $d$, and the model has $L$ sublayers. Each self-attention sublayer and MLP sublayer counts separately, so $L_b$ Transformer layers equal $L = 2 L_b$ sublayers. Let $\mathbf{h}_l \in \mathbb{R}^d$ be the hidden state entering sublayer $l$, $\mathbf{h}_1$ be the token embedding, and $f_l(\cdot)$ be sublayer $l$'s transformation. When discussing Kimi K3 block layouts, we state the mapping between Transformer layers and sublayers explicitly.

## 1. Two Bottlenecks of Standard PreNorm Residuals in Deep Networks

Modern language models almost universally apply PreNorm residual updates:

$$
\mathbf{h}_l = \mathbf{h}_{l-1} + f_{l-1}(\mathbf{h}_{l-1})
$$

Unrolling this recurrence back to layer 1 shows that sublayer $l$ receives the unweighted sum of the token embedding and all earlier outputs:

$$
\mathbf{h}_l = \mathbf{h}_1 + \sum_{i=1}^{l-1} f_i(\mathbf{h}_i)
$$

During backpropagation, the gradient of the loss $\mathcal{L}$ with respect to any state $\mathbf{h}_l$ preserves an identity path:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{h}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{h}_L} \prod_{j=l}^{L-1} \left(\mathbf{I} + \frac{\partial f_j}{\partial \mathbf{h}_j}\right)
$$

Expanding this product keeps the identity term $\mathbf{I}$ intact. That path avoids the vanishing gradients caused by chained normalizations in PostNorm. In deep models such as Kimi K3 (93 Transformer layers, 186 sublayers), uniform unit-weight addition exposes two concrete bottlenecks.

The first bottleneck is hidden-state norm growth and PreNorm dilution. Because every layer adds its output with coefficient $1$, the residual-stream norm $\|\mathbf{h}_l\|$ grows roughly as $O(L)$ with depth. Before deeper sublayers run, PreNorm rescales $\mathbf{h}_l$ back to a fixed magnitude. That rescaling shrinks the relative share of each single layer inside the accumulated sum. Deeper layers must output larger magnitudes to shift the residual stream, while newer additions dilute shallow local features.

The second bottleneck is irreversible single-state compression without selective access. Sublayer $l$ observes only the merged vector $\mathbf{h}_{l-1}$ and cannot address individual earlier outputs $f_i(\mathbf{h}_i)$. Self-attention and MLP sublayers receive the exact same equal-weight sum. Neither sublayer can emphasize specific historical layers based on token content or recover early features buried by later sums.

Prior residual variants took two main paths, yet neither provides both cross-layer access and input-dependent selection.

The first path uses single-state gated recurrences, such as Highway Networks. The update writes $\mathbf{h}_l = (1 - \mathbf{g}_l) \odot \mathbf{h}_{l-1} + \mathbf{g}_l \odot f_{l-1}(\mathbf{h}_{l-1})$. This adds input-dependent gating, but each layer still reads only its compressed immediate predecessor $\mathbf{h}_{l-1}$. Once a gate attenuates early information, deeper layers cannot retrieve it separately.

The second path uses static cross-layer connections, such as DenseNet and DenseFormer. These architectures give each layer access to all earlier layer outputs. However, the aggregation weights stay fixed after training as input-independent scalars or channel projections, so they cannot adapt to each token's context.

## 2. Full AttnRes: Softmax Attention Along Depth

Standard residuals along depth are directly dual to RNN hidden-state recurrences along time. An RNN compresses all past tokens into one state. Transformers replace temporal recurrence with sequence-wise Softmax attention so every position weights earlier positions by content. Full AttnRes brings that same mechanism to the depth axis.

### 2.1 Core Formulation and Attention Kernel

In Full AttnRes, sublayer $l$ replaces the equal-weight sum with probability-normalized weights $\alpha_{i \to l}$ over the embedding and all prior sublayer outputs (`arXiv:2603.15031` Eqs. 1–4, `arXiv:2607.24653` Eqs. 8–9):

$$
\mathbf{h}_l = \sum_{i=0}^{l-1} \alpha_{i \to l} \cdot \mathbf{v}_i, \qquad \sum_{i=0}^{l-1} \alpha_{i \to l} = 1
$$

The query, keys, and values are defined as:

$$
\mathbf{q}_l = \mathbf{w}_l \in \mathbb{R}^d, \qquad \mathbf{k}_i = \mathbf{v}_i = \begin{cases} \mathbf{h}_1, & i = 0 \\ f_i(\mathbf{h}_i), & 1 \le i \le l - 1 \end{cases}
$$

A Softmax kernel with key normalization computes the attention weights:

$$
\phi(\mathbf{q}, \mathbf{k}) = \exp\!\left(\mathbf{q}^\top \operatorname{RMSNorm}(\mathbf{k})\right), \qquad \alpha_{i \to l} = \frac{\phi(\mathbf{q}_l, \mathbf{k}_i)}{\sum_{j=0}^{l-1} \phi(\mathbf{q}_l, \mathbf{k}_j)}
$$

### 2.2 Three Key Design Choices

Full AttnRes adds very few parameters: one pseudo-query vector $\mathbf{w}_l \in \mathbb{R}^d$ and one $\operatorname{RMSNorm}$ per sublayer. Three design choices govern its training stability and systems efficiency.

#### Static Pseudo-Queries Instead of Dynamic Input Projections

Although $\mathbf{w}_l$ does not depend on the input token, each key $\mathbf{k}_i = f_i(\mathbf{h}_i)$ is the current token's output at sublayer $i$. The resulting weights $\alpha_{i \to l}$ therefore still vary with token content.

Replacing $\mathbf{w}_l$ with a learned linear projection of the current hidden state lowers 16-layer ablation loss slightly from `1.737` to `1.731`. However, a dynamic projection adds a $d \times d$ matrix per layer. It also forces $\mathbf{q}_l$ to wait for the prior layer to finish, which serializes cache reads during decoding.

Keeping $\mathbf{w}_l$ as a static per-layer parameter decouples query generation from the forward pass. That decoupling enables batched two-phase inference.

#### Applying RMSNorm Only to Keys

Layer outputs at different depths differ in magnitude. Without normalizing $\mathbf{k}_i$, layers with larger norms dominate dot products and take most Softmax weight, starving other layers of gradient signal.

Applying $\operatorname{RMSNorm}$ to $\mathbf{k}_i$ restricts competition to directional alignment. Keeping unnormalized $\mathbf{v}_i$ in the weighted sum preserves each layer's relative feature scale. After aggregation, $\mathbf{h}_l$ enters the sublayer's standard PreNorm (`input_layernorm` or `pre_mlp_layernorm`).

#### Zero-Initializing Pseudo-Query Vectors

Initializing every $\mathbf{w}_l = \mathbf{0}$ sets $\mathbf{w}_l^\top \operatorname{RMSNorm}(\mathbf{k}_i) = 0$ across all sources $i$ at step 0. Softmax weights then reduce to a uniform average $\alpha_{i \to l} = 1/l$.

This initialization gives the model smooth equal-weight averaging at the start of training. It prevents random queries from inflating activation variance and destabilizing early steps.

### 2.3 Scaling Bottlenecks of Full AttnRes

In pure FLOPs, sequence length $T$ reaches tens of thousands to millions while depth $L$ stays near $10^2$. Full AttnRes's $O(L^2 d)$ arithmetic per token is negligible next to main-path GEMMs. In small-scale training without activation checkpointing or pipeline parallelism, prior outputs stay in GPU memory anyway, so Full AttnRes adds almost no memory cost.

Large-scale distributed pre-training almost always enables **activation checkpointing** and **pipeline parallelism (PP)**, which expose two scaling bottlenecks.

Under activation checkpointing, standard residual models discard finished intermediate outputs and recompute them during the backward pass. Full AttnRes must keep all $L$ sublayer outputs live across depth, pushing memory usage to $O(Ld)$.

Under pipeline parallelism, every layer in a downstream stage requires historical outputs from all earlier stages. Cross-stage point-to-point traffic therefore also scales as $O(Ld)$. Local kernel fusion cuts single-GPU memory traffic, but it cannot remove this $O(Ld)$ cross-stage communication bottleneck. That constraint motivates Block AttnRes.

## 3. Block AttnRes: Intra-Block Accumulation, Inter-Block Attention, and Systems Optimization

Block AttnRes sets a tunable granularity between standard residuals and Full AttnRes. It keeps lightweight residual addition inside each block and applies depth-wise attention only across block summaries. The figure below compares data flow and complexity across all three mechanisms:

![Comparison of depth-wise aggregation paths and complexity across Standard PreNorm Residuals, Full AttnRes, and Block AttnRes](./assets/attnres-standard-vs-full-vs-block.svg)

### 3.1 Intra-Block Reduction and Inter-Block Attention Formulation

Block AttnRes partitions the $L$ sublayers into $N$ contiguous blocks $\mathcal{B}_1, \dots, \mathcal{B}_N$, each with $S = L / N$ sublayers. If $N$ does not divide $L$, the last block takes the remaining $L \bmod N$ sublayers. Inside block $n$, standard addition reduces sublayer outputs into one block representation $\mathbf{b}_n$ (`arXiv:2603.15031` Eq. 5):

$$
\mathbf{b}_n = \sum_{j \in \mathcal{B}_n} f_j(\mathbf{h}_j)
$$

Let $\mathbf{b}_n^i$ denote the partial sum of the first $i$ sublayers in block $n$, so $\mathbf{b}_n^S = \mathbf{b}_n$. The model fixes $\mathbf{b}_0 = \mathbf{h}_1$ so the token embedding remains an independent source rather than merging into block 1.

To compute input $\mathbf{h}_l$ for the $i$-th sublayer in block $n$, value matrix $\mathbf{V}$ combines completed preceding blocks with the current partial sum (`arXiv:2603.15031` Eq. 6, `arXiv:2607.24653` Eq. 10):

$$
\mathbf{V} = \begin{cases}
\left[\mathbf{b}_0,\; \mathbf{b}_1,\; \dots,\; \mathbf{b}_{n-1}\right]^\top, & i = 1 \text{ (first sublayer in block)} \\
\left[\mathbf{b}_0,\; \mathbf{b}_1,\; \dots,\; \mathbf{b}_{n-1},\; \mathbf{b}_n^{i-1}\right]^\top, & i \ge 2 \text{ (subsequent sublayers in block)}
\end{cases}
$$

Key matrix $\mathbf{K} = \operatorname{RMSNorm}(\mathbf{V})$, Softmax weights, and the weighted sum keep the exact definitions from Full AttnRes. Before the language-modeling head, a final aggregation attends over $\mathbf{b}_0$ and all $N$ completed blocks.

> [!IMPORTANT]
> **Scale alignment between intra-block partial sums and completed blocks**: At the second sublayer of a block, $\mathbf{b}_n^1$ sums only 1 sublayer output, whereas $\mathbf{b}_{n-1}$ sums $S$ outputs. Applying $\operatorname{RMSNorm}$ to each row of $\mathbf{V}$ before scoring removes this multi-fold magnitude gap between completed blocks and intra-block partial sums.

Block compression lowers depth-state memory and cross-stage traffic from $O(Ld)$ to $O(Nd)$. It also lowers depth-attention arithmetic from $O(L^2 d)$ to $O(LNd)$. The block count $N$ connects both extremes: $N = 1$ yields standard residuals with an isolated embedding, and $N = L$ recovers Full AttnRes exactly. Paper experiments show that $N \approx 8$ recovers almost all accuracy gains.

Kimi K3 has **93 Transformer layers**: 69 KDA layers and 24 Gated MLA layers, totaling 186 sublayers. Every 12 Transformer layers (24 sublayers) form one AttnRes block, producing **8 blocks**. The first 7 blocks hold 12 layers each, and the 8th holds the remaining 9 layers. Together with token embedding $\mathbf{b}_0$, the final output aggregation reads **9 depth sources**. Kimi K3's EAGLE-3 draft head also reads the 1st, 4th, and final AttnRes blocks (`arXiv:2607.24653` §4.1.4). It concatenates and projects them as fused low-, mid-, and high-level features.

### 3.2 Pipeline-Parallel Communication and Cross-Stage Caching

Even with only $N$ block states, resending the full block history at every stage boundary creates redundant traffic under interleaved 1F1B pipeline parallelism.

Suppose the pipeline has $P$ physical stages with $V$ virtual stages per physical stage, giving $C = PV$ total chunks. Suppose each physical stage produces $N_p$ block representations on average. Entering chunk $j$, $j N_p$ blocks have accumulated.

#### Naive Full Transmission

Sending all accumulated blocks at every stage boundary yields this per-token total communication volume (`arXiv:2603.15031` Eq. 7):

$$
\mathrm{Comm}_{\mathrm{naive}} = \sum_{j=1}^{C-1} j N_p d = \frac{C(C-1)}{2} N_p d
$$

Peak per-boundary transfer grows as $O(C)$ with total chunk count.

#### Cross-Stage Caching

Each physical rank executes virtual stages $v = 1, 2, \dots, V$ in order. If the rank caches blocks received in earlier virtual stages, upstream ranks send only newly produced blocks for $v \ge 2$ (about $P N_p$ blocks). Total per-token communication drops to (`arXiv:2603.15031` Eq. 8):

$$
\mathrm{Comm}_{\mathrm{cached}} = \frac{P(P-1)}{2} N_p d + (V - 1) P^2 N_p d
$$

Peak boundary transfer falls from $O(C)$ to $O(P)$, a $V\times$ reduction. During steady-state 1F1B scheduling, these transfers overlap with compute, and backpropagation reuses the same cache layout. Each physical rank stores every block once, and activation checkpointing frees inter-block attention intermediates, so per-layer activation memory matches standard residuals closely. The paper reports under **4%** end-to-end training overhead with PP enabled, and negligible overhead without PP.

The diagram below shows Block AttnRes data flow across depth blocking, cross-stage incremental caching in PP, and two-phase inference:

![Block AttnRes depth blocking, cross-stage incremental pipeline caching, and two-phase inference data flow](./assets/block-attnres-pp-memory-flow.svg)

### 3.3 Two-Phase Inference Scheduling and Long-Context Prefill Memory Control

During inference, single-GPU HBM bandwidth becomes the bottleneck. If every layer read all cached blocks independently, the model would incur $O(LN)$ reads across depth. Because pseudo-queries $\mathbf{w}_l$ do not depend on the input, `arXiv:2603.15031` §4.2 introduces **Two-Phase Computation** (Algorithm 1).

#### Phase 1: Batched Inter-Block Attention

Upon entering block $n$, the kernel stacks the pseudo-queries of all $S$ sublayers into $\mathbf{Q} = [\mathbf{w}_l]_{l \in \mathcal{B}_n} \in \mathbb{R}^{S \times d}$. It runs one batched matrix calculation against cached blocks $\mathbf{K}, \mathbf{V} = [\mathbf{b}_0; \dots; \mathbf{b}_{n-1}]$. This pass returns each sublayer's unnormalized cross-block output $\mathbf{o}_l^{(1)}$ plus Softmax statistics: running maximum $m_l^{(1)}$ and exponential sum $\ell_l^{(1)}$. What would take $S$ scans over the block cache becomes a single read.

#### Phase 2: Sequential Intra-Block Attention and Online Softmax Merge

Sublayers execute sequentially inside the block. The first sublayer ($i = 1$) outputs $\mathbf{h}_l = \mathbf{o}_l^{(1)} / \ell_l^{(1)}$ directly. Each later sublayer ($i \ge 2$) computes single-source statistics $(\mathbf{o}_l^{(2)}, m_l^{(2)}, \ell_l^{(2)})$ against only the current partial sum $\mathbf{b}_n^{i-1}$, then merges both paths via Online Softmax:

$$
m_l = \max\!\left(m_l^{(1)},\; m_l^{(2)}\right), \qquad \mathbf{h}_l = \frac{e^{m_l^{(1)} - m_l}\,\mathbf{o}_l^{(1)} + e^{m_l^{(2)} - m_l}\,\mathbf{o}_l^{(2)}}{e^{m_l^{(1)} - m_l}\,\ell_l^{(1)} + e^{m_l^{(2)} - m_l}\,\ell_l^{(2)}}
$$

This merge uses only element-wise operations. It fuses directly into adjacent residual additions or PreNorm kernels without extra HBM round-trips.

The table below lists residual memory I/O per token per layer from `arXiv:2603.15031` Table 1 (excluding I/O inside $f_l$, with $L = 128, N = 8, S = L / N = 16$):

| Residual Mechanism (Two-Phase Inference) | Phase Breakdown | Read I/O / Layer | Write I/O / Layer | Symbolic Total | Typical Value ($L=128, N=8, S=16$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Standard Residual (PreNorm) | Residual Merge | $2d$ | $d$ | $3d$ | $3d$ |
| Full AttnRes | Phase 1 (amortized) + Phase 2 | $(N-1)d + (S-1)d$ | $d + d$ | $(S + N)d$ | $24d$ |
| Block AttnRes | Phase 1 (amortized) + Phase 2 | $\frac{N}{S}d + 3d$ | $d + d$ | $(\frac{N}{S} + 5)d$ | $5.5d$ |

Block AttnRes cuts residual I/O per layer from $24d$ (Full AttnRes) to $5.5d$, only $2.5d$ above standard residuals ($3d$). With partial overlap between Phase 1 and the first sublayer's compute, end-to-end inference latency overhead stays under **2%** on typical workloads.

Long-context prefill also requires bounding peak block-cache memory. For a 128K sequence with $N = 8$ blocks, storing all $N \cdot T \cdot d$ elements on one GPU takes roughly `15 GB`. The paper shards the block cache along the sequence axis across the $P$ tensor-parallel (TP) ranks. Phase 1 runs independently on each rank's local sequence shard. Phase 2 folds its Online Softmax merge directly into standard TP `Reduce-Scatter` and `All-Gather` paths. This sharding cuts per-GPU peak memory for the 128K case to roughly `1.9 GB`. Combining it with `16K` Chunked Prefill drops the extra memory below **`0.3 GB`**.

## 4. Open-Source Implementation: Official Logic vs. Megatron-LM Kimi K3

To map the equations onto training code, we inspect the Block AttnRes implementation under `megatron/bridge/models/kimi/kimi_k3/modeling/` in `NVIDIA/Megatron-LM` commit `09de1a2`. It matches the reference pseudocode in `MoonshotAI/Attention-Residuals` (commit `85e2231`) while adding FP32 reduction, checkpoint-safe state passing, and PP boundary packing.

### 4.1 FP32 Weight Fusion and Key-Normalized Aggregation

In `megatron/bridge/models/kimi/kimi_k3/modeling/ops.py`, `attn_res_aggregate` runs one cross-block attention aggregation:

```python title="megatron/bridge/models/kimi/kimi_k3/modeling/ops.py (09de1a2)"
import torch
from torch import nn


def attn_res_aggregate(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    score_proj: nn.Linear,
    score_norm: nn.Module,
    output_norm: nn.Module,
) -> torch.Tensor:
    """Aggregate completed AttnRes block snapshots and the current intra-block prefix."""
    rows = torch.cat((block_residual, prefix_sum.unsqueeze(-2)), dim=-2)
    rows_float = rows.float()
    normalized = rows_float * torch.rsqrt(
        rows_float.square().mean(dim=-1, keepdim=True) + score_norm.eps
    )
    score_weight = score_norm.weight.float() * score_proj.weight.squeeze(0).float()
    scores = (normalized * score_weight).sum(dim=-1)
    probabilities = torch.softmax(scores, dim=-1)
    mixed = (probabilities.unsqueeze(-1) * rows_float).sum(dim=-2).to(rows.dtype)
    return output_norm(mixed)
```

Three implementation choices matter in this function.

First, reduction stays in FP32 throughout. The function casts `rows` to `float32` for normalization, scoring, Softmax, and weighted summation. It casts back to the input dtype only right before `output_norm`, preventing BF16 rounding drift across depth sums.

Second, the RMSNorm scale fuses with the pseudo-query. Because $\mathbf{w}_l^\top \big(\boldsymbol{\gamma} \odot \hat{\mathbf{k}}_i\big) = (\boldsymbol{\gamma} \odot \mathbf{w}_l)^\top \hat{\mathbf{k}}_i$, the code multiplies `score_norm.weight` and `score_proj.weight` element-wise into `score_weight`. That fusion removes an intermediate tensor writeback.

Third, keys are normalized while values keep raw magnitudes. `normalized` feeds only `scores`, while the weighted sum multiplies unnormalized `rows_float`. The output `mixed` then passes to `input_layernorm` or `pre_mlp_layernorm`. For the final output aggregation, `output_norm` is `nn.Identity()`, followed by the model's `final_norm`.

### 4.2 Side-Effect-Free State Passing and Block-Boundary Partitioning

The reference pseudocode in `MoonshotAI/Attention-Residuals` keeps block history in a Python `list` mutated via `blocks.append(...)`. In Megatron-LM training, mutating an external list in place breaks deterministic replay under activation checkpointing (`checkpoint`). Instead, `megatron/bridge/models/kimi/kimi_k3/modeling/stack.py` and `pipeline.py` pass depth state as two immutable tensors `(prefix, bank)`:

```python title="megatron/bridge/models/kimi/kimi_k3/modeling/stack.py & pipeline.py (09de1a2, excerpt)"
import torch


def kimi_k3_layer_step(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    *,
    is_attention: bool,
    source_index: int,
    block_size: int,
    aggregate_fn,
    input_norm,
    sublayer_fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional single-sublayer step matching KimiK3Layer.forward."""
    if is_attention:
        inputs = aggregate_fn(prefix, bank) if bank.shape[-2] else input_norm(prefix)
        block_start = source_index % block_size == 0
        if block_start:
            bank = torch.cat((bank, prefix.unsqueeze(-2)), dim=-2)
        output = sublayer_fn(inputs)
        prefix = output if block_start else prefix + output
    else:
        inputs = aggregate_fn(prefix, bank)
        output = sublayer_fn(inputs)
        prefix = prefix + output
    return prefix, bank


def pack_stage_boundary(prefix_sum: torch.Tensor, block_residual: torch.Tensor) -> torch.Tensor:
    """Pack intra-block prefix and completed snapshot bank into one PP tensor."""
    if block_residual.shape[-2] <= 0:
        raise ValueError("A pipeline boundary must follow the first AttnRes snapshot")
    return torch.cat((prefix_sum, block_residual.flatten(-2)), dim=-1)


def unpack_stage_boundary(
    packed: torch.Tensor, hidden_size: int, num_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack prefix and snapshot bank received across a pipeline boundary."""
    expected = (1 + num_rows) * hidden_size
    if packed.shape[-1] != expected:
        raise ValueError(
            f"stage-boundary payload width {packed.shape[-1]} != (1 + {num_rows}) * {hidden_size}"
        )
    prefix_sum = packed[..., :hidden_size].contiguous()
    block_residual = packed[..., hidden_size:].unflatten(-1, (num_rows, hidden_size)).contiguous()
    return prefix_sum, block_residual
```

Cross-referencing `stack.py` and `kimi_k3_config.py` specifies the exact block-boundary order (with Kimi K3's `block_size = 12`).

At Transformer layer 0 (`source_index = 0`), `bank` is empty (0 rows) and `prefix` holds token embedding $\mathbf{h}_1$. The attention sublayer skips cross-block aggregation and runs `input_layernorm(prefix)` directly. Next, `block_start = True` appends $\mathbf{h}_1$ to `bank` as $\mathbf{b}_0$ and resets `prefix` to this attention output to begin block 1.

At Transformer layers 12, 24, …, 84, `prefix` holds the completed block representation $\mathbf{b}_n$ summed across the previous 24 sublayers. The attention sublayer first calls `aggregate_fn(prefix, bank)` over $[\mathbf{b}_0, \dots, \mathbf{b}_{n-1}, \mathbf{b}_n]$. Then `block_start = True` commits $\mathbf{b}_n$ to `bank` and resets `prefix` with the current attention output for the next block.

Across PP stage boundaries, `KimiK3TransformerConfig` sets `variable_seq_lengths = True` because `num_rows = (layer_idx + block_size - 1) // block_size` grows with depth. `pack_stage_boundary` packs `(prefix, bank)` into one contiguous tensor of width `(1 + num_rows) * hidden_size`, with shapes negotiated dynamically per stage. In `Megatron-LM` commit `09de1a2`, the Kimi K3 Bridge does not yet enable virtual pipelines (`virtual_pipeline_model_parallel_size is None`). Running interleaved virtual pipelines ($V > 1$) requires adding the local rank-level caching and incremental transfers from Section 3.2.

## 5. Empirical Results, Ablations, and Engineering Trade-Offs

### 5.1 Scaling Laws and 48B Pre-Training Dynamics

In `arXiv:2603.15031` §5.1, the authors compare the PreNorm baseline, Block AttnRes ($N = 8$), and Full AttnRes across five MoE scales. Active parameters span `194M` to `528M`, training tokens span `38.7B` to `119.0B`, and context length is `8192`. All runs reuse hyperparameters tuned for the baseline and fit the power law $\mathcal{L} = A \cdot C^{-\alpha}$ (compute $C$ in PFLOP/s-days):

| Variant | Power-Law Fit | 194M Active Val Loss | 436M Active Val Loss | 528M Active Val Loss |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (PreNorm) | $1.891 \times C^{-0.057}$ | `1.931` | `1.766` | `1.719` |
| Block AttnRes ($N = 8$) | $1.870 \times C^{-0.058}$ | `1.909` | `1.746` | `1.693` |
| Full AttnRes | $1.865 \times C^{-0.057}$ | `1.899` | `1.737` | `1.692` |

At `5.6` PFLOP/s-days, Block AttnRes reaches `1.692` validation loss versus `1.714` for the baseline. That matches what the baseline achieves with roughly **1.25×** more training compute. At the 528M active scale, the gap between Block AttnRes (`1.693`) and Full AttnRes (`1.692`) narrows to `0.001`.

The authors also train Kimi Linear 48B across 1.4T tokens in two pre-training stages (`arXiv:2603.15031` §5.2). This model has 3B active parameters, 27 Transformer layers (54 sublayers), and 9 six-sublayer blocks plus the token embedding.

For training dynamics, PreNorm output magnitudes climb monotonically with depth while gradient norms spike in the earliest layers. Block AttnRes resets output magnitudes via selective aggregation at each block boundary into a bounded periodic profile, keeping gradient norms balanced across depth.

On downstream evaluations, Block AttnRes matches or exceeds the same-recipe baseline on every benchmark, with the largest gains on multi-step reasoning and code (Table 3):

| Category | Benchmark | Baseline | Block AttnRes | Delta |
| :--- | :--- | :---: | :---: | :---: |
| General Reasoning & Knowledge | GPQA-Diamond | 36.9 | **44.4** | +7.5 |
| | TriviaQA | 69.9 | **71.8** | +1.9 |
| | BBH | 76.3 | **78.0** | +1.7 |
| | MMLU | 73.5 | **74.6** | +1.1 |
| Math & Code | Math | 53.5 | **57.1** | +3.6 |
| | HumanEval | 59.1 | **62.2** | +3.1 |
| | MBPP | 72.0 | **73.9** | +1.9 |
| Chinese Understanding | C-Eval | 79.6 | **82.5** | +2.9 |
| | CMMLU | 82.0 | **82.9** | +0.9 |

### 5.2 Component Ablations and Learned Depth Patterns

`arXiv:2603.15031` §5.3 isolates each component on a 16-Transformer-layer model (436M active parameter group, Table 4):

| Ablation Variant | 16-Layer Val Loss | Key Observation |
| :--- | :---: | :--- |
| Baseline (PreNorm) | `1.766` | Fixed equal-weight residual accumulation |
| DenseFormer | `1.767` | Input-independent static scalar weights with no gain |
| SWA (recent 8 layers + embedding only) | `1.764` | Local window alone barely helps, showing long-range depth retrieval matters |
| Full AttnRes | `1.737` | Static pseudo-query + RMSNorm key + Softmax |
| ↳ Input-dependent dynamic query | `1.731` | Drops loss by `0.006`, but adds $d^2$ projection and breaks two-phase batching |
| ↳ Input-independent learnable scalars | `1.749` | Loses content-based selection and raises loss by `0.012` |
| ↳ Replace Softmax with Sigmoid | `1.741` | Removes competition across sources and weakens selectivity |
| ↳ Remove key-side RMSNorm | `1.743` | High-norm layers dominate scores and degrade quality |
| Block AttnRes ($S = 4$) | `1.746` | Cuts memory and communication to $O(Nd)$ while keeping most gains |
| ↳ Multi-head depth attention ($H = 16$) | `1.752` | Per-channel selection performs worse because layer relevance is channel-consistent |
| ↳ Remove key-side RMSNorm | `1.750` | Scale mismatch between full blocks and partial sums hurts loss |

Sweeping block size $S$ (Fig. 6) keeps validation loss flat around `1.745–1.748` for $S \in \{2, 4, 8\}$. Loss degrades toward the baseline only at $S = 16$ and $32$. Visualizing learned weights $\alpha_{i \to l}$ (Fig. 8) reveals three consistent patterns.

First, the local path combines with long-range skips. The immediate predecessor still takes the largest weight along the diagonal. At the same time, mid-to-deep layers form off-diagonal concentrations that act as learned skip connections.

Second, the token embedding stays active across depth. Source $0$ ($\mathbf{b}_0 = \mathbf{h}_1$) keeps non-zero weight all the way through the model, especially at attention sublayer inputs.

Third, sublayers specialize by depth range. Pre-Attention inputs draw from a wider depth receptive field, whereas Pre-MLP inputs concentrate on recent representations. That split aligns with routing and aggregation in attention versus local transformation in MLPs.

### 5.3 Practical Adoption Boundaries and Checklist

When evaluating Block AttnRes for a training and serving stack, consider three practical boundaries.

#### Depth-Width Aspect Ratio vs. Decoding Latency

In an architecture sweep at fixed compute ($\approx 6.5 \times 10^{19}$ FLOPs) and active parameters ($\approx 2.3 \times 10^8$), PreNorm peaks at $d_{\mathrm{model}} / L_b \approx 60$ (loss `1.847`). AttnRes shifts the optimum to a deeper, narrower $d_{\mathrm{model}} / L_b \approx 45$ (loss `1.802`). Even so, the paper notes that extra layers lengthen the serial critical path during autoregressive decoding. Sizing should balance validation loss against decoding latency rather than increasing depth blindly.

#### Model Depth Threshold

In shallow models with roughly a dozen layers, PreNorm dilution stays mild and standard residuals remain stable. There, cross-stage state packing and two-phase kernels offer limited return. Once depth reaches dozens to ~100 layers, gains in gradient balance and cross-layer retrieval become clearer. Examples include 48B (54 sublayers) and Kimi K3 (93 layers, 186 sublayers).

#### Four Implementation Checks

1. Zero-initialize every pseudo-query vector $\mathbf{w}_l$, initialize `score_norm` weights to all $1$s, and keep reduction in FP32.
2. Under activation checkpointing, pass and return `(prefix, bank)` as explicit immutable tensors instead of mutating containers in place. When `distribute_saved_activations` is enabled, keep `prefix` separate from persistent `bank` (see `Megatron-LM` `stack.py` lines 298–303).
3. In single-virtual-stage PP, transfer `(prefix, bank)` directly with dynamic-width packing. Under interleaved virtual pipelines ($V > 1$), add physical-rank block caching and incremental sends so boundary traffic does not scale with $V$.
4. At 128K context and above, shard the block cache across TP ranks along the sequence axis. Pair this sharding with Chunked Prefill, or the $N \cdot T \cdot d$ cache crowds out the KV Cache budget.

## References

1. Kimi Team (Guangyu Chen, Yu Zhang, Jianlin Su, et al.). **[Attention Residuals](https://arxiv.org/abs/2603.15031)**. arXiv:2603.15031, 2026. — Introduces Full AttnRes and Block AttnRes, cross-stage pipeline caching, two-phase inference scheduling, scaling laws, and 48B pre-training ablations.
2. Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**. arXiv:2607.24653, 2026. — Presents Kimi K3's three-axis scaling architecture and its 93-layer trunk partitioned into 8 twelve-layer AttnRes blocks (9 sources including the token embedding).
3. Moonshot AI. **[MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals)** (commit `85e2231`, 2026). — Official AttnRes repository with PyTorch-style reference pseudocode.
4. NVIDIA. **[NVIDIA/Megatron-LM — Kimi K3 Modeling](https://github.com/NVIDIA/Megatron-LM/tree/09de1a2/megatron/bridge/models/kimi/kimi_k3)** (commit `09de1a2`, 2026). — Open-source training implementation of `attn_res_aggregate`, `KimiK3Layer`/`KimiK3Stack`, and `pack_stage_boundary` in Megatron-LM.
5. Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. **[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)**. CVPR 2016 / arXiv:1512.03385. — Foundational work on identity-mapping residual connections.
6. Ruibin Xiong et al. **[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)**. ICML 2020 / arXiv:2002.04745. — Analyzes differences between PreNorm and PostNorm in gradient propagation and deep-layer activation scale.
7. Maxim Milakov, Natalia Gimelshein. **[Online Normalizer Calculation for Softmax](https://arxiv.org/abs/1805.02867)**. arXiv:1805.02867, 2018. — Online Softmax algorithm used by Block AttnRes two-phase inference to merge inter-block and intra-block attention.
8. Matteo Pagliardini, Daniele Paliotta, Martin Jaggi, François Fleuret. **[DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging](https://arxiv.org/abs/2402.02622)**. arXiv:2402.02622, 2024. — Static scalar cross-layer weighting baseline used to isolate the effect of input-dependent depth attention.
