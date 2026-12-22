---
title: "Attention Residuals (AttnRes): From Uniform Residual Accumulation to Depth-Wise Attention"
subtitle: "Starting from PreNorm residual dilution, breaking down Full AttnRes, Block AttnRes, pipeline communication, and two-phase inference"
keywords: ["AttnRes", "Residual Connections", "Kimi K3", "Pipeline Parallelism", "Megatron"]
summary: "Standard PreNorm residuals accumulate layer outputs along depth with a fixed unit weight, which leads to hidden-state growth and early-layer dilution in deep networks. Drawing on arXiv:2603.15031, Kimi K3 (arXiv:2607.24653), and Megatron-LM source code, this note walks through Full and Block AttnRes, pipeline communication, two-phase inference, and ablation boundaries."
sourceUpdated: "2026-12-18"
---

In the architecture of Kimi K3 (2.78T total parameters, 104.2B active parameters, 93 layers), information flows along three orthogonal axes: across the sequence dimension via hybrid Kimi Delta Attention (KDA) and Gated MLA (see [Why KDA Runs as Fast as GDN: Chunkwise Hardware Efficiency](/post/kda-chunkwise-hardware-efficiency) for KDA chunkwise kernel details), across the width dimension via Stable LatentMoE (see [Latent MoE Architecture Design and Training Stability](/post/latent-moe-architecture-and-stability)), and across the depth dimension via **Attention Residuals (AttnRes)** in place of standard residual accumulation.

This article focuses on the depth axis. Drawing on the *Attention Residuals* technical report (`arXiv:2603.15031`), the *Kimi K3 Technical Report* (`arXiv:2607.24653`), the official repository `MoonshotAI/Attention-Residuals` (commit `85e2231`), and the Kimi K3 implementation in `NVIDIA/Megatron-LM` (commit `09de1a2`), we examine two bottlenecks of standard PreNorm residuals in deep networks, the design motivation behind Full AttnRes, the block-level compression of Block AttnRes, distributed pipeline communication, two-phase inference, and the engineering boundaries established by ablations.

To keep equations compact, we follow the sublayer notation of `arXiv:2603.15031`: each token has hidden dimension $d$, and the model has $L$ sublayers (counting each self-attention sublayer and each MLP sublayer separately, so $L_b$ Transformer layers correspond to $L = 2 L_b$ sublayers). Let $\mathbf{h}_l \in \mathbb{R}^d$ denote the hidden state entering the $l$-th sublayer, $\mathbf{h}_1$ the token embedding, and $f_l(\cdot)$ the transformation applied by sublayer $l$. Where concrete Kimi K3 block configurations appear, we explicitly note the mapping between Transformer layers and sublayers.

## 1. Two Bottlenecks of Standard PreNorm Residuals in Deep Networks

Modern language models almost universally use PreNorm residual updates:

$$
\mathbf{h}_l = \mathbf{h}_{l-1} + f_{l-1}(\mathbf{h}_{l-1})
$$

Unrolling this recurrence back to layer 1 shows that the input to sublayer $l$ is the unweighted sum of the token embedding and all preceding sublayer outputs:

$$
\mathbf{h}_l = \mathbf{h}_1 + \sum_{i=1}^{l-1} f_i(\mathbf{h}_i)
$$

During backpropagation, the gradient of the loss $\mathcal{L}$ with respect to any intermediate state $\mathbf{h}_l$ preserves an identity path:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{h}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{h}_L} \prod_{j=l}^{L-1} \left(\mathbf{I} + \frac{\partial f_j}{\partial \mathbf{h}_j}\right)
$$

Expanding the product always leaves the identity term $\mathbf{I}$ intact, avoiding the vanishing gradients caused by chained normalizations in PostNorm. However, once a network reaches tens or nearly a hundred Transformer layers (such as Kimi K3's 93 layers and 186 sublayers), this uniform accumulation with fixed weight $1$ exposes two concrete limitations:

1. **Hidden-state norm growth and PreNorm dilution**: Because every layer output is added directly with coefficient $1$, the residual-stream norm $\|\mathbf{h}_l\|$ grows roughly as $O(L)$ with depth. Before entering deeper sublayers, PreNorm rescales $\mathbf{h}_l$ back to a fixed magnitude, shrinking the relative contribution of any individual layer's update inside the accumulated state. Deeper layers are forced to produce progressively larger output magnitudes just to shift the bloated residual stream, while local representations from shallow layers are steadily diluted by subsequent additions.
2. **Irreversible single-state compression and lack of selective access**: Sublayer $l$ observes only the single merged vector $\mathbf{h}_{l-1}$ and cannot address individual earlier outputs $f_i(\mathbf{h}_i)$. Self-attention and MLP sublayers receive the exact same equal-weight sum, with no way to emphasize or suppress specific historical layers based on token content, nor to recover early features buried under later additions.

Prior work on improving residual connections followed two main directions, neither of which provides both cross-layer access and input-dependent selection:

- **Single-state gated recurrences** (such as Highway Networks): Written as $\mathbf{h}_l = (1 - \mathbf{g}_l) \odot \mathbf{h}_{l-1} + \mathbf{g}_l \odot f_{l-1}(\mathbf{h}_{l-1})$, these introduce input-dependent gating, but each layer still reads only the compressed immediate predecessor $\mathbf{h}_{l-1}$. Once early information is attenuated by a gate, deeper layers cannot independently retrieve it.
- **Static cross-layer connections** (such as DenseNet and DenseFormer): These expose all preceding layer outputs to each layer, but the aggregation weights are fixed after training as input-independent scalars or channel projections, unable to adapt dynamically to each token's context.

## 2. Full AttnRes: Softmax Attention Along Depth

Standard residuals along depth are directly dual to RNN hidden-state recurrences along time: an RNN compresses all past tokens into one hidden state, whereas Transformers replace temporal recurrence with sequence-wise Softmax attention so every position can read any earlier position with content-dependent weights. Full AttnRes brings the same mechanism to the depth axis.

### 2.1 Core Formulation and Attention Kernel

In Full AttnRes, rather than taking an equal-weight sum of previous outputs, sublayer $l$ aggregates the token embedding and all preceding sublayer outputs using probability-normalized weights $\alpha_{i \to l}$ (`arXiv:2603.15031` Eqs. 1–4, `arXiv:2607.24653` Eqs. 8–9):

$$
\mathbf{h}_l = \sum_{i=0}^{l-1} \alpha_{i \to l} \cdot \mathbf{v}_i, \qquad \sum_{i=0}^{l-1} \alpha_{i \to l} = 1
$$

The query, keys, and values are defined as:

$$
\mathbf{q}_l = \mathbf{w}_l \in \mathbb{R}^d, \qquad \mathbf{k}_i = \mathbf{v}_i = \begin{cases} \mathbf{h}_1, & i = 0 \\ f_i(\mathbf{h}_i), & 1 \le i \le l - 1 \end{cases}
$$

Attention weights are computed using a Softmax kernel with key normalization:

$$
\phi(\mathbf{q}, \mathbf{k}) = \exp\!\left(\mathbf{q}^\top \operatorname{RMSNorm}(\mathbf{k})\right), \qquad \alpha_{i \to l} = \frac{\phi(\mathbf{q}_l, \mathbf{k}_i)}{\sum_{j=0}^{l-1} \phi(\mathbf{q}_l, \mathbf{k}_j)}
$$

### 2.2 Three Key Design Choices

Full AttnRes adds negligible parameter overhead: just a single pseudo-query vector $\mathbf{w}_l \in \mathbb{R}^d$ and one $\operatorname{RMSNorm}$ per sublayer. Its formulation rests on three choices that directly govern convergence stability and systems efficiency:

1. **Why is the query $\mathbf{w}_l$ a static per-layer parameter rather than a dynamic input projection?**
   Although $\mathbf{w}_l$ itself does not depend on the input token, each key $\mathbf{k}_i = f_i(\mathbf{h}_i)$ is the current token's actual output at sublayer $i$, so the resulting weights $\alpha_{i \to l}$ still vary dynamically with token content. Replacing $\mathbf{w}_l$ with a learned linear projection from the current hidden state does reduce 16-layer ablation validation loss slightly further (from `1.737` to `1.731`), but it adds a $d \times d$ matrix per layer and forces $\mathbf{q}_l$ to wait until the preceding layer finishes, serializing cache reads during decoding. Keeping $\mathbf{w}_l$ as a static per-layer parameter decouples query generation from the forward pass, which is what makes batched two-phase inference possible.
2. **Why apply RMSNorm only to keys and not to values?**
   Layer outputs at different depths naturally differ in magnitude. Without normalizing $\mathbf{k}_i$, layers with larger norms would dominate the dot products and monopolize Softmax weight, starving other layers of gradient signal. Applying $\operatorname{RMSNorm}$ to $\mathbf{k}_i$ ensures competition reflects directional alignment alone, while keeping unnormalized $\mathbf{v}_i$ in the weighted sum preserves each layer's relative feature scale. After aggregation, $\mathbf{h}_l$ passes into the sublayer's standard PreNorm (`input_layernorm` or `pre_mlp_layernorm`).
3. **Why must the pseudo-query vectors $\mathbf{w}_l$ be zero-initialized?**
   Initializing every $\mathbf{w}_l = \mathbf{0}$ ensures that $\mathbf{w}_l^\top \operatorname{RMSNorm}(\mathbf{k}_i) = 0$ across all sources $i$ at step 0, so Softmax weights reduce cleanly to a uniform average $\alpha_{i \to l} = 1/l$. This gives the model smooth equal-weight averaging at initialization and prevents random queries from amplifying activation variance and destabilizing early training.

### 2.3 Scaling Bottlenecks of Full AttnRes

From a pure FLOPs standpoint, sequence lengths $T$ reach tens of thousands to millions while model depth $L$ sits around $10^2$, so Full AttnRes's $O(L^2 d)$ arithmetic cost per token is negligible compared to main-path GEMMs. In small-scale training without activation checkpointing or pipeline parallelism, all previous layer outputs already remain resident in GPU memory for backpropagation, so Full AttnRes adds almost no memory overhead.

At large-scale distributed pre-training, however, **activation checkpointing** and **pipeline parallelism (PP)** are standard:

- With activation checkpointing enabled, standard residual networks discard finished intermediate outputs and recompute them on demand during the backward pass. Full AttnRes must keep all $L$ sublayer outputs live throughout, pushing memory footprint to $O(Ld)$ along depth.
- With pipeline parallelism enabled, every layer in a downstream stage needs access to historical outputs from all earlier stages, causing cross-stage point-to-point communication volume to grow to $O(Ld)$ as well.

Local kernel fusion can reduce single-GPU memory traffic, but it cannot remove the cross-stage $O(Ld)$ communication wall. That bottleneck directly motivates Block AttnRes.

## 3. Block AttnRes: Intra-Block Accumulation, Inter-Block Attention, and Systems Optimization

Block AttnRes introduces a tunable granularity between standard residuals and Full AttnRes: it retains lightweight residual addition inside each block and performs depth-wise attention only across block-level summaries. The figure below compares data flow and complexity across standard residuals, Full AttnRes, and Block AttnRes:

![Comparison of depth-wise aggregation paths and complexity across Standard PreNorm Residuals, Full AttnRes, and Block AttnRes](./assets/attnres-standard-vs-full-vs-block.svg)

### 3.1 Intra-Block Reduction and Inter-Block Attention Formulation

Partition the $L$ sublayers into $N$ contiguous blocks $\mathcal{B}_1, \dots, \mathcal{B}_N$, each containing $S = L / N$ sublayers (if $N$ does not divide $L$, the final block takes the remaining $L \bmod N$ sublayers). Inside block $n$, sublayer outputs are summed via standard residual addition into a single block representation $\mathbf{b}_n$ (`arXiv:2603.15031` Eq. 5):

$$
\mathbf{b}_n = \sum_{j \in \mathcal{B}_n} f_j(\mathbf{h}_j)
$$

Let $\mathbf{b}_n^i$ denote the partial sum of the first $i$ sublayers inside block $n$ (so $\mathbf{b}_n^S = \mathbf{b}_n$), and fix $\mathbf{b}_0 = \mathbf{h}_1$ so the token embedding is always preserved as an independent source rather than merged into the first block.

When computing the input $\mathbf{h}_l$ for the $i$-th sublayer inside block $n$, the value matrix $\mathbf{V}$ consists of all completed preceding block representations plus the current block's running partial sum (`arXiv:2603.15031` Eq. 6, `arXiv:2607.24653` Eq. 10):

$$
\mathbf{V} = \begin{cases}
\left[\mathbf{b}_0,\; \mathbf{b}_1,\; \dots,\; \mathbf{b}_{n-1}\right]^\top, & i = 1 \text{ (first sublayer in block)} \\
\left[\mathbf{b}_0,\; \mathbf{b}_1,\; \dots,\; \mathbf{b}_{n-1},\; \mathbf{b}_n^{i-1}\right]^\top, & i \ge 2 \text{ (subsequent sublayers in block)}
\end{cases}
$$

The key matrix remains $\mathbf{K} = \operatorname{RMSNorm}(\mathbf{V})$, and the Softmax weights and weighted sum follow the exact same definitions as Full AttnRes. Before the final language-modeling head, one final aggregation pools $\mathbf{b}_0$ and all $N$ completed block representations.

> [!IMPORTANT]
> **Scale alignment between intra-block partial sums and completed blocks**: At the second sublayer of a block, the partial sum $\mathbf{b}_n^1$ contains only 1 sublayer output, whereas a completed block $\mathbf{b}_{n-1}$ sums $S$ sublayer outputs, creating a multi-fold norm gap. Applying $\operatorname{RMSNorm}$ independently to every row of $\mathbf{V}$ before scoring removes this magnitude bias between completed blocks and intra-block partial sums.

With block compression, Block AttnRes lowers depth-state memory and cross-stage communication from $O(Ld)$ to $O(Nd)$, and reduces depth-attention arithmetic from $O(L^2 d)$ to $O(LNd)$. The parameter $N$ smoothly interpolates between the two extremes: $N = 1$ reduces to standard residuals with an isolated embedding source, while $N = L$ recovers Full AttnRes exactly. Empirical results in the paper show that $N \approx 8$ captures nearly all of the accuracy gain.

In Kimi K3, the backbone contains **93 Transformer layers** (69 KDA layers and 24 Gated MLA layers, totaling 186 sublayers). Every 12 Transformer layers (24 sublayers) form one AttnRes block, yielding **8 blocks** (the first 7 blocks hold 12 layers each, and the 8th holds the remaining 9 layers). Together with the isolated token embedding $\mathbf{b}_0$, the final output aggregation attends over **9 depth sources**. Kimi K3's EAGLE-3 speculative decoding draft head also reads the 1st, 4th, and final AttnRes block representations directly, concatenating and projecting them as fused low-, mid-, and high-level features (`arXiv:2607.24653` §4.1.4).

### 3.2 Pipeline-Parallel Communication and Cross-Stage Caching

Even with the number of stored states reduced to $N$, naively resending the full history of blocks at every stage transition still generates substantial redundant traffic in large clusters running interleaved 1F1B pipeline parallelism.

Suppose the pipeline has $P$ physical stages, each hosting $V$ virtual stages (for $C = PV$ total pipeline chunks), and each physical stage produces $N_p$ block representations on average. Entering chunk $j$, $j N_p$ blocks have accumulated:

- **Naive full transmission**: Sending all accumulated blocks at every boundary yields a per-token total communication volume of (`arXiv:2603.15031` Eq. 7):
  $$
  \mathrm{Comm}_{\mathrm{naive}} = \sum_{j=1}^{C-1} j N_p d = \frac{C(C-1)}{2} N_p d
  $$
  Peak per-transition transfer grows as $O(C)$ with the total number of chunks.
- **Cross-stage caching**: Each physical rank executes virtual stages $v = 1, 2, \dots, V$ in sequence. If the physical rank caches the blocks it already received in earlier virtual stages, then for $v \ge 2$, the upstream stage only needs to transmit the incremental blocks produced since that rank's previous execution (roughly $P N_p$ blocks), reducing total per-token communication to (`arXiv:2603.15031` Eq. 8):
  $$
  \mathrm{Comm}_{\mathrm{cached}} = \frac{P(P-1)}{2} N_p d + (V - 1) P^2 N_p d
  $$
  Peak boundary communication drops from $O(C)$ to $O(P)$—a $V\times$ reduction—and overlaps cleanly with compute during steady-state 1F1B scheduling, with backpropagation reusing the same cache layout. Because each block is stored once per physical rank and inter-block attention intermediates are freed under activation checkpointing, per-layer activation memory stays roughly on par with standard residuals. The paper reports under **4%** end-to-end training overhead with PP enabled (and negligible overhead without PP).

The diagram below traces the complete Block AttnRes data flow across depth blocking, cross-stage incremental caching in PP, and two-phase inference memory amortization:

![Block AttnRes depth blocking, cross-stage incremental pipeline caching, and two-phase inference data flow](./assets/block-attnres-pp-memory-flow.svg)

### 3.3 Two-Phase Inference Scheduling and Long-Context Prefill Memory Control

At inference time, the bottleneck shifts from cross-node communication to single-GPU HBM memory bandwidth. If every layer independently read all cached block representations, each layer would scan $N$ blocks, incurring $O(LN)$ total reads.

Exploiting the fact that pseudo-queries $\mathbf{w}_l$ are input-independent, `arXiv:2603.15031` §4.2 introduces **Two-Phase Computation** (Algorithm 1):

1. **Phase 1 (Batched inter-block attention)**: Upon entering block $n$, stack the pseudo-queries of all $S$ sublayers in the block into a single query matrix $\mathbf{Q} = [\mathbf{w}_l]_{l \in \mathcal{B}_n} \in \mathbb{R}^{S \times d}$ and run one batched matrix computation against the cached block bank $\mathbf{K}, \mathbf{V} = [\mathbf{b}_0; \dots; \mathbf{b}_{n-1}]$. This produces each sublayer's unnormalized cross-block output $\mathbf{o}_l^{(1)}$ alongside its Softmax statistics (running maximum $m_l^{(1)}$ and exponential sum $\ell_l^{(1)}$), amortizing what would have been $S$ passes over the block cache into a single read.
2. **Phase 2 (Sequential intra-block attention + Online Softmax merge)**: Execute sublayers sequentially inside the block. The first sublayer ($i = 1$) outputs $\mathbf{h}_l = \mathbf{o}_l^{(1)} / \ell_l^{(1)}$ directly. Each subsequent sublayer ($i \ge 2$) computes single-source statistics $(\mathbf{o}_l^{(2)}, m_l^{(2)}, \ell_l^{(2)})$ against only the current partial sum $\mathbf{b}_n^{i-1}$, then merges both paths element-wise via Online Softmax:
   $$
   m_l = \max\!\left(m_l^{(1)},\; m_l^{(2)}\right), \qquad \mathbf{h}_l = \frac{e^{m_l^{(1)} - m_l}\,\mathbf{o}_l^{(1)} + e^{m_l^{(2)} - m_l}\,\mathbf{o}_l^{(2)}}{e^{m_l^{(1)} - m_l}\,\ell_l^{(1)} + e^{m_l^{(2)} - m_l}\,\ell_l^{(2)}}
   $$
   Because this merge is purely element-wise, it fuses directly into adjacent residual additions or PreNorm kernels without extra HBM round-trips.

The table below summarizes per-token, per-layer residual memory I/O from `arXiv:2603.15031` Table 1 (excluding I/O inside $f_l$; typical configuration $L = 128, N = 8, S = L / N = 16$):

| Residual Mechanism (Two-Phase Inference) | Phase Breakdown | Read I/O / Layer | Write I/O / Layer | Symbolic Total | Typical Value ($L=128, N=8, S=16$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Standard Residual (PreNorm) | Residual Merge | $2d$ | $d$ | $3d$ | $3d$ |
| Full AttnRes | Phase 1 (amortized) + Phase 2 | $(N-1)d + (S-1)d$ | $d + d$ | $(S + N)d$ | $24d$ |
| Block AttnRes | Phase 1 (amortized) + Phase 2 | $\frac{N}{S}d + 3d$ | $d + d$ | $(\frac{N}{S} + 5)d$ | $5.5d$ |

Block AttnRes cuts per-layer residual I/O from $24d$ (Full AttnRes) down to $5.5d$—only $2.5d$ above standard residuals ($3d$). Combined with partial overlap between Phase 1 and the first sublayer's compute, end-to-end inference latency overhead stays under **2%** on typical workloads.

Long-context prefill also requires bounding peak block-cache memory. For a 128K sequence with $N = 8$ blocks, storing all $N \cdot T \cdot d$ block elements on a single GPU takes roughly `15 GB`. The paper mitigates this by **sharding the block cache along the sequence dimension across the $P$ tensor-parallel (TP) ranks**: Phase 1 runs independently on each rank's local sequence shard, while the Phase 2 Online Softmax merge folds directly into the standard TP `Reduce-Scatter` and `All-Gather` path. This sharding cuts per-GPU peak memory for the 128K example to roughly `1.9 GB`; combining it with `16K` Chunked Prefill drives the extra memory below **`0.3 GB`**.

## 4. Open-Source Implementation: Official Logic vs. Megatron-LM Kimi K3

To connect the equations to production training code, we walk through the Block AttnRes implementation under `megatron/bridge/models/kimi/kimi_k3/modeling/` in `NVIDIA/Megatron-LM` commit `09de1a2`. It is mathematically equivalent to the reference pseudocode in `MoonshotAI/Attention-Residuals` (commit `85e2231`) while filling in numerical precision, activation checkpointing, and PP boundary packing.

### 4.1 FP32 Weight Fusion and Key-Normalized Aggregation

In `megatron/bridge/models/kimi/kimi_k3/modeling/ops.py`, `attn_res_aggregate` performs a single cross-block attention aggregation:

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

Three engineering details stand out here:

1. **Full FP32 reduction**: `rows` is cast to `float32` for normalization, scoring, Softmax, and weighted summation, converting back to the original dtype only right before the sublayer PreNorm (`output_norm`). This avoids BF16 rounding drift across depth-wise sums.
2. **Fusing the RMSNorm scale with the pseudo-query**: Since $\mathbf{w}_l^\top \big(\boldsymbol{\gamma} \odot \hat{\mathbf{k}}_i\big) = (\boldsymbol{\gamma} \odot \mathbf{w}_l)^\top \hat{\mathbf{k}}_i$, the code multiplies `score_norm.weight` and `score_proj.weight` element-wise into a single vector `score_weight`, eliminating an intermediate tensor writeback.
3. **Normalized keys, raw-magnitude values**: `normalized` is used strictly to compute `scores`, while the weighted sum multiplies the unnormalized `rows_float`. The aggregated result `mixed` is then passed to the sublayer's `input_layernorm` or `pre_mlp_layernorm` (for the final output aggregation, `output_norm` is `nn.Identity()`, followed by the model's `final_norm`).

### 4.2 Side-Effect-Free State Passing and Block-Boundary Partitioning

The didactic pseudocode in `MoonshotAI/Attention-Residuals` stores block history in a Python `list` mutated in place via `blocks.append(...)`. In production Megatron-LM training, mutating an external list in place breaks deterministic replay under activation checkpointing (`checkpoint`). Accordingly, `megatron/bridge/models/kimi/kimi_k3/modeling/stack.py` and `pipeline.py` represent depth state explicitly as two immutable tensors `(prefix, bank)`:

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

Cross-referencing `stack.py` and `kimi_k3_config.py` makes the exact execution order at block boundaries clear (using Kimi K3's `block_size = 12`):

- **Entering Transformer layer 0 (`source_index = 0`)**: `bank` is empty (0 rows) and `prefix` holds the token embedding $\mathbf{h}_1$. The attention sublayer skips cross-block aggregation and runs `input_layernorm(prefix)` directly; `block_start = True` then appends $\mathbf{h}_1$ to `bank` as $\mathbf{b}_0$ and resets `prefix` to this layer's attention output to start block 1.
- **Entering Transformer layers 12, 24, …, 84**: `prefix` holds the completed block representation $\mathbf{b}_n$ accumulated over all 24 sublayers of the previous block. The attention sublayer first calls `aggregate_fn(prefix, bank)` over $[\mathbf{b}_0, \dots, \mathbf{b}_{n-1}, \mathbf{b}_n]$; `block_start = True` then commits $\mathbf{b}_n$ into `bank` and re-initializes `prefix` with the current attention output to begin the next block.
- **Cross-stage PP transfer**: `KimiK3TransformerConfig` sets `variable_seq_lengths = True` because the bank row count `num_rows = (layer_idx + block_size - 1) // block_size` grows with depth across PP stage boundaries. `pack_stage_boundary` packs `(prefix, bank)` into a single contiguous tensor of width `(1 + num_rows) * hidden_size`, with shapes negotiated dynamically at each stage boundary. In `Megatron-LM` commit `09de1a2`, the Kimi K3 Bridge does not yet enable virtual pipeline stages (`virtual_pipeline_model_parallel_size is None`); enabling interleaved virtual pipelines ($V > 1$) requires adding the local rank-level caching and incremental transfer from Section 3.2.

## 5. Empirical Results, Ablations, and Engineering Trade-offs

### 5.1 Scaling Laws and 48B Pre-Training Dynamics

In `arXiv:2603.15031` §5.1, the authors evaluate the PreNorm baseline, Block AttnRes ($N = 8$), and Full AttnRes across five MoE scales (`194M` to `528M` active parameters, `38.7B` to `119.0B` training tokens, `8192` context length) using hyperparameters tuned strictly for the baseline, fitting the power law $\mathcal{L} = A \cdot C^{-\alpha}$ (compute $C$ in PFLOP/s-days):

| Variant | Power-Law Fit | 194M Active Val Loss | 436M Active Val Loss | 528M Active Val Loss |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (PreNorm) | $1.891 \times C^{-0.057}$ | `1.931` | `1.766` | `1.719` |
| Block AttnRes ($N = 8$) | $1.870 \times C^{-0.058}$ | `1.909` | `1.746` | `1.693` |
| Full AttnRes | $1.865 \times C^{-0.057}$ | `1.899` | `1.737` | `1.692` |

At `5.6` PFLOP/s-days, Block AttnRes reaches a validation loss of `1.692` versus `1.714` for the baseline—matching what the baseline achieves only with roughly **1.25×** more training compute. At the 528M active scale, the gap between Block AttnRes (`1.693`) and Full AttnRes (`1.692`) narrows to `0.001`.

At larger scale on Kimi Linear 48B (3B active parameters, 27 Transformer layers / 54 sublayers, 6 sublayers per block forming 9 blocks + embedding, 1.4T tokens across two pre-training stages, `arXiv:2603.15031` §5.2):

- **Training dynamics**: In the PreNorm baseline, per-layer output magnitudes climb monotonically with depth while gradient norms spike in the earliest layers. With Block AttnRes, output magnitudes reset via selective aggregation at each block boundary into a bounded periodic profile, and gradient norms remain much more balanced across depth.
- **Downstream benchmarks**: Block AttnRes matches or outperforms the same-recipe baseline across every benchmark, with the largest gains on multi-step reasoning and code generation (Table 3):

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

`arXiv:2603.15031` §5.3 isolates each component's contribution on a 16-Transformer-layer model (436M active parameter group, Table 4):

| Ablation Variant | 16-Layer Val Loss | Key Observation |
| :--- | :---: | :--- |
| Baseline (PreNorm) | `1.766` | Fixed equal-weight residual accumulation |
| DenseFormer | `1.767` | Input-independent static scalar cross-layer weights; no gain |
| SWA (recent 8 layers + embedding only) | `1.764` | Local window alone barely helps; long-range depth retrieval matters |
| Full AttnRes | `1.737` | Static pseudo-query + RMSNorm key + Softmax |
| ↳ Input-dependent dynamic query | `1.731` | Drops loss by another `0.006`, but adds $d^2$ projection and breaks two-phase batching |
| ↳ Input-independent learnable scalars | `1.749` | Loses content-based selection; loss rises by `0.012` |
| ↳ Replace Softmax with Sigmoid | `1.741` | Removes competition across sources; weakens selectivity |
| ↳ Remove key-side RMSNorm | `1.743` | High-norm layers dominate scores; degrades quality |
| Block AttnRes ($S = 4$) | `1.746` | Cuts memory and communication to $O(Nd)$ while retaining most gains |
| ↳ Multi-head depth attention ($H = 16$) | `1.752` | Per-channel independent selection performs worse; layer relevance is largely channel-consistent |
| ↳ Remove key-side RMSNorm | `1.750` | Scale mismatch between full blocks and partial sums hurts loss |

Sweeping block size $S$ (Fig. 6) shows validation loss stays flat around `1.745–1.748` for $S \in \{2, 4, 8\}$, degrading gradually toward the baseline only at $S = 16$ and $32$. Visualizing the learned attention weights $\alpha_{i \to l}$ (Fig. 8) reveals three consistent patterns:

- **Local backbone plus long-range skips**: The immediate predecessor still receives the largest weight (strong diagonal), while mid-to-deep layers exhibit clear off-diagonal concentrations corresponding to learned skip connections.
- **Persistent embedding retention**: Source $0$ ($\mathbf{b}_0 = \mathbf{h}_1$) retains non-zero weight all the way through the network, most prominently at attention sublayer inputs.
- **Sublayer specialization**: Pre-Attention inputs draw from a broader depth receptive field, whereas Pre-MLP inputs focus more tightly on recent representations—matching the division of labor between routing/aggregation in attention and local transformation in MLPs.

### 5.3 Practical Adoption Boundaries and Engineering Checklist

When deciding whether to integrate Block AttnRes into a training and serving stack, consider the following boundaries:

1. **Depth-width aspect ratio vs. decoding latency**: In a fixed-compute ($\approx 6.5 \times 10^{19}$ FLOPs) and fixed-active-parameter ($\approx 2.3 \times 10^8$) architecture sweep, the PreNorm baseline peaks at $d_{\mathrm{model}} / L_b \approx 60$ (loss `1.847`), whereas AttnRes shifts the optimum toward a deeper, narrower $d_{\mathrm{model}} / L_b \approx 45$ (loss `1.802`). Even so, the paper notes that adding layers lengthens the serial critical path of autoregressive decoding; production sizing still needs to balance validation loss against decoding latency rather than pushing depth blindly.
2. **Depth threshold**: For shallow models with a dozen or so layers where PreNorm dilution is mild, standard residuals are already stable and the engineering overhead of cross-stage state packing and two-phase kernels pays off less. Once depth reaches dozens to ~100 layers (such as 48B with 54 sublayers or Kimi K3 with 93 layers / 186 sublayers), the gains in gradient balance and cross-layer retrieval become much clearer.
3. **Four implementation details to get right**:
   - **Initialization**: Strictly zero-initialize every pseudo-query vector $\mathbf{w}_l$, initialize `score_norm` weights to all $1$s, and keep reduction in FP32.
   - **Checkpointing compatibility**: Under activation checkpointing, pass and return `(prefix, bank)` as explicit immutable tensors instead of mutating a container in place, which breaks replay state. When `distribute_saved_activations` is enabled, keep `prefix` separate from the persistently saved `bank` (see `Megatron-LM` `stack.py` lines 298–303).
   - **Pipeline schedule alignment**: Single-virtual-stage PP can transfer `(prefix, bank)` directly via dynamic-width packing. Under interleaved virtual pipelines ($V > 1$), implement physical-rank block caching and incremental sends so boundary traffic does not scale linearly with $V$.
   - **Long-context inference**: At 128K context and beyond, shard the block cache along the sequence dimension across the TP group and combine it with Chunked Prefill; otherwise the extra $N \cdot T \cdot d$ cache will quickly crowd out the KV Cache memory budget.

## References

1. Kimi Team (Guangyu Chen, Yu Zhang, Jianlin Su, et al.). **[Attention Residuals](https://arxiv.org/abs/2603.15031)**. arXiv:2603.15031, 2026. — Introduces Full AttnRes and Block AttnRes, cross-stage pipeline caching, two-phase inference scheduling, scaling laws, and 48B pre-training ablations.
2. Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**. arXiv:2607.24653, 2026. — Presents Kimi K3's three-axis scaling architecture and its 93-layer backbone partitioned into 8 twelve-layer AttnRes blocks (9 sources including the token embedding).
3. Moonshot AI. **[MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals)** (commit `85e2231`, 2026). — Official AttnRes repository with PyTorch-style reference pseudocode.
4. NVIDIA. **[NVIDIA/Megatron-LM — Kimi K3 Modeling](https://github.com/NVIDIA/Megatron-LM/tree/09de1a2/megatron/bridge/models/kimi/kimi_k3)** (commit `09de1a2`, 2026). — Open-source training implementation of `attn_res_aggregate`, `KimiK3Layer`/`KimiK3Stack`, and `pack_stage_boundary` in Megatron-LM.
5. Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. **[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)**. CVPR 2016 / arXiv:1512.03385. — Foundational work on identity-mapping residual connections.
6. Ruibin Xiong et al. **[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)**. ICML 2020 / arXiv:2002.04745. — Analyzes differences between PreNorm and PostNorm in gradient propagation and deep-layer activation scale.
7. Maxim Milakov, Natalia Gimelshein. **[Online Normalizer Calculation for Softmax](https://arxiv.org/abs/1805.02867)**. arXiv:1805.02867, 2018. — Online Softmax algorithm used by Block AttnRes two-phase inference to merge inter-block and intra-block attention.
8. Matteo Pagliardini, Daniele Paliotta, Martin Jaggi, François Fleuret. **[DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging](https://arxiv.org/abs/2402.02622)**. arXiv:2402.02622, 2024. — Static scalar cross-layer weighting baseline used to isolate the effect of input-dependent depth attention.
