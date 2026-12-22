---
title: "MoE Parallelism: TP Extend EP and Independent ETP Design from Arithmetic Intensity to Dual Grids"
subtitle: "Tracing Roofline degradation and redundant collectives in fine-grained MoE expert layers to Megatron-LM's dual parallel grids, token dispatch pipeline, and engineering boundaries"
keywords: ["MoE", "Expert Parallelism", "Tensor Parallelism", "Megatron", "All-to-All"]
summary: "Applying the attention layer's Tensor Parallelism directly to fine-grained MoE expert layers narrows expert weights, pushes GEMM arithmetic intensity below the Roofline ridge, and adds extra All-Gather and Reduce-Scatter traffic. Grounded in NVIDIA/Megatron-LM mainline source code, this article breaks down TP Extend EP, the independent ETP dual-grid topology, the All-to-All dispatch path, and practical selection boundaries."
sourceUpdated: "2026-12-19"
---

In dense LLM training, Tensor Parallelism (TP) and Sequence Parallelism (SP) evenly shard both attention projections and feed-forward networks (FFNs) along the hidden dimension across high-bandwidth intra-node interconnects. Once training moves to Mixture-of-Experts (MoE) architectures, attention layers remain dense large matrices, whereas routed expert FFNs have shifted heavily toward fine-grained splitting. If the expert layer simply inherits the attention layer's TP degree on top of Expert Parallelism (EP), each individual expert's weight matrices become very narrow while two additional intra-expert collective rounds are added to the forward and backward paths.

In practice, dropping TP sharding in the expert layer and folding the attention layer's TP process dimension into an expanded EP domain is commonly referred to as **TP Extend EP**. In `NVIDIA/Megatron-LM` mainline, this strategy is expressed uniformly through an independent expert tensor parallel size (`--expert-tensor-parallel-size`, or `ETP`), expert model parallel size (`--expert-model-parallel-size`, or `EP`), and sequence parallelism (`--sequence-parallel`, or `SP`). All source paths, argument constraints, and communication semantics below are verified against `NVIDIA/Megatron-LM` mainline commit `417f81c` (2026-12-19).

## 1. Root Cause: Why Slicing Experts with TP Slows Down Fine-Grained MoE

### 1.1 Matrix Scale Gap Between Dense FFNs and Fine-Grained Experts

In dense transformers, the intermediate dimension $d_{\mathrm{ff}}$ of a SwiGLU FFN is typically $2.5\times$ to $4\times$ the hidden size $H$ (for instance, $H = 8192$ with $d_{\mathrm{ff}} = 28672$). After sharding with $\mathrm{TP} = 8$, each GPU still holds a column-parallel output width of $2 d_{\mathrm{ff}} / 8 = 7168$ and a row-parallel input width of $d_{\mathrm{ff}} / 8 = 3584$. Both dimensions remain in the thousands, keeping Tensor Core GEMM compute density high so that intra-node communication is easily hidden behind large matrix multiplications.

Modern large-scale MoE models split a wide FFN into hundreds of fine-grained experts while increasing the number of active experts $k$ per token:

- **DeepSeek-V3** (arXiv:2412.19437): hidden size $H = 7168$, $N_r = 256$ routed experts, $k = 8$ active routed experts per token, and a per-expert intermediate size of only $d_{\mathrm{ff}}^{\mathrm{moe}} = 2048$ (giving `fc1` output width $2 d_{\mathrm{ff}}^{\mathrm{moe}} = 4096$ and `fc2` input width $2048$ under SwiGLU).
- **Qwen3-235B-A22B**: hidden size $H = 4096$, $N_r = 128$ routed experts, $k = 8$ active experts per token, and a per-expert intermediate size of just $d_{\mathrm{ff}}^{\mathrm{moe}} = 1536$.

If the expert layer inherits the attention layer's $\mathrm{TP} = 8$ (i.e., $\mathrm{ETP} = 8$), DeepSeek-V3's per-expert `fc2` weight matrix is sliced down to $K_2 = d_{\mathrm{ff}}^{\mathrm{moe}} / 8 = 256$, and Qwen3-235B-A22B drops all the way to $1536 / 8 = 192$. Shrinking weight dimensions this sharply triggers two hardware bottlenecks at once: arithmetic intensity falls below the Roofline ridge point, and Grouped GEMM tiles become fragmented.

### 1.2 Arithmetic Intensity Dropping Below the Roofline Ridge and Grouped GEMM Fragmentation

For a single BF16 (element size $b = 2$ bytes) matrix multiplication $\mathbf{A}_{M \times K} \mathbf{B}_{K \times N} = \mathbf{C}_{M \times N}$, the ideal zero-reread arithmetic intensity (AI) is the ratio of total floating-point operations to total memory traffic across the input, weight, and output matrices:

$$
\mathrm{AI}(M, K, N) = \frac{2 M K N}{b\,(M K + K N + M N)} = \frac{1}{\frac{1}{N} + \frac{1}{M} + \frac{1}{K}} \quad (\text{BF16},\; b = 2)
$$

This shows that whenever any single dimension among $M$, $K$, or $N$ becomes small, arithmetic intensity is capped by the smallest dimension. Taking NVIDIA H100 SXM5 as the baseline ($\approx 989\text{ TFLOPS}$ BF16 Tensor Core peak compute and $3.35\text{ TB/s}$ HBM3 bandwidth), the hardware Roofline ridge point is:

$$
\mathrm{Ridge}_{\mathrm{H100,BF16}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2\text{ FLOP/Byte}
$$

Consider a typical single-microbatch scenario training DeepSeek-V3 routed MoE layers on 64 GPUs: each data-parallel (DP) microbatch contains $T_{\mathrm{dp}} = 4096$ tokens, and the attention layer runs with $\mathrm{TP} = 8$ and Sequence Parallelism (SP), so each GPU enters the MoE layer holding $T_{\mathrm{local}} = T_{\mathrm{dp}} / \mathrm{TP} = 512$ tokens. Assuming balanced routing, compare the per-expert GEMM shapes and arithmetic intensities of two equal-memory configurations:

1. **Conventional stacking ($\mathrm{TP} = 8,\; \mathrm{ETP} = 8,\; \mathrm{EP} = 8$)**: Each GPU owns $N_{\mathrm{local}} = 256 / 8 = 32$ experts, storing $1/8$ of each expert's weights. After `A2A(EP)` and `All-Gather(ETP)`, each local expert receives $M = (512 \times 8 / 32) \times 8 = 1024$ tokens.
   - `fc1` shape $(1024, 7168) \times (7168, 512)$: $\mathrm{AI}_1 \approx 325.8\text{ FLOP/Byte}$, barely above the ridge point.
   - `fc2` shape $(1024, 256) \times (256, 7168)$: $\mathrm{AI}_2 \approx 199.1\text{ FLOP/Byte}$, **below the H100 ridge point**, degrading into the HBM memory-bandwidth-bound regime while the reduction dimension $K_2 = 256$ spans only a few Tensor Core pipeline slices.
2. **TP Extend EP ($\mathrm{TP} = 8,\; \mathrm{ETP} = 1,\; \mathrm{EP} = 64$)**: Each GPU owns $N_{\mathrm{local}} = 256 / 64 = 4$ **complete** experts. After `A2A(EP=64)`, each expert still receives $M = 512 \times 8 / 4 = 1024$ tokens, but its weight matrices remain unsharded.
   - `fc1` shape $(1024, 7168) \times (7168, 4096)$: $\mathrm{AI}_1 \approx 735.2\text{ FLOP/Byte}$ ($2.26\times$ higher).
   - `fc2` shape $(1024, 2048) \times (2048, 7168)$: $\mathrm{AI}_2 \approx 623.3\text{ FLOP/Byte}$ ($3.13\times$ higher), solidly compute-bound.

Beyond single-expert arithmetic intensity, Grouped GEMM task granularity improves simultaneously. For the same total FLOPs, conventional stacking splits per-GPU work into 32 narrow GEMMs, whereas TP Extend EP consolidates it into 4 full-width GEMMs, reducing per-group metadata overhead and tail wave quantization waste.

### 1.3 Communication Accounting: Stacked ETP Collectives vs. EP Routing

Beyond compute granularity, slicing experts with TP directly inflates activation communication volume. In Megatron-Core's `MoEAlltoAllTokenDispatcher`, each GPU first replicates and permutes its local $T_{\mathrm{local}}$ tokens by Top-$k$ into $T_{\mathrm{local}} k$ expert inputs, then runs a Dispatch `All-to-All` across the EP group. When $\mathrm{ETP} > 1$, GPUs in the same `expt_tp` group jointly hold weight slices of the same experts, forcing an extra `All-Gather(ETP)` on the `A2A(EP)` output before expert compute and a `Reduce-Scatter(ETP)` afterward, followed by the Combine `All-to-All`.

Under uniform routing, the two forward activation communication volumes per GPU per layer are:

$$
V_{\mathrm{A2A}} = 2\,\frac{\mathrm{EP}-1}{\mathrm{EP}}\,T_{\mathrm{local}}\,k\,H\,b
$$

$$
V_{\mathrm{ETP}} = 2\,(\mathrm{ETP}-1)\,T_{\mathrm{local}}\,k\,H\,b
$$

The factor of $2$ accounts for forward Dispatch and Combine (or `All-Gather` and `Reduce-Scatter`). Because `All-Gather(ETP)` and `Reduce-Scatter(ETP)` act on tensors already expanded by Top-$k$, their volume scales by both $k$ and $(\mathrm{ETP} - 1)$. Plugging in the 64-GPU DeepSeek-V3 parameters above ($T_{\mathrm{local}} = 512,\; k = 8,\; H = 7168,\; b = 2\text{ B}$, base block $T_{\mathrm{local}} k H b = 56.0\text{ MB}$):

- Conventional stacking ($\mathrm{ETP} = 8,\; \mathrm{EP} = 8$): bidirectional `A2A(EP)` moves $98.0\text{ MB}$, while the extra `AG(ETP) + RS(ETP)` moves $2 \times 7 \times 56.0 = 784.0\text{ MB}$, bringing forward per-layer traffic to $882.0\text{ MB/GPU}$.
- TP Extend EP ($\mathrm{ETP} = 1,\; \mathrm{EP} = 64$): $V_{\mathrm{ETP}} = 0$, leaving only bidirectional `A2A(EP=64)` at $2 \times \frac{63}{64} \times 56.0 = 110.25\text{ MB/GPU}$—an $87.5\%$ reduction in total traffic.

The physical domain breakdown is even more telling. On an 8-GPU-per-node cluster, the conventional `EP = 8` group has stride 8, so all 7 peers are inter-node, producing $2 \times \frac{7}{8} \times 56.0 = 98.0\text{ MB/GPU}$ of cross-node RDMA traffic. Expanding `EP` to 64 under TP Extend EP yields 63 peers: 7 sit inside local NVLink and 56 sit across the other 7 nodes. The cross-node fraction remains $56 / 64 = 7 / 8$, keeping total inter-node RDMA bytes unchanged at $98.0\text{ MB/GPU}$, while intra-node NVLink traffic plunges from $784.0\text{ MB}$ to $12.25\text{ MB}$.

## 2. Core Mechanism: TP Extend EP and Dual-Grid Topology with Independent ETP

### 2.1 From Legacy `--moe-extended-tp` to Independent `--expert-tensor-parallel-size`

To avoid confusion over community terminology, it helps to separate two opposite features:

- **Legacy `--moe-extended-tp` (extended expert TP)**: Merged into Megatron-LM in May 2024 (commits `e61c3841` / `30d08d8f`), targeting coarse-grained MoE models with very large individual experts. It sliced a single expert's weights further across $\mathrm{TP} \times \mathrm{EP}$ to fit oversized experts in memory; it is no longer maintained as a standalone flag on latest mainline.
- **TP Extend EP (folding TP into EP)**: Targets fine-grained MoE models. Attention layers and the router retain `TP + SP`, while the expert layer stops sharding individual experts and absorbs the former TP process dimension into a wider EP domain, letting GPUs within the same TP group each hold different complete experts.

In latest `NVIDIA/Megatron-LM` mainline (`417f81c`), this strategy needs no special-case flag—it is expressed natively by a decoupled **dual parallel grid**. Users configure `--tensor-model-parallel-size` (`TP`) and `--sequence-parallel` (`SP`) for attention and dense layers, and independently set `--expert-tensor-parallel-size` (`ETP`) and `--expert-model-parallel-size` (`EP`) for expert layers. Explicitly passing `--expert-tensor-parallel-size 1` and expanding `--expert-model-parallel-size` to $\mathrm{EP} \times \mathrm{TP}$ automatically constructs the exact TP Extend EP topology.

### 2.2 Dual-Grid Conservation Constraints and Rank Mapping

Let total cluster GPUs be $W$ and pipeline parallel size be $\mathrm{PP}$. In `megatron/core/parallel_state.py`, Megatron-Core builds two factorizations over the exact same set of physical GPUs (omitting the optional GTP rematerialization axis here):

1. **Dense / Attention Grid**: Governs embeddings, attention, LayerNorm, routers, and shared experts, satisfying:
   $$
   W = \mathrm{TP} \times \mathrm{CP} \times \mathrm{DP} \times \mathrm{PP}
   $$
2. **Routed Expert Grid**: Governs routed expert weights, token dispatch, and expert gradient reduction, where $\mathrm{CP}$ collapses to 1 and defines an independent expert data parallel degree $\mathrm{EDP}$:
   $$
   W = \mathrm{ETP} \times \mathrm{EP} \times \mathrm{EDP} \times \mathrm{PP}, \qquad \mathrm{EDP} = \frac{W}{\mathrm{ETP} \times \mathrm{EP} \times \mathrm{PP}}
   $$

Because pipeline stage boundaries must align strictly across both grids (`parallel_state.py:L1116` asserts that both grids produce identical `pp` process groups), holding $\mathrm{PP}$ fixed yields the cross-grid conservation equation:

$$
\mathrm{TP} \times \mathrm{CP} \times \mathrm{DP} = \mathrm{ETP} \times \mathrm{EP} \times \mathrm{EDP}
$$

When $\mathrm{CP} = 1$, this simplifies to $\mathrm{TP} \times \mathrm{DP} = \mathrm{ETP} \times \mathrm{EP} \times \mathrm{EDP}$. Dropping $\mathrm{ETP}$ from $\mathrm{TP}$ to $1$ frees a factor of $\mathrm{TP}$ ranks that can only go to one of two places:

- **Fold into `EP` (TP Extend EP)**: Set $\mathrm{EP}' = \mathrm{EP} \times \mathrm{TP}$ while keeping $\mathrm{EDP}$ constant. Per-GPU expert weight memory and tokens per expert $M$ stay unchanged, while gaining full-width GEMMs and zero ETP collectives.
- **Fold into `EDP` (keep EP intra-node)**: Keep $\mathrm{EP}$ fixed and set $\mathrm{EDP}' = \mathrm{EDP} \times \mathrm{TP}$. The `EP` axis sits innermost at stride 1 inside NVLink so cross-node traffic is strictly expert gradients, but each GPU must hold $\mathrm{TP}\times$ as many local experts and per-expert token count $M$ shrinks by $\mathrm{TP}\times$.

Under the default rank ordering `order="tp-cp-ep-dp-pp"` (innermost to outermost from left to right, so the leftmost dimension has rank stride 1), consider 16 GPUs (2 nodes × 8 GPUs) with 16 routed experts and fixed attention parallelism $\mathrm{TP} = 4, \mathrm{DP} = 4, \mathrm{CP} = 1, \mathrm{PP} = 1$:

- **Conventional stacking ($\mathrm{ETP} = 4,\; \mathrm{EP} = 4,\; \mathrm{EDP} = 1$)**: Innermost `expt_tp` takes stride 1, so Ranks `0..3` share the 4 slices of `E0–E3`, and `EP` groups have stride 4 (`{0,4,8,12}`, etc.).
- **TP Extend EP ($\mathrm{ETP} = 1,\; \mathrm{EP} = 16,\; \mathrm{EDP} = 1$)**: Innermost `expt_tp` collapses to 1, and `EP` directly takes over contiguous stride-1 ranks. The 4 GPUs from each original `TP` group become 4 contiguous `EP` ranks following $\mathrm{ep\_rank}_{\text{new}} = \mathrm{ep\_rank}_{\text{old}} \times \mathrm{TP} + \mathrm{tp\_rank}$, with each of the 16 GPUs holding 1 complete expert `E0` through `E15`.

![Comparison of MoE dual parallel grid topologies: conventional TPxEP stacking vs. TP Extend EP (ETP=1) physical rank and weight sharding layout on a 16-GPU, 2-node cluster](./assets/moe-tp-vs-etp-grid-topology.svg)

## 3. End-to-End Execution Path and Megatron-Core Source Walkthrough

Executing an independent `ETP` dual grid end to end across forward, backward, and optimizer steps requires coordinating four subsystems: process-group initialization, the SP-to-router sequence handoff, conditional communication branches in the Token Dispatcher, and expert weight sharding with `expt_dp` gradient scaling.

### 3.1 Constructing Process Groups: `RankGenerator` and `HyperCommGrid`

Inside `initialize_model_parallel()` in `megatron/core/parallel_state.py` (`417f81c`), Megatron-Core first creates the dense-domain `token_rank_generator` from `TP/CP/DP/PP`, then falls back to `expert_tensor_parallel_size = tensor_model_parallel_size` only when omitted by the user, derives `expert_data_parallel_size`, and instantiates a separate `expert_decoder_rank_generator`:

```python title="megatron/core/parallel_state.py (417f81c, L1065-L1120 abridged)"
token_rank_generator = RankGenerator(
    tp=tensor_model_parallel_size,
    ep=1,
    dp=data_parallel_size,
    pp=pipeline_model_parallel_size,
    cp=context_parallel_size,
    order=decoder_order,
    rank_offset=rank_offset,
    gtp_remat=gtp_remat_size,
)

if expert_tensor_parallel_size is None:
    expert_tensor_parallel_size = tensor_model_parallel_size
expert_tensor_model_pipeline_parallel_size = (
    expert_tensor_parallel_size
    * expert_model_parallel_size
    * pipeline_model_parallel_size
    * expert_gtp_remat_size
)
expert_data_parallel_size = world_size // expert_tensor_model_pipeline_parallel_size

expert_decoder_rank_generator = RankGenerator(
    tp=expert_tensor_parallel_size,
    ep=expert_model_parallel_size,
    dp=expert_data_parallel_size,
    pp=pipeline_model_parallel_size,
    cp=1,
    order=expert_order,
    rank_offset=rank_offset,
    gtp_remat=expert_gtp_remat_size,
)

assert token_rank_generator.get_ranks("pp") == expert_decoder_rank_generator.get_ranks("pp")
```

Next, `initialize_model_parallel()` derives all expert-side process groups from `expert_decoder_rank_generator` (`parallel_state.py:L1612-L1707`) and bundles them into a `ProcessGroupCollection` passed down to downstream modules:

| Process Group Field (`ProcessGroupCollection`) | Dimension Spec | Primary Role |
| :--- | :--- | :--- |
| `pg_collection.ep` | `ep` | Dispatch / Combine `All-to-All` inside `MoEAlltoAllTokenDispatcher` |
| `pg_collection.expt_tp` | `tp` (i.e., `ETP`) | Intra-expert weight sharding, `AG(ETP)`, and `RS(ETP)` (degenerates to single-GPU no-op when `ETP = 1`) |
| `pg_collection.tp_ep` | `tp-ep` | Global metadata aggregation for `num_local_tokens_per_expert`, and `allgather` dispatcher comm domain |
| `pg_collection.expt_dp` | `dp` (i.e., `EDP`) | Expert gradient reduction and distributed optimizer sharding domain |

In the newer `megatron/core/hyper_comm_grid.py` (`417f81c`), this dual-view abstraction is generalized into `HyperCommGrid.register_view(name, shape, dim_names, shared_dims)`, allowing multiple factorized views over the same contiguous rank range while automatically verifying at registration time that shared dimensions (such as `pp`) share identical group membership across views.

### 3.2 Sequence Parallelism Handoff from Attention to the Router

There is an easily overlooked prerequisite for the dual-grid design: **when `TP > 1` is active in attention layers during MoE training, `--sequence-parallel` (`SP`) must be enabled**.

The reason comes down to tensor semantics at the layer boundary:

1. Without SP, the attention layer's trailing `RowParallelLinear` performs `All-Reduce(TP)`, leaving every GPU in the `TP` group with an **identical** copy of the full sequence $[S, B, H]$. When the MoE layer enters `ETP = 1` with `TP` folded into `EP`, all $\mathrm{TP}$ duplicated copies of the same tokens would enter the router independently and get routed and computed $\mathrm{TP}$ times across the expanded `EP` domain.
2. With SP enabled, the attention layer ends with `Reduce-Scatter(TP)`, so each GPU keeps only its non-overlapping sequence shard $[S / \mathrm{TP}, B, H]$. In `megatron/core/transformer/moe/moe_layer.py`, forward training explicitly guards this invariant:

```python title="megatron/core/transformer/moe/moe_layer.py (417f81c, L810-L814)"
if self.training and self.attn_tp_group.size() > 1 and not self.config.sequence_parallel:
    raise ValueError(
        "During training, performance may degrade if MoE and tensor parallelism"
        "are enabled without also enabling sequence parallelism."
    )
```

The router itself does not require cross-GPU tensor sharding. In `megatron/core/transformer/moe/router.py:L125`, router weights and biases stay replicated across GPUs but are tagged with the `sequence_parallel` attribute (`setattr(self.weight, 'sequence_parallel', self.config.sequence_parallel)`):

- In the forward pass, each GPU independently computes gating scores, Top-$k$ selection, and probability normalization on its local sequence shard $[S / \mathrm{TP}, B, H]$, requiring no extra `All-Gather` or `Split` between Attention and MoE.
- In the backward pass, because each `TP` rank processed only $1/\mathrm{TP}$ of the sequence, Megatron-Core reads the `sequence_parallel=True` tag and automatically runs `All-Reduce` on the router weight gradients across the `TP` group to keep replicated router parameters strictly in sync.

### 3.3 Token Dispatch and Cross-ETP Communication: `MoEAlltoAllTokenDispatcher`

Once the router outputs local `probs` and boolean `routing_map`, control moves to `MoEAlltoAllTokenDispatcher` (`megatron/core/transformer/moe/token_dispatcher.py`). The reason `ETP = 1` eliminates intra-expert TP collectives is straightforward: `MoETokenDispatcher.__init__` (`L95-L100`) explicitly binds `self.tp_group` to `pg_collection.expt_tp` rather than the attention layer's `pg_collection.tp`.

The full forward path consists of 7 ordered stages (`token_dispatcher.py:L395-L403, L721-L851`):

1. **`preprocess`**: Counts local tokens routed to each expert (`num_local_tokens_per_expert`), aggregates counts across `tp_ep_group`, and computes `input_splits`, `output_splits`, and `output_splits_tp` for `All-to-All`.
2. **`dispatch_preprocess` (Permutation 1)**: Permutes and expands local $[T_{\mathrm{local}}, H]$ tokens by target expert into $[T_{\mathrm{local}} k, H]$.
3. **`token_dispatch`**: Runs variable-length `all_to_all` over `self.ep_group` to send tokens and routing probabilities to their target expert ranks.
4. **`dispatch_postprocess`**: Only when `self.tp_size > 1` (i.e., $\mathrm{ETP} > 1$), calls `gather_from_sequence_parallel_region` on `expt_tp`; if the rank holds multiple local experts (`num_local_experts > 1`), runs a second permutation (`sort_chunks_by_idxs`) ordered by local expert ID.
5. **Expert forward compute**: Executes `TEGroupedMLP` (`fc1` → activation → `fc2`) and multiplies by routing probabilities.
6. **`combine_preprocess`**: Reverses the local-expert permutation; only when `self.tp_size > 1` ($\mathrm{ETP} > 1$), calls `reduce_scatter_to_sequence_parallel_region` over `expt_tp` to reduce partial sums from the sharded `fc2`.
7. **`token_combine` and `combine_postprocess`**: Runs the reverse `all_to_all` over `self.ep_group` and `unpermute`s back to the sequence-sharded shape $[S/\mathrm{TP}, B, H]$, feeding directly into the next decoder layer's residual connection and `All-Gather(TP)`.

The core communication branches in `token_dispatcher.py` look like this:

```python title="megatron/core/transformer/moe/token_dispatcher.py (417f81c, L721-L851 abridged)"
# 1. token_dispatch: send permuted tokens and probs across the EP group
global_input_tokens = all_to_all(
    self.ep_group, permutated_local_input_tokens, self.output_splits, self.input_splits
)
global_probs = all_to_all(
    self.ep_group, permuted_probs, self.output_splits, self.input_splits
)

# 2. dispatch_postprocess: self.tp_size == expt_tp.size()
# Skipped entirely when ETP = 1, eliminating all intra-expert All-Gather traffic
if self.tp_size > 1:
    output_split_sizes = None if self.output_splits_tp is None else self.output_splits_tp.tolist()
    global_input_tokens = gather_from_sequence_parallel_region(
        global_input_tokens, group=self.tp_group, output_split_sizes=output_split_sizes
    )
    global_probs = gather_from_sequence_parallel_region(
        global_probs, group=self.tp_group, output_split_sizes=output_split_sizes
    )

# ... local expert Grouped GEMM (fc1 -> act -> fc2) ...

# 3. combine_preprocess: skipped directly when ETP = 1 (no Reduce-Scatter)
if self.tp_size > 1:
    input_split_sizes = None if self.output_splits_tp is None else self.output_splits_tp.tolist()
    hidden_states = reduce_scatter_to_sequence_parallel_region(
        hidden_states.to(self.probs.dtype), group=self.tp_group, input_split_sizes=input_split_sizes
    ).to(hidden_states.dtype)

# 4. token_combine: gather expert outputs back across the EP group
permutated_local_input_tokens = all_to_all(
    self.ep_group, hidden_states, self.input_splits, self.output_splits
)
```

Comparing both dataflows alongside the quantitative accounting below makes the dual structural benefit of `ETP = 1` clear: skipping both `expt_tp` collectives while restoring full weight widths in the intermediate Grouped GEMM.

![Single-layer MoE forward execution path, communication volume breakdown, and per-expert GEMM arithmetic intensity comparison (64-GPU DeepSeek-V3 routed experts, BF16)](./assets/moe-etp-dispatch-comm-roofline.svg)

> [!NOTE] Communication Boundary Between the `alltoall` and `allgather` Dispatchers
> Alongside `MoEAlltoAllTokenDispatcher`, Megatron-Core also provides `MoEAllGatherTokenDispatcher` (`token_dispatcher.py:L252-L385`). The latter runs `All-Gather` across `tp_ep_group` on **unexpanded** hidden states (one-way volume $(\mathrm{ETP}\cdot\mathrm{EP} - 1)\,T_{\mathrm{local}} H b$) and `Reduce-Scatter` on combine/backward. When $\mathrm{EP}$ is very small and $\mathrm{ETP}\cdot\mathrm{EP} \le k$, running `All-Gather` before Top-$k$ expansion avoids sending the same token multiple times to different experts; however, at large expanded EP (such as $\mathrm{EP} = 64 \gg k = 8$), `All-Gather` traffic balloons to $\frac{\mathrm{EP}}{k} = 8\times$ that of `All-to-All`, so large-EP setups must use `alltoall` or a `flex` dispatcher backed by DeepEP / NCCL-EP.

### 3.4 Expert Weight Sharding, Gradient Scaling, and Distributed Optimizer Sharding

Beyond token dispatch, expert parameter construction and gradient reduction also follow `expt_tp` and `expt_dp` throughout:

1. **Weight sharding and disabling implicit TP collectives**: In `megatron/core/transformer/moe/experts.py` (`TEGroupedMLP.__init__`, `L315-L363`) and `megatron/core/extensions/transformer_engine.py` (`TEGroupedLinear.__init__`, `L3270-L3305`), both `linear_fc1` and `linear_fc2` read `tp_size` from `pg_collection.expt_tp`:
   - Column-parallel `linear_fc1` shards the output dimension to `output_size // tp_size`;
   - Row-parallel `linear_fc2` shards the input dimension to `input_size // tp_size`;
   - Implicit Transformer Engine TP collectives are disabled (`parallel_mode = None`) so the Token Dispatcher owns all communication;
   - When `ETP = 1`, `tp_size = 1`, keeping `fc1` and `fc2` at full width and unlocking `TEGroupedMLP`'s operator fusion path (`experts.py:L593` explicitly requires `self.tp_group.size() == 1` to enable TE Op Fuser fused SwiGLU).

2. **Gradient reduction domain and scaling correction**: In `megatron/core/distributed/distributed_data_parallel.py` (`L326-L352, L862-L867`), DDP separates parameters into dedicated buckets via `is_expert_parallel = not getattr(param, 'allreduce', True)`:
   - Non-expert parameters reduce gradients across `intra_dp_cp_group` (size $\mathrm{DP} \times \mathrm{CP}$);
   - Expert parameters reduce gradients across `intra_expt_dp_group` (size $\mathrm{EDP}$);
   - Because the global loss is averaged across all $\mathrm{DP} \times \mathrm{CP}$ data shards, when `average_in_collective=True` (dividing by group size inside the collective), expert gradients are only divided by $\mathrm{EDP}$ rather than $\mathrm{DP} \times \mathrm{CP}$, making them $\frac{\mathrm{DP}\cdot\mathrm{CP}}{\mathrm{EDP}}\times$ too large. DDP applies an explicit correction factor:

```python title="megatron/core/distributed/distributed_data_parallel.py (417f81c, L326-L352 abridged)"
if self.ddp_config.average_in_collective:
    gradient_scaling_factor = 1.0
    expert_gradient_scaling_factor = self.expt_dp_group.size() / self.dp_cp_group.size()
else:
    data_parallel_world_size = self.dp_cp_group.size()
    gradient_scaling_factor = 1.0 / data_parallel_world_size
    expert_gradient_scaling_factor = (
        1.0 / data_parallel_world_size
    ) * expert_gtp_correction
```

3. **Distributed optimizer state sharding**: In `megatron/core/optimizer/distrib_optimizer.py` (`L738-L770`), with Distributed Optimizer (ZeRO-1 semantics) enabled, FP32 main weights and Adam first/second moments are sharded over `dp_cp_group` for non-expert parameters and over `expert_data_parallel_world_size` (i.e., $\mathrm{EDP}$) for expert parameters. Thus, for a fixed GPU count, folding $\mathrm{TP}$ into $\mathrm{EP}$ (keeping $\mathrm{EDP}$ constant) preserves the baseline expert optimizer memory footprint; folding $\mathrm{TP}$ into $\mathrm{EDP}$ instead shards optimizer states finer, but multiplies the BF16 expert parameter replicas stored per GPU.

## 4. Quantitative Comparison and Engineering Boundaries

### 4.1 Comparing Three Configurations on 64-GPU Fine-Grained MoE

Returning to Section 1's 64-GPU (8 nodes × 8 H100 SXM5) DeepSeek-V3 routed MoE setup ($H = 7168,\; d_{\mathrm{ff}}^{\mathrm{moe}} = 2048,\; N_r = 256,\; k = 8,\; \mathrm{TP} = 8,\; \mathrm{DP} = 8,\; \mathrm{CP} = 1,\; \mathrm{PP} = 1,\; T_{\mathrm{dp}} = 4096,\; T_{\mathrm{local}} = 512$, BF16), the table below compares three representative parallel configurations side by side:

| Metric (Per Layer, Per GPU) | A. Conventional Stacking (`ETP=8, EP=8, EDP=1`) | B. TP Extend EP (`ETP=1, EP=64, EDP=1`) | C. Disable ETP Only, Intra-Node EP (`ETP=1, EP=8, EDP=8`) |
| :--- | :---: | :---: | :---: |
| Local experts per GPU $N_{\mathrm{local}}$ | 32 ($1/8$ shard each) | 4 (full weights) | 32 (full weights) |
| Routed tokens per expert $M$ | 1024 | 1024 | 128 |
| `fc1` GEMM shape & AI (FLOP/B) | $(1024, 7168) \times (7168, 512)$ · `325.8` | $(1024, 7168) \times (7168, 4096)$ · `735.2` | $(128, 7168) \times (7168, 4096)$ · `122.0` |
| `fc2` GEMM shape & AI (FLOP/B) | $(1024, 256) \times (256, 7168)$ · `199.1` (bound) | $(1024, 2048) \times (2048, 7168)$ · `623.3` | $(128, 2048) \times (2048, 7168)$ · `118.5` (bound) |
| Per-layer expert BF16 weight memory | 336.0 MB | 336.0 MB | 2688.0 MB ($8\times$) |
| Forward inter-node RDMA traffic | 98.0 MB (7 peers) | 98.0 MB (56 peers) | 0.0 MB (intra-node EP) |
| Forward intra-node NVLink traffic | 784.0 MB (ETP AG+RS) | 12.25 MB (intra-node A2A) | 98.0 MB (intra-node A2A) |
| Total per-layer forward comm volume | 882.0 MB | 110.25 MB ($-87.5\%$) | 98.0 MB ($-88.9\%$) |

Comparing B and C yields an important practical takeaway: **merely setting `--expert-tensor-parallel-size 1` without expanding `EP` (Option C) is not equivalent to TP Extend EP**. Although Option C shrinks `EP = 8` back inside a single node's NVLink and removes inter-node `All-to-All`, per-GPU expert parameter memory jumps $8\times$ (across 58 routed MoE layers, BF16 weights alone take roughly $152\text{ GB}$, exceeding single-GPU HBM without FSDP2/ZeRO-3 sharding). Worse, without widening `EP` or having `AG(ETP)` aggregate tokens, average tokens per expert $M$ plunges from 1024 to 128, dragging both `fc1` and `fc2` down into the $\approx 120\text{ FLOP/Byte}$ memory-bandwidth-bound zone.

Only when `ETP = 1` is paired with folding `TP` into `EP` (Option B) do you preserve both the per-GPU memory baseline and the per-expert batch size $M$, restoring compute-bound GEMMs while eliminating $784\text{ MB}$ of intra-node ETP collectives.

### 4.2 When Not to Push ETP Down to 1

TP Extend EP pays off clearly for fine-grained MoE, but blindly forcing `ETP = 1` and expanding `EP` without bound can regress performance in four situations—where retaining $\mathrm{ETP} > 1$ or using a hybrid grid (such as $\mathrm{ETP} = 2,\; \mathrm{EP} = 32$) is preferable:

1. **Coarse-grained oversized experts hitting memory caps**: If a model has few total experts (e.g., 8 or 16) with very large $d_{\mathrm{ff}}^{\mathrm{moe}}$ exceeding $14336$ or $28672$, `EP` is hard-capped by expert count ($\mathrm{EP} \le N_r$). A single expert's weights and activations may exceed single-GPU memory, while slicing by `ETP = 2` or `4` still leaves matrix widths in the thousands—making moderate `ETP` the right choice.
2. **Inter-node RDMA small-message fan-out and latency sensitivity**: As the table shows, Options B and A send the same $98.0\text{ MB/GPU}$ over inter-node RDMA, yet each GPU's inter-node peer count grows from 7 to 56, shrinking each point-to-point chunk to $1/8$ its original size. With small microbatches (e.g., $T_{\mathrm{dp}} = 1024$, $T_{\mathrm{local}} = 128$) or weak inter-node congestion control, fine-grained RDMA latency can erase compute gains. Production clusters typically pair large EP with Node-Limited Routing (capping each token to at most $M \le 4$ nodes) or hierarchical `All-to-All` that aggregates over NVLink before inter-node forwarding (such as DeepEP).
3. **Too few local experts amplifying load-imbalance tails**: Under dropless training, layer latency is dictated by the most overloaded GPU. Holding 32 experts per GPU smooths out transient routing spikes statistically within each GPU; shrinking to 1–4 experts per GPU exposes every hot expert directly as a GPU-level straggler, making high-quality load balancing (such as auxiliary-loss-free dynamic bias updates) mandatory.
4. **Large microbatches saturating local compute on weak inter-node fabrics**: If the workload supports very large microbatches (keeping per-expert $M > 512$ even at small `EP`) combined with FSDP2 weight sharding across `EDP`, Option C's approach—confining `EP` within intra-node NVLink and shifting all cross-node traffic to prefetchable, overlap-friendly `EDP` weight/gradient collectives—can outperform massive cross-node `EP` on weak RDMA networks.

## 5. Related Reading on Syscrafts

Grid layout, load balancing, and architectural dimensionality reduction are tightly coupled in distributed MoE training. These companion articles explore the neighboring pieces:

- **[VeOmni's FSDP2 and EP Composition: DeviceMesh Ordering and the `ep_outside` Tradeoff](/post/veomni-fsdp2-ep-devicemesh-design)**: Contrasts Megatron-Core's static 3D/ETP grid with PyTorch-native FSDP2 + EP dual `DeviceMesh` layouts, examining how to pin `EP` inside high-bandwidth intra-node links while moving parameter-sharding collectives across nodes for overlap.
- **[DeepSeek-V3 Auxiliary-Loss-Free Load Balancing: Dynamic Bias Updates and Megatron-LM Implementation](/post/deepseek-v3-auxiliary-loss-free-moe-balancing)**: Details the essential companion mechanisms for scaling to large `EP`—how auxiliary-loss-free dynamic bias balancing and Node-Limited Routing suppress hot-expert stragglers and cross-node fan-out.
- **[Latent MoE Architecture and Training Stabilization: From Latent Communication Compression to Kimi K3](/post/latent-moe-architecture-and-stability)**: Once `ETP = 1` eliminates redundant tensor-parallel traffic, remaining MoE communication cost concentrates on the hidden dimension $H$ in `All-to-All`; this post explains how latent-space projection compresses `All-to-All` bandwidth directly.

## References

1. NVIDIA Megatron-LM Team. **[NVIDIA/Megatron-LM Mainline Source Code (`417f81c`)](https://github.com/NVIDIA/Megatron-LM/tree/417f81c937755c03e781a27fdb5b7ab2a17512f9)**. GitHub, 2026-12-19. — Primary source baseline verified for dual parallel grids (`parallel_state.py`, `hyper_comm_grid.py`), `MoEAlltoAllTokenDispatcher` (`token_dispatcher.py`), `TEGroupedMLP` (`experts.py`, `transformer_engine.py`), and DDP/DistributedOptimizer expert gradient scaling.
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Provides the fine-grained MoE specification ($H=7168,\; d_{\mathrm{ff}}^{\mathrm{moe}}=2048,\; 256$ experts with top-$8$ routing) and large-scale pre-training practices for cross-node EP and Node-Limited Routing.
3. Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro. **[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)**. arXiv:2205.05198, 2022. — Introduces Sequence Parallelism alongside Tensor Parallelism, forming the foundation for handing off directly from Attention `TP` to MoE `ETP = 1`.
4. Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. **[GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)**. arXiv:2006.16668, 2020. — Establishes large-scale MoE Expert Parallelism (EP) and the `All-to-All` Token Dispatch / Combine communication pattern.
