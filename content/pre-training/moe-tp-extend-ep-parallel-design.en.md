---
title: "MoE Parallelism: TP Extend EP and Independent ETP Dual-Grid Design"
subtitle: "Roofline degradation under expert TP, Megatron-LM dual parallel grids, token dispatch collectives, and selection boundaries"
keywords: ["MoE", "Expert Parallelism", "Tensor Parallelism", "Megatron", "All-to-All"]
summary: "Applying attention-layer Tensor Parallelism to fine-grained MoE experts narrows expert weights, drops GEMM arithmetic intensity below the Roofline ridge, and adds All-Gather and Reduce-Scatter traffic. Based on NVIDIA/Megatron-LM mainline source code, this article explains TP Extend EP, the independent ETP dual-grid topology, the All-to-All dispatch path, and practical boundaries."
sourceUpdated: "2026-12-29"
---

In dense LLM training, Tensor Parallelism (TP) and Sequence Parallelism (SP) shard attention projections and feed-forward networks (FFNs) across intra-node links. In Mixture-of-Experts (MoE) pre-training, attention layers stay dense and wide, while routed expert FFNs split into many small experts. If the expert layer inherits the attention layer's TP degree on top of Expert Parallelism (EP), expert weights become very narrow. That stacking also adds two extra intra-expert collective rounds on both the forward and backward paths.

Dropping TP sharding in the expert layer and folding the attention TP dimension into an expanded EP domain is called **TP Extend EP**. In `NVIDIA/Megatron-LM` mainline, three independent flags express this layout: `--expert-tensor-parallel-size` (`ETP`), `--expert-model-parallel-size` (`EP`), and `--sequence-parallel` (`SP`). All source paths, argument constraints, and communication semantics below come from `NVIDIA/Megatron-LM` mainline commit `417f81c` (2026-12-19).

## 1. Root Cause: Why Slicing Experts With TP Slows Down Fine-Grained MoE

### 1.1 Matrix Scale Gap Between Dense FFNs and Fine-Grained Experts

In dense models, a SwiGLU FFN intermediate width $d_{\mathrm{ff}}$ is typically $2.5\times$ to $4\times$ the hidden size $H$ (for example, $H = 8192$ and $d_{\mathrm{ff}} = 28672$). Under $\mathrm{TP} = 8$, each GPU still holds a column-parallel output width of $2 d_{\mathrm{ff}} / 8 = 7168$ and a row-parallel input width of $d_{\mathrm{ff}} / 8 = 3584$. Both widths remain in the thousands, keeping Tensor Core GEMM density high enough to hide intra-node communication.

Large MoE models split a wide FFN into hundreds of fine-grained experts while raising active experts $k$ per token.

DeepSeek-V3 (`arXiv:2412.19437`) uses hidden size $H = 7168$, $N_r = 256$ routed experts, and $k = 8$ active routed experts per token. Its per-expert intermediate size is only $d_{\mathrm{ff}}^{\mathrm{moe}} = 2048$, giving SwiGLU `fc1` output width $2 d_{\mathrm{ff}}^{\mathrm{moe}} = 4096$ and `fc2` input width $2048$.

Qwen3-235B-A22B uses hidden size $H = 4096$, $N_r = 128$ routed experts, and $k = 8$ active experts per token. Its per-expert intermediate size is only $d_{\mathrm{ff}}^{\mathrm{moe}} = 1536$.

If the expert layer inherits $\mathrm{TP} = 8$ ($\mathrm{ETP} = 8$), DeepSeek-V3's per-expert `fc2` width shrinks to $K_2 = d_{\mathrm{ff}}^{\mathrm{moe}} / 8 = 256$. Qwen3-235B-A22B shrinks further to $1536 / 8 = 192$. This sharp drop triggers two hardware bottlenecks: arithmetic intensity falls below the Roofline ridge, and Grouped GEMM tiles fragment.

### 1.2 Arithmetic Intensity Below the Roofline Ridge and Grouped GEMM Fragmentation

Consider a BF16 matrix multiply $\mathbf{A}_{M \times K} \mathbf{B}_{K \times N} = \mathbf{C}_{M \times N}$ with $b = 2$ bytes per element. Its ideal zero-reread arithmetic intensity (AI) divides total FLOPs by input, weight, and output bytes:

$$
\mathrm{AI}(M, K, N) = \frac{2 M K N}{b\,(M K + K N + M N)} = \frac{1}{\frac{1}{N} + \frac{1}{M} + \frac{1}{K}} \quad (\text{BF16},\; b = 2)
$$

Whenever any single dimension among $M$, $K$, or $N$ turns small, that smallest dimension caps arithmetic intensity. On an NVIDIA H100 SXM5 ($\approx 989\text{ TFLOPS}$ BF16 Tensor Core peak and $3.35\text{ TB/s}$ HBM3 bandwidth), the Roofline ridge point is:

$$
\mathrm{Ridge}_{\mathrm{H100,BF16}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2\text{ FLOP/Byte}
$$

Consider one microbatch of DeepSeek-V3 routed MoE layers on 64 GPUs. Each data-parallel (DP) microbatch holds $T_{\mathrm{dp}} = 4096$ tokens. With $\mathrm{TP} = 8$ and SP in attention, each GPU enters MoE with $T_{\mathrm{local}} = T_{\mathrm{dp}} / \mathrm{TP} = 512$ tokens. Assuming balanced routing, compare per-expert GEMM shapes and arithmetic intensity under two equal-memory layouts.

#### Conventional Stacking (TP=8, ETP=8, EP=8)

Each GPU holds $N_{\mathrm{local}} = 256 / 8 = 32$ experts, storing $1/8$ of each expert's weights. After `A2A(EP)` and `All-Gather(ETP)`, each local expert receives $M = (512 \times 8 / 32) \times 8 = 1024$ tokens.

- `fc1` has shape $(1024, 7168) \times (7168, 512)$, reaching $\mathrm{AI}_1 \approx 325.8\text{ FLOP/Byte}$, barely above the ridge point.
- `fc2` has shape $(1024, 256) \times (256, 7168)$, dropping to $\mathrm{AI}_2 \approx 199.1\text{ FLOP/Byte}$, **below the H100 ridge point**. It becomes HBM memory-bound, and $K_2 = 256$ spans only a few Tensor Core pipeline slices.

#### TP Extend EP (TP=8, ETP=1, EP=64)

Each GPU holds $N_{\mathrm{local}} = 256 / 64 = 4$ **complete** experts. After `A2A(EP=64)`, each expert still receives $M = 512 \times 8 / 4 = 1024$ tokens, with full unsharded weights.

- `fc1` has shape $(1024, 7168) \times (7168, 4096)$, reaching $\mathrm{AI}_1 \approx 735.2\text{ FLOP/Byte}$ ($2.26\times$ higher).
- `fc2` has shape $(1024, 2048) \times (2048, 7168)$, reaching $\mathrm{AI}_2 \approx 623.3\text{ FLOP/Byte}$ ($3.13\times$ higher), solidly compute-bound.

Grouped GEMM granularity improves at the same time. For identical total FLOPs, conventional stacking splits GPU work into 32 narrow GEMMs. TP Extend EP consolidates that work into 4 full-width GEMMs, reducing per-group metadata and tail wave quantization waste.

### 1.3 Communication Volume: Stacked ETP Collectives vs. EP Routing

Slicing experts with TP also increases activation communication directly. In Megatron-Core's `MoEAlltoAllTokenDispatcher`, each GPU expands and permutes its $T_{\mathrm{local}}$ tokens by Top-$k$ into $T_{\mathrm{local}} k$ expert inputs, then runs Dispatch `All-to-All` over EP. When $\mathrm{ETP} > 1$, GPUs in one `expt_tp` group hold slices of the same experts. The dispatcher must therefore run `All-Gather(ETP)` on the `A2A(EP)` output before expert compute, `Reduce-Scatter(ETP)` afterward, and then Combine `All-to-All`.

Under uniform routing, the two forward activation communication volumes per GPU per layer are:

$$
V_{\mathrm{A2A}} = 2\,\frac{\mathrm{EP}-1}{\mathrm{EP}}\,T_{\mathrm{local}}\,k\,H\,b
$$

$$
V_{\mathrm{ETP}} = 2\,(\mathrm{ETP}-1)\,T_{\mathrm{local}}\,k\,H\,b
$$

The factor of $2$ counts forward Dispatch and Combine (or `All-Gather` and `Reduce-Scatter`). Because `All-Gather(ETP)` and `Reduce-Scatter(ETP)` operate on Top-$k$-expanded tensors, their volume scales by both $k$ and $(\mathrm{ETP} - 1)$. Using the 64-GPU DeepSeek-V3 parameters above ($T_{\mathrm{local}} = 512,\; k = 8,\; H = 7168,\; b = 2\text{ B}$), one base block is $T_{\mathrm{local}} k H b = 56.0\text{ MB}$.

Under conventional stacking ($\mathrm{ETP} = 8,\; \mathrm{EP} = 8$), bidirectional `A2A(EP)` moves $98.0\text{ MB}$. Extra `AG(ETP) + RS(ETP)` moves $2 \times 7 \times 56.0 = 784.0\text{ MB}$, bringing forward traffic to $882.0\text{ MB/GPU}$ per layer.

Under TP Extend EP ($\mathrm{ETP} = 1,\; \mathrm{EP} = 64$), $V_{\mathrm{ETP}} = 0$. Only bidirectional `A2A(EP=64)` remains at $2 \times \frac{63}{64} \times 56.0 = 110.25\text{ MB/GPU}$, cutting total traffic by $87.5\%$.

Breaking traffic down by interconnect makes the difference clear. On an 8-GPU-per-node cluster, conventional `EP = 8` uses stride 8, so all 7 peers sit on remote nodes ($2 \times \frac{7}{8} \times 56.0 = 98.0\text{ MB/GPU}$ of RDMA). Expanding `EP` to 64 creates 63 peers: 7 sit on local NVLink and 56 sit on the other 7 nodes. The cross-node fraction stays $56 / 64 = 7 / 8$, keeping RDMA unchanged at $98.0\text{ MB/GPU}$, while NVLink traffic drops from $784.0\text{ MB}$ to $12.25\text{ MB}$.

## 2. Core Mechanism: TP Extend EP and Independent ETP Dual Grids

### 2.1 Legacy `--moe-extended-tp` vs. Independent `--expert-tensor-parallel-size`

Two similarly named features in community discussions act in opposite directions and must stay distinct.

Legacy `--moe-extended-tp` (extended expert TP) landed in Megatron-LM in May 2024 (commits `e61c3841` / `30d08d8f`) for coarse-grained MoE models with oversized experts. It sharded one expert across $\mathrm{TP} \times \mathrm{EP}$ to fit weights in memory, and latest mainline no longer keeps it as a standalone flag.

TP Extend EP (folding TP into EP) targets fine-grained MoE models. Attention layers and the router keep `TP + SP`, while the expert layer drops intra-expert sharding and folds the TP dimension into a wider EP domain. GPUs that shared a TP group now hold distinct complete experts.

In `NVIDIA/Megatron-LM` mainline (`417f81c`), a decoupled **dual parallel grid** expresses this natively without a dedicated flag. Users set `--tensor-model-parallel-size` (`TP`) and `--sequence-parallel` (`SP`) for attention and dense layers, and set `--expert-tensor-parallel-size` (`ETP`) and `--expert-model-parallel-size` (`EP`) separately for experts. Passing `--expert-tensor-parallel-size 1` and widening `--expert-model-parallel-size` to $\mathrm{EP} \times \mathrm{TP}$ builds the exact TP Extend EP topology.

### 2.2 Dual-Grid Conservation Constraints and Rank Mapping

Let total cluster GPUs be $W$ and pipeline parallel size be $\mathrm{PP}$. In `megatron/core/parallel_state.py`, Megatron-Core builds two factorizations over the same physical GPUs (omitting the optional GTP rematerialization axis).

#### Dense / Attention Grid

This grid covers embeddings, attention, LayerNorm, routers, and shared experts:

$$
W = \mathrm{TP} \times \mathrm{CP} \times \mathrm{DP} \times \mathrm{PP}
$$

#### Routed Expert Grid

This grid covers routed expert weights, token dispatch, and expert gradient reduction. Here $\mathrm{CP}$ collapses to 1 and defines an independent expert data parallel size $\mathrm{EDP}$:

$$
W = \mathrm{ETP} \times \mathrm{EP} \times \mathrm{EDP} \times \mathrm{PP}, \qquad \mathrm{EDP} = \frac{W}{\mathrm{ETP} \times \mathrm{EP} \times \mathrm{PP}}
$$

Pipeline stage boundaries must match across both grids (`parallel_state.py:L1116` asserts identical `pp` groups). Holding $\mathrm{PP}$ fixed gives the cross-grid conservation equation:

$$
\mathrm{TP} \times \mathrm{CP} \times \mathrm{DP} = \mathrm{ETP} \times \mathrm{EP} \times \mathrm{EDP}
$$

When $\mathrm{CP} = 1$, this simplifies to $\mathrm{TP} \times \mathrm{DP} = \mathrm{ETP} \times \mathrm{EP} \times \mathrm{EDP}$. Lowering $\mathrm{ETP}$ from $\mathrm{TP}$ to $1$ frees a factor of $\mathrm{TP}$ ranks with two possible targets.

The first target folds those ranks into `EP` (TP Extend EP): set $\mathrm{EP}' = \mathrm{EP} \times \mathrm{TP}$ and hold $\mathrm{EDP}$ fixed. Per-GPU expert memory and tokens per expert $M$ stay unchanged, while GEMMs regain full width and ETP collectives drop to zero.

The second target folds those ranks into `EDP` (keeping EP intra-node): hold $\mathrm{EP}$ fixed and set $\mathrm{EDP}' = \mathrm{EDP} \times \mathrm{TP}$. `EP` stays innermost at stride 1 over NVLink so inter-node links carry only expert gradients. However, each GPU must store $\mathrm{TP}\times$ more local experts, and per-expert tokens $M$ shrink by $\mathrm{TP}\times$.

Default ordering uses `order="tp-cp-ep-dp-pp"`, ordered innermost to outermost from left to right so the leftmost dimension has stride 1. Consider 16 GPUs (2 nodes × 8 GPUs), 16 routed experts, and fixed attention layout $\mathrm{TP} = 4, \mathrm{DP} = 4, \mathrm{CP} = 1, \mathrm{PP} = 1$.

In conventional stacking ($\mathrm{ETP} = 4,\; \mathrm{EP} = 4,\; \mathrm{EDP} = 1$), innermost `expt_tp` takes stride 1. Ranks `0..3` share the 4 slices of `E0–E3`, and `EP` groups take stride 4 (`{0,4,8,12}`, and so on).

In TP Extend EP ($\mathrm{ETP} = 1,\; \mathrm{EP} = 16,\; \mathrm{EDP} = 1$), `expt_tp` collapses to 1 and `EP` takes contiguous stride-1 ranks. The 4 GPUs from each original `TP` group become 4 contiguous `EP` ranks via $\mathrm{ep\_rank}_{\text{new}} = \mathrm{ep\_rank}_{\text{old}} \times \mathrm{TP} + \mathrm{tp\_rank}$, with each GPU holding one complete expert from `E0` to `E15`.

![Comparison of MoE dual parallel grid topologies: conventional TPxEP stacking vs. TP Extend EP (ETP=1) physical rank and weight sharding layout on a 16-GPU, 2-node cluster](./assets/moe-tp-vs-etp-grid-topology.svg)

## 3. End-to-End Execution Path and Megatron-Core Implementation

Running an independent `ETP` dual grid across forward, backward, and optimizer steps coordinates four subsystems. These are process-group initialization, the SP-to-router handoff, conditional branches in the Token Dispatcher, and expert sharding with `expt_dp` gradient scaling.

### 3.1 Constructing Process Groups: `RankGenerator` and `HyperCommGrid`

Inside `initialize_model_parallel()` in `megatron/core/parallel_state.py` (`417f81c`), Megatron-Core first builds the dense `token_rank_generator` from `TP/CP/DP/PP`. It falls back to `expert_tensor_parallel_size = tensor_model_parallel_size` only when omitted by the user. It then computes `expert_data_parallel_size` and instantiates `expert_decoder_rank_generator`:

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

Next, `initialize_model_parallel()` derives all expert process groups from `expert_decoder_rank_generator` (`parallel_state.py:L1612-L1707`) and packs them into `ProcessGroupCollection`:

| Process Group Field (`ProcessGroupCollection`) | Dimension Spec | Primary Role |
| :--- | :--- | :--- |
| `pg_collection.ep` | `ep` | Dispatch / Combine `All-to-All` inside `MoEAlltoAllTokenDispatcher` |
| `pg_collection.expt_tp` | `tp` (i.e., `ETP`) | Intra-expert weight sharding, `AG(ETP)`, and `RS(ETP)` (degenerates to single-GPU no-op when `ETP = 1`) |
| `pg_collection.tp_ep` | `tp-ep` | Global metadata aggregation for `num_local_tokens_per_expert`, and `allgather` dispatcher comm domain |
| `pg_collection.expt_dp` | `dp` (i.e., `EDP`) | Expert gradient reduction and distributed optimizer sharding domain |

In `megatron/core/hyper_comm_grid.py` (`417f81c`), `HyperCommGrid.register_view(name, shape, dim_names, shared_dims)` generalizes this dual-view pattern. It registers multiple factorized views over one contiguous rank range and verifies at registration time that shared dimensions (such as `pp`) hold identical group memberships.

### 3.2 Sequence Parallelism Handoff From Attention to the Router

The dual-grid layout has one mandatory requirement: **when `TP > 1` is active in attention during MoE training, `--sequence-parallel` (`SP`) must be enabled**. This follows from tensor semantics at the layer boundary.

Without SP, the attention layer's `RowParallelLinear` runs `All-Reduce(TP)`, leaving every GPU in the `TP` group with an identical copy of $[S, B, H]$. When MoE enters `ETP = 1` with `TP` folded into `EP`, all $\mathrm{TP}$ duplicate copies would enter the router and be routed and computed $\mathrm{TP}$ times.

With SP enabled, attention ends with `Reduce-Scatter(TP)`, so each GPU keeps only its disjoint sequence shard $[S / \mathrm{TP}, B, H]$. `megatron/core/transformer/moe/moe_layer.py` enforces this check in forward training:

```python title="megatron/core/transformer/moe/moe_layer.py (417f81c, L810-L814)"
if self.training and self.attn_tp_group.size() > 1 and not self.config.sequence_parallel:
    raise ValueError(
        "During training, performance may degrade if MoE and tensor parallelism"
        "are enabled without also enabling sequence parallelism."
    )
```

The router itself does not shard its weights across GPUs. In `megatron/core/transformer/moe/router.py:L125`, router weights and biases stay replicated across GPUs and carry the `sequence_parallel` tag (`setattr(self.weight, 'sequence_parallel', self.config.sequence_parallel)`).

In the forward pass, each GPU computes gating scores, Top-$k$ routing, and probability normalization on its local shard $[S / \mathrm{TP}, B, H]$. No extra `All-Gather` or `Split` sits between Attention and MoE.

In the backward pass, each `TP` rank processed only $1/\mathrm{TP}$ of the sequence. Megatron-Core checks `sequence_parallel=True` and runs `All-Reduce` on router gradients across the `TP` group to keep replicated weights in sync.

### 3.3 Token Dispatch and Cross-ETP Communication: `MoEAlltoAllTokenDispatcher`

After the router produces local `probs` and boolean `routing_map`, `MoEAlltoAllTokenDispatcher` (`megatron/core/transformer/moe/token_dispatcher.py`) takes over. `ETP = 1` skips intra-expert TP collectives because `MoETokenDispatcher.__init__` (`L95-L100`) binds `self.tp_group` to `pg_collection.expt_tp` rather than attention's `pg_collection.tp`.

The forward path runs 7 ordered steps (`token_dispatcher.py:L395-L403, L721-L851`):

1. In `preprocess`, the dispatcher counts local tokens per expert (`num_local_tokens_per_expert`). It aggregates counts across `tp_ep_group` to build `input_splits`, `output_splits`, and `output_splits_tp`.
2. In `dispatch_preprocess` (Permutation 1), the dispatcher permutes and expands local $[T_{\mathrm{local}}, H]$ tokens by target expert into $[T_{\mathrm{local}} k, H]$.
3. In `token_dispatch`, the dispatcher runs variable-length `all_to_all` over `self.ep_group` to send tokens and probabilities to target expert ranks.
4. In `dispatch_postprocess`, the dispatcher calls `gather_from_sequence_parallel_region` on `expt_tp` only when `self.tp_size > 1` ($\mathrm{ETP} > 1$). When `num_local_experts > 1`, it also calls `sort_chunks_by_idxs` to order chunks by local expert ID.
5. For expert forward compute, the model runs `TEGroupedMLP` (`fc1` → activation → `fc2`) and scales outputs by routing probabilities.
6. In `combine_preprocess`, the dispatcher reverses local-expert ordering. Only when `self.tp_size > 1` ($\mathrm{ETP} > 1$), it runs `reduce_scatter_to_sequence_parallel_region` over `expt_tp` to sum sharded `fc2` partials.
7. In `token_combine` and `combine_postprocess`, the dispatcher runs reverse `all_to_all` over `self.ep_group` and `unpermute`s back to $[S/\mathrm{TP}, B, H]$. The output feeds the next layer's residual connection and `All-Gather(TP)`.

The core communication branches in `token_dispatcher.py` execute as follows:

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

Comparing both dataflows and the volume breakdown below shows the dual gain of `ETP = 1`. It skips both `expt_tp` collectives and restores full weight widths inside the Grouped GEMM.

![Single-layer MoE forward execution path, communication volume breakdown, and per-expert GEMM arithmetic intensity comparison (64-GPU DeepSeek-V3 routed experts, BF16)](./assets/moe-etp-dispatch-comm-roofline.svg)

> [!NOTE] Communication Boundary Between the `alltoall` and `allgather` Dispatchers
> Alongside `MoEAlltoAllTokenDispatcher`, Megatron-Core provides `MoEAllGatherTokenDispatcher` (`token_dispatcher.py:L252-L385`). That dispatcher runs `All-Gather` across `tp_ep_group` on **unexpanded** hidden states (one-way volume $(\mathrm{ETP}\cdot\mathrm{EP} - 1)\,T_{\mathrm{local}} H b$) and `Reduce-Scatter` on combine or backward. When $\mathrm{EP}$ is very small and $\mathrm{ETP}\cdot\mathrm{EP} \le k$, running `All-Gather` before Top-$k$ expansion avoids duplicate sends to multiple experts. At large expanded EP (such as $\mathrm{EP} = 64 \gg k = 8$), `All-Gather` traffic rises to $\frac{\mathrm{EP}}{k} = 8\times$ that of `All-to-All`, so large-EP setups must use `alltoall` or a `flex` dispatcher backed by DeepEP or NCCL-EP.

### 3.4 Expert Weight Sharding, Gradient Scaling, and Distributed Optimizer Sharding

Beyond token dispatch, expert parameter construction, gradient reduction, and optimizer sharding all follow `expt_tp` and `expt_dp`.

#### Expert Weight Sharding and Disabling Implicit TP Collectives

In `megatron/core/transformer/moe/experts.py` (`TEGroupedMLP.__init__`, `L315-L363`) and `megatron/core/extensions/transformer_engine.py` (`TEGroupedLinear.__init__`, `L3270-L3305`), `linear_fc1` and `linear_fc2` read `tp_size` from `pg_collection.expt_tp`.

Column-parallel `linear_fc1` shards the output dimension to `output_size // tp_size`, and row-parallel `linear_fc2` shards the input dimension to `input_size // tp_size`. Both set `parallel_mode = None` to disable implicit Transformer Engine TP collectives so the Token Dispatcher owns all communication. When `ETP = 1`, `tp_size = 1` keeps `fc1` and `fc2` at full width and meets the `self.tp_group.size() == 1` condition in `experts.py:L593` required for TE Op Fuser fused SwiGLU.

#### Gradient Reduction Domain and Scaling Correction

In `megatron/core/distributed/distributed_data_parallel.py` (`L326-L352, L862-L867`), DDP separates parameters into dedicated buckets via `is_expert_parallel = not getattr(param, 'allreduce', True)`. Non-expert parameters reduce gradients across `intra_dp_cp_group` (size $\mathrm{DP} \times \mathrm{CP}$), while expert parameters reduce across `intra_expt_dp_group` (size $\mathrm{EDP}$).

The global loss averages over all $\mathrm{DP} \times \mathrm{CP}$ data shards. When `average_in_collective=True` divides inside each collective by group size, expert gradients are divided only by $\mathrm{EDP}$ instead of $\mathrm{DP} \times \mathrm{CP}$, making them $\frac{\mathrm{DP}\cdot\mathrm{CP}}{\mathrm{EDP}}\times$ too large. DDP applies this explicit correction factor:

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

#### Distributed Optimizer State Sharding

In `megatron/core/optimizer/distrib_optimizer.py` (`L738-L770`), Distributed Optimizer (ZeRO-1 semantics) shards FP32 main weights and Adam moments over `dp_cp_group` for non-expert parameters and over `expert_data_parallel_world_size` ($\mathrm{EDP}$) for expert parameters.

With a fixed GPU count, folding $\mathrm{TP}$ into $\mathrm{EP}$ holds $\mathrm{EDP}$ constant and keeps expert optimizer memory at baseline. Folding $\mathrm{TP}$ into $\mathrm{EDP}$ instead shards optimizer states finer, but multiplies BF16 expert parameter replicas on every GPU.

## 4. Quantitative Comparison and Engineering Boundaries

### 4.1 Comparing Three Configurations on 64-GPU Fine-Grained MoE

Returning to Section 1's 64-GPU (8 nodes × 8 H100 SXM5) DeepSeek-V3 routed MoE setup ($H = 7168,\; d_{\mathrm{ff}}^{\mathrm{moe}} = 2048,\; N_r = 256,\; k = 8,\; \mathrm{TP} = 8,\; \mathrm{DP} = 8,\; \mathrm{CP} = 1,\; \mathrm{PP} = 1,\; T_{\mathrm{dp}} = 4096,\; T_{\mathrm{local}} = 512$, BF16), the table below compares three parallel configurations:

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

Comparing Options B and C establishes an essential boundary: **setting `--expert-tensor-parallel-size 1` without expanding `EP` (Option C) is not equivalent to TP Extend EP**. Option C pulls `EP = 8` inside one node's NVLink and removes inter-node `All-to-All`, yet per-GPU expert memory jumps $8\times$. Across 58 routed MoE layers, BF16 weights alone reach roughly $152\text{ GB}$, exceeding single-GPU HBM without FSDP2 or ZeRO-3 sharding. Without expanding `EP` or running `AG(ETP)`, average tokens per expert $M$ also drop from 1024 to 128, pushing both `fc1` and `fc2` into the $\approx 120\text{ FLOP/Byte}$ memory-bound region.

Only pairing `ETP = 1` with folding `TP` into `EP` (Option B) preserves both the per-GPU memory baseline and the per-expert batch size $M$. That combination restores compute-bound GEMMs and eliminates $784\text{ MB}$ of intra-node ETP collectives.

### 4.2 When Not to Push ETP Down to 1

TP Extend EP pays off for fine-grained MoE, but pushing `ETP = 1` and widening `EP` without limit can regress throughput in four cases. In those cases, keeping $\mathrm{ETP} > 1$ or picking a hybrid grid (such as $\mathrm{ETP} = 2,\; \mathrm{EP} = 32$) works better.

#### Coarse-Grained Oversized Experts Hitting Memory Caps

When a model has few experts (such as 8 or 16) with very large $d_{\mathrm{ff}}^{\mathrm{moe}}$ exceeding $14336$ or $28672$, expert count caps `EP` at $\mathrm{EP} \le N_r$. One expert's weights and activations may exceed single-GPU memory. Slicing by `ETP = 2` or `4` still leaves matrix widths in the thousands, making moderate `ETP` the practical choice.

#### Small-Message RDMA Fan-Out and Inter-Node Latency

As the table shows, Options B and A move the same $98.0\text{ MB/GPU}$ over inter-node RDMA, yet remote peers per GPU jump from 7 to 56. Each point-to-point message slice shrinks to $1/8$ its prior size. Under short microbatches (such as $T_{\mathrm{dp}} = 1024$, $T_{\mathrm{local}} = 128$) or weak congestion control, small-packet RDMA latency can erase compute gains. Clusters typically limit fan-out with Node-Limited Routing, capping each token to $M \le 4$ nodes. Alternatively, they use hierarchical `All-to-All` such as DeepEP, which aggregates over NVLink before inter-node sends.

#### Too Few Local Experts Amplifying Load-Imbalance Tails

Under dropless training, the most overloaded GPU sets layer latency. Holding 32 experts per GPU smooths transient routing spikes across local experts. Shrinking to 1–4 experts per GPU turns every hot expert into a GPU straggler. Large EP therefore requires strong load balancing, such as auxiliary-loss-free dynamic bias updates.

#### Large Microbatches on Weak Inter-Node Fabrics

Some workloads allow very large microbatches that keep per-expert $M > 512$ even at small `EP`. Paired with FSDP2 weight sharding across `EDP`, Option C keeps `EP` inside intra-node NVLink. It shifts cross-node traffic to prefetchable `EDP` weight and gradient collectives. On weak RDMA networks, that layout can outperform wide inter-node `EP`.

## 5. Related Reading on Syscrafts

Grid layout, load balancing, and latent-space compression interact closely in distributed MoE training. These companion articles cover the adjacent parts:

- [Composing FSDP2 and Expert Parallelism in VeOmni: DeviceMesh Dimension Ordering and the ep_outside Trade-Off](/post/veomni-fsdp2-ep-devicemesh-design) contrasts Megatron-Core's static 3D/ETP grid with FSDP2 + EP dual `DeviceMesh` layouts. It shows how to keep `EP` intra-node while overlapping cross-node parameter collectives.
- [DeepSeek-V3 Auxiliary-Loss-Free Load Balancing: Dynamic Bias Updates and Megatron-LM Implementation](/post/deepseek-v3-auxiliary-loss-free-moe-balancing) covers the load-balancing layer needed at large `EP`. It explains how dynamic bias updates and Node-Limited Routing curb stragglers and cross-node fan-out.
- [Latent MoE Architecture Design and Training Stability](/post/latent-moe-architecture-and-stability) addresses the remaining `All-to-All` hidden-size bottleneck after `ETP = 1`. It shows how latent-space projection compresses the hidden dimension $H$ directly.

## References

1. NVIDIA Megatron-LM Team. **[NVIDIA/Megatron-LM Mainline Source Code (`417f81c`)](https://github.com/NVIDIA/Megatron-LM/tree/417f81c937755c03e781a27fdb5b7ab2a17512f9)**. GitHub, 2026-12-19. — Primary source baseline verified for dual parallel grids (`parallel_state.py`, `hyper_comm_grid.py`), `MoEAlltoAllTokenDispatcher` (`token_dispatcher.py`), `TEGroupedMLP` (`experts.py`, `transformer_engine.py`), and DDP/DistributedOptimizer expert gradient scaling.
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Provides the fine-grained MoE specification ($H=7168,\; d_{\mathrm{ff}}^{\mathrm{moe}}=2048,\; 256$ experts with top-$8$ routing) and large-scale pre-training practices for cross-node EP and Node-Limited Routing.
3. Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro. **[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)**. arXiv:2205.05198, 2022. — Introduces Sequence Parallelism alongside Tensor Parallelism, forming the foundation for handing off directly from Attention `TP` to MoE `ETP = 1`.
4. Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. **[GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)**. arXiv:2006.16668, 2020. — Establishes large-scale MoE Expert Parallelism (EP) and the `All-to-All` Token Dispatch / Combine communication pattern.
