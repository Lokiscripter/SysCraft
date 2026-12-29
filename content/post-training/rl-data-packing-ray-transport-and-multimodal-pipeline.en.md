---
title: "RL Training Data Planes and Multimodal Pipelines"
subtitle: "Five variable-length packing formats, Karmarkar-Karp DP sync, decoupled TransferQueue transport, and multimodal RL data pipelines"
keywords: ["Sequence Packing", "NestedTensor", "TransferQueue", "Ray", "Multimodal RL"]
summary: "Long-tail rollouts and multimodal inputs shift the post-training bottleneck from GPU compute to the data plane. Based on main-branch code from verl, NeMo-RL, ROLL, AReaL, Miles, OpenRLHF, and VeOmni, this article compares five packing formats and DP-synchronized dynamic batching. It also covers decoupled Ray transport and payload compression for image, audio, and video RL."
sourceUpdated: "2026-12-29"
---

In short, single-turn text RLHF, the training data plane rarely limits throughput. A trainer pads 512 short prompts into a 2D `[B, S]` tensor and broadcasts it through a Ray Driver. The transfer totals a few tens of MiB and finishes far faster than forward and backward compute.

Long chain-of-thought reasoning (RLVR), multi-turn Agentic RL, and multimodal (image, audio, video) training break three assumptions behind that layout.

First, sequence lengths become heavy-tailed. One batch mixes 256-token answers with 32K-token trajectories. A 2D padded matrix wastes 60% to 90%+ of HBM, FLOPs, and serialization bandwidth on padding tokens.

Second, a single-controller Ray driver becomes a bottleneck. Legacy pipelines send full `DataProto` payloads to one Ray Driver for `concat`, `repeat`, and `chunk` before writing to Plasma `/dev/shm`. As clusters grow, Driver RAM, Python `pickle` CPU, and the head-node NIC saturate quickly.

Third, multimodal payloads multiply by the GRPO group size. Decoded float tensors for one high-resolution image or 64-frame video are hundreds to thousands of times larger than text tokens. Multiplied by $G = 8\text{–}16$, a single global batch reaches hundreds of GiB or several TiB and exhausts host RAM and `/dev/shm`.

This article covers four layers in order: tensor packing formats, cross-DP dynamic micro-batching, Ray rollout-to-train transport, and multimodal RL data planes. All framework mechanics and parameters are verified against open-source `main` branches as of December 2026.

> [!NOTE] Scope Boundaries Across Related Articles
> - [LogP Memory Optimization under Context Parallelism and Sequence Packing](/post/verl-cp-packing-logp-memory-opt) covers local `log_probs` calculation after the LM head, scalar gathering across CP, and causal shift alignment. This article covers packing, binning, and transport before data enters the model.
> - [Async RL System Architecture Evolution: verl, AReaL, ROLL, NeMo-RL, and Miles](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles) covers async control loops, partial rollout, and staleness samplers. This article covers the data plane that moves variable-length tensors and multimodal payloads.
> - [Trajectory Compaction and Branching in Agentic RL](/post/agentic-rl-trajectory-compaction-branching) and [Harbor, Harbor Hub, and the Agentic RL Ecosystem](/post/harbor-agentic-rl-harness-ecosystem) cover TITO gateways and prefix-tree training. Section 1.2 contrasts flat 1D packing against prefix-shared tree packing.
> - [Megatron-LM Loss Scaling Evolution and Parallel Equivalence](/post/megatron-loss-scaling-evolution-and-parallel-equivalence) and [PyTorch H2D/D2H Async Transfer and CPU Offload](/post/pytorch-async-transfer-cpu-offload-pipeline) correspond to variable-microbatch gradient normalization in Section 2.3 and pinned-memory DMA boundaries in Section 3.2.

---

## 1. Variable-Length Trajectory Packing and Storage Formats

### 1.1 Why 2D Padding Fails Under Heavy-Tailed RL Lengths

In standard PyTorch batching, a collator pads $B$ variable-length samples to the batch maximum $S_{\max} = \max_{1 \le i \le B} L_i$. This produces a dense 2D tensor `[B, S_max]` paired with an `attention_mask`. The fraction of wasted padding slots is:

$$
\text{Waste}_{\text{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot S_{\max}}
$$

Response lengths in RLVR math and coding tasks follow heavy-tailed distributions. Two concrete examples show the resulting overhead.

In a 4-sample micro-batch with lengths `[1200, 320, 4096, 640]`, valid tokens total $6{,}256$. The 2D padded matrix holds $4 \times 4{,}096 = 16{,}384$ elements, which wastes **61.8%** of all slots.

In a 32-sample long-tail batch ($B = 32$), suppose 24 trajectories have 512 tokens, 6 have 2,048 tokens, 1 has 8,192 tokens, and 1 reaches 32,768 tokens. Valid tokens total $24 \times 512 + 6 \times 2{,}048 + 8{,}192 + 32{,}768 = 65{,}536$. The 2D padded matrix allocates $32 \times 32{,}768 = 1{,}048{,}576$ slots, wasting **93.75%**.

RL trajectories also suffer from **dual-side padding**. During batched rollout, inference engines left-pad prompts so generation starts at one aligned column, then right-pad variable-length responses. Valid tokens sit in the middle band with padding on both flanks. Even if 2D attention enables `mask_compress` to skip trailing all-pad columns, FFN linear layers, saved activations, and interior pad bands still consume HBM and FLOPs.

### 1.2 Comparing Five Tensor Packing Formats

To remove this 60%–90%+ padding waste, RL frameworks use five progressively richer tensor formats. The diagram below traces the same 4-trajectory batch from dual-side 2D padding into each compressed memory layout and metadata index:

![Before-and-after memory layout comparison transforming one variable-length RL batch from dual-side 2D padding into Flat 1D Packed, PyTorch Jagged NestedTensor, Megatron THD PackedSeqParams, and Prefix-Shared tree packing](./assets/rl-packing-before-after-layouts.svg)

#### 1. 2D Padded `TensorDict` and `attention_mask`

This layout is the legacy default in `verl`'s `DataProto` (`verl/protocol.py`) and standard PyTorch `DataLoader` pipelines. The collator pads every sample to `[B, S_max]` and attaches a matching `attention_mask`. Slicing, concatenation, and model forward interfaces stay uniform across frameworks. However, compute, activation HBM, and inter-process transfer all scale with $B \cdot S_{\max}$.

The cell-level trace below uses a minimal $B = 3$ batch inside an 18-slot `[3, 6]` grid. Its three trajectories have `(prompt, response)` lengths `(2, 2)`, `(1, 1)`, and `(3, 3)`, totaling 12 valid tokens. The figure shows the left-padded prompt and right-padded response holes alongside `attention_mask` and masked-cumsum `position_ids` for left-padded RoPE:

![Detailed 2D dual-padded TensorDict layout for a B=3 batch inside a 3x6 grid showing left-padded prompts, right-padded responses, cell-aligned attention_mask, and masked cumsum position_ids](./assets/rl-detail-2d-dual-padded.svg)

#### 2. Flat 1D Packed (`[1, T_total]` with `cu_seqlens` and `position_ids`)

Flat 1D packing strips all PAD tokens via `unpad_input` before model forward. Frameworks expose this as `use_remove_padding` (`rmpad`) in `verl`, `--packing_samples` in `OpenRLHF`, and `position_ids` packing in `VeOmni`. The packer concatenates all $B$ valid sequences end-to-end into one contiguous 1D buffer `[1, T_total]`, where $T_{\text{total}} = \sum_{i=1}^{B} L_i$.

After flattening, every FFN, normalization, and linear projection runs at 100% token density. To prevent attention leakage between sample $i$ and sample $i+1$, frameworks carry two lightweight metadata arrays.

The first array is `cu_seqlens` (Cumulative Sequence Lengths, shape `[B + 1]`, `int32`). It stores sample boundaries in the 1D buffer, such as `[0, 1200, 1520, 5616, 6256]` for the 4-sample batch. The model passes `cu_seqlens` and `max_seqlen` to `flash_attn_varlen_func` to run block-diagonal causal attention on chip.

The second array is per-sample `position_ids`, which resets to `0` at every sample start (`[0..1199, 0..319, 0..4095, 0..639]`). This reset isolates RoPE phases across adjacent samples. When a caller needs 2D sample rows back, `pad_input` restores them using the saved `indices`.

Flat 1D packing has one boundary under graph compilation. Because $T_{\text{total}}$ changes every step, raw flat packing triggers repeated recompilations under `torch.compile` and CUDA Graphs. Both `VeOmni` (`docs/usage/data_packing_and_dyn_bsz.md`) and `verl` (`pad_to_length`) solve this with **tail bucket padding (`pad_packed_to_length`)**. The packer concatenates real sequences tightly first, then appends one dummy pad segment at the tail to match a fixed bucket length. That tail segment uses `IGNORE_INDEX` labels and adds one trailing entry to `cu_seqlens`, stabilizing graph shapes without adding internal holes.

Using the same `[3, 6]` micro-batch, the diagram below traces `unpad_input` extracting all 12 valid tokens. It shows restore `indices = [1, 2, 3, 4, 8, 9, 12..17]`, `cu_seqlens = [0, 4, 6, 12]`, the 12×12 block-diagonal mask in `flash_attn_varlen_func`, and three output paths (`pad_input` scatter, direct packed loss, and tail bucket padding):

![Detailed Flat 1D Packed rmpad transformation tracing 3x6 to 1x12 via unpad_input, restore indices, reset position_ids, 12x12 block-diagonal varlen attention mask, pad_input vs direct packed loss, and tail bucket padding](./assets/rl-detail-flat-1d-rmpad.svg)

#### 3. PyTorch `NestedTensor` (Jagged Layout, `torch.jagged`)

Flat 1D packing removes compute-time padding, but it separates the data buffer from its boundary metadata (`cu_seqlens` and `indices`). Whenever framework code slices, shuffles, or filters samples, callers must update those sidecar arrays manually. Also, if tensors stay 2D padded during rollout-to-train transfer and unpad only inside forward, network I/O and host RAM still pay the 60%–90% padding overhead.

**PyTorch Jagged `NestedTensor` (NJT, `layout=torch.jagged`)** binds `cu_seqlens` directly into a native PyTorch tensor type. Physical storage holds two compact buffers: a contiguous 1D `values` tensor (`[T_total, ...]`) and `offsets` (`[B + 1]`, `int64`, equivalent to `cu_seqlens`). Logical shape exposes `(B, j1, ...)`, where `j1` is a symbolic ragged dimension. NJTs fit directly inside `TensorDict` and support sample indexing, concatenation, and splitting without separate masks or manual offset tracking.

December 2026 `main` branches show two major frameworks using NJT as their core data container.

In **`verl` V1** (`verl-project/verl@10ad34e263a8`), `verl/utils/tensor/tensordict_utils.py` implements `nested_tensor_from_tensor_list` and `concat_nested_tensors`. The trainer stores `input_ids`, `position_ids`, `log_probs`, `entropy`, and `teacher_ids` as Jagged `NestedTensor` objects. Inside `FSDPEngineWithLMHead.prepare_model_inputs` (`verl/workers/engine/fsdp/transformer_impl.py`), the engine extracts `input_ids.values().unsqueeze(0)` and `input_ids.offsets()` as `packed_cu_seqlens` with zero copy. After computing scalar `log_probs`, it wraps the output back with `torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)`.

In **`NeMo-RL`** (`NVIDIA-NeMo/RL@dcaba545448b`), `nemo_rl/data_plane/codec.py` provides a wire-jagged codec (`pack_jagged_fields`, `to_nested_by_length`, `materialize`). Workers pack variable-length columns into Jagged `NestedTensor` objects at every `TransferQueue` write boundary. Consumers materialize padded views only when downstream code requires fixed dimensions.

NJT still has clear operator boundaries. Native PyTorch `F.scaled_dot_product_attention` and `torch.compile` support symbolic `j1` to avoid shape recompilation. However, standard NJT allows only one ragged dimension, and custom Triton kernels, FlashAttention varlen, Ulysses SP/CP, Megatron-Core, and MoE dispatchers expect dense tensors. Frameworks therefore keep Jagged `NestedTensor` across transport, buffers, dynamic batching, and `TensorDict` slicing, then zero-copy unwrap `.values()` and `.offsets()` at kernel boundaries. Call `.contiguous()` on each sample slice before `as_nested_tensor` so non-contiguous views over large storages do not fail `values.numel()` checks on certain accelerators.

Using the 12-token example of lengths `[4, 2, 6]`, the diagram below separates NJT's logical `(B=3, j1, D)` view from its physical `_values`, `_offsets`, and cached bounds. It also shows `__torch_dispatch__` routing alongside zero-copy unwrapping and `.contiguous()` checks at the `FSDPEngine` boundary:

![Detailed PyTorch Jagged NestedTensor anatomy separating logical (B=3, j1, D) view from physical _values and _offsets storage, PyTorch Dispatcher routing, and zero-copy unwrap with contiguity checks at FSDP2 and CP boundaries](./assets/rl-detail-pytorch-nested-tensor.svg)

#### 4. Megatron-Core `THD` Format and `PackedSeqParams`

Megatron-LM and TransformerEngine (TE) adopt **`qkv_format="thd"`** (Total tokens × Heads × Head-dim), replacing `[S, B, H, D]` (`sbhd`) and `[B, S, H, D]` (`bshd`). The `PackedSeqParams` dataclass in `megatron/core/packed_seq_params.py` (`NVIDIA/Megatron-LM@f1cd7f6b7405`) stores all sequence boundaries and parallel metadata.

Unlike plain 1D flattening, `THD` adds controlled **per-sample alignment padding** for multi-dimensional parallelism and low-precision kernels.

First, `PackedSeqParams` separates valid lengths from aligned lengths with dual cumulative pointers. It maintains true valid offsets (`cu_seqlens_q` and `cu_seqlens_kv`) alongside padded offsets (`cu_seqlens_q_padded` and `cu_seqlens_kv_padded`).

Second, the parallel topology and quantization recipe set the alignment modulus. Under TP-SP with Contiguous CP, the packer aligns each sample to a multiple of $\text{TP} \cdot \text{CP}$. Under Megatron's default Zigzag CP, which splits every sequence into $2 \cdot \text{CP}$ head-and-tail chunks for causal load balance, each sample aligns to $2 \cdot \text{TP} \cdot \text{CP}$. Enabling TE FP8 or NVFP4 adds quantization block alignment, rounding total length to a multiple of `align_size * 128`.

Third, recent mainline `PackedSeqParams` extends `THD` for CUDA Graphs, Mamba, and MoE HybridEP. In `__post_init__`, it precomputes `seq_idx` (`[0,0,0,1,1,2,2,...]`) from `cu_seqlens_q_padded` and `total_tokens` for Mamba and hybrid CUDA Graph capture. It also adds `local_cp_size`, `cp_group`, and `cp_partition_mode` for per-micro-batch dynamic CP. Under MoE Expert Parallelism, mismatched packed lengths across EP ranks can hang overlapped collectives. `NeMo-RL` adds `moe_hybridep_prepad_packed_inputs: true` to align EP packed lengths once before forward instead of running per-layer alignment collectives inside every MoE block.

Tracing valid lengths `[4, 2, 6]` under `TP=1, CP=2` (modulus $2 \cdot \text{TP} \cdot \text{CP} = 4$), the diagram below shows the `[T_padded=16, H, D]` physical layout. It contrasts `cu_seqlens_q = [0, 4, 6, 12]` with `cu_seqlens_q_padded = [0, 4, 8, 16]` and shows how Zigzag CP splits each aligned sample into 4 head-and-tail chunks across `CP Rank 0` and `CP Rank 1` (8 local tokens each):

![Detailed Megatron-Core THD and PackedSeqParams anatomy showing lengths 4/2/6 aligned to 2*TP*CP=4 (16 tokens), dual cu_seqlens_q vs cu_seqlens_q_padded pointers, seq_idx, TE masking contract, and Zigzag CP rank sharding](./assets/rl-detail-megatron-thd-packedseqparams.svg)

#### 5. Prefix-Shared and Tree Packing (Boundary With Flat 1D Packing)

All four formats above concatenate trajectories as flat independent rows. In GRPO, $G = 8\text{–}16$ responses share one long prompt. In multi-turn Agentic RL, branches share tens of thousands of prefix tokens. Flat 1D packing still recomputes those shared prefixes $G$ or $K$ times.

**Prefix-Shared / Tree Packing** (Tree-MSA, AReaL-DTA, PrefixFlow, psRL) stores each shared prefix once in a tree layout. It uses logical-depth `position_ids` and a tree causal mask to keep forward outputs and backward gradients exact while reducing prefix compute toward $1/K$. Section 4.3 of [Trajectory Compaction and Branching in Agentic RL](/post/agentic-rl-trajectory-compaction-branching) details tree kernels, MoE routing multiplicity, and tree-aware CP. For single-turn RL or workloads where shared prefixes stay below 30% of tokens, flat 1D, NJT, and THD remain simpler and faster to deploy.

The diagram below uses one minimal GRPO group: a 4-token shared prompt `P` with $G = 3$ responses `R0[3]`, `R1[2]`, and `R2[3]`. It compresses 20 flat tokens to 12 tree-packed tokens using depth-`4` `position_ids` and exact shared-KV gradient accumulation. On the right, the 12×12 tree visibility mask shows blue shared-KV columns against hatched sibling-isolation blocks:

![Detailed Prefix-Shared tree packing anatomy for a GRPO group compressing 20 flat tokens to 12 with logical-depth position_ids, exact shared-KV backward gradient accumulation, and a 12x12 tree causal visibility mask](./assets/rl-detail-prefix-tree-packing.svg)

The table below summarizes the core trade-offs across all five packing formats:

| Packing Format | Physical Memory Layout | Padding Waste | Metadata & Indexing | Framework / Kernel Compatibility | Primary Adopters |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **2D Padded `TensorDict`** | Dense `[B, S_max]` | Severe (60%–90%+) | `attention_mask [B, S_max]` | Universal, zero kernel requirements | Legacy `verl DataProto`, basic prototypes |
| **Flat 1D Packed (`rmpad`)** | Contiguous `[1, T_total]` | 0% (optional tail bucket pad) | External `cu_seqlens`, `position_ids`, `indices` | FlashAttn varlen, FSDP + Ulysses, manual slice sync | `verl` `rmpad`, `OpenRLHF`, `VeOmni` |
| **PyTorch `NestedTensor` (NJT)** | `values [T_total]` + `offsets [B+1]` | 0% | Encapsulated `(B, j1)` tensor object | Native `TensorDict`, SDPA, `torch.compile`, unwrap `.values()` at FA/CP | `verl` V1, `NeMo-RL` TQ wire codec |
| **Megatron-Core `THD`** | Contiguous `[T_padded, H, D]` | Minimal (per-sample align pad) | `PackedSeqParams` (dual `cu_seqlens`, `seq_idx`) | Megatron-Core, TE FP8/NVFP4, Zigzag CP, HybridEP | `verl` Megatron, `Miles`/`Slime`, `NeMo-RL` |
| **Prefix-Shared / Tree Packing** | Deduplicated prefix + branch suffixes | Removes $O(K \cdot L_{\text{prefix}})$ repeats | Tree topology + logical `position_ids` + tree mask | Requires tree-attention or DFS adjoint-cache kernels | MiniMax Tree-MSA, AReaL-DTA, PrefixFlow |

The minimal PyTorch skeleton below converts a 2D padded batch into a Jagged `NestedTensor`, a zero-copy 1D `rmpad` view, and aligned Megatron `THD` buffers:

```python title="packed_jagged_thd_bridge.py"
import torch


def build_jagged_and_thd(
    input_ids_2d: torch.Tensor,
    attention_mask: torch.Tensor,
    align_size: int = 1,
) -> dict[str, torch.Tensor]:
    """Convert 2D padded batch into Jagged NestedTensor and aligned THD metadata."""
    # 1. Strip left/right pads per sample and pack into a Jagged NestedTensor (B, j1)
    seqs = [row[mask.bool()].contiguous() for row, mask in zip(input_ids_2d, attention_mask)]
    jagged = torch.nested.as_nested_tensor(seqs, layout=torch.jagged)

    # 2. Zero-copy unwrap for FSDP / FlashAttention varlen ([1, T_total] + cu_seqlens)
    flat_1d = jagged.values().unsqueeze(0)
    cu_seqlens = jagged.offsets().to(torch.int32)

    # 3. Megatron-Core THD per-sample alignment (e.g., align_size = 2 * TP * CP)
    lengths = cu_seqlens.diff()
    pad = (align_size - lengths % align_size) % align_size
    lengths_padded = lengths + pad
    cu_seqlens_padded = torch.zeros_like(cu_seqlens)
    cu_seqlens_padded[1:] = torch.cumsum(lengths_padded, dim=0)

    thd_buf = torch.zeros(int(cu_seqlens_padded[-1].item()), dtype=flat_1d.dtype, device=flat_1d.device)
    for i, seq in enumerate(seqs):
        s = int(cu_seqlens_padded[i].item())
        thd_buf[s : s + seq.numel()] = seq

    return {
        "jagged": jagged,
        "flat_1d": flat_1d,
        "cu_seqlens": cu_seqlens,
        "thd_buf": thd_buf,
        "cu_seqlens_padded": cu_seqlens_padded,
    }
```

---

## 2. Dynamic Batch Size, Balanced Bin Packing, and Cross-DP Sync

Flattening a 2D batch into 1D tokens solves only half of the problem. If a trainer still groups micro-batches by fixed sample count (such as `micro_batch_size = 4`), one micro-batch can draw four 16K trajectories (64K tokens) and OOM. Its neighbor may draw four 512-token trajectories (2K tokens) and stall waiting for peers. Trainers must pair Sequence Packing with **Dynamic Batch Size** (token-budgeted micro-batching).

### 2.1 Token-Budget Splitting and Analytical FLOPs Modeling

Dynamic Batch Size replaces a fixed sample count with a token budget: **total valid tokens per micro-batch $\le$ `max_token_len`**.

Balancing DP ranks or micro-batches by linear token sum $\sum L_i$ alone fails on long sequences. FFN projections scale linearly as $\mathcal{O}(L)$, whereas self-attention scales quadratically as $\mathcal{O}(L^2)$. One 16K sequence and sixteen 1K sequences hold the same token count, yet the 16K sequence performs $16\times$ more attention FLOPs.

In `verl/utils/tensor/seqlen_balancing.py` (`verl-project/verl@10ad34e263a8`), `calculate_workload()` models analytical FLOPs directly. It queries a model's registered `FlopsCounter` when available, or falls back to an explicit linear-plus-quadratic estimate:

$$
W(L) = \frac{6 H}{r_{\text{full}}} \cdot L + L^2
$$

Here $H$ is `hidden_size` and $r_{\text{full}} \in (0, 1]$ is the fraction of full-attention layers in hybrid attention architectures. Standard full-attention transformers use $r_{\text{full}} = 1$. When no model config is passed, the fallback linear coefficient defaults to `24576` ($H = 4096$).

Open-source frameworks adopt distinct strategies for dynamic batching and bin packing.

`verl` couples packing with dynamic batching (`use_remove_padding=True` and `use_dynamic_bsz=True`). The planner rounds per-sample costs up by `sequence_length_alignment`, weights items with `calculate_workload()`, and partitions with **Karmarkar-Karp**. It also provides `force_group_size` to keep paired RM samples together and `get_group_balanced_partitions` to place same-`uid` shared-prefix groups on one DP rank.

`NeMo-RL` treats **Sequence Packing** (concatenating sequences into one stream) and **Dynamic Batching** (sorting similar lengths into smaller 2D padded micro-batches) as mutually exclusive in `docs/design-docs/sequence-packing-and-dynamic-batching.md`. Its `nemo_rl/data/packing/algorithms.py` ships six bin packers. The trainer defaults to **Modified First Fit Decreasing (MFFD, Johnson & Garey 1985)**, Energon SFT defaults to **Balanced Greedy Knapsack**, and `FFD`, `Greedy Knapsack`, `Concatenative`, and `First Fit Shuffle` are also available.

`AReaL` exposes `packing_algorithm` inside `MicroBatchSpec` (`docs/en/algorithms/sequence_packing.md`). It supports fast `ffd` by default and `kk` (Karmarkar-Karp) for high DP degrees or bimodal length distributions.

`VeOmni` adds `dyn_bsz_count_mode` to budget by either physical `total` tokens or `effective` non-ignored label tokens. It pairs this mode with `dyn_bsz_physical_overflow_ratio` (default `1.5`) so prompt-heavy samples with short responses cannot exceed HBM capacity.

### 2.2 Karmarkar-Karp Partitioning, Feasibility Retries, and PP Reordering

Once per-sample workloads are set, the planner splits $N$ samples into $k$ balanced bins. Naive greedy assignment (`greedy_partition`, placing each item in the lightest bin) leaves wide max-min spreads on bimodal distributions. Both `verl` and `AReaL` use the **Karmarkar-Karp Largest Differencing Method (LDM)**:

1. Wrap each sample in a $k$-subset state (one filled subset, $k-1$ empty) inside a max-heap keyed by `spread = sets[0].sum - sets[-1].sum`.
2. Pop the two largest-spread states (`state0` and `state1`), pair their subsets in opposite sorted order, re-sort, and push back.
3. Repeat until one state remains to obtain the $k$ balanced partitions.

Connecting Karmarkar-Karp directly to `max_token_len` exposes an edge case: **the lower bound $\lceil \sum L_i / \text{max\_token\_len} \rceil$ does not guarantee that every bin fits under `max_token_len`**. Samples are indivisible, and Karmarkar-Karp balances quadratic cost $W(L)$ rather than linear token sums. For three samples of length `[5000, 5000, 5000]` under `max_token_len = 8192`, the lower bound is $\lceil 15000 / 8192 \rceil = 2$ micro-batches. Yet any 2-way split puts two samples in one bin (`10000 > 8192`) and triggers an OOM or assertion failure.

Earlier implementations wrote custom max-capped heap splitters (`heapq_partition_with_max`) or split bins afterward. Current `verl` `main` (`verl/utils/tensor/seqlen_balancing.py` L508–L528) uses a cluster-wide feasibility loop:

1. Reserve alignment headroom (`max_token_len // batch_length_alignment * batch_length_alignment`) and compute the initial `num_micro_batches`.
2. Run `get_seqlen_balanced_partitions(workloads, num_micro_batches, equal_size=False)` inside `while True`, and verify `sum(aligned_lens) <= max_token_len` locally.
3. Sync the boolean flag across DP with `dist.all_reduce(within_limit, op=ReduceOp.MIN, group=dp_group)`. If any rank overflows, all ranks add `step = num_batches_divided_by or 1` to `num_micro_batches` and retry.

Under Pipeline Parallelism (PP), micro-batch order controls 1F1B warmup and cooldown bubbles. When `use_dynamic_bsz_balance=True`, `verl` sorts bins by descending workload and reorders them via `micro_bsz_idx[::2][::-1] + micro_bsz_idx[1::2]`. This places lighter micro-batches at both ends and heavier bins in the middle steady-state phase, shrinking exposed PP bubbles.

![Dynamic Batch Size pipeline showing analytical FLOPs workload modeling, Karmarkar-Karp partitioning with AllReduce(MIN) hard-cap feasibility retries, and unsynced DP deadlock vs synced PP end-light ordering](./assets/rl-dynamic-bsz-kk-dp-sync.svg)

### 2.3 Cross-DP Micro-Batch Sync and Global Token Normalization

Distributed dynamic micro-batching enforces two strict invariants.

#### Synchronizing Micro-Batch Counts to Prevent NCCL Deadlocks

Under FSDP, ZeRO-3, and Megatron DDP, collectives fire inside every micro-batch (parameter All-Gather, MoE All-to-All) and at step-end gradient reduction. Suppose DP Rank 0 packs 3 micro-batches while DP Rank 1 packs 4. Rank 0 finishes MB 3 and enters step-end gradient `AllReduce`, whereas Rank 1 enters MB 4 and waits in FSDP `AllGather`. Both ranks deadlock on mismatched collectives until NCCL Watchdog times out.

Major frameworks enforce equal micro-batch counts across all DP ranks.

`verl` runs `AllReduce(MAX)` on the initial `num_micro_batches`, honors `min_num_micro_batch` (PP) and `roundup_divisible(..., num_batches_divided_by)` (VPP), and syncs feasibility retries via `AllReduce(MIN)`. Before raising `ValueError`, it also syncs `max_group_token_len` and `min_num_groups` across DP so one rank never aborts early and hangs its peers.

`NeMo-RL` plans all bins once on the driver in `nemo_rl/data_plane/preshard.py` via `shard_by_batch_size(..., bin_count_multiple=DP_world)` using `KVBatchMeta.sequence_lengths`. It writes `micro_batch_indices` into `meta.extra_info` and prohibits workers from re-packing locally.

`OpenRLHF` rounds `num_batch` up to a multiple of effective DP actors in `openrlhf/trainer/ppo_utils/experience_maker.py`. Its source comments state that ZeRO-3 parameter gathering requires identical forward counts on every DP rank.

#### Global Token-Level Loss Normalization for Dynamic Micro-Batches

After dynamic batching, micro-batches in one global step hold different sample counts and valid token totals. For example, MB 1 may hold one 8K trajectory while MB 2 holds eight 1K trajectories. Averaging loss per micro-batch and dividing by $G$ reproduces the gradient skew derived in [Megatron-LM Loss Scaling Evolution and Parallel Equivalence](/post/megatron-loss-scaling-evolution-and-parallel-equivalence).

Dynamic Batch Size must pair with **global token-mean normalization** (Megatron `--calculate-per-token-loss` or DAPO `token-mean`). Ranks sum per-token losses across all DP ranks and micro-batches, then divide once by $N_{\text{global}}$ at step end. Under CP, this boundary must also match the local `log_probs` shift rules in [LogP Memory Optimization under CP and Sequence Packing](/post/verl-cp-packing-logp-memory-opt).

> [!TIP] Managing the Backward-Start Memory Peak
> Even with Sequence Packing and `max_token_len` limits, Actor updates hit peak HBM right as backward begins and recomputed activations peak. Forward and backward passes never read AdamW first and second moments (~$8\Psi$ bytes before sharding). Keep only model weights and FP32 master weights on GPU during forward and backward, leave optimizer moments in pinned host memory, and swap them in only around `optimizer.step`. This frees HBM headroom for larger `max_token_len` budgets (see [PyTorch H2D/D2H Async Transfer and CPU Offload](/post/pytorch-async-transfer-cpu-offload-pipeline) for pinned-memory DMA limits).

The code below shows the workload estimation, `AllReduce(MAX/MIN)` feasibility loop, and PP end-light ordering:

```python title="dp_synced_dynamic_packer.py"
import math
import torch
import torch.distributed as dist


def plan_dp_synced_micro_batches(
    seq_lens: list[int],
    max_token_len: int,
    hidden_size: int,
    dp_group: dist.ProcessGroup | None = None,
    min_num_mb: int = 1,
    mb_divisor: int = 1,
    partition_fn=None,  # e.g. Karmarkar-Karp LDM returning list[list[int]]
) -> list[list[int]]:
    """Compute DP-synchronized micro-batch indices that strictly satisfy max_token_len."""
    assert max(seq_lens) <= max_token_len, "Single sample exceeds max_token_len"
    workloads = [6 * hidden_size * l + l * l for l in seq_lens]

    # 1. Lower bound on micro-batch count, aligned for PP (min_num_mb) and VPP (mb_divisor)
    num_mb = min(len(seq_lens), max(min_num_mb, math.ceil(sum(seq_lens) / max_token_len)))
    if dp_group is not None and dist.is_initialized():
        t = torch.tensor([num_mb], dtype=torch.long, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=dp_group)
        num_mb = int(t.item())
    num_mb = ((num_mb + mb_divisor - 1) // mb_divisor) * mb_divisor

    # 2. Iterative feasibility check: indivisible samples may overflow max_token_len
    while True:
        parts = partition_fn(workloads, num_mb)
        ok = all(sum(seq_lens[i] for i in p) <= max_token_len for p in parts)
        if dp_group is not None and dist.is_initialized():
            flag = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=dp_group)
            ok = bool(flag.item())
        if ok:
            break
        num_mb += mb_divisor

    # 3. Reorder: place lighter micro-batches at both ends to shrink PP warmup/cooldown bubbles
    parts.sort(key=lambda p: sum(workloads[i] for i in p), reverse=True)
    return parts[::2][::-1] + parts[1::2]
```

---

## 3. Rollout-to-Train Data Movement in Ray-Based RL Systems

Once intra-node packing and DP balancing are in place, the next multi-node bottleneck moves outside the GPU. It sits on the **Ray transport path connecting Rollout workers to Trainer ranks**.

### 3.1 Bottlenecks in Single-Controller DataProto, Driver RPC, and Plasma

Early Ray-based RL trainers (such as `verl`'s pre-v0.9 `RayPPOTrainer`) coupled control orchestration and bulk tensor movement on one Python Driver:

1. Rollout workers send `DataProto` objects (`batch: TensorDict` and `non_tensor_batch: dict[str, np.ndarray(dtype=object)]`) over Ray RPC to one Driver process.
2. The Driver runs `DataProto.concat()`, GRPO `repeat(G)`, reward and advantage computation, and `chunk()` for the training DP mesh.
3. The Driver serializes each shard into Ray's Plasma store (Linux `/dev/shm`), and Trainer ranks call `ray.get()` to deserialize their slices.

Above a few dozen GPUs or 16K–32K contexts, this path hits four limits.

First, Driver host RAM doubles and OOMs. `concat` allocates one contiguous global buffer, while `repeat`, `chunk`, and Plasma writes create overlapping copies that scale linearly with global batch size.

Second, `non_tensor_batch` triggers heavy Python `pickle` overhead. Ray maps contiguous numeric NumPy and PyTorch arrays through shared memory with near-zero copy. However, `non_tensor_batch` stores ragged lists, chat histories, tool JSON, and media objects inside `np.ndarray(dtype=object)`. Every cross-process hop runs Python `pickle` element by element, saturating a single CPU core and causing multi-second GC pauses.

Third, Plasma `/dev/shm` hits size ceilings and object caps. Container `/dev/shm` typically covers only 30%–50% of host RAM, so bulk writes trigger disk object spilling. In addition, `alibaba/ROLL` (`remote_batch_transfer.md`) documents a hard **4 GB per-object `msgpack` limit**, requiring large `non_tensor_batch` payloads to split across storage units.

Fourth, the head-node NIC congests under fan-in and fan-out. In disaggregated clusters, every byte crosses the network twice: from Rollout nodes to the Driver NIC, then out to Trainer nodes. One host NIC therefore throttles the entire cluster.

### 3.2 Decoupled Data Planes Across Six Open-Source Frameworks

Between 2025 and 2026, open-source RL frameworks adopted a decoupled architecture. A lightweight single controller still orchestrates steps using KB-scale metadata and keys. Meanwhile, bulk tensors move worker-to-worker through a distributed storage plane.

![Comparison between legacy coupled Ray Driver and Plasma transfer versus decoupled control-plane metadata and worker-to-worker TransferQueue RDMA/RDT data plane with DP leader broadcast](./assets/rl-ray-coupled-driver-vs-transferqueue.svg)

Main-branch code from December 2026 shows how six frameworks implement this separation.

#### 1. `verl` (`verl-project/verl@10ad34e263a8`): From `DataProtoFuture` to `TransferQueue` and `RayRDT`

`verl` progressed through three transport stages. Early versions sent full `DataProto` batches through the Driver, and a middle stage introduced `DataProtoFuture` (`verl/protocol.py`) to pass lazy Ray `ObjectRef`s. In April 2026, PR `#5401` integrated **`TransferQueue`** (`Ascend/TransferQueue`, derived from `AsyncFlow`, `arXiv:2507.01663`) into V1 `main`.

`TransferQueue` organizes the data plane as a distributed 2D table indexed by `(sample_row, field_column)` for fields such as `input_ids`, `rollout_log_probs`, and `advantages`. Its control plane (`TransferQueueController`) tracks per-`(sample, field)` bitmaps without touching tensor bytes, pairing with pluggable `Sampler` classes (`GRPOGroupNSampler`) and `StreamingDataLoader`.

Its pluggable `StorageManager` exposes async `put_data`, `get_data`, and `clear_data` across four backends. `SimpleStorageUnit` (default) uses distributed CPU Ray actors, **`MooncakeStore`** adds GPU↔DRAM RDMA, and **`Yuanrong`** manages an HBM/DRAM/SSD hierarchy. The fourth backend, **`RayRDT`** (Ray Direct Transport), sends tensors actor-to-actor over NCCL, NIXL, or RDMA without Plasma.

Benchmarks in `verl/docs/data/transfer_queue.md` report a **49.1%** end-to-end speedup for multimodal post-training on 128 × H100 GPUs. On a 32-node GLM-5.2 run (Dressage), head-node data-plane peak RAM dropped by **91%**. Stress tests also verified 8,192+ concurrent clients writing 2 TB across 4 nodes.

#### 2. `NeMo-RL` (`NVIDIA-NeMo/RL@dcaba545448b`): `SingleControllerActor`, Wire-Jagged `TransferQueue`, and DP Leader Broadcast

`NeMo-RL` keeps bulk tensor traffic off the controller at every stage (`nemo_rl/data_plane/README.md`, `preshard.py`).

At write time, Rollout workers compress variable-length columns with `codec.pack_jagged_fields` directly into `TransferQueue`. Backends include `simple` and `mooncake_cpu` (which supports GPUDirect RDMA staging and spills to local NVMe SSD at `offload_threshold: 0.8`). Workers return only lightweight `KVBatchMeta` (`keys`, `sequence_lengths`, `tags`, `extra_info`) to the controller.

At sharding time, the driver reads only `KVBatchMeta.sequence_lengths` and calls `preshard.shard_meta_for_dp()` with zero tensor I/O. It stamps `global_forward_pad_seqlen` into `extra_info` so DP ranks never materialize mismatched sequence shapes for MoE All-to-All or CP.

At read time, only Rank 0 of each DP replica group (spanning TP × CP × PP) fetches explicit `select_fields` from `TransferQueue`. That leader then broadcasts one field at a time over GPU NCCL (`_broadcast_batched_data_dict`) to its TP, CP, and PP peers. This design cuts cross-node data-plane read volume by $\text{TP} \times \text{CP} \times \text{PP}$.

For observability, `MetricsDataPlaneClient` logs `step/frac_of_step` (slowest-rank wall time over step duration) and `step/codec/{pack_s, unpack_s}`. Engineers can separate transport bandwidth limits from packing CPU cost immediately.

#### 3. `ROLL` (`alibaba/ROLL@344f0838734a`): `RemoteBatch` Proxy and Lazy Materialization

`ROLL` added **`RemoteBatch`** in PR `#463` (`docs_roll/.../remote_batch_transfer.md`) as a lightweight wrapper over `DataProto`. Calling `DataProto.to_remote()` uploads tensor and non-tensor fields to the backend (`RowRemoteBatch` on `TransferQueue` by default, or `ColumnRemoteBatch` on `RayMemoryStore`) and passes only key handles through Ray. Consumers slice and concat via `BatchProxy`, fetch columns lazily with `RemoteBatch.materialize(fields)`, and free storage via `drop()`.

The `ROLL` docs note two operational limits. First, sharding `SimpleStorage` across `num_data_storage_units: 16` CPU actors avoids the 4 GB `msgpack` cap. However, this requires ~34+ spare CPUs per node and raises `RuntimeError` immediately if resources fall short. Second, calling `to_remote()` manually inside Agentic env workers can leak remote entries if later filters discard samples before `drop()`.

#### 4. `AReaL` (`inclusionAI/AReaL@7379e0d8e192`), `Miles / Slime` (`693d7cb74c02` / `7acc88139631`), and `OpenRLHF` (`69686e5d108a`)

`AReaL` moves trajectories directly from inference workers to training through a replay buffer and sharded **`RTensor`** RPC transport (`areal/infra/rpc/rtensor.py`). It avoids Driver concatenation and supports alias-preserving multimodal deduplication (Section 4.2).

`Miles` and `Slime` organize trajectory streams via `DefaultDataBuffer`, `RolloutDataSourceWithBuffer`, and sticky routing. Colocated nodes reuse shared-memory views to limit copies. Disaggregated clusters offload multi-terabyte weight updates to P2P RDMA (see [Async RL System Architecture Evolution](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles) Section 3.5). On multimodal runs, Rollout emits single media sentinels to minimize payload size.

`OpenRLHF`'s `RemoteExperienceMaker` (`openrlhf/trainer/ppo_utils/experience_maker.py`) dispatches `Experience` lists via `RayActorGroup.async_run_method_batch` over Ray `ObjectRef`s and Plasma. This path stays simple for small-to-medium text jobs, but Driver concatenation and Plasma copies still constrain heavy multimodal batches.

The table below compares all six frameworks across packing, dynamic batching, Ray transport, and multimodal paths:

| Framework (Verified Commit) | Container & Packing Format | Dynamic Batching & DP Sync | Rollout → Train Data Plane | Multimodal Pipeline Features |
| :--- | :--- | :--- | :--- | :--- |
| **`verl` V1** (`10ad34e263a8`) | Jagged `NestedTensor` + 1D `rmpad`, Megatron `THD` `PackedSeqParams` | `calculate_workload` + KK LDM, `AllReduce(MAX/MIN)` cap loop + PP end-light order | `TransferQueue` (PR `#5401`: `Simple` / `Mooncake` / `Yuanrong` / `RayRDT`) | `RLHFDataset` `run_in_executor` thread decode, 3D/4D M-RoPE + VLM `rmpad` / THD |
| **`NeMo-RL`** (`dcaba545448b`) | `BatchedDataDict` + wire-jagged `TransferQueue`, Megatron `THD` + HybridEP pre-pad | 6 packers (MFFD default), zero-I/O `shard_meta_for_dp` + `global_forward_pad_seqlen` | `SingleControllerActor` + `TransferQueue` (`simple` / `mooncake_cpu` GDR + NVMe SSD) + DP leader NCCL bcast | Energon `PackedTensor` carrying jagged boundaries over TP broadcast |
| **`ROLL`** (`344f0838734a`) | `DataProto` + 1D sequence packing, `mcore_adapter` THD mixin | Token-budget dynamic batching with DP-aligned micro-batch counts | `RemoteBatch` (PR `#463`, `RowRemoteBatch` on `TransferQueue`) + lazy `materialize` | `rlvr_vlm` on `RemoteBatch`, 16 storage units to bypass 4 GB `msgpack` cap |
| **`AReaL`** (`7379e0d8e192`) | Flat 1D packing `seqpack.py`, Megatron packed CP | `MicroBatchSpec` (`ffd` / `kk`) + `n_mbs` / `n_mbs_divisor` sync | Replay buffer + sharded `RTensor` RPC transport | **Group-shared `processor_cache` + `RTensor(preserve_tensor_aliases=True)` 1:G dedup** |
| **`Miles` / `Slime`** (`693d7cb74c02`) | Megatron `THD` + FSDP/TorchTitan `packed_sequences` | Token-budget micro-batches + `dp_schedule` cross-step session lock | `DefaultDataBuffer` + shared memory / sticky router (P2P RDMA weights) | **Single-sentinel rollout emission**, trainer-side grid/audio expansion + CP `log_probs` re-alignment |
| **`OpenRLHF`** (`69686e5d108a`) | `--packing_samples` 1D packing + Ring Attention | `get_seqlen_balanced_partitions` + ZeRO-3 equal-MB round-up | `RemoteExperienceMaker` + Ray `ObjectRef` / Plasma store | `mm_train_inputs_list` dispatched via `RayActorGroup` |

---

## 4. Multimodal RL (Image, Audio, Video): Payload Volume and Five Engineering Solutions

Long-context text makes the data plane worth optimizing, whereas **image, audio, and video RL** increases payload volume by orders of magnitude. Reusing text-era `DataProto` transport for VLM or Omni RL often crashes step 1 with host OOM, `/dev/shm` exhaustion, or `pickle` stalls.

### 4.1 Byte Volume Across Modalities and the GRPO Group Multiplier

Below we compute exact byte sizes using native dynamic-resolution VLM parameters (Qwen2.5-VL / Qwen3-VL: `patch_size=14`, `temporal_patch_size=2`, 3 RGB channels, so $d_p = 3 \times 2 \times 14 \times 14 = 1{,}176$) plus typical audio and video formats. The table covers one prompt and one global batch of 512 prompts at $G = 8$ (4,096 trajectories) and $G = 16$ (8,192 trajectories) in binary units ($1\text{ MiB} = 2^{20}\text{ B}$, $1\text{ GiB} = 2^{30}\text{ B}$):

| Modality & Specification | Encoded / Raw Compact Size | Decoded Float Tensor (FP32 / BF16) | 512 Prompts × 1 Copy (Deduplicated) | 512 Prompts × $G=8$ (Naive Repeat) | 512 Prompts × $G=16$ (Naive Repeat) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Text 4K–16K tokens** (`int32` IDs / 8K `int64`+`logp`+mask) | `16–64 KiB` (IDs) | `104 KiB` (8K full fields) | `0.05 GiB` | `0.41 GiB` | `0.81 GiB` |
| **Audio 120 s @ 16 kHz** (FLAC/Opus vs waveform / 128-Mel) | `~0.5–1.5 MiB` | `7.32 MiB` (wav) / `5.86 MiB` (Mel) | `2.93–3.66 GiB` | `23.4–29.3 GiB` | `46.9–58.6 GiB` |
| **Single image 1008×1008** (`grid=(1,72,72)` = 5,184 patches) | `~0.25 MiB` (JPEG) | `23.26 MiB` / `11.63 MiB` | `11.63 GiB` (FP32) / **`0.125 GiB` (JPEG)** | **`93.02 GiB`** (FP32) | **`186.05 GiB`** (FP32) |
| **High-res image 2016×2016** (`grid=(1,144,144)` = 20,736 patches) | `~1.0 MiB` (JPEG) | `93.02 MiB` / `46.51 MiB` | `46.51 GiB` (FP32) / `0.50 GiB` (JPEG) | **`372.1 GiB`** (FP32) | **`744.2 GiB`** (FP32) |
| **Video 64f @ 448×448** (`grid=(32,32,32)` = 32,768 patches) | `~4.0 MiB` (MP4) | `147.00 MiB` / `73.50 MiB` | `73.50 GiB` (FP32) / **`2.00 GiB` (MP4)** | **`588.00 GiB`** (FP32) | **`1,176.00 GiB`** (1.15 TiB) |
| **Long video 128f @ 560×560** (`grid=(64,40,40)` = 102,400 patches) | `~10.0 MiB` (MP4) | `459.38 MiB` / `229.69 MiB` | `229.69 GiB` (FP32) / `5.00 GiB` (MP4) | **`1,837.5 GiB`** (1.79 TiB) | **`3,675.0 GiB`** (3.59 TiB) |

Two failure mechanisms stand out from these numbers.

First, the GRPO group multiplier pushes single-step volume from GiB to TiB. Repeating 512 text prompts $G=8$ times costs only 0.41 GiB. Repeating 512 64-frame 448×448 videos $G=8$ times as decoded FP32 tensors grows to **588.00 GiB**, or **1.15 TiB** at $G=16$. That volume exceeds single-node Driver RAM and `/dev/shm`.

Second, placing ragged media inside `non_tensor_batch` breaks `pickle` sharing. Image resolutions and video frame counts vary across samples, so `pixel_values` and `PIL.Image` objects cannot stack into a fixed 2D tensor. Legacy collators (`verl/utils/dataset/rl_dataset.py` `collate_fn`) therefore store `multi_modal_data` and `multi_modal_inputs` in `np.ndarray(dtype=object)`. Calling `DataProto.repeat(G)` runs `np.repeat(val, G, axis=0)`, which duplicates only object pointers inside the Driver. Once `chunk()` splits the batch across workers and Ray RPC or `msgpack` serializes each chunk separately, cross-chunk memoization disappears. The runtime pickles each image or video $G$ times, saturating CPU cores, memory bandwidth, and Plasma storage.

### 4.2 Wire Reduction: 1:G Deduplication, Lazy Decode, and Frozen-Encoder Trade-Offs

Three transport-layer techniques cut multimodal data-plane traffic by two to three orders of magnitude. The figure below compares log-scale batch volume across compression stages and traces the zero-pixel-return rollout-to-trainer pipeline:

![Quantitative log-scale comparison of multimodal GRPO batch byte volumes for 512 prompts times G=8 and the three-stage deduplicated lazy-decode pipeline](./assets/rl-multimodal-grpo-dedup-compression.svg)

#### Solution 1: Prompt-Level 1:G Group Deduplication

In GRPO, RLOO, and DAPO, all $G$ responses in one prompt group condition on the exact same image, audio clip, or video. Storage and preprocessing should materialize **1** media payload per `prompt_id` (or content hash) while all $G$ trajectories share lightweight references (`1:G` sharing).

**`inclusionAI/AReaL`** (`tests/v2/inference_service/test_group_multimodal_transport.py`) demonstrates this pattern in code. Its v2 data proxy attaches one shared `processor_cache` to each GRPO group so $G$ rollout requests invoke preprocessing once (`processor.call_count == unique_images`) and write **1** `RTensor` shard. When training calls `RTensor.localize(trajectory, preserve_tensor_aliases=True)`, each shard crosses the network **once** and localizes into $G$ references aliasing the same tensor. This cuts multimodal volume by $G\times$ ($8\times\text{–}16\times$) with zero information loss.

#### Solution 2: Pass Encoded Bytes or URIs Without Returning Raw Media From Rollout

Even after 1:G deduplication, 512 64-frame videos occupy 73.50 GiB as FP32 `pixel_values`, whereas H.264/MP4 encoded bytes take **2.00 GiB** (**36.8×** smaller). For 512 1008×1008 images, JPEG bytes occupy **0.125 GiB** versus 11.63 GiB FP32 (**93×** smaller, or **744×** smaller than naive $G=8$ FP32). When media sits on shared storage (Lustre, object store, or distributed cache), passing 512 ~256-byte URIs or `sample_id`s puts just **128 KiB** on the control wire.

Multimodal RL pipelines enforce two rules based on this gap.

First, Rollout never sends raw media tensors back to the Trainer. Rollout decodes prompt media locally to generate text responses, then writes back only `response_token_ids`, `rollout_log_probs`, `reward`, and `sample_id` (plus lightweight URIs for newly generated multi-turn visual observations). The Trainer reloads encoded bytes directly from shared storage or cache by `sample_id`, removing the heaviest return transfer across the cluster.

Second, the Trainer decodes encoded bytes lazily at ingress. A background CPU thread pool (or GPU `nvJPEG` / NVIDIA DALI) decodes JPEG, MP4, or FLAC into `pixel_values` right before ViT or audio forward. Avoid running synchronous PIL, `qwen_vl_utils`, or `smart_resize` calls directly on an `asyncio` AgentLoop event loop, which blocks hundreds of concurrent HTTP sockets. `verl`'s `RLHFDataset.process_vision_info` (`verl/utils/dataset/rl_dataset.py` L444–L458) offloads decoding via `loop.run_in_executor(None, ...)`, using GIL release in PIL and NumPy to keep the event loop responsive.

#### Solution 3: Exact Byte Accounting for Frozen Versus Unfrozen Encoders

Many VLM RL runs freeze the vision or audio encoder (`freeze_vision_tower=True`) and train only the LLM parameters. Engineers often ask whether caching post-projector visual embeddings in the data plane avoids repeated ViT forward passes on the Trainer.

Exact byte counts for Qwen2.5-VL-7B (2×2 spatial merger cutting tokens by $4\times$, LLM hidden size $D = 3{,}584$, BF16 at 2 bytes per element) clarify the trade-off.

For a `1008×1008` image (5,184 patches merged to **1,296 visual tokens**), an unfrozen ViT needs `pixel_values` for backward: `23.26 MiB` (FP32) or `11.63 MiB` (BF16). Caching frozen post-projector `[1296, 3584]` BF16 embeddings takes **`8.86 MiB`**. That cache is **2.62×** smaller than FP32 `pixel_values` and **1.31×** smaller than BF16 `pixel_values`, yet **35× larger** than `0.25 MiB` JPEG bytes.

For a 64-frame `448×448` video (32,768 patches merged to **8,192 visual tokens**), an unfrozen ViT needs `147.00 MiB` (FP32) or `73.50 MiB` (BF16). Caching frozen post-projector `[8192, 3584]` BF16 embeddings takes **`56.00 MiB`**, which is **2.62×** smaller than FP32 yet **14× larger** than `4.0 MiB` MP4 bytes.

Caching visual embeddings is therefore not automatically smaller on the wire than shipping encoded media. The decision depends on two conditions.

When `freeze_vision_tower=False`, ViT backward requires raw `pixel_values`, so cached embeddings cannot work. Use 1:G encoded bytes or URIs with lazy Trainer decode.

When `freeze_vision_tower=True`, caching 1:G shared BF16 `[N_vis, D]` embeddings pays off only when two conditions hold together. First, Rollout and Trainer must be **colocated or linked by high-bandwidth RDMA / shared DRAM**. Second, each step must consume those prompts across multiple passes (multi-epoch Actor updates, Reference `log_probs`, and Critic forward). Over slower networks with single-pass consumption, shipping compact JPEG/MP4 bytes and running ViT locally is faster and uses less memory.

### 4.3 Multimodal Patch Packing and Heterogeneous Cross-DP Load Balancing

Once multimodal payloads reach the GPU, two layout tasks remain: **packing variable-resolution patches without spatial padding** and **balancing mixed-modality encoder compute across DP ranks**.

![Variable-resolution ragged multimodal patch packing with 3D M-RoPE injection and two-stage All-to-All vision encoder load balancing across DP ranks](./assets/rl-multimodal-patch-pack-and-dp-balance.svg)

#### Solution 4: Ragged Patch Packing, Sentinel Expansion, and M-RoPE Alignment

Older VLMs (such as LLaVA with fixed 336×336 grids) rescale all images to one grid, causing resolution distortion and spatial padding. Native dynamic-resolution VLMs (Qwen2.5-VL, Qwen3-VL, Kimi-VL) flatten all images and video frames in a micro-batch into one 2D ragged tensor.

On the vision side, the packer concatenates per-image `(1, H_i, W_i)` and per-video `(T_i, H_i, W_i)` patches into `pixel_values [total_patches, d_p]`. It derives `cu_seqlens_vit` from `image_grid_thw` and `video_grid_thw` and runs ViT FlashAttention varlen with zero spatial padding.

On the LLM side, 2×2 spatial merging reduces visual tokens before splicing them into the packed 1D text stream. The model builds multi-dimensional **M-RoPE `position_ids`** (`[3, 1, T_total]` for Temporal, Height, Width, or `[4, 1, T_total]` in `verl`'s `FSDPEngineWithLMHead`), resetting at every `cu_seqlens` boundary.

Two open-source implementation details address common multimodal packing issues.

In **`Miles`** (`miles/backends/training_utils/data/multimodal.py`), Rollout emits only **1** media sentinel token per image or audio clip to avoid bloating `input_ids` during generation. On the Trainer, `expand_multimodal_rollout_data_in_place` expands sentinels using `grid_thws` or `mm_audio_num_tokens`. When `CP > 1` with `qkv_format="thd"`, it also re-gathers and re-slices `rollout_log_probs` automatically.

In **`NeMo-RL`** (`nemo_rl/data/energon/multimodal/packing.py`), TP replica broadcasts reject Python lists of jagged tensors. Energon wraps per-pack `cu_seqlens` and `cu_seqlens_padded` in `PackedTensor(boundaries, dim_to_pack=0)` so NCCL can broadcast them directly.

#### Solution 5: Heterogeneous Multimodal Batching and Two-Stage DP Balancing

When training mixes text prompts, single images, multi-image documents, audio, and long videos, **balancing DP ranks only by LLM sequence length creates severe ViT stragglers**. Suppose DP Rank 0 holds a 64-frame video prompt plus a short answer (8K LLM tokens, 32,768 ViT patches). Meanwhile, DP Rank 1 holds an 8K text-only trajectory with 0 ViT patches. Both ranks spend equal time in the LLM layers, while DP Rank 1 sits idle during Rank 0's ViT forward and backward passes.

Two complementary methods handle heterogeneous multimodal workloads.

The first method is **two-stage All-to-All balancing for the vision encoder**, implemented in `ByteDance-Seed/VeOmni` (`0ad0411835c3`, `Qwen3VLEncoderDataBalance` in `veomni/utils/data_balance/data_balance.py`). This method separates ViT balancing from LLM balancing. Before ViT forward, `balance_data(pixel_values, grid_thw)` gathers patch counts $p_i = T_i \cdot H_i \cdot W_i$ across DP, partitions items greedily by quadratic cost $w_i = p_i^2$ (`post_mbs_balancing_greedy_without_pad`), and runs a cross-DP `All-to-All` to spread patches evenly across GPUs. After ViT forward (including `deepstack_feature_lists`), `data_bridge()` runs `reverse_all_to_all_redistribution` to return visual embeddings to their original DP owners for the LLM-balanced pass. During backward, gradients flow back through that reverse `All-to-All` to the GPU that ran ViT forward.

The second method is **static joint cost-model DP sharding**. When inter-node bandwidth is tight or the vision encoder is frozen, the driver weights samples with a joint cost inside `shard_meta_for_dp` or Karmarkar-Karp:

$$
W_{\text{total}} = \alpha \cdot W_{\text{ViT}}(N_{\text{patch}}) + W_{\text{LLM}}(L_{\text{seq}})
$$

Offline profiling calibrates $\alpha$ as the latency ratio between one visual patch and one LLM token. Static joint sharding avoids extra `All-to-All` transfers. However, when one long video dominates a micro-batch, two-stage `All-to-All` redistribution is still required to split encoder work across GPUs.

---

## 5. Architecture Selection and Troubleshooting Checklist

### 5.1 Selecting a Data-Plane Stack by Workload Scale

Not every RL workload requires distributed RDMA storage and two-stage encoder `All-to-All` on day one. Choose the stack by workload scale:

| Workload Profile | Tensor Container & Packing | Rollout → Train Data Plane | Multimodal & Balancing Priorities |
| :--- | :--- | :--- | :--- |
| **Small/medium text RL** ($\le 32$ GPUs, response $\le 4\text{K}$) | Flat 1D `rmpad` or Megatron `THD` + `use_dynamic_bsz=True` | `verl` `DataProtoFuture` / local shared-memory queue | Enforce `same_micro_num_in_dp=True` and global token-mean loss |
| **Large-scale long-CoT / Agentic RL** (100–1,000+ GPUs, 16K–128K) | PyTorch Jagged `NestedTensor` across transport & `TensorDict`, zero-copy unwrap to `rmpad` / `THD` (upgrade to Prefix-Tree Packing when prefix sharing is high) | `TransferQueue` (`Mooncake` RDMA / `RayRDT`) + zero-I/O `shard_meta_for_dp` + DP leader fetch with intra-replica NCCL broadcast | Add CP local `log_probs`, quadratic `calculate_workload`, and PP end-light ordering |
| **Multimodal RL (Image / Audio / Video)** | Jagged NJT / `THD` for text, ragged `[total_patches, d_p]` + `grid_thw` + M-RoPE + single-sentinel expansion | Mandatory 1:G content-addressed store + encoded bytes (JPEG/MP4/FLAC) + lazy Trainer decode, **never ship raw pixels back from Rollout** | Unfrozen ViT: lazy decode + two-stage `All-to-All` encoder balance, Frozen ViT: evaluate local BF16 feature cache only for colocated multi-pass reuse |

### 5.2 Five High-Frequency Failure Modes

#### 1. Random NCCL Watchdog Hangs After Enabling `use_dynamic_bsz`

Verify that `same_micro_num_in_dp=True` is active across Actor, Ref, and Critic roles. Confirm that the `num_micro_batches` feasibility retry loop runs `AllReduce(MIN)` across DP. Under Megatron MoE HybridEP, verify `moe_hybridep_prepad_packed_inputs: true` or `global_forward_pad_seqlen`.

#### 2. Intermittent Single-Step OOMs With Sequence Packing Enabled

Confirm that the planner checks indivisible-sample overflow instead of trusting `ceildiv(total_seqlen, max_token_len)`. When `pad_to_length` or `2 * TP * CP` Zigzag alignment is active, apply `sequence_length_alignment` before bin packing so post-pack padding never exceeds `max_token_len`.

#### 3. Ray Driver CPU Spikes, Growing Host RAM, or `/dev/shm` Alerts

Audit `non_tensor_batch` for large `object`-dtype arrays or duplicated `PIL.Image` and `pixel_values` objects. Check whether `DataProto.concat` and `repeat(G)` still run on the Driver instead of `TransferQueue` or `RemoteBatch`. On `ROLL` `SimpleStorage`, raise `num_data_storage_units` to stay under the 4 GB `msgpack` cap.

#### 4. Low Multimodal Rollout Concurrency and HTTP Timeouts

Check whether synchronous image or video decoding (`PIL`, `cv2`, `smart_resize`) runs directly on the `asyncio` event loop. Move decoding to a thread pool (`run_in_executor`) or dedicated preprocessing workers.

#### 5. Sawtooth GPU Utilization and Idle DP Ranks in Multimodal Training

Compare per-rank ViT forward/backward bars against LLM forward/backward bars in a profiler. Flat LLM bars paired with uneven ViT bars show text-only DP balancing is causing ViT stragglers. Enable two-stage `All-to-All` encoder balancing or a joint ViT+LLM cost model.

---

## References

1. verl-project. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)** (`main` verified at commit `10ad34e263a8`, 2026-12-25; including `verl/utils/tensor/seqlen_balancing.py`, `verl/utils/tensor/tensordict_utils.py`, `verl/workers/engine/fsdp/transformer_impl.py`, `verl/utils/dataset/rl_dataset.py`, `verl/protocol.py`, and `docs/data/transfer_queue.md`). — Primary source for Jagged `NestedTensor` containers, Karmarkar-Karp DP-synced dynamic batching, thread-pool vision decoding, and `TransferQueue` integration.
2. NVIDIA NeMo-RL Team. **[NVIDIA-NeMo/RL: Scalable and Modular Post-Training Library](https://github.com/NVIDIA-NeMo/RL)** (`main` verified at commit `dcaba545448b`, 2026-12-24; including `nemo_rl/data_plane/README.md`, `nemo_rl/data_plane/preshard.py`, `docs/design-docs/sequence-packing-and-dynamic-batching.md`, `nemo_rl/data/energon/multimodal/packing.py`, and `tests/unit/data_plane/test_codec_jagged.py`). — Primary source for the wire-jagged codec, six bin-packing algorithms, zero-I/O `shard_meta_for_dp`, DP leader broadcast, and HybridEP pre-padding.
3. Alibaba ROLL Team. **[alibaba/ROLL](https://github.com/alibaba/ROLL)** (`main` verified at commit `344f0838734a`, 2026-12-09; including `docs_roll/docs/User Guides/Advanced Features/remote_batch_transfer.md` and `sequence_packing.md`); and Weixun Wang, Shaopan Xiong, Gengru Chen, Wei Gao, et al. **[Reinforcement Learning Optimization for Large-Scale Learning: An Efficient and User-Friendly Scaling Library (ROLL)](https://arxiv.org/abs/2506.06122)** (`arXiv:2506.06122`, 2025). — Primary source for `RemoteBatch` lazy materialization and the 4 GB `msgpack` sharding boundary.
4. inclusionAI AReaL Team. **[inclusionAI/AReaL](https://github.com/inclusionAI/AReaL)** (`main` verified at commit `7379e0d8e192`, 2026-12-25; including `docs/en/algorithms/sequence_packing.md`, `areal/utils/seqpack.py`, and `tests/v2/inference_service/test_group_multimodal_transport.py`); and Wei Fu et al. **[AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298)** (`arXiv:2505.24298`, 2025). — Primary source for `MicroBatchSpec` (FFD/KK) and group-level 1:G `processor_cache` / `RTensor` alias deduplication.
5. RadixArk & Miles Team. **[radixark/miles](https://github.com/radixark/miles)** (`main` verified at commit `693d7cb74c02`, 2026-12-25; including `miles/backends/training_utils/data/multimodal.py`), **[THUDM/slime](https://github.com/THUDM/slime)** (`main` verified at commit `7acc88139631`, 2026-12-18), and **[Miles v0.1: Production-Level Post-Training](https://arxiv.org/abs/2609.08368)** (`arXiv:2609.08368`, 2026). — Primary source for single-sentinel multimodal rollout emission, trainer-side expansion with CP `log_probs` re-alignment, and `DefaultDataBuffer`.
6. OpenRLHF Team. **[OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)** (`main` verified at commit `69686e5d108a`, 2026-12-17; including `openrlhf/trainer/ppo_utils/experience_maker.py`). — Primary source for `--packing_samples`, ZeRO-3 equal micro-batch rounding, and `RemoteExperienceMaker` Ray dispatch.
7. NVIDIA Megatron-LM Team. **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)** (`main` verified at commit `f1cd7f6b7405`, 2026-12-24; including `megatron/core/packed_seq_params.py`). — Primary source for `THD` format, dual `cu_seqlens` in `PackedSeqParams`, `seq_idx` precomputation, and runtime dynamic CP fields.
8. ByteDance Seed VeOmni Team. **[ByteDance-Seed/VeOmni](https://github.com/ByteDance-Seed/VeOmni)** (`main` verified at commit `0ad0411835c3`, 2026-12-25; including `docs/usage/data_packing_and_dyn_bsz.md` and `veomni/utils/data_balance/data_balance.py`). — Primary source for `pad_packed_to_length`, `dyn_bsz_count_mode`, and two-stage `Qwen3VLEncoderDataBalance` `All-to-All` encoder balancing.
9. Zhenyu Han, Ansheng You, Haibo Wang, Kui Luo, et al. **[AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training](https://arxiv.org/abs/2507.01663)**. arXiv:2507.01663, 2025; and **[Ascend/TransferQueue](https://github.com/Ascend/TransferQueue)**. — Foundational paper and open-source implementation of decoupled control/data planes in `TransferQueue`.
10. Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256. — Original architecture paper for `verl`'s single-controller and hybrid-engine design.
11. Tri Dao. **[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)**. ICLR 2024 / arXiv:2307.08691. — Kernel foundation for `flash_attn_varlen_func` and `cu_seqlens` block-diagonal causal attention.
12. Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge et al. **[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)**. arXiv:2502.13923, 2025. — Native dynamic-resolution patch packing (`patch_size=14`, `temporal_patch_size=2`, 2×2 spatial merging) and M-RoPE specification.
13. Narendra Karmarkar and Richard M. Karp. **[The Differencing Method of Set Partitioning](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1982/CSD-82-113.pdf)**. Technical Report UCB/CSD-82-113, UC Berkeley, 1982. — Theoretical foundation of the Karmarkar-Karp (LDM) multi-way number partitioning heuristic.
