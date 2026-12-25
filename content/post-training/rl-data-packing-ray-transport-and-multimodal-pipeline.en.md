---
title: "RL Training Data Planes: Sequence Packing, NestedTensor, Ray Transport, and Multimodal Pipelines"
subtitle: "From variable-length tensor compression and Karmarkar-Karp DP sync to decoupled TransferQueue transport and image, audio, and video RL data planes"
keywords: ["Sequence Packing", "NestedTensor", "TransferQueue", "Ray", "Multimodal RL"]
summary: "Long-tail rollouts and multimodal inputs shift the post-training bottleneck from GPU compute to the data plane. Grounded in main-branch code from verl, NeMo-RL, ROLL, AReaL, Miles, OpenRLHF, and VeOmni, this guide dissects five tensor packing layouts, DP-synchronized dynamic batching, decoupled Ray transport planes, and payload compression for image, audio, and video RL."
sourceUpdated: "2026-12-25"
---

In short, single-turn text RLHF, the training data plane rarely shows up on a profiler: 512 prompts of similar length padded into a 2D `[B, S]` tensor and broadcast through a Ray Driver total a few tens of MiB—negligible next to forward and backward compute.

Once post-training moves to long chain-of-thought reasoning (RLVR), multi-turn Agentic RL, and multimodal (image, audio, video) workloads, three assumptions behind that data plane break simultaneously:

1. **Heavy-tailed sequence lengths**: A single batch mixes 256-token short answers with 32K-token reasoning traces, leaving 60%–90%+ of HBM, FLOPs, and serialization bandwidth spent on padding tokens in a 2D padded tensor.
2. **Single-controller Ray transport bottlenecks**: Classic single-controller pipelines route full `DataProto` payloads through a single Ray Driver for `concat`, `repeat`, and `chunk` before writing to Plasma `/dev/shm`, saturating Driver RAM, Python `pickle` CPU, and the head-node NIC.
3. **Multimodal payloads multiplied by GRPO group size**: Decoded float tensors for a high-resolution image or a 64-frame video are hundreds to thousands of times larger than text tokens. Multiplied by a GRPO group size of $G = 8\text{–}16$, a single global batch inflates into hundreds of GiB or even TiB, exhausting host RAM and `/dev/shm`.

This guide walks through four layers—tensor packing representations, cross-DP dynamic micro-batching, Ray rollout-to-train transport, and multimodal RL data-plane architecture—verified against open-source `main` branches as of December 2026.

> [!NOTE] Scope Boundaries with Companion Guides
> - [LogP Memory Optimization under Context Parallelism and Sequence Packing](/post/verl-cp-packing-logp-memory-opt): focuses on computing `log_probs` locally after the LM head before gathering scalars across CP, plus causal shift alignment; this article focuses on how data is packed, binned, and transported before entering the model.
> - [Async RL System Architecture Evolution: verl, AReaL, ROLL, NeMo-RL, and Miles](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles): covers asynchronous control loops, partial rollout, and staleness samplers; this article focuses on the data plane carrying variable-length tensors and multimodal payloads.
> - [Trajectory Compaction and Branching in Agentic RL](/post/agentic-rl-trajectory-compaction-branching) and [Harbor, Harbor Hub, and the Agentic RL Ecosystem](/post/harbor-agentic-rl-harness-ecosystem): cover TITO gateways and prefix-tree training; Section 1.2 briefly contrasts flat 1D packing against prefix-shared tree packing.
> - [Megatron-LM Loss Scaling Evolution and Parallel Equivalence](/post/megatron-loss-scaling-evolution-and-parallel-equivalence) and [PyTorch H2D/D2H Async Transfer and CPU Offload](/post/pytorch-async-transfer-cpu-offload-pipeline): correspond to variable-microbatch gradient normalization in Section 2.3 and pinned-memory DMA / offload boundaries in Section 3.2.

---

## 1. Variable-Length Trajectory Packaging and Compression Spectrum

### 1.1 Why 2D Padding Breaks Under RL Long-Tail Distributions

In standard PyTorch batching, $B$ variable-length samples are padded to the batch maximum $S_{\max} = \max_{1 \le i \le B} L_i$, forming a dense 2D tensor `[B, S_max]` paired with an `attention_mask`. The fraction of wasted padding slots is:

$$
\text{Waste}_{\text{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot S_{\max}}
$$

Response lengths in RLVR math and coding tasks follow heavy-tailed distributions. Two concrete examples show the magnitude of the waste:

- **4-sample micro-batch**: For lengths `[1200, 320, 4096, 640]`, valid tokens total $6{,}256$, while the 2D padded matrix holds $4 \times 4{,}096 = 16{,}384$ elements—**61.8%** padding waste.
- **32-sample long-tail batch**: For $B = 32$ containing 24 short trajectories (512 tokens), 6 medium trajectories (2,048 tokens), 1 long trajectory (8,192 tokens), and 1 straggler hitting 32,768 tokens, valid tokens total $24 \times 512 + 6 \times 2{,}048 + 8{,}192 + 32{,}768 = 65{,}536$, whereas the 2D padded matrix allocates $32 \times 32{,}768 = 1{,}048{,}576$ slots—**93.75% padding waste**.

RL trajectories also suffer from **dual-side padding**. During batched generation, prompts are typically left-padded so generation starts at a shared column, while variable-length responses are right-padded. Valid tokens end up sandwiched in the middle band with padding on both sides. Even if 2D attention enables `mask_compress` to skip trailing all-pad columns, FFN linear projections, saved activations, and interior padded segments still consume GPU memory and FLOPs.

### 1.2 Step-by-Step Comparison Across Five Tensor Packaging Formats

To remove that 60%–90%+ overhead, production RL frameworks have converged on five progressively richer tensor representations. The diagram below traces the same 4-trajectory batch from dual-side 2D padding into each compressed memory layout and metadata index:

![Before-and-after memory layout comparison transforming one variable-length RL batch from dual-side 2D padding into Flat 1D Packed, PyTorch Jagged NestedTensor, Megatron THD PackedSeqParams, and Prefix-Shared tree packing](./assets/rl-packing-before-after-layouts.svg)

#### 1. 2D Padded `TensorDict` + `attention_mask`

This is the legacy default in `verl`'s `DataProto` (`verl/protocol.py`) and standard PyTorch `DataLoader` pipelines: every sample is padded to `[B, S_max]` with a matching `attention_mask`. Its advantage is universal slicing, concatenation, and model compatibility; its downside is that compute, HBM activations, and inter-process transfer all scale with $B \cdot S_{\max}$.

The cell-level micro-trace below uses a minimal $B = 3$ batch with `(prompt, response)` lengths `(2, 2)`, `(1, 1)`, and `(3, 3)`—12 valid tokens inside an 18-slot `[3, 6]` grid—to show how dual-side padding creates hollow flanks alongside cell-aligned `attention_mask` and masked-cumsum `position_ids` for left-padded RoPE:

![Detailed 2D dual-padded TensorDict layout for a B=3 batch inside a 3x6 grid showing left-padded prompts, right-padded responses, cell-aligned attention_mask, and masked cumsum position_ids](./assets/rl-detail-2d-dual-padded.svg)

#### 2. Flat 1D Packed / Unpadded (`[1, T_total]` + `cu_seqlens` / `position_ids`)

Flat 1D packing strips all PAD tokens via `unpad_input` (`verl`'s `use_remove_padding` / `rmpad`, `OpenRLHF`'s `--packing_samples`, and `VeOmni`'s `position_ids` packing), concatenating all $B$ valid sequences end-to-end into one contiguous 1D buffer `[1, T_total]` where $T_{\text{total}} = \sum_{i=1}^{B} L_i$.

Every FFN, normalization, and linear projection runs at 100% token density. To prevent cross-sample attention leakage between sequence $i$ and sequence $i+1$, frameworks carry two lightweight metadata arrays:

- **`cu_seqlens`** (Cumulative Sequence Lengths, shape `[B + 1]`, `int32`): records start/end offsets in the flat buffer (`[0, 1200, 1520, 5616, 6256]` for the 4-sample example) and feeds `flash_attn_varlen_func` alongside `max_seqlen` to compute block-diagonal causal attention without materializing a 2D mask.
- **`position_ids`** (per-sample reset): resets to `0` at every sample boundary (`[0..1199, 0..319, 0..4095, 0..639]`) so RoPE phases never bleed across samples; restoring outputs to 2D sample rows uses the saved `indices` via `pad_input`.

One operational boundary matters for graph compilation: because $T_{\text{total}}$ varies every step, raw flat 1D packing triggers repeated recompilations under `torch.compile` or CUDA Graphs. Both `VeOmni` (`docs/usage/data_packing_and_dyn_bsz.md`) and `verl` (`pad_to_length`) solve this with **tail bucket padding (`pad_packed_to_length`)**: real sequences are packed tightly first, and a single dummy pad segment is appended at the tail (with `IGNORE_INDEX` labels and one extra boundary entry in `cu_seqlens`) to stabilize the compiled tensor shape without reintroducing internal holes.

Tracing the same `[3, 6]` micro-batch, the diagram below walks through `unpad_input` extracting the 12 valid tokens with restore `indices = [1, 2, 3, 4, 8, 9, 12..17]`, `cu_seqlens = [0, 4, 6, 12]`, the 12×12 block-diagonal causal attention mask inside `flash_attn_varlen_func`, and the three output options (`pad_input` scatter, zero-repad packed loss, and tail bucket padding):

![Detailed Flat 1D Packed rmpad transformation tracing 3x6 to 1x12 via unpad_input, restore indices, reset position_ids, 12x12 block-diagonal varlen attention mask, pad_input vs direct packed loss, and tail bucket padding](./assets/rl-detail-flat-1d-rmpad.svg)

#### 3. PyTorch `NestedTensor` (Jagged Layout, `torch.jagged`)

Flat 1D packing eliminates compute-time padding, but it decouples the data buffer from its boundary metadata (`cu_seqlens` and `indices`): any batch slicing, shuffling, or filtering must manually keep those sidecar arrays synchronized. Worse, if tensors remain 2D padded while moving from Rollout to Trainer and only unpad inside the model forward, network transfers and host RAM still pay the 60%–90% padding tax.

**PyTorch Jagged `NestedTensor` (NJT, `layout=torch.jagged`)** promotes `cu_seqlens` into a first-class PyTorch tensor type:

- Physical storage consists of a contiguous 1D **`values`** buffer (`[T_total, ...]`) paired with **`offsets`** (`[B + 1]`, `int64`, semantically identical to `cu_seqlens`).
- Logical shape exposes **`(B, j1, ...)`** (where `j1` is a symbolic ragged dimension), allowing NJTs to live directly inside `TensorDict` and support sample-level indexing, concatenation, and splitting without separate masks or manual offset bookkeeping.

Live source checks from December 2026 show NJT anchoring the data containers of two major frameworks:

- **`verl` V1 (`verl-project/verl@10ad34e263a8`)**: `verl/utils/tensor/tensordict_utils.py` implements `nested_tensor_from_tensor_list` and `concat_nested_tensors`, storing `input_ids`, `position_ids`, `log_probs`, `entropy`, and `teacher_ids` as Jagged `NestedTensor`s. At `FSDPEngineWithLMHead.prepare_model_inputs` (`verl/workers/engine/fsdp/transformer_impl.py`), the engine unwraps `input_ids.values().unsqueeze(0)` and `input_ids.offsets()` with zero copy, then re-wraps scalar `log_probs` via `torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)`.
- **`NeMo-RL` (`NVIDIA-NeMo/RL@dcaba545448b`)**: `nemo_rl/data_plane/codec.py` implements a wire-jagged codec (`pack_jagged_fields`, `to_nested_by_length`, `materialize`) that packs variable-length columns into Jagged `NestedTensor`s at every `TransferQueue` write boundary and materializes padded views only on consumer demand.

Engineering teams should keep NJT's current **boundaries** in view: native PyTorch `F.scaled_dot_product_attention` and `torch.compile` support symbolic `j1`, but standard NJT only permits a single ragged dimension, and custom Triton kernels, FlashAttention varlen, Ulysses SP/CP, Megatron-Core, and MoE dispatchers still expect dense tensors. The production pattern is therefore: **keep Jagged `NestedTensor` across transport, buffers, dynamic batching, and `TensorDict` slicing, and zero-copy unwrap `.values()` + `.offsets()` right at the kernel/engine boundary**. Also call `.contiguous()` on per-sample slices before `as_nested_tensor`, preventing non-contiguous views over large backing buffers from failing `values.numel()` checks on some accelerator backends.

Using the same 12-token example of lengths `[4, 2, 6]`, the anatomy below separates NJT's logical `(B=3, j1, D)` TensorDict view from its contiguous physical `_values`, `_offsets`, and cached length bounds, then shows `__torch_dispatch__` routing alongside the zero-copy unwrap and `.contiguous()` guardrails at engine boundaries:

![Detailed PyTorch Jagged NestedTensor anatomy separating logical (B=3, j1, D) view from physical _values and _offsets storage, PyTorch Dispatcher routing, and zero-copy unwrap with contiguity guardrails at FSDP2 and CP boundaries](./assets/rl-detail-pytorch-nested-tensor.svg)

#### 4. Megatron-Core `THD` Format and `PackedSeqParams`

Megatron-LM and TransformerEngine (TE) use **`qkv_format="thd"`** (Total tokens × Heads × Head-dim, replacing `[S, B, H, D]` `sbhd` or `[B, S, H, D]` `bshd`) together with `PackedSeqParams` (`NVIDIA/Megatron-LM@f1cd7f6b7405`, `megatron/core/packed_seq_params.py`).

Unlike bare 1D concatenation, `THD` introduces controlled **per-sample alignment padding** to satisfy multi-dimensional parallelism and low-precision kernels:

- **Dual cumulative pointers**: `PackedSeqParams` tracks both true valid boundaries (`cu_seqlens_q` / `cu_seqlens_kv`) and padded boundaries (`cu_seqlens_q_padded` / `cu_seqlens_kv_padded`).
- **Topology- and quantization-dependent alignment**: TP-SP with contiguous CP aligns each sample to a multiple of $\text{TP} \cdot \text{CP}$; Megatron's default causal load-balanced Zigzag CP splits each sequence into $2 \cdot \text{CP}$ head/tail chunks and therefore aligns each sample to $2 \cdot \text{TP} \cdot \text{CP}$; enabling TE FP8 or NVFP4 adds quantization block alignment (rounding total length to `align_size * 128`).
- **CUDA Graph, Mamba, and HybridEP extensions**: `PackedSeqParams.__post_init__` precomputes `seq_idx` (`[0,0,0,1,1,2,2,...]`) from `cu_seqlens_q_padded` and `total_tokens` for Mamba/hybrid CUDA Graph capture, and carries `local_cp_size`, `cp_group`, and `cp_partition_mode` for runtime dynamic CP. Under MoE Expert Parallelism, uneven packed lengths across EP ranks can hang overlapped collectives; `NeMo-RL` adds `moe_hybridep_prepad_packed_inputs: true` to align packed lengths once before forward rather than issuing per-layer alignment collectives inside every MoE block.

Tracing valid lengths `[4, 2, 6]` under `TP=1, CP=2` (alignment modulus $2 \cdot \text{TP} \cdot \text{CP} = 4$), the diagram below shows why `PackedSeqParams` carries both `cu_seqlens_q = [0, 4, 6, 12]` (valid token mask) and `cu_seqlens_q_padded = [0, 4, 8, 16]` (physical `[16, H, D]` stride), and how Zigzag CP splits each aligned sequence into 4 head/tail chunks across `CP Rank 0` and `CP Rank 1` (8 local tokens each):

![Detailed Megatron-Core THD and PackedSeqParams anatomy showing lengths 4/2/6 aligned to 2*TP*CP=4 (16 tokens), dual cu_seqlens_q vs cu_seqlens_q_padded pointers, seq_idx, TE masking contract, and Zigzag CP rank sharding](./assets/rl-detail-megatron-thd-packedseqparams.svg)

#### 5. Prefix-Shared / Tree Packing (Boundary vs Flat 1D Packing)

All four formats above concatenate trajectories flatly. In GRPO (where $G = 8\text{–}16$ responses share a long prompt) or multi-turn Agentic RL (where branches share tens of thousands of prefix tokens), flat 1D packing still computes the shared prefix $G$ or $K$ times. **Prefix-Shared / Tree Packing** (Tree-MSA, AReaL-DTA, PrefixFlow, psRL) stores the shared prefix once with logical-depth `position_ids` and a tree causal mask, keeping forward outputs and backward gradients exact while cutting prefix compute toward $1/K$. See [Trajectory Compaction and Branching in Agentic RL](/post/agentic-rl-trajectory-compaction-branching) Section 4.3 for tree kernels, MoE routing multiplicity accounting, and tree-aware CP; for single-turn RL or workloads where shared prefixes account for less than 30% of tokens, flat 1D / NJT / THD remains the right default.

Using a minimal GRPO group—one 4-token shared prompt `P` with $G = 3$ responses `R0[3]`, `R1[2]`, and `R2[3]`—the diagram below contrasts 20 repeated flat tokens against 12 tree-packed tokens, highlighting logical-depth `position_ids` restarting at `4`, exact shared-KV backward gradient accumulation, and the 12×12 tree causal attention visibility mask (blue shared-prompt KV column vs hatched sibling-isolation blocks):

![Detailed Prefix-Shared tree packing anatomy for a GRPO group compressing 20 flat tokens to 12 with logical-depth position_ids, exact shared-KV backward gradient accumulation, and a 12x12 tree causal visibility mask](./assets/rl-detail-prefix-tree-packing.svg)

| Packing Format | Physical Memory Layout | Padding Waste | Metadata & Indexing | Framework / Kernel Compatibility | Primary Adopters |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **2D Padded `TensorDict`** | Dense `[B, S_max]` | Severe (60%–90%+) | `attention_mask [B, S_max]` | Universal; zero kernel requirements | Legacy `verl DataProto`, basic prototypes |
| **Flat 1D Packed (`rmpad`)** | Contiguous `[1, T_total]` | 0% (optional tail bucket pad) | External `cu_seqlens`, `position_ids`, `indices` | FlashAttn varlen, FSDP + Ulysses; manual slice sync | `verl` `rmpad`, `OpenRLHF`, `VeOmni` |
| **PyTorch `NestedTensor` (NJT)** | `values [T_total]` + `offsets [B+1]` | 0% | Encapsulated `(B, j1)` tensor object | Native `TensorDict`, SDPA, `torch.compile`; unwrap `.values()` at FA/CP | `verl` V1, `NeMo-RL` TQ wire codec |
| **Megatron-Core `THD`** | Contiguous `[T_padded, H, D]` | Minimal (per-sample align pad) | `PackedSeqParams` (dual `cu_seqlens`, `seq_idx`) | Megatron-Core, TE FP8/NVFP4, Zigzag CP, HybridEP | `verl` Megatron, `Miles`/`Slime`, `NeMo-RL` |
| **Prefix-Shared / Tree Packing** | Deduplicated prefix + branch suffixes | Removes $O(K \cdot L_{\text{prefix}})$ repeats | Tree topology + logical `position_ids` + tree mask | Requires tree-attention or DFS adjoint-cache kernels | MiniMax Tree-MSA, AReaL-DTA, PrefixFlow |

The minimal PyTorch skeleton below bridges a 2D padded batch into a Jagged `NestedTensor`, a zero-copy 1D `rmpad` view, and Megatron `THD` aligned buffers:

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

## 2. Dynamic Batch Size, Balanced Bin Packing, and Cross-DP Synchronization

Flattening a 2D batch into 1D tokens is only half the fix. If micro-batches are still formed by a fixed sample count (for example, `micro_batch_size = 4`), one micro-batch can draw four 16K trajectories (64K tokens) and OOM immediately, while its neighbor draws four 512-token trajectories (2K tokens) and stalls waiting for peers. Production training therefore pairs Sequence Packing with **Dynamic Batch Size** (token-budgeted micro-batching).

### 2.1 Token-Budget Splitting and Analytical FLOPs Workload Modeling

Dynamic Batch Size replaces fixed sample counts with a per-micro-batch token budget: **total valid tokens per micro-batch $\le$ `max_token_len`**.

However, balancing DP ranks or micro-batches by linear token count $\sum L_i$ alone breaks down on long contexts: FFN projections scale linearly as $\mathcal{O}(L)$, whereas self-attention scales quadratically as $\mathcal{O}(L^2)$. One 16K sequence and sixteen 1K sequences carry the same token count, yet the 16K sequence performs $16\times$ more attention FLOPs.

In `verl/utils/tensor/seqlen_balancing.py` (`verl-project/verl@10ad34e263a8`), `calculate_workload()` models analytical FLOPs directly—calling a model's registered `FlopsCounter` estimator when available, and falling back to an explicit linear-plus-quadratic cost:

$$
W(L) = \frac{6 H}{r_{\text{full}}} \cdot L + L^2
$$

where $H$ is `hidden_size` and $r_{\text{full}} \in (0, 1]$ is the fraction of full-attention layers in hybrid linear/sliding-attention architectures ($r_{\text{full}} = 1$ for standard full-attention transformers; when no config is supplied, the fallback linear coefficient defaults to `24576`, matching $H = 4096$).

Across open-source frameworks, bin-packing design choices diverge cleanly:

- **`verl`**: Couples packing and dynamic batching (`use_remove_padding=True` + `use_dynamic_bsz=True`), pre-rounding per-sample lengths by `sequence_length_alignment`, weighting items by `calculate_workload()`, and partitioning with **Karmarkar-Karp**; also supports `force_group_size` (keeping paired RM samples atomic) and `get_group_balanced_partitions` (co-locating same-`uid` shared-prefix groups on one DP rank).
- **`NeMo-RL`**: Treats **Sequence Packing** (concatenating multiple sequences into one packed stream) and **Dynamic Batching** (sorting similar-length sequences into smaller 2D padded micro-batches) as mutually exclusive in `docs/design-docs/sequence-packing-and-dynamic-batching.md`. `nemo_rl/data/packing/algorithms.py` ships six bin packers: **Modified First Fit Decreasing (MFFD, Johnson & Garey 1985)** as the trainer default, **Balanced Greedy Knapsack** for Energon SFT, plus `FFD`, `Greedy Knapsack`, `Concatenative`, and `First Fit Shuffle`.
- **`AReaL`**: Exposes `packing_algorithm` inside `MicroBatchSpec` (`docs/en/algorithms/sequence_packing.md`), supporting fast `ffd` (default) and `kk` (Karmarkar-Karp, recommended for high DP counts and bimodal length distributions).
- **`VeOmni`**: Adds `dyn_bsz_count_mode` (`total` physical tokens vs `effective` non-ignored label tokens) paired with `dyn_bsz_physical_overflow_ratio` (default `1.5`), preventing prompt-heavy samples with short responses from overflowing GPU memory when balancing by effective tokens.

### 2.2 Karmarkar-Karp Partitioning, Hard-Cap Feasibility Retries, and PP Bubble Reordering

Given per-sample workloads, naive greedy assignment (`greedy_partition`, placing each item into the least-loaded bin) leaves wide max-min spreads on bimodal distributions. Both `verl` and `AReaL` use the **Karmarkar-Karp Largest Differencing Method (LDM)**:

1. Wrap each sample in an initial $k$-subset state (one non-empty subset, $k-1$ empty) pushed into a max-heap keyed by `spread = sets[0].sum - sets[-1].sum`.
2. Pop the two states with the largest spread and merge their subsets in opposite sorted order (largest with smallest, second-largest with second-smallest), re-sort, and push back.
3. Repeat until one state remains; its $k$ subsets form a near-optimal balanced partition.

Connecting Karmarkar-Karp directly to `max_token_len` exposes a subtle failure mode: **the lower bound $\lceil \sum L_i / \text{max\_token\_len} \rceil$ does not guarantee that every bin fits under `max_token_len`**. Samples are indivisible, and Karmarkar-Karp balances quadratic workload $W(L)$ rather than raw linear tokens. For example, three samples of length `[5000, 5000, 5000]` under `max_token_len = 8192` have a lower bound of $\lceil 15000 / 8192 \rceil = 2$ micro-batches, yet any 2-way split places two samples together (`10000 > 8192`), triggering OOM or an assertion failure at pack time.

While earlier workarounds wrote custom max-capped heap splitters (`heapq_partition_with_max`), `verl` `main` (`verl/utils/tensor/seqlen_balancing.py` L508–L528) resolves this with a cluster-wide feasibility loop:

1. Reserve alignment headroom (`max_token_len = max_token_len // batch_length_alignment * batch_length_alignment`) and compute the initial `num_micro_batches`.
2. Inside a `while True` loop, run `get_seqlen_balanced_partitions(workloads, num_micro_batches, equal_size=False)` and check whether every local partition satisfies `sum(aligned_lens) <= max_token_len`.
3. Synchronize the boolean flag across the DP group via `dist.all_reduce(within_limit, op=ReduceOp.MIN, group=dp_group)`. If **any** DP rank overflows, every rank increments `num_micro_batches += step` (`step = num_batches_divided_by or 1`) and re-partitions until all ranks pass.

Under Pipeline Parallelism (PP), micro-batch ordering also governs 1F1B warmup and cooldown bubbles. When `use_dynamic_bsz_balance=True`, `verl` sorts partitions by descending workload and reorders them via `micro_bsz_idx[::2][::-1] + micro_bsz_idx[1::2]`, placing **lighter micro-batches at both ends** and heavier ones in the steady-state middle to shrink exposed pipeline bubbles.

![Dynamic Batch Size pipeline showing analytical FLOPs workload modeling, Karmarkar-Karp partitioning with AllReduce(MIN) hard-cap feasibility retries, and unsynced DP deadlock vs synced PP end-light ordering](./assets/rl-dynamic-bsz-kk-dp-sync.svg)

### 2.3 Why Cross-DP Micro-Batch Sync and Global Token Normalization Are Mandatory

Distributed dynamic micro-batching enforces two non-negotiable invariants:

1. **`same_micro_num_in_dp=True` prevents NCCL collective deadlocks**: Under FSDP, ZeRO-3, and Megatron DDP, collective operations fire inside each micro-batch (parameter All-Gather, MoE All-to-All) and at the step-end gradient reduction. If DP Rank 0 packs 3 micro-batches while DP Rank 1 packs 4, Rank 0 finishes MB 3 and enters step-end gradient `AllReduce` while Rank 1 enters MB 4 and waits inside FSDP `AllGather`—**locking both ranks on mismatched collectives until NCCL Watchdog times out**.
   Every major framework enforces uniform micro-batch counts across DP:
   - `verl`: runs `AllReduce(MAX)` on the initial `num_micro_batches`, respects `min_num_micro_batch` (PP) and `roundup_divisible(..., num_batches_divided_by)` (VPP), synchronizes the feasibility loop with `AllReduce(MIN)`, and even `AllReduce`s fatal constraint violations (`max_group_token_len`, `min_num_groups`) before raising `ValueError` so no single rank aborts early and hangs its peers.
   - `NeMo-RL`: plans all per-rank bins once on the driver via `preshard.shard_meta_for_dp` (`bin_count_multiple=DP_world`) and attaches `micro_batch_indices` to `meta.extra_info`, explicitly prohibiting workers from re-packing locally.
   - `OpenRLHF`: rounds `num_batch` up to a multiple of effective DP actors in `experience_maker.py`, noting explicitly that ZeRO-3 parameter gathering requires identical forward counts across DP ranks.
2. **Dynamic micro-batches require global token-level loss normalization**: Because each micro-batch now holds a different number of samples and valid tokens (e.g., MB 1 holds one 8K trajectory while MB 2 holds eight 1K trajectories), averaging loss per micro-batch and dividing by $G$ reproduces the gradient weighting distortion derived in [Megatron-LM Loss Scaling Evolution and Parallel Equivalence](/post/megatron-loss-scaling-evolution-and-parallel-equivalence). Dynamic Batch Size must pair with **global token-mean normalization** (Megatron `--calculate-per-token-loss` or DAPO `token-mean`: sum per-token losses across all DP ranks and micro-batches, then divide once by $N_{\text{global}}$) while preserving the local-logprob alignment rules from [LogP Memory Optimization under CP and Sequence Packing](/post/verl-cp-packing-logp-memory-opt).

> [!TIP] Protecting the Backward-Start Memory Peak
> Even with Sequence Packing and `max_token_len` caps, Actor updates hit peak HBM right as backward starts and recomputed activations peak simultaneously. Because forward and backward passes do not read AdamW first/second moments (~$8\Psi$ bytes before sharding), decoupling `backward` from `optimizer.step`—keeping optimizer moments in pinned host memory during forward/backward and swapping them in only around `optimizer.step`—frees substantial HBM headroom for higher `max_token_len` budgets (see [PyTorch H2D/D2H Async Transfer and CPU Offload](/post/pytorch-async-transfer-cpu-offload-pipeline) for pinned-memory and non-blocking DMA boundaries).

The skeleton below captures the workload estimation, `AllReduce(MAX/MIN)` feasibility loop, and PP light-ends ordering:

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

## 3. Rollout-to-Train Data Movement in Ray-Based RL Frameworks

Once intra-node packing and DP balancing are solved, the next bottleneck on multi-node clusters shifts outside the GPU to the **Ray transport path connecting Rollout workers to Trainer ranks**.

### 3.1 Why Single-Controller DataProto, Driver RPC, and Plasma Shared Memory Stall

Early Ray-based RL frameworks (exemplified by `verl`'s legacy `RayPPOTrainer` prior to v0.9) coupled control flow and bulk tensor movement on a single Python Driver:

1. **Fan-in to one Driver**: Dozens or hundreds of Rollout workers return `DataProto` objects (`batch: TensorDict` plus `non_tensor_batch: dict[str, np.ndarray(dtype=object)]`) over Ray RPC to the single Driver process.
2. **Driver-side concatenation, duplication, and sharding**: The Driver runs `DataProto.concat()`, GRPO `repeat(G)`, reward/advantage computation, and `chunk()` for the training DP mesh.
3. **Fan-out via Plasma Object Store**: The Driver serializes each shard into Ray's Plasma store (backed by Linux `/dev/shm`), from which every Trainer rank calls `ray.get()` and deserializes its slice.

Beyond a few dozen GPUs or 16K–32K contexts, this design hits four compounding limits:

- **Driver RAM doubling and OOM**: `concat` allocates a full global contiguous buffer, while `repeat`, `chunk`, and Plasma serialization create overlapping copies whose footprint grows linearly with global batch size.
- **Python `pickle` overhead on `non_tensor_batch`**: Ray maps contiguous numeric NumPy/PyTorch buffers cleanly through shared memory, but `non_tensor_batch` stores ragged lists, conversation histories, tool JSON, and media objects inside `np.ndarray(dtype=object)`. Every cross-process hop triggers Python `pickle` serialization/deserialization and multi-second GC pauses on the Driver CPU.
- **Plasma `/dev/shm` ceiling and object size caps**: Container `/dev/shm` is typically capped at 30%–50% of host RAM, so bulk writes trigger disk object spilling; furthermore, `alibaba/ROLL` (`remote_batch_transfer.md`) documents a hard **4 GB per-object `msgpack` limit**, forcing large `non_tensor_batch` payloads to be sharded across multiple storage units.
- **Head-node NIC fan-in/fan-out congestion**: In disaggregated clusters, every byte crosses the network twice—Rollout pool → Driver NIC → Trainer pool—bottlenecking the entire cluster on one host's NIC.

### 3.2 Modern Data-Plane Architectures Across Six Open-Source Frameworks

Between 2025 and 2026, open-source RL frameworks converged on a clean split: **keep orchestration centralized on a lightweight single controller passing KB-scale metadata and keys, while moving bulk tensors worker-to-worker through a distributed data plane**.

![Comparison between legacy coupled Ray Driver and Plasma transfer versus decoupled control-plane metadata and worker-to-worker TransferQueue RDMA/RDT data plane with DP leader broadcast](./assets/rl-ray-coupled-driver-vs-transferqueue.svg)

Inspecting `main` branches across six frameworks as of December 2026 shows how each implements this separation:

#### 1. `verl` (`verl-project/verl@10ad34e263a8`): From `DataProtoFuture` to `TransferQueue` and `RayRDT`

`verl` moved through three generations: full `DataProto` via Driver → `DataProtoFuture` (`verl/protocol.py`) passing lazy Ray `ObjectRef`s → native **`TransferQueue`** integration in V1 via PR `#5401` (`Ascend/TransferQueue`, rooted in `AsyncFlow` `arXiv:2507.01663`).

`TransferQueue` models the data plane as a distributed 2D table indexed by `(sample_row, field_column)`:
- **Control plane (`TransferQueueController`)**: tracks per-`(sample, field)` production and consumption bitmaps without touching tensor bytes, pairing with pluggable `Sampler` classes (`GRPOGroupNSampler`) and `StreamingDataLoader`.
- **Data plane (pluggable `StorageManager`)**: exposes async `put_data`, `get_data`, and `clear_data` across four backends—distributed CPU Ray actors (`SimpleStorageUnit`, default), **`MooncakeStore`** (GPU↔DRAM RDMA), **`Yuanrong`** (HBM/DRAM/SSD hierarchy), and **`RayRDT`** (Ray Direct Transport, transferring tensors directly actor-to-actor over NCCL/NIXL/RDMA without Plasma).

Published numbers in `verl/docs/data/transfer_queue.md` report a **49.1%** end-to-end speedup for multimodal post-training on 128 × H100 GPUs, a **91%** reduction in head-node data-plane peak RAM on a 32-node GLM-5.2 run (Dressage), and stress-test stability with 8,192+ concurrent clients writing 2 TB across 4 nodes.

#### 2. `NeMo-RL` (`NVIDIA-NeMo/RL@dcaba545448b`): `SingleControllerActor`, Wire-Jagged `TransferQueue`, and DP Leader Broadcast

`NeMo-RL` enforces zero bulk tensor traffic on the controller across every stage (`nemo_rl/data_plane/README.md`, `preshard.py`):
- **Wire-jagged writes**: Rollout workers compress variable-length columns with `codec.pack_jagged_fields` directly into `TransferQueue` (`simple` or `mooncake_cpu` with GPUDirect RDMA staging and local NVMe SSD spill at `offload_threshold: 0.8`), returning only lightweight `KVBatchMeta` (`keys`, `sequence_lengths`, `tags`, `extra_info`) to the controller.
- **Zero-I/O DP pre-sharding**: Using only `KVBatchMeta.sequence_lengths`, the driver runs `preshard.shard_meta_for_dp()` to assign length-balanced micro-batches and stamps `global_forward_pad_seqlen` into `extra_info` so DP ranks never materialize mismatched sequence dimensions.
- **Replica-group leader fetch + intra-group NCCL broadcast**: For each DP replica group (spanning TP × CP × PP), **only Rank 0 fetches explicit `select_fields` from `TransferQueue`**, then broadcasts one field at a time over GPU NCCL (`_broadcast_batched_data_dict`) to its TP/CP/PP peers—cutting cross-node data-plane read volume by $\text{TP} \times \text{CP} \times \text{PP}$.
- **Built-in data-plane observability**: `MetricsDataPlaneClient` reports `step/frac_of_step` (slowest-rank wall time divided by step duration) alongside `step/codec/{pack_s, unpack_s}` to isolate transport bottlenecks from packing overhead.

#### 3. `ROLL` (`alibaba/ROLL@344f0838734a`): `RemoteBatch` Proxy and Lazy Materialization

`ROLL` introduced **`RemoteBatch`** in PR `#463` (`docs_roll/.../remote_batch_transfer.md`) as a low-friction wrapper over `DataProto`: `DataProto.to_remote()` uploads tensor and non-tensor columns to the transfer backend (`RowRemoteBatch` on `TransferQueue` by default, or `ColumnRemoteBatch` on `RayMemoryStore`) and passes only key metadata through Ray. Consumers retain `TensorDict`-like slicing via `BatchProxy`, call `RemoteBatch.materialize(fields)` lazily for required columns, and release storage with `drop()`.

The `ROLL` docs flag two concrete operational caveats: sharding `SimpleStorage` across `num_data_storage_units: 16` CPU actors avoids the 4 GB `msgpack` limit but requires ~34+ spare CPUs per node (raising `RuntimeError` immediately if insufficient rather than hanging silently), and manually calling `to_remote()` inside Agentic env workers can leak remote entries when samples are later filtered out before `drop()`.

#### 4. `AReaL` (`inclusionAI/AReaL@7379e0d8e192`), `Miles / Slime` (`693d7cb74c02` / `7acc88139631`), and `OpenRLHF` (`69686e5d108a`)

- **`AReaL`**: Delivers trajectories directly from inference workers to training via a replay buffer and sharded **`RTensor`** RPC transport (`areal/infra/rpc/rtensor.py`), bypassing Driver concatenation and supporting alias-preserving multimodal deduplication (Section 4.2).
- **`Miles` / `Slime`**: Uses `DefaultDataBuffer` / `RolloutDataSourceWithBuffer` and sticky routing, relying on shared-memory zero-copy views on colocated nodes while offloading multi-terabyte weight refreshes to P2P RDMA across disaggregated pools (see [Async RL System Architecture Evolution](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles) Section 3.5), and shrinking multimodal rollout payloads via single-sentinel emission.
- **`OpenRLHF`**: `RemoteExperienceMaker` (`openrlhf/trainer/ppo_utils/experience_maker.py`) dispatches `Experience` lists through `RayActorGroup.async_run_method_batch` using Ray `ObjectRef`s and Plasma; clean for small-to-medium text runs, but still bound by Driver concatenation and Plasma copies when carrying heavy multimodal tensors.

| Framework (Verified Commit) | Container & Packing Format | Dynamic Batching & DP Sync | Rollout → Train Data Plane | Multimodal Pipeline Features |
| :--- | :--- | :--- | :--- | :--- |
| **`verl` V1** (`10ad34e263a8`) | Jagged `NestedTensor` + 1D `rmpad`; Megatron `THD` `PackedSeqParams` | `calculate_workload` + KK LDM; `AllReduce(MAX/MIN)` cap loop + PP end-light order | `TransferQueue` (PR `#5401`: `Simple` / `Mooncake` / `Yuanrong` / `RayRDT`) | `RLHFDataset` `run_in_executor` thread decode; 3D/4D M-RoPE + VLM `rmpad` / THD |
| **`NeMo-RL`** (`dcaba545448b`) | `BatchedDataDict` + wire-jagged `TransferQueue`; Megatron `THD` + HybridEP pre-pad | 6 packers (MFFD default); zero-I/O `shard_meta_for_dp` + `global_forward_pad_seqlen` | `SingleControllerActor` + `TransferQueue` (`simple` / `mooncake_cpu` GDR + NVMe SSD) + DP leader NCCL bcast | Energon `PackedTensor` carrying jagged boundaries over TP broadcast |
| **`ROLL`** (`344f0838734a`) | `DataProto` + 1D sequence packing; `mcore_adapter` THD mixin | Token-budget dynamic batching with DP-aligned micro-batch counts | `RemoteBatch` (PR `#463`, `RowRemoteBatch` on `TransferQueue`) + lazy `materialize` | `rlvr_vlm` on `RemoteBatch`; 16 storage units to bypass 4 GB `msgpack` cap |
| **`AReaL`** (`7379e0d8e192`) | Flat 1D packing `seqpack.py`; Megatron packed CP | `MicroBatchSpec` (`ffd` / `kk`) + `n_mbs` / `n_mbs_divisor` sync | Replay buffer + sharded `RTensor` RPC transport | **Group-shared `processor_cache` + `RTensor(preserve_tensor_aliases=True)` 1:G dedup** |
| **`Miles` / `Slime`** (`693d7cb74c02`) | Megatron `THD` + FSDP/TorchTitan `packed_sequences` | Token-budget micro-batches + `dp_schedule` cross-step session lock | `DefaultDataBuffer` + shared memory / sticky router (P2P RDMA weights) | **Single-sentinel rollout emission**, trainer-side grid/audio expansion + CP `log_probs` re-alignment |
| **`OpenRLHF`** (`69686e5d108a`) | `--packing_samples` 1D packing + Ring Attention | `get_seqlen_balanced_partitions` + ZeRO-3 equal-MB round-up | `RemoteExperienceMaker` + Ray `ObjectRef` / Plasma store | `mm_train_inputs_list` dispatched via `RayActorGroup` |

---

## 4. Multimodal RL (Image, Audio, Video): Payload Pressure and Five Production Solutions

If long-context text pushes the RL data plane from invisible to important, **image, audio, and video RL** changes payload size by orders of magnitude. Carrying text-era `DataProto` habits straight into VLM or Omni RL routinely crashes the very first step with host OOM, `/dev/shm` exhaustion, or `pickle` CPU stalls.

### 4.1 Byte-Volume Accounting Across Modalities and the GRPO Group Multiplier

Using native dynamic-resolution VLM parameters (Qwen2.5-VL / Qwen3-VL: `patch_size=14`, `temporal_patch_size=2`, 3 RGB channels → raw patch dim $d_p = 3 \times 2 \times 14 \times 14 = 1{,}176$) alongside typical audio and video settings, the table below accounts for **a single prompt** and **one global batch (512 prompts × GRPO group size $G = 8$ = 4,096 trajectories, or $G = 16$ = 8,192 trajectories)** in binary units ($1\text{ MiB} = 2^{20}\text{ B}$, $1\text{ GiB} = 2^{30}\text{ B}$):

| Modality & Specification | Encoded / Raw Compact Size | Decoded Float Tensor (FP32 / BF16) | 512 Prompts × 1 Copy (Deduplicated) | 512 Prompts × $G=8$ (Naive Repeat) | 512 Prompts × $G=16$ (Naive Repeat) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Text 4K–16K tokens** (`int32` IDs / 8K `int64`+`logp`+mask) | `16–64 KiB` (IDs) | `104 KiB` (8K full fields) | `0.05 GiB` | `0.41 GiB` | `0.81 GiB` |
| **Audio 120 s @ 16 kHz** (FLAC/Opus vs waveform / 128-Mel) | `~0.5–1.5 MiB` | `7.32 MiB` (wav) / `5.86 MiB` (Mel) | `2.93–3.66 GiB` | `23.4–29.3 GiB` | `46.9–58.6 GiB` |
| **Single image 1008×1008** (`grid=(1,72,72)` = 5,184 patches) | `~0.25 MiB` (JPEG) | `23.26 MiB` / `11.63 MiB` | `11.63 GiB` (FP32) / **`0.125 GiB` (JPEG)** | **`93.02 GiB`** (FP32) | **`186.05 GiB`** (FP32) |
| **High-res image 2016×2016** (`grid=(1,144,144)` = 20,736 patches) | `~1.0 MiB` (JPEG) | `93.02 MiB` / `46.51 MiB` | `46.51 GiB` (FP32) / `0.50 GiB` (JPEG) | **`372.1 GiB`** (FP32) | **`744.2 GiB`** (FP32) |
| **Video 64f @ 448×448** (`grid=(32,32,32)` = 32,768 patches) | `~4.0 MiB` (MP4) | `147.00 MiB` / `73.50 MiB` | `73.50 GiB` (FP32) / **`2.00 GiB` (MP4)** | **`588.00 GiB`** (FP32) | **`1,176.00 GiB`** (1.15 TiB) |
| **Long video 128f @ 560×560** (`grid=(64,40,40)` = 102,400 patches) | `~10.0 MiB` (MP4) | `459.38 MiB` / `229.69 MiB` | `229.69 GiB` (FP32) / `5.00 GiB` (MP4) | **`1,837.5 GiB`** (1.79 TiB) | **`3,675.0 GiB`** (3.59 TiB) |

Two failure mechanisms jump straight off that ledger:

1. **The GRPO group multiplier pushes single-step volume from GiB to TiB**: Repeating 512 text prompts $G=8$ times costs only 0.41 GiB. Repeating 512 64-frame 448×448 videos $G=8$ times as decoded FP32 tensors explodes to **588.00 GiB** (**1.15 TiB** at $G=16$), far exceeding single-node Driver RAM and `/dev/shm`.
2. **Storing ragged media in `non_tensor_batch` breaks `pickle` sharing**: Because image resolutions and video frame counts vary across samples, `pixel_values` and `PIL.Image` objects cannot stack into a fixed 2D tensor, so legacy collators (`verl/utils/dataset/rl_dataset.py` `collate_fn`) place them inside `np.ndarray(dtype=object)`. Calling `DataProto.repeat(G)` runs `np.repeat(val, G, axis=0)`, which only duplicates Python object references inside one process—but once `chunk()` splits the batch across workers and Ray RPC / `msgpack` serializes each chunk independently, memoization across chunks disappears and the same image or video gets pickled $G$ separate times, saturating CPU cores, memory bandwidth, and Plasma storage.

### 4.2 Wire Slimming: 1:G Deduplication, Encoded-Byte Lazy Decode, and Frozen-Encoder Trade-Offs

Three transport-layer techniques cut multimodal data-plane traffic by two to three orders of magnitude. The figure below contrasts the log-scale batch volume across compression stages and traces the zero-pixel-return Rollout-to-Trainer pipeline:

![Quantitative log-scale comparison of multimodal GRPO batch byte volumes for 512 prompts times G=8 and the three-stage deduplicated lazy-decode pipeline](./assets/rl-multimodal-grpo-dedup-compression.svg)

#### Solution 1: Prompt-Level 1:G Group Deduplication

In GRPO, RLOO, and DAPO, all $G$ responses in a prompt group condition on the **exact same input image, audio clip, or video**. Storage and preprocessing should materialize **1** media payload per `prompt_id` (or content hash), while all $G$ trajectories hold lightweight references (`1:G` sharing).

A concrete production implementation lives in **`inclusionAI/AReaL`** (`tests/v2/inference_service/test_group_multimodal_transport.py`): the v2 data proxy attaches a shared `processor_cache` to each GRPO group so $G$ concurrent rollout requests trigger exactly **1** image-processor invocation (`processor.call_count == unique_images`) and store **1** `RTensor` shard. When training calls `RTensor.localize(trajectory, preserve_tensor_aliases=True)`, each shard crosses the wire exactly **once** and localizes back into $G$ references aliasing the same underlying tensor—an immediate $8\times\text{–}16\times$ reduction with zero information loss.

#### Solution 2: Pass Encoded Bytes or Content-Addressed URIs—Never Ship Raw Media Back from Rollout

Even after 1:G deduplication, 512 64-frame videos still weigh 73.50 GiB as FP32 `pixel_values`, whereas their H.264/MP4 encoded bytes take only **2.00 GiB** (**36.8×** smaller). For 512 1008×1008 images, JPEG bytes take **0.125 GiB** vs 11.63 GiB FP32 (**93×** smaller, or **744×** smaller than naive $G=8$ FP32). If media lives on shared cluster storage (Lustre, object store, or distributed cache), passing 512 ~256-byte URIs / `sample_id`s puts just **128 KiB** on the control wire.

Production multimodal pipelines therefore enforce two rules:

1. **Rollout never sends raw media back to Trainer**: Rollout decodes the prompt media locally to generate text responses and writes back **only `response_token_ids`, `rollout_log_probs`, `reward`, and `sample_id`** (plus lightweight URIs if multi-turn tools produce new visual observations). The Trainer reloads the encoded bytes directly from shared storage/cache by `sample_id`, eliminating the most expensive return leg across the cluster.
2. **Lazy decode at Trainer ingress**: Decode JPEG/MP4/FLAC into `pixel_values` just before ViT/audio forward using a background CPU thread pool (or GPU `nvJPEG` / NVIDIA DALI). Watch out for one async-runtime trap: running synchronous PIL / `qwen_vl_utils` decoding and `smart_resize` directly inside an `asyncio` AgentLoop blocks the event loop and starves hundreds of concurrent HTTP sockets. `verl`'s `RLHFDataset.process_vision_info` (`verl/utils/dataset/rl_dataset.py` L444–L458) explicitly offloads decoding via `loop.run_in_executor(None, ...)`, leveraging GIL release in PIL/NumPy to keep the event loop responsive.

#### Solution 3: Exact Byte Accounting for Frozen vs Unfrozen Vision/Audio Encoders

Many VLM RL runs freeze the vision or audio encoder (`freeze_vision_tower=True`) and update only the LLM backbone. A natural question follows: can we cache post-projector visual embeddings in the data plane to skip ViT forward on the Trainer?

Checking exact bytes for Qwen2.5-VL-7B (2×2 spatial patch merger reducing token count by $4\times$, LLM hidden size $D = 3{,}584$, BF16 = 2 bytes/elem):

- **1008×1008 image** (5,184 patches → **1,296 visual tokens**):
  - Unfrozen ViT (must retain/re-decode `pixel_values` for ViT backward): `23.26 MiB` (FP32) or `11.63 MiB` (BF16).
  - Frozen ViT post-projector `[1296, 3584]` BF16 cache: **`8.86 MiB`** (**2.62×** smaller than FP32 `pixel_values`, **1.31×** smaller than BF16 `pixel_values`, yet **35× larger** than `0.25 MiB` JPEG).
- **64-frame 448×448 video** (32,768 patches → **8,192 visual tokens**):
  - Unfrozen ViT: `147.00 MiB` (FP32) or `73.50 MiB` (BF16).
  - Frozen ViT post-projector `[8192, 3584]` BF16 cache: **`56.00 MiB`** (**2.62×** smaller than FP32, yet **14× larger** than `4.0 MiB` MP4).

This accounting corrects a common misconception—**caching visual embeddings is not automatically smaller on the wire than transferring encoded media**. The real decision boundary is sharp:
- **Unfrozen encoder (`freeze_vision_tower=False`)**: ViT backward requires raw `pixel_values`, so cached embeddings cannot be used; stick to 1:G encoded bytes/URI + lazy Trainer decode.
- **Frozen encoder (`freeze_vision_tower=True`)**: Caching 1:G shared BF16 `[N_vis, D]` embeddings pays off when Rollout and Trainer are **colocated or linked by high-bandwidth RDMA/DRAM** AND the same prompts are consumed across multiple passes per step (multi-epoch Actor updates + Reference `log_probs` + Critic). Over slower networks with single-pass consumption, transferring compact JPEG/MP4 bytes and re-running ViT locally is both faster and lighter on memory.

### 4.3 Ragged Multimodal Patch Packing and Heterogeneous Cross-DP Load Balancing

Once multimodal payloads reach the GPU, two layout challenges remain: **packing variable-resolution patches without spatial padding** and **balancing mixed-modality encoder compute across DP ranks**.

![Variable-resolution ragged multimodal patch packing with 3D M-RoPE injection and two-stage All-to-All vision encoder load balancing across DP ranks](./assets/rl-multimodal-patch-pack-and-dp-balance.svg)

#### Solution 4: Ragged Patch Packing, Sentinel Expansion, and M-RoPE Alignment

Modern native-resolution VLMs (Qwen2.5-VL, Qwen3-VL, Kimi-VL) avoid fixed-grid spatial padding by flattening all images and video frames in a micro-batch into one 2D ragged tensor:

- **Varlen ViT packing**: Concatenate per-image `(1, H_i, W_i)` and per-video `(T_i, H_i, W_i)` patches into `pixel_values [total_patches, d_p]`, derive `cu_seqlens_vit` from `image_grid_thw` / `video_grid_thw`, and execute ViT FlashAttention varlen with zero spatial padding.
- **3D/4D M-RoPE injection into packed LLM streams**: After 2×2 spatial merging, splice visual tokens into the packed 1D LLM sequence with multi-dimensional **M-RoPE `position_ids`** (`[3, 1, T_total]` for Temporal, Height, Width—or `[4, 1, T_total]` in `verl`'s `FSDPEngineWithLMHead`), resetting cleanly at each `cu_seqlens` boundary.
- **Two practical open-source patterns**:
  - **`Miles` single-sentinel expansion (`miles/backends/training_utils/data/multimodal.py`)**: Rollout emits only **1** media sentinel token per image/audio item to avoid bloating `input_ids` during sampling; on the Trainer side, `expand_multimodal_rollout_data_in_place` expands sentinels using `grid_thws` / `mm_audio_num_tokens` and automatically re-gathers and re-slices `rollout_log_probs` when `CP > 1` with `qkv_format="thd"`.
  - **`NeMo-RL` `PackedTensor` boundary transport (`nemo_rl/data/energon/multimodal/packing.py`)**: Because TP replica broadcasts reject Python lists of jagged tensors, Energon wraps per-pack `cu_seqlens` and `cu_seqlens_padded` in `PackedTensor(boundaries, dim_to_pack=0)` for direct NCCL broadcast.

#### Solution 5: Heterogeneous Multimodal Dynamic Batching and Two-Stage DP Balancing

When training mixes text-only prompts, single images, multi-image documents, audio, and long videos, **balancing DP ranks purely by LLM sequence length causes severe ViT stragglers**. Suppose DP Rank 0 holds a 64-frame video prompt plus a short answer (8K total LLM tokens, 32,768 ViT patches), while DP Rank 1 holds an 8K text-only trajectory (0 ViT patches). Both ranks spend equal time in the LLM backbone, yet DP Rank 1 sits completely idle while DP Rank 0 runs forward and backward across 32,768 visual patches.

Production systems address this with two complementary mechanisms:

1. **Two-stage decoupled encoder All-to-All balancing**: Exemplified by `ByteDance-Seed/VeOmni` (`0ad0411835c3`, `Qwen3VLEncoderDataBalance` in `veomni/utils/data_balance/data_balance.py`), which separates ViT balancing from LLM balancing:
   - Before ViT forward, `balance_data(pixel_values, grid_thw)` gathers patch counts $p_i = T_i \cdot H_i \cdot W_i$ across the DP group, assigns items greedily using quadratic patch workload $w_i = p_i^2$ (`post_mbs_balancing_greedy_without_pad`), and runs a cross-DP `All-to-All` to spread visual patches evenly across every GPU.
   - After ViT forward (including `deepstack_feature_lists`), `data_bridge()` runs `reverse_all_to_all_redistribution` to return visual embeddings to their original DP owners for the already LLM-balanced backbone pass; during backward, gradients automatically flow back through the reverse `All-to-All` to the rank that computed the ViT forward.
2. **Static joint cost-model DP sharding**: When inter-node bandwidth is tight or the vision tower is frozen, the driver can weight samples with a joint cost inside `shard_meta_for_dp` / Karmarkar-Karp:

$$
W_{\text{total}} = \alpha \cdot W_{\text{ViT}}(N_{\text{patch}}) + W_{\text{LLM}}(L_{\text{seq}})
$$

   where $\alpha$ is calibrated via offline profiling of per-patch vs per-token latency. Static joint sharding avoids `All-to-All` communication, though when a single long video dominates a micro-batch, two-stage `All-to-All` redistribution is still needed to split encoder work across multiple GPUs.

---

## 5. Architecture Selection and Production Troubleshooting Checklist

### 5.1 Recommended Data-Plane Stack by Workload Profile

Not every RL run needs distributed RDMA storage and two-stage encoder `All-to-All` on day one. Match the stack to workload scale:

| Workload Profile | Tensor Container & Packing | Rollout → Train Data Plane | Multimodal & Balancing Priorities |
| :--- | :--- | :--- | :--- |
| **Small/medium text RL** ($\le 32$ GPUs, response $\le 4\text{K}$) | Flat 1D `rmpad` or Megatron `THD` + `use_dynamic_bsz=True` | `verl` `DataProtoFuture` / local shared-memory queue | Enforce `same_micro_num_in_dp=True` and global token-mean loss |
| **Large-scale long-CoT / Agentic RL** (100–1,000+ GPUs, 16K–128K) | PyTorch Jagged `NestedTensor` across transport & `TensorDict`; zero-copy unwrap to `rmpad` / `THD` (upgrade to Prefix-Tree Packing when prefix sharing is high) | `TransferQueue` (`Mooncake` RDMA / `RayRDT`) + zero-I/O `shard_meta_for_dp` + DP leader fetch with intra-replica NCCL broadcast | Add CP local `log_probs`, quadratic `calculate_workload`, and PP end-light ordering |
| **Multimodal RL (Image / Audio / Video)** | Jagged NJT / `THD` for text; ragged `[total_patches, d_p]` + `grid_thw` + M-RoPE + single-sentinel expansion | Mandatory 1:G content-addressed store + encoded bytes (JPEG/MP4/FLAC) + lazy Trainer decode; **never ship raw pixels back from Rollout** | Unfrozen ViT: lazy decode + two-stage `All-to-All` encoder balance; Frozen ViT: evaluate local BF16 feature cache only for colocated multi-pass reuse |

### 5.2 Five High-Frequency Failure Modes to Check First

1. **Random NCCL Watchdog hangs after enabling `use_dynamic_bsz`**: Verify `same_micro_num_in_dp=True` is active on every role (Actor, Ref, Critic) and that the `num_micro_batches` feasibility retry synchronizes via `AllReduce(MIN)` across DP; under Megatron MoE HybridEP, confirm `moe_hybridep_prepad_packed_inputs: true` or `global_forward_pad_seqlen` is set.
2. **Intermittent OOMs despite Sequence Packing**: Verify the planner does not trust `ceildiv(total_seqlen, max_token_len)` without checking indivisible-sample overflow; when using `pad_to_length` or `2 * TP * CP` Zigzag alignment, confirm `sequence_length_alignment` is included *before* bin packing rather than expanding packed sequences past `max_token_len` afterward.
3. **Ray Driver CPU spikes, climbing host RAM, or `/dev/shm` alerts**: Audit `non_tensor_batch` for large `object`-dtype arrays or un-deduplicated `PIL.Image` / `pixel_values`; check whether `DataProto.concat` / `repeat(G)` still runs on the Driver instead of `TransferQueue` / `RemoteBatch`; on `ROLL` `SimpleStorage`, verify `num_data_storage_units` is high enough to stay under the 4 GB `msgpack` object cap.
4. **Collapsed multimodal Rollout concurrency and HTTP timeouts**: Check whether synchronous image/video decoding (`PIL`, `cv2`, `smart_resize`) is running directly on the `asyncio` event loop instead of offloading to a thread pool (`run_in_executor`) or dedicated preprocessing workers.
5. **Sawtooth GPU utilization with idle DP ranks in multimodal RL**: Compare per-rank ViT forward/backward vs LLM forward/backward durations in a profiler; flat LLM bars paired with wildly uneven ViT bars confirm text-only DP balancing is creating ViT stragglers—enable two-stage `All-to-All` encoder balancing or a joint ViT+LLM cost model.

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
