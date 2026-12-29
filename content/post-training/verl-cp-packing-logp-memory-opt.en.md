---
title: "LogP Memory Optimization Under Context Parallelism and Sequence Packing: Compute-Then-Gather and Alignment Boundaries"
subtitle: "Eliminating [S, V] full-vocab all-gather spikes via causal-shift isolation, Ulysses and Zigzag layout alignment, and upstream verl implementations"
keywords: ["Context Parallelism", "Sequence Packing", "verl", "Memory Optimization"]
summary: "In long-context, large-vocabulary RL training, all-gathering full [S, V] logits after a Context Parallelism forward pass cancels the memory savings of CP. This article proves the mathematical equivalence of local log_probs computation before scalar gathering, quantifies memory and communication reductions, and examines upstream verl internals for causal-shift isolation, Ulysses and Zigzag alignment, and composition with TP and ChunkLoss."
sourceUpdated: "2026-12-29"
---

In long chain-of-thought RL training (PPO and [GRPO](/post/grpo-algorithm-mechanics)), the Actor and Reference models compute per-token `log_probs` for each generated batch. They may also compute policy `entropy`. When context lengths reach $32\text{K}$–$128\text{K}$ and vocabularies reach $128\text{K}$–$256\text{K}$, training stacks pair **Context Parallelism (CP)** with **Sequence Packing**. The engine concatenates variable-length samples into a compact unpadded 1D sequence and shards it across GPUs along the sequence axis.

Suppose the engine gathers across CP first to form full `[S, V]` `logits` before computing `log_probs`. At the gather step, each rank holds both its local shard and the full `[S, V]` tensor. Peak per-GPU memory returns to $\mathcal{O}(S \cdot V)$, canceling CP's sequence-sharding savings. The CP collective also transfers over ten GiB of full-vocabulary floats across ranks.

Reversing the order removes that spike. Each CP rank computes scalar `log_probs` locally using identically sharded `label` tensors, then runs `all_gather` only on vocab-free scalars and unpads them into variable-length samples. This preserves exact numerical equivalence, lowers peak `logits` memory to $1/\text{CP}$, and cuts CP gather traffic by a factor of $V$ (about $128\text{K}\times$ in FP32 for $V = 128{,}256$).

---

## 1. The Core Bottleneck: Why Gathering Logits First Cancels CP Memory Savings

With CP (degree $\text{CP}$) and Sequence Packing enabled, the trainer splits a packed sequence of total length $S$ into $\text{CP}$ shards. Each GPU runs the Transformer layers and LM Head only on its local shard of length $S / \text{CP}$. This produces `logits_local` of shape `[1, S/CP, V/TP]` (`[1, S/CP, V]` when TP is off).

The bottleneck comes from how the LM Head connects to the policy loss.

#### Baseline Order: Gather Logits First, Compute LogP After

1. Each CP rank runs `all_gather` on `[1, S/CP, V]` `logits_local` and concatenates along the sequence axis into `[1, S, V]`.
2. Before the local tensor frees, each rank holds both `logits_local` and `gathered_logits` at once. Allocating `output_list` before `torch.cat` raises the transient spike even higher.
3. Each rank runs `log_softmax` and target-token indexing over full `[1, S, V]`, keeping only `[1, S]` scalar `log_probs` (tens to hundreds of KiB).

#### Optimized Order: Compute Local LogP First, Gather Scalars After

1. Pass `label_shard` plus per-token auxiliary tensors (`temperature`, `label_mask`), sharded under the exact same CP layout, to each rank's `logits_processor`.
2. Compute `log_softmax` and target-token indexing locally to reduce `[1, S/CP, V]` into `[1, S/CP]` scalar `log_probs_local`, removing vocabulary dimension $V$ before CP communication.
3. Run `all_gather` across CP only on scalar `log_probs_local` to assemble `[1, S]`, then unpad into variable-length samples using packing metadata.

![Animated comparison of peak memory and communication volume between gathering full-vocab logits first vs. computing local logp before gathering scalars under Context Parallelism](./assets/cp-packing-logp-comparison.gif)

Both orders take identical inputs and return identical `log_probs`. The only difference is whether the engine eliminates vocabulary dimension $V$ **before or after** inter-rank communication.

---

## 2. Mathematical Equivalence and Memory/Communication Analysis

### 2.1 Token-Wise Independence and Gradient Equivalence

Let $Z \in \mathbb{R}^{S \times V}$ be the full packed `logits` tensor, and let $y \in \{0, \dots, V-1\}^{S}$ be the shifted target labels. Per-token log-probability $\ell_t$ and entropy $H_t$ at position $t$ are defined as:

$$
\ell_t = \log p(y_t \mid x_{\le t}) = Z_{t, y_t} - \log \sum_{v=0}^{V-1} \exp(Z_{t, v})
$$

$$
H_t = -\sum_{v=0}^{V-1} p_{t, v} \log p_{t, v}, \qquad p_{t, v} = \frac{\exp(Z_{t, v})}{\sum_{u=0}^{V-1} \exp(Z_{t, u})}
$$

Every reduction (`max`, `sum-exp`, `gather`) for $\ell_t$ and $H_t$ stays inside vocabulary axis $V$. **No data dependency exists between any two positions $t_1 \neq t_2$ along sequence axis $S$**.

Let $\mathcal{P}_{\text{CP}}$ be any bijective CP permutation and sharding map (contiguous or head-tail Zigzag), with inverse gather map $\mathcal{P}_{\text{CP}}^{-1}$. Whenever $Z$ and $y$ are sharded through the same $\mathcal{P}_{\text{CP}}$, any token-wise operator $\Phi \in \{\operatorname{LogP}, \operatorname{Entropy}\}$ commutes strictly with $\mathcal{P}_{\text{CP}}$:

$$
\mathcal{P}_{\text{CP}}^{-1}\!\Big(\Phi\big(\mathcal{P}_{\text{CP}}(Z),\, \mathcal{P}_{\text{CP}}(y)\big)\Big)
\;=\;
\Phi(Z,\, y)
$$

During training backward, let the downstream policy loss be $L = f(\boldsymbol{\ell}, \boldsymbol{H})$. After scalar `all_gather`, every CP rank holds the full $(\boldsymbol{\ell}, \boldsymbol{H})$ and evaluates the same scalar loss $L$. The CP `all_gather` therefore **keeps the autograd graph only on the local `cp_rank` shard and calls `.detach()` on remote shards**. An equivalent approach uses a custom `torch.autograd.Function` whose `backward` slices only the local `cp_rank` chunk from `grad_output`. Local `logits_local` then receives the exact gradient $\partial L / \partial Z_{\text{local}}$ without dropping gradients or double-backpropagating remote shards.

### 2.2 Peak Memory and Communication Volume Comparison

Let $S$ be total packed sequence length, $V$ vocabulary size, $\text{CP}$ Context Parallel degree, $\text{TP}$ Tensor Parallel degree, and $b$ bytes per element ($b = 2$ for BF16, $b = 4$ for FP32). In mixed-precision training, the engine typically upcasts BF16 `logits` from the LM Head to FP32 before `log_softmax` or `vocab_parallel_cross_entropy`, as at Megatron-Core's `Float16Module` boundary. The table below lists symbolic formulas and exact BF16/FP32 values for **$S = 32{,}768$, $V = 128{,}256$, $\text{CP} = 8$, $\text{TP} = 1$** ($1\text{ GiB} = 2^{30}\text{ B}$, $1\text{ KiB} = 2^{10}\text{ B}$):

| Metric | Baseline (Gather Logits First) | Optimized (Compute LogP Then Gather) | Typical: BF16 ($b=2$) | Typical: FP32 ($b=4$) | Improvement |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Local `logits_local` | $\dfrac{S}{\text{CP}} \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{S}{\text{CP}} \cdot \dfrac{V}{\text{TP}} \cdot b$ | `0.98 GiB` → `0.98 GiB` | `1.96 GiB` → `1.96 GiB` | Unchanged |
| Gathered `gathered_logits` | $S \cdot \dfrac{V}{\text{TP}} \cdot b$ | `0` (never materialized) | `7.83 GiB` → `0` | `15.66 GiB` → `0` | Eliminates $S \cdot \frac{V}{\text{TP}} \cdot b$ |
| Per-GPU logits peak lower bound (local + gathered) | $\left(1 + \dfrac{1}{\text{CP}}\right) S \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{1}{\text{CP}} S \cdot \dfrac{V}{\text{TP}} \cdot b$ | `8.81 GiB` → `0.98 GiB` | `17.61 GiB` → `1.96 GiB` | Reduced to $\dfrac{1}{\text{CP}+1}$ (`-88.9%`) |
| Full scalar `log_probs` footprint (FP32) | $4 S$ | $4 S$ | `128 KiB` | `128 KiB` | Negligible |
| CP Ring All-Gather per-rank send volume | $\dfrac{\text{CP}-1}{\text{CP}} S \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{\text{CP}-1}{\text{CP}} \cdot 4 S$ | `6.85 GiB` → `112 KiB` | `13.70 GiB` → `112 KiB` | Reduced $64{,}128\times$ (BF16) / **$128{,}256\times$ ($V\times$, FP32)** |

> [!NOTE] Accounting Details
> 1. The baseline peak above is a lower bound assuming `logits_local` and `gathered_logits` overlap in lifetime ($1 + 1/\text{CP}$ times full `logits`). Code that allocates `output_list = [torch.empty_like(x) for _ in range(cp_size)]` before `torch.cat(output_list, dim=1)` holds an extra full buffer until `cat` returns, raising the peak to $(2 + 1/\text{CP}) \cdot S \cdot (V/\text{TP}) \cdot b$.
> 2. During training backward, the baseline path also saves full FP32 `exp_logits` ($4 S V / \text{TP}$) inside `vocab_parallel_cross_entropy` until backward ends. Compute-then-gather saves only the local shard ($4 (S/\text{CP}) (V/\text{TP})$), cutting persistent activation memory by $1/\text{CP}$ as well.
> 3. With $\text{TP} > 1$ and a vocab-parallel LM Head (no `full_tensor()` call), both local and full `logits` costs divide by $\text{TP}$. Relative reduction ratios stay identical.

---

## 3. Three Engineering Boundaries for Alignment

Mathematically, compute-then-gather is a single commutation identity. In production Sequence Packing and Context Parallelism pipelines, however, one off-by-one index or mask error corrupts `log_probs` without raising an exception and can cause divergence. The diagram below shows the full alignment path from variable-length packing to unpadding.

![End-to-end alignment pipeline for variable-length Sequence Packing and Context Parallelism: pre-shard causal shifting, Ulysses contiguous sharding vs. Megatron Zigzag sharding, and scalar gather/unpad](./assets/cp-packing-label-alignment.svg)

### 3.1 Boundary 1: Causal Shifting Under Sequence Packing and Dual CP Layouts

In autoregressive language models, `logits` at position $t$ predict the token at $t + 1$, so `label[t] = input_ids[t + 1]`. Packing variable-length samples into a 1D buffer under CP creates two classes of shift bugs.

#### Cross-Rank Breaks from Post-Shard Shifting

Suppose the engine shards `input_ids` across CP ranks first and each rank runs `torch.roll(local_ids, shifts=-1)`. Rank 0's last token then wraps to Rank 0's token 0 instead of Rank 1's token 0. Upstream `verl` hit this bug when combining fused kernels with Ulysses SP (issue `#6068`). The fix shifts the global sequence before sharding and shards the resulting `shift_labels` identically across ranks.

#### Sample Boundary Handling Under Contiguous Sharding

Under Ulysses SP/CP and Megatron `cp_layout="contiguous"`, the engine splits the global packed buffer sequentially into $\text{CP}$ equal segments. Implementations handle sample boundaries in two ways.

The first convention runs global `torch.roll(input_ids_rmpad, shifts=-1, dims=1)` over the packed sequence before padding and slicing. Sample $A$'s final token temporarily reads sample $B$'s first token as its `label`. In pure RL losses, downstream slicing via `response_mask` or `[-response_length - 1 : -1]` skips each sample's tail token, so policy gradients stay unaffected. For SFT full-sequence cross-entropy or MTP (Multi-Token Prediction) losses, however, every sample's tail position must be masked explicitly.

The second convention applies per-sample modulo shifting (`cu_seqlens` isolation). For sample $i$ of length $L_i$, the engine indexes labels by `(idx + 1) % L_i` and sets `label_mask = False` at $t = L_i - 1$. Sample $A$'s tail never reads sample $B$'s first token, and every label index stays valid in $[0, V-1]$.

#### Chunk-Tail Shifting Under Zigzag Load-Balanced Sharding

Under causal attention, later tokens require far more compute than earlier tokens. To balance attention FLOPs across GPUs, Megatron-Core and Ring Attention default to Zigzag sharding. Each sample is padded to a multiple of $2 \cdot \text{TP} \cdot \text{CP}$ and split into $2 \cdot \text{CP}$ equal chunks. Rank $r$ receives chunk $r$ (early) and chunk $2\text{CP} - 1 - r$ (late).

Because those two halves on the same rank are **not contiguous** in the original sequence, running `torch.roll(-1)` on the local buffer fails. The end of the front chunk reads the start of the back chunk, and the end of the back chunk reads the next sample.

Two equivalent implementations prevent this mismatch. First, **shift each unsharded sample before sharding** (pad then shift, or shift then zero-pad) and slice `labels` with the exact same Zigzag mapping as `input_ids`. Second, follow `verl`'s `preprocess_thd_engine`. Copy chunks in Zigzag order and record each chunk tail's true successor in `saved_roll_dict`. Run `torch.roll(-1)`, then overwrite every chunk tail with its saved successor.

### 3.2 Boundary 2: Alignment Padding, Dynamic Batch Sizes, and Unpadding

`torch.distributed.all_gather` across the CP group requires identical local tensor shapes on every rank. Packing must apply controlled padding and strip it accurately after gathering.

#### Alignment Moduli Across Layouts and Quantization Recipes

On the FSDP + Ulysses path, right-pad the global packed sequence by `pad_size = (sp_size - total_nnz % sp_size) % sp_size`. With static bucketing (`pad_to_length`), pad to the bucket length after global `roll` and before SP slicing, then align to `sp_size`.

On the Megatron-Core THD path, align each sample to `tp_size * cp_size` for `contiguous` layout, or `tp_size * cp_size * 2` for `zigzag` layout. Under FP8 or NVFP4 training, each sample must also satisfy $\operatorname{lcm}(\text{quant\_align\_size}, \text{align\_size})$, with total packed length aligned to `align_size * 128` for TransformerEngine kernels.

With Dynamic Batch Size (`use_dynamic_bsz=True`), the packing scheduler bins samples to a token budget (such as `max_packing_token_size * cp_size`). Every CP rank then receives identical local sequence lengths per micro-batch, preventing `all_gather` shape mismatches and NCCL hangs.

#### Synchronous Padding and Numerical Safety for Auxiliary Tensors

Follow three numerical-safety rules when padding token-aligned auxiliary tensors:

1. Pad `label` with a valid vocab ID (such as `0`) so `gather` and `vocab_parallel_cross_entropy` never read out of bounds.
2. **Never pad `temperature` with `0`**, or `logits / temperature` produces `inf` or `NaN` and corrupts gradients. Pad with `1.0`, or clamp `temperature[temperature <= 0] = 1e-8` before division.
3. Set `label_mask = False` on padded and sample-tail slots to zero out their `log_probs` and `entropy`.

#### Layout-Matched Unpadding and Memory Contiguity

After scalar `all_gather`, unpadding must match the sharding layout. For `contiguous` layout, drop the trailing `pad_size` elements and split back by `cu_seqlens`. For `zigzag` layout, reassemble each sample's front and back halves from all $\text{CP}$ ranks into their original offsets and slice to the unpadded `seq_len`.

When assembling results into a PyTorch Jagged `NestedTensor` (`as_nested_tensor`), call `.contiguous()` on each slice. This prevents accelerator backends from keeping views into larger backing buffers that break `values.numel()` checks.

### 3.3 Boundary 3: Orthogonal Composition with Tensor Parallelism and ChunkLoss

Large-scale RL runs routinely combine **TP, CP, and per-GPU peak memory reduction**. Separating their tensor dimensions and execution order lets all three compose without conflict.

#### Two-Dimensional Orthogonality Between TP and CP

When both $\text{TP} > 1$ and $\text{CP} > 1$, `logits_local` has shape `[1, S/CP, V/TP]`, with sequence sharded across CP and vocabulary sharded across TP. Local `log_probs` invokes `vocab_parallel_log_probs_from_logits` (backed by Megatron-Core's `vocab_parallel_cross_entropy`). That op runs tiny scalar `all_reduce` calls for `logits_max` and `sum_exp` inside TP and returns `[1, S/CP]` directly, **never gathering full-vocab `logits` across TP or CP**.

Afterward, the CP group runs scalar `all_gather` on `[1, S/CP]`. Both collectives operate on orthogonal dimensions without interference.

One framework difference matters. Megatron-Core keeps the LM Head vocab-parallel by default. In FSDP2 + DTensor TP, however, if `logits_rmpad` is a vocab-sharded `DTensor` without a vocab-parallel loss, the engine calls `logits_rmpad.full_tensor()` locally before `log_softmax`. That still avoids cross-CP `all_gather`, but single-GPU memory scales with full $V$ rather than $V/\text{TP}$.

#### Two-Level Composition with RL ChunkLoss

Compute-then-gather under CP eliminates the **cross-rank** memory spike, cutting peak `logits` memory from $\mathcal{O}(S \cdot V/\text{TP})$ to local $\mathcal{O}((S/\text{CP}) \cdot (V/\text{TP}))$.

Layer **[RL ChunkLoss](/post/rl-chunkloss-design)** underneath when $S/\text{CP}$ stays long (such as $16\text{K}$) or when `entropy_coeff > 0` keeps three FP32 vocabulary tensors per rank. Inside each CP rank, slice local `hidden_states` and aligned `label_shard` into $N$ chunks along the sequence axis. Run the LM Head and local `logp` per chunk, releasing saved tensors immediately under Level 2 early backward. Then gather scalar `log_probs` across CP and route gradient coefficients back with zero extra communication via the matching `repack_fn`.

Stacking all three reductions shrinks per-GPU transient vocabulary memory step by step:

$$
\mathcal{O}(S \cdot V)
\;\xrightarrow{\;\text{TP Vocab-Parallel}\;}\;
\mathcal{O}\!\left(S \cdot \frac{V}{\text{TP}}\right)
\;\xrightarrow{\;\text{CP Compute-Then-Gather}\;}\;
\mathcal{O}\!\left(\frac{S}{\text{CP}} \cdot \frac{V}{\text{TP}}\right)
\;\xrightarrow{\;\text{ChunkLoss}\;}\;
\mathcal{O}\!\left(\frac{S}{\text{CP} \cdot N} \cdot \frac{V}{\text{TP}}\right)
$$

---

## 4. Upstream `volcengine/verl` Main-Branch Verification and Regression Checks

Auditing `volcengine/verl` `main` (commit `24385f9`, `2026-12-09`) shows that both FSDP and Megatron-Core backends compute local `log_probs` and `entropy` before scalar CP gathering in packed mode. Their layout options, shift timing, and autograd wiring differ as follows:

| Dimension | FSDP + Ulysses Path | Megatron-Core CP Path |
| :--- | :--- | :--- |
| Core source files | `verl/workers/engine/fsdp/transformer_impl.py` (`FSDPEngineWithLMHead`), `verl/workers/engine/fsdp/utils/ulysses.py` | `verl/workers/engine/megatron/transformer_impl.py` (`MegatronEngineWithLMHead`), `models/model_forward.py`, `models/util.py` |
| Packing format | Requires `use_remove_padding=True`, flattening Jagged `NestedTensor` inputs to `[1, total_nnz]` | Requires `data_format="thd"`, with `PackedSeqParams` tracking `cu_seqlens_q_padded` |
| CP sharding layout | Contiguous sharding (`ulysses_pad_and_slice_inputs` + `slice_input_tensor`) | Dual mode: `cp_layout="zigzag"` (default) and `cp_layout="contiguous"` |
| Causal shift timing | Global `torch.roll(input_ids_rmpad, -1, dim=1)` on packed sequence before padding and slicing | Handled during slicing by `preprocess_thd_engine(..., need_roll=(k == "label"))`. Uses `(idx + 1) % L_i` boundary isolation for `contiguous` and `saved_roll_dict` chunk-tail patching for `zigzag` |
| Local vocab-reduction op | `logprobs_from_logits`, `entropy_from_logits(_with_chunking)` (calls `full_tensor()` first under DTensor TP) | `vocab_parallel_log_probs_from_logits` and `vocab_parallel_entropy(_with_chunking)` inside `_lm_head_logits_processor` (reduces inside TP, never gathers full $V$) |
| Scalar CP gather & autograd | `gather_outputs_and_unpad` → custom `Gather.apply`, slicing by `sp_rank` and scaling by `grad_scaler` in backward | `postprocess_thd_engine` → `dist.all_gather(output_list, output.detach())` then overwrites `output_list[cp_rank] = output` so only the local shard keeps autograd |
| Unpad reconstruction | Strip trailing `pad_size` then reconstruct via `nested_tensor_from_jagged(v, cu_seqlens)` | `contiguous` runs `cat` and slices by offsets. `zigzag` reassembles front and back halves per sample, truncates to original length, and wraps via `as_nested_tensor` |

### 4.1 Three Scenarios That Fall Back to Gathering Full-Vocab Logits

Even though upstream supports local `log_probs`, custom forks and newly onboarded models still regress to the baseline path and hit OOM in three common cases.

The first case is externalizing `logits_processor` or disabling packing. In `gptmodel_forward_model_engine` (`verl/workers/engine/megatron/models/model_forward.py`), local `logits_processor(output_orig, **args)` followed by scalar `postprocess_thd_engine` runs only when `post_process and logits_processor is not None`. Passing `logits_processor=None` and computing loss outside hits the `else` branch. That branch passes full-vocabulary `output_orig` into `postprocess_thd_engine` and triggers an immediate `[1, packed_len, V/TP]` CP `all_gather`. OOMs on older non-packed (`pack_seqs=False`) branches usually come from this same fallback.

The second case is a full-vocabulary consumer such as full-vocab KL distillation or offline logits export. Workloads that need every token's full distribution over $V$ cannot reduce to a scalar locally and require chunked or fused distillation kernels. For **Top-$K$ distillation** (such as `verl`'s `distillation_use_topk`), however, shard `teacher_ids` under the exact same CP layout. Each rank gathers `[S/CP, K]` ($K \ll V$) locally before CP gather and avoids full-logits communication.

The third case is a custom VLM forward wrapper. Vision-language models splice image or video embeddings during input preparation. If a custom wrapper runs a global CP gather right after the language model forward to restore text positions before computing `log_probs`, memory returns to $\mathcal{O}(S \cdot V)$. Follow `verl`'s `preprocess_vlm_thd_engine` pattern instead: finish aligned packing before the language model forward so the LM Head still feeds local `logits_processor` and scalar `postprocess`.

---

## 5. Minimal Verifiable PyTorch Implementation and Numerical Equivalence Test

The self-contained PyTorch reference below needs no distributed cluster. It implements **variable-length multi-sequence packing, per-sequence causal shifting with tail masking, and both `contiguous` (Ulysses-style) and `zigzag` (Megatron CP-style) sharding and unpadding**. It then checks numerical equivalence for `log_probs` and `entropy` between gather-first and compute-then-gather.

```python title="cp_packing_logp_ref.py"
"""Minimal verifiable PyTorch reference implementation for CP + Sequence Packing local logp/entropy."""

import torch
import torch.nn.functional as F


def _pad_to_multiple(length: int, align: int) -> int:
    return (align - length % align) % align


def compute_logp_and_entropy(
    logits: torch.Tensor, labels: torch.Tensor, valid_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-wise log_probs and entropy in FP32, masking invalid/padded positions to 0."""
    logits_f32 = logits.float()
    log_probs_vocab = F.log_softmax(logits_f32, dim=-1)
    safe_labels = labels.clamp(min=0).unsqueeze(-1)
    token_logp = log_probs_vocab.gather(dim=-1, index=safe_labels).squeeze(-1)
    probs = log_probs_vocab.exp()
    token_entropy = -(probs * log_probs_vocab).sum(dim=-1)
    mask_f = valid_mask.to(token_logp.dtype)
    return token_logp * mask_f, token_entropy * mask_f


def build_per_seq_shifted_labels(
    seq_tokens: list[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Shift labels left by 1 *within each sequence* and mask each sequence's tail token.

    This guarantees sequence A's last token never reads sequence B's first token as label.
    """
    shifted_labels = []
    valid_masks = []
    for tok in seq_tokens:
        seq_len = tok.shape[0]
        lbl = torch.roll(tok, shifts=-1, dims=0)
        mask = torch.ones(seq_len, dtype=torch.bool, device=tok.device)
        mask[-1] = False
        shifted_labels.append(lbl)
        valid_masks.append(mask)
    return shifted_labels, valid_masks


def pack_and_shard_contiguous(
    seq_tensors: list[torch.Tensor],
    cp_size: int,
    pad_value: float | int | bool = 0,
) -> tuple[list[torch.Tensor], list[int], int]:
    """Pack variable-length sequences, right-pad to multiple of cp_size, split contiguously."""
    lengths = [t.shape[0] for t in seq_tensors]
    packed = torch.cat(seq_tensors, dim=0)
    pad_size = _pad_to_multiple(packed.shape[0], cp_size)
    if pad_size > 0:
        pad_shape = (pad_size, *packed.shape[1:])
        pad_tensor = torch.full(pad_shape, pad_value, dtype=packed.dtype, device=packed.device)
        packed = torch.cat([packed, pad_tensor], dim=0)
    shards = list(torch.chunk(packed, cp_size, dim=0))
    return shards, lengths, pad_size


def gather_and_unpad_contiguous(
    rank_shards: list[torch.Tensor], lengths: list[int], pad_size: int
) -> list[torch.Tensor]:
    """Simulate CP all-gather for contiguous shards, drop trailing pad, split back by lengths."""
    gathered = torch.cat(rank_shards, dim=0)
    if pad_size > 0:
        gathered = gathered[:-pad_size]
    return list(torch.split(gathered, lengths, dim=0))


def pack_and_shard_zigzag(
    seq_tensors: list[torch.Tensor],
    cp_size: int,
    pad_value: float | int | bool = 0,
) -> tuple[list[torch.Tensor], list[int], list[int]]:
    """Megatron-style zigzag CP sharding: pad each sequence to 2 * cp_size, pair head & tail."""
    align = 2 * cp_size
    orig_lengths = [t.shape[0] for t in seq_tensors]
    padded_lengths = []
    rank_chunks: list[list[torch.Tensor]] = [[] for _ in range(cp_size)]

    for t in seq_tensors:
        pad = _pad_to_multiple(t.shape[0], align)
        if pad > 0:
            pad_shape = (pad, *t.shape[1:])
            t = torch.cat(
                [t, torch.full(pad_shape, pad_value, dtype=t.dtype, device=t.device)], dim=0
            )
        padded_len = t.shape[0]
        padded_lengths.append(padded_len)
        half = padded_len // (2 * cp_size)
        for r in range(cp_size):
            first = t[r * half : (r + 1) * half]
            second = t[padded_len - (r + 1) * half : padded_len - r * half]
            rank_chunks[r].append(torch.cat([first, second], dim=0))

    shards = [torch.cat(chunks, dim=0) for chunks in rank_chunks]
    return shards, orig_lengths, padded_lengths


def gather_and_unpad_zigzag(
    rank_shards: list[torch.Tensor], orig_lengths: list[int], padded_lengths: list[int]
) -> list[torch.Tensor]:
    """Simulate CP all-gather for zigzag shards, reconstruct each sequence, slice to orig_len."""
    cp_size = len(rank_shards)
    restored = []
    offset = 0
    for orig_len, padded_len in zip(orig_lengths, padded_lengths):
        local_len = padded_len // cp_size
        half = local_len // 2
        buf = torch.empty(
            (padded_len, *rank_shards[0].shape[1:]),
            dtype=rank_shards[0].dtype,
            device=rank_shards[0].device,
        )
        for r in range(cp_size):
            seg = rank_shards[r][offset : offset + local_len]
            buf[r * half : (r + 1) * half] = seg[:half]
            buf[padded_len - (r + 1) * half : padded_len - r * half] = seg[half:]
        restored.append(buf[:orig_len])
        offset += local_len
    return restored


def verify_cp_packing_equivalence(cp_size: int = 4, vocab_size: int = 128) -> None:
    torch.manual_seed(42)
    lengths = [13, 21, 9]  # Intentionally non-multiples of cp_size and 2*cp_size
    seq_tokens = [torch.randint(0, vocab_size, (L,)) for L in lengths]
    seq_logits = [torch.randn(L, vocab_size, dtype=torch.float32) for L in lengths]
    seq_labels, seq_masks = build_per_seq_shifted_labels(seq_tokens)

    ref_logp, ref_ent = [], []
    for lg, lb, mk in zip(seq_logits, seq_labels, seq_masks):
        lp, ent = compute_logp_and_entropy(lg, lb, mk)
        ref_logp.append(lp)
        ref_ent.append(ent)

    for layout in ("contiguous", "zigzag"):
        if layout == "contiguous":
            logits_shards, orig_lens, meta = pack_and_shard_contiguous(seq_logits, cp_size, 0.0)
            label_shards, _, _ = pack_and_shard_contiguous(seq_labels, cp_size, 0)
            mask_shards, _, _ = pack_and_shard_contiguous(seq_masks, cp_size, False)
            unpad_fn = gather_and_unpad_contiguous
        else:
            logits_shards, orig_lens, meta = pack_and_shard_zigzag(seq_logits, cp_size, 0.0)
            label_shards, _, _ = pack_and_shard_zigzag(seq_labels, cp_size, 0)
            mask_shards, _, _ = pack_and_shard_zigzag(seq_masks, cp_size, False)
            unpad_fn = gather_and_unpad_zigzag

        # Baseline: gather full [S, V] logits across CP first, then compute logp & entropy
        full_logits_seqs = unpad_fn(logits_shards, orig_lens, meta)
        base_logp, base_ent = [], []
        for lg, lb, mk in zip(full_logits_seqs, seq_labels, seq_masks):
            lp, ent = compute_logp_and_entropy(lg, lb, mk)
            base_logp.append(lp)
            base_ent.append(ent)

        # Optimized: compute local [S/CP] logp & entropy per CP rank, then gather scalars only
        local_logp_shards, local_ent_shards = [], []
        for r in range(cp_size):
            lp_r, ent_r = compute_logp_and_entropy(logits_shards[r], label_shards[r], mask_shards[r])
            local_logp_shards.append(lp_r)
            local_ent_shards.append(ent_r)
        opt_logp = unpad_fn(local_logp_shards, orig_lens, meta)
        opt_ent = unpad_fn(local_ent_shards, orig_lens, meta)

        max_lp_err = max((a - b).abs().max().item() for a, b in zip(base_logp, opt_logp))
        max_ent_err = max((a - b).abs().max().item() for a, b in zip(base_ent, opt_ent))
        max_ref_err = max((a - b).abs().max().item() for a, b in zip(ref_logp, opt_logp))
        assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(base_logp, opt_logp))
        assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(base_ent, opt_ent))
        print(
            f"[{layout:10s}] logp max_err={max_lp_err:.2e}, "
            f"entropy max_err={max_ent_err:.2e}, vs_ref={max_ref_err:.2e}"
        )


if __name__ == "__main__":
    verify_cp_packing_equivalence()
```

Because `log_softmax` and entropy reductions run row-wise along vocabulary axis $V$, sharding rows along sequence axis $S$ never changes per-token floating-point accumulation order. In FP32, both `contiguous` and `zigzag` match the baseline and unsharded reference with a maximum absolute error of `0.00e+00` for `log_probs` and `entropy`.

> [!TIP] Production Integration Self-Check
> Before onboarding a custom model or new parallel layout onto compute-then-gather on a cluster, verify four items in order:
> 1. Confirm `logits_processor` runs inside model forward instead of being called externally after gathering full `logits`.
> 2. Confirm every token-aligned input (`label`, `temperature`, `label_mask`, `topk_labels`) shares the same CP sharding helper and alignment modulus as `input_ids`.
> 3. Confirm unit tests cover variable-length sequences not divisible by `2 * cp_size`, cross-sample tail masking, and non-zero `temperature` padding.
> 4. Profile peak memory via `torch.cuda.max_memory_allocated()` (or the equivalent device API) to verify last-stage peaks stay flat across `cp_size`. If local `[S/CP, V/TP]` stays a bottleneck, add [RL ChunkLoss](/post/rl-chunkloss-design) or fused linear cross-entropy.

---

## References

1. Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256. — Architecture paper for `verl`, detailing the single-controller dataflow and multi-backend parallelism design.
2. verl-project. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)**. GitHub (verified at main commit `24385f9`, 2026-12-09). — Source reference for the FSDP Ulysses path (`FSDPEngineWithLMHead`, `ulysses.py`) and Megatron-Core CP path (`MegatronEngineWithLMHead`, `model_forward.py`, `util.py`).
3. Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He. **[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)**. arXiv:2309.14509, 2023. — Introduces Ulysses sequence parallelism combining contiguous sequence slicing with All-to-All head partitioning, corresponding to the Contiguous CP layout here.
4. Hao Liu, Matei Zaharia, Pieter Abbeel. **[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)**. ICLR 2024 / arXiv:2310.01889. — Introduces blockwise ring attention for long-context parallelism, forming the algorithmic foundation for causal load-balanced (Zigzag) Context Parallelism in Megatron-Core and TransformerEngine.
5. Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary et al. **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)** & **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. SC 2021 / arXiv:2104.04473. — Source reference for `VocabParallelCrossEntropy`, `PackedSeqParams`, and orthogonal TP/CP parallelism.
6. Erik Wijmans, Brody Huval, Alexander Hertzberg, Vladlen Koltun, Philipp Krähenbühl. **[Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009)**. ICLR 2025 / arXiv:2411.09009. — Analyzes large-vocabulary cross-entropy memory bottlenecks, providing a reference baseline for single-GPU local peak reduction.
