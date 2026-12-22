---
title: "LogP Memory Optimization Under Context Parallelism and Sequence Packing: Compute-Then-Gather and Alignment Boundaries"
subtitle: "Eliminating [S, V] full-vocab all-gather spikes via causal-shift isolation, Ulysses and Zigzag layout alignment, and upstream verl implementations"
keywords: ["Context Parallelism", "Sequence Packing", "verl", "Memory Optimization"]
summary: "In long-context, large-vocabulary RL training, all-gathering full [S, V] logits after a Context Parallelism forward pass before computing log_probs wipes out the memory savings of CP. This article explains the mathematical equivalence of compute-then-gather for local log_probs, quantifies the memory and communication savings, and walks through upstream verl internals covering causal-shift isolation, Ulysses/Zigzag layout alignment, and orthogonal composition with TP and ChunkLoss."
sourceUpdated: "2026-12-10"
---

In long chain-of-thought reinforcement learning (PPO, [GRPO](#/post/grpo-algorithm-mechanics), and variants), both the Actor and Reference models must compute per-token log-probabilities `log_probs` (and optionally policy `entropy`) across the entire generated batch at every step. As context lengths scale to $32\text{K}$–$128\text{K}$ and vocabulary sizes reach $128\text{K}$–$256\text{K}$, training stacks routinely pair **Context Parallelism (CP)** with **Sequence Packing** (unpadded packing), concatenating variable-length samples into a compact 1D sequence and sharding it across GPUs along the sequence dimension.

If the code after the LM head follows the naive collection order—running `all_gather` across the CP group first to assemble full `[S, V]` `logits`, and only then computing `log_probs`—each rank must hold both its local shard and the full-sequence, full-vocabulary `logits` simultaneously at the gather boundary. That brings single-GPU peak memory straight back to $\mathcal{O}(S \cdot V)$, erasing the sequence-sharding memory benefit of CP while moving over ten GiB of full-vocabulary floating-point tensors across the CP group.

Reversing the order—**compute-then-gather: compute scalar `log_probs` locally on each CP rank using identically sharded `label` tensors, then `all_gather` only the vocab-free scalars and unpad back into variable-length sequences**—preserves strict numerical equivalence while bringing peak `logits` memory back down to $1/\text{CP}$ and cutting CP gather communication volume by a factor of $V$ (roughly $128\text{K}\times$ in FP32 for $V = 128{,}256$).

---

## 1. The Core Bottleneck: Why Gathering Logits First Wipes Out CP Memory Savings

With CP (degree $\text{CP}$) and Sequence Packing enabled, a packed sequence of total length $S$ is split into $\text{CP}$ shards. Each GPU runs the Transformer layers and LM head projection only on its local shard of length $S / \text{CP}$, producing `logits_local` of shape `[1, S/CP, V/TP]` (`[1, S/CP, V]` when TP is disabled).

The bottleneck lies in how the LM head connects to the policy loss:

1. **Baseline order (gather logits first, compute logp after)**:
   - Every CP rank runs `all_gather` on `[1, S/CP, V]` `logits_local` across the CP group and concatenates along the sequence dimension to form full `[1, S, V]`;
   - During the overlap window before the local tensor is freed, each rank holds both `logits_local` and `gathered_logits` at once (and if implemented via `output_list` followed by `torch.cat`, the transient spike grows even higher);
   - It then runs `log_softmax` and target-token indexing over the full `[1, S, V]` tensor, keeping only `[1, S]` scalar `log_probs` (just tens to hundreds of KiB).
2. **Optimized order (compute local logp first, gather scalars after)**:
   - Feed `label_shard` (plus per-token auxiliary tensors such as `temperature` and `label_mask`), sharded under the exact same CP layout, directly into each rank's local `logits_processor`;
   - Each rank computes `log_softmax` and target-token indexing locally, collapsing `[1, S/CP, V]` immediately into `[1, S/CP]` scalar `log_probs_local` and eliminating vocabulary dimension $V$ before any CP communication;
   - The CP group runs `all_gather` only on scalar `log_probs_local` to assemble `[1, S]`, then unpads back into variable-length samples using packing metadata.

![Animated comparison of peak memory and communication volume between gathering full-vocab logits first vs. computing local logp before gathering scalars under Context Parallelism](./assets/cp-packing-logp-comparison.gif)

Both orderings take the exact same inputs and produce identical `log_probs`; the only difference is whether the vocabulary dimension $V$ is reduced **before or after** inter-rank communication.

---

## 2. Mathematical Equivalence and Memory/Communication Accounting

### 2.1 Token-Wise Independence and Gradient Equivalence

Let $Z \in \mathbb{R}^{S \times V}$ denote the full packed sequence `logits`, and $y \in \{0, \dots, V-1\}^{S}$ the shifted target labels. Per-token log-probability $\ell_t$ and entropy $H_t$ at position $t$ are defined as:

$$
\ell_t = \log p(y_t \mid x_{\le t}) = Z_{t, y_t} - \log \sum_{v=0}^{V-1} \exp(Z_{t, v})
$$

$$
H_t = -\sum_{v=0}^{V-1} p_{t, v} \log p_{t, v}, \qquad p_{t, v} = \frac{\exp(Z_{t, v})}{\sum_{u=0}^{V-1} \exp(Z_{t, u})}
$$

From the definitions, every reduction (`max`, `sum-exp`, `gather`) for both $\ell_t$ and $H_t$ stays strictly inside the vocabulary dimension $V$—**there is zero data dependency between any two positions $t_1 \neq t_2$ along sequence axis $S$**.

Let $\mathcal{P}_{\text{CP}}$ be any bijective CP sequence permutation and sharding map (contiguous or head-tail Zigzag), with inverse gather/unpermute map $\mathcal{P}_{\text{CP}}^{-1}$. Whenever $Z$ and $y$ are sharded synchronously through the same $\mathcal{P}_{\text{CP}}$, any token-wise operator $\Phi \in \{\operatorname{LogP}, \operatorname{Entropy}\}$ strictly commutes with $\mathcal{P}_{\text{CP}}$:

$$
\mathcal{P}_{\text{CP}}^{-1}\!\Big(\Phi\big(\mathcal{P}_{\text{CP}}(Z),\, \mathcal{P}_{\text{CP}}(y)\big)\Big)
\;=\;
\Phi(Z,\, y)
$$

During training backward, suppose the downstream policy loss is $L = f(\boldsymbol{\ell}, \boldsymbol{H})$. Because every CP rank obtains the same gathered $(\boldsymbol{\ell}, \boldsymbol{H})$ and evaluates the same scalar loss $L$, as long as the CP `all_gather` **retains the autograd graph only for the local `cp_rank` shard and calls `.detach()` on shards received from remote ranks** (or uses a custom `torch.autograd.Function` whose `backward` slices only the local `cp_rank` chunk from `grad_output`), local `logits_local` receives the exact gradient $\partial L / \partial Z_{\text{local}}$—neither dropping gradients nor double-backpropagating remote shards.

### 2.2 Peak Memory and Communication Volume Comparison

Let $S$ be total packed sequence length, $V$ vocabulary size, $\text{CP}$ Context Parallel degree, $\text{TP}$ Tensor Parallel degree, and $b$ bytes per element ($b = 2$ for BF16, $b = 4$ for FP32). In mixed-precision training, BF16 `logits` from the LM head are typically cast to FP32 before `log_softmax` / `vocab_parallel_cross_entropy` (as at Megatron-Core's `Float16Module` boundary). The table below reports both symbolic formulas and exact BF16/FP32 numbers for **$S = 32{,}768$, $V = 128{,}256$, $\text{CP} = 8$, $\text{TP} = 1$** ($1\text{ GiB} = 2^{30}\text{ B}$, $1\text{ KiB} = 2^{10}\text{ B}$):

| Metric | Baseline (Gather Logits First) | Optimized (Compute LogP Then Gather) | Typical: BF16 ($b=2$) | Typical: FP32 ($b=4$) | Improvement |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Local `logits_local` | $\dfrac{S}{\text{CP}} \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{S}{\text{CP}} \cdot \dfrac{V}{\text{TP}} \cdot b$ | `0.98 GiB` → `0.98 GiB` | `1.96 GiB` → `1.96 GiB` | Unchanged |
| Gathered `gathered_logits` | $S \cdot \dfrac{V}{\text{TP}} \cdot b$ | `0` (never materialized) | `7.83 GiB` → `0` | `15.66 GiB` → `0` | Eliminates $S \cdot \frac{V}{\text{TP}} \cdot b$ |
| Per-GPU logits peak lower bound (local + gathered) | $\left(1 + \dfrac{1}{\text{CP}}\right) S \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{1}{\text{CP}} S \cdot \dfrac{V}{\text{TP}} \cdot b$ | `8.81 GiB` → `0.98 GiB` | `17.61 GiB` → `1.96 GiB` | Reduced to $\dfrac{1}{\text{CP}+1}$ (`-88.9%`) |
| Full scalar `log_probs` footprint (FP32) | $4 S$ | $4 S$ | `128 KiB` | `128 KiB` | Negligible |
| CP Ring All-Gather per-rank send volume | $\dfrac{\text{CP}-1}{\text{CP}} S \cdot \dfrac{V}{\text{TP}} \cdot b$ | $\dfrac{\text{CP}-1}{\text{CP}} \cdot 4 S$ | `6.85 GiB` → `112 KiB` | `13.70 GiB` → `112 KiB` | Reduced $64{,}128\times$ (BF16) / **$128{,}256\times$ ($V\times$, FP32)** |

> [!NOTE] Accounting Details
> 1. The baseline peak above is a lower bound assuming `logits_local` and `gathered_logits` overlap in lifetime (i.e. $1 + 1/\text{CP}$ times full `logits`). Implementations using `output_list = [torch.empty_like(x) for _ in range(cp_size)]` followed by `torch.cat(output_list, dim=1)` allocate an extra full copy before `cat` returns, pushing peak memory to $(2 + 1/\text{CP}) \cdot S \cdot (V/\text{TP}) \cdot b$.
> 2. During training backward, the baseline path also saves full FP32 `exp_logits` ($4 S V / \text{TP}$) inside `vocab_parallel_cross_entropy` until backward finishes; compute-then-gather retains only the local shard ($4 (S/\text{CP}) (V/\text{TP})$), cutting persistent activation memory by $1/\text{CP}$ as well.
> 3. With $\text{TP} > 1$ (and vocabulary-parallel LM head without calling `full_tensor()`), both local and full `logits` memory and communication scale down by $1/\text{TP}$, while the relative reduction ratios stay identical.

---

## 3. Three Engineering Boundaries Where Alignment Bugs Hide

Mathematically, compute-then-gather is a single commutation identity. In production Sequence Packing + Context Parallelism pipelines, however, a single off-by-one index or mask mismatch causes silent `log_probs` corruption or divergence. The diagram below traces the full alignment pipeline from variable-length packing to unpadding.

![End-to-end alignment pipeline for variable-length Sequence Packing and Context Parallelism: pre-shard causal shifting, Ulysses contiguous sharding vs. Megatron Zigzag sharding, and scalar gather/unpad](./assets/cp-packing-label-alignment.svg)

### 3.1 Boundary 1: Causal Shifting Under Sequence Packing and Dual CP Layouts

In autoregressive language models, `logits` at position $t$ predict the token at $t + 1$, i.e. `label[t] = input_ids[t + 1]`. Packing variable-length samples into a 1D buffer under CP introduces two layers of shift hazards:

1. **Broken links across CP ranks from post-shard shifting**: If `input_ids` is sharded across CP ranks first and each rank calls `torch.roll(local_ids, shifts=-1)` locally, the last token on Rank 0 wraps around to Rank 0's token 0 instead of Rank 1's token 0. Upstream `verl` hit this exact bug when integrating fused kernels with Ulysses SP (issue `#6068`); the fix is to shift the global sequence prior to sharding and shard the resulting `shift_labels` synchronously across ranks.
2. **Cross-sample leakage and differences between the two CP layouts**:
   - **Contiguous sharding (Ulysses SP/CP and Megatron `cp_layout="contiguous"`)**: The global packed buffer is split sequentially into $\text{CP}$ equal segments. Two conventions are common for sample boundaries:
     - **Global `roll(-1)` + downstream `response_mask` masking**: Run `torch.roll(input_ids_rmpad, shifts=-1, dims=1)` over the entire packed sequence before padding and slicing. Sample $A$'s final token temporarily reads sample $B$'s first token as its `label`; in pure RL losses, downstream slicing via `response_mask` or `[-response_length - 1 : -1]` naturally skips each sample's tail token, so policy gradients remain unaffected. For SFT full-sequence cross-entropy or MTP (Multi-Token Prediction) losses, however, every sample's tail position must be masked explicitly.
     - **Per-sample modulo shift (`cu_seqlens` isolation)**: For sample $i$ of length $L_i$, index labels by `(idx + 1) % L_i` and set `label_mask = False` at $t = L_i - 1$. Sample $A$'s tail never reads sample $B$'s first token, while every index stays safely within $[0, V-1]$.
   - **Zigzag load-balanced sharding (Megatron-Core / Ring Attention default)**: Under causal attention, later tokens cost far more compute than earlier tokens. To balance attention FLOPs across GPUs, Megatron-Core pads each sample to a multiple of $2 \cdot \text{TP} \cdot \text{CP}$, splits it into $2 \cdot \text{CP}$ equal chunks, and assigns Rank $r$ both chunk $r$ (early) and chunk $2\text{CP} - 1 - r$ (late).
     - Because the two halves on the same rank are **not contiguous** in the original sequence, running `torch.roll(-1)` on the local buffer makes the end of the front chunk read the start of the back chunk, and the end of the back chunk read the next sample.
     - Two equivalent implementations prevent this: either **shift each unsharded sample first (padding before shifting or shifting before zero-padding) and slice `labels` with the exact same Zigzag mapping as `input_ids`**, or—as in `verl`'s `preprocess_thd_engine`—copy chunks in Zigzag order while recording each chunk tail's true successor token (`saved_roll_dict`), run `torch.roll(-1)`, and overwrite every chunk boundary with its saved true successor.

### 3.2 Boundary 2: Alignment Padding, Dynamic Batch Sizes, and Unpadding

`torch.distributed.all_gather` across the CP group requires identical local tensor shapes on every rank, so packing must apply controlled padding and strip it cleanly after gathering:

1. **Alignment modulus varies by layout and quantization recipe**:
   - FSDP + Ulysses path: Right-pad the global packed sequence by `pad_size = (sp_size - total_nnz % sp_size) % sp_size` (with static bucketing `pad_to_length`, pad to bucket length after global `roll` and before SP slicing, then align to `sp_size`).
   - Megatron-Core THD path: Align each sample to `tp_size * cp_size` under `contiguous` layout, or `tp_size * cp_size * 2` under `zigzag` layout. Under FP8 / NVFP4 training, each sample must also satisfy $\operatorname{lcm}(\text{quant\_align\_size}, \text{align\_size})$, with total packed length aligned to `align_size * 128` for TransformerEngine kernel requirements.
   - With Dynamic Batch Size (`use_dynamic_bsz=True`), the packing scheduler bins samples against a token budget (e.g. `max_packing_token_size * cp_size`) so every CP rank receives identical local sequence lengths per micro-batch, avoiding `all_gather` shape mismatches or NCCL hangs.
2. **Synchronous padding and numerical safety for auxiliary tensors**:
   - Pad `label` with a valid vocab ID (e.g. `0`) so `gather` and `vocab_parallel_cross_entropy` never index out of bounds;
   - **Never pad `temperature` with `0`**, or `logits / temperature` produces `inf` / `NaN` that corrupts gradients. Pad with `1.0` (or guard with `temperature[temperature <= 0] = 1e-8` prior to division);
   - Set `label_mask = False` on padded and sample-tail slots to zero out corresponding `log_probs` and `entropy`.
3. **Layout-matched unpadding and memory contiguity**:
   - For `contiguous` layout, drop the trailing `pad_size` elements after `all_gather` and split back by `cu_seqlens`;
   - For `zigzag` layout, reassemble each sample's front and back chunks from all $\text{CP}$ ranks into their original offsets and slice to the unpadded `seq_len`;
   - When packing results into a PyTorch Jagged `NestedTensor` (`as_nested_tensor`), call `.contiguous()` on each slice so accelerator backends do not retain views into larger backing buffers that break `values.numel()` checks.

### 3.3 Boundary 3: Orthogonal Composition with Tensor Parallelism and ChunkLoss

Large-scale RL runs routinely combine **TP, CP, and per-GPU memory peak reduction**. Keeping their dimensions and execution order clean makes them compose naturally:

1. **TP × CP two-dimensional orthogonality**:
   - When both $\text{TP} > 1$ and $\text{CP} > 1$, `logits_local` has shape `[1, S/CP, V/TP]`—sequence sharded across CP, vocabulary sharded across TP.
   - Local `log_probs` calls `vocab_parallel_log_probs_from_logits` (backed by Megatron-Core's `vocab_parallel_cross_entropy`), which performs only tiny scalar `all_reduce` calls for `logits_max` and `sum_exp` inside the TP group and returns `[1, S/CP]` directly—**never gathering full-vocab `logits` across TP, and never gathering `logits` across CP**.
   - Afterwards, the CP group runs scalar `all_gather` on `[1, S/CP]`. The two collectives operate on orthogonal dimensions without interference.
   - Note one framework caveat: Megatron-Core keeps the LM head vocab-parallel by default, whereas in FSDP2 + DTensor TP, if `logits_rmpad` is a vocab-sharded `DTensor` without a vocab-parallel loss attached, the engine calls `logits_rmpad.full_tensor()` locally to materialize the TP vocab dimension before `log_softmax`. That still avoids cross-CP `all_gather`, but single-GPU memory scales with full $V$ rather than $V/\text{TP}$.
2. **Two-level composition with RL ChunkLoss**:
   - Compute-then-gather under CP eliminates the **cross-rank** memory blowup, reducing peak logits memory from $\mathcal{O}(S \cdot V/\text{TP})$ to local $\mathcal{O}((S/\text{CP}) \cdot (V/\text{TP}))$.
   - When local sequence length $S/\text{CP}$ is still large (e.g. $16\text{K}$), or differentiable entropy regularization (`entropy_coeff > 0`) forces each rank to hold three FP32 vocabulary tensors, layer **[RL ChunkLoss](#/post/rl-chunkloss-design)** directly underneath: inside each CP rank, split local `hidden_states` and aligned `label_shard` along the sequence dimension into $N$ chunks, run the LM head and local `logp` per chunk (releasing saved tensors immediately via Level 2 early backward), gather scalar `log_probs` across CP, and route gradient coefficients back with zero extra communication via the matching `repack_fn`.
   - Stacking all three reductions shrinks per-GPU transient vocabulary memory step by step:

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

Auditing `volcengine/verl` `main` (commit `24385f9`, `2026-12-09`), both FSDP and Megatron-Core backends implement local `log_probs` / `entropy` computation before scalar CP gather in packed mode, with clear differences in layout options, shift placement, and autograd wiring:

| Dimension | FSDP + Ulysses Path | Megatron-Core CP Path |
| :--- | :--- | :--- |
| Core source files | `verl/workers/engine/fsdp/transformer_impl.py` (`FSDPEngineWithLMHead`), `verl/workers/engine/fsdp/utils/ulysses.py` | `verl/workers/engine/megatron/transformer_impl.py` (`MegatronEngineWithLMHead`), `models/model_forward.py`, `models/util.py` |
| Packing format | Requires `use_remove_padding=True`; Jagged `NestedTensor` inputs flattened to `[1, total_nnz]` | Requires `data_format="thd"`; `PackedSeqParams` tracks `cu_seqlens_q_padded` |
| CP sharding layout | Contiguous sharding (`ulysses_pad_and_slice_inputs` + `slice_input_tensor`) | Dual mode: `cp_layout="zigzag"` (default) and `cp_layout="contiguous"` |
| Causal shift timing | Global `torch.roll(input_ids_rmpad, -1, dim=1)` on packed sequence before padding and slicing | Handled during slicing by `preprocess_thd_engine(..., need_roll=(k == "label"))`: `(idx + 1) % L_i` boundary isolation for `contiguous`; `saved_roll_dict` chunk-tail patching for `zigzag` |
| Local vocab-reduction op | `logprobs_from_logits`, `entropy_from_logits(_with_chunking)` (calls `full_tensor()` first under DTensor TP) | `vocab_parallel_log_probs_from_logits` and `vocab_parallel_entropy(_with_chunking)` inside `_lm_head_logits_processor` (reduces inside TP, never gathers full $V$) |
| Scalar CP gather & autograd | `gather_outputs_and_unpad` → custom `Gather.apply`, slicing by `sp_rank` and scaling by `grad_scaler` in backward | `postprocess_thd_engine` → `dist.all_gather(output_list, output.detach())` then overwrites `output_list[cp_rank] = output` so only the local shard keeps autograd |
| Unpad reconstruction | Strip trailing `pad_size` then reconstruct via `nested_tensor_from_jagged(v, cu_seqlens)` | `contiguous`: `cat` and slice by offsets; `zigzag`: reassemble front/back halves per sample, truncate to original length, wrap via `as_nested_tensor` |

### Which Scenarios Silently Fall Back to Gathering Full-Vocab Logits?

Even though upstream already supports local `log_probs`, custom forks and newly onboarded models still accidentally regress to the baseline path and OOM in three common ways:

1. **Externalizing `logits_processor` or disabling packing**: Inspecting `gptmodel_forward_model_engine` in `verl/workers/engine/megatron/models/model_forward.py`, local `logits_processor(output_orig, **args)` followed by scalar `postprocess_thd_engine` executes only when `post_process and logits_processor is not None`. Passing `logits_processor=None` and computing loss outside drops straight into the `else` branch, passing full-vocabulary `output_orig` into `postprocess_thd_engine` and triggering an immediate `[1, packed_len, V/TP]` CP `all_gather`. OOMs on older non-packed (`pack_seqs=False`) branches usually trace back to the same fallback.
2. **Full-vocabulary consumers (full-vocab distillation / logits export)**: Workloads that truly need every token's full distribution over $V$ (such as full-vocab KL distillation or dumping raw logits offline) cannot reduce to a scalar locally and require chunked or fused distillation kernels. For **Top-$K$ distillation** (such as `verl`'s `distillation_use_topk`), however, sharding `teacher_ids` under the exact same CP layout lets each rank gather `[S/CP, K]` ($K \ll V$) locally before CP gather, still avoiding full-logits communication completely.
3. **Custom VLM forward wrappers**: Vision-language models splice image/video embeddings during input preparation. If a custom wrapper runs a global CP gather right after the language model forward to restore text positions before computing `log_probs`, memory snaps right back to $\mathcal{O}(S \cdot V)$. Follow `verl`'s `preprocess_vlm_thd_engine` pattern instead: complete aligned packing prior to the language model forward so the LM head still feeds the standard local `logits_processor` + scalar `postprocess` path.

---

## 5. Minimal Verifiable PyTorch Implementation and Numerical Equivalence Test

The self-contained PyTorch reference below requires no distributed cluster and implements **variable-length multi-sequence packing, per-sequence causal shifting with tail masking, and both `contiguous` (Ulysses-style) and `zigzag` (Megatron CP-style) sharding and unpadding**, verifying exact numerical equivalence for both `log_probs` and `entropy` between gather-first and compute-then-gather.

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

Because `log_softmax` and entropy reductions execute row-wise along vocabulary dimension $V$, changing how rows are sharded along sequence dimension $S$ never alters the floating-point accumulation order inside any single token. In FP32, both `contiguous` and `zigzag` layouts match the baseline and unsharded reference with a maximum absolute error of `0.00e+00` for both `log_probs` and `entropy`.

> [!TIP] Production Integration Self-Check
> Before onboarding a custom model or new parallel layout onto the compute-then-gather path on a real cluster, check four items in order:
> 1. Confirm `logits_processor` is injected inside model forward (not called externally after gathering full `logits`);
> 2. Confirm every token-aligned input (`label`, `temperature`, `label_mask`, `topk_labels`) shares the exact same CP sharding helper and alignment modulus as `input_ids`;
> 3. Confirm unit tests cover variable-length sequences not divisible by `2 * cp_size`, cross-sample tail token masking, and non-zero `temperature` padding;
> 4. Profile peak memory (`torch.cuda.max_memory_allocated()` or the equivalent device API) to verify the last PP stage no longer rebounds with `cp_size`; if local `[S/CP, V/TP]` remains the bottleneck, layer [RL ChunkLoss](#/post/rl-chunkloss-design) or fused linear cross-entropy on top.

---

## References

1. Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256. — Architecture paper for `verl`, detailing the single-controller dataflow and multi-backend parallelism design.
2. verl-project. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)**. GitHub (verified at main commit `24385f9`, 2026-12-09). — Source reference for the FSDP Ulysses path (`FSDPEngineWithLMHead`, `ulysses.py`) and Megatron-Core CP path (`MegatronEngineWithLMHead`, `model_forward.py`, `util.py`).
3. Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He. **[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)**. arXiv:2309.14509, 2023. — Introduces Ulysses sequence parallelism combining contiguous sequence slicing with All-to-All head partitioning, corresponding to the Contiguous CP layout here.
4. Hao Liu, Matei Zaharia, Pieter Abbeel. **[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)**. ICLR 2024 / arXiv:2310.01889. — Introduces blockwise ring attention for long-context parallelism, forming the algorithmic foundation for causal load-balanced (Zigzag) Context Parallelism in Megatron-Core and TransformerEngine.
5. Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary et al. **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)** & **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. SC 2021 / arXiv:2104.04473. — Source reference for `VocabParallelCrossEntropy`, `PackedSeqParams`, and orthogonal TP/CP parallelism.
6. Erik Wijmans, Brody Huval, Alexander Hertzberg, Vladlen Koltun, Philipp Krähenbühl. **[Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009)**. ICLR 2025 / arXiv:2411.09009. — Analyzes large-vocabulary cross-entropy memory bottlenecks, providing a reference baseline for single-GPU local peak reduction.
