---
title: "RL ChunkLoss Design and Implementation: Solving the LM Head Memory Bottleneck in Large-Vocabulary Long-Sequence Post-Training"
subtitle: "Dissecting chunked forward, leaf-gradient coefficient extraction with early backward, Float16Module precision boundaries, and orthogonal CP sharding in verl and Megatron-Core"
keywords: ["ChunkLoss", "verl", "Megatron", "Memory Optimization", "Policy Gradient"]
summary: "In large-vocabulary, long-sequence RL training, LM Head logits and FP32 log-softmax/entropy saved tensors on the last pipeline stage frequently trigger OOM. Built on verl and Megatron-Core, this article details the mathematical basis, implementation, and engineering boundaries of the author's original two-level design: chunked forward (Level 1) and leaf-gradient coefficient extraction with early backward (Level 2)."
sourceUpdated: "2026-12-17"
originalNote: "The two-level RL ChunkLoss scheme and the 'leaf-gradient coefficient extraction' early backward mechanism presented in this article are original designs by the author from engineering work on verl and Megatron-Core. Feedback, reproduction, and citation are welcome with attribution."
---

In reinforcement learning (RL) training with large vocabularies ($128\text{K}$–$256\text{K}$) and long chain-of-thought sequences ($16\text{K}$–$64\text{K}$), the last Pipeline Parallel (PP) stage is often the first to hit OOM during the policy update step (`update_actor`). Inspecting the memory allocation stack typically reveals that the culprit is neither decoder activations nor optimizer states, but the LM Head and `log_probs` / `entropy` computation path at the tail of the model.

A standard forward pass materializes full-vocabulary `logits` for the entire sequence at once and retains FP32 `softmax` and `entropy` intermediates in the autograd graph until the backward pass finishes. To address this bottleneck, **this article presents the author's original two-level RL ChunkLoss architecture and 'leaf-gradient coefficient extraction' early backward mechanism, developed through engineering practice on `verl` and `Megatron-Core`**. It breaks the monolithic full-sequence head computation into **Level 1 (chunked forward)** and **Level 2 (leaf-gradient coefficient extraction + per-chunk early backward)** along the sequence dimension. Without modifying any RL policy loss function or the Megatron pipeline scheduler, it cuts vocabulary-dimension memory residency on the last stage by an order of magnitude.

---

## 1. Why the LM Head Blows Up Last-Stage Memory in RL

### 1.1 What Is ChunkLoss: Concept Clarification and Memory Leverage

ChunkLoss is not a new loss function. It is a systems paradigm that turns monolithic full-sequence LM Head projection and loss computation into slicing the sequence into $N$ chunks, executing the LM Head and post-processing chunk by chunk, and—in Level 2—running early backward per chunk to release saved tensors immediately.

All of the memory savings come from the **order-of-magnitude gap between the vocabulary dimension and the hidden dimension**. Take a typical open-weight large-vocabulary model configuration: vocabulary size $V = 151{,}936$, tensor parallelism $\text{TP} = 4$, giving a per-rank local vocabulary dimension $V/\text{TP} = 37{,}984$, while the hidden dimension is $h = 5120$—a **$7.42\times$** difference.

The baseline path keeps $\mathcal{O}(s_{\text{cp}} \cdot V/\text{TP})$ resident tensors on the last stage, where $s_{\text{cp}}$ is the packed sequence length held by the current Context Parallel (CP) rank. ChunkLoss reshapes that memory footprint into:

$$
\underbrace{\mathcal{O}\!\left(s_{\text{cp}} \cdot \frac{V}{\text{TP}}\right)}_{\text{full-sequence vocab-dim resident}}
\;\longrightarrow\;
\underbrace{\mathcal{O}\!\left(\frac{s_{\text{cp}}}{N} \cdot \frac{V}{\text{TP}}\right)}_{\text{single-chunk vocab-dim transient}}
\;+\;
\underbrace{\mathcal{O}\!\left(s_{\text{cp}} \cdot h\right)}_{\text{hidden-dim resident}}
$$

Whenever $V/\text{TP} \gg h$, trading lightweight hidden-dimension residency for shrinking vocabulary-dimension buffers by $1/N$ yields multi-GiB net memory savings.

### 1.2 Four Sources of Memory Amplification (verl + Megatron-Core Path)

Tracing the standard training path in open-source `verl` (`verl/workers/engine/megatron/transformer_impl.py` and `utils/tensor_parallel.py`) and `Megatron-Core` (`megatron/core/transformer/module.py` and `ops/loss/cross_entropy.py`), peak memory on the last PP stage comes from four stacked sources:

1. **Transient Coexistence of BF16 Logits and FP32 Upcast**: `ColumnParallelLinear` at the tail of `GPTModel` outputs BF16 `logits` ($2 s_{\text{cp}} V/\text{TP}$ bytes). The wrapping `Float16Module.forward` on the last PP stage then calls `float16_to_fp32(outputs)`, allocating a new FP32 `logits` buffer ($4 s_{\text{cp}} V/\text{TP}$ bytes). Until the upcast finishes and the old tensor is freed, both full-vocabulary tensors coexist.
2. **FP32 Softmax Saved by `VocabParallelCrossEntropy`**: `verl`'s `vocab_parallel_log_probs_from_logits` invokes Megatron-Core's `vocab_parallel_cross_entropy`. That op overwrites FP32 `logits` in place with normalized probabilities `exp_logits` and keeps it alive until backward via `ctx.save_for_backward(exp_logits, ...)`, holding $4 s_{\text{cp}} V/\text{TP}$ bytes throughout.
3. **3x FP32 Residency Under Differentiable Entropy Regularization**: When `calculate_entropy=True` and entropy gradients are required (`entropy_coeff > 0`), cross-entropy's in-place mutation forces `verl`'s `_lm_head_logits_processor` to execute `logits_bak = logits.clone()` first. `_VocabParallelEntropy.forward` then calls `ctx.save_for_backward(vocab_parallel_logits, softmax_logits, ...)`, saving two full-vocabulary FP32 tensors. Combined with `exp_logits` from cross-entropy, **3 full FP32 vocabulary tensors** ($12 s_{\text{cp}} V/\text{TP}$ bytes) stay resident until the backward pass finishes.
4. **Multi-Stream MTP (Multi-Token Prediction) View Retention**: In architectures with $m$-stream MTP heads, slicing out the main stream `logits[:, :b, :]` *after* the LM Head returns a PyTorch view sharing the underlying storage. The entire $m$-stream `logits` buffer ($2m \cdot s_{\text{cp}} V/\text{TP}$ bytes) remains pinned until backward completes, while $(m-1)/m$ of the head GEMM compute is discarded.

### 1.3 Byte-Level Memory Model, Chunk Count $N$ Sensitivity, and Three Accounting Rules

Consider a configuration representative of 32B–72B / MoE large-vocabulary long-context RL training: $s_{\text{cp}} = 16{,}384$, $V/\text{TP} = 37{,}984$ ($V = 151{,}936, \text{TP} = 4$), $h = 5120$, BF16 weights, and $N = 8$ chunks. Individual tensor sizes ($1\text{ GiB} = 2^{30}\text{ B}$) are:

- Single-stream BF16 `logits`: $16384 \times 37984 \times 2\text{ B} = 1.159\text{ GiB}$
- Single-stream FP32 `logits` / `exp_logits`: $16384 \times 37984 \times 4\text{ B} = 2.318\text{ GiB}$
- Single-stream BF16 `hidden_states`: $16384 \times 5120 \times 2\text{ B} = 0.156\text{ GiB}$
- FP32 `GradAccumulator` buffer (added resident buffer in Level 2): $16384 \times 5120 \times 4\text{ B} = 0.312\text{ GiB}$
- Full-sequence FP32 `log_probs` / gradient coefficients `coeff`: $16384 \times 4\text{ B} \approx 0.062\text{ MiB}$ (negligible at GiB scale)

![Per-GPU LM Head peak memory comparison on the last PP stage (Level 0 vs Level 1 vs Level 2)](./assets/rl-chunkloss-memory-lifecycle.svg)

Per-GPU, single micro-batch peak memory on the last stage across RL training scenarios (in GiB, $N=8$):

| Training Scenario | Level 0 (Baseline, $N=1$) | Level 1 (Chunked Forward, $N=8$) | Level 2 (Early Backward, $N=8$) | Mechanism Breakdown |
| :--- | :---: | :---: | :---: | :--- |
| Single-stream ($m=1$, no entropy reg) | `3.48` | `2.46` (saves `1.01`) | `0.75` (saves `2.73`) | L1 eliminates BF16+FP32 coexistence peak; L2 shrinks `2.32 GiB` CE saved tensor to a `1/N` transient |
| Single-stream ($m=1$, `entropy_coeff > 0`) | `6.96` | `7.10` (no savings) | `1.33` (saves `5.63`) | L1 keeps the full autograd graph so all 3 FP32 saved tensors persist; L2 per-chunk backward is required |
| Multi-stream MTP, main stream only ($m=4$, no entropy reg) | `6.96` | `2.62` (saves `4.34`) | `0.90` (saves `6.05`) | L1 slices the main stream before the head, eliminating 4-stream view retention and 75% of LM Head GEMM FLOPs |
| Inference-style forward (`forward_only=True`, `m=1`) | `3.48` | `0.43` (saves `3.04`) | — | No saved tensors under `no_grad`; L1 alone delivers roughly an $8\times$ peak reduction |

Let $s = s_{\text{cp}}$, $V_{\text{local}} = V/\text{TP}$, and $k_{\text{saved}} \in \{1, 3\}$ be the number of full-vocabulary FP32 tensors retained for backward ($1$ without entropy regularization, $3$ with differentiable entropy). The general approximate peak memory formulas for the two levels are:

$$
M_{\text{L1}}(N) \approx s \cdot V_{\text{local}} \cdot \left(\frac{2}{N} + 4 k_{\text{saved}}\right) + \mathbb{I}_{m > 1} \cdot 2 s h
$$

$$
M_{\text{L2}}(N) \approx s \cdot V_{\text{local}} \cdot \frac{2 + 4 k_{\text{saved}}}{N} + 4 s h + \mathbb{I}_{m > 1} \cdot 2 s h
$$

Evaluating $N \in \{4, 8, 16\}$ illustrates the diminishing marginal returns (for $m=1$ without/with entropy and $m=4$ MTP):

| Chunk Count $N$ | $m=1$ No Entropy L2 Peak (Net Saved) | $m=1$ Differentiable Entropy L2 Peak (Net Saved) | $m=4$ MTP L2 Peak (Net Saved) |
| :---: | :---: | :---: | :---: |
| `4` | `1.18 GiB` (saves `2.30 GiB`) | `2.34 GiB` (saves `4.61 GiB`) | `1.34 GiB` (saves `5.62 GiB`) |
| `8` | `0.75 GiB` (saves `2.73 GiB`) | `1.33 GiB` (saves `5.63 GiB`) | `0.90 GiB` (saves `6.05 GiB`) |
| `16` | `0.53 GiB` (saves `2.95 GiB`) | `0.82 GiB` (saves `6.14 GiB`) | `0.69 GiB` (saves `6.27 GiB`) |

Because the transient term decays as $1/N$, increasing $N$ from `4` to `8` yields a clear drop, whereas going from `8` to `16` saves under `0.25 GiB` (about `0.5 GiB` with differentiable entropy) while increasing Python loop iterations and kernel launches. As a result, **`N = 8` is typically the practical sweet spot for large-vocabulary models**.

> [!NOTE] Three Easy-to-Miss Accounting Rules
> 1. **Baseline `hidden_states` Cancellation**: In the baseline path, `hidden_states` entering the LM Head must already be saved to compute the weight gradient of `output_layer.weight`. Both paths hold this tensor, so it cancels in the diff and must not be double-counted as ChunkLoss overhead; only the main-stream `.contiguous()` copy ($2sh$) is charged under multi-stream MTP slicing.
> 2. **Scope Across Parallelism Dimensions**: The formulas use local per-rank quantities ($s_{\text{cp}}, V/\text{TP}$) and directly measure per-GPU savings. Along PP, **only the last PP stage benefits** (other stages have no LM Head); within the last stage, every TP and CP rank receives equal savings; DP replicates them.
> 3. **In-Flight Micro-Batch Multiplier**: Under non-overlapping single micro-batch backward, only 1 micro-batch of head tensors resides on the last stage at once. If a pipeline schedule holds multiple unreleased in-flight micro-batches on the last stage, both baseline usage and chunking savings scale linearly with the in-flight count.

---

## 2. Why RL Cannot Simply Copy Pre-Training Chunked CE or Rely Solely on Fused Kernels

### 2.1 Three Structural Differences Between Pre-Training CE and RL Policy Losses

Chunked Cross-Entropy is already standard in pre-training: the model forward skips the LM Head to return `hidden_states`, and `loss_func` computes cross-entropy and triggers backward independently per chunk. RL policy optimization differs in three structural ways that prevent directly reusing that pattern:

1. **Different Consumption Interface**: Pre-training reduces `logits` directly to a scalar cross-entropy loss. RL training (such as [GRPO Algorithm Mechanics and Single-Step Implementation](/post/grpo-algorithm-mechanics)) first passes vocabulary-dimension `logits` through a `logits_processor` to produce compact per-token `log_probs` (shape `[b, s]`) and optional `entropy`, which are then consumed by the policy loss. Simply returning `hidden_states` from the model without refactoring the post-processing boundary causes downstream `logits_processor` code to treat hidden states as vocabulary logits, failing or producing silent corruption.
2. **Large, Rapidly Evolving Policy Loss Family**: In `verl/trainer/ppo/core_algos.py`, the built-in policy loss registry already spans `vanilla` (PPO / GRPO clip), `gspo`, `dppo_tv`, `dppo_kl`, `sapo`, `clip_cov`, `kl_cov`, `geo_mean`, `cispo`, and `bypass_mode` (`ppo_clip` / `reinforce` combinations), plus `kl_penalty` and `entropy_loss`. Hand-writing a custom chunked gradient formula per loss is unsustainable.
3. **Cross-Token and Cross-Sequence Global Statistics Break Decomposability**: Pre-training cross-entropy is naturally token-additive, $L = \sum_t w_t \cdot \mathrm{ce}_t$, so each chunk can form a local scalar $\sum_{t \in \text{chunk}} w_t \cdot \mathrm{ce}_t$ and run backward immediately. Modern RL losses routinely depend on sequence-wide or batch-wide statistics, for example:
   - **GSPO (Group Sequence Policy Optimization)**: `verl`'s `compute_policy_loss_gspo` first computes the sequence-mean log-ratio $\bar{\delta}_i = \frac{1}{|y_i|}\sum_t (\log \pi_\theta - \log \pi_{\text{old}})$ over the full response, then constructs per-token sequence importance ratios via a straight-through estimator. No single chunk can compute $\bar{\delta}_i$ before seeing the entire response.
   - **Bypass Mode Off-Policy Correction**: `verl`'s `compute_policy_loss_bypass_mode` computes sequence-level importance sampling weights, batch-wide normalization factors (`rollout_is_batch_normalize`), rejection sampling masks, and token veto masks under `torch.no_grad()` using current `log_probs` and inference `rollout_log_probs` before dispatching to the underlying loss.
   - **Covariance and Quantile-Filtered Losses (e.g., `clip_cov` / `kl_cov`)**: These require gathering the full sequence or batch `log_probs` distribution to decide which tokens participate in gradient updates.

### 2.2 Positioning and Trade-Offs of Four Memory Optimization Approaches

The open-source ecosystem uses four main approaches to tackle the LM Head memory bottleneck. The table below compares their roles and trade-offs on the `verl + Megatron-Core` stack:

| Approach | Representative Implementation | Eliminates Full Logits | Eliminates FP32 Saved | Extra Head Compute | Ecosystem & Operator Constraints |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Chunked entropy only | `verl` `vocab_parallel_entropy_with_chunking` | No | Mitigates entropy intermediates only | Negligible | Full `logits` still materialized; cannot eliminate CE saved tensor or multi-stream view retention |
| Fused linear cross-entropy | `verl` `use_fused_kernels` (Triton / TileLang / Liger, inspired by Cut Cross-Entropy) | Yes | Yes | Impl-dependent (typically none or very low) | Tightly coupled to supported head variants; hard to compose with custom `logits_processor` hooks (e.g. `verl` forbids combining with `calculate_sum_pi_squared`); high porting cost for new hardware or multi-stream heads |
| **RL ChunkLoss Level 1** | Chunked forward (intact autograd graph) | Yes | No | None (saves 75% on multi-stream MTP) | Pure PyTorch / Megatron primitives, hardware-agnostic, forward matches baseline bitwise; strong savings on `forward_only` and multi-stream paths |
| **RL ChunkLoss Level 2** | Leaf-gradient coefficient extraction + per-chunk early backward | Yes | Yes | 1 extra LM Head forward | Pure PyTorch / Megatron primitives, **zero intrusion on any differentiable RL loss**; requires `dropout = 0`, trades away bitwise identity with baseline |

When hardware and model architecture fall squarely inside the `use_fused_kernels` support matrix and no custom `logits_processor` hooks are needed, fused kernels should be the first choice. Once custom logits processing (sampling masks, Top-K distillation, multi-stream MTP slicing) or heterogeneous accelerators enter the picture, RL ChunkLoss offers a far more general system-level solution.

---

## 3. Core Architecture: Two-Level Chunking and Leaf-Gradient Coefficient Extraction

Inspecting `ppo_loss` in `verl/workers/utils/losses.py` and the entirety of `core_algos.py` reveals a clean structural invariant:

> [!IMPORTANT] The Sole Precondition for a Loss-Agnostic Design
> Every RL policy loss (including PPO/GRPO, GSPO, DPPO, Bypass Mode, KL penalties, and entropy regularization) has the form $L = f(\boldsymbol{\ell}[, \boldsymbol{e}])$, where **the only tensors requiring gradients are the per-token $\boldsymbol{\ell} = \log p$ (and entropy $\boldsymbol{e}$ when `entropy_coeff > 0`)**. All other inputs (`old_log_probs`, `advantages`, `response_mask`, `rollout_is_weights`, `ref_log_prob`) are already detached in the computation graph.

Because of this invariant, encapsulating chunking and early backward inside the `hidden_states` -> `log_probs` / `entropy` boundary requires **zero lines changed in policy loss functions and zero lines changed in the Megatron pipeline scheduler**.

### 3.1 Level 1: Chunked Forward

When `chunk_seq_num > 1` and early backward is disabled (or during `forward_only=True` inference-style passes), the driver executes Level 1:

1. In the `post_process` block of the last PP stage, the model skips the monolithic LM Head and returns `hidden_states` directly (gathering across Sequence Parallel first if enabled; slicing the main stream and calling `.contiguous()` if multi-stream MTP is present).
2. The driver slices `hidden_states` and all sequence-aligned tensors in `logits_processor_args` (such as `label`, `temperature`, and any per-token masks or Top-K indices) along the packed sequence axis into $N$ chunks via `torch.chunk` (which naturally handles sequence lengths not divisible by $N$).
3. Looping over $k = 1 \dots N$, it invokes `output_layer` and the original `_lm_head_logits_processor` chunk by chunk, collecting `log_probs_k` (and optional `entropy_k` or auxiliary fields).
4. It concatenates the chunks via `torch.cat` in packed space, then calls the original `postprocess_packed_seqs` / `postprocess_thd_engine` to unpack back to `[b, s]` for downstream `ppo_loss`.

Because LM Head GEMM, vocab-parallel `log_softmax` (TP `all_reduce` for max and sum-exp), entropy computation, and temperature scaling are all **token-independent operations**, sequence-dimension chunking is completely orthogonal to them. After fixing the `Float16Module` dtype boundary described in §5.1, Level 1 forward outputs are bitwise identical to the baseline under deterministic ops while keeping the full autograd graph intact.

### 3.2 Level 2: Mathematical Basis for Early Backward — Chain-Rule Decoupling

Level 1 still leaves the training-mode FP32 `exp_logits` and `_VocabParallelEntropy` saved tensors resident until backward. To compute a chunk, immediately run backward, and free all of its saved tensors, we need to resolve the obstacle from §2.1: policy losses contain cross-token statistics, so a single chunk cannot form a self-contained local loss.

By the multivariable chain rule, no matter how many cross-sequence reductions, conditional clips, or batch normalizations live inside $L = f(\boldsymbol{\ell}, \boldsymbol{e})$, its gradients with respect to hidden states $H \in \mathbb{R}^{s_{\text{cp}} \times h}$ and LM Head weight $W$ decompose strictly linearly across tokens:

$$
\frac{\partial L}{\partial H}
= \sum_{t=1}^{s_{\text{cp}}} c_t^{\ell}\,\frac{\partial \ell_t}{\partial H}
+ \sum_{t=1}^{s_{\text{cp}}} c_t^{e}\,\frac{\partial e_t}{\partial H},
\qquad
\frac{\partial L}{\partial W}
= \sum_{t=1}^{s_{\text{cp}}} c_t^{\ell}\,\frac{\partial \ell_t}{\partial W}
+ \sum_{t=1}^{s_{\text{cp}}} c_t^{e}\,\frac{\partial e_t}{\partial W}
$$

where the per-token gradient coefficients are defined as:

$$
c_t^{\ell} := \frac{\partial L}{\partial \ell_t},
\qquad
c_t^{e} := \frac{\partial L}{\partial e_t}
$$

This decomposition gives two key properties:

1. **Coefficients decouple from the upstream graph**: $c_t^{\ell}$ and $c_t^{e}$ are purely numerical tensors determined solely by the *values* of the full-sequence $(\boldsymbol{\ell}, \boldsymbol{e})$ and the code path of $f$; they do not depend on whether the LM Head and decoder autograd graph are attached behind $\boldsymbol{\ell}$.
2. **A local synthetic scalar reproduces exact full-graph backward**: Once the frozen constant vectors $(c^{\ell}, c^{e})$ are known, forming the synthetic scalar $s_k = \alpha \sum_{t \in \text{chunk } k} (c_t^{\ell}\,\hat{\ell}_t + c_t^{e}\,\hat{e}_t)$ for chunk $k$ and immediately calling `s_k.backward()` causes autograd to accumulate that chunk's exact partial-derivative contributions into $H_k$ and $W$.

Seen this way, pre-training Chunked CE—counting global valid tokens first and running weighted cross-entropy backward per chunk—is simply the special case where $c_t = -w_t / N_{\text{valid}}$. Leaf-gradient coefficient extraction generalizes that mechanism to arbitrary differentiable RL policy losses.

### 3.3 Pass A and Pass B: Splitting One Monolithic Graph into Three Segments

Level 2 breaks the monolithic `Decoder -> LM Head -> LogP -> Policy Loss` graph into three decoupled stages linked only by tiny coefficient tensors `coeff` and a `GradAccumulator`:

![RL ChunkLoss Level 2: leaf-gradient coefficient extraction and early backward dataflow](./assets/rl-chunkloss-two-pass-architecture.svg)

#### Pass A: No-Grad Full-Sequence Values + Artificial Leaf Gradient Extraction

1. **No-grad chunked forward**: Inside `torch.no_grad()`, run `output_layer` and the original `_lm_head_logits_processor` chunk by chunk. Because no autograd graph is constructed, each chunk's BF16 `logits` and FP32 scratch buffers are freed as soon as the chunk finishes. Memory only retains the packed-and-unpacked full-sequence `log_probs` (plus optional `entropy` and monitoring metrics)—typically hundreds of KB to a few MB.
2. **Full-sequence leaf wrapping**: On the unpacked `[b, s]` tensor `log_probs`, call `.detach().requires_grad_(True)` to create an **artificial leaf node with no upstream graph**. Only wrap `entropy` as a leaf when differentiable entropy gradients may be consumed (`entropy_coeff != 0`); monitoring-only entropy stays detached.
3. **Unmodified policy loss + cheap backward**: Call the unmodified `ppo_loss(leaf_output, data)`. Every cross-token statistic (GSPO sequence means, Bypass batch normalization, rejection masks, `torch.maximum` / `clamp` branches) runs on exact full-sequence values, and logged `metrics` match baseline point for point. Calling `policy_loss.backward()` backpropagates solely through the lightweight policy loss ops and halts immediately at `leaf_logp` (no GEMMs, no vocabulary tensors), yielding the exact coefficient tensor $c^{\ell} = \texttt{leaf\_logp.grad}$ at negligible cost.
4. **Retain and repack**: Pass A keeps only three small artifacts—the coefficient tensor `coeff` (mapped back into local packed CP layout via the exact same-parameter `repack_fn`), the detached scalar `policy_loss.detach()`, and the `metrics` dict. Pass A's lightweight graph is destroyed as soon as `backward()` returns.

> [!TIP] Empty-Mask Short-Circuit Edge Case (`zero_loss`)
> When `bypass_mode` rejection sampling filters out every valid token in a micro-batch, some policy loss implementations take a short-circuit branch (returning `log_prob.sum() * 0.0` or a non-differentiable constant `0.0`). In that case `policy_loss.requires_grad` may be `False` or `leaf_logp.grad` may be `None`. The driver should check `policy_loss.requires_grad` before calling backward, and when `.grad is None`, treat `coeff` as all zeros (or skip Pass B outright and construct the Bridge with zero gradients) to preserve exact baseline semantics.

#### Pass B: Local Leaf Recompute per Chunk + Immediate Backward and Release

Because Pass A ran under `no_grad`, Pass B recomputes the lightweight `hidden_chunk -> output_layer -> logp (+ entropy)` subgraph with gradients enabled for each chunk $k$:

1. **Create a local hidden-state leaf**: Each slice returned by `torch.chunk(ctx.hidden_states, N, dim=0)` is still attached to the main decoder graph, so we must do:
   ```python
   hidden_leaf = hidden_chunk.detach().requires_grad_(True)
   ```
   Both calls are essential: omitting `detach()` would send local `backward()` straight through the entire decoder graph, defeating early backward and triggering double-backward errors; omitting `requires_grad_(True)` leaves `hidden_leaf.grad` as `None`, losing the hidden-state gradients.
2. **Skip monitoring-only branches**: Pass B invokes only the minimal differentiable subgraph `logp_entropy_fn` (recomputing `log_probs`, and differentiable `entropy` only when `coeff_entropy` is non-`None`), skipping `no_grad` monitoring stats computed in Pass A (such as monitoring entropy under `bypass_mode` with `entropy_coeff=0`, or Top-K sampling diagnostics).
3. **Form the scaled synthetic scalar and run backward immediately**: Compute $s_k = \alpha \cdot \sum_{t \in \text{chunk } k} (c_t^{\ell}\,\hat{\ell}_t + c_t^{e}\,\hat{e}_t)$ and call `s_k.backward()` immediately. Backward terminates at exactly two leaves:
   - **Leaf 1 (`output_layer.weight`)**: The LM Head weight is a model parameter leaf, so its gradient scaled by $\alpha$ accumulates directly into `.grad` (or Megatron `main_grad`) without passing through the pipeline scheduler.
   - **Leaf 2 (`hidden_leaf`)**: The gradient stops at the detached `hidden_leaf.grad`, is divided by $\alpha$, and is copied into `GradAccumulator`. At the end of the loop iteration, the chunk's BF16 `logits` and FP32 `exp_logits` / `softmax` buffers go out of scope and are freed immediately.

> [!NOTE] Why a Two-Pass Design Instead of Hand-Written Single-Pass Formulas per Loss?
> Avoiding Pass A's extra LM Head forward would require splitting every policy loss into explicit cross-token numeric statistics and local differentiable gradient terms. Aside from the ongoing maintenance burden and derivative-bug risk whenever a new RL algorithm is added, non-causal statistics such as quantiles or sequence-mean ratios cannot produce an exact per-chunk scalar in a single streaming pass. The LM Head is just a single vocabulary projection GEMM; one extra forward typically adds only low-single-digit percent to end-to-end step time (and under multi-stream MTP, slicing to the main stream makes Level 2's 1 stream x 2 passes use *half* the head FLOPs of the baseline's 4 streams x 1 pass). Trading a small amount of compute for zero-change compatibility across all policy losses and exact gradients is a strong systems trade-off.

### 3.4 GradAccumulator, Bridge, and the Megatron Schedule Scaling Loop

In Megatron-Core distributed training, backward passes are driven centrally by `megatron/core/pipeline_parallel/schedules.py` rather than user training scripts. The pipeline scheduler recognizes a single contract: `loss_func` returns a scalar loss attached to the model graph; `forward_step_calc_loss` applies normalization scaling; and `backward_step` applies `config.grad_scale_func`, then runs decoder backward, gradient reduction hooks, and inter-stage P2P gradient transfers.

Because Pass B runs the LM Head backward outside the main graph, there is a break between `hidden_states` and the policy loss. Two lightweight components reconnect gradients cleanly into the scheduler:

1. **`GradAccumulator` (Pre-Allocated FP32 Gradient Buffer)**: Before entering the Pass B loop, allocate an FP32 buffer matching `hidden_states.shape` ($4sh$ bytes). After each chunk's backward finishes, copy `hidden_leaf.grad / alpha` in place into the corresponding slice and release the local gradient. Compared with appending $N$ chunks to a Python list and calling `torch.cat`, pre-allocation avoids a $2\times$ concatenation spike and preserves FP32 accumulation accuracy before `result()` casts back to `hidden_states.dtype`.
2. **`_DecoderOutputGradientBackProp` (Autograd Bridge)**: A minimal `torch.autograd.Function`:
   - **Forward**: Takes `(hidden_states, accumulated_grad, total_loss.detach())`, saves `accumulated_grad`, and returns `total_loss.detach()` unchanged. Because the inputs include the original non-detached `hidden_states`, the returned scalar re-attaches to the decoder graph. **`total_loss` must be explicitly detached**; otherwise the Bridge attaches to Pass A's already-freed graph and the scheduler immediately throws `Trying to backward through the graph a second time`.
   - **Backward**: When the Megatron scheduler scales the returned scalar and calls `backward()`, the Bridge's `backward(ctx, grad_output)` receives `grad_output` carrying the scheduler's complete scaling factor and returns `accumulated_grad * grad_output` as the gradient for the original `hidden_states`, driving standard backward through the decoder and upstream PP stages from a single point.

#### Exact Scale Alignment with Megatron-Core and verl

Why does Pass B multiply by $\alpha$, divide by $\alpha$ before writing to `GradAccumulator`, and then multiply by `grad_output` inside the Bridge backward? Because the two parameter groups follow different gradient paths:

- **LM Head weights** receive gradients only in Pass B and never traverse the scheduler's `backward_step`, so Pass B must apply $\alpha$ once.
- **Decoder parameters** receive gradients via the Bridge through the scheduler's `backward_step`, which always multiplies by `grad_output`; dividing by $\alpha$ before storing into `GradAccumulator` prevents double scaling.

As long as $\alpha$ equals the exact in-graph scalar factor Megatron's scheduler applies between `loss_func` returning and `backward()`, both parameter groups align term for term:

$$
\alpha =
\begin{cases}
\mathrm{grad\_scale\_func}\!\left(\dfrac{\mathrm{cp\_size}}{\mathrm{num\_microbatches}}\right), & \text{2-tuple path (}\texttt{calculate\_per\_token\_loss=False}\text{)} \\[10pt]
\mathrm{grad\_scale\_func}(1.0), & \text{3-tuple path (}\texttt{calculate\_per\_token\_loss=True}\text{)}
\end{cases}
$$

- **Megatron-Core 2-tuple path (`calculate_per_token_loss=False`)**: In `forward_step_calc_loss` and `backward_step` of `megatron/core/pipeline_parallel/schedules.py`, the scheduler applies `output_tensor *= cp_size; output_tensor /= num_microbatches`, followed by `config.grad_scale_func` (identity for BF16, dynamic `optimizer.scale_loss` for FP16). `verl`'s `postprocess_micro_batch_func` premultiplies the globally normalized `loss` by `num_microbatches` before returning to the scheduler. As long as Pass A differentiates this premultiplied `scaled_loss` (not the bare `loss`), `coeff` automatically incorporates `num_microbatches`, canceling cleanly with $\alpha$ above. If a customized Megatron scheduler folds `dp_cp` averaging into `schedules.py` (dividing by `num_microbatches * dp_cp_size / cp_size`), adjust $\alpha$ accordingly to $\mathrm{grad\_scale\_func}(\mathrm{cp\_size} / (\mathrm{num\_microbatches} \cdot \mathrm{dp\_cp\_size}))$.
- **Megatron-Core 3-tuple path (`calculate_per_token_loss=True`, automatically enabled by `verl` when `CP > 1`)**: `forward_step_calc_loss` skips dividing `output_tensor`; all parameter gradients (LM Head and decoder alike) are divided by the global `total_num_tokens` during `finalize_model_grads`. Here the scheduler applies only `grad_scale_func`, and Pass A differentiates `verl`'s first returned tuple item `local_sum = loss * routed_num_tokens / dp_size`, embedding all global normalization factors directly into `coeff`.

---

## 4. Reference Implementation on verl and Megatron-Core

Below is a modular reference implementation adhering strictly to open-source `verl` and `Megatron-Core` contracts. It splits into three focused modules without touching `verl/trainer/ppo/core_algos.py` or `megatron/core/pipeline_parallel/schedules.py`.

### 4.1 Gradient Accumulation Buffer and Autograd Bridge

```python title="chunked_bridge.py"
import torch


class GradAccumulator:
    """Pre-allocated FP32 buffer for collecting per-chunk hidden gradients."""

    def __init__(self, reference: torch.Tensor, seq_dim: int = 0) -> None:
        self._target_dtype = reference.dtype
        self._seq_dim = seq_dim
        self._buffer = torch.zeros_like(reference, dtype=torch.float32)
        self._offset = 0

    @torch.no_grad()
    def add(self, chunk_grad: torch.Tensor) -> None:
        chunk_len = chunk_grad.shape[self._seq_dim]
        slices = [slice(None)] * self._buffer.ndim
        slices[self._seq_dim] = slice(self._offset, self._offset + chunk_len)
        self._buffer[tuple(slices)].copy_(chunk_grad.float())
        self._offset += chunk_len

    def result(self) -> torch.Tensor:
        if self._offset != self._buffer.shape[self._seq_dim]:
            raise RuntimeError(
                f"Incomplete chunk gradient accumulation: got {self._offset}, "
                f"expected {self._buffer.shape[self._seq_dim]}"
            )
        return self._buffer.to(self._target_dtype)


class _DecoderOutputGradientBackProp(torch.autograd.Function):
    """Inject pre-computed hidden gradients into Megatron's pipeline backward."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        accumulated_grad: torch.Tensor,
        total_loss: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(accumulated_grad)
        return total_loss.detach()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (accumulated_grad,) = ctx.saved_tensors
        return accumulated_grad * grad_output, None, None


def build_chunked_loss_bridge(
    hidden_states: torch.Tensor,
    accumulated_grad: torch.Tensor,
    total_loss: torch.Tensor,
) -> torch.Tensor:
    # Detach total_loss so the bridge node never attaches to Pass A's freed graph.
    return _DecoderOutputGradientBackProp.apply(
        hidden_states, accumulated_grad, total_loss.detach()
    )
```

### 4.2 Level 1 and Level 2 Core Drivers

The drivers remain stateless, accepting decoupled pack/unpack closures and LM Head callbacks via `ChunkedRLContext` so unit tests can inject identity closures directly. The code explicitly handles both `Float16Module` dtype restoration and empty-mask `zero_loss` edge cases.

```python title="chunked_rl_head.py"
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from chunked_bridge import GradAccumulator, build_chunked_loss_bridge


@dataclass
class ChunkedRLContext:
    """Contract between Megatron GPTModel hidden output and verl policy loss."""

    hidden_states: torch.Tensor          # [s_cp, 1, h] main-stream, SP-gathered
    output_layer: nn.Module              # Megatron ColumnParallelLinear (LM Head)
    output_weight: torch.Tensor | None   # Shared embedding weight if tied
    params_dtype: torch.dtype            # Model parameter dtype (e.g. torch.bfloat16)
    lm_head_in_fp32: bool                # True only when FP32 LM Head is explicitly enabled
    logits_processor: Callable           # Full verl _lm_head_logits_processor (L1 & Pass A)
    logp_entropy_fn: Callable            # Minimal differentiable subgraph for Pass B
    logits_processor_args: dict[str, Any]
    unpack_fn: Callable                  # packed [1, s_cp] -> full [b, s] (with CP all_gather)
    repack_fn: Callable                  # full [b, s] -> packed [1, s_cp] (same-param CP slice)
    num_chunks: int
    cp_size: int
    calculate_per_token_loss: bool
    grad_scale_func: Callable | None     # Megatron config.grad_scale_func


def _slice_processor_args(args: dict[str, Any], num_chunks: int, seq_dim: int = 1) -> list[dict[str, Any]]:
    """Slice every packed sequence tensor in logits_processor_args along seq_dim."""
    chunked_maps = [{} for _ in range(num_chunks)]
    for key, val in args.items():
        if isinstance(val, torch.Tensor) and val.ndim >= 2:
            parts = torch.chunk(val, num_chunks, dim=seq_dim)
            for idx, part in enumerate(parts):
                chunked_maps[idx][key] = part
        else:
            for idx in range(num_chunks):
                chunked_maps[idx][key] = val
    return chunked_maps


def _run_lm_head_chunk(ctx: ChunkedRLContext, hidden_chunk: torch.Tensor) -> torch.Tensor:
    """Run LM Head on one chunk while preserving Float16Module's exact dtype boundary."""
    # Step 1: restore params_dtype before ColumnParallelLinear (undo Float16Module post_convert)
    if not ctx.lm_head_in_fp32 and hidden_chunk.dtype != ctx.params_dtype:
        head_input = hidden_chunk.to(ctx.params_dtype)
    else:
        head_input = hidden_chunk

    # Note: hidden_states was gathered across SP before chunking, so ensure
    # output_layer runs without triggering a second SP all-gather.
    prev_sp = getattr(ctx.output_layer, "sequence_parallel", False)
    if prev_sp:
        ctx.output_layer.sequence_parallel = False
    try:
        logits_sbh, _ = ctx.output_layer(head_input, weight=ctx.output_weight)
    finally:
        if prev_sp:
            ctx.output_layer.sequence_parallel = True

    # Step 2: reconstruct Float16Module's FP32 output boundary for VocabParallelCrossEntropy
    # Convert [s_chunk, 1, V/tp] -> [1, s_chunk, V/tp] in FP32 to match verl THD layout
    return logits_sbh.transpose(0, 1).contiguous().float()


def _resolve_early_backward_scale(
    ctx: ChunkedRLContext,
    num_microbatches: int,
    device: torch.device,
) -> torch.Tensor:
    """Match the exact in-graph scalar factor Megatron schedules.py applies before backward."""
    base = 1.0 if ctx.calculate_per_token_loss else (ctx.cp_size / float(num_microbatches))
    scale = torch.tensor(base, dtype=torch.float32, device=device)
    if ctx.grad_scale_func is not None:
        scale = ctx.grad_scale_func(scale)
    return scale


def run_chunked_forward(ctx: ChunkedRLContext) -> dict[str, torch.Tensor]:
    """Level 1: chunked forward with intact autograd graph (used in L1 & forward_only)."""
    hidden_chunks = torch.chunk(ctx.hidden_states, ctx.num_chunks, dim=0)
    arg_chunks = _slice_processor_args(ctx.logits_processor_args, len(hidden_chunks), seq_dim=1)

    collected: dict[str, list[torch.Tensor]] = {}
    for h_chunk, kwargs_chunk in zip(hidden_chunks, arg_chunks):
        logits_chunk = _run_lm_head_chunk(ctx, h_chunk)
        out_chunk = ctx.logits_processor(logits_chunk, **kwargs_chunk)
        for key, tensor in out_chunk.items():
            collected.setdefault(key, []).append(tensor)

    return {
        key: ctx.unpack_fn(torch.cat(parts, dim=1))
        for key, parts in collected.items()
    }


def run_chunked_training(
    ctx: ChunkedRLContext,
    schedule_loss_fn: Callable[[dict[str, torch.Tensor]], tuple[torch.Tensor, Any]],
    num_microbatches: int,
) -> tuple[torch.Tensor, Any]:
    """Level 2: Pass A leaf coefficient extraction + Pass B per-chunk early backward.

    `schedule_loss_fn` wraps verl's postprocess/ppo_loss and returns the exact
    `(loss_for_schedule, extra_payload)` tuple expected by Megatron schedules.py.
    """
    # --- Pass A: no_grad chunked forward to materialize full-seq logp (few MB) ---
    with torch.no_grad():
        unpacked = run_chunked_forward(ctx)

    # Build artificial leaves on full-sequence tensors (no upstream LM Head graph)
    leaf_output: dict[str, torch.Tensor] = {}
    need_entropy_grad = False
    for key, val in unpacked.items():
        if key == "log_probs":
            leaf_output[key] = val.detach().requires_grad_(True)
        elif key == "entropy":
            # Only require grad if policy loss actually differentiates through entropy;
            # attaching requires_grad on a small [b, s] tensor is cheap and safe:
            # if entropy_coeff == 0, leaf_output["entropy"].grad remains None.
            leaf_output[key] = val.detach().requires_grad_(True)
            need_entropy_grad = True
        else:
            leaf_output[key] = val.detach()

    # Run unmodified verl policy loss on the full-sequence artificial leaf
    loss_for_schedule, extra_payload = schedule_loss_fn(leaf_output)

    if loss_for_schedule.requires_grad:
        loss_for_schedule.backward()

    coeff_logp_full = leaf_output["log_probs"].grad
    coeff_ent_full = leaf_output["entropy"].grad if need_entropy_grad else None

    # Empty-mask / zero-loss fast path: avoid redundant Pass B work
    if coeff_logp_full is None and coeff_ent_full is None:
        zero_grad = torch.zeros_like(ctx.hidden_states)
        bridged = build_chunked_loss_bridge(ctx.hidden_states, zero_grad, loss_for_schedule)
        return bridged, extra_payload

    # Repack full [b, s] coefficients into local packed CP layout using the SAME function
    coeff_logp_packed = (
        ctx.repack_fn(coeff_logp_full) if coeff_logp_full is not None else None
    )
    coeff_ent_packed = (
        ctx.repack_fn(coeff_ent_full) if coeff_ent_full is not None else None
    )

    # --- Pass B: per-chunk recompute + immediate backward + immediate free ---
    hidden_chunks = torch.chunk(ctx.hidden_states, ctx.num_chunks, dim=0)
    n_actual = len(hidden_chunks)
    arg_chunks = _slice_processor_args(ctx.logits_processor_args, n_actual, seq_dim=1)
    cl_chunks = (
        torch.chunk(coeff_logp_packed, n_actual, dim=1)
        if coeff_logp_packed is not None
        else [None] * n_actual
    )
    ce_chunks = (
        torch.chunk(coeff_ent_packed, n_actual, dim=1)
        if coeff_ent_packed is not None
        else [None] * n_actual
    )

    alpha = _resolve_early_backward_scale(ctx, num_microbatches, ctx.hidden_states.device)
    grad_acc = GradAccumulator(ctx.hidden_states, seq_dim=0)
    compute_ent_in_pass_b = coeff_ent_packed is not None

    for h_chunk, kwargs_chunk, cl_c, ce_c in zip(hidden_chunks, arg_chunks, cl_chunks, ce_chunks):
        h_leaf = h_chunk.detach().requires_grad_(True)
        logits_chunk = _run_lm_head_chunk(ctx, h_leaf)
        logp_c, ent_c = ctx.logp_entropy_fn(
            logits_chunk, compute_entropy=compute_ent_in_pass_b, **kwargs_chunk
        )

        chunk_scalar = logits_chunk.new_zeros((), dtype=torch.float32)
        if cl_c is not None:
            chunk_scalar = chunk_scalar + (cl_c.float() * logp_c.float()).sum()
        if ce_c is not None and ent_c is not None:
            chunk_scalar = chunk_scalar + (ce_c.float() * ent_c.float()).sum()

        if chunk_scalar.requires_grad:
            (chunk_scalar * alpha).backward()
            # Divide back by alpha: Megatron schedule will multiply grad_output (= alpha) at Bridge
            grad_acc.add(h_leaf.grad / alpha)
        else:
            grad_acc.add(torch.zeros_like(h_leaf))
        del logits_chunk, logp_c, ent_c, chunk_scalar, h_leaf

    bridged_loss = build_chunked_loss_bridge(
        ctx.hidden_states, grad_acc.result(), loss_for_schedule
    )
    return bridged_loss, extra_payload
```

### 4.3 Integrating with the verl Engine and Megatron-Core GPTModel

In Megatron-Core 0.18+, `GPTModel.forward` natively exposes an `output_processor` hook that intercepts `hidden_states` before `self.output_layer`. On earlier versions, a lightweight wrapper in `post_process` returns `hidden_states` instead. Only two thin adapters are needed on the `verl` side:

1. **`gptmodel_forward_model_engine` (`verl/workers/engine/megatron/models/model_forward.py`)**: When `chunk_seq_num > 1` on the last PP stage for a non-`value_model`, intercept `hidden_states` and build `ChunkedRLContext`. Under Level 2 (`not forward_only and chunk_loss_early_backward`), pass `ctx` straight through to `postprocess_micro_batch_func`; otherwise execute `run_chunked_forward(ctx)` (Level 1) immediately and return the standard `dict`.
2. **`postprocess_micro_batch_func` (`verl/workers/engine/megatron/transformer_impl.py`)**: Rename the original body to `_postprocess_micro_batch_impl` and add a thin dispatch wrapper keyed on `isinstance(output, ChunkedRLContext)`.

```python title="verl_megatron_integration.py"
import torch
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

from chunked_rl_head import (
    ChunkedRLContext,
    run_chunked_training,
)


def hidden_passthrough_processor(*, hidden_states: torch.Tensor, config, **kwargs) -> torch.Tensor:
    """Megatron-Core 0.18+ native output_processor hook to skip monolithic LM Head."""
    if config.sequence_parallel:
        # IMPORTANT: pass tensor_parallel_output_grad=False because ColumnParallelLinear
        # inside _run_lm_head_chunk already all-reduces dHidden across TP ranks!
        hidden_states = gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=False
        )
    return hidden_states


def postprocess_micro_batch_with_chunkloss(
    engine,
    output,
    data,
    forward_only: bool,
    loss_function,
    local_cp_size: int | None = None,
):
    """Thin dispatcher around verl's MegatronEngineWithLMHead.postprocess_micro_batch_func."""
    if not isinstance(output, ChunkedRLContext):
        # Baseline (N=1), Level 1, or forward_only: unmodified verl path
        return engine._postprocess_micro_batch_impl(
            output, data, forward_only=forward_only, loss_function=loss_function, local_cp_size=local_cp_size
        )

    # Level 2: wrap unmodified _postprocess_micro_batch_impl so Pass A runs exact verl scaling
    def _schedule_loss_wrapper(leaf_model_output: dict[str, torch.Tensor]):
        res = engine._postprocess_micro_batch_impl(
            leaf_model_output,
            data,
            forward_only=False,
            loss_function=loss_function,
            local_cp_size=local_cp_size,
        )
        # Preserve both 2-tuple (scaled_loss, stats) and 3-tuple (local_sum, num_tokens, stats)
        if len(res) == 3:
            local_sum, local_num_tokens, stats = res
            return local_sum, (local_num_tokens, stats)
        scaled_loss, stats = res
        return scaled_loss, (stats,)

    bridged_loss, rest = run_chunked_training(
        ctx=output,
        schedule_loss_fn=_schedule_loss_wrapper,
        num_microbatches=data["num_micro_batch"],
    )
    return (bridged_loss, *rest)
```

---

## 5. Key Engineering Boundaries and Distributed Parallelism

When deploying RL ChunkLoss to large distributed clusters, the following three boundaries are the easiest to miss during single-node testing.

![Two core engineering boundaries: Float16Module precision contract and Context Parallel layout mapping](./assets/rl-chunkloss-float16-cp-boundaries.svg)

### 5.1 The Subtlest Precision Trap: `Float16Module`'s Implicit Dtype Boundary

In Megatron-Core mixed-precision training, the model is always wrapped by `Float16Module` (`megatron/core/transformer/module.py`). Its `forward` casts inputs from FP32 to BF16/FP16 on the first PP stage and casts model outputs via `float16_to_fp32(outputs)` to FP32 on the last PP stage so downstream cross-entropy stays numerically stable in FP32.

On the standard path (`chunk_seq_num = 1`), this boundary is completely consistent:

1. Inside `GPTModel`, `output_layer` runs in BF16 (BF16 hidden states x BF16 weights -> BF16 `logits`).
2. `Float16Module.forward` losslessly upcasts the returned `logits` from BF16 to FP32.
3. `verl`'s `vocab_parallel_log_probs_from_logits` computes `log_probs` in FP32.

With ChunkLoss enabled, the model returns `hidden_states` *before* the LM Head, moving the LM Head outside `Float16Module`. `Float16Module` does not distinguish `logits` from `hidden_states`, so it casts `hidden_states` to FP32. Feeding those FP32 `hidden_states` directly into a BF16 `ColumnParallelLinear` causes one of two outcomes:

- **Standard CUDA `F.linear`**: Immediately raises `RuntimeError: expected scalar type Float but found BFloat16`.
- **Custom or heterogeneous GEMM ops that accept mixed-dtype inputs**: No exception is raised and the graph structure stays unchanged, but the LM Head GEMM is silently promoted to FP32. Training `log_probs` then develop systematic rounding drift relative to BF16 inference engines (vLLM / SGLang), showing up as an anomalous drop in train-inference Pearson correlation and smooth $(1-p)$-modulated perturbations on every token.

**Symmetric Fix (both steps are required)**:

1. **Restore `params_dtype` before the head**: Unless FP32 LM Head is explicitly enabled, cast `hidden_chunk` back to `params_dtype` before `output_layer` (FP32 -> BF16 is a lossless round-trip of `float16_to_fp32`).
2. **Reconstruct the FP32 boundary after the head**: Call `.float()` explicitly on the BF16 `logits_chunk` returned by `output_layer` before passing it into `vocab_parallel_cross_entropy`.

> [!WARNING] Unit Test Blind Spot
> If a unit test constructs BF16 `hidden_states` directly and passes them to the driver—bypassing the outer `Float16Module` wrapper—it will never trigger this boundary. Always wrap the model in a real `Float16Module` when verifying bitwise alignment between Level 1 and baseline.

### 5.2 Orthogonal Coordination with Context Parallel (CP) and Sequence Parallel (SP)

#### Zero Added Communication Between CP and Chunking

Inspecting `preprocess_packed_seqs` / `postprocess_packed_seqs` in `verl/workers/engine/megatron/models/util.py` (and the engine variants `preprocess_thd_engine` / `postprocess_thd_engine`) shows that CP and ChunkLoss form two strictly orthogonal sharding levels:

- **Sharding order**: Input sequences are first split across CP into each rank's local packed segment `[1, s_cp]` (supporting both Megatron's load-balanced `zigzag` two-part layout and `contiguous` layout), and then `s_cp` is sliced locally into $N$ chunks per rank.
- **No logit gathering**: In both baseline and ChunkLoss, vocabulary-dimension `logits` are created and consumed locally inside CP space and are **never `all_gather`ed across CP**.
- **Only compact `log_probs` are gathered**: Inside `postprocess_packed_seqs`, the CP group runs `all_gather` only on scalar per-token `log_probs` (`total_tokens * 4 B`, usually a few hundred KB to 1 MB), with remote ranks detached and only the local shard carrying autograd history. Every CP rank redundantly computes the identical `ppo_loss` and `coeff` over `[b, s]`.
- **Repacking rule (never hand-write slices)**: When Level 2 maps full-sequence `coeff [b, s]` back to local packed space, it **must call `preprocess_packed_seqs` / `preprocess_thd_engine` (`repack_fn`) with the exact same arguments as forward**—never hand-rolled index slicing. Reusing the same function automatically handles both `zigzag` and `contiguous` layouts via pure local indexing with **zero added communication**.

#### SP Backward Double-Reduction Trap (`tensor_parallel_output_grad`)

When Megatron-Core's `sequence_parallel=True` is enabled, the final layer's `hidden_states` are sharded along the sequence axis across TP ranks (shape `[s_cp / tp, b, h]`). Before chunking, they must be gathered into `[s_cp, b, h]` via `gather_from_sequence_parallel_region`; otherwise chunking independently on each TP rank scrambles token ordering.

Inner and outer TP gradient communication semantics must match exactly, or decoder gradients will be silently inflated by a factor of $\text{TP}$:

- **Option A (Recommended, used in the code above)**: Call standard `ColumnParallelLinear` per chunk while temporarily setting `output_layer.sequence_parallel = False`. In Megatron-Core's `layers.py`, when `sequence_parallel`, `allreduce_dgrad`, and `disable_grad_reduce` are all `False`, `ColumnParallelLinear.forward` inserts `copy_to_tensor_model_parallel_region`, performing a TP `all_reduce` during each chunk's backward so `h_leaf.grad` is already fully reduced across TP. Therefore the outer `gather_from_sequence_parallel_region` must pass **`tensor_parallel_output_grad=False`** (so its backward performs only a local `split` without `reduce_scatter`).
- **Option B (Merged single outer reduction)**: Run raw `F.linear(h_chunk, W_tp)` on the local vocabulary shard inside each chunk (or temporarily set `disable_grad_reduce=True` to skip `copy_to_tensor_model_parallel_region`), skipping per-chunk TP `all_reduce` so `GradAccumulator` collects each TP rank's local gradient. Then pass **`tensor_parallel_output_grad=True`** to the outer `gather_from_sequence_parallel_region` so its backward fuses TP summation and SP sharding into a single `reduce_scatter`.

`verl/workers/engine/megatron/models/model_forward_fused.py` toggles `tensor_parallel_output_grad` using the exact same principle when interfacing with Liger TP-FLSCE and Triton/TileLang backends.

### 5.3 Compatibility Matrix for Complex RL Features

| RL Feature | Compatibility | Mechanism & Integration Notes |
| :--- | :---: | :--- |
| **Bypass Mode** (`rollout_correction.bypass_mode=True`) | Compatible | Bypass reuses `rollout_log_probs` as `old_log_probs`, skipping actor `compute_log_prob` (one fewer call site, not a conflict), while ref and actor training forwards still benefit; if bypass forces monitoring entropy (`entropy_coeff=0`), Level 2 absorbs it into Pass A `no_grad` and skips recomputation in Pass B, saving an extra full-vocab tensor over baseline |
| **Per-Token Logits Hooks** (sampling masks, Top-K distillation, `sum_pi_squared`) | Compatible | Vocabulary reductions/Top-K are orthogonal to sequence chunking; slicing every 2D/3D tensor in `logits_processor_args` along the same sequence axis keeps TP `all_gather`/`all_reduce` aligned chunk by chunk |
| **Dynamic Batch Size** | Compatible | `num_microbatches` varies per step; Level 2 reads the current step's actual `num_microbatches` dynamically when computing $\alpha$ |
| **MoE Router Replay (R2 / R3)** | Compatible | Routing record/replay operates inside decoder MoE layers and is fully orthogonal to moving the LM Head out |
| **FP16 Dynamic Loss Scale** | Compatible | `_resolve_early_backward_scale` calls `config.grad_scale_func` directly, so Pass B and the scheduler read the exact same dynamic scale on every step |
| **Critic / Value Model** | Force-disabled | `MegatronEngineWithValueHead` outputs scalar values rather than full-vocab `logits`; savings are near zero and there is no `logits_processor` |
| **MTP Training Loss (`mtp_enable_train=True`)** | v1 fallback | Auxiliary streams still need full-stream cross-entropy, conflicting with pre-head main-stream slicing; a future extension can route the main stream through the RL driver and auxiliary streams through pre-training Chunked CE, summing both `GradAccumulator` buffers before the Bridge |
| **1F1B Overlap / `overlap_grad_reduce` / `defer_embedding_wgrad_compute`** | Guarded (Fail-Fast) | Level 2 early backward bypasses the scheduler's unified backward timing; combining it directly with async grad reduction or deferred embedding `wgrad` causes grad-ready ordering errors unless deferred grad-ready registration hooks are explicitly ported |

---

## 6. Engineering Governance, Selection Trade-Offs, and Production OOM Triage

### 6.1 Config-Time Guards: Graceful Fallback vs. Fail-Fast

Do not defer every compatibility check to runtime. Pushing guards into **config injection time (before model initialization)** delivers two benefits: fallback combinations instantiate the untouched baseline model as if the feature were never enabled, and invalid combinations that would silently corrupt gradients fail before wasting hours of cluster compute.

| Trigger Condition | Policy | Rationale |
| :--- | :--- | :--- |
| `chunk_seq_num == 1` (default) | Complete bypass | Zero behavioral change, zero overhead |
| Role is not Actor / Ref (e.g., Critic, Reward Model) | Force to `1` at config time + Warning | Value head is not full-vocabulary; preserves `value_model` semantics |
| `use_fused_kernels=True` | Force to `1` at config time + Warning | Fused kernels already use a separate non-materializing path; mutually exclusive |
| `mtp_enable_train=True` or non-packed (BSHD) path | Force to `1` at config time + Warning | Not yet adapted in v1; fall back for correctness |
| **Level 2 + `dropout > 0`** | **Fail-Fast exception** | Different dropout masks between Pass A and Pass B mismatch coefficients against recomputed values, silently corrupting gradients |
| **Level 2 + `overlap_grad_reduce` / `defer_embedding_wgrad_compute`** | **Fail-Fast exception** | Early backward alters grad-ready timing for `output_layer.weight`, risking missed gradient reductions without ported deferred hooks |

### 6.2 Numerical Alignment Stance and Layered Verification Suite

RL ChunkLoss defines distinct numerical contracts for its two levels:

- **Level 1**: With the `Float16Module` dtype boundary restored and deterministic ops enabled, forward `log_probs` / `entropy` must be **bitwise identical** to baseline (`torch.equal` or minimal FP tolerance), suitable for validation runs sensitive to train-inference consistency.
- **Level 2**: **Mathematical equivalence over bitwise identity**. Because per-chunk early backward alters floating-point reduction ordering for weight and hidden-state gradients, Level 2 guarantees exact chain-rule and scaling equivalence rather than hex-level bit identity.

Before production rollout, verify across four layers:

1. **Gradient unit test wrapped in `Float16Module`**: On a toy model, test cross-token statistics (e.g., GSPO sequence mean), `entropy_coeff > 0`, sequence lengths not divisible by $N$ (e.g., $s=35, N=4$), empty-mask branches, and simulated Megatron `cp_size / num_microbatches` plus dynamic `grad_scale_func`. Verify that both decoder gradients and LM Head weight gradients match baseline via `allclose` (~$10^{-6}$ in FP32, within $10^{-3}$ tolerance in BF16).
2. **CP layout alignment unit test**: With `cp_size >= 2`, test both `zigzag` and `contiguous` layouts to confirm `repack_fn(coeff)` aligns local gradients position for position against baseline.
3. **Small-model multi-step convergence check**: Run 100 steps of GRPO, GSPO, and Bypass on a 3B–7B model, comparing `N=1`, `N=8 (L1)`, and `N=8 (L2)` across `pg_loss` curves, `grad_norm` trajectories, and train-inference Pearson correlation.
4. **Target-scale memory and throughput gate**: Measure peak memory on the last PP stage via `torch.cuda.max_memory_allocated()` (`torch.npu.max_memory_allocated()` on Ascend NPU) against the §1.3 analytical model, and confirm that Level 2 end-to-end step-time regression stays within budget (e.g., $\le 3\%$).

### 6.3 Applicability Boundaries and 3-Step OOM Quick Check

From the memory formulas, ChunkLoss net savings scale with $s_{\text{cp}} \cdot (V/\text{TP})$. When hitting an RL training OOM, run this 3-step check before enabling ChunkLoss:

1. **Check whether the failing rank is on the last PP stage**: Map the failing rank to its PP stage. If OOM occurs on a non-last stage (decoder activations, MoE routing, or attention buffers), that rank has no LM Head and ChunkLoss will have zero effect.
2. **Check the failing phase and allocation stack**: Verify that OOM happens during `update_actor` or `compute_log_prob` / `compute_ref_log_prob`, with peak allocations near `ColumnParallelLinear` (`output_layer`), `vocab_parallel_cross_entropy`, or `_VocabParallelEntropy`. If OOM occurs in the rollout engine (KV cache) or optimizer states, look at inference memory scheduling or optimizer offloading instead.
3. **Enable progressively by need**:
   - If the hardware and model fit `use_fused_kernels` with no custom `logits_processor` hooks, turn on fused linear cross-entropy first;
   - For general Megatron setups with custom `logits_processor` hooks, start with **Level 1 ($N=8$)**—zero extra compute, strict forward alignment, immediately capturing `forward_only` peaks and multi-stream MTP savings;
   - Turn on **Level 2 (`early_backward`)** explicitly only when training-mode FP32 `exp_logits` or differentiable `entropy` saved tensors remain the last-stage bottleneck.

---

## References

1. Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256. — The `verl` system architecture paper detailing the single-controller dataflow and Megatron-Core training backend integration.
2. verl-project. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)**. GitHub. — Open-source implementation reference for `MegatronEngineWithLMHead`, `core_algos.py`, `tensor_parallel.py`, and THD/CP packing utilities (`preprocess_packed_seqs` / `postprocess_packed_seqs`).
3. Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary et al. **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)** & **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. SC 2021 / arXiv:2104.04473. — Open-source implementation reference for `GPTModel`, `Float16Module`, `VocabParallelCrossEntropy`, Sequence Parallel, and `schedules.py` scaling contracts.
4. Erik Wijmans, Brody Huval, Alexander Hertzberg, Vladlen Koltun, Philipp Krähenbühl. **[Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009)**. ICLR 2025 / arXiv:2411.09009. — Quantifies the large-vocabulary cross-entropy memory bottleneck and introduces the fused Cut Cross-Entropy approach used as a comparison baseline here.
5. Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu et al. (Qwen Team). **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — Sequence-level importance ratio algorithm (GSPO), used here as the primary example of non-decomposable cross-token RL statistics.
6. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Background on Multi-Token Prediction (MTP) multi-stream output heads underlying the view-retention and pre-head main-stream slicing analysis.
