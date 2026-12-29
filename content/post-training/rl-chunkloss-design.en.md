---
title: "RL ChunkLoss Design and Implementation: Reducing LM Head Memory in Long-Sequence Post-Training"
subtitle: "Chunked forward, leaf-gradient coefficient extraction with early backward, Float16Module precision limits, and orthogonal CP sharding in verl and Megatron-Core"
keywords: ["ChunkLoss", "verl", "Megatron", "Memory Optimization", "Policy Gradient"]
summary: "In large-vocabulary, long-sequence RL training, LM Head logits and FP32 log-softmax/entropy saved tensors on the last pipeline stage frequently trigger OOM. Built on verl and Megatron-Core, this note presents the math, implementation, and applicability limits of the author's original two-level design: chunked forward (Level 1) and leaf-gradient coefficient extraction with early backward (Level 2)."
sourceUpdated: "2026-12-29"
originalNote: "The two-level RL ChunkLoss scheme and the 'leaf-gradient coefficient extraction' early backward mechanism presented in this article are original designs by the author from engineering work on verl and Megatron-Core. Feedback, reproduction, and citation are welcome with attribution."
---

In RL training with large vocabularies ($128\text{K}$–$256\text{K}$) and long chain-of-thought sequences ($16\text{K}$–$64\text{K}$), the last Pipeline Parallel (PP) stage often hits OOM first during `update_actor`. Memory stack traces usually point away from decoder activations or optimizer states. The actual bottleneck sits in the LM Head and the `log_probs` / `entropy` path at the tail of the model.

A standard forward pass materializes full-vocabulary `logits` for the entire sequence at once. It also keeps FP32 `softmax` and `entropy` intermediates in the autograd graph until backward finishes. **This article presents the author's original two-level RL ChunkLoss design and 'leaf-gradient coefficient extraction' early backward mechanism from engineering work on `verl` and `Megatron-Core`**. Along the sequence axis, it splits the head path into **Level 1 (chunked forward)** and **Level 2 (leaf-gradient coefficient extraction with early backward)**. It changes zero lines in any RL policy loss or Megatron scheduler. On the last stage, it cuts vocabulary-dimension memory residency by an order of magnitude.

---

## 1. Why the LM Head Exhausts Last-Stage Memory in RL

### 1.1 What ChunkLoss Does: Concept Definition and Memory Leverage

ChunkLoss is not a new loss function. It is a sequence-chunking mechanism for the LM Head path. Instead of processing the full sequence at once, the driver splits it into $N$ chunks and runs the LM Head per chunk. Under Level 2, each chunk runs backward right away and frees its saved tensors before the next chunk starts.

All memory savings come from the **order-of-magnitude gap between the vocabulary dimension and the hidden dimension**. Consider a typical open-weight model with vocabulary size $V = 151{,}936$ and tensor parallelism $\text{TP} = 4$. Each rank holds a local vocabulary width of $V/\text{TP} = 37{,}984$, while the hidden dimension is $h = 5120$. That ratio is **$7.42\times$**.

The baseline path holds $\mathcal{O}(s_{\text{cp}} \cdot V/\text{TP})$ resident tensors on the last stage, where $s_{\text{cp}}$ is the packed sequence length on the current Context Parallel (CP) rank. ChunkLoss changes that memory footprint to:

$$
\underbrace{\mathcal{O}\!\left(s_{\text{cp}} \cdot \frac{V}{\text{TP}}\right)}_{\text{full-sequence vocab-dim resident}}
\;\longrightarrow\;
\underbrace{\mathcal{O}\!\left(\frac{s_{\text{cp}}}{N} \cdot \frac{V}{\text{TP}}\right)}_{\text{single-chunk vocab-dim transient}}
\;+\;
\underbrace{\mathcal{O}\!\left(s_{\text{cp}} \cdot h\right)}_{\text{hidden-dim resident}}
$$

Whenever $V/\text{TP} \gg h$, shrinking vocabulary buffers by $1/N$ at the cost of hidden-dimension residency yields multi-GiB net savings per GPU.

### 1.2 Four Sources of Memory Amplification (verl and Megatron-Core Path)

Tracing open-source `verl` (`verl/workers/engine/megatron/transformer_impl.py` and `utils/tensor_parallel.py`) and `Megatron-Core` (`megatron/core/transformer/module.py` and `ops/loss/cross_entropy.py`) reveals four stacked sources of peak memory on the last PP stage.

The first source is transient coexistence of BF16 `logits` and the FP32 upcast. `ColumnParallelLinear` at the tail of `GPTModel` outputs BF16 `logits` ($2 s_{\text{cp}} V/\text{TP}$ bytes). On the last PP stage, `Float16Module.forward` then calls `float16_to_fp32(outputs)` and allocates a new FP32 `logits` buffer ($4 s_{\text{cp}} V/\text{TP}$ bytes). Both full-vocabulary tensors coexist until the upcast finishes and the BF16 buffer frees.

The second source is the FP32 softmax saved by `VocabParallelCrossEntropy`. `verl`'s `vocab_parallel_log_probs_from_logits` invokes Megatron-Core's `vocab_parallel_cross_entropy`. That operator overwrites FP32 `logits` in place with normalized probabilities `exp_logits`. It then calls `ctx.save_for_backward(exp_logits, ...)` and keeps $4 s_{\text{cp}} V/\text{TP}$ bytes alive until backward completes.

The third source is 3x FP32 residency under differentiable entropy regularization. When `calculate_entropy=True` and `entropy_coeff > 0`, the in-place cross-entropy mutation forces `verl`'s `_lm_head_logits_processor` to run `logits_bak = logits.clone()` first. `_VocabParallelEntropy.forward` then calls `ctx.save_for_backward(vocab_parallel_logits, softmax_logits, ...)` and keeps two full-vocabulary FP32 tensors. Together with `exp_logits` from cross-entropy, **3 full FP32 vocabulary tensors** ($12 s_{\text{cp}} V/\text{TP}$ bytes) remain live until backward ends.

The fourth source is view retention in multi-stream MTP (Multi-Token Prediction). Suppose a model has $m$-stream MTP heads and slices the main stream `logits[:, :b, :]` after the LM Head. PyTorch returns a view over the original storage. That view pins the entire $m$-stream `logits` buffer ($2m \cdot s_{\text{cp}} V/\text{TP}$ bytes) until backward finishes, while discarding $(m-1)/m$ of the head GEMM compute.

### 1.3 Byte-Level Memory Model, Chunk Count $N$ Sensitivity, and Three Accounting Rules

Consider a representative 32B–72B or MoE large-vocabulary RL setup: $s_{\text{cp}} = 16{,}384$, $V/\text{TP} = 37{,}984$ ($V = 151{,}936, \text{TP} = 4$), $h = 5120$, BF16 weights, and $N = 8$ chunks. With $1\text{ GiB} = 2^{30}\text{ B}$, individual tensor sizes are:

- Single-stream BF16 `logits`: $16384 \times 37984 \times 2\text{ B} = 1.159\text{ GiB}$
- Single-stream FP32 `logits` / `exp_logits`: $16384 \times 37984 \times 4\text{ B} = 2.318\text{ GiB}$
- Single-stream BF16 `hidden_states`: $16384 \times 5120 \times 2\text{ B} = 0.156\text{ GiB}$
- Added Level 2 resident FP32 `GradAccumulator` buffer: $16384 \times 5120 \times 4\text{ B} = 0.312\text{ GiB}$
- Full-sequence FP32 `log_probs` or gradient coefficients `coeff`: $16384 \times 4\text{ B} \approx 0.062\text{ MiB}$ (negligible at GiB scale)

![Per-GPU LM Head peak memory comparison on the last PP stage (Level 0 vs Level 1 vs Level 2)](./assets/rl-chunkloss-memory-lifecycle.svg)

The table below summarizes single-GPU, single-micro-batch peak memory on the last stage across RL scenarios (in GiB, $N=8$):

| Training Scenario | Level 0 (Baseline, $N=1$) | Level 1 (Chunked Forward, $N=8$) | Level 2 (Early Backward, $N=8$) | Mechanism Summary |
| :--- | :---: | :---: | :---: | :--- |
| Single-stream ($m=1$, no entropy reg) | `3.48` | `2.46` (saves `1.01`) | `0.75` (saves `2.73`) | L1 removes the BF16+FP32 coexistence peak. L2 shrinks the `2.32 GiB` CE saved tensor to a `1/N` transient |
| Single-stream ($m=1$, `entropy_coeff > 0`) | `6.96` | `7.10` (no savings) | `1.33` (saves `5.63`) | L1 keeps the full autograd graph so all 3 FP32 saved tensors persist. L2 per-chunk backward is required |
| Multi-stream MTP, main stream only ($m=4$, no entropy reg) | `6.96` | `2.62` (saves `4.34`) | `0.90` (saves `6.05`) | L1 slices the main stream before the head, removing 4-stream view retention and 75% of LM Head GEMM FLOPs |
| Inference-style forward (`forward_only=True`, `m=1`) | `3.48` | `0.43` (saves `3.04`) | — | No saved tensors exist under `no_grad`. L1 alone achieves roughly an $8\times$ peak drop |

Let $s = s_{\text{cp}}$ and $V_{\text{local}} = V/\text{TP}$. Let $k_{\text{saved}} \in \{1, 3\}$ be the count of full-vocabulary FP32 tensors saved for backward ($1$ without entropy regularization, $3$ with differentiable entropy). Approximate peak memory for both levels is:

$$
M_{\text{L1}}(N) \approx s \cdot V_{\text{local}} \cdot \left(\frac{2}{N} + 4 k_{\text{saved}}\right) + \mathbb{I}_{m > 1} \cdot 2 s h
$$

$$
M_{\text{L2}}(N) \approx s \cdot V_{\text{local}} \cdot \frac{2 + 4 k_{\text{saved}}}{N} + 4 s h + \mathbb{I}_{m > 1} \cdot 2 s h
$$

Evaluating $N \in \{4, 8, 16\}$ shows the diminishing marginal returns for $m=1$ without entropy, $m=1$ with differentiable entropy, and $m=4$ MTP:

| Chunk Count $N$ | $m=1$ No Entropy L2 Peak (Net Saved) | $m=1$ Differentiable Entropy L2 Peak (Net Saved) | $m=4$ MTP L2 Peak (Net Saved) |
| :---: | :---: | :---: | :---: |
| `4` | `1.18 GiB` (saves `2.30 GiB`) | `2.34 GiB` (saves `4.61 GiB`) | `1.34 GiB` (saves `5.62 GiB`) |
| `8` | `0.75 GiB` (saves `2.73 GiB`) | `1.33 GiB` (saves `5.63 GiB`) | `0.90 GiB` (saves `6.05 GiB`) |
| `16` | `0.53 GiB` (saves `2.95 GiB`) | `0.82 GiB` (saves `6.14 GiB`) | `0.69 GiB` (saves `6.27 GiB`) |

The transient term decays as $1/N$. Increasing $N$ from `4` to `8` yields a clear drop. Moving from `8` to `16` saves less than `0.25 GiB` (about `0.5 GiB` with differentiable entropy) while adding Python loop iterations and kernel launches. For large-vocabulary models, **`N = 8` is typically the practical balance point**.

> [!NOTE] Three Easy-to-Miss Accounting Rules
> 1. Baseline `hidden_states` cancels out in the diff. The baseline path already saves `hidden_states` entering the LM Head to compute `output_layer.weight` gradients. Do not double-count it as ChunkLoss overhead. Only multi-stream MTP slicing adds the main-stream `.contiguous()` copy ($2sh$).
> 2. The formulas use local per-rank sizes ($s_{\text{cp}}$ and $V/\text{TP}$) and measure per-GPU savings directly. Along PP, **only the last PP stage benefits** because other stages have no LM Head. Every TP and CP rank in the last stage gets equal savings, and DP replicates them.
> 3. Under non-overlapping single micro-batch backward, only 1 micro-batch of head tensors resides on the last stage at once. If multiple in-flight micro-batches stay live on the last stage, baseline usage and savings both scale linearly with that count.

---

## 2. Why RL Cannot Copy Pre-Training Chunked CE or Rely Only on Fused Kernels

### 2.1 Three Structural Differences Between Pre-Training CE and RL Policy Losses

Pre-training already uses Chunked Cross-Entropy widely. The model forward skips the LM Head to return `hidden_states`, and `loss_func` computes cross-entropy and triggers backward per chunk. RL policy training differs in three structural ways that block direct reuse of that pattern.

#### Difference 1: Different Consumption Interface

Pre-training reduces `logits` straight to a scalar cross-entropy loss. RL training (such as [GRPO Algorithm Mechanics and Implementation](/post/grpo-algorithm-mechanics)) first passes `logits` through `logits_processor`. That step outputs compact `[b, s]` `log_probs` and optional `entropy` for the policy loss. If the model returns `hidden_states` without updating this boundary, downstream `logits_processor` code treats hidden states as logits. That causes a crash or invalid values with no error raised.

#### Difference 2: Large and Evolving Policy Loss Family

In `verl/trainer/ppo/core_algos.py`, the policy loss registry already spans `vanilla` (PPO / GRPO clip), `gspo`, `dppo_tv`, `dppo_kl`, `sapo`, `clip_cov`, `kl_cov`, `geo_mean`, and `cispo`. It also includes `bypass_mode` (`ppo_clip` / `reinforce`), `kl_penalty`, and `entropy_loss`. Writing and maintaining custom chunked gradient code for every loss is unsustainable.

#### Difference 3: Cross-Token and Cross-Sequence Statistics Break Decomposability

Pre-training cross-entropy is token-additive, $L = \sum_t w_t \cdot \mathrm{ce}_t$. Each chunk can form a local scalar $\sum_{t \in \text{chunk}} w_t \cdot \mathrm{ce}_t$ and run backward at once. Modern RL losses routinely depend on sequence-wide or batch-wide statistics.

In GSPO (Group Sequence Policy Optimization), `verl`'s `compute_policy_loss_gspo` first computes the sequence-mean log-ratio $\bar{\delta}_i = \frac{1}{|y_i|}\sum_t (\log \pi_\theta - \log \pi_{\text{old}})$ over the full response. It then builds per-token sequence importance ratios via a straight-through estimator. No single chunk can compute $\bar{\delta}_i$ before seeing the entire response.

In Bypass Mode off-policy correction, `verl`'s `compute_policy_loss_bypass_mode` runs under `torch.no_grad()` using current `log_probs` and inference `rollout_log_probs`. It computes sequence-level importance weights, batch normalization factors (`rollout_is_batch_normalize`), rejection sampling masks, and token veto masks before calling the underlying loss.

Covariance and quantile-filtered losses such as `clip_cov` and `kl_cov` also need the full sequence or batch `log_probs` distribution before choosing which tokens receive gradients.

### 2.2 Positioning and Trade-Offs of Four Memory Optimization Approaches

Open-source systems use four approaches for the LM Head memory bottleneck. The table below compares their roles and limits on the `verl + Megatron-Core` stack:

| Approach | Representative Implementation | Eliminates Full Logits | Eliminates FP32 Saved | Extra Head Compute | Ecosystem & Operator Constraints |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Chunked entropy only | `verl` `vocab_parallel_entropy_with_chunking` | No | Mitigates entropy intermediates only | Negligible | Full `logits` are still materialized. Cannot remove the CE saved tensor or multi-stream view retention |
| Fused linear cross-entropy | `verl` `use_fused_kernels` (Triton / TileLang / Liger, inspired by Cut Cross-Entropy) | Yes | Yes | Impl-dependent (typically none or very low) | Tightly coupled to supported head shapes. Hard to combine with custom `logits_processor` hooks (for example, `verl` forbids combining with `calculate_sum_pi_squared`). High porting cost for new hardware or multi-stream heads |
| **RL ChunkLoss Level 1** | Chunked forward (intact autograd graph) | Yes | No | None (saves 75% on multi-stream MTP) | Pure PyTorch and Megatron primitives, hardware-agnostic, bitwise forward match with baseline. Strong savings on `forward_only` and multi-stream paths |
| **RL ChunkLoss Level 2** | Leaf-gradient coefficient extraction + per-chunk early backward | Yes | Yes | 1 extra LM Head forward | Pure PyTorch and Megatron primitives, **zero intrusion on any differentiable RL loss**. Requires `dropout = 0` and gives up bitwise identity with baseline |

When hardware and model architecture fit inside the `use_fused_kernels` support matrix with no custom `logits_processor` hooks, enable fused kernels first. When workloads need custom logits processing (sampling masks, Top-K distillation, multi-stream MTP slicing) or heterogeneous accelerators, RL ChunkLoss provides a more general system-level solution.

---

## 3. Core Architecture: Two-Level Chunking and Leaf-Gradient Coefficient Extraction

Inspecting `ppo_loss` in `verl/workers/utils/losses.py` and `core_algos.py` reveals one clear structural invariant:

> [!IMPORTANT] The Sole Precondition for a Loss-Agnostic Design
> Every RL policy loss (including PPO/GRPO, GSPO, DPPO, Bypass Mode, KL penalties, and entropy regularization) has the form $L = f(\boldsymbol{\ell}[, \boldsymbol{e}])$. **The only tensors requiring gradients are per-token $\boldsymbol{\ell} = \log p$ and entropy $\boldsymbol{e}$ when `entropy_coeff > 0`**. All other inputs (`old_log_probs`, `advantages`, `response_mask`, `rollout_is_weights`, `ref_log_prob`) are already detached in the computation graph.

We can therefore place chunking and early backward inside the `hidden_states` to `log_probs` / `entropy` layer. This requires **zero edits to policy loss functions or the Megatron pipeline scheduler**.

### 3.1 Level 1: Chunked Forward

When `chunk_seq_num > 1` and early backward is off (or during `forward_only=True` passes), the driver runs Level 1:

1. In `post_process` on the last PP stage, the model skips the full LM Head and returns `hidden_states`. If Sequence Parallel is enabled, gather across SP first. If multi-stream MTP is enabled, slice the main stream and call `.contiguous()`.
2. Slice `hidden_states` and all sequence-aligned tensors in `logits_processor_args` (`label`, `temperature`, masks, Top-K indices) into $N$ chunks with `torch.chunk`. This handles sequence lengths not divisible by $N$.
3. Loop over $k = 1 \dots N$, run `output_layer` and `_lm_head_logits_processor` per chunk, and collect `log_probs_k` and optional `entropy_k`.
4. Concatenate outputs with `torch.cat` in packed space, then unpack to `[b, s]` via `postprocess_packed_seqs` or `postprocess_thd_engine` for `ppo_loss`.

LM Head GEMM, vocab-parallel `log_softmax` (TP `all_reduce` for max and sum-exp), entropy computation, and temperature scaling are all **token-independent operations**. Sequence chunking is orthogonal to every one of them. After restoring the `Float16Module` dtype boundary (§5.1), Level 1 matches baseline forward outputs bitwise under deterministic ops while keeping the full autograd graph intact.

### 3.2 Level 2: Mathematical Basis for Early Backward — Chain-Rule Decoupling

Level 1 still retains FP32 `exp_logits` and `_VocabParallelEntropy` saved tensors until backward during training. Running backward per chunk to free them hits the §2.1 obstacle. Policy losses depend on cross-token statistics, so one chunk cannot form a local loss alone.

By the multivariable chain rule, gradients of $L = f(\boldsymbol{\ell}, \boldsymbol{e})$ with respect to $H \in \mathbb{R}^{s_{\text{cp}} \times h}$ and LM Head weight $W$ decompose linearly across tokens. This holds regardless of cross-sequence reductions, clips, or batch normalizations inside $f$:

$$
\frac{\partial L}{\partial H}
= \sum_{t=1}^{s_{\text{cp}}} c_t^{\ell}\,\frac{\partial \ell_t}{\partial H}
+ \sum_{t=1}^{s_{\text{cp}}} c_t^{e}\,\frac{\partial e_t}{\partial H},
\qquad
\frac{\partial L}{\partial W}
= \sum_{t=1}^{s_{\text{cp}}} c_t^{\ell}\,\frac{\partial \ell_t}{\partial W}
+ \sum_{t=1}^{s_{\text{cp}}} c_t^{e}\,\frac{\partial e_t}{\partial W}
$$

Here, the per-token gradient coefficients are defined as:

$$
c_t^{\ell} := \frac{\partial L}{\partial \ell_t},
\qquad
c_t^{e} := \frac{\partial L}{\partial e_t}
$$

This decomposition yields two direct properties.

First, the coefficients decouple from the upstream graph. $c_t^{\ell}$ and $c_t^{e}$ are numerical tensors determined only by the *values* of full-sequence $(\boldsymbol{\ell}, \boldsymbol{e})$ and the code path of $f$. They do not depend on whether the LM Head and decoder autograd graph sit behind $\boldsymbol{\ell}$.

Second, a local synthetic scalar reproduces exact full-graph backward. Once the frozen constant vectors $(c^{\ell}, c^{e})$ exist, the driver forms $s_k = \alpha \sum_{t \in \text{chunk } k} (c_t^{\ell}\,\hat{\ell}_t + c_t^{e}\,\hat{e}_t)$ for chunk $k$ and calls `s_k.backward()` immediately. Autograd accumulates that chunk's exact partial derivatives into $H_k$ and $W$.

In this view, pre-training Chunked CE—counting valid tokens globally and running weighted cross-entropy backward per chunk—is the special case where $c_t = -w_t / N_{\text{valid}}$. Leaf-gradient coefficient extraction extends that mechanism to any differentiable RL policy loss.

### 3.3 Pass A and Pass B: Splitting One Monolithic Graph into Three Segments

Level 2 splits the monolithic `Decoder -> LM Head -> LogP -> Policy Loss` graph into three decoupled segments. Only compact coefficient tensors `coeff` and a `GradAccumulator` connect them.

![RL ChunkLoss Level 2: leaf-gradient coefficient extraction and early backward dataflow](./assets/rl-chunkloss-two-pass-architecture.svg)

#### Pass A: No-Grad Full-Sequence Values and Artificial Leaf Gradient Extraction

First, the driver runs a no-grad chunked forward pass. Inside `torch.no_grad()`, it calls `output_layer` and `_lm_head_logits_processor` chunk by chunk. Because autograd builds no graph, each chunk's BF16 `logits` and FP32 scratch buffers free right away. Memory keeps only the unpacked full-sequence `log_probs` plus optional `entropy` and monitoring metrics, usually hundreds of KB to a few MB.

Second, the driver wraps the unpacked `[b, s]` `log_probs` via `.detach().requires_grad_(True)` to create an **artificial leaf node with no upstream graph**. It wraps `entropy` as a leaf only when differentiable entropy gradients may be used (`entropy_coeff != 0`). Monitoring-only entropy stays detached.

Third, the driver calls the unmodified `ppo_loss(leaf_output, data)`. All cross-token statistics (GSPO sequence means, Bypass batch normalization, rejection masks, `torch.maximum` / `clamp` branches) run on exact full-sequence values. Logged `metrics` also match baseline point for point. Calling `policy_loss.backward()` traverses only the lightweight policy loss ops and stops at `leaf_logp`. With zero GEMMs and zero vocabulary tensors, this backward produces the exact coefficient tensor $c^{\ell} = \texttt{leaf\_logp.grad}$ at negligible cost.

Fourth, Pass A keeps three small artifacts: `coeff`, `policy_loss.detach()`, and the `metrics` dict. The same-parameter `repack_fn` maps `coeff` back into local packed CP layout. Pass A's lightweight graph frees as soon as `backward()` returns.

> [!TIP] Empty-Mask Short-Circuit Edge Case (`zero_loss`)
> When `bypass_mode` rejection sampling filters out every valid token in a micro-batch, some policy losses take a short-circuit branch and return `log_prob.sum() * 0.0` or a non-differentiable constant `0.0`. In that case `policy_loss.requires_grad` may be `False`, or `leaf_logp.grad` may be `None`. The driver must check `policy_loss.requires_grad` before calling backward. When `.grad is None`, treat `coeff` as zeros or skip Pass B and build the Bridge with zero gradients to match baseline semantics.

#### Pass B: Local Leaf Recompute per Chunk and Immediate Release

Because Pass A ran under `no_grad`, Pass B recomputes the minimal differentiable subgraph `hidden_chunk -> output_layer -> logp (+ entropy)` per chunk $k$ with gradients enabled.

First, the driver creates a local hidden-state leaf. Each slice from `torch.chunk(ctx.hidden_states, N, dim=0)` still points to the main decoder graph, so Pass B runs:

```python
hidden_leaf = hidden_chunk.detach().requires_grad_(True)
```

Both calls are required. Omitting `detach()` sends local `backward()` through the entire decoder graph, breaking early backward and triggering double-backward errors. Omitting `requires_grad_(True)` leaves `hidden_leaf.grad` as `None` and drops the hidden-state gradients.

Second, Pass B skips monitoring-only branches. It calls only `logp_entropy_fn` to recompute `log_probs`, and recomputes differentiable `entropy` only when `coeff_entropy` is not `None`. It skips `no_grad` diagnostics already computed in Pass A, such as monitoring entropy under `bypass_mode` with `entropy_coeff=0` or Top-K sampling diagnostics.

Third, Pass B computes the scaled synthetic scalar $s_k = \alpha \cdot \sum_{t \in \text{chunk } k} (c_t^{\ell}\,\hat{\ell}_t + c_t^{e}\,\hat{e}_t)$ and calls `s_k.backward()` immediately. Backward stops at exactly two leaves. For `output_layer.weight` (a model parameter leaf), the gradient scaled by $\alpha$ accumulates straight into `.grad` or Megatron `main_grad`, bypassing the pipeline scheduler. For the detached `hidden_leaf`, the driver divides `hidden_leaf.grad` by $\alpha$ and copies it into `GradAccumulator`. At the end of the loop iteration, the chunk's BF16 `logits` and FP32 `exp_logits` / `softmax` buffers go out of scope and free immediately.

> [!NOTE] Why a Two-Pass Design Instead of Hand-Written Single-Pass Formulas per Loss?
> Avoiding Pass A's extra LM Head forward would force splitting every policy loss into cross-token numeric statistics and local differentiable gradient terms. That adds ongoing maintenance and derivative-bug risk for every new RL algorithm. Worse, non-causal statistics like quantiles or sequence-mean ratios cannot yield an exact per-chunk scalar in a single streaming pass. The LM Head is a single vocabulary projection GEMM, so one extra forward adds only low-single-digit percent to end-to-end step time. Under multi-stream MTP, slicing to the main stream makes Level 2's 1 stream x 2 passes use *half* the head FLOPs of the baseline's 4 streams x 1 pass. Trading a small compute cost for zero-change loss compatibility and exact gradients is a practical systems trade-off.

### 3.4 GradAccumulator, Bridge, and the Megatron Schedule Scaling Loop

In Megatron-Core distributed training, `megatron/core/pipeline_parallel/schedules.py` drives backward passes centrally rather than letting user scripts call backward directly. The pipeline scheduler expects one contract. `loss_func` returns a scalar loss attached to the model graph. `forward_step_calc_loss` applies normalization scaling, and `backward_step` applies `config.grad_scale_func` before running decoder backward, gradient reduction hooks, and inter-stage P2P gradient transfers.

Because Pass B runs LM Head backward outside the main graph, `hidden_states` disconnects from the policy loss. Two lightweight components reconnect gradients into the scheduler.

The first component is `GradAccumulator`, a pre-allocated FP32 buffer matching `hidden_states.shape` ($4sh$ bytes). After each chunk finishes backward, the driver copies `hidden_leaf.grad / alpha` in place into its slice and releases the local gradient. Compared with appending $N$ chunks and calling `torch.cat`, pre-allocation avoids a $2\times$ concatenation spike. It also preserves FP32 accumulation precision before `result()` casts back to `hidden_states.dtype`.

The second component is `_DecoderOutputGradientBackProp` (Autograd Bridge), a minimal `torch.autograd.Function`. Its `forward` accepts `(hidden_states, accumulated_grad, total_loss.detach())`, saves `accumulated_grad`, and returns `total_loss.detach()` unchanged. Because the input includes the original non-detached `hidden_states`, the returned scalar re-attaches to the decoder graph. **`total_loss` must be explicitly detached**, or the Bridge attaches to Pass A's freed graph and the scheduler throws `Trying to backward through the graph a second time`. In `backward(ctx, grad_output)`, the Bridge receives `grad_output` carrying the scheduler's complete scaling factor. It returns `accumulated_grad * grad_output` for the original `hidden_states`, driving standard backward through the decoder and upstream PP stages from one point.

#### Exact Scale Alignment with Megatron-Core and verl

Pass B multiplies by $\alpha$, divides by $\alpha$ before writing to `GradAccumulator`, and then the Bridge multiplies by `grad_output` during backward. This round-trip exists because the two parameter groups follow different paths. LM Head weights receive gradients only in Pass B and never traverse `backward_step`, so Pass B must apply $\alpha$ once. Decoder parameters receive gradients through the Bridge and `backward_step`, which always multiplies by `grad_output`. Dividing by $\alpha$ before storing into `GradAccumulator` prevents double scaling.

As long as $\alpha$ matches the exact in-graph scalar factor Megatron's scheduler applies between `loss_func` and `backward()`, both parameter groups align term for term:

$$
\alpha =
\begin{cases}
\mathrm{grad\_scale\_func}\!\left(\dfrac{\mathrm{cp\_size}}{\mathrm{num\_microbatches}}\right), & \text{2-tuple path (}\texttt{calculate\_per\_token\_loss=False}\text{)} \\[10pt]
\mathrm{grad\_scale\_func}(1.0), & \text{3-tuple path (}\texttt{calculate\_per\_token\_loss=True}\text{)}
\end{cases}
$$

On the Megatron-Core 2-tuple path (`calculate_per_token_loss=False`), `forward_step_calc_loss` and `backward_step` in `megatron/core/pipeline_parallel/schedules.py` execute `output_tensor *= cp_size` and `output_tensor /= num_microbatches`, then apply `config.grad_scale_func` (identity for BF16, dynamic `optimizer.scale_loss` for FP16). `verl`'s `postprocess_micro_batch_func` premultiplies the globally normalized `loss` by `num_microbatches` before returning it. When Pass A differentiates this premultiplied `scaled_loss` instead of the bare `loss`, `coeff` carries `num_microbatches` and cancels exact factors with $\alpha$. If a custom Megatron scheduler folds `dp_cp` averaging into `schedules.py` (dividing by `num_microbatches * dp_cp_size / cp_size`), adjust $\alpha$ to $\mathrm{grad\_scale\_func}(\mathrm{cp\_size} / (\mathrm{num\_microbatches} \cdot \mathrm{dp\_cp\_size}))$.

On the Megatron-Core 3-tuple path (`calculate_per_token_loss=True`, enabled automatically by `verl` when `CP > 1`), `forward_step_calc_loss` skips dividing `output_tensor`. All parameter gradients (both LM Head and decoder) are divided by the global `total_num_tokens` during `finalize_model_grads`. Here the scheduler applies only `grad_scale_func`. Pass A differentiates `verl`'s first returned tuple item `local_sum = loss * routed_num_tokens / dp_size`, embedding all global normalization factors into `coeff`.

---

## 4. Reference Implementation on verl and Megatron-Core

Below is a modular reference implementation matching open-source `verl` and `Megatron-Core` contracts. It splits into three focused modules without editing `verl/trainer/ppo/core_algos.py` or `megatron/core/pipeline_parallel/schedules.py`.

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

The drivers are stateless and receive decoupled pack/unpack closures and LM Head callbacks through `ChunkedRLContext`. This lets unit tests inject identity closures directly. The implementation explicitly handles both `Float16Module` dtype restoration and empty-mask `zero_loss` edge cases.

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

In Megatron-Core 0.18+, `GPTModel.forward` exposes an `output_processor` hook that intercepts `hidden_states` before `self.output_layer`. On earlier versions, a thin wrapper in `post_process` returns `hidden_states` instead. Integration on the `verl` side needs only two thin adapters.

First, in `gptmodel_forward_model_engine` (`verl/workers/engine/megatron/models/model_forward.py`), intercept `hidden_states` and build `ChunkedRLContext` whenever `chunk_seq_num > 1` on the last PP stage for a non-`value_model`. Under Level 2 (`not forward_only and chunk_loss_early_backward`), pass `ctx` straight to `postprocess_micro_batch_func`. Otherwise call `run_chunked_forward(ctx)` for Level 1 and return the standard `dict`.

Second, in `postprocess_micro_batch_func` (`verl/workers/engine/megatron/transformer_impl.py`), rename the original body to `_postprocess_micro_batch_impl` and add a thin wrapper keyed on `isinstance(output, ChunkedRLContext)`.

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

When deploying RL ChunkLoss on distributed clusters, three boundaries are the easiest to miss in single-node tests.

![Two core engineering boundaries: Float16Module precision contract and Context Parallel layout mapping](./assets/rl-chunkloss-float16-cp-boundaries.svg)

### 5.1 Hidden Precision Boundary: Implicit Dtype Conversion in `Float16Module`

In Megatron-Core mixed-precision training, `Float16Module` (`megatron/core/transformer/module.py`) always wraps the model. Its `forward` casts inputs from FP32 to BF16/FP16 on the first PP stage. On the last PP stage, it calls `float16_to_fp32(outputs)` so downstream cross-entropy stays numerically stable in FP32.

On the baseline path (`chunk_seq_num = 1`), this boundary stays consistent:

1. Inside `GPTModel`, `output_layer` multiplies BF16 hidden states by BF16 weights to output BF16 `logits`.
2. `Float16Module.forward` losslessly upcasts the returned `logits` from BF16 to FP32.
3. `verl`'s `vocab_parallel_log_probs_from_logits` computes `log_probs` in FP32.

With ChunkLoss enabled, the model returns `hidden_states` before the LM Head, which moves the LM Head outside `Float16Module`. Because `Float16Module` does not distinguish `logits` from `hidden_states`, it casts `hidden_states` to FP32. Passing those FP32 `hidden_states` straight to a BF16 `ColumnParallelLinear` produces one of two outcomes.

Under standard CUDA `F.linear`, PyTorch immediately throws `RuntimeError: expected scalar type Float but found BFloat16`.

Under custom or heterogeneous GEMM ops that accept mixed-dtype inputs, execution raises no error and keeps the same graph. Instead, it promotes the LM Head GEMM to FP32. Training `log_probs` then drift from BF16 inference engines (vLLM / SGLang). This drift shows up as a drop in train-inference Pearson correlation and smooth $(1-p)$-modulated perturbations on every token.

The symmetric fix requires two steps:

1. Unless FP32 LM Head is explicitly enabled, cast `hidden_chunk` back to `params_dtype` before `output_layer`. Casting FP32 back to BF16 is a lossless round-trip of `float16_to_fp32`.
2. Call `.float()` on the BF16 `logits_chunk` returned by `output_layer` before passing it into `vocab_parallel_cross_entropy`.

> [!WARNING] Unit Test Blind Spot
> If a unit test constructs BF16 `hidden_states` directly and passes them to the driver, it bypasses `Float16Module` and never triggers this precision boundary. Always wrap the model in a real `Float16Module` when verifying bitwise alignment between Level 1 and baseline.

### 5.2 Orthogonal Coordination with Context Parallel (CP) and Sequence Parallel (SP)

#### Zero Added Communication Between CP and Chunking

`preprocess_packed_seqs` / `postprocess_packed_seqs` in `verl/workers/engine/megatron/models/util.py` (and `preprocess_thd_engine` / `postprocess_thd_engine`) show that CP and ChunkLoss form two orthogonal sharding levels.

In sharding order, CP first splits inputs into each rank's local packed segment `[1, s_cp]`, supporting both Megatron's `zigzag` two-part layout and `contiguous` layout. Each rank then slices `s_cp` locally into $N$ chunks. In both baseline and ChunkLoss, vocabulary-dimension `logits` exist only in local CP space and are **never `all_gather`ed across CP**.

Inside `postprocess_packed_seqs`, the CP group runs `all_gather` only on scalar per-token `log_probs` (`total_tokens * 4 B`, typically a few hundred KB to 1 MB). Remote ranks are detached so only the local shard keeps autograd history. Every CP rank then computes the identical `ppo_loss` and `coeff` over `[b, s]`.

When Level 2 maps full-sequence `coeff [b, s]` back to local packed space, it **must call `preprocess_packed_seqs` or `preprocess_thd_engine` (`repack_fn`) with the exact same arguments as forward**. Never hand-write index slices. Reusing the same function supports both `zigzag` and `contiguous` layouts through local indexing with **zero added communication**.

#### SP Backward Double-Reduction Risk (`tensor_parallel_output_grad`)

With Megatron-Core `sequence_parallel=True`, the final layer outputs `hidden_states` sharded across TP ranks along the sequence axis (`[s_cp / tp, b, h]`). Before chunking, the model must gather them into `[s_cp, b, h]` via `gather_from_sequence_parallel_region`. Otherwise independent chunking on each TP rank scrambles token order.

Inner and outer TP gradient communication must match exactly, or decoder gradients inflate by a factor of $\text{TP}$ with no error raised. Two valid configurations exist.

Option A (recommended and used in the code above) calls standard `ColumnParallelLinear` per chunk while temporarily setting `output_layer.sequence_parallel = False`. In Megatron-Core `layers.py`, when `sequence_parallel`, `allreduce_dgrad`, and `disable_grad_reduce` are all `False`, `ColumnParallelLinear.forward` inserts `copy_to_tensor_model_parallel_region`. That op runs a TP `all_reduce` in each chunk's backward, so `h_leaf.grad` is already reduced across TP. The outer `gather_from_sequence_parallel_region` must therefore pass **`tensor_parallel_output_grad=False`**, making its backward perform only a local `split` with no `reduce_scatter`.

Option B merges TP reduction into one outer collective. Each chunk runs raw `F.linear(h_chunk, W_tp)` on the local vocabulary shard, or sets `disable_grad_reduce=True` to skip `copy_to_tensor_model_parallel_region`. Because per-chunk TP `all_reduce` is skipped, `GradAccumulator` stores each TP rank's local gradient. The outer `gather_from_sequence_parallel_region` then passes **`tensor_parallel_output_grad=True`**, fusing TP summation and SP sharding into one `reduce_scatter`.

`verl/workers/engine/megatron/models/model_forward_fused.py` toggles `tensor_parallel_output_grad` by the same rule for Liger TP-FLSCE and Triton/TileLang backends.

### 5.3 Compatibility Matrix for Complex RL Features

| RL Feature | Compatibility | Mechanism & Integration Notes |
| :--- | :---: | :--- |
| **Bypass Mode** (`rollout_correction.bypass_mode=True`) | Compatible | Bypass reuses `rollout_log_probs` as `old_log_probs`, skipping actor `compute_log_prob` (one fewer call site, not a conflict). Ref and actor training forwards still benefit. When bypass forces monitoring entropy (`entropy_coeff=0`), Level 2 runs it in Pass A `no_grad` and skips Pass B recompute, saving an extra full-vocab tensor over baseline |
| **Per-Token Logits Hooks** (sampling masks, Top-K distillation, `sum_pi_squared`) | Compatible | Vocabulary reductions and Top-K are orthogonal to sequence chunking. Slicing every 2D/3D tensor in `logits_processor_args` along the same sequence axis keeps TP `all_gather` and `all_reduce` aligned per chunk |
| **Dynamic Batch Size** | Compatible | `num_microbatches` changes per step. Level 2 reads the current step's actual `num_microbatches` when computing $\alpha$ |
| **MoE Router Replay (R2 / R3)** | Compatible | Routing record and replay run inside decoder MoE layers and stay orthogonal to moving the LM Head out |
| **FP16 Dynamic Loss Scale** | Compatible | `_resolve_early_backward_scale` calls `config.grad_scale_func` directly, so Pass B and the scheduler read the same dynamic scale each step |
| **Critic / Value Model** | Force-disabled | `MegatronEngineWithValueHead` outputs scalar values instead of full-vocab `logits`. Memory savings are near zero and there is no `logits_processor` |
| **MTP Training Loss (`mtp_enable_train=True`)** | v1 fallback | Auxiliary streams still need full-stream cross-entropy, conflicting with pre-head main-stream slicing. A future extension can send the main stream to the RL driver and auxiliary streams to pre-training Chunked CE, summing both `GradAccumulator` buffers before the Bridge |
| **1F1B Overlap / `overlap_grad_reduce` / `defer_embedding_wgrad_compute`** | Guarded (Fail-Fast) | Level 2 early backward bypasses the scheduler's unified backward timing. Combining it directly with async grad reduction or deferred embedding `wgrad` causes grad-ready ordering errors unless deferred grad-ready registration hooks are ported |

---

## 6. Engineering Governance, Selection Trade-Offs, and Production OOM Triage

### 6.1 Config-Time Guards: Automatic Fallback vs. Fail-Fast

Do not defer every compatibility check to runtime. Checking guards at **config injection time (before model initialization)** brings two benefits. Fallback combinations build the unmodified baseline model as if the feature were off. Invalid combinations that corrupt gradients fail before wasting hours of cluster compute.

| Trigger Condition | Policy | Rationale |
| :--- | :--- | :--- |
| `chunk_seq_num == 1` (default) | Complete bypass | Zero behavioral change and zero overhead |
| Role is not Actor / Ref (e.g., Critic, Reward Model) | Force to `1` at config time + Warning | Value head is not full-vocabulary, preserving `value_model` semantics |
| `use_fused_kernels=True` | Force to `1` at config time + Warning | Fused kernels already use a separate non-materializing path, so both are mutually exclusive |
| `mtp_enable_train=True` or non-packed (BSHD) path | Force to `1` at config time + Warning | Not yet adapted in v1, so falling back preserves correctness |
| **Level 2 + `dropout > 0`** | **Fail-Fast exception** | Different dropout masks between Pass A and Pass B mismatch coefficients against recomputed values, corrupting gradients without error |
| **Level 2 + `overlap_grad_reduce` / `defer_embedding_wgrad_compute`** | **Fail-Fast exception** | Early backward alters grad-ready timing for `output_layer.weight`, risking missed gradient reductions without ported deferred hooks |

### 6.2 Numerical Alignment Stance and Layered Verification Suite

RL ChunkLoss defines separate numerical contracts for its two levels. Under **Level 1**, restore the `Float16Module` dtype boundary and enable deterministic ops. Forward `log_probs` and `entropy` then match baseline **bitwise** (`torch.equal` or minimal FP tolerance). This makes Level 1 suitable for validation runs sensitive to train-inference consistency.

Under **Level 2**, **mathematical equivalence takes priority over bitwise identity**. Per-chunk early backward alters floating-point reduction order for weight and hidden-state gradients. Level 2 therefore guarantees exact chain-rule and scaling equivalence rather than hex-level bit identity.

Before production rollout, verify behavior across four layers.

First, run a gradient unit test wrapped in `Float16Module`. On a toy model, test cross-token statistics (such as GSPO sequence mean), `entropy_coeff > 0`, sequence lengths not divisible by $N$ (such as $s=35, N=4$), and empty-mask branches. Include simulated Megatron `cp_size / num_microbatches` and dynamic `grad_scale_func` scaling. Confirm that decoder gradients and LM Head weight gradients match baseline via `allclose` (~$10^{-6}$ in FP32, within $10^{-3}$ in BF16).

Second, run a CP layout alignment unit test. With `cp_size >= 2`, test both `zigzag` and `contiguous` layouts to verify that `repack_fn(coeff)` aligns local gradients position for position with baseline.

Third, run a small-model multi-step convergence check. Run 100 steps of GRPO, GSPO, and Bypass on a 3B–7B model. Compare `N=1`, `N=8 (L1)`, and `N=8 (L2)` across `pg_loss`, `grad_norm`, and train-inference Pearson correlation.

Fourth, run a target-scale memory and throughput gate. Measure peak memory on the last PP stage via `torch.cuda.max_memory_allocated()` (`torch.npu.max_memory_allocated()` on Ascend NPU) against the §1.3 model. Confirm that Level 2 end-to-end step-time regression stays within budget (for example, $\le 3\%$).

### 6.3 Applicability Boundaries and 3-Step OOM Quick Check

From the memory formulas, ChunkLoss net savings scale with $s_{\text{cp}} \cdot (V/\text{TP})$. When hitting an RL training OOM, run these three checks before enabling ChunkLoss.

Step 1: check whether the failing rank sits on the last PP stage. Map the failing rank to its PP stage. If OOM occurs on a non-last stage (decoder activations, MoE routing, or attention buffers), that rank has no LM Head. Enabling ChunkLoss will have zero effect.

Step 2: check the failing phase and allocation stack. Verify that OOM occurs during `update_actor`, `compute_log_prob`, or `compute_ref_log_prob`, with peak allocations near `ColumnParallelLinear` (`output_layer`), `vocab_parallel_cross_entropy`, or `_VocabParallelEntropy`. If OOM occurs in the rollout engine (KV cache) or optimizer states, tune inference memory scheduling or optimizer offloading instead.

Step 3: enable levels progressively by need. If the hardware and model match `use_fused_kernels` with no custom `logits_processor` hooks, turn on fused linear cross-entropy first. For general Megatron setups with custom hooks, start with **Level 1 ($N=8$)**. It adds zero compute, matches forward bitwise, and captures `forward_only` and multi-stream MTP savings. Turn on **Level 2 (`early_backward`)** only when training-mode FP32 `exp_logits` or differentiable `entropy` saved tensors remain the last-stage bottleneck.

---

## References

1. Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256. — The `verl` system architecture paper detailing the single-controller dataflow and Megatron-Core training backend integration.
2. verl-project. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)**. GitHub. — Open-source implementation reference for `MegatronEngineWithLMHead`, `core_algos.py`, `tensor_parallel.py`, and THD/CP packing utilities (`preprocess_packed_seqs` / `postprocess_packed_seqs`).
3. Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary et al. **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)** & **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. SC 2021 / arXiv:2104.04473. — Open-source implementation reference for `GPTModel`, `Float16Module`, `VocabParallelCrossEntropy`, Sequence Parallel, and `schedules.py` scaling contracts.
4. Erik Wijmans, Brody Huval, Alexander Hertzberg, Vladlen Koltun, Philipp Krähenbühl. **[Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009)**. ICLR 2025 / arXiv:2411.09009. — Quantifies the large-vocabulary cross-entropy memory bottleneck and introduces the fused Cut Cross-Entropy approach used as a comparison baseline here.
5. Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu et al. (Qwen Team). **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — Sequence-level importance ratio algorithm (GSPO), used here as the primary example of non-decomposable cross-token RL statistics.
6. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Background on Multi-Token Prediction (MTP) multi-stream output heads underlying the view-retention and pre-head main-stream slicing analysis.
