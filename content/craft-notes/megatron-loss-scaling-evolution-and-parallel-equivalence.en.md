---
title: "Evolution of Loss Computation and Gradient Scaling in Megatron-LM: Three-Layer Multiplier Reconciliation and Parallel Equivalence"
subtitle: "Tracing five generations of loss_func, pipeline scheduling, and DDP scaling across upstream commits—from a two-microbatch variable-length bias example to CP multiplier cancellation and MoE auxiliary loss alignment"
keywords: ["Megatron", "Context Parallelism", "Gradient Scaling", "MoE", "Debugging"]
summary: "In Megatron-LM, how token losses are averaged determines each token's weight in parameter gradients across three layers: loss_func, pipeline schedules, and DDP reduction. Grounded in NVIDIA/Megatron-LM commits from 2019 through 2026, this note traces five generations of scaling mechanics, reconciles the three-layer multipliers, and details CP multiplier cancellation and MoE auxiliary loss guardrails."
sourceUpdated: "2026-12-22"
---

In single-device training, computing cross-entropy loss over a batch usually takes a single `.mean()` call. Once multi-dimensional parallelism and gradient accumulation enter the picture, that single averaging step splits across four places: `loss_func`, the pipeline scheduler (`schedules.py`), the data-parallel gradient buckets (`DistributedDataParallel`), and the step-end finalizer (`finalize_model_grads`). Multiplying or omitting a single factor at any layer will not raise an error, yet it quietly skews the effective learning rate, variable-length sample weights, or auxiliary loss strength.

This note starts with a small hand-worked example showing how legacy microbatch averaging distorts gradients on variable-length data, then walks through five generations of loss and gradient scaling across `NVIDIA/Megatron-LM` upstream history (verified against `main` commit `83f0d8652`, 2026-12-21). It next lays out the layer-by-layer multiplier ledger with `calculate_per_token_loss` disabled versus enabled, examines two common subtle failure modes—Context Parallelism (CP) multiplier cancellation and MoE auxiliary loss (`aux_loss`) scaling—and closes with a production verification checklist.

## 1. Why Distributed Loss Cannot Rely on a Plain `.mean()`

### 1.1 Gradient Weight Differences Between Sample-Level and Token-Level Averaging

In a single non-parallel process, given per-token cross-entropy losses $\ell_i$ and validity masks $m_i \in \{0, 1\}$, there are two standard aggregation conventions:

- **Sample-Level Averaging**: Average valid tokens within each sample first, then average across all samples in the batch. Individual tokens in shorter samples carry higher weight than those in longer samples.
- **Token-Level Averaging**: Sum losses across all valid tokens in the batch and divide by the total valid token count. Every valid token contributes equal weight to parameter updates.

Backpropagation cares only about partial derivatives of the loss with respect to parameters; the scalar loss value itself does not enter the optimizer step. Regardless of where divisions occur in the frontend, the physical effect of loss aggregation is assigning a scaling coefficient to each token's gradient $\mathbf{g}_i = \nabla_w \ell_i$.

Once training combines gradient accumulation steps $G$ (`num_microbatches`), data parallelism degree $D$ (`dp_size`), and context parallelism degree $C$ (`cp_size`), the complete gradient update spans three coordinated layers:

1. **Loss Function Layer (`loss_func`)**: Computes local cross-entropy and valid token counts, and prepares logging metrics.
2. **Scheduler Layer (`schedules.py`)**: Chains forward and backward passes across $G$ microbatches, deciding whether to scale inside each microbatch or defer scaling to step end.
3. **Distributed Synchronization Layer (`DDP` and `finalize_model_grads`)**: Reduces gradient buckets across the `dp_cp` communication group and, when global per-token normalization is enabled, multiplies all gradients by the inverse of the global valid token count.

### 1.2 Hand-Worked Two-Microbatch Variable-Length Example: Why Short Microbatches Get 5x Weight

Consider a single device ($D = 1, C = 1$) accumulating $G = 2$ microbatches where SFT response masking or tail blocks in sequence packing leave very different valid token counts across the two microbatches:

- **Microbatch 1 (MB1)**: Only $n_1 = 2$ valid tokens with losses $[2.0, 4.0]$; local sum $6.0$, microbatch mean $3.0$.
- **Microbatch 2 (MB2)**: $n_2 = 10$ valid tokens, each with loss $1.2$; local sum $12.0$, microbatch mean $1.2$.

Across the global batch there are $N_{\text{global}} = 2 + 10 = 12$ valid tokens, so the true per-token mean loss is:

$$
\mathcal{L}_{\text{token}} = \frac{6.0 + 12.0}{2 + 10} = 1.50
$$

Now compare the two gradient accumulation implementations:

1. **Legacy Microbatch Averaging (`calculate_per_token_loss = False`)**: Each microbatch divides by its local valid token count first, and the scheduler then divides by $G = 2$.
   - Each token in MB1 receives gradient weight $\frac{1}{n_1} \times \frac{1}{G} = \frac{1}{2} \times \frac{1}{2} = \frac{1}{4} = 0.25$.
   - Each token in MB2 receives gradient weight $\frac{1}{n_2} \times \frac{1}{G} = \frac{1}{10} \times \frac{1}{2} = \frac{1}{20} = 0.05$.
   - The effective loss becomes $\frac{3.0 + 1.2}{2} = 2.10$ ($+40\%$ off from the true $1.50$), and **every token in MB1 gets $5\times$ the gradient weight of a token in MB2**.
2. **Global Per-Token Normalization (`calculate_per_token_loss = True`)**: Neither microbatch performs local division; raw loss sums $6.0$ and $12.0$ flow into backpropagation to accumulate unscaled gradients, and step end scales once by $\frac{1}{2 + 10} = \frac{1}{12} \approx 0.0833$. All 12 valid tokens across both microbatches receive identical weight.

![Numerical comparison of per-token gradient weights under legacy microbatch averaging vs. global per-token normalization for two variable-length microbatches](./assets/megatron-sample-vs-token-loss-bias.svg)

In early full-length fixed-shape pre-training, every microbatch had exactly `micro_batch_size * seq_length` valid tokens, so $\frac{1}{n_k \cdot G} = \frac{1}{N_{\text{global}}}$ held by coincidence. As soon as training involves SFT response masks, padding, or variable-length sequence packing, valid token counts diverge across microbatches and legacy microbatch averaging steadily amplifies gradient noise from short microbatches.

## 2. Five Generations of Loss and Gradient Scaling in Megatron-LM

Tracing commit history across `pretrain_gpt.py`, `megatron/training/losses.py`, `megatron/core/pipeline_parallel/schedules.py`, `megatron/core/distributed/distributed_data_parallel.py`, `megatron/core/distributed/finalize_model_grads.py`, and `megatron/core/transformer/moe/router.py` in `NVIDIA/Megatron-LM` reveals five structural generations.

![Five-generation evolution timeline of loss computation and gradient scaling in NVIDIA/Megatron-LM from 2019 through 2026](./assets/megatron-loss-evolution-timeline.svg)

| Generation | Timeline & Verified Anchors | Trigger | Interface & Three-Layer Scaling Changes |
| :--- | :--- | :--- | :--- |
| **Gen 1: Classic Microbatch Averaging** | 2019–2023.10 | Simplest scheme for fixed-length pre-training | `loss_func` returns 2-tuple microbatch mean; `schedules` divides by $G$; DDP divides by $D$ |
| **Gen 2: CP Group & Multiplier Compensation** | 2023.10 (`4c0daab17`, `796ac33d1`, `65a91fa02`) | Long-sequence Context Parallelism expands DDP reduction domain to `dp_cp` | `loss_func` averages across `cp_group` then multiplies by $C$; logged scalar does not multiply by $C$ |
| **Gen 3: Global Per-Token Normalization** | 2024.04–06 (`adfa873d9`, `795b45cc0`, `a4b31f223`) | Fix variable-length/masked gradient imbalance and BF16 reduction precision | Upgrades to 3-tuple return; adds `--calculate-per-token-loss` and `--ddp-average-in-collective` |
| **Gen 4: Comm-Free `loss_func` & Cross-Feature Fixes** | 2025.03–12 (`5946e24b3`, `87d9d2506`, `3806ec275`, `1aef9f8ef`, PR `#2237`) | Exposes `per_token_loss + CP` double-scaling by $C$, per-microbatch sync overhead, and MoE `aux_loss` mismatch | Removes CP/DP `AllReduce` from `loss_func`; reduces `num_tokens` and logs over `dp_cp` at step end; fixes MoE scaling |
| **Gen 5: 2026 Mainline Refinements & Hardening** | 2026.02–12 (PR `#3159`, `#5047`, `#5798`, `#8532`, `#9052`, `main@83f0d8652`) | MTP/DSA/Dynamic CP/FSDP expansion and low-precision edge cases | Extracts `losses.py` with `rerun` checks; fixes `TP > 1` `aux_loss` and 0-D scalar low-precision underflow |

### 2.1 Generations 1 and 2: From Fixed-Length Microbatch Averaging to CP Multiplier Compensation (2019–2023.10)

Prior to October 2023, `loss_func` in `pretrain_gpt.py` was only a few lines: compute the local mean cross-entropy `loss = sum(losses * loss_mask) / loss_mask.sum()` and return a 2-tuple `(loss, {'lm loss': averaged_loss[0]})`. Next, `schedules.py` divided that tensor by `num_microbatches`, and DDP multiplied gradients by `1.0 / dp_size` before reduction.

In October 2023, upstream merged Context Parallelism (`4c0daab17`, 2023-10-05) and added sequence splitting and the CP loss function to `pretrain_gpt.py` in `796ac33d1` (2023-10-14). Because a long sequence is split across $C$ CP ranks that hold identical parameter replicas, Megatron expanded the DDP gradient reduction group from `dp_group` to `dp_cp_group`, changing the default DDP scaling factor to $1 / (D \cdot C)$.

If `loss_func` reduced across `cp_group` to obtain the full-sequence mean `loss_global` and returned it directly, DDP's reduction across `dp_cp_group` would divide by $C$ again, silently shrinking gradients by a factor of $C$. Commit `796ac33d1` therefore changed the return statement to `return loss * args.context_parallel_size, {'lm loss': averaged_loss[0]}`: multiplying the backward scalar by $C$ cancels DDP's $1/C$, while `averaged_loss` for logging remains unscaled. A follow-up commit the same day (`65a91fa02`) fixed a subtle autograd bug—replacing `torch.tensor([...])` with `torch.cat([sum.view(1), cnt.view(1)])` so packing the loss sum and token count would not create a detached leaf tensor and break backpropagation.

### 2.2 Generation 3: Introducing `--calculate-per-token-loss` and In-Collective Averaging (2024.04–06)

On April 29, 2024, upstream refactored the loss contract in `adfa873d9` (*Fix Cross Entropy Loss Averaging*):

- `loss_func` switched to a 3-tuple `(loss_sum, num_tokens, reporting_dict)`, performing no division inside `loss_func`;
- `finalize_model_grads` gained a `num_tokens` argument to broadcast across PP and apply `model_chunk.scale_gradients(1.0 / num_tokens)` once at step end.

Two weeks later, `795b45cc0` (2024-05-10, *Put Per-Token-Cross-Entropy calculation behind an argument*) gated this behavior behind `--calculate-per-token-loss` (default `False` for backward compatibility with legacy pre-training) and made `schedules.py` dispatch on `len(outputs) == 3` versus `len(outputs) == 2` to support both signatures.

On June 4, 2024, `a4b31f223` introduced `--ddp-average-in-collective`. When `calculate_per_token_loss` is off and gradient buckets use BF16/FP16, pre-multiplying by $1/(D \cdot C)$ before summing risks low-precision underflow at large DP sizes. With this flag enabled, Megatron delegates the division to NCCL's `ReduceOp.AVG` primitive: non-expert buckets set their pre-scale factor to `1.0`, while MoE expert parameters—which run `AVG` only over `expt_dp_group` of size $E_{\text{dp}} = D \cdot C / \text{EP}$—pre-multiply by `edp_size / dp_cp_size` so the net global factor remains $1 / (D \cdot C)$.

### 2.3 Generation 4: Cross-Feature Bugs and Removing Cross-Rank Communication from `loss_func` (2025.03–12)

Once the new flag interacted with CP and MoE, 2025 surfaced three cross-feature bugs that drove a major architectural cleanup:

1. **Double-scaling by $C$ under `per_token_loss + CP` (`5946e24b3`, 2025-03-08)**: Legacy `pretrain_gpt.py` unconditionally returned `loss[0] * args.context_parallel_size`. With `--calculate-per-token-loss` enabled, DDP already set its scale factor to `1.0` (no longer dividing by $C$), yet `loss_func` still multiplied by $C$, inflating gradients by $C\times$. This commit moved `* cp_size` out of `loss_func` into the `not config.calculate_per_token_loss` branch of `schedules.py` (changing `loss[0]` to `loss[0].clone()` to satisfy the `._base is None` assertion in `deallocate_output_tensor`) and added a DDP initialization assertion forbidding `calculate_per_token_loss=True` together with `average_in_collective=True`.
2. **Removing all cross-rank communication from `loss_func` (`3806ec275`, 2025-04-30)**: Inside tight gradient-accumulation loops, issuing two small `AllReduce` calls (`cp_group` and `dp_group`) inside `loss_func` on every microbatch slowed step times and coupled scaling semantics into user callbacks. Commit `3806ec275` stripped all communication from `loss_func` so each rank returns only its local shard loss sum `loss_r` and local valid token count `num_tokens_r`:
   - When `calculate_per_token_loss=False`, `schedules.py` directly executes `output_tensor /= num_tokens` (without multiplying by `cp_size`—because the local shard holds only $M/C$ tokens, dividing by the local count already embeds the $\times C$ factor, verified quantitatively in Section 4);
   - When `calculate_per_token_loss=True`, `finalize_model_grads` expands `num_tokens` reduction from `dp_group` to `dp_cp_group`, computing the global valid token count in one reduction at step end;
   - Logged `reporting_loss` is deferred to the end of `train_step` and reduced once across `dp_cp_group`.
   - Later, `1aef9f8ef` (2025-09-09) changed `output_tensor /= num_tokens` in `schedules.py` to `output_tensor /= torch.clamp(num_tokens, min=1)` to prevent divide-by-zero `NaN`s on fully masked microbatches.
3. **Two rounds of MoE `aux_loss` scaling fixes**: `87d9d2506` (2025-04-02) fixed `aux_loss` gradients being divided a second time by the token count inside `finalize_model_grads` when `--calculate-per-token-loss` is on; PR `#2237` (`f6e0d425a`, 2025-12-07) fixed `MoEAuxLossAutoScaler` missing the `cp_size` factor when `calculate_per_token_loss` is off and CP is enabled.

### 2.4 Generation 5: 2026 Mainline Refinements and Low-Precision Hardening (`main@83f0d8652`)

Inspecting `NVIDIA/Megatron-LM` mainline as of December 2026 (commit `83f0d8652`, 2026-12-21), this framework has expanded to cover multi-token prediction, dynamic context parallelism, and low-precision gradient buckets:

- **Decoupled loss entrypoint and rerun validation**: `pretrain_gpt.py` no longer defines `loss_func` inline; it delegates to `language_model_loss` in `megatron/training/losses.py` (pure local tensor math, zero communication), wrapped by `_checked_loss` into `rerun_state_machine` for NaN / Inf / spiky-loss detection.
- **Full alignment for MoE, MTP, and DSA auxiliary losses**: PR `#3159` (`a22c40e8d`, 2026-02-18) and PR `#7498` (`1a82f514b`, 2026-11-16) aligned MTP normalization under `per_token_loss` and CP (with PR `#3459` providing a dedicated `mtp_grad_scale_func`); PR `#5047` (`9ef8a2a42`, 2026-06-03) fixed MoE `aux_loss` / `z_loss` missing `tp_cp_group.size()` in its pre-multiplier under `TP > 1` sequence parallelism; PR `#5798` (`e3fe5508c`, 2026-07-17) removed the `1/MBS` scaling bias in sequence-level `seq_aux_loss`; for Dynamic CP, mainline now reduces valid token counts dynamically over `aux_loss_scale_reduce_groups` instead of multiplying by a static `group_size`.
- **CUDA Graph safety and low-precision numerics**: `finalize_model_grads.py` replaced the host-device-syncing `if num_tokens > 0:` branch with `safe_num_tokens = torch.clamp(num_tokens, min=1)`; PR `#8532` (`53015a0d7`, 2026-10-28) fixed 0-D scalar underflow to zero when multiplying `1.0 / safe_num_tokens` into FP16/BF16 gradient buckets (since PyTorch does not promote 0-D scalars, using a 1-element view preserves FP32 multiplication); PR `#9052` (`66197eddf`, 2026-11-13) added the residual `edp_size / dp_cp_size` expert scaling factor for Megatron-FSDP under `average_in_collective=True`, and `finalize_model_grads.py` now supports Megatron-FSDP v2 and Generalized Tensor Parallelism (`dp_cp_gtp_remat`).

## 3. Three-Layer Multiplier Reconciliation: `calculate_per_token_loss` Off vs. On

Unrolling the full forward-backward path on mainline (`83f0d8652`) makes it straightforward to see how `calculate_per_token_loss=False` and `True` hand off scaling across four stages.

![End-to-end comparison of three-layer multipliers in Megatron-LM with calculate_per_token_loss disabled vs. enabled](./assets/megatron-three-layer-loss-scaling.svg)

### 3.1 Layer-by-Layer Multiplier Ledger

Let data parallelism be $D$, context parallelism be $C$, and gradient accumulation microbatches be $G$. Denote by $n_{d,c,k}$ the local valid token count on `dp_cp` rank $(d, c)$ at microbatch $k$, and by $L_{d,c,k} = \sum_{i \in I_{d,c,k}} \ell_i$ its local sum of valid token losses. The global valid token count for the step is:

$$
N_{\text{global}} = \sum_{d=1}^{D} \sum_{c=1}^{C} \sum_{k=1}^{G} n_{d,c,k}
$$

Aligning all four stages side by side (for mainline's 3-tuple `language_model_loss`):

| Execution Stage | Source Location (`main@83f0d8652`) | `calculate_per_token_loss = False` | `calculate_per_token_loss = True` |
| :--- | :--- | :---: | :---: |
| **Layer 1: `loss_func`** | `megatron/training/losses.py` | Returns local sums $(L_r, n_r)$; factor $= 1$ | Returns local sums $(L_r, n_r)$; factor $= 1$ |
| **Layer 2: `forward_step_calc_loss`** | `megatron/core/pipeline_parallel/schedules.py` | Multiplies by $\dfrac{1}{\max(n_r, 1) \cdot G}$ | Multiplies by $1$; accumulates `total_num_tokens` across $G$ microbatches |
| **Layer 3: DDP Bucket Reduction** | `megatron/core/distributed/distributed_data_parallel.py` | Reduces over `dp_cp` and multiplies by $\dfrac{1}{D \cdot C}$ (or `AVG`) | Sets `gradient_scaling_factor = 1.0` (pure `SUM`; `AVG` disallowed) |
| **Layer 4: `finalize_model_grads`** | `megatron/core/distributed/finalize_model_grads.py` | `num_tokens=None`; skips scaling | Broadcasts across PP + reduces $N_{\text{global}}$ over `dp_cp`; scales by $\dfrac{1}{\max(N_{\text{global}}, 1)}$ |
| **Net Per-Token Gradient Factor** | End-to-end product | $\dfrac{1}{n_{d,c,k} \cdot G \cdot D \cdot C}$ | $\dfrac{1}{N_{\text{global}}}$ |

The reconciliation is immediately clear:

- **When every microbatch, DP rank, and CP rank has the exact same valid token count** ($n_{d,c,k} \equiv n_0$), $N_{\text{global}} = D \cdot C \cdot G \cdot n_0$, and both modes yield identical net multipliers:
  $$\frac{1}{n_0 \cdot G \cdot D \cdot C} = \frac{1}{N_{\text{global}}}$$
- **Whenever any two microbatches or CP ranks differ in valid token count**, leaving `calculate_per_token_loss` disabled assigns different denominators $n_{d,c,k} \cdot G \cdot D \cdot C$ to different tokens, whereas enabling `calculate_per_token_loss` enforces the single shared denominator $N_{\text{global}}$ for every valid token.

### 3.2 Core Source Code Skeleton

The two condensed skeletons below are distilled from `NVIDIA/Megatron-LM` mainline `83f0d8652`, retaining the exact control flow and symbol names. The first covers forward loss and microbatch scheduling in `losses.py` and `schedules.py`:

```python title="megatron/training/losses.py & pipeline_parallel/schedules.py (Skeleton)"
def language_model_loss(loss_mask, output_tensor):
    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)
    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    report = {"lm loss": torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])}
    return loss, num_tokens, report


def forward_step_calc_loss(loss_func, output_tensor, config, num_microbatches, cp_group_size):
    outputs = loss_func(output_tensor)
    if len(outputs) == 3:
        output_tensor, num_tokens, loss_reduced = outputs
        if not config.calculate_per_token_loss:
            output_tensor /= torch.clamp(num_tokens, min=1)
            output_tensor /= num_microbatches
    else:  # Legacy 2-tuple compatibility (already averaged across CP inside callback)
        output_tensor, loss_reduced = outputs
        output_tensor *= cp_group_size
        output_tensor /= num_microbatches
    return output_tensor, num_tokens, loss_reduced
```

The second covers DDP bucket scaling in `distributed_data_parallel.py` and step-end global normalization in `finalize_model_grads.py`:

```python title="megatron/core/distributed/distributed_data_parallel.py & finalize_model_grads.py (Skeleton)"
def compute_ddp_grad_scale(config, ddp_config, dp_cp_group, expt_dp_group):
    if config.calculate_per_token_loss:
        assert not ddp_config.average_in_collective
        return 1.0, 1.0
    if ddp_config.average_in_collective:
        return 1.0, expt_dp_group.size() / dp_cp_group.size()
    inv_dp_cp = 1.0 / dp_cp_group.size()
    return inv_dp_cp, inv_dp_cp


def finalize_per_token_scale(model, num_tokens, pp_group, dp_cp_group, pp_last_rank):
    if num_tokens is None:
        return
    # Only the last PP stage holds valid counts; broadcast across PP then reduce across dp_cp
    torch.distributed.broadcast(num_tokens, src=pp_last_rank, group=pp_group)
    torch.distributed.all_reduce(num_tokens, group=dp_cp_group)
    scaling = 1.0 / torch.clamp(num_tokens, min=1)
    for model_chunk in model:
        model_chunk.scale_gradients(scaling)
```

> [!WARNING] Two numerical prerequisites when enabling `--calculate-per-token-loss`
> 1. **Large unnormalized gradient magnitudes before division**: During backpropagation and DDP `AllReduce(SUM)`, gradient buckets accumulate the unscaled sum of gradients over all global tokens (before dividing by $N_{\text{global}}$), making magnitudes orders of magnitude larger than in legacy mode. Under FP16 without FP32 gradient accumulation and reduction, dynamic loss scaling will repeatedly overflow; always pair this flag with `--accumulate-allreduce-grads-in-fp32` (`grad_reduce_in_fp32=True`).
> 2. **Never omit `finalize_model_grads_func` at step end**: If a custom training loop or external framework forgets to register `config.finalize_model_grads_func` on non-PP paths, it skips not only DP gradient synchronization (see [Root-Cause Debugging and Proof of Grad Norm Growing with DP in Non-PP Megatron](/post/megatron-non-pp-grad-norm-dp-scaling-debug)), but also the `1.0 / safe_num_tokens` scaling under `--calculate-per-token-loss`, inflating single-step gradients by tens of thousands of times.

## 4. Two High-Frequency Pitfalls: CP Multiplier Cancellation and MoE Auxiliary Loss Alignment

Once the mainline three-layer ledger is clear, real bugs rarely occur in plain DP pre-training; they show up when combining **Context Parallelism** or **MoE load-balancing auxiliary losses**.

![Numerical verification of CP=2 gradient equivalence and parallel scaling alignment for MoE aux_loss across both modes](./assets/megatron-cp-and-auxloss-scaling.svg)

### 4.1 Gradient Equivalence Under CP and Differences Between Old and New Interfaces

Consider a single sequence of length $N$ with $M = \sum_{i=1}^N m_i$ valid masked tokens and per-token losses $\ell_i$. Without CP, a single rank minimizes $\text{loss}_{\text{global}} = \frac{1}{M}\sum_{i=1}^N m_i \ell_i$, giving any shared parameter $w$ the true gradient:

$$
\nabla_w^{\text{no-CP}} = \frac{1}{M}\sum_{i=1}^{N} m_i \frac{\partial \ell_i}{\partial w}
$$

With $C$-way CP enabled, the sequence splits into $C$ disjoint index subsets $I_1, \dots, I_C$, and DDP averages across the `dp_cp` group (dividing by $C$). Using concrete numbers ($M = 8, C = 2, D = 1, G = 1$; Rank 0 holds 4 tokens each with gradient $1.0$ summing to $4$, Rank 1 holds 4 tokens each with gradient $3.0$ summing to $12$, so the no-CP ground truth is $\frac{4 + 12}{8} = 2.0$), compare the two interfaces:

1. **Legacy interface and 2-tuple callback (reduce full-sequence mean across CP first, then multiply by $C$)**:
   - In the forward pass, reducing across `cp_group` yields $\text{loss}_{\text{global}} = \frac{L_{\text{global}}}{M}$. Note that `torch.distributed.all_reduce` modifies values in place without backpropagating across ranks, so each CP rank's autograd graph connects only to its local subsequence $I_r$.
   - **Returning `loss_global` directly (missing $\times C$)**: Rank 0 backpropagates $\frac{4}{8} = 0.5$ and Rank 1 gets $\frac{12}{8} = 1.5$; after DDP averages across `dp_cp`, $\nabla w = \frac{0.5 + 1.5}{2} = 1.0$—gradients are wrongly shrunk by $C = 2\times$.
   - **Returning $\text{loss}_{\text{returned}} = \text{loss}_{\text{global}} \times C$**: Rank 0 gets $2 \times \frac{4}{8} = 1.0$ and Rank 1 gets $2 \times \frac{12}{8} = 3.0$; after DDP averages across `dp_cp`:
     $$\frac{1}{C}\sum_{r=1}^{C}\left(C \cdot \frac{1}{M}\sum_{i \in I_r} m_i \frac{\partial \ell_i}{\partial w}\right) = \frac{1}{M}\sum_{i=1}^{N} m_i \frac{\partial \ell_i}{\partial w} = \frac{1.0 + 3.0}{2} = 2.0$$
     The factor $C$ cancels DDP's $\frac{1}{C}$ exactly, matching the no-CP gradient. Meanwhile, logged `reporting_loss` is only for metrics and never goes through `.backward()`, so it must never be multiplied by $C$.
2. **Subtle boundary of mainline's 3-tuple interface (post-`3806ec275`, dividing locally by $m_r$)**:
   - When valid tokens are evenly split across CP ranks ($m_0 = m_1 = 4 = M/C$), with `calculate_per_token_loss=False`, `schedules.py` executes `output_tensor /= m_r`: Rank 0 gets $\frac{4}{4} = 1.0$, Rank 1 gets $\frac{12}{4} = 3.0$, and DDP dividing by $2$ again yields $2.0$ without an explicit `* C`.
   - **When mask density is uneven across CP ranks** (for instance, $m_0 = 1$ token with gradient $1.0$ and $m_1 = 7$ tokens each with gradient $3.0$, true mean $\frac{1 + 21}{8} = 2.75$): with `calculate_per_token_loss=False`, Rank 0 divides by $1$ to get $1.0$, Rank 1 divides by $7$ to get $3.0$, and DDP averaging produces $\frac{1.0 + 3.0}{2} = 2.00$—creating a **silent weighting bias across CP ranks**.
   - With `--calculate-per-token-loss` enabled, Rank 0 contributes unscaled sum $1.0$ (count $1$), Rank 1 contributes $21.0$ (count $7$), DDP runs pure `SUM` to get $22.0$, and `finalize_model_grads` reduces total count $1 + 7 = 8$ over `dp_cp` and multiplies by $\frac{1}{8}$, recovering $2.75$ exactly.

For logits memory optimization under CP and Zigzag / Contiguous causal shift boundaries, see [LogP Memory Optimization Under Context Parallelism and Sequence Packing](/post/verl-cp-packing-logp-memory-opt); for chunked loss backpropagation with large vocabularies and long sequences in post-training, see [RL ChunkLoss Design and Implementation](/post/rl-chunkloss-design).

### 4.2 Physical Meaning and Scaling Alignment of the MoE Load-Balancing Auxiliary Loss

Conventional MoE adopts the Switch Transformer load-balancing auxiliary loss (for replacing it with dynamic bias without an auxiliary loss, see [DeepSeek-V3 Auxiliary-Loss-Free Load Balancing](/post/deepseek-v3-auxiliary-loss-free-moe-balancing)). In Megatron-Core's `switch_load_balancing_loss_func` (`megatron/core/transformer/moe/moe_utils.py`), the local auxiliary loss on rank $r$ is:

$$
\mathcal{L}_{\text{aux}, r} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_{i, r}, \qquad f_i = \frac{\text{tokens\_per\_expert}_i}{T_{\text{seq}} \cdot K}, \qquad P_{i, r} = \frac{1}{T_{\text{seq}}} \sum_{t \in B_r} p_{t, i}
$$

Each of the three terms plays a distinct physical role:

- **$f_i$ (detached from autograd)**: The empirical routing share received by expert $i$ over the load-balancing domain (with `topk` $= K$ experts selected per token, total routing assignments equal $T_{\text{seq}} \cdot K$). Treated as a non-differentiable constant during backpropagation, it penalizes overloaded experts more heavily.
- **Multiplication by expert count $E$**: Keeps the auxiliary gradient magnitude invariant to the number of experts. At perfect balance $f_i = 1/E$, so $E \cdot f_i \equiv 1$, keeping the gradient scale on routing probabilities $p_{t,i}$ independent of $E$.
- **The $1 / T_{\text{seq}}$ in $P_{i, r}$**: Because `probs` in `router.py` covers only the local token subset $B_r$, summing across all `tp_cp` ranks yields $\sum_r P_{i, r} = \frac{1}{T_{\text{seq}}}\sum_{t} p_{t, i}$, the average probability distribution over the full sequence.

Because MoE `aux_loss` is generated inside intermediate layers rather than at the final `loss_func`, Megatron injects its gradient directly into router activations during backpropagation via `MoEAuxLossAutoScaler`. To keep the relative strength of `aux_loss` gradients on router weights invariant to parallelism, **its net parallel scaling target must always equal $\frac{1}{D \cdot G}$** (independent of TP, CP, and sequence length). Compare the guardrails under the two modes:

1. **`calculate_per_token_loss = False` (default mode)**:
   - **Why $C$ is easily missed**: Router weights are marked `sequence_parallel=True`, so local gradients across TP ranks undergo pure `SUM` inside `_allreduce_non_tensor_model_parallel_grads` (reconstructing $\sum P_{i,r}$ along TP); across CP, however, they go through DDP's `dp_cp_group` reduction, which both sums and multiplies by $\frac{1}{D \cdot C}$.
   - **Two equivalent alignment strategies**:
     - **Option 1 (shrink the statistics domain to `tp_group`, excluding CP)**: Setting `sequence_partition_group` to `tp_group` shrinks the denominator from $T_{\text{seq}}$ to $T_{\text{seq}} / C$, naturally scaling local gradients up by $C\times$ to cancel DDP's $\frac{1}{C}$. The downside is that load balancing is measured only on each CP rank's local shard.
     - **Option 2 (upstream Megatron-LM PR `#2237`, keeping `tp_cp_group`)**: To measure true load balance across the full sequence, `router.py` aggregates `tokens_per_expert` and $T_{\text{seq}}$ over `tp_cp_group`, while `schedules.py` sets `MoEAuxLossAutoScaler.set_loss_scale(loss_scale * cp_size / num_microbatches)`. Then $\frac{C}{G} \times \frac{1}{D \cdot C} = \frac{1}{D \cdot G}$, preserving full-sequence balance statistics while exactly canceling DDP's $\frac{1}{C}$.
2. **`calculate_per_token_loss = True` (global per-token normalization mode)**:
   - Here `schedules.py` sets `MoEAuxLossAutoScaler` to `loss_scale` (neither dividing by $G$ nor multiplying by $C$), DDP uses scale `1.0`, and `finalize_model_grads` multiplies every parameter's gradient—including the MoE router—by $\frac{1}{N_{\text{global}}} = \frac{1}{D \cdot G \cdot T_{\text{seq}}}$.
   - Because `switch_load_balancing_loss_func` already divided $P_{i,r}$ by $T_{\text{seq}}$, leaving it uncompensated would divide `aux_loss` gradients by $T_{\text{seq}}$ twice (shrinking them by orders of magnitude and rendering load balancing ineffective).
   - Upstream's initial fix in `87d9d2506` multiplied only by local token count `activation.shape[0]` ($T_{\text{local}}$), still under-scaling by $\text{TP} \cdot C$ whenever `TP > 1` or `CP > 1`. PR `#5047` (`9ef8a2a42`) corrected this to pre-multiply by the full reduction-group token count $T_{\text{seq}} = T_{\text{local}} \cdot \text{TP} \cdot C$ (computed dynamically on mainline in `router.py` as `aux_loss_scale_num_tokens` over `aux_loss_scale_reduce_groups`). This yields:
     $$T_{\text{seq}} \times \frac{1}{D \cdot G \cdot T_{\text{seq}}} = \frac{1}{D \cdot G}$$
     keeping the relative weight between auxiliary and main loss gradients strictly invariant across TP, CP, DP, MBS, and Dynamic CP configurations.

## 5. Production Training Verification Checklist

When building custom training scripts, integrating external RL/SFT frameworks, or upgrading Megatron-Core, run this five-step single-step numerical audit to catch hidden loss-scaling bugs before launching full runs:

1. **Single-step fixed-GBS equivalence test**: Fix the exact same variable-length masked batch and random seed, and compare global `grad_norm` and first-layer parameter gradient L2 norm between `(DP=1, CP=1, G=4)` and `(DP=2, CP=2, G=1)`. With `--calculate-per-token-loss` and `--accumulate-allreduce-grads-in-fp32` enabled, relative error should sit at floating-point reduction noise (typically $< 10^{-4}$). Integer-multiple discrepancies (e.g., $2\times$ or $4\times$) point straight to duplicate `* cp_size` in `loss_func` or DDP missing `gradient_scaling_factor = 1.0`.
2. **Audit `loss_func` return signature and communication boundaries**: Verify custom `loss_func` returns the 3-tuple `(loss_sum, local_num_tokens, report_dict)` with no extra `cp_group` reductions or `* cp_size` multiplications inside (if keeping a legacy 2-tuple callback, verify `schedules.py`'s 2-tuple branch applies `* cp_group_size`).
3. **Require `--calculate-per-token-loss` for SFT / Packing / Masked CP**: Whenever valid token counts vary across microbatches or CP ranks, enable `--calculate-per-token-loss`, disable `--ddp-average-in-collective`, and confirm `grad_reduce_in_fp32=True` so buckets do not overflow before step-end division.
4. **Isolate and verify auxiliary loss (MoE / MTP / DSA) gradient scale**: Run a 1-step unit test with only `aux_loss` active (main loss weight `0`), sweep `TP`, `CP`, `MBS`, and `calculate_per_token_loss`, and confirm router weight gradients remain invariant.
5. **Verify `finalize_model_grads_func` registration**: In non-PP setups or wrappers around Megatron-Core, assert `config.finalize_model_grads_func is not None` at startup so step-end gradient sync and `1 / N_global` scaling cannot be silently skipped.

## References

1. NVIDIA. **[NVIDIA/Megatron-LM Source Repository (main@83f0d8652)](https://github.com/NVIDIA/Megatron-LM/tree/83f0d8652fffd7785593d1db3fb5b126dbf01580)**. GitHub, 2026. — Upstream source baseline used to verify `losses.py`, `schedules.py`, `distributed_data_parallel.py`, `finalize_model_grads.py`, `moe_utils.py`, and `router.py`.
2. NVIDIA/Megatron-LM Commits **[796ac33d1](https://github.com/NVIDIA/Megatron-LM/commit/796ac33d1)** & **[65a91fa02](https://github.com/NVIDIA/Megatron-LM/commit/65a91fa02)** (2023-10-14). — Original Context Parallelism implementation introducing cross-CP reduction and `* cp_size` compensation in `loss_func`.
3. NVIDIA/Megatron-LM Commits **[adfa873d9](https://github.com/NVIDIA/Megatron-LM/commit/adfa873d9)** (2024-04-29), **[795b45cc0](https://github.com/NVIDIA/Megatron-LM/commit/795b45cc0)** (2024-05-10) & **[a4b31f223](https://github.com/NVIDIA/Megatron-LM/commit/a4b31f223)** (2024-06-04). — Key commits introducing the 3-tuple `loss_func`, `--calculate-per-token-loss`, and `--ddp-average-in-collective`.
4. NVIDIA/Megatron-LM Commits **[5946e24b3](https://github.com/NVIDIA/Megatron-LM/commit/5946e24b3)** (2025-03-08), **[87d9d2506](https://github.com/NVIDIA/Megatron-LM/commit/87d9d2506)** (2025-04-02), **[3806ec275](https://github.com/NVIDIA/Megatron-LM/commit/3806ec275)** (2025-04-30) & **[PR #2237](https://github.com/NVIDIA/Megatron-LM/pull/2237)** (2025-12-07). — Fixes double-scaling by $C$ under `per_token_loss + CP`, removes cross-rank communication from `loss_func`, and aligns MoE `aux_loss` scaling under CP and per-token normalization.
5. NVIDIA/Megatron-LM Pull Requests **[#3159](https://github.com/NVIDIA/Megatron-LM/pull/3159)**, **[#5047](https://github.com/NVIDIA/Megatron-LM/pull/5047)**, **[#5798](https://github.com/NVIDIA/Megatron-LM/pull/5798)**, **[#8532](https://github.com/NVIDIA/Megatron-LM/pull/8532)** & **[#9052](https://github.com/NVIDIA/Megatron-LM/pull/9052)** (2026). — 2026 mainline hardening for MTP, MoE `aux_loss`/`z_loss` under `TP > 1`, sequence-level `seq_aux_loss`, FP32-view low-precision scaling, and FSDP expert gradient scaling.
6. William Fedus, Barret Zoph, Noam Shazeer. **[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)**. JMLR / arXiv:2101.03961, 2021. — Defines the classic MoE load-balancing auxiliary loss formula adopted by Megatron-Core's `switch_load_balancing_loss_func`.
7. Zihan Qiu, Zeyu Huang, Bo Zheng, et al. **[Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873)**. arXiv:2501.11873, 2025. — Analyzes how global-batch load-balancing loss and statistics domain choice impact MoE specialization, directly corresponding to Megatron-Core's `global_aux_loss`.
