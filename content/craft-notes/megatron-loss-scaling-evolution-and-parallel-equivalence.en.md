---
title: "Loss Computation and Gradient Scaling in Megatron-LM: Three-Layer Multiplier Verification and Parallel Equivalence"
subtitle: "Variable-length microbatch gradient bias, five upstream revisions across loss_func, schedules, and DDP, CP multiplier cancellation, and MoE auxiliary loss alignment"
keywords: ["Megatron", "Context Parallelism", "Gradient Scaling", "MoE", "Debugging"]
summary: "In Megatron-LM, token loss scaling spans three layers: loss_func, pipeline schedules, and DDP reduction. Based on NVIDIA/Megatron-LM commits from 2019 through 2026, this article examines five generations of scaling mechanics, verifies the three-layer multipliers, and derives Context Parallelism cancellation and MoE auxiliary loss alignment."
sourceUpdated: "2026-12-29"
---

On a single device, computing batch cross-entropy loss takes one `.mean()` call. With multi-dimensional parallelism and gradient accumulation, that averaging splits across four places: `loss_func`, `schedules.py`, `DistributedDataParallel`, and `finalize_model_grads`. Adding or omitting one factor at any layer raises no error, yet it shifts the effective learning rate, variable-length token weights, or auxiliary loss strength.

This article starts with a two-microbatch variable-length example showing how legacy averaging distorts gradients. It then traces five generations of scaling changes in `NVIDIA/Megatron-LM` (verified at `main` commit `83f0d8652`, 2026-12-21) and verifies the three-layer multipliers. Finally, it derives Context Parallelism (CP) cancellation and MoE auxiliary loss (`aux_loss`) alignment, followed by a single-step verification checklist.

## 1. Why Distributed Loss Cannot Rely on a Plain `.mean()`

### 1.1 Gradient Weights Under Sample-Level and Token-Level Averaging

On one device without parallelism, each valid token has cross-entropy loss $\ell_i$ and mask $m_i \in \{0, 1\}$. Training code uses two aggregation conventions.

Sample-level averaging averages valid tokens within each sample first, then averages across all samples in the batch. Individual tokens in shorter samples receive higher weight than tokens in longer samples.

Token-level averaging sums losses across all valid tokens in the batch and divides by the global valid token count. Every valid token contributes equal weight to parameter updates.

Backpropagation uses only partial derivatives of the loss with respect to parameters. The scalar loss value itself never enters the optimizer step. Regardless of where divisions occur, loss aggregation sets the scaling factor on each token gradient $\mathbf{g}_i = \nabla_w \ell_i$.

When training adds gradient accumulation steps $G$ (`num_microbatches`), data parallelism $D$ (`dp_size`), and context parallelism $C$ (`cp_size`), three layers coordinate the gradient update.

First, `loss_func` computes local cross-entropy, counts valid tokens, and builds logging tensors. Second, `schedules.py` chains forward and backward passes across $G$ microbatches and decides whether to scale per microbatch or defer scaling to step end. Third, `DDP` and `finalize_model_grads` reduce gradient buckets across `dp_cp` and, when global per-token normalization is active, multiply gradients by the inverse global token count.

### 1.2 Two-Microbatch Variable-Length Example: Why Short Microbatches Get 5x Weight

Consider one device ($D = 1, C = 1$) accumulating $G = 2$ microbatches. Under SFT response masking or tail blocks in sequence packing, valid token counts differ sharply across microbatches:

- Microbatch 1 (MB1) has $n_1 = 2$ valid tokens with losses $[2.0, 4.0]$, giving a local sum of $6.0$ and a mean of $3.0$.
- Microbatch 2 (MB2) has $n_2 = 10$ valid tokens, each with loss $1.2$, giving a local sum of $12.0$ and a mean of $1.2$.

The global batch contains $N_{\text{global}} = 2 + 10 = 12$ valid tokens. Its true per-token mean loss is:

$$
\mathcal{L}_{\text{token}} = \frac{6.0 + 12.0}{2 + 10} = 1.50
$$

Compare the two gradient accumulation modes.

Under legacy microbatch averaging (`calculate_per_token_loss = False`), each microbatch divides by its local valid token count, and the scheduler then divides by $G = 2$:

- Each token in MB1 gets gradient weight $\frac{1}{n_1} \times \frac{1}{G} = \frac{1}{2} \times \frac{1}{2} = \frac{1}{4} = 0.25$.
- Each token in MB2 gets gradient weight $\frac{1}{n_2} \times \frac{1}{G} = \frac{1}{10} \times \frac{1}{2} = \frac{1}{20} = 0.05$.
- The effective loss becomes $\frac{3.0 + 1.2}{2} = 2.10$, which sits $+40\%$ above $1.50$. **Each token in MB1 receives $5\times$ the gradient weight of a token in MB2**.

Under global per-token normalization (`calculate_per_token_loss = True`), neither microbatch divides locally. Backpropagation accumulates unscaled gradients from raw sums $6.0$ and $12.0$, and step end scales once by $\frac{1}{2 + 10} = \frac{1}{12} \approx 0.0833$. All 12 valid tokens receive identical weight.

![Numerical comparison of per-token gradient weights under legacy microbatch averaging vs. global per-token normalization for two variable-length microbatches](./assets/megatron-sample-vs-token-loss-bias.svg)

In early fixed-length pre-training without masks, every microbatch held `micro_batch_size * seq_length` valid tokens, so $\frac{1}{n_k \cdot G} = \frac{1}{N_{\text{global}}}$ held by coincidence. Once SFT masks, padding, or variable-length sequence packing enter training, valid token counts vary across microbatches, and legacy averaging amplifies gradient noise from short microbatches.

## 2. Five Generations of Loss and Gradient Scaling in Megatron-LM

Commit history in `NVIDIA/Megatron-LM` spans six core files: `pretrain_gpt.py`, `megatron/training/losses.py`, `megatron/core/pipeline_parallel/schedules.py`, `megatron/core/distributed/distributed_data_parallel.py`, `megatron/core/distributed/finalize_model_grads.py`, and `megatron/core/transformer/moe/router.py`. Loss computation and gradient scaling went through five structural generations.

![Five-generation evolution timeline of loss computation and gradient scaling in NVIDIA/Megatron-LM from 2019 through 2026](./assets/megatron-loss-evolution-timeline.svg)

| Generation | Timeline & Verified Anchors | Trigger | Interface & Three-Layer Scaling Changes |
| :--- | :--- | :--- | :--- |
| **Gen 1: Classic Microbatch Averaging** | 2019–2023.10 | Simplest scheme for fixed-length pre-training | `loss_func` returns 2-tuple microbatch mean, `schedules` divides by $G$, DDP divides by $D$ |
| **Gen 2: CP Group & Multiplier Compensation** | 2023.10 (`4c0daab17`, `796ac33d1`, `65a91fa02`) | Long-sequence Context Parallelism expands DDP reduction domain to `dp_cp` | `loss_func` averages across `cp_group` then multiplies by $C$, logged scalar omits $C$ |
| **Gen 3: Global Per-Token Normalization** | 2024.04–06 (`adfa873d9`, `795b45cc0`, `a4b31f223`) | Fix variable-length/masked gradient imbalance and BF16 reduction precision | Upgrades to 3-tuple return, adds `--calculate-per-token-loss` and `--ddp-average-in-collective` |
| **Gen 4: Comm-Free `loss_func` & Cross-Feature Fixes** | 2025.03–12 (`5946e24b3`, `87d9d2506`, `3806ec275`, `1aef9f8ef`, PR `#2237`) | Exposes `per_token_loss + CP` double-scaling by $C$, per-microbatch sync overhead, and MoE `aux_loss` mismatch | Removes CP/DP `AllReduce` from `loss_func`, reduces `num_tokens` and logs over `dp_cp` at step end, fixes MoE scaling |
| **Gen 5: 2026 Mainline Refinements & Hardening** | 2026.02–12 (PR `#3159`, `#5047`, `#5798`, `#8532`, `#9052`, `main@83f0d8652`) | MTP/DSA/Dynamic CP/FSDP expansion and low-precision edge cases | Extracts `losses.py` with `rerun` checks, fixes `TP > 1` `aux_loss` and 0-D scalar low-precision underflow |

### 2.1 Generations 1 and 2: Fixed-Length Averaging and CP Multiplier Compensation (2019–2023.10)

Before October 2023, `loss_func` in `pretrain_gpt.py` took only a few lines. It computed `loss = sum(losses * loss_mask) / loss_mask.sum()` and returned the 2-tuple `(loss, {'lm loss': averaged_loss[0]})`. Next, `schedules.py` divided by `num_microbatches`, and DDP scaled gradients by `1.0 / dp_size` before reduction.

On October 5, 2023, upstream merged Context Parallelism in `4c0daab17`. On October 14, 2023, `796ac33d1` added sequence splitting and the CP loss path to `pretrain_gpt.py`. Because $C$ CP ranks split one sequence while holding identical weight replicas, Megatron expanded DDP reduction from `dp_group` to `dp_cp_group`. The default DDP scaling factor changed to $1 / (D \cdot C)$.

If `loss_func` reduced across `cp_group` to compute `loss_global` and returned it unchanged, DDP reduction over `dp_cp_group` would divide by $C$ again and shrink gradients by $C\times$. Commit `796ac33d1` changed the return value to `return loss * args.context_parallel_size, {'lm loss': averaged_loss[0]}`. Multiplying the backward scalar by $C$ cancels DDP's $1/C$, while `averaged_loss` stays unscaled for logging.

A same-day commit (`65a91fa02`) fixed a subtle autograd bug. It replaced `torch.tensor([...])` with `torch.cat([sum.view(1), cnt.view(1)])` so packing the loss sum and token count would not create a detached leaf tensor.

### 2.2 Generation 3: Adding `--calculate-per-token-loss` and In-Collective Averaging (2024.04–06)

On April 29, 2024, commit `adfa873d9` (*Fix Cross Entropy Loss Averaging*) changed the loss contract. `loss_func` switched to a 3-tuple `(loss_sum, num_tokens, reporting_dict)` with no internal division. Meanwhile, `finalize_model_grads` added a `num_tokens` parameter to broadcast counts across PP and call `model_chunk.scale_gradients(1.0 / num_tokens)` once at step end.

On May 10, 2024, `795b45cc0` (*Put Per-Token-Cross-Entropy calculation behind an argument*) placed this path behind `--calculate-per-token-loss`, defaulting to `False` for legacy pre-training compatibility. `schedules.py` checked `len(outputs) == 3` versus `len(outputs) == 2` to support both signatures.

On June 4, 2024, `a4b31f223` added `--ddp-average-in-collective`. When `calculate_per_token_loss` is off and gradient buckets use BF16 or FP16, pre-multiplying by $1/(D \cdot C)$ before summing risks underflow at large DP sizes. With this flag enabled, Megatron delegates division to NCCL `ReduceOp.AVG`. Non-expert buckets set their pre-scale to `1.0`. MoE expert parameters run `AVG` only over `expt_dp_group` of size $E_{\text{dp}} = D \cdot C / \text{EP}$, so they pre-multiply by `edp_size / dp_cp_size` to preserve the net $1 / (D \cdot C)$ factor.

### 2.3 Generation 4: Cross-Feature Bug Fixes and Removing Cross-Rank Communication from `loss_func` (2025.03–12)

Combining the new flag with CP and MoE exposed three cross-feature bugs in 2025 and drove upstream to remove communication from `loss_func`.

#### Double-Scaling by $C$ Under `per_token_loss` and CP (`5946e24b3`)

Legacy `pretrain_gpt.py` unconditionally returned `loss[0] * args.context_parallel_size`. With `--calculate-per-token-loss` active, DDP already set its scale factor to `1.0` and stopped dividing by $C$, yet `loss_func` still multiplied by $C$. Gradients grew by $C\times$.

On March 8, 2025, `5946e24b3` moved `* cp_size` out of `loss_func` and into the `not config.calculate_per_token_loss` branch of `schedules.py`. It also changed `loss[0]` to `loss[0].clone()` to satisfy the `._base is None` check in `deallocate_output_tensor`. In addition, DDP initialization added an assertion forbidding `calculate_per_token_loss=True` with `average_in_collective=True`.

#### Removing Cross-Rank Communication From `loss_func` (`3806ec275` and `1aef9f8ef`)

Inside tight accumulation loops, `loss_func` issued two small `AllReduce` calls (`cp_group` and `dp_group`) on every microbatch. Those calls slowed step times and coupled scaling into user callbacks. On April 30, 2025, `3806ec275` removed all communication from `loss_func`. Each rank now returns only its local shard sum `loss_r` and local valid token count `num_tokens_r`.

When `calculate_per_token_loss=False`, `schedules.py` executes `output_tensor /= num_tokens` without multiplying by `cp_size`. Because the local shard holds $M/C$ tokens, local division already includes the $\times C$ factor (verified in Section 4). On September 9, 2025, `1aef9f8ef` changed that line to `output_tensor /= torch.clamp(num_tokens, min=1)` to avoid divide-by-zero `NaN`s on fully masked microbatches.

When `calculate_per_token_loss=True`, `finalize_model_grads` expands `num_tokens` reduction from `dp_group` to `dp_cp_group` and computes the global token count once at step end. Logged `reporting_loss` also defers to the end of `train_step` for a single reduction across `dp_cp_group`.

#### Two Scaling Fixes for MoE `aux_loss` (`87d9d2506` and PR `#2237`)

On April 2, 2025, `87d9d2506` fixed a double-division bug where `finalize_model_grads` divided `aux_loss` gradients by the token count a second time under `--calculate-per-token-loss`. On December 7, 2025, PR `#2237` (`f6e0d425a`) fixed the opposite branch, where `MoEAuxLossAutoScaler` omitted `cp_size` when `calculate_per_token_loss` was off and CP was active.

### 2.4 Generation 5: 2026 Mainline Refinements and Low-Precision Hardening (`main@83f0d8652`)

On `NVIDIA/Megatron-LM` mainline as of December 21, 2026 (commit `83f0d8652`), this design covers multi-token prediction (MTP), dynamic context parallelism (Dynamic CP), and low-precision gradient buckets.

#### Standalone Loss Entrypoint and Rerun Checks

`pretrain_gpt.py` no longer defines `loss_func` inline. It calls `language_model_loss` in `megatron/training/losses.py`, which performs pure local tensor math with zero communication. An outer `_checked_loss` wrapper connects to `rerun_state_machine` to catch NaN, Inf, and spiky-loss steps.

#### Auxiliary Loss Alignment for MoE, MTP, and DSA

PR `#3159` (`a22c40e8d`, 2026-02-18) and PR `#7498` (`1a82f514b`, 2026-11-16) aligned MTP normalization under `per_token_loss` and CP, while PR `#3459` added a dedicated `mtp_grad_scale_func`.

For MoE, PR `#5047` (`9ef8a2a42`, 2026-06-03) added the missing `tp_cp_group.size()` factor to `aux_loss` and `z_loss` under `TP > 1` sequence parallelism. PR `#5798` (`e3fe5508c`, 2026-07-17) removed the `1/MBS` scaling bias in sequence-level `seq_aux_loss`. For Dynamic CP, mainline reduces valid token counts dynamically over `aux_loss_scale_reduce_groups` instead of multiplying by a static `group_size`.

#### CUDA Graph Safety and Low-Precision Numerics

`finalize_model_grads.py` replaced the host-device-syncing `if num_tokens > 0:` branch with `safe_num_tokens = torch.clamp(num_tokens, min=1)`.

PR `#8532` (`53015a0d7`, 2026-10-28) fixed 0-D scalar underflow when multiplying `1.0 / safe_num_tokens` into FP16 or BF16 gradient buckets. Because PyTorch does not promote 0-D scalars, mainline uses a 1-element view to preserve FP32 multiplication. PR `#9052` (`66197eddf`, 2026-11-13) added the residual `edp_size / dp_cp_size` expert scale factor for Megatron-FSDP under `average_in_collective=True`. `finalize_model_grads.py` also supports Megatron-FSDP v2 and Generalized Tensor Parallelism (`dp_cp_gtp_remat`).

## 3. Three-Layer Multiplier Verification: `calculate_per_token_loss` Off vs. On

Tracing the full forward-backward path on mainline `83f0d8652` shows how `calculate_per_token_loss=False` and `True` hand off scaling across four stages.

![End-to-end comparison of three-layer multipliers in Megatron-LM with calculate_per_token_loss disabled vs. enabled](./assets/megatron-three-layer-loss-scaling.svg)

### 3.1 Layer-by-Layer Multiplier Table

Let data parallelism be $D$, context parallelism be $C$, and microbatch count be $G$. On `dp_cp` rank $(d, c)$ at microbatch $k$, let $n_{d,c,k}$ be the local valid token count and $L_{d,c,k} = \sum_{i \in I_{d,c,k}} \ell_i$ be the local loss sum. The global valid token count is:

$$
N_{\text{global}} = \sum_{d=1}^{D} \sum_{c=1}^{C} \sum_{k=1}^{G} n_{d,c,k}
$$

The table below lists all four stage multipliers for mainline's 3-tuple `language_model_loss`:

| Execution Stage | Source Location (`main@83f0d8652`) | `calculate_per_token_loss = False` | `calculate_per_token_loss = True` |
| :--- | :--- | :---: | :---: |
| **Layer 1: `loss_func`** | `megatron/training/losses.py` | Returns local sums $(L_r, n_r)$, factor $= 1$ | Returns local sums $(L_r, n_r)$, factor $= 1$ |
| **Layer 2: `forward_step_calc_loss`** | `megatron/core/pipeline_parallel/schedules.py` | Multiplies by $\dfrac{1}{\max(n_r, 1) \cdot G}$ | Multiplies by $1$, accumulates `total_num_tokens` across $G$ microbatches |
| **Layer 3: DDP Bucket Reduction** | `megatron/core/distributed/distributed_data_parallel.py` | Reduces over `dp_cp` and multiplies by $\dfrac{1}{D \cdot C}$ (or `AVG`) | Sets `gradient_scaling_factor = 1.0` (pure `SUM`, `AVG` disallowed) |
| **Layer 4: `finalize_model_grads`** | `megatron/core/distributed/finalize_model_grads.py` | `num_tokens=None`, skips scaling | Broadcasts across PP, reduces $N_{\text{global}}$ over `dp_cp`, scales by $\dfrac{1}{\max(N_{\text{global}}, 1)}$ |
| **Net Per-Token Gradient Factor** | End-to-end product | $\dfrac{1}{n_{d,c,k} \cdot G \cdot D \cdot C}$ | $\dfrac{1}{N_{\text{global}}}$ |

When every microbatch, DP rank, and CP rank holds the same valid token count ($n_{d,c,k} \equiv n_0$), $N_{\text{global}} = D \cdot C \cdot G \cdot n_0$, and both modes give identical net multipliers:

$$
\frac{1}{n_0 \cdot G \cdot D \cdot C} = \frac{1}{N_{\text{global}}}
$$

Whenever any two microbatches or CP ranks differ in valid token count, leaving `calculate_per_token_loss` off gives tokens different denominators $n_{d,c,k} \cdot G \cdot D \cdot C$. Turning `calculate_per_token_loss` on assigns the same denominator $N_{\text{global}}$ to every valid token.

### 3.2 Core Source Code Skeleton

The two condensed skeletons below come from `NVIDIA/Megatron-LM` mainline `83f0d8652` and retain the control flow and symbol names. The first shows forward loss and microbatch scheduling in `losses.py` and `schedules.py`:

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

The second shows DDP bucket scaling in `distributed_data_parallel.py` and step-end global normalization in `finalize_model_grads.py`:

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
> During backpropagation and DDP `AllReduce(SUM)`, gradient buckets hold the unscaled gradient sum across all global tokens before division by $N_{\text{global}}$. Magnitudes are orders of magnitude larger than in legacy mode. Under FP16 without FP32 accumulation and reduction, dynamic loss scaling will repeatedly overflow. Always enable `--accumulate-allreduce-grads-in-fp32` (`grad_reduce_in_fp32=True`).
>
> If a custom training loop or wrapper omits `config.finalize_model_grads_func` on non-PP paths, it skips both DP gradient synchronization (see [Root-Cause Debugging and Proof of Grad Norm Growing with DP in Non-PP Megatron](/post/megatron-non-pp-grad-norm-dp-scaling-debug)) and the `1.0 / safe_num_tokens` scaling. Single-step gradients then grow by tens of thousands of times. Assert that this callback is non-null at startup.

## 4. Two High-Frequency Boundaries: CP Multiplier Cancellation and MoE Auxiliary Loss Alignment

Scaling bugs rarely appear in plain DP pre-training. They surface when combining **Context Parallelism** or **MoE load-balancing auxiliary losses**.

![Numerical verification of CP=2 gradient equivalence and parallel scaling alignment for MoE aux_loss across both modes](./assets/megatron-cp-and-auxloss-scaling.svg)

### 4.1 Gradient Equivalence Under CP and Interface Differences

Consider a sequence of length $N$ with $M = \sum_{i=1}^N m_i$ valid tokens and per-token losses $\ell_i$. Without CP, a single rank minimizes $\text{loss}_{\text{global}} = \frac{1}{M}\sum_{i=1}^N m_i \ell_i$, giving any shared parameter $w$ the gradient:

$$
\nabla_w^{\text{no-CP}} = \frac{1}{M}\sum_{i=1}^{N} m_i \frac{\partial \ell_i}{\partial w}
$$

With $C$-way CP enabled, the sequence splits into $C$ disjoint subsets $I_1, \dots, I_C$. DDP then averages across `dp_cp`, dividing by $C$.

To compare both interfaces numerically, set $M = 8, C = 2, D = 1, G = 1$. Rank 0 holds 4 tokens each with gradient $1.0$ (sum $4$), and Rank 1 holds 4 tokens each with gradient $3.0$ (sum $12$). The no-CP reference gradient is $\frac{4 + 12}{8} = 2.0$.

#### Legacy 2-Tuple Interface: Reduce Mean Across CP, Then Multiply by $C$

In the forward pass, reducing across `cp_group` computes $\text{loss}_{\text{global}} = \frac{L_{\text{global}}}{M}$. `torch.distributed.all_reduce` updates values in place without backpropagating across ranks, so each CP rank's autograd graph links only to its local subset $I_r$.

If the callback returns `loss_global` without multiplying by $C$, Rank 0 backpropagates $\frac{4}{8} = 0.5$ and Rank 1 gets $\frac{12}{8} = 1.5$. After DDP averages across `dp_cp`, $\nabla w = \frac{0.5 + 1.5}{2} = 1.0$, shrinking gradients by $C = 2\times$.

When the callback returns $\text{loss}_{\text{returned}} = \text{loss}_{\text{global}} \times C$, Rank 0 gets $2 \times \frac{4}{8} = 1.0$ and Rank 1 gets $2 \times \frac{12}{8} = 3.0$. After DDP averages across `dp_cp`:

$$
\frac{1}{C}\sum_{r=1}^{C}\left(C \cdot \frac{1}{M}\sum_{i \in I_r} m_i \frac{\partial \ell_i}{\partial w}\right) = \frac{1}{M}\sum_{i=1}^{N} m_i \frac{\partial \ell_i}{\partial w} = \frac{1.0 + 3.0}{2} = 2.0
$$

The factor $C$ cancels DDP's $\frac{1}{C}$ exactly and matches the no-CP gradient. Because `reporting_loss` is only logged and never enters `.backward()`, never multiply it by $C$.

#### Mainline 3-Tuple Interface: Uneven Mask Boundary Under Local Division

In the post-`3806ec275` 3-tuple interface, when valid tokens split evenly ($m_0 = m_1 = 4 = M/C$) and `calculate_per_token_loss=False`, `schedules.py` executes `output_tensor /= m_r`. Rank 0 gets $\frac{4}{4} = 1.0$, Rank 1 gets $\frac{12}{4} = 3.0$, and DDP divides by $2$ to produce $2.0$ without an explicit `* C`.

If mask density is uneven across CP ranks, local division introduces bias. Suppose Rank 0 has $m_0 = 1$ token with gradient $1.0$ and Rank 1 has $m_1 = 7$ tokens each with gradient $3.0$, giving a true mean of $\frac{1 + 21}{8} = 2.75$. With `calculate_per_token_loss=False`, Rank 0 divides by $1$ to get $1.0$ and Rank 1 divides by $7$ to get $3.0$. DDP averages them to $\frac{1.0 + 3.0}{2} = 2.00$, biasing weights across CP ranks.

With `--calculate-per-token-loss` enabled, Rank 0 contributes unscaled sum $1.0$ (count $1$) and Rank 1 contributes $21.0$ (count $7$). DDP executes pure `SUM` to produce $22.0$, and `finalize_model_grads` reduces total count $1 + 7 = 8$ over `dp_cp` and multiplies by $\frac{1}{8}$ to recover $2.75$ exactly.

For logits memory optimization under CP and Zigzag or Contiguous causal shift boundaries, see [LogP Memory Optimization Under Context Parallelism and Sequence Packing](/post/verl-cp-packing-logp-memory-opt). For chunked loss backpropagation with large vocabularies in post-training, see [RL ChunkLoss Design and Implementation](/post/rl-chunkloss-design).

### 4.2 Physical Meaning and Scaling Alignment of the MoE Load-Balancing Auxiliary Loss

Conventional MoE uses the Switch Transformer load-balancing auxiliary loss (for dynamic bias without an auxiliary loss, see [DeepSeek-V3 Auxiliary-Loss-Free Load Balancing](/post/deepseek-v3-auxiliary-loss-free-moe-balancing)). In Megatron-Core's `switch_load_balancing_loss_func` (`megatron/core/transformer/moe/moe_utils.py`), the local auxiliary loss on rank $r$ is:

$$
\mathcal{L}_{\text{aux}, r} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_{i, r}, \qquad f_i = \frac{\text{tokens\_per\_expert}_i}{T_{\text{seq}} \cdot K}, \qquad P_{i, r} = \frac{1}{T_{\text{seq}}} \sum_{t \in B_r} p_{t, i}
$$

Each term serves a specific role.

The first term, $f_i$, is detached from autograd and measures the empirical routing share of expert $i$ over the statistics domain. With `topk` $= K$ experts per token, total routing assignments equal $T_{\text{seq}} \cdot K$. During backpropagation, $f_i$ acts as a constant weight that penalizes overloaded experts more heavily.

The second term multiplies by expert count $E$ to keep gradient magnitudes invariant to $E$. At exact balance, $f_i = 1/E$ and $E \cdot f_i \equiv 1$, so routing probability gradients stay at the same scale regardless of $E$.

The third term divides $P_{i, r}$ by $T_{\text{seq}}$. Because `probs` in `router.py` covers only local subset $B_r$, summing across `tp_cp` ranks yields $\sum_r P_{i, r} = \frac{1}{T_{\text{seq}}}\sum_{t} p_{t, i}$, the full-sequence mean routing distribution.

MoE `aux_loss` originates in intermediate layers rather than in the final `loss_func`. Megatron injects its gradient into router activations via `MoEAuxLossAutoScaler`. To keep `aux_loss` gradients invariant to parallelism, **the net parallel scaling factor must equal $\frac{1}{D \cdot G}$**. This target does not depend on TP, CP, or sequence length.

#### `calculate_per_token_loss = False` (Default Mode)

Router weights carry `sequence_parallel=True`. Local gradients across TP ranks undergo pure `SUM` in `_allreduce_non_tensor_model_parallel_grads` to reconstruct $\sum P_{i,r}$ along TP. Across CP, however, DDP reduces over `dp_cp_group`, which sums and multiplies by $\frac{1}{D \cdot C}$. Without compensation, gradients lose a factor of $C$.

Two equivalent fixes address this mismatch. Option 1 sets `sequence_partition_group` to `tp_group` (excluding CP). The local denominator shrinks from $T_{\text{seq}}$ to $T_{\text{seq}} / C$, increasing local gradients by $C\times$ to cancel DDP's $\frac{1}{C}$. However, load balancing then measures only each CP rank's local shard.

Option 2 is upstream Megatron-LM PR `#2237`, which keeps `tp_cp_group`. `router.py` aggregates `tokens_per_expert` and $T_{\text{seq}}$ over `tp_cp_group`, while `schedules.py` calls `MoEAuxLossAutoScaler.set_loss_scale(loss_scale * cp_size / num_microbatches)`. The product $\frac{C}{G} \times \frac{1}{D \cdot C} = \frac{1}{D \cdot G}$ preserves full-sequence balance statistics and cancels DDP's $\frac{1}{C}$.

#### `calculate_per_token_loss = True` (Global Per-Token Normalization)

In this mode, `schedules.py` sets `MoEAuxLossAutoScaler` to `loss_scale` without dividing by $G$ or multiplying by $C$, and DDP uses scale `1.0`. At step end, `finalize_model_grads` multiplies all parameter gradients, including the MoE router, by $\frac{1}{N_{\text{global}}} = \frac{1}{D \cdot G \cdot T_{\text{seq}}}$.

Because `switch_load_balancing_loss_func` already divided $P_{i,r}$ by $T_{\text{seq}}$, skipping compensation divides `aux_loss` gradients by $T_{\text{seq}}$ twice. That shrinks them by orders of magnitude and disables load balancing.

Upstream's first fix in `87d9d2506` multiplied only by local token count `activation.shape[0]` ($T_{\text{local}}$), leaving gradients under-scaled by $\text{TP} \cdot C$ when `TP > 1` or `CP > 1`. PR `#5047` (`9ef8a2a42`) corrected this to pre-multiply by the full reduction-group token count $T_{\text{seq}} = T_{\text{local}} \cdot \text{TP} \cdot C$. Mainline `router.py` computes this dynamically as `aux_loss_scale_num_tokens` over `aux_loss_scale_reduce_groups`, yielding:

$$
T_{\text{seq}} \times \frac{1}{D \cdot G \cdot T_{\text{seq}}} = \frac{1}{D \cdot G}
$$

The relative gradient weight between auxiliary and main losses remains invariant across TP, CP, DP, MBS, and Dynamic CP.

## 5. Production Training Verification Checklist

When writing custom training scripts, integrating external RL/SFT frameworks, or upgrading Megatron-Core, run these five single-step numerical checks before launching full jobs:

1. Fix one variable-length masked batch and seed, then compare global `grad_norm` and first-layer gradient L2 norm between `(DP=1, CP=1, G=4)` and `(DP=2, CP=2, G=1)`. With `--calculate-per-token-loss` and `--accumulate-allreduce-grads-in-fp32` enabled, relative error should stay at floating-point reduction noise (typically $< 10^{-4}$). Integer-multiple gaps (such as $2\times$ or $4\times$) indicate duplicate `* cp_size` in `loss_func` or a missing `gradient_scaling_factor = 1.0` in DDP.
2. Verify that custom `loss_func` returns the 3-tuple `(loss_sum, local_num_tokens, report_dict)` with no extra `cp_group` reduction or `* cp_size` factor inside. If keeping a legacy 2-tuple callback, confirm that `schedules.py` applies `* cp_group_size` on the 2-tuple branch.
3. Enable `--calculate-per-token-loss` and disable `--ddp-average-in-collective` whenever valid token counts differ across microbatches or CP ranks (SFT, Packing, or Masked CP). Confirm `grad_reduce_in_fp32=True` so gradient buckets do not overflow before step-end division.
4. Run a 1-step unit test with only `aux_loss` active and main loss weight set to `0`. Sweep `TP`, `CP`, `MBS`, and `calculate_per_token_loss`, then verify that MoE, MTP, or DSA router gradients stay invariant.
5. Assert `config.finalize_model_grads_func is not None` at startup in non-PP runs or Megatron-Core wrappers so step-end gradient sync and `1 / N_global` scaling are never skipped without error.

## References

1. NVIDIA. **[NVIDIA/Megatron-LM Source Repository (main@83f0d8652)](https://github.com/NVIDIA/Megatron-LM/tree/83f0d8652fffd7785593d1db3fb5b126dbf01580)**. GitHub, 2026. — Upstream source baseline used to verify `losses.py`, `schedules.py`, `distributed_data_parallel.py`, `finalize_model_grads.py`, `moe_utils.py`, and `router.py`.
2. NVIDIA/Megatron-LM Commits **[796ac33d1](https://github.com/NVIDIA/Megatron-LM/commit/796ac33d1)** & **[65a91fa02](https://github.com/NVIDIA/Megatron-LM/commit/65a91fa02)** (2023-10-14). — Original Context Parallelism implementation introducing cross-CP reduction and `* cp_size` compensation in `loss_func`.
3. NVIDIA/Megatron-LM Commits **[adfa873d9](https://github.com/NVIDIA/Megatron-LM/commit/adfa873d9)** (2024-04-29), **[795b45cc0](https://github.com/NVIDIA/Megatron-LM/commit/795b45cc0)** (2024-05-10) & **[a4b31f223](https://github.com/NVIDIA/Megatron-LM/commit/a4b31f223)** (2024-06-04). — Key commits introducing the 3-tuple `loss_func`, `--calculate-per-token-loss`, and `--ddp-average-in-collective`.
4. NVIDIA/Megatron-LM Commits **[5946e24b3](https://github.com/NVIDIA/Megatron-LM/commit/5946e24b3)** (2025-03-08), **[87d9d2506](https://github.com/NVIDIA/Megatron-LM/commit/87d9d2506)** (2025-04-02), **[3806ec275](https://github.com/NVIDIA/Megatron-LM/commit/3806ec275)** (2025-04-30) & **[PR #2237](https://github.com/NVIDIA/Megatron-LM/pull/2237)** (2025-12-07). — Fixes double-scaling by $C$ under `per_token_loss + CP`, removes cross-rank communication from `loss_func`, and aligns MoE `aux_loss` scaling under CP and per-token normalization.
5. NVIDIA/Megatron-LM Pull Requests **[#3159](https://github.com/NVIDIA/Megatron-LM/pull/3159)**, **[#5047](https://github.com/NVIDIA/Megatron-LM/pull/5047)**, **[#5798](https://github.com/NVIDIA/Megatron-LM/pull/5798)**, **[#8532](https://github.com/NVIDIA/Megatron-LM/pull/8532)** & **[#9052](https://github.com/NVIDIA/Megatron-LM/pull/9052)** (2026). — 2026 mainline hardening for MTP, MoE `aux_loss`/`z_loss` under `TP > 1`, sequence-level `seq_aux_loss`, FP32-view low-precision scaling, and FSDP expert gradient scaling.
6. William Fedus, Barret Zoph, Noam Shazeer. **[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)**. JMLR / arXiv:2101.03961, 2021. — Defines the classic MoE load-balancing auxiliary loss formula adopted by Megatron-Core's `switch_load_balancing_loss_func`.
7. Zihan Qiu, Zeyu Huang, Bo Zheng, et al. **[Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873)**. arXiv:2501.11873, 2025. — Analyzes how global-batch load-balancing loss and statistics domain choice impact MoE specialization, directly corresponding to Megatron-Core's `global_aux_loss`.
