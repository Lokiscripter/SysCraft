---
title: "Root-Cause Debugging and Proof of Grad Norm Growing with DP in Non-PP Megatron"
subtitle: "Tracing silent omission of finalize_model_grads_func from profiler communication traces and deriving the variance mechanism behind DP-dependent gradient norm inflation under fixed global batch size"
keywords: ["Megatron", "Grad Norm", "Data Parallelism", "Debugging", "Collective Communication"]
summary: "When scaling data parallelism (DP) at a fixed global batch size, a systematic rise in the theoretically invariant global grad_norm often signals that cross-DP gradient synchronization was silently skipped. Using Megatron-LM mainline source and NCCL/HCCL profiler traces, this note isolates an unregistered finalize_model_grads_func on non-pipeline-parallel paths, proves the variance-scaling law, and provides a fix and regression checklist."
sourceUpdated: "2026-12-18"
---

In distributed training or reinforcement learning post-training built on Megatron-Core, scaling up Data Parallelism (DP) is one of the most routine operations. With a fixed global batch size (GBS) and random seed, scaling DP from $N=1$ to $N=4$ or $N=8$ reduces each rank's microbatch count proportionally to $m = M / N$. After cross-DP gradient reduction, the resulting global gradient should be mathematically equivalent to single-rank accumulation, and the logged global `grad_norm` should stay on the same order of magnitude.

If measurements instead show `grad_norm` rising systematically with DP size $N$ alongside oscillating training loss or degraded convergence, cross-DP gradient synchronization is usually not running. Following the actual debugging order, this note starts from collective communication profiler traces, walks through the `NVIDIA/Megatron-LM` non-pipeline-parallel (`PP = 1`) source path to pinpoint the silent skip, proves the variance-scaling law rigorously, and concludes with the fix and a regression checklist.

## 1. Anomaly Symptoms and First-Line Signals

With total microbatch count $M$ held fixed, doubling DP halves the local gradient accumulation steps on each rank:

- At $N = 1$, one rank accumulates all $M$ microbatches before stepping the optimizer.
- At $N = 4$, each rank accumulates $m = M / 4$ microbatches, averages gradients across DP, and then steps the optimizer.

When gradient synchronization works properly, feeding identical global data to both configurations on the same step produces matching forward loss and backward `grad_norm` up to tiny floating-point accumulation rounding differences. In the failure case, two signals appear together:

1. **Metric drift**: At fixed GBS, the logged `grad_norm` climbs steadily as DP size $N$ grows, scaling roughly like $\sqrt{N}$ rather than linearly with $N$.
2. **Convergence degradation**: Loss curves become noisier early in training and develop a clear accuracy gap relative to the low-DP baseline later on.

> [!NOTE] Why distinguish $\sim\sqrt{N}$ growth from $\propto N$ scaling first
> If a bug only omits the $1/N$ scale factor while still executing `All-Reduce(SUM)`, `grad_norm` scales strictly linearly with $N$ ($N\times$). Seeing sublinear inflation instead usually means the entire cross-DP gradient reduction was skipped, leaving variance unaveraged across ranks—a distinction derived quantitatively in Section 4.

## 2. Working Backward from Profiler Communication Traces

When chasing distributed numerical anomalies, capturing a single-step NCCL or HCCL communication timeline narrows the search far faster than reading through training scripts line by line. Profiling one complete training step (Forward → Backward → Optimizer Step) in the failing setup reveals a telltale operator pattern:

| Training Phase | Collectives Visible in Profiler | Payload & Scope | Synchronizes Parameter Gradients? |
| :--- | :--- | :--- | :---: |
| Forward & Loss | `All-Reduce` (e.g., vocab-parallel entropy / loss stats) | Local loss or entropy scalars/activations across vocab-parallel shards | No |
| End of Backward | **Completely missing** (no DP-dimension `Reduce-Scatter` or `All-Reduce`) | Normally hosts large full-model gradient reductions taking a major share of step time | **Expected, but missing** |
| Optimizer Clipping | `All-Reduce` (inside `get_grad_norm_fp32` / `clip_grad_norm`) | A single FP32 scalar (sum of squared local gradient L2 norms) | No |

What misleads engineers most often is seeing an `All-Reduce` still present in the optimizer phase. At a quick glance, that timeline entry makes it look like DP gradients were synchronized. Checking upstream `NVIDIA/Megatron-LM` (`megatron/core/optimizer/clip_grads.py`, `optimizer.py`, and `distrib_optimizer.py`) clarifies the exact boundary:

1. **Different communication groups**: In `MegatronOptimizer.get_grad_stats_parallel_group()`, the non-distributed optimizer reduces norms only across the model-parallel group (`TP × PP`). With `DistributedOptimizer`, since each DP rank owns only a $1/N$ parameter shard, `distrib_optimizer.py` overrides `grad_stats_parallel_group` to span the full distributed optimizer instance (including the DP dimension).
2. **Scalar-only reduction, no gradient tensors**: `get_grad_norm_fp32()` computes the local sum of squared shard gradients `total_norm = grad_norm ** 2` (a single-element FP32 tensor), then invokes `torch.distributed.all_reduce(total_norm, op=ReduceOp.SUM, group=grad_stats_parallel_group)` and takes the square root.

That optimizer `All-Reduce` is therefore only a 4-byte scalar reduction for computing the global norm—it never exchanges parameter gradients. The missing large-tensor `Reduce-Scatter` or `All-Reduce` at the tail of backpropagation is the smoking gun.

## 3. Source Call Chain: Why the Non-PP Path Silently Skips Gradient Sync

Once missing communication is confirmed, walking through `NVIDIA/Megatron-LM` mainline (verified against commit `92716597b6`) along the non-pipeline-parallel schedule reconstructs the entire silent failure path.

![Dual-path comparison showing registered vs. omitted finalize_model_grads_func on the non-PP Megatron execution path](./assets/megatron-missing-finalize-grads-flow.svg)

### 3.1 Scheduling Entrypoint: The Null Guard in `forward_backward_no_pipelining`

When `PP = 1`, Megatron-Core runs forward and backward passes via `forward_backward_no_pipelining` in `megatron/core/pipeline_parallel/schedules.py`. It executes the first `num_microbatches - 1` microbatches inside `with no_sync_func():`, runs the final microbatch outside that context, and then invokes the gradient finalization hook:

```python title="megatron/core/pipeline_parallel/schedules.py (Excerpt)"
with no_sync_func():
    for i in range(num_microbatches - 1):
        output_tensor, num_tokens = forward_step(...)
        total_num_tokens += num_tokens
        if not forward_only:
            backward_step(input_tensor, output_tensor, output_tensor_grad, config)
            del output_tensor

# Final microbatch runs outside no_sync_func
output_tensor, num_tokens = forward_step(...)
total_num_tokens += num_tokens
if not forward_only:
    backward_step(input_tensor, output_tensor, output_tensor_grad, config)
    del output_tensor

# Critical guard: if finalize_model_grads_func is unset, this skips silently with no error
if config.finalize_model_grads_func is not None and not forward_only:
    config.finalize_model_grads_func(
        [model],
        total_num_tokens if config.calculate_per_token_loss else None,
        pg_collection=pg_collection,
        force_all_reduce=force_all_reduce,
    )
```

Pipeline-parallel schedules (`forward_backward_pipelining_without_interleaving` and `forward_backward_pipelining_with_interleaving`) end with the exact same `if config.finalize_model_grads_func is not None and not forward_only:` guard (for pipeline schedule layout and first/last stage partitioning, see [Pipeline Parallelism Load Balancing and No-Op Layers](/post/pipeline-parallel-load-balance-noop-layer)).

The trigger hides in the default field definition in `megatron/core/model_parallel_config.py`:

```python title="megatron/core/model_parallel_config.py (Excerpt)"
finalize_model_grads_func: Optional[Callable] = None
```

`ModelParallelConfig` (and its subclass `TransformerConfig`) defaults `finalize_model_grads_func` to `None`. Native Megatron-LM's training entrypoint `megatron/training/training.py` explicitly fills this hook in before starting the loop:

```python title="megatron/training/training.py (Excerpt)"
if config.finalize_model_grads_func is None:
    config.finalize_model_grads_func = finalize_model_grads
```

When external frameworks (such as RL engines like `verl` wrapping Megatron-Core via `register_megatron_training_hooks` in `verl/workers/engine/megatron/utils/megatron_utils.py`) or custom training loops instantiate `TransformerConfig` and invoke `forward_backward_no_pipelining` without assigning `config.finalize_model_grads_func`, inspecting it in a debugger yields `None`. Because `schedules.py` only checks `is not None` instead of raising an error, training proceeds through forward, backward, and optimizer steps while silently skipping all step-end synchronization.

### 3.2 Actual Responsibilities of `finalize_model_grads`

When properly registered, `finalize_model_grads` in `megatron/core/distributed/finalize_model_grads.py` performs several essential reductions in sequence:

1. **DP gradient synchronization**: Iterates over each `model_chunk` in `model` and calls `model_chunk.finish_grad_sync(force_all_reduce=force_all_reduce)`, executing data-parallel `All-Reduce` or distributed-optimizer `Reduce-Scatter`.
2. **Sequence-parallel (SP) and non-TP gradient reduction**: Calls `_allreduce_non_tensor_model_parallel_grads` (legacy alias `_allreduce_layernorm_grads`) to reduce replicated parameters such as LayerNorm weights across the TP group.
3. **Cross-PP shared-weight gradient reduction**: Calls `_allreduce_word_embedding_grads` and `_allreduce_position_embedding_grads` to synchronize tied embedding gradients between the first and last pipeline stages.

### 3.3 How `overlap_grad_reduce` Determines the Failure Mode

Drilling into `megatron/core/distributed/distributed_data_parallel.py` and `megatron/core/distributed/param_and_grad_buffer.py` explains why DP gradient collectives disappear completely when communication-computation overlap is disabled.

First, in `distributed_data_parallel.py`, under the default `calculate_per_token_loss=False` and `average_in_collective=False`, `DistributedDataParallel` initializes each bucket's pre-scaling factor as:

```python
gradient_scaling_factor = 1.0 / data_parallel_world_size  # i.e., 1 / (DP * CP)
```

Next, look at `_ParamAndGradBucketGroup.finish_grad_sync()` and `start_grad_sync()` in `param_and_grad_buffer.py`:

```python title="megatron/core/distributed/param_and_grad_buffer.py (Core Logic Excerpt)"
def start_grad_sync(self, force_all_reduce: Optional[bool] = False):
    with torch.no_grad():
        for bucket in self.buckets:
            if bucket.gradient_scaling_factor != 1.0:
                bucket.grad_data *= bucket.gradient_scaling_factor

    reduce_op = (
        torch.distributed.ReduceOp.AVG
        if self.ddp_config.average_in_collective
        else torch.distributed.ReduceOp.SUM
    )
    # DistributedOptimizer uses Reduce-Scatter; standard optimizer uses All-Reduce
    for idx, bucket in enumerate(self.buckets):
        if self.num_optimizer_shards is not None and not force_all_reduce:
            local_data_view = self._local_shard_view(idx, BufferType.GRAD)
            dist_reduce_scatter_func(
                local_data_view, bucket.grad_data, op=reduce_op, group=communication_group, async_op=async_op
            )
        else:
            torch.distributed.all_reduce(
                bucket.grad_data, op=reduce_op, group=communication_group, async_op=async_op
            )


def finish_grad_sync(self, force_all_reduce: Optional[bool] = False):
    self.param_gather_dispatched = False
    # When overlap_grad_reduce=False, finish_grad_sync is the ONLY entrypoint launching comms
    if not self.ddp_config.overlap_grad_reduce:
        self.start_grad_sync(force_all_reduce=force_all_reduce)
        self._copy_back_extra_main_grads()
        return
    if self.grad_reduce_finished:
        return
    # First batch launches async comm here; later batches launch from backward hooks and wait() here
    if self.is_first_batch:
        self.start_grad_sync(force_all_reduce=force_all_reduce)
    self.grad_reduce_handle.wait()
    self.grad_reduce_handle = None
    self._copy_back_extra_main_grads()
    self.grad_reduce_finished = True
```

From this code, the failure signature under each setting of `overlap_grad_reduce` is completely clear:

- **`overlap_grad_reduce = False` (synchronous path)**: Backward post-hooks only accumulate `param.grad` into `param.main_grad` without launching any collectives. `finish_grad_sync()` is the **sole** call site of `start_grad_sync()`. When `finalize_model_grads_func` is `None`, both `bucket.grad_data *= 1 / N` and `Reduce-Scatter` / `All-Reduce` are **skipped together**, leaving zero DP gradient collectives in the profiler.
- **`overlap_grad_reduce = True` (asynchronous path)**: On the first batch (`is_first_batch=True`), backward hooks have not yet recorded `golden_per_param_grad_ready_counts` and still rely on `finish_grad_sync()` to launch communication. On later batches, `register_grad_ready()` launches async reductions, but skipping `finish_grad_sync()` drops `self.grad_reduce_handle.wait()`, causing the optimizer to read unfinished gradient buffers—triggering race conditions and corrupted updates.

### 3.4 Weight Drift Patterns Under Both Optimizer Modes

When `overlap_grad_reduce = False` and `finalize_model_grads_func = None`, standard and distributed optimizers diverge in how weights drift:

| Optimizer Mode | Missing DP Collective | Gradient Actually Used by Rank $r$ | Parameter Update Consequence |
| :--- | :--- | :--- | :--- |
| Standard Optimizer (non-distributed) | `All-Reduce` + `1/N` scaling | Local average $\bar{g}_r$ over its $m = M/N$ microbatches | Each DP rank updates its full replica independently; **weights diverge across ranks after step 1** |
| `DistributedOptimizer` | `Reduce-Scatter` + `1/N` scaling | Rank $r$ reads the local slice $(\bar{g}_r)_{\mathcal{S}_r}$ directly from its unreduced buffer | Rank $r$ updates its owned shard $\mathcal{S}_r$ using only its local $1/N$ data; subsequent `All-Gather` stitches $N$ shards updated from **disjoint data subsets** into one shared model |

The `DistributedOptimizer` case is especially deceptive: because the post-step parameter `All-Gather` broadcasts every rank's updated shard to all peers, model weights stay bit-for-bit identical across DP ranks. Simply checking cross-rank weight consistency will not immediately catch the bug, even though different shards of the model are updated on disjoint mini-batches with an effective batch size reduced by $1/N$.

## 4. Mathematical Proof: Why Missing Gradient Sync Inflates Grad Norm with DP

Having established why both cross-DP synchronization and the $1/N$ factor disappear together, we now prove why that omission drives `grad_norm` upward as DP size $N$ increases.

### 4.1 Notation and Local Accumulation Semantics

Suppose a global batch consists of $M$ i.i.d. microbatches (fixed GBS, so $M$ does not depend on $N$), partitioned evenly across $N$ DP ranks so each rank processes $m = M / N$ microbatches. Let $g_{r, j} \in \mathbb{R}^D$ be the full-model gradient from the $j$-th microbatch on rank $r \in \{0, \dots, N-1\}$, satisfying:

$$\mathbb{E}[g_{r, j}] = \mu \in \mathbb{R}^D, \qquad \mathrm{Cov}(g_{r, j}) = \Sigma, \qquad \sigma^2 \triangleq \mathrm{tr}(\Sigma) = \mathbb{E}\!\left[\|g_{r, j} - \mu\|_2^2\right]$$

In Megatron-Core's `forward_step_calc_loss` (`schedules.py`), the default mode (`calculate_per_token_loss=False`) divides each microbatch's loss by the local `num_microbatches` ($m$). Thus, after the local backward loop finishes, rank $r$'s `grad_data` buffer holds the mean gradient over its $m$ local microbatches:

$$\bar{g}_r = \frac{1}{m}\sum_{j=1}^{m} g_{r, j}$$

By the i.i.d. assumption, the local mean $\bar{g}_r$ and the true global mean $G = \frac{1}{N}\sum_{r=0}^{N-1}\bar{g}_r = \frac{1}{M}\sum_{r=0}^{N-1}\sum_{j=1}^{m} g_{r, j}$ have means and covariances:

$$\mathbb{E}[\bar{g}_r] = \mu, \quad \mathrm{Cov}(\bar{g}_r) = \frac{1}{m}\Sigma = \frac{N}{M}\Sigma; \qquad \mathbb{E}[G] = \mu, \quad \mathrm{Cov}(G) = \frac{1}{M}\Sigma$$

Notice that $\mathbb{E}[\bar{g}_r] = \mu$ (not $N\mu$): because local losses were already divided by $m$, skipping the $1/N$ scale factor and skipping the $N$-rank sum cancel out in expectation. What changes is that **the variance inflates by a factor of $N$**.

### 4.2 Expected Norm Comparison: Normal Sync vs. Missing Sync

Using the second-moment identity for any random vector, $\mathbb{E}[\|X\|_2^2] = \|\mathbb{E}[X]\|_2^2 + \mathrm{tr}(\mathrm{Cov}(X))$, we evaluate the expected squared gradient norm under both paths.

**Case A (Normal Gradient Sync)**:
Under `DistributedOptimizer`, all $D$ parameter indices are partitioned into $N$ disjoint shards $\mathcal{S}_0, \dots, \mathcal{S}_{N-1}$. `start_grad_sync()` scales each rank's $\bar{g}_r$ by $1/N$ and runs `Reduce-Scatter(SUM)`, delivering the global gradient shard $G_{\mathcal{S}_r}$ to rank $r$. Then `get_grad_norm_fp32()` computes local squared norms $\|G_{\mathcal{S}_r}\|_2^2$ and runs `All-Reduce(SUM)` across DP:

$$\|\mathrm{Grad}_{\mathrm{ok}}\|_2^2 = \sum_{r=0}^{N-1} \|G_{\mathcal{S}_r}\|_2^2 = \|G\|_2^2$$

Taking expectations gives:

$$\mathbb{E}\!\left[\|\mathrm{Grad}_{\mathrm{ok}}\|_2^2\right] = \|\mu\|_2^2 + \frac{\sigma^2}{M}$$

For a fixed global batch $M$, the expected squared gradient norm under normal synchronization is **completely independent of DP size $N$**.

**Case B (Missing `finalize_model_grads`, skipping both $1/N$ scaling and DP reduction)**:
Let $\mu_r = \mu_{\mathcal{S}_r}$ and $\sigma_r^2 = \mathrm{tr}(\Sigma_{\mathcal{S}_r})$ be the mean and covariance trace on shard $\mathcal{S}_r$, satisfying $\sum_{r=0}^{N-1}\|\mu_r\|_2^2 = \|\mu\|_2^2$ and $\sum_{r=0}^{N-1}\sigma_r^2 = \sigma^2$.

- Under **`DistributedOptimizer`**, rank $r$ computes the squared norm directly on the unsynchronized local shard $(\bar{g}_r)_{\mathcal{S}_r}$, with expectation:
  $$\mathbb{E}\!\left[\|(\bar{g}_r)_{\mathcal{S}_r}\|_2^2\right] = \|\mu_r\|_2^2 + \frac{\sigma_r^2}{m} = \|\mu_r\|_2^2 + \frac{N}{M}\sigma_r^2$$
  After `get_grad_norm_fp32()` runs `All-Reduce(SUM)` across the $N$ DP ranks, the logged global squared norm has expectation:
  $$\mathbb{E}\!\left[\|\mathrm{Grad}_{\mathrm{err}}\|_2^2\right] = \sum_{r=0}^{N-1}\mathbb{E}\!\left[\|(\bar{g}_r)_{\mathcal{S}_r}\|_2^2\right] = \sum_{r=0}^{N-1}\|\mu_r\|_2^2 + \frac{N}{M}\sum_{r=0}^{N-1}\sigma_r^2 = \|\mu\|_2^2 + \frac{N}{M}\sigma^2$$
- Under the **Standard Optimizer**, `get_grad_norm_fp32()` reduces only across `TP × PP`, so each rank logs the squared norm of its full local vector $\bar{g}_r$, giving the exact same expectation:
  $$\mathbb{E}\!\left[\|\bar{g}_r\|_2^2\right] = \|\mu\|_2^2 + \frac{N}{M}\sigma^2$$

Both optimizers yield the exact same closed-form expression: omitting gradient sync adds an excess variance term of $\frac{N - 1}{M}\sigma^2$. In large-model pre-training—and especially in RL policy gradients such as GRPO/PPO—per-microbatch gradient noise typically dominates the true signal ($\frac{N}{M}\sigma^2 \gg \|\mu\|_2^2$). With roughly balanced parameter shards ($\sigma_r^2 \approx \sigma^2 / N$), each rank's local shard squared norm satisfies:

$$\mathbb{E}\!\left[\|(\bar{g}_r)_{\mathcal{S}_r}\|_2^2\right] \approx \frac{\sigma^2 / N}{M / N} = \frac{\sigma^2}{M} \triangleq C$$

Each rank's local contribution collapses to an $N$-independent constant $C$. Summing across $N$ ranks via `All-Reduce(SUM)` yields $N \cdot C$, so taking the square root gives `grad_norm` $\approx \sqrt{N \cdot C} \propto \sqrt{N}$.

### 4.3 Concrete Numerical Example and Three Failure Regimes

From a convexity perspective, this inflation is also a direct consequence of Jensen's inequality on the strictly convex squared norm. For any $N$ local gradients $\bar{g}_0, \dots, \bar{g}_{N-1}$ with mean $G$, the variance decomposition always holds:

$$\frac{1}{N}\sum_{r=0}^{N-1}\|\bar{g}_r\|_2^2 = \|G\|_2^2 + \frac{1}{N}\sum_{r=0}^{N-1}\|\bar{g}_r - G\|_2^2 \ge \|G\|_2^2$$

Whenever local gradients differ across ranks, squaring before aggregating is strictly larger than averaging before taking the norm. Take a 4-rank 1-D toy example: suppose the synchronized global mean across 4 shards is $[0.5, 0.5, 0.5, 0.5]$, giving a sum of squares $4 \times 0.5^2 = 1.00$ and L2 norm $1.000$. Without synchronization, each rank sees $1/4$ the samples and fluctuates more—say $[0.2, 0.3, 0.8, 0.7]$ with the same mean $0.5$. The sum of squares rises to $0.04 + 0.09 + 0.64 + 0.49 = 1.26$ (the extra $0.26$ is the inter-rank dispersion), raising the norm to $\sqrt{1.26} \approx 1.122 > 1.000$.

During debugging, the growth rate of the L2 norm with respect to $N$ cleanly separates "missing entire gradient sync" from "missing only the $1/N$ scale factor":

| Communication & Scaling Regime | Expected Squared Norm $\mathbb{E}[\|\mathrm{Grad}\|_2^2]$ | Noise-Dominated L2 Norm Scaling | Typical Code Root Cause |
| :--- | :--- | :--- | :--- |
| Normal Sync (`1/N` + `RS/AR`) | $\|\mu\|_2^2 + \dfrac{\sigma^2}{M}$ | Flat, independent of $N$ ($\propto 1$) | `finalize_model_grads_func` runs normally |
| Missing Entire Sync (no `1/N`, no `RS/AR`) | $\|\mu\|_2^2 + \dfrac{N}{M}\sigma^2$ | Sublinear growth ($\sim \sqrt{N}$) | `config.finalize_model_grads_func` is `None` with `overlap_grad_reduce=False` |
| Missing Only `1/N` Scaling (has `RS/AR(SUM)`) | $N^2\!\left(\|\mu\|_2^2 + \dfrac{\sigma^2}{M}\right)$ | Linear scaling ($\propto N$) | `gradient_scaling_factor` mistakenly set to `1.0` while collective still uses `SUM` |

![Comparison of Grad Norm scaling curves across normal sync, missing gradient sync, and missing 1/N scaling at fixed global batch size](./assets/grad-norm-dp-scaling-variance.svg)

> [!IMPORTANT] Triage takeaway
> When scaling DP from $N=1$ to $N=4$ at fixed global batch $M$: if step-1 `grad_norm` jumps by nearly $4\times$, check `gradient_scaling_factor`, `average_in_collective`, or `calculate_per_token_loss` normalization first. If `grad_norm` climbs moderately (e.g., $1.3\text{--}2.0\times$, roughly $\sim\sqrt{N}$) while the profiler shows no DP collectives at the tail of backward, go straight to verifying whether `finalize_model_grads_func` is registered and `finish_grad_sync()` is actually called.

## 5. Fix and Regression Verification Checklist

### 5.1 Explicitly Registering Megatron Gradient-Sync Callbacks

In any custom training entrypoint or wrapper initializing Megatron-Core (such as `verl`'s `register_megatron_training_hooks`), explicitly attach `finalize_model_grads_func` to every `model_chunk`'s `config`. If `overlap_grad_reduce` is enabled, also register the paired `no_sync_func` and `grad_sync_func`:

```python title="register_megatron_hooks.py"
from typing import List
import torch
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.utils import get_model_config


def register_megatron_grad_sync_hooks(
    model_chunks: List[torch.nn.Module],
    optimizer,
    align_grad_reduce: bool = True,
) -> None:
    """Register gradient scaling and cross-DP synchronization hooks on Megatron-Core model chunks."""
    for chunk in model_chunks:
        config = get_model_config(chunk)
        config.grad_scale_func = optimizer.scale_loss if optimizer is not None else None
        if config.finalize_model_grads_func is None:
            config.finalize_model_grads_func = finalize_model_grads

        overlap_grad_reduce = bool(
            isinstance(chunk, DDP) and getattr(chunk.ddp_config, "overlap_grad_reduce", False)
        )
        if overlap_grad_reduce:
            config.no_sync_func = (
                chunk.no_sync if len(model_chunks) == 1 else [m.no_sync for m in model_chunks]
            )
            if align_grad_reduce:
                config.grad_sync_func = (
                    chunk.start_grad_sync
                    if len(model_chunks) == 1
                    else [m.start_grad_sync for m in model_chunks]
                )

        assert config.finalize_model_grads_func is not None, (
            "config.finalize_model_grads_func must be set before calling forward_backward_func"
        )
```

### 5.2 Four-Step Regression Checklist

After applying the fix, run these four minimal checks in order to confirm gradient synchronization is intact:

1. **Verify DP collectives at the tail of backward in the profiler**: Capture 1–2 steps in an NCCL/HCCL profile and verify that after the final microbatch's backward pass—and before optimizer `clip_grad_norm`—a full-model-scale `Reduce-Scatter` (`DistributedOptimizer`) or `All-Reduce` (standard optimizer) appears. Do not mistake it for the 4-byte scalar `All-Reduce` in `get_grad_norm_fp32` (on Ascend systems, pair this with the profiler workflow in [Ascend NPU Memory Hierarchy and Debugging in Practice](/post/ascend-npu-memory-tuning) to inspect communication and memory traces together).
2. **Run a cross-DP parameter and gradient consistency check**: Under the standard optimizer, run 1 step and `all_gather` parameter L2 norms or checksums across DP ranks to confirm exact equality. Under `DistributedOptimizer`, feed distinct inputs to every DP rank and compare local shard gradient values before and after `finish_grad_sync()` to verify `Reduce-Scatter` overwrites the local buffer.
3. **Run fixed-GBS step-1 numerical alignment ($N=1$ vs. $N=k$)**: Fix an identical global batch sequence (e.g., `GBS = 16`, `micro_batch_size = 2`) and run 1 step under `DP=1, num_microbatches=8` versus `DP=4, num_microbatches=2`. Compare step-1 forward `loss` and backward `grad_norm`. Once fixed, relative `grad_norm` error should stay within floating-point rounding tolerances (typically $< 10^{-5}$ in FP32, $< 10^{-2}$ in BF16) with no $N$-dependent upward drift.
4. **Add a startup config assertion and cover PP / overlap combinations**: Add `assert config.finalize_model_grads_func is not None` at the training loop entry, and cover the 4-way matrix `(PP=1, PP=2) × (overlap_grad_reduce=False, True)` in CI smoke tests so future refactors cannot silently drop the hook again.

## References

1. NVIDIA Megatron-LM. **[`megatron/core/pipeline_parallel/schedules.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/pipeline_parallel/schedules.py)**. GitHub (`main` @ `92716597b6`), 2026. — Null-check guard on `config.finalize_model_grads_func` in `forward_backward_no_pipelining` and pipeline schedules, plus `num_microbatches` normalization in `forward_step_calc_loss`.
2. NVIDIA Megatron-LM. **[`megatron/core/distributed/finalize_model_grads.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/distributed/finalize_model_grads.py)**. GitHub (`main` @ `92716597b6`), 2026. — Core implementation of `finalize_model_grads` invoking `model_chunk.finish_grad_sync()` and cross-group SP/embedding gradient reductions.
3. NVIDIA Megatron-LM. **[`megatron/core/distributed/distributed_data_parallel.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/distributed/distributed_data_parallel.py)** and **[`param_and_grad_buffer.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/distributed/param_and_grad_buffer.py)**. GitHub (`main` @ `92716597b6`), 2026. — `gradient_scaling_factor` calculation and `start_grad_sync` / `finish_grad_sync` paths under both `overlap_grad_reduce` modes.
4. NVIDIA Megatron-LM. **[`megatron/core/optimizer/clip_grads.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/optimizer/clip_grads.py)** and **[`distrib_optimizer.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/optimizer/distrib_optimizer.py)**. GitHub (`main` @ `92716597b6`), 2026. — Scalar sum-of-squares `All-Reduce` in `get_grad_norm_fp32` and the `DistributedOptimizer.get_grad_stats_parallel_group()` group definition.
5. NVIDIA Megatron-LM. **[`megatron/training/training.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/training/training.py)**. GitHub (`main` @ `92716597b6`), 2026. — Standard injection of the default `finalize_model_grads` callback into `config.finalize_model_grads_func` in the native training entrypoint.
6. verl. **[`verl/workers/engine/megatron/utils/megatron_utils.py`](https://github.com/verl-project/verl/blob/f46cf8c2efbc6109a33facfcd563931bbd0764c8/verl/workers/engine/megatron/utils/megatron_utils.py)**. GitHub (`main` @ `f46cf8c2ef`), 2026. — Engineering reference for registering `finalize_model_grads_func` via `register_megatron_training_hooks` when wrapping Megatron-Core in an external RL framework.
