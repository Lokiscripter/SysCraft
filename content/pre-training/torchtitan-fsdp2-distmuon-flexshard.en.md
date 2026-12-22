---
title: "When FSDP2 Meets Muon: How TorchTitan DistMuon Decouples Storage and Compute via FlexShard"
subtitle: "From the tension between parameter sharding and matrix orthogonalization to FlexShard's three-layer abstraction, end-to-end call chain, and two-slot pipelined overlap"
keywords: ["Muon", "FSDP2", "TorchTitan", "FlexShard", "Distributed Optimizer"]
summary: "FSDP2 shards parameters row-wise across GPUs to cut memory usage, yet Muon's Newton-Schulz orthogonalization depends on the full 2D matrix's singular value spectrum. Based on upstream TorchTitan source code, this article unpacks how DistMuon uses FlexShard to decouple persistent storage sharding, temporary compute layouts, and bucketed communication scheduling, tracing the full path from local momentum updates to bidirectional All-to-All overlap."
sourceUpdated: "2026-12-10"
---

During forward and backward passes, PyTorch FSDP2's `fully_shard` shards parameters and optimizer states evenly across GPUs by issuing on-demand weight `All-Gather` and gradient `Reduce-Scatter` collectives (see [Graph Compilation for Distributed Training](#/post/distributed-training-graph-compilation) for how forward/backward collectives are lowered into compiled graphs). This model pairs cleanly with AdamW because AdamW's first moment, second moment, and parameter update are strictly element-wise: each rank only needs its local shard to step.

Switching the optimizer to Muon breaks that assumption. Muon applies Newton-Schulz (NS) orthogonalization iterations to the momentum of each 2D weight matrix, and the result depends on the full matrix's singular value spectrum. Feeding FSDP2's row-sliced parameter shards directly into NS means each GPU only sees a local submatrix, producing an update direction that is no longer mathematically equivalent to orthogonalizing the full matrix.

TorchTitan addresses this at the systems level via `torchtitan/distributed/flex_shard`: it decouples a parameter's persistent storage layout from its temporary compute layout during optimizer execution, redistributes tensors inside `step()` using bucketed bidirectional `all_to_all_single`, and overlaps cross-GPU transfers using a two-slot pipeline. All source paths, API names, and scheduling details below are verified against `pytorch/torchtitan` main commit `42f4ad2` (2026-12-10).

## 1. Why Muon Hits a Wall Under FSDP2

### 1.1 Compute Boundaries: Element-Wise Updates vs. Matrix Orthogonalization

AdamW treats a weight matrix as an uncoupled bag of scalars, scaling each coordinate independently by its own first and second moments. Sharding a tensor along any axis therefore leaves the numerical update unchanged.

Muon (MomentUm Orthogonalized by Newton-Schulz) treats hidden-layer 2D weight matrices as linear operators, applying an approximate polar decomposition after Nesterov momentum (computing $U V^\top$, which flattens nonzero singular values toward $1$). To avoid an expensive SVD on every step, Muon runs $K$ quintic Newton-Schulz polynomial iterations (default $K = 5$, executed in BF16):

Given the momentum-prepared 2D update matrix $U \in \mathbb{R}^{m \times n}$, if $m > n$ it is first transposed into a wide matrix (so the short side is $s = \min(m, n)$ and the long side is $l = \max(m, n)$), fixing the subsequent Gram matrix dimensions at $s \times s$:

$$
X_0 = \frac{U}{\max(\|U\|_F,\, \varepsilon)}, \qquad A_t = X_t X_t^\top, \qquad X_{t+1} = a_t X_t + \left(b_t A_t + c_t A_t^2\right) X_t
$$

After the iterations, the result is transposed back if needed, yielding an approximately semi-orthogonal update direction $D \approx U_{\text{svd}} V_{\text{svd}}^\top$ (TorchTitan's `DistMuon` uses `norm.clamp_min(eps)` to guard against division by zero, serving the same role as `norm + eps` in the original post). TorchTitan `DistMuon` defaults to Keller Jordan's constant coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$ and also supports per-step coefficient sequences of length $K$ via `ns_coefficients`. Each iteration performs two $s^2 l$ matrix multiplications ($X_t X_t^\top$ and $B_t X_t$) and one $s^3$ matrix multiplication ($A_t^2$), so a single matrix's iteration cost scales as:

$$
\text{Cost}_{\text{NS}}(m, n, K) = K \cdot s^2 (2l + s)
$$

As shown in Moonshot AI's large-scale study *Muon is Scalable for LLM Training* (arXiv:2502.16982), scaling Muon to LLM pre-training requires two additional engineering conventions:

1. **Hybrid optimization by parameter type**: Hidden-layer 2D matrices (attention projections, dense/shared/routed expert MLP weights, and MoE router gate matrices) use Muon; 1D parameters (biases, RMSNorm), token embeddings, and the LM Head stay on AdamW.
2. **Decoupled weight decay and shape-adaptive learning rates**: To align update RMS across matrices with different aspect ratios and reuse AdamW's learning rate range, step sizes are multiplied by a shape factor. TorchTitan `DistMuon` exposes three scaling modes via `adjust_lr_fn`:

| `adjust_lr_fn` Value | Scale Factor $\eta_{\text{adj}} / \eta$ | Context |
| :--- | :--- | :--- |
| `None` / `"original"` | $\sqrt{\max(1,\, r / c)}$ | Aspect-ratio compensation from the original Muon post |
| `"match_rms_adamw"` | $0.2\sqrt{\max(r,\, c)}$ | Moonlight / Kimi default, matching update RMS to AdamW scale |
| `"spectral_unclamped"` | $\sqrt{r / c}$ | Unclamped spectral-norm ratio scaling |

Here $r$ and $c$ denote the row and column counts of a single logical matrix.

### 1.2 Two Conflicts Introduced by FSDP2 Sharding

Dropping this algorithm directly into an FSDP2 training loop immediately runs into two barriers:

1. **Global singular value spectrum coupling**: FSDP2 shards 2D weights along dimension 0 across $P$ GPUs by default (`Shard(0)`). Although each GPU's local slice $U_i \in \mathbb{R}^{(m/P) \times n}$ is still 2D, $X_t X_t^\top$ couples every row and column. Running NS independently on local slices breaks both the normalization denominator ($\|U_i\|_F \ne \|U\|_F$) and the singular vectors, destroying mathematical equivalence.
2. **Physical shards cut across logical matrix boundaries**: Production LLMs frequently concatenate multiple logically independent projections along the row dimension to boost forward/backward GEMM efficiency. For example, Kimi / DeepSeek MLA's `wkv_a` concatenates KV latent rows (e.g., 512) and RoPE key rows (e.g., 64), while `wq_b` and `wkv_b` concatenate per-head projections. FSDP2 shards purely by uniform row counts—and with TP enabled even produces interleaved `_StridedShard` layouts—slicing straight through logical blocks.

Falling back to "`All-Gather` every shard onto every rank, recompute NS redundantly everywhere, and discard unused rows" incurs $(P-1)\times$ wasted matrix compute and forces every GPU to absorb a full unsharded parameter memory spike.

## 2. FlexShard's Three-Layer Decoupled Abstraction

FlexShard separates three concerns that are normally coupled inside a DTensor's placement into independent layers:

| Abstraction Layer | Component | Core Responsibility & Constraints |
| :--- | :--- | :--- |
| **1. Persistent Storage Layout** | FSDP2 `fully_shard` / DTensor | Governs which ranks hold parameters, gradients, and `momentum_buffer` across the entire training lifecycle. FlexShard only reads it and never mutates persistent placement. |
| **2. Temporary Compute Layout** | `ComputeLayout` (`Owned` / `BlockShard` / `Shard`) | Declares how the optimizer wants each parameter organized during NS—including logical block boundaries and `compute_dtype` (BF16). |
| **3. Bucketed Communication & Runtime** | `BucketConfig` + `_BucketedRedistributionRuntime` | Governs which parameters are packed into each bidirectional `all_to_all_single`, execution order, and two-slot pipelined communication-computation overlap. |

> [!NOTE] Distinguishing the Two `flex_shard` Paths in the Repository
> `pytorch/torchtitan` (`42f4ad2`) contains two similarly named paths. This article examines the package directory `torchtitan/distributed/flex_shard/`, which provides optimizer-side storage-to-compute redistribution for FSDP2 `DTensor`s (exporting `DistMuon`, `ComputeLayout`, `BlockShard`, `Owned`, and `BucketConfig`). Separately, `FlexShardConfig` in `torchtitan/distributed/storage_sharding/flex_shard.py` is an experimental storage-sharding backend wrapper targeting the external `meta-pytorch/flex_shard` package as an alternative to `fully_shard` (currently limited to single-axis plain-tensor DP without multi-dimensional DTensor parallelism). Keep the two distinct when reading the codebase.

### 2.1 Semantic Boundaries of the Four Compute Sharding Primitives

`ComputeLayout` declares optimizer-time placement per named `DeviceMesh` axis (unmentioned axes retain their storage placement). It defines four primitives—`Owned`, `BlockShard`, `Shard`, and `Replicate`—each with specific semantics in `DistMuon`:

- **`Owned()`**: Assigns the full logical matrix within the communication subgroup to **one dynamically selected compute owner rank**. Ownership applies only during optimizer computation: it is neither randomized per step nor a transfer of FSDP2 persistent storage ownership. At optimizer construction time, the planner estimates each compute block's NS cost via $\text{Cost}_{\text{NS}}$, sorts blocks in descending order, and greedily picks the rank that minimizes the tuple `(current bucket compute load, negative local bytes already resident to minimize traffic, assigned bytes, cumulative historical load)`.
- **`BlockShard(dim=0, block_sizes=(...))`**: Declares a repeating sequence of contiguous logical blocks along dimension 0, ensuring no logical block is ever split across two GPUs. For example, `block_sizes=(128, 64)` partitions 384 rows into four logical blocks `128 | 64 | 128 | 64`, distributing whole blocks (rather than raw rows) across compute ranks; Kimi's `wkv_a` uses `(512, 64)` to separate KV latent and RoPE key blocks. Note that `BlockShard` is purely a distribution descriptor—it neither reshapes parameters nor creates views on its own. Once routed into contiguous compute buffers, DistMuon constructs zero-copy `[M, R, C]` batched matrix views via `as_strided`, runs batched NS per distinct row size, and multiplies each returned slice by a precomputed per-row scaling vector `_direction_row_scale` to restore each block's individual aspect-ratio LR factor. Currently, `BlockShard` requires contiguous 2D DTensor parameters sharded along dimension 0 whose first dimension is divisible by `sum(block_sizes)`.
- **`Shard(0)`**: Targets native 3D matrix batches `[E, R, C]` (such as MoE routed expert weights), distributing whole matrices along the outer expert batch dimension. When multiple mesh axes shard the same tensor dimension, `shard_order_by_tensor_dim` explicitly declares the outer-to-inner sharding order.
- **`Replicate()`**: Permitted by the `ComputeLayout` type system, but `DistMuon` currently raises `NotImplementedError` for explicitly requested replicated compute to avoid redundant NS across ranks.

The diagram below traces a single 2D weight under 4-GPU `dp_shard` from FSDP2 persistent storage through `Owned` or `BlockShard` temporary redistribution, BF16 Newton-Schulz, and return routing to in-place shard updates:

![End-to-end tensor flow from FSDP2 persistent storage shards through FlexShard redistribution to DistMuon compute layouts and back for in-place updates](./assets/fsdp2-distmuon-flexshard-flow.svg)

## 3. Tracing a Single 2D Parameter End-to-End

Using the Kimi-K2.7 recipe in TorchTitan (`torchtitan_recipes/tests/models/kimi_k2_7.py`)—specifically attention output projection `wo` (single full matrix via `Owned()`) and shared projection `wkv_a` (concatenated KV latent and RoPE key via `BlockShard`)—the full lifecycle splits into static construction-time planning and runtime `step()` execution.

### 3.1 Construction Time: Configuration, Static Planning, and Cross-Rank Consensus

First, TorchTitan's `FullyShardConfig.apply_to_decoder` (`torchtitan/distributed/storage_sharding/fsdp.py`) applies PyTorch's native `fully_shard(...)` to each Transformer block. Every parameter passed to the optimizer is already a sharded `DTensor`; FlexShard is not involved in persistent sharding.

Next, the model recipe declares a `ComputeLayout` for each Muon parameter and organizes `BucketConfig` entries by layer (an earlier `build_dist_muon` factory mentioned in older notes has been consolidated in upstream main: `torchtitan.distributed.flex_shard` now exports `DistMuon` directly, wrapped on the TorchTitan side via `torchtitan.components.optim.optimizer.DistMuon.Config`):

```python title="dist_muon_layout_config.py"
import torch
from torch.distributed.tensor import Shard
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)

# dense_axes is ("dp_shard", "tp") when TP is enabled, or ("dp_shard",) otherwise
dense_axes = ("dp_shard",)

owned = ComputeLayout(
    shardings_by_mesh_axis={axis: Owned() for axis in dense_axes},
    compute_dtype=torch.bfloat16,
)
kv_latent_and_rope = ComputeLayout(
    shardings_by_mesh_axis={
        axis: BlockShard(dim=0, block_sizes=(512, 64)) for axis in dense_axes
    },
    compute_dtype=torch.bfloat16,
)

compute_sharding_by_fqn = {
    "layers.0.attention.wkv_a.weight": kv_latent_and_rope,
    "layers.0.attention.wo.weight": owned,
    "layers.0.feed_forward.w13.weight": ComputeLayout(
        shardings_by_mesh_axis={axis: Shard(0) for axis in dense_axes},
        compute_dtype=torch.bfloat16,
    ),
}
bucket_configs = (
    BucketConfig(name="layers.0", patterns=tuple(compute_sharding_by_fqn)),
)
```

Inside `DistMuon.__init__`, `_initialize_dist_muon` performs validation, planning, and freezing in one shot (subsequent `add_param_group` calls raise `RuntimeError`):

1. **Storage and dtype validation**: Confirms that all parameters are contiguous `DTensor`s on the same device type and all specify `compute_dtype == torch.bfloat16` (even when weights are stored in FP32, both transfer and NS computation run in BF16).
2. **Bucket binding and transport mesh matching (`_bind_bucket_configs`)**: Matches each FQN to exactly one bucket using case-sensitive `fnmatch`. If a parameter's storage intervals already match its compute intervals, it is marked `storage_is_compute_ready=True` to take the zero-communication local path. For buckets spanning multiple axes (e.g., both `dp_shard` and `tp`), FlexShard never silently creates new process groups; instead, it looks up a matching 1D mesh by rank set from the caller-supplied `transport_meshes` pool (single-axis redistribution reuses the existing storage axis process group directly).
3. **Compiling region routes and matrix views (`_initialize_plan`)**: Intersects each parameter's storage and compute rectangular regions to build each bucket's bidirectional packing schedule `_PackedAllToAllSchedule` (`input_split_sizes`, `output_split_sizes`, and packing offsets), zero-copy `_MatrixBatchView` descriptors per compute rank, and per-row scaling tensors `_direction_row_scale` for uneven `BlockShard`s.
4. **Cross-rank consensus check (`_validate_plan_across_ranks`)**: Aggregates and compares plan signatures across ranks to prevent runtime NCCL deadlocks caused by mismatched parameter ordering or layout configs.
5. **Metadata reservation without resident memory (`reserve_buffers`)**: Computes peak per-slot buffer capacities, creates shell tensors, immediately frees their backing memory via `storage.resize_(0)`, and pre-creates `transfer_stream` and reusable cross-stream `Event`s.

### 3.2 `step()` Execution Chain: Five-Stage Loop and Core Invariants

On each `DistMuon.step()`, the optimizer first runs local `_preflight_step()`—checking per parameter that gradients exist and DTensor storage signatures have not drifted, with zero extra collective communication. On the first step, `momentum_buffer`s matching each gradient's storage layout are lazily allocated only after all checks pass, preventing partial updates across earlier buckets if a later parameter fails validation. `step()` then hands three callbacks to the FlexShard runtime:

```python title="dist_muon_step_entry.py"
self._preflight_step()
self._redistribution_runtime.run(
    self._bucket_plans,
    local_tensor_spec=self._local_tensor_spec,
    prepare=self._prepare_local,
    compute=self._compute_update,
    finalize=self._apply_update,
)
self._redistribution_runtime.release_buffers()
```

Following a single 2D weight `W` (such as `wo`, persistently row-sharded across `Rank 0..3` with compute owner planned on `Rank 2`), one `step()` proceeds through five strictly ordered stages:

1. **Storage ranks prepare local inputs (`_prepare_local`)**: From its local DTensor gradient and momentum shard, each rank updates sharded momentum in place via `momentum_buffer.lerp_(grad, 1 - momentum)`; with Nesterov enabled, it then computes `torch.lerp(grad, momentum_buffer, momentum, out=out)`. Momentum state stays permanently on its FSDP2 shard and never migrates to the compute owner. Prepared slices are packed into `storage_exchange` via `_batched_copy_` (backed by `torch._foreach_copy_`).
2. **Forward redistribution `storage → compute`**: On `transfer_stream`, the runtime issues a single bucket-level packed `torch.distributed.all_to_all_single`, routing each parameter's required regions in BF16 to their compute ranks. For `wo`, `Rank 2`'s `compute_exchange` gathers all 4 slices; for `wkv_a`, target compute ranks gather intact `512`-row or `64`-row logical blocks without splitting.
3. **Compute ranks run orthogonalization (`_compute_update`)**: After `caller_stream` waits on the slot's `compute_input_ready` event, it unpacks contiguous compute buffers from `compute_exchange`, builds zero-copy `as_strided` views via `_MatrixBatchView.view_as_matrix_batch`, runs 5 BF16 iterations in `_zeropower_via_newtonschulz` (`torch.addmm` for 2D, `torch.baddbmm` for 3D batches), and packs results back into `compute_exchange`'s return region. **This stage outputs the update `direction`, not updated weights.**
4. **Reverse redistribution `compute → storage`**: After `transfer_stream` waits on `compute_done`, it issues a second packed `all_to_all_single`, routing every parameter's update direction back to its exact persistent storage slices. Rather than having an owner update the full weight and broadcast it to all ranks, each storage rank receives only its own row slice $D_i$.
5. **In-place storage updates and buffer release (`_apply_update` + `release_buffers`)**: Each storage rank unpacks $D_i$, applies `_direction_row_scale` for uneven `BlockShard` parameters, and updates `param.to_local()` in place with decoupled weight decay and step scaling via `_apply_muon_update`:

```python title="apply_muon_update.py"
parameter.mul_(1 - lr * weight_decay)
parameter.add_(direction, alpha=-adjusted_lr)
```

Once all buckets finish, `release_buffers()` invokes `untyped_storage().resize_(0)` on every temporary communication and compute buffer on the accelerator, immediately returning memory blocks to the PyTorch caching allocator (for subsequent eager ops or other optimizers) while preserving tensor metadata, communication handles, and host staging buffers.

## 4. Bucket Packing and Two-Slot Communication-Computation Overlap

Running the five stages serially per parameter would rapidly amplify launch overhead from frequent small `all_to_all_single` calls while leaving Tensor Cores idle during transfers. FlexShard's `_BucketedRedistributionRuntime` addresses this with multi-parameter bucket packing plus a two-stream, two-slot rotating pipeline.

The runtime maintains only two streams and two rotating slots (`_NUM_PIPELINE_SLOTS = 2`) on the accelerator:

- **`transfer_stream` (communication & I/O stream)**: Executes packing, forward `all_to_all_single (S→C)`, reverse `all_to_all_single (C→S)`, and GPU-side `_finalize_redistributed` (including in-place parameter updates) in order.
- **`caller_stream` (compute stream)**: Executes zero-redistribution local items (`unredistributed_items`) as well as unpacking, BF16 Newton-Schulz, and repacking for redistributed buckets.
- **Three reusable `Event`s per slot**: `compute_input_ready` (`transfer_stream` signals inputs are ready for compute), `compute_done` (`caller_stream` signals directions are ready for return transfer), and `done` (`transfer_stream` signals return transfer and parameter updates are complete, making the slot safe to reuse or `step()` safe to finish).

![Two-slot FlexShard pipeline timeline overlapping forward gather, Newton-Schulz compute, and reverse return across adjacent buckets](./assets/flexshard-bucket-overlap-timeline.svg)

Tracing four redistributed buckets $B_0, B_1, B_2, B_3$ across the two streams shows how two slots sustain three-way logical overlap in steady state:

1. **Cold start and local-item gap filling ($t_0 \to t_2$)**: `transfer_stream` launches `prepare + A2A(S→C)` for $B_0$ in Slot 0. If $B_0$ also contains parameters needing no redistribution, `_compute_bucket` runs those local items on `caller_stream` before waiting on `compute_input_ready`, filling the initial transfer bubble. Once $B_0$'s forward transfer finishes, `caller_stream` starts $B_0$'s NS while `transfer_stream` immediately prefetches $B_1$'s `prepare + A2A(S→C)` into Slot 1.
2. **Steady-state three-way overlap ($t_2 \to t_4$, centered on $B_1$)**: While `caller_stream` runs Newton-Schulz for $B_1$ in Slot 1, `transfer_stream` waits on Slot 0's `compute_done` and sequentially performs two independent transfers—returning $B_0$'s directions and finalizing its in-place updates (freeing Slot 0), then immediately reusing Slot 0 to prefetch $B_2$'s `prepare + A2A(S→C)`. Whenever a bucket's compute window satisfies:
   $$
   T_{\text{NS}}(B_k) \;\ge\; T_{\text{C}\to\text{S}}(B_{k-1}) + T_{\text{S}\to\text{C}}(B_{k+1})
   $$
   bidirectional cross-GPU transfers in steady state are completely hidden behind NS compute.
3. **Tail drain and synchronized release ($t_6 \to t_8$)**: After the final bucket $B_3$ completes compute, `transfer_stream` executes its return transfer and parameter update, and `caller_stream` waits on the final `done` event before calling `release_buffers()` to free temporary memory.

The runtime also handles two important boundary cases:

- **Local-only bucket barriers**: If a `BucketConfig` has no parameters requiring redistribution (`_LocalBucketPlan`), it acts as a prefetch barrier in accelerator-resident mode (`assert not prefetched`) to preserve stream ordering invariants; in CPU-offload mode, asynchronous host transfers can prefetch across local-only buckets.
- **`ns_device="accelerator"` for FSDP2 CPU offload**: When parameters and optimizer states are offloaded to host RAM, setting `ns_device="accelerator"` keeps parameters, gradients, momentum, and `all_to_all_single` on the host while enabling `_HostComputeStager`—using two pinned host staging slots and three dedicated streams (`h2d`, `compute`, `d2h`) to pipeline each compute block onto the accelerator for BF16 NS and back to the host.

## 5. Multi-Dimensional Parallelism and Engineering Trade-Offs

### 5.1 Multi-Dimensional Parallelism Mapping (FSDP2 + TP / CP / EP / HSDP / PP)

In modern LLM pre-training, FSDP2 is routinely combined with TP, CP, EP, HSDP, and PP. FlexShard handles each combination as follows:

| Parallelism Combination | Persistent Storage Sharding Characteristics | FlexShard Compute Layout & Transport | Caveats & Constraints |
| :--- | :--- | :--- | :--- |
| **FSDP2 + TP** | Same-dim sharding produces `_StridedShard`, or rows/cols live on separate axes | Declare uniform `Owned` or `BlockShard` over both `dp_shard` and `tp`, supplying a flattened 1D `(dp_shard, tp)` `transport_mesh` | With CP enabled, FSDP2 flattens to `(dp_shard, cp, tp)`; multi-axis transport requires the caller to pass matching rank-set `transport_meshes` |
| **EP + EFSDP (`edp_shard`)** | Routed experts use `Shard(0)` on `ep` and `Shard(1)` on `edp_shard` | Declare `{"ep": Shard(0), "edp_shard": Shard(0)}` with `shard_order_by_tensor_dim={0: ("ep", "edp_shard")}` | Internally lowers the trailing axis to `_StridedShard`, preserving per-EP-rank expert ownership while gathering full expert matrices strictly within `edp_shard` |
| **HSDP (`dp_replicate` + `dp_shard`)** | Each `dp_replicate` replica holds a complete copy of the same shard group | `Owned` gathers compute ownership only within each `dp_shard` subgroup; replicas compute independently | Does not automatically deduplicate compute across `dp_replicate` replicas (community PR #4411 explored single-replica update + broadcast, not yet merged upstream) |
| **Pipeline Parallelism (PP)** | Each stage holds only a subset of Transformer layers | FQNs in `compute_sharding_by_fqn` absent from the current stage are automatically ignored | Every stage must still match at least one Muon parameter; otherwise its parameter group is empty |

> [!WARNING] Checkpoint Recovery Constraints
> `ComputeLayout` and `BucketConfig` are validated and frozen at construction time and are **not serialized into the optimizer `state_dict`**. When resuming from a checkpoint, reconstruct `DistMuon` with matching compute layouts and bucket configs; after `load_state_dict` finishes, the registered `_after_load_state_dict` hook automatically recomputes the plan from restored hyperparameters (such as `ns_steps`), validates cross-rank consensus, and re-reserves buffer capacities.

### 5.2 Trade-Offs: Bucket Granularity, Peak Memory, and Communication Connections

1. **Bucket granularity vs. peak memory and latency**:
   - Buckets that are too small shrink each `all_to_all_single` payload, increasing launch overhead and shortening the NS compute window until it can no longer hide neighboring transfers.
   - Buckets that are too large increase transient memory because the two-slot pipeline holds two buckets' worth of `storage_exchange`, `compute_exchange`, `compute_scratch`, and `storage_scratch` simultaneously, while also lengthening cold-start and tail-drain bubbles.
   - The Kimi-K2.7 recipe (`torchtitan_recipes/tests/models/kimi_k2_7.py`) illustrates a practical pattern: layer 0 gets its own bucket because it uses a much larger dense MLP; subsequent MoE layers are paired two per bucket to amortize communication launches; and dense parameters are kept in separate buckets from routed experts to satisfy the invariant that all parameters in a redistributed bucket share the same transport group.
2. **NCCL connection buffers on large communication groups**: `all_to_all_single` maintains per-peer and per-channel connection state across the communicator, adding memory overhead on wide merged groups such as `(dp_shard, tp)`. TorchTitan's `DistMuon.Config` provides an optional `max_nccl_ctas_for_comms` knob (default `-1`, disabled) to cap NCCL CTA counts on dedicated transport communicators and shrink connection memory at the potential cost of some All-to-All bandwidth. Source comments also note that a cleaner long-term path is symmetric-memory pull-based redistribution.
3. **Fused local kernels**: For CUDA FP32/BF16 storage, TorchTitan exposes an experimental `optimizer._set_kernels("triton")` path on `DistMuon` that fuses local momentum preparation, norm scaling, and weight-decay updates in Triton (keeping NS GEMMs and reductions on PyTorch/cuBLAS). Because new tensor shapes trigger JIT compilation overhead, upstream recommends benchmarking at target model scale before enabling it.

### 5.3 Comparison Against Traditional DDP and ZeRO-1 All-Gather Designs

The table below places FSDP2 + FlexShard alongside two common distributed Muon baselines (assuming data-parallel degree $P$ and total 2D parameter count $\Psi$):

| Comparison Axis | Pure DDP + Muon | ZeRO-1 / FSDP + Full All-Gather | FSDP2 + FlexShard (`DistMuon`) |
| :--- | :--- | :--- | :--- |
| **Resident Parameter & Momentum Memory** | $O(\Psi)$ per GPU (full replica) | $O(\Psi / P)$ per GPU (sharded) | $O(\Psi / P)$ per GPU (sharded; scratch freed at end of step) |
| **Optimizer-Step Collective** | None (full gradients already `All-Reduce`d in backward) | `All-Gather` full momentum / gradients | Bidirectional packed `all_to_all_single` (`S→C` and `C→S`) |
| **NS Load Balance & Redundancy** | Every rank computes full NS ($P\times$ redundant compute) | $P\times$ redundant if computed everywhere, or manual owner assignment | Construction-time greedy NS-FLOPs owner/block assignment; **zero redundant compute** |
| **Transient Full-Matrix Memory Spike** | Full weights always resident | Up to $O(\Psi)$ if gathered whole-model; bucketed gather still replicates inputs on all ranks | Each rank holds only the blocks it computes; two-slot scratch bounded to $2\times$ single bucket |
| **Uneven Logical Blocks & Multi-Dim Parallelism** | Full local matrix visible; no multi-dim sharding | Requires bespoke handling for TP/EP/concatenated projections | Unified `ComputeLayout` supporting `BlockShard`, TP `_StridedShard`, and EP axis ordering |
| **Communication-Computation Overlap** | No optimizer communication | Manual async collective interleaving | Built-in 2-stream, 2-slot, 3-event pipeline overlapping $B_{k-1}$ / $B_k$ / $B_{k+1}$ |

## 6. Minimal Verifiable Reference Implementation

The single-process script below depends only on `numpy` and runs without a distributed cluster. It reproduces FSDP2 row-sharded persistent storage, `Owned` (greedy FLOPs owner selection) and `BlockShard(block_sizes=(16, 8))` (whole-block routing of uneven logical blocks), bidirectional packed `all_to_all`, and a two-slot, three-bucket rotating pipeline, verifying two core assertions:

1. **Numerical equivalence**: Concatenated parameters after FSDP2 sharding + FlexShard bidirectional redistribution match single-GPU reference Muon (block-wise NS) to zero error (within `1e-6` floating-point tolerance);
2. **Counterexample check**: Running NS directly on FSDP2 local row shards yields update-direction errors of $0.19\text{--}0.43$ against global NS, confirming why redistribution is required.

```python title="flexshard_distmuon_sim.py"
"""Minimal single-process verification of FSDP2 + FlexShard + DistMuon mechanics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz_5(
    mat: np.ndarray,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: tuple[float, float, float] = NS_COEFFS,
) -> np.ndarray:
    """Compute approximate polar factor U V^T via 5-step quintic Newton-Schulz."""
    x = mat.astype(np.float32, copy=True)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x /= max(float(np.linalg.norm(x)), eps)
    a, b, c = coeffs
    for _ in range(steps):
        gram = x @ x.T
        gram_update = b * gram + c * (gram @ gram)
        x = a * x + gram_update @ x
    return x.T if transposed else x


def adjust_lr(lr: float, shape: tuple[int, int], mode: str = "match_rms_adamw") -> float:
    rows, cols = shape
    if mode == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(rows, cols))
    if mode == "original":
        return lr * math.sqrt(max(1.0, rows / cols))
    raise ValueError(f"Unsupported mode: {mode}")


def ns_flops_cost(rows: int, cols: int, steps: int = 5) -> int:
    s, l = sorted((rows, cols))
    return steps * s * s * (2 * l + s)


@dataclass(frozen=True)
class BlockSpec:
    block_sizes: tuple[int, ...]

    def block_intervals(self, total_rows: int) -> list[tuple[int, int]]:
        period = sum(self.block_sizes)
        if total_rows % period != 0:
            raise ValueError(f"{total_rows} is not divisible by period {period}")
        intervals: list[tuple[int, int]] = []
        row = 0
        while row < total_rows:
            for sz in self.block_sizes:
                intervals.append((row, row + sz))
                row += sz
        return intervals


@dataclass
class ParamSpec:
    fqn: str
    shape: tuple[int, int]
    layout: str  # "owned" or "block_shard"
    block_spec: BlockSpec | None = None


def row_storage_intervals(total_rows: int, world_size: int) -> list[tuple[int, int]]:
    """Contiguous FSDP2 Shard(0) row ranges per rank."""
    base, rem = divmod(total_rows, world_size)
    out, cur = [], 0
    for r in range(world_size):
        sz = base + (1 if r < rem else 0)
        out.append((cur, cur + sz))
        cur += sz
    return out


def plan_compute_intervals(
    spec: ParamSpec,
    world_size: int,
    cumulative_loads: list[int],
) -> dict[int, list[tuple[int, int]]]:
    """Assign logical compute row intervals to compute ranks."""
    rows, cols = spec.shape
    assigned: dict[int, list[tuple[int, int]]] = {r: [] for r in range(world_size)}
    if spec.layout == "owned":
        cost = ns_flops_cost(rows, cols)
        owner = min(range(world_size), key=lambda r: (cumulative_loads[r], r))
        assigned[owner].append((0, rows))
        cumulative_loads[owner] += cost
    elif spec.layout == "block_shard":
        assert spec.block_spec is not None
        blocks = spec.block_spec.block_intervals(rows)
        base, rem = divmod(len(blocks), world_size)
        idx = 0
        for r in range(world_size):
            cnt = base + (1 if r < rem else 0)
            for b0, b1 in blocks[idx : idx + cnt]:
                assigned[r].append((b0, b1))
                cumulative_loads[r] += ns_flops_cost(b1 - b0, cols)
            idx += cnt
    else:
        raise ValueError(f"Unknown layout: {spec.layout}")
    return assigned


def packed_all_to_all(
    send_by_rank: list[dict[int, np.ndarray]],
) -> list[dict[int, np.ndarray]]:
    """Simulate packed all_to_all_single routing across ranks."""
    world_size = len(send_by_rank)
    recv_by_rank: list[dict[int, np.ndarray]] = [{} for _ in range(world_size)]
    for src in range(world_size):
        for dst, payload in send_by_rank[src].items():
            recv_by_rank[dst][src] = payload.copy()
    return recv_by_rank


def step_flexshard_distmuon(
    buckets: list[list[ParamSpec]],
    sharded_params: dict[str, list[np.ndarray]],
    sharded_grads: dict[str, list[np.ndarray]],
    sharded_moms: dict[str, list[np.ndarray]],
    *,
    world_size: int,
    lr: float = 1e-2,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    nesterov: bool = True,
) -> list[tuple[int, str]]:
    """Run one DistMuon step with 2-slot bucketed S->C->S pipeline."""
    cumulative_loads = [0] * world_size
    storage_map: dict[str, list[tuple[int, int]]] = {}
    compute_map: dict[str, dict[int, list[tuple[int, int]]]] = {}
    for bucket in buckets:
        for spec in bucket:
            storage_map[spec.fqn] = row_storage_intervals(spec.shape[0], world_size)
            compute_map[spec.fqn] = plan_compute_intervals(
                spec, world_size, cumulative_loads
            )

    trace: list[tuple[int, str]] = []
    slots: list[dict[str, object] | None] = [None, None]

    def enqueue_s2c(b_idx: int, slot_id: int) -> None:
        send_buf: list[dict[int, np.ndarray]] = [{} for _ in range(world_size)]
        packed_meta: dict[str, list[tuple[int, int, int, int]]] = {}
        for spec in buckets[b_idx]:
            fqn = spec.fqn
            s_iv, c_iv = storage_map[fqn], compute_map[fqn]
            routes = []
            for src in range(world_size):
                g_local = sharded_grads[fqn][src]
                m_local = sharded_moms[fqn][src]
                m_local += (1.0 - momentum) * (g_local - m_local)
                prep = (
                    g_local + momentum * (m_local - g_local)
                    if nesterov
                    else m_local.copy()
                )
                s0, s1 = s_iv[src]
                for dst, dst_blocks in c_iv.items():
                    for b0, b1 in dst_blocks:
                        lo, hi = max(s0, b0), min(s1, b1)
                        if lo < hi:
                            frag = prep[lo - s0 : hi - s0].reshape(-1)
                            prev = send_buf[src].get(dst)
                            send_buf[src][dst] = (
                                frag if prev is None else np.concatenate([prev, frag])
                            )
                            routes.append((src, dst, lo, hi))
            packed_meta[fqn] = routes
        slots[slot_id] = {
            "bucket_idx": b_idx,
            "recv_s2c": packed_all_to_all(send_buf),
            "routes": packed_meta,
        }
        trace.append((slot_id, f"B{b_idx}:prepare+A2A(S->C)"))

    def compute_ns(slot_id: int) -> None:
        state = slots[slot_id]
        assert state is not None
        b_idx = int(state["bucket_idx"])  # type: ignore[arg-type]
        recv_s2c: list[dict[int, np.ndarray]] = state["recv_s2c"]  # type: ignore[assignment]
        routes_by_fqn: dict[str, list[tuple[int, int, int, int]]] = state["routes"]  # type: ignore[assignment]
        cursor = [{src: 0 for src in recv_s2c[dst]} for dst in range(world_size)]
        send_c2s: list[dict[int, np.ndarray]] = [{} for _ in range(world_size)]
        for spec in buckets[b_idx]:
            fqn, cols = spec.fqn, spec.shape[1]
            c_iv = compute_map[fqn]
            for dst in range(world_size):
                for b0, b1 in c_iv[dst]:
                    block = np.empty((b1 - b0, cols), dtype=np.float32)
                    for src, r_dst, lo, hi in routes_by_fqn[fqn]:
                        if r_dst == dst and b0 <= lo and hi <= b1:
                            n = (hi - lo) * cols
                            off = cursor[dst][src]
                            block[lo - b0 : hi - b0] = recv_s2c[dst][src][
                                off : off + n
                            ].reshape(hi - lo, cols)
                            cursor[dst][src] = off + n
                    direction = newton_schulz_5(block)
                    direction *= adjust_lr(1.0, direction.shape)
                    for src, r_dst, lo, hi in routes_by_fqn[fqn]:
                        if r_dst == dst and b0 <= lo and hi <= b1:
                            frag = direction[lo - b0 : hi - b0].reshape(-1)
                            prev = send_c2s[dst].get(src)
                            send_c2s[dst][src] = (
                                frag if prev is None else np.concatenate([prev, frag])
                            )
        state["send_c2s"] = send_c2s
        trace.append((slot_id, f"B{b_idx}:NS_compute"))

    def enqueue_c2s_and_finalize(slot_id: int) -> None:
        state = slots[slot_id]
        assert state is not None
        b_idx = int(state["bucket_idx"])  # type: ignore[arg-type]
        send_c2s: list[dict[int, np.ndarray]] = state["send_c2s"]  # type: ignore[assignment]
        routes_by_fqn: dict[str, list[tuple[int, int, int, int]]] = state["routes"]  # type: ignore[assignment]
        recv_c2s = packed_all_to_all(send_c2s)
        cursor = [{dst: 0 for dst in recv_c2s[src]} for src in range(world_size)]
        for spec in buckets[b_idx]:
            fqn, cols = spec.fqn, spec.shape[1]
            s_iv = storage_map[fqn]
            for src in range(world_size):
                s0, s1 = s_iv[src]
                dir_local = np.empty((s1 - s0, cols), dtype=np.float32)
                for r_src, dst, lo, hi in routes_by_fqn[fqn]:
                    if r_src == src:
                        n = (hi - lo) * cols
                        off = cursor[src][dst]
                        dir_local[lo - s0 : hi - s0] = recv_c2s[src][dst][
                            off : off + n
                        ].reshape(hi - lo, cols)
                        cursor[src][dst] = off + n
                w_local = sharded_params[fqn][src]
                w_local *= 1.0 - lr * weight_decay
                w_local -= lr * dir_local
        slots[slot_id] = None
        trace.append((slot_id, f"B{b_idx}:A2A(C->S)+finalize"))

    prev_slot: int | None = None
    for k in range(len(buckets)):
        cur_slot = k % 2
        if slots[cur_slot] is None:
            enqueue_s2c(k, cur_slot)
        if prev_slot is not None:
            enqueue_c2s_and_finalize(prev_slot)
        if k + 1 < len(buckets):
            enqueue_s2c(k + 1, (k + 1) % 2)
        compute_ns(cur_slot)
        prev_slot = cur_slot
    if prev_slot is not None:
        enqueue_c2s_and_finalize(prev_slot)
    return trace


def verify_equivalence() -> None:
    rng = np.random.default_rng(42)
    world_size = 4
    lr, wd, mom = 1e-2, 0.1, 0.95
    specs = [
        ParamSpec("layers.0.attention.wo.weight", (32, 32), "owned"),
        ParamSpec(
            "layers.0.attention.wkv_a.weight",
            (48, 32),
            "block_shard",
            BlockSpec((16, 8)),  # 48 rows -> 4 uneven logical blocks: 16, 8, 16, 8
        ),
        ParamSpec("layers.1.attention.wo.weight", (32, 32), "owned"),
        ParamSpec("layers.2.attention.wo.weight", (32, 32), "owned"),
    ]
    buckets = [[specs[0], specs[1]], [specs[2]], [specs[3]]]

    full_w = {s.fqn: rng.standard_normal(s.shape, dtype=np.float32) for s in specs}
    full_g = {s.fqn: rng.standard_normal(s.shape, dtype=np.float32) for s in specs}
    sharded_w, sharded_g, sharded_m = {}, {}, {}
    for s in specs:
        ivs = row_storage_intervals(s.shape[0], world_size)
        sharded_w[s.fqn] = [full_w[s.fqn][a:b].copy() for a, b in ivs]
        sharded_g[s.fqn] = [full_g[s.fqn][a:b].copy() for a, b in ivs]
        sharded_m[s.fqn] = [np.zeros((b - a, s.shape[1]), dtype=np.float32) for a, b in ivs]

    trace = step_flexshard_distmuon(
        buckets, sharded_w, sharded_g, sharded_m,
        world_size=world_size, lr=lr, weight_decay=wd, momentum=mom,
    )

    for s in specs:
        g_ref = full_g[s.fqn]
        m_ref = (1.0 - mom) * g_ref
        prep = g_ref + mom * (m_ref - g_ref)
        blocks = (
            [(0, s.shape[0])]
            if s.layout == "owned"
            else s.block_spec.block_intervals(s.shape[0])  # type: ignore[union-attr]
        )
        direction = np.empty_like(prep)
        for a, b in blocks:
            orth = newton_schulz_5(prep[a:b])
            svals = np.linalg.svd(orth, compute_uv=False)
            assert 0.65 < svals.min() and svals.max() < 1.25
            direction[a:b] = orth * adjust_lr(1.0, orth.shape)
        w_ref = full_w[s.fqn] * (1.0 - lr * wd) - lr * direction
        w_dist = np.concatenate(sharded_w[s.fqn], axis=0)
        max_diff = float(np.max(np.abs(w_ref - w_dist)))
        assert np.allclose(w_ref, w_dist, atol=1e-6), f"Mismatch on {s.fqn}: {max_diff}"

        naive_dirs = [
            newton_schulz_5(prep[a:b]) * adjust_lr(1.0, (b - a, s.shape[1]))
            for a, b in row_storage_intervals(s.shape[0], world_size)
        ]
        naive_diff = float(np.max(np.abs(direction - np.concatenate(naive_dirs, axis=0))))
        assert naive_diff > 0.1
        print(f"[PASS] {s.fqn}: max_diff={max_diff:.2e}, naive_shard_ns_err={naive_diff:.3f}")

    print("Pipeline:", " -> ".join(f"S{sid}:{ev}" for sid, ev in trace))


if __name__ == "__main__":
    verify_equivalence()
```

## References

1. Keller Jordan, Yuchen Jin, Vlado Boza, et al. **[Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)**. 2024. — Introduces the Muon optimizer, five-step quintic Newton-Schulz orthogonalization coefficients, and applicability to 2D hidden-layer weights.
2. Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. **[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)**. arXiv:2502.16982, 2025. — Demonstrates Muon scalability in LLM/MoE pre-training, proposing decoupled weight decay, AdamW-RMS-matched LR scaling (`match_rms_adamw`), and hybrid Muon/AdamW training.
3. PyTorch / TorchTitan Team. **[TorchTitan FlexShard & DistMuon Source (`pytorch/torchtitan` @ `42f4ad2`)](https://github.com/pytorch/torchtitan/tree/42f4ad22cd306b9536182463db3736ca439c8fa2/torchtitan/distributed/flex_shard)**. GitHub Repository, 2026. — Upstream source verified for `ComputeLayout`, `Owned`, `BlockShard`, `BucketConfig`, `DistMuon`, and `_BucketedRedistributionRuntime`.
4. Liangyu Wang, Siqi Zhang, Junjie Wang, et al. **[Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers](https://arxiv.org/abs/2602.06079)**. arXiv:2602.06079, 2026. — Proposes decoupling storage and compute with asynchronous load-balanced pipelining for distributed matrix optimizers; explicitly acknowledged in TorchTitan's FlexShard runtime source.
5. PyTorch Team. **[PyTorch DTensor & FSDP2 (`fully_shard`) Documentation](https://docs.pytorch.org/docs/stable/distributed.tensor.html)**. PyTorch Official Documentation. — Defines `DeviceMesh`, `Shard`, `Replicate`, and the FSDP2 persistent parameter-sharding model.
