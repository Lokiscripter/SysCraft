---
title: "Ascend NPU Memory Hierarchy and Debugging: HBM Ownership, Allocators, and Memory Snapshots"
subtitle: "CANN and torch_npu memory ownership, observability tool boundaries, NPUCachingAllocator and NpuWorkspaceAllocator mechanics, and workflows for OOM, leaks, and fragmentation"
keywords: ["Ascend NPU", "Memory Optimization", "CachingAllocator", "Memory Snapshot", "Debugging"]
summary: "When debugging memory anomalies on Ascend NPUs, npu-smi totals often diverge from PyTorch metrics. This article maps HBM ownership across the OS, CANN, and torch_npu, compares four observability tools, explains NPUCachingAllocator and NpuWorkspaceAllocator, and outlines steps for diagnosing OOM, leaks, and fragmentation."
sourceUpdated: "2026-12-29"
---

Two symptoms appear frequently when debugging memory issues on Ascend NPUs. First, `npu-smi info` reports HBM near capacity while `torch.npu.memory_allocated()` stays well below the device limit. Second, code deletes tensors, yet neither `reserved` nor device memory drops. Both symptoms happen because the device layer, CANN stack, and PyTorch allocators each own separate slices of HBM.

This article maps the HBM layers and the coverage of four observability tools. It compares memory composition across training, reinforcement learning, and `vllm-ascend` inference. Next, it explains `NPUCachingAllocator` and `NpuWorkspaceAllocator`, and closes with workflows for OOM, leaks, fragmentation, and Memory Snapshots.

## 1. HBM Memory Hierarchy and Coverage Boundaries of Four Observability Tools

PyTorch does not manage all Device High Bandwidth Memory (Device HBM) on an Ascend NPU. The used memory shown by `npu-smi info` splits into OS reservation and CANN ACL allocations. OS reservation is typically around $3\,\text{GiB}$ and varies by chip model and firmware. CANN memory splits further into non-framework components and the application process:

$$
\begin{aligned}
\text{HBM}_{\text{used}} &= \text{HBM}_{\text{OS}} + \text{HBM}_{\text{CANN}} \\
\text{HBM}_{\text{CANN}} &= \text{HBM}_{\text{CANN-other}} + \text{HBM}_{\text{APP}}
\end{aligned}
$$

$\text{HBM}_{\text{CANN-other}}$ covers memory allocated by CANN components such as Runtime, GE (Graph Engine compiler), and HCCL (collective communication library). It includes communication buffers and graph execution state.

$\text{HBM}_{\text{APP}}$ covers memory held by the training or inference process (`torch_npu` or MindSpore). Inside `torch_npu`, this region consists of three pools:

1. `NPUCachingAllocator` (Reserved) is the main PyTorch tensor pool. It holds reusable `inactive` blocks, `active_allocated` blocks for live tensors, and `active_awaiting_free` blocks waiting on cross-stream dependencies.
2. `NpuWorkspaceAllocator` (Reserved) is Ascend's dedicated operator workspace pool, enabled only under `TASK_QUEUE_ENABLE=2`. It holds temporary intermediate buffers for ACLNN operators.
3. Custom memory pools are managed by upper-layer frameworks through CANN memory pool APIs. One example is `CaMemAllocator` in `vllm-ascend`, which handles Sleep Mode weight offloading and restoration.

Each of the four common observability tools covers a different layer. Choosing the wrong tool hides the root cause:

![Ascend NPU HBM memory hierarchy and coverage boundaries of four observability tools](./assets/ascend-hbm-observability-layers.svg)

| Observability Tool | Coverage Layer | Visible Signals | Blind Spots | Best Used For |
| :--- | :--- | :--- | :--- | :--- |
| `npu-smi info` | Device HBM (global) | Total device memory, used memory, and per-process usage | Cannot distinguish OS, CANN, PyTorch, and custom pools | First-step check of global headroom and leftover processes |
| Ascend Profiler | CANN + Framework | CANN component memory curves, framework memory curves, operator alloc/free details aligned with timeline and call stacks | Cannot export a point-in-time block-level snapshot of `NPUCachingAllocator` | Pinpointing the execution phase and operators driving memory peaks |
| `msMemScope` (formerly `msLeaks`) | CANN + PyTorch details | Fine-grained CANN and tensor-level alloc/free events, leak detection, cross-step diffs, and automatic memory classification | Does not provide PyTorch `block_pool` block-level state snapshots | Diagnosing non-PyTorch leaks, cross-component attribution, and inefficient allocations |
| Memory Snapshot | `NPUCachingAllocator` | Complete segment and block states (`active_allocated`, `active_awaiting_free`, `inactive`), Python/C++ call stacks, and OOM event traces | Cannot see OS, CANN components, `NpuWorkspaceAllocator`, or external `aclrt` allocations | Pinpointing PyTorch tensor leaks, fragmentation, and OOM sites |

> [!IMPORTANT] Check the gap between `npu-smi` and `memory_reserved()` first
> If `npu-smi info` reports much higher used memory than `torch.npu.memory_reserved()`, the excess memory sits outside `NPUCachingAllocator`. Do not rely only on PyTorch snapshots. Use `msMemScope` or Ascend Profiler first to inspect HCCL buffers, GE graph compilation, `NpuWorkspaceAllocator`, or custom pools.

## 2. Memory Composition Across Workloads: Training, RL, and Inference

Before reducing peak memory, identify which tensors fill HBM in your workload and which execution stage hits the peak.

### 2.1 Supervised Training and Reinforcement Learning

Single-device peak memory during Transformer supervised training is roughly the sum of five terms:

$$
\text{Mem}_{\text{train}} \approx P + A + G + O + T
$$

Model parameters $P$ stay resident in HBM. In BF16 or FP16 mixed-precision training, $\Psi$ parameters occupy $2\Psi$ bytes.

Activations and intermediate states $A$ grow roughly linearly with batch size, sequence length, and layer count. They are typically the dominant variable in long-context training.

Gradients $G$ sit on the same scale as parameters: $2\Psi$ bytes in BF16, or $4\Psi$ bytes when stored in FP32.

Optimizer states $O$ also stay resident. Mixed-precision AdamW stores FP32 master weights ($4\Psi$) plus first- and second-order moments ($4\Psi + 4\Psi$), totaling $12\Psi$ bytes. Pure FP32 Adam omits separate master weights and uses $8\Psi$ bytes for moments.

Temporary tensors and workspaces $T$ include Softmax intermediates, ACLNN operator workspaces, HCCL communication buffers, and allocator headroom.

In supervised training, peak memory usually occurs in the mid-to-late backward pass. Saved forward activations have not been freed yet while gradient tensors are allocated and accumulated.

In reinforcement learning (such as veRL / HybridFlow), the cluster manages multiple model roles and switches between training and inference:

$$
\text{Mem}_{\text{RL}} \approx P_a + P_c + P_r + K + A + G + O + T
$$

Compared with supervised training, RL adds three components. Multi-role weights include Actor $P_a$, optional Critic $P_c$, and Reference/Reward $P_r$. Rollout engines hold the KV Cache $K$, and weight sync needs temporary buffers $T$ for All-Gather or resharding after an Actor update. RL therefore typically shows two peaks: one during high-concurrency long-context rollouts, and another during Actor/Critic backward passes and weight resharding.

### 2.2 Memory Planning in the vLLM-Ascend Inference Engine

Inference engines allocate memory differently from training. In `vllm-ascend`, the KV Cache Pool occupies most of HBM. The server pre-allocates this pool once at startup based on a fixed budget instead of requesting large blocks dynamically as requests arrive.

Startup memory planning runs in six sequential steps:

1. Initialize the worker and configure device and distributed runtime state.
2. Load model weights ($W$) permanently into HBM.
3. Multiply total device memory by `gpu_memory_utilization` to set the target budget $\text{Mem}_{\text{target}}$.
4. Run `profile_run` (a dummy forward pass) to measure peak non-KV memory $\text{Mem}_{\text{non-kv}}$, covering peak activations, non-framework overhead, workspaces, and optional ACLGraph buffers.
5. Compute the KV Cache Pool budget and verify the floor. If $\text{Mem}_{\text{kv-pool}}$ cannot hold at least one sequence of length `max_model_len`, startup exits with an error, so raise `gpu_memory_utilization` or lower `max_model_len`:
   $$
   \text{Mem}_{\text{kv-pool}} \approx \text{Mem}_{\text{target}} - \text{Mem}_{\text{non-kv}}
   $$
6. Pre-allocate the KV Cache Pool as fixed-size blocks or pages and assign them to the Block Manager.

At runtime, continuous batching moves requests in and out of active batches. PagedAttention maps logical sequences to non-contiguous physical blocks through Block Tables, and prefix caching reuses shared prefixes. Total runtime memory equals:

$$
\text{Mem}_{\text{infer}} \approx W + K + A + M + T
$$

Here $W$ is model weights, $K$ is the pre-allocated KV Cache Pool, and $A$ is temporary Prefill/Decode activations. $M$ covers scheduler state, Block Tables, and attention metadata, while $T$ covers ACLGraph buffers, workspaces, and communication buffers. High reported memory usage at runtime reflects this startup pre-allocation rather than a leak. Only block checkout, reuse, and return inside the pool change dynamically.

| Workload | Typical Peak Location | Most Sensitive Parameters | Common Peak-Reduction Levers |
| :--- | :--- | :--- | :--- |
| Supervised Training | Mid-to-late backward pass | Batch size, sequence length, layer count | Activation recomputation (Gradient Checkpointing), smaller micro-batch with gradient accumulation, ZeRO / FSDP / TP, BF16 mixed precision |
| Reinforcement Learning (veRL) | High-concurrency long-response rollout, training backward pass, and weight resharding | Group size $G$, max generation length, Critic enabled or not | Offload inactive model roles, cap concurrency and generation length, optimize weight-sync sharding, separate train/infer memory budgets |
| Inference (`vllm-ascend`) | Startup `profile_run`, runtime long-context large-batch Prefill | `gpu_memory_utilization`, `max_model_len`, concurrent request count | Lower `max_model_len` or max concurrency, enable Chunked Prefill and Prefix Caching, weight quantization and low-precision KV Cache, tensor parallelism |

## 3. PyTorch NPU Allocator Mechanics

At the application layer, `torch_npu` runs two separate allocators: `NPUCachingAllocator` for ordinary tensors and `NpuWorkspaceAllocator` for temporary operator workspaces.

### 3.1 NPUCachingAllocator: Segments, Block Pools, and Three-State Metrics

Calling `aclrtMalloc` and `aclrtFree` for every tensor is expensive. To reduce driver calls, `torch_npu` adopts PyTorch's caching allocator. It requests large contiguous segments from the CANN driver, splits them into per-stream blocks, and caches free blocks by size bucket in `block_pool`.

![NPUCachingAllocator segment layout, three-state metric inequality, and Memory Snapshot event flow](./assets/npu-caching-allocator-lifecycle.svg)

Across `torch.npu.memory_stats()` and standard APIs, three core metrics always satisfy:

$$
\text{allocated} \;\le\; \text{active} \;\le\; \text{reserved}
$$

Each gap corresponds to a specific internal state.

$\text{active} - \text{allocated}$ measures memory in the `active_awaiting_free` state (also called `active_pending_free` in some docs). Python has dropped all references to the tensor, but cross-stream asynchronous dependencies prevent the block from returning to the free pool yet.

$\text{reserved} - \text{active}$ measures `inactive` free blocks sitting in `block_pool`. The allocator keeps them cached for reuse rather than returning them to the CANN driver.

To explain why deleting a tensor may not reclaim memory immediately, distinguish same-stream free from cross-stream free.

#### Same-Stream Free

Operators enqueued on one stream execute serially in FIFO order. Suppose a tensor runs only on its creating stream. Any new operator queued after `del x` runs after earlier operators finish and will not overwrite live data. `NPUCachingAllocator` needs no device sync and immediately moves the block to `inactive` inside that stream's `block_pool`.

#### Cross-Stream Free

Suppose stream A creates a tensor and passes it to stream B (such as an HCCL stream) via `record_stream`. Calling `del x` on stream A cannot free the block immediately. The allocator logs `free_requested` and attaches an event marker. **`allocated` drops immediately while `active` stays unchanged**, and the block stays in `active_awaiting_free`. Once stream B's event finishes, the allocator triggers `free_completed`. Only then does **`active` drop and `inactive` rise** as the block returns to `block_pool`.

The table below traces a cross-stream tensor step by step across all four metrics:

| Stage | Code & Underlying Action | `reserved` | `allocated` | `active` | `inactive` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1. Initial allocation | `x = torch.empty(..., device="npu")`, pool has no free block, requests new segment from driver | Up | Up | Up | Unchanged (or split remainder) |
| 2. Compute & cross-stream use | `y = x + 1`, passes `x` to comm stream with `x.record_stream(comm_stream)` | Unchanged | Unchanged | Unchanged | Unchanged |
| 3. Reference dropped | `del x`, triggers `free_requested`, block enters `active_awaiting_free` | Unchanged | **Down** | **Unchanged** | Unchanged |
| 4. Async event completes | Comm stream event finishes, triggers `free_completed`, block returns to `block_pool` | Unchanged | Unchanged | **Down** | **Up** |
| 5. Subsequent reuse | `z = torch.empty(..., device="npu")`, reuses the `inactive` block directly | Unchanged | Up | Up | Down |

> [!NOTE] Why don't `npu-smi` and `memory_reserved()` drop after `del x`?
> `del x` moves the block back into `NPUCachingAllocator`'s `inactive` pool without calling `aclrtFree`. The allocator returns fully idle segments to the CANN driver only when `torch.npu.empty_cache()` runs or when a later allocation triggers OOM recovery cleanup.

### 3.2 NpuWorkspaceAllocator: Ascend's Dedicated Operator Workspace Allocator

When a model runs many small operators, host CPU dispatch can bottleneck execution. `torch_npu` controls its async task queue through `TASK_QUEUE_ENABLE`. Value `0` disables the queue for synchronous dispatch. Value `1` enables default async dispatch. Value `2` moves both operator dispatch and temporary workspace allocation onto the background thread.

Under `TASK_QUEUE_ENABLE=2`, `torch_npu` enables a separate `NpuWorkspaceAllocator` for ACLNN operator workspaces. This avoids lock contention and reuse conflicts with the main thread's `NPUCachingAllocator`.

![Ascend NpuWorkspaceAllocator single-block-per-stream grow-only and synchronous expansion flow](./assets/npu-workspace-allocator-flow.svg)

`NpuWorkspaceAllocator` is simpler than `NPUCachingAllocator` and has four defining behaviors.

#### Single Block per Stream

The global allocator maintains one `DeviceWorkspaceAllocator` per device. Each `aclrtStream` holds at most one `WorkspaceBlock` (`Map<aclrtStream, WorkspaceBlock*>`). There is no `block_pool`, no block splitting or coalescing, and no cross-stream `event_count` tracking.

#### Grow-Only Reuse and Synchronous Expansion

When an operator requests a workspace of size $S_{\text{req}}$, the allocator checks current capacity first. If a `WorkspaceBlock` already exists and $S_{\text{req}} \le \text{size}$, it returns the existing `data_ptr` immediately. If none exists or $S_{\text{req}} > \text{size}$, the allocator **synchronizes the device**, frees the old pointer, and rounds up to a $2\,\text{MiB}$ multiple ($\lceil S_{\text{req}} / 2\,\text{MiB}\rceil \times 2\,\text{MiB}$). It then calls `AclrtMallocAlign32` with the `ACL_MEM_MALLOC_HUGE_ONLY` huge-page flag and updates the map.

#### Deferred Physical Release

When an operator finishes and calls `free()`, the allocator only decrements `allocated_bytes` without calling `aclrtFree`, so $\text{allocated\_bytes} \le \text{reserved\_bytes}$ normally holds. Physical memory is released only during expansion replacement, `torch.npu.empty_cache()`, or OOM recovery cleanup.

#### Cleanup Order Relative to `NPUCachingAllocator`

On `empty_cache()` or OOM recovery, `torch_npu` clears `NpuWorkspaceAllocator` before `NPUCachingAllocator`. Because both share physical Device HBM, they compete for capacity.

> [!WARNING] Two practical caveats with `TASK_QUEUE_ENABLE=2`
> If an occasional oversized-shape operator runs on a stream, its `WorkspaceBlock` stays pinned at that peak size until `empty_cache()` runs, and pre-expansion device synchronization stalls the pipeline. When you hit `NPUWorkspaceAllocator tried to allocate ...`, test switching back to `TASK_QUEUE_ENABLE=1` to confirm whether workspace peaks caused the error.
>
> When enabling ACLGraph or NPU Graph capture in frameworks such as `vllm-ascend`, `TASK_QUEUE_ENABLE=2` is incompatible with graph capture and must be lowered to `1` or `0` per framework requirements.

## 4. Fast Triage and Mitigation for Typical Memory Anomalies

Production memory failures fall into four categories: peak OOM, memory leaks, memory fragmentation, and non-PyTorch spillover. Before tuning parameters, triage the failure using four metric trends:

| Anomaly Type | `allocated` Trend | `reserved` vs. `allocated` | `npu-smi` Behavior | Diagnosis & First Action |
| :--- | :--- | :--- | :--- | :--- |
| Peak OOM | Spikes suddenly on a step and hits the ceiling | Both climb together toward the limit | Near 100% | Real demand exceeds budget, lower single-step peak first (batch / seq len / recomputation) |
| Memory Leak | **Monotonically increases** across steps or request batches without dropping back | `allocated` tracks and steadily pushes up `reserved` | Climbs steadily until OOM after prolonged runs | Live tensors or autograd graphs are retained, trace references and capture a Memory Snapshot |
| Memory Fragmentation | Well below total HBM | **`reserved` is much larger than `allocated`**, yet large allocations fail | Appears to have headroom or full cache, restarting temporarily helps | Sufficient total free space but no contiguous large block, stabilize shapes or enable `expandable_segments` |
| Non-PyTorch Spillover | Low and steady | `reserved` is also low | **`npu-smi` is much higher than `reserved`** | Memory sits in CANN (HCCL/GE), `NpuWorkspaceAllocator`, or custom pools, inspect with `msMemScope` / Profiler |

### 4.1 Peak OOM: Lower the Peak Before Tuning Throughput

If logs report `NPU out of memory` while `torch.npu.max_memory_allocated()` keeps reaching new highs until hitting the cap, instantaneous demand exceeds HBM capacity. Track `max_memory_allocated()` rather than averages, and change one variable at a time.

#### Training

Reduce `micro_batch_size` and use gradient accumulation to preserve global batch size. Shorten per-step sequence length, or enable activation recomputation (Gradient Checkpointing) to trade extra forward compute for activation memory. Also verify that TP, FSDP, or ZeRO sharding is balanced across ranks.

#### Inference (`vllm-ascend`)

Check first whether the error occurs during startup `profile_run` or at runtime. Lower `max_model_len` or max concurrency, and tune `gpu_memory_utilization` to leave headroom for non-KV activations and workspaces. Enable Chunked Prefill, Prefix Caching, weight quantization, or higher tensor parallelism if needed.

### 4.2 Memory Leaks: Watch Whether `allocated` Keeps Climbing

Diagnose memory leaks strictly by checking whether **`torch.npu.memory_allocated()` keeps rising after each iteration or request batch**, not by high `reserved`. `torch.npu.empty_cache()` reclaims only `inactive` blocks and cannot free live tensors referenced from Python.

#### Common Training Leak Sources

Audit six frequent causes:

- Appending a graph-attached `loss` tensor to a list instead of calling `loss.item()`.
- Storing intermediate activations in global lists or dicts without `.detach().cpu()`.
- Omitting `torch.no_grad()` or `torch.inference_mode()` during evaluation.
- Setting `retain_graph=True` accidentally.
- Retaining NPU tensors inside forward/backward hooks or loggers.
- Failing to clear gradient accumulation dicts between steps.

#### Common Inference Leak Sources

Audit five frequent causes:

- Running post-processing or custom inference wrappers with autograd enabled.
- Caching unused `logits` or `hidden_states` tensors.
- Keeping intermediate tensors alive in streaming generator closures after aborted requests.
- Failing to unload dynamic LoRA adapters properly.
- Leaving tensors on NPU in colocated auxiliary modules (embedding, reranker, or reward).

### 4.3 Memory Fragmentation: Plenty of Total Free Space, No Contiguous Large Block

When a workload allocates and frees tensors of widely varying shapes, the allocator splits segments into scattered free blocks interleaved with live tensors. Whenever the condition below holds, a large allocation triggers OOM despite adequate total free memory:

$$
\sum_{k} \mathrm{gap}_k \;\ge\; S_{\mathrm{req}} \quad\text{and}\quad \max_{k}\, \mathrm{gap}_k \;<\; S_{\mathrm{req}}
$$

Common training triggers include dynamic batch sizes or sequence lengths, unstable padding, alternating multi-model execution, and variable-size recomputation buffers. Common inference triggers include auxiliary PyTorch modules sharing an NPU with `vllm-ascend`, leftover processes skewing `profile_run`, and frequent LoRA hot-swapping.

Mitigate fragmentation in three priority steps.

#### Stabilize Tensor Shapes

For training, apply bucketing or fixed padding and reuse fixed-size temporary buffers. For inference, cap extreme long requests and deploy auxiliary PyTorch modules separately from the vLLM process.

#### Enable Expandable Virtual Memory Segments

Set the environment variable below to enable virtual memory expansion in `NPUCachingAllocator`. It calls CANN virtual memory APIs (`aclrtReserveMemAddress`, `aclrtMallocPhysical`, and `aclrtMapMem`) to grow segments on demand and reduce fragmentation:

```bash
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
```

Some workloads also use custom fixed-address pools, such as `vllm-ascend`'s Sleep Mode `CaMemAllocator` or colocated RL setups. Verify that your version automatically toggles `expandable_segments` on entering custom pool contexts to avoid initialization conflicts.

#### Clear and Isolate at Phase Boundaries

Explicitly `del` unneeded objects and call `torch.npu.empty_cache()` at train/eval or model-switch boundaries. If an online serving worker is already severely fragmented, separating auxiliary modules and restarting the worker recovers fastest.

## 5. Pinpointing Memory Anomalies with Memory Snapshots

Once basic metrics confirm the problem lies inside `NPUCachingAllocator`, capturing a Memory Snapshot maps allocations down to the exact Python source line.

### 5.1 Capture Workflow and Minimal Script

Recording history adds per-event overhead (microsecond-level for Python stacks, higher for C++ stacks), and long runs grow snapshots to gigabytes. Never record an entire job. Bracket only the target window and bound `max_entries`:

1. Call `torch.npu.memory._record_memory_history()` before the target window with a bounded `max_entries` ring buffer.
2. Run the training step or inference requests under investigation.
3. Call `torch.npu.memory._dump_snapshot()` on completion or inside an OOM handler to save the `.pickle` file.
4. Disable recording in a `finally` block using `enabled=None` so later iterations stay fast.

```python title="npu_memory_snapshot.py"
from pathlib import Path
import torch
import torch_npu  # noqa: F401  # Register torch.npu backend and memory APIs


def run_with_npu_snapshot(
    step_fn,
    out_path: str = "npu_memory_snapshot.pickle",
    max_entries: int = 100_000,
) -> None:
    """Capture an Ascend NPU PyTorch memory snapshot over a target window and dump on OOM."""
    target = Path(out_path)
    # stacks can be "python", "cpp", or "all"; prefer "python" in production to limit overhead
    torch.npu.memory._record_memory_history(
        enabled="all",
        context="all",
        stacks="python",
        max_entries=max_entries,
    )
    try:
        step_fn()
        torch.npu.memory._dump_snapshot(str(target))
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() or "oom" in str(exc).lower():
            oom_path = target.with_name(f"{target.stem}_oom{target.suffix}")
            torch.npu.memory._dump_snapshot(str(oom_path))
        raise
    finally:
        # Always disable recording so ring buffering and stack capture do not slow later steps
        torch.npu.memory._record_memory_history(enabled=None)
```

For in-process assertions or live stats without disk writes, call `snap = torch.npu.memory._snapshot()` directly to inspect the returned dictionary in memory.

### 5.2 Snapshot Schema and Reading TraceEntry Events

The dictionary returned by `_snapshot()` contains two primary fields.

`segments` lists the underlying driver segments currently held by the allocator. Each segment records its base address, `total_size`, owning `stream`, `segment_type` (`"small"` or `"large"`), `allocated_size`, `active_size`, and subdivided `blocks`. Each block records `size`, `requested_size`, `address`, and state (`active_allocated`, `active_awaiting_free`, or `inactive`).

`device_traces` stores a chronological sequence of `TraceEntry` events carrying `action`, `addr`, `size`, `stream`, `timestamp`, and allocation call-stack `frames`. The eight core actions are:

| Action (`action`) | Trigger & Underlying Operation | What to Watch For |
| :--- | :--- | :--- |
| `alloc` | Allocator carves out or reuses a block | Corresponds to `allocated` rising and carries the tensor allocation call stack |
| `free_requested` | Logical tensor free received, but block cannot be reused yet due to async/cross-stream use | Marks `allocated` dropping as block enters `active_awaiting_free` |
| `free_completed` | Async or cross-stream dependency finishes and block returns to free pool | Marks `active` dropping as block becomes `inactive` |
| `segment_alloc` | Pool exhausted, calls `aclrtMalloc` to request a new segment from driver | Frequent occurrences signal sustained growth or fragmentation blocking reuse |
| `segment_map` | Calls `aclrtMapMem` to map new physical pages under virtual memory mode | Reflects segment expansion under `expandable_segments:True` |
| `segment_free` | Calls `aclrtFree` to return a fully idle segment to the driver | Typically triggered by `empty_cache()` or OOM recovery |
| `segment_unmap` | Calls `aclrtUnmapMem` to unmap physical pages in virtual memory mode | Segment reclamation under virtual memory mode |
| `oom` | Failed memory allocation site | Records the failed request `size` and remaining `device_free` at failure |

### 5.3 Five Practical Diagnostic Clues in the Visualizer

Drop the `.pickle` file into PyTorch's visualizer at [pytorch.org/memory_viz](https://pytorch.org/memory_viz). It parses snapshots locally in your browser without uploading data. Check five clues in order:

1. Check the last few entries before `oom` to see whether a single oversized `alloc` (peak OOM) or repeated `segment_alloc` calls triggered the failure.
2. Count `segment_alloc` frequency. If active tensor memory stays modest while the allocator keeps requesting new segments, pool blocks are too fragmented for current request sizes.
3. Measure the time gap between `free_requested` and `free_completed`. Large tensors lingering in `active_awaiting_free` indicate cross-stream lag, such as a compute stream outrunning a slow communication stream or unnecessary `record_stream` calls.
4. Inspect `inactive` block layout at the OOM event. Abundant scattered `inactive` blocks paired with a failed large allocation confirms fragmentation.
5. Group by call stack in the Active Memory Timeline. Hover over colored bands that issue repeated `alloc` calls across steps without matching frees to find the leaking Python filename and line number.

If Memory Snapshot shows ample headroom inside `reserved` while the device still hits OOM, the memory is consumed outside PyTorch's allocator. Return to Section 1's tool matrix. Run `msMemScope`'s automatic classification and leak detector, or inspect CANN (HCCL, GE, Runtime) and `NpuWorkspaceAllocator` in Ascend Profiler.

## References

1. Ascend Team. **[Ascend Extension for PyTorch (Ascend/pytorch)](https://github.com/Ascend/pytorch)**. GitHub Repository. — Open-source `torch_npu` implementation covering `NPUCachingAllocator`, `NpuWorkspaceAllocator`, `TASK_QUEUE_ENABLE`, `PYTORCH_NPU_ALLOC_CONF`, and memory snapshot APIs.
2. Ascend Team. **[MindStudio MemScope (Ascend/msmemscope)](https://github.com/Ascend/msmemscope)**. GitHub Repository. — Full-stack Ascend memory profiling and tuning tool (formerly `msLeaks`) covering fine-grained CANN and PyTorch event capture, leak detection, and automatic breakdowns.
3. vLLM-Ascend Team. **[vLLM-Ascend: Hardware Plugin for vLLM on Ascend NPU](https://github.com/vllm-project/vllm-ascend)**. GitHub Repository. — Ascend hardware plugin for vLLM, including `profile_run` memory budgeting, `CaMemAllocator` sleep offloading, and `expandable_segments` tuning practices.
4. PyTorch Team. **[PyTorch Memory Visualizer (memory_viz)](https://pytorch.org/memory_viz)**. PyTorch Official Tool. — Local browser-based offline visualizer for inspecting snapshots and allocation call stacks exported by `torch.npu.memory._dump_snapshot()`.
5. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**. SOSP 2023 / arXiv:2309.06180, 2023. — Introduces PagedAttention and paged KV Cache Pool management, establishing vLLM's startup pre-allocation architecture.
6. Guangming Sheng, Chi Zhang, Zilingfeng Ye, et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256, 2024. — The paper behind veRL, corresponding to the multi-role RL memory composition and weight synchronization analysis in this note.
