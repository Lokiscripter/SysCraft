---
title: "Ascend NPU Memory Hierarchy and Debugging in Practice: From HBM Architecture and Allocators to Memory Snapshots"
subtitle: "Mapping CANN and torch_npu memory ownership, observability tool boundaries, NPUCachingAllocator and NpuWorkspaceAllocator mechanics, and workflows for diagnosing OOM, leaks, and fragmentation"
keywords: ["Ascend NPU", "Memory Optimization", "CachingAllocator", "Memory Snapshot", "Debugging"]
summary: "When debugging memory anomalies on Ascend NPUs, npu-smi totals often diverge from PyTorch metrics. This note breaks down HBM ownership across the OS, CANN, and torch_npu, compares the coverage of four observability tools, explains allocation and reclamation in NPUCachingAllocator and NpuWorkspaceAllocator, and outlines practical steps for diagnosing OOM, memory leaks, and fragmentation."
sourceUpdated: "2026-12-08"
---

When troubleshooting memory issues on Ascend NPUs, two symptoms show up repeatedly: first, `npu-smi info` reports memory near capacity while `torch.npu.memory_allocated()` stays well below the card limit; second, the code has already deleted tensors, yet neither `reserved` nor device memory drops. Both symptoms come down to separate memory ownership across the device layer, the CANN stack, and the PyTorch allocator layer.

This note starts by breaking down the HBM hierarchy and the coverage boundaries of four observability tools, then analyzes memory composition across training, reinforcement learning, and `vllm-ascend` inference, next explains allocation and reclamation in `NPUCachingAllocator` and `NpuWorkspaceAllocator`, and closes with practical diagnostic workflows for OOM, memory leaks, fragmentation, and Memory Snapshots.

## 1. HBM Memory Hierarchy and Coverage Boundaries of Four Observability Tools

Device High Bandwidth Memory (Device HBM) on an Ascend NPU is not managed solely by PyTorch. The used memory reported by `npu-smi info` splits into two parts: fixed OS reservation (typically around $3\,\text{GiB}$, varying with chip model and firmware version) and memory allocated through CANN ACL APIs. CANN memory further splits into non-framework components and the application process:

$$
\begin{aligned}
\text{HBM}_{\text{used}} &= \text{HBM}_{\text{OS}} + \text{HBM}_{\text{CANN}} \\
\text{HBM}_{\text{CANN}} &= \text{HBM}_{\text{CANN-other}} + \text{HBM}_{\text{APP}}
\end{aligned}
$$

- **$\text{HBM}_{\text{CANN-other}}$**: Memory allocated by CANN components such as Runtime, GE (Graph Engine compiler), and HCCL (collective communication library), including communication buffers and graph execution state.
- **$\text{HBM}_{\text{APP}}$**: Memory held by the training or inference process (`torch_npu` or MindSpore). In `torch_npu`, this space consists of three caching pools:
  1. `NPUCachingAllocator` (Reserved): The main PyTorch tensor caching pool, containing reusable free blocks (`inactive`), blocks backing live tensors (`active_allocated`), and blocks waiting to be freed due to cross-stream dependencies (`active_awaiting_free`).
  2. `NpuWorkspaceAllocator` (Reserved): Ascend's dedicated operator workspace caching pool, enabled only when `TASK_QUEUE_ENABLE=2`, storing temporary intermediate buffers used during ACLNN operator execution.
  3. Custom memory pools: Memory managed directly by upper-layer frameworks via CANN memory pool APIs, such as `CaMemAllocator` used by `vllm-ascend` for Sleep Mode weight offloading and restoration.

The four commonly used observability tools cover different layers. Picking the wrong tool leaves the root cause invisible:

![Ascend NPU HBM memory hierarchy and coverage boundaries of four observability tools](./assets/ascend-hbm-observability-layers.svg)

| Observability Tool | Coverage Layer | Visible Signals | Blind Spots | Best Used For |
| :--- | :--- | :--- | :--- | :--- |
| `npu-smi info` | Device HBM (global) | Total device memory, used memory, and per-process usage | Cannot distinguish OS, CANN, PyTorch, and custom pools | First-step check of global headroom and leftover processes |
| Ascend Profiler | CANN + Framework | CANN component memory curves, framework memory curves, operator alloc/free details aligned with timeline and call stacks | Cannot export a point-in-time block-level snapshot of `NPUCachingAllocator` | Pinpointing the execution phase and operators driving memory peaks |
| `msMemScope` (formerly `msLeaks`) | CANN + PyTorch details | Fine-grained CANN and tensor-level alloc/free events, leak detection, cross-step diffs, and automatic memory breakdown | Does not provide PyTorch `block_pool` block-level state snapshots | Diagnosing non-PyTorch leaks, cross-component breakdowns, and inefficient allocations |
| Memory Snapshot | `NPUCachingAllocator` | Complete segment and block states (`active_allocated`, `active_awaiting_free`, `inactive`), Python/C++ call stacks, and OOM event traces | Cannot see OS, CANN components, `NpuWorkspaceAllocator`, or external `aclrt` allocations | Pinpointing PyTorch tensor leaks, fragmentation, and OOM sites |

> [!IMPORTANT] Check the gap between `npu-smi` and `memory_reserved()` first
> If used memory in `npu-smi info` is much higher than `torch.npu.memory_reserved()`, the excess memory lives outside `NPUCachingAllocator`. Do not look only at PyTorch snapshots—use `msMemScope` or Ascend Profiler first to inspect HCCL communication buffers, GE graph compilation, `NpuWorkspaceAllocator`, or custom pools.

## 2. Memory Composition Across Workloads: Training, RL, and Inference

Before trying to bring down peak memory, identify which components fill HBM in your workload and which execution phase hits the peak.

### 2.1 Supervised Training and Reinforcement Learning

Single-device peak memory during Transformer supervised training is approximately the sum of five terms:

$$
\text{Mem}_{\text{train}} \approx P + A + G + O + T
$$

- **$P$ (Model Parameters)**: Persistent in HBM. In BF16/FP16 mixed-precision training, weights for $\Psi$ parameters occupy $2\Psi$ bytes.
- **$A$ (Activations and Intermediate States)**: Scales roughly linearly with batch size, sequence length, and layer count; typically the dominant variable in long-context training.
- **$G$ (Gradients)**: Usually on the same order as parameters ($2\Psi$ bytes in BF16; $4\Psi$ bytes if kept in FP32).
- **$O$ (Optimizer States)**: Persistent in HBM. Standard mixed-precision AdamW keeps FP32 master weights ($4\Psi$) plus first- and second-order moments ($4\Psi + 4\Psi$), totaling $12\Psi$ bytes; pure FP32 Adam (without separate master weights) holds $8\Psi$ bytes of moments.
- **$T$ (Temporary Tensors and Workspaces)**: Includes intermediate outputs like Softmax buffers, ACLNN operator workspaces, HCCL communication buffers, and allocator cache headroom.

In supervised training, peak memory typically lands in the mid-to-late backward pass: saved forward activations have not all been freed yet while gradient tensors are being allocated and accumulated.

In reinforcement learning training (taking veRL / HybridFlow as an example), the cluster manages multiple model roles and switches between training and inference, expanding memory usage to:

$$
\text{Mem}_{\text{RL}} \approx P_a + P_c + P_r + K + A + G + O + T
$$

Compared to supervised training, RL adds three terms: multi-role model weights (Actor $P_a$, optional Critic $P_c$, Reference/Reward $P_r$), the KV Cache held by the rollout inference engine ($K$), and temporary communication buffers during weight synchronization ($T$, such as All-Gather or resharding after an Actor update). As a result, RL workloads usually exhibit two distinct peaks: one during high-concurrency, long-context rollouts, and another during Actor/Critic backpropagation and weight resharding.

### 2.2 Memory Planning in the vLLM-Ascend Inference Engine

Inference engines allocate memory very differently from training. In `vllm-ascend`, the KV Cache Pool takes up most of HBM and is pre-allocated up front according to a startup budget, rather than requesting large contiguous chunks from PyTorch on the fly as requests arrive.

Startup memory planning runs in six sequential steps:

1. **Initialize Worker**: Set up device and distributed runtime state.
2. **Load Model Weights**: Load model weights ($W$) permanently into HBM.
3. **Compute Target Budget**: Multiply total device memory by `gpu_memory_utilization` to obtain the target memory budget $\text{Mem}_{\text{target}}$.
4. **Run `profile_run`**: Execute a dummy forward pass to measure peak non-KV memory $\text{Mem}_{\text{non-kv}}$ (covering peak framework activations, non-framework overhead, operator workspaces, and optional ACLGraph capture buffers).
5. **Compute KV Cache Headroom and Validate Floor**:
   $$
   \text{Mem}_{\text{kv-pool}} \approx \text{Mem}_{\text{target}} - \text{Mem}_{\text{non-kv}}
   $$
   If $\text{Mem}_{\text{kv-pool}}$ cannot fit at least one sequence of length `max_model_len`, startup fails immediately. Increase `gpu_memory_utilization` or lower `max_model_len`.
6. **Pre-Allocate the KV Cache Pool**: Partition the pool into fixed-size blocks/pages up front and hand them over to the Block Manager.

At runtime, continuous batching schedules requests dynamically into and out of active batches, while PagedAttention maps logical sequences to non-contiguous physical blocks via Block Tables and supports prefix caching to reuse shared prefixes. Total runtime memory breaks down as:

$$
\text{Mem}_{\text{infer}} \approx W + K + A + M + T
$$

Here $W$ denotes model weights, $K$ is the pre-allocated KV Cache Pool, $A$ is temporary Prefill/Decode activations, $M$ is scheduler state, Block Tables, and attention metadata, and $T$ covers ACLGraph buffers, operator workspaces, and communication buffers. Seeing high reported memory utilization at runtime reflects this normal pre-allocation rather than a memory leak; what fluctuates dynamically is the checkout, reuse, and return of physical blocks inside the pool.

| Workload | Typical Peak Location | Most Sensitive Parameters | Common Peak-Reduction Levers |
| :--- | :--- | :--- | :--- |
| Supervised Training | Mid-to-late backward pass | Batch size, sequence length, layer count | Activation recomputation (Gradient Checkpointing), smaller micro-batch with gradient accumulation, ZeRO / FSDP / TP, BF16 mixed precision |
| Reinforcement Learning (veRL) | High-concurrency long-response rollout; training backward pass and weight resharding | Group size $G$, max generation length, Critic enabled or not | Offload inactive model roles, cap concurrency and generation length, optimize weight-sync sharding, separate train/infer memory budgets |
| Inference (`vllm-ascend`) | Startup `profile_run`; runtime long-context large-batch Prefill | `gpu_memory_utilization`, `max_model_len`, concurrent request count | Lower `max_model_len` or max concurrency, enable Chunked Prefill and Prefix Caching, weight quantization and low-precision KV Cache, tensor parallelism |

## 3. PyTorch NPU Allocator Mechanics

At the application layer, `torch_npu` maintains two separate allocators: `NPUCachingAllocator` for ordinary tensors and `NpuWorkspaceAllocator` for temporary operator workspaces.

### 3.1 NPUCachingAllocator: Segments, Block Pools, and Three-State Metrics

Calling low-level `aclrtMalloc` and `aclrtFree` on every tensor creation or destruction is expensive. To cut driver calls, `torch_npu` follows PyTorch's caching allocator architecture: it requests large contiguous chunks (segments) from the CANN driver, splits them internally into variable-sized blocks managed per stream, and stores free blocks by size bucket in `block_pool` for reuse.

![NPUCachingAllocator segment layout, three-state metric inequality, and Memory Snapshot event flow](./assets/npu-caching-allocator-lifecycle.svg)

Across `torch.npu.memory_stats()` and standard memory APIs, three core metrics always obey:

$$
\text{allocated} \;\le\; \text{active} \;\le\; \text{reserved}
$$

Each gap maps to a concrete internal state:

- **$\text{active} - \text{allocated}$**: Memory in the `active_awaiting_free` state (also called `active_pending_free` in some docs). Python has dropped all references to the tensor, but cross-stream asynchronous dependencies prevent the block from returning to the free pool yet.
- **$\text{reserved} - \text{active}$**: Free cached blocks sitting in `block_pool` in the `inactive` state. The allocator retains them for future reuse instead of returning them to the CANN driver.

To understand why deleting a tensor does not immediately reclaim memory, distinguish **same-stream free** from **cross-stream free**:

- **Same-stream free**: Operators enqueued on the same stream run serially in FIFO order. If a tensor is only used on its creating stream, once `del x` runs, any subsequent operator queued on that stream is guaranteed to execute after earlier operators finish and will not overwrite live data. `NPUCachingAllocator` therefore requires no device synchronization and immediately marks the block `inactive` in that stream's `block_pool`.
- **Cross-stream free**: If a tensor is created on stream A and handed to stream B (such as an HCCL communication stream) via `record_stream`, calling `del x` on stream A cannot make the block reusable immediately. The allocator logs a `free_requested` event and attaches an event synchronization marker: **`allocated` drops immediately, while `active` stays unchanged** (the block remains `active_awaiting_free`). Only after stream B's recorded event completes does the allocator trigger `free_completed`, causing **`active` to drop and `inactive` to rise** as the block returns to `block_pool`.

The table below traces a cross-stream tensor step by step against all four metrics:

| Stage | Code & Underlying Action | `reserved` | `allocated` | `active` | `inactive` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1. Initial allocation | `x = torch.empty(..., device="npu")`; no free block in pool, requests a new segment from driver | Up | Up | Up | Unchanged (or split remainder) |
| 2. Compute & cross-stream use | `y = x + 1`; passes `x` to comm stream with `x.record_stream(comm_stream)` | Unchanged | Unchanged | Unchanged | Unchanged |
| 3. Reference dropped | `del x`; triggers `free_requested`, block enters `active_awaiting_free` | Unchanged | **Down** | **Unchanged** | Unchanged |
| 4. Async event completes | Comm stream event finishes; triggers `free_completed`, block returns to `block_pool` | Unchanged | Unchanged | **Down** | **Up** |
| 5. Subsequent reuse | `z = torch.empty(..., device="npu")`; reuses the `inactive` block directly | Unchanged | Up | Up | Down |

> [!NOTE] Why don't `npu-smi` and `memory_reserved()` drop after `del x`?
> `del x` only moves the block back into `NPUCachingAllocator`'s `inactive` free pool—it does not invoke `aclrtFree`. Fully free segments are returned to the CANN driver only when `torch.npu.empty_cache()` is called or when a subsequent allocation triggers OOM recovery cleanup.

### 3.2 NpuWorkspaceAllocator: Ascend's Dedicated Operator Workspace Allocator

When a model executes many small operators, host-side CPU dispatch can become a bottleneck. `torch_npu` exposes the `TASK_QUEUE_ENABLE` environment variable to control its asynchronous task queue: `0` disables the queue for synchronous dispatch; `1` enables default asynchronous dispatch; `2` offloads both operator dispatch and temporary operator workspace allocation onto the background dispatch thread.

Under `TASK_QUEUE_ENABLE=2`, to prevent lock contention or reuse conflicts between the background dispatch thread and the main thread's `NPUCachingAllocator`, `torch_npu` enables a separate `NpuWorkspaceAllocator` dedicated to ACLNN operator workspaces.

![Ascend NpuWorkspaceAllocator single-block-per-stream grow-only and synchronous expansion flow](./assets/npu-workspace-allocator-flow.svg)

Compared with `NPUCachingAllocator`, `NpuWorkspaceAllocator` is much simpler, with four defining characteristics:

1. **Single block per stream**: The global allocator maintains one `DeviceWorkspaceAllocator` per device, where each `aclrtStream` holds at most one `WorkspaceBlock` (`Map<aclrtStream, WorkspaceBlock*>`). There is no `block_pool`, no block splitting or coalescing, and no cross-stream `event_count` tracking.
2. **Grow-only reuse and synchronous expansion**: When an operator on a stream requests a workspace of size $S_{\text{req}}$, the allocator checks capacity first:
   - If a `WorkspaceBlock` already exists and $S_{\text{req}} \le \text{size}$, it immediately returns the existing `data_ptr` for reuse.
   - If none exists yet or $S_{\text{req}} > \text{size}$, the allocator **synchronizes the device first**, frees the old pointer, rounds up to a multiple of $2\,\text{MiB}$ ($\lceil S_{\text{req}} / 2\,\text{MiB}\rceil \times 2\,\text{MiB}$), calls `AclrtMallocAlign32` (always with the `ACL_MEM_MALLOC_HUGE_ONLY` huge-page flag) to allocate a new block, and updates the map.
3. **Deferred physical release**: When an operator finishes and calls `free()`, the allocator only decrements its `allocated_bytes` counter without calling `aclrtFree`, so $\text{allocated\_bytes} \le \text{reserved\_bytes}$ holds in general. Physical memory is released only when expanding to replace an older block, or during `torch.npu.empty_cache()` / OOM recovery cleanup.
4. **Cleanup order relative to `NPUCachingAllocator`**: On `empty_cache()` or OOM recovery, `torch_npu` cleans up `NpuWorkspaceAllocator` before `NPUCachingAllocator`. Both share the same physical Device HBM and therefore compete for capacity.

> [!WARNING] Two practical caveats with `TASK_QUEUE_ENABLE=2`
> First, dynamic shape spikes trigger synchronous expansions: if an occasional oversized-shape operator runs on a stream, its `WorkspaceBlock` stays pinned at that peak size (until `empty_cache()` runs), and the pre-expansion device sync stalls the pipeline. When you hit `NPUWorkspaceAllocator tried to allocate ...`, test switching back to `TASK_QUEUE_ENABLE=1` to confirm whether workspace peaks are the cause.
>
> Second, graph capture compatibility: when enabling ACLGraph / NPU Graph capture in frameworks such as `vllm-ascend`, `TASK_QUEUE_ENABLE=2` cannot be used alongside graph capture and must be lowered to `1` or `0` per framework requirements.

## 4. Fast Triage and Mitigation for Typical Memory Anomalies

Production memory failures generally fall into four buckets: peak OOM, memory leaks, memory fragmentation, and non-PyTorch memory spillover. Before tuning knobs, triage the issue using the trend across four metrics:

| Anomaly Type | `allocated` Trend | `reserved` vs. `allocated` | `npu-smi` Behavior | Diagnosis & First Action |
| :--- | :--- | :--- | :--- | :--- |
| Peak OOM | Spikes suddenly on a step and hits the ceiling | Both climb together toward the limit | Near 100% | Real demand exceeds budget; lower single-step peak first (batch / seq len / recomputation) |
| Memory Leak | **Monotonically increases** across steps or request batches without dropping back | `allocated` tracks and steadily pushes up `reserved` | Climbs steadily until OOM after prolonged runs | Live tensors or autograd graphs are retained; trace references and capture a Memory Snapshot |
| Memory Fragmentation | Well below total HBM | **`reserved` is much larger than `allocated`**, yet large allocations fail | Appears to have headroom or full cache; restarting temporarily helps | Sufficient total free space but no contiguous large block; stabilize shapes or enable `expandable_segments` |
| Non-PyTorch Spillover | Low and steady | `reserved` is also low | **`npu-smi` is much higher than `reserved`** | Memory sits in CANN (HCCL/GE), `NpuWorkspaceAllocator`, or custom pools; break down with `msMemScope` / Profiler |

### 4.1 Peak OOM: Lower the Peak Before Tuning Throughput

If logs show `NPU out of memory` while `torch.npu.max_memory_allocated()` keeps setting new highs until hitting the ceiling, instantaneous memory demand exceeds available HBM. Always track `max_memory_allocated()` rather than averages, and change one variable at a time:

- **Training**: Reduce `micro_batch_size` and compensate with gradient accumulation to preserve global batch size; shorten per-step sequence length; enable activation recomputation (Gradient Checkpointing) to trade extra forward compute for activation memory; check whether TP / FSDP / ZeRO sharding is balanced across ranks.
- **Inference (`vllm-ascend`)**: Check first whether the error occurs during startup `profile_run` or at runtime. Reduce `max_model_len` or max concurrency as needed; tune `gpu_memory_utilization` to leave headroom for non-KV activations and workspaces; enable Chunked Prefill, Prefix Caching, weight quantization, or increase tensor parallelism.

### 4.2 Memory Leaks: Watch Whether `allocated` Keeps Climbing

Diagnose memory leaks strictly by checking whether **`torch.npu.memory_allocated()` keeps rising after each iteration or request batch**—do not rely on high `reserved`. `torch.npu.empty_cache()` only reclaims `inactive` blocks and cannot free live tensors still referenced from Python.

When auditing reference chains, inspect these common culprits first:

- **Training**: Appending a graph-attached `loss` tensor directly to a list (use `loss.item()` instead); caching intermediate activations in a global list/dict without `.detach().cpu()`; forgetting `torch.no_grad()` or `torch.inference_mode()` during evaluation; accidentally setting `retain_graph=True`; forward/backward hooks or loggers retaining NPU tensors; gradient accumulation dictionaries not cleared between steps.
- **Inference**: Post-processing or custom inference wrappers running with autograd enabled; caching unused `logits` or `hidden_states`; streaming generator closures keeping intermediate tensors alive after aborted requests; dynamically loaded LoRA adapters not properly unloaded; colocated auxiliary modules (embedding / reranker / reward) leaving tensors on NPU.

### 4.3 Memory Fragmentation: Plenty of Total Free Space, No Contiguous Large Block

When a workload repeatedly allocates and frees tensors with wildly varying shapes, the allocator slices segments into scattered free blocks interleaved with live tensors. Whenever the condition below holds, a large allocation still triggers OOM despite ample total free memory:

$$
\sum_{k} \mathrm{gap}_k \;\ge\; S_{\mathrm{req}} \quad\text{and}\quad \max_{k}\, \mathrm{gap}_k \;<\; S_{\mathrm{req}}
$$

Common triggers on the training side include dynamic batch sizes or sequence lengths, unstable padding, alternating multi-model execution, and variable-size recomputation buffers. On the inference side, fragmentation commonly arises when auxiliary PyTorch modules share an NPU with `vllm-ascend`, leftover processes skew `profile_run` baselines, or LoRA weights are hot-swapped frequently.

Mitigate fragmentation in the following priority order:

1. **Stabilize tensor shapes**: On the training side, use bucketing or fixed padding and reuse fixed-size temporary buffers; on the inference side, cap extreme long requests and isolate auxiliary PyTorch modules from the vLLM process.
2. **Enable expandable virtual memory segments**: Set the environment variable below so `NPUCachingAllocator` uses CANN virtual memory management APIs (`aclrtReserveMemAddress` / `aclrtMallocPhysical` / `aclrtMapMem`) to grow virtual segments on demand and reduce fixed-segment splitting:
   ```bash
   export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
   ```
   If the workload also relies on custom fixed-address pools (such as `vllm-ascend`'s Sleep Mode `CaMemAllocator` or certain colocated RL setups), verify that your version automatically toggles `expandable_segments` when entering custom pool contexts to avoid initialization conflicts.
3. **Clear and isolate at phase boundaries**: Explicitly `del` unneeded objects and call `torch.npu.empty_cache()` at train/eval or model-switch boundaries. If an online serving process is already severely fragmented, separating auxiliary modules and restarting the worker recovers fastest.

## 5. Pinpointing Memory Anomalies with Memory Snapshots

Once basic metrics confirm the problem sits inside `NPUCachingAllocator`, capturing a Memory Snapshot pinpoints allocations down to the exact Python source line.

### 5.1 Capture Workflow and Minimal Script

Recording allocation history carries overhead (microsecond-level per event for Python stacks, higher for C++ stacks), and long runs bloat snapshot files to gigabytes. Never leave recording on for an entire job—bracket only the target window and set `max_entries`:

1. Call `torch.npu.memory._record_memory_history()` right before the target window with a bounded ring buffer (`max_entries`).
2. Run the training step or inference requests under investigation.
3. Call `torch.npu.memory._dump_snapshot()` on normal completion or inside an OOM exception handler to write the `.pickle` file.
4. Disable recording in a `finally` block via `enabled=None` so subsequent iterations are not slowed down.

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

If you only need in-process assertions or real-time statistics without disk serialization, call `snap = torch.npu.memory._snapshot()` directly to inspect the returned dictionary in memory.

### 5.2 Snapshot Schema and Reading TraceEntry Events

The dictionary returned by `_snapshot()` has two primary fields:

- **`segments`**: The list of underlying driver segments currently held by the allocator. Each segment records its base address, `total_size`, owning `stream`, `segment_type` (`"small"` / `"large"`), `allocated_size`, `active_size`, and its subdivided `blocks` list (each carrying `size`, `requested_size`, `address`, and state `active_allocated` / `active_awaiting_free` / `inactive`).
- **`device_traces`**: A chronological sequence of `TraceEntry` events, each carrying `action`, `addr`, `size`, `stream`, `timestamp`, and allocation call-stack `frames`. The eight core actions are:

| Action (`action`) | Trigger & Underlying Operation | What to Watch For |
| :--- | :--- | :--- |
| `alloc` | Allocator carves out or reuses a block | Corresponds to `allocated` rising; carries the tensor allocation call stack |
| `free_requested` | Logical tensor free received, but block cannot be reused yet due to async/cross-stream use | Marks `allocated` dropping as block enters `active_awaiting_free` |
| `free_completed` | Async or cross-stream dependency finishes and block returns to free pool | Marks `active` dropping as block becomes `inactive` |
| `segment_alloc` | Pool exhausted; calls `aclrtMalloc` to request a new segment from driver | Frequent occurrences signal sustained growth or fragmentation blocking reuse |
| `segment_map` | Calls `aclrtMapMem` to map new physical pages under virtual memory mode | Reflects segment expansion under `expandable_segments:True` |
| `segment_free` | Calls `aclrtFree` to return a fully idle segment to the driver | Typically triggered by `empty_cache()` or OOM recovery |
| `segment_unmap` | Calls `aclrtUnmapMem` to unmap physical pages in virtual memory mode | Segment reclamation under virtual memory mode |
| `oom` | Failed memory allocation site | Records the failed request `size` and remaining `device_free` at failure |

### 5.3 Five Practical Diagnostic Clues in the Visualizer

Drop the `.pickle` file into PyTorch's official visualizer at [pytorch.org/memory_viz](https://pytorch.org/memory_viz) (parsed entirely locally in the browser; no data is uploaded), and check these five clues in order:

1. **Inspect the last few entries before `oom`**: Check whether the failure was triggered by a single oversized `alloc` (peak OOM) or by a chain of repeated `segment_alloc` calls.
2. **Count `segment_alloc` frequency**: If total active tensor memory stays modest while the allocator keeps requesting new segments from the driver, existing pool blocks are too fragmented to satisfy current request sizes.
3. **Measure the gap between `free_requested` and `free_completed`**: If large tensors linger in `active_awaiting_free`, cross-stream synchronization is lagging (for example, the compute stream outruns a slow communication stream, or unnecessary `record_stream` calls extend block lifetimes).
4. **Check `inactive` block distribution at the moment of OOM**: If the Segment view shows abundant scattered `inactive` free blocks while a single large allocation triggers `oom`, memory fragmentation is confirmed.
5. **Group by call stack in the Active Memory Timeline**: If the same call stack repeatedly issues `alloc` across steps without matching frees, hovering over the colored band reveals the exact leaking Python filename and line number.

If Memory Snapshot shows plenty of headroom inside `reserved` while the device still hits OOM, the memory is being consumed outside PyTorch's allocator. Go back to the tool matrix in Section 1: run `msMemScope`'s automatic memory breakdown and leak detector, or inspect CANN (HCCL / GE / Runtime) and `NpuWorkspaceAllocator` usage in Ascend Profiler.

## References

1. Ascend Team. **[Ascend Extension for PyTorch (Ascend/pytorch)](https://github.com/Ascend/pytorch)**. GitHub Repository. — Open-source `torch_npu` implementation covering `NPUCachingAllocator`, `NpuWorkspaceAllocator`, `TASK_QUEUE_ENABLE`, `PYTORCH_NPU_ALLOC_CONF`, and memory snapshot APIs.
2. Ascend Team. **[MindStudio MemScope (Ascend/msmemscope)](https://github.com/Ascend/msmemscope)**. GitHub Repository. — Full-stack Ascend memory profiling and tuning tool (formerly `msLeaks`) covering fine-grained CANN and PyTorch event capture, leak detection, and automatic breakdowns.
3. vLLM-Ascend Team. **[vLLM-Ascend: Hardware Plugin for vLLM on Ascend NPU](https://github.com/vllm-project/vllm-ascend)**. GitHub Repository. — Ascend hardware plugin for vLLM, including `profile_run` memory budgeting, `CaMemAllocator` sleep offloading, and `expandable_segments` tuning practices.
4. PyTorch Team. **[PyTorch Memory Visualizer (memory_viz)](https://pytorch.org/memory_viz)**. PyTorch Official Tool. — Local browser-based offline visualizer for inspecting snapshots and allocation call stacks exported by `torch.npu.memory._dump_snapshot()`.
5. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**. SOSP 2023 / arXiv:2309.06180, 2023. — Introduces PagedAttention and paged KV Cache Pool management, establishing vLLM's startup pre-allocation architecture.
6. Guangming Sheng, Chi Zhang, Zilingfeng Ye, et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256, 2024. — The paper behind veRL, corresponding to the multi-role RL memory composition and weight synchronization analysis in this note.
