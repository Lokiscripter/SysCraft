---
title: "PyTorch H2D/D2H Asynchronous Transfer and CPU Offload: Pinned Memory, Data Hazards, and Dual-Stream Activation Offloading"
subtitle: "Virtual memory and DMA paths, multi-stream CachingAllocator retention, dual-stream offloading with saved_tensors_hooks, Ascend NPU Swap coordination, and offloading across training, colocated RL, and inference"
keywords: ["CPU Offload", "Memory Optimization", "Pinned Memory", "MindSpeed", "CachingAllocator"]
summary: "This article explains how OS paging and GPU DMA engines shape PyTorch H2D/D2H async behavior, read/write data hazards, and multi-stream CUDACachingAllocator retention. It details dual-stream activation offloading via saved_tensors_hooks and Ascend NPU MindSpeed Swap, then compares pre-training optimizer offload, colocated RL phase switching, and tiered inference KV cache offloading."
sourceUpdated: "2026-12-29"
---

Engineers optimizing memory and data loading in PyTorch often encounter three counterintuitive failures. First, calling `.to("cuda", non_blocking=True)` can still block the host thread in the profiler while GPU compute and copy streams stay serialized. Second, switching to pre-allocated pinned memory speeds up async offloading, yet training loss jitters or produces corrupted values. Third, adding a separate CUDA stream for async D2H offloading fails to lower peak GPU memory. Instead, peak memory rises faster as the host dispatches work more quickly.

Each failure maps to a specific low-level mechanism: host virtual memory versus device DMA physical addressing, read/write data hazards from async copies, and multi-stream block reclamation in PyTorch's caching allocator. Below, we cover CUDA async transfer primitives, multi-stream allocator reclamation, and dual-stream activation offloading. We then examine Ascend NPU (`torch_npu` and MindSpeed) Swap and recomputation coordination, and compare pre-training optimizer offloading, colocated RL phase switching, and tiered inference KV cache offloading.

## 1. Why `non_blocking=True` Still Blocks: Virtual Memory and GPU DMA

Standard tensors allocated on the CPU live in **pageable memory**. The operating system's Memory Management Unit (MMU) maps physical RAM and disk swap space into a contiguous virtual address space. A large tensor that looks contiguous to user code may span scattered physical pages, and the OS may page cold data out to disk. When the CPU touches a swapped-out page, it triggers a page fault and the kernel reloads that page into RAM.

A GPU's Direct Memory Access (DMA) engine bypasses the CPU and cannot service OS page faults. It can read and write only fixed, non-movable physical pages. When the CUDA driver transfers a pageable tensor from host to device (H2D), it must use a two-step staging path.

Step 1 runs synchronous host-side staging. The CUDA driver allocates a temporary pinned staging buffer in host RAM. The CPU thread synchronously copies every page of the user's pageable tensor into that buffer, paging any swapped pages back into RAM first.

Step 2 runs the asynchronous DMA transfer. Once the data reaches the pinned staging buffer, the GPU DMA engine moves it over PCIe from fixed physical addresses into GPU memory.

Because step 1 runs synchronously on the CPU, the host thread blocks until the copy into the staging buffer finishes. Even if code passes `non_blocking=True`, a pageable tensor cannot skip this host copy or overlap effectively with GPU compute kernels.

To let the DMA engine read directly from a user buffer, the source tensor must reside in **pinned (page-locked) memory**. CUDA calls `cudaHostAlloc()` or `cudaHostRegister()` to tell the OS to lock the backing physical pages in RAM so the kernel cannot swap or relocate them. With fixed physical addresses, the DMA engine transfers data directly over PCIe and the host thread returns right after enqueueing the copy.

### Common Errors in Pinned Allocation and Host OOM Risk

Production code frequently runs into two mistakes around pinned memory.

#### Calling `.pin_memory()` on the Hot Path

`tensor.pin_memory()` synchronously allocates a pinned buffer on the calling CPU thread and copies the entire tensor. Writing `x.pin_memory().to("cuda", non_blocking=True)` inside a training loop moves the driver's staging copy onto the Python main thread and adds allocation overhead. Total latency often exceeds transferring a pageable tensor directly.

Instead, allocate pinned memory up front when creating tensors or buffer pools with `torch.empty(..., pin_memory=True)`. For input pipelines, set `pin_memory=True` on `DataLoader` so background worker threads pin batches during data preparation.

#### Excessive Pinned Memory and the Linux OOM Killer

Calling `cudaHostAlloc()` and `cudaFreeHost()` directly carries high OS overhead. PyTorch avoids repeated OS calls via a host caching allocator (`CUDACachingHostAllocator` in `aten/src/ATen/cuda/CachingHostAllocator.cpp`). This allocator rounds sizes up to powers of two and keeps freed pinned blocks cached rather than returning them to the OS.

Because the kernel cannot swap pinned pages to disk, dynamic-shape pinned allocations in a training loop can exhaust physical RAM. Setting `num_workers` too high on `DataLoader` can inflate the pinned pool in the same way. Once RAM fills up, other processes page heavily until the Linux OOM killer terminates jobs. For variable sequence lengths, use bucketing or fixed-capacity reusable pools, and call `torch.cuda.caching_host_allocator_empty_cache()` (added in PyTorch 2.5) at phase boundaries to release idle pinned cache.

## 2. The H2D and D2H Async Matrix: Four Combinations and Two Data Hazards

In upstream PyTorch (`copy_kernel_cuda` in `aten/src/ATen/native/cuda/Copy.cu`), contiguous host-device transfers take one of two paths.

When `non_blocking=False` (the default), `copy_kernel_cuda` calls `at::cuda::memcpy_and_sync()`. That helper submits `cudaMemcpyAsync` and immediately runs `cudaStreamSynchronize` on the current CUDA stream, blocking the host thread until the transfer finishes.

When `non_blocking=True`, `copy_kernel_cuda` calls `cudaMemcpyAsync(dst, src, nbytes, kind, stream)` directly. It then registers the stream event with the host allocator via `at::getHostAllocator(at::kCUDA)->record_event(ptr, ctx, stream.unwrap())` and returns to Python without stream synchronization.

> [!NOTE] Protection Boundary of `CUDACachingHostAllocator::record_event`
> Recording a host allocator event on the `non_blocking=True` path stops the allocator from **reissuing the underlying pinned block after user code deletes the Python tensor**. That prevents allocator-level use-after-free bugs. It does not stop user code from **overwriting a still-live pinned tensor in place**, nor does it stop the CPU from reading a D2H destination buffer before DMA finishes writing it.

Combining this behavior with `cudaMemcpyAsync` synchronization rules in the NVIDIA CUDA C++ Programming Guide yields the full H2D and D2H behavior matrix:

| Direction | Host Memory Type | `non_blocking` | Host Thread Blocking Behavior | Uses Staging Buffer? | Overlaps with Compute Stream? | Data Hazard Risk |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **H2D** | Pageable | `False` | Blocks until staging and GPU copy complete | Yes | No | None |
| **H2D** | Pageable | `True` | Blocks until CPU finishes copying into staging buffer, then returns | Yes | No (limited by host blocking and implicit sync) | None (staging copy is done on return, safe to overwrite source) |
| **H2D** | Pinned | `False` | Blocks until GPU DMA copy completes | No | No | None |
| **H2D** | Pinned | `True` | Returns immediately (true async launch) | No | **Yes** (requires non-default stream) | **H2D write hazard (WAR)**: CPU overwrites source buffer too early |
| **D2H** | Pageable | `False` | Blocks until GPU compute, DMA, and staging copy-back complete | Yes | No | None |
| **D2H** | Pageable | `True` | **Degrades to fully synchronous blocking** until data lands in pageable destination | Yes | No | None |
| **D2H** | Pinned | `False` | Blocks until GPU compute and DMA write to pinned destination complete | No | No | None |
| **D2H** | Pinned | `True` | Returns immediately (true async launch) | No | **Yes** (requires non-default stream) | **D2H read hazard (RAW)**: CPU reads destination buffer too early |

![DMA transfer paths for pageable vs. pinned memory and H2D/D2H asynchronous data hazard windows](./assets/pytorch-pinned-dma-and-data-hazards.svg)

Two practical rules follow directly from this table.

#### Avoid `x.cpu().pin_memory()` for D2H Offloading

Calling `x.cpu()` synchronously copies the GPU tensor through a driver staging buffer into pageable host memory. Calling `.pin_memory()` next synchronously allocates pinned memory and copies the buffer a second time on the main thread. That blocks the host thread and pays for an extra host-to-host copy. For efficient async D2H, pre-allocate a pinned destination `cpu_buf = torch.empty(shape, dtype=dtype, pin_memory=True)` and call `cpu_buf.copy_(gpu_tensor, non_blocking=True)`.

#### Isolating H2D WAR and D2H RAW Hazards With `torch.cuda.Event`

Async H2D exposes a **Write-After-Read (WAR) hazard**. Suppose user code reuses a static pinned buffer `h2d_buf`. Returning from `gpu_tensor.copy_(h2d_buf, non_blocking=True)` does not guarantee DMA has finished reading `h2d_buf`. If the CPU overwrites `h2d_buf` immediately with the next batch, the active GPU tensor mixes bytes from two batches. Record `h2d_done.record(copy_stream)` right after launching the copy, and call `h2d_done.synchronize()` before the CPU overwrites `h2d_buf`.

Async D2H exposes a **Read-After-Write (RAW) hazard**. Calling `d2h_buf.copy_(gpu_tensor, non_blocking=True)` returns right away, even while upstream GPU kernels are still running and DMA has not written `d2h_buf`. Reading `d2h_buf` immediately on the CPU for logging, validation, or checkpointing returns stale or partial bytes. The docstring for `save_on_cpu(pin_memory=True)` in `torch/autograd/graph.py` flags this exact risk. Record `d2h_done.record(copy_stream)` on the copy stream, and call `d2h_done.synchronize()` before the CPU reads `d2h_buf`.

> [!TIP] Use `Event` Instead of Global `torch.cuda.synchronize()`
> When only the GPU must wait for a transfer (such as the compute stream consuming an async H2D tensor), call `compute_stream.wait_event(h2d_done)`. The host thread never stalls. Call `event.synchronize()` only when the CPU itself must read a D2H buffer or overwrite an H2D buffer. Avoid `torch.cuda.synchronize()`, which blocks every compute and communication stream at once.

## 3. Dual-Stream Transfer-Compute Overlap and Multi-Stream Allocator Retention

Hiding H2D and D2H transfers behind compute requires three conditions at once.

First, the hardware needs dedicated DMA Copy Engines. Volta and newer NVIDIA GPUs, along with modern data-center accelerators, include async copy engines separate from SM compute units. Most data-center GPUs provide independent H2D and D2H engines for bidirectional concurrency alongside kernels.

Second, transfers must run on dedicated non-default CUDA streams. Operations on the same stream execute strictly in FIFO order. Only submitting copies to a separate `torch.cuda.Stream()` lets the GPU scheduler overlap them with compute kernels.

Third, buffers must use pinned memory with `non_blocking=True`. This avoids implicit driver syncs so the host can enqueue work continuously across streams.

In a dual-stream or triple-stream (`compute_stream`, `d2h_stream`, `h2d_stream`) pipeline, stream ordering is direct. After layer $i$ finishes forward on `compute_stream`, record `fwd_done[i]`. `d2h_stream` calls `wait_event(fwd_done[i])` and launches async D2H. During layer $i$ backward, `h2d_stream` prefetches layer $i-1$ activations asynchronously and records `h2d_done[i-1]`. `compute_stream` then calls `wait_event(h2d_done[i-1])` before entering layer $i-1$ backward.

In practice, however, the hardest multi-stream bug rarely lies in stream syncs. It comes from **how PyTorch's `CUDACachingAllocator` reclaims memory across streams**.

### Single-Stream Logical Reuse and the `allocated / active / reserved` Gaps

PyTorch's *one-pool-per-stream* caching allocator (Section 5.3 of the 2019 PyTorch paper) relies on one premise: **host CPU dispatch outruns GPU execution**. On a single stream, kernels run strictly in submission order. Suppose the host allocates an $8\,\text{MiB}$ tensor for `matmul` at $t = 100\,\text{ms}$ and drops its Python reference at $t = 101\,\text{ms}$. Even though the GPU runs that `matmul` at $t = 200\,\text{ms}$, the allocator can logically reassign the same address to a later kernel on that stream at $t = 101\,\text{ms}$. Hardware ordering ensures the later kernel runs only after the first `matmul` finishes.

In PyTorch memory stats, the gaps between three metrics capture two distinct costs:

- `allocated` tracks memory backing tensors still alive on the host. It reflects CPU reference counts, not GPU completion.
- `active` tracks live host tensors plus blocks already freed on the host that cannot return to the free pool due to cross-stream use. `active - allocated` measures multi-stream memory retention.
- `reserved` tracks total pool capacity requested from the CUDA driver. `reserved - active` captures cached free blocks and fragmentation. For dynamic-shape fragmentation, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to remap physical pages with CUDA virtual memory APIs.

### The `record_stream()` Dilemma: Overwrites Without It, Retention Growth With It

Trace a standard async offload through the allocator. Tensor `A` is allocated and computed on `compute_stream`, then handed to `d2h_stream` for async offload. To reclaim GPU memory, the host runs `del A` right after enqueueing `d2h_buf.copy_(A, non_blocking=True)`.

Without cross-stream lifetime protection, this causes a **use-after-free** bug. `compute_stream` sees `A`'s refcount reach zero, reassigns `A`'s block to the next forward layer, and overwrites it before DMA on `d2h_stream` finishes reading `A`. The host receives corrupted activations from the next layer.

PyTorch's traditional guard is `A.record_stream(d2h_stream)`. First, the allocator tags `A`'s block metadata with `d2h_stream`. Next, when the host runs `del A`, `allocated` drops right away, but the allocator detects the cross-stream tag. Instead of returning the block to `compute_stream`'s free pool, it records a CUDA Event on `d2h_stream` and holds the block in `active` (awaiting free). On later allocations on `compute_stream`, the allocator polls `cudaEventQuery()` and reclaims the block **only after GPU hardware physically completes the copy on `d2h_stream`**.

This prevents corruption at a steep cost: **faster host dispatch drives higher GPU memory usage**. `record_stream()` gives up host-timeline logical reuse and waits for physical GPU completion. When Python rapidly enqueues dozens of forward layers and async D2H copies while the GPU is still on layer 2, dozens of tagged blocks accumulate in `active - allocated`. The allocator must request fresh segments from the driver and hits OOM before any tagged block frees.

### PyTorch 2.8's Solution: CPU-Side Stashing and Explicit Release at Sync Points

The same failure mode long affected async collective communication (`async_op=True`) in distributed training. In commit [`pytorch/pytorch@35c45a4`](https://github.com/pytorch/pytorch/commit/35c45a4a315425a0940dcc040d8262b6331804dc) (PR `#150398`, merged April 2025 for PyTorch 2.8), `ProcessGroupNCCL` introduced two fixes.

First, synchronous calls dropped the side stream. When `async_op=False`, NCCL kernels launch directly on the current compute stream, removing the extra stream and two Event syncs. That cut host dispatch overhead from roughly $70\,\mu\text{s}$ down to $35\,\mu\text{s}$.

Second, async calls removed `record_stream` in favor of **CPU-side stashing**. When `async_op=True`, the work handle stops calling `record_stream()` on input and output tensors. Instead, it stores tensor references in a CPU list to extend their host lifetime. Once the caller invokes `work.wait()`, which enqueues `wait_event(comm_done)` onto the compute stream, the main thread clears those stashed references immediately.

Stashing references and releasing them right after `wait_event` works because it restores a **cross-stream total order**. Once `compute_stream` enqueues `wait_event(side_done)` on the host timeline, GPU hardware guarantees that all later kernels on `compute_stream` run after `side_stream` finishes. Dropping the stashed Python reference right afterward leaves an untagged block. The allocator can **logically reuse that block immediately on the host timeline** for kernels queued after `wait_event`, without waiting for GPU hardware to catch up.

Custom async D2H activation offloading should follow the same design. Do not call `record_stream(d2h_stream)` on every layer's activations inside `pack_hook` and immediately delete them, or fast host dispatch will inflate `active - allocated`. Instead, stash GPU tensor references on the CPU and cap in-flight layers with a sliding window (such as $W = 1$ or $2$). Before layer $i + W$ starts forward, enqueue `compute_stream.wait_event(d2h_done[i])` (a device barrier with zero CPU stall) and immediately pop layer $i$'s GPU references from the stash. Layer $i$'s blocks return to `compute_stream`'s free pool for instant logical reuse, bounding activation residency to $W$ layers.

![Comparison in multi-stream CUDACachingAllocator between record_stream deferred retention and PyTorch 2.8 CPU-side stashing with zero-wait logical reuse](./assets/pytorch-multistream-allocator-stashing.svg)

## 4. Layer-Wise Async Activation Offload and Bandwidth Boundaries in LLM Training

In large-model training, saved intermediate activations (`saved_featureMap`) grow linearly with batch size, sequence length, and layer count. Under long contexts, they often dominate HBM usage. PyTorch exposes an autograd hook for intercepting saved tensors: `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)`. During forward, whenever a linear, Attention, or LayerNorm op saves a tensor for backward, PyTorch calls `pack_hook(tensor)` and stores only the lightweight handle it returns. During backward, when that node needs the saved activation, PyTorch calls `unpack_hook(packed)` to restore a GPU tensor.

### Why Native `save_on_cpu` Falls Short for Large-Model Training

PyTorch's built-in `torch.autograd.graph.save_on_cpu(pin_memory=True)` is a thin wrapper over `saved_tensors_hooks`. In `torch/autograd/graph.py`, `pack_to_cpu` allocates pinned host memory on the current stream and runs `packed.copy_(tensor, non_blocking=True)`. `unpack_from_cpu` runs `tensor.to(device, non_blocking=True)` when backward needs the tensor.

This design has two major flaws for large-model training.

First, copies share the default stream with compute, blocking overlap. Both `pack_to_cpu` and `unpack_from_cpu` run on the compute stream. The GPU serializes compute and transfer, exposing full PCIe latency on the critical path.

Second, backward lacks ahead-of-time prefetching. `unpack_hook` fires only at the moment a backward op needs the tensor. Even with a separate H2D stream, the compute stream stalls until the copy completes.

### Layer-Wise and Fine-Grained Dual-Stream Prefetching in Training Frameworks

NVIDIA TransformerEngine (`get_cpu_offload_context` and `OffloadSynchronizer` in `transformer_engine/pytorch/cpu_offload.py`), Megatron-Core (`PipelineOffloadManager` and `ChunkOffloadHandler` in `megatron/core/activation_policy/offload/fine_grained_activation_offload.py`), and TorchTitan Activation Offloading share the same three-part design.

First, they group activations by layer or submodule (Tensor Groups). Instead of emitting per-tensor Event syncs, the framework groups all tensors intercepted by `pack_hook` within one Transformer layer or fine-grained submodule (such as `attn_norm`, `qkv_linear`, `core_attn`, `mlp_norm`, or `moe_act`).

Second, they pair forward async D2H with windowed stashed release. At the end of layer $L_i$ forward, `compute_stream` records `fwd_done[i]`. `d2h_stream` waits on that event and batch-copies the group to a pre-allocated pinned pool. Before layer $L_{i+1}$ ends, `compute_stream.wait_event(d2h_done[i])` followed by popping the stashed reference releases $L_i$'s GPU blocks safely.

Third, they prefetch activations $k$ layers ahead during backward. Backpropagation runs in reverse ($L_{N-1} \to \dots \to L_0$). When layer $L_i$ backward begins (via backward hooks or scheduler boundaries), `h2d_stream` launches async H2D prefetch for layer $L_{i-1}$ (or $L_{i-k}$) and records `h2d_done[i-1]`. When backward reaches $L_{i-1}$ and invokes `unpack_hook`, the data is already in HBM and `compute_stream` only needs `wait_event(h2d_done[i-1])`.

![Dual-stream overlap Gantt timeline and PCIe hiding condition for layer-wise LLM activation offloading](./assets/pytorch-dual-stream-offload-timeline.svg)

The prefetch depth $k$ (analogous to TorchTitan's `defer` or prefetch depth) trades overlap headroom against net memory savings. Larger $k$ gives H2D more time to hide behind compute, but keeps $k$ prefetched layers resident in HBM at once. Dense Transformers have uniform per-layer sizes and compute times, so $k=1$ usually pipelines smoothly. MoE models have larger activations and variable communication latencies, so they often use conservative prefetch depths or offload only selected submodules.

### Quantitative Bandwidth Bounds: Hiding Transfers vs. Saturating PCIe

Whether dual-stream offloading achieves near-zero slowdown depends on per-layer offloaded bytes $B_{\text{act}}$, effective unidirectional PCIe bandwidth $\text{BW}_{\text{PCIe}}$, and per-layer compute time:

$$
t_{\text{transfer}} = \frac{B_{\text{act}}}{\text{BW}_{\text{PCIe}}}
$$

To hide forward D2H and backward H2D completely behind adjacent layer compute, both inequalities must hold:

$$
t_{\text{D2H}} = \frac{B_{\text{act}}}{\text{BW}_{\text{D2H}}} \le t_{\text{fwd}}, \qquad t_{\text{H2D}} = \frac{B_{\text{act}}}{\text{BW}_{\text{H2D}}} \le t_{\text{bwd}}
$$

Two practical constraints govern bandwidth budgeting.

First, effective bandwidth is lower than theoretical peak. PCIe Gen4 x16 peaks at $31.5\,\text{GB/s}$ unidirectional theoretically, yet measured pinned DMA throughput is usually $24\text{--}26\,\text{GB/s}$. PCIe Gen5 x16 delivers roughly $50\text{--}56\,\text{GB/s}$. On an 8-GPU node where multiple GPUs share one CPU socket's PCIe root complex and DRAM channels, simultaneous offloading across all 8 GPUs reduces per-GPU host bandwidth further.

Second, forward saturates PCIe before backward. Transformer backward compute takes roughly $2\times$ forward ($t_{\text{bwd}} \approx 2 t_{\text{fwd}}$), whereas D2H and H2D move equal byte volumes. Forward D2H therefore hits the limit first. For example, moving $B_{\text{act}} = 512\,\text{MB}$ per layer over $25\,\text{GB/s}$ PCIe Gen4 takes about $20.5\,\text{ms}$. If forward compute takes only $12\,\text{ms}$, full-layer offloading adds $8.5\,\text{ms}$ of stall per layer.

Long-context training therefore splits work between **Activation Offload** and **Activation Checkpointing (Recomputation)** by operator profile:

| Operator / Activation Type | Memory Footprint | Recomputation FLOPs Cost | Recommended Strategy |
| :--- | :--- | :--- | :--- |
| LayerNorm / RMSNorm, SiLU / SwiGLU, Dropout, Softmax intermediates | High (scales strongly with sequence length, hidden dim, or head count) | Very low (memory-bandwidth-bound, fast to recompute) | **Prefer recomputation** (or fused kernels like FlashAttention that avoid saving intermediate matrices) |
| Attention outputs, large linear layer inputs (when $t_{\text{transfer}} \le t_{\text{fwd}}$) | Medium to high | High (recomputing GEMMs directly hurts MFU) | **Prefer async CPU Offload** (trades idle PCIe bandwidth for zero extra FLOPs) |
| Large-vocabulary LM Head logits and backward saved tensors | Very high ($\mathcal{O}(S \cdot V)$) | Poor fit for bulk transfer (multi-GiB per transfer) | **Eliminate structurally via chunking first** (see ChunkLoss and CP LogP notes below), then consider offload |

### Template 1: Async Pinned Buffer Ring with Event Fences

The code below reuses pre-allocated pinned buffers (`torch.empty(shape, dtype=dtype, pin_memory=True)`). It uses fine-grained `torch.cuda.Event` fences to eliminate H2D WAR and D2H RAW hazards without global `torch.cuda.synchronize()`. Calling `synchronize()` on an unrecorded CUDA Event returns immediately without error:

```python title="async_pinned_transfer_events.py"
import torch

def launch_h2d(pinned_buf, host_src, gpu_buf, h2d_stream, compute_stream, h2d_done):
    h2d_done.synchronize()  # WAR fence: wait for previous DMA read
    pinned_buf.copy_(host_src, non_blocking=False)
    with torch.cuda.stream(h2d_stream):
        gpu_buf.copy_(pinned_buf, non_blocking=True)
        h2d_done.record(h2d_stream)
    compute_stream.wait_event(h2d_done)  # Device barrier; CPU does not stall
    return gpu_buf

def launch_d2h(gpu_src, pinned_buf, compute_stream, d2h_stream, d2h_done):
    fwd_ready = torch.cuda.Event()
    fwd_ready.record(compute_stream)
    with torch.cuda.stream(d2h_stream):
        d2h_stream.wait_event(fwd_ready)
        pinned_buf.copy_(gpu_src, non_blocking=True)
        d2h_done.record(d2h_stream)

def read_d2h_on_cpu(pinned_buf, d2h_done):
    d2h_done.synchronize()  # RAW fence: wait for DMA write before CPU read
    return pinned_buf
```

### Template 2: Layer-Wise Async Offload and Prefetch via `saved_tensors_hooks`

These four helpers implement the four-stage pipeline: forward async D2H with stashing, window-aligned release, 1-layer-ahead backward H2D prefetch, and backward wait. We allocate the prefetch destination `dst` on `compute_stream` so its lifetime stays in the main compute pool and avoids `record_stream()` retention:

```python title="layerwise_async_offload.py"
import torch

def pack_d2h(tensor, d2h_stream, compute_stream):
    fwd = torch.cuda.Event()
    fwd.record(compute_stream)
    cpu_buf = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    with torch.cuda.stream(d2h_stream):
        d2h_stream.wait_event(fwd)
        cpu_buf.copy_(tensor, non_blocking=True)
        d2h_done = torch.cuda.Event()
        d2h_done.record(d2h_stream)
    return {"dev": tensor.device, "cpu": cpu_buf, "gpu": tensor, "d2h_done": d2h_done}

def release_stashed(entry, compute_stream):
    compute_stream.wait_event(entry["d2h_done"])
    entry["gpu"] = None  # Drop stashed ref -> instant logical reuse

def prefetch_h2d(entry, h2d_stream, compute_stream):
    dst = torch.empty_like(entry["cpu"], device=entry["dev"])
    ready = torch.cuda.Event()
    ready.record(compute_stream)
    with torch.cuda.stream(h2d_stream):
        h2d_stream.wait_event(ready)
        h2d_stream.wait_event(entry["d2h_done"])
        dst.copy_(entry["cpu"], non_blocking=True)
        h2d_done = torch.cuda.Event()
        h2d_done.record(h2d_stream)
    entry["h2d"], entry["h2d_done"] = dst, h2d_done

def unpack_wait(entry, compute_stream):
    compute_stream.wait_event(entry["h2d_done"])
    return entry["h2d"]
```

To wire these helpers into a training loop, keep a per-layer list `entries[layer_idx]`. Wrap each layer's forward pass in `torch.autograd.graph.saved_tensors_hooks(pack, unpack)`. Skip non-CUDA tensors, small tensors under a threshold such as `4096` elements, and the final layer that needs no offloading. Right before entering layer `i + W`, batch-call `release_stashed` on layer `i`. During backward, register `register_full_backward_pre_hook` on layer `i` to trigger `prefetch_h2d` for layer `i - 1`. When layer `i - 1` runs `unpack`, call `unpack_wait` (or fall back to on-demand fetch if prefetch did not run).

## 5. Swap and Recomputation Coordination on Ascend NPUs

This design of pinned memory, dedicated copy streams, Event fences, and `saved_tensors_hooks` is not specific to CUDA. In the open-source Ascend NPU stack (`Ascend/pytorch` `torch_npu` and `Ascend/MindSpeed`), independent DMA engines, `torch_npu.npu.Stream`, `torch.npu.Event`, and host pinned memory overlap H2D/D2H transfers with compute in the same way.

### 5.1 Four-Stage Lifecycle of MindSpeed `--swap-attention`

In `Ascend/MindSpeed` (`mindspeed/core/memory/swap_attention/prefetch.py` and `swap_attention_apply.py`), `--swap-attention` uses `AdaptiveRecomputeSwapReg`, `SwapPrefetch`, and `SwapTensor`. Together, they swap Attention and selected module activations to host pinned memory and prefetch them back to NPU HBM before backward. The lifecycle runs in four stages.

#### Stage 1: Wrapping Module `forward` With `saved_tensors_hooks`

At initialization, `AdaptiveRecomputeSwapReg` traverses every model layer and matches submodules listed in `--swap-modules`. The default value is `"input_norm,self_attention,post_attention_norm"`, while MCore mode targets `self_attention`. For each match, it calls `hook_swap_manager_forward` to wrap the module's `forward` inside `torch.autograd.graph.saved_tensors_hooks(self.pack_hook, self.unpack_hook)`.

#### Stage 2: `pack_hook` Filtering and Async D2H (`"device" -> "d2h"`)

When forward ops save tensors, `no_swap_tensor` filters out three categories: small tensors below `numel * element_size * 2 < 1024 * 1024` (under $512\,\text{KiB}$), leaf tensors without `grad_fn` (such as model weights), and partial storage slice views. Filtering prevents tiny tensors from saturating host dispatch and DMA engines.

MindSpeed wraps each surviving activation in `SwapTensor`. It allocates a matching pinned tensor via `torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True, device="cpu")` and records `forward_event = torch.npu.Event()` on the compute stream. Next, it switches to `prefetch_stream`, calls `wait_event(forward_event)`, and launches a `non_blocking=True` D2H copy (using `storage().copy_()` directly for contiguous storage).

#### Stage 3: Forward Post-Hook Alignment and Storage Release (`"d2h" -> "host"`)

MindSpeed registers `register_forward_hook` to invoke `sync_d2h(module_name)`. Once the layer finishes forward, the hook aligns streams on the first tensor via `torch.npu.current_stream().wait_stream(stream)`. It then calls **`tensor.storage().resize_(0)`** immediately, returning the HBM block to `NPUCachingAllocator` while keeping the `SwapTensor` handle, `storage_size`, and `tensor_cpu` metadata in the autograd graph. Like the CPU-side stashing pattern in Section 3, this prevents `record_stream`-induced `active_awaiting_free` retention.

#### Stage 4: Backward Lookahead H2D Prefetch and Restore (`"host" -> "h2d" -> "device"`)

Backward hooks invoke `h2d(module_name)` to prefetch layers `interval` steps ahead (`swap_tensor.layer_id + interval == cur_layer_id`). The compute stream records `backward_event` and calls `tensor.storage().resize_(self.storage_size)` to reallocate HBM. Next, `prefetch_stream` waits on `backward_event`, copies `tensor_cpu` back asynchronously, and records `h2d_event`. When backward reaches that layer and invokes `unpack_hook`, calling `wait_h2d_finished` on the tail tensor synchronizes the group for compute.

![Four-state SwapTensor lifecycle in Ascend NPU MindSpeed --swap-attention coordinated with per-layer selective recomputation](./assets/ascend-mindspeed-swap-attention-flow.svg)

The minimal state machine below shows `SwapTensor`'s four-state transitions on `torch_npu` with `storage().resize_(0)`. For multi-tensor layers, waiting once on the boundary tensors aligns the whole group:

```python title="npu_swap_tensor_fsm.py"
import torch

class NpuSwapTensor:
    def __init__(self, tensor: torch.Tensor):
        self.tensor, self.nbytes = tensor, tensor.untyped_storage().nbytes()
        self.cpu_pinned = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)

    def launch_d2h(self, npu, copy_stream):
        fwd = npu.Event()
        fwd.record()
        with torch.no_grad(), npu.stream(copy_stream):
            copy_stream.wait_event(fwd)
            self.cpu_pinned.copy_(self.tensor, non_blocking=True)

    def free_hbm(self, npu, copy_stream):
        npu.current_stream().wait_stream(copy_stream)
        self.tensor.untyped_storage().resize_(0)  # Free HBM; keep metadata

    def launch_h2d(self, npu, copy_stream):
        bwd = npu.Event()
        bwd.record()
        self.tensor.untyped_storage().resize_(self.nbytes)
        with torch.no_grad(), npu.stream(copy_stream):
            copy_stream.wait_event(bwd)
            self.tensor.copy_(self.cpu_pinned, non_blocking=True)

    def wait_h2d(self, npu, copy_stream):
        npu.current_stream().wait_stream(copy_stream)
        return self.tensor
```

### 5.2 Dividing Work Between Swap and Selective Recomputation

Full recomputation lowers activation memory but reduces MFU through redundant forward passes. Full swapping hits host-device link limits whenever per-layer bytes exceed the transfer budget. MindSpeed pairs `--swap-attention` with `--recompute-num-layers [int]` (plus `adaptive_recomputing` / `smart_swap` automated search) to assign each operator to the better mechanism.

Selective recomputation handles lightweight ops and shallow FFNs. Norms, activations, Dropout, and configured MLP layers have low recomputation cost per byte saved. Recomputing them keeps small scattered tensors from filling host-device PCIe or HCCS links.

Async Swap handles compute-heavy Attention activations. Paired with fused FlashAttention, async D2H and backward prefetch move Attention's saved tensors off device. Whenever $t_{\text{swap}} \le t_{\text{layer}}$, this reclaims HBM without adding recomputation FLOPs.

On multi-NPU nodes running Swap, host NUMA layout affects pinned transfer throughput directly. If a rank allocates pinned memory on a remote CPU socket, cross-NUMA traffic creates step-time jitter. MindSpeed documentation recommends coarse-grained CPU affinity binding each rank to the NUMA cores attached to its NPU:

```bash title="bind_npu_numa.sh"
export CPU_AFFINITY_CONF=1,lazy_bind:0
```

### 5.3 Companion Memory Features in the Ascend Ecosystem

Beyond activation-level `--swap-attention`, public `Ascend/MindSpeed` includes three companion features coordinating host memory or on-HBM storage. For underlying `NPUCachingAllocator`, `NpuWorkspaceAllocator`, and `PYTORCH_NPU_ALLOC_CONF` mechanics, see [Ascend NPU Memory Hierarchy and Debugging in Practice](/post/ascend-npu-memory-tuning).

#### Unified Pooling and Policy Search via `SwapManager`

In `mindspeed/core/memory/adaptive_recomputing/swap_manager.py` and `smart_swap/swap_manager.py`, `SwapManager` tracks `device_tensors`, `host_tensors`, and total swapped volume. `smart_swap` runs a three-phase "Warmup → Policy Search → Stable" loop to search swap schedules automatically while reducing manual tuning and pinned-pool fragmentation.

#### `--swap-optimizer`: Chunked Distributed Optimizer Swap

In `mindspeed/core/optimizer/swap_optimizer/swap_optimizer.py`, `SwapDistributedOptimizer` works with `--use-distributed-optimizer` and `fused_adamw`. During initialization, each FP32 master-weight copy made from BF16 weights swaps to host memory right away to avoid startup peaks. During forward and backward, FP32 master weights and AdamW first/second moments ($12\Psi$ bytes total) reside on the host while HBM keeps logical views.

Inside `step()`, parameters split into chunks controlled by `--swap-optimizer-times` (default `16`). Dedicated `swap_to_device_stream` and `swap_to_host_stream` pipeline three steps per chunk: H2D load, `npu_apply_fused_adamw_v2` update with BF16 write-back, and D2H offload with HBM release. Each chunk's H2D waits for the previous chunk's D2H to bound peak HBM.

#### `--reuse-fp32-param`: On-HBM Parameter Copy Reuse

`--reuse-fp32-param` is a zero-transfer option mutually exclusive with `--swap-optimizer`. Using IEEE 754's $\text{FP32} = \text{BF16} + \text{Residual}$ split, it stores the upper 16 bits of FP32 inside the BF16 weight tensor and keeps only a 16-bit residual in HBM. Integer arithmetic converts between formats losslessly around updates. Under a distributed optimizer, this saves $2\Psi / \text{DP}$ bytes of static HBM with zero host-device traffic and under $1\%$ slowdown in official benchmarks.

## 6. Offloading Across Training, Colocated RL, and Inference

Across the LLM systems stack, offloading designs share three storage levels. **L1 Device HBM** offers high bandwidth and low capacity. **L2 Host Pinned DRAM** provides medium bandwidth and TB-scale capacity. **L3 NVMe SSD and cross-node RDMA memory pools** add cluster-scale capacity. Workloads differ in **what they move, where sync barriers sit, and which equation bounds throughput**.

![Storage levels and latency-hiding comparison across training activation offload, optimizer and colocated RL switching, and tiered inference KV caches](./assets/offload-ecosystem-tiers-and-overlap.svg)

### 6.1 Pre-Training and Fine-Tuning: Optimizer States, Weights, and Fine-Grained Activation Offload

Pre-training and fine-tuning systems split into two main paths by offload target and granularity.

#### Optimizer State and Parameter Offloading: ZeRO-Offload, ZeRO-Infinity, and FSDP2

**ZeRO-Offload** (`arXiv:2101.06840`) moves mixed-precision FP32 optimizer states and gradients to host DRAM and runs Adam updates on the CPU. SIMD-vectorized `DeepSpeedCPUAdam` overlaps bucketed gradient D2H with GPU backward, allowing multi-billion-parameter training on one GPU. Its limits are PCIe bandwidth and CPU compute speed. At small batch sizes where GPU backward finishes before gradient D2H plus CPU Adam, host updates stretch step time directly.

**ZeRO-Infinity** (`arXiv:2104.07857`) extends storage to L3 NVMe SSDs. It pairs ZeRO-3 full sharding with an async NVMe prefetch engine. Parameters, gradients, and optimizer states then move across HBM, host DRAM, and NVMe on demand. This bypasses host RAM limits, but hiding IO latency requires high aggregate NVMe bandwidth and large effective batch sizes.

**PyTorch FSDP2 `CPUOffloadPolicy(pin_memory=True)`** (`torch/distributed/fsdp/_fully_shard/_fsdp_api.py`) keeps sharded parameters, gradients, and optimizer states in host pinned memory. Before each FSDP unit runs All-Gather in forward or backward, it copies its parameter shard H2D asynchronously. After compute, it frees unsharded weights per `reshard_after_forward`, copies sharded gradients D2H, and steps the optimizer on CPU. Full static parameter and optimizer offload frees more HBM than activation offload. However, per-step PCIe volume scales linearly with parameter count $\Psi$, causing higher throughput loss than selective activation offloading.

#### Layer-Wise and Submodule Activation Offloading

Megatron-Core (`fine_grained_activation_offload.py`), NVIDIA TransformerEngine (`cpu_offload.py`), TorchTitan Activation Offloading, and Ascend MindSpeed `--swap-attention` take a lighter path. Weights and optimizer states stay in HBM, often sharded by a distributed optimizer. Only long-sequence activations move asynchronously per layer or submodule to L2 Host Pinned DRAM.

Although these four frameworks target CUDA or Ascend NPUs, they share the same structure. Each intercepts saved tensors with `saved_tensors_hooks`, pipelines transfers over dedicated copy streams with Event fences, and pairs with selective recomputation so per-layer transfers satisfy $t_{\text{transfer}} \le t_{\text{layer}}$.

### 6.2 Phase-Boundary Weight and State Offloading in Colocated RL Post-Training

In PPO and GRPO systems, open-source frameworks such as `verl` and `THUDM/slime` commonly use a **Colocated Hybrid Engine** to keep cluster utilization high. The same GPUs or NPUs alternate between two phases. **Rollout generation** runs vLLM or SGLang with model weights and a large KV cache pool. **Actor / Critic training** runs FSDP or Megatron with training weights, gradients, activations, and FP32 optimizer states. Because both phases cannot fit in HBM together, coarse-grained offloading runs at every phase boundary.

#### Trainer Offload at Phase Exit

After updating the Actor, the trainer offloads optimizer states, gradients, and inactive role weights (such as Reference and Critic) to host pinned memory. It then empties its caching pool to leave contiguous HBM for the inference engine.

#### Inference Sleep and Wake-Up: vLLM Sleep Mode and SGLang Memory Saver

Destroying and respawning inference workers every iteration wastes tens of seconds on weight loading, JIT compilation, and CUDA Graph capture. Serving engines instead call virtual memory APIs to unmap physical pages while keeping processes, virtual address ranges, and graph metadata intact.

**vLLM Sleep Mode** (`CuMemAllocator`, or `CaMemAllocator` in `vllm-ascend`) manages pools in `vllm/device_allocator/cumem.py` by tag (`"weights"` and `"kv_cache"`) using `cuMemUnmap` and `cuMemRelease`. **Level 1** (`sleep(level=1)`) backs up weights to CPU memory and discards the KV cache for resuming the same weights later. **Level 2** (`sleep(level=2)`) discards physical pages for both weights and KV cache. It backs up only small non-parameter load-time buffers (such as RoPE scaling tables) on the host. Level 2 targets RLHF updates so stale weights do not consume host RAM or contend with the colocated trainer. Wake-up runs in stages: `wake_up(tags=["weights"])` remaps weight pages, collective weight sync writes updated weights in place, and `wake_up(tags=["kv_cache"])` reallocates the KV pool. Staging prevents old weights, new weights, and KV pools from colliding in HBM.

**SGLang Memory Saver** (`--enable-memory-saver`) exposes `release_memory_occupation(tags=...)` and `resume_memory_occupation(tags=...)`. It frees weight and KV memory after rollout, restores allocations after training, and loads updated policy weights via `update_weights_from_tensor`.

> [!IMPORTANT] Colocated RL Shifts the Metric From Per-Layer Overlap to Phase-Switch Pause
> Layer-wise activation offloading hides each transfer behind an adjacent layer ($t_{\text{transfer}} \le t_{\text{layer}}$). Colocated RL hits a global phase barrier where compute sits idle during offload and wake-up. All transfers and page remapping add directly to **phase-switch pause time $T_{\text{switch}} \approx B_{\text{state}} / \text{BW}_{\text{PCIe}} + T_{\text{remap}}$**. Three direct ways reduce $T_{\text{switch}}$: use Sleep Level 2 to skip stale-weight backups, saturate PCIe with pre-allocated pinned pools and async streams, and use `cuMem` or CANN virtual memory reclamation to avoid process restarts.

### 6.3 Tiered KV Cache Offloading and Layer-Wise Prefetching in LLM Inference

In long-document analysis, multi-turn chat, and agentic inference, shared prefix KV caches often exceed single-card HBM. Evicting and recomputing those prefixes wastes prefill FLOPs and raises Time-To-First-Token (TTFT). Serving engines therefore extend the KV cache across three storage levels: **L1 HBM ↔ L2 Host Pinned DRAM ↔ L3 Distributed Storage / RDMA Memory Pool**.

#### SGLang HiCache and Layer-Wise Async Prefetch

SGLang HiCache adds tiered caching (`python/sglang/srt/mem_cache/`) atop RadixAttention (see [SGLang RadixAttention Prefix Caching](/post/sglang-radix-kv-cache)). `pool/` manages hot L1 device prefixes, and `pool_host/` holds L2 host pinned mirrors. `storage/` connects to L3 remote backends such as Mooncake Store, 3FS, and NIXL for cross-instance sharing.

On an L1 miss and L2 hit, HiCache does not wait for all layers to transfer before starting compute. It runs **layer-wise async prefetch** on a separate copy stream. While the compute stream runs Attention and FFN for layer $\ell - 1$, the copy stream transfers layer $\ell$'s matched KV blocks from host pinned memory into HBM. H2D latency stays hidden whenever $t_{\text{H2D},\ell} \le t_{\text{fwd},\ell-1}$. SGLang's `l2_transfer.py` also documents a contention hazard. Bulky KV DMA copies can queue ahead of tiny forward metadata H2D copies and cause head-of-line blocking. Fixing it requires dedicated metadata write kernels or isolated queues.

#### vLLM KV Offloading and LMCache

**LMCache** (`arXiv:2510.09665`) decouples caching from serving engines through a standard KV Connector (such as vLLM `--kv-offloading-backend lmcache`). It offloads prefix KV blocks asynchronously to host pinned memory, local SSDs, or remote shared pools. Combined with compute-IO pipelining and Prefill-Decode disaggregation, it cuts TTFT on multi-turn and long-document workloads.

#### Mooncake Global KV Cache Pool

**Mooncake** (`arXiv:2407.00079`, USENIX FAST 2025 Best Paper) separates Prefill and Decode clusters around a global KV cache pool. It aggregates idle CPU DRAM, SSDs, and RDMA NICs (InfiniBand or RoCE) into a distributed cache tier. The Mooncake Transfer Engine streams KV blocks asynchronously via zero-copy RDMA to Prefill and Decode nodes. It also integrates as an L3 backend for SGLang HiCache.

### 6.4 Side-by-Side Comparison of Offloading Mechanisms

| System / Mechanism | Primary Offload Target | Storage Tiers | Synchronization & Latency-Hiding Mechanism | Core Bottleneck & Engineering Criterion |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSpeed ZeRO-Offload / Infinity** | FP32 optimizer states, gradients, sharded parameters | L1 HBM ↔ L2 Host DRAM (Infinity adds L3 NVMe) | Bucketed async D2H + `DeepSpeedCPUAdam` overlapped with backward, async NVMe prefetch | PCIe bandwidth, CPU update speed, and aggregate NVMe bandwidth, small batches expose CPU/IO stalls |
| **PyTorch FSDP2 `CPUOffloadPolicy`** | Sharded parameters, sharded gradients, optimizer states | L1 HBM ↔ L2 Host Pinned DRAM | Per-FSDP-unit H2D before All-Gather in fwd/bwd, CPU optimizer `step()` | Per-step transfer scales linearly with $\Psi$, throughput bounded by round-trip PCIe bandwidth |
| **Megatron-Core / TE / TorchTitan Activation Offload** | Transformer layer or submodule activations | L1 HBM ↔ L2 Host Pinned DRAM | `saved_tensors_hooks` + dedicated D2H/H2D streams + Event fences + $k$-layer prefetch | Requires $t_{\text{D2H}} \le t_{\text{fwd}}$ paired with selective recomputation |
| **Ascend MindSpeed `--swap-attention` / `--swap-optimizer`** | Attention activations / distributed optimizer FP32 states | L1 NPU HBM ↔ L2 Host Pinned DRAM | `saved_tensors_hooks` + `prefetch_stream` + `storage().resize_(0)` release, chunked dual-stream optimizer swap (`swap_optimizer_times`) | PCIe / HCCS bandwidth and cross-NUMA jitter (requires `CPU_AFFINITY_CONF` binding), pair with FlashAttention and recomputation |
| **Colocated RL Offload (`verl` / `slime` + vLLM Sleep / SGLang Memory Saver)** | Trainer optimizer/gradients, inference weight & KV physical pages | L1 HBM ↔ L2 Host Pinned DRAM (Level 2 drops physical pages directly) | Phase barriers + `CuMemAllocator` / `CaMemAllocator` page unmap/remap + staged tag wake-up | Phase-switch pause $T_{\text{switch}} \approx B_{\text{state}} / \text{BW}_{\text{PCIe}} + T_{\text{remap}}$, plus host RAM peak contention |
| **Tiered Inference KV Offload (SGLang HiCache / LMCache / Mooncake)** | Long-context & multi-turn prefix KV Cache | L1 HBM ↔ L2 Pinned DRAM ↔ L3 RDMA / SSD pool | Background async eviction write-back, layer-wise async H2D / RDMA prefetch on prefix hit | Requires $t_{\text{H2D},\ell} \le t_{\text{fwd},\ell-1}$ without bulky DMA blocking metadata copies, L3 depends on high-bandwidth RDMA |

## 7. Engineering Troubleshooting Checklist and Further Reading

When troubleshooting async transfers or CPU offloading across training, colocated RL, or inference clusters, run through these seven checks:

1. Capture 1–2 active steps in a Chrome Trace. Confirm `Memcpy HtoD` and `Memcpy DtoH` show `(Pinned -> Device)` and `(Device -> Pinned)` on a non-default stream. Verify that host `cudaStreamSynchronize` stalls do not appear (or check async streams in Ascend Profiler).
2. Search the codebase for `.pin_memory()` and `.cpu()`. Replace hot-path D2H transfers with pre-allocated pinned pools and `pinned_buf.copy_(device_tensor, non_blocking=True)`.
3. Track `Unevictable` and `Mlocked` in `/proc/meminfo` alongside container RSS. If usage climbs across steps, inspect `CUDACachingHostAllocator` power-of-two bucket inflation. Switch to fixed-size bucketed pools or empty the host cache at phase boundaries.
4. Compare `allocated`, `active`, and `reserved` memory. If `active - allocated` stays high, audit unthrottled `record_stream()` calls. Use CPU-side stashing with `wait_event` release (or MindSpeed `wait_stream` + `storage().resize_(0)`), or upgrade to PyTorch 2.8+ for `ProcessGroupNCCL`.
5. Divide per-layer offloaded bytes $B_{\text{act}}$ by measured link throughput. Whenever $t_{\text{D2H}} > t_{\text{fwd}}$, move low-compute activations to selective recomputation and keep only high-FLOP submodules on async offload.
6. On multi-NPU Ascend nodes running `--swap-attention` or `--swap-optimizer`, set `export CPU_AFFINITY_CONF=1,lazy_bind:0` to fix cross-NUMA step jitter. Confirm FlashAttention is active for `--swap-attention`, and never enable `--swap-optimizer` and `--reuse-fp32-param` together.
7. In `verl` and `slime`, use Sleep Level 2 so stale weights do not fill host RAM. Wake inference in order: `weights` → weight sync → `kv_cache`. In SGLang HiCache, confirm bulky KV DMA copies do not block small forward metadata H2D copies.

Related notes on Syscrafts:

- To diagnose Ascend `NPUCachingAllocator`, `NpuWorkspaceAllocator`, `allocated / active / reserved` gaps, and block-level Memory Snapshots, see [Ascend NPU Memory Hierarchy and Debugging in Practice](/post/ascend-npu-memory-tuning).
- For SGLang's L1 radix prefix tree and the indexing layer underneath HiCache, see [SGLang RadixAttention and Prefix Caching](/post/sglang-radix-kv-cache).
- When memory peaks come from large-vocabulary LM Head logits or Context Parallelism vocab aggregation, eliminate $\mathcal{O}(S \cdot V)$ residency structurally first. See [RL ChunkLoss Design and Implementation](/post/rl-chunkloss-design) and [LogP Memory Optimization Under Context Parallelism and Sequence Packing](/post/verl-cp-packing-logp-memory-opt).
- To trace numerical and execution bugs in distributed training from profiler timelines, see [Root-Cause Debugging and Proof of Grad Norm Growing with DP in Non-PP Megatron](/post/megatron-non-pp-grad-norm-dp-scaling-debug).

## References

1. PyTorch Team. **[A guide on good usage of non_blocking and pin_memory() in PyTorch](https://pytorch.org/tutorials/intermediate/pinmem_nonblock.html)**. PyTorch Tutorials. — Systematic comparison of pageable vs. pinned memory, sync vs. async transfers, and data hazard boundaries.
2. NVIDIA Corporation. **[CUDA C++ Programming Guide: Asynchronous Concurrent Execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution)**. NVIDIA Documentation. — Defines `cudaMemcpyAsync` host-blocking semantics for pageable vs. pinned memory and multi-stream concurrency prerequisites.
3. PyTorch Upstream Source. **[`aten/src/ATen/native/cuda/Copy.cu`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/Copy.cu)** and **[`aten/src/ATen/cuda/CachingHostAllocator.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/CachingHostAllocator.cpp)**. GitHub (`pytorch/pytorch`). — Source backing the `non_blocking` branches, `memcpy_and_sync`, and host pinned allocator event recording in Sections 1–2.
4. Adam Paszke et al. **[PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)**. NeurIPS 2019 (Section 5.3). — Describes `CUDACachingAllocator`'s incremental allocation and one-pool-per-stream logical reuse design.
5. PyTorch Upstream Commit (`35c45a4`, PR `#150398`). **[Launch kernel on current stream & remove `record_stream` entirely](https://github.com/pytorch/pytorch/commit/35c45a4a315425a0940dcc040d8262b6331804dc)**. GitHub (`pytorch/pytorch`), 2025-04-01 (merged in PyTorch 2.8). — Upstream implementation removing `record_stream` in favor of CPU-side tensor stashing to eliminate multi-stream memory retention (Section 3).
6. PyTorch Upstream Source. **[`torch/autograd/graph.py` (`saved_tensors_hooks` & `save_on_cpu`)](https://github.com/pytorch/pytorch/blob/main/torch/autograd/graph.py)** and **[`torch/distributed/fsdp/_fully_shard/_fsdp_api.py` (`CPUOffloadPolicy`)](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_api.py)**. GitHub (`pytorch/pytorch`). — Source for autograd saved-tensor hooks (Section 4) and FSDP2 pinned parameter/gradient/optimizer offloading (Section 6).
7. NVIDIA Megatron-LM & TransformerEngine. **[`megatron/core/activation_policy/offload/fine_grained_activation_offload.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/activation_policy/offload/fine_grained_activation_offload.py)** and **[`transformer_engine/pytorch/cpu_offload.py`](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/cpu_offload.py)**. GitHub. — Reference implementations for grouped activation offloading, dedicated D2H/H2D stream sync, and fine-grained submodule offloading (Sections 4 and 6).
8. PyTorch TorchTitan. **[TorchTitan: Native PyTorch Library for Large Model Training](https://github.com/pytorch/torchtitan)**. GitHub (`pytorch/torchtitan`). — Reference for Activation Offloading prefetch depth and recomputation trade-offs (Sections 4 and 6).
9. Ascend MindSpeed (`Ascend/MindSpeed`, commit `d868520`). **[`swap_attention/prefetch.py`](https://github.com/Ascend/MindSpeed/blob/d868520af56b2239eede324402f21fb7aea1d942/mindspeed/core/memory/swap_attention/prefetch.py)**, **[`swap_optimizer.py`](https://github.com/Ascend/MindSpeed/blob/d868520af56b2239eede324402f21fb7aea1d942/mindspeed/core/optimizer/swap_optimizer/swap_optimizer.py)**, and **[Feature Docs (`swap_attention` / `swap-optimizer` / `reuse-fp32-param`)](https://github.com/Ascend/MindSpeed/tree/d868520af56b2239eede324402f21fb7aea1d942/docs/zh/features)**. GitHub (`Ascend/MindSpeed`). — Source and docs for Ascend NPU `SwapTensor` four-state transitions, `storage().resize_(0)` release, selective recomputation coordination, chunked optimizer swap, and FP32 parameter reuse (Section 5).
10. Ascend Team. **[Ascend Extension for PyTorch (`Ascend/pytorch`)](https://github.com/Ascend/pytorch)**. GitHub Repository. — `torch_npu` async copy streams, `torch.npu.Event`, and `NPUCachingAllocator` interfaces (Section 5).
11. Jie Ren, Samyam Rajbhandari, Reza Yazdani Aminabadi, Olatunji Ruwase, Shuangyan Yang, et al. **[ZeRO-Offload: Democratizing Billion-Scale Model Training](https://arxiv.org/abs/2101.06840)**. USENIX ATC 2021 / arXiv:2101.06840, 2021. — Offloading optimizer states and gradients to host DRAM with `DeepSpeedCPUAdam` overlapped with backward (Section 6.1).
12. Samyam Rajbhandari, Olatunji Ruwase, Jeff Rasley, Shaden Smith, Yuxiong He. **[ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning](https://arxiv.org/abs/2104.07857)**. SC 2021 / arXiv:2104.07857, 2021. — Three-tier heterogeneous offloading and async prefetch across HBM, host DRAM, and NVMe SSDs (Section 6.1).
13. vLLM Team. **[Sleep Mode Documentation](https://github.com/vllm-project/vllm/blob/main/docs/features/sleep_mode.md)** and **[`vllm/device_allocator/cumem.py` (`CuMemAllocator`)](https://github.com/vllm-project/vllm/blob/main/vllm/device_allocator/cumem.py)**. GitHub (`vllm-project/vllm`, commit `82a2e12`). — Level 1 / Level 2 sleep semantics, virtual memory page unmap/remap, and staged tag wake-up for RLHF (Section 6.2).
14. SGLang Team. **[SGLang Memory Cache & HiCache Architecture (`python/sglang/srt/mem_cache/`)](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/mem_cache)**. GitHub (`sgl-project/sglang`, commit `ce02f5d`). — `release_memory_occupation` / `resume_memory_occupation` colocated memory control plus L1/L2/L3 HiCache KV offloading and layer-wise prefetching (Sections 6.2–6.3).
15. verl & slime Teams. **[verl (`volcengine/verl`)](https://github.com/volcengine/verl)** and **[slime (`THUDM/slime`)](https://github.com/THUDM/slime)**. GitHub Repositories. — Practical phase-switching implementations combining trainer offload with inference sleep/wake in colocated hybrid engines (Section 6.2).
16. Yuhan Liu, Yihua Cheng, Jiayi Yao, Yuwei An, Xiaokun Chen, et al. **[LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://arxiv.org/abs/2510.09665)**. arXiv:2510.09665, 2025. — Engine-agnostic KV Connector, tiered KV offloading, and compute-IO pipelining (Section 6.3).
17. Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, et al. **[Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079)**. USENIX FAST 2025 / arXiv:2407.00079, 2024. — KV-cache-centric prefill-decode disaggregation and cross-node RDMA shared memory pooling (Section 6.3).
