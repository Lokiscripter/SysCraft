---
title: "PyTorch H2D/D2H Asynchronous Transfer and CPU Offload: From Pinned Memory and Data Hazards to Dual-Stream Activation Offloading"
subtitle: "Dissecting virtual memory and DMA transfer paths, multi-stream CachingAllocator retention pitfalls, dual-stream offloading with saved_tensors_hooks, Ascend NPU Swap coordination, and offloading across training, colocated RL, and inference"
keywords: ["CPU Offload", "Memory Optimization", "Pinned Memory", "MindSpeed", "CachingAllocator"]
summary: "Starting from OS paging and DMA engines, this note lays out the PyTorch H2D/D2H async transfer matrix, data hazards, and multi-stream CUDACachingAllocator retention pitfalls. It then covers dual-stream activation offloading via saved_tensors_hooks, Ascend NPU MindSpeed Swap with selective recomputation, and a cross-system comparison spanning pre-training optimizer offload, colocated RL sleep switching, and tiered KV cache offloading."
sourceUpdated: "2026-12-21"
---

When optimizing memory and data loading in PyTorch, engineers run into three counterintuitive behaviors again and again. First, passing `non_blocking=True` to `.to("cuda", non_blocking=True)` still leaves the host thread blocked in the profiler, with GPU compute and copy streams completely serialized. Second, switching to pre-allocated pinned memory speeds up async offloading, yet training loss starts jittering or silently producing corrupted values. Third, adding a dedicated CUDA stream for asynchronous D2H offloading fails to lower peak GPU memory—instead, peak usage climbs faster the quicker the host dispatches work.

Each symptom maps to a specific low-level boundary: host virtual memory versus device DMA physical addressing, read/write data hazards introduced by asynchronous copies, and how PyTorch's caching allocator reclaims blocks across multiple streams. This note starts at the hardware and allocator layers to dissect CUDA asynchronous transfers and dual-stream activation offloading, examines Ascend NPU (`torch_npu` and MindSpeed) Swap and recomputation coordination, and then compares the same transfer and synchronization primitives across pre-training optimizer offloading, colocated RL phase switching, and tiered inference KV cache offloading.

## 1. Why `non_blocking=True` Still Blocks: Virtual Memory and GPU DMA

Standard tensors allocated on the CPU reside in **pageable memory**. The operating system's Memory Management Unit (MMU) abstracts physical RAM and disk swap space into a contiguous virtual address space: a large tensor that looks contiguous to user code may span scattered physical pages, some of which the OS may have already paged out to disk. Accessing a swapped-out page from the CPU triggers a page fault, prompting the kernel to bring it back into RAM.

A GPU's Direct Memory Access (DMA) engine bypasses the CPU and cannot handle OS page faults. It requires fixed, non-movable physical pages. When the CUDA driver transfers a pageable tensor from host to device (H2D), it must go through a two-step staging path:

1. **Synchronous host-side staging**: The CUDA driver allocates a temporary pinned staging buffer in host RAM, and the CPU thread synchronously copies every page of the user's pageable tensor (paging any swapped pages back in first) into that buffer.
2. **Asynchronous DMA transfer**: Once the data lands in the pinned staging buffer, the GPU DMA engine transfers it over PCIe from fixed physical addresses into device memory.

Because step 1 runs synchronously on the CPU, the host thread remains blocked until the entire copy into the staging buffer finishes. Even when code explicitly passes `non_blocking=True`, a pageable tensor cannot bypass this host staging copy and cannot cleanly overlap with GPU compute kernels.

To let the DMA engine read directly from a user buffer, the source tensor must live in **pinned (page-locked) memory**. CUDA calls `cudaHostAlloc()` or `cudaHostRegister()` to instruct the OS to lock the backing physical pages in RAM so they can neither be swapped out nor relocated. Given stable physical addresses, the DMA engine reads straight over PCIe without staging, and the host thread returns immediately after enqueuing the copy.

### Common Pitfalls in Pinned Allocation and Host OOM Risk

Two recurring pitfalls appear around pinned memory in production code:

- **Calling `.pin_memory()` on the hot path hurts throughput**: `tensor.pin_memory()` synchronously allocates a pinned buffer on the calling CPU thread and copies the entire tensor. Writing `x.pin_memory().to("cuda", non_blocking=True)` inside a training loop simply moves the driver's hidden staging copy explicitly onto the Python main thread while adding allocation overhead—often running slower than transferring a pageable tensor directly. Instead, allocate pinned memory up front when creating tensors or buffer pools (`torch.empty(..., pin_memory=True)`), or set `pin_memory=True` on `DataLoader` so background threads pin batches during data preparation.
- **Excessive pinned memory triggers the Linux OOM Killer**: Calling `cudaHostAlloc()` and `cudaFreeHost()` directly is expensive, so PyTorch implements a host-side caching allocator (`CUDACachingHostAllocator` in `aten/src/ATen/cuda/CachingHostAllocator.cpp`). It rounds requests up to powers of two and retains freed pinned blocks instead of immediately returning them to the OS. Because pinned pages cannot be swapped out, dynamic-shape pinned allocations in a training loop—or too many `DataLoader` `num_workers` inflating the pinned pool—can exhaust physical RAM, force heavy paging in other processes, and trigger the host OOM killer. For dynamic sequence lengths, use bucketing or fixed-capacity reusable pools, and call `torch.cuda.caching_host_allocator_empty_cache()` (available since PyTorch 2.5) at phase boundaries when needed.

## 2. The H2D and D2H Async Matrix: Four Combinations and Two Subtle Data Hazards

In upstream PyTorch's `copy_kernel_cuda` (`aten/src/ATen/native/cuda/Copy.cu`), contiguous host-device copy behavior is straightforward:

- With `non_blocking=False` (default), it calls `at::cuda::memcpy_and_sync()`, issuing `cudaMemcpyAsync` followed immediately by `cudaStreamSynchronize` on the current CUDA stream, blocking the host thread until completion.
- With `non_blocking=True`, it calls `cudaMemcpyAsync(dst, src, nbytes, kind, stream)` directly and registers the stream event with the host caching allocator via `at::getHostAllocator(at::kCUDA)->record_event(ptr, ctx, stream.unwrap())`, returning to Python immediately without stream synchronization.

> [!NOTE] Protection boundary of `CUDACachingHostAllocator::record_event`
> Recording a host allocator event on the `non_blocking=True` path only stops the allocator from **reissuing the underlying pinned block after the user deletes the Python tensor**, preventing allocator-level use-after-free. It does not stop user code from **overwriting a still-live pinned tensor in place**, nor does it stop the CPU from reading a D2H destination buffer before DMA finishes writing it.

Combining this with the `cudaMemcpyAsync` synchronization semantics in the NVIDIA CUDA C++ Programming Guide yields the full behavior matrix across H2D and D2H:

| Direction | Host Memory Type | `non_blocking` | Host Thread Blocking Behavior | Uses Staging Buffer? | Overlaps with Compute Stream? | Subtle Data Hazard Risk |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **H2D** | Pageable | `False` | Blocks until staging and GPU copy complete | Yes | No | None |
| **H2D** | Pageable | `True` | Blocks until CPU finishes copying into staging buffer, then returns | Yes | No (limited by host blocking and implicit sync) | None (staging copy is done on return; safe to overwrite source) |
| **H2D** | Pinned | `False` | Blocks until GPU DMA copy completes | No | No | None |
| **H2D** | Pinned | `True` | Returns immediately (true async launch) | No | **Yes** (requires non-default stream) | **H2D write hazard (WAR)**: CPU overwrites source buffer too early |
| **D2H** | Pageable | `False` | Blocks until GPU compute, DMA, and staging copy-back complete | Yes | No | None |
| **D2H** | Pageable | `True` | **Degrades to fully synchronous blocking** until data lands in pageable destination | Yes | No | None |
| **D2H** | Pinned | `False` | Blocks until GPU compute and DMA write to pinned destination complete | No | No | None |
| **D2H** | Pinned | `True` | Returns immediately (true async launch) | No | **Yes** (requires non-default stream) | **D2H read hazard (RAW)**: CPU reads destination buffer too early |

![DMA transfer paths for pageable vs. pinned memory and H2D/D2H asynchronous data hazard windows](./assets/pytorch-pinned-dma-and-data-hazards.svg)

Two recurring pitfalls jump straight out of this matrix:

1. **Never use `x.cpu().pin_memory()` for D2H offloading**: `x.cpu()` synchronously copies the device tensor through a driver staging buffer into pageable CPU memory, and `.pin_memory()` then synchronously allocates pinned memory and copies it a second time on the main thread. That blocks the host thread and pays for an extra full host-to-host copy. Efficient async D2H requires pre-allocating a pinned destination buffer `cpu_buf = torch.empty(shape, dtype=dtype, pin_memory=True)` and calling `cpu_buf.copy_(gpu_tensor, non_blocking=True)`.
2. **Isolate both async data hazards with `torch.cuda.Event`**:
   - **H2D Write-After-Read (WAR) hazard**: If code reuses a static pinned buffer `h2d_buf`, returning from `gpu_tensor.copy_(h2d_buf, non_blocking=True)` does not mean DMA has finished reading it. Overwriting `h2d_buf` immediately with the next batch mixes dirty bytes from two batches into the active GPU tensor. Record `h2d_done.record(copy_stream)` right after launching the copy, and call `h2d_done.synchronize()` before the CPU writes the next batch into `h2d_buf`.
   - **D2H Read-After-Write (RAW) hazard**: `d2h_buf.copy_(gpu_tensor, non_blocking=True)` returns immediately while upstream GPU kernels may still be running and DMA has not yet written `d2h_buf`. Reading `d2h_buf` immediately on the CPU for logging, verification, or checkpointing reads stale or partial data—a caveat explicitly noted in `save_on_cpu(pin_memory=True)` in `torch/autograd/graph.py`. Record `d2h_done.record(copy_stream)` on the copy stream and call `d2h_done.synchronize()` before the CPU consumes `d2h_buf`.

> [!TIP] Use `Event` instead of global `torch.cuda.synchronize()`
> When only the GPU needs to wait for a transfer (e.g., the compute stream consuming an async H2D tensor), call `compute_stream.wait_event(h2d_done)` on the device side without stalling the CPU. Call `event.synchronize()` only when the CPU itself must read a D2H buffer or overwrite an H2D buffer, avoiding `torch.cuda.synchronize()` which stalls every compute and communication stream at once.

## 3. Dual-Stream Transfer-Compute Overlap and Multi-Stream Allocator Pitfalls

Truly hiding H2D/D2H transfers behind compute requires three conditions simultaneously:

1. **Dedicated hardware DMA Copy Engines**: Volta and newer NVIDIA GPUs (as well as modern data-center accelerators) include asynchronous copy engines separate from SM compute units, allowing kernel execution and PCIe transfers to proceed concurrently (most data-center GPUs provide independent H2D and D2H copy engines for bidirectional concurrency).
2. **Dedicated non-default CUDA streams**: Operations on the same stream execute strictly in FIFO order; copies must be submitted on a separate `torch.cuda.Stream()` for the GPU scheduler to overlap them with compute kernels.
3. **Pinned memory + `non_blocking=True`**: Prevents implicit driver synchronization so the host can enqueue work continuously across streams.

Applying these conditions to a dual-stream (or triple-stream: `compute_stream` + `d2h_stream` + `h2d_stream`) pipeline gives a clean control flow: after layer $i$ finishes forward on `compute_stream`, record `fwd_done[i]`, let `d2h_stream` call `wait_event(fwd_done[i])` and launch async D2H; during layer $i$'s backward pass, `h2d_stream` prefetches layer $i-1$'s activations asynchronously and records `h2d_done[i-1]`, so `compute_stream` only needs `wait_event(h2d_done[i-1])` before entering layer $i-1$ backward.

Yet the most insidious bug in multi-stream offloading is usually not stream synchronization itself, but **how PyTorch's `CUDACachingAllocator` reclaims memory across streams**.

### Single-Stream Logical Reuse and the `allocated / active / reserved` Gaps

Understanding multi-stream retention starts with the core assumption of PyTorch's caching allocator (Section 5.3 of the 2019 PyTorch paper, *one-pool-per-stream*): **host CPU dispatch outruns GPU device execution**. On a single stream, kernels execute strictly in submission order. If the host allocates an $8\,\text{MiB}$ tensor for `matmul` at $t = 100\,\text{ms}$ and drops its Python reference at $t = 101\,\text{ms}$, even though the GPU will not run that `matmul` until $t = 200\,\text{ms}$, the allocator can logically reassign the same address to a later kernel on that stream at $t = 101\,\text{ms}$—hardware ordering guarantees the later kernel will not execute until the first `matmul` finishes.

In PyTorch memory statistics, the gaps between three key metrics reflect two distinct forms of overhead:

- **`allocated`**: Memory backing tensors still alive on the host (reflects CPU refcounts, not whether GPU execution finished).
- **`active`**: Live host tensors plus **blocks already freed on the host that cannot return to the free pool yet due to cross-stream use**. `active - allocated` is the retention tax of multi-stream concurrency.
- **`reserved`**: Total pool capacity requested from the CUDA driver. `reserved - active` reflects cached free blocks and fragmentation (for dynamic-shape fragmentation, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` enables CUDA virtual memory physical-page remapping to reduce address-space splitting).

### The `record_stream()` Dilemma: Corruption Without It, Memory Blowup With It

Now trace a typical async offload through the allocator: tensor `A` is computed and allocated on `compute_stream`, then passed to `d2h_stream` for async offload. To reclaim GPU memory, the host executes `del A` right after enqueuing `d2h_buf.copy_(A, non_blocking=True)`.

Without cross-stream lifetime protection, this causes a severe **use-after-free**: `compute_stream` sees `A`'s refcount hit zero, immediately reassigns `A`'s block to the next forward layer, and overwrites it before DMA on `d2h_stream` even starts reading `A`—silently offloading corrupted activations to the CPU.

PyTorch's traditional safeguard is calling `A.record_stream(d2h_stream)`, which works as follows:

1. Tags `A`'s block metadata with `d2h_stream`.
2. When the host runs `del A`, `allocated` drops immediately, but the allocator sees the cross-stream tag, records a CUDA Event on `d2h_stream`, and parks the block in `active` (awaiting free) instead of returning it to `compute_stream`'s free pool.
3. On subsequent allocations on `compute_stream`, the allocator polls `cudaEventQuery()`; **only after GPU hardware physically finishes the copy on `d2h_stream`** is the block finally reclaimed.

This guarantees safety at the cost of a counterintuitive side effect: **the faster the host dispatches work, the higher GPU memory climbs**. `record_stream()` abandons host-timeline logical reuse and forces reclamation to wait for physical GPU completion. When Python rapidly enqueues dozens of forward layers and async D2H copies while the GPU is still on layer 2, dozens of `record_stream()`-tagged blocks pile up in `active - allocated`, forcing the allocator to request fresh segments from the driver until it hits OOM before any block ever gets freed.

### PyTorch 2.8's Solution: CPU-Side Stashing and Explicit Release at Sync Points

The exact same failure mode long plagued asynchronous collective communication (`async_op=True`) in distributed training. In commit [`pytorch/pytorch@35c45a4`](https://github.com/pytorch/pytorch/commit/35c45a4a315425a0940dcc040d8262b6331804dc) (PR `#150398`, merged April 2025 for PyTorch 2.8), `ProcessGroupNCCL` made two decisive changes:

1. **Eliminating the side stream on synchronous calls**: When `async_op=False`, NCCL kernels launch directly on the current compute stream, removing the extra stream and two Event syncs and cutting host dispatch overhead from roughly $70\,\mu\text{s}$ down to $35\,\mu\text{s}$.
2. **Removing `record_stream` entirely in favor of CPU-side stashing**: When `async_op=True`, the work handle stops calling `record_stream()` on input/output tensors and instead holds references to them in a CPU-side list, extending their host lifetime. Once the caller invokes `work.wait()`—which inserts `wait_event(comm_done)` onto the compute stream—the main thread immediately clears those stashed references.

Why does "stash references + release right after `wait_event`" rescue memory from the retention queue? Because it re-establishes a **cross-stream total order**: as soon as `compute_stream` enqueues `wait_event(side_done)` on the host timeline, GPU hardware guarantees that all subsequent kernels on `compute_stream` run strictly after `side_stream` finishes. Dropping the stashed Python reference immediately afterward leaves an untagged block, so the allocator can **logically reuse that memory immediately on the host timeline** for kernels queued after `wait_event`—without waiting for GPU hardware to catch up.

The same pattern applies directly to custom async D2H activation offloading:

- **Do not** call `record_stream(d2h_stream)` on every layer's activations inside `pack_hook` and immediately `del` them—fast host dispatch will blow up `active - allocated`.
- **Instead**, have the offload manager stash GPU tensor references on the CPU and bound in-flight layers with a sliding window (e.g., $W = 1$ or $2$). Before layer $i + W$ starts forward, enqueue `compute_stream.wait_event(d2h_done[i])` (device-side barrier, zero CPU stall) and immediately pop layer $i$'s GPU references from the stash. Layer $i$'s blocks return to `compute_stream`'s free pool immediately for logical reuse, strictly capping activation memory at $W$ layers.

![Comparison in multi-stream CUDACachingAllocator between record_stream deferred retention and PyTorch 2.8 CPU-side stashing with zero-wait logical reuse](./assets/pytorch-multistream-allocator-stashing.svg)

## 4. Layer-Wise Async Activation Offload and Bandwidth Boundaries in LLM Training

In large-model training, saved intermediate activations grow linearly with batch size, sequence length, and layer count, frequently dominating memory under long contexts. PyTorch exposes a non-invasive hook into autograd's saved-tensor lifecycle: `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)`.

- **Forward save**: Whenever any operator (linear, Attention, LayerNorm, etc.) saves a tensor to the autograd graph for backward, PyTorch invokes `pack_hook(tensor)` and retains only the lightweight handle returned by `pack_hook`.
- **Backward restore**: When backpropagation reaches that node and needs the saved activation, PyTorch invokes `unpack_hook(packed)` to restore a GPU tensor.

### Why Native `save_on_cpu` Falls Short for Large-Model Training

PyTorch's built-in `torch.autograd.graph.save_on_cpu(pin_memory=True)` is a thin wrapper over `saved_tensors_hooks`. Inspecting `torch/autograd/graph.py` shows a minimal implementation: `pack_to_cpu` allocates pinned host memory on the current stream and runs `packed.copy_(tensor, non_blocking=True)`, and `unpack_from_cpu` runs `tensor.to(device, non_blocking=True)` when backward needs the tensor.

This naive design has two deal-breakers for large-model training:

1. **Copies share the default stream with compute, preventing overlap**: Both `pack_to_cpu` and `unpack_from_cpu` run on the compute stream, forcing the GPU to serialize compute and transfer so full PCIe latency sits on the critical path.
2. **No ahead-of-time backward prefetch**: `unpack_hook` fires only at the exact moment a backward op needs the tensor. Even with a separate H2D stream, the compute stream stalls waiting for data to arrive.

### Layer-Wise and Fine-Grained Dual-Stream Prefetching in Production Frameworks

Production frameworks—including NVIDIA TransformerEngine (`get_cpu_offload_context` / `OffloadSynchronizer` in `transformer_engine/pytorch/cpu_offload.py`), Megatron-Core (`PipelineOffloadManager` / `ChunkOffloadHandler` in `megatron/core/activation_policy/offload/fine_grained_activation_offload.py`), and TorchTitan Activation Offloading—converge on the same architecture:

1. **Layer or submodule grouping (Tensor Groups)**: Group all activations intercepted by `pack_hook` within a Transformer layer (or fine-grained submodule such as `attn_norm`, `qkv_linear`, `core_attn`, `mlp_norm`, `moe_act`) into a single group rather than emitting per-tensor Event syncs.
2. **Forward async D2H + windowed stashed release**: At the end of layer $L_i$ forward, record `fwd_done[i]` on `compute_stream`; `d2h_stream` waits on it and batch-copies the group to a pre-allocated pinned pool. Before layer $L_{i+1}$ finishes, `compute_stream.wait_event(d2h_done[i])` plus popping the stashed reference cleanly frees $L_i$'s GPU blocks.
3. **Backward $k$-layer-ahead async H2D prefetch**: Backpropagation runs in reverse ($L_{N-1} \to \dots \to L_0$). As layer $L_i$ backward begins (via backward hooks or scheduler boundaries), `h2d_stream` launches async H2D prefetch for layer $L_{i-1}$ (or $L_{i-k}$) and records `h2d_done[i-1]`. By the time backward reaches $L_{i-1}$ and fires `unpack_hook`, data is already resident in HBM, requiring only a lightweight `wait_event(h2d_done[i-1])`.

![Dual-stream overlap Gantt timeline and PCIe hiding condition for layer-wise LLM activation offloading](./assets/pytorch-dual-stream-offload-timeline.svg)

The prefetch depth $k$ (analogous to TorchTitan's `defer` / prefetch depth) trades overlap headroom against net memory savings: larger $k$ gives H2D more time to hide behind compute, but keeps $k$ prefetched layers resident in GPU memory simultaneously. Dense Transformers have uniform per-layer size and compute, so $k=1$ typically pipelines smoothly; MoE models have larger activations and variable communication latencies, often favoring conservative prefetch depths or offloading only selected submodules.

### Quantitative Bandwidth Bounds: When Overhead Vanishes vs. When PCIe Saturates

Whether dual-stream offloading achieves near-zero slowdown comes down to the inequality between per-layer offloaded bytes $B_{\text{act}}$, effective unidirectional PCIe bandwidth $\text{BW}_{\text{PCIe}}$, and per-layer compute time:

$$
t_{\text{transfer}} = \frac{B_{\text{act}}}{\text{BW}_{\text{PCIe}}}
$$

To hide forward D2H and backward H2D completely behind adjacent layer compute, both conditions must hold:

$$
t_{\text{D2H}} = \frac{B_{\text{act}}}{\text{BW}_{\text{D2H}}} \le t_{\text{fwd}}, \qquad t_{\text{H2D}} = \frac{B_{\text{act}}}{\text{BW}_{\text{H2D}}} \le t_{\text{bwd}}
$$

Two practical constraints matter when budgeting bandwidth:

- **Effective bandwidth falls below theoretical peak**: PCIe Gen4 x16 peaks at $31.5\,\text{GB/s}$ unidirectional theoretically, but measured pinned DMA throughput is typically $24\text{--}26\,\text{GB/s}$; PCIe Gen5 x16 delivers roughly $50\text{--}56\,\text{GB/s}$. On an 8-GPU node where multiple GPUs share a single CPU socket's PCIe root complex and DRAM channels, simultaneous offloading across all 8 GPUs cuts per-GPU host memory bandwidth even further.
- **Forward hits the bottleneck before backward**: Backward compute for a Transformer layer is roughly $2\times$ forward ($t_{\text{bwd}} \approx 2 t_{\text{fwd}}$), whereas D2H and H2D move identical byte volumes. Forward D2H therefore saturates PCIe first. For example, offloading $B_{\text{act}} = 512\,\text{MB}$ per layer over $25\,\text{GB/s}$ PCIe Gen4 takes about $20.5\,\text{ms}$; if forward compute takes only $12\,\text{ms}$, full-layer offloading injects $8.5\,\text{ms}$ of pure stall per layer.

Long-context LLM training therefore pairs **Activation Offload** with **Activation Checkpointing (Recomputation)** according to operator characteristics:

| Operator / Activation Type | Memory Footprint | Recomputation FLOPs Cost | Recommended Strategy |
| :--- | :--- | :--- | :--- |
| LayerNorm / RMSNorm, SiLU / SwiGLU, Dropout, Softmax intermediates | High (scales strongly with sequence length, hidden dim, or head count) | Very low (memory-bandwidth-bound; fast to recompute) | **Prefer recomputation** (or fused kernels like FlashAttention that avoid saving intermediate matrices) |
| Attention outputs, large linear layer inputs (when $t_{\text{transfer}} \le t_{\text{fwd}}$) | Medium to high | High (recomputing GEMMs directly hurts MFU) | **Prefer async CPU Offload** (trades idle PCIe bandwidth for zero extra FLOPs) |
| Large-vocabulary LM Head logits and backward saved tensors | Very high ($\mathcal{O}(S \cdot V)$) | Poor fit for bulk transfer (multi-GiB per transfer) | **Eliminate structurally via chunking first** (see ChunkLoss and CP LogP notes below), then consider offload |

### Template 1: Async Pinned Buffer Ring with Event Fences

The skeleton below reuses pre-allocated pinned buffers (`torch.empty(shape, dtype=dtype, pin_memory=True)`) and eliminates both H2D WAR and D2H RAW hazards with fine-grained `torch.cuda.Event` fences—without any global `torch.cuda.synchronize()` (calling `synchronize()` on an unrecorded CUDA Event safely returns immediately):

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

These four helpers implement the full four-stage pipeline: forward async D2H with stashing → window-aligned release → 1-layer-ahead backward H2D prefetch → backward wait and restore. Notably, the prefetch target `dst` is intentionally allocated on `compute_stream` so its lifetime belongs to the main compute pool, avoiding `record_stream()` retention:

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

To wire this into a training loop, keep a per-layer list `entries[layer_idx]`: wrap each layer's forward pass in `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` (skipping non-CUDA tensors, small tensors below a threshold like `4096` elements, and the final layer that needs no offloading), batch-call `release_stashed` on layer `i` right before entering layer `i + W`, register `register_full_backward_pre_hook` on layer `i` to trigger `prefetch_h2d` for layer `i - 1`, and have layer `i - 1`'s `unpack` call `unpack_wait` (falling back to on-demand fetch if prefetch did not run).

## 5. Swap and Recomputation Coordination on Ascend NPUs

This architecture of pinned memory + dedicated copy stream + Event fences + `saved_tensors_hooks` is not unique to CUDA. Across the open-source Ascend NPU stack (`Ascend/pytorch` `torch_npu` and `Ascend/MindSpeed`), independent DMA engines, `torch_npu.npu.Stream`, `torch.npu.Event`, and host pinned memory drive the exact same H2D/D2H overlap with compute.

### 5.1 Four-Stage Breakdown of MindSpeed `--swap-attention`

In `Ascend/MindSpeed` (`mindspeed/core/memory/swap_attention/prefetch.py` and `swap_attention_apply.py`), `--swap-attention` uses three core components—`AdaptiveRecomputeSwapReg`, `SwapPrefetch`, and `SwapTensor`—to asynchronously swap Attention and selected module activations to host pinned memory and prefetch them back to NPU HBM before backward. Its lifecycle runs in four stages:

1. **Wrapping module `forward` with `saved_tensors_hooks`**: At initialization, `AdaptiveRecomputeSwapReg` walks every layer and matches submodules listed in `--swap-modules` (default `"input_norm,self_attention,post_attention_norm"`, or `self_attention` under MCore mode), calling `hook_swap_manager_forward` to wrap each module's `forward` inside `torch.autograd.graph.saved_tensors_hooks(self.pack_hook, self.unpack_hook)`.
2. **`pack_hook` filtering and async D2H (`"device" -> "d2h"`)**: When forward ops save tensors, `no_swap_tensor` filters out small tensors (threshold `numel * element_size * 2 < 1024 * 1024`, i.e., under $512\,\text{KiB}$), leaf tensors without `grad_fn` (such as weights), and partial storage slice views so tiny tensors do not bottleneck dispatch or DMA. Surviving activations are wrapped in `SwapTensor`: MindSpeed allocates a matching pinned tensor `torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True, device="cpu")`, records `forward_event = torch.npu.Event()` on the compute stream, and switches to `prefetch_stream` to call `wait_event(forward_event)` and issue a `non_blocking=True` D2H copy (using `storage().copy_()` directly for contiguous storage).
3. **Forward post-hook stream alignment and in-place storage release (`"d2h" -> "host"`)**: MindSpeed registers `register_forward_hook` to trigger `sync_d2h(module_name)`. Once the layer finishes forward, the hook aligns streams on the first tensor via `torch.npu.current_stream().wait_stream(stream)` and immediately executes **`tensor.storage().resize_(0)`**, returning the HBM block to `NPUCachingAllocator` while preserving the `SwapTensor` handle, `storage_size`, and `tensor_cpu` metadata in the autograd graph. Just like the "align then immediately release" pattern in Section 3, this avoids `record_stream`-induced `active_awaiting_free` retention.
4. **Backward lookahead async H2D prefetch (`"host" -> "h2d" -> "device"`)**: Backward hooks invoke `h2d(module_name)`, targeting layers `interval` steps ahead (`swap_tensor.layer_id + interval == cur_layer_id`): the compute stream records `backward_event` and calls `tensor.storage().resize_(self.storage_size)` to reallocate HBM, then `prefetch_stream` waits on `backward_event`, copies `tensor_cpu` back asynchronously, and records `h2d_event`. When backward reaches that layer and enters `unpack_hook`, calling `wait_h2d_finished` on the tail tensor synchronizes the group for computation.

![Four-state SwapTensor lifecycle in Ascend NPU MindSpeed --swap-attention coordinated with per-layer selective recomputation](./assets/ascend-mindspeed-swap-attention-flow.svg)

The minimal state machine below illustrates `SwapTensor`'s four-state transitions on `torch_npu` using `storage().resize_(0)` (for multi-tensor layers, waiting once on the boundary tensors aligns the whole group):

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

Full recomputation slashes activation memory at the direct expense of MFU from redundant forward passes; full swapping runs into host-device link bandwidth limits as soon as per-layer bytes exceed the transfer budget. MindSpeed combines `--swap-attention` with `--recompute-num-layers [int]` (along with `adaptive_recomputing` / `smart_swap` automated search) so each mechanism handles the operators it suits best:

- **Selective recomputation handles lightweight ops and shallow FFNs**: Norms, activations, Dropout, and configured MLP layers have low recomputation cost per byte saved. Recomputing them keeps small scattered tensors from saturating host-device PCIe / HCCS links.
- **Async Swap handles compute-heavy Attention activations**: Paired with fused FlashAttention, async D2H and backward prefetch handle Attention's saved tensors. As long as $t_{\text{swap}} \le t_{\text{layer}}$, this reclaims substantial HBM without adding recomputation FLOPs.

On multi-NPU nodes running Swap, host NUMA topology strongly affects pinned transfer throughput: if a process allocates pinned memory on a remote CPU socket, cross-NUMA traffic causes step-time jitter. MindSpeed documentation recommends coarse-grained CPU affinity binding each training rank to the NUMA cores directly attached to its NPU:

```bash title="bind_npu_numa.sh"
export CPU_AFFINITY_CONF=1,lazy_bind:0
```

### 5.3 Companion Memory Features in the Ascend Ecosystem

Beyond activation-level `--swap-attention`, public `Ascend/MindSpeed` includes three companion mechanisms coordinating host memory or on-device storage (for underlying `NPUCachingAllocator`, `NpuWorkspaceAllocator`, and `PYTORCH_NPU_ALLOC_CONF` mechanics, see [Ascend NPU Memory Hierarchy and Debugging in Practice](/post/ascend-npu-memory-tuning)):

- **Unified pooling and policy search via `SwapManager`**: In `mindspeed/core/memory/adaptive_recomputing/swap_manager.py` and `smart_swap/swap_manager.py`, the manager tracks `device_tensors`, `host_tensors`, and total swapped volume, and `smart_swap` runs a three-phase "Warmup → Policy Search → Stable" loop to search swap schedules automatically while curbing manual tuning and pinned-pool fragmentation.
- **`--swap-optimizer` (chunked distributed optimizer swap)**: In `mindspeed/core/optimizer/swap_optimizer/swap_optimizer.py`, `SwapDistributedOptimizer` pairs with `--use-distributed-optimizer` and `fused_adamw`. During initialization, each FP32 master-weight copy made from BF16 weights is immediately swapped to host memory to prevent startup peaks. During forward and backward, FP32 master weights and AdamW first/second moments ($12\Psi$ bytes total) reside on the host while HBM keeps only logical views. Inside `step()`, parameters are chunked by `--swap-optimizer-times` (default `16`) and pipelined over dedicated `swap_to_device_stream` and `swap_to_host_stream`: H2D load chunk → `npu_apply_fused_adamw_v2` update and BF16 write-back → D2H offload and HBM release, forcing the next chunk's H2D to wait on the previous chunk's D2H to bound peak HBM.
- **`--reuse-fp32-param` (on-HBM parameter copy reuse)**: A zero-transfer alternative mutually exclusive with `--swap-optimizer`. Exploiting IEEE 754's $\text{FP32} = \text{BF16} + \text{Residual}$ split, it stores the upper 16 bits of FP32 directly in the BF16 weight tensor and keeps only a 16-bit residual in HBM, converting losslessly via integer arithmetic around updates. Under a distributed optimizer this saves $2\Psi / \text{DP}$ bytes of static HBM without consuming any host-device bandwidth, at under $1\%$ slowdown in official benchmarks.

## 6. From Training and Colocated RL to Inference: A Cross-Stack View of Offloading

Zooming out from single-layer activation offloading to the broader LLM systems stack, production offloading systems all operate across the same three-tier storage hierarchy: **L1 Device HBM (high bandwidth, low capacity) ↔ L2 Host Pinned DRAM (medium bandwidth, TB-scale capacity) ↔ L3 NVMe SSD / Cross-Node RDMA Memory Pools (cluster-scale capacity)**. What differentiates workloads is **what gets moved, where synchronization boundaries fall, and which bottleneck equation governs throughput**.

![Storage tiers and latency-hiding overview spanning training activation offload, optimizer and colocated RL switching, and tiered inference KV caches](./assets/offload-ecosystem-tiers-and-overlap.svg)

### 6.1 Pre-Training and Fine-Tuning: Optimizer States, Weights, and Fine-Grained Activation Offload

Pre-training and fine-tuning systems split along two main axes by offload target and granularity:

1. **Optimizer state and parameter offloading (DeepSpeed ZeRO-Offload / ZeRO-Infinity and PyTorch FSDP2 `CPUOffloadPolicy`)**
   - **ZeRO-Offload** (`arXiv:2101.06840`) moves mixed-precision FP32 optimizer states and gradients to host DRAM and executes Adam updates on the CPU via SIMD-vectorized `DeepSpeedCPUAdam`, overlapping bucketed gradient D2H with GPU backward. It enables training multi-billion-parameter models on a single GPU; its bottleneck is PCIe bandwidth and CPU compute—at small batch sizes where GPU backward finishes faster than gradient D2H plus CPU Adam, host updates directly stretch step time.
   - **ZeRO-Infinity** (`arXiv:2104.07857`) extends the hierarchy to L3 NVMe SSDs, pairing ZeRO-3 full sharding with an asynchronous NVMe prefetch engine so parameters, gradients, and optimizer states flow across HBM, host DRAM, and NVMe on demand. This breaks past host RAM limits, though it depends heavily on aggregate NVMe bandwidth and large effective batch sizes to hide IO latency.
   - **PyTorch FSDP2 `CPUOffloadPolicy(pin_memory=True)`** (`torch/distributed/fsdp/_fully_shard/_fsdp_api.py`) keeps sharded parameters, gradients, and optimizer states in host pinned memory: each FSDP unit asynchronously copies its parameter shard H2D before All-Gather in forward and backward, frees unsharded weights per `reshard_after_forward`, copies sharded gradients back D2H after backward, and steps the optimizer on CPU. Compared to activation offloading, full static parameter/optimizer offload reclaims more HBM, but per-step PCIe traffic scales directly with parameter count $\Psi$, generally incurring higher throughput loss than selective activation offloading.
2. **Layer-wise and submodule fine-grained activation offloading (Megatron-Core, TransformerEngine, TorchTitan, and MindSpeed)**
   - Megatron-Core (`fine_grained_activation_offload.py`), NVIDIA TransformerEngine (`cpu_offload.py`), TorchTitan Activation Offloading, and Ascend MindSpeed `--swap-attention` take a lighter approach: weights and optimizer states stay in HBM (often sharded by a distributed optimizer), while only long-sequence activations are asynchronously offloaded per layer or submodule to L2 Host Pinned DRAM.
   - Despite targeting CUDA or Ascend NPUs, all four share the same structural DNA: intercept saved tensors via `saved_tensors_hooks`, pipeline transfers over dedicated copy streams with Event fences, and pair with selective recomputation so per-layer transfers obey $t_{\text{transfer}} \le t_{\text{layer}}$ for near-zero compute overhead.

### 6.2 Phase-Boundary Weight and State Offloading in Colocated RL Post-Training

In PPO / GRPO RL systems, mainstream open-source frameworks such as `verl` and `THUDM/slime` widely adopt a **Colocated Hybrid Engine** to maximize cluster utilization: the same pool of GPUs or NPUs time-shares between **Rollout generation** (driven by vLLM or SGLang, requiring model weights and a large KV cache pool) and **Actor / Critic training** (driven by FSDP or Megatron, requiring training weights, gradients, activations, and FP32 optimizer states).

Because both phases cannot fit simultaneously in HBM, coarse-grained offloading and restoration happen at every phase boundary:

- **Exiting training (Trainer Offload)**: After updating the Actor, the trainer offloads optimizer states, gradients, and inactive role weights (e.g., Reference / Critic) to host pinned memory and empties its caching pool to free contiguous HBM for the inference engine.
- **Putting inference to sleep and waking it up (vLLM Sleep Mode and SGLang Memory Saver)**: Destroying and respawning inference workers every iteration wastes tens of seconds on weight loading, JIT compilation, and CUDA Graph capture. Modern engines instead use low-level virtual memory APIs to unmap physical pages while keeping processes, virtual address ranges, and graph metadata intact:
  - **vLLM Sleep Mode (`CuMemAllocator`, or `CaMemAllocator` in `vllm-ascend`)**: In `vllm/device_allocator/cumem.py`, pools are managed by tag (`"weights"` and `"kv_cache"`) via `cuMemUnmap` / `cuMemRelease`. **Level 1** (`sleep(level=1)`) backs up weights to CPU memory and discards the KV cache—suited for resuming the same weights later. **Level 2** (`sleep(level=2)`) discards physical pages for both weights and KV cache, backing up only small non-parameter load-time buffers (such as RoPE scaling tables) on the host—designed specifically for RLHF weight updates so stale weights neither waste host RAM nor contend with the colocated trainer. Wake-up proceeds in stages: `wake_up(tags=["weights"])` remaps weight pages → collective weight sync writes updated weights in place → `wake_up(tags=["kv_cache"])` reallocates the KV pool, preventing old weights, new weights, and KV pools from colliding in HBM.
  - **SGLang Memory Saver (`--enable-memory-saver`)**: Exposes `release_memory_occupation(tags=...)` and `resume_memory_occupation(tags=...)` to release weight and KV allocations after rollout and restore them before receiving updated policy weights via `update_weights_from_tensor`.

> [!IMPORTANT] Colocated RL shifts the metric from per-layer overlap to phase-switch pause
> Layer-wise activation offloading hides each transfer behind an adjacent layer ($t_{\text{transfer}} \le t_{\text{layer}}$). Colocated RL sits at a global phase barrier where compute sits idle during offload and wake-up, so all transfers and page remapping add directly to **phase-switch pause time $T_{\text{switch}} \approx B_{\text{state}} / \text{BW}_{\text{PCIe}} + T_{\text{remap}}$**. Three direct ways to shrink $T_{\text{switch}}$ are: using Sleep Level 2 to skip backing up stale weights, using pre-allocated pinned pools with multi-threaded/async streams to saturate PCIe, and using `cuMem` / CANN virtual memory reclamation to avoid process restarts.

### 6.3 Tiered KV Cache Offloading and Layer-Wise Prefetching in LLM Inference

In long-document analysis, multi-turn chat, and agentic inference, shared prefix KV caches quickly outgrow single-card HBM. Evicting and recomputing those prefixes wastes prefill FLOPs and inflates Time-To-First-Token (TTFT). Modern serving engines extend the KV cache into a three-tier **L1 HBM ↔ L2 Host Pinned DRAM ↔ L3 Distributed Storage / RDMA Memory Pool** hierarchy:

- **SGLang HiCache**: Builds tiered caching (`python/sglang/srt/mem_cache/`) atop RadixAttention (see [SGLang RadixAttention Prefix Caching](/post/sglang-radix-kv-cache)): `pool/` manages hot L1 device prefixes, `pool_host/` holds L2 host pinned mirrors, and `storage/` integrates L3 remote backends like Mooncake Store, 3FS, and NIXL for cross-instance sharing. On an L1 miss / L2 hit, HiCache does not stall for all layers to copy before starting compute—it runs **layer-wise async prefetch** on a dedicated copy stream: while the compute stream runs Attention and FFN for layer $\ell - 1$, the copy stream brings layer $\ell$'s matched KV blocks from host pinned memory into HBM, hiding H2D latency whenever $t_{\text{H2D},\ell} \le t_{\text{fwd},\ell-1}$. Notably, SGLang's `l2_transfer.py` flags a real-world pitfall: bulky KV DMA transfers can queue ahead of tiny forward metadata H2D copies and cause head-of-line blocking, requiring dedicated metadata write kernels or isolated queues.
- **vLLM KV Offloading and LMCache (`arXiv:2510.09665`)**: LMCache decouples the caching layer from serving engines via a standard KV Connector (e.g., vLLM `--kv-offloading-backend lmcache`), asynchronously offloading prefix KV blocks to host pinned memory, local SSDs, or remote shared pools while pipelining compute and IO alongside Prefill-Decode disaggregation to sharply reduce TTFT in multi-turn and long-document workloads.
- **Mooncake (`arXiv:2407.00079`, USENIX FAST 2025 Best Paper)**: Disaggregates Prefill and Decode clusters around a global KV cache pool, pooling underutilized CPU DRAM, SSDs, and RDMA NICs (InfiniBand / RoCE) into a distributed cache tier. Using the Mooncake Transfer Engine, it streams KV blocks via zero-copy RDMA to Prefill and Decode nodes asynchronously and also serves as an L3 backend for SGLang HiCache.

### 6.4 Side-by-Side Comparison of Production Offloading Techniques

| System / Mechanism | Primary Offload Target | Storage Tiers | Synchronization & Latency-Hiding Mechanism | Core Bottleneck & Engineering Criterion |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSpeed ZeRO-Offload / Infinity** | FP32 optimizer states, gradients, sharded parameters | L1 HBM ↔ L2 Host DRAM (Infinity adds L3 NVMe) | Bucketed async D2H + `DeepSpeedCPUAdam` overlapped with backward; async NVMe prefetch | PCIe bandwidth, CPU update speed, and aggregate NVMe bandwidth; small batches expose CPU/IO stalls |
| **PyTorch FSDP2 `CPUOffloadPolicy`** | Sharded parameters, sharded gradients, optimizer states | L1 HBM ↔ L2 Host Pinned DRAM | Per-FSDP-unit H2D before All-Gather in fwd/bwd; CPU optimizer `step()` | Per-step transfer scales linearly with $\Psi$; throughput bounded by round-trip PCIe bandwidth |
| **Megatron-Core / TE / TorchTitan Activation Offload** | Transformer layer or submodule activations | L1 HBM ↔ L2 Host Pinned DRAM | `saved_tensors_hooks` + dedicated D2H/H2D streams + Event fences + $k$-layer prefetch | Requires $t_{\text{D2H}} \le t_{\text{fwd}}$ paired with selective recomputation |
| **Ascend MindSpeed `--swap-attention` / `--swap-optimizer`** | Attention activations / distributed optimizer FP32 states | L1 NPU HBM ↔ L2 Host Pinned DRAM | `saved_tensors_hooks` + `prefetch_stream` + `storage().resize_(0)` release; chunked dual-stream optimizer swap (`swap_optimizer_times`) | PCIe / HCCS bandwidth and cross-NUMA jitter (requires `CPU_AFFINITY_CONF` binding); pair with FlashAttention and recomputation |
| **Colocated RL Offload (`verl` / `slime` + vLLM Sleep / SGLang Memory Saver)** | Trainer optimizer/gradients; inference weight & KV physical pages | L1 HBM ↔ L2 Host Pinned DRAM (Level 2 drops physical pages directly) | Phase barriers + `CuMemAllocator` / `CaMemAllocator` page unmap/remap + staged tag wake-up | Phase-switch pause $T_{\text{switch}} \approx B_{\text{state}} / \text{BW}_{\text{PCIe}} + T_{\text{remap}}$; host RAM peak contention |
| **Tiered Inference KV Offload (SGLang HiCache / LMCache / Mooncake)** | Long-context & multi-turn prefix KV Cache | L1 HBM ↔ L2 Pinned DRAM ↔ L3 RDMA / SSD pool | Background async eviction write-back + layer-wise async H2D / RDMA prefetch on prefix hit | Requires $t_{\text{H2D},\ell} \le t_{\text{fwd},\ell-1}$ without bulky DMA blocking metadata copies; L3 depends on high-bandwidth RDMA |

## 7. Engineering Troubleshooting Checklist and Further Reading

When troubleshooting async transfers or CPU offloading across training, colocated RL, or inference clusters, work through these seven checks:

1. **Verify pinned direct DMA and non-default stream overlap**: Capture 1–2 active steps in a Chrome Trace and confirm `Memcpy HtoD` / `Memcpy DtoH` entries show `(Pinned -> Device)` / `(Device -> Pinned)`, run on a non-default stream separate from compute kernels, and do not show long host `cudaStreamSynchronize` blocks (on Ascend, verify async copy streams and wait times in Ascend Profiler).
2. **Audit D2H paths for `.cpu().pin_memory()` or hot-path pinning**: Search the codebase for `.pin_memory()` and `.cpu()`, replacing high-frequency transfers with pre-allocated pinned pools and `pinned_buf.copy_(device_tensor, non_blocking=True)`.
3. **Monitor host RAM and swap to catch pinned-pool leaks**: Track `Unevictable` / `Mlocked` in `/proc/meminfo` alongside container RSS. If they climb steadily across steps, check for `CUDACachingHostAllocator` power-of-two bucket inflation from dynamic shapes, switch to fixed-size bucketed pools, or empty the host cache at phase boundaries.
4. **Compare `allocated`, `active`, and `reserved` to spot multi-stream retention**: If `active - allocated` stays stubbornly high, check for unthrottled `record_stream()` calls on high-frequency async streams. Switch to CPU-side stashing + immediate release after `wait_event` (or MindSpeed's `wait_stream` + `storage().resize_(0)`), or upgrade to PyTorch 2.8+ to eliminate `ProcessGroupNCCL` `record_stream` retention.
5. **Check the PCIe / HCCS overlap budget with measured bandwidth**: Divide per-layer offloaded bytes $B_{\text{act}}$ by measured link throughput; whenever $t_{\text{D2H}} > t_{\text{fwd}}$, narrow the offload scope, move low-compute-density activations to selective recomputation, and keep only high-FLOP submodules on async offload.
6. **Verify Ascend NPU Swap NUMA binding and mutually exclusive flags**: If enabling `--swap-attention` or `--swap-optimizer` on multi-NPU nodes introduces step-time jitter, set `export CPU_AFFINITY_CONF=1,lazy_bind:0` to eliminate cross-NUMA penalties; also confirm FlashAttention is enabled for `--swap-attention` and that `--swap-optimizer` and `--reuse-fp32-param` are not enabled simultaneously.
7. **Stage colocated RL wake-up and protect inference metadata from head-of-line blocking**: In `verl` / `slime`, prefer Sleep Level 2 so stale weights do not blow up host RAM, and wake inference in order: `weights` → weight sync → `kv_cache`. In L2 KV offload pipelines like SGLang HiCache, verify bulky KV DMA transfers do not block small forward metadata H2D copies.

Related notes on Syscrafts that complement this article:

- For diagnosing Ascend `NPUCachingAllocator`, `NpuWorkspaceAllocator`, `allocated / active / reserved` gaps, and block-level Memory Snapshots, see [Ascend NPU Memory Hierarchy and Debugging in Practice](/post/ascend-npu-memory-tuning).
- For SGLang's L1 radix prefix tree and the indexing layer underneath HiCache, see [SGLang RadixAttention and Prefix Caching](/post/sglang-radix-kv-cache).
- When memory peaks stem from large-vocabulary LM Head logits or Context Parallelism vocab aggregation, eliminate $\mathcal{O}(S \cdot V)$ residency structurally before adding activation offload; see [RL ChunkLoss Design and Implementation](/post/rl-chunkloss-design) and [LogP Memory Optimization Under Context Parallelism and Sequence Packing](/post/verl-cp-packing-logp-memory-opt).
- For working backward from profiler stream timelines to diagnose silent execution bugs in distributed training, see [Root-Cause Debugging and Proof of Grad Norm Growing with DP in Non-PP Megatron](/post/megatron-non-pp-grad-norm-dp-scaling-debug).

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
