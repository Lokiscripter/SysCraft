---
title: "LLM Serving Engine Architecture and TTFT/TPOT Optimization: From nano-vLLM and mini-SGLang to Cluster Scheduling"
subtitle: "Building end-to-end execution intuition from minimalist engines, then attributing mainstream serving optimizations to TTFT, TPOT, and goodput across the Roofline and serving stack"
keywords: ["vLLM", "SGLang", "KV Cache", "Prefill-Decode Disaggregation", "Continuous Batching"]
summary: "Large open-source inference engines span hundreds of thousands of lines, making their core execution loop hard to trace directly. This guide starts with two minimalist engines—nano-vLLM and mini-SGLang—to dissect scheduling, paged KV pools, dual-stream overlap scheduling, and CUDA Graph replay, then maps every mainstream serving optimization across scheduling, memory, compute, and cluster layers onto explicit TTFT, TPOT, and goodput trade-offs."
sourceUpdated: "2026-12-23"
---

Reading upstream vLLM or SGLang directly often obscures the core execution loop beneath multi-backend adapters, distributed control planes, and plugin layers. Narrowing focus first to thousand-line minimalist implementations, then expanding back out to hardware Roofline bounds and cluster topologies, makes it far clearer which latency term each serving optimization actually reduces.

All code structures and scheduling details in this guide are verified against upstream repositories: [`GeeeekExplorer/nano-vllm`](https://github.com/GeeeekExplorer/nano-vllm) (`bb823b3`, 2026-04-26, including the PR #218 chunked-prefill refactor), [`sgl-project/mini-sglang`](https://github.com/sgl-project/mini-sglang) (`9a91cfa`, 2026-05-17), [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`91fbadf`, 2026-12-22), and [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`333e4e1`, 2026-12-22). The article proceeds along three threads:

1. **Minimalist Engine Anatomy**: Contrasting `nano-vLLM`'s synchronous single-loop architecture with `mini-SGLang`'s decoupled multi-process and dual-stream overlap architecture to build a concrete end-to-end mental model.
2. **Hardware Physics of Serving Metrics**: Breaking down TTFT, TPOT (ITL), and goodput through Roofline bounds and latency accounting, explaining why naive co-located prefill and decode inflict severe head-of-line stalls.
3. **Full-Stack Optimization Attribution and Playbooks**: Mapping every mainstream optimization across scheduling/runtime, KV cache/memory, compute/quantization/decoding, and distributed cluster layers with explicit TTFT vs. TPOT attribution, trade-offs, and workload fit.

---

## 1. Serving Architecture Through Minimalist Engines: nano-vLLM vs. mini-SGLang

### 1.1 End-to-End Request Lifecycle Across the Serving Stack

An online generation request passes through six stages from client arrival to stream completion:

1. **API Ingress and Routing**: A gateway or frontend API server accepts an OpenAI-compatible `/v1/chat/completions` request, validates parameters, and routes it to an engine instance.
2. **Tokenization and Queueing**: A tokenizer encodes input text into `input_ids` and enqueues a request object into the scheduler's waiting queue.
3. **Scheduling and Prefix Matching**: At each execution step, the scheduler selects runnable requests under concurrency and token-budget limits, queries prefix cache hit length, and allocates physical KV blocks from the GPU pool.
4. **Prefill Execution and First-Token Sampling**: The execution engine processes all uncached prompt tokens in parallel, writes their K/V states into assigned KV slots, and samples the first output token. Total elapsed time until the client receives this token is **TTFT (Time to First Token)**.
5. **Decode Loop**: The request enters the running queue. Each subsequent step feeds only the single newly generated token forward, reads all historical KV cache entries, appends the new K/V pair, and samples the next token. Average per-token generation time after the first token is **TPOT (Time per Output Token)**, while individual step spacing is tracked as **ITL (Inter-Token Latency)**.
6. **Detokenization, Streaming, and Reclamation**: A detokenizer incrementally decodes token IDs into text chunks streamed via SSE. Upon hitting EOS or `max_tokens`, the engine frees page-table entries and retains prefix KV blocks according to its eviction policy for reuse by future requests.

```mermaid
%% caption: Six-stage end-to-end request dataflow across the LLM serving stack
flowchart TD
    API["1. API Ingress & Router (/v1/chat/completions)"] --> TOK["2. Tokenizer & Waiting Queue"]
    TOK --> SCH["3. Scheduler & Prefix Cache Match"]
    SCH --> PRE["4. Prefill & 1st Token Sampling (TTFT)"]
    PRE --> DEC["5. Decode Autoregressive Loop (TPOT / ITL)"]
    DEC -->|"+1 token / step"| DEC
    DEC -->|"EOS / max_tokens"| DET["6. Detokenizer SSE Stream & KV Reclaim"]
    DET -.->|"Retain prefix KV blocks for future hits"| SCH
```

Whether an engine spans 1,200 lines or 300,000 lines, its architectural evolution revolves around one objective: **decoupling CPU-side tokenization, scheduling, and IPC from GPU matrix math and HBM transfers so accelerators never stall on host work**.

### 1.2 nano-vLLM: The Minimal Synchronous Single-Loop Engine

`GeeeekExplorer/nano-vllm` (`bb823b3`) reproduces vLLM's core data path in compact Python, making it ideal for tracing control and memory flow. The engine centers on four classes—`LLMEngine`, `Scheduler`, `BlockManager`, and `ModelRunner`:

- **`LLMEngine` (Entry Point and Coordinator)**: Owns the main-process tokenizer, `Scheduler`, and rank-0 `ModelRunner`. Under tensor parallelism (TP), `__init__` spawns `TP - 1` worker processes via `multiprocessing("spawn")` and broadcasts rank-0 method calls through `SharedMemory` plus synchronization `Event` objects.
- **`Scheduler` (Dual-Queue Scheduler)**: Maintains `waiting` and `running` `deque` structures bounded by `max_num_seqs` and `max_num_batched_tokens`. Each `step()` schedules prefill from `waiting` first (supporting chunked prefill for the head-of-queue long prompt) and switches to `running` decode only when no prefill work can be admitted.
- **`BlockManager` (Paged Blocks and Chained Prefix Hashing)**: Manages fixed-size physical blocks (`kvcache_block_size`, defaulting to 256 tokens), tracks shared blocks via `ref_count`, and maintains a `hash_to_block_id` map using chained `xxhash.xxh64` digests for automatic prefix reuse.
- **`ModelRunner` (KV Pre-Allocation and Execution)**: Runs `warmup_model()`, `allocate_kv_cache()`, and `capture_cudagraph()` at startup. It carves remaining free VRAM into a single 6-D physical KV pool and captures decode CUDA Graphs across discrete batch sizes `[1, 2, 4, 8, 16, ..., <= 512]` sharing one memory pool.

Each `LLMEngine.step()` executes synchronously: the scheduler assembles a batch, `ModelRunner.call("run", seqs, is_prefill)` runs forward/sampling and pulls token IDs back to host memory synchronously via `.tolist()`, and `Scheduler.postprocess()` updates sequence states and block hashes. This loop is easy to read, but at small decode batch sizes the GPU sits idle while waiting for host D2H synchronization, Python bookkeeping, and next-step preparation.

```mermaid
%% caption: nano-vLLM synchronous single-step execution, TP SharedMemory broadcast, and .tolist() D2H stall sequence
sequenceDiagram
    participant ENG as LLMEngine (Rank 0)
    participant SCH as Scheduler
    participant BM as BlockManager
    participant SHM as SharedMemory + Event
    participant MR as ModelRunner (TP 0..N-1)

    ENG->>SCH: step() -> schedule()
    SCH->>BM: can_allocate() / can_append()
    BM-->>SCH: prefix hash hits + physical block_table
    SCH-->>ENG: return (seqs, is_prefill)
    ENG->>SHM: write(seqs, is_prefill) + Event.set()
    SHM->>MR: wake TP workers (Rank 1..N-1)
    alt is_prefill (Eager path)
        MR->>MR: store_kvcache + FlashAttn + NCCL All-Reduce
    else Decode (bs <= 512 bucketed replay)
        MR->>MR: pad bucket + graph.replay() + NCCL All-Reduce
    end
    MR-->>ENG: sample().tolist() blocking D2H sync
    Note over ENG,MR: Host-bound bubble: GPU idles during D2H sync, Python postprocess, and next schedule
    ENG->>SCH: postprocess(token_ids) update state & full-block hash
```

### 1.3 mini-SGLang: Multi-Process Decoupling and Dual-Stream Overlap Scheduling

`sgl-project/mini-sglang` (`9a91cfa`) keeps the codebase small while adopting the same decoupled multi-process and asynchronous pipeline layout used in mainline SGLang (see `python/minisgl/server/launch.py` and `scheduler/scheduler.py`):

1. **Process Isolation Beyond the Python GIL**: `launch_server` spawns four independent process roles—a FastAPI `API Server`, multiple `Tokenizer` workers, one `Scheduler Worker` per TP rank (owning `Engine`, `TableManager`, `CacheManager`, `PrefillManager`, `DecodeManager`, and `GraphRunner`), and a dedicated `Detokenizer` worker. Control messages and sampled tokens flow asynchronously over ZeroMQ (ZMQ), keeping text processing and JSON serialization off the GPU scheduling path.
2. **Multi-Backend Attention and GPU-Resident Tables**: `Engine` pre-allocates a 32-byte-aligned 2-D GPU `page_table` and `token_pool`, and supports separate prefill and decode attention backends (for example, `fa,fi` on Hopper GPUs—FlashAttention-3 for prefill and FlashInfer for decode—or TensorRT-LLM FMHA on Blackwell).
3. **Zero-Overhead CPU-GPU Overlap Scheduling**: This is `mini-SGLang`'s most consequential engineering upgrade over `nano-vLLM`. The scheduler creates a dedicated metadata preparation stream `self.stream` separate from `self.engine.stream`. At step $t$, the CPU prepares `batch_t` and launches forward plus sampling asynchronously on `engine.stream`, writing `next_tokens_gpu` directly into the GPU-resident `token_pool` while initiating a non-blocking D2H copy with `copy_done_event`. Without waiting for step $t$ to finish, the CPU immediately runs `_process_last_data(last_data)` to synchronize and finalize step $t-1$ (updating host sequences, freeing completed requests, and dispatching tokens to the detokenizer over ZMQ).

```mermaid
%% caption: mini-SGLang ZMQ multi-process decoupling, GPU-resident tables, and split attention backend dataflow
flowchart TD
    subgraph CPU_PROC["Decoupled CPU Processes (Python GIL-Free)"]
        direction LR
        API["FastAPI API Server"] -->|"ZMQ request"| TOK["Tokenizer Workers"]
        DET["Detokenizer Worker"] -->|"SSE text chunks"| API
    end

    subgraph SCHED_PROC["Scheduler Worker (1 per TP Rank)"]
        SCH["PrefillManager / DecodeManager / RadixCache"]
    end

    subgraph GPU_PLANE["GPU-Resident Tables & Split Attention Backends"]
        PT["GPU page_table (32B aligned) + token_pool"]
        FA["Prefill Backend: FlashAttention-3 / TRT-LLM"]
        FI["Decode Backend: FlashInfer / GraphRunner"]
        SAMP["GPU Sampler -> direct write to token_pool"]
        PT --> FA
        PT --> FI
        FA --> SAMP
        FI --> SAMP
    end

    TOK -->|"ZMQ IPC (input_ids)"| SCH
    SCH -->|"self.stream async H2D metadata"| PT
    SAMP -.->|"On-device zero-D2H step chain"| PT
    SAMP -.->|"Async D2H + copy_done_event"| SCH
    SCH -->|"ZMQ sampled token_ids"| DET
```

The distilled scheduling loop from `sgl-project/mini-sglang` (`9a91cfa`, `scheduler/scheduler.py`) illustrates how dual-stream overlap hides CPU scheduling and D2H synchronization latency behind GPU compute:

```python title="minisgl_overlap_loop.py"
def overlap_loop(self, last_data):
    """Overlap batch t GPU forward with batch t-1 CPU postprocess."""
    blocking = not (
        last_data is not None
        or self.prefill_manager.runnable
        or self.decode_manager.runnable
    )
    for msg in self.receive_msg(blocking=blocking):
        self._process_one_msg(msg)

    # 1. Schedule batch t on self.stream (metadata prep, no sync on t-1)
    forward_input = self._schedule_next_batch()
    ongoing_data = None
    if forward_input is not None:
        with self.engine_stream_ctx:
            self.engine.stream.wait_stream(self.stream)
            # Launch GPU forward + async D2H + write next_tokens_gpu to token_pool
            ongoing_data = (forward_input, self._forward(forward_input))

    # 2. While GPU runs batch t, CPU synchronizes & finalizes batch t-1
    self._process_last_data(last_data)
    return ongoing_data
```

Because `next_tokens_gpu` writes directly into `self.token_pool[output_mapping]` on device, launching `batch_{t+1}` does not need to wait for the CPU to inspect step $t$'s sampled tokens. One subtle consequence of one-step overlap is that a request may already have emitted EOS in step $t-1$ while speculatively scheduled into step $t$; `_process_last_data` therefore guards against double-free using `self.finished_reqs` together with `cache_manager.lazy_free_region()`.

![mini-SGLang dual-stream zero-overhead overlap scheduling timeline across steps t-1, t, and t+1 showing CPU thread, self.stream metadata prep, engine.stream forward/sampling, and double-free protection](./assets/minisgl-dual-stream-overlap-timeline.svg)

### 1.4 Minimalist Engines vs. Full-Scale Upstream Frameworks

Placing both minimalist engines' overall architectures alongside upstream vLLM V1 and SGLang clarifies how core abstractions scale into full serving stacks:

![Architectural comparison of nano-vLLM single-loop synchronous engine vs. mini-SGLang decoupled multi-process dual-stream overlap scheduler](./assets/serving-engine-anatomy-nano-vs-mini.svg)

| Dimension | `nano-vLLM` (`bb823b3`) | `mini-SGLang` (`9a91cfa`) | Upstream Engines (vLLM V1 / SGLang Mainline) |
| :--- | :--- | :--- | :--- |
| **Process Model** | Single main process + TP worker subprocesses (SHM) | Decoupled API / Tokenizer / Scheduler(TP) / Detokenizer (ZMQ) | Async frontend + isolated EngineCore / Scheduler + multi-node Router |
| **Execution Sync** | Synchronous `step()`, `.tolist()` stalls host every step | Dual-stream `overlap_loop`, 1-step delayed D2H finalize | Full async scheduling, zero-overhead overlap / multi-step lookahead |
| **Prefix Cache** | Fixed-block chained `xxh64` hash + FIFO lazy eviction | Paged `RadixCache` radix tree (edge splitting + LRU eviction) | vLLM V1 block-hash APC / SGLang `UnifiedRadixCache` + offloaded KV tiers |
| **Prefill Chunking** | Head-of-queue single-seq chunked prefill (no decode mix) | `PrefillManager` splits `ChunkedReq` under `max_extend_tokens` | Full hybrid prefill+decode batches (Sarathi-Serve) or PD disaggregation |
| **Graphs & Kernels** | Decode CUDA Graph (`bs <= 512`) + FlashAttn + Triton store | `GraphRunner` + `dummy_req` padding + FA3 / FlashInfer / TRT-LLM / Fused MoE | Piecewise CUDA Graph + `torch.compile` + FP8/W4A16 fused kernels + FlashMLA |
| **Cluster Parallelism** | Intra-node TP (`1..8`) | Intra-node TP + basic MoE | TP + PP + DP + DP-Attention + large-scale EP (DeepEP) + PD disaggregation |

> [!NOTE]
> vLLM V1 similarly isolates its frontend `AsyncLLM` process from the backend `EngineCore` over ZMQ, unifying prefill and decode scheduling into a single token-allocation abstraction ("how many tokens each request executes in this step") to natively support hybrid batches.

---

## 2. Scheduler State Machine and Paged KV Cache Lifecycle

### 2.1 Prefill-First Scheduling, Chunked Prefill, and Tail Preemption

Every scheduler iteration solves two coupled constraints simultaneously: a **compute/token budget** (`max_num_batched_tokens`) and **KV memory capacity** (available physical blocks). In `nano-vLLM` (`bb823b3`), each request transitions across `Waiting` → `Prefill / Chunked` → `Running (Decode)` → `Finished`, falling back to preemption whenever free blocks run out during decode.

![Request scheduling state machine coupled with paged KV block pool and chained prefix hash reuse](./assets/serving-scheduler-and-paged-kv-lifecycle.svg)

Distilled from `nanovllm/engine/scheduler.py`, the scheduling and preemption logic reads as follows:

```python title="nano_vllm_scheduler.py"
def schedule(self):
    scheduled_seqs, num_batched_tokens = [], 0

    # 1. Prefill-first with head-of-queue chunked prefill
    while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
        seq = self.waiting[0]
        remaining = self.max_num_batched_tokens - num_batched_tokens
        if remaining == 0:
            break
        if not seq.block_table:
            cached_blks = self.block_manager.can_allocate(seq)
            if cached_blks == -1:
                break
            num_tokens = seq.num_tokens - cached_blks * self.block_size
        else:
            num_tokens = seq.num_tokens - seq.num_cached_tokens
        if remaining < num_tokens and scheduled_seqs:
            break  # Only chunk the first sequence in this step
        if not seq.block_table:
            self.block_manager.allocate(seq, cached_blks)
        seq.num_scheduled_tokens = min(num_tokens, remaining)
        num_batched_tokens += seq.num_scheduled_tokens
        if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
        scheduled_seqs.append(seq)

    if scheduled_seqs:
        return scheduled_seqs, True

    # 2. Decode with LIFO tail preemption when KV pool is full
    while self.running and len(scheduled_seqs) < self.max_num_seqs:
        seq = self.running.popleft()
        while not self.block_manager.can_append(seq):
            if self.running:
                self.preempt(self.running.pop())  # Evict youngest running seq
            else:
                self.preempt(seq)
                break
        else:
            seq.num_scheduled_tokens = 1
            self.block_manager.may_append(seq)
            scheduled_seqs.append(seq)
    self.running.extendleft(reversed(scheduled_seqs))
    return scheduled_seqs, False
```

Three engineering nuances stand out in this loop:

- **LIFO tail preemption prevents livelock**: When a decoding request crosses a block boundary (`len(seq) % block_size == 1`) with zero free blocks left, the scheduler evicts the youngest sequence from the tail of `running`, releases its physical blocks, and pushes it back to the front of `waiting` (`waiting.appendleft`). Letting older, near-completion requests finish frees their KV blocks quickly instead of thrashing all requests equally.
- **Recomputation vs. host swapping**: `nano-vLLM` discards evicted KV blocks and recomputes prefill upon resumption. Earlier vLLM releases supported swapping blocks to host RAM, but because PCIe bandwidth has lagged behind GPU compute growth, recomputing short-to-medium contexts is often faster than D2H/H2D swapping; vLLM V1 defaults to recomputation as well.
- **Prefill-first tail jitter**: As long as `waiting` has runnable prompts, prefill monopolizes GPU steps and stalls active decode sequences. This directly motivates hybrid chunked prefill and prefill-decode disaggregation in Section 4.

### 2.2 Logical Block Tables, Physical KV Pools, and Chained Prefix Hashing

Pre-allocating contiguous KV tensors up to `max_model_len` per request wastes most VRAM on ungenerated reservation slack and external fragmentation. PagedAttention (Kwon et al., SOSP 2023) borrows OS virtual memory paging, allocating a single fixed-block physical pool at engine initialization:

$$
\text{KV Pool Shape} = \left[2,\; L,\; N_{\text{blk}},\; B_s,\; \frac{H_{kv}}{\text{TP}},\; d_h\right]
$$

Here $2$ covers Key and Value, $L$ is the layer count, $N_{\text{blk}}$ is total physical blocks, $B_s$ is tokens per block (page size), $H_{kv}$ is KV head count, and $d_h$ is head dimension. Bytes per physical block are:

$$
\text{Bytes}_{\text{blk}} = 2 \cdot L \cdot B_s \cdot \frac{H_{kv}}{\text{TP}} \cdot d_h \cdot b_{\text{elem}}
$$

where $b_{\text{elem}}$ is element byte width (2 bytes for FP16/BF16, 1 byte for FP8/INT8). Each sequence stores only a compact logical-to-physical `seq.block_table`, bounding internal fragmentation to the single partially filled tail block per sequence (under $0.5 B_s$ tokens on average).

Adding **chained hashing** and **lazy eviction** on top of this pool delivers zero-copy automatic prefix caching (APC). In `nano-vLLM` (`bb823b3`, `block_manager.py`):

```python title="nano_vllm_block_manager.py"
def _allocate_block(self) -> int:
    block_id = self.free_block_ids.popleft()
    block = self.blocks[block_id]
    # Evict stale prefix hash only when the physical block is actually reused
    if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
        del self.hash_to_block_id[block.hash]
    block.reset()
    self.used_block_ids.add(block_id)
    return block_id

def allocate(self, seq, num_cached_blocks: int):
    h = -1
    for i in range(num_cached_blocks):
        token_ids = seq.block(i)
        h = self.compute_hash(token_ids, h)
        block_id = self.hash_to_block_id[h]
        block = self.blocks[block_id]
        if block_id in self.used_block_ids:
            block.ref_count += 1          # Active block: share immediately
        else:
            block.ref_count = 1           # Freed block: resurrect from free FIFO
            self.free_block_ids.remove(block_id)
            self.used_block_ids.add(block_id)
        seq.block_table.append(block_id)
    for _ in range(num_cached_blocks, seq.num_blocks):
        seq.block_table.append(self._allocate_block())
    seq.num_cached_tokens = num_cached_blocks * self.block_size
```

Two design details make this work cleanly:

1. **Chained prefix binding**: Block $i$'s digest is $h_i = \operatorname{xxh64}(h_{i-1}, \text{tokens}_i)$, paired with exact `block.token_ids == token_ids` verification on lookup to eliminate collision risk. A block matches only when every preceding block in the prompt also matches.
2. **Lazy eviction on allocation**: When a request completes and `ref_count` drops to zero, `_deallocate_block` appends `block_id` to the tail of `free_block_ids` **without clearing** its hash metadata or GPU KV contents. If a subsequent prompt matches that hash before the block reaches the head of `free_block_ids` and gets overwritten, `allocate` resurrects it directly. For finer variable-length branching and pluggable eviction policies, this pattern generalizes to SGLang's RadixAttention (see [SGLang RadixAttention and Radix KV Cache Mechanics](/post/sglang-radix-kv-cache)).

```mermaid
%% caption: nano-vLLM FIFO lazy prefix eviction/resurrection coupled with LIFO tail preemption under decode OOM
flowchart TD
    subgraph LAZY["FIFO Lazy Eviction & Block Resurrection (BlockManager)"]
        FREE["Request completes / block freed (ref_count = 0)"] --> TAIL["Append to free_block_ids tail (keep hash & KV)"]
        TAIL -->|"New prompt hits hash_to_block_id"| RES["Remove from free_block_ids & resurrect (ref_count = 1)"]
        TAIL -->|"New allocation needs block: popleft()"| EVICT["Delete stale hash entry & block.reset()"]
    end

    subgraph PREEMPT["Decode OOM LIFO Tail Preemption (Scheduler)"]
        OOM["can_append(seq) == False (0 free blocks)"] --> POP["running.pop() evicts youngest tail seq"]
        POP --> REL["Release all physical blocks to free_block_ids"]
        REL --> REQUE["waiting.appendleft(seq) for later recompute"]
        REQUE --> SAFE["Older seqs finish & free KV (no livelock)"]
    end

    REL -.->|"Replenish free blocks for older decode seqs"| TAIL
```

### 2.3 From Single-GPU Execution to CUDA Graph Replay

Once a batch reaches the execution engine, attention layers bridge logical tokens and scattered physical blocks through two index tensors:

- **Write index (`slot_mapping`)**: Maps each computed token at logical position $p$ to a flat physical slot $\text{slot} = \text{block\_table}[\lfloor p / B_s \rfloor] \cdot B_s + (p \bmod B_s)$. Before running attention, a lightweight Triton/CUDA kernel (`store_kvcache_kernel`) scatters newly projected K/V vectors directly into the physical KV pool.
- **Read index (`block_tables` / `page_table`)**: During decode or prefix-cached prefill, the engine passes the padded 2-D `block_tables` and per-sequence `context_lens` to `flash_attn_with_kvcache` or FlashInfer paged kernels, which gather non-contiguous historical K/V tiles directly on chip.
- **CUDA Graph replay against host launch overhead**: At small decode batch sizes $B$, individual GPU kernels take only microseconds, whereas submitting hundreds of small ops across dozens of layers from Python and CUDA Runtime can cost milliseconds per step. Both `nano-vLLM` and `mini-SGLang` pre-allocate static buffers and capture whole-model decode CUDA Graphs across discrete batch buckets (e.g., `1, 2, 4, 8, 16, 32, ...`). At runtime, an actual batch of size $b$ copies into the nearest bucket $\ge b$ (padding unused slots with `-1` in `slot_mapping` or pointing to a `dummy_req` page so real KV blocks remain untouched) and launches the full network in one `graph.replay()` call.

```mermaid
%% caption: Logical-to-physical KV indexing (slot_mapping / block_tables) and bucketed CUDA Graph replay path
flowchart TD
    BATCH["Input Batch (actual size b)"] --> MAP["Build slot_mapping & 2-D block_tables"]
    MAP --> MODE{"Execution Phase"}
    MODE -->|"Prefill / Chunked"| EAGER["Eager forward: store_kvcache_kernel scatter -> FlashAttn"]
    MODE -->|"Decode (b <= 512)"| PAD["Copy to nearest bucket >= b (unused slot=-1 / dummy_req)"]
    PAD --> REPLAY["Single graph.replay() launches full network"]
    REPLAY --> PAGED["On-chip paged gather via block_tables + context_lens"]
```

> [!TIP]
> When capturing multi-bucket CUDA Graphs (as in `nano-vLLM`'s `capture_cudagraph`), capture buckets in **descending batch-size order** while sharing a single `graph_pool`. The largest bucket reserves peak workspace first, allowing every smaller bucket to reuse the same pool without multiplying VRAM overhead.

---

## 3. Hardware Physics of Serving Metrics: TTFT, TPOT, and Goodput

With the engine loop in place, we can anchor serving metrics directly to hardware physics. Most tuning mistakes stem from treating compute-bound and bandwidth-bound regimes interchangeably, or maximizing raw throughput at the expense of interactive tail latency.

### 3.1 Roofline Divergence Between Prefill and Decode

For any GPU operator, **arithmetic intensity** measures floating-point work per byte transferred from HBM:

$$
I = \frac{\text{FLOPs}}{\text{Bytes}} \quad (\text{FLOP/Byte})
$$

The ratio of peak accelerator compute $P_{\text{peak}}$ to HBM bandwidth $\text{BW}_{\text{HBM}}$ defines the hardware **ridge point**:

$$
I_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{HBM}}}
$$

On an H100 SXM (roughly $989\ \text{TFLOP/s}$ dense BF16 compute and $3.35\ \text{TB/s}$ HBM3 bandwidth), $I_{\text{ridge}} \approx 295\ \text{FLOP/Byte}$. Attainable throughput is bounded by $\min(P_{\text{peak}},\; I \cdot \text{BW}_{\text{HBM}})$: operators with $I < I_{\text{ridge}}$ are **memory-bandwidth-bound** (Tensor Cores idle waiting for HBM), whereas operators with $I > I_{\text{ridge}}$ are **compute-bound**.

![Roofline model separating compute-bound Prefill from memory-bandwidth-bound Decode alongside TTFT, TPOT, and E2E latency accounting](./assets/prefill-ttft-vs-decode-tpot-roofline.svg)

Consider a Transformer linear projection $Y = X W$ ($X \in \mathbb{R}^{M \times K}$, $W \in \mathbb{R}^{K \times N}$, weight byte width $b_w$) across the two phases:

**Prefill phase (large-$M$ GEMM, $M = B \cdot L_{\text{in}}$)**: Every weight load from HBM is amortized across all $M$ input tokens. Neglecting smaller activation traffic, arithmetic intensity approximates:

$$
I_{\text{linear}} = \frac{2 M K N}{b_w (K N + M K + M N)} \approx \frac{2 M}{b_w} \quad (M \ll K, N)
$$

Once total tokens per step $M$ reaches a few hundred (for BF16 with $b_w = 2$, $M > I_{\text{ridge}} \approx 300$), linear projections saturate Tensor Cores; long prompts add quadratic $O(L_{\text{in}}^2 d)$ attention FLOPs, cementing prefill as compute-bound.

**Decode phase (small-$M$ GEMV / skinny GEMM, $M = B$)**: Each sequence feeds only one new token per step. At $B = 1$ in BF16, $I_{\text{linear}} \approx 2 \cdot 1 / 2 = 1\ \text{FLOP/Byte}$—more than two orders of magnitude below $I_{\text{ridge}}$. Meanwhile, decode attention must stream all $S$ historical KV entries from HBM, performing roughly $4 d_h$ FLOPs per $2 b_{\text{kv}} d_h$ bytes read per head. **Even as batch size $B$ grows, standard MHA/GQA attention KV arithmetic intensity stays bounded by a small constant (scaled by GQA group size $g$) rather than scaling linearly with $B$.**

> [!IMPORTANT]
> **Bottlenecks shift with workload regime**: Low-batch decode is dominated by model weight HBM reads; as batch size $B$ or context length $S$ grows into tens of thousands of tokens, KV cache traffic (or MoE inter-GPU communication) takes over; once $B$ crosses the ridge point (hundreds of concurrent sequences with GQA/MLA), linear layers themselves cross into compute-bound execution.

### 3.2 TTFT, TPOT, and End-to-End Latency Accounting

Online serving SLAs track four tightly coupled metrics:

**(1) TTFT (Time to First Token)**—total latency from request arrival until the first output token returns:

$$
\text{TTFT} = T_{\text{queue}} + T_{\text{tok}} + T_{\text{prefill}}(L_{\text{in}} - L_{\text{hit}}) + T_{\text{sched}}
$$

where $L_{\text{hit}}$ is the prefix cache hit length. Under light traffic, uncached prefill compute dominates TTFT; under heavy traffic, queueing delay $T_{\text{queue}}$ frequently exceeds compute time.

**(2) TPOT (Time per Output Token) and ITL (Inter-Token Latency)**:

$$
\text{TPOT} \approx \frac{\text{Bytes}(W_{\text{active}}) + B \cdot \text{Bytes}(\text{KV}_{\text{read}})}{\text{BW}_{\text{HBM, eff}}} + T_{\text{comm}} + T_{\text{host}}
$$

Here $W_{\text{active}}$ denotes active parameters loaded in the step (for MoE models, the union of routed experts activated by the batch rather than total parameters), $T_{\text{comm}}$ is TP/EP collective latency, and $T_{\text{host}}$ is host scheduling plus kernel launch overhead. Average TPOT hides spikes, whereas perceived streaming smoothness hinges on **P99 ITL**.

**(3) End-to-End Latency (E2E)**: Generating $L_{\text{out}}$ output tokens takes:

$$
T_{\text{E2E}} = \text{TTFT} + (L_{\text{out}} - 1) \cdot \text{TPOT}
$$

A critical operational distinction is that **TPOT does not equal end-to-end user experience**: short-output workloads like classification, routing, or structured extraction ($L_{\text{out}} \approx 5\text{–}30$) are TTFT-dominated, whereas long chain-of-thought reasoning or code generation ($L_{\text{out}} > 1000$) are TPOT-dominated. Always profile input/output length distributions before tuning.

**(4) System Throughput and Goodput**: Raw throughput is measured in output tokens/s (TPS) or QPS, with hardware cost per token scaling as $\text{Cost/token} \propto \frac{N_{\text{GPU}} \cdot C_{\text{GPU/h}}}{\text{TPS}_{\text{out}} \cdot 3600}$. Yet throughput without latency bounds is misleading: pushing batch sizes to VRAM limits lifts aggregate TPS while blowing past TPOT SLOs. DistServe (Zhong et al., OSDI 2024) defines **goodput** as the maximum request rate or token throughput achieved while satisfying **both TTFT and TPOT SLOs**—the primary metric for capacity planning.

The compact analytical estimator below lets engineers bound whether a target decode workload is HBM-limited, compute-limited, or host-limited before running benchmarks:

```python title="serving_roofline_accounting.py"
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    num_layers: int
    hidden_size: int
    num_kv_heads: int
    head_dim: int
    active_params_b: float  # Active parameters in billions (Dense = total)


def estimate_decode_step_ms(
    spec: ModelSpec,
    batch_size: int,
    ctx_len: int,
    weight_bytes: float = 2.0,
    kv_bytes: float = 2.0,
    hbm_bw_tb_s: float = 3.35,
    peak_tflops: float = 989.0,
    host_overhead_ms: float = 0.5,
) -> dict[str, float]:
    """First-order Roofline estimate for one batched Decode step."""
    w_bytes = spec.active_params_b * 1e9 * weight_bytes
    kv_per_tok = 2 * spec.num_layers * spec.num_kv_heads * spec.head_dim * kv_bytes
    total_kv_bytes = batch_size * ctx_len * kv_per_tok
    total_bytes = w_bytes + total_kv_bytes

    # Linear FLOPs ~ 2 * active_params * B; attention FLOPs ~ 4 * L * d * S * B
    linear_flops = 2.0 * spec.active_params_b * 1e9 * batch_size
    attn_flops = 4.0 * spec.num_layers * spec.hidden_size * ctx_len * batch_size
    total_flops = linear_flops + attn_flops

    mem_ms = (total_bytes / (hbm_bw_tb_s * 1e12)) * 1e3
    comp_ms = (total_flops / (peak_tflops * 1e12)) * 1e3
    tpot_ms = max(mem_ms, comp_ms) + host_overhead_ms
    return {
        "mem_bound_ms": round(mem_ms, 2),
        "compute_bound_ms": round(comp_ms, 2),
        "est_tpot_ms": round(tpot_ms, 2),
        "arithmetic_intensity": round(total_flops / total_bytes, 1),
        "ridge_point": round((peak_tflops * 1e12) / (hbm_bw_tb_s * 1e12), 1),
    }
```

### 3.3 Why Naive Co-Scheduling Degrades Both TTFT and TPOT

When a single GPU pool co-schedules prefill and decode naively, hardware mismatch directly triggers tail-latency spikes:

1. **Prefill-to-Decode head-of-line stalls**: Active decode requests stepping smoothly at 15–30 ms per token suddenly freeze when an incoming 8K or 32K prompt takes over under prefill-first scheduling. Monolithic prefill occupies the GPU for hundreds of milliseconds to seconds, causing sharp P99 ITL stalls across every in-flight stream.
2. **Decode-to-Prefill queueing and parallelism mismatch**: Prioritizing decode or inflating decode concurrency queues incoming prompts and degrades TTFT. More fundamentally, the two phases prefer different topologies: prefill saturates compute at moderate TP (where extra TP adds avoidable All-Reduce overhead), whereas decode favors high aggregate HBM bandwidth, large KV capacity, and—for large MoE models—wide EP and large batches. Co-location forces both phases onto one compromise configuration.

---

## 4. Mainstream Serving Optimizations Mapped to Layers, TTFT, and TPOT

To keep optimization choices disciplined, we organize mainstream techniques across four layers—**Scheduling & Runtime**, **KV Cache & Memory**, **Compute, Quantization & Decoding**, and **Distributed Cluster Architecture**—and state for every method its **architectural layer, primary TTFT/TPOT/goodput impact, trade-offs, and best-fit workloads**.

### 4.1 Scheduling and Runtime Layer: Continuous Batching, Chunked Prefill, and Overlap

Techniques at this layer leave model math and precision untouched, targeting GPU idle bubbles and cross-phase interference.

![Execution timeline comparing naive co-located prefill stalls, Sarathi-Serve chunked prefill hybrid batches, and prefill-decode disaggregation](./assets/chunked-prefill-vs-pd-disaggregation-timeline.svg)

#### 1. Continuous Batching (Iteration-Level Scheduling)

- **Serving layer**: Core scheduler loop (Orca, Yu et al., OSDI 2022).
- **Mechanism**: Replaces static request-level batching (waiting for the longest sequence in a batch to finish) with **iteration-level scheduling**. As soon as any request emits EOS, it exits and frees its KV blocks, allowing a waiting request to enter on the very next step.
- **Metric attribution**: Eliminates padding and completion bubbles, dramatically raising **goodput / throughput** and reducing high-load **queueing TTFT**. It does not directly shorten single-request physical **TPOT** (higher concurrency slightly increases per-step latency).
- **Best-fit scenarios**: Virtually all online and offline serving workloads—especially where output lengths vary widely. Default baseline in vLLM, SGLang, and TensorRT-LLM.

#### 2. Chunked Prefill (Stall-Free Hybrid Batching)

- **Serving layer**: Scheduler token-budget allocator and hybrid attention forward path (Sarathi-Serve, Agrawal et al., OSDI 2024).
- **Mechanism**: Enforces a per-step token budget $B_{\text{tok}}$ (e.g., 2048 or 4096). The scheduler admits all active decode requests first (1 token each), then slices waiting long prompts into chunks to fill the remaining budget in the same forward pass. Decode piggybacks on prefill GEMM weight loads while step latency stays bounded.
- **Metric attribution**: Sharply cuts **decode P99 ITL / TPOT jitter**, lowers peak activation memory on long prompts, and lifts steady-state goodput. **Explicit TTFT-vs.-TPOT trade-off**: splitting a prompt into $K$ chunks extends its completion across $K$ steps and causes chunk $k$ to re-read prior chunks' KV cache from HBM ($O(K^2)$ cumulative KV reads across chunks). Over-fragmenting chunks (e.g., `< 256` tokens) noticeably hurts long-prompt **TTFT** and bandwidth efficiency.
- **Best-fit scenarios**: Single-node or small-cluster co-located deployments serving mixed short/long prompts with strict interactive TPOT P99 targets.

#### 3. Zero-Overhead Overlap Scheduling and CUDA Graph

- **Serving layer**: Scheduler main loop and `ModelRunner` / `GraphRunner` (SGLang v0.4, `mini-SGLang`, NanoFlow, Zhu et al., arXiv:2408.12757).
- **Mechanism**: CUDA Graph collapses hundreds of small decode kernel launches into a single replay call; overlap scheduling uses dual CUDA streams and 1-step-delayed host postprocessing to hide Python scheduling, page-table updates, D2H sync, and ZMQ IPC behind GPU execution.
- **Metric attribution**: Directly trims $T_{\text{host}}$, delivering immediate gains on **small-to-medium batch decode TPOT** and low-concurrency throughput (the smaller or faster the model, the larger the host overhead fraction). Minimal impact on compute-heavy long-prompt **TTFT**. Trade-offs include static workspace VRAM for graph buckets and engineering complexity around dynamic shapes.
- **Best-fit scenarios**: Small-to-mid-size models (7B–32B), low-active-parameter MoE models, and latency-sensitive interactive serving.

### 4.2 KV Cache and Memory Layer: PagedAttention, Prefix Caching, and Compression

Under standard MHA/GQA, total KV cache footprint for batch $B$ and sequence length $S = L_{\text{in}} + L_{\text{out}}$ is:

$$
M_{\text{KV}} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot B \cdot S \cdot b_{\text{kv}}
$$

Memory-layer optimizations attack this equation from three angles: eliminating fragmentation, skipping redundant computation, and shrinking bytes per token.

#### 1. PagedAttention / Block Pool

- **Serving layer**: `BlockManager` / `KVCachePool` and paged attention kernels (vLLM, Kwon et al., SOSP 2023).
- **Mechanism**: Allocates fixed-size physical KV blocks on demand through logical-to-physical block tables instead of contiguous max-length reservations.
- **Metric attribution**: Eliminates reservation waste and external fragmentation, unlocking much larger **effective concurrency $B$**, fewer preemptions, and substantially higher **goodput**. Bare single-request TTFT and TPOT remain roughly neutral (tiny indirect-indexing kernel overhead is outweighed by concurrency gains).
- **Best-fit scenarios**: Mandatory foundation for all concurrent variable-length LLM serving.

#### 2. Prefix Caching / RadixAttention

- **Serving layer**: Block-hash APC (`BlockManager` in vLLM) or radix tree (`RadixCache` in SGLang, Zheng et al., NeurIPS 2024).
- **Mechanism**: Retains computed KV blocks across completed requests and matches incoming prompts against the longest cached prefix, running prefill only on the uncached suffix (see [SGLang RadixAttention and Radix KV Cache Mechanics](/post/sglang-radix-kv-cache)).
- **Metric attribution**: **Directly slashes TTFT**—at 80%–95% prefix hit rates, prefill compute drops by an order of magnitude—and frees compute capacity for higher cluster throughput. No direct speedup on per-step decode **TPOT** (decode still reads full historical KV). **Caveat**: multi-replica deployments lose prefix hit rates under random load balancing and require cache-aware routing (e.g., SGLang Router) or shared external KV tiers.
- **Best-fit scenarios**: Multi-turn chat, long shared system prompts, fixed-corpus RAG, few-shot templates, agentic tool-use loops, and grouped RL rollouts.

#### 3. Architectural and Precision KV Compression (GQA / MLA and FP8 / INT8 KV Cache)

- **Serving layer**: Attention architecture and KV store/load kernels.
- **Mechanism**:
  - **Architectural**: Progressing from MHA to GQA and to DeepSeek-V2/V3's **MLA (Multi-Head Latent Attention)**, which compresses all heads' K/V into a single low-rank latent vector paired with decoupled RoPE and inference-time weight absorption, shrinking per-token KV by over an order of magnitude (see [DeepSeek MLA Inference Mechanics](/post/deepseek-mla-kv-compression-weight-absorption)).
  - **Precision**: Quantizing stored KV entries from FP16/BF16 down to FP8 (E4M3) or INT8 with per-tensor/per-head scales and dequantizing on the fly inside attention kernels.
- **Metric attribution**: Halving $b_{\text{kv}}$ (or reducing it by >10× via MLA) yields a double win: it cuts HBM KV read traffic during long-context decode (**directly lowering long-context TPOT**) and multiplies maximum concurrent batch capacity (**raising goodput**). Minimal effect on short-prompt **TTFT**; FP8/INT8 KV requires validating long-context retrieval (needle-in-a-haystack) and reasoning accuracy.
- **Best-fit scenarios**: 32K–128K+ long-context services and memory-capacity-bound high-concurrency clusters.

### 4.3 Compute, Quantization, and Decoding Layer: W4A16/W8A8, Fused Kernels, and Speculative Decoding

This layer directly alters kernel efficiency, numerical bit-width, or autoregressive step count.

#### 1. Weight-Only Quantization (W4A16: AWQ / GPTQ) vs. Weight+Activation Quantization (W8A8: FP8 / INT8)

Quantization gains follow Roofline physics strictly—weight-only and weight-plus-activation formats accelerate different bottlenecks:

- **W4A16 (AWQ, Lin et al., MLSys 2024; GPTQ)**: Stores weights in INT4 in HBM and dequantizes on the fly into FP16/BF16 in registers/SRAM before GEMM. It does **not** raise Tensor Core peak TFLOP/s; instead, it cuts HBM weight-read bytes by 4×. Consequently, it **directly slashes low-to-medium batch decode TPOT** and lowers GPU count, whereas on compute-bound prefill or huge batches, dequantization overhead can leave **TTFT** flat or slightly slower than native FP16.
- **W8A8 (SmoothQuant, Xiao et al., ICML 2023; native Hopper/Blackwell FP8 GEMM)**: Feeds 8-bit weights and activations into low-precision Tensor Cores (roughly 2× BF16 peak TFLOP/s on H100) while halving weight traffic. It **accelerates compute-bound prefill (lower TTFT), high-batch goodput, and small-batch decode (roughly 2× weight-bandwidth gain on TPOT)**. The trade-off is sensitivity to activation outliers, requiring smoothing calibration (SmoothQuant) or fine-grained block scaling (such as DeepSeek-V3's 1×128 / 128×128 FP8 block quantization).
- **Best-fit scenarios**: Choose **W4A16** for VRAM-constrained single-GPU or low-concurrency low-latency serving; choose **FP8 W8A8** for Hopper/Blackwell data-center deployments needing both fast TTFT and high throughput.

#### 2. FlashAttention, FlashDecoding, and Operator Fusion (Fused MoE / RMSNorm+RoPE)

- **Serving layer**: CUDA / Triton attention and FFN kernels.
- **Mechanism**: FlashAttention tiles Q/K/V in on-chip SRAM with Online Softmax to avoid materializing $O(L^2)$ attention matrices in HBM (see [Online Softmax, FlashAttention Tiling, and All-Masked NaN Debugging](/post/online-softmax-flashattention-tiling-and-mask-nan)). Because decode has $L_q = 1$ and under-utilizes SMs at small batch sizes, **FlashDecoding / Split-KV** parallelizes reductions across the KV sequence dimension to saturate HBM bandwidth. Fused RMSNorm+Residual, Fused RoPE+StoreKV, and Fused MoE merge memory-bound elementwise ops to avoid intermediate HBM round-trips and extra kernel launches.
- **Metric attribution**: FlashAttention-2/3 primarily accelerates long-prompt **TTFT** and reduces peak memory; FlashDecoding directly cuts small-batch long-context **TPOT**; operator fusion cuts both HBM traffic and host launch cost, helping **TPOT** most noticeably.
- **Best-fit scenarios**: Universal default; Split-KV and kernel fusion matter most for long-context, low-batch decode.

#### 3. Speculative Decoding, MTP, and Block Diffusion

- **Serving layer**: Decode drafting and batched verification loop (Leviathan et al., ICML 2023; DeepSeek-V3 MTP; DFlash / DSpark).
- **Mechanism**: Exploits idle Tensor Core capacity during low-batch decode by drafting $K$ candidate tokens via a lightweight draft model or native Multi-Token Prediction (MTP) heads, then verifying all $K+1$ positions in **one target-model forward pass** with lossless rejection sampling (see [From DeepSeek MTP to DSpark: Chained Autoregressive vs. Block Diffusion Speculative Decoding](/post/dspark-block-diffusion-vs-mtp-speculative-decoding)).
- **Metric attribution**: Turns memory-bound 1-token GEMV into $(K+1)$-token skinny GEMM, advancing $\mathbb{E}[\tau] > 1$ tokens per weight load and **directly slashing low-to-medium batch decode TPOT** (commonly 1.5×–3×). No direct effect on **TTFT**. **Explicit caveat**: once concurrency $B$ already saturates compute near or above the ridge point, verifying $(K+1) B$ tokens inflates step latency and reduces aggregate **goodput**; low acceptance rates on high-entropy tasks can also erase gains.
- **Best-fit scenarios**: Interactive code completion, low-concurrency long-reasoning tasks, and strict TPOT SLO endpoints.

### 4.4 Distributed and Cluster Layer: TP, DP-Attention, EP, and PD Disaggregation

When model weights exceed single-GPU VRAM or single-replica capacity and SLO isolation fall short, optimization scales to multi-GPU and cluster topologies.

![Distributed LLM serving cluster topology separating compute-bound Prefill pool, high-speed RDMA layer-wise KV transfer plane, and bandwidth-bound Decode pool running MLA DP-Attention, wide EP MoE, and online EPLB](./assets/serving-cluster-pd-dp-attn-wide-ep-topology.svg)

#### 1. Tensor Parallelism (TP) and Context Parallelism (CP)

- **Serving layer**: Row/column weight sharding and intra-layer collectives (NVLink All-Reduce).
- **Mechanism**: TP partitions weights and attention heads evenly across GPUs, cutting per-GPU weight reads and KV footprint by $1/\text{TP}$ at the cost of two All-Reduce calls per Transformer layer. For ultra-long prefill where KV head count limits TP or activations overflow VRAM, context parallelism (CP, e.g., Ring or Ulysses) partitions along the sequence dimension.
- **Metric attribution**: TP **reduces both TTFT and TPOT** (combining compute for prefill and HBM bandwidth for decode). Because per-layer All-Reduce latency grows with rank count and degrades sharply over inter-node fabrics, deployments generally cap TP **within a single NVLink node (TP ≤ 8)**.
- **Best-fit scenarios**: Models exceeding single-GPU memory and interactive endpoints requiring both low TTFT and low TPOT.

#### 2. Data Parallelism (DP), DP-Attention (for MLA), and Expert Parallelism (EP for MoE)

- **Serving layer**: Multi-replica routing (SGLang Router / vLLM DP) and asymmetric attention/FFN sharding (see [MoE TP-Extend-EP Parallel Design](/post/moe-tp-extend-ep-parallel-design)).
- **Mechanism**:
  - **Standard DP**: Independent model replicas serve separate requests with zero inter-replica collective sync, scaling throughput linearly.
  - **DP-Attention (tailored for MLA)**: DeepSeek-V2/V3's MLA caches one shared latent vector per token; applying TP to MLA duplicates the entire latent KV cache on every TP rank. Both SGLang and vLLM instead run Attention in DP mode (each rank handles an independent sub-batch without KV duplication) and switch to TP or EP for FFN/MoE layers.
  - **Expert Parallelism (EP)**: Large sparse MoE models place disjoint subsets of experts on different GPUs and exchange tokens via `All-to-All Dispatch / Combine` (e.g., low-latency DeepEP kernels), avoiding the tiny per-expert GEMMs and redundant communication of pure TP.
- **Metric attribution**: Primarily drives **system goodput and cost efficiency at scale**. Eliminating duplicated MLA KV multiplies decode concurrency; wide EP (with sufficient batch size and two-batch communication overlap) maintains efficient **TPOT** on massive MoE models, though inter-node All-to-All can hurt single-request **TPOT** at very low batch sizes and hot experts require online load balancing (EPLB).
- **Best-fit scenarios**: High-concurrency online clusters and large sparse MoE deployments (DeepSeek-V3/R1, Qwen-MoE).

#### 3. Prefill-Decode Disaggregation (PD Disaggregation)

- **Serving layer**: Cluster-level role separation, global router, and high-speed KV transfer plane (DistServe, Zhong et al., OSDI 2024; Splitwise, Patel et al., ISCA 2024; vLLM / SGLang Disaggregated Serving).
- **Mechanism**: Physically separates GPUs into a **Prefill pool** and a **Decode pool**. Prefill instances run compute-optimal topologies to process prompts and sample the first token, transfer the resulting KV cache asynchronously over RDMA / InfiniBand / NVLink (via transfer engines like Mooncake or NIXL), and hand off requests to bandwidth- and capacity-optimized Decode instances (e.g., DP-Attention + wide EP).
- **Metric attribution**: **Eliminates prefill-to-decode interference by physical isolation**, allowing independent parallelism, batch sizing, and even heterogeneous hardware for **TTFT** and **TPOT**, significantly improving **goodput** under tight joint SLOs.
- **Prerequisites and hidden costs**: Disaggregation is not universally superior; production adoption must clear three engineering gates:
  1. **KV transfer bandwidth budget**: Transfer time $T_{\text{xfer}} = \text{Bytes}(\text{KV}) / \text{BW}_{\text{net}}$ adds directly to TTFT. Without fast RDMA/NVLink interconnects (or compact MLA/FP8 KV caches), transfer latency can outweigh isolation gains; layer-wise pipelined KV transfer is commonly used to hide this cost.
  2. **P/D ratio drift**: Real workloads shift their input-to-output length ratio ($L_{\text{in}} / L_{\text{out}}$) throughout the day. Static P/D node splits leave one pool queueing while the other sits idle, requiring elastic scaling or dynamic role switching.
  3. **Prefix routing redesign**: Single-instance RadixCache binds prefix state to one worker. Disaggregating P and D requires global prefix-aware routing to pin shared prefixes onto matching Prefill nodes—or backing Prefill nodes with a shared distributed KV cache tier—otherwise prefix hit rates collapse.
- **Best-fit scenarios**: Mid-to-large clusters with RDMA/high-speed fabrics, long or bursty prompt lengths, and strict joint TTFT + TPOT P99 SLOs.

---

## 5. Master Comparison Table and Scenario-Driven Tuning Playbooks

### 5.1 Full-Stack Optimization Reference Matrix

The visual map and table below consolidate all 12 optimization groups across the four serving layers so engineers can trace exact metric targets and caveats at a glance.

![Full-stack LLM serving optimization map plotting serving layers against TTFT, TPOT, and goodput impact](./assets/serving-optimization-ttft-tpot-map.svg)

| Technique | Serving Layer | Primary Target | Secondary / Trade-Off | Core Mechanism | Best-Fit Scenarios |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Continuous Batching** | Scheduling / Runtime | Goodput ↑↑ | Queue TTFT ↓; step TPOT slightly ↑ | Iteration-level slot refill eliminates static bubbles | Default baseline for all workloads |
| **Chunked Prefill** | Scheduling / Runtime | Decode P99 TPOT ↓↓ | Long-prompt TTFT slightly ↑ (repeated KV reads) | Token-budget hybrid prefill + decode batches | Co-located small clusters with mixed prompt lengths |
| **Overlap + CUDA Graph** | Scheduling / Runtime | Low-batch TPOT ↓↓ | Static graph VRAM; dynamic shape constraints | Dual-stream async CPU/D2H + whole-graph replay | Small/mid models, high-rate low-batch decode |
| **PagedAttention** | KV Cache / Memory | Goodput ↑↑ | Tiny indirect-index cost; bare latency neutral | Fixed-size paged KV blocks remove fragmentation | Universal concurrent variable-length serving |
| **Prefix / Radix Cache** | KV Cache / Memory | **TTFT ↓↓** | Needs cache-aware routing; decode TPOT neutral | Chained block hash or radix tree reuses prompt KV | Multi-turn chat, system prompts, RAG, agent loops |
| **GQA / MLA + FP8 KV** | KV Cache / Memory | Long-ctx TPOT ↓↓, Goodput ↑↑ | Validate long-context recall accuracy | Shrinks per-token KV bytes and HBM read traffic | 32K–128K+ long context, VRAM-bound clusters |
| **W4A16 (AWQ / GPTQ)** | Compute / Decode | Low/mid-batch **TPOT ↓↓** | Compute-bound prefill dequant can slow TTFT | Cuts HBM weight reads by 4× to relieve bandwidth | Single-GPU / low-concurrency low-latency serving |
| **W8A8 (FP8 / INT8)** | Compute / Decode | **TTFT ↓↓**, Goodput ↑↑ | Outlier sensitivity (needs smoothing/block scale) | 2× low-precision Tensor Cores + 2× smaller weights | Hopper/Blackwell data-center high throughput |
| **FlashAttn / FlashDec** | Compute / Decode | TTFT ↓↓, long-ctx TPOT ↓ | Hardware-specific kernel support | SRAM tiling removes $O(L^2)$ HBM writes + Split-KV | Universal baseline; critical for long-ctx decode |
| **Speculative / MTP** | Compute / Decode | Low/mid-batch **TPOT ↓↓** | Hurts goodput at compute-bound high batch; hit-rate bound | Verifies $K+1$ draft tokens in one forward pass | Low-concurrency coding, strict TPOT, reasoning |
| **TP (Intra-Node NVLink)** | Cluster / Parallel | **TTFT ↓** + **TPOT ↓** | 2 All-Reduce ops per layer; keep intra-node | Shards weights & KV to pool compute and HBM BW | Large models exceeding 1 GPU; low-latency requests |
| **DP / DP-Attn / EP** | Cluster / Parallel | **Goodput ↑↑** | Inter-node EP latency hurts tiny batch; needs EPLB | Zero KV duplication (MLA) + sparse expert scaling | Large high-concurrency clusters and massive MoE |
| **PD Disaggregation** | Cluster / Parallel | **Joint TTFT & TPOT ↑↑** | Needs fast KV RDMA, elastic P/D ratio & routing | Isolates compute-heavy P and bandwidth-heavy D pools | Large RDMA clusters with tight joint P99 SLOs |

### 5.2 Tuning Playbooks for Four Representative Workloads

Production deployments combine techniques in bottleneck order rather than toggling every knob at once. Four starting playbooks cover most real workloads:

1. **Agentic Multi-Step Loops and Long-Prefix Multi-Turn Chat (high prefix overlap, long input, short-to-medium output)**:
   - **Primary bottleneck**: Repeated system prompts and tool-call histories inflate prefill compute and TTFT.
   - **Recommended stack**: `Prefix Cache / RadixAttention` + `Cache-Aware Router` (sticky session hashing) + `Chunked Prefill` (protects co-located decode P99) + `FP8 W8A8` (accelerates uncached suffixes). At larger scale with RDMA, evolve to `PD Disaggregation` backed by a distributed KV cache tier.
2. **Interactive Code Completion and Real-Time Assistants (strict TPOT SLO, low-to-medium concurrency)**:
   - **Primary bottleneck**: Small-batch decode bound by HBM weight bandwidth and host launch overhead.
   - **Recommended stack**: Intra-node `TP` (pooled HBM bandwidth) + `CUDA Graph` + `Overlap Scheduling` + `W4A16` (or Hopper `FP8`) + `MTP / Speculative Decoding` (code generation typically yields higher draft acceptance rates than open-ended chat).
3. **Offline Batch Evaluation and Synthetic Data Generation (high concurrency, relaxed TTFT, cost-sensitive)**:
   - **Primary bottleneck**: Minimizing hardware cost per generated token.
   - **Recommended stack**: Disable or carefully gate speculative decoding (high batches already saturate compute); maximize `PagedAttention` + `Continuous Batching` concurrency; enable `FP8 W8A8 + FP8 KV` to expand effective batch size; prefer pure `DP` (dense models) or `DP-Attention + wide EP` (large MoE) over oversized TP to minimize All-Reduce overhead.
4. **Large-Scale Sparse MoE Reasoning Models (hundreds of billions of total parameters, small active count, $L_{\text{out}} > 2000$)**:
   - **Primary bottleneck**: Fitting total expert weights in VRAM, long-output KV growth, and inter-node All-to-All communication plus expert load skew.
   - **Recommended stack**: `PD Disaggregation`—moderate TP/EP on the Prefill pool to bound TTFT, paired with `DP-Attention (MLA) + wide EP` (low-latency All-to-All + two-batch overlap) + online `EPLB` on the Decode pool, layering native `MTP` at moderate concurrency to cut long-reasoning TPOT.

### 5.3 Five Hidden Bottlenecks to Audit in Online Profiling

Even with sound Roofline math and configuration choices, production benchmarks frequently exhibit fast individual kernels alongside flat end-to-end throughput. When inspecting full-step traces in PyTorch Profiler or Nsight Systems, check five hidden overheads first:

1. **Host-bound scheduling gaps**: Regular microsecond-to-millisecond idle gaps on the GPU timeline while the main CPU thread pegs at 100%. Typically caused by disabled CUDA Graphs, disabled overlap scheduling, or stray `.item()` / `.tolist()` calls forcing host-device synchronization.
2. **Collective communication stragglers**: All-Reduce or All-to-All durations far above theoretical fabric bandwidth because one slow rank stalls the group—commonly triggered by MoE expert skew, uneven DP rank batch sizes, or background host noise/thermal throttling.
3. **Unoverlapped compute-communication bubbles**: Under EP or TP, communication and compute execute serially on the critical path without two-batch overlap or fused communication-compute kernels.
4. **Implicit synchronous H2D / D2H copies**: Building per-step `positions`, `slot_mapping`, or `block_tables` without `pin_memory=True` and `non_blocking=True`, stalling the default CUDA stream on pageable transfers.
5. **Multi-stream resource contention**: Spawning extra concurrent CUDA streams that compete for the same saturated SMs, HBM channels, or DMA engines, lengthening rather than shortening the critical path.

Keep diagnosis disciplined: **pin down the failing metric first (TTFT, P99 ITL, or goodput), partition full-step wall time across compute, memory, communication, and host scheduling, apply targeted changes, and re-measure the full throughput-latency Pareto curve** rather than extrapolating from one-line rules of thumb.

---

## References

1. GeeeekExplorer. **[nano-vllm: A Lightweight vLLM Implementation Built from Scratch](https://github.com/GeeeekExplorer/nano-vllm)**. GitHub (`bb823b3`, 2026-04-26). — Primary upstream source verified for Sections 1 and 2 covering the single-loop scheduler, chunked prefill, chained-hash `BlockManager`, and CUDA Graph capture.
2. SGLang Team. **[mini-sglang: A Minimalist Implementation of SGLang](https://github.com/sgl-project/mini-sglang)**. GitHub (`9a91cfa`, 2026-05-17). — Primary upstream source verified for Section 1 covering decoupled multi-process API/Tokenizer/Scheduler/Detokenizer workers and dual-stream `overlap_loop`.
3. Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. **[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)**. USENIX OSDI, 2022. — Foundational paper introducing iteration-level scheduling (continuous batching) and selective batching.
4. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**. ACM SOSP / arXiv:2309.06180, 2023. — Original paper introducing vLLM and PagedAttention block-based KV cache memory management.
5. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. **[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)**. NeurIPS 2024 / arXiv:2312.07104. — Original paper introducing RadixAttention prefix caching and zero-overhead serving runtime design.
6. Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee. **[Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310)**. USENIX OSDI / arXiv:2403.02310, 2024. — Analyzes prefill-decode interference and introduces stall-free chunked prefill hybrid batching.
7. Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. **[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)**. USENIX OSDI / arXiv:2401.09670, 2024. — Formalizes SLO-aware goodput and disaggregates prefill and decode pools with independent parallelism.
8. Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. **[Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://arxiv.org/abs/2311.18677)**. ACM/IEEE ISCA / arXiv:2311.18677, 2024. — Investigates phase-split cluster provisioning and KV transfer architectures for generative LLM serving.
9. Kan Zhu, Yufei Gao, Yilong Zhao, Liangyu Zhao, Gefei Zuo, Yile Gu, Dedong Xie, Tian Tang, Qinyu Xu, Zihao Ye, Keisuke Kamahori, Chien-Yu Lin, Ziren Wang, Stephanie Wang, Arvind Krishnamurthy, and Baris Kasikci. **[NanoFlow: Towards Optimal Large Language Model Serving Throughput](https://arxiv.org/abs/2408.12757)**. USENIX OSDI / arXiv:2408.12757, 2024. — Analyzes intra-device hardware unit overlap and overlap scheduling for high-throughput LLM serving.
10. Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. **[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)**. MLSys 2024 / arXiv:2306.00978. — Representative W4A16 weight-only quantization method targeting HBM-bound decode TPOT.
11. Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. **[SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)**. ICML 2023 / arXiv:2211.10438. — Representative activation-smoothing technique enabling accurate W8A8 quantized GEMM.
12. Yaniv Leviathan, Matan Kalman, and Yossi Matias. **[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)**. ICML 2023 / arXiv:2211.17192. — Foundational lossless draft-and-verify speculative decoding method for accelerating memory-bound decode.
13. vLLM Team & SGLang Team. **[vllm-project/vllm](https://github.com/vllm-project/vllm)** (`91fbadf`) & **[sgl-project/sglang](https://github.com/sgl-project/sglang)** (`333e4e1`). GitHub, 2026-12-22. — Upstream repositories verified for V1 engine architecture, DP-Attention, EP, and disaggregated serving.
