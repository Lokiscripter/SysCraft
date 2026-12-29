---
title: "LLM Serving Engine Architecture and Layered TTFT/TPOT Optimization"
subtitle: "Tracing execution loops in nano-vLLM and mini-SGLang, then mapping scheduling, memory, compute, and cluster optimizations to TTFT, TPOT, and goodput"
keywords: ["vLLM", "SGLang", "KV Cache", "Prefill-Decode Disaggregation", "Continuous Batching"]
summary: "Large open-source inference engines span hundreds of thousands of lines, making their execution loop hard to trace directly. This article compares nano-vLLM and mini-SGLang to explain scheduling, paged KV pools, dual-stream overlap, and CUDA Graph replay, then maps optimizations across scheduling, memory, compute, and cluster layers to TTFT, TPOT, and goodput."
sourceUpdated: "2026-12-29"
---

Reading upstream vLLM or SGLang directly hides the basic execution loop behind multi-backend adapters, distributed control planes, and plugin layers. Studying thousand-line teaching engines first and then adding hardware Roofline bounds and cluster topologies makes each optimization easier to trace.

All code structures and scheduling details below come from upstream repositories: [`GeeeekExplorer/nano-vllm`](https://github.com/GeeeekExplorer/nano-vllm) (`bb823b3`, 2026-04-26, including the PR #218 chunked-prefill refactor), [`sgl-project/mini-sglang`](https://github.com/sgl-project/mini-sglang) (`9a91cfa`, 2026-05-17), [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`91fbadf`, 2026-12-22), and [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`333e4e1`, 2026-12-22).

The article covers three parts. Sections 1 and 2 compare `nano-vLLM`'s synchronous single-loop engine with `mini-SGLang`'s multi-process dual-stream overlap engine across the request lifecycle. Section 3 links TTFT, TPOT (ITL), and goodput to Roofline bounds and explains why naive prefill-decode co-scheduling causes head-of-line stalls. Sections 4 and 5 map optimizations across scheduling, KV memory, compute, and cluster layers to their latency targets, trade-offs, and best-fit workloads.

---

## 1. Serving Architecture Through Minimalist Engines: nano-vLLM vs. mini-SGLang

### 1.1 End-to-End Request Lifecycle Across the Serving Stack

An online generation request moves through six stages from arrival to stream completion:

1. A gateway or API server accepts an OpenAI-compatible `/v1/chat/completions` request, validates parameters, and routes it to an engine instance.
2. A tokenizer encodes input text into `input_ids` and enqueues a request object into the scheduler's waiting queue.
3. At each step, the scheduler selects runnable requests within concurrency and token limits, checks prefix cache hits, and allocates physical KV blocks.
4. The engine runs prefill on uncached prompt tokens, writes K/V states into assigned slots, and samples the first token. Elapsed time until the client receives this token is **TTFT (Time to First Token)**.
5. The request moves to the running queue. Each decode step feeds one new token forward, reads historical KV cache, appends new K/V, and samples the next token. Mean per-token time after the first token is **TPOT (Time per Output Token)**, and individual step spacing is **ITL (Inter-Token Latency)**.
6. A detokenizer decodes token IDs into text chunks streamed via SSE. After EOS or `max_tokens`, the engine frees page-table entries and retains prefix KV blocks per its eviction policy.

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

Whether an engine spans 1,200 lines or 300,000 lines, its architecture targets one goal. It separates CPU tokenization, scheduling, and IPC from GPU matrix math and HBM transfers so accelerators do not stall on host work.

### 1.2 nano-vLLM: The Minimal Synchronous Single-Loop Engine

`GeeeekExplorer/nano-vllm` (`bb823b3`) reproduces vLLM's core data path in compact Python. The engine centers on four classes: `LLMEngine`, `Scheduler`, `BlockManager`, and `ModelRunner`.

`LLMEngine` acts as the entry point and coordinator. It owns the main-process tokenizer, `Scheduler`, and rank-0 `ModelRunner`. Under tensor parallelism (TP), `__init__` launches `TP - 1` workers via `multiprocessing("spawn")` and broadcasts rank-0 method calls through `SharedMemory` and `Event` objects.

`Scheduler` manages `waiting` and `running` `deque` queues bounded by `max_num_seqs` and `max_num_batched_tokens`. Each `step()` admits prefill from `waiting` first, including chunked prefill for the head-of-queue prompt. It schedules decode from `running` only when no prefill work fits.

`BlockManager` manages fixed-size physical blocks (`kvcache_block_size`, defaulting to 256 tokens) and tracks sharing with `ref_count`. It maintains a `hash_to_block_id` map using chained `xxhash.xxh64` digests for automatic prefix reuse.

`ModelRunner` pre-allocates KV memory and runs forward passes. At startup, it runs `warmup_model()`, `allocate_kv_cache()`, and `capture_cudagraph()`. It allocates remaining free VRAM as one 6-D physical KV pool and captures decode CUDA Graphs across `[1, 2, 4, 8, 16, ..., <= 512]` sharing one memory pool.

Each `LLMEngine.step()` runs synchronously. The scheduler builds a batch, and `ModelRunner.call("run", seqs, is_prefill)` runs forward and sampling before pulling token IDs back to host memory via `.tolist()`. `Scheduler.postprocess()` then updates sequence state and block hashes. This single loop is easy to read, but at small decode batch sizes the GPU idles during host D2H sync, Python bookkeeping, and next-step scheduling.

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

`sgl-project/mini-sglang` (`9a91cfa`) stays compact while adopting the multi-process and asynchronous pipeline design of mainline SGLang (see `python/minisgl/server/launch.py` and `scheduler/scheduler.py`).

#### Process Isolation Beyond the Python GIL

At startup, `launch_server` spawns four process roles: a FastAPI `API Server`, multiple `Tokenizer` workers, one `Scheduler Worker` per TP rank, and a `Detokenizer` worker. Each `Scheduler Worker` owns `Engine`, `TableManager`, `CacheManager`, `PrefillManager`, `DecodeManager`, and `GraphRunner`. Control messages and sampled tokens move asynchronously over ZeroMQ (ZMQ), keeping tokenization and JSON work off the GPU scheduling loop.

#### Split Attention Backends and GPU-Resident Tables

`Engine` pre-allocates a 32-byte-aligned 2-D GPU `page_table` and `token_pool`. It also lets operators pick separate attention backends for prefill and decode. For example, Hopper GPUs default to `fa,fi` (FlashAttention-3 for prefill and FlashInfer for decode), while Blackwell selects TensorRT-LLM FMHA.

#### Zero-Overhead CPU-GPU Overlap Scheduling

Dual-stream overlap is `mini-SGLang`'s main upgrade over `nano-vLLM`. The scheduler creates a metadata stream `self.stream` separate from the compute stream `self.engine.stream`. At step $t$, the CPU schedules `batch_t` and launches forward plus sampling asynchronously on `engine.stream`. The GPU writes `next_tokens_gpu` directly into the GPU-resident `token_pool` and starts a non-blocking D2H copy with `copy_done_event`. Without waiting for step $t$, the CPU immediately runs `_process_last_data(last_data)` to sync and finalize step $t-1$, updating host state, freeing finished requests, and sending tokens over ZMQ.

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

The core loop distilled from `sgl-project/mini-sglang` (`9a91cfa`, `scheduler/scheduler.py`) shows how dual-stream overlap hides CPU scheduling and D2H synchronization behind GPU compute:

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

Because `next_tokens_gpu` writes into `self.token_pool[output_mapping]` on device, launching `batch_{t+1}` never waits for the CPU to read step $t$'s sampled tokens. Under one-step overlap, a request can emit EOS in step $t-1$ while already queued for step $t$. `_process_last_data` prevents double-free with `self.finished_reqs` and delays page reclamation via `cache_manager.lazy_free_region()`.

![mini-SGLang dual-stream zero-overhead overlap scheduling timeline across steps t-1, t, and t+1 showing CPU thread, self.stream metadata prep, engine.stream forward/sampling, and double-free protection](./assets/minisgl-dual-stream-overlap-timeline.svg)

### 1.4 Minimalist Engines vs. Upstream Serving Frameworks

Comparing both teaching engines against upstream vLLM V1 and SGLang shows how core components scale into full serving stacks:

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
> vLLM V1 also isolates its frontend `AsyncLLM` process from the backend `EngineCore` over ZMQ. Its scheduler merges prefill and decode into one token-allocation abstraction ("how many tokens each request executes in this step") to support hybrid batches directly.

---

## 2. Scheduler State Machine and Paged KV Cache Lifecycle

### 2.1 Prefill-First Scheduling, Chunked Prefill, and Tail Preemption

Every scheduler step satisfies two coupled limits: a **compute token budget** (`max_num_batched_tokens`) and **KV memory capacity** (available physical blocks). In `nano-vLLM` (`bb823b3`), each request moves across `Waiting` → `Prefill / Chunked` → `Running (Decode)` → `Finished` and falls back to preemption when free blocks run out during decode.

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

Three engineering details stand out in this loop.

First, LIFO tail preemption prevents livelock. When a decoding request crosses a block boundary (`len(seq) % block_size == 1`) with zero free blocks, the scheduler evicts the youngest sequence from the tail of `running`. It releases those physical blocks and pushes the sequence back to the front of `waiting` (`waiting.appendleft`). Letting older requests finish first frees KV blocks instead of thrashing all requests equally.

Second, recovery trades off recomputation against host swapping. `nano-vLLM` discards evicted KV blocks and recomputes prefill upon resumption. Earlier vLLM releases supported swapping blocks to host RAM. Because PCIe bandwidth has lagged behind GPU compute growth, recomputing short-to-medium contexts is often faster than D2H and H2D swapping, so vLLM V1 defaults to recomputation as well.

Third, prefill-first scheduling creates tail-latency jitter. While `waiting` holds runnable prompts, prefill takes over GPU steps and stalls active decode streams. That interference motivates hybrid chunked prefill and prefill-decode disaggregation in Section 4.

### 2.2 Logical Block Tables, Physical KV Pools, and Chained Prefix Hashing

Pre-allocating contiguous KV tensors up to `max_model_len` per request wastes VRAM on unused reservation slack and external fragmentation. PagedAttention (Kwon et al., SOSP 2023) adapts OS virtual memory paging and allocates one fixed-block physical pool at startup:

$$
\text{KV Pool Shape} = \left[2,\; L,\; N_{\text{blk}},\; B_s,\; \frac{H_{kv}}{\text{TP}},\; d_h\right]
$$

Here $2$ covers Key and Value, $L$ is the layer count, $N_{\text{blk}}$ is total physical blocks, $B_s$ is tokens per block (page size), $H_{kv}$ is KV head count, and $d_h$ is head dimension. Bytes per physical block are:

$$
\text{Bytes}_{\text{blk}} = 2 \cdot L \cdot B_s \cdot \frac{H_{kv}}{\text{TP}} \cdot d_h \cdot b_{\text{elem}}
$$

Here $b_{\text{elem}}$ is element byte width (2 bytes for FP16 or BF16, 1 byte for FP8 or INT8). Each sequence stores only a compact logical-to-physical `seq.block_table`. Internal fragmentation stays bounded to one partially filled tail block per sequence (under $0.5 B_s$ tokens on average).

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

Two mechanisms support this cache. First, chained hashing binds the full prefix. Block $i$'s digest is $h_i = \operatorname{xxh64}(h_{i-1}, \text{tokens}_i)$, paired with exact `block.token_ids == token_ids` checks to rule out collisions. A block matches only when every earlier block in the prompt also matches.

Second, blocks evict lazily upon reuse. When a request completes and `ref_count` drops to zero, `_deallocate_block` appends `block_id` to `free_block_ids` **without clearing** its hash or GPU KV contents. If a later prompt matches that hash before the block gets popped and overwritten, `allocate` resurrects it directly. For variable-length branching and pluggable eviction policies, this pattern generalizes to SGLang's RadixAttention (see [SGLang RadixAttention and Radix KV Cache](/post/sglang-radix-kv-cache)).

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

Once a batch enters the execution engine, attention layers connect logical tokens to scattered physical blocks with two index tensors.

The write index `slot_mapping` maps each computed token at position $p$ to a flat physical slot $\text{slot} = \text{block\_table}[\lfloor p / B_s \rfloor] \cdot B_s + (p \bmod B_s)$. Before attention runs, a Triton or CUDA kernel (`store_kvcache_kernel`) scatters new K/V vectors into the physical KV pool.

The read index `block_tables` (or `page_table`) handles decode and prefix-cached prefill. The engine passes padded 2-D `block_tables` and per-sequence `context_lens` to `flash_attn_with_kvcache` or FlashInfer paged kernels. Those kernels gather non-contiguous historical K/V tiles directly on chip.

At small decode batch sizes $B$, each GPU kernel finishes in microseconds. Submitting hundreds of small kernels across dozens of layers from Python and CUDA Runtime can cost milliseconds per step. Both `nano-vLLM` and `mini-SGLang` pre-allocate static buffers and capture whole-model decode CUDA Graphs for discrete batch buckets (such as `1, 2, 4, 8, 16, 32, ...`). At runtime, an actual batch of size $b$ copies into the nearest bucket $\ge b$. Unused slots set `slot_mapping` to `-1` or point to a `dummy_req` page so real KV blocks stay intact, and one `graph.replay()` launches the entire model.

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
> When capturing multi-bucket CUDA Graphs (as in `nano-vLLM`'s `capture_cudagraph`), capture buckets in **descending batch-size order** while sharing one `graph_pool`. The largest bucket reserves peak workspace first, so smaller buckets reuse that pool without multiplying VRAM usage.

---

## 3. Hardware Physics of Serving Metrics: TTFT, TPOT, and Goodput

With the engine loop clear, we can tie serving metrics directly to hardware limits. Most tuning errors come from treating compute-bound and bandwidth-bound regimes alike, or maximizing raw throughput at the cost of interactive tail latency.

### 3.1 Roofline Divergence Between Prefill and Decode

For any GPU operator, **arithmetic intensity** measures floating-point work per byte moved from HBM:

$$
I = \frac{\text{FLOPs}}{\text{Bytes}} \quad (\text{FLOP/Byte})
$$

The ratio of peak accelerator compute $P_{\text{peak}}$ to HBM bandwidth $\text{BW}_{\text{HBM}}$ defines the hardware **ridge point**:

$$
I_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{HBM}}}
$$

On an H100 SXM (roughly $989\ \text{TFLOP/s}$ dense BF16 compute and $3.35\ \text{TB/s}$ HBM3 bandwidth), $I_{\text{ridge}} \approx 295\ \text{FLOP/Byte}$. Attainable throughput is bounded by $\min(P_{\text{peak}},\; I \cdot \text{BW}_{\text{HBM}})$. Operators with $I < I_{\text{ridge}}$ are **memory-bandwidth-bound**, leaving Tensor Cores waiting on HBM. Operators with $I > I_{\text{ridge}}$ are **compute-bound**.

![Roofline model separating compute-bound Prefill from memory-bandwidth-bound Decode alongside TTFT, TPOT, and E2E latency breakdown](./assets/prefill-ttft-vs-decode-tpot-roofline.svg)

Consider a Transformer linear projection $Y = X W$ ($X \in \mathbb{R}^{M \times K}$, $W \in \mathbb{R}^{K \times N}$, weight byte width $b_w$) across both phases.

In the prefill phase, GEMMs run with a large $M = B \cdot L_{\text{in}}$, amortizing each HBM weight load across all $M$ tokens. Neglecting smaller activation traffic, arithmetic intensity approximates:

$$
I_{\text{linear}} = \frac{2 M K N}{b_w (K N + M K + M N)} \approx \frac{2 M}{b_w} \quad (M \ll K, N)
$$

Once total tokens per step $M$ reach a few hundred (for BF16 with $b_w = 2$, $M > I_{\text{ridge}} \approx 300$), linear layers saturate Tensor Cores. Long prompts also add quadratic $O(L_{\text{in}}^2 d)$ attention FLOPs, keeping prefill compute-bound.

In the decode phase, each sequence feeds one new token per step, turning linear layers into small-$M$ GEMVs ($M = B$). At $B = 1$ in BF16, $I_{\text{linear}} \approx 2 \cdot 1 / 2 = 1\ \text{FLOP/Byte}$, over two orders of magnitude below $I_{\text{ridge}}$. Meanwhile, decode attention streams all $S$ historical KV entries from HBM, doing roughly $4 d_h$ FLOPs per $2 b_{\text{kv}} d_h$ bytes per head. **Even as batch size $B$ grows, standard MHA/GQA attention KV arithmetic intensity stays bounded by a small constant (scaled by GQA group size $g$) rather than growing linearly with $B$.**

> [!IMPORTANT]
> **Bottlenecks shift with workload regime**: Low-batch decode is bound by HBM model weight reads. As batch size $B$ or context length $S$ grows to tens of thousands of tokens, KV cache traffic or MoE inter-GPU communication takes over. Once $B$ passes the ridge point (hundreds of concurrent sequences with GQA or MLA), linear layers themselves become compute-bound.

### 3.2 TTFT, TPOT, and End-to-End Latency Breakdown

Online serving SLAs track four coupled metrics.

#### 1. TTFT (Time to First Token)

TTFT measures total latency from request arrival until the first output token returns:

$$
\text{TTFT} = T_{\text{queue}} + T_{\text{tok}} + T_{\text{prefill}}(L_{\text{in}} - L_{\text{hit}}) + T_{\text{sched}}
$$

Here $L_{\text{hit}}$ is the prefix cache hit length. Under light traffic, uncached prefill compute dominates TTFT. Under heavy load, queueing delay $T_{\text{queue}}$ often exceeds compute time.

#### 2. TPOT (Time per Output Token) and ITL (Inter-Token Latency)

TPOT measures mean per-token generation time after the first token:

$$
\text{TPOT} \approx \frac{\text{Bytes}(W_{\text{active}}) + B \cdot \text{Bytes}(\text{KV}_{\text{read}})}{\text{BW}_{\text{HBM, eff}}} + T_{\text{comm}} + T_{\text{host}}
$$

Here $W_{\text{active}}$ denotes active parameters loaded in the step (for MoE models, the union of routed experts activated by the batch rather than total parameters). $T_{\text{comm}}$ is TP or EP collective latency, and $T_{\text{host}}$ is host scheduling plus kernel launch overhead. Average TPOT hides spikes, while streaming smoothness depends on **P99 ITL**.

#### 3. End-to-End Latency (E2E)

Generating $L_{\text{out}}$ output tokens takes:

$$
T_{\text{E2E}} = \text{TTFT} + (L_{\text{out}} - 1) \cdot \text{TPOT}
$$

**TPOT does not equal end-to-end user experience.** Short-output workloads such as classification, routing, or structured extraction ($L_{\text{out}} \approx 5\text{–}30$) are TTFT-dominated. Long chain-of-thought reasoning or code generation ($L_{\text{out}} > 1000$) are TPOT-dominated. Always profile input and output length distributions before tuning.

#### 4. System Throughput and Goodput

Raw throughput is measured in output tokens/s (TPS) or QPS, with cost per token scaling as $\text{Cost/token} \propto \frac{N_{\text{GPU}} \cdot C_{\text{GPU/h}}}{\text{TPS}_{\text{out}} \cdot 3600}$. Throughput without latency bounds misleads capacity planning because pushing batch sizes to VRAM limits lifts aggregate TPS while breaching TPOT SLOs. DistServe (Zhong et al., OSDI 2024) defines **goodput** as the maximum request rate or token throughput achieved while meeting **both TTFT and TPOT SLOs**.

The analytical estimator below lets engineers check whether a target decode workload is HBM-limited, compute-limited, or host-limited before benchmarking:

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

When one GPU pool co-schedules prefill and decode naively, hardware conflicts directly trigger tail-latency spikes.

The first conflict is prefill-to-decode head-of-line stalling. Active decode requests stepping at 15–30 ms per token freeze when an incoming 8K or 32K prompt enters under prefill-first scheduling. Monolithic prefill occupies the GPU for hundreds of milliseconds to seconds, causing sharp P99 ITL spikes across every active stream.

The second conflict is decode-to-prefill queueing and parallelism mismatch. Prioritizing decode or raising decode concurrency queues incoming prompts and increases TTFT. The two phases also prefer different topologies. Prefill saturates compute at moderate TP, where extra TP adds avoidable All-Reduce latency. Decode needs high aggregate HBM bandwidth, large KV capacity, and—for large MoE models—wide EP and large batches. Co-location forces both phases onto one compromise configuration.

---

## 4. Mainstream Serving Optimizations Mapped to Layers, TTFT, and TPOT

Below we group mainstream serving optimizations into four layers: **Scheduling & Runtime**, **KV Cache & Memory**, **Compute, Quantization & Decoding**, and **Distributed Cluster Architecture**. For each method, we state its architectural layer, primary TTFT, TPOT, and goodput impact, trade-offs, and best-fit workloads.

### 4.1 Scheduling and Runtime Layer: Continuous Batching, Chunked Prefill, and Overlap

Techniques at this layer leave model math and precision untouched. They target GPU idle bubbles and cross-phase interference.

![Execution timeline comparing naive co-located prefill stalls, Sarathi-Serve chunked prefill hybrid batches, and prefill-decode disaggregation](./assets/chunked-prefill-vs-pd-disaggregation-timeline.svg)

#### 1. Continuous Batching (Iteration-Level Scheduling)

Continuous batching modifies the core scheduler loop (Orca, Yu et al., OSDI 2022). Static request-level batching waits for the longest sequence in a batch to finish before releasing slots. Iteration-level scheduling removes that barrier. As soon as any request emits EOS, it exits and frees its KV blocks, and a waiting request enters on the next step.

This design removes padding and completion bubbles, raising **goodput and throughput** while cutting high-load **queueing TTFT**. It does not directly lower single-request physical **TPOT**, as larger batches slightly increase per-step latency. It fits nearly all online and offline serving workloads—especially where output lengths vary widely—and is the default baseline in vLLM, SGLang, and TensorRT-LLM.

#### 2. Chunked Prefill (Stall-Free Hybrid Batching)

Chunked prefill operates in the scheduler token-budget allocator and hybrid attention forward path (Sarathi-Serve, Agrawal et al., OSDI 2024). The scheduler enforces a per-step token budget $B_{\text{tok}}$ (such as 2048 or 4096). It admits all active decode requests first (1 token each), then slices waiting long prompts into chunks to fill the remaining budget in the same forward pass. Decode piggybacks on prefill GEMM weight loads while step latency stays bounded.

Its main benefit is reducing **decode P99 ITL and TPOT spikes**, while lowering peak activation memory on long prompts and raising steady-state goodput. The trade-off between **TTFT and TPOT** is explicit. Splitting a prompt into $K$ chunks spans $K$ steps and makes chunk $k$ re-read prior chunks' KV cache from HBM ($O(K^2)$ cumulative KV reads). Over-fragmenting chunks (such as `< 256` tokens) hurts long-prompt **TTFT** and memory bandwidth efficiency. This technique suits single-node or small co-located clusters serving mixed prompt lengths with strict interactive TPOT P99 targets.

#### 3. Zero-Overhead Overlap Scheduling and CUDA Graph

These methods optimize the scheduler loop and `ModelRunner` / `GraphRunner` (SGLang v0.4, `mini-SGLang`, and NanoFlow, Zhu et al., arXiv:2408.12757). CUDA Graph collapses hundreds of small decode kernel launches into one replay call. Overlap scheduling pairs dual CUDA streams with 1-step-delayed host postprocessing to hide Python scheduling, page-table updates, D2H sync, and ZMQ IPC behind GPU compute.

Both techniques directly reduce $T_{\text{host}}$, cutting **small-to-medium batch decode TPOT** and low-concurrency throughput bottlenecks. Smaller or faster models see larger gains because host overhead forms a bigger share of step time. Impact on compute-heavy long-prompt **TTFT** is minimal. Trade-offs include static workspace VRAM for graph buckets and extra complexity for dynamic shapes. These tools fit 7B–32B models, low-active-parameter MoE models, and latency-sensitive interactive serving.

### 4.2 KV Cache and Memory Layer: PagedAttention, Prefix Caching, and Compression

Under standard MHA/GQA, total KV cache memory for batch $B$ and sequence length $S = L_{\text{in}} + L_{\text{out}}$ is:

$$
M_{\text{KV}} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot B \cdot S \cdot b_{\text{kv}}
$$

Memory-layer methods target this formula in three ways: removing fragmentation, skipping redundant computation, and shrinking bytes per token.

#### 1. PagedAttention and Physical Block Pools

PagedAttention operates in `BlockManager` / `KVCachePool` and paged attention kernels (vLLM, Kwon et al., SOSP 2023). It allocates fixed-size physical KV blocks on demand through logical-to-physical block tables rather than contiguous max-length reservations.

Removing reservation slack and external fragmentation increases **effective concurrency $B$**, cuts preemptions, and raises **goodput**. Bare single-request TTFT and TPOT stay roughly neutral because small indirect-indexing costs are outweighed by higher concurrency. PagedAttention serves as the memory foundation for concurrent variable-length LLM serving.

#### 2. Prefix Caching and RadixAttention

Prefix caching lives in block-hash APC (`BlockManager` in vLLM) or a radix tree (`RadixCache` in SGLang, Zheng et al., NeurIPS 2024). The engine keeps computed KV blocks after requests finish. Incoming prompts match the longest cached prefix and run prefill only on the uncached suffix (see [SGLang RadixAttention and Radix KV Cache](/post/sglang-radix-kv-cache)).

Prefix reuse **directly lowers TTFT**. At 80%–95% prefix hit rates, prefill compute falls by an order of magnitude and frees compute for higher cluster throughput. Per-step decode **TPOT** gets no direct speedup because decode still reads full historical KV. Under multi-replica serving, random load balancing drops prefix hit rates to zero unless paired with cache-aware routing (such as SGLang Router) or shared external KV tiers. Best-fit workloads include multi-turn chat, long shared system prompts, fixed-corpus RAG, few-shot templates, agentic tool loops, and grouped RL rollouts.

#### 3. Architectural and Precision KV Compression (GQA / MLA and FP8 / INT8 KV Cache)

These methods modify attention architecture and KV load/store kernels. Architectural compression moves from MHA to GQA and to DeepSeek-V2/V3's **MLA (Multi-Head Latent Attention)**. MLA compresses all heads' K/V into one low-rank latent vector with decoupled RoPE and inference-time weight absorption, shrinking per-token KV by over 10× (see [DeepSeek MLA Inference Mechanics](/post/deepseek-mla-kv-compression-weight-absorption)). Precision compression quantizes HBM KV entries from FP16/BF16 down to FP8 (E4M3) or INT8 with per-tensor or per-head scales, dequantizing inside attention kernels.

Halving $b_{\text{kv}}$ (or shrinking it >10× with MLA) helps in two ways. It cuts HBM KV read traffic during long-context decode, **lowering long-context TPOT**, and multiplies maximum concurrent batch capacity, **raising goodput**. Effect on short-prompt **TTFT** is small. FP8 and INT8 KV caches require validating long-context retrieval (needle-in-a-haystack) and reasoning accuracy. These techniques suit 32K–128K+ long-context services and memory-bound high-concurrency clusters.

### 4.3 Compute, Quantization, and Decoding Layer: W4A16/W8A8, Fused Kernels, and Speculative Decoding

This layer alters kernel execution efficiency, numerical bit-width, or autoregressive step count.

#### 1. Weight-Only Quantization (W4A16: AWQ / GPTQ) vs. Weight+Activation Quantization (W8A8: FP8 / INT8)

Quantization gains follow Roofline physics strictly. Weight-only and weight-plus-activation formats accelerate different bottlenecks.

**W4A16**, including AWQ (Lin et al., MLSys 2024) and GPTQ, stores INT4 weights in HBM and dequantizes them into FP16 or BF16 in registers or SRAM before GEMM. It does not raise peak Tensor Core TFLOP/s, yet it cuts HBM weight traffic by 4×. It therefore **lowers low-to-medium batch decode TPOT** and reduces GPU count. On compute-bound prefill or very large batches, online dequantization can leave **TTFT** flat or slightly slower than native FP16.

**W8A8** covers SmoothQuant (Xiao et al., ICML 2023) and native Hopper or Blackwell FP8 GEMM. It feeds 8-bit weights and activations to low-precision Tensor Cores (roughly 2× BF16 peak TFLOP/s on H100) while halving weight traffic. It **accelerates compute-bound prefill (lower TTFT), high-batch goodput, and small-batch decode (roughly 2× weight-bandwidth gain on TPOT)**. Its trade-off is sensitivity to activation outliers, requiring smoothing calibration (SmoothQuant) or block scaling (such as DeepSeek-V3's 1×128 and 128×128 FP8 block quantization).

Choose **W4A16** for VRAM-limited single-GPU or low-concurrency low-latency deployments. Choose **FP8 W8A8** for Hopper or Blackwell data-center clusters that need both fast TTFT and high throughput.

#### 2. FlashAttention, FlashDecoding, and Operator Fusion (Fused MoE / RMSNorm+RoPE)

These optimizations target CUDA and Triton attention and FFN kernels. FlashAttention tiles Q/K/V in on-chip SRAM with Online Softmax to avoid writing $O(L^2)$ attention matrices to HBM (see [Online Softmax, FlashAttention Tiling, and All-Masked NaN Debugging](/post/online-softmax-flashattention-tiling-and-mask-nan)). Because decode has $L_q = 1$ and under-utilizes SMs at small batch sizes, **FlashDecoding (Split-KV)** parallelizes reductions across the KV sequence dimension to saturate HBM bandwidth. Fused RMSNorm+Residual, Fused RoPE+StoreKV, and Fused MoE merge elementwise kernels to remove intermediate HBM round-trips and extra launches.

FlashAttention-2/3 accelerates long-prompt **TTFT** and cuts peak memory. FlashDecoding lowers small-batch long-context **TPOT**. Operator fusion cuts both HBM traffic and host launch cost, helping **TPOT** most noticeably. These kernels serve as a universal default, with Split-KV and kernel fusion mattering most for long-context, low-batch decode.

#### 3. Speculative Decoding, MTP, and Block Diffusion

Speculative decoding modifies the decode drafting and verification loop, including Leviathan et al. (ICML 2023), DeepSeek-V3 MTP, and DFlash / DSpark. During low-batch decode, a lightweight draft model or native Multi-Token Prediction (MTP) head proposes $K$ candidate tokens. The target model verifies all $K+1$ positions in **one forward pass** using lossless rejection sampling (see [From DeepSeek MTP to DSpark: Chained Autoregressive vs. Block Diffusion Speculative Decoding](/post/dspark-block-diffusion-vs-mtp-speculative-decoding)).

This turns memory-bound 1-token GEMV into $(K+1)$-token skinny GEMM, advancing $\mathbb{E}[\tau] > 1$ tokens per weight load and **cutting low-to-medium batch decode TPOT** (commonly 1.5×–3×). It has no direct effect on **TTFT**. Two explicit caveats apply. Once concurrency $B$ already saturates compute near or above the ridge point, verifying $(K+1) B$ tokens lengthens step time and lowers aggregate **goodput**. Low acceptance rates on high-entropy tasks can also erase speedups. Best-fit scenarios are interactive code completion, low-concurrency long reasoning, and strict TPOT SLO endpoints.

### 4.4 Distributed and Cluster Layer: TP, DP-Attention, EP, and PD Disaggregation

When model weights exceed single-GPU VRAM or single-replica capacity and SLO isolation fall short, scaling moves to multi-GPU and cluster topologies.

![Distributed LLM serving cluster topology separating compute-bound Prefill pool, high-speed RDMA layer-wise KV transfer plane, and bandwidth-bound Decode pool running MLA DP-Attention, wide EP MoE, and online EPLB](./assets/serving-cluster-pd-dp-attn-wide-ep-topology.svg)

#### 1. Tensor Parallelism (TP) and Context Parallelism (CP)

TP applies row and column weight sharding with intra-layer NVLink All-Reduce collectives. It splits weights and attention heads evenly across GPUs, cutting per-GPU weight reads and KV memory by $1/\text{TP}$ at the cost of two All-Reduce calls per layer. For ultra-long prefill where KV head count limits TP or activations exceed VRAM, context parallelism (CP, such as Ring or Ulysses) partitions along the sequence dimension.

TP **reduces both TTFT and TPOT** by pooling compute for prefill and HBM bandwidth for decode. Because All-Reduce latency grows with rank count and degrades sharply across inter-node links, deployments keep TP **within one NVLink node (TP ≤ 8)**. TP suits models exceeding one GPU and interactive endpoints needing both low TTFT and low TPOT.

#### 2. Data Parallelism (DP), DP-Attention (for MLA), and Expert Parallelism (EP for MoE)

These methods span multi-replica routing (SGLang Router, vLLM DP) and asymmetric attention/FFN sharding (see [MoE TP-Extend-EP Parallel Design](/post/moe-tp-extend-ep-parallel-design)). Standard DP runs independent model replicas with zero inter-replica sync, scaling total throughput linearly.

DP-Attention targets MLA models. DeepSeek-V2/V3's MLA caches one shared latent vector per token, so running TP on MLA duplicates that latent KV cache on every TP rank. Both SGLang and vLLM instead run Attention in DP mode, letting each rank process an independent sub-batch without KV duplication. They then switch to TP or EP for FFN or MoE layers. Expert parallelism (EP) places disjoint expert subsets of sparse MoE models on different GPUs. It routes tokens via `All-to-All Dispatch / Combine` (such as low-latency DeepEP kernels), avoiding the small per-expert GEMMs and extra collectives of pure TP.

Together, these methods drive **system goodput and cost efficiency at scale**. Removing duplicated MLA KV multiplies decode concurrency. Wide EP with sufficient batch size and two-batch communication overlap keeps **TPOT** steady on large MoE models. At very low batch sizes, however, inter-node All-to-All can raise single-request **TPOT**, and hot experts require online load balancing (EPLB). Best-fit deployments are high-concurrency clusters and large sparse MoE models (DeepSeek-V3/R1, Qwen-MoE).

#### 3. Prefill-Decode Disaggregation (PD Disaggregation)

PD disaggregation separates cluster roles with a global router and a high-speed KV transfer plane. Representative designs include DistServe (Zhong et al., OSDI 2024), Splitwise (Patel et al., ISCA 2024), and vLLM / SGLang Disaggregated Serving. The cluster splits GPUs into a **Prefill pool** and a **Decode pool**. Prefill instances use compute-optimal topologies to process prompts and sample the first token. They send KV cache over RDMA, InfiniBand, or NVLink (via Mooncake or NIXL) to Decode instances running DP-Attention and wide EP.

Physical isolation **eliminates prefill-to-decode interference**. Each pool tunes parallelism, batch limits, and hardware independently for **TTFT** and **TPOT**, raising **goodput** under tight joint SLOs.

Disaggregation is not universally better and requires three engineering prerequisites:

1. KV transfer latency $T_{\text{xfer}} = \text{Bytes}(\text{KV}) / \text{BW}_{\text{net}}$ adds directly to TTFT. Without fast RDMA or NVLink interconnects (or compact MLA/FP8 KV caches), transfer delay can offset isolation gains, so systems often use layer-wise pipelined KV transfer.
2. Production workloads shift their input-to-output length ratio ($L_{\text{in}} / L_{\text{out}}$) over time. Static P/D node splits leave one pool queueing while the other sits idle, requiring elastic scaling or dynamic role switching.
3. Single-instance RadixCache ties prefix state to one worker. Disaggregated pools require global prefix-aware routing to steer shared prefixes to matching Prefill nodes, or a shared distributed KV cache tier, or prefix hit rates drop.

PD disaggregation suits mid-to-large clusters with RDMA fabrics, long or bursty prompt lengths, and strict joint TTFT and TPOT P99 SLOs.

---

## 5. Master Comparison Table and Scenario-Driven Tuning Playbooks

### 5.1 Full-Stack Optimization Reference Matrix

The visual map and table below group all 12 optimization categories across the four serving layers with their metric targets and caveats.

![Full-stack LLM serving optimization map plotting serving layers against TTFT, TPOT, and goodput impact](./assets/serving-optimization-ttft-tpot-map.svg)

| Technique | Serving Layer | Primary Target | Secondary / Trade-Off | Core Mechanism | Best-Fit Scenarios |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Continuous Batching** | Scheduling / Runtime | Goodput ↑↑ | Queue TTFT ↓, step TPOT slightly ↑ | Iteration-level slot refill eliminates static bubbles | Default baseline for all workloads |
| **Chunked Prefill** | Scheduling / Runtime | Decode P99 TPOT ↓↓ | Long-prompt TTFT slightly ↑ (repeated KV reads) | Token-budget hybrid prefill + decode batches | Co-located small clusters with mixed prompt lengths |
| **Overlap + CUDA Graph** | Scheduling / Runtime | Low-batch TPOT ↓↓ | Static graph VRAM, dynamic shape constraints | Dual-stream async CPU/D2H + whole-graph replay | Small/mid models, high-rate low-batch decode |
| **PagedAttention** | KV Cache / Memory | Goodput ↑↑ | Tiny indirect-index cost, bare latency neutral | Fixed-size paged KV blocks remove fragmentation | Universal concurrent variable-length serving |
| **Prefix / Radix Cache** | KV Cache / Memory | **TTFT ↓↓** | Needs cache-aware routing, decode TPOT neutral | Chained block hash or radix tree reuses prompt KV | Multi-turn chat, system prompts, RAG, agent loops |
| **GQA / MLA + FP8 KV** | KV Cache / Memory | Long-ctx TPOT ↓↓, Goodput ↑↑ | Validate long-context recall accuracy | Shrinks per-token KV bytes and HBM read traffic | 32K–128K+ long context, VRAM-bound clusters |
| **W4A16 (AWQ / GPTQ)** | Compute / Decode | Low/mid-batch **TPOT ↓↓** | Compute-bound prefill dequant can slow TTFT | Cuts HBM weight reads by 4× to relieve bandwidth | Single-GPU / low-concurrency low-latency serving |
| **W8A8 (FP8 / INT8)** | Compute / Decode | **TTFT ↓↓**, Goodput ↑↑ | Outlier sensitivity (needs smoothing/block scale) | 2× low-precision Tensor Cores + 2× smaller weights | Hopper/Blackwell data-center high throughput |
| **FlashAttn / FlashDec** | Compute / Decode | TTFT ↓↓, long-ctx TPOT ↓ | Hardware-specific kernel support | SRAM tiling removes $O(L^2)$ HBM writes + Split-KV | Universal baseline, essential for long-ctx decode |
| **Speculative / MTP** | Compute / Decode | Low/mid-batch **TPOT ↓↓** | Hurts goodput at compute-bound high batch, hit-rate bound | Verifies $K+1$ draft tokens in one forward pass | Low-concurrency coding, strict TPOT, reasoning |
| **TP (Intra-Node NVLink)** | Cluster / Parallel | **TTFT ↓** + **TPOT ↓** | 2 All-Reduce ops per layer, keep intra-node | Shards weights & KV to pool compute and HBM BW | Large models exceeding 1 GPU, low-latency requests |
| **DP / DP-Attn / EP** | Cluster / Parallel | **Goodput ↑↑** | Inter-node EP latency hurts tiny batch, needs EPLB | Zero KV duplication (MLA) + sparse expert scaling | Large high-concurrency clusters and massive MoE |
| **PD Disaggregation** | Cluster / Parallel | **Joint TTFT & TPOT ↑↑** | Needs fast KV RDMA, elastic P/D ratio & routing | Isolates compute-heavy P and bandwidth-heavy D pools | Large RDMA clusters with tight joint P99 SLOs |

### 5.2 Tuning Playbooks for Four Representative Workloads

Production deployments combine techniques in bottleneck order rather than toggling every knob at once. Four starting stacks cover common workloads.

#### 1. Agentic Multi-Step Loops and Long-Prefix Multi-Turn Chat

These workloads have heavy prefix overlap, long inputs, and short-to-medium outputs. Repeated system prompts and tool histories drive up prefill compute and TTFT.

Start with `Prefix Cache / RadixAttention`, `Cache-Aware Router` (sticky session hashing), `Chunked Prefill` (to protect co-located decode P99), and `FP8 W8A8` (to speed up uncached suffixes). At larger scale with RDMA, move to `PD Disaggregation` backed by a distributed KV cache tier.

#### 2. Interactive Code Completion and Real-Time Assistants

These workloads face strict TPOT SLOs at low-to-medium concurrency. HBM weight bandwidth and host launch overhead bound small-batch decode.

Start with intra-node `TP` (pooled HBM bandwidth), `CUDA Graph`, `Overlap Scheduling`, `W4A16` (or Hopper `FP8`), and `MTP / Speculative Decoding`. Code generation typically achieves higher draft acceptance rates than open-ended chat, maximizing TPOT savings.

#### 3. Offline Batch Evaluation and Synthetic Data Generation

These workloads run at high concurrency with relaxed TTFT targets, so the main goal is minimizing hardware cost per output token.

Disable or tightly gate speculative decoding because high batches already saturate compute. Maximize `PagedAttention` and `Continuous Batching` concurrency, and enable `FP8 W8A8 + FP8 KV` to expand effective batch size. Prefer pure `DP` (dense models) or `DP-Attention + wide EP` (large MoE) over oversized TP to reduce All-Reduce overhead.

#### 4. Large-Scale Sparse MoE Reasoning Models

These models combine hundreds of billions of total parameters, small active counts, and long outputs ($L_{\text{out}} > 2000$). Main bottlenecks are expert VRAM capacity, long-output KV growth, inter-node All-to-All communication, and expert load skew.

Use `PD Disaggregation` with moderate TP/EP on the Prefill pool to bound TTFT. Run `DP-Attention (MLA) + wide EP` (low-latency All-to-All plus two-batch overlap) and online `EPLB` on the Decode pool, adding native `MTP` at moderate concurrency to lower reasoning TPOT.

### 5.3 Five Hidden Bottlenecks to Audit in Online Profiling

Even with sound Roofline estimates, benchmarks can show fast individual kernels alongside flat end-to-end throughput. When inspecting full-step traces in PyTorch Profiler or Nsight Systems, check five overheads first:

1. Regular microsecond-to-millisecond GPU idle gaps alongside a 100%-pegged CPU thread (host-bound gaps) usually point to disabled CUDA Graphs, disabled overlap scheduling, or stray `.item()` / `.tolist()` syncs.
2. All-Reduce or All-to-All times far above fabric limits (collective stragglers) often stem from MoE expert skew, uneven DP rank batch sizes, background host noise, or thermal throttling.
3. Serial compute and communication on the critical path under EP or TP indicates missing two-batch overlap or unfused communication-compute kernels.
4. Building per-step `positions`, `slot_mapping`, or `block_tables` without `pin_memory=True` and `non_blocking=True` stalls the default CUDA stream on synchronous pageable copies.
5. Extra concurrent CUDA streams competing for saturated SMs, HBM channels, or DMA engines can lengthen the critical path instead of shortening it.

Follow a fixed diagnostic order. Identify the failing metric first (TTFT, P99 ITL, or goodput), partition step wall time across compute, memory, communication, and host scheduling, apply targeted fixes, and re-measure the full throughput-latency Pareto curve instead of relying on rules of thumb.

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
