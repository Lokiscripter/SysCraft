---
title: "LLM 推理引擎架构与 TTFT/TPOT 优化全景：从 nano-vLLM、mini-SGLang 到集群调度"
subtitle: "以极简推理引擎源码建立端到端数据流直觉，结合 Roofline 物理边界按层级归因主流 Serving 优化的 TTFT、TPOT 与吞吐权衡"
date: "2026-12-23"
updated: "2026-12-23"
category: "inference"
keywords: ["vLLM", "SGLang", "KV Cache", "PD 分离", "连续批处理"]
summary: "大型开源推理引擎代码规模庞大，直接阅读容易迷失在工程封装中。本文先拆解 nano-vLLM 与 mini-SGLang 两套极简实现，厘清调度器、Paged KV 池、双流重叠调度与 CUDA Graph 的协同路径，再从 Prefill 与 Decode 的 Roofline 物理边界出发，按调度、显存、计算与集群四层系统归因各项主流优化对 TTFT、TPOT 与 Goodput 的真实作用及适用场景。"
featured: false
---

直接阅读 vLLM 或 SGLang 主干仓库时，多后端适配、分布式控制面和插件抽象往往会遮蔽推理引擎最基本的执行骨架。将视角先收束到千行级教学实现，再逐层放回硬件物理边界和集群拓扑，更容易看清每一项推理优化究竟改写了哪一条耗时路径。

本文的代码结构与调度细节均核验自上游主干源码：[`GeeeekExplorer/nano-vllm`](https://github.com/GeeeekExplorer/nano-vllm)（`bb823b3`，2026-04-26，已包含 PR #218 的 Chunked Prefill 重构）、[`sgl-project/mini-sglang`](https://github.com/sgl-project/mini-sglang)（`9a91cfa`，2026-05-17）、[`vllm-project/vllm`](https://github.com/vllm-project/vllm)（`91fbadf`，2026-12-22）与 [`sgl-project/sglang`](https://github.com/sgl-project/sglang)（`333e4e1`，2026-12-22）。全篇按三条主线展开：

1. **极简引擎解剖**：对比 `nano-vLLM` 的单循环同步架构与 `mini-SGLang` 的多进程解耦加双流重叠架构，建立请求从入口到流式吐字的完整心智模型。
2. **指标的硬件物理边界**：用 Roofline 与时延账本拆开 TTFT、TPOT（ITL）与 Goodput，解释为什么 Prefill 和 Decode 混跑会产生严重的队头阻塞。
3. **全栈优化归因与选型**：按调度运行时、KV Cache 显存、计算量化解码与分布式集群四层，明确每项优化作用在哪个环节、主攻 TTFT 还是 TPOT、存在什么反向代价，以及适配哪类业务负载。

---

## 一、从最小推理引擎看 Serving 架构：nano-vLLM 与 mini-SGLang

### 1.1 请求在 Serving 栈中的端到端路径

一条在线生成请求从客户端发出到流式返回结束，依次经过六个阶段：

1. **API 接入与路由**：网关或前端 API Server 接收 OpenAI 兼容的 `/v1/chat/completions` 请求，完成参数校验与实例路由。
2. **分词与排队**：Tokenizer 将输入文本编码为 `input_ids`，封装为请求对象进入调度器的等待队列。
3. **调度与前缀匹配**：Scheduler 在每个执行步（step）按并发上限与 token 预算挑选待运行请求，查询前缀缓存命中长度，并从显存池分配物理 KV 块。
4. **Prefill 计算与首字采样**：执行引擎并行计算所有未命中前缀的输入 token，写入对应 KV 槽位，采样出第一个输出 token。客户端收到该 token 的累计耗时即为 **TTFT（Time to First Token）**。
5. **Decode 迭代循环**：请求转入运行队列。此后每一步仅将上一轮生成的 1 个 token 送入前向传播，读取全部历史 KV Cache、追加新 KV 并采样下一个 token。相邻输出 token 之间的平均间隔即为 **TPOT（Time per Output Token）**，单步间隔常记为 **ITL（Inter-Token Latency）**。
6. **Detokenize、流式推送与回收**：Detokenizer 将新 token ID 增量解码为文本片段，经 SSE 推回客户端；触发 EOS 或达到 `max_tokens` 后，引擎释放请求占用的页表槽位，并按驱逐策略决定是否保留其前缀 KV 块供后续请求复用。

```mermaid
%% caption: 在线推理请求在 Serving 栈中的六阶段端到端数据流
flowchart TD
    API["1. API 接入与路由 (/v1/chat/completions)"] --> TOK["2. Tokenizer 分词与等待队列"]
    TOK --> SCH["3. Scheduler 调度与前缀缓存匹配"]
    SCH --> PRE["4. Prefill 并行计算与首字采样 (TTFT)"]
    PRE --> DEC["5. Decode 自回归迭代循环 (TPOT / ITL)"]
    DEC -->|"+1 token / step"| DEC
    DEC -->|"触发 EOS / max_tokens"| DET["6. Detokenizer SSE 推送与块回收"]
    DET -.->|"按策略保留前缀 KV 块供后续命中"| SCH
```

无论是几千行的极简引擎，还是数十万行的工业引擎，架构差异都围绕一个问题展开：**如何把 CPU 侧的分词、调度、通信与 GPU 侧的矩阵计算和显存访问解耦，避免计算单元空等**。

### 1.2 nano-vLLM：单循环同步引擎的最小闭环

`GeeeekExplorer/nano-vllm`（`bb823b3`）用极精简的 Python 代码复刻了 vLLM 的核心数据路径，适合用来理解推理引擎内部的控制与数据流。整个引擎集中在 `LLMEngine`、`Scheduler`、`BlockManager` 与 `ModelRunner` 四个类：

- **`LLMEngine`（入口与协调器）**：持有主进程的分词器、`Scheduler` 与 Rank 0 的 `ModelRunner`。开启张量并行（TP）时，`__init__` 使用 `multiprocessing("spawn")` 拉起其余 `TP - 1` 个工作进程，并借助 `SharedMemory` 与 `Event` 将 Rank 0 的方法调用广播到各卡。
- **`Scheduler`（双队列调度器）**：维护 `waiting` 和 `running` 两个 `deque`，受 `max_num_seqs` 与 `max_num_batched_tokens` 约束。每轮 `step()` 先尝试从 `waiting` 调度 Prefill（支持单条队首长请求的 Chunked Prefill），无待处理 Prefill 时再调度 `running` 队列做 Decode。
- **`BlockManager`（分页块与哈希前缀缓存）**：以固定 `kvcache_block_size`（默认 256 token）切分物理块，用引用计数 `ref_count` 追踪共享状态，并通过链式 `xxhash.xxh64` 建立 `hash_to_block_id` 索引实现自动前缀复用。
- **`ModelRunner`（显存预分配与前向执行）**：初始化阶段依次执行 `warmup_model()`、`allocate_kv_cache()` 与 `capture_cudagraph()`。它根据剩余显存一次性划出一整块 6 维物理 KV 池，再针对 Decode 批量档位 `[1, 2, 4, 8, 16, ..., <= 512]` 共享同一内存池捕获 CUDA Graph。

`nano-vLLM` 的每次 `LLMEngine.step()` 采用严格的同步顺序：调度器组装批次 → `ModelRunner.call("run", seqs, is_prefill)` 完成前向与采样并同步取回 CPU token 列表（`.tolist()`）→ `Scheduler.postprocess()` 更新序列状态并做块哈希。这种单循环写法清晰易读，但在小批量 Decode 场景下，GPU 必须等待 CPU 完成采样回传、Python 后处理与下一轮调度准备，会产生明显的 Host-bound 空泡。

```mermaid
%% caption: nano-vLLM 单步同步执行、TP SharedMemory 广播与 .tolist() 同步空泡时序
sequenceDiagram
    participant ENG as LLMEngine (Rank 0)
    participant SCH as Scheduler
    participant BM as BlockManager
    participant SHM as SharedMemory + Event
    participant MR as ModelRunner (TP 0..N-1)

    ENG->>SCH: step() -> schedule()
    SCH->>BM: can_allocate() / can_append()
    BM-->>SCH: 前缀哈希命中 + 物理 block_table
    SCH-->>ENG: 返回 (seqs, is_prefill)
    ENG->>SHM: 写入 (seqs, is_prefill) 并 Event.set()
    SHM->>MR: 唤醒 TP Worker (Rank 1..N-1)
    alt is_prefill (Eager 路径)
        MR->>MR: store_kvcache + FlashAttn + NCCL All-Reduce
    else Decode (bs <= 512 分档图重放)
        MR->>MR: 补齐最近档位 + graph.replay() + NCCL All-Reduce
    end
    MR-->>ENG: sample().tolist() 阻塞 D2H 回传
    Note over ENG,MR: Host-bound 空泡：GPU 空等 D2H 同步、Python 后处理与下轮调度
    ENG->>SCH: postprocess(token_ids) 更新状态与满块哈希
```

### 1.3 mini-SGLang：多进程解耦与双流重叠调度

`sgl-project/mini-sglang`（`9a91cfa`）保留了小体积源码的可读性，同时直接采用与 SGLang 工业版同源的多进程与异步流水线设计（见 `python/minisgl/server/launch.py` 与 `scheduler/scheduler.py`）：

1. **进程职责分离（绕过 Python GIL）**：启动时由 `launch_server` 拉起四类独立进程——FastAPI `API Server`、多个 `Tokenizer Worker`、每个 TP Rank 一个 `Scheduler Worker`（内含 `Engine`、`TableManager`、`CacheManager`、`PrefillManager`、`DecodeManager`、`GraphRunner`），以及独立的 `Detokenizer Worker`。控制消息与采样结果通过 ZeroMQ（ZMQ）异步传递，避免分词或 JSON 序列化阻塞 GPU 调度主循环。
2. **多注意力后端与页表分离**：`Engine` 在 GPU 上预分配定长二维 `page_table`（按 32 字节对齐）与 `token_pool`，并支持为 Prefill 和 Decode 分别指定注意力后端（如 Hopper GPU 上默认 `fa,fi`，即 FlashAttention-3 跑 Prefill、FlashInfer 跑 Decode；Blackwell 上自动选择 TensorRT-LLM FMHA）。
3. **零开销 CPU-GPU 重叠调度（Overlap Scheduling）**：这是 `mini-SGLang` 相比 `nano-vLLM` 最显著的工程改进。调度器创建独立的元数据准备流 `self.stream`，与引擎计算流 `self.engine.stream` 分离。在第 $t$ 步，CPU 调度完 `batch_t` 后立即在 `engine.stream` 异步下发前向与采样，把 GPU 端采样结果 `next_tokens_gpu` 直接写回 GPU 驻留的 `token_pool`，并挂起异步 D2H 拷贝与 `copy_done_event`；随后不等第 $t$ 步算完，CPU 立刻调用 `_process_last_data(last_data)` 去同步并处理第 $t-1$ 步的结果（更新宿主序列、释放已完成请求、通过 ZMQ 发给 Detokenizer）。

```mermaid
%% caption: mini-SGLang ZMQ 多进程解耦、GPU 驻留页表与分阶段注意力后端数据流
flowchart TD
    subgraph CPU_PROC["CPU 独立进程平面 (绕过 Python GIL)"]
        direction LR
        API["FastAPI API Server"] -->|"ZMQ 请求"| TOK["Tokenizer Workers"]
        DET["Detokenizer Worker"] -->|"SSE 增量文本"| API
    end

    subgraph SCHED_PROC["Scheduler Worker (每 TP Rank 独立进程)"]
        SCH["PrefillManager / DecodeManager / RadixCache"]
    end

    subgraph GPU_PLANE["GPU 驻留数据结构与分阶段注意力后端"]
        PT["GPU page_table (32B 对齐) + token_pool"]
        FA["Prefill 后端: FlashAttention-3 / TRT-LLM"]
        FI["Decode 后端: FlashInfer / GraphRunner"]
        SAMP["GPU Sampler -> 直接写回 token_pool"]
        PT --> FA
        PT --> FI
        FA --> SAMP
        FI --> SAMP
    end

    TOK -->|"ZMQ IPC (input_ids)"| SCH
    SCH -->|"self.stream 异步 H2D 元数据"| PT
    SAMP -.->|"设备内零 D2H 串联下步"| PT
    SAMP -.->|"异步 D2H + copy_done_event"| SCH
    SCH -->|"ZMQ 输出 token_ids"| DET
```

下面这段从 `sgl-project/mini-sglang`（`9a91cfa`，`scheduler/scheduler.py`）提炼的核心循环骨架，展示了双流重叠如何隐藏 CPU 调度与 D2H 同步开销：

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

正因为 `next_tokens_gpu` 直接在 GPU 上写入 `self.token_pool[output_mapping]`，下一轮 `batch_{t+1}` 在发射 GPU 算子时无需等待 CPU 读出上一轮采样结果，真正实现了 CPU 侧后处理、ZMQ 通信与 GPU 计算的重叠。需要注意的是，重叠调度下某一请求可能在 $t-1$ 步已生成 EOS 但在 $t$ 步已被提前排入执行，因此 `_process_last_data` 中专门通过 `self.finished_reqs` 集合防止重复释放资源，并配合 `cache_manager.lazy_free_region()` 延迟回收物理页。

![mini-SGLang 双 CUDA Stream 零开销重叠调度时间线：CPU 线程、self.stream 元数据流与 engine.stream 计算流在 t-1、t、t+1 步并行及防双重释放机制](./assets/minisgl-dual-stream-overlap-timeline.svg)

### 1.4 极简引擎对比与生产框架的演进落差

将两套教学引擎的整体架构与上游工业框架（vLLM V1 / SGLang）放在同一坐标系下对比，可以清晰看到从原型到大规模在线服务的演化脉络：

![nano-vLLM 单循环同步架构与 mini-SGLang 多进程双流重叠调度架构对比](./assets/serving-engine-anatomy-nano-vs-mini.svg)

| 对比维度 | `nano-vLLM`（`bb823b3`） | `mini-SGLang`（`9a91cfa`） | 工业框架（vLLM V1 / SGLang 主干） |
| :--- | :--- | :--- | :--- |
| **进程模型** | 单主进程 + TP Worker 子进程（SHM） | API / Tokenizer / Scheduler(TP) / Detokenizer 多进程（ZMQ） | 异步前端 + 独立 EngineCore / Scheduler 进程 + 多机路由（Router） |
| **执行同步性** | 同步 `step()`，每步 `.tolist()` 阻断 CPU | 双 CUDA Stream `overlap_loop`，延迟 1 步处理 D2H | 全异步调度、零开销多步前瞻（Multi-step / Overlap） |
| **前缀缓存结构** | 固定块长 `xxh64` 链式哈希 + FIFO 懒淘汰 | 分页 `RadixCache` 基数树（支持边分裂与 LRU 淘汰） | vLLM V1 块哈希 APC / SGLang `UnifiedRadixCache` + 外部 KV 卸载池 |
| **Prefill 切分** | 队首单序列 Chunked Prefill（不混拼 Decode） | `PrefillManager` 按 `max_extend_tokens` 切分 `ChunkedReq` | 完整 Prefill + Decode 混合批（Sarathi-Serve）或 PD 分离 |
| **图捕获与算子** | Decode CUDA Graph（`bs <= 512`）+ FlashAttn + Triton 写 KV | `GraphRunner` + `dummy_req` 补齐 + FA3 / FlashInfer / TRT-LLM / Fused MoE | 分段 CUDA Graph（Piecewise）+ `torch.compile` + FP8/W4A16 融合核 + FlashMLA |
| **集群并行能力** | 单机内 TP（`1..8`） | 单机内 TP + 基础 MoE | TP + PP + DP + DP-Attention + 大规模 EP（DeepEP）+ PD 分离 |

> [!NOTE]
> 在 vLLM V1 架构中，前端 `AsyncLLM` 进程与后端 `EngineCore` 进程同样采用 ZMQ 彻底解耦，调度器不再区分独立的 Prefill/Decode 阶段，而是统一用「每条请求本步分配多少待算 token」的单一抽象实现混合批调度。

---

## 二、调度状态机与 Paged KV Cache 生命周期

### 2.1 Prefill 优先、Chunked Prefill 与尾部抢占

调度器每一步都在同时求解两个约束：**算力/token 预算约束**（`max_num_batched_tokens`）与 **KV 显存容量约束**（可用物理块数）。以 `nano-vLLM`（`bb823b3`）的 `Scheduler.schedule()` 为例，一条请求会经历 `Waiting` → `Prefill / Chunked` → `Running (Decode)` → `Finished` 四个主状态，并在显存告急时触发抢占回退。

![请求调度状态机与 Paged KV Cache 块池及链式前缀哈希复用示意图](./assets/serving-scheduler-and-paged-kv-lifecycle.svg)

对照上游源码，核心调度与抢占逻辑可以浓缩为如下骨架：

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

这段逻辑揭示了在线推理中三个容易被忽略的工程细节：

- **为什么抢占队尾（LIFO）而非队首**：当 Decode 阶段某条请求跨过块边界（`len(seq) % block_size == 1`）却没有空闲块时，调度器弹出 `running` 队列末尾最晚进入的请求，释放其全部物理块并插回 `waiting` 队首（`waiting.appendleft`）。优先保住已生成大量 token 的老请求尽快结束并释放显存，能避免所有请求互相拉扯导致活锁。
- **重算（Recompute）与换出（Swap）的权衡**：`nano-vLLM` 抢占后直接丢弃 KV 块、恢复时重新 Prefill；早期 vLLM 支持将 KV 换出到 CPU 内存。随着 PCIe 带宽相对 GPU 算力越来越慢，在中小上下文下直接重算往往比 D2H/H2D 换出更快，因此 vLLM V1 默认也以重算为主。
- **Prefill-first 的潜在抖动**：只要 `waiting` 里有足够新请求且能分到块，Prefill 就会持续抢占 GPU 时间片，拉高在途 Decode 请求的尾延迟。这直接引出了后文要讨论的 Chunked Prefill 混合批与 PD 分离。

### 2.2 逻辑块表、物理 KV 池与链式前缀哈希

如果像传统张量那样按最大长度 `max_model_len` 为每条请求连续预留 KV 显存，大量空间会浪费在「尚未生成的预留区」和「外部碎片」上。PagedAttention（Kwon et al., SOSP 2023）借用操作系统的虚拟内存分页思想，在引擎初始化时一次性分配固定大小的物理块池：

$$
\text{KV Pool Shape} = \left[2,\; L,\; N_{\text{blk}},\; B_s,\; \frac{H_{kv}}{\text{TP}},\; d_h\right]
$$

其中 $2$ 对应 Key 与 Value，$L$ 为网络层数，$N_{\text{blk}}$ 为预分配物理块总数，$B_s$ 为单块 token 数（block size / page size），$H_{kv}$ 为 KV 头数，$d_h$ 为单头维度。单块 KV 占用字节数为：

$$
\text{Bytes}_{\text{blk}} = 2 \cdot L \cdot B_s \cdot \frac{H_{kv}}{\text{TP}} \cdot d_h \cdot b_{\text{elem}}
$$

其中 $b_{\text{elem}}$ 为元素字节数（FP16/BF16 为 2 字节，FP8/INT8 为 1 字节）。每条请求只需维护一张极轻量的逻辑块表 `seq.block_table`（记录分配到的物理 `block_id` 列表），内部碎片被严格压在每条序列最后一个未满块内（平均浪费不足 $0.5 B_s$ 个 token）。

在分页池之上，只需增加**链式哈希**与**懒淘汰（Lazy Eviction）**，就能零拷贝实现自动前缀缓存（Automatic Prefix Caching，APC）。`nano-vLLM`（`bb823b3`，`block_manager.py`）的实现非常干净：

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

核心机制有两点：

1. **链式哈希绑定完整前缀**：第 $i$ 个满块的哈希定义为 $h_i = \operatorname{xxh64}(h_{i-1}, \text{tokens}_i)$，同时在命中检查时逐 token 比对 `block.token_ids == token_ids` 以防止哈希碰撞。这样只有当之前所有块的内容完全一致时，当前块才能复用。
2. **释放不清空、分配才驱逐**：请求结束调用 `_deallocate_block` 时，引擎把 `ref_count == 0` 的物理块追加到 `free_block_ids` 队尾，但**不清除**其 `hash` 与显存中的 KV 数据。如果下一条请求在它被队头弹出覆盖前命中该哈希，引擎直接把它从 `free_block_ids` 中「复活」并置 `ref_count = 1`。这等价于以极低开销实现了块级前缀缓存；若需支持更细粒度（按 token/变长边）的多分支前缀复用与可插拔驱逐策略，则演进为 SGLang 的 RadixAttention（详见站内专文 [SGLang RadixAttention 与 Radix KV Cache 机制拆解](/post/sglang-radix-kv-cache)）。

```mermaid
%% caption: nano-vLLM 前缀缓存 FIFO 懒淘汰复用与 OOM 尾部 LIFO 抢占协同流程
flowchart TD
    subgraph LAZY["FIFO 懒淘汰与前缀块复活 (BlockManager)"]
        FREE["序列结束 / 释放块 (ref_count = 0)"] --> TAIL["追加到 free_block_ids 队尾 (保留 hash 与 KV)"]
        TAIL -->|"新请求命中 hash_to_block_id"| RES["移出 free_block_ids 直接复活 (ref_count = 1)"]
        TAIL -->|"新分配耗尽空闲块: popleft()"| EVICT["删除旧 hash 索引并 block.reset() 覆写"]
    end

    subgraph PREEMPT["Decode 显存耗尽触发 LIFO 尾部抢占 (Scheduler)"]
        OOM["can_append(seq) == False (跨块无空闲块)"] --> POP["running.pop() 弹出最年轻尾部序列"]
        POP --> REL["释放该序列全部物理块入 free_block_ids"]
        REL --> REQUE["waiting.appendleft(seq) 回插队首待重算"]
        REQUE --> SAFE["优先保住老序列尽快结束释放显存 (防活锁)"]
    end

    REL -.->|"补充空闲块供老序列继续 Decode"| TAIL
```

### 2.3 从单卡执行到 CUDA Graph 重放

当批次交给执行引擎后，注意力层需要解决两个映射问题：**新算出的 K/V 写到物理池哪里**，以及 **Attention 算子怎么读出非连续的历史 K/V**。

- **写入映射（`slot_mapping`）**：执行器把每个待计算 token 在逻辑序列中的位置转换为物理池展平槽位索引 $\text{slot} = \text{block\_table}[\lfloor p / B_s \rfloor] \cdot B_s + (p \bmod B_s)$。进入 Attention 前，调用轻量 Triton/CUDA 核（如 `store_kvcache_kernel`）按 `slot_mapping` 并行把新 K/V 散写进物理 KV 池。
- **读取映射（`block_tables` / `page_table`）**：在 Decode 阶段或命中前缀缓存的 Prefill 阶段，执行器将二维 `block_tables`（短序列补 `-1`）与各序列真实长度 `context_lens` 交给 `flash_attn_with_kvcache` 或 FlashInfer 分页核，由核函数在片上直接按页表间接寻址加载历史 K/V。
- **CUDA Graph 消除 Host 下发瓶颈**：Decode 阶段每步只算 $B$ 个 token，单个算子在 GPU 上可能只执行几微秒，但 Python 与 CUDA Runtime 逐个提交几十层、数百个小核函数的 Host 开销可达数毫秒。因此 `nano-vLLM` 与 `mini-SGLang` 都在启动阶段针对离散批量档位（如 `1, 2, 4, 8, 16, 32, ...`）预分配静态输入缓冲并捕获整张 Decode 计算图。推理时若实际批量为 $b$，只需把输入拷贝到大于等于 $b$ 的最近档位缓冲（多余槽位的 `slot_mapping` 填 `-1` 或指向 `dummy_req` 的哑页以防污染真实缓存），单次 `graph.replay()` 即可发射全网算子。

```mermaid
%% caption: 逻辑位置到物理 KV 池的读写映射与分档 CUDA Graph 重放路径
flowchart TD
    BATCH["输入批次 (实际批量 b)"] --> MAP["构造 slot_mapping 与二维 block_tables"]
    MAP --> MODE{"执行阶段判断"}
    MODE -->|"Prefill / Chunked"| EAGER["Eager 前向: store_kvcache_kernel 散写 KV -> FlashAttn"]
    MODE -->|"Decode (b <= 512)"| PAD["拷贝至最近静态档位 >= b (多余槽填 slot=-1 / dummy_req)"]
    PAD --> REPLAY["单次 graph.replay() 发射整网算子"]
    REPLAY --> PAGED["片上按 block_tables + context_lens 读取非连续历史 KV"]
```

> [!TIP]
> 捕获多档位 CUDA Graph 时（见 `nano-vLLM` `capture_cudagraph`），应按批量**从大到小**顺序捕获并共享同一个 `graph_pool`。这样最大批量先向显存池申请好峰值工作区，后续小批量全部复用该池内存，避免多张图重复占用显存。

---

## 三、推理性能的硬件物理边界：TTFT、TPOT 与 Goodput

理解引擎内部路径后，接下来用硬件物理视角审视推理指标。绝大多数推理调优误区，都源于混淆了算力受限与访存受限两个工作区，或者把吞吐优化当成了低延迟优化。

### 3.1 Prefill 与 Decode 的 Roofline 分化

对任意 GPU 算子，定义其**算术强度（Arithmetic Intensity）**为单位字节显存搬运对应的浮点计算量：

$$
I = \frac{\text{FLOPs}}{\text{Bytes}} \quad (\text{FLOP/Byte})
$$

硬件的峰值算力 $P_{\text{peak}}$（如 FP16/BF16 Tensor Core TFLOP/s）与 HBM 显存带宽 $\text{BW}_{\text{HBM}}$（TB/s）之比决定了硬件的**屋脊拐点（Ridge Point）**：

$$
I_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{HBM}}}
$$

以典型的 H100 SXM（BF16 稠密峰值约 $989\ \text{TFLOP/s}$，HBM3 带宽约 $3.35\ \text{TB/s}$）为例，$I_{\text{ridge}} \approx 295\ \text{FLOP/Byte}$。算子实际可达性能受限于 $\min(P_{\text{peak}},\; I \cdot \text{BW}_{\text{HBM}})$：当 $I < I_{\text{ridge}}$ 时落入**访存带宽受限区（Memory-Bandwidth-Bound）**，计算单元空转等待数据；当 $I > I_{\text{ridge}}$ 时落入**算力受限区（Compute-Bound）**。

![Prefill 与 Decode 在 Roofline 模型中的工作区分化及 TTFT/TPOT 时延账本](./assets/prefill-ttft-vs-decode-tpot-roofline.svg)

观察 Transformer 线性层 $Y = X W$（输入 $X \in \mathbb{R}^{M \times K}$，权重 $W \in \mathbb{R}^{K \times N}$，元素字节数 $b_w$）在不同阶段的算术强度：

**Prefill 阶段（大 $M = B \cdot L_{\text{in}}$ 的 GEMM）**：每加载一次权重 $W$，所有 $M$ 个输入 token 共享复用这批权重。忽略较小的激活读写，算术强度近似为：

$$
I_{\text{linear}} = \frac{2 M K N}{b_w (K N + M K + M N)} \approx \frac{2 M}{b_w} \quad (M \ll K, N)
$$

只要单步批处理 token 数 $M$ 达到数百（对 BF16 $b_w = 2$，只需 $M > I_{\text{ridge}} \approx 300$），线性层就会越过拐点进入算力受限区；长序列下 Attention 自身的计算量还随序列长度平方增长 $O(L_{\text{in}}^2 d)$，进一步锁定 Prefill 的算力密集特征。

**Decode 阶段（小 $M = B$ 的 GEMV / 瘦 GEMM）**：每步每条请求仅送入 1 个新 token。当 $B = 1$ 且使用 BF16 权重时，$I_{\text{linear}} \approx 2 \cdot 1 / 2 = 1\ \text{FLOP/Byte}$，远低于 $I_{\text{ridge}}$（差两个数量级以上）。与此同时，Decode 注意力层还必须把长度为 $S$ 的历史 KV Cache 完整读出，单头注意力对每个历史 token 仅做约 $4 d_h$ 次乘加却要搬运 $2 b_{\text{kv}} d_h$ 字节，**即使增大 batch size $B$，标准 MHA/GQA Attention 的 KV 访存算术强度仍停留在常数级（GQA 组大小 $g$ 倍），不会随 $B$ 线性提升**。

> [!IMPORTANT]
> **瓶颈不是静态标签**：Decode 在低批量下几乎必然受限于模型权重 HBM 带宽；随着批量 $B$ 扩大或上下文 $S$ 拉长至数万 token，权重读取被摊薄，但 KV Cache 访存（或 MoE 跨卡通信）会接管瓶颈；当 $B$ 超过硬件拐点（例如数百并发配合 GQA/MLA）后，线性层本身也会转为算力受限。

### 3.2 TTFT、TPOT 与端到端时延账本

将硬件边界映射到业务 SLA，线上通常考核四个互相制约的指标：

**（1）TTFT（Time to First Token，首字延迟）**——从请求抵达服务到返回第 1 个输出 token 的时间：

$$
\text{TTFT} = T_{\text{queue}} + T_{\text{tok}} + T_{\text{prefill}}(L_{\text{in}} - L_{\text{hit}}) + T_{\text{sched}}
$$

其中 $L_{\text{hit}}$ 为前缀缓存命中长度。轻负载下 TTFT 由未命中部分的 Prefill 算力耗时主导；高并发下排队时间 $T_{\text{queue}}$ 往往反超计算时间成为主因。

**（2）TPOT（Time per Output Token，平均单字生成延迟）与 ITL（步间延迟）**：

$$
\text{TPOT} \approx \frac{\text{Bytes}(W_{\text{active}}) + B \cdot \text{Bytes}(\text{KV}_{\text{read}})}{\text{BW}_{\text{HBM, eff}}} + T_{\text{comm}} + T_{\text{host}}
$$

这里 $W_{\text{active}}$ 是单步实际读取的激活参数（对 MoE 模型并非总参数，而是本批路由命中的专家权重并集），$T_{\text{comm}}$ 为 TP/EP 集合通信耗时，$T_{\text{host}}$ 为框架调度与核函数下发开销。平均 TPOT 平滑了长尾，而流式交互体验往往卡在 **P99 ITL**（某一步突然卡顿几百毫秒）。

**（3）端到端时延（E2E Latency）**——生成 $L_{\text{out}}$ 个输出 token 的总耗时满足：

$$
T_{\text{E2E}} = \text{TTFT} + (L_{\text{out}} - 1) \cdot \text{TPOT}
$$

一条容易忽视的工程原则是 **TPOT 不等于端到端体验**：在分类、抽取、路由判别等短输出场景（$L_{\text{out}} \approx 5\text{–}30$），TTFT 占 E2E 的绝大多数；在长思维链推理、代码生成或长文写作场景（$L_{\text{out}} > 1000$），TPOT 主导整条请求时长。优化前必须先统计真实业务的输入输出长度分布。

**（4）系统吞吐与有效吞吐（Goodput）**——原始吞吐常以输出 tokens/s（TPS）或 QPS 衡量，设备单 token 成本近似为 $\text{Cost/token} \propto \frac{N_{\text{GPU}} \cdot C_{\text{GPU/h}}}{\text{TPS}_{\text{out}} \cdot 3600}$。但脱离时延约束谈吞吐没有意义——把批量堆到显存上限可以拉高总 TPS，却会让 TPOT 翻倍并击穿 SLO。DistServe（Zhong et al., OSDI 2024）将**满足给定 TTFT 与 TPOT 双重 SLO 约束下的最大有效请求率/吞吐**定义为 **Goodput**，这也是容量规划与方案选型的主要依据。

下面用一段最小解析模型把上述账本量化出来，便于在调优前快速估算瓶颈落点：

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

### 3.3 为什么朴素混跑会同时拖垮 TTFT 与 TPOT

当一个集群把 Prefill 和 Decode 混在同一批 GPU 上按传统方式调度时，两个阶段的硬件冲突会直接放大尾延迟：

1. **Prefill → Decode 队头阻塞（Generation Stall）**：正在顺畅输出的第 1 批 Decode 请求（每步 15–30 ms）突然遇到一条 8K 或 32K 的新 Prompt 进入 Prefill-first 调度。GPU 被整块 Prefill 独占数百毫秒甚至数秒，在途所有 Decode 请求的步间延迟 ITL 瞬间飙升，出现明显的「打字机卡顿」。
2. **Decode → Prefill 排队阻塞与并行失配**：若改为 Decode 优先或加大 Decode 并发，新到的 Prefill 请求又被迫排队，TTFT 恶化。更深层的问题在于**最优并行配置不同**——Prefill 吃算力，往往只需适中 TP 就能跑满单机算力，盲目加 TP 反而浪费通信；Decode 吃带宽和显存容量，在大 MoE 或高并发场景下常需要大 EP 或独立的大批量并发来压低成本。混跑迫使两阶段共用同一套并行度与批量上限，两边都落在次优点。

---

## 四、主流 Serving 优化技术全景：按层级归因 TTFT 与 TPOT

为了避免把不同层面的优化混为一谈，下文按**调度与运行时层 → KV Cache 与显存层 → 计算量化与解码层 → 分布式集群层**自顶向下拆解全部主流手段，并对每一项明确标注：**架构落点、对 TTFT/TPOT/吞吐的直接作用、反向代价，以及最佳适用场景**。

### 4.1 调度与运行时层：Continuous Batching、Chunked Prefill 与 Overlap

这一层不改模型数学与权重精度，专门解决「GPU 算力空泡」与「阶段间互相抢占」问题。

![朴素混跑、Chunked Prefill 混合批与 PD 分离执行时间线对比](./assets/chunked-prefill-vs-pd-disaggregation-timeline.svg)

#### 1. Continuous Batching（迭代级调度）

- **架构落点**：Scheduler 核心循环（Orca, Yu et al., OSDI 2022）。
- **核心机制**：放弃静态批（Static Batching）中「等整批最长请求结束才释放槽位」的做法，将调度粒度下沉到**单个 iteration（步）**。每一步结束后，已吐出 EOS 的请求立即退队并释放 KV 块，等待队列中的新请求在下一步立刻补入空位。
- **指标归因**：直接消灭短请求等长请求产生的大量计算/显存空泡，大幅提升 **Goodput / 系统吞吐**，并通过缩短队列积压间接改善高负载下的 **Queueing TTFT**；对单条请求正在解码时的物理 **TPOT** 无直接缩减（批量增大后反而略微抬高单步耗时）。
- **适用场景**：几乎所有在线与离线 LLM 服务（输入输出长度方差越大，收益越高），现已成为 vLLM、SGLang、TensorRT-LLM 的默认底座。

#### 2. Chunked Prefill（混合批调度）

- **架构落点**：Scheduler 预算分配器与 Attention 混合前向（Sarathi-Serve, Agrawal et al., OSDI 2024）。
- **核心机制**：设定单步总 token 预算 $B_{\text{tok}}$（如 2048 或 4096）。调度器优先把所有活跃 Decode 请求放入本步（每条占 1 token），再用剩余预算把等待队列里的长 Prompt 切成小块（chunk）拼入同一前向批次执行。这样做同时达成两件事：用 Decode 的空闲算力「搭便车」完成 Prefill 矩阵乘，并把单步耗时锁死在可预测的上界内。
- **指标归因**：核心收益是**大幅削平 Decode 的 P99 ITL / TPOT 尖峰**，同时降低长上下文 Prefill 瞬时激活峰值显存并提高稳态吞吐。代价是**存在明确的 TTFT ↔ TPOT 权衡**：长 Prompt 被拆成 $K$ 步执行，总 Prefill 时间拉长，且第 $k$ 个 chunk 的注意力计算需要反复从 HBM 读取前 $k-1$ 个 chunk 已写入的 KV Cache（总 KV 读取量随分块数呈 $O(K^2)$ 增长），因此 chunk 切得过小（如 `< 256`）会明显伤害长 Prompt 的 TTFT 与带宽效率。
- **适用场景**：单机/小集群混合部署、存在长短 Prompt 混杂且对在线流式 TPOT 稳定性敏感的对话与 Agent 服务。

#### 3. Zero-Overhead Overlap Scheduling 与 CUDA Graph

- **架构落点**：Scheduler 主循环与 ModelRunner / GraphRunner（SGLang v0.4 / `mini-SGLang` / NanoFlow, Zhu et al., arXiv:2408.12757）。
- **核心机制**：CUDA Graph 将整网 Decode 小算子录制成单次图重放，消除数百次逐算子提交延迟；Overlap Scheduling 用双 CUDA Stream 与延迟 1 步后处理，把 Python 调度、KV 页表更新、D2H 同步和 ZMQ 通信藏在 GPU 计算窗口之后。
- **指标归因**：直接削减公式中的 $T_{\text{host}}$，直接降低**中小批量下的 Decode TPOT** 与低并发 Host 调度瓶颈（模型越小、单卡速度越快，Host 开销占比越高，收益越显著）；对大算力耗时的长 Prompt **TTFT** 影响极小。代价是 CUDA Graph 需要为多档位批量预留静态工作区显存，且对动态控制流或频繁变化的 shape 适配复杂度更高。
- **适用场景**：小尺寸/高稀疏激活模型（如 7B–32B 或低激活 MoE）、高帧率交互式解码及低延迟单机服务。

### 4.2 KV Cache 与显存层：PagedAttention、前缀缓存与低精度压缩

标准 MHA/GQA 下，批次 $B$、上下文总长 $S = L_{\text{in}} + L_{\text{out}}$ 的 KV Cache 显存占用为：

$$
M_{\text{KV}} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot B \cdot S \cdot b_{\text{kv}}
$$

这一层围绕「消除碎片」「跳过重复算」「压小单 token 字节数」三条路径展开。

#### 1. PagedAttention / 分页块池

- **架构落点**：`BlockManager` / `KVCachePool` 与 PagedAttention 核（vLLM, Kwon et al., SOSP 2023）。
- **核心机制**：按固定块长按需分配非连续物理块，用逻辑到物理页表替代连续大张量预留。
- **指标归因**：消除预留浪费与外部碎片后，同等显存下可容纳的**最大有效并发 batch size $B$** 显著增加，减少抢占重算，核心提升 **系统吞吐 / Goodput**；对单条请求无排队时的裸 TTFT/TPOT 基本中性（间接寻址带来的极小内核开销远小于 batch size 提升的收益）。
- **适用场景**：所有高并发、变长生成的在线与离线 Serving 场景的必备基础设施。

#### 2. Prefix Caching / RadixAttention（前缀缓存）

- **架构落点**：`BlockManager` 链式哈希（vLLM APC）或基数树 `RadixCache`（SGLang, Zheng et al., NeurIPS 2024）。
- **核心机制**：跨请求保留已完成序列的物理 KV 块，新请求抵达时按最长共享前缀直接复用已算好的 KV，只对未命中后缀执行 Prefill（详见 [SGLang RadixAttention 与 Radix KV Cache 机制拆解](/post/sglang-radix-kv-cache)）。
- **指标归因**：**直接大幅削减 TTFT**（命中率 80%–95% 时可将 Prefill 计算量砍掉一个数量级），并省出大量算力提升集群总吞吐；对 Decode 阶段的每步 **TPOT** 无直接加速（仍需读取完整历史 KV）。代价是前缀复用受限于路由亲和性——若集群前置负载均衡随机分发请求，相同对话轮次落到不同实例会导致命中率归零，因此必须配合 Cache-Aware Router（如 SGLang Router）或跨节点 KV 卸载存储。
- **适用场景**：多轮对话、超长共享 System Prompt、RAG 固定文档问答、Few-Shot 模板、Agentic 多步工具调用循环与强化学习同组 Rollout。

#### 3. 结构级与精度级 KV 压缩（GQA / MLA 与 FP8 / INT8 KV Cache）

- **架构落点**：模型注意力结构与 KV 存储写入/读取核。
- **核心机制**：
  - **结构级**：从 MHA 演进到 GQA（共享 KV 头），再演进到 DeepSeek-V2/V3 的 **MLA（Multi-Head Latent Attention）**——把全部头的 K/V 联合压缩到单一低秩潜向量并配合解耦 RoPE 与推理期矩阵吸收，将单 token KV 体积压缩一个数量级以上（详见 [DeepSeek MLA 推理机制拆解](/post/deepseek-mla-kv-compression-weight-absorption)）。
  - **精度级**：将存储在 HBM 中的 KV Cache 从 FP16/BF16 量化为 FP8（E4M3）或 INT8（逐张量/逐头缩放），写入前量化、注意力核内在线反量化。
- **指标归因**：单 token 字节数 $b_{\text{kv}}$ 减半（或随 MLA 缩减 10× 以上），带来双重收益：一方面直接减半长上下文 Decode 的 KV 读取字节，**显著降低长序列高并发下的 TPOT**；另一方面成倍扩大显存可容纳的最大并发批量，**大幅拉高 Goodput**。对短序列 **TTFT** 影响微弱；FP8/INT8 KV 需核验长文本检索（Needle-in-a-Haystack）与复杂推理任务的精度退化。
- **适用场景**：32K–128K+ 长上下文服务、高并发显存受限集群。

### 4.3 计算、量化与解码层：W4A16/W8A8、融合算子与投机解码

这一层直接改动 GPU 核函数执行效率、数值位宽或自回归解码步数。

#### 1. 仅权重量化（W4A16：AWQ / GPTQ） vs 权重+激活量化（W8A8：FP8 / INT8）

量化在推理侧的收益严格遵循 Roofline 物理定律，绝不能笼统写成「量化都能加速」：

- **W4A16（AWQ, Lin et al., MLSys 2024；GPTQ）**：权重以 INT4 存储在 HBM，计算时在寄存器/SRAM 实时反量化回 FP16/BF16 做矩阵乘。它**不提升 Tensor Core 峰值算力**，而是把每次前向搬运的权重字节数砍成原来的 $1/4$。因此它**直接砍低小中批量 Decode 的 TPOT** 并减少所需卡数；但在算力受限的 Prefill（大 $M$ GEMM）或极大批量场景下，在线反量化开销反而可能让 **TTFT** 持平甚至略慢于原生 FP16。
- **W8A8（SmoothQuant, Xiao et al., ICML 2023；Hopper/Blackwell 原生 FP8 GEMM）**：权重与激活均以 8-bit 送入硬件低精度 Tensor Core（如 H100 FP8 峰值算力约为 BF16 的 2 倍），同时权重搬运量减半。因此它**同时加速算力受限的 Prefill（降 TTFT）与高并发大批量吞吐**，并在小批量 Decode 下也提供约 2× 的权重带宽收益（降 TPOT）。代价是激活离群值敏感度更高，需要校准平滑（SmoothQuant）或细粒度块缩放（如 DeepSeek-V3 的 1×128 / 128×128 块级 FP8 量化）保障精度。
- **适用场景**：单卡/小批量低延迟本地或边缘部署优先 **W4A16**；数据中心 Hopper/Blackwell 架构高吞吐与长 Prompt 服务优先 **FP8 W8A8**。

#### 2. FlashAttention / FlashDecoding 与算子融合（Fused MoE / RMSNorm+RoPE）

- **架构落点**：底层 CUDA / Triton Attention 与 FFN 内核。
- **核心机制**：FlashAttention 通过片上 SRAM 分块与 Online Softmax 避免把 $O(L^2)$ 注意力分数矩阵写回 HBM（详见 [Online Softmax、FlashAttention 分块推导与全 Mask NaN 排障](/post/online-softmax-flashattention-tiling-and-mask-nan)）；针对 Decode 阶段查询长度 $L_q = 1$、小批量下 SM 并行度不足的问题，**FlashDecoding / Split-KV** 沿历史 KV 序列维度切分并行归约，打满整张 GPU 的 HBM 带宽；Fused RMSNorm+Residual、Fused RoPE+StoreKV 与 Fused MoE 则把多次访存的逐元素小核合并成单核，减少中间张量落盘与发射次数。
- **指标归因**：FlashAttention-2/3 主攻长 Prompt **TTFT** 与峰值显存；FlashDecoding 主攻小批量长上下文 **TPOT**；算子融合同步削减 HBM 冗余读写和 Host 启动开销，对 **TPOT** 收益尤其明显。
- **适用场景**：全场景标配；长序列、低批量 Decode 对 Split-KV 与算子融合最敏感。

#### 3. 投机解码（Speculative Decoding / MTP / Block Diffusion）

- **架构落点**：Decode 采样与前向验证循环（Leviathan et al., ICML 2023；DeepSeek-V3 MTP；DFlash / DSpark）。
- **核心机制**：利用低批量 Decode 的算力冗余，先用廉价草稿模型或原生多 token 预测头（MTP）提出 $K$ 个候选 token，再让目标大模型在**一次前向传播中并行验证这 $K+1$ 个位置**，通过拒绝采样严格保持与目标模型完全一致的输出分布（多路起草机制对比详见 [从 DeepSeek MTP 到 DSpark：链式自回归与块扩散投机解码的机制对照](/post/dspark-block-diffusion-vs-mtp-speculative-decoding)）。
- **指标归因**：把低算术强度的 1-token GEMV 转化为 $(K+1)$-token 瘦 GEMM，在几乎相同的权重读取时间内推进 $\mathbb{E}[\tau] > 1$ 个输出 token，**直接大幅压缩低至中批量下的 Decode TPOT**（常见 1.5×–3× 加速）；对 **TTFT** 无直接帮助。**明确代价与边界**：当并发批量 $B$ 本身已接近或超过 Roofline 拐点进入算力受限区时，额外验证 $(K+1) B$ 个 token 会直接拉长单步耗时，导致高并发总吞吐（Goodput）不升反降；同时若任务熵高、草稿接受率低，草稿与调度开销会反噬收益。
- **适用场景**：交互式代码补全、低并发高精度长思考（Reasoning）以及 TPOT SLO 极其严苛的实时对话场景。

### 4.4 分布式与集群层：TP、DP-Attention、EP 与 PD 分离

当单卡显存装不下模型权重，或单实例吞吐与隔离性无法满足业务 SLA 时，优化上升到多卡与集群并行维度。

![大规模分布式推理集群拓扑：全局前缀感知路由、Prefill 算力池、RDMA 分层 KV 传输平面与 Decode MLA DP-Attention 加大 EP 池](./assets/serving-cluster-pd-dp-attn-wide-ep-topology.svg)

#### 1. 张量并行（TP）与序列/上下文并行（CP）

- **架构落点**：模型线性层列/行切分与层内集合通信（NVLink All-Reduce）。
- **核心机制**：TP 将权重矩阵与注意力头均匀切分到机内多卡，每张卡只需存放并读取 $1/\text{TP}$ 的权重与 KV Cache，每层执行两次 All-Reduce 同步激活。长序列 Prefill 下，若注意力头数受限或单卡激活爆显存，可引入上下文并行（CP，如 Ring / Ulysses）沿序列维切分计算。
- **指标归因**：TP **同时降低 TTFT 与 TPOT**（算力并行提速 Prefill，聚合多卡 HBM 带宽提速 Decode）。代价是每层两次同步 All-Reduce 的延迟随卡数上升，且跨节点网络带宽远低于机内 NVLink，因此工业界通常把 TP 严格限制在**单机 NVLink 域内（如 TP ≤ 8）**。
- **适用场景**：单卡放不下权重的大模型，或对单请求 TTFT 与 TPOT 均有强低延迟要求的交互服务。

#### 2. 数据并行（DP）、DP-Attention（面向 MLA）与专家并行（EP，面向 MoE）

- **架构落点**：集群实例路由（如 SGLang Router / vLLM DP）与层内 Attention/FFN 异构切分（详见 [MoE TP 扩展与 EP 并行设计](/post/moe-tp-extend-ep-parallel-design)）。
- **核心机制**：
  - **常规 DP**：多份独立模型副本并行承接不同请求，无卡间同步通信，线性扩展总吞吐。
  - **DP-Attention（专为 MLA 设计）**：DeepSeek-V2/V3 的 MLA 仅缓存单份共享潜向量，若在 Attention 阶段直接做 TP，每张卡都被迫复制一份完整的潜向量 KV Cache，显存与重复计算严重浪费。SGLang 与 vLLM 均采用 Attention 层按请求维做 DP（各卡处理独立子批次、不重复存 KV），到 FFN/MoE 层再切换为 TP 或 EP 协作计算。
  - **专家并行（EP）**：MoE 模型总参数极大但单 token 激活稀疏。EP 将不同路由专家分散到多卡，通过 `All-to-All Dispatch / Combine`（如 DeepEP 低延迟核）路由 token，避免像纯 TP 那样每张卡都参与全部专家的小矩阵乘与通信。
- **指标归因**：三者主攻**系统总吞吐（Goodput）与超大 MoE 集群成本效率**。DP-Attention 省下的 KV 显存能成倍拉高 Decode 并发上限；大规模 EP（配合充足并发与双微批通信重叠）能保持大 MoE 在高吞吐下的平稳 **TPOT**，但极低并发时跨机 All-to-All 延迟会拖慢单请求 **TPOT**，且热点专家负载不均需要在线专家负载均衡（EPLB）配合。
- **适用场景**：大规模高并发在线集群、DeepSeek-V3/R1 或 Qwen-MoE 等大稀疏比 MoE 模型服务。

#### 3. Prefill-Decode 分离（PD Disaggregation）

- **架构落点**：集群级角色切分、全局调度器与高速 KV 传输平面（DistServe, Zhong et al., OSDI 2024；Splitwise, Patel et al., ISCA 2024；vLLM / SGLang Disaggregated Serving）。
- **核心机制**：将集群物理划分为 **Prefill 节点池**与 **Decode 节点池**。Prefill 池按算力最优配置（如小 TP、高计算利用率）专心算完输入 Prompt 并生成首 token，随后通过 RDMA / InfiniBand / NVLink（如 Mooncake、NIXL 等 KV 传输引擎）将生成的 KV Cache 异步传输到选定的 Decode 节点，再由 Decode 池以大批量、高带宽配置（如大 DP-Attention + 大 EP）专注执行自回归解码。
- **指标归因**：**通过物理隔离消除 Prefill 对 Decode 的干扰**，使 **TTFT** 与 **TPOT** 的并行度、批量上限乃至硬件机型可以完全独立调优，在双 SLO 严格约束下显著拉高集群 **Goodput**。
- **落地前提与隐藏代价**：PD 分离并非在所有集群上都更优，工程上必须跨过三道门槛：
  1. **KV 传输带宽门禁**：一次传输耗时 $T_{\text{xfer}} = \text{Bytes}(\text{KV}) / \text{BW}_{\text{net}}$ 会直接叠加到 TTFT 上。若缺乏高速 RDMA/NVLink 互联（或未对 KV 做 MLA/FP8 压缩），传输延迟可能抵消隔离收益；按层流水线传输（Layer-wise KV Transfer）常用来隐藏这部分延迟。
  2. **P/D 实例配比漂移**：业务输入输出长度比（$L_{\text{in}} / L_{\text{out}}$）随时间波动，静态 P/D 节点配比容易造成一侧排队、另一侧空转，需要动态扩缩容或弹性角色切换。
  3. **前缀缓存与路由重构**：传统单实例 RadixCache 依赖请求与计算节点绑定；PD 分离后，Prefill 池与 Decode 池分离，需要全局前缀感知路由把共享前缀路由到同一 Prefill 节点（或挂载分布式三级 KV 缓存池），否则会损失前缀缓存命中率。
- **适用场景**：中大规模在线集群（具备 RDMA/高速互联）、长输入或输入长度波动大、同时考核严格 TTFT 与 TPOT P99 SLO 的核心业务。

---

## 五、优化全景对照表与典型场景调优路径

### 5.1 全栈优化对照总表

将四层架构中的全部 12 项核心技术收束到同一张热力映射图与工程对照表中，便于查阅每项技术的精准落点与代价边界。

![LLM Serving 全栈优化技术按层级对 TTFT、TPOT 与 Goodput 的影响映射图](./assets/serving-optimization-ttft-tpot-map.svg)

| 优化技术 | 所在层级 | 主攻指标 | 次要/反向影响 | 核心物理机制 | 最佳适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Continuous Batching** | 调度运行时 | Goodput ↑↑ | 高负载 Queue TTFT ↓；单步 TPOT 略 ↑ | 迭代级退队与补位，消除静态批气泡 | 全场景默认底座 |
| **Chunked Prefill** | 调度运行时 | Decode P99 TPOT ↓↓ | 长 Prompt TTFT 略 ↑（重复读前缀 KV） | 按固定 token 预算切分 Prefill 与 Decode 混拼 | 单机/小集群长短混杂在线流式服务 |
| **Overlap + CUDA Graph** | 调度运行时 | 低批量 TPOT ↓↓ | 静态工作区占用显存；动态 shape 受限 | 双流隐藏 CPU/D2H 同步，整图消除提交开销 | 小中模型、高帧率低批量 Decode |
| **PagedAttention** | KV 显存层 | Goodput ↑↑ | 间接寻址开销极小；裸延迟基本中性 | 固定块分页映射，消灭预留与外部碎片 | 全场景变长并发 Serving |
| **Prefix / Radix Cache** | KV 显存层 | **TTFT ↓↓** | 需 Cache-Aware 路由保命中；TPOT 中性 | 块哈希或基数树跨请求复用已算前缀 KV | 多轮对话、System Prompt、RAG、Agentic |
| **GQA / MLA + FP8 KV** | KV 显存层 | 长序列 TPOT ↓↓、Goodput ↑↑ | 需验证长上下文检索精度 | 压低单 token KV 字节数与 HBM 读写量 | 长上下文（32K–128K+）、显存受限集群 |
| **W4A16（AWQ / GPTQ）** | 计算解码层 | 低中批量 **TPOT ↓↓** | 算力受限 Prefill 反量化可能略拖 TTFT | 权重存储与搬运减至 1/4，释放 HBM 带宽 | 单卡/小并发低延迟部署、显存紧缺 |
| **W8A8（FP8 / INT8）** | 计算解码层 | **TTFT ↓↓**、Goodput ↑↑ | 激活离群值需平滑或块级缩放保精度 | 启用 2× 峰值低精度 Tensor Core + 权重减半 | Hopper/Blackwell 数据中心全栈高吞吐 |
| **FlashAttn / FlashDec** | 计算解码层 | TTFT ↓↓、长序列 TPOT ↓ | 依赖硬件架构核函数适配 | 片上 SRAM 分块去 HBM 落盘 + Split-KV 并行 | 全场景标配，长上下文与小批 Decode 必选 |
| **Speculative / MTP** | 计算解码层 | 低中批量 **TPOT ↓↓** | 高并发算力受限时吞吐反降；依赖接受率 | 一次前向并行验证 $K+1$ 候选，提高算术强度 | 低并发强 TPOT SLO、代码补全、长思考 |
| **TP（机内 NVLink）** | 分布式集群 | **TTFT ↓** + **TPOT ↓** | 每层 2 次 All-Reduce 延迟；不宜跨机 | 切分权重与 KV 聚合多卡算力与 HBM 带宽 | 单卡放不下的大模型、低延迟单请求 |
| **DP / DP-Attn / EP** | 分布式集群 | **Goodput ↑↑** | 极低并发时跨机 EP 通信抬高 TPOT；需 EPLB | 无冗余 KV 副本 + 专家稀疏并行扩展容量 | 大规模高并发集群、DeepSeek/Qwen 大 MoE |
| **PD Disaggregation** | 分布式集群 | **TTFT & TPOT 双 SLO ↑↑** | 强依赖 RDMA/KV 带宽、P/D 动态配比与路由 | 物理隔离算力池与带宽池，独立选并行度 | 高速互联中大集群、严苛双 SLO、长输入波动 |

### 5.2 四类典型业务场景的参数与架构选型

在真实集群落地时，往往是多项技术按瓶颈顺序组合联动，而非单点堆砌。以下四类典型负载给出了可直接对照的起点组合：

1. **Agentic 多步循环 / 多轮长前缀对话（极高前缀重叠、长输入短中输出）**：
   - **主瓶颈**：重复 System Prompt 与历史工具调用轨迹推高 Prefill 算力与 TTFT。
   - **推荐组合**：`Prefix Cache / RadixAttention` + `Cache-Aware Router`（将同一会话哈希粘滞到同实例）+ `Chunked Prefill`（护住同机 Decode 尾延迟）+ `FP8 W8A8`（加快未命中后缀的 Prefill）。规模扩大且具备 RDMA 后，进一步演进为带分布式 KV 缓存池的 `PD 分离`。
2. **交互式代码补全 / 实时低延迟助手（严苛 TPOT SLO、低中并发）**：
   - **主瓶颈**：小批量 Decode 受限于权重 HBM 带宽与 Host 启动开销。
   - **推荐组合**：机内 `TP`（聚合带宽）+ `CUDA Graph` + `Overlap Scheduling` + `W4A16`（或 Hopper `FP8`）+ `MTP / Speculative Decoding`（代码场景接受率通常显著高于开放闲聊，TPOT 收益最大）。
3. **离线批量评估 / 合成数据生成（高并发、无严格实时 TTFT 约束、成本敏感）**：
   - **主瓶颈**：如何把单位 GPU 小时输出 token 成本压到最低。
   - **推荐组合**：关闭或慎用投机解码（高批量下已进入算力受限区），拉满 `PagedAttention` + `Continuous Batching` 并发，启用 `FP8 W8A8 + FP8 KV` 扩大有效 batch size，集群层面优先用纯 `DP`（Dense 模型）或 `DP-Attention + 大 EP`（大 MoE）替代过大 TP，减少无谓的 All-Reduce 通信占比。
4. **超大 MoE 长思考模型在线服务（数百 B 总参、小激活、长输出 $L_{\text{out}} > 2000$）**：
   - **主瓶颈**：显存装下全部专家权重、长输出 KV 容量膨胀，以及跨卡 All-to-All 通信与专家热度倾斜。
   - **推荐组合**：`PD 分离`——Prefill 池采用适中 TP/EP 快速消化长输入并压缩 TTFT；Decode 池采用 `DP-Attention（MLA）+ 大 EP（配合低延迟 All-to-All 与双微批通算重叠）+ 在线 EPLB`，在中等并发下叠加原生 `MTP` 进一步压低长思维链的 TPOT。

### 5.3 线上瓶颈排查的五类隐藏开销

即便理论 Roofline 与参数组合看起来合理，线上压测仍常出现「单算子很快、端到端吞吐上不去」的现象。使用 PyTorch Profiler 或 Nsight Systems 抓完整步时间线时，优先核查五类隐藏开销：

1. **Host-bound 调度空泡**：时间线上 GPU 流出现大量规律性微秒级空白，同时 CPU 主线程满载。根因通常是未启用 CUDA Graph、未开启 Overlap Scheduling，或同步 `.item()` / `.tolist()` 提前打断异步发射。
2. **集合通信慢卡等待（Straggler）**：All-Reduce 或 All-to-All 核耗时远高于理论带宽上限，某一张卡晚到导致全组空等。常见于 MoE 专家负载倾斜、不同 DP rank 的 batch size 不均，或机器后台进程/散热降频。
3. **未重叠的通信/计算气泡**：开启 EP 或 TP 后，通信流与计算流严格串行执行，缺少微批（Two-Batch Overlap）或通算融合切分。
4. **隐式 H2D / D2H 同步拷贝**：每步构造 `positions`、`slot_mapping`、`block_tables` 时未启用 `pin_memory=True` 与 `non_blocking=True`，导致默认的阻塞传输拖停整条 CUDA 流。
5. **多流硬件资源竞争**：人为开启过多并发流（如额外传输流与主计算流并发）却共享有限的 SM 或 HBM/DMA 引擎，高负载下互相挤兑反而拉长关键路径。

排查时坚持**先定指标（慢的是 TTFT、P99 ITL 还是 Goodput）→ 抓全局时间线分账（计算 / 访存 / 通信 / Host 调度四分法）→ 定点施治并复测吞吐-时延帕累托曲线**，避免把「未验证的单一经验公式」直接套用到异构负载上。

---

## 参考文献

1. GeeeekExplorer. **[nano-vllm: A Lightweight vLLM Implementation Built from Scratch](https://github.com/GeeeekExplorer/nano-vllm)**. GitHub (`bb823b3`, 2026-04-26). — 本文第 1、2 节单循环调度器、Chunked Prefill、链式哈希 `BlockManager` 与 CUDA Graph 捕获逻辑的直接源码核验来源。
2. SGLang Team. **[mini-sglang: A Minimalist Implementation of SGLang](https://github.com/sgl-project/mini-sglang)**. GitHub (`9a91cfa`, 2026-05-17). — 本文第 1 节多进程解耦（API / Tokenizer / Scheduler / Detokenizer）与双 CUDA Stream `overlap_loop` 的直接源码核验来源。
3. Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. **[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)**. USENIX OSDI, 2022. — 提出迭代级调度（Continuous Batching）与选择性批处理的奠基论文。
4. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**. ACM SOSP / arXiv:2309.06180, 2023. — vLLM 与 PagedAttention / Paged KV Cache 显存管理的原始论文。
5. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. **[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)**. NeurIPS 2024 / arXiv:2312.07104. — 提出 RadixAttention 基数树前缀缓存与零开销调度架构的原始论文。
6. Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee. **[Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310)**. USENIX OSDI / arXiv:2403.02310, 2024. — 系统分析 Prefill-Decode 干扰并提出 Chunked Prefill 混合批调度的核心文献。
7. Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. **[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)**. USENIX OSDI / arXiv:2401.09670, 2024. — 提出 Goodput 定义与 PD 分离按阶段独立并行配置的代表性工作。
8. Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. **[Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://arxiv.org/abs/2311.18677)**. ACM/IEEE ISCA / arXiv:2311.18677, 2024. — 从集群硬件配比与 KV 传输维度探讨 Prefill/Decode 阶段分离的同期系统工作。
9. Kan Zhu, Yufei Gao, Yilong Zhao, Liangyu Zhao, Gefei Zuo, Yile Gu, Dedong Xie, Tian Tang, Qinyu Xu, Zihao Ye, Keisuke Kamahori, Chien-Yu Lin, Ziren Wang, Stephanie Wang, Arvind Krishnamurthy, and Baris Kasikci. **[NanoFlow: Towards Optimal Large Language Model Serving Throughput](https://arxiv.org/abs/2408.12757)**. USENIX OSDI / arXiv:2408.12757, 2024. — 系统剖析大批量 Serving 的硬件资源重叠与重叠调度设计。
10. Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. **[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)**. MLSys 2024 / arXiv:2306.00978. — W4A16 仅权重量化压低低批量 Decode HBM 访存的代表性方法。
11. Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. **[SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)**. ICML 2023 / arXiv:2211.10438. — 迁移激活离群值以实现高效 W8A8 量化计算的代表性工作。
12. Yaniv Leviathan, Matan Kalman, and Yossi Matias. **[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)**. ICML 2023 / arXiv:2211.17192. — 提出无损草稿-验证投机解码、降低内存受限 Decode TPOT 的奠基论文。
13. vLLM Team & SGLang Team. **[vllm-project/vllm](https://github.com/vllm-project/vllm)** (`91fbadf`) & **[sgl-project/sglang](https://github.com/sgl-project/sglang)** (`333e4e1`). GitHub, 2026-12-22. — 工业级 V1 引擎架构、DP-Attention、EP 与 PD 分离机制核验仓库。
