---
title: "LLM 推理引擎架构与 TTFT/TPOT 分层优化"
subtitle: "对照 nano-vLLM 与 mini-SGLang 极简源码，结合 Roofline 物理约束归因调度、显存、计算与集群层优化"
date: "2026-12-23"
updated: "2026-12-29"
category: "inference"
keywords: ["vLLM", "SGLang", "KV Cache", "PD 分离", "连续批处理"]
summary: "大型开源推理引擎包含大量后端适配与插件封装，直接阅读源码较难看清主执行路径。本文对照 nano-vLLM 与 mini-SGLang 两套极简实现，说明调度器、Paged KV 池、双流重叠调度与 CUDA Graph 的协同过程，并结合 Prefill 与 Decode 的 Roofline 约束，按调度、显存、计算与集群四层分析主流优化对 TTFT、TPOT 与 Goodput 的影响。"
featured: false
---

直接阅读 vLLM 或 SGLang 主干仓库时，多后端适配、分布式控制面与插件层常常盖住推理引擎的基本执行路径。先阅读千行级的教学实现，再逐层放回硬件物理边界和集群拓扑，更容易看清每项推理优化究竟改写了哪一段耗时。

本文的代码结构与调度细节均核验自上游主干源码：[`GeeeekExplorer/nano-vllm`](https://github.com/GeeeekExplorer/nano-vllm)（`bb823b3`，2026-04-26，已包含 PR #218 的 Chunked Prefill 重构）、[`sgl-project/mini-sglang`](https://github.com/sgl-project/mini-sglang)（`9a91cfa`，2026-05-17）、[`vllm-project/vllm`](https://github.com/vllm-project/vllm)（`91fbadf`，2026-12-22）与 [`sgl-project/sglang`](https://github.com/sgl-project/sglang)（`333e4e1`，2026-12-22）。

全文按三部分展开。第一、二节对比 `nano-vLLM` 的单循环同步架构与 `mini-SGLang` 的多进程双流重叠架构，说明请求从接入到流式输出的数据路径。第三节用 Roofline 与时延构成说明 TTFT、TPOT（ITL）与 Goodput 的硬件边界，并解释 Prefill 与 Decode 混跑为何引发队头阻塞。第四、五节按调度运行时、KV Cache 显存、计算量化解码与分布式集群四层，归因每项优化的作用位置、目标指标、反向代价与适用场景。

---

## 一、从最小推理引擎看 Serving 架构：nano-vLLM 与 mini-SGLang

### 1.1 请求在 Serving 栈中的端到端路径

一条在线生成请求从客户端发出到流式返回结束，依次经过六个阶段：

1. 网关或前端 API Server 接收 OpenAI 兼容的 `/v1/chat/completions` 请求，校验参数并路由到目标实例。
2. Tokenizer 将输入文本编码为 `input_ids`，封装为请求对象送入调度器的等待队列。
3. Scheduler 在每个执行步（step）按并发上限与 token 预算挑选待运行请求，查询前缀缓存命中长度，并从显存池分配物理 KV 块。
4. 执行引擎并行计算所有未命中前缀的输入 token，写入对应 KV 槽位并采样首字。客户端收到第 1 个输出 token 的累计耗时即为 **TTFT（Time to First Token）**。
5. 请求转入运行队列后，每一步只把上一轮生成的 1 个 token 送入前向传播，读取全部历史 KV Cache、追加新 KV 并采样下一个 token。相邻输出 token 的平均间隔为 **TPOT（Time per Output Token）**，单步间隔常记为 **ITL（Inter-Token Latency）**。
6. Detokenizer 将新 token ID 增量解码为文本片段并通过 SSE 推送给客户端。触发 EOS 或达到 `max_tokens` 后，引擎释放页表槽位，并按驱逐策略决定是否保留前缀 KV 块供后续请求复用。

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

无论是千行教学引擎还是数十万行工业引擎，架构演进都围绕同一个目标：将 CPU 侧的分词、调度和进程通信与 GPU 侧的矩阵计算和显存访问解耦，避免计算单元空等主机。

### 1.2 nano-vLLM：单循环同步引擎的最小实现

`GeeeekExplorer/nano-vllm`（`bb823b3`）用紧凑的 Python 代码复刻了 vLLM 的核心数据路径。整个引擎由 `LLMEngine`、`Scheduler`、`BlockManager` 与 `ModelRunner` 四个类构成。

`LLMEngine` 是入口与协调器，在主进程内持有分词器、`Scheduler` 与 Rank 0 的 `ModelRunner`。开启张量并行（TP）时，`__init__` 通过 `multiprocessing("spawn")` 拉起其余 `TP - 1` 个工作进程，并用 `SharedMemory` 和 `Event` 将 Rank 0 的方法调用广播到各卡。

`Scheduler` 是双队列调度器，维护受 `max_num_seqs` 与 `max_num_batched_tokens` 约束的 `waiting` 和 `running` 两个 `deque`。每轮 `step()` 先从 `waiting` 调度 Prefill（支持单条队首长请求的 Chunked Prefill），无待处理 Prefill 时再调度 `running` 队列做 Decode。

`BlockManager` 管理分页块与前缀缓存。它以固定 `kvcache_block_size`（默认 256 token）切分物理块，用引用计数 `ref_count` 追踪共享状态，并借助链式 `xxhash.xxh64` 维护 `hash_to_block_id` 索引实现自动前缀复用。

`ModelRunner` 负责显存预分配与前向执行。初始化阶段它依次调用 `warmup_model()`、`allocate_kv_cache()` 与 `capture_cudagraph()`，根据剩余显存划出一整块 6 维物理 KV 池，再针对 Decode 批量档位 `[1, 2, 4, 8, 16, ..., <= 512]` 共享同一内存池捕获 CUDA Graph。

`nano-vLLM` 的每次 `LLMEngine.step()` 按严格同步顺序运行。调度器先组装批次，`ModelRunner.call("run", seqs, is_prefill)` 执行前向与采样并通过 `.tolist()` 阻塞回传 CPU token 列表，最后 `Scheduler.postprocess()` 更新序列状态并计算满块哈希。这种单循环写法清晰易读，但在小批量 Decode 场景下，GPU 必须等待 CPU 完成采样回传、Python 后处理与下轮调度，产生明显的 Host-bound 空泡。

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

`sgl-project/mini-sglang`（`9a91cfa`）保持了较小的代码体积，同时直接沿用了与上游 SGLang 同源的多进程与异步流水线设计（见 `python/minisgl/server/launch.py` 与 `scheduler/scheduler.py`）。

#### 进程职责分离（绕过 Python GIL）

启动时 `launch_server` 拉起四类独立进程：FastAPI `API Server`、多个 `Tokenizer Worker`、每个 TP Rank 一个 `Scheduler Worker` 以及独立的 `Detokenizer Worker`。每个 `Scheduler Worker` 内部持有 `Engine`、`TableManager`、`CacheManager`、`PrefillManager`、`DecodeManager` 与 `GraphRunner`。控制消息与采样结果通过 ZeroMQ（ZMQ）异步传递，防止分词或 JSON 序列化阻塞 GPU 调度循环。

#### 多注意力后端与页表分离

`Engine` 在 GPU 上预分配按 32 字节对齐的二维定长 `page_table` 与 `token_pool`。它还支持为 Prefill 与 Decode 分别指定注意力后端。例如在 Hopper GPU 上默认使用 `fa,fi`（FlashAttention-3 跑 Prefill、FlashInfer 跑 Decode），在 Blackwell 上自动选用 TensorRT-LLM FMHA。

#### 零开销 CPU-GPU 重叠调度（Overlap Scheduling）

双流重叠是 `mini-SGLang` 相比 `nano-vLLM` 最关键的架构改进。调度器创建独立的元数据准备流 `self.stream`，与引擎计算流 `self.engine.stream` 分离。在第 $t$ 步，CPU 调度完 `batch_t` 后立即在 `engine.stream` 异步下发前向与采样，将采样结果 `next_tokens_gpu` 直接写回 GPU 驻留的 `token_pool`，并挂起异步 D2H 拷贝和 `copy_done_event`。CPU 不等待第 $t$ 步结束，立即调用 `_process_last_data(last_data)` 同步并处理第 $t-1$ 步的结果，完成宿主状态更新、请求回收与 ZMQ 输出推送。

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

下面这段提炼自 `sgl-project/mini-sglang`（`9a91cfa`，`scheduler/scheduler.py`）的核心循环展示了双流重叠如何隐藏 CPU 调度与 D2H 同步开销：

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

因为 `next_tokens_gpu` 在 GPU 上直接写入 `self.token_pool[output_mapping]`，发射下一轮 `batch_{t+1}` 时无需等待 CPU 读出上一轮采样结果。CPU 后处理、ZMQ 通信与 GPU 计算因此并行推进。重叠调度下，某条请求可能在第 $t-1$ 步已输出 EOS，却已被提前排入第 $t$ 步执行。`_process_last_data` 因此通过 `self.finished_reqs` 集合防止重复释放资源，并配合 `cache_manager.lazy_free_region()` 延迟回收物理页。

![mini-SGLang 双 CUDA Stream 零开销重叠调度时间线：CPU 线程、self.stream 元数据流与 engine.stream 计算流在 t-1、t、t+1 步并行及防双重释放机制](./assets/minisgl-dual-stream-overlap-timeline.svg)

### 1.4 极简引擎对比与生产框架的架构差异

将两套教学引擎的架构与上游工业框架（vLLM V1 与 SGLang）并列对照，可以看到核心抽象如何向大规模在线服务扩展：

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
> 在 vLLM V1 架构中，前端 `AsyncLLM` 进程与后端 `EngineCore` 进程同样通过 ZMQ 解耦。调度器不再区分独立的 Prefill 和 Decode 阶段，而是统一按「每条请求本步分配多少待算 token」调度混合批。

---

## 二、调度状态机与 Paged KV Cache 生命周期

### 2.1 Prefill 优先、Chunked Prefill 与尾部抢占

调度器每一步都在同时满足两个约束：**算力与 token 预算约束**（`max_num_batched_tokens`）和 **KV 显存容量约束**（可用物理块数）。在 `nano-vLLM`（`bb823b3`）的 `Scheduler.schedule()` 中，一条请求依次经历 `Waiting` → `Prefill / Chunked` → `Running (Decode)` → `Finished` 四个状态，并在空闲块耗尽时触发抢占回退。

![请求调度状态机与 Paged KV Cache 块池及链式前缀哈希复用示意图](./assets/serving-scheduler-and-paged-kv-lifecycle.svg)

对照上游源码，核心调度与抢占逻辑如下：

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

这段调度循环包含三个关键工程细节。

第一，显存不足时调度器采用尾部抢占（LIFO）而非队首抢占。当 Decode 请求跨过块边界（`len(seq) % block_size == 1`）却没有空闲块时，调度器弹出 `running` 队尾最晚进入的请求，释放其全部物理块并插回 `waiting` 队首（`waiting.appendleft`）。优先让已生成大量 token 的老请求尽快结束并归还显存，可以避免所有请求互相阻塞并陷入活锁。

第二，抢占后的恢复存在重算（Recompute）与换出（Swap）的权衡。`nano-vLLM` 直接丢弃被抢占请求的 KV 块，恢复时重新执行 Prefill。早期 vLLM 支持将 KV 换出到 CPU 内存，但 PCIe 带宽的增长慢于 GPU 算力，在中小上下文下重算往往比 D2H 与 H2D 换出更快，因此 vLLM V1 默认也以重算为主。

第三，Prefill-first 策略会带来尾延迟抖动。只要 `waiting` 队列有足够的新请求且能分配到物理块，Prefill 就会连续抢占 GPU 时间片，拉长在途 Decode 请求的步间延迟。这也是第四节讨论 Chunked Prefill 混合批与 PD 分离的直接动机。

### 2.2 逻辑块表、物理 KV 池与链式前缀哈希

如果按最大长度 `max_model_len` 为每条请求连续预留 KV 张量，大量显存会浪费在未生成的预留区和外部碎片上。PagedAttention（Kwon et al., SOSP 2023）借用操作系统的虚拟内存分页思想，在引擎初始化时一次性分配固定块长的物理池：

$$
\text{KV Pool Shape} = \left[2,\; L,\; N_{\text{blk}},\; B_s,\; \frac{H_{kv}}{\text{TP}},\; d_h\right]
$$

其中 $2$ 对应 Key 与 Value，$L$ 为层数，$N_{\text{blk}}$ 为预分配物理块总数，$B_s$ 为单块 token 数（block size 或 page size），$H_{kv}$ 为 KV 头数，$d_h$ 为单头维度。单块 KV 占用字节数为：

$$
\text{Bytes}_{\text{blk}} = 2 \cdot L \cdot B_s \cdot \frac{H_{kv}}{\text{TP}} \cdot d_h \cdot b_{\text{elem}}
$$

其中 $b_{\text{elem}}$ 为元素字节数（FP16 与 BF16 为 2 字节，FP8 与 INT8 为 1 字节）。每条请求只需保存轻量的逻辑块表 `seq.block_table`（物理 `block_id` 列表）。内部碎片被严格限制在每条序列最后一个未满块内，平均浪费不足 $0.5 B_s$ 个 token。

在分页池上增加**链式哈希**与**懒淘汰（Lazy Eviction）**，即可零拷贝实现自动前缀缓存（Automatic Prefix Caching，APC）。`nano-vLLM`（`bb823b3`，`block_manager.py`）的核心实现如下：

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

这套前缀缓存依赖两个机制。第一是链式哈希绑定完整前缀。第 $i$ 个满块的哈希定义为 $h_i = \operatorname{xxh64}(h_{i-1}, \text{tokens}_i)$，命中检查时同时逐 token 比对 `block.token_ids == token_ids` 以防哈希碰撞。只有前面全部块的内容完全一致，当前块才能复用。

第二是释放不清空、分配时再驱逐。请求结束调用 `_deallocate_block` 时，引擎把 `ref_count == 0` 的物理块追加到 `free_block_ids` 队尾，不清除其 `hash` 与显存 KV 数据。只要下一条请求在该块被队头弹出覆写前命中该哈希，引擎就直接把它从 `free_block_ids` 移回活跃集合并置 `ref_count = 1`。如果需要更细粒度（按 token 或变长边）的多分支复用与可插拔驱逐策略，可以采用 SGLang 的 RadixAttention（详见 [SGLang RadixAttention 与 Radix KV Cache 原理与实现](/post/sglang-radix-kv-cache)）。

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

批次进入执行引擎后，注意力层需要解决两个索引问题：新算出的 K/V 写到物理池的哪个位置，以及 Attention 算子如何读出非连续的历史 K/V。

写入阶段依赖 `slot_mapping`。执行器把每个待计算 token 的逻辑位置 $p$ 映射为物理池展平槽位索引 $\text{slot} = \text{block\_table}[\lfloor p / B_s \rfloor] \cdot B_s + (p \bmod B_s)$。进入 Attention 之前，轻量 Triton 或 CUDA 核（如 `store_kvcache_kernel`）按 `slot_mapping` 将新 K/V 并行散写进物理 KV 池。

读取阶段依赖 `block_tables`（或 `page_table`）。在 Decode 阶段或命中前缀缓存的 Prefill 阶段，执行器将二维 `block_tables`（短序列补 `-1`）和各序列真实长度 `context_lens` 传给 `flash_attn_with_kvcache` 或 FlashInfer 分页核。核函数在片上按页表间接寻址加载历史 K/V。

Decode 阶段每步只计算 $B$ 个 token，单个算子在 GPU 上可能只跑几微秒。如果由 Python 与 CUDA Runtime 逐个提交几十层、数百个小核，主机下发开销可能达到数毫秒。为此，`nano-vLLM` 与 `mini-SGLang` 在启动时针对离散批量档位（如 `1, 2, 4, 8, 16, 32, ...`）预分配静态输入缓冲并捕获整网 Decode CUDA Graph。推理时，实际批量 $b$ 拷贝到大于等于 $b$ 的最近档位缓冲，多余槽位的 `slot_mapping` 填 `-1` 或指向 `dummy_req` 的哑页以避免污染缓存，随后单次 `graph.replay()` 发射整网算子。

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
> 捕获多档位 CUDA Graph 时（见 `nano-vLLM` 的 `capture_cudagraph`），应按批量**从大到小**顺序捕获并共享同一个 `graph_pool`。最大批量先向显存池申请峰值工作区，后续小批量全部复用该池内存，避免多张图重复占用显存。

---

## 三、推理性能的硬件物理边界：TTFT、TPOT 与 Goodput

看清引擎执行路径后，可以用硬件物理约束审视推理指标。许多调优失误都源于混淆了算力受限与访存受限两个工作区，或者把提升总吞吐误当成降低单请求延迟。

### 3.1 Prefill 与 Decode 的 Roofline 分化

对任意 GPU 算子，**算术强度（Arithmetic Intensity）**定义为单位字节 HBM 访存对应的浮点计算量：

$$
I = \frac{\text{FLOPs}}{\text{Bytes}} \quad (\text{FLOP/Byte})
$$

硬件峰值算力 $P_{\text{peak}}$（如 FP16/BF16 Tensor Core TFLOP/s）与 HBM 显存带宽 $\text{BW}_{\text{HBM}}$（TB/s）之比决定了**屋脊拐点（Ridge Point）**：

$$
I_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{HBM}}}
$$

以 H100 SXM（BF16 稠密峰值约 $989\ \text{TFLOP/s}$，HBM3 带宽约 $3.35\ \text{TB/s}$）为例，$I_{\text{ridge}} \approx 295\ \text{FLOP/Byte}$。算子可达性能受限于 $\min(P_{\text{peak}},\; I \cdot \text{BW}_{\text{HBM}})$。当 $I < I_{\text{ridge}}$ 时算子处于**访存带宽受限区（Memory-Bandwidth-Bound）**，计算单元空转等待数据。当 $I > I_{\text{ridge}}$ 时算子处于**算力受限区（Compute-Bound）**。

![Prefill 与 Decode 在 Roofline 模型中的工作区分化及 TTFT/TPOT 时延构成](./assets/prefill-ttft-vs-decode-tpot-roofline.svg)

观察 Transformer 线性层 $Y = X W$（输入 $X \in \mathbb{R}^{M \times K}$，权重 $W \in \mathbb{R}^{K \times N}$，元素字节数 $b_w$）在两个阶段的算术强度差异。

在 Prefill 阶段，矩阵乘具有较大的 $M = B \cdot L_{\text{in}}$，每次加载的权重 $W$ 由全部 $M$ 个输入 token 复用。忽略较小的激活读写，算术强度近似为：

$$
I_{\text{linear}} = \frac{2 M K N}{b_w (K N + M K + M N)} \approx \frac{2 M}{b_w} \quad (M \ll K, N)
$$

只要单步批处理 token 数 $M$ 达到数百（BF16 下 $b_w = 2$，只需 $M > I_{\text{ridge}} \approx 300$），线性层就会越过拐点进入算力受限区。长序列下 Attention 的计算量还按 $O(L_{\text{in}}^2 d)$ 增长，进一步巩固了 Prefill 的算力受限特征。

在 Decode 阶段，每条请求每步只送入 1 个新 token，矩阵乘退化为小 $M = B$ 的 GEMV 或瘦 GEMM。当 $B = 1$ 且权重为 BF16 时，$I_{\text{linear}} \approx 2 \cdot 1 / 2 = 1\ \text{FLOP/Byte}$，比 $I_{\text{ridge}}$ 低两个数量级以上。同时，Decode 注意力层必须完整读出长度为 $S$ 的历史 KV Cache。单头注意力对每个历史 token 只做约 $4 d_h$ 次乘加，却要搬运 $2 b_{\text{kv}} d_h$ 字节。**即使增大 batch size $B$，标准 MHA/GQA Attention 的 KV 访存算术强度仍停留在常数级（GQA 组大小 $g$ 倍），不会随 $B$ 线性上升。**

> [!IMPORTANT]
> **瓶颈会随负载区间迁移**：低批量 Decode 通常受限于模型权重的 HBM 带宽。随着 batch size $B$ 扩大或上下文 $S$ 增至数万 token，权重读取被摊薄，KV Cache 访存或 MoE 跨卡通信会成为主要瓶颈。当 $B$ 超过硬件拐点（例如数百并发配合 GQA 或 MLA）后，线性层本身也会进入算力受限区。

### 3.2 TTFT、TPOT 与端到端时延构成

将硬件边界映射到业务 SLA，在线服务通常关注四项互相制约的指标。

#### 1. TTFT（Time to First Token，首字延迟）

TTFT 是请求抵达服务到返回第 1 个输出 token 的总耗时：

$$
\text{TTFT} = T_{\text{queue}} + T_{\text{tok}} + T_{\text{prefill}}(L_{\text{in}} - L_{\text{hit}}) + T_{\text{sched}}
$$

其中 $L_{\text{hit}}$ 为前缀缓存命中长度。轻负载下，TTFT 由未命中部分的 Prefill 算力耗时主导。高并发下，排队等待 $T_{\text{queue}}$ 往往超过计算时间成为主因。

#### 2. TPOT（Time per Output Token）与 ITL（步间延迟）

TPOT 度量首字之后的平均单 token 生成延迟：

$$
\text{TPOT} \approx \frac{\text{Bytes}(W_{\text{active}}) + B \cdot \text{Bytes}(\text{KV}_{\text{read}})}{\text{BW}_{\text{HBM, eff}}} + T_{\text{comm}} + T_{\text{host}}
$$

其中 $W_{\text{active}}$ 是单步实际读取的激活参数（对 MoE 模型是本批路由命中的专家权重并集，而非总参数），$T_{\text{comm}}$ 为 TP/EP 集合通信耗时，$T_{\text{host}}$ 为框架调度与核函数下发开销。平均 TPOT 会掩盖偶发停顿，流式交互体验往往取决于 **P99 ITL**。

#### 3. 端到端时延（E2E Latency）

生成 $L_{\text{out}}$ 个输出 token 的总耗时满足：

$$
T_{\text{E2E}} = \text{TTFT} + (L_{\text{out}} - 1) \cdot \text{TPOT}
$$

**TPOT 并不等同于端到端体验。**在分类、抽取、路由判别等短输出场景（$L_{\text{out}} \approx 5\text{–}30$），TTFT 占 E2E 耗时的大头。在长思维链推理、代码生成或长文写作场景（$L_{\text{out}} > 1000$），TPOT 主导总时长。调优前应先统计真实业务的输入输出长度分布。

#### 4. 系统吞吐与有效吞吐（Goodput）

原始吞吐常以输出 tokens/s（TPS）或 QPS 衡量，硬件单 token 成本近似满足 $\text{Cost/token} \propto \frac{N_{\text{GPU}} \cdot C_{\text{GPU/h}}}{\text{TPS}_{\text{out}} \cdot 3600}$。脱离时延约束讨论吞吐容易误导决策：把批量推到显存上限可以提高总 TPS，却可能让 TPOT 翻倍并超出 SLO。DistServe（Zhong et al., OSDI 2024）将**同时满足 TTFT 与 TPOT SLO 约束下的最大有效请求率或吞吐**定义为 **Goodput**，作为容量规划与架构选型的主要依据。

下面的解析模型将上述时延构成量化为可执行代码，方便在压测前估算瓶颈落点：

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

### 3.3 为什么朴素混跑会同时恶化 TTFT 与 TPOT

当同一批 GPU 按传统方式混跑 Prefill 和 Decode 时，两阶段的硬件冲突会直接放大尾延迟。

第一类冲突是 Prefill 对 Decode 的队头阻塞（Generation Stall）。一批正在以每步 15–30 ms 输出的 Decode 请求，一旦在 Prefill-first 调度下遇到一条 8K 或 32K 的新 prompt，GPU 会被整块 Prefill 独占数百毫秒甚至数秒。所有在途 Decode 请求的步间延迟 ITL 随之骤增，流式输出出现明显停顿。

第二类冲突是 Decode 对 Prefill 的排队阻塞与并行配置失配。如果改为 Decode 优先或提高 Decode 并发，新到达的 Prefill 请求就会排队，TTFT 随之恶化。两阶段的最优并行配置也不一致。Prefill 受限于算力，通常只需适中 TP 即可跑满单机算力，盲目增加 TP 只会增加通信开销。Decode 受限于带宽与显存容量，在大 MoE 或高并发场景下常需要大 EP 或独立的大批量并发来控制成本。混跑迫使两阶段共用同一套并行度与批量上限，两边都只能落在次优点。

---

## 四、主流 Serving 优化分层归因：TTFT、TPOT 与 Goodput

为了区分不同层面的优化边界，下文按**调度与运行时层 → KV Cache 与显存层 → 计算量化与解码层 → 分布式集群层**自顶向下说明主流方法。每项技术均明确架构落点、对 TTFT、TPOT 与吞吐的作用、反向代价以及适用场景。

### 4.1 调度与运行时层：Continuous Batching、Chunked Prefill 与 Overlap

这一层不改模型数学与权重精度，重点消除 GPU 计算空泡与阶段间互相抢占。

![朴素混跑、Chunked Prefill 混合批与 PD 分离执行时间线对比](./assets/chunked-prefill-vs-pd-disaggregation-timeline.svg)

#### 1. Continuous Batching（迭代级调度）

Continuous Batching 作用于 Scheduler 核心循环（Orca, Yu et al., OSDI 2022）。它取消了静态批（Static Batching）中「等待整批最长请求结束才释放槽位」的限制，将调度粒度细化到单个 iteration（步）。每步结束后，已输出 EOS 的请求立即退出并释放 KV 块，等待队列中的新请求在下一步直接补入空位。

这一机制消除了短请求等待长请求造成的计算与显存空泡，显著提升 **Goodput 与系统吞吐**，并通过缩短队列积压间接改善高负载下的 **Queueing TTFT**。它不会直接缩短单条请求在解码期的物理 **TPOT**，因为批量增大后单步耗时会略有上升。该技术适用于几乎所有在线与离线 LLM 服务（输入输出长度方差越大收益越高），现已是 vLLM、SGLang 与 TensorRT-LLM 的默认机制。

#### 2. Chunked Prefill（混合批调度）

Chunked Prefill 作用于 Scheduler 预算分配器与 Attention 混合前向路径（Sarathi-Serve, Agrawal et al., OSDI 2024）。调度器设定单步总 token 预算 $B_{\text{tok}}$（如 2048 或 4096），先将所有活跃 Decode 请求放入本步（每条占 1 token），再用剩余预算把等待队列里的长 prompt 切分成块（chunk）拼入同一前向批次。这样既利用了 Decode 阶段的富余算力完成 Prefill 矩阵乘，又把单步耗时控制在可预测的上界内。

它的主要收益是**大幅压低 Decode 的 P99 ITL 与 TPOT 尖峰**，同时降低长上下文 Prefill 的瞬时激活显存峰值并提高稳态吞吐。代价是存在明确的 **TTFT 与 TPOT 权衡**：长 prompt 被拆成 $K$ 步执行，总 Prefill 时间会拉长，且第 $k$ 个 chunk 的注意力计算需要重新从 HBM 读取前 $k-1$ 个 chunk 写入的 KV Cache（总 KV 读取量随分块数呈 $O(K^2)$ 增长）。如果 chunk 切得过小（例如 `< 256` token），长 prompt 的 TTFT 与显存带宽效率都会明显下降。它最适合单机或小集群混合部署、长短 prompt 混杂且对在线流式 TPOT 稳定性敏感的对话与 Agent 服务。

#### 3. Zero-Overhead Overlap Scheduling 与 CUDA Graph

这两项优化作用于 Scheduler 主循环与 `ModelRunner` / `GraphRunner`（SGLang v0.4、`mini-SGLang`、NanoFlow, Zhu et al., arXiv:2408.12757）。CUDA Graph 将整网 Decode 小算子录制成单次图重放，省去数百次逐算子提交延迟。Overlap Scheduling 用双 CUDA Stream 与延迟 1 步后处理，把 Python 调度、KV 页表更新、D2H 同步和 ZMQ 通信隐藏在 GPU 计算窗口之后。

两者直接缩减时延公式中的 $T_{\text{host}}$，有效降低**中小批量下的 Decode TPOT** 并缓解低并发下的 Host 调度瓶颈。模型越小或单卡速度越快，Host 开销占比越高，收益也越明显。对大算力耗时的长 prompt **TTFT** 影响很小。代价是 CUDA Graph 需要为多个批量档位预留静态工作区显存，对动态控制流或频繁变化的 shape 适配复杂度也更高。该方案适合小中尺寸模型（如 7B–32B 或低激活 MoE）、高帧率交互式解码及低延迟单机服务。

### 4.2 KV Cache 与显存层：PagedAttention、前缀缓存与低精度压缩

标准 MHA/GQA 下，批次 $B$、上下文总长 $S = L_{\text{in}} + L_{\text{out}}$ 的 KV Cache 显存占用为：

$$
M_{\text{KV}} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot B \cdot S \cdot b_{\text{kv}}
$$

这一层围绕减少碎片、跳过重复计算与压缩单 token 字节数三条方向展开。

#### 1. PagedAttention 与分页块池

PagedAttention 作用于 `BlockManager` / `KVCachePool` 与分页注意力核（vLLM, Kwon et al., SOSP 2023）。它按固定块长按需分配非连续物理块，用逻辑到物理页表替代按最大长度预留的连续大张量。

消除预留浪费与外部碎片后，同等显存可容纳的**最大有效并发 batch size $B$** 明显提升，抢占重算随之减少，核心收益落在 **系统吞吐与 Goodput**。对单条请求无排队时的裸 TTFT 与 TPOT 基本中性，间接寻址带来的极小内核开销远小于并发提升带来的收益。它是所有高并发、变长生成 Serving 场景的基础组件。

#### 2. Prefix Caching 与 RadixAttention

前缀缓存作用于 `BlockManager` 链式哈希（vLLM APC）或基数树 `RadixCache`（SGLang, Zheng et al., NeurIPS 2024）。引擎跨请求保留已完成序列的物理 KV 块。新请求到达时，调度器按最长共享前缀直接复用已算好的 KV，仅对未命中后缀执行 Prefill（详见 [SGLang RadixAttention 与 Radix KV Cache 原理与实现](/post/sglang-radix-kv-cache)）。

该技术**直接大幅削减 TTFT**。命中率达到 80%–95% 时，Prefill 计算量可下降一个数量级，释放出的算力还能提升集群总吞吐。对 Decode 每步 **TPOT** 没有直接加速，因为每步仍需读取完整历史 KV。需要注意的是，多实例部署下若前置负载均衡随机分发请求，同一对话的连续轮次会分散到不同节点导致命中率归零。线上必须配合 Cache-Aware Router（如 SGLang Router）或跨节点 KV 卸载存储。它最适合多轮对话、长共享 System Prompt、RAG 固定文档问答、Few-Shot 模板、Agentic 多步工具调用循环与强化学习同组 rollout。

#### 3. 结构级与精度级 KV 压缩（GQA / MLA 与 FP8 / INT8 KV Cache）

这一类优化作用于模型注意力结构以及 KV 读写核函数。结构级优化从 MHA 发展到 GQA（共享 KV 头），再到 DeepSeek-V2/V3 的 **MLA（Multi-Head Latent Attention）**。MLA 将全部头的 K/V 联合压缩到单一低秩潜向量，配合解耦 RoPE 与推理期矩阵吸收，把单 token KV 体积压缩一个数量级以上（详见 [DeepSeek MLA 推理机制](/post/deepseek-mla-kv-compression-weight-absorption)）。精度级优化则把 HBM 中的 KV Cache 从 FP16/BF16 量化为 FP8（E4M3）或 INT8（逐张量或逐头缩放），写入前量化、注意力核内在线反量化。

单 token 字节数 $b_{\text{kv}}$ 减半（或随 MLA 缩减 10× 以上）会带来两项收益。一方面它直接减半长上下文 Decode 的 KV 读取量，**明显降低长序列高并发下的 TPOT**。另一方面它成倍扩大显存可容纳的最大并发批量，**提升 Goodput**。它对短序列 **TTFT** 影响很小。启用 FP8 或 INT8 KV 前，需要验证长文本检索（Needle-in-a-Haystack）与复杂推理任务是否存在精度下降。该方案适用于 32K–128K+ 长上下文服务与显存受限的高并发集群。

### 4.3 计算、量化与解码层：W4A16/W8A8、融合算子与投机解码

这一层直接改变 GPU 核函数执行效率、数值位宽或自回归解码步数。

#### 1. 仅权重量化（W4A16：AWQ / GPTQ）与权重激活量化（W8A8：FP8 / INT8）

量化在推理侧的加速效果严格遵循 Roofline 物理约束，两类格式针对不同的瓶颈。

**W4A16**（代表方法包括 AWQ [Lin et al., MLSys 2024] 与 GPTQ）把权重以 INT4 存入 HBM，计算时在寄存器或 SRAM 中实时反量化为 FP16/BF16 再执行矩阵乘。它不提高 Tensor Core 峰值算力，而是将每次前向搬运的权重字节数降至原来的 $1/4$。因此它**直接压低小中批量 Decode 的 TPOT** 并减少所需卡数。但在算力受限的 Prefill（大 $M$ GEMM）或超大批量场景下，在线反量化开销可能让 **TTFT** 持平甚至略慢于原生 FP16。

**W8A8**（代表方法包括 SmoothQuant [Xiao et al., ICML 2023] 与 Hopper / Blackwell 原生 FP8 GEMM）把权重和激活都以 8-bit 送入低精度 Tensor Core（例如 H100 FP8 峰值算力约为 BF16 的 2 倍），同时把权重搬运量减半。它能**同时加速算力受限的 Prefill（降 TTFT）与高并发大批量吞吐**，并在小批量 Decode 下提供约 2× 的权重带宽收益（降 TPOT）。代价是激活离群值对量化更敏感，需要平滑校准（SmoothQuant）或细粒度块缩放（如 DeepSeek-V3 的 1×128 与 128×128 块级 FP8 量化）保障精度。

选型上，单卡或小批量低延迟的本地与边缘部署优先采用 **W4A16**。数据中心 Hopper 或 Blackwell 架构的高吞吐与长 prompt 服务优先采用 **FP8 W8A8**。

#### 2. FlashAttention、FlashDecoding 与算子融合（Fused MoE / RMSNorm+RoPE）

这一类优化作用于底层 CUDA 与 Triton Attention 及 FFN 内核。FlashAttention 借助片上 SRAM 分块与 Online Softmax，避免了把 $O(L^2)$ 注意力分数矩阵写回 HBM（详见 [Online Softmax、FlashAttention 分块推导与全 Mask NaN 排障](/post/online-softmax-flashattention-tiling-and-mask-nan)）。针对 Decode 阶段查询长度 $L_q = 1$ 且小批量下 SM 并行度不足的问题，**FlashDecoding（Split-KV）** 沿历史 KV 序列维切分并行归约，以打满整张 GPU 的 HBM 带宽。Fused RMSNorm+Residual、Fused RoPE+StoreKV 与 Fused MoE 则把多次访存的逐元素小核合并为单核，减少中间张量写回 HBM 与核函数发射次数。

FlashAttention-2/3 主要降低长 prompt 的 **TTFT** 与峰值显存。FlashDecoding 主要降低小批量长上下文的 **TPOT**。算子融合同时减少 HBM 冗余读写和 Host 启动开销，对 **TPOT** 改善最明显。这些优化在各类场景中默认开启，长序列低批量 Decode 对 Split-KV 与算子融合最为敏感。

#### 3. 投机解码（Speculative Decoding / MTP / Block Diffusion）

投机解码作用于 Decode 采样与前向验证循环，代表方案包括草稿验证（Leviathan et al., ICML 2023）、DeepSeek-V3 MTP 以及 DFlash / DSpark。它利用低批量 Decode 的算力余量，先由轻量草稿模型或原生多 token 预测头（MTP）提出 $K$ 个候选 token，再让目标模型在**一次前向传播中并行验证这 $K+1$ 个位置**，并通过拒绝采样保持与目标模型完全一致的输出分布（详见 [从 DeepSeek MTP 到 DSpark：链式自回归与块扩散投机解码的机制对照](/post/dspark-block-diffusion-vs-mtp-speculative-decoding)）。

这一机制将低算术强度的 1-token GEMV 变为 $(K+1)$-token 瘦 GEMM，在接近相同的权重读取时间内推进 $\mathbb{E}[\tau] > 1$ 个输出 token，**直接压缩低中批量下的 Decode TPOT**（常见 1.5×–3× 加速），对 **TTFT** 无直接作用。它有两处明确边界。当并发批量 $B$ 已接近或越过 Roofline 拐点进入算力受限区时，额外验证 $(K+1) B$ 个 token 会拉长单步耗时，反而拉低高并发 **Goodput**。若任务熵较高、草稿接受率偏低，起草与调度开销也会抵消加速收益。它适合交互式代码补全、低并发长思考推理以及 TPOT SLO 严苛的实时对话服务。

### 4.4 分布式与集群层：TP、DP-Attention、EP 与 PD 分离

当单卡显存装不下模型权重，或单实例的吞吐与隔离性达不到业务 SLA 时，优化扩展到多卡与集群并行维度。

![大规模分布式推理集群拓扑：全局前缀感知路由、Prefill 算力池、RDMA 分层 KV 传输平面与 Decode MLA DP-Attention 加大 EP 池](./assets/serving-cluster-pd-dp-attn-wide-ep-topology.svg)

#### 1. 张量并行（TP）与序列/上下文并行（CP）

TP 作用于模型线性层的列切分、行切分及层内集合通信（NVLink All-Reduce）。它将权重矩阵与注意力头均匀切分到机内多卡，使每张卡只存放并读取 $1/\text{TP}$ 的权重与 KV Cache，每层执行两次 All-Reduce 同步激活。长序列 Prefill 下，如果 KV 头数限制了 TP 或单卡激活显存不足，可引入上下文并行（CP，如 Ring 或 Ulysses）沿序列维切分计算。

TP **同时降低 TTFT 与 TPOT**，既用多卡算力提速 Prefill，也聚合多卡 HBM 带宽提速 Decode。代价是每层两次同步 All-Reduce 的通信延迟随卡数增长，且跨机网络带宽远低于机内 NVLink，因此部署中通常把 TP 限制在**单机 NVLink 域内（如 TP ≤ 8）**。它适用于单卡装不下的大模型，以及对单请求 TTFT 和 TPOT 均有低延迟要求的交互服务。

#### 2. 数据并行（DP）、DP-Attention（MLA）与专家并行（EP）

这三项并行作用于集群实例路由（如 SGLang Router、vLLM DP）及层内 Attention 与 FFN 的异构切分（详见 [MoE TP 扩展与 EP 并行设计](/post/moe-tp-extend-ep-parallel-design)）。常规 DP 让多份独立副本并行承接不同请求，无卡间同步通信，按副本数线性扩展总吞吐。

DP-Attention 专为 MLA 模型设计。DeepSeek-V2/V3 的 MLA 对每个 token 只缓存一份共享潜向量，若直接在 Attention 阶段做 TP，每张卡都必须复制一份完整潜向量 KV Cache，浪费显存与计算。SGLang 与 vLLM 因此在 Attention 层按请求维做 DP（各卡处理独立子批次、不重复存 KV），进入 FFN 或 MoE 层后再切换为 TP 或 EP 协作计算。专家并行（EP）则针对大稀疏比 MoE 模型，将不同路由专家分散到多卡，并通过 `All-to-All Dispatch / Combine`（如 DeepEP 低延迟核）路由 token，避免纯 TP 下每卡都执行全部专家的小矩阵乘与通信。

三者共同服务于**系统总吞吐（Goodput）与大 MoE 集群的成本效率**。DP-Attention 省出的 KV 显存能成倍提高 Decode 并发上限。大规模 EP 配合足够并发与双微批通信重叠，可以在高吞吐下维持平稳的 **TPOT**。但在极低并发下，跨机 All-to-All 延迟会拉高单请求 **TPOT**，热点专家负载不均也需要配合在线专家负载均衡（EPLB）。这些策略适用于大规模高并发集群，以及 DeepSeek-V3/R1、Qwen-MoE 等大稀疏比 MoE 模型。

#### 3. Prefill-Decode 分离（PD Disaggregation）

PD 分离作用于集群角色切分、全局调度器与高速 KV 传输平面，代表系统包括 DistServe（Zhong et al., OSDI 2024）、Splitwise（Patel et al., ISCA 2024）以及 vLLM 与 SGLang Disaggregated Serving。集群将 GPU 物理划分为 **Prefill 节点池**与 **Decode 节点池**。Prefill 池按算力最优配置（如小 TP、高算力利用率）完成 prompt 计算并采样首 token，再经 RDMA、InfiniBand 或 NVLink（通过 Mooncake、NIXL 等 KV 传输引擎）将 KV Cache 异步传给目标 Decode 节点。Decode 池以大批量、高带宽配置（如大 DP-Attention 加大 EP）专注执行自回归解码。

这种物理隔离**消除了 Prefill 对 Decode 的干扰**。两个池可以独立配置并行度、批量上限乃至硬件机型，分别优化 **TTFT** 与 **TPOT**，在双 SLO 约束下大幅提升集群 **Goodput**。

PD 分离并非在所有集群上都占优，落地前必须满足三项工程前提：

1. KV 传输耗时 $T_{\text{xfer}} = \text{Bytes}(\text{KV}) / \text{BW}_{\text{net}}$ 会直接叠加到 TTFT 上。若缺乏高速 RDMA 或 NVLink 互联，或未结合 MLA 与 FP8 压缩 KV，传输延迟可能抵消隔离收益，通常需要配合按层流水线传输（Layer-wise KV Transfer）隐藏耗时。
2. 业务输入输出长度比（$L_{\text{in}} / L_{\text{out}}$）会随时间波动。静态 P/D 节点配比容易造成一侧排队、另一侧空闲，需要配合动态扩缩容或弹性角色切换。
3. 传统单实例 RadixCache 把前缀状态绑定在单个节点上。PD 分离后必须配合全局前缀感知路由把共享前缀定向到同一 Prefill 节点，或挂载分布式三级 KV 缓存池，否则前缀命中率会明显下滑。

它适合具备 RDMA 或高速互联的中大规模在线集群、长输入或输入长度波动较大、且同时考核严格 TTFT 与 TPOT P99 SLO 的核心业务。

---

## 五、优化对照总表与典型场景调优路径

### 5.1 全栈优化对照总表

下面的热力映射图与对照表汇总了四层架构中的 12 组核心技术，方便按目标指标与代价边界快速检索。

![LLM Serving 全栈优化技术按层级对 TTFT、TPOT 与 Goodput 的影响映射图](./assets/serving-optimization-ttft-tpot-map.svg)

| 优化技术 | 所在层级 | 主攻指标 | 次要/反向影响 | 核心物理机制 | 最佳适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Continuous Batching** | 调度运行时 | Goodput ↑↑ | 高负载 Queue TTFT ↓，单步 TPOT 略 ↑ | 迭代级退队与补位，消除静态批气泡 | 全场景默认调度机制 |
| **Chunked Prefill** | 调度运行时 | Decode P99 TPOT ↓↓ | 长 prompt TTFT 略 ↑（重复读前缀 KV） | 按固定 token 预算切分 Prefill 与 Decode 混拼 | 单机/小集群长短混杂在线流式服务 |
| **Overlap + CUDA Graph** | 调度运行时 | 低批量 TPOT ↓↓ | 静态工作区占用显存，动态 shape 受限 | 双流隐藏 CPU/D2H 同步，整图消除提交开销 | 小中模型、高帧率低批量 Decode |
| **PagedAttention** | KV 显存层 | Goodput ↑↑ | 间接寻址开销极小，裸延迟基本中性 | 固定块分页映射，消除预留与外部碎片 | 全场景变长并发 Serving |
| **Prefix / Radix Cache** | KV 显存层 | **TTFT ↓↓** | 需 Cache-Aware 路由保命中，TPOT 中性 | 块哈希或基数树跨请求复用已算前缀 KV | 多轮对话、System Prompt、RAG、Agentic |
| **GQA / MLA + FP8 KV** | KV 显存层 | 长序列 TPOT ↓↓、Goodput ↑↑ | 需验证长上下文检索精度 | 压低单 token KV 字节数与 HBM 读写量 | 长上下文（32K–128K+）、显存受限集群 |
| **W4A16（AWQ / GPTQ）** | 计算解码层 | 低中批量 **TPOT ↓↓** | 算力受限 Prefill 反量化可能略拖 TTFT | 权重存储与搬运减至 1/4，释放 HBM 带宽 | 单卡/小并发低延迟部署、显存紧缺 |
| **W8A8（FP8 / INT8）** | 计算解码层 | **TTFT ↓↓**、Goodput ↑↑ | 激活离群值需平滑或块级缩放保精度 | 启用 2× 峰值低精度 Tensor Core + 权重减半 | Hopper/Blackwell 数据中心高吞吐服务 |
| **FlashAttn / FlashDec** | 计算解码层 | TTFT ↓↓、长序列 TPOT ↓ | 依赖硬件架构核函数适配 | 片上 SRAM 分块避免 HBM 落盘 + Split-KV 并行 | 全场景默认开启，长上下文与小批 Decode 必选 |
| **Speculative / MTP** | 计算解码层 | 低中批量 **TPOT ↓↓** | 高并发算力受限时吞吐反降，依赖接受率 | 一次前向并行验证 $K+1$ 候选，提高算术强度 | 低并发强 TPOT SLO、代码补全、长思考 |
| **TP（机内 NVLink）** | 分布式集群 | **TTFT ↓** + **TPOT ↓** | 每层 2 次 All-Reduce 延迟，不宜跨机 | 切分权重与 KV 聚合多卡算力与 HBM 带宽 | 单卡放不下的大模型、低延迟单请求 |
| **DP / DP-Attn / EP** | 分布式集群 | **Goodput ↑↑** | 极低并发时跨机 EP 通信抬高 TPOT，需 EPLB | 无冗余 KV 副本 + 专家稀疏并行扩展容量 | 大规模高并发集群、DeepSeek/Qwen 大 MoE |
| **PD Disaggregation** | 分布式集群 | **TTFT & TPOT 双 SLO ↑↑** | 强依赖 RDMA/KV 带宽、P/D 动态配比与路由 | 物理隔离算力池与带宽池，独立选并行度 | 高速互联中大集群、严苛双 SLO、长输入波动 |

### 5.2 四类典型业务场景的参数与架构选型

实际部署中应按瓶颈主次组合多项技术，而不是盲目开启全部开关。下面给出四类常见负载的起点配置。

#### 1. Agentic 多步循环与多轮长前缀对话

这类负载具有极高前缀重叠、长输入与短中输出，主要瓶颈是重复 System Prompt 与历史工具轨迹推高 Prefill 算力与 TTFT。

起点组合建议采用 `Prefix Cache / RadixAttention`、`Cache-Aware Router`（将同一会话粘滞到同一实例）、`Chunked Prefill`（保护同机 Decode 尾延迟）以及 `FP8 W8A8`（加快未命中后缀的 Prefill）。集群扩大且具备 RDMA 后，可进一步演进为带分布式 KV 缓存池的 `PD 分离`。

#### 2. 交互式代码补全与实时低延迟助手

这类负载并发偏低但 TPOT SLO 严苛，主要瓶颈是小批量 Decode 受限于权重 HBM 带宽与 Host 启动开销。

起点组合建议采用机内 `TP`（聚合带宽）、`CUDA Graph`、`Overlap Scheduling`、`W4A16`（或 Hopper `FP8`）以及 `MTP / Speculative Decoding`。代码补全场景的草稿接受率通常高于开放闲聊，投机解码带来的 TPOT 降幅最明显。

#### 3. 离线批量评估与合成数据生成

这类负载并发高、对实时 TTFT 要求宽松，核心目标是压低单位 GPU 小时的输出 token 成本。

起点组合应关闭或严格限制投机解码（高批量下系统已进入算力受限区），拉满 `PagedAttention` 与 `Continuous Batching` 并发，并启用 `FP8 W8A8 + FP8 KV` 扩大有效 batch size。集群并行上优先使用纯 `DP`（Dense 模型）或 `DP-Attention + 大 EP`（大 MoE）替代过大 TP，减少 All-Reduce 通信占比。

#### 4. 超大 MoE 长思考模型在线服务

这类模型总参数达数百 B、单 token 激活稀疏且输出长度常超过 $L_{\text{out}} > 2000$。主要瓶颈是显存容纳全部专家权重、长输出导致的 KV 容量膨胀，以及跨卡 All-to-All 通信与专家负载倾斜。

起点组合建议采用 `PD 分离`：Prefill 池用适中 TP/EP 快速消化长输入并控制 TTFT，Decode 池用 `DP-Attention（MLA）+ 大 EP`（配合低延迟 All-to-All 与双微批通算重叠）加在线 `EPLB`。在中等并发区间可叠加原生 `MTP`，进一步压缩长思维链的 TPOT。

### 5.3 线上瓶颈排查的五类隐藏开销

即使理论 Roofline 与参数组合看起来合理，线上压测仍可能出现「单算子很快、端到端吞吐偏低」的现象。用 PyTorch Profiler 或 Nsight Systems 抓取完整步时间线时，优先核查五类隐藏开销：

1. GPU 时间线上出现规律性微秒级空白且 CPU 主线程满载（Host-bound 调度空泡），通常是未启用 CUDA Graph、未开启 Overlap Scheduling，或同步 `.item()` 与 `.tolist()` 打断了异步发射。
2. All-Reduce 或 All-to-All 耗时远高于理论带宽下限（集合通信慢卡等待），常见于 MoE 专家负载倾斜、各 DP rank 的 batch size 不均，或单机后台进程与散热降频。
3. 开启 EP 或 TP 后通信流与计算流严格串行执行，缺少双微批重叠（Two-Batch Overlap）或通算融合切分，留下未重叠的通信计算气泡。
4. 每步构造 `positions`、`slot_mapping` 与 `block_tables` 时未开启 `pin_memory=True` 与 `non_blocking=True`，隐式同步 H2D/D2H 拷贝会拖停整条 CUDA 流。
5. 开启过多并发流（如额外传输流与主计算流同时运行）却争抢有限的 SM、HBM 或 DMA 引擎，高负载下相互竞争反而拉长关键路径。

排查时按固定步骤推进：先锁定异常指标（TTFT、P99 ITL 或 Goodput），再把单步墙钟时间拆成计算、访存、通信与 Host 调度四项定位主因，最后逐项改动并复测吞吐-时延帕累托曲线，避免把未经验证的经验结论套用到异构负载。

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
9. Kan Zhu, Yufei Gao, Yilong Zhao, Liangyu Zhao, Gefei Zuo, Yile Gu, Dedong Xie, Tian Tang, Qinyu Xu, Zihao Ye, Keisuke Kamahori, Chien-Yu Lin, Ziren Wang, Stephanie Wang, Arvind Krishnamurthy, and Baris Kasikci. **[NanoFlow: Towards Optimal Large Language Model Serving Throughput](https://arxiv.org/abs/2408.12757)**. USENIX OSDI / arXiv:2408.12757, 2024. — 系统分析大批量 Serving 的硬件资源重叠与重叠调度设计。
10. Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. **[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)**. MLSys 2024 / arXiv:2306.00978. — W4A16 仅权重量化压低低批量 Decode HBM 访存的代表性方法。
11. Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. **[SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)**. ICML 2023 / arXiv:2211.10438. — 迁移激活离群值以实现高效 W8A8 量化计算的代表性工作。
12. Yaniv Leviathan, Matan Kalman, and Yossi Matias. **[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)**. ICML 2023 / arXiv:2211.17192. — 提出无损草稿-验证投机解码、降低内存受限 Decode TPOT 的奠基论文。
13. vLLM Team & SGLang Team. **[vllm-project/vllm](https://github.com/vllm-project/vllm)** (`91fbadf`) & **[sgl-project/sglang](https://github.com/sgl-project/sglang)** (`333e4e1`). GitHub, 2026-12-22. — 工业级 V1 引擎架构、DP-Attention、EP 与 PD 分离机制核验仓库。
