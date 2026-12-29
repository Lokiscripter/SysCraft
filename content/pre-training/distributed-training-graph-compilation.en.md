---
title: "Graph Compilation for Distributed Training: Bringing Collective Communication into the Computation Graph"
subtitle: "Prerequisites for graph-level collectives in native PyTorch, and scheduling depth and memory tradeoffs across TorchTitan, MagiCompiler, DeepCompile, and Thunder"
keywords: ["torch.compile", "TorchTitan", "FSDP", "Communication Overlap", "Graph Compilation"]
summary: "Runtime prefetching hides regular parameter fetches in distributed training, but misses implicit redistributions across parallel boundaries and backward collectives. This article states the four prerequisites for graph-level collectives, identifies gaps in the native PyTorch stack, and compares TorchTitan, MagiCompiler, DeepSpeed DeepCompile, and Lightning Thunder."
sourceUpdated: "2026-12-29"
---

In large-scale distributed training, runtime prefetching in FSDP or ZeRO hides most forward parameter-fetch latency. For dense models with regular layers, the runtime issues an `All-Gather` for the next layer during current-layer compute. It also reduces gradients asynchronously during backward passes, which usually removes visible communication stalls.

Runtime prefetching has clear boundaries, however. When Sequence Parallelism (SP), Tensor Parallelism (TP), or Expert Parallelism (EP) are combined, adjacent operators often expect different sharding axes. An upstream output may be sharded along the sequence axis while the next matrix multiply expects another layout. Distributed tensor libraries implicitly insert `All-Gather`, `Reduce-Scatter`, or `All-to-All` at those operator boundaries. Those implicit collectives sit outside user prefetch logic and often trigger graph breaks via Python hooks or dynamic control flow. Once the graph fragments, the compiler cannot fuse adjacent operators, reorder execution globally, or reuse buffers.

Compiler-driven optimization therefore starts by representing collective communication as explicit graph nodes. Once collectives enter the graph, the compiler can schedule execution jointly under memory and data-dependency constraints.

## 1. Limits of Runtime Prefetching and Prerequisites for Graph-Level Communication

Handing distributed communication scheduling to a compiler requires four prerequisites to hold together.

First, the graph IR must use split-phase communication. Blocking collectives stall the compute stream outright and leave the scheduler no room to move operations. Each collective must split into an asynchronous `launch` node and a pre-consumption `wait` node. The scheduler can then hoist `launch` earlier, place `wait` before the first consumer, and pack independent kernels in between. As long as that compute window satisfies $\Delta t_{\text{compute}} \ge t_{\text{comm}}$, computation hides communication latency.

Second, schedules must stay deterministic across ranks. Every rank in a process group must issue matching collective primitives in the same order. If a compiler reorders collectives on one GPU, or duplicates a collective during activation recomputation on only some ranks, NCCL/HCCL deadlocks. Both recomputation partitioning and communication reordering must therefore produce identical orders across ranks.

Third, capture granularity and optimization depth are independent dimensions. Enlarging the compilation unit controls how many layers the compiler sees for dependency analysis. Lowering scheduling to the backend kernel layer controls whether collectives fit into gaps between fused kernels. Widening the capture boundary alone does not produce fine-grained kernel-level overlap.

Fourth, cluster-scale compilation overhead must stay bounded. On a thousand-GPU job, letting every rank trace and autotune separately scales cold-start compile cost linearly with GPU count and raises host memory peaks. Large clusters need single-rank compilation with multi-rank reuse, persistent caching, or incremental subgraph recompilation.

![PyTorch 2 three-stage compiler stack, split-phase communication prerequisites, and integration layers of four distributed compilation systems](./assets/torch-compile-distributed-stack.svg)

## 2. Capabilities and Integration Gaps in the PyTorch 2 Compiler Stack

PyTorch 2's `torch.compile` uses a three-stage architecture that serves as the shared base for most distributed compilation systems.

The frontend, TorchDynamo, intercepts CPython frame evaluation and parses bytecode instruction by instruction to capture FX graphs. When it hits semantics it cannot trace safely, it cuts the graph (a graph break) and falls back to Python. TorchDynamo also attaches runtime guards to each subgraph to check shapes, dtypes, object identities, and DTensor sharding specs. Guard failure triggers recompilation.

The middle-end, AOTAutograd, traces forward and backward passes ahead of time into a joint graph. Its default min-cut partitioner balances activation saving against backward recomputation. In distributed runs, the partitioner cannot freely duplicate collectives, and its partition choice must match across the process group.

The backend, TorchInductor, lowers FX nodes into low-level IR for operator fusion, memory reuse, and global scheduling. It then emits Triton, C++, or CUTLASS kernels. At this layer, async collective `launch` and `wait` ops become independent scheduling nodes that can move across fused kernels.

At the primitive layer, native PyTorch supplies two building blocks. DTensor propagates sharding specs across a DeviceMesh and inserts redistributions on layout mismatches. Functional Collectives express collectives functionally by returning an async tensor paired with `wait_tensor`, so in-place mutations do not break dependency tracking. The table below summarizes communication traits across parallelism dimensions:

| Parallelism Dimension | Sharding Target | Core Collectives | Main Compile-Time Challenges |
| :--- | :--- | :--- | :--- |
| Data Parallelism (DP) | Training sample batch | `All-Reduce` | Bucketing backward gradients and overlapping with backward compute |
| Sharded Data Parallelism (FSDP / ZeRO) | Weights, gradients, and optimizer states | `All-Gather`, `Reduce-Scatter` | Managing parameter lifetimes under peak memory budgets |
| Tensor Parallelism (TP) | Intra-layer linear projection weights | `All-Gather`, `All-Reduce`, `Reduce-Scatter` | High-frequency, fine-grained intra-layer sync with narrow compute windows |
| Context Parallelism (CP) | Sequence-dimension activations and KV | `All-Gather`, `All-Reduce` / Ring P2P | Pipelining chunked long-sequence communication with attention compute |
| Expert Parallelism (EP) | MoE routed expert weights | `All-to-All` | Shape fluctuations from dynamic token routing causing recompilation |
| Pipeline Parallelism (PP) | Model layer stages | Point-to-point `Send` / `Recv` | Interleaved microbatch schedules and stage-level graph boundaries |

Even with these primitives available, four out-of-the-box integration gaps remain in native PyTorch.

First, FSDP2 hooks stay outside the graph. By default, FSDP2 excludes its parameter-fetch and gradient-reduction hooks from Dynamo capture. A separate runtime stream issues those collectives, so TorchInductor cannot bucket or reorder them globally.

Second, pipeline parallelism conflicts with compiled modules. The native PP scheduler rejects stages wrapped in `OptimizedModule` by default. Upper-level frameworks must wrap compilation entry points per stage.

Third, DTensor propagation during tracing adds high overhead. Sharding inference and redistribution planning often bypass runtime caches during tracing. Frontend compile time grows noticeably as model depth increases.

Fourth, single-rank reuse lacks complete packaging. PyTorch provides local and remote compilation caches, cross-rank autotuning, and `compile_on_one_rank`. Training frameworks still must build artifact distribution and configuration-fingerprint checks themselves.

## 3. Three Engineering Approaches to Graph-Level Communication

To close these gaps in the native stack, TorchTitan, MagiCompiler, and DeepSpeed DeepCompile intervene at different compiler layers.

![Comparison of internal compilation pipelines across TorchTitan, MagiCompiler, and DeepCompile](./assets/comm-scheduling-three-routes.svg)

### 3.1 TorchTitan: Dual-Stack Risk Isolation with SimpleFSDP and Full-Step Pipelines

TorchTitan, the PyTorch-native pre-training framework from Meta and PyTorch, maintains two execution stacks in parallel instead of forcing one path to serve every case.

#### Production Path: Regional Compilation and CUDA Graphs

The production path compiles only pure compute hotspots such as RMSNorm, RoPE, loss functions, and fused activations. It enforces `fullgraph=True`, so any graph break inside a region raises an error. FSDP2 hooks, TP redistributions, PP scheduling, and activation recomputation stay outside those regions. CUDA Graphs then wrap the outer loop to cut kernel launch overhead. This path gives up cross-communication reordering in exchange for stable numerics and low rollout risk.

#### Experimental Path: GraphTrainer and SimpleFSDP

To gain global visibility across collectives, GraphTrainer skips Dynamo bytecode capture and calls `make_fx` to trace forward, loss, and backward into one joint FX graph. Before tracing, it strips DTensor wrappers to plain tensors and re-wraps them at runtime to avoid mid-trace breaks. This path relies on **SimpleFSDP**, which expresses FSDP `unshard` and gradient reduction via parametrizations and DTensor redistributions so collectives appear as explicit FX nodes. Its companion, GraphPP, compiles pipeline schedules by stage or action and supports reusing one graph across forward and backward passes.

Once the full step enters the graph, GraphTrainer runs a four-stage composable FX pass pipeline. It exposes `register_graph_pass` and `extra_passes` for custom rewrites and lets engineers toggle optional passes off for numerical checks:

| Pipeline Stage | Representative Passes | Core Responsibilities and Hard Ordering Constraints |
| :--- | :--- | :--- |
| 1. Canonicalization & cleanup | Gradient marker removal, graph canonicalization, redundant `unshard` deduplication | Removing gradient markers is required for correctness. Also eliminates dead code and redundant `view`/`transpose` chains |
| 2. Tensor-level memory policies | `save` / `recompute` / `cpu_offload` / MoE `paged_stash` | Decides at tensor granularity across module boundaries. **Selective recomputation must run before `paged_stash`**, or newly cloned forward nodes bypass paging and pin original padded tensors in GPU memory |
| 3. Communication bucketing & overlap | Dedicated PG/stream assignment, HSDP gradient reordering, block-level bucketing, EP/Async-TP overlap | **Dedicated PG/stream assignment must precede bucketing** so merged buckets inherit isolated streams. EP overlap is mutually exclusive with dense-region FSDP overlap, and Async-TP runs right after bucketing |
| 4. Backend lowering | Regional Inductor or full-graph Inductor, numerics-altering fusion flags | Compiles annotated subregions or the entire graph. User `extra_passes` run prior to Inductor |

To curb cold-start compile times on clusters of 100+ GPUs, TorchTitan adds **Precompile** (single-rank compilation with multi-rank reuse). One rank runs tracing, the pass pipeline, and Triton code generation using a Fake Process Group and synthetic inputs. It then serializes the FX graph and compiled artifacts to disk under a configuration fingerprint. That fingerprint covers shapes, precision, parallel topology, compile flags, framework version, and GPU model. At launch, all other ranks verify the fingerprint and load cached artifacts, cutting cluster compile cost from $O(N)$ close to $O(1)$.

### 3.2 MagiCompiler: Kernel-Level Reordering in the Inductor SchedulerNode Layer

TorchTitan schedules most collectives at the FX graph layer. MagiCompiler pushes reordering down into the **TorchInductor scheduler layer (`SchedulerNode`)**, closer to hardware execution.

MagiCompiler exposes the `@magi_compile` decorator for classes, instances, functions, and bound methods, defaulting to `fullgraph=True` and `dynamic=True`. At the FX layer, it removes `.item()`, folds constants, strips redundant `view`/`cast` ops, and lowers FSDP `prim_redistribute`. It also inserts copy-engine H2D transfers, runs heuristic activation recomputation, and lets custom ops mark valid subgraph boundaries. After Inductor lowers FX to low-level IR and builds the `SchedulerNode` list—before code emission—MagiCompiler hooks into `reorder_for_compute_comm_overlap_passes`. It runs cost profiling (`SnodeCostProfile`), auto-bucketing (`FsdpAutoBucket`), FSDP overlap reordering (`FsdpOverlapReorder`), and H2D prefetch reordering (`H2dLoadReorder`) in sequence.

Operating at the `SchedulerNode` layer unlocks four capabilities unavailable at the FX layer.

First, it places communication at post-fusion kernel granularity. `launch` and `wait` nodes sit directly around fused Triton or CUDA kernels rather than unfused FX nodes.

Second, it prunes conservative pseudo-dependencies. Inductor inserts `WeakDep` edges between collectives by default to preserve a fixed order. MagiCompiler filters out those non-data edges and opens reordering windows based on true tensor read/write dependencies.

Third, it schedules H2D offload transfers on the same timeline. Host-to-Device prefetch nodes from CPU offloading share the kernel timeline with collectives, preventing transfers from stalling at the compute tail.

Fourth, it uses ALAP (As-Late-As-Possible) launch windows. Early prefetching hides communication latency, but in-flight gather buffers occupy GPU memory too soon. MagiCompiler builds a timeline from measured or analytical kernel times. It pins each `wait` before its first consumer and delays `launch` under memory and bandwidth budgets to the latest point that still hides communication:

$$
t_{\text{launch}} = \max(t_{\text{ready}},\, t_{\text{use}} - t_{\text{comm}})
$$

MagiCompiler does not reuse PyTorch's `raise_comms` and `sink_waits` heuristics directly. Native heuristics can mistake H2D waits for collective waits or hoist data-independent `empty` allocations to the start of the graph, disrupting offload memory watermarks. Measured timings can also cause ranks to pick conflicting local orders. MagiCompiler prevents deadlocks with a `rank_sync` module that compares communication orders across ranks at compile time. If any rank's reorder breaks consistency, the module locks the original order or falls back to a conservative mode.

### 3.3 DeepSpeed DeepCompile: Encoding the ZeRO-3 Parameter Lifecycle in the Graph

MagiCompiler reorders collectives that are already in the graph. DeepSpeed **DeepCompile** (arXiv:2504.09983) starts from a single-GPU model and rewrites hook-driven ZeRO-3 into a compiler-visible distributed graph.

Native `Functional Collectives` and `DTensor` do not match ZeRO-3 semantics directly. `all_gather + wait_tensor` expresses data gathering and synchronization, **not when to release the gathered buffer**. In ZeRO-3, the atomic scheduling unit is a four-phase lifecycle: `gather → wait → compute → release`. If a parameter shard's gather buffer is not freed after its last consumer finishes, lingering temporary tensors offset the static parameter memory that ZeRO saved.

DeepCompile solves this by defining custom operators (`dc::*`) backed by a C++ multi-stream runtime. Each op carries `graph_id`, parameter ID `ds_id`, and reference count `n_users` to encode the full lifecycle in the graph:

| Custom Operator | Graph-Level Semantics and Runtime Action |
| :--- | :--- |
| `dc::allgather_param` | Records a producer event on the compute stream, then the comm stream waits on it and launches an NCCL `All-Gather` for `ds_id` |
| `dc::wait_allgather` | Makes the compute stream wait for the comm stream to finish gathering `ds_id` before the consuming operator runs |
| `dc::release_param` | Tracks `n_users` reference counts, frees the gather buffer once the last consumer finishes, and calls `record_stream` for cross-stream safety |
| `dc::reduce_grad` | Reduces gradients on a dedicated Reduce-Scatter stream using double-buffered buckets |
| `dc::offload_*` / `dc::reload_*` | Moves model weights, intermediate activations, or optimizer states on a dedicated transfer stream (bidirectional Host/Device copies and sync) |
| `dc::end_backward` | Cleans up communication buckets and runtime handles at the end of the backward graph |

These operators use the compiler stack's transparency boundary selectively. They are **transparent to Dynamo and AOTAutograd**, appearing as standard `call_function` nodes to remove hook-induced graph breaks. They supply Meta kernels for FakeTensor propagation and register side effects so dead-code elimination keeps communication intact. They remain **opaque to TorchInductor**, stopping backend fusion from breaking stream sync or collective order and keeping scheduling inside DeepCompile's passes.

At partitioning and scheduling time, DeepCompile addresses two specific engineering constraints.

#### Pre-Partition Parameter Alias Recomputation (`MUST_RECOMPUTE`)

AOTAutograd does not know that parameters are dynamically sharded when it partitions the joint graph. If the forward pass builds a zero-copy `view` or downcast `cast` from a gathered parameter, the min-cut partitioner saves that alias for backward. That saved alias pins the entire underlying gather buffer in GPU memory. DeepCompile marks those alias nodes as `MUST_RECOMPUTE` before joint-graph partitioning. The backward pass reconstructs views on demand, letting the large gather buffer free right after forward use.

#### Step-Based Profiled Recompilation and Contract-Checked Passes

DeepCompile triggers controlled recompilation at designated global training steps. Step 0 lowers ZeRO semantics and records profiling traces. After warm-up steps, DeepCompile calls `torch._dynamo.reset()` and reads measured timings and memory watermarks to enable `prefetch` or `selective_gather`. Here `prefetch` hoists and coalesces small gathers, while `selective_gather` keeps heavily reused parameters resident in backward. When tight memory requires weight, optimizer-state, or activation `offload_*` paths, DeepCompile avoids hardcoded pass order. Instead, each pass declares `provides`, `requires`, and `conflicts_with` contracts so invalid combinations fail before compilation.

These choices carry clear costs. Scheduling stays at the FX layer without a post-fusion kernel view. Opaque custom ops block cross-boundary Inductor fusion around collectives. Profiling and recompilation add startup cost, limiting rescheduling to a few warm-up steps. Finally, `offload` is mutually exclusive with `prefetch`/`selective_gather`, and pipeline parallelism is not currently supported.

## 4. An Alternative Design: Lightning Thunder's Source-to-Source Trace

The three systems above build on `torch.compile` bytecode capture and TorchInductor lowering. **Lightning Thunder** offers a contrasting design. It encodes parallelism transforms in a readable source-to-source Trace IR and routes compute regions to multiple heterogeneous executors.

Thunder does not emit device assembly or Triton directly. It organizes compilation into three layers.

The first layer is a readable Trace representation. Thunder captures Python compute into a linear trace of `BoundSymbol` operations recording operator symbols, tensor reads/writes, and source lines. It can export that trace directly as executable Python code. Engineers can inspect decompositions and communication insertion like an ordinary script, which reduces compiler debugging friction.

The second layer is a composable Transform stack. Thunder lets transforms stack at three hooks: prologue (input unpacking and checks), module (weight rewrites), and post-trace (forward and backward rewrites). Autodiff, recomputation, mixed precision, quantization, CUDA Graphs, and distributed parallelism (DDP, FSDP ZeRO-2/3, TP, DTensor) are all composable `Transform`s. Collective primitives include built-in meta shape inference and autodiff rules, with async handles represented by `FutureTensorProxy`. Bucketing, deferred waits, and redundant collective removal all run in this single trace layer.

The third layer is priority-based multi-executor routing. For each compute region, Thunder queries registered executors in priority order and lets the first capable executor claim it. For example, attention can route to cuDNN/SDPA and linear layers to TransformerEngine or Apex. Pointwise and reduction fusion route to nvFuser or `torch.compile`, while remaining ops fall back to native PyTorch. Compiler fusion and vendor kernel libraries work together rather than forcing an all-or-nothing choice.

Thunder also has clear deployment limits. It currently traces and compiles independently per rank, with no cross-rank artifact reuse or persistent disk cache. Support for dynamic shapes and in-place operations is limited, and PP and general EP are not yet standard built-in transforms. Even so, it shows two practical ideas. A single readable IR avoids splitting state across runtime hooks and compiler passes, and multi-executor routing lets frameworks adopt strong vendor kernel libraries.

## 5. Cross-System Tradeoffs, Selection Criteria, and Open Engineering Gaps

Plotting all five systems in two dimensions places graph capture scope on the horizontal axis and deepest communication scheduling layer on the vertical axis. The map below shows each system's tradeoffs and open gaps:

![2D positioning of five distributed graph compilation systems by capture scope and scheduling depth, and open engineering gaps](./assets/distributed-compiler-tradeoff-map.svg)

Comparing communication representation, memory policy, cross-rank determinism, and primary risks summarizes the core differences:

| Dimension | PyTorch Native (Default) | TorchTitan | MagiCompiler | DeepSpeed DeepCompile | Lightning Thunder |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Compilation boundary | Function / module (prone to graph breaks) | Dual stack: regional compilation + full-step `GraphTrainer` | Subgraphs / full layers annotated with custom ops | Complete forward/backward joint graph | Readable Python trace |
| Communication representation | Functional Collectives / DTensor (FSDP2 defaults to hooks) | Hooks in production, SimpleFSDP DTensor in full-step mode | Functional Collectives + custom H2D | `dc::*` custom C++ lifecycle ops | Built-in collective primitives + `FutureTensorProxy` |
| Deepest scheduling layer | FX (collectives outside graph by default) | FX joint-graph pass pipeline | FX rewrites + Inductor `SchedulerNode` | Profile-guided FX graph scheduling | Trace Transforms + multi-executor routing |
| Parallelism coverage | DP / FSDP / TP / SP / CP building blocks | Full N-D coverage (including PP / EP / CP) | Primarily FSDP weight collectives and H2D (narrower scope) | ZeRO-1/2/3, AutoTP / AutoSP (no PP) | DDP, FSDP ZeRO-2/3, TP (no native PP/EP) |
| Memory optimization | Min-cut recomputation, partial offloading | Tensor-level recomputation, CPU offload, MoE `paged_stash` | Heuristic recomputation, graph-level offload & H2D reordering | Alias recomputation + weight/optimizer/activation offload | Composable Transform recomputation, quantization, offload |
| Cross-rank determinism | Built-in compiler alignment | Identical graph-structure determinism | `rank_sync` consensus protocol with safe fallback | Cross-rank profile reduction and alignment | Consistent per-rank tracing of identical programs |
| Compilation scalability | Core caching & mechanisms exist, lacks packaging | Precompile single-rank compile, multi-rank reuse | Caching and subgraph AOT | Limited (warm-up step recompilation cost) | Per-rank independent compilation, no cross-rank reuse |
| Primary engineering risks | Graph breaks and collectives left outside graph | Dual-stack maintenance and behavioral divergence | Custom op maintenance burden, narrower parallelism coverage | Recompilation overhead, custom ops blocking backend fusion, pass conflicts | Dynamic shape / in-place limits, no cross-rank cache |

To pick a starting point, identify your team's tightest hard constraint first and match it to the table below:

| Practical Engineering Constraint | Recommended Starting Point | Rationale and Caveats |
| :--- | :--- | :--- |
| Complex N-D parallelism already in place (PP / TP / CP / EP), stability first | **TorchTitan** | Ship production with regional compilation + CUDA Graphs first, then validate `GraphTrainer` and single-rank Precompile incrementally |
| Fixed parallelism layout (primarily FSDP) bottlenecked by exposed weight collectives or H2D copies | **MagiCompiler** | `SchedulerNode`-level ALAP reordering slots collectives into fused-kernel gaps with `rank_sync` deadlock protection |
| Tightly coupled to DeepSpeed ZeRO-3 where GPU memory capacity is the binding constraint | **DeepCompile** | Explicit `release_param` lifecycles and full weight/optimizer/activation offload are mature, at the cost of warm-up recompiles and pass exclusions |
| Building custom compiler passes/fusions or mixing executors like nvFuser and TransformerEngine | **PyTorch Native** or **Thunder** | Native stack maximizes ecosystem compatibility. Thunder is lighter when readable IR and multi-executor experimentation speed matter most |
| Full N-D parallelism coverage AND `SchedulerNode`-level kernel reordering simultaneously | **No single system today** | TorchTitan schedules at FX, MagiCompiler has narrower parallelism scope, and DeepCompile targets ZeRO, leaving an open gap |

> [!NOTE] Three Open Engineering Gaps in the Upper-Right Quadrant
> Current tradeoffs center on three unresolved engineering gaps.
>
> First, frameworks lack a unified parallelism-aware IR. One abstraction layer does not yet express DP/TP/PP/EP/CP collectives, hardware data-movement primitives (copy engines, symmetric memory), and buffer release lifecycles together, forcing separate passes per strategy.
>
> Second, systems lack a joint memory, communication, and recomputation solver. Existing designs keep `offload` mutually exclusive with `prefetch`/`selective_gather` instead of solving retention, recomputation, offloading, and launch timing under one memory budget.
>
> Third, scalable and dynamically adaptive compilation remains incomplete. Moving beyond single-rank reuse requires distributed parallel compilation, incremental subgraph recompilation, runtime adaptation to bandwidth variance and dynamic shapes, and reproducible cross-rank scheduling observability.

## References

1. Jason Ansel, Edward Yang, Horace He, et al. **[PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](https://pytorch.org/assets/pytorch2-2.pdf)**. ASPLOS 2024. — Presents the three-stage TorchDynamo, AOTAutograd, and TorchInductor compiler stack and its guard mechanism.
2. Wanchao Liang, Tianyu Liu, Less Wright, et al. **[TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training](https://arxiv.org/abs/2410.06511)**. arXiv:2410.06511, 2024 (open-source code: [pytorch/torchtitan](https://github.com/pytorch/torchtitan)). — Describes the PyTorch-native N-D parallel pre-training architecture, regional compilation, and the experimental GraphTrainer and Precompile roadmap.
3. Ruisi Zhang, Tianyu Liu, Will Feng, et al. **[SimpleFSDP: Simpler Fully Sharded Data Parallel with torch.compile](https://arxiv.org/abs/2411.00284)**. arXiv:2411.00284, 2024. — Introduces a compiler-friendly FSDP implementation built on parametrizations and DTensor, bringing collectives explicitly into graph optimization and bucketing/reordering.
4. Masahiro Tanaka, Duo Li, Umesh Chand, et al. **[DeepCompile: A Compiler-Driven Approach to Optimizing Distributed Deep Learning Training](https://arxiv.org/abs/2504.09983)**. arXiv:2504.09983, 2025 (integrated in [deepspeedai/DeepSpeed](https://github.com/deepspeedai/DeepSpeed)). — Introduces ZeRO-oriented custom lifecycle operators, profile-guided stepped recompilation, parameter alias recomputation, and a multi-stream runtime.
5. SandAI Team. **[MagiCompiler (SandAI-org/MagiCompiler)](https://github.com/SandAI-org/MagiCompiler)**. GitHub Repository. — TorchInductor scheduler-layer compilation extension providing full-layer FSDP compilation, heuristic recomputation, and compute-comm/H2D overlap reordering.
6. Lightning AI Team. **[Lightning Thunder (Lightning-AI/lightning-thunder)](https://github.com/Lightning-AI/lightning-thunder)**. GitHub Repository. — Source-to-source trace compiler for PyTorch featuring a readable `BoundSymbol` IR, composable distributed Transforms, and multi-executor routing.
