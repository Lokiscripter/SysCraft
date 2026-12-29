---
title: "分布式训练的图编译路线：如何让集合通信进入计算图并参与调度"
subtitle: "PyTorch 原生栈的通信入图前提，以及 TorchTitan、MagiCompiler、DeepCompile 与 Thunder 的调度深度与显存权衡"
date: "2026-12-09"
updated: "2026-12-29"
category: "pre-training"
keywords: ["torch.compile", "TorchTitan", "FSDP", "通信重叠", "计算图编译"]
summary: "大规模分布式训练中，运行时预取可以隐藏规整的参数拉取，但难以覆盖跨并行边界的隐式重分布与反向通信。本文说明集合通信进入计算图的四项前提与 PyTorch 原生栈的集成断点，并对比 TorchTitan、MagiCompiler、DeepSpeed DeepCompile 与 Lightning Thunder 的调度层级与选型边界。"
featured: false
---

在大规模分布式训练中，FSDP 或 ZeRO 的运行时预取可以隐藏大部分前向参数拉取时延。对于层结构规整的稠密模型，运行时一边计算当前层，一边提前发起下一层参数的 `All-Gather`，并在反向阶段异步归约梯度。这种调度通常能消除明显的通信等待。

但运行时预取存在明确边界。混合启用序列并行（SP）、张量并行（TP）或专家并行（EP）后，相邻算子对输入张量的切分轴经常不一致。例如，上游输出沿序列维切分，下游矩阵乘却需要不同的分片布局。分布式张量库会在算子交界处隐式插入 `All-Gather`、`Reduce-Scatter` 或 `All-to-All`。这些隐式通信位于用户的预取逻辑之外，且常因 Python hook 或动态控制流触发图中断（graph break）。计算图被割裂后，编译器既无法融合相邻算子，也无法执行全局重排与缓冲区复用。

因此，编译器优化分布式训练的首要步骤，是将集合通信显式表示为计算图节点。只有通信进入计算图，编译器才能在显存与数据依赖约束下统一安排执行顺序。

## 1. 运行时预取的边界与通信入图的前提

让编译器接管分布式通信调度，必须同时满足四项前提。

第一，将集合通信拆分为发起与等待两个阶段（Split-Phase Communication）。阻塞式集合通信会直接卡住计算流，调度器无法调整顺序。图表示必须把一次集合通信拆为异步发起（`launch`）和消费前同步（`wait`）两个节点。拆开后，调度器把发起点前移，把等待点推迟到首个消费者之前，并在中间填充无关的计算核函数。只要这段独立计算窗口满足 $\Delta t_{\text{compute}} \ge t_{\text{comm}}$，计算时间就能覆盖通信耗时。

第二，保证跨 rank 确定性。集合通信要求通信组内所有 rank 按相同顺序发起同类原语。如果编译器在单卡上自由调换通信顺序，或在激活重算（recomputation）时仅在部分 rank 复制了通信节点，集群会直接陷入 NCCL/HCCL 死锁。因此，重算切分与通信重排都必须保持跨卡一致。

第三，区分捕获粒度与优化深度。扩大编译单元决定编译器能跨多少层看到数据依赖。把调度下沉到后端核函数层，决定通信能否精确落入算子融合后的执行空隙。这两个维度互不替代，扩大捕获范围并不会自动带来核函数级重叠。

第四，控制集群编译开销。在千卡集群上，如果每张卡各自追踪计算图并执行自动调优，冷启动编译开销会随卡数线性放大，同时推高主机内存峰值。大规模任务必须借助单卡编译多卡复用、持久化缓存或子图增量重编来约束开销。

![PyTorch 2 三段式编译栈、双阶段通信前提与四类分布式系统的接入层级](./assets/torch-compile-distributed-stack.svg)

## 2. PyTorch 2 编译底座的能力与集成断点

PyTorch 2 的 `torch.compile` 采用三段式架构，也是当前多数分布式编译系统的共同底座。

前端 TorchDynamo 拦截 CPython 帧求值，逐条解析字节码并捕获 FX 计算图。遇到无法安全追踪的语义时，TorchDynamo 立即截断当前图（graph break），回退到 Python 解释器执行。它还为每张子图挂接运行期守卫（guard），校验输入形状、数据类型、对象标识与 DTensor 分片布局。一旦守卫失效，系统会触发重编译。

中端 AOTAutograd 提前追踪前向与反向计算，合成一张联合图（joint graph）。默认切分器通过最小割（min-cut）算法权衡激活保存与反向重算。在分布式场景下，最小割不能随意复制集合通信，且切分结果必须在通信组内保持一致。

后端 TorchInductor 将 FX 节点降级为底层 IR，完成算子融合、显存复用与全局调度，再生成 Triton、C++ 或 CUTLASS 核函数。异步集合通信的 `launch` 与 `wait` 在这一层成为独立调度节点，可以跨越多个融合核函数移动。

在分布式原语层，PyTorch 原生提供了两块基础能力。DTensor 负责在设备网格（DeviceMesh）上传播分片规则，并在布局不匹配时插入重分布通信。Functional Collectives 以纯函数风格把集合通信拆成异步发起张量与 `wait_tensor`，避免原地修改破坏依赖分析。不同并行维度的通信特征如下表所示：

| 并行维度 | 切分目标 | 核心集合通信 | 编译期主要难点 |
| :--- | :--- | :--- | :--- |
| 数据并行（DP） | 训练样本批次 | `All-Reduce` | 反向梯度分桶与反传计算重叠 |
| 分片数据并行（FSDP / ZeRO） | 权重、梯度与优化器状态 | `All-Gather`、`Reduce-Scatter` | 参数生命周期控制与峰值显存约束 |
| 张量并行（TP） | 层内线性投影权重 | `All-Gather`、`All-Reduce`、`Reduce-Scatter` | 单层高频细粒度同步，计算窗口短 |
| 上下文并行（CP） | 序列维激活与 KV | `All-Gather`、`All-Reduce` / Ring P2P | 长序列分块通信与注意力计算流水重叠 |
| 专家并行（EP） | MoE 路由专家权重 | `All-to-All` | 动态 token 路由引起形状波动与重编译 |
| 流水线并行（PP） | 模型层阶段（stage） | 点对点 `Send` / `Recv` | 多微批交错调度与阶段级图边界划分 |

尽管底层原语齐全，原生编译栈在分布式训练的开箱集成上仍有四处断点。

第一，FSDP2 的通信 hook 留在图外。默认配置下，FSDP2 禁止 Dynamo 捕获参数拉取与梯度归约 hook。这些集合通信由独立运行时流发起，TorchInductor 无法对它们执行全局分桶和重排。

第二，流水线并行与编译模块存在接口冲突。原生 PP 调度器默认拒绝接收包裹了 `OptimizedModule` 的 stage。上层框架必须按 stage 重新封装编译入口。

第三，追踪期的 DTensor 分片传播开销偏高。追踪阶段的分片推导与重分布规划常绕过运行期缓存。随着模型层数增加，前端编译耗时会明显上升。

第四，单卡复用缺少完整封装。PyTorch 已提供本地与远端编译缓存、跨卡自动调优及单卡编译入口 `compile_on_one_rank`。但预编译产物分发与配置指纹校验仍需训练框架自行补齐。

## 3. 三条工程路线的实现机制

面对原生栈的四处断点，TorchTitan、MagiCompiler 与 DeepSpeed DeepCompile 从不同编译层级切入，形成了三条不同的工程路线。

![TorchTitan、MagiCompiler 与 DeepCompile 三条分布式图编译路线的内部流水线对比](./assets/comm-scheduling-three-routes.svg)

### 3.1 TorchTitan：双栈隔离风险，用 SimpleFSDP 与整步流水线收拢多维并行

Meta 与 PyTorch 维护的原生预训练框架 TorchTitan 没有用单一路径覆盖所有场景，而是并行维护两条执行栈。

#### 生产路径：区域编译与 CUDA Graph

生产路径只把 RMSNorm、RoPE、损失函数和融合激活等纯计算热点划为编译区域，并强制开启 `fullgraph=True`。区域内一旦发生 graph break，编译直接报错。FSDP2 hook、TP 重分布、PP 调度和激活重算都留在区域之外，外层再叠加 CUDA Graph 降低核函数下发时延。这条路径主动放弃跨通信重排，以换取稳定的数值表现和较低的落地风险。

#### 实验路径：GraphTrainer 与 SimpleFSDP

为了获得跨通信边界的全局视野，GraphTrainer 跳过 Dynamo 字节码捕获，改用 `make_fx` 把前向、损失与反向整体追踪为单张联合 FX 图。追踪前，系统先剥离 DTensor 外壳转为普通张量，运行期再重新包裹，从而避开中途断裂。这套方案依赖 **SimpleFSDP**：它用参数化与 DTensor 重分布表达 FSDP 的 `unshard` 和梯度归约，使集合通信成为显式 FX 节点。配套的 GraphPP 按 stage 或调度动作编译流水线，支持前向与反向复用单图。

整步入图后，GraphTrainer 按四层可组合 FX pass 流水线执行优化。框架同时开放 `register_graph_pass` 与 `extra_passes` 注册自定义改写，并允许关闭可选 pass 做数值对照：

| 流水线阶段 | 代表变换 | 核心职责与排序硬约束 |
| :--- | :--- | :--- |
| 1. 规范化与清理 | 梯度标记移除、图规范化、冗余 `unshard` 去重 | 移除梯度标记为正确性必需步骤，同时清理死代码与重复 `view`/`transpose` 链 |
| 2. 张量级显存策略 | `save` / `recompute` / `cpu_offload` / MoE `paged_stash` | 突破模块边界按张量粒度决策。**选择性重算必须早于 `paged_stash`**，否则重算克隆出的前向节点绕过分页路径，原始填充张量仍留在显存中 |
| 3. 通信分桶与重叠 | 专用 PG/stream 分配、HSDP 梯度次序调整、按块分桶、EP/Async-TP 重叠 | **专用 PG/stream 分配必须早于按块分桶**，使合并后的通信桶继承独立流。EP 重叠与稠密区 FSDP 重叠互斥，Async-TP 紧随分桶之后 |
| 4. 后端降级 | 区域 Inductor 或全图 Inductor、改数值融合开关 | 可选只编译标注子区或整图，用户 `extra_passes` 排在 Inductor 之前执行 |

为了控制百卡以上集群的冷启动编译耗时，TorchTitan 实现了 **Precompile**（单卡预编译、多卡复用）。单个 rank 借助假进程组（Fake Process Group）和虚拟输入，完整跑完追踪、pass 流水线与 Triton 代码生成。随后系统计算配置指纹（覆盖参数形状、精度、并行拓扑、编译开关、框架版本与 GPU 型号），将 FX 图与编译产物序列化落盘。训练启动时，其余 rank 校验指纹后直接加载复用，把集群总编译耗时从 $O(N)$ 压回接近 $O(1)$。

### 3.2 MagiCompiler：下沉至 Inductor SchedulerNode 层的内核级重排

TorchTitan 的通信调度主要停留在 FX 图层。MagiCompiler 则把重排下沉到更贴近硬件执行的 **TorchInductor 调度器层（`SchedulerNode`）**。

MagiCompiler 提供 `@magi_compile` 装饰器，支持类、实例、函数与绑定方法，默认开启 `fullgraph=True` 与 `dynamic=True`。在 FX 层，它先去除 `.item()`、折叠常量、删除无用 `view`/`cast`，并降级 FSDP 的 `prim_redistribute`。它还会插入 copy-engine H2D 搬运、执行启发式激活重算，并允许用自定义算子标注合法的子图边界。当 Inductor 将 FX 降级为底层 IR 并生成 `SchedulerNode` 列表时，MagiCompiler 在代码发射前接管 `reorder_for_compute_comm_overlap_passes` 接口。随后它依次运行代价建模 `SnodeCostProfile`、自动分桶 `FsdpAutoBucket`、FSDP 重叠重排 `FsdpOverlapReorder` 与 H2D 预取重排 `H2dLoadReorder`。

下沉到 `SchedulerNode` 层后，调度器具备四项 FX 层没有的能力。

第一，按融合后的核函数粒度摆放通信。`launch` 与 `wait` 直接落在融合完毕的 Triton 或 CUDA kernel 前后，不再受未融合 FX 节点边界限制。

第二，剔除保守的伪依赖边。Inductor 默认在集合通信之间插入 `WeakDep` 边以维持固定次序。MagiCompiler 过滤这类非数据依赖，只按真实张量读写约束开放重排窗口。

第三，统一编排 H2D 卸载传输。CPU offload 引入的 Host-to-Device 预取节点与集合通信共享同一条核函数时间轴，避免拷贝被挤到计算尾端。

第四，采用 ALAP（As-Late-As-Possible）发射窗口。过早发起预取虽然能遮住通信时延，却会让在途 gather buffer 提前占用显存。MagiCompiler 基于实测或解析核函数耗时构造时间轴。它先把 `wait` 固定在首个消费者之前，再在显存与带宽预算内，将 `launch` 推迟到不暴露通信的最晚时刻：

$$
t_{\text{launch}} = \max(t_{\text{ready}},\, t_{\text{use}} - t_{\text{comm}})
$$

MagiCompiler 没有直接沿用 PyTorch 原生调度器的 `raise_comms` 和 `sink_waits`。原生启发式容易把 H2D 等待误判为集合通信等待。它还可能将无数据依赖的 `empty` 分配节点提到图开头，打乱 offload 的显存水位。此外，各 rank 若根据实测耗时做出不同的局部重排，可能引发死锁。为此，MagiCompiler 引入了 `rank_sync` 模块。编译期各卡先比对通信次序并达成摆放共识。一旦发现某张卡的重排破坏了跨卡一致性，系统立即锁定原序或退回保守模式。

### 3.3 DeepSpeed DeepCompile：把 ZeRO-3 参数生命周期写进计算图

MagiCompiler 聚焦于重排已经入图的通信。DeepSpeed 的 **DeepCompile**（arXiv:2504.09983）直接接管单卡模型，将原本由 Python hook 驱动的 ZeRO-3 重写为编译器可见的分布式计算图。

PyTorch 原生的 `Functional Collectives` 或 `DTensor` 难以直接表达 ZeRO-3，原因在于语义层级不匹配。原生的 `all_gather + wait_tensor` 只表达数据汇聚与同步，**不表达聚合缓冲区的释放时机**。在 ZeRO-3 里，最小调度单元是一条四段参数生命周期：`gather → wait → compute → release`。如果参数分片的 gather buffer 在下游算子读完后未能即时回收，残留的临时张量很快会抵消 ZeRO 节省的静态参数显存。

为此，DeepCompile 设计了一组由 C++ 多流运行时支撑的自定义算子 `dc::*`。这组算子携带 `graph_id`、参数标识 `ds_id` 和引用计数 `n_users`，将完整生命周期写入计算图：

| 自定义算子 | 图级语义与运行时动作 |
| :--- | :--- |
| `dc::allgather_param` | 在计算流记录 producer 完成事件，通信流等待该事件后按 `ds_id` 发起 NCCL `All-Gather` |
| `dc::wait_allgather` | 在消费者算子前让计算流等待通信流完成对应 `ds_id` 的聚合 |
| `dc::release_param` | 按 `n_users` 引用计数，待最后消费者完成后归还 gather buffer，并用 `record_stream` 保障跨流安全 |
| `dc::reduce_grad` | 在独立 Reduce-Scatter 流上配合双缓冲桶归约梯度 |
| `dc::offload_*` / `dc::reload_*` | 在独立传输流上搬运模型权重、中间激活或优化器状态（Host 与 Device 双向拷贝及同步） |
| `dc::end_backward` | 在反向图尾部统一清理通信桶与运行态句柄 |

这组自定义算子利用了编译栈的分层透明边界。对 **Dynamo 与 AOTAutograd**，它们以标准 `call_function` 节点保持透明，从而消除 hook 引发的 graph break。它们同时提供 Meta 实现支持 FakeTensor 传播，并注册副作用防止死代码消除误删通信。对 **TorchInductor**，它们则保持不透明。这样后端融合规则不会打乱流同步与通信次序，调度权留在 DeepCompile 自己的 pass 中。

在切分与调度阶段，DeepCompile 重点处理了两项工程问题。

#### 切分前的参数别名重算（`MUST_RECOMPUTE`）

AOTAutograd 切分联合图时并不知道参数是动态分片的。如果前向对 gather 参数创建了零拷贝 `view` 或降精度 `cast`，默认最小割会把这类别名留在前向输出里供反向读取。这些别名会连带固定底层整块聚合缓冲区，使其无法提前释放。DeepCompile 在联合图切分前，将这些别名节点强制标为 `MUST_RECOMPUTE`。反向阶段按需重建视图，大块聚合缓冲区就能在前向消费完后立即释放。

#### 分步 profiling 重编译与契约化 Pass 组合

DeepCompile 按全局训练步数触发受控重编译。例如，第 0 步只落入 ZeRO 语义并采集 profiling 数据。到达预热步后，系统调用 `torch._dynamo.reset()`，再按实测耗时和显存水位开启 `prefetch` 或 `selective_gather`。其中 `prefetch` 负责前移并合并小 gather，`selective_gather` 则在反向保留高复用参数常驻。当显存受限、必须启用权重、优化器状态或激活三类 `offload_*` 路径时，系统不靠硬编码顺序管理冲突。每个 pass 声明 `provides`、`requires` 和 `conflicts_with` 契约，编译器在编译前自动校验组合合法性。

这套方案的代价同样明确。调度停留在 FX 图层，看不到后端融合完成后的核函数排布。自定义算子对 Inductor 不透明，阻断了通信周边的跨界融合。profiling 与重编译会带来启动开销，因此重调度只能安排在少数预热步。此外，`offload` 与 `prefetch`/`selective_gather` 存在组合互斥，且当前不支持流水线并行。

## 4. 另一条设计路线：Lightning Thunder 的源到源 Trace 架构

前三套系统都建立在 `torch.compile` 的字节码拦截与 Inductor 降级管线之上。**Lightning Thunder** 提供了另一条架构参照。它用可读的源到源（source-to-source）Trace IR 承载并行变换，再按计算区域路由给多个异构执行器。

Thunder 不直接生成设备汇编或 Triton 代码，其编译链路分为三层。

第一层是可读的 Trace 表示。Thunder 捕获 Python 计算后，生成由 `BoundSymbol` 构成的线性 trace，记录算子符号、张量读写关系与源码行号。这套 trace 可以直接导出为可执行的 Python 代码。开发者可以像阅读普通脚本一样核查算子分解与通信插桩，降低分布式编译的排障成本。

第二层是可组合的 Transform 栈。Thunder 支持在 prologue、module 与 post-trace 三个位置叠加变换，分别覆盖输入解包检查、权重改写与前反向计算改写。自动微分、重算、混合精度、量化、CUDA Graph 以及 DDP、FSDP ZeRO-2/3、TP、DTensor 等并行策略，均实现为可叠加的 `Transform`。集合通信原语内置了形状推导（meta）与求导规则，异步返回句柄由 `FutureTensorProxy` 表示。因此，分桶、延后等待与冗余通信消除都在同一层 trace 上完成。

第三层是多执行器优先级路由。面对每个计算区域，Thunder 按优先级询问已注册的执行器，交由首个声明可处理的执行器接管。具体来说，注意力交给 cuDNN 或 SDPA，线性层交给 TransformerEngine 或 Apex。逐元素与规约融合交给 nvFuser 或 `torch.compile`，其余算子回退原生 PyTorch。编译器融合与厂商手写核函数库由此协同工作，而不必二选一。

Thunder 的落地边界也较清晰。它目前按 rank 独立追踪编译，没有跨 rank 产物复用与磁盘持久化缓存。它对动态形状和原地（in-place）操作的支持有限，原生生态也尚未将 PP 和通用 EP 纳入内置变换。尽管如此，它验证了两项实用思路。统一可读的 IR 避免了运行时回调与编译器改写之间的状态割裂，而多执行器路由可以直接复用各厂商的高性能算子库。

## 5. 横向取舍、选型边界与开放工程缺口

把上述五类系统放入二维设计空间，横轴为图捕获范围，纵轴为最深通信调度层级。各方案的工程取舍与组合空白如下图所示：

![五类分布式图编译系统在捕获范围与调度层级上的二维定位及开放空白](./assets/distributed-compiler-tradeoff-map.svg)

从通信表示、显存策略、跨卡确定性与主要工程风险四个维度对照，五类系统的差异汇总如下：

| 对比维度 | PyTorch 原生（默认） | TorchTitan | MagiCompiler | DeepSpeed DeepCompile | Lightning Thunder |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 编译边界 | 函数 / 模块（易 graph break） | 双栈：区域编译 + 整步 `GraphTrainer` | 自定义算子标注的子图 / 整层 | 完整前向/反向联合图 | 可读 Python Trace |
| 通信表示 | Functional Collective / DTensor（FSDP2 默认走 hook） | 生产走 hook，整步走 SimpleFSDP DTensor | Functional Collective + 自定义 H2D | `dc::*` 自定义 C++ 生命周期算子 | 内置通信原语 + `FutureTensorProxy` |
| 最深调度层 | FX（默认通信在图外） | FX 联合图 pass 流水线 | FX 改图 + Inductor `SchedulerNode` | profiling 驱动的 FX 图级调度 | Trace Transform + 多执行器路由 |
| 并行覆盖 | DP / FSDP / TP / SP / CP 组件 | 多维全覆盖（含 PP / EP / CP） | FSDP 权重通信与 H2D 为主（范围较窄） | ZeRO-1/2/3、AutoTP / AutoSP（无 PP） | DDP、FSDP ZeRO-2/3、TP（无原生 PP/EP） |
| 显存优化手段 | 最小割重算、部分卸载 | 张量级重算、CPU Offload、MoE 分页暂存 | 启发式重算、图级 Offload 与 H2D 重排 | 别名重算 + 权重/优化器/激活三类 Offload | Transform 组合重算、量化与卸载 |
| 跨 rank 确定性 | 编译器内建对齐 | 同构图结构确定性 | `rank_sync` 协议共识与安全回退 | profiling 数据跨卡归约对齐 | 按同构程序逐卡一致追踪 |
| 编译规模化 | 基础缓存与机制齐备，缺封装 | Precompile 单卡编译多卡复用 | 缓存与子图 AOT | 有限（预热步重编译开销） | 逐卡独立编译，无跨 rank 复用 |
| 主要工程风险 | graph break 与通信留在图外 | 双栈维护与行为差异成本 | 自定义算子维护成本、并行覆盖有限 | 重编译开销、custom op 阻断后端融合、pass 互斥 | 动态形状/原地操作受限、无跨卡缓存 |

工程选型时，可以先确定团队最紧的硬约束，再匹配起步方案：

| 实际业务约束 | 优先起点 | 选型依据与注意点 |
| :--- | :--- | :--- |
| 已有复杂多维并行（含 PP / TP / CP / EP），稳定性优先 | **TorchTitan** | 生产先用区域编译 + CUDA Graph 落地，再按需验证 `GraphTrainer` 与单卡 Precompile |
| 并行形态已定（以 FSDP 为主），核心瓶颈在权重通信或 H2D 暴露 | **MagiCompiler** | `SchedulerNode` 级 ALAP 重排精准嵌入融合核函数间隙，并带 `rank_sync` 防死锁 |
| 深度绑定 DeepSpeed ZeRO-3，显存容量是最紧约束 | **DeepCompile** | 显式 `release_param` 生命周期与权重/优化器/激活三类 Offload 体系成熟，但需接受预热重编与 pass 互斥 |
| 自研编译 pass、算子融合或需要混用 nvFuser / TE 等多执行器 | **PyTorch 原生** 或 **Thunder** | 原生栈生态兼容性最高。若看重 IR 可读性与多执行器实验速度，Thunder 更轻巧 |
| 同时需要 N 维全并行覆盖与 `SchedulerNode` 级核函数重排 | **当前暂无单一系统** | TorchTitan 调度停留在 FX，MagiCompiler 并行覆盖较窄，DeepCompile 聚焦 ZeRO，仍是行业组合空白 |

> [!NOTE] 二维图右上角的三处未解工程问题
> 当前取舍主要受制于三个尚未打通的环节。
>
> 第一，缺少统一并行感知 IR。现有方案尚未在同一抽象层同时表达 DP/TP/PP/EP/CP 集合通信、copy engine 与 symmetric memory 等硬件搬运原语以及缓冲区释放生命周期，导致每种并行策略都要单独编写 pass。
>
> 第二，缺少显存、通信与重算的联合求解器。现有系统仍存在 `offload` 与 `prefetch`/`selective_gather` 的互斥约束，无法在同一显存预算下统一决定保留、重算、卸载与发射时机。
>
> 第三，缺少规模化与动态自适应编译闭环。工程界仍需将单卡复用推进到分布式并行编译与子图增量重编，让静态计划吸收运行期带宽波动与动态 shape 反馈，并补齐可复现的跨 rank 调度可观测性。

## 参考文献

1. Jason Ansel, Edward Yang, Horace He, et al. **[PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](https://pytorch.org/assets/pytorch2-2.pdf)**. ASPLOS 2024. — 系统阐述 TorchDynamo、AOTAutograd 与 TorchInductor 的三段式编译栈设计与守卫机制。
2. Wanchao Liang, Tianyu Liu, Less Wright, et al. **[TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training](https://arxiv.org/abs/2410.06511)**. arXiv:2410.06511, 2024（开源代码见 [pytorch/torchtitan](https://github.com/pytorch/torchtitan)）. — 介绍 PyTorch 原生多维并行预训练架构、区域编译以及实验性 GraphTrainer 与 Precompile 演进路径。
3. Ruisi Zhang, Tianyu Liu, Will Feng, et al. **[SimpleFSDP: Simpler Fully Sharded Data Parallel with torch.compile](https://arxiv.org/abs/2411.00284)**. arXiv:2411.00284, 2024. — 提出基于参数化与 DTensor 的编译友好 FSDP 实现，将集合通信显式纳入编译优化与分桶重排。
4. Masahiro Tanaka, Duo Li, Umesh Chand, et al. **[DeepCompile: A Compiler-Driven Approach to Optimizing Distributed Deep Learning Training](https://arxiv.org/abs/2504.09983)**. arXiv:2504.09983, 2025（集成于 [deepspeedai/DeepSpeed](https://github.com/deepspeedai/DeepSpeed)）. — 提出面向 ZeRO 的自定义生命周期算子、剖析驱动分步重编译、参数别名重算与多流运行时架构。
5. SandAI Team. **[MagiCompiler (SandAI-org/MagiCompiler)](https://github.com/SandAI-org/MagiCompiler)**. GitHub Repository. — 基于 TorchInductor 调度器层的编译扩展，提供 FSDP 整层编译、启发式重算与计算-通信/H2D 重叠重排。
6. Lightning AI Team. **[Lightning Thunder (Lightning-AI/lightning-thunder)](https://github.com/Lightning-AI/lightning-thunder)**. GitHub Repository. — 面向 PyTorch 的源到源 trace 编译器，采用可读 `BoundSymbol` IR、可组合分布式 Transform 与多执行器路由设计。
