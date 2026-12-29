---
title: "PyTorch H2D/D2H 异步传输与 CPU Offload：锁页内存、数据冒险与双流激活卸载"
subtitle: "虚拟内存与 DMA 搬运路径、多流 CachingAllocator 显存滞留、saved_tensors_hooks 双流激活卸载、昇腾 NPU Swap 协同与训练/RL/推理卸载对比"
date: "2026-12-21"
updated: "2026-12-29"
category: "craft-notes"
keywords: ["CPU Offload", "显存优化", "Pinned Memory", "MindSpeed", "CachingAllocator"]
summary: "本文结合操作系统分页与 GPU DMA 机制，说明 PyTorch H2D/D2H 异步行为矩阵、读写数据冒险与多流 CUDACachingAllocator 滞留问题，给出 saved_tensors_hooks 双流激活卸载与昇腾 NPU MindSpeed Swap 实现，并对比预训练优化器卸载、RL 共卡休眠切换与推理分级 KV Cache 卸载的存储层级与瓶颈边界。"
featured: false
---

在 PyTorch 显存优化与数据加载中，工程师常遇到三类反直觉现象。第一，给 `.to("cuda", non_blocking=True)` 传入异步标记后，Profiler 仍显示主机线程阻塞在拷贝处，GPU 计算流与传输流保持串行。第二，改用预分配锁页内存做异步卸载后，吞吐上升，但训练 Loss 偶发抖动或出现错误数值。第三，引入独立 CUDA Stream 执行异步 D2H 卸载后，显存峰值没有下降，反而随主机下发速度加快持续升高。

这三类现象分别对应三个底层机制：主机虚拟内存与设备 DMA 的寻址边界、异步拷贝的读写数据冒险，以及多流下的缓存分配器回收策略。下文先说明 CUDA 的异步搬运原语、多流分配器回收与双流激活卸载。随后分析昇腾 NPU（`torch_npu` 与 MindSpeed）的 Swap 与重计算协同，并对比预训练优化器卸载、RL 共卡切换与推理分级 KV Cache 卸载。

## 1. 为什么加了 non_blocking=True 依然阻塞：虚拟内存与 GPU DMA

CPU 侧创建的普通张量默认位于**可分页内存（Pageable Memory）**中。操作系统通过内存管理单元（MMU）把物理 RAM 与磁盘交换空间（Swap）映射为连续的虚拟地址空间。用户视角下连续的大张量，在底层可能对应多块离散物理页，部分冷页甚至已被换出到磁盘。CPU 访问不在 RAM 中的页面时会触发缺页异常（Page Fault），由内核将页面从磁盘换回 RAM。

GPU 的直接内存访问引擎（Direct Memory Access, DMA Engine）绕过 CPU 运行，无法响应操作系统的缺页中断。DMA 只能读写物理地址固定的内存页。当 CUDA 驱动从可分页内存向 GPU 显存（H2D）搬运张量时，必须经过两步中转。

第一步是主机侧同步中转。CUDA 驱动在主机 RAM 中分配一块临时锁页中转缓冲区（Pinned Staging Buffer）。CPU 线程把用户可分页张量的全部页面同步拷贝进该中转区，并在必要时先将换出的冷页读回 RAM。

第二步是 DMA 异步搬运。数据落入中转区后，GPU DMA 引擎从固定物理地址经 PCIe 将数据搬入显存。

由于第一步由 CPU 同步执行，主机线程必须阻塞到整块数据拷贝进中转区为止。即使代码传入 `non_blocking=True`，可分页张量也无法绕过这次主机中转拷贝，无法与 GPU 计算核函数有效重叠。

要让 DMA 引擎直接读取用户缓冲区，源张量必须驻留在**锁页内存（Pinned / Page-Locked Memory）**中。CUDA 调用 `cudaHostAlloc()` 或 `cudaHostRegister()` 通知操作系统锁定对应物理页，禁止内核换出或迁移物理页框。拿到固定物理地址后，DMA 引擎直接通过 PCIe 搬运数据，主机线程提交任务后立即返回。

### 锁页分配的常见误区与主机 OOM 风险

实际工程中，锁页内存主要存在两类常见错误用法。

#### 热路径临时调用 `.pin_memory()`

`tensor.pin_memory()` 会在当前 CPU 线程上同步分配锁页缓冲区，并拷贝整块张量数据。在训练循环内写 `x.pin_memory().to("cuda", non_blocking=True)`，等于把驱动内部的中转拷贝显式搬到 Python 主线程执行，同时增加一次分配开销。这种写法的端到端耗时往往高于直接搬运可分页张量。

正确做法是在创建张量或初始化缓冲池时直接申请锁页内存，例如调用 `torch.empty(..., pin_memory=True)`。数据加载场景应在 `DataLoader` 中设置 `pin_memory=True`，让后台线程在数据准备阶段完成锁页。

#### 过量锁页内存与 Linux OOM Killer

直接调用 `cudaHostAlloc()` 和 `cudaFreeHost()` 的系统开销较高。为此，PyTorch 在 `aten/src/ATen/cuda/CachingHostAllocator.cpp` 中实现了主机缓存分配器 `CUDACachingHostAllocator`。它按 2 的幂次对请求尺寸向上取整，并缓存已释放的锁页块，默认不立即归还操作系统。

锁页内存无法被内核换出到磁盘。如果训练循环持续申请动态形状的大尺寸锁页张量，或者 `DataLoader` 的 `num_workers` 过多导致锁页池膨胀，物理 RAM 就会被迅速占满。其他进程被迫频繁换页后，系统最终触发主机 OOM Killer。面对动态序列长度，应采用按桶对齐（Bucketing）或固定容量的预分配复用缓冲池。在阶段切换时，可按需调用 PyTorch 2.5+ 提供的 `torch.cuda.caching_host_allocator_empty_cache()` 归还空闲锁页缓存。

## 2. H2D 与 D2H 异步矩阵：四种组合与两类数据冒险

在 PyTorch 上游 `aten/src/ATen/native/cuda/Copy.cu` 的 `copy_kernel_cuda` 实现中，连续张量在主机与设备之间的拷贝分为两条路径。

当 `non_blocking=False`（默认）时，`copy_kernel_cuda` 调用 `at::cuda::memcpy_and_sync()`。该函数先提交 `cudaMemcpyAsync`，紧接着在当前 CUDA Stream 上调用 `cudaStreamSynchronize`，强制阻塞主机线程直至搬运完成。

当 `non_blocking=True` 时，`copy_kernel_cuda` 直接调用 `cudaMemcpyAsync(dst, src, nbytes, kind, stream)`。随后，函数通过 `at::getHostAllocator(at::kCUDA)->record_event(ptr, ctx, stream.unwrap())` 在主机缓存分配器中为该锁页块登记当前流事件，主机线程不执行流同步并立即返回。

> [!NOTE] `CUDACachingHostAllocator::record_event` 的保护边界
> PyTorch 在 `non_blocking=True` 路径记录主机分配器事件，用于防止**用户释放 Python 张量后，分配器立即把底层锁页块复分给下一次申请**。这能消除分配器层的释放后复用（Use-After-Free）。但该机制不会阻止用户代码**原地覆写仍存活的锁页张量**，也不会阻止 CPU 提前读取尚未写完的 D2H 目标缓冲区。

结合 NVIDIA CUDA C++ Programming Guide 对 `cudaMemcpyAsync` 的同步规范，H2D 与 D2H 在四种内存与阻塞组合下的真实行为如下表所示：

| 传输方向 | 主机内存类型 | `non_blocking` | 主机线程阻塞行为 | 是否经过 Staging Buffer | 能否与计算流重叠 | 数据冒险风险 |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **H2D** | Pageable | `False` | 阻塞至中转与 GPU 拷贝全部结束 | 是 | 否 | 无 |
| **H2D** | Pageable | `True` | 阻塞至 CPU 拷入 Staging Buffer 完成，随后主机返回 | 是 | 否（受主机阻塞与隐式同步制约） | 无（返回时中转已完成，可安全改写源张量） |
| **H2D** | Pinned | `False` | 阻塞至 GPU DMA 拷贝全部结束 | 否 | 否 | 无 |
| **H2D** | Pinned | `True` | 立即返回（纯异步提交） | 否 | **是**（需非默认流） | **H2D 写冒险（WAR）**：CPU 过早原地修改源缓冲区 |
| **D2H** | Pageable | `False` | 阻塞至 GPU 计算、DMA 与中转拷回全部结束 | 是 | 否 | 无 |
| **D2H** | Pageable | `True` | **退化为完全同步阻塞**，直至数据落入可分页目标 | 是 | 否 | 无 |
| **D2H** | Pinned | `False` | 阻塞至 GPU 计算与 DMA 写入锁页目标全部结束 | 否 | 否 | 无 |
| **D2H** | Pinned | `True` | 立即返回（纯异步提交） | 否 | **是**（需非默认流） | **D2H 读冒险（RAW）**：CPU 过早读取目标缓冲区 |

![Pageable 与 Pinned 内存的 DMA 传输路径及 H2D/D2H 异步数据冒险时间窗口](./assets/pytorch-pinned-dma-and-data-hazards.svg)

结合上表，工程落地时需要处理两类具体问题。

#### 避免用 `x.cpu().pin_memory()` 执行 D2H 卸载

`x.cpu()` 先将显存张量经由驱动 Staging Buffer 同步拷入可分页 CPU 内存。紧接着 `.pin_memory()` 又在主线程同步申请锁页内存并再拷贝一次。这种写法既阻塞主线程，又增加一轮主机内存拷贝。高效的异步 D2H 应预先分配锁页目标张量 `cpu_buf = torch.empty(shape, dtype=dtype, pin_memory=True)`，再调用 `cpu_buf.copy_(gpu_tensor, non_blocking=True)`。

#### 用 `torch.cuda.Event` 隔离 H2D WAR 与 D2H RAW 冒险

异步 H2D 对应**写冒险（Write-After-Read, WAR）**。假设代码复用一块静态锁页缓冲区 `h2d_buf`。在 `gpu_tensor.copy_(h2d_buf, non_blocking=True)` 返回后，如果 CPU 立即把下一批输入写入 `h2d_buf`，GPU DMA 引擎可能尚未读完上一批数据，最终送入计算的张量会混入前后两个 batch 的字节。安全做法是在发起异步 H2D 后立即在拷贝流上记录事件 `h2d_done.record(copy_stream)`。下一轮 CPU 复写 `h2d_buf` 前，先调用 `h2d_done.synchronize()` 确认 DMA 已读完。

异步 D2H 对应**读冒险（Read-After-Write, RAW）**。发起 `d2h_buf.copy_(gpu_tensor, non_blocking=True)` 后，函数立即返回。此时 GPU 可能仍在执行前置算子，DMA 尚未将字节写入 `d2h_buf`。如果 CPU 直接读取 `d2h_buf` 做日志统计、校验或落盘，读到的会是旧值或半截数据。PyTorch 官方源码 `torch/autograd/graph.py` 在 `save_on_cpu(pin_memory=True)` 的文档警告中也专门提示了这一点。安全做法是在拷贝流记录 `d2h_done.record(copy_stream)`，CPU 消费 `d2h_buf` 前调用 `d2h_done.synchronize()`。

> [!TIP] 用 `Event` 代替全局 `torch.cuda.synchronize()`
> 当只需要 GPU 等待拷贝完成时（例如计算流消费异步 H2D 结果），在设备侧调用 `compute_stream.wait_event(h2d_done)` 即可，主机线程全程不阻塞。只有当 CPU 线程自身需要读取 D2H 目标或覆写 H2D 源缓冲区时，才调用 `event.synchronize()` 精准等待单个事件。避免使用 `torch.cuda.synchronize()` 阻塞全部计算流与通信流。

## 3. 双流访存计算重叠与多流显存复用问题

要将 H2D / D2H 拷贝真正隐藏在计算耗时中，系统必须同时满足三个条件。

第一，硬件具备独立的 DMA Copy Engine。Volta 及之后的 NVIDIA GPU 以及当代数据中心加速卡配备独立于 SM 计算单元的异步拷贝引擎，支持核函数执行与 PCIe 数据搬移并发。多数数据中心 GPU 同时具备独立的 H2D 与 D2H 双拷贝引擎，支持双向并发。

第二，使用独立的非默认 CUDA Stream。同一条流上的拷贝与算子严格按 FIFO 顺序排队执行。只有把拷贝提交到单独的 `torch.cuda.Stream()`，GPU 调度器才能将其与计算流上的核函数重叠。

第三，使用锁页内存并传入 `non_blocking=True`。这样可以避免触发驱动隐式同步，让主机连续把多阶段任务推入不同流队列。

在双流或三流（`compute_stream` + `d2h_stream` + `h2d_stream`）流水线中，流同步逻辑很直接。前向算完第 $i$ 层后，`compute_stream` 记录 `fwd_done[i]`，`d2h_stream` 执行 `wait_event(fwd_done[i])` 后发起异步 D2H。反向算第 $i$ 层时，`h2d_stream` 提前异步预取第 $i-1$ 层激活并记录 `h2d_done[i-1]`，`compute_stream` 在进入第 $i-1$ 层反向前调用 `wait_event(h2d_done[i-1])`。

但在多流卸载中，更隐蔽的显存异常通常来自 **PyTorch `CUDACachingAllocator` 在多流下的显存回收机制**，而不是流同步本身。

### 单流逻辑复用与 `allocated / active / reserved` 差值

PyTorch 2019 论文第 5.3 节提出的 *one-pool-per-stream* 缓存分配器基于一个核心前提：**CPU 主机下发速度远快于 GPU 设备执行速度**。在单条流上，算子按提交顺序严格串行执行。假设主机在 $t = 100\,\text{ms}$ 申请了一块 $8\,\text{MiB}$ 张量给 `matmul`，并在 $t = 101\,\text{ms}$ 释放了它的 Python 引用。即便 GPU 直到 $t = 200\,\text{ms}$ 才执行该 `matmul`，分配器仍可在 $t = 101\,\text{ms}$ 立即把这块地址逻辑复分给同一流上的后续算子。GPU 硬件保证后续算子一定排在前一个 `matmul` 之后执行，因此不会踩脏内存。

观测 PyTorch 显存统计时，三个关键指标的差值对应两类不同开销。

- `allocated` 统计主机侧仍存活的张量占用的显存，只反映 CPU 引用计数，不代表 GPU 是否计算完毕。
- `active` 统计主机仍存活的张量，加上已在主机释放但因跨流使用尚不能归还空闲池的显存。`active - allocated` 即为多流并发带来的显存滞留量。
- `reserved` 统计分配器向 CUDA 驱动申请的总显存池容量。`reserved - active` 反映缓存空闲块与碎片。面对动态形状碎片，可配置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，利用 CUDA 虚拟内存管理 API 重映射物理页以减少虚拟地址割裂。

### `record_stream()` 的两难：不调用会覆写，调用会推高显存

以典型的异步卸载场景为例。张量 `A` 在 `compute_stream` 上分配并完成计算，随后交给 `d2h_stream` 异步拷往主机。为了释放显存，主机在提交完 `d2h_buf.copy_(A, non_blocking=True)` 后立即执行 `del A`。

如果不做跨流生命周期保护，系统会触发 **Use-After-Free**。`compute_stream` 发现 `A` 的引用计数归零，立即将 `A` 的显存块逻辑复分给下一层前向计算并覆写新数据。此时 `d2h_stream` 上的 DMA 可能尚未开始读取 `A`，最终拷到 CPU 的就是下一层覆写后的错误激活。

PyTorch 传统的保护方式是调用 `A.record_stream(d2h_stream)`，其内部流程分三步。首先，分配器在 `A` 所属的显存块元数据上打上 `d2h_stream` 标记。接着，主机执行 `del A` 后，`allocated` 立刻下降，但分配器检测到跨流标记，不把该块放回 `compute_stream` 的空闲池，而是在 `d2h_stream` 上插入一个 CUDA Event，并将该块留在 `active`（待释放队列）中。此后每当 `compute_stream` 申请新显存时，分配器轮询 `cudaEventQuery()`，**直到 GPU 硬件上的 `d2h_stream` 物理完成拷贝**才回收该块。

这一机制保证了安全，却带来一个反直觉的副作用：**主机下发越快，多流卸载占用的显存越高**。`record_stream()` 放弃了主机时间线上的逻辑复用，改为等待 GPU 物理执行结束。当主机线程快速把几十层前向和几十次异步 D2H 推入队列时，GPU 可能刚算完前两层。后面几十层带 `record_stream()` 标记的块全部滞留在 `active - allocated` 中无法复用，分配器只能不断向驱动申请新显存段，在任何块被回收前就触发 OOM。

### PyTorch 2.8 的解法：CPU-side Stashing 与同步点显式释放

相同的问题也曾出现在分布式训练的异步集合通信（`async_op=True`）中。在 2025 年 4 月合入、随 PyTorch 2.8 发布的提交 [`pytorch/pytorch@35c45a4`](https://github.com/pytorch/pytorch/commit/35c45a4a315425a0940dcc040d8262b6331804dc)（PR `#150398`）中，PyTorch 对 `ProcessGroupNCCL` 做了两项改动。

第一，同步路径移除跳板流。当 `async_op=False` 时，NCCL 核函数直接在当前计算流上启动，省去额外通信流与两次 Event 同步，主机下发开销从约 $70\,\mu\text{s}$ 降至约 $35\,\mu\text{s}$。

第二，移除 `record_stream`，改用主机侧暂存（CPU-side Stashing）。当 `async_op=True` 时，通信句柄不再对输入输出张量调用 `record_stream()`，改为在 CPU 侧用列表暂存张量引用以延长其主机生命周期。等到调用方执行 `work.wait()` 并在计算流上插入 `wait_event(comm_done)` 之后，主线程立即清空暂存列表释放引用。

「暂存引用 + `wait_event` 后立即释放」能够消除显存滞留，原因在于它重新建立了**流间全序关系**。一旦 `compute_stream` 在主机时间线上排入 `wait_event(side_done)`，GPU 硬件就保证 `compute_stream` 后续提交的算子排在 `side_stream` 任务之后执行。此时在主机侧丢弃暂存引用，该显存块没有 `record_stream` 标记。分配器无需等待 GPU 物理跑完，即可在主机时间线上**立即将这块显存逻辑复分给 `wait_event` 之后的算子**。

自定义异步 D2H 激活卸载可以直接复用同一模式。不要在 `pack_hook` 中对每层激活无节制地调用 `record_stream(d2h_stream)` 后立刻 `del`，否则高速主机下发会迅速拉高 `active - allocated`。应由卸载管理器在 CPU 侧暂存正在 D2H 的 GPU 张量引用，并用滑动窗口限制在途（in-flight）层数（例如窗口大小 $W = 1$ 或 $2$）。当第 $i + W$ 层前向开始前，管理器在 `compute_stream` 上对第 $i$ 层的 `d2h_done[i]` 执行 `wait_event`（设备侧排队，不阻塞 CPU），然后立即弹出第 $i$ 层的 GPU 引用。此时第 $i$ 层的显存块立即归还 `compute_stream` 空闲池供后续层逻辑复用，激活显存上界被严格锁定在 $W$ 层之内。

![多流 CUDACachingAllocator 中 record_stream 延迟回收滞留与 PyTorch 2.8 CPU-Side Stashing 零等待逻辑复用对比](./assets/pytorch-multistream-allocator-stashing.svg)

## 4. 大模型训练中的分层异步 Activation Offload 与带宽边界

在大模型训练中，中间激活（`saved_featureMap`）随 batch size、序列长度和层数线性增长，在长上下文场景下常占显存主体。PyTorch 提供了拦截自动微分保存张量的底层接口 `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)`。前向执行时，每当线性层、Attention 或 LayerNorm 等算子需要把张量存进 Autograd 计算图，PyTorch 自动调用 `pack_hook(tensor)`，计算图仅保存其返回的轻量句柄。反向传播执行到对应节点时，PyTorch 自动调用 `unpack_hook(packed)` 还原出 GPU 张量。

### 为什么原生 `save_on_cpu` 难以满足大模型训练需求

PyTorch 内置的 `torch.autograd.graph.save_on_cpu(pin_memory=True)` 是 `saved_tensors_hooks` 的薄封装。在 `torch/autograd/graph.py` 中，`pack_to_cpu` 在当前流上申请锁页内存并执行 `packed.copy_(tensor, non_blocking=True)`，`unpack_from_cpu` 在反向需要该张量时执行 `tensor.to(device, non_blocking=True)`。

这种实现用于大模型训练存在两个直接缺陷。

第一，拷贝与计算共享默认流，无法重叠。`pack_to_cpu` 和 `unpack_from_cpu` 都在当前计算流提交拷贝。GPU 必须算完等拷贝、拷完再计算，PCIe 传输时间全部暴露在关键路径上。

第二，反向缺少提前预取（Prefetch）。`unpack_hook` 直到反向算子即将执行时才发起 H2D。即便把 H2D 移到独立流，计算流也只能原地等待数据传完，无法隐藏延迟。

### 开源框架的分层与细粒度双流预取设计

NVIDIA TransformerEngine（`transformer_engine/pytorch/cpu_offload.py` 中的 `get_cpu_offload_context` 与 `OffloadSynchronizer`）、Megatron-Core（`megatron/core/activation_policy/offload/fine_grained_activation_offload.py` 中的 `PipelineOffloadManager` 与 `ChunkOffloadHandler`）以及 TorchTitan Activation Offloading 采用了一套相似的三步流水架构。

第一，按层或子模块分组（Tensor Group）。框架把单个 Transformer 层或细粒度子模块（如 `attn_norm`、`qkv_linear`、`core_attn`、`mlp_norm`、`moe_act`）内被 `pack_hook` 拦截的激活归入同一组，避免为每个小张量单独创建 Event 同步。

第二，前向异步 D2H 配合窗口化暂存释放。第 $L_i$ 层前向结束时，`compute_stream` 记录 `fwd_done[i]`，`d2h_stream` 等待该事件后将整组张量异步拷往预分配锁页缓冲池。在第 $L_{i+1}$ 层结束前，`compute_stream.wait_event(d2h_done[i])` 配合弹出暂存引用，安全释放 $L_i$ 的 GPU 显存块。

第三，反向提前 $k$ 层异步预取 H2D。反向按 $L_{N-1} \to \dots \to L_0$ 逆序执行。当第 $L_i$ 层反向启动时（通常借助反向钩子或调度边界），`h2d_stream` 提前异步发起第 $L_{i-1}$ 层（或第 $L_{i-k}$ 层）激活的 H2D 预取并记录 `h2d_done[i-1]`。当反向推进到第 $L_{i-1}$ 层触发 `unpack_hook` 时，数据已在后台搬入 HBM，`compute_stream` 只需执行一次轻量的 `wait_event(h2d_done[i-1])` 即可直接计算。

![大模型分层激活卸载的双流重叠甘特时序图与 PCIe 掩盖条件](./assets/pytorch-dual-stream-offload-timeline.svg)

预取窗口 $k$（类似 TorchTitan 中的 `defer` 或 prefetch 深度）在掩盖时间与显存收益之间形成权衡。增大 $k$ 会给 H2D 留出更充裕的重叠窗口，但同时有 $k$ 层预取激活驻留在 HBM 中，削减净显存节省量。稠密 Transformer 各层激活尺寸与耗时均匀，通常 $k=1$ 即可平滑流水。MoE 模型激活体积更大且可能伴随动态通信波动，通常需要更保守的预取窗口，或仅卸载选定子模块。

### 定量算术边界：何时可隐藏传输开销，何时打满 PCIe

双流异步卸载能否接近零性能损耗，取决于单层卸载字节数 $B_{\text{act}}$、实测有效单向 PCIe 带宽 $\text{BW}_{\text{PCIe}}$ 与单层计算耗时之间的不等式。单向数据搬运耗时为：

$$
t_{\text{transfer}} = \frac{B_{\text{act}}}{\text{BW}_{\text{PCIe}}}
$$

要将前向 D2H 与反向 H2D 完全隐藏在邻层计算时间内，必须同时满足：

$$
t_{\text{D2H}} = \frac{B_{\text{act}}}{\text{BW}_{\text{D2H}}} \le t_{\text{fwd}}, \qquad t_{\text{H2D}} = \frac{B_{\text{act}}}{\text{BW}_{\text{H2D}}} \le t_{\text{bwd}}
$$

工程核算时要考虑两项现实约束。

首先，实测有效带宽低于理论峰值。PCIe Gen4 x16 的单向理论带宽为 $31.5\,\text{GB/s}$，扣除协议开销后锁页 DMA 实测单向吞吐通常为 $24\text{--}26\,\text{GB/s}$。PCIe Gen5 x16 实测单向约为 $50\text{--}56\,\text{GB/s}$。在 8 卡节点上，如果多张 GPU 共享同一颗 CPU Socket 的 PCIe Root Complex 与内存通道，8 卡同时发起激活卸载时单卡可用主机内存带宽还会进一步下降。

其次，前向比反向更容易暴露带宽瓶颈。Transformer 单层反向计算量约为前向的 $2\times$（$t_{\text{bwd}} \approx 2 t_{\text{fwd}}$），但 D2H 与 H2D 搬运的数据量相同，因此前向 D2H 会先于反向 H2D 触及带宽上限。举例来说，若单层保存激活 $B_{\text{act}} = 512\,\text{MB}$，在实测 $25\,\text{GB/s}$ 的 PCIe Gen4 链路上，搬运耗时约 $20.5\,\text{ms}$。如果该层前向计算只需 $12\,\text{ms}$，全量卸载每层就会多出 $8.5\,\text{ms}$ 的纯等待气泡。

因此，长上下文训练通常将 **Activation Offload** 与 **Activation Checkpointing（重计算）** 按算子特征分工：

| 算子 / 激活类型 | 显存占比 | 重计算 FLOPs 开销 | 推荐显存优化策略 |
| :--- | :--- | :--- | :--- |
| LayerNorm / RMSNorm、SiLU / SwiGLU、Dropout、Softmax 中间量 | 高（往往与序列长度、隐层或注意力头数强相关） | 极低（访存密集型，重算耗时很短） | **优先重计算**（或融合算子如 FlashAttention 直接不保存中间矩阵） |
| Attention 输出、大型线性层输入（当 $t_{\text{transfer}} \le t_{\text{fwd}}$ 时） | 中至高 | 高（矩阵乘重算直接损耗 MFU） | **优先异步 CPU Offload**（用空闲 PCIe 带宽换取零额外 FLOPs） |
| 超大词表 LM Head logits 与反向保存张量 | 极高（$\mathcal{O}(S \cdot V)$） | 不适合整块搬运（单次搬运通常超过数 GiB） | **先做结构级分块消除**（见文末 ChunkLoss 与 CP LogP 文章），再考虑卸载 |

### 模板代码一：带 Event 安全栅栏的异步锁页缓冲环

下面这段骨架复用预先分配好的锁页缓冲区 `torch.empty(shape, dtype=dtype, pin_memory=True)`，用细粒度 `torch.cuda.Event` 消除 H2D WAR 与 D2H RAW 冒险。全程不调用全局 `torch.cuda.synchronize()`，未记录过的 `Event.synchronize()` 在 PyTorch CUDA 中会安全空返回：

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

### 模板代码二：基于 `saved_tensors_hooks` 的分层异步卸载与预取

下面四个函数对应「前向异步 D2H 暂存 → 窗口点对齐释放 → 反向提前 1 层 H2D 预取 → 反向等待恢复」四步流程。预取目标 `dst` 在 `compute_stream` 上分配，使其生命周期始终归属主计算流缓存池，避免触发 `record_stream()` 滞留：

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

接入训练循环时，按层维护 `entries[layer_idx]` 列表。前向阶段，在每层使用 `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` 包裹计算，同时跳过非 CUDA 张量、元素数低于阈值（如 `4096`）的小张量，以及无需卸载的最后一层。进入第 `i + W` 层前，对第 `i` 层批量调用 `release_stashed` 释放显存。反向阶段，在第 `i` 层注册 `register_full_backward_pre_hook` 提前触发第 `i - 1` 层的 `prefetch_h2d`。当反向推进到第 `i - 1` 层的 `unpack` 时，直接执行 `unpack_wait` 投入计算，若尚未预取则回退为现场拉取。

## 5. 昇腾 NPU 上的 Swap 机制与重计算协同

「锁页内存 + 独立拷贝流 + Event 栅栏 + `saved_tensors_hooks`」的异步卸载架构并非 CUDA 专属。在昇腾 NPU 开源生态（`Ascend/pytorch` `torch_npu` 与 `Ascend/MindSpeed`）中，底层同样由独立 DMA 引擎、`torch_npu.npu.Stream`、`torch.npu.Event` 与主机锁页内存共同驱动 H2D/D2H 拷贝与计算并行。

### 5.1 MindSpeed `--swap-attention` 的四阶段实现

在 `Ascend/MindSpeed`（`mindspeed/core/memory/swap_attention/prefetch.py` 与 `swap_attention_apply.py`）中，`--swap-attention` 依靠 `AdaptiveRecomputeSwapReg`、`SwapPrefetch` 与 `SwapTensor` 三个组件，将 Attention 及指定模块的中间激活异步换出至 Host 锁页内存，并在反向前预取回 NPU HBM。整个生命周期分为四个阶段。

#### 阶段一：改写模块 `forward` 并挂载 `saved_tensors_hooks`

初始化阶段，`AdaptiveRecomputeSwapReg` 递归遍历模型各层，筛选出 `--swap-modules` 命中的子模块。默认配置为 `"input_norm,self_attention,post_attention_norm"`，MCore 模式下默认聚焦 `self_attention`。随后框架调用 `hook_swap_manager_forward` 重写模块 `forward`，将前向执行包裹在 `torch.autograd.graph.saved_tensors_hooks(self.pack_hook, self.unpack_hook)` 上下文中。

#### 阶段二：`pack_hook` 过滤与异步 D2H（`"device" -> "d2h"`）

前向算子保存中间张量时，`no_swap_tensor` 先过滤掉三类张量：体积过小的张量（阈值 `numel * element_size * 2 < 1024 * 1024`，即小于 $512\,\text{KiB}$）、无 `grad_fn` 的叶张量（如模型权重），以及非完整存储的切片视图。这样可以避免大量小张量拖慢主机下发与 DMA 效率。

通过过滤的激活封装为 `SwapTensor`。MindSpeed 预先申请同形状锁页张量 `torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True, device="cpu")`，并在计算流上记录 `forward_event = torch.npu.Event()`。接着切换到独立的 `prefetch_stream`，先执行 `wait_event(forward_event)`，再提交 `non_blocking=True` 异步 D2H 拷贝（连续存储直接走 `storage().copy_()`）。

#### 阶段三：前向后置钩子对齐流并原地清空存储（`"d2h" -> "host"`）

MindSpeed 在目标层注册 `register_forward_hook` 触发 `sync_d2h(module_name)`。前向完成该层计算进入钩子时，对首张量调用 `torch.npu.current_stream().wait_stream(stream)` 建立流间全序关系。随后直接调用 **`tensor.storage().resize_(0)`** 将 NPU HBM 存储块立即归还 `NPUCachingAllocator`，同时在 Autograd 图中保留 `SwapTensor` 对象及其 `storage_size`、`tensor_cpu` 元数据。与第 3 节「对齐事件后立即释放显存」思路一致，这种写法避免了 `record_stream` 导致的 `active_awaiting_free` 滞留。

#### 阶段四：反向提前预取 H2D 与等待恢复（`"host" -> "h2d" -> "device"`）

框架在模块上注册反向钩子触发 `h2d(module_name)`，按预设间隔 `interval` 提前锁定待恢复层（`swap_tensor.layer_id + interval == cur_layer_id`）。计算流先记录 `backward_event`，再调用 `tensor.storage().resize_(self.storage_size)` 重新申请 HBM 空间。随后 `prefetch_stream` 等待 `backward_event`，将 `tensor_cpu` 异步拷回设备并记录 `h2d_event`。当反向推进到该层触发 `unpack_hook` 时，对尾张量执行 `wait_h2d_finished` 等待拷贝流就绪即可投入反传计算。

![昇腾 NPU MindSpeed --swap-attention 的 SwapTensor 四态生命周期与单层选择性重计算协同架构](./assets/ascend-mindspeed-swap-attention-flow.svg)

下面这段骨架展示了 `torch_npu` 下基于 `storage().resize_(0)` 的 `SwapTensor` 四态流转。同层包含多个张量时，只需在首尾张量执行一次 `wait_stream` 即可对齐整组拷贝：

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

### 5.2 Swap 与选择性重计算的协同分工

全量重计算可以压低激活显存，但额外前向计算会直接降低 MFU。全量 Swap 则受限于主机-设备链路带宽，一旦单层换出字节数超过带宽预算，就会产生等待气泡。MindSpeed 组合 `--swap-attention` 与 `--recompute-num-layers [int]`（以及 `adaptive_recomputing` / `smart_swap` 自动搜索模块），让两类机制按算子特征分工。

选择性重计算接管轻量算子与浅层 FFN。Norm、激活函数、Dropout 以及配置层数内的 MLP 全连接前向具有较低的单位显存重算代价。把这类张量交给重计算，可以避免零散小张量占满主机-设备 PCIe / HCCS 带宽。

异步 Swap 接管高算力占比的 Attention 激活。在开启 FlashAttention 融合算子的前提下，框架对每层 Attention 保存的中间激活执行异步 D2H 与反向预取。只要单层换出和预取满足 $t_{\text{swap}} \le t_{\text{layer}}$，就能在不增加前向重算 FLOPs 的条件下释放大片 HBM。

在多卡昇腾节点上开启 Swap 时，主机侧 NUMA 拓扑对锁页拷贝吞吐影响显著。如果进程分配的锁页内存落在远端 CPU Socket，跨 NUMA 访存会导致步时抖动。MindSpeed 官方文档建议启用粗粒度绑核，将训练进程绑定到对应 NPU 直连的 NUMA CPU 核心：

```bash title="bind_npu_numa.sh"
export CPU_AFFINITY_CONF=1,lazy_bind:0
```

### 5.3 昇腾生态配套的显存协同特性

除激活层面的 `--swap-attention` 外，公开的 `Ascend/MindSpeed` 仓库还提供三项与主机内存或片上空间协同的特性。关于 `NPUCachingAllocator`、`NpuWorkspaceAllocator` 与 `PYTORCH_NPU_ALLOC_CONF` 底层分配器机制，可对照站内 [昇腾 NPU 显存分层与排障实践](/post/ascend-npu-memory-tuning)。

#### `SwapManager` 池化与自动策略搜索

在 `mindspeed/core/memory/adaptive_recomputing/swap_manager.py` 与 `smart_swap/swap_manager.py` 中，`SwapManager` 统一记录 `device_tensors` 与 `host_tensors` 并统计换出总量。`smart_swap` 按「Warmup → Policy Search → Stable」三阶段自动搜索换入换出策略，减少手工调参与锁页碎片。

#### `--swap-optimizer`：分布式优化器分块换入换出

在 `mindspeed/core/optimizer/swap_optimizer/swap_optimizer.py` 中，`SwapDistributedOptimizer` 配合 `--use-distributed-optimizer` 与 `fused_adamw` 工作。初始化阶段，框架每从 BF16 模型权重拷贝一份 FP32 主权重，就立刻换出到主机内存，避免初始化峰值过高。前反向期间，FP32 主权重与 AdamW 一/二阶动量（共 $12\Psi$ 字节）全部驻留 Host，设备侧仅保留逻辑视图。

进入 `step()` 更新阶段时，优化器按 `--swap-optimizer-times`（默认 `16`）切分参数块，并通过独立的 `swap_to_device_stream` 与 `swap_to_host_stream` 流水化执行三步：H2D 加载分块、`npu_apply_fused_adamw_v2` 更新并回写 BF16 权重、D2H 换出释放 HBM。同时，下一轮 H2D 强制等待前一轮 D2H 完成，从而锁定显存上界。

#### `--reuse-fp32-param`：HBM 片上参数副本复用

`--reuse-fp32-param` 是与 `--swap-optimizer` 互斥的零搬运方案。该方法利用 $\text{FP32} = \text{BF16} + \text{Residual}$ 的 IEEE 754 拆分规则，在 HBM 内部直接复用 BF16 权重存放 FP32 高 16 位，仅额外保留 16 位残差，前向与更新前通过无损整数加减互转。在分布式优化器场景下，该方案可节省 $2\Psi / \text{DP}$ 字节静态显存，不占用主机-设备带宽，官方多模型测试中性能损耗低于 $1\%$。

## 6. 训练、RL 共卡与推理中的跨层级卸载对比

将视野扩展到完整的大模型系统栈，各类卸载方案均围绕三层物理存储工作。**L1 Device HBM** 带宽最高但容量最小。**L2 Host Pinned DRAM** 带宽居中且容量达 TB 级。**L3 NVMe SSD 与跨节点 RDMA 内存池** 提供集群级容量。不同负载的差异落在三个维度：搬运对象、同步边界和决定吞吐的瓶颈公式。

![训练激活卸载、优化器与 RL 共卡切换以及推理分级 KV Cache 的存储层级与延迟掩盖对比](./assets/offload-ecosystem-tiers-and-overlap.svg)

### 6.1 预训练与微调：优化器状态、权重与细粒度激活卸载

预训练与微调场景按卸载对象与粒度分为两条路线。

#### 优化器状态与参数卸载：ZeRO-Offload、ZeRO-Infinity 与 FSDP2

**ZeRO-Offload**（`arXiv:2101.06840`）将混合精度训练中占比最大的 FP32 优化器状态与梯度卸载至 Host DRAM，并把 Adam 参数更新迁移到主机端。它通过 SIMD 向量化的 `DeepSpeedCPUAdam` 与 GPU 反向计算按桶重叠，使单卡即可训练百亿级模型。其瓶颈在于主机-设备 PCIe 带宽与 CPU 计算速率。当 batch size 偏小、单步 GPU 反传时间短于梯度 D2H 加 CPU Adam 更新时间时，主机更新会直接增加单步耗时。

**ZeRO-Infinity**（`arXiv:2104.07857`）把存储层次延伸到 L3 NVMe SSD。它结合 ZeRO-3 全量分片与异步 NVMe IO 预取引擎，使参数、梯度与优化器状态都能按需在 HBM、Host DRAM 与 NVMe 之间流动。这套机制突破了主机 RAM 容量上限，但高度依赖 NVMe 聚合带宽与较大的有效 batch size，小批量训练下 NVMe IO 延迟难以完全隐藏。

**PyTorch FSDP2 `CPUOffloadPolicy(pin_memory=True)`**（`torch/distributed/fsdp/_fully_shard/_fsdp_api.py`）将分片参数、梯度与优化器状态统一驻留在主机锁页内存。前向与反向中，每个 FSDP 单元在执行 All-Gather 前先异步 H2D 拷入分片参数。计算完毕按 `reshard_after_forward` 释放全量权重，反向结束后再将分片梯度 D2H 拷回主机并在 CPU 执行优化器更新。相比按层卸载激活，全量参数与优化器卸载的静态显存压缩幅度更大。但每步跨 PCIe 搬运量与模型参数量 $\Psi$ 成正比，吞吐折损通常高于选择性激活卸载。

#### 逐层与子模块级细粒度激活卸载

Megatron-Core（`fine_grained_activation_offload.py`）、NVIDIA TransformerEngine（`cpu_offload.py`）、TorchTitan Activation Offloading 与昇腾 MindSpeed `--swap-attention` 采取更轻量的策略。模型权重与优化器状态留在 HBM，常配合分布式优化器分片。仅长序列下显著增长的中间激活按层或子模块异步卸载到 L2 Host Pinned DRAM。

四套框架分别面向 CUDA 与昇腾 NPU，但底层结构相同。它们都通过 `saved_tensors_hooks` 拦截保存张量，并用独立拷贝流与 Event Fence 构建双流流水。结合选择性重计算后，系统将单层搬运耗时压在 $t_{\text{transfer}} \le t_{\text{layer}}$ 以内，实现接近零的额外计算开销。

### 6.2 RL 后训练共卡的阶段间权重与状态卸载

在 PPO / GRPO 等大语言模型强化学习系统中，为提高集群利用率，`verl` 与 `THUDM/slime` 等开源框架普遍采用**共卡混合引擎（Colocated Hybrid Engine）**。同一批物理 GPU 或 NPU 在时间上交替运行两个阶段。**Rollout 推理生成**由 vLLM 或 SGLang 驱动，需要模型权重与大片 KV Cache 池。**Actor / Critic 训练更新**由 FSDP 或 Megatron 驱动，需要训练权重、梯度、激活与 FP32 优化器状态。两个阶段无法同时驻留 HBM，必须在阶段边界执行大粒度卸载与恢复。

#### 训练阶段退出与状态卸载

Actor 更新完成后，训练引擎将优化器状态、梯度以及非活跃角色参数（如 Reference / Critic 权重）批量卸载到 Host 锁页内存，并清空缓存池，为推理引擎腾出连续 HBM 空间。

#### 推理引擎休眠与唤醒：vLLM Sleep Mode 与 SGLang Memory Saver

如果每次阶段切换都销毁并重启推理进程，模型加载、JIT 编译与 CUDA Graph 捕获会消耗数十秒。现代推理引擎改用底层虚拟内存管理 API 解绑物理显存页，同时保留进程、虚拟地址空间与计算图元数据。

**vLLM Sleep Mode**（`CuMemAllocator`，昇腾侧 `vllm-ascend` 为 `CaMemAllocator`）在 `vllm/device_allocator/cumem.py` 中通过 `cuMemUnmap` 与 `cuMemRelease` 按 tag（`"weights"` 与 `"kv_cache"`）管理显存池。**Level 1**（`sleep(level=1)`）将模型权重备份至 CPU 内存并丢弃 KV Cache，适合休眠后恢复同一权重继续推理。**Level 2**（`sleep(level=2)`）直接丢弃参数与 KV Cache 的物理页，仅在 Host 备份少量加载期非参数状态（如 RoPE 缩放表），专为 RLHF 权重更新设计。这样既不占用 Host RAM 备份即将失效的旧权重，也不与共卡训练器争抢主机内存。唤醒时分阶段执行：`wake_up(tags=["weights"])` 先重映射权重物理页，随后通过集合通信原地写入新权重。最后调用 `wake_up(tags=["kv_cache"])` 重分配 KV 池，避免旧权重、新权重与 KV 池同时叠加导致 OOM。

**SGLang Memory Saver**（`--enable-memory-saver`）提供 `release_memory_occupation(tags=...)` 与 `resume_memory_occupation(tags=...)` 接口。框架在 Rollout 结束后释放权重与 KV 显存占用，训练结束后恢复显存池，并通过 `update_weights_from_tensor` 接收新策略权重。

> [!IMPORTANT] 共卡 RL 卸载的指标从「单层掩盖」变成「阶段切换停顿」
> 逐层激活卸载追求将每层搬运藏进邻层计算（$t_{\text{transfer}} \le t_{\text{layer}}$）。RL 共卡则处于全局阶段同步屏障，卸载与唤醒期间计算单元空转，所有数据搬运与物理页重映射都直接计入**阶段切换停顿时间 $T_{\text{switch}} \approx B_{\text{state}} / \text{BW}_{\text{PCIe}} + T_{\text{remap}}$**。压缩 $T_{\text{switch}}$ 有三个直接手段。一是使用 Level 2 跳过旧权重 D2H 备份，二是用预分配锁页池配合多线程或异步流跑满 PCIe 带宽，三是借助 `cuMem` / CANN 虚拟内存物理页回收消除进程重启开销。

### 6.3 大模型推理的分级 KV Cache 卸载与按层预取

在长上下文文档分析、多轮对话与 Agentic 推理中，跨请求共享的公共前缀 KV Cache 规模容易超过单卡 HBM 容量。如果逐出前缀后每次重新 Prefill，会重复消耗计算并推高首字延迟（TTFT）。推理引擎因此将 KV Cache 扩展为 **L1 HBM ↔ L2 Host Pinned DRAM ↔ L3 分布式存储/RDMA 内存池** 三层架构。

#### SGLang HiCache 与按层异步预取

SGLang HiCache 在原生 RadixAttention（原理详见站内 [SGLang RadixAttention 前缀缓存机制](/post/sglang-radix-kv-cache)）之上引入分级缓存（`python/sglang/srt/mem_cache/`）。其中 `pool/` 管理 L1 设备侧热前缀，`pool_host/` 管理 L2 主机锁页镜像，`storage/` 对接 Mooncake Store、3FS 与 NIXL 等 L3 远端存储实现跨实例共享。

当 L1 未命中而 L2 命中前缀时，HiCache 不等待全部层搬完才启动计算，而是通过独立拷贝流执行**按层异步预取（Layer-wise Prefetch）**。计算流执行第 $\ell - 1$ 层 Attention 与 FFN 时，拷贝流并行把第 $\ell$ 层命中的 KV 块从主机锁页内存搬回 HBM。只要满足 $t_{\text{H2D},\ell} \le t_{\text{fwd},\ell-1}$，就能把 H2D 延迟隐藏在前向计算中。此外，SGLang 在 `l2_transfer.py` 中记录了一类阻塞问题：大块 KV 走直接 DMA 拷贝引擎时，可能排在前向小块元数据 H2D 拷贝之前，引发队列头阻塞（Head-of-Line Blocking）。工程上需要通过专用 kernel 写入元数据或隔离流队列来消除停顿。

#### vLLM KV Offloading 与 LMCache

**LMCache**（`arXiv:2510.09665`）通过标准 KV Connector 解耦缓存层与推理引擎，例如在 vLLM 中配置 `--kv-offloading-backend lmcache`。它将前缀 KV 异步批量卸载至主机锁页内存、本地磁盘或远端共享池。结合计算-IO 流水线与 Prefill-Decode 分离跨节点搬运后，系统在多轮问答与长文档复用负载中明显降低了 TTFT。

#### Mooncake 全局 KV Cache 池

**Mooncake**（`arXiv:2407.00079`，USENIX FAST 2025 Best Paper）以全局 KV Cache 池为中心解耦 Prefill 与 Decode 集群。它将集群中闲置的 CPU DRAM、SSD 与 RDMA 网卡（InfiniBand / RoCE）统一纳管为分布式缓存层，借助 Mooncake Transfer Engine 通过 RDMA 零拷贝向 Prefill/Decode 节点异步传输 KV 块，同时可作为 SGLang HiCache 的 L3 后端协同工作。

### 6.4 各类搬运与卸载机制横向对比

| 系统 / 机制 | 主要卸载对象 | 目标存储层级 | 同步与延迟掩盖机制 | 核心瓶颈与工程判据 |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSpeed ZeRO-Offload / Infinity** | FP32 优化器状态、梯度、分片参数 | L1 HBM ↔ L2 Host DRAM（Infinity 扩至 L3 NVMe） | 按桶异步 D2H 与 `DeepSpeedCPUAdam` 反向计算重叠，NVMe 异步预取 | PCIe 带宽、CPU 步进算力与 NVMe 聚合带宽，小 batch 易暴露 CPU/IO 瓶颈 |
| **PyTorch FSDP2 `CPUOffloadPolicy`** | 分片参数、分片梯度、优化器状态 | L1 HBM ↔ L2 Host Pinned DRAM | 前反向按 FSDP 单元先 H2D 再 All-Gather，CPU 执行优化器 `step()` | 每步搬运量随参数量 $\Psi$ 线性增长，吞吐受 PCIe 往返带宽约束 |
| **Megatron-Core / TE / TorchTitan 激活卸载** | Transformer 层或子模块中间激活 | L1 HBM ↔ L2 Host Pinned DRAM | `saved_tensors_hooks` + 独立 D2H/H2D 流 + Event 栅栏 + 提前 $k$ 层预取 | 需满足 $t_{\text{D2H}} \le t_{\text{fwd}}$ 且与选择性重计算配合 |
| **昇腾 MindSpeed `--swap-attention` / `--swap-optimizer`** | Attention 激活 / 分布式优化器 FP32 状态 | L1 NPU HBM ↔ L2 Host Pinned DRAM | `saved_tensors_hooks` + `prefetch_stream` + `storage().resize_(0)` 释放，优化器按 `swap_optimizer_times` 双流分块更新 | PCIe / HCCS 带宽与跨 NUMA 访存抖动（需 `CPU_AFFINITY_CONF` 绑核），需配合 FlashAttention 与重计算分工 |
| **共卡 RL 卸载（`verl` / `slime` + vLLM Sleep / SGLang Memory Saver）** | 训练器优化器与梯度，推理权重与 KV 池物理页 | L1 HBM ↔ L2 Host Pinned DRAM（Level 2 直接丢弃物理页） | 阶段屏障 + `CuMemAllocator` / `CaMemAllocator` 物理页解绑重映射 + 分 tag 唤醒 | 阶段切换停顿 $T_{\text{switch}} \approx B_{\text{state}} / \text{BW}_{\text{PCIe}} + T_{\text{remap}}$，以及主机 RAM 峰值竞争 |
| **推理分级 KV 卸载（SGLang HiCache / LMCache / Mooncake）** | 长上下文与多轮对话前缀 KV Cache | L1 HBM ↔ L2 Pinned DRAM ↔ L3 RDMA / SSD 池 | 后台异步逐出写回，命中前缀按层异步 H2D / RDMA 预取 | 需满足 $t_{\text{H2D},\ell} \le t_{\text{fwd},\ell-1}$ 且避免大块 DMA 阻塞元数据拷贝，L3 依赖高带宽 RDMA |

## 7. 工程排查清单与延伸阅读

在训练、RL 共卡或推理集群中排查异步传输与 CPU Offload 异常时，按以下 7 步收敛：

1. 采集 1–2 个活跃步的 Chrome Trace，确认 `Memcpy HtoD` 与 `Memcpy DtoH` 标注为 `(Pinned -> Device)` 和 `(Device -> Pinned)`、落在独立于计算的非默认 Stream，且主机侧无异常拉长的 `cudaStreamSynchronize`（昇腾侧对照 Ascend Profiler 中的异步拷贝流与同步耗时）。
2. 全局检索代码中的 `.pin_memory()` 与 `.cpu()` 调用，将高频 D2H 路径替换为预分配锁页缓冲池与 `pinned_buf.copy_(device_tensor, non_blocking=True)`，消除热路径同步锁页拷贝。
3. 监控 `/proc/meminfo` 中的 `Unevictable`、`Mlocked` 与容器 RSS 曲线。若随步数持续爬升，排查动态序列形状引发的 `CUDACachingHostAllocator` 2 的幂次桶膨胀，改用定长分桶缓冲池或在阶段边界清空主机锁页缓存。
4. 对比 `allocated`、`active` 与 `reserved` 指标。若 `active - allocated` 持续偏高，检查是否对高频异步流对象滥用了 `record_stream()`，改为「主机侧暂存 + `wait_event` 后立即释放」（或 MindSpeed 的 `wait_stream` + `storage().resize_(0)`），或升级至 PyTorch 2.8+ 消除 `ProcessGroupNCCL` 侧滞留。
5. 用实测双向 PCIe / HCCS 带宽核算单层卸载字节数 $B_{\text{act}}$ 的搬运时间。当 $t_{\text{D2H}} > t_{\text{fwd}}$ 时，缩减卸载范围，把低计算密度激活交给选择性重计算，仅保留高算力占比子模块走异步卸载。
6. 在昇腾多卡节点启用 `--swap-attention` 或 `--swap-optimizer` 后若出现步时波动，配置 `export CPU_AFFINITY_CONF=1,lazy_bind:0` 消除跨 NUMA 抖动。同时确认 `--swap-attention` 已配合 FlashAttention，且未同时打开互斥参数 `--swap-optimizer` 与 `--reuse-fp32-param`。
7. 在 `verl` / `slime` 共卡切换中优先使用 Sleep Level 2 避免旧权重占满主机 RAM，唤醒推理引擎时按 `weights` → 权重同步 → `kv_cache` 顺序分步重映射物理页。在 SGLang HiCache 等 L2 KV 卸载链路中，检查大块 KV DMA 拷贝是否阻塞前向小块元数据 H2D 拷贝。

站内延伸阅读：

- 排查昇腾 `NPUCachingAllocator`、`NpuWorkspaceAllocator`、`allocated / active / reserved` 差值与 Memory Snapshot 块级状态，参见 [昇腾 NPU 显存分层与排障实践](/post/ascend-npu-memory-tuning)。
- 了解 SGLang L1 前缀树复用与 HiCache 底层索引结构，参见 [SGLang RadixAttention 与前缀缓存机制](/post/sglang-radix-kv-cache)。
- 若显存峰值来自大词表 LM Head 或 Context Parallelism 全词表聚合，应先从结构层消除 $\mathcal{O}(S \cdot V)$ 驻留再配合激活卸载，参见 [RL ChunkLoss 设计与实现](/post/rl-chunkloss-design) 与 [Context Parallelism 与 Sequence Packing 下的 LogP 显存优化](/post/verl-cp-packing-logp-memory-opt)。
- 通过 Profiler 流时间线反推分布式训练中的数值与执行异常，参见 [Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查](/post/megatron-non-pp-grad-norm-dp-scaling-debug)。

## 参考文献

1. PyTorch Team. **[A guide on good usage of non_blocking and pin_memory() in PyTorch](https://pytorch.org/tutorials/intermediate/pinmem_nonblock.html)**. PyTorch Tutorials. — 系统对比可分页与锁页内存、同步与异步传输及数据冒险边界。
2. NVIDIA Corporation. **[CUDA C++ Programming Guide: Asynchronous Concurrent Execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution)**. NVIDIA Documentation. — 定义 `cudaMemcpyAsync` 在可分页与锁页内存下的主机阻塞规范及多流并发条件。
3. PyTorch Upstream Source. **[`aten/src/ATen/native/cuda/Copy.cu`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/Copy.cu)** 与 **[`aten/src/ATen/cuda/CachingHostAllocator.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/CachingHostAllocator.cpp)**. GitHub (`pytorch/pytorch`). — 对应第 1–2 节中 `copy_kernel_cuda` 的 `non_blocking` 分支、`memcpy_and_sync` 以及主机锁页缓存事件记录机制。
4. Adam Paszke et al. **[PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)**. NeurIPS 2019 (Section 5.3). — 阐述 PyTorch `CUDACachingAllocator` 按需增量申请与 one-pool-per-stream 逻辑复用设计原则。
5. PyTorch Upstream Commit (`35c45a4`, PR `#150398`). **[Launch kernel on current stream & remove `record_stream` entirely](https://github.com/pytorch/pytorch/commit/35c45a4a315425a0940dcc040d8262b6331804dc)**. GitHub (`pytorch/pytorch`), 2025-04-01（PyTorch 2.8 合入）. — 对应第 3 节中移除 `record_stream` 并改用主机侧张量暂存（CPU-side stashing）消除多流显存滞留的上游实现。
6. PyTorch Upstream Source. **[`torch/autograd/graph.py` (`saved_tensors_hooks` & `save_on_cpu`)](https://github.com/pytorch/pytorch/blob/main/torch/autograd/graph.py)** 与 **[`torch/distributed/fsdp/_fully_shard/_fsdp_api.py` (`CPUOffloadPolicy`)](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_api.py)**. GitHub (`pytorch/pytorch`). — 对应第 4 节自动微分保存张量钩子与第 6 节 FSDP2 参数/梯度/优化器锁页卸载策略。
7. NVIDIA Megatron-LM & TransformerEngine. **[`megatron/core/activation_policy/offload/fine_grained_activation_offload.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/activation_policy/offload/fine_grained_activation_offload.py)** 与 **[`transformer_engine/pytorch/cpu_offload.py`](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/cpu_offload.py)**. GitHub. — 对应第 4 节与第 6 节中分组激活卸载、独立 D2H/H2D 流同步与子模块级细粒度卸载的参考实现。
8. PyTorch TorchTitan. **[TorchTitan: Native PyTorch Library for Large Model Training](https://github.com/pytorch/torchtitan)**. GitHub (`pytorch/torchtitan`). — 对应第 4 节与第 6 节中 Activation Offloading 预取窗口与重计算协同权衡。
9. Ascend MindSpeed (`Ascend/MindSpeed`, commit `d868520`). **[`swap_attention/prefetch.py`](https://github.com/Ascend/MindSpeed/blob/d868520af56b2239eede324402f21fb7aea1d942/mindspeed/core/memory/swap_attention/prefetch.py)**、**[`swap_optimizer.py`](https://github.com/Ascend/MindSpeed/blob/d868520af56b2239eede324402f21fb7aea1d942/mindspeed/core/optimizer/swap_optimizer/swap_optimizer.py)** 与 **[特性文档 (`swap_attention` / `swap-optimizer` / `reuse-fp32-param`)](https://github.com/Ascend/MindSpeed/tree/d868520af56b2239eede324402f21fb7aea1d942/docs/zh/features)**. GitHub (`Ascend/MindSpeed`). — 对应第 5 节昇腾 NPU `SwapTensor` 四态流转、`storage().resize_(0)` 释放、选择性重计算协同、分布式优化器分块 Swap 与参数副本复用。
10. Ascend Team. **[Ascend Extension for PyTorch (`Ascend/pytorch`)](https://github.com/Ascend/pytorch)**. GitHub Repository. — 对应第 5 节 `torch_npu` 异步拷贝流、`torch.npu.Event` 与 `NPUCachingAllocator` 显存管理接口。
11. Jie Ren, Samyam Rajbhandari, Reza Yazdani Aminabadi, Olatunji Ruwase, Shuangyan Yang, et al. **[ZeRO-Offload: Democratizing Billion-Scale Model Training](https://arxiv.org/abs/2101.06840)**. USENIX ATC 2021 / arXiv:2101.06840, 2021. — 对应第 6.1 节优化器状态与梯度卸载至 Host DRAM 及 `DeepSpeedCPUAdam` 计算重叠机制。
12. Samyam Rajbhandari, Olatunji Ruwase, Jeff Rasley, Shaden Smith, Yuxiong He. **[ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning](https://arxiv.org/abs/2104.07857)**. SC 2021 / arXiv:2104.07857, 2021. — 对应第 6.1 节跨 HBM、Host DRAM 与 NVMe SSD 三级异构卸载与异步预取架构。
13. vLLM Team. **[Sleep Mode Documentation](https://github.com/vllm-project/vllm/blob/main/docs/features/sleep_mode.md)** 与 **[`vllm/device_allocator/cumem.py` (`CuMemAllocator`)](https://github.com/vllm-project/vllm/blob/main/vllm/device_allocator/cumem.py)**. GitHub (`vllm-project/vllm`, commit `82a2e12`). — 对应第 6.2 节 Level 1 / Level 2 休眠语义、虚拟内存物理页解绑重映射与 RLHF 分 tag 唤醒机制。
14. SGLang Team. **[SGLang Memory Cache & HiCache Architecture (`python/sglang/srt/mem_cache/`)](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/mem_cache)**. GitHub (`sgl-project/sglang`, commit `ce02f5d`). — 对应第 6.2–6.3 节 `release_memory_occupation` / `resume_memory_occupation` 共卡显存控制，以及 HiCache L1/L2/L3 分级 KV Cache 卸载与按层预取。
15. verl & slime Teams. **[verl (`volcengine/verl`)](https://github.com/volcengine/verl)** 与 **[slime (`THUDM/slime`)](https://github.com/THUDM/slime)**. GitHub Repositories. — 对应第 6.2 节共卡混合引擎中训练器卸载与推理引擎休眠唤醒的阶段切换实践。
16. Yuhan Liu, Yihua Cheng, Jiayi Yao, Yuwei An, Xiaokun Chen, et al. **[LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://arxiv.org/abs/2510.09665)**. arXiv:2510.09665, 2025. — 对应第 6.3 节推理引擎无关的 KV Connector、分级 KV 卸载与计算-IO 流水线。
17. Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, et al. **[Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079)**. USENIX FAST 2025 / arXiv:2407.00079, 2024. — 对应第 6.3 节以 KV Cache 为中心的 PD 分离架构与跨节点 RDMA 共享内存池。
