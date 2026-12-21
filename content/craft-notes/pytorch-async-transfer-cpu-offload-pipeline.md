---
title: "PyTorch H2D/D2H 异步传输与 CPU Offload 机制：从锁页内存、数据冒险到双流激活卸载"
subtitle: "拆解虚拟内存与 GPU DMA 搬移路径、四类同步语义、多流 CachingAllocator 显存复用陷阱，以及基于 saved_tensors_hooks 的分层异步预取流水线"
date: "2026-12-21"
updated: "2026-12-21"
category: "craft-notes"
keywords: ["CPU Offload", "显存优化", "Pinned Memory", "CUDA Stream", "CachingAllocator"]
summary: "在 PyTorch 训练与卸载链路中，仅添加 non_blocking=True 往往仍会阻塞主机线程，甚至在多流并行时引发静默精度错乱或显存峰值反升。本文从操作系统分页与 GPU DMA 引擎出发，梳理 H2D/D2H 异步矩阵与两类数据冒险，剖析 CUDACachingAllocator 的 record_stream 延迟回收问题及 PyTorch 2.8 的 CPU-side stashing 改进，最后给出基于 saved_tensors_hooks 的分层异步激活卸载模板与 PCIe 带宽掩盖条件。"
featured: false
---

在 PyTorch 显存优化与数据加载链路中，工程师经常遇到三类反直觉现象：第一，给 `.to("cuda", non_blocking=True)` 加上异步标记后，打开 Profiler 发现主机线程依然在拷贝处阻塞，GPU 计算流与传输流完全串行；第二，改成预分配锁页内存做异步卸载后，训练速度上来了，Loss 却偶发抖动或出现静默错值；第三，用独立 CUDA Stream 做异步 D2H 卸载时，显存峰值没有下降，反而随着主机下发速度加快一路攀升。

这三类问题分别对应三个底层环节：主机虚拟内存与 GPU DMA 的物理寻址边界、异步拷贝引入的读写数据冒险，以及 PyTorch `CUDACachingAllocator` 在多流场景下的块回收策略。下文按从硬件到底层分配器、再到大模型激活卸载流水线的顺序逐层拆解，并结合 PyTorch 上游源码与 Megatron-Core 工程实践给出可运行的模板与排查清单。

## 1. 为什么加了 non_blocking=True 依然阻塞：虚拟内存与 GPU DMA

CPU 侧创建的普通张量位于**可分页内存（Pageable Memory）**中。操作系统通过内存管理单元（MMU）把物理内存（RAM）与磁盘交换空间（Swap）统一抽象为连续的虚拟地址空间：一个在用户视角连续的大张量，底层可能拆成多块离散的物理内存页，甚至有部分冷页已被操作系统换出到磁盘。当 CPU 访问不在 RAM 中的页面时，会触发缺页异常（Page Fault），由内核把对应页从磁盘换回 RAM。

GPU 的直接内存访问引擎（Direct Memory Access, DMA Engine）不经过 CPU，也无法响应操作系统的缺页中断。DMA 搬运数据时必须读取固定且不会移动的物理内存页。当 CUDA 驱动尝试从可分页内存向 GPU 显存（H2D）搬运张量时，必须执行两步中转：

1. **主机侧同步中转**：CUDA 驱动在主机 RAM 中分配一块临时的锁页中转缓冲区（Pinned Staging Buffer），由 CPU 线程把用户可分页张量的所有页面（必要时先换入 RAM）同步拷贝到该中转区。
2. **DMA 异步搬运**：数据落入锁页中转区后，GPU DMA 引擎从固定物理地址把数据经 PCIe 搬入显存。

因为第一步必须由 CPU 同步完成，主机线程会一直阻塞到整块数据拷贝进中转区为止。即便代码显式传入 `non_blocking=True`，可分页张量也无法绕过这次主机侧中转拷贝，更无法在 GPU 侧与计算核函数形成有效重叠。

要让 DMA 引擎直接读取用户缓冲区，源张量必须驻留在**锁页内存（Pinned / Page-Locked Memory）**中。CUDA 通过 `cudaHostAlloc()` 或 `cudaHostRegister()` 通知操作系统锁定对应物理页，禁止将其换出到磁盘或迁移物理页框。DMA 引擎拿到固定物理地址后，可以绕过临时中转区直接发起 PCIe 搬运，主机线程下发指令后立刻返回。

### 锁页分配的常见误区与主机 OOM 风险

实际工程中有两类与锁页内存相关的典型陷阱：

- **热路径临时调用 `.pin_memory()` 会拖慢吞吐**：`tensor.pin_memory()` 本身会在当前 CPU 线程上同步分配锁页缓冲区并拷贝整块数据。在循环内临时写 `x.pin_memory().to("cuda", non_blocking=True)`，相当于把驱动隐藏的中转拷贝搬到了 Python 主线程上显式执行，外加内存分配开销，整体耗时往往高于直接搬运可分页张量。正确做法是在创建张量或初始化缓冲池时直接申请锁页内存（`torch.empty(..., pin_memory=True)`），或在 `DataLoader` 中设置 `pin_memory=True` 由后台线程在数据准备阶段完成锁页。
- **过量锁页内存会触发 Linux OOM Killer**：直接调用 `cudaHostAlloc()` 和 `cudaFreeHost()` 的系统开销很高，因此 PyTorch 在 `aten/src/ATen/cuda/CachingHostAllocator.cpp` 中实现了主机侧缓存分配器 `CUDACachingHostAllocator`。它会按 2 的幂次对请求尺寸向上取整并缓存已释放的锁页块，默认不立即归还操作系统。由于锁页内存无法被内核换出，若训练循环不断产生动态形状的大尺寸锁页张量，或 `DataLoader` 开启过多 `num_workers` 导致锁页池膨胀，物理 RAM 会被快速吃空，迫使其他进程频繁换页，最终触发主机 OOM Killer。面对动态序列长度，应当采用按桶对齐（Bucketing）或固定容量的预分配复用缓冲池，并在阶段切换时按需调用 `torch.cuda.caching_host_allocator_empty_cache()`（PyTorch 2.5+ 提供）归还空闲锁页缓存。

## 2. H2D 与 D2H 异步矩阵：四种组合与两类隐蔽数据冒险

在 PyTorch 上游 `aten/src/ATen/native/cuda/Copy.cu` 的 `copy_kernel_cuda` 实现中，主机与设备间连续张量的拷贝逻辑非常清晰：

- 当 `non_blocking=False`（默认）时，调用 `at::cuda::memcpy_and_sync()`，底层先提交 `cudaMemcpyAsync`，紧接着在当前 CUDA Stream 上执行 `cudaStreamSynchronize`，强制阻塞主机线程直到数据搬运完成。
- 当 `non_blocking=True` 时，直接调用 `cudaMemcpyAsync(dst, src, nbytes, kind, stream)`，随后通过 `at::getHostAllocator(at::kCUDA)->record_event(ptr, ctx, stream.unwrap())` 在主机缓存分配器中为该锁页块登记当前流事件，主机线程不调用流同步即刻返回。

> [!NOTE] `CUDACachingHostAllocator::record_event` 的保护边界
> PyTorch 在 `non_blocking=True` 路径上记录主机分配器事件，目的是防止**用户提前释放 Python 张量后，分配器立刻把底层锁页块重新分配给下一次申请**，从而避免释放后复用（Use-After-Free）。但这一机制只管分配器回收，不会阻止用户代码继续**原地覆写仍存活的锁页张量**，也不会阻止 CPU 提前读取尚未写完的 D2H 目标缓冲区。

结合 NVIDIA CUDA C++ Programming Guide 对 `cudaMemcpyAsync` 的同步规范，H2D 与 D2H 在四种内存与阻塞组合下的真实行为如下表所示：

| 传输方向 | 主机内存类型 | `non_blocking` | 主机线程阻塞行为 | 是否经过 Staging Buffer | 能否与计算流重叠 | 隐蔽数据冒险风险 |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **H2D** | Pageable | `False` | 阻塞至中转与 GPU 拷贝全部结束 | 是 | 否 | 无 |
| **H2D** | Pageable | `True` | 阻塞至 CPU 拷入 Staging Buffer 完成；之后主机返回 | 是 | 否（受主机阻塞与隐式同步制约） | 无（返回时中转已完成，可安全改写源张量） |
| **H2D** | Pinned | `False` | 阻塞至 GPU DMA 拷贝全部结束 | 否 | 否 | 无 |
| **H2D** | Pinned | `True` | 立即返回（纯异步提交） | 否 | **是**（需非默认流） | **H2D 写冒险（WAR）**：CPU 过早原地修改源缓冲区 |
| **D2H** | Pageable | `False` | 阻塞至 GPU 计算、DMA 与中转拷回全部结束 | 是 | 否 | 无 |
| **D2H** | Pageable | `True` | **退化为完全同步阻塞**，直至数据落入可分页目标 | 是 | 否 | 无 |
| **D2H** | Pinned | `False` | 阻塞至 GPU 计算与 DMA 写入锁页目标全部结束 | 否 | 否 | 无 |
| **D2H** | Pinned | `True` | 立即返回（纯异步提交） | 否 | **是**（需非默认流） | **D2H 读冒险（RAW）**：CPU 过早读取目标缓冲区 |

![Pageable 与 Pinned 内存的 DMA 传输路径及 H2D/D2H 异步数据冒险时间窗口](./assets/pytorch-pinned-dma-and-data-hazards.svg)

这张对照表揭示了两条高频踩坑规律：

1. **D2H 不能用 `x.cpu().pin_memory()` 做卸载**：`x.cpu()` 先把显存张量经由驱动 Staging Buffer 同步拷入一块可分页 CPU 内存，紧接着 `.pin_memory()` 又在主线程同步申请锁页内存并再拷贝一次。这种写法既阻塞主线程，又白白多出一轮主机内存拷贝。高效的异步 D2H 必须预先分配锁页目标张量 `cpu_buf = torch.empty(shape, dtype=dtype, pin_memory=True)`，再调用 `cpu_buf.copy_(gpu_tensor, non_blocking=True)`。
2. **两类异步数据冒险必须用 `torch.cuda.Event` 精准隔离**：
   - **H2D 写冒险（Write-After-Read, WAR）**：当代码维护一块静态复用的锁页缓冲区 `h2d_buf`，在 `gpu_tensor.copy_(h2d_buf, non_blocking=True)` 返回后，若 CPU 立即把下一批输入写入 `h2d_buf`，此时 GPU DMA 引擎可能只读了一半，最终送入计算的张量会混入前后两个 Batch 的脏数据。安全做法是在发起异步 H2D 后立刻在拷贝流上记录事件 `h2d_done.record(copy_stream)`；下一轮 CPU 复写 `h2d_buf` 前，先调用 `h2d_done.synchronize()` 确认 DMA 已读完。
   - **D2H 读冒险（Read-After-Write, RAW）**：发起 `d2h_buf.copy_(gpu_tensor, non_blocking=True)` 后，函数立刻返回，但 GPU 此时可能还在执行前置算子，DMA 尚未把字节写入 `d2h_buf`。如果 CPU 直接读取 `d2h_buf` 做日志统计、校验或落盘，读到的将是旧值或半截数据。PyTorch 官方源码 `torch/autograd/graph.py` 在 `save_on_cpu(pin_memory=True)` 的文档警告中也专门指出了这一点。安全做法是在拷贝流记录 `d2h_done.record(copy_stream)`，CPU 消费 `d2h_buf` 前调用 `d2h_done.synchronize()`。

> [!TIP] 用 `Event` 代替全局 `torch.cuda.synchronize()`
> 当 GPU 只等待拷贝完成（例如计算流消费异步 H2D 的结果）时，只需在设备侧调用 `compute_stream.wait_event(h2d_done)`，主机线程全程不阻塞；只有当 CPU 线程自身要读取 D2H 目标或覆写 H2D 源缓冲区时，才调用 `event.synchronize()` 精准等待单个事件，避免用 `torch.cuda.synchronize()` 把所有计算流与通信流一并卡死。

## 3. 双流访存计算重叠与多流显存复用陷阱

把 H2D / D2H 拷贝真正藏进计算耗时里，需要同时满足三个条件：

1. **硬件独立的 DMA Copy Engine**：Volta 及之后的 NVIDIA GPU（以及当代数据中心卡）配备独立于 SM 计算单元的异步拷贝引擎，支持核函数执行与 PCIe 数据搬移并发（多数数据中心 GPU 同时具备独立的 H2D 与 D2H 双拷贝引擎，可双向并发）。
2. **独立的非默认 CUDA Stream**：同一条流上的拷贝与算子严格按 FIFO 顺序排队执行；只有将拷贝提交到单独的 `torch.cuda.Stream()`，GPU 调度器才能把它与计算流上的核函数重叠。
3. **锁页内存 + `non_blocking=True`**：确保提交不触发驱动隐式同步，主机能连续把多个阶段的任务推入不同流队列。

把上述条件应用到双流（或三流：`compute_stream` + `d2h_stream` + `h2d_stream`）流水线时，控制流的同步关系很直观：前向算完第 $i$ 层后在 `compute_stream` 记录 `fwd_done[i]`，`d2h_stream` 先 `wait_event(fwd_done[i])` 再发起异步 D2H；反向算第 $i$ 层时，`h2d_stream` 提前异步预取第 $i-1$ 层激活并记录 `h2d_done[i-1]`，`compute_stream` 在真正进入第 $i-1$ 层反向前调用 `wait_event(h2d_done[i-1])`。

但多流 offload 中最容易踩坑的环节，往往出在 **PyTorch `CUDACachingAllocator` 在多流下的显存回收机制**，远比流同步本身隐蔽。

### 单流逻辑复用与 `allocated / active / reserved` 差值

理解多流显存陷阱前，必须先看清 PyTorch 缓存分配器的核心假设（出自 PyTorch 2019 论文第 5.3 节的 *one-pool-per-stream* 设计）：**CPU 主机下发速度远快于 GPU 设备执行速度**。在单条流上，算子按提交顺序严格串行执行。假设主机在 $t = 100\,\text{ms}$ 申请了一块 $8\,\text{MiB}$ 张量给 `matmul` 使用，并在 $t = 101\,\text{ms}$ 释放了它的 Python 引用，即便真实的 GPU `matmul` 要到 $t = 200\,\text{ms}$ 才执行，分配器依然可以在 $t = 101\,\text{ms}$ 立刻把这块地址逻辑复分给同一条流上的后续算子——因为 GPU 硬件保证后续算子一定排在前一个 `matmul` 之后执行，绝不会踩脏内存。

在观测 PyTorch 显存统计时，三个关键指标的差值直接对应两类不同的系统开销：

- **`allocated`**：主机侧仍存活的张量占用的显存（仅反映 CPU 引用计数，不代表 GPU 是否算完）。
- **`active`**：主机仍存活的张量 + **已在主机释放、但因跨流使用尚不能归还空闲池的显存**。`active - allocated` 就是多流并行付出的显存滞留代价。
- **`reserved`**：分配器向 CUDA 驱动申请的总显存池容量。`reserved - active` 反映缓存空闲块与碎片（面对动态形状碎片，可配置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 开启基于 CUDA 虚拟内存管理 API 的物理页重映射，减少虚拟地址割裂）。

### `record_stream()` 的两难：不调用会覆写，调用会导致显存暴涨

现在把一个典型异步卸载场景放进分配器视角：张量 `A` 在 `compute_stream` 上算出并分配显存，随后交给 `d2h_stream` 异步拷往主机。为了腾出显存，主机在提交完 `d2h_buf.copy_(A, non_blocking=True)` 后立刻 `del A`。

此时如果不做任何跨流生命周期保护，就会触发严重的 **Use-After-Free**：`compute_stream` 看到 `A` 的引用计数归零，立刻把 `A` 的显存块逻辑复分给下一层前向计算并覆写新数据，而 `d2h_stream` 上的 DMA 此时还没开始读 `A`，最终拷到 CPU 的是下一层已经写脏的激活值。

PyTorch 传统给出的标准保护手段是调用 `A.record_stream(d2h_stream)`。它的内部机制如下：

1. 在 `A` 所属的显存块元数据上打上 `d2h_stream` 标记。
2. 当主机执行 `del A` 释放 `A` 时，`allocated` 立刻下降，但分配器发现该块存在跨流标记，不会将其放回 `compute_stream` 的空闲池，而是在 `d2h_stream` 上插入一个 CUDA Event，把块留在 `active`（待释放队列）中。
3. 此后 `compute_stream` 每次新申请显存时，分配器会轮询 `cudaEventQuery()`；**只有等到 GPU 硬件上的 `d2h_stream` 真正跑完拷贝任务**，这个块才会被回收复用。

这套机制保证了安全，却制造出一个极反直觉的副作用：**主机下发越快，多流卸载占用的显存越高**。因为 `record_stream()` 放弃了「主机逻辑顺序复用」，强行退回到了「等待 GPU 物理执行完成」。当主机线程瞬间把几十层前向与几十次异步 D2H 全部推入队列时，GPU 才刚算完前两层，后面几十层被 `record_stream()` 标记的显存块全部卡在 `active - allocated` 里无法复用，分配器被迫不断向驱动申请新显存，最终在还没等到任何块释放时就触发 OOM。

### PyTorch 2.8 的解法：CPU-side Stashing 与同步点显式释放

同样的问题曾长期困扰分布式训练中的异步集合通信（`async_op=True`）。在 2025 年 4 月合入、随 PyTorch 2.8 发布的提交 [`pytorch/pytorch@35c45a4`](https://github.com/pytorch/pytorch/commit/35c45a4a315425a0940dcc040d8262b6331804dc)（PR `#150398`）中，PyTorch 社区对 `ProcessGroupNCCL` 做了两项关键改造：

1. **同步路径去除跳板流**：当 `async_op=False` 时，直接在当前计算流上启动 NCCL 核函数，省去额外通信流与两次 Event 同步，将主机下发开销从约 $70\,\mu\text{s}$ 压低至约 $35\,\mu\text{s}$。
2. **彻底移除 `record_stream`，改用主机侧暂存（CPU-side Stashing）**：当 `async_op=True` 时，通信句柄不再对输入输出张量调用 `record_stream()`，直接改在 CPU 侧用列表暂存张量引用，延长其在主机侧的生命周期；等到用户调用 `work.wait()`、在计算流上插入 `wait_event(comm_done)` 之后，主线程立刻清空暂存引用释放张量。

为什么「暂存引用 + `wait_event` 后立刻释放」能把显存从滞留池里救回来？关键在于重新建立**流间全序关系**：一旦 `compute_stream` 在主机时间线上排入 `wait_event(side_done)`，GPU 硬件就保证 `compute_stream` 之后提交的所有算子一定排在 `side_stream` 的任务完成之后执行。此时在主机侧立刻丢弃暂存引用，张量块没有 `record_stream` 标记，分配器无需等待 GPU 物理跑完，就能在主机时间线上**马上把这块显存逻辑复分给 `wait_event` 之后的后续算子**。

把这一思想迁移到自定义异步 D2H 激活卸载中，同样适用：

- **不要**在 `pack_hook` 里无节制地对每层激活调用 `record_stream(d2h_stream)` 后立刻 `del`，否则主机跑太快会瞬间堆爆 `active - allocated`。
- **应当**由卸载管理器在 CPU 侧暂存正在 D2H 的 GPU 张量引用，并用滑动窗口限制在途（in-flight）层数（例如窗口大小 $W = 1$ 或 $2$）：当第 $i + W$ 层前向开始前，在 `compute_stream` 上对第 $i$ 层的 `d2h_done[i]` 执行 `wait_event`（设备侧排队，不阻塞 CPU），然后立即从暂存队列弹出第 $i$ 层的 GPU 引用。此时第 $i$ 层的显存块立刻归还 `compute_stream` 空闲池供后续层逻辑复用，显存上界被严格锁定在 $W$ 层激活之内。

## 4. 大模型训练中的分层异步 Activation Offload 与带宽边界

在大模型训练中，中间激活（`saved_featureMap`）随 Batch Size、序列长度和层数线性增长，往往是长上下文训练的首要显存大户。PyTorch 提供了无侵入拦截自动微分保存张量的底层入口：`torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)`。

- **前向保存阶段**：每当任意算子（例如线性层、Attention、LayerNorm）需要把前向张量存进 Autograd 计算图供反向求导时，PyTorch 会自动调用 `pack_hook(tensor)`，图里只保留 `pack_hook` 返回的轻量句柄或对象。
- **反向恢复阶段**：当反向传播执行到对应节点需要读取该激活时，PyTorch 自动调用 `unpack_hook(packed)` 还原出 GPU 张量。

### 为什么原生 `save_on_cpu` 不足以支撑大模型训练

PyTorch 内置的 `torch.autograd.graph.save_on_cpu(pin_memory=True)` 正是基于 `saved_tensors_hooks` 的封装。翻看上游 `torch/autograd/graph.py` 源码可以看到，它的实现非常精简：`pack_to_cpu` 在当前流上申请一块锁页内存并调用 `packed.copy_(tensor, non_blocking=True)`，`unpack_from_cpu` 在反向用到该张量时调用 `tensor.to(device, non_blocking=True)`。

这种朴素实现用于大模型训练有两个硬伤：

1. **拷贝与计算挤在默认流里，无法重叠**：`pack_to_cpu` 和 `unpack_from_cpu` 都在当前计算流上提交拷贝，GPU 必须算完等拷贝、拷完再继续算，PCIe 传输时间全部暴露在关键路径上。
2. **反向缺少提前预取（Prefetch）**：`unpack_hook` 直到反向算子即将执行的最后一刻才触发 H2D，此时就算把 H2D 放进独立流，计算流也只能原地干等数据传完，起不到掩盖作用。

### 生产框架的分层与细粒度双流预取设计

开源训练框架（如 NVIDIA TransformerEngine 的 `transformer_engine/pytorch/cpu_offload.py` 中 `get_cpu_offload_context` / `OffloadSynchronizer`，Megatron-Core 的 `megatron/core/activation_policy/offload/fine_grained_activation_offload.py` 中 `PipelineOffloadManager` / `ChunkOffloadHandler`，以及 TorchTitan 的 Activation Offloading）都沿着同一套工程架构演进：

1. **按层或子模块分组（Tensor Group）**：把单个 Transformer 层（或细粒度子模块如 `attn_norm`、`qkv_linear`、`core_attn`、`mlp_norm`、`moe_act`）内被 `pack_hook` 拦截的所有激活归入同一个 Group，避免逐个小张量零散触发 Event 同步。
2. **前向异步 D2H + 窗口化暂存释放**：第 $L_i$ 层前向结束时，在 `compute_stream` 记录 `fwd_done[i]`，`d2h_stream` 等待该事件后批量异步拷往预分配的锁页缓冲池；在随后第 $L_{i+1}$ 层结束前，通过 `compute_stream.wait_event(d2h_done[i])` 与弹出暂存引用，安全释放 $L_i$ 的 GPU 显存块。
3. **反向提前 $k$ 层异步 H2D 预取**：反向按逆序执行（$L_{N-1} \to \dots \to L_0$）。当第 $L_i$ 层反向启动时（通常借助反向钩子或调度器边界），立即在 `h2d_stream` 上异步发起第 $L_{i-1}$ 层（或第 $L_{i-k}$ 层）激活的 H2D 预取并记录 `h2d_done[i-1]`。等反向推进到第 $L_{i-1}$ 层触发 `unpack_hook` 时，数据已在后台搬运完毕，`compute_stream` 只需执行一次极轻量的 `wait_event(h2d_done[i-1])` 即可直接投入计算。

![大模型分层激活卸载的双流重叠甘特时序图与 PCIe 掩盖条件](./assets/pytorch-dual-stream-offload-timeline.svg)

预取窗口 $k$（类似 TorchTitan 中的 `defer` / prefetch 深度）决定了一项直接的权衡：增大 $k$ 会给 H2D 留出更充裕的掩盖时间，但同时有 $k$ 层的预取激活驻留在 GPU 显存中，会削减净显存收益。稠密 Transformer 各层显存与耗时均匀，通常 $k=1$ 即可平滑流水；MoE 模型因激活尺寸大且可能伴随动态通信波动，往往需要更保守的预取窗口或仅卸载选定子模块。

### 定量算术边界：什么时候能零开销隐藏，什么时候会打满 PCIe

双流异步卸载能否做到「接近零性能损耗」，完全取决于单层卸载数据量、PCIe 有效带宽与单层计算耗时三者的不等式关系。设单层需要卸载的激活总字节数为 $B_{\text{act}}$，主机与 GPU 之间的实测有效单向 PCIe 带宽为 $\text{BW}_{\text{PCIe}}$，单向数据搬运耗时为：

$$
t_{\text{transfer}} = \frac{B_{\text{act}}}{\text{BW}_{\text{PCIe}}}
$$

要让前向 D2H 与反向 H2D 完全藏进邻层计算时间内，必须满足：

$$
t_{\text{D2H}} = \frac{B_{\text{act}}}{\text{BW}_{\text{D2H}}} \le t_{\text{fwd}}, \qquad t_{\text{H2D}} = \frac{B_{\text{act}}}{\text{BW}_{\text{H2D}}} \le t_{\text{bwd}}
$$

工程核算时需要注意两个现实边界：

- **有效带宽低于理论峰值**：PCIe Gen4 x16 单向理论带宽为 $31.5\,\text{GB/s}$，去除协议封装后锁页 DMA 实测单向吞吐通常在 $24\text{--}26\,\text{GB/s}$；PCIe Gen5 x16 实测单向约 $50\text{--}56\,\text{GB/s}$。如果一台 8 卡节点上多张 GPU 共享同一颗 CPU Socket 的 PCIe Root Complex 与内存通道，8 卡同时发起激活卸载时，单卡可分得的内存带宽还会进一步折损。
- **前向比反向更易暴露瓶颈**：Transformer 单层反向计算量约为前向的 $2\times$（$t_{\text{bwd}} \approx 2 t_{\text{fwd}}$），而 D2H 与 H2D 搬运的数据量相同，因此前向 D2H 往往先于反向 H2D 撞上带宽上限。举个具体算例：若单层保存激活 $B_{\text{act}} = 512\,\text{MB}$，在实测 $25\,\text{GB/s}$ 的 PCIe Gen4 链路上，单层搬运耗时约 $20.5\,\text{ms}$；如果该层前向计算仅需 $12\,\text{ms}$，全量卸载每层就会多出 $8.5\,\text{ms}$ 的纯等待气泡。

正因如此，大模型长上下文训练通常把 **Activation Offload** 与 **Activation Checkpointing（重计算）** 按算子特征协同分工：

| 算子 / 激活类型 | 显存占比 | 重计算 FLOPs 开销 | 推荐显存优化策略 |
| :--- | :--- | :--- | :--- |
| LayerNorm / RMSNorm、SiLU / SwiGLU、Dropout、Softmax 中间量 | 高（往往与序列长度、隐层或注意力头数强相关） | 极低（访存密集型，重算只需很短时间） | **优先重计算**（或融合算子如 FlashAttention 直接不保存中间矩阵） |
| Attention 输出、大型线性层输入（当 $t_{\text{transfer}} \le t_{\text{fwd}}$ 时） | 中至高 | 高（矩阵乘重算直接损耗 MFU） | **优先异步 CPU Offload**（用空闲 PCIe 带宽换取零额外 FLOPs） |
| 超大词表 LM Head logits 与反向保存张量 | 极高（$\mathcal{O}(S \cdot V)$） | 不适合整块搬运（单次搬运轻松超过数 GiB） | **先做结构级分块消除**（见文末 ChunkLoss 与 CP LogP 优化文章），再考虑卸载 |

### 模板代码一：带 Event 安全栅栏的异步锁页缓冲环

下面这段精简模板演示如何在复用固定锁页缓冲区时，用细粒度 `torch.cuda.Event` 同时消除 H2D 写冒险（WAR）与 D2H 读冒险（RAW），全程无需全局 `torch.cuda.synchronize()`：

```python title="async_pinned_transfer_events.py"
import torch


class AsyncPinnedTransferSlot:
    """Single reusable pinned-memory slot with explicit CUDA Event fences."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> None:
        self.device = device
        self.pinned_buf = torch.empty(shape, dtype=dtype, pin_memory=True, device="cpu")
        self.gpu_buf = torch.empty(shape, dtype=dtype, device=device)
        self.h2d_done = torch.cuda.Event()
        self.d2h_done = torch.cuda.Event()
        self._h2d_in_flight = False
        self._d2h_in_flight = False

    def launch_h2d(
        self,
        host_src: torch.Tensor,
        h2d_stream: torch.cuda.Stream,
        compute_stream: torch.cuda.Stream,
    ) -> torch.Tensor:
        # Prevent WAR hazard: wait until previous DMA finished reading pinned_buf.
        if self._h2d_in_flight:
            self.h2d_done.synchronize()
        self.pinned_buf.copy_(host_src, non_blocking=False)

        with torch.cuda.stream(h2d_stream):
            self.gpu_buf.copy_(self.pinned_buf, non_blocking=True)
            self.h2d_done.record(h2d_stream)
        self._h2d_in_flight = True

        # Device-side barrier only: CPU keeps running without stalling.
        compute_stream.wait_event(self.h2d_done)
        return self.gpu_buf

    def launch_d2h(
        self,
        gpu_src: torch.Tensor,
        compute_stream: torch.cuda.Stream,
        d2h_stream: torch.cuda.Stream,
    ) -> None:
        ready_evt = torch.cuda.Event()
        ready_evt.record(compute_stream)
        with torch.cuda.stream(d2h_stream):
            d2h_stream.wait_event(ready_evt)
            self.pinned_buf.copy_(gpu_src, non_blocking=True)
            self.d2h_done.record(d2h_stream)
        self._d2h_in_flight = True

    def read_d2h_on_cpu(self) -> torch.Tensor:
        # Prevent RAW hazard: block CPU until DMA finished writing pinned_buf.
        if self._d2h_in_flight:
            self.d2h_done.synchronize()
            self._d2h_in_flight = False
        return self.pinned_buf
```

### 模板代码二：基于 `saved_tensors_hooks` 的分层异步卸载与预取

下面这段模板将 `saved_tensors_hooks`、独立 D2H / H2D 拷贝流、主机侧窗口暂存（规避 `record_stream` 显存滞留）与反向提前 1 层预取串成完整闭环：

```python title="layerwise_async_offload.py"
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator
import torch


@dataclass
class OffloadedTensorEntry:
    device: torch.device
    cpu_pinned: torch.Tensor
    gpu_ref: torch.Tensor | None = None
    d2h_done: torch.cuda.Event | None = None
    h2d_gpu: torch.Tensor | None = None
    h2d_done: torch.cuda.Event | None = None


class LayerwiseAsyncOffloadManager:
    """Layer-level async activation offload with stashed release and 1-layer prefetch."""

    def __init__(self, num_layers: int, min_numel: int = 4096) -> None:
        self.num_layers = num_layers
        self.min_numel = min_numel
        self.d2h_stream = torch.cuda.Stream()
        self.h2d_stream = torch.cuda.Stream()
        self.layer_entries: list[list[OffloadedTensorEntry]] = [[] for _ in range(num_layers)]

    def _release_previous_layer_gpu_refs(self, layer_idx: int) -> None:
        """Stash-and-release pattern: align compute stream with D2H before dropping GPU refs."""
        if layer_idx <= 0:
            return
        compute_stream = torch.cuda.current_stream()
        for entry in self.layer_entries[layer_idx - 1]:
            if entry.gpu_ref is not None and entry.d2h_done is not None:
                compute_stream.wait_event(entry.d2h_done)
                entry.gpu_ref = None

    def prefetch_layer_for_backward(self, layer_idx: int) -> None:
        """Launch async H2D for layer_idx while layer_idx + 1 runs backward."""
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return
        compute_stream = torch.cuda.current_stream()
        for entry in self.layer_entries[layer_idx]:
            if entry.gpu_ref is not None or entry.h2d_gpu is not None:
                continue
            # Allocate destination on compute_stream so its lifetime stays in
            # compute_stream's allocator pool without needing record_stream().
            dst = torch.empty_like(entry.cpu_pinned, device=entry.device)
            buf_ready = torch.cuda.Event()
            buf_ready.record(compute_stream)
            with torch.cuda.stream(self.h2d_stream):
                self.h2d_stream.wait_event(buf_ready)
                if entry.d2h_done is not None:
                    self.h2d_stream.wait_event(entry.d2h_done)
                dst.copy_(entry.cpu_pinned, non_blocking=True)
                evt = torch.cuda.Event()
                evt.record(self.h2d_stream)
                entry.h2d_gpu = dst
                entry.h2d_done = evt

    @contextmanager
    def offload_layer_forward(self, layer_idx: int) -> Iterator[None]:
        self._release_previous_layer_gpu_refs(layer_idx)
        compute_stream = torch.cuda.current_stream()
        entries = self.layer_entries[layer_idx]
        entries.clear()

        def pack_hook(tensor: torch.Tensor):
            if not tensor.is_cuda or tensor.numel() < self.min_numel:
                return ("keep", tensor)

            fwd_ready = torch.cuda.Event()
            fwd_ready.record(compute_stream)
            cpu_buf = torch.empty(
                tensor.shape, dtype=tensor.dtype, layout=tensor.layout, pin_memory=True
            )
            with torch.cuda.stream(self.d2h_stream):
                self.d2h_stream.wait_event(fwd_ready)
                cpu_buf.copy_(tensor, non_blocking=True)
                d2h_done = torch.cuda.Event()
                d2h_done.record(self.d2h_stream)

            # Stash gpu_ref until the next layer's wait_event releases it cleanly.
            entry = OffloadedTensorEntry(
                device=tensor.device,
                cpu_pinned=cpu_buf,
                gpu_ref=tensor,
                d2h_done=d2h_done,
            )
            entries.append(entry)
            return ("offload", entry)

        def unpack_hook(packed):
            kind, payload = packed
            if kind == "keep":
                return payload
            entry: OffloadedTensorEntry = payload
            cur_stream = torch.cuda.current_stream()
            if entry.gpu_ref is not None:
                return entry.gpu_ref
            if entry.h2d_gpu is None:
                self.prefetch_layer_for_backward(layer_idx)
            assert entry.h2d_done is not None and entry.h2d_gpu is not None
            cur_stream.wait_event(entry.h2d_done)
            restored = entry.h2d_gpu
            entry.h2d_gpu = None
            return restored

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            yield
```

使用该管理器时，只需在每个 Transformer 层前向用 `with mgr.offload_layer_forward(i):` 包裹，并在第 `i` 层注册 `register_full_backward_pre_hook` 触发 `mgr.prefetch_layer_for_backward(i - 1)`，即可在反向进入第 `i` 层时自动启动第 `i - 1` 层的异步 H2D 预取。

## 5. 工程排查清单与延伸阅读

在训练或推理集群中排查异步传输与 CPU Offload 异常时，按以下 5 步快速收敛：

1. **确认是否触发锁页直传与非默认流重叠**：采集 1–2 个活跃步的 Chrome Trace，检查 `Memcpy HtoD` / `Memcpy DtoH` 条目是否标注 `(Pinned -> Device)` / `(Device -> Pinned)`、是否落在独立于计算核函数的非默认 Stream，以及主机侧是否出现异常拉长的 `cudaStreamSynchronize`。
2. **核查 D2H 路径是否误用 `.cpu().pin_memory()` 或热路径临时锁页**：全局检索代码中的 `.pin_memory()` 与 `.cpu()` 调用，把高频传输路径替换为预分配锁页缓冲池 + `pinned_buf.copy_(gpu_tensor, non_blocking=True)`。
3. **监控主机物理 RAM 与 Swap，排除锁页池泄漏**：观察 `/proc/meminfo` 中的 `Unevictable` / `Mlocked` 与容器 RSS 曲线；若随训练步数持续爬升，排查动态序列形状导致的 `CUDACachingHostAllocator` 2 的幂次桶膨胀，改用定长分桶缓冲池或按阶段清理主机锁页缓存。
4. **对比 `allocated`、`active` 与 `reserved`，定位多流显存滞留**：如果 `active - allocated` 持续高企，检查是否对高频异步流对象滥用了 `record_stream()` 而缺乏窗口限流；改用「主机侧暂存 + `wait_event` 后立即释放」模式，或升级至 PyTorch 2.8+ 以消除 `ProcessGroupNCCL` 侧的 `record_stream` 滞留。
5. **用实测带宽核算 PCIe 掩盖条件**：计算单层卸载字节数 $B_{\text{act}}$ 与实测双向 PCIe 带宽之比；当 $t_{\text{D2H}} > t_{\text{fwd}}$ 时，缩减卸载范围，将低计算密度的激活交给重计算，仅保留高算力占比子模块走异步卸载。

站内延伸阅读（与本文形成互补）：

- 如果需要系统排查 `allocated / active / reserved` 差值、碎片分布与 Memory Snapshot 块级状态，可对照 [显存分层、CachingAllocator 机制与 Memory Snapshot 排障实践](/post/ascend-npu-memory-tuning)。
- 如果显存峰值来自长序列大词表的 LM Head 或 Context Parallelism 全词表聚合，应先从结构层面消除 $\mathcal{O}(S \cdot V)$ 驻留，再配合激活卸载，详见 [RL ChunkLoss 设计与实现](/post/rl-chunkloss-design) 与 [Context Parallelism 与 Sequence Packing 下的 LogP 显存优化](/post/verl-cp-packing-logp-memory-opt)。
- 如果需要通过 Profiler 流时间线反推分布式训练中的静默执行异常，可参考 [Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查](/post/megatron-non-pp-grad-norm-dp-scaling-debug)。

## 参考文献

1. PyTorch Team. **[A guide on good usage of non_blocking and pin_memory() in PyTorch](https://pytorch.org/tutorials/intermediate/pinmem_nonblock.html)**. PyTorch Tutorials. — 系统对比可分页与锁页内存、同步与异步传输及数据冒险边界。
2. NVIDIA Corporation. **[CUDA C++ Programming Guide: Asynchronous Concurrent Execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution)**. NVIDIA Documentation. — 定义 `cudaMemcpyAsync` 在可分页与锁页内存下的主机阻塞规范及多流并发条件。
3. PyTorch Upstream Source. **[`aten/src/ATen/native/cuda/Copy.cu`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/Copy.cu)** 与 **[`aten/src/ATen/cuda/CachingHostAllocator.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/CachingHostAllocator.cpp)**. GitHub (`pytorch/pytorch`). — 对应第 1–2 节中 `copy_kernel_cuda` 的 `non_blocking` 分支、`memcpy_and_sync` 以及主机锁页缓存事件记录机制。
4. Adam Paszke et al. **[PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)**. NeurIPS 2019 (Section 5.3). — 阐述 PyTorch `CUDACachingAllocator` 按需增量申请与 one-pool-per-stream 逻辑复用设计原则。
5. PyTorch Upstream Commit (`35c45a4`, PR `#150398`). **[Launch kernel on current stream & remove `record_stream` entirely](https://github.com/pytorch/pytorch/commit/35c45a4a315425a0940dcc040d8262b6331804dc)**. GitHub (`pytorch/pytorch`), 2025-04-01（PyTorch 2.8 合入）. — 对应第 3 节中移除 `record_stream` 并改用主机侧张量暂存（CPU-side stashing）消除多流显存滞留的上游实现。
6. PyTorch Upstream Source. **[`torch/autograd/graph.py` (`saved_tensors_hooks` & `save_on_cpu`)](https://github.com/pytorch/pytorch/blob/main/torch/autograd/graph.py)**. GitHub (`pytorch/pytorch`). — 对应第 4 节中自动微分保存张量钩子与原生 `save_on_cpu` 的同步瓶颈及 D2H 读冒险警告。
7. NVIDIA Megatron-LM & TransformerEngine. **[`megatron/core/activation_policy/offload/fine_grained_activation_offload.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/activation_policy/offload/fine_grained_activation_offload.py)** 与 **[`transformer_engine/pytorch/cpu_offload.py`](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/cpu_offload.py)**. GitHub. — 对应第 4 节中分组激活卸载、独立 D2H/H2D 流同步与子模块级细粒度卸载的工业界参考实现。
8. PyTorch TorchTitan. **[TorchTitan: Native PyTorch Library for Large Model Training](https://github.com/pytorch/torchtitan)**. GitHub (`pytorch/torchtitan`). — 对应第 4 节中 Activation Offloading 预取窗口与重计算协同权衡。
