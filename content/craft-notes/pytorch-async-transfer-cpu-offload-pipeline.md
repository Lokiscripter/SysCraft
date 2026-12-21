---
title: "PyTorch H2D/D2H 异步传输与 CPU Offload 机制：从锁页内存、数据冒险到双流激活卸载"
subtitle: "拆解虚拟内存与 DMA 搬移路径、多流 CachingAllocator 显存复用陷阱、基于 saved_tensors_hooks 的双流卸载与昇腾 NPU Swap 协同，以及训练、RL 共卡与推理卸载全景"
date: "2026-12-21"
updated: "2026-12-21"
category: "craft-notes"
keywords: ["CPU Offload", "显存优化", "Pinned Memory", "MindSpeed", "CachingAllocator"]
summary: "本文从操作系统分页与 DMA 引擎出发，梳理 PyTorch H2D/D2H 异步矩阵、数据冒险与多流 CUDACachingAllocator 滞留陷阱；进一步拆解基于 saved_tensors_hooks 的双流激活卸载、昇腾 NPU MindSpeed Swap 与选择性重计算协同，并横向对比预训练优化器卸载、RL 共卡休眠切换与推理分级 KV Cache 卸载的存储层级与瓶颈判据。"
featured: false
---

在 PyTorch 显存优化与数据加载链路中，工程师经常遇到三类反直觉现象：第一，给 `.to("cuda", non_blocking=True)` 加上异步标记后，打开 Profiler 发现主机线程依然在拷贝处阻塞，GPU 计算流与传输流完全串行；第二，改成预分配锁页内存做异步卸载后，训练速度上来了，Loss 却偶发抖动或出现静默错值；第三，用独立 CUDA Stream 做异步 D2H 卸载时，显存峰值没有下降，反而随着主机下发速度加快一路攀升。

这三类问题分别对应三个底层环节：主机虚拟内存与设备 DMA 的物理寻址边界、异步拷贝引入的读写数据冒险，以及 PyTorch 缓存分配器在多流场景下的块回收策略。下文先从硬件到底层分配器拆解 CUDA 侧的异步搬运与双流激活卸载，再分析昇腾 NPU（`torch_npu` 与 MindSpeed）的 Swap 与重计算协同机制，最后把同一套传输与同步原语放进预训练优化器卸载、RL 共卡切换与推理分级 KV Cache 三类主流系统中做横向对照。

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

## 5. 昇腾 NPU 上的 Swap 机制与重计算协同

上述「锁页内存 + 独立拷贝流 + Event 栅栏 + `saved_tensors_hooks`」的异步卸载架构并非 CUDA 专属。在昇腾 NPU 开源生态（`Ascend/pytorch` `torch_npu` 与 `Ascend/MindSpeed`）中，底层同样由独立 DMA 引擎、`torch_npu.npu.Stream`、`torch.npu.Event` 与主机锁页内存共同驱动 H2D/D2H 拷贝与计算并行。

### 5.1 MindSpeed `--swap-attention` 的四阶段实现拆解

在 `Ascend/MindSpeed` 开源代码（`mindspeed/core/memory/swap_attention/prefetch.py` 与 `swap_attention_apply.py`）中，`--swap-attention` 特性通过 `AdaptiveRecomputeSwapReg`、`SwapPrefetch` 与 `SwapTensor` 三个核心组件，将 Attention 及指定模块的中间激活异步换出至 Host 锁页内存并在反向前预取回 NPU HBM。其完整生命周期包含四个衔接步骤：

1. **改写模块 `forward` 并挂载 `saved_tensors_hooks`**：初始化阶段，`AdaptiveRecomputeSwapReg` 递归遍历模型各层，对 `--swap-modules` 命中的子模块（默认 `"input_norm,self_attention,post_attention_norm"`，MCore 模式下默认聚焦 `self_attention`），调用 `hook_swap_manager_forward` 重写模块 `forward`，将前向执行包裹在 `torch.autograd.graph.saved_tensors_hooks(self.pack_hook, self.unpack_hook)` 上下文中。
2. **`pack_hook` 过滤与异步 D2H（`"device" -> "d2h"`）**：前向算子保存中间张量时，`no_swap_tensor` 先过滤掉体积过小的张量（判断阈值 `numel * element_size * 2 < 1024 * 1024`，即小于 $512\,\text{KiB}$）、无 `grad_fn` 的叶张量（如模型权重），以及非完整存储的切片视图，避免大量小张量拖垮主机下发与 DMA 效率。通过过滤的激活封装为 `SwapTensor`：预申请同形状锁页张量 `torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True, device="cpu")`，在计算流记录 `forward_event = torch.npu.Event()`，再切到独立 `prefetch_stream` 执行 `wait_event(forward_event)` 并提交 `non_blocking=True` 异步 D2H 拷贝（连续存储直接走 `storage().copy_()`）。
3. **前向后置钩子对齐流并原地清空存储（`"d2h" -> "host"`）**：MindSpeed 在目标层注册 `register_forward_hook` 触发 `sync_d2h(module_name)`。当前向完成该层计算进入钩子时，对首张量调用 `torch.npu.current_stream().wait_stream(stream)` 建立流间全序关系，随后直接调用 **`tensor.storage().resize_(0)`** 将 NPU HBM 存储块立即归还 `NPUCachingAllocator`，同时保留 Autograd 图中 `SwapTensor` 对象及其 `storage_size`、`tensor_cpu` 元数据。与第 3 节「对齐事件后立即释放显存」思路一致，这一写法避免了 `record_stream` 引起的 `active_awaiting_free` 滞留。
4. **反向提前若干层异步预取 H2D（`"host" -> "h2d" -> "device"`）**：框架在模块上注册反向钩子触发 `h2d(module_name)`，按预设间隔 `interval` 提前锁定待恢复层（`swap_tensor.layer_id + interval == cur_layer_id`）：先在计算流记录 `backward_event` 并调用 `tensor.storage().resize_(self.storage_size)` 重新申请 HBM 空间，再在 `prefetch_stream` 等待 `backward_event` 并异步将 `tensor_cpu` 拷回设备、记录 `h2d_event`。当反向推进到该层触发 `unpack_hook` 时，对尾张量执行 `wait_h2d_finished` 等待拷贝流就绪即可投入反传计算。

下面这段简化脚本展示了 `torch_npu` 下基于 `storage().resize_(0)` 的 `SwapTensor` 四态流转骨架：

```python title="npu_swap_tensor_fsm.py"
import torch


class NpuSwapTensor:
    """Minimal 4-state NPU swap entry mirroring MindSpeed SwapTensor lifecycle."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor
        self.storage_size = tensor.untyped_storage().nbytes()
        self.cpu_pinned = torch.empty(
            tensor.shape, dtype=tensor.dtype, pin_memory=True, device="cpu"
        )
        self.state = "device"
        self.h2d_event = None

    def launch_d2h(self, npu_mod, copy_stream) -> None:
        if self.state != "device":
            return
        fwd_event = npu_mod.Event()
        fwd_event.record()
        with torch.no_grad(), npu_mod.stream(copy_stream):
            copy_stream.wait_event(fwd_event)
            self.cpu_pinned.copy_(self.tensor, non_blocking=True)
        self.state = "d2h"

    def finish_d2h_and_free_hbm(self, npu_mod, copy_stream, need_wait: bool) -> None:
        if self.state != "d2h":
            return
        if need_wait:
            npu_mod.current_stream().wait_stream(copy_stream)
        # Immediately return HBM storage to NPUCachingAllocator while keeping metadata.
        self.tensor.untyped_storage().resize_(0)
        self.state = "host"

    def launch_h2d(self, npu_mod, copy_stream) -> None:
        if self.state != "host":
            return
        bwd_event = npu_mod.Event()
        bwd_event.record()
        self.tensor.untyped_storage().resize_(self.storage_size)
        with torch.no_grad(), npu_mod.stream(copy_stream):
            copy_stream.wait_event(bwd_event)
            self.tensor.copy_(self.cpu_pinned, non_blocking=True)
            self.h2d_event = npu_mod.Event()
            self.h2d_event.record()
        self.state = "h2d"

    def wait_h2d(self, npu_mod, copy_stream, need_wait: bool) -> torch.Tensor:
        if self.state == "h2d":
            if need_wait:
                npu_mod.current_stream().wait_stream(copy_stream)
            self.state = "device"
        return self.tensor
```

### 5.2 Swap 与选择性重计算的协同分工

全量重计算可以压低激活显存，但额外前向计算会直接拉低 MFU；全量 Swap 又受限于主机-设备链路带宽，一旦单层换出字节数超过带宽预算，就会产生明显的等待气泡。MindSpeed 通过组合 `--swap-attention` 与 `--recompute-num-layers [int]`（以及 `adaptive_recomputing` / `smart_swap` 自动化搜索模块），让两类机制按算子特征分工协作：

- **选择性重计算接管轻量算子与浅层 FFN**：Norm、激活函数、Dropout 以及配置层数内的 MLP 全连接前向具有较低的单位显存重算代价。把这类张量交给重计算，可以避免零散数据占满主机-设备 PCIe / HCCS 带宽。
- **异步 Swap 接管高算力占比的 Attention 激活**：在开启 FlashAttention 融合算子的前提下，对每层 Attention 保存的中间激活执行异步 D2H 与反向预取。只要单层换出和预取满足 $t_{\text{swap}} \le t_{\text{layer}}$，就能在不增加前向重算 FLOPs 的条件下释放大片 HBM。

在多卡昇腾节点上开启 Swap 时，主机侧 NUMA 拓扑对锁页拷贝吞吐影响显著。如果进程分配的锁页内存落在远端 CPU Socket，跨 NUMA 访存会导致步时抖动。MindSpeed 官方文档建议启用粗粒度绑核，将训练进程绑定到对应 NPU 直连的 NUMA CPU 核心：

```bash title="bind_npu_numa.sh"
export CPU_AFFINITY_CONF=1,lazy_bind:0
```

### 5.3 昇腾生态配套的显存协同特性

除激活层面的 `--swap-attention` 外，公开的 `Ascend/MindSpeed` 仓库还提供三项与主机内存或片上空间协同的特性（关于 `NPUCachingAllocator`、`NpuWorkspaceAllocator` 与 `PYTORCH_NPU_ALLOC_CONF` 底层分配器机制，可对照站内 [昇腾 NPU 显存分层与排障实践](/post/ascend-npu-memory-tuning)）：

- **`SwapManager` 统一池化与策略编排**：在 `mindspeed/core/memory/adaptive_recomputing/swap_manager.py` 与 `smart_swap/swap_manager.py` 中，管理器统一记录 `device_tensors` 与 `host_tensors`、统计换出总量，并在 `smart_swap` 中按「Warmup → Policy Search → Stable」三阶段自动搜索换入换出策略，减少手工调参与锁页碎片。
- **`--swap-optimizer`（分布式优化器分块换入换出）**：在 `mindspeed/core/optimizer/swap_optimizer/swap_optimizer.py` 中，`SwapDistributedOptimizer` 配合 `--use-distributed-optimizer` 与 `fused_adamw` 工作。初始化阶段，每从 BF16 模型权重拷贝一份 FP32 主权重，立刻换出到主机内存，避免初始化峰值冲顶；前反向期间，FP32 主权重与 AdamW 一/二阶动量（共 $12\Psi$ 字节）全部驻留 Host，设备侧仅保留逻辑视图；进入 `step()` 更新阶段时，按 `--swap-optimizer-times`（默认 `16`）切分参数块，借助独立的 `swap_to_device_stream` 与 `swap_to_host_stream` 流水化执行「H2D 加载分块 → `npu_apply_fused_adamw_v2` 更新并回写 BF16 权重 → D2H 换出释放 HBM」，并强制下一轮 H2D 等待前一轮 D2H 完成以锁定显存上界。
- **`--reuse-fp32-param`（片上参数副本复用）**：与 `--swap-optimizer` 互斥的零搬运方案。该方法利用 $\text{FP32} = \text{BF16} + \text{Residual}$ 的 IEEE 754 拆分规则，在 HBM 内部直接复用 BF16 权重存放 FP32 高 16 位、仅额外保留 16 位残差，前向与更新前通过无损整数加减互转。该方案在分布式优化器场景下可节省 $2\Psi / \text{DP}$ 字节静态显存，且不占用主机-设备带宽，官方多模型测试中性能损耗低于 $1\%$。

## 6. 从训练、RL 共卡到推理：业界主流搬运与卸载技术横向拆解

把视野从单层激活卸载放大到整个大模型系统栈，业界主流卸载方案均围绕同一组物理存储层次展开：**L1 Device HBM（高带宽、低容量）↔ L2 Host Pinned DRAM（中等带宽、TB 级容量）↔ L3 NVMe SSD / 跨节点 RDMA 内存池（集群级容量）**。不同负载的差异在于**搬运对象、同步边界和决定吞吐的关键瓶颈公式**。

![训练激活卸载、优化器与 RL 共卡切换以及推理分级 KV Cache 的存储层级与延迟掩盖全景](./assets/offload-ecosystem-tiers-and-overlap.svg)

### 6.1 预训练与微调：优化器状态、权重与细粒度激活卸载

预训练与微调场景按卸载对象与颗粒度分为两条主路线：

1. **优化器状态与参数卸载（DeepSpeed ZeRO-Offload / ZeRO-Infinity 与 PyTorch FSDP2 `CPUOffloadPolicy`）**
   - **ZeRO-Offload**（`arXiv:2101.06840`）将混合精度训练中占显存大头的 FP32 优化器状态与梯度卸载至 Host DRAM，并把 Adam 参数更新迁移到主机端，通过 SIMD 向量化的 `DeepSpeedCPUAdam` 与 GPU 反向计算按桶重叠。其收益在于单卡即可训练百亿级模型；瓶颈在于主机-设备 PCIe 带宽与 CPU 计算速率——当 Batch Size 偏小、单步 GPU 反传时间短于梯度 D2H 加 CPU Adam 更新时间时，CPU 更新会直接拉长整步耗时。
   - **ZeRO-Infinity**（`arXiv:2104.07857`）把存储层次延伸到 L3 NVMe SSD，结合 ZeRO-3 全量分片与异步 NVMe IO 预取引擎，让参数、梯度与优化器状态都能按需在 HBM、Host DRAM 与 NVMe 间流动。这套机制突破了主机 RAM 上限，但对 NVMe 聚合带宽与大有效 Batch Size 依赖极强，小批量训练下 NVMe IO 延迟难以完全掩盖。
   - **PyTorch FSDP2 `CPUOffloadPolicy(pin_memory=True)`**（`torch/distributed/fsdp/_fully_shard/_fsdp_api.py`）将分片参数、梯度与优化器状态统一驻留在主机锁页内存：前向与反向在每个 FSDP 单元执行 All-Gather 前先异步 H2D 拷入分片参数，计算完毕按 `reshard_after_forward` 释放全量权重，反向结束后将分片梯度 D2H 拷回主机并在 CPU 上执行优化器更新。相比按层卸载激活，全量参数与优化器静态卸载的显存压缩幅度更大，但每步跨 PCIe 搬运量与模型参数量 $\Psi$ 成正比，吞吐折损通常高于选择性激活卸载。
2. **逐层与子模块级细粒度激活卸载（Megatron-Core、TransformerEngine、TorchTitan 与 MindSpeed）**
   - Megatron-Core（`fine_grained_activation_offload.py`）、NVIDIA TransformerEngine（`cpu_offload.py`）、TorchTitan Activation Offloading 与昇腾 MindSpeed `--swap-attention` 采取更轻量的策略：模型权重与优化器状态继续留在 HBM（或配合分布式优化器分片），仅把长序列下暴涨的中间激活按层或子模块异步卸载到 L2 Host Pinned DRAM。
   - 四套框架虽然分别面向 CUDA 与昇腾 NPU，但底层结构同源：都通过 `saved_tensors_hooks` 拦截保存张量，用独立拷贝流与 Event Fence 做双流流水，并结合选择性重计算把单层搬运量压在 $t_{\text{transfer}} \le t_{\text{layer}}$ 以内，换取接近零的额外计算开销。

### 6.2 RL 后训练共卡的阶段间权重与状态卸载

在 PPO / GRPO 等大语言模型强化学习系统中，为了最大化集群利用率，主流开源框架（如 `verl` 与 `THUDM/slime`）广泛采用**共卡混合引擎（Colocated Hybrid Engine）**：同一批物理 GPU 或 NPU 在时间维度上交替承担 **Rollout 推理生成**（由 vLLM 或 SGLang 驱动，需要模型权重与大片 KV Cache 池）与 **Actor / Critic 训练更新**（由 FSDP 或 Megatron 驱动，需要训练权重、梯度、激活与 FP32 优化器状态）。

共卡模式下，两个阶段无法同时把完整状态塞进 HBM，必须在阶段边界执行大粒度状态卸载与恢复：

- **训练阶段退出（Trainer Offload）**：Actor 更新完成后，训练引擎将优化器状态、梯度以及非活跃角色参数（如 Reference / Critic 权重）批量卸载到 Host 锁页内存，并清理缓存池为推理引擎腾出连续 HBM。
- **推理阶段休眠与唤醒（vLLM Sleep Mode 与 SGLang Memory Saver）**：如果每次切换都销毁并重启推理进程，模型加载、JIT 编译与 CUDA Graph 捕获会耗费数十秒。现代推理引擎改用底层虚拟内存管理 API 直接解绑物理显存页，同时保留进程、虚拟地址空间与计算图元数据：
  - **vLLM Sleep Mode（`CuMemAllocator`，昇腾侧 `vllm-ascend` 为 `CaMemAllocator`）**：在 `vllm/device_allocator/cumem.py` 中，通过 `cuMemUnmap` / `cuMemRelease` 按 tag（`"weights"` 与 `"kv_cache"`）管理显存池。**Level 1**（`sleep(level=1)`）将模型权重备份至 CPU 内存并丢弃 KV Cache，适合休眠后恢复同一权重继续推理；**Level 2**（`sleep(level=2)`）直接丢弃参数与 KV Cache 的物理页，仅在 Host 备份少量加载期非参数状态（如 RoPE 缩放表等），专为 RLHF 权重更新设计——既不浪费 Host RAM 备份即将作废的旧权重，也不会与共卡训练器争抢主机内存。唤醒时采用分阶段粒度：`wake_up(tags=["weights"])` 仅重映射权重物理页 → 通过集合通信原地写入新权重 → `wake_up(tags=["kv_cache"])` 再重分配 KV 池，避免旧权重、新权重与 KV 池瞬间叠加触发 OOM。
  - **SGLang Memory Saver（`--enable-memory-saver`）**：提供 `release_memory_occupation(tags=...)` 与 `resume_memory_occupation(tags=...)` 显式控制接口，在 Rollout 结束后释放权重与 KV 显存占用，训练结束后恢复显存池并通过 `update_weights_from_tensor` 接收新策略权重。

> [!IMPORTANT] 共卡 RL 卸载的指标从「单层掩盖」变成「阶段切换停顿」
> 逐层激活卸载追求每层搬运藏进邻层计算（$t_{\text{transfer}} \le t_{\text{layer}}$）；而 RL 共卡处于全局阶段同步屏障，卸载与唤醒期间计算单元空转，所有数据搬运与物理页重映射都直接计入**阶段切换停顿时间 $T_{\text{switch}} \approx B_{\text{state}} / \text{BW}_{\text{PCIe}} + T_{\text{remap}}$**。压缩 $T_{\text{switch}}$ 的三个直接手段是：用 Level 2 跳过旧权重 D2H 备份、用预分配锁页池配合多线程/异步流吃满 PCIe 带宽，以及借助 `cuMem` / CANN 虚拟内存物理页回收消除进程重启开销。

### 6.3 大模型推理的分级 KV Cache 卸载与按层预取

在长上下文文档分析、多轮对话与 Agentic 推理场景中，跨请求共享的公共前缀 KV Cache 规模极易超过单卡 HBM 容量。如果逐出前缀后每次重新 Prefill，会重复消耗大量计算并推高首字延迟（TTFT）。业界推理引擎将 KV Cache 扩展为 **L1 HBM ↔ L2 Host Pinned DRAM ↔ L3 分布式存储/RDMA 内存池** 三级架构：

- **SGLang HiCache**：在原生 RadixAttention（原理详见站内 [SGLang RadixAttention 前缀缓存机制](/post/sglang-radix-kv-cache)）之上引入分级缓存（`python/sglang/srt/mem_cache/`）：`pool/` 负责 L1 设备侧热前缀，`pool_host/` 负责 L2 主机锁页镜像，`storage/` 对接 Mooncake Store、3FS、NIXL 等 L3 远端存储实现跨实例共享。当 L1 未命中而 L2 命中前缀时，HiCache 并不等全部层搬完才开始计算，而是通过独立拷贝流执行**按层异步预取（Layer-wise Prefetch）**：计算流执行第 $\ell - 1$ 层 Attention 与 FFN 时，拷贝流并行把第 $\ell$ 层命中的 KV 块从主机锁页内存搬回 HBM，只要满足 $t_{\text{H2D},\ell} \le t_{\text{fwd},\ell-1}$ 即可把 H2D 延迟藏进前向计算。此外，SGLang 在 `l2_transfer.py` 中专门提示了一类实战陷阱：大块 KV 走直接 DMA 拷贝引擎时，可能排在前向小块元数据 H2D 拷贝之前造成队列头阻塞（Head-of-Line Blocking），需要通过专用 kernel 写入元数据或隔离流队列消除停顿。
- **vLLM KV Offloading 与 LMCache（`arXiv:2510.09665`）**：LMCache 通过标准 KV Connector 解耦缓存层与推理引擎（如 vLLM 配置 `--kv-offloading-backend lmcache`），把前缀 KV 异步批量卸载至主机锁页内存、本地磁盘或远端共享池，并结合计算-IO 流水线与 Prefill-Decode 分离跨节点搬运，在多轮问答与长文档复用负载中大幅压缩 TTFT。
- **Mooncake（`arXiv:2407.00079`，USENIX FAST 2025 Best Paper）**：以全局 KV Cache 池为中心解耦 Prefill 与 Decode 集群，将集群中原本闲置的 CPU DRAM、SSD 与 RDMA 网卡（InfiniBand / RoCE）统一纳管为分布式缓存层，借助 Mooncake Transfer Engine 通过 RDMA 零拷贝向 Prefill/Decode 节点异步传输 KV 块，同时可作为 SGLang HiCache 的 L3 后端协同工作。

### 6.4 业界主流搬运与卸载技术横向对比

| 系统 / 机制 | 主要卸载对象 | 目标存储层级 | 同步与延迟掩盖机制 | 核心瓶颈与工程判据 |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSpeed ZeRO-Offload / Infinity** | FP32 优化器状态、梯度、分片参数 | L1 HBM ↔ L2 Host DRAM（Infinity 扩至 L3 NVMe） | 按桶异步 D2H + `DeepSpeedCPUAdam` 与反向计算重叠；NVMe 异步预取 | PCIe 带宽、CPU 步进算力与 NVMe 聚合带宽；小 Batch 易暴露 CPU/IO 瓶颈 |
| **PyTorch FSDP2 `CPUOffloadPolicy`** | 分片参数、分片梯度、优化器状态 | L1 HBM ↔ L2 Host Pinned DRAM | 前反向按 FSDP 单元先 H2D 再 All-Gather；CPU 执行优化器 `step()` | 每步搬运量随参数量 $\Psi$ 线性增长，吞吐受 PCIe 往返带宽约束 |
| **Megatron-Core / TE / TorchTitan 激活卸载** | Transformer 层或子模块中间激活 | L1 HBM ↔ L2 Host Pinned DRAM | `saved_tensors_hooks` + 独立 D2H/H2D 流 + Event 栅栏 + 提前 $k$ 层预取 | 需满足 $t_{\text{D2H}} \le t_{\text{fwd}}$ 且与选择性重计算配合 |
| **昇腾 MindSpeed `--swap-attention` / `--swap-optimizer`** | Attention 激活 / 分布式优化器 FP32 状态 | L1 NPU HBM ↔ L2 Host Pinned DRAM | `saved_tensors_hooks` + `prefetch_stream` + `storage().resize_(0)` 释放；优化器按 `swap_optimizer_times` 双流分块更新 | PCIe / HCCS 带宽与跨 NUMA 访存抖动（需 `CPU_AFFINITY_CONF` 绑核）；需配合 FlashAttention 与重计算分工 |
| **共卡 RL 卸载（`verl` / `slime` + vLLM Sleep / SGLang Memory Saver）** | 训练器优化器与梯度；推理权重与 KV 池物理页 | L1 HBM ↔ L2 Host Pinned DRAM（Level 2 直接丢弃物理页） | 阶段屏障 + `CuMemAllocator` / `CaMemAllocator` 物理页解绑重映射 + 分 tag 唤醒 | 阶段切换停顿 $T_{\text{switch}} \approx B_{\text{state}} / \text{BW}_{\text{PCIe}} + T_{\text{remap}}$；主机 RAM 峰值竞争 |
| **推理分级 KV 卸载（SGLang HiCache / LMCache / Mooncake）** | 长上下文与多轮对话前缀 KV Cache | L1 HBM ↔ L2 Pinned DRAM ↔ L3 RDMA / SSD 池 | 后台异步逐出写回 + 命中前缀按层异步 H2D / RDMA 预取 | 需满足 $t_{\text{H2D},\ell} \le t_{\text{fwd},\ell-1}$ 且避免大块 DMA 阻塞元数据拷贝；L3 依赖高带宽 RDMA |

## 7. 工程排查清单与延伸阅读

在训练、RL 共卡或推理集群中排查异步传输与 CPU Offload 异常时，按以下 7 步快速收敛：

1. **确认是否触发锁页直传与非默认流重叠**：采集 1–2 个活跃步的 Chrome Trace，检查 `Memcpy HtoD` / `Memcpy DtoH` 条目是否标注 `(Pinned -> Device)` / `(Device -> Pinned)`、是否落在独立于计算核函数的非默认 Stream，以及主机侧是否出现异常拉长的 `cudaStreamSynchronize`（昇腾侧对照 Ascend Profiler 中的异步拷贝流与同步等待耗时）。
2. **核查 D2H 路径是否误用 `.cpu().pin_memory()` 或热路径临时锁页**：全局检索代码中的 `.pin_memory()` 与 `.cpu()` 调用，把高频传输路径替换为预分配锁页缓冲池 + `pinned_buf.copy_(device_tensor, non_blocking=True)`。
3. **监控主机物理 RAM 与 Swap，排除锁页池泄漏**：观察 `/proc/meminfo` 中的 `Unevictable` / `Mlocked` 与容器 RSS 曲线；若随训练步数持续爬升，排查动态序列形状导致的 `CUDACachingHostAllocator` 2 的幂次桶膨胀，改用定长分桶缓冲池或按阶段清理主机锁页缓存。
4. **对比 `allocated`、`active` 与 `reserved`，定位多流显存滞留**：如果 `active - allocated` 持续高企，检查是否对高频异步流对象滥用了 `record_stream()` 而缺乏窗口限流；改用「主机侧暂存 + `wait_event` 后立即释放」（或 MindSpeed 的 `wait_stream` + `storage().resize_(0)` 模式），或升级至 PyTorch 2.8+ 消除 `ProcessGroupNCCL` 侧的 `record_stream` 滞留。
5. **用实测带宽核算 PCIe / HCCS 掩盖条件**：计算单层卸载字节数 $B_{\text{act}}$ 与实测双向链路带宽之比；当 $t_{\text{D2H}} > t_{\text{fwd}}$ 时，缩减卸载范围，将低计算密度的激活交给选择性重计算，仅保留高算力占比子模块走异步卸载。
6. **核查昇腾 NPU Swap 绑核与特性互斥**：在昇腾多卡节点启用 `--swap-attention` 或 `--swap-optimizer` 后若出现步时波动，先配置 `export CPU_AFFINITY_CONF=1,lazy_bind:0` 消除跨 NUMA 访存抖动；同时确认 `--swap-attention` 已开启 FlashAttention 融合算子，且未将互斥参数 `--swap-optimizer` 与 `--reuse-fp32-param` 同时打开。
7. **共卡 RL 分步唤醒与推理元数据防阻塞**：在 `verl` / `slime` 共卡切换中，优先采用 Sleep Level 2 避免旧权重挤爆主机 RAM，唤醒推理引擎时按 `weights` → 权重同步 → `kv_cache` 顺序分步重映射物理页；在 SGLang HiCache 等 L2 KV 卸载链路中，检查大块 KV DMA 拷贝是否阻塞前向小块元数据 H2D 拷贝。

站内延伸阅读（与本文形成互补）：

- 如果需要系统排查昇腾 `NPUCachingAllocator`、`NpuWorkspaceAllocator`、`allocated / active / reserved` 差值与 Memory Snapshot 块级状态，可对照 [昇腾 NPU 显存分层与排障实践](/post/ascend-npu-memory-tuning)。
- 如果需要进一步理解 SGLang L1 前缀树复用与 HiCache 底层索引结构，可参考 [SGLang RadixAttention 与前缀缓存机制](/post/sglang-radix-kv-cache)。
- 如果显存峰值来自长序列大词表的 LM Head 或 Context Parallelism 全词表聚合，应先从结构层面消除 $\mathcal{O}(S \cdot V)$ 驻留，再配合激活卸载，详见 [RL ChunkLoss 设计与实现](/post/rl-chunkloss-design) 与 [Context Parallelism 与 Sequence Packing 下的 LogP 显存优化](/post/verl-cp-packing-logp-memory-opt)。
- 如果需要通过 Profiler 流时间线反推分布式训练中的静默执行异常，可参考 [Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查](/post/megatron-non-pp-grad-norm-dp-scaling-debug)。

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
