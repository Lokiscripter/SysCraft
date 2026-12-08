---
title: "昇腾 NPU 显存分层与排障实践：从 HBM 架构、分配器机制到内存快照"
subtitle: "梳理 CANN 与 torch_npu 显存归属、观测工具边界、NPUCachingAllocator 与 NpuWorkspaceAllocator 机制及 OOM/泄漏/碎片定位流程"
date: "2026-12-08"
updated: "2026-12-08"
category: "craft-notes"
keywords: ["Ascend NPU", "显存优化", "CachingAllocator", "Memory Snapshot", "排障"]
summary: "排查昇腾 NPU 显存异常时，npu-smi 总额与 PyTorch 指标经常存在差值。本文按 HBM 分层拆解 OS、CANN 与 torch_npu 的显存归属，对比四类观测工具的覆盖边界，说明 NPUCachingAllocator 与 NpuWorkspaceAllocator 的分配与回收机制，并给出 OOM、显存泄漏与碎片的定位步骤。"
featured: false
---

排查昇腾 NPU 显存问题时，常遇到两类现象：一是 `npu-smi info` 显示显存已接近上限，而 `torch.npu.memory_allocated()` 仍远低于单卡容量；二是代码已经删除张量，`reserved` 与设备显存却没有回落。这两类现象的根源都在于设备层、CANN 层与 PyTorch 分配器层的显存归属不同。

本文先拆解 HBM 分层与四类观测工具的覆盖边界，再分析训练、强化学习与 `vllm-ascend` 推理的显存构成，接着说明 `NPUCachingAllocator` 与 `NpuWorkspaceAllocator` 的分配回收机制，最后给出 OOM、显存泄漏、碎片及 Memory Snapshot 的排查步骤。

## 1. HBM 显存分层与四类观测工具的覆盖边界

昇腾 NPU 设备端的高带宽显存（Device HBM）并不完全由 PyTorch 管理。`npu-smi info` 展示的已用显存分为两部分：OS 固定占用（通常约 $3\,\text{GiB}$，随芯片型号与固件版本有差异）和通过 CANN ACL 接口申请的显存。CANN 显存又进一步分为非框架组件与应用进程两部分：

$$
\begin{aligned}
\text{HBM}_{\text{used}} &= \text{HBM}_{\text{OS}} + \text{HBM}_{\text{CANN}} \\
\text{HBM}_{\text{CANN}} &= \text{HBM}_{\text{CANN-other}} + \text{HBM}_{\text{APP}}
\end{aligned}
$$

- **$\text{HBM}_{\text{CANN-other}}$**：Runtime、GE（图编译器）与 HCCL（集合通信库）等 CANN 组件申请的显存，包含通信缓冲区与图运行态。
- **$\text{HBM}_{\text{APP}}$**：训练或推理进程（`torch_npu` 或 MindSpore）持有的显存。在 `torch_npu` 中，这部分显存由三块缓存池组成：
  1. `NPUCachingAllocator`（Reserved）：PyTorch 主张量缓存池，内部包含可复用的空闲块（`inactive`）、存活张量占用的块（`active_allocated`）以及因跨流依赖等待释放的块（`active_awaiting_free`）。
  2. `NpuWorkspaceAllocator`（Reserved）：昇腾特有的算子工作区缓存池，仅在 `TASK_QUEUE_ENABLE=2` 时启用，用于存放 ACLNN 算子执行时的临时中间缓冲。
  3. 自定义缓存池：上层框架通过 CANN 内存池接口自行管理的显存，例如 `vllm-ascend` 用于 Sleep Mode 权重卸载与恢复的 `CaMemAllocator`。

四类常用观测工具覆盖的层级各不相同。如果选错工具，排查时会直接漏掉根因：

![昇腾 NPU HBM 显存分层结构与四类观测工具的覆盖边界](./assets/ascend-hbm-observability-layers.svg)

| 观测工具 | 覆盖层级 | 能看到的信号 | 观测盲区 | 适用排查阶段 |
| :--- | :--- | :--- | :--- | :--- |
| `npu-smi info` | Device HBM 全局 | 设备总显存、已用显存与进程级占用 | 无法区分 OS、CANN、PyTorch 与自定义池 | 第一步确认全局余量与残留进程 |
| Ascend Profiler | CANN + 框架层 | CANN 组件显存曲线、框架层曲线、算子申请释放详情，可对齐 Timeline 与调用栈 | 无法导出某一时刻 `NPUCachingAllocator` 的块级状态 | 定位显存峰值对应的时间阶段与算子 |
| `msMemScope`（原 `msLeaks`） | CANN + PyTorch 细节 | CANN 与张量级细粒度申请/释放事件、泄漏检测、跨步对比与内存自动拆解 | 不提供 PyTorch `block_pool` 块级状态快照 | 定位非 PyTorch 泄漏、跨组件拆解与低效内存 |
| Memory Snapshot | `NPUCachingAllocator` | 完整 segment 与 block 状态（`active_allocated`、`active_awaiting_free`、`inactive`）、Python/C++ 调用栈及 OOM 事件序列 | 看不到 OS、CANN 组件、`NpuWorkspaceAllocator` 与外部 `aclrt` 分配 | 定位 PyTorch 张量泄漏、碎片与 OOM 现场 |

> [!IMPORTANT] 优先核对 `npu-smi` 与 `memory_reserved()` 的差值
> 如果 `npu-smi info` 的已用显存远高于 `torch.npu.memory_reserved()`，多出来的显存不在 `NPUCachingAllocator` 中。此时不要只查 PyTorch 快照，先用 `msMemScope` 或 Ascend Profiler 检查 HCCL 通信缓存、GE 图编译、`NpuWorkspaceAllocator` 或自定义缓存池。

## 2. 典型负载的显存构成：训练、强化学习与推理

压低显存峰值前，先明确当前负载由哪些部分占满显存，以及峰值落在哪个执行阶段。

### 2.1 有监督训练与强化学习

单卡 Transformer 有监督训练的峰值显存近似由五部分构成：

$$
\text{Mem}_{\text{train}} \approx P + A + G + O + T
$$

- **$P$（模型参数）**：常驻显存。在 BF16/FP16 混合精度训练中，参数量 $\Psi$ 对应的权重占 $2\Psi$ 字节。
- **$A$（激活值与中间状态）**：随 batch size、序列长度和模型层数近似线性增长，是长序列训练中的主要变量。
- **$G$（梯度）**：通常与参数同量级（BF16 占 $2\Psi$ 字节；若保留 FP32 梯度则占 $4\Psi$ 字节）。
- **$O$（优化器状态）**：常驻显存。标准混合精度 AdamW 需保存 FP32 主权重（$4\Psi$）和一阶/二阶动量（$4\Psi + 4\Psi$），合计 $12\Psi$ 字节；纯 FP32 Adam（无单独主权重）的动量占 $8\Psi$ 字节。
- **$T$（临时张量与工作区）**：包含 Softmax 等中间输出、ACLNN 算子 workspace、HCCL 通信缓存以及缓存池余量。

有监督训练的峰值显存通常出现在反向传播中后段：前向保存的激活值尚未全部释放，梯度张量正在分配与累积。

在强化学习训练（以 veRL / HybridFlow 为例）中，集群需要同时管理多个模型角色并在训练与推理间切换，显存构成扩展为：

$$
\text{Mem}_{\text{RL}} \approx P_a + P_c + P_r + K + A + G + O + T
$$

相比有监督训练，强化学习多了三类显存占用：多角色模型权重（Actor $P_a$、可选 Critic $P_c$、Reference/Reward $P_r$）、Rollout 推理引擎持有的 KV Cache（$K$），以及权重同步阶段产生的临时通信缓存（$T$，例如 Actor 更新后向 Rollout 执行 All-Gather 或 Reshard）。因此，强化学习通常出现两个峰值：一个落在长上下文、高并发的 Rollout 阶段，另一个落在 Actor/Critic 反向传播与权重重分片阶段。

### 2.2 vLLM-Ascend 推理引擎的显存规划

推理引擎的显存分配方式与训练不同。以 `vllm-ascend` 为例，KV Cache Pool 占用了大部分显存，它的容量在服务启动时按预算一次性预分配，而不是在请求到达后按需向 PyTorch 申请连续大块。

服务启动时的显存规划按六个顺序步骤执行：

1. **初始化 Worker**：完成设备与分布式运行环境初始化。
2. **加载模型权重**：将模型权重（$W$）常驻写入 HBM。
3. **计算目标预算**：用设备总显存乘以 `gpu_memory_utilization`，得到目标显存预算 $\text{Mem}_{\text{target}}$。
4. **执行 `profile_run`**：运行一次虚拟前向（dummy run），测量非 KV 峰值显存 $\text{Mem}_{\text{non-kv}}$（包含框架峰值激活、非框架增量、算子 workspace 与可选的 ACLGraph 捕获缓冲）。
5. **核算 KV Cache 空间并校验下限**：
   $$
   \text{Mem}_{\text{kv-pool}} \approx \text{Mem}_{\text{target}} - \text{Mem}_{\text{non-kv}}
   $$
   如果 $\text{Mem}_{\text{kv-pool}}$ 无法支撑至少 1 条长度为 `max_model_len` 的请求，服务直接在启动阶段报错退出。此时应调大 `gpu_memory_utilization` 或降低 `max_model_len`。
6. **预分配 KV Cache Pool**：按固定大小的 Block/Page 一次性切分显存池，交由 Block Manager 统一管理。

进入运行阶段后，Continuous Batching 动态调度请求进出批次，PagedAttention 通过 Block Table 将逻辑序列映射到离散物理块，并支持 Prefix Caching 复用公共前缀。运行期总显存构成为：

$$
\text{Mem}_{\text{infer}} \approx W + K + A + M + T
$$

其中 $W$ 为模型权重，$K$ 为启动期预分配的 KV Cache Pool，$A$ 为 Prefill/Decode 临时激活，$M$ 为 Scheduler 状态、Block Table 与注意力元数据，$T$ 为 ACLGraph、算子 workspace 与通信缓存。运行期看到 KV Cache Pool 占用率维持高位属于正常预分配行为，不代表发生显存泄漏；真正动态变化的是池内物理块的借出、复用与归还。

| 场景 | 典型峰值位置 | 最敏感参数 | 常用降峰值手段 |
| :--- | :--- | :--- | :--- |
| 有监督训练 | 反向传播中后段 | batch size、序列长度、模型层数 | 激活重计算（Gradient Checkpointing）、减小 micro-batch 并配合梯度累积、ZeRO / FSDP / TP、BF16 混合精度 |
| 强化学习（veRL） | 长回复高并发 Rollout 期；训练反传与权重 Reshard 期 | 组采样数 $G$、最大生成长度、是否启用 Critic | 卸载非活跃角色权重（Offload）、限制并发与生成长度、优化权重同步切分、拆分训推显存预算 |
| 推理（`vllm-ascend`） | 启动期 `profile_run`；运行期长上下文大批量 Prefill | `gpu_memory_utilization`、`max_model_len`、并发请求数 | 降低 `max_model_len` 或最大并发、启用 Chunked Prefill 与 Prefix Caching、权重量化与低精度 KV Cache、张量并行 |

## 3. PyTorch NPU 分配器机制

`torch_npu` 在应用层维护两套独立分配器：`NPUCachingAllocator` 管理普通张量，`NpuWorkspaceAllocator` 管理算子临时工作区。

### 3.1 NPUCachingAllocator：Segment、Block Pool 与三态指标

直接调用底层 `aclrtMalloc` 和 `aclrtFree` 创建或销毁张量开销很高。为了减少驱动调用，`torch_npu` 沿用 PyTorch 的缓存分配器架构：先向 CANN 驱动申请大块连续显存（segment），再在内部切分为不同大小的 block，按 stream 分别管理。空闲 block 按尺寸桶存入 `block_pool`，供后续申请复用。

![NPUCachingAllocator 缓存段布局、三态指标不等式与 Memory Snapshot 事件流转](./assets/npu-caching-allocator-lifecycle.svg)

在 `torch.npu.memory_stats()` 与常用 API 中，三个核心指标始终满足：

$$
\text{allocated} \;\le\; \text{active} \;\le\; \text{reserved}
$$

两处差值分别对应明确的内部状态：

- **$\text{active} - \text{allocated}$**：处于 `active_awaiting_free`（部分文档写作 `active_pending_free`）状态的显存。Python 层已经删除张量引用，但该块因跨流异步依赖尚不能回到空闲池。
- **$\text{reserved} - \text{active}$**：留在 `block_pool` 中处于 `inactive` 状态的空闲缓存块。分配器继续持有这些块以供复用，但尚未归还 CANN 驱动。

判断张量删除后为何没有立刻回收，需要区分**同流释放**与**跨流释放**：

- **同流释放**：同一条 stream 内的算子按 FIFO 顺序串行执行。如果张量只在创建它的 stream 上参与计算，执行 `del x` 后，后续排入该 stream 的新算子必然晚于旧算子执行，不会写覆盖旧数据。此时 `NPUCachingAllocator` 无需等待设备同步，直接将 block 转为 `inactive` 放回该 stream 的 `block_pool`。
- **跨流释放**：如果张量在流 A 创建，随后通过 `record_stream` 交由流 B（例如 HCCL 通信流）异步读取，流 A 执行 `del x` 后不能立即复用该 block。分配器记录 `free_requested` 事件并挂载事件同步标记：此时 **`allocated` 立即下降，`active` 保持不变**（块停留在 `active_awaiting_free`）。直到流 B 的对应事件完成，分配器触发 `free_completed`，此时 **`active` 下降、`inactive` 上升**，块才重新进入 `block_pool`。

下表以一个经历跨流使用的张量为例，对照代码动作与四项指标的逐步变化：

| 阶段 | 代码与底层动作 | `reserved` | `allocated` | `active` | `inactive` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1. 首次申请 | `x = torch.empty(..., device="npu")`，池中无空闲块，向驱动申请新 segment | 上升 | 上升 | 上升 | 不变（或留切分余量） |
| 2. 计算与跨流使用 | `y = x + 1`，将 `x` 传给通信流并调用 `x.record_stream(comm_stream)` | 不变 | 不变 | 不变 | 不变 |
| 3. 删除引用 | `del x`，触发 `free_requested`，块进入 `active_awaiting_free` | 不变 | **下降** | **不变** | 不变 |
| 4. 异步事件完成 | 通信流事件结束，触发 `free_completed`，块归还 `block_pool` | 不变 | 不变 | **下降** | **上升** |
| 5. 后续复用 | `z = torch.empty(..., device="npu")`，直接复用 `inactive` 块 | 不变 | 上升 | 上升 | 下降 |

> [!NOTE] 为什么 `del x` 后 `npu-smi` 和 `memory_reserved()` 都不降？
> `del x` 只把显存块放回 `NPUCachingAllocator` 的 `inactive` 空闲池，不调用 `aclrtFree`。只有调用 `torch.npu.empty_cache()`，或在后续分配触发 OOM 恢复清理时，分配器才会将完全空闲的整段 segment 归还 CANN 驱动。

### 3.2 NpuWorkspaceAllocator：昇腾特有的算子工作区分配器

模型包含大量小算子时，Host 侧 CPU 下发容易成为瓶颈。`torch_npu` 提供环境变量 `TASK_QUEUE_ENABLE` 控制异步任务队列：`0` 关闭队列并串行下发；`1` 开启默认异步下发；`2` 将算子计算与算子临时工作区（workspace）的申请一并下沉到后台任务下发线程。

在 `TASK_QUEUE_ENABLE=2` 模式下，为了避免后台下发线程与主线程的 `NPUCachingAllocator` 发生锁竞争或复用冲突，`torch_npu` 启用独立的 `NpuWorkspaceAllocator` 管理 ACLNN 算子工作区。

![昇腾 NpuWorkspaceAllocator 单流单块 Grow-Only 与同步扩容流程](./assets/npu-workspace-allocator-flow.svg)

相比 `NPUCachingAllocator`，`NpuWorkspaceAllocator` 结构更简单，核心特征有四点：

1. **每流单块维护**：全局分配器按设备维护 `DeviceWorkspaceAllocator`，每张卡的每条 `aclrtStream` 最多持有一个 `WorkspaceBlock`（`Map<aclrtStream, WorkspaceBlock*>`）。内部没有 `block_pool`，不做切分（split）与合并（merge），也不跟踪跨流 `event_count`。
2. **Grow-only 复用与同步扩容**：某条 stream 上的算子请求大小为 $S_{\text{req}}$ 的工作区时，分配器先检查容量：
   - 如果已有 `WorkspaceBlock` 且 $S_{\text{req}} \le \text{size}$，直接返回现有 `data_ptr` 复用。
   - 如果尚未分配或 $S_{\text{req}} > \text{size}$，分配器**先同步设备**，释放旧指针，再按 $2\,\text{MiB}$ 向上取整（$\lceil S_{\text{req}} / 2\,\text{MiB}\rceil \times 2\,\text{MiB}$）调用 `AclrtMallocAlign32`（固定采用 `ACL_MEM_MALLOC_HUGE_ONLY` 大页标志）分配新块并更新映射。
3. **延迟物理释放**：算子结束调用 `free()` 时，分配器仅扣减 `allocated_bytes` 统计值，不调用 `aclrtFree` 释放物理显存，因此通常满足 $\text{allocated\_bytes} \le \text{reserved\_bytes}$。真实物理释放只发生在扩容替换旧块，或执行 `torch.npu.empty_cache()` / OOM 恢复清理时。
4. **与 `NPUCachingAllocator` 的清理顺序**：触发 `empty_cache()` 或 OOM 恢复时，`torch_npu` 先清理 `NpuWorkspaceAllocator`，再清理 `NPUCachingAllocator`。两者共享同一块设备 HBM，因此存在显存竞争。

> [!WARNING] `TASK_QUEUE_ENABLE=2` 的两类工程注意点
> 一是动态 shape 抖动会触发同步扩容：如果某条 stream 上偶尔出现超大 shape 算子，对应 `WorkspaceBlock` 会按峰值保留（直到调用 `empty_cache()`），扩容前的设备同步也会打断流水线。遇到 `NPUWorkspaceAllocator tried to allocate ...` 报错时，可先切回 `TASK_QUEUE_ENABLE=1` 验证是否为工作区峰值所致。
>
> 二是图捕获兼容性：在 `vllm-ascend` 等推理框架启用 ACLGraph / NPU Graph 捕获时，`TASK_QUEUE_ENABLE=2` 不能与图捕获同时开启，需按框架要求降回 `1` 或 `0`。

## 4. 三类典型显存异常的快速判定与处置

线上显存故障通常落入四类：峰值 OOM、显存泄漏、显存碎片以及 PyTorch 之外的显存外溢。动手调参前，先对照四项指标的走势完成分诊：

| 异常类型 | `allocated` 走势 | `reserved` 与 `allocated` 关系 | `npu-smi` 表现 | 核心判断与第一步动作 |
| :--- | :--- | :--- | :--- | :--- |
| 峰值 OOM | 某一步瞬时冲高并触顶 | 两者同时逼近上限 | 接近 100% | 真实需求超预算；先压单步峰值（batch / seq len / 重计算） |
| 显存泄漏 | 每个 step 或每批请求结束后**单调上升、不回落** | `allocated` 持续贴近并推高 `reserved` | 持续攀升直至长时间后 OOM | 存活张量或计算图未释放；查引用链并抓 Memory Snapshot |
| 显存碎片 | 明显低于总显存 | **`reserved` 远大于 `allocated`**，大块申请失败 | 看似有余量或被缓存占满，重启后短期恢复 | 总空闲够但缺少连续大块；稳定 shape 或开启 `expandable_segments` |
| 非 PyTorch 外溢 | 不高且平稳 | `reserved` 同样不高 | **`npu-smi` 远高于 `reserved`** | 显存耗在 CANN（HCCL/GE）、`NpuWorkspaceAllocator` 或自定义池；用 `msMemScope` / Profiler 拆解 |

### 4.1 峰值 OOM：先降峰值，再调吞吐

如果日志报 `NPU out of memory` 且 `torch.npu.max_memory_allocated()` 持续刷新直至触顶，说明某一时刻的真实显存需求超过了可用预算。排查峰值 OOM 时应关注 `max_memory_allocated()`，不要只看均值，且每次只修改一个变量：

- **训练侧**：缩小 `micro_batch_size` 并用梯度累积保持全局 batch size；缩短单步序列长度；开启激活重计算（Gradient Checkpointing），用额外前向计算换取激活显存；检查 TP / FSDP / ZeRO 的并行切分是否均衡。
- **推理侧（`vllm-ascend`）**：先看报错发生在启动期 `profile_run` 还是运行期。按需降低 `max_model_len` 或最大并发数；调整 `gpu_memory_utilization` 为非 KV 激活和 workspace 留足余量；启用 Chunked Prefill、Prefix Caching、权重量化或增加张量并行度。

### 4.2 显存泄漏：盯紧 `allocated` 是否持续上涨

判定显存泄漏只看 **`torch.npu.memory_allocated()` 在迭代或请求结束后是否持续上涨**，不以 `reserved` 偏高作为依据。`torch.npu.empty_cache()` 只回收 `inactive` 空闲块，无法释放仍被 Python 引用的存活张量。

排查引用链时，优先核对以下高频位置：

- **训练侧**：将带计算图的 `loss` 直接追加到列表（应改为 `loss.item()`）；把中间激活存入全局 list/dict 却未调用 `.detach().cpu()`；评估阶段忘记包裹 `torch.no_grad()` 或 `torch.inference_mode()`；误用 `retain_graph=True`；forward/backward hook 或 logger 持有 NPU 张量；梯度累积字典未按步清空。
- **推理侧**：外围后处理或自定义推理脚本未关闭梯度；缓存了无用的 `logits` 或 `hidden_states`；流式生成器（generator）闭包在请求异常中断后仍持有中间张量；动态加载的 LoRA 适配器未正确卸载；同进程挂载的 embedding / reranker / reward 外围模块把张量留在 NPU 上未释放。

### 4.3 显存碎片：总空闲够，但拿不到连续大块

如果业务频繁申请和释放尺寸变化剧烈的张量，分配器会把 segment 切分成大量穿插在存活块之间的零散空闲块。只要满足以下条件，即便总空闲显存足够，大块分配仍会触发 OOM：

$$
\sum_{k} \mathrm{gap}_k \;\ge\; S_{\mathrm{req}} \quad\text{且}\quad \max_{k}\, \mathrm{gap}_k \;<\; S_{\mathrm{req}}
$$

训练侧常见诱因包括动态变化的 batch size / 序列长度、不稳定 padding、多模型交替运行以及变长重计算缓冲；推理侧常见诱因则是 `vllm-ascend` 之外的 PyTorch 外围模块与推理引擎共卡、启动前残留进程污染 `profile_run` 基准，或频繁热切换 LoRA 权重。

缓解碎片按以下优先级处理：

1. **稳定张量形状**：训练侧使用分桶（bucketing）或固定 padding，复用固定尺寸的临时 buffer；推理侧限制极端长请求，并将外围 PyTorch 模块与 vLLM 引擎拆分部署。
2. **启用可扩展虚拟内存段**：通过环境变量让 `NPUCachingAllocator` 基于 CANN 虚拟内存管理 API（`aclrtReserveMemAddress` / `aclrtMallocPhysical` / `aclrtMapMem`）按需扩展虚拟段，缓解固定 segment 切分带来的碎片：
   ```bash
   export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
   ```
   如果业务同时使用自定义固定地址内存池（例如 `vllm-ascend` 的 Sleep Mode `CaMemAllocator` 或部分训推共卡 RL 配置），需确认所用版本支持在进入自定义内存池上下文时自动切换 `expandable_segments`，避免初始化冲突。
3. **阶段边界清理与隔离**：在训练/验证或不同模型切换的边界显式 `del` 无用对象并调用 `torch.npu.empty_cache()`；如果在线服务已经出现严重碎片，拆分外围模块并重启进程恢复最快。

## 5. 使用 Memory Snapshot 精准定位显存异常

基础指标确认问题落在 `NPUCachingAllocator` 内部后，采集 Memory Snapshot 可以直接拿到精确到 Python 行号的分配记录。

### 5.1 采集步骤与最小脚本

开启历史记录会引入额外开销（记录 Python 栈每次事件约微秒级，C++ 栈开销更高），长时间运行还会让快照文件膨胀到 GB 级。因此不要全程开启，只覆盖目标区间并设置 `max_entries`：

1. 在目标区间开始前调用 `torch.npu.memory._record_memory_history()`，限制环形缓冲最大事件条数。
2. 执行待排查的训练步或推理请求。
3. 在正常结束点或捕获 OOM 异常时调用 `torch.npu.memory._dump_snapshot()` 落盘 `.pickle` 文件。
4. 在 `finally` 块中传入 `enabled=None` 关闭记录，防止持续拖慢后续步骤。

```python title="npu_memory_snapshot.py"
from pathlib import Path
import torch
import torch_npu  # noqa: F401  # 注册 torch.npu 后端与显存接口


def run_with_npu_snapshot(
    step_fn,
    out_path: str = "npu_memory_snapshot.pickle",
    max_entries: int = 100_000,
) -> None:
    """在目标区间内采集昇腾 NPU PyTorch 显存快照，并在 OOM 时自动落盘。"""
    target = Path(out_path)
    # stacks 可选 "python"、"cpp" 或 "all"；生产排查优先 "python" 以控制开销
    torch.npu.memory._record_memory_history(
        enabled="all",
        context="all",
        stacks="python",
        max_entries=max_entries,
    )
    try:
        step_fn()
        torch.npu.memory._dump_snapshot(str(target))
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() or "oom" in str(exc).lower():
            oom_path = target.with_name(f"{target.stem}_oom{target.suffix}")
            torch.npu.memory._dump_snapshot(str(oom_path))
        raise
    finally:
        # 务必关闭记录，防止环形缓冲与调用栈抓取影响后续迭代
        torch.npu.memory._record_memory_history(enabled=None)
```

如果只需在进程内做自动化断言或实时统计，可以直接调用 `snap = torch.npu.memory._snapshot()` 读取内存中的字典对象，无需序列化落盘。

### 5.2 快照结构与 TraceEntry 事件读法

`_snapshot()` 返回的字典包含两个主要字段：

- **`segments`**：分配器当前持有的底层大块列表。每个 segment 记录起始地址、`total_size`、所属 `stream`、`segment_type`（`"small"` / `"large"`）、`allocated_size`、`active_size` 以及切分出的 `blocks` 列表（每块包含 `size`、`requested_size`、`address` 和状态 `active_allocated` / `active_awaiting_free` / `inactive`）。
- **`device_traces`**：按时间顺序记录的事件序列（`TraceEntry`），每条事件带有 `action`、`addr`、`size`、`stream`、`timestamp` 以及分配时的 `frames` 调用栈。八类核心事件如下：

| 事件名（`action`） | 触发时机与底层对应 | 排查关注点 |
| :--- | :--- | :--- |
| `alloc` | 分配器切出或复用一个 block | 对应 `allocated` 上升，附带张量分配调用栈 |
| `free_requested` | 收到张量逻辑释放请求，因异步或跨流暂不可复用 | 标志 `allocated` 下降、块进入 `active_awaiting_free` |
| `free_completed` | 异步或跨流依赖完成，block 真正回到空闲池 | 标志 `active` 下降、块转为 `inactive` |
| `segment_alloc` | 缓存池不足，调用 `aclrtMalloc` 向驱动申请新段 | 高频出现通常意味着持续扩容或碎片导致复用失败 |
| `segment_map` | 虚拟内存模式下调用 `aclrtMapMem` 映射新物理页 | 对应 `expandable_segments:True` 下的段扩展 |
| `segment_free` | 调用 `aclrtFree` 将整段空闲显存还给驱动 | 通常由 `empty_cache()` 或 OOM 清理触发 |
| `segment_unmap` | 调用 `aclrtUnmapMem` 解除虚拟内存物理页映射 | 虚拟内存模式下的段回收 |
| `oom` | 显存分配失败现场 | 记录失败请求的 `size` 与当时 `device_free` |

### 5.3 五条实战读图线索

将 `.pickle` 文件拖入 PyTorch 官方可视化工具 [pytorch.org/memory_viz](https://pytorch.org/memory_viz)（纯浏览器本地解析，不会上传数据），按以下五条线索逐项排查：

1. **查看 `oom` 事件前的最后几条记录**：确认触发失败的是单次超大 `alloc`（峰值 OOM），还是连续多次 `segment_alloc` 后失败。
2. **统计 `segment_alloc` 频率**：如果活跃张量总量不大，却频繁向驱动申请新 segment，说明缓存池存在大量无法匹配当前尺寸的碎片块。
3. **测量 `free_requested` 到 `free_completed` 的时间跨度**：如果某类大张量长时间停留在 `active_awaiting_free`，说明存在跨流同步滞后（例如计算流推进过快、通信流消费过慢，或多余的 `record_stream` 延长了块生命周期）。
4. **核对 OOM 时刻的 `inactive` 块分布**：如果 Segment 视图中散布大量 `inactive` 空闲块，但仍因单次大块申请失败触发 `oom`，即可确认为显存碎片。
5. **在 Active Memory Timeline 中按调用栈聚合**：如果同一调用栈跨多个 step 反复 `alloc` 且缺少对应释放，悬停对应色块即可定位泄漏的 Python 文件名与行号。

如果在 Memory Snapshot 中看到 `reserved` 仍有较大空余、却在设备层触发 OOM，说明显存消耗位于 PyTorch 分配器之外。此时切回第 1 节的工具分工：使用 `msMemScope` 的内存自动拆解与泄漏分析功能，或结合 Ascend Profiler 排查 CANN（HCCL / GE / Runtime）及 `NpuWorkspaceAllocator` 的显存占用。

## 参考文献

1. Ascend Team. **[Ascend Extension for PyTorch (Ascend/pytorch)](https://github.com/Ascend/pytorch)**. GitHub Repository. — `torch_npu` 开源实现，涵盖 `NPUCachingAllocator`、`NpuWorkspaceAllocator`、`TASK_QUEUE_ENABLE`、`PYTORCH_NPU_ALLOC_CONF` 与内存快照接口。
2. Ascend Team. **[MindStudio MemScope (Ascend/msmemscope)](https://github.com/Ascend/msmemscope)**. GitHub Repository. — 昇腾全栈内存分析与调优工具（原 `msLeaks`），覆盖 CANN 与 PyTorch 细粒度内存采集、泄漏检测与自动拆解。
3. vLLM-Ascend Team. **[vLLM-Ascend: Hardware Plugin for vLLM on Ascend NPU](https://github.com/vllm-project/vllm-ascend)**. GitHub Repository. — vLLM 昇腾硬件插件，包含 `profile_run` 显存预算机制、`CaMemAllocator` 休眠卸载与 `expandable_segments` 调优实践。
4. PyTorch Team. **[PyTorch Memory Visualizer (memory_viz)](https://pytorch.org/memory_viz)**. PyTorch Official Tool. — 浏览器本地离线可视化工具，用于解析 `torch.npu.memory._dump_snapshot()` 导出的显存快照与分配调用栈。
5. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**. SOSP 2023 / arXiv:2309.06180, 2023. — 提出 PagedAttention 与分块 KV Cache Pool 管理机制，确立 vLLM 启动期预分配显存池架构。
6. Guangming Sheng, Chi Zhang, Zilingfeng Ye, et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256, 2024. — veRL 强化学习训练框架论文，对应本文强化学习多角色显存构成与权重同步分析。
