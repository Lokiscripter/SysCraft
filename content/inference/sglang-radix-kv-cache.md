---
title: "SGLang RadixAttention 与 Radix KV Cache 原理与实现"
subtitle: "基于上游主干源码分析 RadixKey 命名空间、分页基数树分裂、引用计数路径锁、可插拔淘汰策略与 UnifiedRadixCache 架构"
date: "2026-12-09"
updated: "2026-12-29"
category: "inference"
keywords: ["RadixAttention", "KV Cache", "SGLang", "前缀缓存"]
summary: "RadixAttention 通过基数树跨请求复用 KV Cache，减少多轮对话与批量采样中的重复 Prefill。本文基于 sgl-project/sglang 主干源码（35aa932），说明 RadixKey 命名空间、分页匹配与边分裂、TreeLock 引用计数、可插拔淘汰策略，以及 UnifiedRadixCache 与 Rust TreeCore 的实现。"
featured: false
---

在大语言模型在线推理中，多轮对话、共享 System Prompt、Few-Shot 模板、Self-Consistency 批量采样与强化学习同组 rollout 会产生大量重叠的 token 前缀。如果推理引擎在请求结束后立即丢弃 KV Cache，后续携带相同前缀的请求必须重算 Prefill。这会浪费算力并拉长首字延迟（TTFT）。

SGLang 提出的 **RadixAttention** 使用**基数树（Radix Tree）**保留并索引已计算的 KV Cache。请求结束后，系统在树中保留其物理槽位索引。新请求到达时，调度器沿树查找最长公共前缀并复用对应 KV Cache。显存紧张时，缓存管理器按淘汰策略回收无人引用的叶子节点。

本文核验了上游 [`sgl-project/sglang`](https://github.com/sgl-project/sglang) 主干提交 `35aa932`（2026-12-09）的源码。前五节基于结构紧凑的单池实现 `radix_cache.py`（`RadixKey`、`TreeNode`、`RadixCache`），依次说明前缀匹配、分页对齐、引用计数锁与可插拔淘汰策略。第六节介绍主干默认启用的 **`UnifiedRadixCache` + Rust `TreeCore`** 架构，并与教学实现 `mini-sglang` 及 vLLM 块哈希前缀缓存做工程对照。

## 1. 核心数据结构：`RadixKey`、`TreeNode` 与容量不变量

### 1.1 基数树压缩与 `RadixKey` 命名空间隔离

如果用普通字典树（Trie）按单个 token 建树，一条 4,096 token 的 System Prompt 会生成 4,096 个节点对象。这会带来很高的指针追踪与元数据开销。基数树（压缩前缀树）把连续且无分叉的 token 序列压缩到同一条边上。此时树深只随**分支点数量**增长，不再随序列长度线性增长。

![Radix Tree 组成结构、动态边分裂扩展与后续请求前缀命中动态演示](./assets/radix-tree-dynamic-walkthrough.gif)

在最新上游 `sglang/srt/mem_cache/radix_cache.py` 中，节点键不再是普通 Python 列表或 GPU 张量，而是用 `__slots__` 封装的轻量对象 **`RadixKey`**。

#### 紧凑存储与零拷贝视图

`RadixKey` 使用 Python 标准库 `array('q')` 在 CPU 内存中连续存储 `token_ids`，并配合可选的 `limit` 字段标记前缀截断上界。这种设计减少了频繁切片产生的内存拷贝。在 EAGLE 投机解码场景下，`maybe_to_bigram_view(is_eagle)` 直接切换 `is_bigram` 标记，以 $\mathcal{O}(1)$ 开销将连续 token 解释为 `(t[i], t[i+1])` 二元组视图，无需构造 tuple 列表。

#### 多维命名空间隔离

`RadixKey` 同时保存三类隔离字段：`extra_key`（如 LoRA 或 Adapter ID）、`cache_salt`（引擎或租户隔离盐）以及 `media_identity`（多模态图像或视频边界标识）。`child_key(page_size)` 生成子节点字典键时，会把前 `page_size` 个逻辑单元与这三个隔离字段一起折叠进可哈希键。即使两条请求的前导文本 token 完全相同，只要 LoRA、缓存盐或媒体身份不同，它们就会落入互不相交的分支，不会误共享 KV Cache。

#### CPU 侧前缀比对

`RadixKey.match_at()` 采用**指数跳跃搜索加二分查找（Galloping + Binary Search）**定位首个分叉点。它先按倍增步长调用 C 级 `array` 切片比较找出分叉窗口，再在该窗口内二分收敛，避免了长公共前缀上的 Python 逐 token 循环。

树拓扑与 `RadixKey` 全部常驻 CPU 内存，前缀比对也在主机侧执行。`UnifiedRadixCache` 默认将这部分逻辑下沉到原生 Rust 扩展 `sglang-radix-tree`。教学库 `mini-sglang` 则使用基于 C++ `std::mismatch` 和 TVM-FFI 的 CPU 扩展 `fast_compare_key`。两者都不是 CUDA Kernel。

### 1.2 `TreeNode` 字段与 `RadixCache` 容量不变量

上游 `radix_cache.py` 中的 `TreeNode` 只在主机侧保存树拓扑与设备槽位索引，不复制 GPU KV 张量本身。

#### `TreeNode` 核心字段

树结构与载荷字段包括 `children`、`parent`、`key: RadixKey` 与 `value: Optional[torch.Tensor]`。其中 `children` 是 `defaultdict(TreeNode)`，键由 `RadixKey.child_key(page_size)` 生成。`value` 指向设备 KV Pool 中的一维物理槽位索引。

锁与淘汰策略字段包括 `lock_ref`（在途请求引用计数）、`last_access_time`（`time.monotonic()` 单调秒）、`creation_time`、`hit_count`（供 LFU 与 SLRU 统计命中次数）、`priority`（供 `PriorityStrategy` 使用）与单调递增的节点编号 `id`。

哈希与事件字段包括 `hash_value` 与 `event_hash_value`。两者按页惰性计算，用于 HiCache 外部存储寻址以及 `KVCacheEventRecorder` 的 KV 驻留事件上报。

#### `RadixCache` 运行期不变量

`RadixCache` 在运行期维护哨兵根节点、容量守恒与增量可淘汰叶子集合三项状态。

第一项是哨兵根节点（Sentinel Root）。`reset()` 将 `root_node.lock_ref` 固定为 `1`，将 `priority` 设为 `-sys.maxsize`，并将键设为空 `RadixKey`。加锁与解锁遍历都在 `node != self.root_node` 处终止，因此根节点永不被淘汰，也不会发生引用计数下溢。

第二项是容量守恒。除根节点外，每个节点按 `lock_ref` 归入 `evictable_size_`（`lock_ref == 0`）或 `protected_size_`（`lock_ref >= 1`），始终满足：

$$
S_{\text{evictable}} + S_{\text{protected}} = \sum_{v \in \mathcal{T} \setminus \{\text{root}\}} |v.\text{key}|
$$

第三项是增量可淘汰叶子集合 `evictable_leaves`。每次执行节点插入、加锁、解锁或删除叶子时，`_update_leaf_status(node)` 都会即时更新该集合。集合仅保留「未淘汰、无有效子节点且 `lock_ref == 0`」的叶子节点，避免每次驱逐时扫描整棵树。

## 2. 分页前缀匹配、动态边分裂与前缀插入

新请求到达后，缓存管理器先对输入键执行分页对齐，再沿基数树查找最长公共前缀。如果分叉落在某条压缩边中段，管理器调用 `_split_node` 原地分裂该边。请求到达检查点或执行完成时，管理器再把未命中的新后缀挂回树上。

![SGLang RadixCache 分页前缀匹配、动态边分裂与新分支插入示意图](./assets/radix-tree-prefix-split.svg)

### 2.1 分页对齐与最长前缀匹配（`match_prefix` / `_match_prefix_helper`）

`match_prefix(MatchPrefixParams(key=...))` 按以下三步执行：

1. 根据 `self.is_eagle` 选择是否切到 bigram 视图，再调用 `key = key.page_aligned(self.page_size)` 向下对齐到 `page_size` 整数倍（`page_size > 1` 时截断为 $\lfloor |k| / P \rfloor \cdot P$）。对齐后长度为 `0` 或缓存关闭时，返回预分配的 `_empty_match_result`。
2. `_match_prefix_helper` 计算 `child_key = key.child_key(self.page_size)` 并查表进入 `child`，再通过 `child.key.match(key, page_size=self.page_size)` 求出已对齐的公共前缀长度 `prefix_len`。
3. `match_prefix` 返回轻量对象 `MatchResult(device_prefix_len, last_device_node, last_host_node, best_match_node, ...)`，不急切拼接整条路径的物理索引张量。

在第二步遍历中，如果 `prefix_len < len(child.key)`，函数调用 `self._split_node(child.key, child, prefix_len)` 切出分叉边界，记录上半段新节点的 `value` 并结束遍历。如果整条边完全匹配，函数继续对剩余 `key[prefix_len:]` 向下匹配。第三步返回后，调用方先锁定 `last_device_node`，再按需调用 `path_device_indices(node)` 或 `prefix_device_indices(req)` 自底向上收集张量，经 `reverse()` 与 `torch.cat` 拼出完整设备索引序列。

### 2.2 动态边分裂（`_split_node`）的索引克隆与指针维护

假设已有节点 `N1` 保存 `key = [1, 2, 3, 4]`、`value = [p0, p1, p2, p3]`（`page_size = 1`），新请求 `[1, 2, 5, 6]` 在 `split_len = 2` 处分叉。上游 `_split_node(key, child, split_len)` 依次完成四步更新：

1. 创建共享前缀父节点 `new_node`，继承 `child` 的 `priority`、`hit_count`、`lock_ref` 与 `parent`。设置 `new_node.key = child.key[:split_len]`，并挂接 `new_node.children = {key[split_len:].child_key(page_size): child}`。
2. 收缩原节点 `child`，设置 `child.parent = new_node` 与 `child.key = child.key[split_len:]`，再更新原父节点路由表 `new_node.parent.children[key.child_key(page_size)] = new_node`。原 `child` 下的整棵子树以 $\mathcal{O}(1)$ 开销留在原地。
3. 执行 `new_node.value = child.value[:split_len].clone()` 与 `child.value = child.value[split_len:].clone()`，并调用 `split_node_hash_value` 切分 `hash_value` 与 `event_hash_value`。
4. 保持 `new_node.lock_ref == child.lock_ref`，两段长度之和等于原长，因此 `evictable_size_` 与 `protected_size_` 均不改变。

这里保持零拷贝的是 GPU KV Pool 中的 KV 张量本体。一维索引张量体积很小，对其执行 `.clone()` 可避免切片视图钉住旧张量的底层存储，防止阻塞 Python 和 PyTorch 垃圾回收。此外，`_match_prefix_helper` 在判定部分匹配前已更新 `child.last_access_time = access_time`，而 `TreeNode()` 构造时也会写入当前时间，因此单池 `radix_cache.py` 中分裂出的两段都会刷新最近访问时间。

### 2.3 前缀插入（`insert` / `_insert_helper`）与元数据传播

`insert(InsertParams(key, value, priority, inserted_len))` 先对 `key` 做 bigram 转换和 `page_size` 对齐，将 `value` 截断到 `len(key)`，再交由 `_insert_helper` 沿树向下遍历。

沿匹配路径下沉时，`_insert_helper` 执行 `node.priority = max(node.priority, priority)`，使高优先级请求保护共享祖先。只有当累计前缀长度超过 `inserted_len`（即该请求此前尚未提交的区间）时，函数才调用 `_inc_hit_count(node)`。这样可以防止同一请求在多次检查点重复累加 `hit_count`，避免扭曲 LFU 与 SLRU 统计。

如果遍历结束后 `key` 仍有未匹配后缀，函数创建新 `TreeNode`（执行 `value.clone()`）并写入 `node.children[child_key]`。随后它累加 `evictable_size_ += len(key)`，对父节点与新节点依次调用 `_update_leaf_status` 更新 `evictable_leaves`，并调用 `kv_events.record_store(new_node)` 上报驻留事件。返回值 `InsertResult(prefix_len, last_device_node)` 中的 `prefix_len` 表示插入前树中已存在的前缀长度。

## 3. 引用计数路径锁与可插拔策略叶子淘汰

前缀缓存需要同时满足两项约束：在途请求引用的 KV 显存不能被覆盖，空闲历史前缀在显存紧张时又要按策略回收。SGLang 通过向上传播的路径锁与增量叶子集合驱动的策略堆来协同满足这两项约束。

![SGLang RadixCache 路径引用计数锁与策略驱动叶子级联淘汰流转图](./assets/radix-lock-lru-eviction.svg)

### 3.1 路径锁（`inc_lock_ref` / `dec_lock_ref`）与 `TreeLock` 收据

在途请求命中的 KV 索引覆盖从 `root_node` 到 `last_device_node` 的整条路径。调度器通过 `BasePrefixCache.lock(node) -> TreeLock` 与 `unlock(lock)` 管理路径生命周期，底层调用 `inc_lock_ref` 和 `dec_lock_ref`。

执行 `inc_lock_ref(node)` 时，缓存管理器从 `node` 沿 `parent` 向上走到 `root_node` 之前，对每个节点执行 `lock_ref += 1`。节点计数从 `0` 变为 `1` 时，管理器把 `len(node.key)` 从 `evictable_size_` 划入 `protected_size_`，并调用 `_update_leaf_status(node)` 将其移出 `evictable_leaves`。

执行 `dec_lock_ref(node)` 时，管理器沿相同路径逐节点执行 `lock_ref -= 1`。节点计数从 `1` 降回 `0` 时，管理器将 `len(node.key)` 划回 `evictable_size_`。如果该节点此时已无有效子节点，它会被重新加入 `evictable_leaves`。

`lock(node)` 返回收据对象 `TreeLock(node, inc_lock_ref(node).to_dec_params())`。单池 `RadixCache` 的收据结构很轻量。在多组件 `UnifiedRadixCache` 中，收据会精确记录每个组件（Full、SWA、Mamba）的锁段边界 UUID 与跳过列表，确保释放时按原加锁范围回放，防止跨组件重复解锁或锁泄漏。这里的 `lock_ref` 是单线程事件循环调度器内的**逻辑淘汰保护计数（Pin Count）**，不是多线程操作系统互斥锁。

### 3.2 增量叶子集合（`evictable_leaves`）与可插拔 `EvictionStrategy`

内部节点保存了所有后代分支共享的前缀依赖，因此淘汰只能从无有效子节点且 `lock_ref == 0` 的叶子开始，自底向上收缩。上游 `radix_cache.py` 不再在每次驱逐时全树 DFS 收集叶子，而是直接基于增量维护的 `self.evictable_leaves` 建堆：

1. 对 `evictable_leaves` 中的每个叶子调用 `self.eviction_strategy.get_priority(node)`，以 `(priority_key, node)` 建最小堆。当策略优先级相等时，`TreeNode.__lt__` 比较 `last_access_time` 打破平局。
2. 当 `num_evicted < num_tokens` 且堆非空时，弹出堆顶 `x`，调用 `self.token_to_kv_pool_allocator.free_segment(x.value, start_pos=0)` 归还槽位并累加 `num_evicted += len(x.value)`。
3. 调用 `_delete_leaf(x)` 摘除叶子、扣减 `evictable_size_`、更新 `evictable_leaves` 并执行 `kv_events.record_remove(x)`。如果 `len(x.parent.children) == 0 and x.parent.lock_ref == 0`，将 `x.parent` 压入堆继续竞争淘汰。

当级联淘汰遇到 `lock_ref >= 1` 的受保护祖先或哨兵 `root_node`（`lock_ref == 1`）时，循环自动终止。

上游 `evict_policy.py` 与 `utils.py` 将淘汰排序抽象为统一的 `EvictionStrategy` 接口，当前主干内置了 9 个策略类（10 个策略配置名）：

| 策略名（`--radix-eviction-policy`） | 对应策略类 | 堆排序键（越小越先淘汰） | 适用场景与说明 |
| :--- | :--- | :--- | :--- |
| `lru`（默认） | `LRUStrategy` | `last_access_time` | 通用默认策略，淘汰最久未访问叶子 |
| `lfu` | `LFUStrategy` | `(hit_count, last_access_time)` | 保护高频 System Prompt 与 Few-Shot 前缀，防止偶发长尾扫描冲刷 |
| `slru` | `SLRUStrategy` | `(1 if hit_count >= threshold else 0, last_access_time)` | 分段 LRU，先淘汰低命中 Probationary 段，保护热前缀 |
| `priority` | `PriorityStrategy` | `(priority, last_access_time)` | 结合请求优先级与 prompt 边界提权，优先保高优租户与公共前缀 |
| `fifo` / `mru` / `filo` | `FIFO` / `MRU` / `FILO` | `creation_time` / `-last_access_time` / `-creation_time` | 特定队列或消融实验策略 |
| `tlru` | `TLRUStrategy` | `(-1 if tel_safe else 0, last_access_time)` | 仅 `UnifiedRadixCache` 支持，按 TTFT 预算优先裁剪不影响尾延迟的对话尾部 |
| `state_cost` / `joint_lru` | `StateCostStrategy` / 联合 LRU | 结合 Mamba 检查点重建 Prefill 代价或多组件独立顺序 | 面向混合 SSM/Mamba 与多组件联合驱逐 |

单次 `evict` 按整节点粒度弹出，因此实际释放的 `num_tokens_evicted` 可能略大于请求的 `num_tokens`（节点级超额回收）。多释放出的物理槽位会直接回到空闲池供后续请求复用。

## 4. 请求生命周期：从 `match_prefix` 到 `checkpoint` 与多场景演化

### 4.1 统一 `checkpoint` 流程与并发重复槽位防泄漏

早期 SGLang 区分了 `cache_unfinished_req`（Chunked Prefill 中途写入）与 `cache_finished_req`（请求结束写入）。当前上游将两者合并为统一的 **`checkpoint(req, up_to=...)`** 与 `_insert_cache(...)`，并配合结束时的 `release_kv_cache` 完成资源回收。

#### 1. 准入匹配与立即加锁

请求进入调度器时，调度器构造 `RadixKey.from_req(...)` 并调用 `match_prefix`，拿到 `device_prefix_len` 与终端节点 `last_device_node`。

在分配新 KV 槽位或触发任何 `evict` 之前，调度器必须立即执行 `req.lock = cache.lock(last_device_node)`。如果颠倒这一顺序，后续 `evict` 可能把该请求刚命中的冷前缀提前删掉。

#### 2. 按需驱逐、分配与推理计算

分配器根据未命中后缀长度 $L_{\text{miss}} = | \text{prompt} | - \text{prefix\_len}$ 与解码需求申请物理槽位（`evict_for_alloc`）。空闲槽位不足时，管理器先调用 `evict` 回收叶子，再跳过已命中前缀执行 Prefill 与自回归 Decode。

#### 3. 检查点提交与 prompt 边界主动分裂

在运行期检查点或请求完成时，调度器调用 `checkpoint(req, up_to=...)`，再由 `_insert_cache` 将页对齐的前缀 `[0, up_to)` 写入树中。

如果开启 `split_prompt=True` 且已生成输出超过 `origin_input_ids`，管理器会在 prompt 末尾额外执行一次前缀插入。这一步会把 prompt 与输出拆成父子两段，并将 prompt 段的优先级提升到 `min(priority + 1, int64_max)`。显存紧张时，系统就可以先淘汰长输出叶子，保留可被其他请求复用的 prompt 主干。

#### 4. 并发重复槽位回收与结束释放

同一批次中如果有两条并发请求计算了相同的未缓存后缀，后提交者的 `insert` 会返回更大的 `result.prefix_len > req.kv.cache_protected_len`。此时 `_insert_cache` 立即调用 `token_to_kv_pool_allocator.free_segment(kv_indices[cache_protected_len : result.prefix_len], ...)` 归还多余分配的物理槽位，防止显存泄漏。随后它再次执行 `match_prefix` 与 `path_device_indices`，把树中共享的索引写回 `req_to_token_pool`，推进 `cache_protected_len`，并将路径锁从旧节点切换至 `new_last_node`。

请求执行结束时，`release_kv_cache` 释放尚未入树的尾部未满页槽位（当 `page_size > 1` 时，末尾不足一页的 token 留在请求行中、未进入基数树），最后调用 `unlock(req.lock)` 释放整条路径锁。

> [!WARNING] `page_size > 1` 时的尾部未满页语义
> 当 `page_size > 1`（例如 FlashInfer 或 FA3 使用 16 或 64 token 一页）时，`checkpoint` 只把页对齐的前缀交由基数树托管，并通过 `req.kv.protect_prefix(len(new_indices))` 标记分界线。不足一整页的残余尾部继续归请求行自身持有，直到后续检查点凑满整页或最终 `release_kv_cache` 时统一释放，从而避免跨请求撕裂同一物理页。

### 4.2 多请求分裂演练与典型工作负载模式

下面以 `page_size = 1` 下三条顺序提交的请求（`A = [1, 2, 3, 4]`、`B = [1, 2, 5, 6]`、`C = [1, 2, 3, 7]`）追踪树结构演化。请求 C 到达时，`[1, 2, 3, 4]` 已被请求 B 拆为 `[1, 2] → [3, 4]`，因此请求 C 分裂的是子节点 `[3, 4]`：

| 步骤 | 输入请求与阶段 | 命中与树结构变化 | 当前路径形态（省略 `root_node`） |
| :--- | :--- | :--- | :--- |
| 1 | 请求 A `[1, 2, 3, 4]` 完成提交 | `match_prefix` 命中 `0`，`insert` 创建单节点 `[1, 2, 3, 4]` | `[1, 2, 3, 4]` |
| 2 | 请求 B `[1, 2, 5, 6]` 准入匹配 | 沿 `child_key=1` 进入节点，`match` 返回 `2 < 4`，`_split_node(2)` 拆为父 `[1, 2]` 与子 `[3, 4]`，并 `lock([1, 2])` | `[1, 2] → [3, 4]` |
| 3 | 请求 B 提交并解锁 | `insert` 在 `[1, 2]` 下挂新叶子 `[5, 6]`，随后 `unlock` | `[1, 2] → { [3, 4], [5, 6] }` |
| 4 | 请求 C `[1, 2, 3, 7]` 准入匹配 | 先全命中 `[1, 2]`，再沿 `child_key=3` 进入 `[3, 4]`，`_split_node(1)` 将 `[3, 4]` 拆为 `[3]` 与 `[4]`，锁定路径 `[1, 2] → [3]` | `[1, 2] → { [3] → [4], [5, 6] }` |
| 5 | 请求 C 提交并解锁 | `insert` 在 `[3]` 下挂新叶子 `[7]`，随后 `unlock` | `[1, 2] → { [3] → { [4], [7] }, [5, 6] }` |

在 SGLang 论文展示的混合在线负载中，基数树无需应用层手写缓存键即可自动适配四类模式：

| 负载模式 | 树结构动态变化 | 复用的 KV 前缀 | 典型淘汰行为 |
| :--- | :--- | :--- | :--- |
| **多轮对话延续** | 新一轮追问全命中历史对话节点，回复作为新叶子追加在末尾 | System Prompt + 全部历史轮次 | 长时间静默会话的末端轮次先从叶子逐级回收 |
| **多会话共享 System Prompt** | 新会话与旧会话在 System Prompt 末尾分叉，触发首次 `_split_node` | 公共 System Prompt | 不同会话共用上层主干，下层分支独立竞争淘汰预算 |
| **Few-Shot 批量查询** | 首条查询从根节点新建独立子边（不分裂根节点），同批查询共享示例段并分裂出各自问题叶子 | 共享的 Few-Shot 示例段落 | 批次结束后，旧聊天分支若优先级或时间戳更低会级联回收 |
| **Self-Consistency / 树采样** | 同一问题并行采样多条推理路径，在问题末尾分叉出多条回答叶子 | 公共示例 + 待答问题 | 配合 `split_prompt=True`，优先回收冷输出叶子而保住公共问题前缀 |

## 5. 对齐上游核心语义的最小可运行实现

下面的 `radix_cache_minimal.py` 提炼自上游 `sgl-project/sglang`（`35aa932`）的 `radix_cache.py` 与 `evict_policy.py`。代码保留了核心数据结构、分页对齐、`RadixKey` 指数跳跃匹配、增量 `evictable_leaves` 与 `TreeLock` 语义，剥离了分布式事件与多级池依赖，使用纯 PyTorch CPU 张量即可直接运行并验证核心不变量：

```python title="radix_cache_minimal.py"
from __future__ import annotations

import heapq
import sys
import time
from abc import ABC, abstractmethod
from array import array
from dataclasses import dataclass
from typing import Any, Optional

import torch


class RadixKey:
    """对齐上游 radix_cache.py 的前缀键：紧凑 array 存储 + 命名空间隔离 + 分页对齐。"""

    __slots__ = ("token_ids", "extra_key", "cache_salt")

    def __init__(
        self,
        token_ids: array | list[int],
        extra_key: Optional[str] = None,
        cache_salt: Optional[str] = None,
    ) -> None:
        self.token_ids = (
            token_ids if isinstance(token_ids, array) else array("q", token_ids)
        )
        self.extra_key = extra_key
        self.cache_salt = cache_salt or None

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, idx: slice) -> RadixKey:
        return RadixKey(
            self.token_ids[idx],
            extra_key=self.extra_key,
            cache_salt=self.cache_salt,
        )

    def page_aligned(self, page_size: int) -> RadixKey:
        if page_size == 1:
            return self
        aligned_len = (len(self) // page_size) * page_size
        return self[:aligned_len]

    def child_key(self, page_size: int = 1) -> Any:
        assert page_size <= len(self)
        plain = (
            self.token_ids[0]
            if page_size == 1
            else tuple(self.token_ids[:page_size])
        )
        if self.cache_salt is not None:
            return ((self.extra_key, self.cache_salt), plain)
        return plain if self.extra_key is None else (self.extra_key, plain)

    def match(self, other: RadixKey, page_size: int = 1) -> int:
        """指数跳跃搜索 + 二分查找定位首个分叉点，并向下对齐至 page_size。"""
        if self.extra_key != other.extra_key or self.cache_salt != other.cache_salt:
            raise ValueError("RadixKey namespace mismatch.")
        t0, t1 = self.token_ids, other.token_ids
        n = min(len(t0), len(t1))
        matched = n
        lo, step = 0, 1
        while lo < n:
            hi = min(lo + step, n)
            if t0[lo:hi] != t1[lo:hi]:
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if t0[lo:mid] == t1[lo:mid]:
                        lo = mid
                    else:
                        hi = mid
                matched = lo
                break
            lo = hi
            step *= 2
        return matched if page_size == 1 else (matched // page_size) * page_size


class TreeNode:
    counter: int = 0

    def __init__(self, priority: int = 0) -> None:
        self.children: dict[Any, TreeNode] = {}
        self.parent: Optional[TreeNode] = None
        self.key: RadixKey = RadixKey(array("q"))
        self.value: Optional[torch.Tensor] = None
        self.lock_ref: int = 0
        self.last_access_time: float = time.monotonic()
        self.creation_time: float = self.last_access_time
        self.hit_count: int = 0
        self.priority: int = priority
        self.id: int = TreeNode.counter
        TreeNode.counter += 1

    @property
    def evicted(self) -> bool:
        return self.value is None

    def __lt__(self, other: TreeNode) -> bool:
        return (self.last_access_time, self.id) < (other.last_access_time, other.id)


class EvictionStrategy(ABC):
    @abstractmethod
    def get_priority(self, node: TreeNode) -> Any:
        pass


class LRUStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> float:
        return node.last_access_time


class LFUStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> tuple[int, float]:
        return (node.hit_count, node.last_access_time)


class SLRUStrategy(EvictionStrategy):
    def __init__(self, protected_threshold: int = 2) -> None:
        self.protected_threshold = protected_threshold

    def get_priority(self, node: TreeNode) -> tuple[int, float]:
        is_protected = 1 if node.hit_count >= self.protected_threshold else 0
        return (is_protected, node.last_access_time)


@dataclass(frozen=True)
class MatchResult:
    device_prefix_len: int
    last_device_node: TreeNode


@dataclass(frozen=True)
class TreeLock:
    node: TreeNode


class RadixCache:
    """按上游 radix_cache.py 核心机制提炼的最小可运行实现（支持 page_size 与可插拔淘汰策略）。"""

    def __init__(
        self,
        page_size: int = 1,
        eviction_strategy: Optional[EvictionStrategy] = None,
        device: torch.device | str = "cpu",
    ) -> None:
        assert page_size >= 1
        self.page_size = page_size
        self.device = torch.device(device)
        self.eviction_strategy = eviction_strategy or LRUStrategy()
        self.evictable_leaves: set[TreeNode] = set()
        self.reset()

    def reset(self) -> None:
        self.root_node = TreeNode(priority=-sys.maxsize)
        self.root_node.key = RadixKey(array("q"))
        self.root_node.value = torch.empty(0, dtype=torch.int64, device=self.device)
        self.root_node.lock_ref = 1
        self.evictable_size_: int = 0
        self.protected_size_: int = 0
        self.evictable_leaves.clear()
        self._empty_device_indices = torch.empty(0, dtype=torch.int64, device=self.device)

    def match_prefix(self, key: RadixKey) -> MatchResult:
        aligned = key.page_aligned(self.page_size)
        if len(aligned) == 0:
            return MatchResult(0, self.root_node)
        values, last_node = self._match_prefix_helper(self.root_node, aligned)
        return MatchResult(sum(int(v.numel()) for v in values), last_node)

    def _match_prefix_helper(
        self, node: TreeNode, key: RadixKey
    ) -> tuple[list[torch.Tensor], TreeNode]:
        access_time = time.monotonic()
        node.last_access_time = access_time
        child_key = key.child_key(self.page_size)
        values: list[torch.Tensor] = []

        while len(key) > 0 and child_key in node.children:
            child = node.children[child_key]
            child.last_access_time = access_time
            prefix_len = child.key.match(key, page_size=self.page_size)
            if prefix_len < len(child.key):
                new_node = self._split_node(child.key, child, prefix_len)
                assert new_node.value is not None
                values.append(new_node.value)
                node = new_node
                break
            assert child.value is not None
            values.append(child.value)
            node = child
            key = key[prefix_len:]
            if len(key) > 0:
                child_key = key.child_key(self.page_size)
        return values, node

    def _split_node(self, key: RadixKey, child: TreeNode, split_len: int) -> TreeNode:
        assert 0 < split_len < len(child.key) and child.parent is not None
        assert child.value is not None
        new_node = TreeNode(priority=child.priority)
        new_node.hit_count = child.hit_count
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.key = child.key[:split_len]
        new_node.value = child.value[:split_len].clone()
        new_node.children = {key[split_len:].child_key(self.page_size): child}

        child.parent = new_node
        child.key = child.key[split_len:]
        child.value = child.value[split_len:].clone()
        new_node.parent.children[key.child_key(self.page_size)] = new_node
        return new_node

    def insert(
        self,
        key: RadixKey,
        value: torch.Tensor,
        priority: int = 0,
        inserted_len: int = 0,
    ) -> tuple[int, TreeNode]:
        aligned = key.page_aligned(self.page_size)
        if len(aligned) == 0:
            return 0, self.root_node
        val = value[: len(aligned)]
        return self._insert_helper(self.root_node, aligned, val, priority, inserted_len)

    def _insert_helper(
        self,
        node: TreeNode,
        key: RadixKey,
        value: torch.Tensor,
        priority: int,
        inserted_len: int,
    ) -> tuple[int, TreeNode]:
        access_time = time.monotonic()
        node.last_access_time = access_time
        node.priority = max(node.priority, priority)

        child_key = key.child_key(self.page_size)
        total_prefix_len = 0
        while len(key) > 0 and child_key in node.children:
            node = node.children[child_key]
            node.last_access_time = access_time
            prefix_len = node.key.match(key, page_size=self.page_size)
            total_prefix_len += prefix_len
            key = key[prefix_len:]
            value = value[prefix_len:]
            if prefix_len < len(node.key):
                node = self._split_node(node.key, node, prefix_len)
            node.priority = max(node.priority, priority)
            if total_prefix_len > inserted_len:
                node.hit_count += 1
            if len(key) > 0:
                child_key = key.child_key(self.page_size)

        if len(key) > 0:
            new_node = TreeNode(priority=priority)
            new_node.parent = node
            new_node.key = key
            new_node.value = value.clone()
            if total_prefix_len + len(key) > inserted_len:
                new_node.hit_count += 1
            node.children[child_key] = new_node
            self.evictable_size_ += len(key)
            self._update_leaf_status(node)
            self._update_leaf_status(new_node)
            node = new_node
        return total_prefix_len, node

    def path_device_indices(self, node: TreeNode) -> torch.Tensor:
        values: list[torch.Tensor] = []
        while node is not self.root_node:
            assert node.value is not None and node.parent is not None
            values.append(node.value)
            node = node.parent
        if not values:
            return self._empty_device_indices
        values.reverse()
        return torch.cat(values)

    def inc_lock_ref(self, node: TreeNode) -> None:
        while node is not self.root_node:
            assert node.parent is not None
            if node.lock_ref == 0:
                self.evictable_size_ -= len(node.key)
                self.protected_size_ += len(node.key)
            node.lock_ref += 1
            self._update_leaf_status(node)
            node = node.parent

    def dec_lock_ref(self, node: TreeNode) -> None:
        while node is not self.root_node:
            assert node.parent is not None and node.lock_ref > 0
            if node.lock_ref == 1:
                self.evictable_size_ += len(node.key)
                self.protected_size_ -= len(node.key)
            node.lock_ref -= 1
            self._update_leaf_status(node)
            node = node.parent

    def lock(self, node: TreeNode) -> TreeLock:
        self.inc_lock_ref(node)
        return TreeLock(node=node)

    def unlock(self, tree_lock: Optional[TreeLock]) -> None:
        if tree_lock is not None:
            self.dec_lock_ref(tree_lock.node)

    def _update_leaf_status(self, node: TreeNode) -> None:
        if node.evicted or node.lock_ref > 0:
            self.evictable_leaves.discard(node)
            return
        for child in node.children.values():
            if not child.evicted:
                self.evictable_leaves.discard(node)
                return
        self.evictable_leaves.add(node)

    def _delete_leaf(self, node: TreeNode) -> None:
        assert node.parent is not None
        ckey = node.key.child_key(self.page_size)
        removed = node.parent.children.pop(ckey, None)
        assert removed is node
        self.evictable_size_ -= len(node.key)
        self.evictable_leaves.discard(node)
        self._update_leaf_status(node.parent)

    def evict(self, num_tokens: int) -> torch.Tensor:
        if num_tokens <= 0 or not self.evictable_leaves:
            return self._empty_device_indices

        eviction_heap = [
            (self.eviction_strategy.get_priority(n), n) for n in self.evictable_leaves
        ]
        heapq.heapify(eviction_heap)

        evicted_indices: list[torch.Tensor] = []
        num_evicted = 0
        while num_evicted < num_tokens and eviction_heap:
            _, x = heapq.heappop(eviction_heap)
            assert x.value is not None and x.parent is not None
            evicted_indices.append(x.value)
            num_evicted += int(x.value.numel())
            self._delete_leaf(x)

            if len(x.parent.children) == 0 and x.parent.lock_ref == 0:
                heapq.heappush(
                    eviction_heap,
                    (self.eviction_strategy.get_priority(x.parent), x.parent),
                )
        return torch.cat(evicted_indices) if evicted_indices else self._empty_device_indices
```

## 6. SGLang 架构演进、路线对比与收益边界

### 6.1 从单池 `RadixCache` 到 `UnifiedRadixCache` + Rust `TreeCore`

核验 `sgl-project/sglang`（`35aa932`）的 `mem_cache/registry.py` 与 `mem_cache/README.md` 可以看到，早先按模型架构分别维护的前缀缓存（HiCache、SWA 与 Mamba 专用基数树）已统一整合到 **`UnifiedRadixCache`**（`unified_radix_cache.py` 与 `unified_cache/`）。它是 `default_radix_cache_factory` 的默认实现，仅无全注意力层的纯滑窗模型继续使用轻量的 `PureSWARadixCache`。这套架构包含四项变化。

#### 决策与执行分离（Tree decides, Cache executes）

外层 `UnifiedRadixCache` 充当执行器，负责设备池、主机内存池与外部存储 I/O。内层 `UnifiedTreeCore` 只操作逻辑键与组件元数据，并将分配、释放、拷贝与备份指令打包进延迟队列（`CacheAction` 与 `ComponentAction`），再交由外层统一执行。

#### 组件化多状态树（`TreeComponent`）

单个 `UnifiedTreeNode` 通过 `node.component_data[slot_id]` 同时保存多类注意力与循环状态组件。其中 `FullComponent` 对应全注意力 KV，`SWAComponent` 对应支持多窗口子池的滑动窗口 KV，`MambaComponent` 对应 SSM/Mamba 循环状态检查点。

前缀匹配时，只有全部组件校验器（Validator）同时通过，匹配边界才会向前推进。驱逐时，Full 组件由 `evictable_device_leaves` 与 `evictable_host_leaves` 驱动。SWA 与 Mamba 等辅助组件各自在树节点上穿插维护 $\mathcal{O}(1)$ 双向链表 `UnifiedLRUList`，并支持按优先级触发跨组件级联淘汰。

#### 默认启用原生 Rust `TreeCore`

`unified_cache/tree_core_registry.py` 默认将 `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND` 设为 `"rust"`。在受支持的 Linux 与 PyTorch 环境中，系统自动加载 `rust/sglang-radix-tree` 扩展，降低高并发长上下文下的主机侧树遍历与节点管理开销。如果启用了会话级缓存（`--enable-session-radix-cache`）、自定义组件或运行在非 Linux 平台，系统会自动回退到 Python `UnifiedTreeCore`。

#### 分层存储与调度协同

`mem_cache/` 按三级分层组织缓存存储：L1 设备池（`pool/`）、L2 主机内存池（`pool_host/`，通过 HiCache 异步执行 D2H 备份与 H2D 回载）以及 L3 外部存储后端（`storage/`，支持文件系统、NIXL、HF3FS、Mooncake、LMCache 与 FlexKV）。

与此同时，`BasePrefixCache` 内置了 `dfs_weight_order`，按子树挂载的待处理请求权重执行深度优先排序，配合调度器 LPM 策略提升命中率。开启 `--enable-unified-memory` 后，混合模型的 Full KV、SWA KV 与循环状态还会放入统一的字节竞技场（`kv/`）管理。

### 6.2 上游 SGLang vs `mini-sglang` vs vLLM 自动前缀缓存（APC）

| 维度 | 上游 SGLang（`35aa932`：`UnifiedRadixCache` / `RadixCache`） | 精简参考实现（`mini-sglang`） | vLLM 自动前缀缓存（APC） |
| :--- | :--- | :--- | :--- |
| **核心数据结构** | 默认 `UnifiedRadixCache` + `TreeCore`（默认 Rust 后端，单池基线 `RadixCache` / `TreeNode`） | `RadixTreeNode` + `RadixCacheManager` | 全局块哈希表（`BlockHash → Block`） |
| **锁与提交接口** | `lock(node) -> TreeLock` / `unlock(lock)`（底层 `inc_lock_ref`/`dec_lock_ref` + 收据），统一 `checkpoint(req, up_to)` 含 prompt 边界分裂 | `RadixCacheHandle` + `lock_handle(handle, unlock)`，`insert_prefix` | 块级引用计数，活跃请求持有块指针 |
| **粒度与对齐** | 支持 `page_size = 1` 与 `page_size > 1`，键与分裂点向下对齐 `page_size`，尾部未满页暂留请求行 | 常见 `page_size = 1`（逐 token 分裂） | 固定 `block_size`（如 16/32/64），仅缓存**已填满**的整块 |
| **键比对与隔离** | `RadixKey`（`array('q')` + 指数跳跃/二分搜索或 Rust 原生核心），内置 `extra_key`、`cache_salt`、`media_identity` 与 `is_bigram` | CPU C++ `fast_compare_key`（`std::mismatch` + TVM-FFI） | 链式哈希 `hash(parent_hash, block_tokens, extra_meta)`，自动携带完整前缀与隔离元数据 |
| **淘汰与分层扩展** | 增量 `evictable_leaves` + 9 种可插拔 `EvictionStrategy` + Full/SWA/Mamba 联合组件 + L1/L2/L3 HiCache + `dfs_weight_order` | 最小堆 LRU（通常全树收集叶子），单池演示架构 | 块级 LRU 驱逐，与 PagedAttention 块管理器原生集成，查找 $\mathcal{O}(L / B)$ |

### 6.3 显存与 TTFT 收益边界

设单条请求的输入长度为 $L$，命中缓存的前缀长度为 $L_{\text{hit}}$，未命中后缀长度为 $L_{\text{miss}} = L - L_{\text{hit}}$。

#### TTFT 与 Prefill 算力收益

线性投影（QKV、Output、FFN）只在 $L_{\text{miss}}$ 个未命中 token 上执行，计算量按 $\frac{L_{\text{miss}}}{L}$ 比例下降。Attention 阶段只用这 $L_{\text{miss}}$ 个 Query 对全部 $L$ 个 Key 与 Value 做注意力计算，复杂度从 $\mathcal{O}(L^2)$ 降到 $\mathcal{O}(L_{\text{miss}} \cdot L)$。当公共前缀较长且频繁复用（如长 System Prompt、RAG 公共文档、Agent 多轮工具调用、同组采样）时，Prefill 耗时与 TTFT 降幅最明显。对于缺少公共前缀的独立短查询，前缀命中率接近零。

#### 分页截断与显存退化边界

启用 `page_size > 1`（设页大小为 $P$）时，落在页内的分叉点无法共享该半页。系统最多损失 $P - 1$ 个 token 的前缀复用，以换取分页 Attention 算子的访存效率。

RadixAttention 减少的是多条请求重复保存公共前缀的 KV 显存，无法降低模型权重或单条最长上下文的显存下限。当并发很高、`protected_size_` 接近总 KV 池容量时，`evictable_size_` 会被压缩至接近零。此时历史缓存会被快速冲刷，命中率随之回落，需要配合 HiCache L2 与 L3 扩展有效缓存容量。

#### 权重版本与一致性边界

复用 KV Cache 要求模型权重、位置编码、量化配置与适配器完全一致。在强化学习后训练的 rollout 阶段（例如 [GRPO 算法机制与工程实现](/post/grpo-algorithm-mechanics) 中对同一 prompt 并行采样 $G$ 条轨迹），同一权重版本内的 $G$ 路采样可以共享 prompt 前缀的 KV Cache。一旦策略权重更新，旧权重生成的缓存必须清空或按版本隔离失效，不能跨版本复用。

## 参考文献

1. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. **[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)**. NeurIPS 2024 / arXiv:2312.07104, 2024. — 提出 RadixAttention 机制、基数树动态分裂与 LRU 叶子淘汰，以及面向前缀复用的缓存感知调度方法。
2. SGLang Team. **[sgl-project/sglang — `mem_cache/` Source (`35aa932`)](https://github.com/sgl-project/sglang/tree/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache)**. GitHub Repository, verified 2026-12-09. — 本文核验基线，涵盖 [`radix_cache.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/radix_cache.py)、[`base_prefix_cache.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/base_prefix_cache.py)、[`evict_policy.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/evict_policy.py)、[`registry.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/registry.py) 与 [`unified_radix_cache.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/unified_radix_cache.py)。
3. SGLang Team. **[sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang)**. GitHub Repository. — 精简教学参考实现（`RadixTreeNode`、`RadixCacheManager`、`lock_handle` 与基于 C++ `std::mismatch` / TVM-FFI 的 `fast_compare_key`），用于对照理解最小核心抽象。
4. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**. SOSP 2023 / arXiv:2309.06180, 2023. — 提出分页式 KV Cache 内存池管理，奠定现代推理引擎非连续物理块索引复用的底层抽象。
5. vLLM Team. **[vllm-project/vllm](https://github.com/vllm-project/vllm)**. GitHub Repository. — vLLM 推理引擎源码与文档，包含基于固定块链式哈希的 Automatic Prefix Caching（APC）实现，用于与 Radix Tree 路线对照。
