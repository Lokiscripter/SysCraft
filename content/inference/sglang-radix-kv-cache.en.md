---
title: "SGLang RadixAttention and Radix KV Cache: Design and Implementation"
subtitle: "RadixKey namespaces, paged radix-tree edge splitting, reference-counted path locks, pluggable eviction policies, and UnifiedRadixCache from upstream source"
keywords: ["RadixAttention", "KV Cache", "SGLang", "Prefix Caching"]
summary: "RadixAttention reuses KV Cache across requests with a radix tree to skip redundant prefill in multi-turn chat and batched sampling. Based on upstream sgl-project/sglang (35aa932), this article describes RadixKey namespaces, paged matching and edge splitting, TreeLock reference counting, pluggable eviction policies, and UnifiedRadixCache with its native Rust TreeCore."
sourceUpdated: "2026-12-29"
---

Online LLM workloads share large token prefixes across multi-turn chats, shared system prompts, few-shot templates, self-consistency sampling, and grouped RL rollouts. If an engine discards a request's KV Cache upon completion, later requests with the same prefix must recompute prefill. That extra work wastes compute and raises time-to-first-token (TTFT).

SGLang's **RadixAttention** stores and indexes computed KV Cache entries in a **radix tree**. When a request finishes, the tree keeps its physical KV slot indices. When a new request arrives, the scheduler traverses the tree to find the longest shared prefix and reuses those KV slots. When GPU memory runs low, the cache manager evicts unreferenced leaves according to a configured policy.

This article verifies upstream [`sgl-project/sglang`](https://github.com/sgl-project/sglang) at commit `35aa932` (2026-12-09). Sections 1 through 5 examine the single-pool implementation in `radix_cache.py` (`RadixKey`, `TreeNode`, and `RadixCache`). They cover prefix matching, page alignment, reference-counted path locks, and pluggable eviction policies. Section 6 covers the default **`UnifiedRadixCache` + Rust `TreeCore`** architecture and compares it with `mini-sglang` and vLLM's block-hashed prefix cache.

## 1. Core Data Structures: `RadixKey`, `TreeNode`, and Capacity Invariants

### 1.1 Radix Tree Compression and `RadixKey` Namespace Isolation

A standard trie creates one node per token. A 4,096-token system prompt then allocates 4,096 separate node objects, creating heavy pointer chasing and metadata overhead. A radix tree (compressed prefix tree) collapses each non-branching token run onto a single edge. Tree depth then grows only with the **number of branch points** rather than sequence length.

![Dynamic walkthrough of radix tree structure, on-the-fly edge splitting, and subsequent prefix cache hits](./assets/radix-tree-dynamic-walkthrough.gif)

In upstream `sglang/srt/mem_cache/radix_cache.py`, node keys are no longer Python lists or GPU tensors. Each key uses a lightweight `__slots__` object named **`RadixKey`**.

#### Compact Storage and Zero-Copy Views

`RadixKey` stores `token_ids` in CPU memory as a contiguous Python `array('q')` of signed 64-bit integers. An optional `limit` field marks prefix truncation without copying slices. For EAGLE speculative decoding, `maybe_to_bigram_view(is_eagle)` flips `is_bigram` in $\mathcal{O}(1)$ time. This view reads consecutive tokens as `(t[i], t[i+1])` bigrams without allocating tuple lists.

#### Namespace Isolation

`RadixKey` carries three isolation fields: `extra_key`, `cache_salt`, and `media_identity`. `extra_key` identifies a LoRA adapter, `cache_salt` isolates tenants or engines, and `media_identity` marks multimodal image or video boundaries. When `child_key(page_size)` builds a child lookup key, it folds the leading `page_size` logical units with those three fields. Two requests can share identical leading text tokens. If their LoRA adapter, cache salt, or media identity differs, they enter disjoint branches and never share KV Cache by mistake.

#### Host-Side Prefix Matching

`RadixKey.match_at()` locates the first mismatch with **galloping (exponential) search followed by binary search**. It compares C-level `array` slices with doubling strides to bracket the divergence window, then narrows it with binary search. This avoids Python per-token loops over long shared prefixes.

Both tree topology and `RadixKey` reside in CPU memory, and all prefix comparisons run on the host. `UnifiedRadixCache` moves this logic into the native Rust extension `sglang-radix-tree` by default. The teaching repo `mini-sglang` uses a C++ `std::mismatch` CPU extension (`fast_compare_key`) via TVM-FFI. Neither runs as a CUDA kernel.

### 1.2 `TreeNode` Fields and `RadixCache` Capacity Invariants

Each `TreeNode` in upstream `radix_cache.py` holds host-side tree links and device slot indices. It never copies GPU KV tensors.

#### `TreeNode` Fields

Tree links and payloads live in `children`, `parent`, `key: RadixKey`, and `value: Optional[torch.Tensor]`. The `children` map is a `defaultdict(TreeNode)` keyed by `RadixKey.child_key(page_size)`. The `value` tensor stores 1D physical slot indices in the device KV pool.

Locking and policy metadata include `lock_ref` (in-flight pin count), `last_access_time` (`time.monotonic()` seconds), and `creation_time`. Each node also tracks `hit_count` (for LFU and SLRU), `priority` (for `PriorityStrategy`), and a monotonic `id`.

Hashing and event fields include `hash_value` and `event_hash_value`. The manager computes both lazily per page for HiCache external storage addressing and `KVCacheEventRecorder` residency events.

#### Runtime Invariants of `RadixCache`

`RadixCache` enforces three runtime states: a sentinel root, capacity conservation, and an incremental evictable leaf set.

First is the sentinel root. `reset()` pins `root_node.lock_ref = 1`, sets `priority = -sys.maxsize`, and assigns an empty `RadixKey`. Lock and unlock loops stop at `node != self.root_node`, so the root can never be evicted or underflowed.

Second is capacity conservation. Every non-root node belongs to either `evictable_size_` (`lock_ref == 0`) or `protected_size_` (`lock_ref >= 1`):

$$
S_{\text{evictable}} + S_{\text{protected}} = \sum_{v \in \mathcal{T} \setminus \{\text{root}\}} |v.\text{key}|
$$

Third is the incremental leaf set `evictable_leaves`. On every insert, lock, unlock, or leaf deletion, `_update_leaf_status(node)` updates this set. It tracks nodes that are not evicted, have no live children, and hold `lock_ref == 0`. Eviction then avoids full-tree DFS scans.

## 2. Paged Prefix Matching, Dynamic Edge Splitting, and Prefix Insertion

When a new request arrives, the cache manager page-aligns its key and searches the tree for the longest shared prefix. If divergence falls mid-edge, the manager calls `_split_node` in place. At mid-run checkpoints or request completion, the manager inserts the newly computed suffix back into the tree.

![Diagram of SGLang RadixCache paged prefix matching, dynamic edge splitting, and new branch insertion](./assets/radix-tree-prefix-split.svg)

### 2.1 Page Alignment and Longest Prefix Matching (`match_prefix` / `_match_prefix_helper`)

`match_prefix(MatchPrefixParams(key=...))` executes three steps:

1. Select bigram mode when `self.is_eagle` is enabled, then call `key = key.page_aligned(self.page_size)` (flooring to $\lfloor |k| / P \rfloor \cdot P$ when `page_size > 1`). If the aligned length is `0` or caching is disabled, return `_empty_match_result`.
2. In `_match_prefix_helper`, compute `child_key = key.child_key(self.page_size)` and descend into `child`. Call `child.key.match(key, page_size=self.page_size)` to get the aligned length `prefix_len`.
3. Return `MatchResult(device_prefix_len, last_device_node, last_host_node, best_match_node, ...)` without concatenating physical index tensors eagerly.

During step 2, if `prefix_len < len(child.key)`, `_match_prefix_helper` calls `self._split_node(child.key, child, prefix_len)`, records the upper split node's `value`, and stops. If the entire edge matches, it continues down the tree with `key[prefix_len:]`. After step 3, the caller locks `last_device_node` first, then calls `path_device_indices(node)` or `prefix_device_indices(req)` to walk upward, call `reverse()`, and assemble the full device index vector via `torch.cat`.

### 2.2 Index Cloning and Pointer Updates in `_split_node`

Suppose node `N1` stores `key = [1, 2, 3, 4]` and `value = [p0, p1, p2, p3]` with `page_size = 1`. An incoming request `[1, 2, 5, 6]` diverges at `split_len = 2`. Upstream `_split_node(key, child, split_len)` runs four steps:

1. Create parent `new_node` for the shared prefix, copying `priority`, `hit_count`, `lock_ref`, and `parent` from `child`. Set `new_node.key = child.key[:split_len]` and `new_node.children = {key[split_len:].child_key(page_size): child}`.
2. Shrink `child` with `child.parent = new_node` and `child.key = child.key[split_len:]`, then rebind `new_node.parent.children[key.child_key(page_size)] = new_node`. Any existing subtree under `child` stays intact in $\mathcal{O}(1)$ time.
3. Run `new_node.value = child.value[:split_len].clone()`, `child.value = child.value[split_len:].clone()`, and `split_node_hash_value` for `hash_value` and `event_hash_value`.
4. Keep `new_node.lock_ref == child.lock_ref` and preserve total token length so `evictable_size_` and `protected_size_` stay unchanged.

The KV tensors inside the GPU KV Pool remain zero-copy. Cloning the small 1D index tensors prevents slice views from pinning older storage and blocking garbage collection. In addition, `_match_prefix_helper` sets `child.last_access_time = access_time` before checking partial matches, and `TreeNode()` stamps current time on creation. In single-pool `radix_cache.py`, both split halves therefore get refreshed access timestamps.

### 2.3 Prefix Insertion (`insert` / `_insert_helper`) and Metadata Propagation

`insert(InsertParams(key, value, priority, inserted_len))` applies bigram conversion and `page_size` alignment to `key`. It slices `value` to `len(key)` and calls `_insert_helper` to walk down the tree.

Along the matched path, `_insert_helper` updates `node.priority = max(node.priority, priority)` so higher-priority requests protect shared ancestors. It calls `_inc_hit_count(node)` only after the cumulative prefix length passes `inserted_len`. This skips regions already committed by earlier checkpoints of the same request and avoids skewing LFU or SLRU counts.

If an unmatched suffix remains in `key`, `_insert_helper` allocates a new `TreeNode` with `value.clone()` and attaches it at `node.children[child_key]`. It adds `len(key)` to `evictable_size_`, calls `_update_leaf_status` on both parent and child, and logs `kv_events.record_store(new_node)`. The returned `InsertResult(prefix_len, last_device_node)` reports `prefix_len`, the length already in the tree before insertion.

## 3. Reference-Counted Path Locks and Pluggable Leaf Eviction

A prefix cache must satisfy two rules at once. In-flight requests must never lose their KV slots, while idle prefixes must be reclaimed under memory pressure. SGLang enforces both with upward path locks and a policy heap built from incremental leaves.

![Flow diagram of SGLang RadixCache reference-counted path locking and policy-driven cascading leaf eviction](./assets/radix-lock-lru-eviction.svg)

### 3.1 Path Locks (`inc_lock_ref` / `dec_lock_ref`) and `TreeLock` Receipts

An active request depends on every KV slot from `root_node` down to `last_device_node`. The scheduler manages path lifetimes with `BasePrefixCache.lock(node) -> TreeLock` and `unlock(lock)`, backed by `inc_lock_ref` and `dec_lock_ref`.

`inc_lock_ref(node)` walks upward via `parent` until `root_node` and adds `1` to each `lock_ref`. When a node moves from `0` to `1`, the cache moves `len(node.key)` from `evictable_size_` to `protected_size_`. It then calls `_update_leaf_status(node)` to remove the node from `evictable_leaves`.

`dec_lock_ref(node)` walks the same path and subtracts `1` from each `lock_ref`. When a node drops from `1` back to `0`, its length moves back to `evictable_size_`. If the node has no live children, it re-enters `evictable_leaves`.

`lock(node)` returns a `TreeLock(node, inc_lock_ref(node).to_dec_params())` receipt. In single-pool `RadixCache`, this receipt stays minimal. In multi-component `UnifiedRadixCache`, the receipt records per-component lock boundary UUIDs and skip lists across Full, SWA, and Mamba state. Unlocking replays that exact span to prevent double-unlocks or leaks. Note that `lock_ref` is a **logical eviction pin count** inside a single-threaded event loop, not an OS mutex.

### 3.2 Incremental Leaf Set (`evictable_leaves`) and Pluggable `EvictionStrategy`

Internal nodes hold prefixes needed by all descendants. Eviction can therefore prune only leaves with no live children and `lock_ref == 0`, shrinking the tree bottom-up. Upstream `radix_cache.py` avoids full-tree DFS scans by building its heap directly from `self.evictable_leaves`:

1. Call `self.eviction_strategy.get_priority(node)` for every leaf in `evictable_leaves` and heapify `(priority_key, node)` pairs. `TreeNode.__lt__` breaks equal-priority ties by comparing `last_access_time`.
2. While `num_evicted < num_tokens` and the heap is non-empty, pop `x`, call `self.token_to_kv_pool_allocator.free_segment(x.value, start_pos=0)`, and add `len(x.value)` to `num_evicted`.
3. Call `_delete_leaf(x)` to detach `x`, update `evictable_size_` and `evictable_leaves`, and emit `kv_events.record_remove(x)`. If `len(x.parent.children) == 0 and x.parent.lock_ref == 0`, push `x.parent` into the heap.

Cascading eviction stops at any protected ancestor (`lock_ref >= 1`) or at the sentinel `root_node` (`lock_ref == 1`).

Upstream `evict_policy.py` and `utils.py` define the `EvictionStrategy` interface and ship 9 built-in strategy classes (10 CLI policy names):

| Policy Name (`--radix-eviction-policy`) | Strategy Class | Heap Sort Key (smaller evicted first) | Target Workload & Notes |
| :--- | :--- | :--- | :--- |
| `lru` (default) | `LRUStrategy` | `last_access_time` | General-purpose default that evicts least recently accessed leaves |
| `lfu` | `LFUStrategy` | `(hit_count, last_access_time)` | Protects hot system prompts and few-shot prefixes from one-off long-tail scans |
| `slru` | `SLRUStrategy` | `(1 if hit_count >= threshold else 0, last_access_time)` | Segmented LRU that evicts low-hit probationary leaves before hot prefixes |
| `priority` | `PriorityStrategy` | `(priority, last_access_time)` | Combines request priority with prompt-boundary boosts for high-priority tenants or prompts |
| `fifo` / `mru` / `filo` | `FIFO` / `MRU` / `FILO` | `creation_time` / `-last_access_time` / `-creation_time` | Specialized queue behavior or ablation benchmarks |
| `tlru` | `TLRUStrategy` | `(-1 if tel_safe else 0, last_access_time)` | `UnifiedRadixCache` only, pruning conversation tails safe under TTFT budgets first |
| `state_cost` / `joint_lru` | `StateCostStrategy` / Joint LRU | Accounts for Mamba checkpoint prefill rebuild cost or independent multi-component ordering | Hybrid SSM/Mamba and multi-component joint eviction |

Because `evict` removes whole nodes, `num_tokens_evicted` can slightly exceed the requested `num_tokens` (node-level over-eviction). Surplus slots return directly to the free pool for upcoming allocations.

## 4. Request Lifecycle: From `match_prefix` to `checkpoint` and Workload Patterns

### 4.1 Unified `checkpoint` Flow and Concurrent Duplicate-Slot Cleanup

Earlier SGLang releases separated `cache_unfinished_req` (mid-stream chunked prefill commits) from `cache_finished_req` (completion commits). Current upstream merges both into **`checkpoint(req, up_to=...)`** and `_insert_cache(...)`, paired with final cleanup in `release_kv_cache`.

#### 1. Admission Matching and Immediate Path Locking

When a request enters the scheduler, the scheduler builds `RadixKey.from_req(...)` and calls `match_prefix`. This returns `device_prefix_len` and `last_device_node`.

Before allocating new KV slots or running `evict`, the scheduler must call `req.lock = cache.lock(last_device_node)`. Reversing this order would let `evict` delete the cold prefix that the request just matched.

#### 2. On-Demand Eviction, Allocation, and Execution

The allocator requests physical slots for the uncached suffix $L_{\text{miss}} = | \text{prompt} | - \text{prefix\_len}$ plus decoding headroom (`evict_for_alloc`). If free capacity is insufficient, the manager calls `evict` to reclaim leaves. The engine then runs prefill only on the uncached suffix, followed by autoregressive decode.

#### 3. Checkpoint Commit and Prompt-Boundary Splitting

At mid-run checkpoints or completion, the scheduler calls `checkpoint(req, up_to=...)`. `_insert_cache` inserts the page-aligned prefix `[0, up_to)` into the tree.

When `split_prompt=True` and generated output extends past `origin_input_ids`, the manager runs one extra prefix insertion at the prompt boundary. This splits the prompt and output into parent and child nodes, raising the prompt node's priority to `min(priority + 1, int64_max)`. Under memory pressure, the cache can evict long single-use output leaves while retaining the reusable prompt.

#### 4. Concurrent Duplicate-Slot Cleanup and Final Release

Two concurrent requests in one batch can compute the same uncached suffix. The second committer's `insert` then returns `result.prefix_len > req.kv.cache_protected_len`. `_insert_cache` immediately calls `token_to_kv_pool_allocator.free_segment(kv_indices[cache_protected_len : result.prefix_len], ...)` to free duplicate physical slots and prevent leaks. Next, it calls `match_prefix` and `path_device_indices` to copy the tree's shared indices into `req_to_token_pool`. It advances `cache_protected_len` and transfers the path lock to `new_last_node`.

When the request finishes, `release_kv_cache` frees any trailing sub-page tokens not inserted into the tree (when `page_size > 1`). It then calls `unlock(req.lock)` to release the entire path lock.

> [!WARNING] Trailing Partial-Page Semantics When `page_size > 1`
> When `page_size > 1` (such as 16- or 64-token pages for FlashInfer or FA3), `checkpoint` hands only the page-aligned prefix to the radix tree and records the watermark via `req.kv.protect_prefix(len(new_indices))`. Trailing tokens short of a full page stay owned by the request row until a later checkpoint fills a page or `release_kv_cache` frees them. This boundary prevents two requests from tearing a shared physical page.

### 4.2 Multi-Request Edge-Splitting Walkthrough and Workload Patterns

Trace three sequential requests under `page_size = 1`: `A = [1, 2, 3, 4]`, `B = [1, 2, 5, 6]`, and `C = [1, 2, 3, 7]`. When request C arrives, request B has already split `[1, 2, 3, 4]` into `[1, 2] → [3, 4]`. Request C therefore splits the child node `[3, 4]`:

| Step | Request & Phase | Hit & Tree Mutation | Resulting Path Structure (omitting `root_node`) |
| :--- | :--- | :--- | :--- |
| 1 | Request A `[1, 2, 3, 4]` commits | `match_prefix` hits `0`, `insert` creates single node `[1, 2, 3, 4]` | `[1, 2, 3, 4]` |
| 2 | Request B `[1, 2, 5, 6]` matches on admission | Enters via `child_key=1`, `match` returns `2 < 4`, `_split_node(2)` splits into parent `[1, 2]` and child `[3, 4]`, then `lock([1, 2])` | `[1, 2] → [3, 4]` |
| 3 | Request B commits and unlocks | `insert` attaches new leaf `[5, 6]` under `[1, 2]`, then `unlock` | `[1, 2] → { [3, 4], [5, 6] }` |
| 4 | Request C `[1, 2, 3, 7]` matches on admission | Fully matches `[1, 2]`, enters `[3, 4]` via `child_key=3`, `_split_node(1)` splits `[3, 4]` into `[3]` and `[4]`, locks `[1, 2] → [3]` | `[1, 2] → { [3] → [4], [5, 6] }` |
| 5 | Request C commits and unlocks | `insert` attaches new leaf `[7]` under `[3]`, then `unlock` | `[1, 2] → { [3] → { [4], [7] }, [5, 6] }` |

Across the mixed serving workloads in the SGLang paper, the radix tree adapts automatically without application-defined cache keys:

| Workload Pattern | Dynamic Tree Evolution | Reused KV Prefix | Typical Eviction Behavior |
| :--- | :--- | :--- | :--- |
| **Multi-turn chat continuation** | New follow-up matches the entire prior conversation node and appends the reply as a new leaf | System prompt + all prior turns | Idle sessions are reclaimed from their terminal turn leaves upward |
| **Multi-session shared system prompt** | New session diverges from older sessions at the end of the system prompt, triggering the first `_split_node` | Common system prompt | Sessions share the upper trunk while lower branches compete independently for cache space |
| **Batched few-shot queries** | First query creates an independent child edge off root (never splitting root), sibling queries share the examples and split into question leaves | Shared few-shot examples | After the batch finishes, older chat branches with lower priority or timestamps cascade out |
| **Self-consistency / tree sampling** | Parallel reasoning samples for the same question branch into multiple answer leaves right after the prompt | Shared examples + question | With `split_prompt=True`, cold output leaves evict first while the shared question trunk stays pinned |

## 5. Minimal Runnable Reference Aligned With Upstream Core Semantics

The `radix_cache_minimal.py` implementation below distills core data structures, page alignment, `RadixKey` galloping search, incremental `evictable_leaves`, and `TreeLock` semantics from upstream `sgl-project/sglang` (`35aa932`) `radix_cache.py` and `evict_policy.py`. It strips out distributed events and multi-tier pools so you can run it directly on CPU PyTorch tensors to verify every invariant:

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
    """Prefix key aligned with upstream radix_cache.py: compact array storage, namespace isolation, and page alignment."""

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
        """Locate the first divergence via galloping + binary search, floored to page_size."""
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
    """Minimal runnable implementation distilled from upstream radix_cache.py (supporting page_size and pluggable eviction policies)."""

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

## 6. SGLang Architecture Evolution, Design Comparison, and Performance Bounds

### 6.1 From Single-Pool `RadixCache` to `UnifiedRadixCache` + Rust `TreeCore`

In `sgl-project/sglang` (`35aa932`), `mem_cache/registry.py` and `mem_cache/README.md` replace the separate HiCache, SWA, and Mamba prefix trees with **`UnifiedRadixCache`** (`unified_radix_cache.py` and `unified_cache/`). It is now the default implementation in `default_radix_cache_factory`. Only pure sliding-window models without full-attention layers still use the lighter `PureSWARadixCache`. Four design changes define this architecture.

#### Separation of Decision and Execution ("Tree decides, Cache executes")

The outer `UnifiedRadixCache` acts as an executor for device pools, host pools, and external storage I/O. The inner `UnifiedTreeCore` operates only on logical keys and component metadata. It emits deferred action queues (`CacheAction` and `ComponentAction`) for allocation, freeing, copying, and backup, which the outer layer executes.

#### Componentized State Tree (`TreeComponent`)

One `UnifiedTreeNode` holds heterogeneous attention and recurrent state via `node.component_data[slot_id]`. `FullComponent` stores full-attention KV, `SWAComponent` stores sliding-window KV across multiple window sub-pools, and `MambaComponent` stores SSM/Mamba recurrent state checkpoints.

Prefix matching advances only when every component validator approves the match. During eviction, `evictable_device_leaves` and `evictable_host_leaves` drive the Full component. Auxiliary SWA and Mamba components maintain intrusive $\mathcal{O}(1)$ doubly linked `UnifiedLRUList` chains across tree nodes and support priority-triggered cascading eviction across components.

#### Default Native Rust `TreeCore`

`unified_cache/tree_core_registry.py` sets `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND` to `"rust"` by default. On supported Linux and PyTorch builds, SGLang loads `rust/sglang-radix-tree` to lower host CPU overhead during high-concurrency, long-context tree traversals. When `--enable-session-radix-cache`, custom components, or non-Linux platforms are active, it falls back automatically to Python `UnifiedTreeCore`.

#### Layered Storage and Scheduler Integration

`mem_cache/` organizes cache storage into three layers. L1 holds device pools (`pool/`), and L2 holds host memory pools (`pool_host/`) with HiCache async D2H backup and H2D reload. L3 connects external storage backends (`storage/`), including filesystem, NIXL, HF3FS, Mooncake, LMCache, and FlexKV.

`BasePrefixCache` also includes `dfs_weight_order`, which orders subtrees by pending request weight for the LPM scheduler. Passing `--enable-unified-memory` packs full KV, SWA KV, and recurrent states of hybrid models into one unified byte arena (`kv/`).

### 6.2 Upstream SGLang vs. `mini-sglang` vs. vLLM Automatic Prefix Caching (APC)

| Dimension | Upstream SGLang (`35aa932`: `UnifiedRadixCache` / `RadixCache`) | Minimal Reference (`mini-sglang`) | vLLM Automatic Prefix Caching (APC) |
| :--- | :--- | :--- | :--- |
| **Core data structure** | Default `UnifiedRadixCache` + `TreeCore` (Rust backend by default, single-pool baseline `RadixCache` / `TreeNode`) | `RadixTreeNode` + `RadixCacheManager` | Global block hash table (`BlockHash → Block`) |
| **Locking & commit API** | `lock(node) -> TreeLock` / `unlock(lock)` (`inc_lock_ref`/`dec_lock_ref` + receipt), unified `checkpoint(req, up_to)` with prompt-boundary splitting | `RadixCacheHandle` + `lock_handle(handle, unlock)`, `insert_prefix` | Block-level reference counting with active requests pinning block pointers |
| **Granularity & alignment** | Supports `page_size = 1` and `page_size > 1`, keys and split points floor to `page_size`, trailing partial pages stay on the request row | Typically `page_size = 1` (token-level splitting) | Fixed `block_size` (e.g., 16/32/64), caching only **completely filled** blocks |
| **Key matching & isolation** | `RadixKey` (`array('q')` + galloping/binary search or native Rust core) with built-in `extra_key`, `cache_salt`, `media_identity`, and `is_bigram` | CPU C++ `fast_compare_key` (`std::mismatch` + TVM-FFI) | Chained hash `hash(parent_hash, block_tokens, extra_meta)` capturing full prefix and isolation metadata |
| **Eviction & tiered storage** | Incremental `evictable_leaves` + 9 pluggable `EvictionStrategy` classes + joint Full/SWA/Mamba components + L1/L2/L3 HiCache + `dfs_weight_order` | Min-heap LRU (typically full-tree leaf scan), single-pool teaching architecture | Block-level LRU eviction integrated with PagedAttention's block manager, $\mathcal{O}(L / B)$ lookup |

### 6.3 Memory and TTFT Gain Boundaries

Consider a request with input length $L$, matched prefix length $L_{\text{hit}}$, and uncached suffix $L_{\text{miss}} = L - L_{\text{hit}}$.

#### TTFT and Prefill Compute Savings

Linear projections (QKV, output, and FFN) run only on the $L_{\text{miss}}$ uncached tokens, cutting compute by $\frac{L_{\text{miss}}}{L}$. Attention computes queries for those $L_{\text{miss}}$ tokens against all $L$ keys and values, lowering complexity from $\mathcal{O}(L^2)$ to $\mathcal{O}(L_{\text{miss}} \cdot L)$. Savings peak when requests frequently share long prefixes (long system prompts, shared RAG documents, multi-turn agent tool loops, and grouped sampling). Isolated short queries with no shared prefix see near-zero hit rates.

#### Page Truncation and Memory-Saturation Bounds

When `page_size > 1` (page size $P$), a divergence inside a page cannot share that partial page. The cache forfeits at most $P - 1$ tokens of reuse to gain paged-attention memory efficiency.

RadixAttention removes duplicate copies of shared prefixes across concurrent requests. It does not reduce model weight memory or the memory floor of a single longest sequence. Under high concurrency, `protected_size_` approaches total KV pool capacity and `evictable_size_` shrinks near zero. Historical cache entries then thrash rapidly and hit rates drop, though L2 and L3 HiCache tiers can expand effective cache capacity.

#### Weight Versioning and Consistency Bounds

KV Cache reuse requires identical model weights, positional encodings, quantization settings, and adapters. During RL rollouts, such as sampling $G$ trajectories per prompt in [GRPO Algorithm Mechanics and Implementation](/post/grpo-algorithm-mechanics), grouped samples under one policy version can share the prompt KV Cache. Once policy weights update, the engine must flush stale entries or isolate them by version rather than reuse them across updates.

## References

1. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. **[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)**. NeurIPS 2024 / arXiv:2312.07104, 2024. — Introduces RadixAttention, dynamic radix tree splitting, LRU leaf eviction, and cache-aware scheduling for prefix reuse.
2. SGLang Team. **[sgl-project/sglang — `mem_cache/` Source (`35aa932`)](https://github.com/sgl-project/sglang/tree/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache)**. GitHub Repository, verified 2026-12-09. — Upstream baseline verified in this article, covering [`radix_cache.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/radix_cache.py), [`base_prefix_cache.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/base_prefix_cache.py), [`evict_policy.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/evict_policy.py), [`registry.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/registry.py), and [`unified_radix_cache.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/unified_radix_cache.py).
3. SGLang Team. **[sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang)**. GitHub Repository. — Compact educational reference (`RadixTreeNode`, `RadixCacheManager`, `lock_handle`, and C++ `std::mismatch` / TVM-FFI `fast_compare_key`), used to contrast the minimal core abstractions.
4. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**. SOSP 2023 / arXiv:2309.06180, 2023. — Introduces paged KV Cache memory pools, establishing the non-contiguous physical block indexing abstraction used across modern serving engines.
5. vLLM Team. **[vllm-project/vllm](https://github.com/vllm-project/vllm)**. GitHub Repository. — vLLM serving engine source and documentation, including fixed-block chained-hash Automatic Prefix Caching (APC) contrasted against the radix tree design.
