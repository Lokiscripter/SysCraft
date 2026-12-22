---
title: "SGLang RadixAttention and Radix KV Cache Mechanics"
subtitle: "Dissecting RadixKey, paged radix tree edge splitting, reference-counted path locks, pluggable eviction policies, and the UnifiedRadixCache architecture from upstream source"
keywords: ["RadixAttention", "KV Cache", "SGLang", "Prefix Caching"]
summary: "RadixAttention reuses KV Cache across requests through a radix tree, eliminating redundant prefill in multi-turn conversations and batched sampling. Grounded in upstream sgl-project/sglang (35aa932), this article examines RadixKey namespaces, paged matching and edge splitting, TreeLock reference counting, pluggable eviction policies, and the evolution to UnifiedRadixCache with a native Rust TreeCore."
sourceUpdated: "2026-12-09"
---

In online LLM serving, multi-turn conversations, shared system prompts, few-shot templates, self-consistency sampling, and same-group RL rollouts all share substantial token prefixes. If an inference engine frees a request's KV Cache the moment generation finishes, every subsequent request carrying the same prefix must repeat prefill—wasting compute and inflating time-to-first-token (TTFT).

SGLang's **RadixAttention** retains and indexes computed KV Cache entries in a **radix tree**: when a request completes, its physical KV slot indices stay indexed in the tree; when a new request arrives, the scheduler traverses the tree to locate the longest matching prefix and reuses those KV slots directly; when GPU memory runs low, the cache manager reclaims unreferenced leaf nodes according to an eviction policy.

This article traces upstream [`sgl-project/sglang`](https://github.com/sgl-project/sglang) at commit `35aa932` (2026-12-09). We start with the compact single-pool implementation in `radix_cache.py` (`RadixKey` / `TreeNode` / `RadixCache`) to dissect prefix matching, page alignment, reference-counted path locking, and pluggable eviction policies, then cover the current production default **`UnifiedRadixCache` + Rust `TreeCore`** architecture and compare it against the minimal reference `mini-sglang` and vLLM's block-hashed prefix cache.

## 1. Core Data Structures: `RadixKey`, `TreeNode`, and Capacity Invariants

### 1.1 Radix Tree Compression and `RadixKey` Namespace Isolation

Building a standard trie at single-token granularity turns a 4,096-token system prompt into 4,096 separate node objects, creating heavy pointer-chasing and metadata overhead. A radix tree (compressed prefix tree) collapses each non-branching token run onto a single edge (a single node), so tree depth scales only with the **number of branch points** rather than sequence length.

![Dynamic walkthrough of radix tree structure, on-the-fly edge splitting, and subsequent prefix cache hits](./assets/radix-tree-dynamic-walkthrough.gif)

In upstream `sglang/srt/mem_cache/radix_cache.py`, node keys are no longer plain Python lists or GPU tensors, but a lightweight `__slots__`-backed **`RadixKey`** object:

- **Compact storage and zero-copy views**: `token_ids` is stored in CPU memory as a contiguous Python `array('q')` of signed 64-bit integers, paired with an optional `limit` bound to represent prefix truncations without repeatedly copying slices. For EAGLE speculative decoding, `maybe_to_bigram_view(is_eagle)` flips an `is_bigram` flag in $\mathcal{O}(1)$ time to interpret consecutive tokens as `(t[i], t[i+1])` bigrams without materializing tuple lists.
- **Multi-dimensional namespace isolation**: `RadixKey` also carries `extra_key` (such as a LoRA/adapter ID), `cache_salt` (engine- or tenant-level isolation salt), and `media_identity` (multimodal image/video boundary identity). When generating child dictionary keys, `child_key(page_size)` folds the leading `page_size` logical units together with `media_identity`, `extra_key`, and `cache_salt` into a single hashable key. Even if two requests have identical leading text tokens, differing LoRA adapters, cache salts, or media identities route them into disjoint branches so KV Cache is never cross-shared by mistake.
- **Host-side prefix comparison**: `RadixKey.match_at()` uses **galloping (exponential) search followed by binary search**, comparing C-level `array` slices with exponentially doubling strides to bracket the first divergence window and then converging via binary search—avoiding Python per-token loops over long shared prefixes. Note an important architectural boundary: both tree topology and `RadixKey` live in CPU memory, and all prefix matching runs on the host (`UnifiedRadixCache` further pushes this down into the native Rust extension `sglang-radix-tree`, while `mini-sglang` uses a C++ `std::mismatch` CPU extension `fast_compare_key` via TVM-FFI—neither runs as a CUDA kernel).

### 1.2 `TreeNode` Fields and `RadixCache` Capacity Invariants

A `TreeNode` in upstream `radix_cache.py` stores only host-side tree structure and device slot indices, never duplicating GPU KV tensors themselves:

- **Tree links and payload**: `children` (`defaultdict(TreeNode)` keyed by `RadixKey.child_key(page_size)`), `parent`, `key: RadixKey`, and `value: Optional[torch.Tensor]` (a 1D tensor of physical slot indices in the device KV pool).
- **Locking and policy metadata**: `lock_ref` (in-flight request pin count), `last_access_time` (`time.monotonic()` in seconds), `creation_time`, `hit_count` (used by LFU / SLRU), `priority` (used by `PriorityStrategy`), and `id` (monotonically increasing node ID).
- **Hashing and event fields**: `hash_value` and `event_hash_value`, lazily computed per page for HiCache external storage addressing and KV residency event reporting (`KVCacheEventRecorder`).

At runtime, `RadixCache` maintains two core invariants plus an incremental leaf set:

1. **Sentinel root**: `reset()` pins `root_node.lock_ref = 1`, sets `priority = -sys.maxsize`, and assigns an empty `RadixKey`. Lock and unlock traversals stop at `node != self.root_node`, ensuring the root can never be evicted or underflowed.
2. **Capacity conservation**: every non-root node belongs to either `evictable_size_` (`lock_ref == 0`) or `protected_size_` (`lock_ref >= 1`), maintaining:

$$
S_{\text{evictable}} + S_{\text{protected}} = \sum_{v \in \mathcal{T} \setminus \{\text{root}\}} |v.\text{key}|
$$

3. **Incremental evictable leaf set (`evictable_leaves`)**: whenever a node is inserted, locked, unlocked, or deleted, `_update_leaf_status(node)` immediately updates the set of nodes that are non-evicted, have no live children, and have `lock_ref == 0`—eliminating full-tree DFS scans on every eviction.

## 2. Paged Prefix Matching, Dynamic Edge Splitting, and Prefix Insertion

When a new request arrives, the cache manager page-aligns its key, walks the tree for the longest common prefix, invokes `_split_node` in place if divergence falls mid-edge, and later inserts the newly computed suffix back into the tree at checkpoints or completion.

![Diagram of SGLang RadixCache paged prefix matching, dynamic edge splitting, and new branch insertion](./assets/radix-tree-prefix-split.svg)

### 2.1 Page Alignment and Longest Prefix Matching (`match_prefix` / `_match_prefix_helper`)

`match_prefix(MatchPrefixParams(key=...))` proceeds in three steps:

1. **View selection and page alignment**: selects bigram mode if `self.is_eagle` is active, then calls `key = key.page_aligned(self.page_size)` to floor the input length to a multiple of `page_size` (unchanged when `page_size == 1`; truncated to $\lfloor |k| / P \rfloor \cdot P$ when `page_size > 1`). If the aligned length is `0` or caching is disabled, it returns the pre-allocated `_empty_match_result`.
2. **Edge-by-edge matching and on-demand splitting**: `_match_prefix_helper` computes `child_key = key.child_key(self.page_size)`. If present in `node.children`, it descends to `child` and calls `child.key.match(key, page_size=self.page_size)` to obtain the page-aligned match length `prefix_len`.
   - If `prefix_len < len(child.key)`, it calls `self._split_node(child.key, child, prefix_len)` to expose the exact divergence boundary, records the upper split node's `value`, and terminates traversal.
   - If the entire edge matches, it advances with the remaining suffix `key[prefix_len:]`.
3. **Lightweight `MatchResult`**: `match_prefix` returns `MatchResult(device_prefix_len, last_device_node, last_host_node, best_match_node, ...)` **without eagerly concatenating physical index tensors along the path**. After locking `last_device_node`, the caller lazily materializes the full index vector via `path_device_indices(node)` or `prefix_device_indices(req)` by walking upward, calling `reverse()`, and running `torch.cat`.

### 2.2 Index Cloning and Pointer Updates During Edge Splitting (`_split_node`)

Suppose an existing node `N1` holds `key = [1, 2, 3, 4]` and `value = [p0, p1, p2, p3]` (`page_size = 1`), and an incoming request `[1, 2, 5, 6]` diverges at `split_len = 2`. Upstream `_split_node(key, child, split_len)` executes four updates:

1. **Create the shared-prefix parent `new_node`**: inherits `child.priority`, `child.hit_count`, `child.lock_ref`, and `child.parent`; sets `new_node.key = child.key[:split_len]`; and wires `new_node.children = {key[split_len:].child_key(page_size): child}`.
2. **Shrink `child` into the suffix child**: sets `child.parent = new_node` and `child.key = child.key[split_len:]`, and rebinds the old parent's routing table `new_node.parent.children[key.child_key(page_size)] = new_node`. Any subtree previously attached under `child` moves intact beneath `new_node → child` in $\mathcal{O}(1)$ time.
3. **Clone index tensors and split page hashes**: executes `new_node.value = child.value[:split_len].clone()` and `child.value = child.value[split_len:].clone()`, and calls `split_node_hash_value` to split any computed `hash_value` / `event_hash_value`. To be precise: **what remains zero-copy are the KV tensors stored in the GPU KV Pool**; cloning the tiny 1D slot-index tensors prevents slice views from pinning the backing storage of older larger tensors and blocking Python/PyTorch garbage collection.
4. **Preserve capacity invariants and timestamps**: because `new_node.lock_ref == child.lock_ref` and the two segment lengths sum to the original length, splitting leaves `evictable_size_` and `protected_size_` unchanged. Moreover, `_match_prefix_helper` updates `child.last_access_time = access_time` before checking for a partial match and `TreeNode()` stamps the current monotonic time on construction, so in single-pool `radix_cache.py` both halves of a split get refreshed access timestamps.

### 2.3 Prefix Insertion (`insert` / `_insert_helper`) and Metadata Propagation

`insert(InsertParams(key, value, priority, inserted_len))` first applies bigram conversion and `page_size` alignment to `key`, slices `value` to `len(key)`, and traverses downward in `_insert_helper`:

- **Priority and hit-count propagation**: along the matched path, `node.priority = max(node.priority, priority)` lets higher-priority requests shield shared ancestors. `_inc_hit_count(node)` fires only once the cumulative prefix length surpasses `inserted_len` (regions this request has not yet committed), preventing repeated checkpoints of the same request from double-counting `hit_count` and skewing LFU/SLRU statistics.
- **Attaching a new leaf and recording events**: if an unmatched suffix remains in `key`, a new `TreeNode` is allocated with `value.clone()`, mounted at `node.children[child_key]`, accounted for with `evictable_size_ += len(key)`, registered via `_update_leaf_status` on both parent and child, and emitted to `kv_events.record_store(new_node)`. The returned `InsertResult(prefix_len, last_device_node)` reports `prefix_len`, the length already present in the tree prior to insertion.

## 3. Reference-Counted Path Locks and Pluggable Leaf Eviction Policies

A prefix cache must enforce two invariants simultaneously: KV slots referenced by in-flight requests must never be overwritten, while idle historical prefixes must be reclaimed promptly under memory pressure. SGLang coordinates both via upward-propagated path locks and an incremental leaf heap driven by pluggable eviction strategies.

![Flow diagram of SGLang RadixCache reference-counted path locking and policy-driven cascading leaf eviction](./assets/radix-lock-lru-eviction.svg)

### 3.1 Path Locks (`inc_lock_ref` / `dec_lock_ref`) and `TreeLock` Receipts

An in-flight request depends on every KV index along the path from `root_node` down to `last_device_node`. The scheduler manages path lifetimes through `BasePrefixCache.lock(node) -> TreeLock` and `unlock(lock)`, backed by `inc_lock_ref` and `dec_lock_ref`:

- **Locking (`inc_lock_ref`)**: walks upward from `node` via `parent` until `root_node`, incrementing `lock_ref += 1` on each node. When a node transitions from `0` to `1`, its `len(node.key)` tokens move from `evictable_size_` to `protected_size_`, and `_update_leaf_status(node)` removes it from `evictable_leaves`.
- **Unlocking (`dec_lock_ref`)**: walks the same path, decrementing `lock_ref -= 1`. When `lock_ref` drops from `1` back to `0`, its length moves back to `evictable_size_`, and if the node has no live children it re-enters `evictable_leaves`.
- **Receipt encapsulation (`TreeLock`)**: `lock(node)` returns `TreeLock(node, inc_lock_ref(node).to_dec_params())`. In single-pool `RadixCache` this receipt is minimal; in multi-component `UnifiedRadixCache`, the receipt records exact per-component lock boundary UUIDs and skip lists across Full, SWA, and Mamba state so unlocking replays the exact locked span without double-unlocks or leaks.

Note that `lock_ref` is a **logical eviction pin count** inside a single-threaded event-loop scheduler, not an OS mutex for multithreaded contention.

### 3.2 Incremental Leaf Set (`evictable_leaves`) and Pluggable `EvictionStrategy`

Because internal nodes hold shared prefixes required by all descendants, eviction can only prune leaves with no live children and `lock_ref == 0`, shrinking the tree bottom-up. Rather than running a full-tree DFS on every eviction, upstream `radix_cache.py` builds its heap directly from the incrementally maintained `self.evictable_leaves`:

1. **Build a policy min-heap**: compute `self.eviction_strategy.get_priority(node)` for each leaf in `evictable_leaves` and heapify `(priority_key, node)` tuples (ties in policy priority are broken by `TreeNode.__lt__`, which compares `last_access_time`).
2. **Pop top eviction candidate and free physical segments**: while `num_evicted < num_tokens` and the heap is non-empty, pop `x`, call `self.token_to_kv_pool_allocator.free_segment(x.value, start_pos=0)` to return its physical KV slots, add `len(x.value)` to `num_evicted`, remove `x` via `_delete_leaf(x)` (detaching from its parent, decrementing `evictable_size_`, and updating `evictable_leaves`), and report `kv_events.record_remove(x)`.
3. **Cascading parent promotion**: after deleting `x`, if `len(x.parent.children) == 0 and x.parent.lock_ref == 0`, compute `x.parent`'s eviction priority and `heappush` it into the heap. Cascading stops naturally at any protected ancestor (`lock_ref >= 1`) or at the sentinel `root_node` (`lock_ref == 1`).

Upstream `evict_policy.py` and `utils.py` abstract eviction ranking behind a unified `EvictionStrategy` interface, shipping 9 built-in strategy classes (10 CLI policy names):

| Policy Name (`--radix-eviction-policy`) | Strategy Class | Heap Sort Key (smaller evicted first) | Target Workload & Notes |
| :--- | :--- | :--- | :--- |
| `lru` (default) | `LRUStrategy` | `last_access_time` | General-purpose default; evicts least recently accessed leaves |
| `lfu` | `LFUStrategy` | `(hit_count, last_access_time)` | Protects hot system prompts and few-shot prefixes from one-off long-tail scans |
| `slru` | `SLRUStrategy` | `(1 if hit_count >= threshold else 0, last_access_time)` | Segmented LRU: evicts probationary low-hit leaves first to preserve hot prefixes |
| `priority` | `PriorityStrategy` | `(priority, last_access_time)` | Combines request priority with prompt-boundary boosts for high-priority tenants/prompts |
| `fifo` / `mru` / `filo` | `FIFO` / `MRU` / `FILO` | `creation_time` / `-last_access_time` / `-creation_time` | Specialized queue behavior or ablation benchmarks |
| `tlru` | `TLRUStrategy` | `(-1 if tel_safe else 0, last_access_time)` | `UnifiedRadixCache` only; prunes conversation tails safe under TTFT budgets first |
| `state_cost` / `joint_lru` | `StateCostStrategy` / Joint LRU | Accounts for Mamba checkpoint prefill rebuild cost or independent multi-component ordering | Hybrid SSM/Mamba and multi-component joint eviction |

Because eviction pops whole nodes at a time, the actual freed count `num_tokens_evicted` can slightly exceed the requested `num_tokens` (node-level over-eviction); surplus slots simply return to the free pool for upcoming allocations.

## 4. Request Lifecycle: From `match_prefix` to `checkpoint` and Workload Patterns

### 4.1 Unified `checkpoint` Flow and Preventing Duplicate-Slot Leaks Under Concurrency

Earlier SGLang releases separated `cache_unfinished_req` (mid-stream chunked prefill commits) from `cache_finished_req` (completion commits). Current upstream consolidates both into **`checkpoint(req, up_to=...)`** and `_insert_cache(...)` (paired with final cleanup in `release_kv_cache`), yielding a unified request lifecycle:

1. **Admission match (`match_prefix`)**: upon scheduling, construct `RadixKey.from_req(...)` and call `match_prefix` to obtain `device_prefix_len` and `last_device_node`.
2. **Immediate path lock (`lock`)**: before allocating any new KV slots or triggering `evict`, immediately acquire `req.lock = cache.lock(last_device_node)`. Reversing this order would risk evicting the cold prefix that this request just matched.
3. **On-demand eviction and allocation (`evict_for_alloc`)**: request physical slots for the uncached suffix $L_{\text{miss}} = | \text{prompt} | - \text{prefix\_len}$ plus decoding headroom; if free capacity is insufficient, call `evict`, then run prefill over only the uncached suffix followed by autoregressive decode.
4. **Checkpoint commit and proactive prompt-boundary split (`checkpoint`)**: at mid-flight checkpoints or completion, call `checkpoint(req, up_to=...)`:
   - `_insert_cache` inserts the page-aligned prefix `[0, up_to)` into the tree.
   - When `split_prompt=True` and generated output extends past `origin_input_ids`, the manager executes an extra prefix insertion right at the prompt boundary, **proactively splitting the prompt and generated output into parent and child nodes** and boosting the prompt node's priority to `min(priority + 1, int64_max)`. Under memory pressure, long single-use output leaves can then be evicted while the reusable prompt remains cached.
5. **Immediate deduplication of concurrent duplicate slots**: if two requests in the same batch independently compute the same uncached suffix, the second committer's `insert` returns a larger `result.prefix_len > req.kv.cache_protected_len`. `_insert_cache` immediately calls `token_to_kv_pool_allocator.free_segment(kv_indices[cache_protected_len : result.prefix_len], ...)` to free the duplicate physical slots and prevent leaks, then re-runs `match_prefix` + `path_device_indices` to write the tree's canonical shared indices back into `req_to_token_pool`, advances `cache_protected_len`, and transfers the path lock cleanly to `new_last_node`.
6. **Final release (`release_kv_cache`)**: when the request terminates, free any trailing sub-page tokens that were never inserted into the tree (when `page_size > 1`), then call `unlock(req.lock)` to release the entire path lock.

> [!WARNING] Trailing Partial-Page Semantics When `page_size > 1`
> With `page_size > 1` (for example, 16- or 64-token pages for FlashInfer or FA3), `checkpoint` hands only the page-aligned prefix to the radix tree and records the watermark via `req.kv.protect_prefix(len(new_indices))`. Any trailing tokens short of a full page stay owned by the request row until a subsequent checkpoint completes a full page or `release_kv_cache` frees them—preventing two requests from tearing a shared physical page.

### 4.2 Multi-Request Edge-Splitting Walkthrough and Typical Workload Patterns

Tracing three sequential requests under `page_size = 1`—`A = [1, 2, 3, 4]`, `B = [1, 2, 5, 6]`, and `C = [1, 2, 3, 7]`—notice that by the time request C arrives, request B has already split `[1, 2, 3, 4]` into `[1, 2] → [3, 4]`, so request C splits the child node `[3, 4]`:

| Step | Request & Phase | Hit & Tree Mutation | Resulting Path Structure (omitting `root_node`) |
| :--- | :--- | :--- | :--- |
| 1 | Request A `[1, 2, 3, 4]` commits | `match_prefix` hits `0`; `insert` creates single node `[1, 2, 3, 4]` | `[1, 2, 3, 4]` |
| 2 | Request B `[1, 2, 5, 6]` matches on admission | Enters via `child_key=1`, `match` returns `2 < 4`, `_split_node(2)` splits into parent `[1, 2]` and child `[3, 4]`, then `lock([1, 2])` | `[1, 2] → [3, 4]` |
| 3 | Request B commits and unlocks | `insert` attaches new leaf `[5, 6]` under `[1, 2]`, then `unlock` | `[1, 2] → { [3, 4], [5, 6] }` |
| 4 | Request C `[1, 2, 3, 7]` matches on admission | Fully matches `[1, 2]`, enters `[3, 4]` via `child_key=3`, `_split_node(1)` splits `[3, 4]` into `[3]` and `[4]`, locks `[1, 2] → [3]` | `[1, 2] → { [3] → [4], [5, 6] }` |
| 5 | Request C commits and unlocks | `insert` attaches new leaf `[7]` under `[3]`, then `unlock` | `[1, 2] → { [3] → { [4], [7] }, [5, 6] }` |

Across the mixed serving workloads evaluated in the SGLang paper, the radix tree adapts automatically without application-defined cache keys:

| Workload Pattern | Dynamic Tree Evolution | Reused KV Prefix | Typical Eviction Behavior |
| :--- | :--- | :--- | :--- |
| **Multi-turn chat continuation** | New follow-up matches the entire prior conversation node; the reply appends as a new leaf | System prompt + all prior turns | Idle sessions are reclaimed from their terminal turn leaves upward |
| **Multi-session shared system prompt** | New session diverges from older sessions at the end of the system prompt, triggering the first `_split_node` | Common system prompt | Sessions share the upper trunk while lower branches compete independently for cache space |
| **Batched few-shot queries** | First query creates an independent child edge off root (never splitting root); sibling queries share the examples and split into individual question leaves | Shared few-shot examples | After the batch finishes, older chat branches with lower priority/timestamps cascade out |
| **Self-consistency / tree sampling** | Parallel reasoning samples for the same question branch into multiple answer leaves right after the prompt | Shared examples + question | With `split_prompt=True`, cold output leaves evict first while the shared question trunk stays pinned |

## 5. Minimal Runnable Reference Aligned with Upstream Core Semantics

The `radix_cache_minimal.py` implementation below distills the core data structures, page alignment, `RadixKey` galloping search, incremental `evictable_leaves`, and `TreeLock` semantics from upstream `sgl-project/sglang` (`35aa932`) `radix_cache.py` and `evict_policy.py`. With distributed events and multi-tier pools stripped out, it runs directly on CPU PyTorch tensors to inspect and verify all core invariants:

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

## 6. Recent SGLang Architecture Evolution, Design Comparison, and Performance Bounds

### 6.1 From Single-Pool `RadixCache` to `UnifiedRadixCache` + Rust `TreeCore`

Checking `mem_cache/registry.py` and `mem_cache/README.md` in `sgl-project/sglang` (`35aa932`), the separate model-specific prefix caches that previously forked across HiCache, SWA, and Mamba have converged into **`UnifiedRadixCache`** (`unified_radix_cache.py` + `unified_cache/`), now the default production factory in `default_radix_cache_factory` (only pure sliding-window models without any full-attention layers still use the lightweight `PureSWARadixCache`). Four design shifts define this evolution:

1. **"Tree decides, Cache executes" separation**: the outer `UnifiedRadixCache` acts as an executor managing device pools, host pools, and external storage I/O; the inner `UnifiedTreeCore` touches only logical keys and component metadata, emitting deferred action queues (`CacheAction` / `ComponentAction`) for allocation, freeing, copying, and backup that the outer layer consumes.
2. **Componentized multi-state tree (`TreeComponent`)**: a single `UnifiedTreeNode` holds heterogeneous attention/state payloads via `node.component_data[slot_id]`—`FullComponent` (full-attention KV), `SWAComponent` (sliding-window KV supporting multiple window sub-pools), and `MambaComponent` (SSM/Mamba recurrent state checkpoints). Prefix matching advances only when every component validator agrees; during eviction, the Full component is driven by `evictable_device_leaves` / `evictable_host_leaves`, while auxiliary SWA and Mamba components maintain intrusive $\mathcal{O}(1)$ doubly linked `UnifiedLRUList` chains across tree nodes and support priority-triggered cross-component cascading eviction.
3. **Native Rust `TreeCore` enabled by default**: `unified_cache/tree_core_registry.py` defaults `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND` to `"rust"`, loading the `rust/sglang-radix-tree` extension on supported Linux/PyTorch builds to cut host-side CPU overhead during high-concurrency, long-context tree traversals; it falls back automatically to Python `UnifiedTreeCore` when `--enable-session-radix-cache`, custom components, or non-Linux platforms are used.
4. **Three-tier storage hierarchy and scheduler integration**: `mem_cache/` cleanly layers L1 device pools (`pool/`) → L2 host memory pools (`pool_host/`, HiCache async D2H/H2D backup and reload) → L3 external storage backends (`storage/`, supporting filesystem, NIXL, HF3FS, Mooncake, LMCache, and FlexKV). Meanwhile `BasePrefixCache` provides `dfs_weight_order` (DFS ordering weighted by pending subtree requests for the LPM scheduler), and `--enable-unified-memory` packs full KV, SWA KV, and recurrent states of hybrid models into a unified byte arena (`kv/`).

### 6.2 Upstream SGLang vs. `mini-sglang` vs. vLLM Automatic Prefix Caching (APC)

| Dimension | Upstream SGLang (`35aa932`: `UnifiedRadixCache` / `RadixCache`) | Minimal Reference (`mini-sglang`) | vLLM Automatic Prefix Caching (APC) |
| :--- | :--- | :--- | :--- |
| **Core data structure** | Production default `UnifiedRadixCache` + `TreeCore` (Rust backend by default; single-pool baseline `RadixCache` / `TreeNode`) | `RadixTreeNode` + `RadixCacheManager` | Global block hash table (`BlockHash → Block`) |
| **Locking & commit API** | `lock(node) -> TreeLock` / `unlock(lock)` (`inc_lock_ref`/`dec_lock_ref` + receipt); unified `checkpoint(req, up_to)` with prompt-boundary splitting | `RadixCacheHandle` + `lock_handle(handle, unlock)`; `insert_prefix` | Block-level reference counting with active requests pinning block pointers |
| **Granularity & alignment** | Supports `page_size = 1` and `page_size > 1`; keys and split points floor to `page_size`, trailing partial pages stay on the request row | Typically `page_size = 1` (token-level splitting) | Fixed `block_size` (e.g., 16/32/64); caches only **completely filled** blocks |
| **Key matching & isolation** | `RadixKey` (`array('q')` + galloping/binary search or native Rust core) with built-in `extra_key`, `cache_salt`, `media_identity`, and `is_bigram` | CPU C++ `fast_compare_key` (`std::mismatch` + TVM-FFI) | Chained hash `hash(parent_hash, block_tokens, extra_meta)` capturing full prefix and isolation metadata |
| **Eviction & tiered storage** | Incremental `evictable_leaves` + 9 pluggable `EvictionStrategy` implementations + joint Full/SWA/Mamba components + L1/L2/L3 HiCache + `dfs_weight_order` | Min-heap LRU (typically full-tree leaf scan), single-pool teaching architecture | Block-level LRU eviction natively integrated with PagedAttention's block manager, $\mathcal{O}(L / B)$ lookup |

### 6.3 Memory and TTFT Gain Boundaries

For a request of input length $L$, matched prefix length $L_{\text{hit}}$, and uncached suffix $L_{\text{miss}} = L - L_{\text{hit}}$:

- **TTFT and prefill compute savings**: linear projections (QKV, output, FFN) run only on the $L_{\text{miss}}$ uncached tokens, reducing compute proportionally by $\frac{L_{\text{miss}}}{L}$. Attention computes queries only for those $L_{\text{miss}}$ tokens against all $L$ keys/values, dropping complexity from $\mathcal{O}(L^2)$ to $\mathcal{O}(L_{\text{miss}} \cdot L)$. Gains are largest when long shared prefixes are reused heavily (long system prompts, shared RAG documents, multi-turn agent tool loops, grouped sampling); isolated short queries with no shared prefix see near-zero hit rates.
- **Page truncation and memory-saturation limits**: when `page_size > 1` (page size $P$), a divergence falling mid-page forfeits sharing that partial page—trading at most $P - 1$ tokens of prefix reuse for paged-attention memory efficiency. Moreover, RadixAttention eliminates duplicate storage of shared prefixes across concurrent requests, not model weight memory or the memory floor of a single longest sequence. Under extreme concurrency where `protected_size_` approaches total KV pool capacity, `evictable_size_` shrinks near zero and historical cache entries thrash rapidly, pulling hit rates down (where L2/L3 HiCache tiers help restore effective cache capacity).
- **Weight versioning and consistency boundaries**: KV Cache reuse requires exact identity across model weights, positional encodings, quantization settings, and adapters. During RL post-training rollouts (for instance, sampling $G$ trajectories per prompt in [GRPO Algorithm Mechanics and Engineering Implementation](#/post/grpo-algorithm-mechanics)), all $G$ samples under the same policy version can share the prompt's prefix KV Cache; as soon as policy weights update, entries produced by stale weights must be flushed or isolated by version rather than reused across updates.

## References

1. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. **[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)**. NeurIPS 2024 / arXiv:2312.07104, 2024. — Introduces RadixAttention, dynamic radix tree splitting, LRU leaf eviction, and cache-aware scheduling for prefix reuse.
2. SGLang Team. **[sgl-project/sglang — `mem_cache/` Source (`35aa932`)](https://github.com/sgl-project/sglang/tree/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache)**. GitHub Repository, verified 2026-12-09. — Upstream baseline verified in this article, covering [`radix_cache.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/radix_cache.py), [`base_prefix_cache.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/base_prefix_cache.py), [`evict_policy.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/evict_policy.py), [`registry.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/registry.py), and [`unified_radix_cache.py`](https://github.com/sgl-project/sglang/blob/35aa932fb9c37be158c9122f0ade5d8b6add089e/python/sglang/srt/mem_cache/unified_radix_cache.py).
3. SGLang Team. **[sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang)**. GitHub Repository. — Compact educational reference (`RadixTreeNode`, `RadixCacheManager`, `lock_handle`, and C++ `std::mismatch` / TVM-FFI `fast_compare_key`), used to contrast the minimal core abstractions.
4. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**. SOSP 2023 / arXiv:2309.06180, 2023. — Introduces paged KV Cache memory pools, establishing the non-contiguous physical block indexing abstraction used across modern serving engines.
5. vLLM Team. **[vllm-project/vllm](https://github.com/vllm-project/vllm)**. GitHub Repository. — vLLM serving engine source and documentation, including fixed-block chained-hash Automatic Prefix Caching (APC) contrasted against the radix tree design.
