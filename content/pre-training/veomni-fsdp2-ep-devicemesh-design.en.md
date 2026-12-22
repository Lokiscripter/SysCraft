---
title: "Composing FSDP2 and Expert Parallelism in VeOmni: DeviceMesh Dimension Ordering and the ep_outside Trade-Off"
subtitle: "From dense FSDP2 to MoE expert parallelism: physical topology mapping of multi-dimensional DeviceMesh, ep_outside domain inversion, and dual-mesh parameter sharding"
keywords: ["FSDP2", "VeOmni", "Expert Parallelism", "DeviceMesh", "DTensor"]
summary: "Combining FSDP2 with Expert Parallelism (EP) in MoE pre-training breaks single-mesh assumptions: non-expert layers shard across the full data-parallel domain, while expert weights are already split across the expert axis. Based on upstream ByteDance-Seed/VeOmni source code, this article dissects multi-dimensional DeviceMesh topology ordering, the ep_outside communication trade-off, and the end-to-end dual-mesh execution path across sharding, All-to-All, optimizers, and checkpoints."
sourceUpdated: "2026-12-18"
---

In dense LLM pre-training, PyTorch FSDP2 (`fully_shard`) attaches every parameter to a single data-parallel mesh. Forward passes issue layer-wise `All-Gather` to materialize weights, backward passes issue `Reduce-Scatter` to reduce gradients, and every layer follows the exact same sharding and communication rules.

Once a model adopts Mixture-of-Experts (MoE) with Expert Parallelism (EP), that single-mesh assumption breaks down. Attention, normalization, and router gates still share one logical replica across the global data-parallel domain, whereas routed expert weights are already split across GPUs along the expert dimension. Applying one global mesh to an entire decoder layer immediately causes semantic mismatches across weight sharding, gradient reduction, gradient clipping, and checkpointing.

VeOmni, ByteDance-Seed's open-source distributed training framework, solves this cleanly on top of native PyTorch `DeviceMesh`, `DTensor`, and `fully_shard` via a dual DeviceMesh composition. All source paths, parameter names, and behaviors below are verified against `ByteDance-Seed/VeOmni` main commit `85623c8` (2026-12-18); where upstream design evolved from earlier versions (such as retiring `ep_outside=True` and swapping `cp` and `ulysses`), we cite the exact commits alongside the code.

## 1. From Dense FSDP2 to MoE: Why a Single `dp_mesh` Cannot Hold EP

### 1.1 Single-Layer FSDP2 Baseline in Dense Models

In dense Transformer training without EP, FSDP2 applies `fully_shard(layer, mesh=dp_mesh)` once per decoder layer, replacing every `nn.Parameter` in the layer with a `DTensor` sharded along dimension 0 (`Shard(0)`). On a cluster of $W = 16$ GPUs, a weight matrix $W_{\text{attn}} \in \mathbb{R}^{H \times H}$ resides on each GPU as an $[H/16, H]$ local shard.

A standard forward/backward step operates strictly inside one communication domain, `dp_mesh`:

1. Before entering forward, FSDP2's pre-forward hook runs `All-Gather` over `dp_mesh` to reconstruct the full $[H, H]$ weight temporarily.
2. After forward finishes, the post-forward hook frees the full weight buffer (`reshard_after_forward=True`), returning memory to $[H/16, H]$.
3. Before backward enters the layer, FSDP2 `All-Gather`s the weight again; once local gradients are computed, the post-backward hook runs `Reduce-Scatter` over `dp_mesh`, divides by the global GPU count $W = 16$, and stores the resulting $[H/16, H]$ shard in `param.grad`.

This entire lifecycle rests on one implicit invariant: all 16 GPUs in the communication group logically own **the same parameter**.

### 1.2 Three Direct Conflicts When Introducing EP

Now switch to a 128-expert MoE model (taking the 3D stacked expert weights in `veomni/models/transformers/qwen3_moe/modeling_qwen3_moe.py` as our example, where per-layer `gate_up_proj` has shape $[128, 2I, H]$ and `down_proj` has shape $[128, H, I]$) running on 16 GPUs with `ep_size = 8`.

Each decoder layer splits into two semantically distinct parameter sets:

- **Non-expert parameters** (Attention, RMSNorm, MoE router gate): All 16 GPUs still share one logical set of weights and shard across all 16 GPUs via FSDP2.
- **Routed expert parameters** (`experts.gate_up_proj`, `experts.down_proj`): The 128 experts are first divided evenly along dimension 0 across 8 EP ranks, leaving each GPU with $128 / 8 = 16$ local experts of shape $[16, 2I, H]$ and $[16, H, I]$.

Calling `fully_shard(layer, mesh=dp_mesh)` directly on the whole decoder layer immediately triggers three conflicts:

1. **Sharding domain mismatch—weights concatenated across unrelated experts**: Ranks with different EP indices own completely different experts (e.g., rank 0 owns experts $0\text{–}15$ while rank 1 owns experts $16\text{–}31$). Running `All-Gather` over the 16-GPU `dp_mesh` stitches slices of different experts together as if they were shards of the same tensor, corrupting compute semantics.
2. **Mismatched gradient reduction domain and divide factor**: With `ep_size = 8` on 16 GPUs, each group of 16 experts has only $16 / 8 = 2$ replicas (forming a subgroup of size $N_{\text{ep\_fsdp}} = 2$). Expert gradients may only be `Reduce-Scatter`ed across the 2 GPUs holding the same experts. Yet the global loss is averaged across micro-batches on all 16 GPUs; if FSDP2 divides expert gradients by subgroup size $2$ by default, expert gradient magnitudes become $8\times$ larger than non-expert layers.
3. **Sharding axis collision**: Dimension 0 of expert weights is already partitioned by EP. If FSDP2 also shards dimension 0 (`Shard(0)`) by default, two problems follow: uneven sharding whenever local expert count $E / N_{\text{ep}}$ is not divisible by $N_{\text{ep\_fsdp}}$, and scrambled global expert IDs during checkpoint save/load unless the interleaved two-level layout (`_StridedShard`) is explicitly declared.

Composing FSDP2 and EP therefore requires constructing separate `DeviceMesh` views for non-expert and expert parameters at the framework layer and applying bottom-up nested sharding within each decoder layer.

## 2. Physical Topology Ordering of Multi-Dimensional `DeviceMesh` and Dual-Mesh Derivation

### 2.1 Physical Bandwidth Hierarchy and the Outer-Sparse / Inner-Dense Ordering Rule

Multi-node training clusters have a steep interconnect bandwidth gap: the 8 GPUs inside one node connect via NVLink (NVIDIA GPU) or HCCS (Ascend NPU) at hundreds of GB/s bidirectional bandwidth per device, whereas cross-node InfiniBand or RoCE RDMA links typically deliver only $1/5$ to $1/10$ of intra-node bandwidth per device.

PyTorch `DeviceMesh` fills consecutive global rank IDs into an N-dimensional tensor in row-major (C) order. On 16 GPUs (2 nodes × 8 GPUs: Node 0 holds ranks `0..7`, Node 1 holds ranks `8..15`) with a 3D mesh of shape `(2, 2, 4)`:

- **Innermost (rightmost) dimension** has stride 1, yielding contiguous rank groups (`[0,1,2,3]`, `[4,5,6,7]`, `[8,9,10,11]`, `[12,13,14,15]`) that stay strictly inside intra-node high-bandwidth interconnects.
- **Middle dimension** has stride 4 (`[0,4]`, `[1,5]`, etc.), remaining within a node while crossing domain boundaries.
- **Outermost (leftmost) dimension** has stride 8 (`[0,8]`, `[1,9]`, etc.), crossing node boundaries over RDMA.

This yields the dimension-ordering principle for multi-dimensional `DeviceMesh`: **place low-frequency or easily overlapped parallel dimensions on the outside, and place frequent, critical-path, bandwidth-sensitive parallel dimensions on the inside.**

### 2.2 VeOmni's 6D Global Mesh and Flattened Sub-Views

In `ByteDance-Seed/VeOmni` (`85623c8`), `_init_parallel_state()` in `veomni/distributed/parallel_state.py` constructs the global `device_mesh` in the following outer-to-inner order:

```python title="veomni/distributed/parallel_state.py (85623c8, L642-L693)"
# With TP disabled, the last mesh dimension has stride-1 ranks. Keep
# Ulysses inside CP so its groups can stay within a node when CP spans nodes.
mesh_shape = []
mesh_dim_names = []
for d, dim_name in zip(
    [pp_size, dp_replicate_size, dp_shard_size, cp_size, ulysses_size, tp_size],
    ["pp", "dp_replicate", "dp_shard", "cp", "ulysses", "tp"],
):
    if d > 1 or dim_name in ["dp_shard"]:
        mesh_shape.append(d)
        mesh_dim_names.append(dim_name)

device_mesh = init_device_mesh(
    device_type=device_type,
    mesh_shape=tuple(mesh_shape),
    mesh_dim_names=tuple(mesh_dim_names),
)
```

These 6 dimensions map strictly from lowest to highest physical communication intensity:

| Position | Dimension | Typical Collective Pattern | Placement Rationale |
| :--- | :--- | :--- | :--- |
| 1 (outermost) | `pp` | Inter-stage point-to-point `Send`/`Recv` | Transfers activations only at pipeline stage boundaries; lowest bandwidth share |
| 2 | `dp_replicate` | Inter-replica HSDP gradient `All-Reduce` | Runs once at the end of backward; tolerates higher cross-node latency |
| 3 | `dp_shard` | FSDP2 parameter `All-Gather` / `Reduce-Scatter` | Layer-wise collectives, but supports forward/backward prefetch overlap with compute |
| 4 | `cp` | Context-parallel ring / KV sequence communication | Long-context communication that often spans nodes |
| 5 | `ulysses` | Ulysses sequence-parallel `All-to-All` | Two `All-to-All`s around every attention layer; highly sensitive to intra-node bandwidth |
| 6 (innermost) | `tp` | Tensor-parallel intra-layer `All-Reduce` / `Reduce-Scatter` | Multiple synchronous blocking collectives per layer; must stay on intra-node fabric |

> [!NOTE] Upstream Evolution: Swapping `cp` and `ulysses`
> Earlier versions used `[pp, dp_replicate, dp_shard, ulysses, cp, tp]`. In commit `86c5ec1` (2026-09-30, PR #1257), VeOmni moved `ulysses` inside `cp`. When TP is disabled (`tp_size = 1`), the rightmost active dimension gets stride-1 ranks; placing `ulysses` inside `cp` keeps Ulysses attention-head `All-to-All` groups within a single node even when `cp` spans multiple nodes.

Once the global mesh is created, `_init_parallel_state()` derives 4 flattened logical views via `_flatten()` for downstream subsystems:

- `dp`: flattens `(dp_replicate?, dp_shard)`; used solely by the dataloader to partition data shards, with no collectives created on this view.
- `sp`: flattens `(cp?, ulysses?)` for sequence-parallel collectives (note: `ParallelState.__post_init__` currently forbids enabling both `cp_size > 1` and `ulysses_size > 1` simultaneously).
- `dp_shard_sp`: flattens `(dp_shard, cp?, ulysses?)`, pooling sequence-parallel ranks into FSDP2's parameter sharding pool.
- `dp_sp`: flattens `(dp_replicate?, dp_shard, cp?, ulysses?)` for global loss reduction.

`ParallelState.fsdp_mesh` for non-expert layers resolves directly from these views: with HSDP (`dp_replicate_size > 1`), it returns the 2D mesh `("dp_replicate", "dp_shard_sp")` (or `("dp_replicate", "dp_shard")` without SP); under pure FSDP2, it returns the 1D mesh `"dp_shard_sp"` (or `"dp_shard"`).

### 2.3 Why the EP (`ExtraParallel`) Mesh Is Constructed Separately

Rather than forcing `ep` into the 6D main mesh above, VeOmni abstracts a general `ExtraParallel` slot in `ParallelState` (defaulting to `"ep"`, and also supporting embedding parallelism `"emb"` or `"ple"`), constructing a separate `DeviceMesh` over the `dp_shard_sp` rank pool (`veomni/distributed/parallel_state.py:L695-L726`):

```python title="veomni/distributed/parallel_state.py (85623c8, L695-L726)"
for para_size, para_outside, para_name in zip(
    extra_parallel_sizes, extra_parallel_placement_innermost, extra_parallel_names
):
    if para_size > 1:
        # TODO: drop para_outside?
        assert not para_outside, f"{para_name} is not supported when para_outside is True."

        # NOTE: Support HSDP for extra parallel. For example, world_size=1024
        # - dense param device_mesh: (dp_replicate, dp_shard_sp)=(4, 256)
        # - ep_size=8, expert parallel device_mesh: (ep_replicate, ep_fsdp, ep)=(4, 32, 8)
        # Note that ep_size should be a factor of dp_shard_sp_size.
        param_mesh_shape, para_mesh_dim_names = [], []
        if dp_replicate_size > 1:
            param_mesh_shape.append(dp_replicate_size)
            para_mesh_dim_names.append(f"{para_name}_replicate")
        dp_shard_sp_size = device_mesh["dp_shard_sp"].size()
        assert dp_shard_sp_size % para_size == 0, (
            f"{para_name}_size({para_size}) must be a factor of dp_shard_sp_size({dp_shard_sp_size})"
        )
        para_fsdp_size = dp_shard_sp_size // para_size
        param_mesh_shape.append(para_fsdp_size)
        param_mesh_shape.append(para_size)
        para_mesh_dim_names.append(f"{para_name}_fsdp")
        para_mesh_dim_names.append(para_name)

        para_mesh = init_device_mesh(
            device_type=device_type,
            mesh_shape=param_mesh_shape,
            mesh_dim_names=para_mesh_dim_names,
            **({"backend_override": ep_override} if para_name == "ep" and ep_override else {}),
        )
        extra_parallel_fsdp_device_mesh[f"{para_name}"] = para_mesh
```

Both meshes span the exact same set of physical GPUs while decoupling their factorizations:

- Suppose $W = 1024$, `dp_replicate_size = 4`, `dp_shard_sp_size = 256`, and `ep_size = 8` (`tp = pp = 1`).
- Non-expert parameters see `(dp_replicate=4, dp_shard_sp=256)`: 4 replica groups, each sharding parameters across 256 GPUs.
- Expert parameters see `(ep_replicate=4, ep_fsdp=32, ep=8)`: the same 4 replica groups, each splitting its 256 GPUs into `ep_fsdp = 32` and `ep = 8`. Over the exact same rank pool, non-expert and expert layers each get the topology they need without interfering.

Line 700 above directly asserts `assert not para_outside`. Understanding why requires comparing the `ep_outside=True` and `ep_outside=False` topologies.

## 3. Core Trade-Off: Topology Walkthrough of `ep_outside=True` vs. `ep_outside=False`

### 3.1 Exact Rank Matrix Walkthrough on 16 GPUs (2 Nodes × 8 GPUs)

Consider a 16-GPU cluster (2 nodes × 8 GPUs: Node 0 has ranks `0..7`, Node 1 has ranks `8..15`), an MoE model with $E = 128$ experts per layer, and `ep_size = 8`, `ep_fsdp_size = 2` (no HSDP, `tp = pp = 1`). Each GPU handles $128 / 8 = 16$ experts, and each group of experts is FSDP2-sharded across 2 GPUs (denoted `s0` and `s1`).

In earlier VeOmni releases (prior to PR #867 `ffee7e8`), `init_ep_mesh_matrix(ep_size, ep_fsdp_size, ep_outside)` toggled between two inverted rank layouts via the `ep_outside` flag:

- **`ep_outside=True` (outer EP mode)**: Reshapes `arange(16).view(8, 2)` into `(ep=8, ep_fsdp=2)`. Here `ep_fsdp` is innermost (stride 1) and `ep` is outer (stride 2).
- **`ep_outside=False` (inner EP mode, now fixed on upstream main)**: Reshapes `arange(16).view(2, 8)` into `(ep_fsdp=2, ep=8)` (written equivalently in older code as `.view(2, 8).transpose(0, 1)` paired with `("ep", "ep_fsdp")`). Here `ep` is innermost (stride 1) and `ep_fsdp` is outer (stride 8).

The minimal runnable script below reproduces the exact rank groups and cross-node counts on 16 GPUs:

```python title="ep_outside_rank_mapping.py"
def build_ep_groups(world_size: int, ep_size: int, ep_outside: bool):
    assert world_size % ep_size == 0
    ep_fsdp_size = world_size // ep_size

    if ep_outside:
        # shape = (ep_size, ep_fsdp_size): ep_fsdp is stride-1 (innermost)
        grid = [
            list(range(e * ep_fsdp_size, (e + 1) * ep_fsdp_size))
            for e in range(ep_size)
        ]
        ep_fsdp_groups = grid
        ep_groups = [
            [grid[e][f] for e in range(ep_size)] for f in range(ep_fsdp_size)
        ]
    else:
        # shape = (ep_fsdp_size, ep_size): ep is stride-1 (innermost)
        grid = [
            list(range(f * ep_size, (f + 1) * ep_size))
            for f in range(ep_fsdp_size)
        ]
        ep_groups = grid
        ep_fsdp_groups = [
            [grid[f][e] for f in range(ep_fsdp_size)] for e in range(ep_size)
        ]

    return ep_groups, ep_fsdp_groups


def count_cross_node(groups: list[list[int]], gpus_per_node: int = 8) -> int:
    return sum(len({r // gpus_per_node for r in g}) > 1 for g in groups)


if __name__ == "__main__":
    for flag in (True, False):
        ep_g, fsdp_g = build_ep_groups(world_size=16, ep_size=8, ep_outside=flag)
        print(f"=== ep_outside={flag} ===")
        print(f"ep_groups ({count_cross_node(ep_g)}/{len(ep_g)} cross-node): {ep_g}")
        print(f"ep_fsdp_groups ({count_cross_node(fsdp_g)}/{len(fsdp_g)} cross-node): {fsdp_g}")
```

Running the script yields the exact groupings for both modes:

**Mode A: `ep_outside=True`**

- `ep_fsdp_groups` (same-expert sharding groups, 8 groups, **0/8 cross-node**):
  - Within Node 0: `[0, 1]` (E0–15), `[2, 3]` (E16–31), `[4, 5]` (E32–47), `[6, 7]` (E48–63)
  - Within Node 1: `[8, 9]` (E64–79), `[10, 11]` (E80–95), `[12, 13]` (E96–111), `[14, 15]` (E112–127)
- `ep_groups` (token routing groups, 2 groups, **2/2 cross-node**):
  - `ep_group 0`: `[0, 2, 4, 6, 8, 10, 12, 14]`
  - `ep_group 1`: `[1, 3, 5, 7, 9, 11, 13, 15]`

Under this layout, FSDP2 `All-Gather` and `Reduce-Scatter` for expert weights stay entirely on intra-node high-speed links, at the cost of pushing half of every GPU's EP `All-to-All` token traffic across nodes over RDMA.

**Mode B: `ep_outside=False`**

- `ep_groups` (token routing groups, 2 groups, **0/2 cross-node**):
  - Within Node 0: `[0, 1, 2, 3, 4, 5, 6, 7]` (covering `s0` shards of all E0–127)
  - Within Node 1: `[8, 9, 10, 11, 12, 13, 14, 15]` (covering `s1` shards of all E0–127)
- `ep_fsdp_groups` (same-expert sharding groups, 8 groups, **8/8 cross-node**):
  - `[0, 8]` (E0–15), `[1, 9]` (E16–31), `[2, 10]` (E32–47), …, `[7, 15]` (E112–127)

Under this layout, EP `All-to-All` stays 100% inside intra-node NVLink/HCCS, while expert weight `ep_fsdp` `All-Gather` and `Reduce-Scatter` move onto cross-node RDMA.

The figure below maps both layouts onto the exact same 16 physical GPUs, showing each rank's expert IDs, FSDP shard, and where cross-node traffic lands:

![Physical communication domain comparison between ep_outside=True and ep_outside=False on a 16-GPU cluster (2 nodes x 8 GPUs, 128 experts)](./assets/veomni-ep-outside-mesh-topology.svg)

### 3.2 Communication Volume Modeling and Overlap Characteristics

Choosing which collective stays intra-node depends not only on raw byte counts, but also on **how traffic scales with hyperparameters** and **whether it can overlap with compute**.

For one MoE layer, let $B_{\text{micro}}$ be micro-batch size per GPU, $S$ be sequence length, $K$ be active experts per token (Top-$K$), $H$ be hidden size, and $b_{\text{act}}$ be activation element size in bytes (2 bytes for BF16). Assuming balanced routing, total bytes sent per GPU across forward dispatch and combine `All-to-All`s are approximately:

$$
V_{\text{EP}}^{\text{fwd}} \approx 2 \cdot B_{\text{micro}} \cdot S \cdot K \cdot H \cdot b_{\text{act}} \cdot \frac{N_{\text{ep}} - 1}{N_{\text{ep}}}
$$

Backward triggers two symmetric reverse `All-to-All`s, so total forward+backward EP activation traffic scales with $B_{\text{micro}} \cdot S \cdot K \cdot H$. Extending sequence length from 4K to 32K or raising Top-$K$ from 2 to 8 multiplies EP volume directly. On a single micro-batch forward path, local expert Grouped GEMM cannot start until dispatch `All-to-All` finishes, and combine `All-to-All` cannot launch until Grouped GEMM completes—putting EP squarely on the critical path where simple prefetching cannot hide it.

Now compare weight traffic along `ep_fsdp` in the same layer. Let $P_{\text{exp}}$ be parameter count per expert per layer (e.g., $\approx 3 H I$ for three-matrix SwiGLU), and $b_w, b_g$ be weight and gradient transfer bytes. Each GPU owns $E / N_{\text{ep}}$ local experts, so forward `All-Gather` (plus a backward `All-Gather` when `reshard_after_forward=True`) and backward `Reduce-Scatter` transfer approximately:

$$
V_{\text{ep\_fsdp}} \approx \frac{E}{N_{\text{ep}}} \cdot P_{\text{exp}} \cdot (2 b_w + b_g) \cdot \frac{N_{\text{ep\_fsdp}} - 1}{N_{\text{ep\_fsdp}}}
$$

Comparing the two formulas exposes two decisive differences:

1. **$V_{\text{ep\_fsdp}}$ is independent of sequence length $S$, micro-batch size $B_{\text{micro}}$, and Top-$K$**. In long-context, higher-Top-$K$, or larger-micro-batch training, activation traffic $V_{\text{EP}}$ rapidly outgrows weight traffic $V_{\text{ep\_fsdp}}$.
2. **`ep_fsdp` communication is naturally prefetchable and overlap-friendly**. While computing layer $l$'s attention or expert GEMMs, FSDP2 can issue layer $l+1$'s expert `All-Gather` on a separate stream and reduce the previous layer's gradients asynchronously in backward. As long as cross-node RDMA latency fits inside one layer's compute window, cross-node time is hidden.

### 3.3 Engineering Trade-Off Matrix and Why Upstream VeOmni Consolidated on `ep_outside=False`

Combining traffic scaling and overlap properties gives the following trade-off boundaries:

| Comparison Axis | `ep_outside=True` (`ep_fsdp` inner) | `ep_outside=False` (`ep` inner) |
| :--- | :--- | :--- |
| Intra-node high-bandwidth domain (NVLink/HCCS) | `ep_fsdp` weight `All-Gather` / `Reduce-Scatter` | `ep` token `All-to-All` dispatch / combine |
| Cross-node lower-bandwidth domain (RDMA) | `ep` token `All-to-All` (critical path, hard to hide) | `ep_fsdp` weight collectives (overlappable via layer prefetch) |
| Favorable workload profile | Very short sequences, low Top-$K$ ($K=1,2$), small $B_{\text{micro}}$, and huge per-GPU expert weights ($E / N_{\text{ep}} \cdot P_{\text{exp}}$ too large to hide over RDMA) | Standard and long sequences ($\ge 4\text{K}$), moderate-to-high Top-$K$ ($K \ge 4$), layer prefetch enabled, and $N_{\text{ep}} \le \text{GPUs per node}$ |
| High intra/inter-node bandwidth ratio (e.g., 8×–10×) | Cross-node `All-to-All` jitter and tail latency amplify sharply | Keeps the hardest-to-hide `All-to-All` intra-node for maximum gain |
| Upstream VeOmni (`85623c8`) status | **Disabled** (`_init_parallel_state` asserts `not para_outside`) | **Sole supported topology** (builds `(ep_replicate?, ep_fsdp, ep)`) |

> [!IMPORTANT] Why Did Upstream VeOmni Consolidate and Disable `ep_outside=True` in PR #867 (`ffee7e8`)?
> Although `AcceleratorConfig` (`veomni/arguments/arguments_types.py:L1023`) retains `ep_outside: bool = False` for config compatibility, commit `ffee7e8` (2026-06-29, PR #867)—which added HSDP support for EP—removed the legacy `init_para_mesh_matrix` transpose logic, switched to native PyTorch `init_device_mesh` to build `(ep_replicate?, ep_fsdp, ep)` directly, and added `assert not para_outside` in `_init_parallel_state`. Three factors drove the decision:
> 1. **Communication efficiency under long contexts and higher Top-$K$**: Modern MoE runs rely on long contexts and larger Top-$K$; placing `ep` innermost keeps hard-to-hide `All-to-All` intra-node while FSDP2 prefetch hides cross-node `ep_fsdp`.
> 2. **Clean alignment with 3D HSDP meshes**: Under 3D `(ep_replicate, ep_fsdp, ep)`, keeping `ep` innermost lets every HSDP replica naturally span contiguous physical nodes without maintaining non-standard rank permutation tables.
> 3. **Compatibility with runtime EP load balancing**: VeOmni's dynamic expert-replica scheduling (`train.moe_ep_load_balance`, `arguments_types.py:L1240`) frequently transfers hot expert copies and tokens across `ep_group` and explicitly requires `ep_outside=False` for intra-node locality.

## 4. FSDP2 + DTensor Execution Path: From `ParallelPlan` to Forward/Backward, Optimizers, and Checkpoints

With the dual DeviceMesh topology established, we trace the actual call chain in `ByteDance-Seed/VeOmni` (`85623c8`)—how parameters are sharded, how forward and backward coordinate both domains, and how optimizers, gradient clipping, and distributed checkpoints handle cross-mesh `DTensor`s.

![VeOmni dual-mesh derivation, bottom-up fully_shard nesting, and MoE forward/backward execution flow](./assets/veomni-fsdp2-ep-dual-mesh-flow.svg)

### 4.1 Step 1: EP Pre-Slicing in `ParallelPlan.apply()` and Downgrading to Local Tensors

Each EP-capable model in VeOmni declares which parameters shard along the expert dimension via `get_parallel_plan()`. For example, in `veomni/models/transformers/qwen3_moe/parallel_plan.py`:

```python title="veomni/models/transformers/qwen3_moe/parallel_plan.py (85623c8)"
from torch.distributed._tensor import Shard
from ....distributed.parallel_plan import ParallelPlan


def get_parallel_plan():
    ep_plan = {
        "model.layers.*.mlp.experts.gate_up_proj": Shard(0),
        "model.layers.*.mlp.experts.down_proj": Shard(0),
    }
    return ParallelPlan(extra_parallel_plan={"ep": ep_plan})
```

Upon initialization, `ParallelPlan` strips trailing parameter attribute names from FQNs to derive parent module paths `extra_parallel_fsdp_no_shard_module["ep"] = {"model.layers.*.mlp.experts"}`, enabling `parallelize_model_fsdp2` to identify which submodules bind to the `ep_fsdp` mesh.

Inside `parallelize_model_fsdp2()`, Step 1 calls `parallel_plan.apply(model, parallel_state.extra_parallel_fsdp_device_mesh)`. For every parameter matching `ep_plan`, this performs three actions (`veomni/distributed/parallel_plan.py:L30-L48, L164-L190`):

1. **Slice out the local expert subset by `ep_rank`**: Splits the global $[E, H, I]$ expert tensor along dimension 0 into the $[E / N_{\text{ep}}, H, I]$ slice owned by the current EP rank.
   - **Upstream detail**: Earlier versions used `DTensor.from_local(..., Replicate) -> redistribute(..., Shard(0)) -> to_local()`. Current main (`85623c8`) replaces this with a lightweight `_local_extra_parallel_parameter()` helper—creating `param.data.new_empty(local_shape)` directly on `meta` devices or calling `param.data.narrow(dim, para_rank * local_size, local_size).contiguous()` on materialized tensors. This avoids premature `meta` materialization and avoids retaining full global storage.
2. **Keep plain local `nn.Parameter` identity (no EP `DTensor` wrapper)**: Sliced expert weights intentionally drop any `ep`-axis `DTensor` wrapper and are written back as plain local tensors.
3. **Attach `SpecInfo` metadata**: Attaches `SpecInfo(para_name="ep", placement=Shard(0), fqn=fqn, para_fsdp_mesh=para_fsdp_mesh)` to the parameter and registers a model-wide `model._fqn2spec_info` map (including parameter aliases), preserving complete two-dimensional sharding metadata for FSDP2, checkpointing, and weight loaders.

Why downgrade EP slices to plain local tensors? If expert parameters entered forward wrapped as `ep_mesh` `DTensor`s, PyTorch's DTensor dispatch would attempt automatic synchronization or reject layouts during GEMMs. Keeping them as plain local tensors lets explicit `All-to-All` calls in `veomni/distributed/moe/moe_layer.py` own token routing completely, while Step 2 can wrap the expert module directly with FSDP2 over `ep_fsdp`.

### 4.2 Step 2 & 3: Bottom-Up Dual-Mesh `fully_shard` Nesting and Gradient Scaling

After EP pre-slicing, `parallelize_model_fsdp2()` (`veomni/distributed/torch_parallelize.py:L931-L1107`) prepares two `fully_shard` keyword dicts:

- **Non-expert config `fsdp_kwargs`**: Uses `mesh = parallel_state.fsdp_mesh` (`(dp_replicate?, dp_shard_sp)`) and shards along dimension 0 by default (`Shard(0)`, overridable per parameter via `_veomni_fsdp_shard_dim`).
- **Expert config `extra_parallel_fsdp_kwargs["ep"]`**: Drops the innermost `ep` axis from `para_mesh = (ep_replicate?, ep_fsdp, ep)` to obtain `para_fsdp_mesh = para_mesh[para_mesh_dim_names[:-1]]`—i.e., `(ep_fsdp,)` for pure FSDP2 or `(ep_replicate, ep_fsdp)` for HSDP. Its `shard_placement_fn` defaults to `Shard(1)`, splitting the first matrix axis of each local expert (e.g., $H$ in `down_proj` $[E / N_{\text{ep}}, H, I]$ or $2I$ in `gate_up_proj` $[E / N_{\text{ep}}, 2I, H]$) into $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$ or $[E / N_{\text{ep}}, 2I / N_{\text{ep\_fsdp}}, H]$.

> [!TIP] Default `Shard(1)` Layout vs. Zero-Comm `Shard(0)` for Muon
> `torch_parallelize.py:L943-L976` also supports switching expert FSDP2 sharding to `Shard(0)` via `expert_fsdp_shard_dim=0` or `muon_expert_zero_comm=True` (provided local expert count $E / N_{\text{ep}}$ is divisible by $N_{\text{ep\_fsdp}}$). Each GPU then holds whole 2D expert matrices $[E / (N_{\text{ep}} \cdot N_{\text{ep\_fsdp}}), H, I]$, allowing `DistributedMuon` to run batched Newton-Schulz locally with zero cross-GPU redistribution (see [When FSDP2 Meets Muon: How TorchTitan DistMuon Decouples Storage and Compute via FlexShard](/post/torchtitan-fsdp2-distmuon-flexshard) for the sharding conflict between FSDP2 and Muon orthogonalization). Regardless of whether `Shard(1)` or `Shard(0)` is chosen, VeOmni records the axis in `spec_info.fsdp_shard_dim` for the checkpoint layer.

VeOmni then iterates decoder layers deepest-submodule-first via `sort_fqn_by_submodule_first()`, applying `fully_shard` strictly **inner-before-outer**:

```python title="veomni/distributed/torch_parallelize.py (85623c8, L1018-L1107 abridged)"
for layer_fqn, (layer_mod, extra_parallel_mod) in layer_pairs_list:
    layer_mod._fsdp_modules = []

    # 1. Wrap inner expert submodules first (bound to ep_fsdp mesh)
    for para in parallel_state.extra_parallel_names:
        if not parallel_state.extra_parallel_enabled(para):
            continue
        for _para_mod in extra_parallel_mod[para]:
            if isinstance(_para_mod, FSDPModule):
                continue
            fully_shard(_para_mod, **extra_parallel_fsdp_kwargs[para])
            gradient_divide_factor = parallel_state.extra_parallel_gradient_divide_factor(para)
            _configure_extra_parallel_reduce_scatter(
                _para_mod,
                gradient_divide_factor,
                reduce_scatter_size=_fsdp_reduce_scatter_size(extra_parallel_fsdp_kwargs[para]["mesh"]),
                mixed_precision=mixed_precision,
            )
            layer_mod._fsdp_modules.append(_para_mod)

    # 2. Wrap submodules requiring higher precision separately (e.g., FP32 MoE Top-K Gate)
    if mp_ignored_classes:
        for sub_mod in layer_mod.modules():
            if isinstance(sub_mod, mp_ignored_classes) and not isinstance(sub_mod, FSDPModule):
                fully_shard(sub_mod, **fsdp_kwargs_without_mp)
                layer_mod._fsdp_modules.append(sub_mod)

    # 3. Wrap remaining decoder layer modules (bound to global fsdp_mesh; already-wrapped FSDPModules are skipped)
    if not isinstance(layer_mod, FSDPModule):
        fully_shard(layer_mod, **fsdp_kwargs)
        layer_mod._fsdp_modules.append(layer_mod)

# 4. Wrap the root model last (omitting reshard_after_forward to preserve FSDP2's default root retention)
root_fsdp_kwargs = {k: v for k, v in fsdp_kwargs.items() if k != "reshard_after_forward"}
fully_shard(model, **root_fsdp_kwargs)
```

Two details in this wrapping sequence directly determine numerical correctness and peak memory:

1. **Correcting the expert gradient divide factor and avoiding the NCCL BF16 `PreMulSum` zeroing bug**:
   Expert modules only `Reduce-Scatter` over a subgroup of size $N_{\text{ep\_fsdp}}$, yet the global gradient average denominator must remain the full data-parallel world size $W$ (`parallel_state.extra_parallel_gradient_divide_factor("ep")` returns `world_size` when `tp = pp = 1`). Calling `_para_mod.set_gradient_divide_factor(world_size)` is therefore mandatory.
   However, whenever `gradient_divide_factor != reduce_scatter_size` in PyTorch FSDP2 (always true when `ep_size > 1`), PyTorch defaults to `ncclRedOpCreatePreMulSum(1 / factor)`. Under BF16 gradient reduction, NCCL `PreMulSum` truncates low bits of the host FP32 scalar, causing scaling factors like $1/2^k$ to zero out gradients outright. `_configure_extra_parallel_reduce_scatter()` prevents this by forcing `_para_mod.set_force_sum_reduction_for_comms(True)` whenever `reduce_scatter_size > 1`, switching to `ReduceOp.SUM` followed by local ATen division (on Ascend NPU, `apply_hccl_premul_sum_patch()` provides the corresponding safeguard).
2. **Explicit inter-layer forward/backward prefetching with activation checkpointing**:
   Because each decoder layer is split into multiple `FSDPModule`s (inner `experts` and outer `layer_mod`), FSDP2's default single-chain prefetch cannot link across layers automatically. `torch_parallelize.py:L1137-L1177` uses `layer_mod._fsdp_modules` to wire `set_modules_to_forward_prefetch` and `set_modules_to_backward_prefetch` explicitly. Crucially, backward prefetch is attached to the inner `experts` module (`current_block._fsdp_modules[0]`) rather than outer `layer_mod`: when gradient checkpointing is active, this prevents layer $l$ from prefetching layer $l-1$'s expert weights too early at the start of forward recomputation, avoiding overlapping memory spikes (for how runtime prefetch compares with compiler-level collective scheduling, see [Graph Compilation for Distributed Training: Bringing Collectives into the Compute Graph](/post/distributed-training-graph-compilation)).

### 4.3 Forward and Backward: Coordinating FSDP2 Collectives with EP All-to-All

For a single MoE layer in forward, the two communication streams alternate in strict order:

1. **Outer non-expert compute**: `layer_mod`'s pre-forward hook `All-Gather`s attention and router weights over `fsdp_mesh`, computing `hidden_states`, per-token `selected_experts`, and `routing_weights`.
2. **Expert weight gather (`ep_fsdp_mesh`)**: Entering `experts_mod`, the inner FSDP2 pre-forward hook runs `All-Gather` along `ep_fsdp` (or awaits an already-prefetched transfer), reconstructing $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$ into $[E / N_{\text{ep}}, H, I]$.
3. **EP token dispatch and expert compute (`ep_group`)**: `dispatch_to_ep_class()` in `veomni/distributed/moe/moe_layer.py` chains four steps:
   - `preprocess()`: Runs `all_gather_into_tensor` over `ep_group` to collect per-rank token counts destined for each expert, producing `input_splits` and `output_splits` for `All-to-All`;
   - `token_pre_all2all()`: Permutes local tokens by target expert (`moe_token_permute`), runs variable-length `dist.all_to_all_single` via `_AllToAll.apply(ep_group, ...)`, and sorts received chunks by local expert ID (`sort_chunks_by_idxs`);
   - Local `Grouped GEMM`: Consumes the materialized $[E / N_{\text{ep}}, H, I]$ local expert weights from step 2;
   - `tokens_post_all2all()`: Un-sorts chunks, issues the second `all_to_all` (combine) over `ep_group` to send outputs back to originating ranks, and applies weighted reduction with `routing_weights`.
4. **Expert weight reshard**: On exit from `experts_mod`, FSDP2's post-forward hook frees the materialized expert weight buffer, dropping resident memory back to $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$.

Backward unfolds in exact reverse order:

- Before entering `experts_mod` backward, FSDP2 `All-Gather`s local expert weights over `ep_fsdp` again;
- `_AllToAll.backward` (`veomni/distributed/moe/comm.py:L89-L95`) automatically swaps `input_splits` and `output_splits`, executing reverse-combine and reverse-dispatch `all_to_all_single` over `ep_group`;
- Local Grouped GEMM backward computes input gradients and local expert weight gradients `dW`;
- Upon exiting `experts_mod` backward, FSDP2's post-backward hook runs `Reduce-Scatter` over `ep_fsdp` (`SUM` followed by division by global $W$), writing the reduced gradient shard into `param.grad`.

### 4.4 Downstream Boundaries of Dual-Mesh `DTensor`s: Optimizer, Gradient Clipping, and DCP Checkpoints

Once dual-mesh sharding is applied, the model contains `DTensor`s living on two distinct `DeviceMesh`es (non-expert parameters on `fsdp_mesh`, expert parameters on `ep_fsdp`). Beyond forward/backward, three downstream components must isolate the two meshes explicitly:

#### 1. Mesh-Bucketed Optimizers (`MultiOptimizer`)

PyTorch's multi-tensor fused optimizer kernels (`foreach_*` / `fused` AdamW) require every `DTensor` inside a single parameter group to share the exact same `DeviceMesh`. Mixing parameters from both meshes into one `AdamW` causes `optimizer.step()` to fail immediately with a mesh mismatch error.

`build_extra_parallel_fsdp2_optimizer()` (`veomni/optim/optimizer.py:L660-L678, L935-L1121`) scans model parameters, checks whether `"ep_fsdp"` appears in `p.device_mesh.mesh_dim_names`, and buckets parameters into `"ep"` and `"non_extra_parallel"` (with Muon enabled, splitting further into 2D/non-2D buckets `muon_ep`, `muon_non_extra_parallel`, and corresponding AdamW sub-optimizers). Each bucket gets its own optimizer instance wrapped inside a unified `MultiOptimizer`, and the grouping is cached in `model._extra_parallel_param_groups` for gradient clipping to reuse.

#### 2. Cross-Domain Global Gradient Norm Clipping (`extra_parallel_fsdp2_clip_grad_norm`)

Standard `torch.nn.utils.clip_grad_norm_` cannot reduce gradient norms across two different meshes in a single collective. In `veomni/distributed/fsdp2/clip_grad_norm.py:L114-L293`, VeOmni computes the global $L_p$ norm via separate domain reductions before combining:

- **Non-expert bucket**: Computes local gradient $p$-th power sums and performs one `All-Reduce` over `fsdp_group` (under HSDP, strictly along the shard axis `dp_shard_sp_group` to avoid double-counting replicas).
- **Expert bucket**: Local expert shards are mutually disjoint across the 2D `(ep_fsdp, ep)` space, so VeOmni reduces first over `ep_fsdp_group` and then over `ep_group` to cover all $E$ experts' squared gradients. Replicated shared LoRA parameters across EP (`LoraSharedExperts`) are split into a separate `extra_parallel_replicated_params` bucket that skips the `ep_group` reduction, avoiding an erroneous $\sqrt{N_{\text{ep}}}\times$ inflation of their norm.
- Finally, bucket totals are summed and raised to the $1/p$ power (or combined with `torch.maximum` for $L_\infty$), and one shared global clip coefficient scales all parameter buckets.

#### 3. Restoring and Dropping the EP Dimension for Distributed Checkpointing (DCP)

At runtime, although an expert parameter is physically sharded along two axes as $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$, PyTorch's type system sees it solely as a 1D `(ep_fsdp,)` (or 2D HSDP `(ep_replicate, ep_fsdp)`) `DTensor`, because Step 1 stripped the `ep` `DTensor` axis.

Calling PyTorch Distributed Checkpoint (`dcp.save`) directly would make DCP believe the global shape is merely $[E / N_{\text{ep}}, H, I]$, treating different EP ranks as duplicate copies of the same coordinates and silently dropping every expert shard except one EP rank's.

VeOmni resolves this in `veomni/checkpoint/dcp_checkpointer.py:L107-L190, L386-L502` using a symmetric pair of zero-communication metadata re-wrappers:

- **Before saving (`restore_extra_parallel_dim`)**: `ModelState.state_dict()` and `OptimizerState.state_dict()` read `para_fsdp_mesh`, `ep_shard_dim` (typically 0), and `fsdp_shard_dim` (default 1, or 0 under Muon zero-comm mode) from `SpecInfo`, and call `rewrap_dtensor_local()` to re-attach local shards to the full 2D `(ep_fsdp, ep)` or 3D `(ep_replicate, ep_fsdp, ep)` mesh before handing them to DCP:
  - When `ep_shard_dim = 0` and `fsdp_shard_dim = 1` (default), the 2D placement is `[Shard(1), Shard(0)]` (or `[Replicate(), Shard(1), Shard(0)]` under HSDP).
  - When `ep_shard_dim == fsdp_shard_dim == 0` (Muon zero-comm whole-expert layout), physical slicing occurred EP-first then FSDP, while the mesh axes are ordered `(ep_fsdp, ep)`. VeOmni places `_StridedShard(0, split_factor=ep_size)` on the `ep_fsdp` axis, reconstructing every global expert ID's exact coordinates in DCP metadata with zero copies and zero communication.
- **After loading (`drop_extra_parallel_dim`)**: Because DCP sees the full multi-dimensional metadata, `dcp.load` supports automatic resharding across changed topologies (such as different `ep_size` or GPU counts). Immediately after loading, `ModelState.load_state_dict()` and `OptimizerState.load_state_dict()` strip the innermost `ep` axis, restoring tensors back to runtime 1D `(ep_fsdp,)` (or 2D HSDP) `DTensor`s for FSDP2 and the optimizer.

The table below summarizes the full lifecycle boundary between non-expert and expert layers in VeOmni:

| Lifecycle Stage | Non-Expert Layers (Attention / Router / Norm) | MoE Expert Layers (`gate_up_proj` / `down_proj`) |
| :--- | :--- | :--- |
| Bound FSDP2 mesh | `fsdp_mesh`: `dp_shard_sp` or `(dp_replicate, dp_shard_sp)` | `ep_fsdp` sub-mesh: `(ep_fsdp,)` or `(ep_replicate, ep_fsdp)` |
| Resident tensor shape & placement | $[W_0 / N_{\text{fsdp}}, W_1]$, `Shard(0)` | Default $[E / N_{\text{ep}}, H / N_{\text{ep\_fsdp}}, I]$, `Shard(1)`; `Shard(0)` under Muon zero-comm |
| Forward/backward collectives & domains | `All-Gather` / `Reduce-Scatter` (`fsdp_mesh`) | Weight `All-Gather` / `Reduce-Scatter` (`ep_fsdp`) + token `All-to-All` (`ep_group`) |
| Gradient divide factor | Default `fsdp_mesh` size | Explicit `set_gradient_divide_factor(W)` + `SUM` then local divide |
| Optimizer ownership | `MultiOptimizer["non_extra_parallel"]` | `MultiOptimizer["ep"]` (split into `muon_ep` / `ep` with Muon) |
| Global grad-clip reduction domain | `fsdp_group` (shard axis only under HSDP) | `ep_fsdp_group`, then `ep_group` |
| DCP save/load re-wrapping | Native FSDP2 `DTensor` directly | `restore_extra_parallel_dim` before save (`_StridedShard` on same-axis), `drop_extra_parallel_dim` after load |

## References

1. ByteDance-Seed VeOmni Team. **[VeOmni: Scaling Any Modality Model Training with Model-Centric Distributed Recipe Zoo](https://arxiv.org/abs/2508.02317)**. arXiv:2508.02317 (AAAI 2026). — Technical report on VeOmni's open-source multimodal and MoE distributed training framework.
2. ByteDance-Seed. **[VeOmni Distributed & Checkpoint Source (`ByteDance-Seed/VeOmni` @ `85623c8`)](https://github.com/ByteDance-Seed/VeOmni/tree/85623c83b717e3526a8186dd41ebade8f79e9c08/veomni/distributed)**. GitHub Repository, 2026. — Upstream source verified for `parallel_state.py`, `parallel_plan.py`, `torch_parallelize.py`, `moe/moe_layer.py`, `fsdp2/clip_grad_norm.py`, `optim/optimizer.py`, and `checkpoint/dcp_checkpointer.py`.
3. ByteDance-Seed. **[VeOmni Commit `ffee7e8` (#867): Support HSDP for Expert Parallel](https://github.com/ByteDance-Seed/VeOmni/commit/ffee7e8)** and **[Commit `86c5ec1` (#1257): Place Ulysses Inside CP on Device Mesh](https://github.com/ByteDance-Seed/VeOmni/commit/86c5ec1)**. GitHub Commits, 2026. — Original commits consolidating `ep_outside=True` into `(ep_replicate?, ep_fsdp, ep)` and reordering `cp`/`ulysses` on the global mesh.
4. PyTorch Team. **[PyTorch DTensor, DeviceMesh & FSDP2 (`fully_shard`) Documentation](https://docs.pytorch.org/docs/stable/distributed.tensor.html)** and **[PyTorch Distributed Checkpoint (DCP) Documentation](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)**. PyTorch Official Documentation. — Specification of multi-dimensional `DeviceMesh`, `DTensor` sharding primitives, composable `fully_shard`, and distributed checkpoint resharding APIs.
