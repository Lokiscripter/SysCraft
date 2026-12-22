---
title: "Backward Pass Derivation for Collective Communication and DeepSpeed-Ulysses Sequence Parallelism"
subtitle: "Deriving backward primitives and per-rank Ring send volumes for five collectives via block-matrix transposes, cross-checked against Megatron-LM TP/SP, DeepSpeed-Ulysses, and 2D USP source code"
keywords: ["Collective Communication", "All-to-All", "DeepSpeed-Ulysses", "Context Parallelism", "Megatron"]
summary: "PyTorch Autograd cannot trace cross-process collectives, forcing distributed frameworks to pair backward primitives by hand. This post uses block-matrix transposes to derive the backward operators and Ring per-rank send volumes for Broadcast, Reduce, AllReduce, AllGather, ReduceScatter, and All-to-All, then inspects Megatron-LM, DeepSpeed, and yunchang source code for TP/SP operator replacement, Ulysses's two All-to-All swaps, and 2D USP partitioning criteria."
sourceUpdated: "2026-12-21"
---

In single-GPU training, PyTorch Autograd automatically tracks tensor operations and builds the backward computation graph. Once multi-GPU model parallelism or context parallelism introduces `torch.distributed` primitives such as `all_reduce`, `all_gather`, `reduce_scatter`, and `all_to_all`, those cross-process calls write directly into pre-allocated buffers underneath and remain invisible to the native autograd engine. Distributed frameworks therefore have to pair every forward collective with its matching backward collective using custom `torch.autograd.Function` classes—or, under `torch.compile`, by registering gradients via `torch.library.custom_op`.

Three errors show up repeatedly in engineering notes on collective backward rules and communication volume: writing the backward of `AllReduce` as `Identity` unconditionally without checking whether downstream branches are independent; dropping the factor of $2$ for `AllReduce` in Ring traffic formulas and mistakenly concluding that Megatron TP+SP cuts communication in half compared to pure TP; or attributing both backward `AllReduce` calls in pure TP to row-parallel layers. This post derives the forward-backward dualities and per-rank send volumes of five collectives via block-matrix transposes, then checks those results against upstream implementations of Megatron-LM TP/SP, DeepSpeed-Ulysses, and 2D USP.

> [!NOTE] Source Code Verification Baseline
> All implementations and parameter semantics cited in this post were verified against upstream main-branch snapshots: `NVIDIA/Megatron-LM` (`megatron/core/tensor_parallel/mappings.py`, commit `750f75b`, 2026-12-20), `deepspeedai/DeepSpeed` (`deepspeed/sequence/layer.py`, commit `d37cb28`, 2026-12-18), and `feifeibear/long-context-attention` (`yunchang/hybrid/attn_layer.py` and `yunchang/comm/all_to_all.py`, commit `72df7da`, 2026-11-26).

---

## 1. Why Collective Communication Needs Hand-Written `backward`

### 1.1 Why Autograd and `torch.compile` Lose Collective Gradients

In PyTorch eager mode, `torch.distributed.all_reduce(x)` and `all_to_all_single(out, inp)` invoke NCCL directly to read and write GPU memory without attaching a `grad_fn` to the output tensor. Calling low-level communication APIs directly in forward code either triggers an in-place version-counter error during backpropagation or silently breaks gradient flow.

`torch.compile` cannot infer cross-process communication dependencies either. `deepspeedai/DeepSpeed` documents this in `deepspeed/sequence/layer.py`: if a forward function allocates `output = torch.empty_like(input)` and fills `output` via a side-effecting collective, the compiler cannot see the data dependency between `output` and `input` after inlining. The forward pass produces the right values, while upstream gradients silently become zero. On the graph-compilation path, DeepSpeed registers the collective as an opaque operator using `@torch.library.custom_op("deepspeed::dim_zero_all_to_all")` paired with `register_autograd` so the tracer binds its backward rule directly.

### 1.2 Deriving Backward Collectives via Block-Matrix Transposes

The collective primitives commonly used in training (`Broadcast`, `Reduce`, `AllReduce`, `AllGather`, `ReduceScatter`, `All-to-All`) are all linear maps: they only copy, permute, or sum tensors across ranks without applying nonlinearities.

Suppose a process group has $P$ ranks indexed by $r \in \{0, 1, \dots, P-1\}$. Stack the per-rank inputs into a global column vector $\mathbf{x} = [\mathbf{x}_0^\top, \dots, \mathbf{x}_{P-1}^\top]^\top$ and the outputs into $\mathbf{y} = [\mathbf{y}_0^\top, \dots, \mathbf{y}_{P-1}^\top]^\top$. Any forward collective can then be written as a fixed block-matrix multiplication:

$$
\mathbf{y} = A \mathbf{x}
$$

Let $\mathcal{L}$ be the global scalar loss, and let $\mathbf{g} = [\mathbf{g}_0^\top, \dots, \mathbf{g}_{P-1}^\top]^\top$ be the downstream output gradients received on each rank, where $\mathbf{g}_r = \frac{\partial \mathcal{L}}{\partial \mathbf{y}_r}$. By the chain rule and inner-product invariance, the first-order differential of the loss satisfies:

$$
\mathrm{d}\mathcal{L} = \langle \mathbf{g}, \mathrm{d}\mathbf{y} \rangle = \langle \mathbf{g}, A\,\mathrm{d}\mathbf{x} \rangle = \langle A^\top \mathbf{g}, \mathrm{d}\mathbf{x} \rangle
$$

This gives the unified backward formula (vector-Jacobian product, VJP) for collective communication:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = A^\top \mathbf{g}
$$

The transpose $A^\top$ of the forward block matrix $A$ directly dictates which collective primitive must run in the backward pass.

---

## 2. Backward Primitives and Ring Send Volumes for Five Collectives

### 2.1 Deriving Five Forward-Backward Collective Pairs

Below we write out the forward block matrix $A$ and its transpose $A^\top$ for each of the five primitives, distinguishing between independent and replicated downstream subgraphs. Let $m$ be the size of a single tensor or shard, $I_m$ the $m \times m$ identity matrix, and $\mathbf{1}_P \in \mathbb{R}^{P}$ the all-ones column vector.

1. **`Broadcast` $\leftrightarrow$ `Reduce(Sum)` (and `Copy` $\leftrightarrow$ `AllReduce(Sum)`)**
   - `Broadcast` copies the root tensor $\mathbf{x}_{\mathrm{root}} \in \mathbb{R}^m$ to all $P$ ranks, giving $A = \mathbf{1}_P \otimes I_m = [I_m, \dots, I_m]^\top$.
   - Its transpose is $A^\top = \mathbf{1}_P^\top \otimes I_m = [I_m, \dots, I_m]$, meaning $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_{\mathrm{root}}} = \sum_{r=0}^{P-1} \mathbf{g}_r$. Summing gradients from all ranks onto the root corresponds to **`Reduce(Sum)`**. Conversely, the backward of `Reduce(Sum)` is **`Broadcast`**.
   - When each rank already holds an identical copy of $\mathbf{x}$ (for example, `_CopyToModelParallelRegion` upon entering a Megatron tensor-parallel region), the forward pass does no communication (local `Identity`), yet each rank executes a different downstream branch. The backward pass must sum the partial gradients from all $P$ branches and synchronize them back to every rank, which is **`AllReduce(Sum)`**.

2. **`AllReduce(Sum)`: Distinguishing Independent vs. Replicated Downstream Branches**
   - `AllReduce(Sum)` sums inputs across all ranks and distributes the result to every rank: $\mathbf{y}_r = \sum_{j=0}^{P-1} \mathbf{x}_j$. Its block matrix is $A = (\mathbf{1}_P \mathbf{1}_P^\top) \otimes I_m$, which is symmetric ($A^\top = A$).
   - **Case A (independent downstream branches)**: If each rank runs a distinct downstream subgraph on $\mathbf{y}_r$ (for example, computing a local loss $\mathcal{L}_r(\mathbf{y}_r)$ toward $\mathcal{L} = \sum_r \mathcal{L}_r$), the incoming gradients $\mathbf{g}_r$ differ across ranks. Since $A^\top = A$, the backward pass must run another **`AllReduce(Sum)`** to obtain $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \sum_{r=0}^{P-1} \mathbf{g}_r$.
   - **Case B (replicated downstream, Megatron TP)**: At the exit of a tensor-parallel block, `AllReduce(Sum)` produces identical replicas of the same logical variable $\mathbf{y}$ across all $P$ GPUs. The replicated downstream LayerNorm or residual addition produces the same total gradient $\mathbf{g}_{\mathrm{global}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}}$ on every rank. Because the derivative of $\mathbf{y} = \sum_j \mathbf{x}_j$ with respect to local input $\mathbf{x}_i$ is $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \mathbf{g}_{\mathrm{global}} \cdot I_m = \mathbf{g}_{\mathrm{global}}$, each rank already holds the complete $\mathbf{g}_{\mathrm{global}}$ locally. The backward pass is a zero-communication pass-through (**`Identity`**). Running another `AllReduce(Sum)` here would erroneously scale the gradients by $P$.

3. **`AllGather` $\leftrightarrow$ `ReduceScatter(Sum)` (or `Split` under Replicated Downstream)**
   - `AllGather` concatenates per-rank shards $\mathbf{x}_i \in \mathbb{R}^m$ into the full tensor $\mathbf{y}_r = [\mathbf{x}_0; \dots; \mathbf{x}_{P-1}] \in \mathbb{R}^{Pm}$ on every rank, with block matrix $A = \mathbf{1}_P \otimes I_{Pm}$.
   - Its transpose is $A^\top = \mathbf{1}_P^\top \otimes I_{Pm}$. Partitioning rank $r$'s downstream gradient into chunks $\mathbf{g}_r = [\mathbf{g}_{r,0}; \dots; \mathbf{g}_{r,P-1}]$, the input gradient needed by rank $i$ is:
     $$
     \frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \sum_{r=0}^{P-1} \mathbf{g}_{r,i}
     $$
     Summing the $i$-th chunk across all ranks and placing the result on rank $i$ is **`ReduceScatter(Sum)`**.
   - Here too, downstream replication matters: if `AllGather` feeds into diverging computation such as tensor-parallel linear layers (so each rank's $\mathbf{g}_r$ is a partial contribution), the backward pass must execute **`ReduceScatter(Sum)`**. If the downstream computation is fully replicated across all ranks (so every rank already receives the identical full gradient $\mathbf{g}_{\mathrm{global}}$), the backward pass only slices out chunk $i$ locally (**`Split`**) with zero communication.

4. **`ReduceScatter(Sum)` $\leftrightarrow$ `AllGather`**
   - The forward block matrix of `ReduceScatter(Sum)` is $A = \mathbf{1}_P^\top \otimes I_{Pm}$, the exact transpose of `AllGather`.
   - Taking the transpose yields $A^\top = \mathbf{1}_P \otimes I_{Pm}$: each rank holds a sharded gradient $\mathbf{g}_i \in \mathbb{R}^m$, and the backward pass concatenates them into $[\mathbf{g}_0; \dots; \mathbf{g}_{P-1}]$ across all ranks, which is **`AllGather`**.

5. **`All-to-All` $\leftrightarrow$ Inverse `All-to-All` (Self-Dual)**
   - Split rank $r$'s local tensor into $P$ slices $[\mathbf{x}_{r,0}; \dots; \mathbf{x}_{r,P-1}]$. Forward `All-to-All` sends $\mathbf{x}_{r,j}$ to slot $r$ on rank $j$, so the output satisfies $\mathbf{y}_{j,r} = \mathbf{x}_{r,j}$.
   - Stacking all ranks into a global vector, this operation is a block permutation matrix $\Pi$ (equivalent to transposing a $P \times P$ block matrix, $Y = X^\top$). Permutation matrices are orthogonal: $\Pi^\top = \Pi^{-1}$.
   - For uniform splits, $\Pi$ is an involution ($\Pi^2 = I$), so the backward pass simply runs the exact same **`All-to-All`**. For uneven splits (`all_to_all_v`, common in MoE routing or non-divisible head counts), $\Pi^\top = \Pi^{-1}$ means swapping the forward `input_split_sizes` and `output_split_sizes` before issuing another **`All-to-All`**.

![Linear adjoint duality of distributed collectives, 4-rank sharding layouts, and per-rank Ring send volume comparison](./assets/collective-autograd-duality-matrix.svg)

### 2.2 Per-Rank Send Volume Formulas and Accounting Conventions

Before estimating collective communication time, two accounting conventions must be fixed—otherwise results easily end up off by a factor of $P$ or $2$:

1. **Traffic accounting**: NVLink, InfiniBand, and RoCE are full-duplex interconnects where send and receive proceed concurrently. In practice, bandwidth time is computed from the **per-rank unidirectional send volume $V_{\mathrm{send}}$**: $T_{\mathrm{bw}} = V_{\mathrm{send}} / B_{\mathrm{link}}$ (matching NCCL's `busbw` convention).
2. **Tensor scale accounting**: Distinguish between the **global unsharded tensor size $M$** and the **per-rank local tensor size $S_{\mathrm{local}}$**. In `AllGather`, `ReduceScatter`, and `AllReduce`, the full tensor size is $M$ and each shard has size $m = M/P$. In `All-to-All`, if each rank starts with a local tensor of size $S_{\mathrm{local}}$ and splits it into $P$ pieces, it only sends $P - 1$ of those pieces to other ranks, so the per-rank send volume is $\frac{P-1}{P} S_{\mathrm{local}}$.

Under Ring (or bandwidth-optimal pipelined) algorithms, the per-rank send volumes for the five primitives are:

| Collective Primitive | Input / Output (per rank) | Per-Rank Send Volume $V_{\mathrm{send}}$ (exact) | $P \to \infty$ Limit | Relative Multiple (same $M$ basis) | $M = 1\text{ GiB}, P = 8$ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `AllGather` | $M/P \to M$ | $\dfrac{P-1}{P} M$ | $M$ | $1\times$ | $896\text{ MiB}$ |
| `ReduceScatter` | $M \to M/P$ | $\dfrac{P-1}{P} M$ | $M$ | $1\times$ | $896\text{ MiB}$ |
| `AllReduce` | $M \to M$ | $2 \cdot \dfrac{P-1}{P} M$ | $2M$ | $2\times$ | $1792\text{ MiB}$ |
| `Broadcast` / `Reduce` | root $M$ / all $M$ | $\approx \dfrac{P-1}{P} M$ (pipelined large msg) | $\approx M$ | $1\times$ | $\approx 896\text{ MiB}$ |
| `All-to-All` (general) | $S_{\mathrm{local}} \to S_{\mathrm{local}}$ | $\dfrac{P-1}{P} S_{\mathrm{local}}$ | $S_{\mathrm{local}}$ | — | — |
| `All-to-All` (global $M$ sharded, $S_{\mathrm{local}} = M/P$) | $M/P \to M/P$ | $\dfrac{P-1}{P^2} M$ | $M/P \to 0$ | $1/P$ | $112\text{ MiB}$ |

> [!WARNING] Two Common Formula Mistakes
> 1. **Dropping the factor of $2$ in `AllReduce`**: Ring-AllReduce consists of one `ReduceScatter` (sending $\frac{P-1}{P}M$) followed by one `AllGather` (sending $\frac{P-1}{P}M$), so the total per-rank send volume is $2\frac{P-1}{P}M$, not $\frac{P-1}{P}M$.
> 2. **Algorithmic assumptions behind `Broadcast` / `Reduce`**: Under a naive binomial tree, the root sends $\lceil \log_2 P \rceil M$—latency is $O(\log_2 P)$ but root bandwidth bottlenecks. For large tensors, libraries such as NCCL use double binary tree pipelining or Scatter + AllGather (Van de Geijn's algorithm), reducing effective per-rank send volume to $\frac{P-1}{P}M$–$M$.

Once $P \ge 8$, $\frac{P-1}{P}$ is already $0.875$ ($0.9375$ at $P=16$ and $0.984$ at $P=64$). Consequently, per-rank send volumes for `AllReduce`, `AllGather`, and `ReduceScatter` quickly saturate near $2M$ or $M$, and increasing parallelism does not amortize per-GPU traffic. Only when the input is already sharded across $P$ ranks ($S_{\mathrm{local}} = M/P$) and transformed by `All-to-All` does per-rank send volume $\frac{P-1}{P^2}M$ scale down as $1/P$.

---

## 3. Communication Duals for TP and TP+SP in Megatron-LM

### 3.1 Inventory of Communication Operators in Megatron-LM `mappings.py`

Upstream `NVIDIA/Megatron-LM` (`megatron/core/tensor_parallel/mappings.py`, commit `750f75b`) wraps the forward-backward pairs derived in Section 2 into the following `torch.autograd.Function` classes:

| Autograd Class | `forward` Op | `backward` Op | Usage Site |
| :--- | :--- | :--- | :--- |
| `_CopyToModelParallelRegion` (op $f$) | `Identity` (zero comm) | `AllReduce(Sum)` | Entering column-parallel layers (`QKV`, `fc1`) under pure TP |
| `_ReduceFromModelParallelRegion` (op $g$) | `AllReduce(Sum)` | `Identity` (zero comm) | Exiting row-parallel layers (`W_O`, `fc2`) under pure TP |
| `_ScatterToModelParallelRegion` | Local last-dim `Split` | Last-dim `AllGather` | Splitting full tensor into row-parallel layers |
| `_GatherFromModelParallelRegion` | Last-dim `AllGather` | Local last-dim `Split` | Gathering column-parallel output for replicated downstream |
| `_ScatterToSequenceParallelRegion` | Local first-dim `Split` | First-dim `AllGather` | Entering a sequence-parallel region |
| `_GatherFromSequenceParallelRegion` | First-dim `AllGather` | `ReduceScatter` or `Split` | Entering column-parallel layers under TP+SP (controlled by `tensor_parallel_output_grad`) |
| `_ReduceScatterToSequenceParallelRegion` | First-dim `ReduceScatter(Sum)` | First-dim `AllGather` | Exiting row-parallel layers under TP+SP |
| `_AllGatherFromTensorParallelRegion` | Last-dim `AllGather` | Last-dim `ReduceScatter(Sum)` | Gathering within a TP group when downstream branches diverge |
| `_AllToAll` | `all_to_all_single` | `all_to_all_single` with swapped split lists | MoE token dispatch and `sp2hp` / `hp2sp` reshuffling |

Below are four representative classes from `mappings.py`. `_GatherFromSequenceParallelRegion` uses `tensor_parallel_output_grad` to distinguish replicated vs. diverging downstream computation, while `_AllToAll` swaps `input_split_sizes` and `output_split_sizes` when splits are uneven:

```python title="megatron/core/tensor_parallel/mappings.py (commit 750f75b)"
class _CopyToModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return input_

    @staticmethod
    def backward(ctx, grad_output):
        return _reduce(grad_output, ctx.group), None


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group, ordered=False):
        if ordered:
            return ordered_all_reduce(input_, group)
        return _reduce(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input_,
        group,
        tensor_parallel_output_grad=True,
        output_split_sizes=None,
        use_global_buffer=False,
    ):
        ctx.tensor_parallel_output_grad = tensor_parallel_output_grad
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.use_global_buffer = use_global_buffer
        return _gather_along_first_dim(input_, group, output_split_sizes, use_global_buffer)

    @staticmethod
    def backward(ctx, grad_output):
        # When downstream is in a TP region, each rank holds partial gradients -> ReduceScatter;
        # when downstream is replicated, all ranks hold identical gradients -> local Split.
        if ctx.tensor_parallel_output_grad:
            grad_input = _reduce_scatter_along_first_dim(
                grad_output, ctx.group, ctx.output_split_sizes, ctx.use_global_buffer
            )
        else:
            assert ctx.output_split_sizes is None
            grad_input = _split_along_first_dim(grad_output, ctx.group)
        return grad_input, None, None, None, None


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input, output_split_sizes, input_split_sizes, use_nccl_stream=False):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.use_nccl_stream = use_nccl_stream
        if group.size() == 1:
            return input
        input = input.contiguous()
        if output_split_sizes is None:
            output = torch.empty_like(input)
        else:
            output = input.new_empty(
                size=[sum(output_split_sizes)] + list(input.size()[1:]),
                dtype=input.dtype,
                device=torch.cuda.current_device(),
            )
        torch.distributed.all_to_all_single(
            output,
            input,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return output

    @staticmethod
    def backward(ctx, *grad_output):
        return (
            None,
            _AllToAll.apply(
                ctx.group,
                *grad_output,
                ctx.input_split_sizes,
                ctx.output_split_sizes,
                ctx.use_nccl_stream,
            ),
            None,
            None,
            None,
        )
```

### 3.2 Forward and Backward Placement of the 4 `AllReduce` Calls per Layer in Pure TP

In pure tensor parallelism (Shoeybi et al., `arXiv:1909.08053`), each Transformer layer consists of an Attention sub-block and an MLP sub-block. Each sub-block pairs a **column-parallel linear layer** (weights split along the output dimension, $W = [W_0, \dots, W_{P-1}]$) directly with a **row-parallel linear layer** (weights split along the input dimension, $W = [W_0; \dots; W_{P-1}]$):

- **Column-parallel layers (`QKV`, `MLP fc1`)**: Every rank holds a full replica of input $X$, passes it through operator $f$ (`_CopyToModelParallelRegion`), and computes the local output $Y_i = X W_i$.
  - Forward: $f$ is `Identity` (**0 collectives**).
  - Backward: The total input gradient is $\frac{\partial \mathcal{L}}{\partial X} = \sum_{i=0}^{P-1} \frac{\partial \mathcal{L}}{\partial Y_i} W_i^\top$. After each rank computes its local term $\frac{\partial \mathcal{L}}{\partial Y_i} W_i^\top$, $f$'s backward triggers **1 `AllReduce(Sum)`**.
- **Row-parallel layers (`W_O`, `MLP fc2`)**: Input $X_i$ is already sharded along the hidden dimension; each rank computes the partial product $Z_i = X_i W_i$, and operator $g$ (`_ReduceFromModelParallelRegion`) sums them to produce $Y = \sum_i Z_i$.
  - Forward: $g$ triggers **1 `AllReduce(Sum)`**.
  - Backward: Every rank receives the same downstream total gradient $\frac{\partial \mathcal{L}}{\partial Y}$. $g$'s backward is `Identity` (**0 collectives**), and each rank directly computes its own sharded input gradient $\frac{\partial \mathcal{L}}{\partial X_i} = \frac{\partial \mathcal{L}}{\partial Y} W_i^\top$ and weight gradient $\frac{\partial \mathcal{L}}{\partial W_i} = X_i^\top \frac{\partial \mathcal{L}}{\partial Y}$.

Combining Attention and MLP, pure TP communication per layer breaks down as follows:

| Submodule | Linear Sharding | Forward Comm | Backward Comm |
| :--- | :--- | :--- | :--- |
| `QKV Linear` | Column Parallel ($f$ at entry) | None (`Identity`) | **1 × `AllReduce`** ($f$ backward) |
| `Attention W_O` | Row Parallel ($g$ at exit) | **1 × `AllReduce`** ($g$ forward) | None (`Identity`) |
| `MLP fc1` | Column Parallel ($f$ at entry) | None (`Identity`) | **1 × `AllReduce`** ($f$ backward) |
| `MLP fc2` | Row Parallel ($g$ at exit) | **1 × `AllReduce`** ($g$ forward) | None (`Identity`) |

A common misconception is that row-parallel layers run `AllReduce` in both forward and backward passes while column-parallel layers never communicate. Checking $f$ and $g$ shows the actual split: **the 2 forward `AllReduce` calls fire at the exit of row-parallel layers ($g$), while the 2 backward `AllReduce` calls fire at the entry of column-parallel layers ($f$)**. That totals 4 `AllReduce` calls per layer, with per-rank send volume:

$$
V_{\mathrm{send}}^{\mathrm{TP}} = 4 \times 2 \cdot \frac{P-1}{P} M = 8 \cdot \frac{P-1}{P} M
$$

### 3.3 Replacing `AllReduce` with `AllGather` and `ReduceScatter` in TP+SP

In pure TP, LayerNorm, Dropout, and residual additions live outside the TP region, so every GPU stores full-sequence replicas of their activations—memory that does not shrink as $P$ increases.

Megatron-LM (`arXiv:2205.05198`) introduces Sequence Parallelism (SP) coupled to TP: because LayerNorm and Dropout are token-wise operations, their activations can be split evenly across $P$ GPUs along the sequence dimension $N$ without changing numerical results. To connect with the column-parallel and row-parallel linear layers inside, TP+SP replaces the boundary operator pair:

- **Entering column-parallel layers**: replace $f$ (`Identity` / `AllReduce`) with `_GatherFromSequenceParallelRegion` (forward **`AllGather`**, backward **`ReduceScatter`**).
- **Exiting row-parallel layers**: replace $g$ (`AllReduce` / `Identity`) with `_ReduceScatterToSequenceParallelRegion` (forward **`ReduceScatter`**, backward **`AllGather`**).

Using the formulas from Section 2.2, **TP+SP has the exact same total communication volume as pure TP**. Each Transformer layer runs 2 `AllGather` + 2 `ReduceScatter` in forward and 2 `ReduceScatter` + 2 `AllGather` in backward, giving per-rank send volume:

$$
V_{\mathrm{send}}^{\mathrm{TP+SP}} = (4 + 4) \times \frac{P-1}{P} M = 8 \cdot \frac{P-1}{P} M = V_{\mathrm{send}}^{\mathrm{TP}}
$$

What TP+SP saves is activation memory. Letting $b$ be micro-batch size, $s$ sequence length, $h$ hidden dimension, and $a$ attention head count, under standard BF16 (2-byte) activation accounting (`arXiv:2205.05198`, Table 1):

- **No parallelism (single GPU)**: $sbh\left(34 + 5\frac{as}{h}\right)$ bytes.
- **Pure TP (degree $P$)**: $sbh\left(10 + \frac{24}{P} + 5\frac{as}{hP}\right)$ bytes, where the unsharded $10sbh$ term comes from replicated inputs/outputs of two LayerNorms and two Dropout masks.
- **TP+SP (degree $P$)**: $sbh\left(\frac{34}{P} + 5\frac{as}{hP}\right)$ bytes, sharding all intra-layer activations by $1/P$ (including the linear activations that dominate once FlashAttention removes the $5as/(hP)$ term) with zero increase in total communication volume.

However, Megatron SP is strictly tied to TP and must `AllGather` the full sequence before every attention layer. Its per-rank forward send volume per layer stays fixed at $4\frac{P-1}{P} M \approx 4Nd$ (for $b=1$, $M=Nd$) and **does not decrease as GPU count $P$ grows**. When sequence length $N$ reaches hundreds of thousands of tokens, this $O(N)$ per-GPU communication cost directly degrades throughput.

---

## 4. DeepSpeed-Ulysses: Sequence Parallelism via Two `All-to-All` Swaps

### 4.1 Dimension Transposition Between Sequence Sharding and Head Sharding

DeepSpeed-Ulysses (Jacobs et al., `arXiv:2309.14509`) avoids tensor-parallel weight sharding altogether and exploits the two complementary dependency axes of standard multi-head attention (MHA):

- **Token-wise operators** (LayerNorm, QKV linear projections, $W_O$ output projection, MLP, residual connections): independent across tokens, but require the full hidden dimension $d$; naturally sharded along the sequence axis so each GPU holds $[B, N/P, d]$.
- **Core Attention** ($\operatorname{softmax}(QK^\top / \sqrt{d_h}) V$): independent across attention heads, but each head needs the full sequence length $N$; naturally sharded along the head axis so each GPU holds $[B, N, H/P, d_h]$.

Switching a rank's local tensor from sequence-sharded $[B, N/P, H, d_h]$ to head-sharded $[B, N, H/P, d_h]$ is a single cross-rank dimension transpose—**`All-to-All`**. Once local attention finishes, a second inverse **`All-to-All`** converts $[B, N, H/P, d_h]$ back to $[B, N/P, H, d_h]$ for local $W_O$ and MLP execution.

### 4.2 Forward/Backward Tensor Shapes and DeepSpeed Source Implementation

Taking $P = 4$ GPUs, batch size $B$, global sequence length $N$, total heads $H$, and head dimension $d_h$ ($d = H d_h$), one Attention layer runs through the following forward and backward steps:

1. **Local QKV projection**: Each GPU holds an input slice $X_{\mathrm{local}} \in \mathbb{R}^{B \times (N/P) \times d}$ and full weights $W_Q, W_K, W_V$ (weights can still be sharded orthogonally with ZeRO / FSDP), producing local $Q, K, V \in \mathbb{R}^{B \times (N/P) \times H \times d_h}$.
2. **First `All-to-All` (Sequence-sharded $\to$ Head-sharded)**: Scatters along the head dimension (`scatter_idx = 2`) and gathers along the sequence dimension (`gather_idx = 1`). Afterward, every GPU holds the **full sequence** for $H/P$ heads: $Q', K', V' \in \mathbb{R}^{B \times N \times (H/P) \times d_h}$.
3. **Local FlashAttention**: Each GPU already owns the entire sequence for its assigned heads, so it calls standard single-GPU FlashAttention or SDPA with **zero communication inside the attention kernel**, producing $O' \in \mathbb{R}^{B \times N \times (H/P) \times d_h}$.
4. **Second `All-to-All` (Head-sharded $\to$ Sequence-sharded)**: Scatters along the sequence dimension (`scatter_idx = 1`) and gathers along the head dimension (`gather_idx = 2`), restoring $O_{\mathrm{local}} \in \mathbb{R}^{B \times (N/P) \times H \times d_h}$, which flattens to $[B, N/P, d]$ for local $W_O$ and MLP.
5. **Backward pass (`_SeqAllToAll` self-dual index swap)**: By the block-permutation transpose property in Section 2.1, the backward pass first runs `All-to-All` on $\mathrm{d}O_{\mathrm{local}}$ (swapping `scatter_idx` and `gather_idx` to move gradients from sequence-sharded back to head-sharded), runs local FlashAttention backward to compute $\mathrm{d}Q', \mathrm{d}K', \mathrm{d}V'$, and then runs an inverse `All-to-All` on each of the three to restore sequence-sharded gradients $\mathrm{d}Q, \mathrm{d}K, \mathrm{d}V$ for the QKV projections.

![DeepSpeed-Ulysses 4-rank forward and backward All-to-All layout transitions and USP communication volume comparison](./assets/deepspeed-ulysses-alltoall-flow.svg)

Upstream `deepspeedai/DeepSpeed` (`deepspeed/sequence/layer.py`, commit `d37cb28`) implements this flow via `_SeqAllToAll` and `DistributedAttention`, while handling two GQA edge cases: first, partitioning by `num_kv_heads` instead of query heads so each query head stays co-located with its KV head on the same rank; second, automatically falling back to `uneven_heads_all2all` (built on uneven `all_to_all_single`) when `num_kv_heads >= P` is not evenly divisible by $P$:

```python title="deepspeed/sequence/layer.py (commit d37cb28)"
class _SeqAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        group,
        input,
        scatter_idx,
        gather_idx,
        batch_dim_idx,
        stream=None,
        handle=None,
        type=None,
        is_fwd=True,
        num_kv_heads=None,
    ):
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        ctx.batch_dim_idx = batch_dim_idx
        ctx.stream = stream
        ctx.handle = handle
        ctx.type = type
        # Resolve and cache num_kv_heads during forward scatter for reuse in backward swap
        num_kv_heads = _resolve_kv_heads(
            input, scatter_idx, dist.get_world_size(group), num_kv_heads
        )
        ctx.num_kv_heads = num_kv_heads
        return single_all_to_all(
            input,
            scatter_idx,
            gather_idx,
            batch_dim_idx,
            group,
            async_op=False,
            num_kv_heads=num_kv_heads,
        )

    @staticmethod
    def backward(ctx, *grad_output):
        # Swap scatter_idx and gather_idx to perform the inverse All-to-All
        return (
            None,
            _SeqAllToAll.apply(
                ctx.group,
                *grad_output,
                ctx.gather_idx,
                ctx.scatter_idx,
                ctx.batch_dim_idx,
                ctx.stream,
                ctx.handle,
                ctx.type,
                False,
                ctx.num_kv_heads,
            ),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class DistributedAttention(torch.nn.Module):
    def forward(self, query, key, value, batch_dim_idx, *args, **kwargs):
        # Under GQA, partition by KV heads so every Q head lands on the same rank as its KV head
        num_kv_heads = self.num_kv_heads if self.num_kv_heads is not None else key.shape[2]

        # First All-to-All: [B, N/P, H, d_h] -> [B, N, H/P, d_h]
        q = _SeqAllToAll.apply(
            self.spg, query, self.scatter_idx, self.gather_idx,
            batch_dim_idx, None, None, "q", True, num_kv_heads,
        )
        k = _SeqAllToAll.apply(
            self.spg, key, self.scatter_idx, self.gather_idx,
            batch_dim_idx, None, None, "k", True, num_kv_heads,
        )
        v = _SeqAllToAll.apply(
            self.spg, value, self.scatter_idx, self.gather_idx,
            batch_dim_idx, None, None, "v", True, num_kv_heads,
        )

        # Local full-sequence Attention with zero internal communication
        context = self.local_attn(q, k, v, *args, **kwargs)

        # Second All-to-All: [B, N, H/P, d_h] -> [B, N/P, H, d_h]
        return _SeqAllToAll.apply(
            self.spg, context, self.gather_idx, self.scatter_idx,
            batch_dim_idx, None, None, "o", True, num_kv_heads,
        )
```

### 4.3 Per-Rank Communication Volume: $1/P$ Scaling Under MHA and GQA

Set $B = 1$ and global sequence activation size $M = N d$. Before the first `All-to-All`, each GPU holds a local tensor of size $S_{\mathrm{local}} = \frac{N}{P} d$.

- **Standard MHA ($H_q = H_{kv} = H$, $d = H d_h$)**: Forward runs `All-to-All` on four tensors—$Q, K, V$ (three tensors) and $O$ (one tensor)—giving a per-rank send volume of:
  $$
  V_{\mathrm{send, fwd}}^{\mathrm{Ulysses\text{-}MHA}} = 4 \cdot \frac{P-1}{P} \cdot \frac{N d}{P} = 4 \cdot \frac{P-1}{P^2} N d \approx \frac{4 N d}{P}
  $$
  The backward pass transfers the symmetric four tensors $\mathrm{d}O, \mathrm{d}Q, \mathrm{d}K, \mathrm{d}V$, totaling roughly $\frac{8Nd}{P}$ across forward and backward.
- **Comparison with Megatron TP+SP**: Each layer in TP+SP runs 2 `AllGather` + 2 `ReduceScatter` in forward, sending $4 \frac{P-1}{P} N d \approx 4Nd$ per rank. Ulysses sends $P\times$ less traffic per GPU than Megatron TP+SP; **when sequence length $N$ and GPU count $P$ scale up in proportion, Ulysses keeps per-GPU communication volume constant**.
- **GQA ($H_q$ query heads, $H_{kv}$ KV heads, group ratio $g = H_q / H_{kv}$, $d_{kv} = H_{kv} d_h = d/g$)**:
  - When $P \le H_{kv}$, no KV replication is needed; each rank holds local $K$ or $V$ of size $\frac{N d_{kv}}{P}$, dropping forward send volume to:
    $$
    V_{\mathrm{send, fwd}}^{\mathrm{Ulysses\text{-}GQA}} = \left(2 + \frac{2}{g}\right) \frac{P-1}{P^2} N d
    $$
  - When $P > H_{kv}$ (while still $P \le H_q$), assigning at least one complete KV head to every GPU requires replicating each KV head $P / H_{kv}$ times prior to communication. After replication, each GPU holds $P$ logical KV heads over an $N/P$ sequence slice—a fixed size of $N d_h$. The send volume for $K$ and $V$ becomes $2 \frac{P-1}{P} N d_h$, which **no longer shrinks with $P$** and approaches $2 N d_h$ as $P$ grows.

### 4.4 Head-Count Ceiling, Cross-Node Congestion, and 2D Hybrid USP

In multi-node ultra-long-context training, Ulysses runs into three practical constraints:

1. **Attention head-count ceiling and GQA limits**: Because Ulysses keeps each head dimension $d_h$ intact, parallelism cannot exceed the number of query heads ($P \le H_q$). Modern models predominantly use GQA (e.g., $H_{kv} = 8$); once $P > H_{kv}$, an implementation either rejects the configuration via an assertion (as in DeepSpeed `DistributedAttention`'s `num_kv_heads >= seq_world_size`) or replicates KV heads, eroding the bandwidth advantage.
2. **Cross-node `All-to-All` network congestion**: A single `All-to-All` across $P$ GPUs generates $P(P-1)$ concurrent point-to-point flows. Inside an 8-GPU NVSwitch node, full-mesh high bisection bandwidth keeps efficiency close to line rate. Across nodes over InfiniBand or RoCE, each slice shrinks to $N d_h / P^2$, and small-message overhead plus many-to-one incast congestion drag down effective bandwidth.
3. **Limited communication-computation overlap**: Ring Attention (`arXiv:2310.01889`) circulates $K, V$ blocks step by step around a ring so each P2P transfer overlaps with FlashAttention on the current block. Ulysses's two `All-to-All` calls sit directly on the critical path before and after Attention, leaving room only for partial overlap via multiple streams and backward hooks (hiding `dq` / `dk` communication behind linear weight-gradient GEMMs).

To bypass both the head-count ceiling and cross-node congestion, **USP (Unified Sequence Parallelism, `arXiv:2405.07719`, open-source implementation `feifeibear/long-context-attention`)** factors the context-parallel domain into a 2D mesh $P = P_u \times P_r$:

- **Inner dimension $P_u$ (intra-node NVLink) runs Ulysses**: Set $P_u \le H_{kv}$ (typically the intra-node GPU count, such as $4$ or $8$), saturating NVSwitch bandwidth for `All-to-All` without triggering KV replication.
- **Outer dimension $P_r = P / P_u$ (cross-node IB / RoCE) runs Ring Attention**: Only cross-node links run ring P2P transfers, avoiding cross-node `All-to-All` congestion while hiding cross-node KV transfers behind FlashAttention compute.

In `feifeibear/long-context-attention`, `LongContextAttention.forward` (`yunchang/hybrid/attn_layer.py`, commit `72df7da`) chains both axes in three steps: call `SeqAllToAll4D` over `ulysses_pg` to transpose sequence shards into local head slices, invoke `ring_attn_fn(..., group=self.ring_pg)`, and call the inverse `SeqAllToAll4D` over `ulysses_pg` to restore the layout. Per-rank forward send volume splits cleanly across intra-node and cross-node fabrics:

- **Intra-node Ulysses (`All-to-All`)**: $\left(2 + \frac{2}{g}\right) \frac{P_u - 1}{P_u} \cdot \frac{N d}{P}$
- **Cross-node Ring (P2P)**: During the Ring phase, each GPU holds $N/P_r$ sequence tokens and $H_{kv}/P_u$ KV heads (block size $\frac{N d_{kv}}{P}$), passing $K$ and $V$ over $P_r - 1$ steps for a send volume of $2 (P_r - 1) \frac{N d_{kv}}{P} = 2 \frac{P_r - 1}{P_r} \cdot \frac{N d_{kv}}{P_u}$.

The table below compares all four schemes for one Attention layer ($g = H_q / H_{kv}$):

| Parallel Scheme | Per-Rank Forward Send $V_{\mathrm{send, fwd}}$ | Per-Rank Backward Send $V_{\mathrm{send, bwd}}$ | Scaling with $P$ | Degree Limit & GQA Sensitivity | Overlap & Topology Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Megatron TP+SP | $4 \frac{P-1}{P} N d$ (full layer incl. MLP) | $4 \frac{P-1}{P} N d$ (full layer incl. MLP) | Approaches constant $4Nd$ | Bounded by $H_{kv}$ and per-GPU GEMM efficiency | Needs high intra-node bandwidth and async overlap |
| DeepSpeed-Ulysses | $\left(2 + \frac{2}{g}\right)\frac{P-1}{P^2} N d$ ($P \le H_{kv}$) | Same as forward | Decreases as $1/P$ | Hard cap $P \le H_q$; requires KV replication if $P > H_{kv}$ | Critical-path sync `All-to-All`; fits intra-node NVSwitch |
| Ring Attention | $2 \frac{P-1}{P} \frac{N d}{g}$ | $4 \frac{P-1}{P} \frac{N d}{g}$ (passes $K,V,\mathrm{d}K,\mathrm{d}V$) | Approaches constant $\frac{2Nd}{g}$ | No head-count cap; GQA cuts traffic by $g\times$ | Ring P2P overlaps Attention; fits cross-node IB |
| 2D USP ($P_u \times P_r$) | Intra-node $\left(2+\frac{2}{g}\right)\frac{P_u-1}{P_u}\frac{Nd}{P}$<br>Cross-node $2\frac{P_r-1}{P_r}\frac{Nd}{g P_u}$ | Intra-node same as fwd<br>Cross-node $4\frac{P_r-1}{P_r}\frac{Nd}{g P_u}$ | Intra-node $1/P$; cross-node $1/(g P_u)$ | $P_u \le H_{kv}$; no cap on $P_r$ | Intra-node NVLink; cross-node P2P overlaps compute |

---

## 5. Engineering Selection Criteria and Further Reading

### 5.1 Criteria for Selecting a Sequence-Parallel Strategy

Based on the per-rank communication formulas and cluster interconnect topology, long-context sequence parallelism can be selected as follows:

1. **Single-node scaling ($P \le 8$ and $P \le H_{kv}$)**: Use DeepSpeed-Ulysses directly. Intra-node NVSwitch provides congestion-free all-to-all bandwidth, per-rank volume and latency beat Ring Attention, and any single-GPU FlashAttention kernel (including varlen packing and sparse masks) works unmodified.
2. **Multi-node ultra-long context ($P > 8$ or $P > H_{kv}$)**: Use 2D USP, keeping $P_u$ within a node and no larger than $H_{kv}$ (e.g., $P_u = \min(8, H_{kv})$), and assign the remaining degree to the cross-node Ring axis $P_r = P / P_u$. If the model has very few KV heads (such as MQA with $H_{kv} = 1$ or $2$), degenerate directly to pure Ring Attention ($P_u = 1$) to avoid repeated KV replication.
3. **Domain alignment when stacking with TP, EP, and DP**: In 4D/5D hybrid parallelism, both TP and Ulysses rely on the high-bandwidth intra-node domain. When enabling TP and Ulysses on the same node, satisfy $\mathrm{TP} \times P_u \le \text{GPUs per node}$, and ensure the remaining KV heads per GPU after TP sharding satisfy $H_{kv} / \mathrm{TP} \ge P_u$.

### 5.2 Related Articles

- **Downstream CP memory boundaries and dual-layout alignment**: After enabling Ulysses or Zigzag Ring CP, running `AllGather` directly on `[S, V]` logits after the LM head cancels out CP's memory savings; see [LogP Memory Optimization Under Context Parallelism and Sequence Packing: Compute-Then-Gather and Alignment Boundaries](/post/verl-cp-packing-logp-memory-opt).
- **`All-to-All` and dual DeviceMesh topology in MoE expert parallelism**: Beyond sequence parallelism, `All-to-All` also drives MoE token dispatch; for an analysis with Megatron's dual parallel meshes, see [MoE Parallelism with TP Extend EP and Independent ETP: From Arithmetic Intensity Degradation to Dual DeviceMesh Topology](/post/moe-tp-extend-ep-parallel-design).
- **Debugging collective gradient synchronization**: When distributed training exhibits missed gradient synchronization or abnormal Grad Norm behavior, see [Root-Cause Analysis and Mathematical Proof of Grad Norm Scaling with DP in Non-PP Megatron](/post/megatron-non-pp-grad-norm-dp-scaling-debug).

---

## References

1. Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, Bryan Catanzaro. **[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)**. arXiv:1909.08053, 2019. — Introduces alternating column- and row-parallel tensor partitioning along with the conjugate operator pair $f / g$.
2. Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, Bryan Catanzaro. **[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)**. arXiv:2205.05198, 2022. — Proposes TP-coupled Sequence Parallelism, decomposing `AllReduce` into `AllGather` and `ReduceScatter`, and derives per-layer activation memory formulas.
3. Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He. **[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)**. arXiv:2309.14509, 2023. — Introduces sequence parallelism based on two `All-to-All` dimension transposes, reducing per-GPU communication volume to $O(N/P)$.
4. Hao Liu, Matei Zaharia, Pieter Abbeel. **[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)**. arXiv:2310.01889, 2023. — Proposes long-context attention parallelism via ring P2P KV passing overlapped with compute.
5. Jiarui Fang, Shangchun Zhao. **[USP: A Unified Sequence Parallelism Approach for Long Context Generative AI](https://arxiv.org/abs/2405.07719)**. arXiv:2405.07719, 2024. — Proposes a 2D hybrid sequence-parallel framework combining Ulysses and Ring Attention to address GQA head limits and cross-node congestion.
6. NVIDIA. **[Megatron-LM: `megatron/core/tensor_parallel/mappings.py`](https://github.com/NVIDIA/Megatron-LM/blob/750f75b1ecdead7dcc210c370ff14bd2661f26b0/megatron/core/tensor_parallel/mappings.py)**. GitHub (commit `750f75b`), 2026-12-20. — Verifies all TP/SP `torch.autograd.Function` forward/backward collective implementations and `_AllToAll` uneven-split swapping logic.
7. DeepSpeed Team. **[DeepSpeed: `deepspeed/sequence/layer.py`](https://github.com/deepspeedai/DeepSpeed/blob/d37cb2876bc05f8f8fb4d041b522aefbe3d9202a/deepspeed/sequence/layer.py)**. GitHub (commit `d37cb28`), 2026-12-18. — Verifies `_SeqAllToAll` index swapping, `DistributedAttention` GQA constraints, and `torch.compile` custom collective operator registration.
8. Jiarui Fang et al. **[long-context-attention (yunchang): `yunchang/hybrid/attn_layer.py` & `yunchang/comm/all_to_all.py`](https://github.com/feifeibear/long-context-attention/blob/72df7da9421a71f26db57a3f53c5aaafdede03bb/yunchang/hybrid/attn_layer.py)**. GitHub (commit `72df7da`), 2026-11-26. — Verifies the 2D USP hybrid sequence-parallel layer and `SeqAllToAll4D` implementation.
