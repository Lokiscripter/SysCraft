---
title: "Activation Checkpointing and Selective Recompute (SAC): Memory Ledger, Internals, and Distributed Co-Design"
subtitle: "From per-layer Transformer and MoE activation ledgers to PyTorch checkpoint internals, five recomputation granularities, distributed coupling traps, and CPU offload / NPU swap selection"
keywords: ["Activation Checkpointing", "Selective Recompute", "Memory Optimization", "PyTorch", "Megatron"]
summary: "In long-context Transformer and MoE training, intermediate activations often exhaust device HBM before weights and optimizer states do. Grounded in primary papers and upstream PyTorch, Megatron-Core, TorchTitan, and MindSpeed source code, this guide analyzes activation memory accounting, both PyTorch checkpoint paths, five recomputation strategies, distributed parallelism coupling, and quantitative boundaries between recomputation and async offload/swap."
sourceUpdated: "2026-12-28"
---

In large-scale Transformer and Mixture-of-Experts (MoE) training, parameters, gradients, and optimizer states shard cleanly across hundreds or thousands of devices via data-parallel sharding (ZeRO / FSDP2) and tensor parallelism (TP). Intermediate activations, by contrast, scale directly with sequence length $s$, micro-batch size $b$, layer count $L$, and the number of in-flight pipeline micro-batches. When context length grows from 4K to 32K or 128K, or when MoE top-$K$ routing multiplies intermediate widths, activations typically hit the HBM ceiling well before model weights.

Activation checkpointing (also called gradient checkpointing or rematerialization) discards selected forward activations and recomputes them on demand from saved boundary tensors during backpropagation. In practice, however, engineers rarely apply uniform full-layer recomputation blindly: full recomputation adds roughly $33\%$ compute overhead, and across modern architectures the ratio of "HBM bytes saved per extra FLOP spent" spans two to three orders of magnitude across operators. Choosing the right recomputation granularity, avoiding unintended communication duplication under FSDP2, EP, and PP, and drawing a quantitative boundary between recomputation and asynchronous offloading (CPU Offload / Ascend NPU Swap) directly determine both memory headroom and MFU.

> [!NOTE] Upstream Source Snapshots and Notation
> All framework mechanisms, configuration fields, and runtime behaviors in this guide are verified against upstream main-branch snapshots: [`pytorch/pytorch`](https://github.com/pytorch/pytorch) (`71e4e4f5`, 2026-12-27), [`NVIDIA/Megatron-LM`](https://github.com/NVIDIA/Megatron-LM) (`30968f9b`, 2026-12-25), [`pytorch/torchtitan`](https://github.com/pytorch/torchtitan) (`e57a7673`, 2026-12-27), and [`Ascend/MindSpeed`](https://github.com/Ascend/MindSpeed) (`b2d2e775`, 2026-12-26).
>
> Throughout the article: $s$ denotes sequence length, $b$ per-rank micro-batch size, $h$ hidden dimension, $a$ number of query attention heads, $d_{\text{ff}}$ FFN intermediate width, $L$ number of layers, $t$ tensor-parallel degree (TP), $p$ pipeline-parallel degree (PP), and $K$ active routed experts per token in MoE. Unless stated otherwise, memory is accounted in BF16/FP16 mixed precision (2 bytes per element).

---

## 1. Why Activation Memory Exhausts HBM Before Weights: Classic Ledger to Modern Architectures

### 1.1 Why Backpropagation Must Retain Intermediate Activations

Training memory comprises four primary components: model weights $P$, gradients $G$, optimizer states $O$, and saved forward activations $A$ (plus temporary workspaces and communication buffers $T$). Under standard BF16 mixed precision with FP32 master weights and AdamW, static per-parameter state totals roughly $18\Psi$ bytes (or $16\Psi$ bytes if gradients stay in BF16), and distributed optimizers or FSDP2 divide this static footprint across the data-parallel group.

Intermediate activations do not shrink as data-parallel degree increases. The requirement comes straight from the chain rule of automatic differentiation:

- **Linear projections must retain their inputs**: For $Y = X W$, the backward pass computes $\nabla_W \mathcal{L} = X^\top \nabla_Y \mathcal{L}$ and $\nabla_X \mathcal{L} = \nabla_Y \mathcal{L}\, W^\top$. While $W$ already lives in HBM, the input activation $X$ must stay resident from the forward pass until that layer's backward pass finishes computing $\nabla_W \mathcal{L}$.
- **Nonlinearities and normalizations require forward state**: Derivatives of SiLU, GeLU, and Softmax depend on forward pre-activations or output probabilities; LayerNorm and RMSNorm backward passes require both inputs and normalization statistics (mean and inverse standard deviation); Dropout requires the 1-byte forward mask.

Without checkpointing, activations produced by layer $1$ remain live across all $L$ forward layers and all $L$ backward layers. Total activation memory therefore grows as $\Theta(L \cdot b \cdot s \cdot h)$. Scaling out data parallelism shrinks per-rank static weights without changing per-rank $b$ or $s$, pushing dynamic activations to dominate total HBM usage.

### 1.2 Korthikanti (2022) Classic Formula and TP+SP Sharding

In *Reducing Activation Recomputation in Large Transformer Models* (`arXiv:2205.05198`), Korthikanti et al. derive the exact per-layer activation memory formula for a standard GPT-style Transformer block (MHA, $4h$ GeLU MLP, two LayerNorms, and Dropout; 16-bit activations and 1-byte dropout masks):

$$
M_{\text{layer}}^{\text{classic}} = sbh\left(34 + 5\frac{as}{h}\right) = 34sbh + 5as^2b \;\text{bytes}
$$

Each term breaks down as follows:

| Submodule | Saved Tensors | Element & Byte Basis | Per-Layer (bytes) | TP Only (degree $t$) | TP + SP (degree $t$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **LayerNorm ($\times 2$)** | Pre-Attn and Pre-MLP inputs | $2 \times sbh \times 2\,\text{B}$ | $4sbh$ | $4sbh$ (replicated) | $4sbh / t$ |
| **Attention Linear & Mask** | Shared QKV input ($2sbh$), $Q,K$ ($4sbh$), $V$ ($2sbh$), $W_O$ input ($2sbh$), output dropout mask ($1sbh$) | 5 linear inputs + 1 mask | $11sbh$ | $3sbh + 8sbh / t$ | $11sbh / t$ |
| **Core Attention ($O(s^2)$)** | Softmax input $QK^\top$ ($2as^2b$), dropout input $P$ ($2as^2b$), attention dropout mask ($1as^2b$) | 2 BF16 matrices + 1 mask | $5as^2b$ | $5as^2b / t$ | $5as^2b / t$ |
| **MLP ($4h$ GeLU)** | FC1 input ($2sbh$), GeLU input ($8sbh$), FC2 input ($8sbh$), output dropout mask ($1sbh$) | Includes two $4h$ tensors | $19sbh$ | $3sbh + 16sbh / t$ | $19sbh / t$ |
| **Layer Total** | — | — | **$34sbh + 5as^2b$** | **$10sbh + \frac{24sbh + 5as^2b}{t}$** | **$\frac{34sbh + 5as^2b}{t}$** |

Two practical constraints stand out in the final two columns:

1. **TP without SP leaves a $10sbh$ non-sharded floor**: LayerNorm inputs ($4sbh$), QKV and FC1 inputs ($4sbh$), and the two residual dropout masks ($2sbh$) are duplicated across all $t$ TP ranks. Enabling Sequence Parallelism (SP) shards these regions along sequence length ($s/t$) so total layer activations scale cleanly by $1/t$.
2. **In pre-FlashAttention long-context setups, $5as^2b$ overwhelmed everything else**: Taking a 70B-class model ($h = 8192, a = 64, L = 80, t = 8$) with $b = 1, s = 8192$:
   - Linear term $34sbh / t = 34 \times 8192 \times 1 \times 8192 / 8 \approx 272\,\text{MiB/layer}$, totaling $21.25\,\text{GiB}$ across 80 layers;
   - Quadratic term $5as^2b / t = 5 \times 64 \times 8192^2 / 8 \approx 2.50\,\text{GiB/layer}$, totaling **$200\,\text{GiB}$** across 80 layers—$9.4\times$ larger than the linear term.

Because $5as^2b$ accounted for over $90\%$ of activation memory while Softmax and Dropout consumed only a tiny fraction of layer FLOPs, Korthikanti et al. proposed the original **Selective Activation Recomputation**: drop and recompute only those $5as^2b$ core-attention intermediates while retaining all large matrix-multiplication outputs.

### 1.3 Modern Revisions: FlashAttention, SwiGLU, MLA, and MoE Hotspots

Modern 2024–2026 training stacks alter four assumptions in the classic ledger, making naive reliance on the 2022 formula misleading:

1. **FlashAttention already eliminates $5as^2b$ HBM residency**: FlashAttention-2/3 keeps $QK^\top$ scores and Softmax probabilities inside on-chip SRAM tiles, writing only $Q, K, V, O$ plus a per-row FP32 logsumexp vector $L \in \mathbb{R}^{b \cdot a \cdot s}$ ($4abs$ bytes) to HBM, and recomputes $S$ and $P$ inside the backward kernel (see [Online Softmax and FlashAttention Tiling](/post/online-softmax-flashattention-tiling-and-mask-nan)). At $a = 64, s = 8192$, $4abs$ is just $2\,\text{MiB/layer}$—three orders of magnitude below $2.50\,\text{GiB/layer}$. In addition, modern pre-training usually sets `dropout = 0`, removing all 1-byte mask tensors.
2. **SwiGLU inflates dense FFN intermediate storage**: Modern models (such as Llama 3 and Qwen3) replace two-matrix GeLU with three-matrix SwiGLU. Forward must retain the shared input $X$ ($2sbh$), gate projection output `gate` ($2sbd_{\text{ff}}$), up projection output `up` ($2sbd_{\text{ff}}$), and elementwise product `silu(gate) * up` ($2sbd_{\text{ff}}$, input to `w_down`), totaling $2sbh + 6sbd_{\text{ff}}$ bytes. When $d_{\text{ff}} = 3.5h$ (e.g., Llama 3 70B with $h = 8192, d_{\text{ff}} = 28672$), SwiGLU alone consumes $23sbh$ bytes.
3. **MLA trades tiny low-rank latents for wide up-projections**: DeepSeek-V2/V3 Multi-Head Latent Attention (dimension breakdown in [DeepSeek MLA KV Compression and Weight Absorption](/post/deepseek-mla-kv-compression-weight-absorption)) compresses hidden states into compact latents $\mathbf{c}^Q \in \mathbb{R}^{d_c'}$ and $\mathbf{c}^{KV} \in \mathbb{R}^{d_c}$ (e.g., $d_c' = 1536, d_c = 512$) before up-projecting to $n_h (d_h + d_h^R)$. Because expanded $Q, K, V$ tensors are much larger than the latents, DeepSeek-V3 Technical Report (`arXiv:2412.19437` §3.4) keeps the compact latents and recomputes all RMSNorms, MLA up-projections, and SwiGLU activations during backward.
4. **MoE top-$K$ routing multiplies expert activations**: In sparse MoE layers, every token routes to $K$ experts (typically $K = 6$ or $8$). After `All-to-All` dispatch and token permutation, `dispatched_input` to grouped `w13` has $K \cdot b \cdot s$ rows ($2Ksbh$ bytes), `gate`/`up` pre-activations take $4Ksbd_{\text{ff}}^{\text{exp}}$ bytes, and SwiGLU outputs (`w2` input) add another $2Ksbd_{\text{ff}}^{\text{exp}}$ bytes. Even with a modest per-expert width $d_{\text{ff}}^{\text{exp}}$, multiplying by $K = 8$ makes MoE layers far heavier in activation memory than compute-matched dense layers.

Ranking every operator on a common "HBM bytes saved per extra kFLOP spent" scale exposes the exact priority order for selective recomputation (BF16, SwiGLU $d_{\text{ff}} \approx 3h$, MoE $K = 8, d_{\text{ff}}^{\text{exp}} \approx 0.25h$):

| Operator / Saved Activation | Saved Bytes / Token (BF16) | Forward Recompute FLOPs / Token | Efficiency (Bytes Saved / kFLOP) | Recomputation Priority |
| :--- | :---: | :---: | :---: | :--- |
| **RMSNorm / LayerNorm** | $2h$ (per norm) | $\approx 5h\text{--}7h$ | **$\sim 290\text{--}400$** | Top priority: negligible FLOPs for substantial HBM savings |
| **SwiGLU elementwise (`silu(gate)*up`)** | $2d_{\text{ff}}$ (MoE: $2Kd_{\text{ff}}^{\text{exp}}$) | $\approx 5d_{\text{ff}}\text{--}6d_{\text{ff}}$ | **$\sim 330\text{--}400$** | Top priority: first target in Megatron `moe_act` and DeepSeek-V3 |
| **FlashAttention inner $S, P$ matrices** | $4as$ (if materialized) | $2sh$ (causal) / $4sh$ (non-causal) | Grows with $s$ | Already recomputed in SRAM by FlashAttention kernels |
| **MLA up-projections ($\mathbf{c}^{Q/KV} \to Q,K,V$)** | $2 n_h (2d_h + d_h^R)$ | $2 d_c' n_h d_h + 4 d_c n_h d_h$ | Higher than dense FFN | High priority: keep tiny latent anchors, replay wide expansion |
| **MoE routed expert `w13` grouped GEMM** | $4Kd_{\text{ff}}^{\text{exp}}$ (`gate+up`) | $4K h d_{\text{ff}}^{\text{exp}}$ | $1000 / h$ ($\approx 0.12\text{--}0.24$) | Largest absolute footprint: same unit ROI as dense GEMMs, but $K\times$ inflation makes it TorchTitan's sole default recomputed GEMM |
| **Dense projection GEMMs (`wqkv` / `wo` / `w2`)** | $2d_{\text{out}}$ | $2 h d_{\text{out}}$ | $1000 / h$ ($\approx 0.12\text{--}0.24$) | Low priority: heavy Tensor Core tax; alternate every $N$-th `mm` or offload only under memory pressure |
| **EP `All-to-All` Dispatch / Combine** | $2K h$ | Cross-node network latency | Very poor (exposed stalls) | Hard boundary: avoid replaying cross-node collectives |

![Per-layer activation memory shift from classic MHA to modern FlashAttention, SwiGLU, MLA, and MoE layers alongside the operator recomputation ROI quadrant](./assets/ac-01-activation-memory-efficiency.svg)

This efficiency ranking drives every selective recomputation scheme covered below: **discard low-arithmetic-intensity, high-volume memory-bound ops first (Norm, elementwise activations, low-rank expansions), preserve compute-heavy GEMMs, and protect distributed collectives.**

---

## 2. Activation Checkpointing Internals and Engineering Pitfalls

### 2.1 Forward Discard, On-Demand Backward Replay, and the Compute Ledger

Activation checkpointing divides an $L$-layer forward pass into checkpoint segments (most commonly one Transformer block per segment). One training step unfolds in three stages:

1. **Forward pass (retain segment boundaries only)**: Entering segment $i$, the framework suppresses persistent retention of internal activations (running under `no_grad` for `use_reentrant=True`, or intercepting `saved_tensors` for `use_reentrant=False`), storing only the segment input $X_i$ and RNG snapshot. Once output $X_{i+1}$ is produced, all temporary tensors inside segment $i$ return immediately to the caching allocator.
2. **Backward boundary triggers local replay**: Backpropagation traverses layers in reverse from $L$ down to $i$. As soon as a backward node requires an activation inside segment $i$, the checkpoint runtime restores $X_i$ and the forward RNG state, then **re-executes segment $i$'s forward pass** with autograd enabled to reconstruct the local subgraph and all intermediate activations.
3. **Local backward and immediate release**: Using the freshly materialized activations, segment $i$ computes $\nabla_{X_i}\mathcal{L}$ and parameter gradients $\nabla_{W_i}\mathcal{L}$. Upon exiting segment $i$, all reconstructed intermediates are freed immediately, dropping active memory back down before moving to segment $i-1$.

Over a full step, active activation HBM follows a **sawtooth waveform**: forward memory creeps up slowly by one boundary tensor ($2sbh$) per layer, while backward memory adds only **one active segment** of reconstructed intermediates at a time.

Compute overhead is frequently misquoted as "+50%". In standard matrix-multiplication accounting, forward costs $1\text{F}$ while backward computes both input gradients (dGrad) and weight gradients (wGrad), costing $2\text{B}$ (twice forward FLOPs):

- **Baseline compute**: $1\text{F} + 2\text{B} = 3\text{F}$;
- **Full checkpointing compute**: $1\text{F} + 1\text{F}_{\text{recomp}} + 2\text{B} = 4\text{F}$.

The fractional compute increase is therefore:

$$
\frac{4\text{F} - 3\text{F}}{3\text{F}} = \frac{1}{3} \approx 33.3\%
$$

End-to-end step-time slowdown typically lands between $20\%$ and $35\%$: freed memory often allows a larger micro-batch size that improves GEMM arithmetic intensity and Tensor Core utilization, partially offsetting recomputation; conversely, misconfigured distributed wrapping (such as inverted FSDP2 nesting) can add redundant weight communication and push slowdown past $40\%$.

![Activation Checkpointing forward discard and backward recomputation timeline (+33.3% compute overhead) paired with the sawtooth activation HBM curve](./assets/ac-02-forward-backward-timeline.svg)

### 2.2 PyTorch's Two Paths: Source Breakdown of use_reentrant=True vs use_reentrant=False

In `pytorch/pytorch` (`71e4e4f5`, `torch/utils/checkpoint.py`), `torch.utils.checkpoint.checkpoint` implements two fundamentally different execution engines controlled by `use_reentrant`. Upstream emits a `UserWarning` whenever `use_reentrant` is omitted (announcing a future mandatory argument) and explicitly recommends `use_reentrant=False`.

**Path 1: Legacy `use_reentrant=True` (`CheckpointFunction`)**

`CheckpointFunction` is a custom `torch.autograd.Function`:

- **Forward**: Calls `check_backward_validity(args)`, snapshots CPU and device RNG states, and executes `run_function(*args)` inside `with torch.no_grad():`. Because autograd is disabled, no internal backward graph is constructed and no intermediates are saved; `CheckpointFunction.forward` saves only the segment inputs via `ctx.save_for_backward` and collapses the entire segment into **one opaque node** in the outer graph.
- **Backward**: Restores the saved RNG states, detaches and re-enables gradients on the saved inputs via `detach_variable`, re-runs `run_function` in full under `with torch.enable_grad():`, and calls `torch.autograd.backward(outputs, grad_outputs)`—literally **re-entering the autograd engine inside an active backward pass**.

This opaque-node plus re-entrant-backward design causes five structural limitations:

1. **Requires at least one input with `requires_grad=True`**: Because forward runs under `no_grad`, if no segment input requires grad (e.g., after frozen layers or integer token IDs), `CheckpointFunction` never attaches to the outer autograd graph and parameter gradients inside the segment are silently dropped.
2. **Incompatible with `torch.autograd.grad` and partial differentiation**: The outer graph cannot inspect internal nodes, breaking `inputs=`-filtered differentiation and throwing errors when `.detach()` appears inside the checkpointed region.
3. **No early-stop**: Recomputation always executes `run_function` to completion even if late operations are unused in backward.
4. **No `kwargs` or nested container tensors**: `autograd.Function.forward` tracks only flat positional `Tensor` arguments.
5. **Hook re-entrancy conflicts with DDP and FSDP**: Triggering a nested `autograd.backward` can confuse parameter-ready counters or conflict with DDP `find_unused_parameters=True` and FSDP backward hooks.

**Path 2: Recommended `use_reentrant=False` (`_checkpoint_without_reentrant_generator` + `saved_tensors_hooks`)**

`use_reentrant=False` drops the custom `autograd.Function` entirely and uses PyTorch's native `torch.autograd.graph.saved_tensors_hooks` to intercept tensor retention during a normal graph-building forward pass:

1. **Live forward graph with empty placeholders (`_checkpoint_hook`)**: Forward runs with autograd enabled, building the real backward graph while `_checkpoint_hook` intercepts every `SavedVariable`. Its `pack_hook(x)` discards `x`'s HBM reference and registers a lightweight `_Holder` inside `_CheckpointFrame` (optionally recording shape/dtype/device metadata for determinism checks).
2. **First `unpack_hook` triggers a single frame replay (`_recomputation_hook`)**: Backward traverses the normal autograd graph without re-entering the engine. When the **first** backward node in the segment invokes `unpack_hook(holder)`, it checks `frame.is_recomputed[gid]`: if false, it fetches the saved inputs, restores forward RNG state, and runs `frame.recompute_fn(*args)` under `_recomputation_hook`, filling each `_Holder`'s slot in order as tensors are saved.
3. **Early-stop termination and cached reuse**: `_CheckpointFrame` tracks remaining live consumers via `weak_holders`. Once the last live `_Holder` receives its recomputed tensor, `_recomputation_hook` raises `_StopRecomputationError` to abort the rest of the forward replay immediately (toggleable via `set_checkpoint_early_stop(False)`). Every subsequent `unpack_hook` in that segment simply pops its cached tensor from `_Holder` and releases it—guaranteeing at most one replay per segment.

![Internal execution flow comparison between PyTorch legacy use_reentrant=True (CheckpointFunction re-entrant backward) and recommended use_reentrant=False (saved_tensors_hooks with early-stop)](./assets/ac-03-pytorch-reentrant-vs-hooks.svg)

| Dimension | `use_reentrant=True` (Legacy) | `use_reentrant=False` (Recommended) |
| :--- | :--- | :--- |
| **Underlying Primitive** | Custom `torch.autograd.Function` | `saved_tensors_hooks` + `_CheckpointFrame` |
| **Forward Graph** | `torch.no_grad()`, folded into 1 black-box node | Live autograd graph; drops saved tensor storages |
| **Backward Execution** | Nested re-entrant `torch.autograd.backward` | Single-pass backward; first `unpack` triggers replay |
| **Early-Stop** | Unsupported (always replays entire function) | Enabled by default (`_StopRecomputationError`) |
| **Non-grad inputs / `kwargs` / nested structures** | Unsupported (silent zero-grad or error) | Fully supported |
| **SAC / FSDP2 / DDP Compatibility** | Rejects `context_fn` (no SAC); hook conflicts | Full support for `context_fn` (SAC), FSDP2, and DDP |

### 2.3 RNG State Preservation and Deterministic Replay

Whenever a checkpointed segment runs stochastic operations (attention dropout, hidden dropout, or DropPath), forward and backward recomputation must generate **identical random masks**. If RNG states diverge, neurons dropped in forward may survive in replay, feeding gradients for a different subnetwork and destabilizing training.

In `torch/utils/checkpoint.py`, `preserve_rng_state=True` (the default) enforces bitwise consistency in three steps:

1. **Forward entry snapshot**: Before entering the segment, `get_device_states(*args)` and `torch.get_rng_state()` capture CPU and active accelerator RNG byte states.
2. **Isolated replay via `torch.random.fork_rng`**: Before running recomputation in backward, `fork_rng` saves the current live backward RNG state and loads the forward snapshot so all stochastic ops replay bit-for-bit identically.
3. **Exit restoration**: When replay exits (either normally or via early-stop), a `finally` block restores the live RNG state so checkpointing never corrupts downstream randomness.

Distributed training requires multiple independent RNG streams. Megatron-Core (`megatron/core/tensor_parallel/random.py`) maintains `CudaRNGStatesTracker` with separate generators for data parallel, tensor parallel (`model-parallel-rng`), and expert parallel (`expert-parallel-rng`), and saves/replays every active tracker state inside `_replay_rng_states` (`megatron/core/activation_policy/recompute/checkpointing.py`).

```mermaid
%% caption: Forward RNG snapshot, isolated backward replay (fork_rng), and live-state restoration sequence
sequenceDiagram
    participant Fwd as "Forward Entry"
    participant RNG as "CPU / CUDA RNG & Tracker"
    participant Recomp as "Backward Replay (fork_rng)"
    Fwd->>RNG: "1. Capture forward snapshot via get_device_states()"
    Fwd->>Fwd: "Run forward Dropout (produces mask_fwd)"
    Recomp->>RNG: "2. Stash live backward RNG state"
    Recomp->>RNG: "Load forward snapshot (incl. TP/EP tracks)"
    Recomp->>Recomp: "3. Replay forward with bitwise-identical mask_fwd"
    Recomp->>RNG: "4. Restore live backward RNG state in finally"
```

> [!TIP] When `preserve_rng_state=False` Is Safe
> When a checkpointed block performs no stochastic ops (common in modern LLM pre-training with `attention_dropout = 0.0` and `hidden_dropout = 0.0`), setting `preserve_rng_state=False` avoids per-layer RNG state capture and restore overhead. In TorchTitan's `torch_remat` (`ActivationRematConfig`), skipping saved regions during replay alters RNG advancement order if only block-entry RNG is restored; consequently `ActivationRematConfig` requires `preserve_rng_state=False` and expects explicit `RecomputeStateHook` registration whenever stochastic ops are added inside retained regions.

### 2.4 Common Engineering Pitfalls and Checklist

1. **In-place mutation of saved boundary inputs**: Checkpointing assumes segment inputs remain unmodified until backward replay completes. Running `x.add_(...)` or `relu_(x)` on a boundary input triggers `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`—or silent numerical corruption if version tracking is bypassed. Always use out-of-place ops on checkpoint boundary tensors.
2. **Double-updating stateful statistics**: Any forward side effect (`BatchNorm` running mean/variance, MoE auxiliary load counters, or Python list appends) runs twice under recomputation. Standard `BatchNorm` handles replay internally, but custom MoE or logging accumulators must guard against replay (via `is_activation_recomputing()` or dedicated state hooks) or live outside the checkpoint boundary.
3. **Nesting SAC inside user `saved_tensors_hooks`**: Operator-level SAC caches `MUST_SAVE` tensors inside its own dictionary rather than autograd `SavedVariable` slots. In earlier PyTorch releases, wrapping an outer `save_on_cpu` or custom offload hook around SAC silently left SAC-cached tensors on GPU. In `pytorch/pytorch@71e4e4f5`, `checkpoint()` introduces `respect_saved_tensors_hooks`: if an outer user `saved_tensors_hooks` context is active around SAC and this flag is unset, PyTorch raises a `RuntimeError` forcing explicit opt-in or opt-out.
4. **Silent gradient loss under frozen prefixes**: Legacy `use_reentrant=True` drops gradients silently when all inputs have `requires_grad=False`. Standardize on `use_reentrant=False` across PyTorch 2.x stacks.

---

## 3. Recomputation Granularity Spectrum: Five Core Strategies Compared

Across modern training frameworks, five core activation recomputation strategies form a spectrum from coarse layer boundaries down to compiler-partitioned graph nodes:

| Strategy | Control Granularity | Typical Activation Reduction | Typical Extra Compute | Core Mechanism & Reference | Best-Fit Scenario |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **1. Full Block AC** | Whole Transformer layer or $k$-layer segment | Very high ($70\%\text{--}90\%$) | High ($\sim 33\%$ FLOPs) | Retain segment inputs only; Megatron `full` + `uniform`, `FullActivationRematConfig` | Severely memory-bound runs, ultra-long context, small-cluster stress tests |
| **2. Partial-Layer AC** | First $r$ layers or per-stage blocks | Medium–high (linear in $r/L$) | Linear ($0\%\text{--}33\%$) | Full AC on selected layers only; Megatron `full` + `block`, TorchTitan `BlockRematOverride` | Near-OOM headroom tuning or stage-asymmetric PP 1F1B |
| **3. Module Selective** | Semantic submodule whitelist | High ($50\%\text{--}75\%$) | Low ($3\%\text{--}12\%$) | Recompute low-FLOP/high-byte modules + `CheckpointWithoutOutput`; Megatron `recompute_modules`, DeepSeek-V3 | Production Megatron / MoE / MLA pre-training |
| **4. Op SAC & RegionAC** | ATen op stream or semantic regions | High and tunable | Low–medium ($5\%\text{--}20\%$) | `__torch_dispatch__` periodic `mm` save (PyTorch SAC), evolved to `torch_remat` regions (TorchTitan) | Native PyTorch FSDP2 / TorchTitan stacks needing maintainable MoE control |
| **5. Auto-SAC (Compiler)** | Joint FX graph nodes | Continuous Pareto (`0.0–1.0`) | Near-minimal for budget | AOTAutograd Min-Cut + Knapsack solver; `torch.compile` + `activation_memory_budget` | Full-graph compiled training with stable shapes and no graph breaks |

![Overview of the five activation recomputation strategies along the memory-reduction vs compute-overhead Pareto frontier and coarse-to-fine granularity ladder](./assets/ac-04-five-strategies-spectrum.svg)

### 3.1 Strategy 1: Full Block Checkpointing and Segment Sizing (uniform vs block)

Chen et al. (*Training Deep Nets with Sublinear Memory Cost*, `arXiv:1604.06174`) established the classic sublinear memory bound for an $N$-op sequential chain: saving a boundary checkpoint every $k$ ops retains $N/k$ boundaries while backward materializes at most $k$ ops at a time, giving total memory:

$$
M(k) = \frac{N}{k} + k \;\ge\; 2\sqrt{N}
$$

Choosing $k = \sqrt{N}$ reduces activation memory from $O(N)$ to $O(\sqrt{N})$ at the cost of one extra forward pass.

Applying this derivation to Transformers requires one crucial correction: **inter-layer boundary activations and intra-layer activations differ by an order of magnitude**. A Transformer block's boundary input is only $M_{\text{in}} = 2sbh$ bytes, whereas its internal saved activations (even with FlashAttention) reach $M_{\text{inner}} \approx 24\text{--}34\,sbh$ bytes. Grouping every $k$ layers into one checkpoint unit across an $L$-layer model yields:

$$
M_{\text{total}}(k) = \frac{L}{k} \cdot M_{\text{in}} + k \cdot M_{\text{inner}}
$$

Setting the derivative with respect to $k$ to zero gives the optimal segment size:

$$
k^* = \sqrt{\frac{L \cdot M_{\text{in}}}{M_{\text{inner}}}}
$$

For $L = 64$ and $M_{\text{inner}} / M_{\text{in}} \approx 16$, $k^* = \sqrt{64 / 16} = 2$; for $L = 32$, $k^* \approx 1.4$. Accordingly, when configuring Megatron-Core (`megatron/core/activation_policy/recompute/recompute.py`, `checkpointed_forward`) with `recompute_granularity="full"` and `recompute_method="uniform"`, practitioners typically set `recompute_num_layers` to `1` or `2` rather than naive $\sqrt{L} = 8$—setting $k$ too large inflates the backward segment replay spike $k \cdot M_{\text{inner}}$.

### 3.2 Strategy 2: Layer-Wise / Partial-Layer Checkpointing

When a training job misses its memory budget by only a few GiB, enabling Full AC on all $L$ layers wastes $33\%$ compute unnecessarily. Partial-layer AC checkpoints only $r$ layers ($0 < r < L$) and leaves the remaining $L - r$ layers uncheckpointed, scaling both memory savings and compute tax linearly by $r/L$.

Two patterns dominate production use:

- **Prefix block mode (Megatron `recompute_method="block"`)**: Checkpoints only the first $0 \le l < \text{recompute\_num\_layers}$ layers within each pipeline stage and runs the remaining layers normally. Prioritizing early layers eliminates the longest-lived activations first and aligns naturally with front-loaded pipeline stages.
- **Per-block FQN overrides (TorchTitan `BlockRematOverride`)**: In `pytorch/torchtitan@e57a7673`, `BlockRematOverride(blocks=["layers.0", "layers.1"], recompute_regions=[...])` assigns heavier or lighter policies to specific global layer FQNs. Because pipeline splitting preserves original layer IDs, overrides follow their blocks onto whichever pipeline stage holds them.

![Detailed comparison of Strategy 1 (uniform k-layer segmented checkpointing with optimal k* derivation) and Strategy 2 (block prefix partial-layer checkpointing)](./assets/ac-05-full-uniform-block-partial.svg)

### 3.3 Strategy 3: Megatron-Core Module Selective Recompute and CheckpointWithoutOutput

While Megatron's 2022 selective recomputation targeted only `core_attn`, modern Megatron-Core (`NVIDIA/Megatron-LM@30968f9b`, `transformer_config.py`) exposes a composable `recompute_modules` whitelist:

- **`core_attn`** (default): Recomputes core attention (the $O(s^2)$ path when FlashAttention is unavailable).
- **`layernorm`**: Recomputes `input_layernorm` and `pre_mlp_layernorm`—virtually free compute for steady memory savings.
- **`moe_act`**: Recomputes MoE expert MLP nonlinearities (e.g., SwiGLU `silu(gate) * up`).
- **`mla_up_proj`**: Recomputes MLA up-projections and RoPE application from compact latents.
- **`mlp` / `shared_experts` / `moe`**: Coarser submodule options for dense MLPs, shared experts, or entire MoE layers (use `moe` cautiously due to EP communication replay).
- **Recent architecture extensions**: Main branch also adds GatedDeltaNet (`gdn`, `gdn_norm_out`), Hyper-Connections (`mhc`), and sparse-attention indexer options (`dsa_simple_routing`, `dsa_indexer_k`).

DeepSeek-V3 Technical Report (`arXiv:2412.19437` §3.4) validated a production recipe across 671B MoE pre-training: **recompute all RMSNorms, MLA up-projections, and SwiGLU activations during backward**, while keeping heavy linear projections and cross-node communication outputs intact.

A subtle engineering catch arises for thin single-op modules like `RMSNorm` or `SwiGLU`: **standard `checkpoint(func, x)` drops only internal intermediates while retaining the returned output `y` for the next layer**. Because `SwiGLU` has almost no internal state and its memory cost *is* its output tensor (saved by the subsequent `w_down` linear layer), wrapping `SwiGLU` in standard `checkpoint()` saves almost zero bytes.

Megatron-Core resolves this in `megatron/core/activation_policy/recompute/checkpointing.py` with **`CheckpointWithoutOutput`**:

1. Forward computes `out = ckpt.checkpoint(func, *inputs)` and passes `out` directly into the downstream op (e.g., `w_down`).
2. Immediately after the downstream op finishes, `ckpt.discard_output_and_register_recompute(next_out)` calls `out.untyped_storage().resize_(0)` to **free `out`'s HBM backing storage immediately** (leaving only the metadata shell) and attaches a backward hook onto `next_out`.
3. Right before backward executes the downstream op, the hook fires, resizes `out.untyped_storage()` back to `nbytes`, and replays `func(*inputs)` in-place—so the downstream backward kernel reads the exact restored tensor transparently.

![Strategy 3 detail: Megatron-Core selective recompute_modules boundaries inside an MLA+MoE layer and the four-step CheckpointWithoutOutput storage resize lifecycle](./assets/ac-06-megatron-selective-without-output.svg)

### 3.4 Strategy 4: Operator-Level SAC and Semantic RegionAC

To avoid scattering framework-specific `if config.recompute_xxx:` branches across model definitions, the PyTorch native ecosystem developed two generations of selective recomputation: **operator-level SAC** and **semantic RegionAC (`torch_remat`)**.

**Stage 1: PyTorch Native Operator-Level SAC (`CheckpointPolicy` + `__torch_dispatch__`)**

In `torch/utils/checkpoint.py`, PyTorch provides `CheckpointPolicy` (`MUST_SAVE`, `PREFER_SAVE`, `MUST_RECOMPUTE`, `PREFER_RECOMPUTE`, plus `MUST_CPU_OFFLOAD` / `PREFER_CPU_OFFLOAD`) and `create_selective_checkpoint_contexts(policy_fn)`. Paired with `use_reentrant=False`, two `TorchDispatchMode` subclasses coordinate caching and replay:

- **Forward (`_CachingTorchDispatchMode`)**: Intercepts every ATen op dispatched inside the checkpointed block (such as `aten.mm.default`, `aten._scaled_dot_product_flash_attention.default`, `aten.silu.default`) and queries `policy_fn(ctx, op, *args, **kwargs)`. Ops returning `MUST_SAVE` / `PREFER_SAVE` store their outputs in a `storage` dict keyed by `(op_key, call_idx)`; ops returning `RECOMPUTE` are dropped. Non-aliasing ops registered with ordered effects are automatically promoted from `PREFER_RECOMPUTE` to `MUST_SAVE`.
- **Backward replay (`_CachedTorchDispatchMode`)**: When `_checkpoint_hook`'s first `unpack` triggers replay, `_CachedTorchDispatchMode` looks up each intercepted ATen op by the same counter key: on a cache hit it **skips computation and returns the cached tensor** (marking the entry `_CONSUMED` to drop references); on a miss it recomputes the op on the fly.

Without touching model code, ~30 lines of policy logic implement the classic **"save every $N$-th `aten.mm` and FlashAttention, recompute all other ops"** pattern:

```python title="pytorch_op_sac_every_nth_mm.py"
import torch
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

SAVE_OPS = {
    torch.ops.aten.mm.default,
    torch.ops.aten._scaled_dot_product_flash_attention.default,
}

def make_every_nth_mm_policy(save_interval: int = 2):
    mm_count = {"fwd": 0, "recomp": 0}

    def policy_fn(ctx, op, *args, **kwargs):
        phase = "recomp" if ctx.is_recompute else "fwd"
        if op == torch.ops.aten.mm.default:
            idx = mm_count[phase]
            mm_count[phase] += 1
            return (
                CheckpointPolicy.MUST_SAVE
                if idx % save_interval == 0
                else CheckpointPolicy.PREFER_RECOMPUTE
            )
        if op in SAVE_OPS:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return policy_fn

def run_sac_block(block, x):
    return checkpoint(
        block,
        x,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(
            make_every_nth_mm_policy(save_interval=2)
        ),
    )
```

**Stage 2: TorchTitan's Evolution from Op-Counting SAC to Semantic `torch_remat` (RegionAC)**

Operator-level SAC is lightweight, but counting low-level ATen ops becomes brittle under kernel fusion, FP8/MXFP8 quantization, and custom MoE grouped GEMMs—switching a backend shifts `aten.mm` call indices and can silently alter which projections are saved.

Accordingly, latest `pytorch/torchtitan@e57a7673` (`torchtitan/distributed/activation_remat.py` and `ACTIVATION_REMAT.md`) removed its legacy op-counting `SelectiveAC` and standardized on **`torch_remat` semantic regions**, separating *model boundaries* from *policy configuration* and *consumer dependencies*:

- **Stable semantic regions in model code**: Models mark compute and communication units with `remat.region(fn, name, recompute=...)` (`Linear` declares `<fqn>.linear`, `GroupedLinear` declares `<fqn>.grouped_mm`, `ColumnParallelLinear` isolates `<fqn>.tp_gather`, and EP dispatchers declare `token_dispatcher.ep_communication`).
- **Glob-based policy configuration**: `ActivationRematConfig` accepts `save_regions` and higher-priority `recompute_regions`, while code outside all regions (Norms, SwiGLU elementwise ops, residual adds) always recomputes. Its default `DefaultActivationRematConfig` illustrates modern MoE trade-offs cleanly:
  - `save_regions = ["*"]` (retains declared attention projections, EP All-to-All communication, and `w2`);
  - `recompute_regions = ["*routed_experts.w13.*"]` (**recomputes only the top-$K$-inflated routed expert `w13` grouped GEMM** plus external Norms/SwiGLU; `w2` stays saved because its saved input is the SwiGLU output that replay rebuilds anyway, so recomputing `w2` would spend compute without freeing memory).
- **Consumer-side replay declarations**: Whenever bare recomputed code outside a region consumes a `SAVE` region's output (e.g., `gate, up = w13_out.unbind(-2)` feeding `F.silu(gate) * up`), the consumer calls `remat.recompute_needs_tensor(gate, up)` so the runtime retains only outputs that replay actually reads.

![Strategy 4 detail: PyTorch __torch_dispatch__ operator-level SAC (every-Nth aten.mm saved) compared against TorchTitan semantic RegionAC (torch_remat)](./assets/ac-07-op-sac-and-region-remat.svg)

### 3.5 Strategy 5: Compiler Auto-SAC (AOTAutograd Min-Cut and Memory Budget)

Rather than manually selecting layers, modules, or ops, `torch.compile` delegates checkpointing to PyTorch's middle-end **AOTAutograd** (`torch/_functorch/partitioners.py`, `min_cut_rematerialization_partition`), which analyzes the **joint forward-and-backward FX graph** directly:

1. **Graph partitioning and default Min-Cut**: AOTAutograd partitions the joint graph into `fwd_graph` and `bwd_graph`, where cut edges represent activations saved across the forward-backward boundary. Un-recomputable ops (collectives, RNG, ordered effects, and `MUST_SAVE` nodes) are locked first; remaining cheap ops (pointwise, views, norms) enter a Max-Flow Min-Cut formulation that minimizes saved tensor bytes and pushes cheap ops into `bwd_graph` where TorchInductor fuses them into backward Triton kernels.
2. **Continuous budget optimization (`activation_memory_budget`)**: When default Min-Cut (which keeps heavy `mm` and Attention ops saved) still exceeds HBM, `torch._functorch.config.activation_memory_budget` provides a continuous knob in $[0.0, 1.0]$. The partitioner estimates memory $m_i$ and recompute runtime $r_i$ for each candidate subgraph (analytically or via micro-benchmarking via `activation_memory_budget_runtime_estimator`) and solves a **0-1 knapsack problem** minimizing recomputation time under memory limit $B_{\max}(\text{budget})$:

$$
\min_{x_i \in \{0, 1\}} \sum_{i} (1 - x_i) \cdot r_i \quad \text{s.t.} \quad \sum_{i} x_i \cdot m_i \le B_{\max}(\text{budget})
$$

In `pytorch/pytorch@71e4e4f5`, `activation_memory_budget_solver` supports `greedy` (ratio $r_i / m_i$), `dp` / `dp_knapsack_sliding_hirschberg` (exact dynamic programming), and `ilp` (integer linear programming), and can emit estimated Pareto curves to guide budget selection.

![Strategy 5 detail: torch.compile AOTAutograd joint-graph Min-Cut partitioner, activation_memory_budget knapsack solver, and budget scale semantics](./assets/ac-08-aotautograd-mincut-budget.svg)

```python title="torch_compile_memory_budget.py"
import torch
import torch._functorch.config as functorch_config

# 0.0 -> minimum saved-activation baseline; 1.0 -> default runtime-optimal baseline
functorch_config.activation_memory_budget = 0.5
functorch_config.activation_memory_budget_solver = "dp"

compiled_block = torch.compile(transformer_block, fullgraph=True)
```

> [!WARNING] Semantics and Boundaries of `activation_memory_budget`
> 1. **`budget = 0.5` is NOT "50% of total GPU HBM" and NOT "50% of layers checkpointed"**: It linearly interpolates between the compiled subgraph's minimum-activation baseline (`0.0`) and default runtime-optimal baseline (`1.0`).
> 2. **Process-global state and full-graph dependency**: Frequent Dynamo graph breaks or dynamic MoE token counts fragment the joint graph and erode solver quality. In distributed training, every rank must also arrive at identical collective placement to prevent NCCL deadlocks (see [Distributed Training Graph Compilation](/post/distributed-training-graph-compilation)).

---

## 4. Coupling with Distributed Parallelism: TP/SP, FSDP2, PP, and MoE EP

In multi-node clusters, activation checkpointing interacts tightly with TP/SP, FSDP2, PP, and MoE EP. Misaligned nesting or naive uniform settings quietly double communication or leave idle HBM on trailing stages.

### 4.1 TP and Sequence Parallelism: `distribute_saved_activations` Trade-Offs

Under pure TP (without SP), every TP rank holds an identical copy of each block's input $X_i \in \mathbb{R}^{s \times b \times h}$, retaining $L \cdot 2sbh$ redundant bytes even with Full AC. Megatron's `distribute_saved_activations=True` splits `args[0]` into $t$ equal 1D chunks during `CheckpointFunction.forward` (storing $1/t$ per rank) and runs an `AllGather` across the TP group right before backward replay.

When **Sequence Parallelism (`sequence_parallel=True`)** is enabled, however, Megatron-Core (`transformer_config.py`) raises a `ValueError` if `distribute_saved_activations=True` is also set: SP already shards residual and norm inputs along sequence dimension $[s/t, b, h]$, so no cross-TP duplication remains to split.

Fine-grained selective recomputation under TP+SP should also separate local linear compute from TP collectives. In TorchTitan's `torch_remat` parallel linear modules:

- For `ColumnParallelLinear`, **saving `linear` while recomputing `tp_gather`** retains only the $1/t$ sequence shard and replays the fast intra-node NVLink `AllGather` for weight gradients instead of holding the $t\times$ gathered input in HBM.
- For `RowParallelLinear`, **save both `linear` and `tp_reduce`**: saving `linear` while recomputing `tp_reduce` would force retaining the $t\times$ larger partial output until backward.

### 4.2 FSDP2 Parameter Prefetching and AC Wrapping Order: Avoiding Double AllGather

Under PyTorch FSDP2 (`fully_shard`) with `reshard_after_forward=True` (ZeRO-3 memory profile), **the wrapping order between activation checkpointing and `fully_shard` is a hard correctness-for-performance rule**:

- **Correct order: `TP → AC → compile → FSDP2` (FSDP2 outside, AC inside)**
  - **Forward**: FSDP2 `pre_forward` runs `AllGather` to unshard weights (prefetching layer $i+1$ asynchronously) → inner AC runs layer forward and drops activations → FSDP2 `post_forward` reshards weights.
  - **Backward**: FSDP2 `pre_backward` runs **one `AllGather`** to unshard weights → inner AC `unpack_hook` runs local recomputation **reusing those exact live unsharded weights** → layer backward executes immediately on the same weights → FSDP2 `post_backward` reshards and issues `ReduceScatter`. Total backward weight communication = **1 `AllGather` per layer**.
- **Wrong order: FSDP2 inside, AC outside (applying `fully_shard` before `checkpoint_wrapper`)**
  - **Double `AllGather` trap**: When backward enters the layer, outer AC triggers replay, which re-enters inner FSDP2's `pre_forward` (**`AllGather` #1**) → finishes replay and hits inner FSDP2's `post_forward` (**immediately reshards and discards the weights**) → microseconds later, actual backward execution hits FSDP2's `pre_backward` (**redundant `AllGather` #2** for the exact same layer). This doubles backward weight communication and disrupts FSDP2's cross-layer prefetch pipeline.

![FSDP2 and AC wrapping order comparison (single vs double backward AllGather), PP 1F1B stage-graded AC allocation, and MoE EP / TP+SP boundary rules](./assets/ac-09-distributed-fsdp2-pp-ep-coupling.svg)

The canonical PyTorch 2.x and TorchTitan initialization sequence (always using `CheckpointImpl.NO_REENTRANT`) is:

```python title="fsdp2_ac_canonical_order.py"
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import fully_shard

def wrap_model_ac_then_fsdp2(model, dp_mesh, block_cls):
    # 1. Wrap each Transformer block with non-reentrant AC (or SAC / torch_remat) first
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(
            m, checkpoint_impl=CheckpointImpl.NO_REENTRANT
        ),
        check_fn=lambda m: isinstance(m, block_cls),
    )
    # 2. Apply FSDP2 fully_shard bottom-up outside AC so recompute + backward share 1 AllGather
    for layer in model.layers:
        fully_shard(layer, mesh=dp_mesh, reshard_after_forward=True)
    fully_shard(model, mesh=dp_mesh, reshard_after_forward=True)
    return model
```

When HBM headroom permits and cross-node FSDP communication is the bottleneck, setting `reshard_after_forward=False` on selected layers (ZeRO-2 style) or confining resharding to intra-node NVLink via HSDP eliminates the backward `AllGather` altogether.

### 4.3 Pipeline Parallelism 1F1B: Asymmetric Activation Pressure and Stage-Graded AC

Under 1F1B pipeline scheduling, in-flight activation residency tilts steeply across pipeline stages:

- In standard 1F1B ($v = 1$), Stage $r \in \{0, \dots, p-1\}$ must buffer **$p - r$ in-flight micro-batches** before its first backward completes: Stage 0 holds $p\times$ single-micro-batch activations while Stage $p-1$ holds only $1\times$.
- In Interleaved 1F1B (VPP, $v > 1$), rank $r$ buffers $n_{\text{warmup}}(r) = \min\big(2(p - r - 1) + (v - 1)p,\; m \cdot v\big)$ warmup chunks, again placing the heaviest activation load on Stage 0 (detailed balance analysis in [Pipeline Parallel Load Balancing with NoopTransformerLayer](/post/pipeline-parallel-load-balance-noop-layer)).

Applying uniform Full AC across every PP stage wastes both memory and compute: Stage 0 barely fits, while Stage $p-1$ leaves tens of GiB idle yet still pays the $33\%$ recompute penalty on top of its heavy large-vocabulary LM Head and Cross-Entropy loss—turning the last stage into the global 1F1B straggler.

Stage-graded AC aligns memory and compute directly:

- **Stage 0 and early stages**: Apply the most aggressive policy (higher `block` layer count, `moe_act`/`mla_up_proj` selective recompute, or `offload_block_input`).
- **Middle stages**: Taper down to partial block AC or lightweight module-level selective recompute.
- **Last stage ($p-1$)**: Minimize or disable Transformer-layer recomputation, trading spare HBM for lower step latency and smoother 1F1B cadence across stages.

```mermaid
%% caption: Stage-graded AC allocation matching 1F1B in-flight micro-batch memory pressure
flowchart LR
    S0["Stage 0 (p in-flight micro-batches)"] --> S1["Stages 1..p-2 (p-r in-flight)"]
    S1 --> SL["Stage p-1 (1 in-flight + LM Head)"]
    S0 -.-> P0["Heavy Block AC + Input Offload"]
    S1 -.-> P1["Tapered Block / Module Selective AC"]
    SL -.-> PL["Minimal or No AC to curb straggler time"]
```

### 4.4 MoE Expert Parallelism: Why All-to-All Must Not Be Replayed

A sparse MoE layer executes four linked stages:

$$
\text{Router Gate + Top-}K \;\longrightarrow\; \text{Token Permute + EP All-to-All Dispatch} \;\longrightarrow\; \text{Experts (w13} \to \text{SwiGLU} \to \text{w2)} \;\longrightarrow\; \text{EP All-to-All Combine + Unpermute}
$$

Two hard boundaries govern MoE recomputation:

1. **Avoid replaying cross-node `All-to-All` Dispatch / Combine**: EP `All-to-All` crosses inter-node IB/RoCE/HCCS fabrics and suffers tail latency from expert imbalance. Wrapping an entire MoE block in coarse Full AC forces an extra forward Dispatch + Combine round-trip during backward, costing far more wall time than the memory saved.
2. **Lock forward top-$K$ routing decisions**: Even if pre-router norms are recomputed, replay must never re-select different top-$K$ experts due to floating-point nondeterminism, or gradients will accumulate into the wrong expert weights.

Under these two constraints, Megatron-Core's `recompute_modules` (preferring `layernorm` + `moe_act` + `mla_up_proj` over whole-block `moe`) and TorchTitan's `DefaultActivationRematConfig` (fixing `routing_decision` and `ep_communication` as saved while recomputing only `routed_experts.w13` and external SwiGLU) converge on the same cut: **recompute local high-inflation activations and cheap ops; preserve cross-rank EP communication outputs and routing indices.**

---

## 5. Quantitative Co-Design: Recomputation vs CPU Offload and Ascend NPU Swap

Once cheap-op selective recomputation is active and HBM still falls short, engineers face a clear trade-off: **push further into recomputation (toward Full AC, trading away FLOPs), or offload expensive retained activations asynchronously to pinned Host DRAM (CPU Offload / Ascend NPU Swap, trading PCIe/HCCS bandwidth for zero extra FLOPs)?**

Underlying DMA copy streams, pinned memory pools, `record_stream` multi-stream retention fixes, and Ascend MindSpeed `--swap-attention`'s four-state `SwapTensor` implementation are detailed in [PyTorch H2D/D2H Async Transfer and CPU Offload](/post/pytorch-async-transfer-cpu-offload-pipeline) and [Ascend NPU Memory Hierarchy and Debugging](/post/ascend-npu-memory-tuning); this section focuses on the **quantitative switching criterion and hybrid pipeline layout**.

### 5.1 Quantitative Criterion: Recompute Time vs Exposed Transfer Latency

For any candidate activation (size $B_{\text{act}}$ bytes, forward generation cost $\text{FLOPs}_{\text{op}}$), compare the **net exposed step-time penalty** of both choices:

- **Exposed recomputation penalty**: Recomputation consumes compute units directly and rarely overlaps with same-layer backward compute:
  $$
  T_{\text{recomp}} = \frac{\text{FLOPs}_{\text{op}}}{\text{MFU}_{\text{op}} \cdot \text{Peak}} \quad \text{(or } \frac{B_{\text{HBM,rw}}}{\text{BW}_{\text{HBM}}} \text{ for memory-bound ops)}
  $$
- **Exposed async offload / swap penalty**: With dedicated copy streams and $k$-layer-ahead backward prefetch, D2H overlaps with adjacent forward compute window $T_{\text{fwd,overlap}}$ and H2D overlaps with backward window $T_{\text{bwd,overlap}}$. Only transfer time exceeding those windows is exposed:
  $$
  T_{\text{swap}} = \max\!\left(0,\; \frac{B_{\text{act}}}{\text{BW}_{\text{D2H}}} - T_{\text{fwd,overlap}}\right) + \max\!\left(0,\; \frac{B_{\text{act}}}{\text{BW}_{\text{H2D}}} - T_{\text{bwd,overlap}}\right)
  $$

Comparing $T_{\text{recomp}}$ directly against $T_{\text{swap}}$ separates two regimes:

- **Case A (Sufficient PCIe/HCCS bandwidth, $T_{\text{swap}} \approx 0$)**: On H100 PCIe Gen5 x16 with effective unidirectional throughput $\text{BW} \approx 52\,\text{GB/s}$, offloading $B_{\text{act}} = 256\,\text{MB}$ of retained expensive activations takes $4.9\,\text{ms}$. As long as adjacent layer forward time satisfies $T_{\text{fwd,overlap}} \ge 5\,\text{ms}$, both D2H and H2D (backward is $\approx 2\times$ longer) hide completely behind compute ($T_{\text{swap}} \approx 0 \ll T_{\text{recomp}}$). Async offload strictly beats expanding into Full AC.
- **Case B (Bandwidth-constrained or tiny micro-batch, $T_{\text{swap}} > T_{\text{recomp}}$)**: On an 8-GPU node sharing PCIe Gen4 root complexes, concurrent per-GPU effective bandwidth can fall to $16\text{--}20\,\text{GB/s}$. Swapping $512\,\text{MB}$ of cheap SwiGLU/Norm activations takes $25.6\text{--}32.0\,\text{ms}$ per direction against a $12\,\text{ms}$ forward window, exposing $13.6\text{--}20.0\,\text{ms}$ of pure stall per layer. Recomputing RMSNorm + SwiGLU directly on HBM3 takes under $0.5\,\text{ms}$ ($T_{\text{recomp}} \ll T_{\text{swap}}$), making selective recomputation the clear winner.

### 5.2 Hybrid Pipeline Orchestration and Selection Matrix

In long-context production deployments, selective recomputation and async offload / swap cooperate in three tiers ordered by arithmetic intensity:

![Quantitative decision gate comparing recompute compute latency vs exposed offload transfer latency and the three-tier hybrid memory optimization pipeline](./assets/ac-10-recompute-vs-offload-hybrid.svg)

1. **Tier 1 (Always-on foundation): FlashAttention + cheap-op Selective Recompute**. Eliminate $O(s^2)$ matrices with FlashAttention, then discard RMSNorm, SwiGLU, and MLA up-projection activations via module-level or region-level SAC. With zero PCIe traffic and roughly $5\%$ compute cost, this tier removes over half of activation memory.
2. **Tier 2 (Bandwidth-for-FLOPs overlap): Async Offload / NPU Swap for compute-heavy retained outputs**. When additional headroom is needed, asynchronously offload high-FLOP retained tensors (attention outputs, large GEMM inputs, TorchTitan `ActivationStore` `offload_regions` / `offload_block_input`, or Ascend MindSpeed `--swap-attention` paired with FlashAttention and `CPU_AFFINITY_CONF` NUMA pinning), keeping per-layer offloaded bytes within $B_{\text{act}} \le \text{BW}_{\text{D2H}} \cdot T_{\text{fwd}}$.
3. **Tier 3 (Extreme context 64K–256K or deep PP): Full/Partial AC + `offload_block_input` or FP8 activation storage**. At extreme sequence lengths, even checkpoint boundary inputs $L \cdot 2sbh$ (multiplied by $p$ in-flight micro-batches on Stage 0) reach tens of GiB. Combine Full/Partial AC with asynchronous boundary-input offloading (`offload_block_input=True`) or fine-grained FP8 activation storage (such as DeepSeek-V3 §3.4 or TorchTitan `Float8Blockwise128Quantizer`, validated against numerical tolerance).

| Training Workload | Recommended Strategy Combination | Key Parameters & Guardrails |
| :--- | :--- | :--- |
| **Mid-sized / short context (4K–8K), slight memory tightness** | Module Selective (`layernorm` + `moe_act`) or small Partial `block` | Avoid Full AC's $33\%$ compute tax; verify FlashAttention is active first |
| **Large dense model + FSDP2 + `torch.compile`** | Auto-SAC (`activation_memory_budget`) or `torch_remat` regions | Enforce `TP → AC → compile → FSDP2` to prevent double `AllGather`; sweep `budget = 0.7 → 0.5 → 0.3` |
| **Large MoE + MLA (up to 64K)** | Selective Recompute (`layernorm`, `mla_up_proj`, `moe_act` / `routed_experts.w13`) | Lock routing indices, never replay cross-node EP `All-to-All`; optionally pair with FP8 saved activations |
| **Deep PP 1F1B ($p \ge 4$)** | Stage-graded AC (heavy on Stage 0, minimal on last stage) | Exploit lower in-flight micro-batch count on Stage $p-1$ to offset LM Head straggler latency |
| **Ultra-long context (64K–256K) or tight single-node HBM** | Selective/Full AC + Async CPU Offload / MindSpeed `--swap-attention` | Enforce $B_{\text{act}} / \text{BW}_{\text{D2H}} \le T_{\text{fwd}}$, enable NUMA pinning, set `respect_saved_tensors_hooks` explicitly when nesting SAC |

---

## 6. References

1. Tianqi Chen, Bing Xu, Chiyuan Zhang, Carlos Guestrin. **[Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)**. arXiv:1604.06174, 2016. — Introduces segmented activation checkpointing and the $O(\sqrt{N})$ memory bound discussed in Section 3.1.
2. Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, Bryan Catanzaro. **[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)**. MLSys 2023 / arXiv:2205.05198, 2022. — Derives the $sbh(34 + 5\frac{as}{h})$ per-layer activation ledger, Sequence Parallelism sharding, and Selective Activation Recomputation in Sections 1.2 and 3.3.
3. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024 (Section 3.4). — Details fine-grained recomputation of RMSNorm, MLA up-projections, and SwiGLU alongside fine-grained FP8 activation storage in Sections 1.3, 3.3, and 5.2.
4. PyTorch Upstream Source (`pytorch/pytorch`, commit `71e4e4f5`). **[`torch/utils/checkpoint.py`](https://github.com/pytorch/pytorch/blob/71e4e4f51f19858ece5de4e5046aff6c0fb35efe/torch/utils/checkpoint.py)**, **[`torch/distributed/algorithms/_checkpoint/checkpoint_wrapper.py`](https://github.com/pytorch/pytorch/blob/71e4e4f51f19858ece5de4e5046aff6c0fb35efe/torch/distributed/algorithms/_checkpoint/checkpoint_wrapper.py)**, and **[`torch/_functorch/partitioners.py`](https://github.com/pytorch/pytorch/blob/71e4e4f51f19858ece5de4e5046aff6c0fb35efe/torch/_functorch/partitioners.py)**. GitHub, 2026. — Covers `CheckpointFunction` vs `_checkpoint_without_reentrant` (Sections 2.2–2.4), `CheckpointPolicy` / `__torch_dispatch__` SAC (Section 3.4), and `min_cut_rematerialization_partition` knapsack solvers (Section 3.5).
5. NVIDIA Megatron-LM (`NVIDIA/Megatron-LM`, commit `30968f9b`). **[`megatron/core/transformer/transformer_config.py`](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/transformer/transformer_config.py)**, **[`megatron/core/activation_policy/recompute/checkpointing.py`](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/activation_policy/recompute/checkpointing.py)**, and **[`megatron/core/activation_policy/recompute/recompute.py`](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/activation_policy/recompute/recompute.py)**. GitHub, 2026. — Covers `recompute_modules`, `uniform`/`block` modes, `CheckpointWithoutOutput`, and `distribute_saved_activations` (Sections 3.1–3.3 and 4.1).
6. PyTorch TorchTitan (`pytorch/torchtitan`, commit `e57a7673`). **[`torchtitan/distributed/activation_remat.py`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/activation_remat.py)** and **[`torchtitan/distributed/ACTIVATION_REMAT.md`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/ACTIVATION_REMAT.md)**. GitHub, 2026. — Covers `torch_remat` semantic regions, `DefaultActivationRematConfig`, `BlockRematOverride`, and FSDP2 / `ActivationStore` integration (Sections 3.2, 3.4, and 4.2).
7. Ascend MindSpeed (`Ascend/MindSpeed`, commit `b2d2e775`). **[MindSpeed Memory & Swap Documentation](https://github.com/Ascend/MindSpeed/tree/b2d2e775865c758fde4084d3c0aef8f5abd2bd53/docs/zh/features)**. GitHub, 2026. — Covers Ascend NPU `--swap-attention` and selective recomputation co-design boundaries (Section 5).
