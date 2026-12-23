---
title: "Low-Precision Training in TorchTitan and TorchAO: Float8, MXFP8, NVFP4, and MoE Grouped GEMM"
subtitle: "From bit layouts and scaling granularities to dense three-GEMM mechanics, FSDP2 parameter lifecycles, and MoE grouped GEMM"
keywords: ["FP8", "MXFP8", "NVFP4", "TorchTitan", "FSDP2"]
summary: "Low-precision training requires co-designing scaling granularity, backward transpose consistency, FSDP2 parameter lifecycles, and MoE alignment constraints. Grounded in upstream TorchTitan and TorchAO source code, this note examines Float8, MXFP8, and NVFP4 across dense linear and MoE grouped GEMM paths, along with hardware selection and stability debugging checklists."
sourceUpdated: "2026-12-23"
---

Large language model pre-training has long relied on BF16 mixed precision, yet GEMM compute throughput and off-chip memory bandwidth increasingly constrain training scale. Pushing linear and MoE expert projections down to 8-bit and 4-bit floating-point formats is now a primary lever for accelerating Hopper and Blackwell clusters.

This note is grounded in upstream `pytorch/torchtitan` (verified at commit `fc475e1f8713`, 2026-12-22, plus pre-removal Float8 reference `6bbfbdd5e8^`) and `pytorch/ao` (verified at commit `3e2683f61744`, 2026-12-14), alongside the OCP Microscaling (MX) v1.0 specification and NVIDIA's NVFP4 pre-training report. It traces low-precision training end to end, from numerical formats and three-GEMM scaling rules to FSDP2 lifecycles and MoE grouped execution.

## Why Training Moves Beyond BF16

Low-precision training improves throughput through both higher Tensor Core math rates and lower memory traffic. Consider a single weight matrix $W \in \mathbb{R}^{N \times K}$ with $K = 4096$ and $N = 8192$ ($33{,}554{,}432$ parameters). Its storage footprint scales linearly with element bitwidth:

| Storage Format | Bits per Parameter | Footprint for $4096 \times 8192$ Weight | Memory Traffic vs. BF16 |
| :--- | :---: | :---: | :---: |
| FP32 | 32 bit (4 B) | 128 MiB | $2.0\times$ |
| BF16 / FP16 | 16 bit (2 B) | 64 MiB | $1.0\times$ |
| FP8 (E4M3 / E5M2) | 8 bit (1 B) | 32 MiB | $0.5\times$ |
| FP4 (E2M1, two values packed per byte) | 4 bit (0.5 B) | 16 MiB | $0.25\times$ |

On the compute side, Hopper (SM90) Tensor Cores deliver $2\times$ peak FP8 throughput over BF16. Blackwell (SM100) adds native microscaled MXFP8 instructions and doubles peak throughput again for FP4 ($4\times$ BF16).

Two numerical properties prevent naive truncation from working during training:

1. **Limited dynamic range and outlier amplification**: Transformer activations and gradients frequently contain isolated outlier channels. A coarse scale factor stretches the representable range to fit those outliers, pushing normal entries into underflow and stalling or diverging convergence.
2. **High-precision optimizer updates**: Per-step parameter updates are typically $10^{-3}$ to $10^{-5}$ smaller than weight magnitudes. Narrow floating-point mantissas cannot resolve those increments, so quantization errors would stall updates if accumulated directly into weights.

TorchTitan and TorchAO enforce a shared architectural boundary built on two principles:

- **Persistent parameters stay in high precision**: Model parameters live in FP32 (or `precision.dtype`), and optimizer updates, gradient reductions, and checkpoints all operate in high precision. Quantized operands exist only transiently around GEMM execution.
- **Clear framework-kernel separation**: TorchTitan owns config-time model transforms, autograd integration, recipe selection, and distributed FSDP2/TP/EP operand lifecycles. TorchAO supplies the low-level quantization, scale-layout swizzling, Random Hadamard Transform (RHT), and `F.scaled_mm` / `torch._scaled_grouped_mm` kernels.

> [!NOTE] Upstream TorchTitan Evolution
> In October 2026 (PR `#4961`, commit `6bbfbdd5e8`), `pytorch/torchtitan` removed its legacy `torchtitan/quantization/float8/` wrapper so that `torchtitan/quantization/` focuses on Blackwell (SM100+) native **MXFP8** and **NVFP4** across both dense `Linear` and MoE `GroupedLinear` layers. Config-time hooks were also refactored from `*Converter` to `QuantizationTransform` (PR `#6164`). For Hopper (SM90) and Ada (SM89) clusters, standard Float8 training remains maintained in `torchao.float8` with full FSDP2 support. Covering all three formats side by side clarifies the cross-generation design trade-offs.

## Format and Scaling Granularity Ladder: BF16, Float8, MXFP8, and NVFP4

As element bitwidth shrinks, preserving BF16-level convergence shifts the numerical budget toward **finer-grained shared scale factors** and **distribution shaping**. Moving from BF16 to Float8, MXFP8, and NVFP4 tightens scaling blocks from an entire tensor down to 32-element and 16-element micro-blocks.

![Bit layout, scaling granularity, dequantization formula, and effective bitwidth across BF16, Float8, MXFP8, and NVFP4](./assets/lowprec-format-scaling-ladder.svg)

### Float8: E4M3/E5M2 and Tensorwise vs. Rowwise Recipes

Micikevicius et al. standardized two 8-bit floating-point interchange formats:

- **E4M3 (`torch.float8_e4m3fn`)**: 1 sign bit, 4 exponent bits, and 3 mantissa bits. It omits infinities to maximize mantissa precision and finite dynamic range ($\pm 448$), making it the standard choice for activations and weights.
- **E5M2 (`torch.float8_e5m2`)**: 1 sign bit, 5 exponent bits, and 2 mantissa bits. It matches FP16 exponent range and was originally used for gradients; with finer scaling granularity, modern recipes (such as `torchao.float8` `rowwise` and DeepSeek-V3) use E4M3 across both forward and backward passes.

In `torchao.float8` (and pre-`#4961` TorchTitan `Float8Linear`), dynamic quantization maps a tensor $X$ into E4M3 via an FP32 multiplier $s$:

$$
s = \frac{q_{\max}}{\max(\text{amax}(X), \epsilon)}, \qquad Q = \text{cast}_{\text{e4m3}}\!\left(\text{clip}(X \cdot s, -q_{\max}, q_{\max})\right)
$$

The kernel receives the reciprocal $s^{-1}$ to restore scale during accumulation. `torchao.float8` exposes three standard recipes:

1. **`tensorwise`**: One FP32 scale per tensor. It has the lowest cast overhead and is the only Float8 recipe that supports FP8 FSDP2 pre-all-gather communication, at the cost of high sensitivity to isolated outliers.
2. **`rowwise`**: One FP32 scale per logical row of the LHS operand and per logical column of the RHS operand, rounded down to a power of two (`round_scales_to_power_of_2=True`) to avoid mantissa rounding error during rescaling. Outliers stay isolated within a single row or column.
3. **`rowwise_with_gw_hp`**: Keeps FPROP and DGRAD in FP8 while running the numerically sensitive WGRAD GEMM in BF16 (`torch.mm`), and relaxes the DGRAD weight scale to a `tensorwise` scalar to reduce transpose rescaling cost.

### MXFP8: OCP 1x32 Microscaling and E8M0 Shared Exponents

On Hopper, DeepSeek-V3 demonstrated the convergence benefits of fine-grained block scaling in software using $1 \times 128$ activation tiles and $128 \times 128$ weight blocks with periodic FP32 promotion. Blackwell (SM100) brings block-scaled execution directly into Tensor Core hardware through the **OCP Microscaling Formats (MX) v1.0** standard.

MXFP8 partitions tensors into contiguous blocks of $k = 32$ elements, each sharing a single **E8M0 (`torch.float8_e8m0fnu`)** scale factor:

- E8M0 has 8 exponent bits, 0 mantissa bits, and no sign bit, representing pure powers of two $2^{e_b - 127}$.
- Adding 8 bits per 32 elements gives a compact effective bitwidth of $8 + 8/32 = 8.25\text{ bits/element}$.
- Dequantization reduces to a power-of-two exponent shift inside the Tensor Core pipeline:

$$
x_i \approx 2^{e_b - 127} \cdot q_{i,\text{e4m3}}, \qquad b = \lfloor i / 32 \rfloor
$$

In TorchTitan's `MXFP8Linear`, activations use standard $1 \times 32$ blocks while weights use $32 \times 32$ square scale tiles (so 32 contiguous $1 \times 32$ groups share one E8M0 scale). Both weight and activation paths pin E8M0 scale rounding to **`RCEIL`** (round-up ceiling) to prevent overflow clipping.

### NVFP4: Two-Level Scaling, RHT, and Stochastic Rounding

At 4-bit floating point (FP4 `E2M1`, packed two values per byte in `torch.float4_e2m1fn_x2`), each element has only 16 discrete representable values (maximum magnitude $\pm 6.0$). Even with 16-element blocks, power-of-two E8M0 scales waste too much of that tiny dynamic range.

NVIDIA's *Pretraining Large Language Models with NVFP4* (arXiv:2509.25149) and Blackwell SM100 hardware combine three mechanisms:

1. **Two-level scaling**: Every 16 elements share an **E4M3** micro-block scale (whose 3 mantissa bits hug block maxima far more tightly than E8M0), paired with a per-tensor **FP32 global scale** that keeps E4M3 block scales within range. Effective storage is $4 + 8/16 = 4.50\text{ bits/element}$ (plus one FP32 scalar per tensor):

$$
x_i \approx s_{\text{fp32}} \cdot s_{b,\text{e4m3}} \cdot q_{i,\text{e2m1}}, \qquad b = \lfloor i / 16 \rfloor
$$

2. **Random Hadamard Transform (RHT)**: Before quantization, 16-element vectors along the contraction axis are multiplied by a signed orthogonal Hadamard matrix $H_D = \frac{1}{\sqrt{16}} H_{16} \operatorname{diag}(d)$ ($d \in \{-1, +1\}^{16}$), spreading outlier energy evenly across all 16 entries. Because $H_D^\top H_D = I$, applying the **same** sign vector $d$ to both GEMM operands cancels out inside the inner product:

$$
(X H_D)(W H_D)^\top = X H_D H_D^\top W^\top = X W^\top
$$

3. **Stochastic rounding (SR) in backward**: Deterministic round-to-nearest on a coarse 4-bit grid systematically zeroes small gradients and introduces bias. NVFP4 applies Philox-seeded stochastic rounding when quantizing backward gradients $dY$, preserving unbiased gradient expectations while keeping deterministic rounding in forward.

| Format | Element Dtype | Scale Dtype and Granularity | Effective Bits | Hardware Target | Primary Framework Path |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **BF16** | `bfloat16` | None | 16.00 b | SM80+ | Native PyTorch |
| **Float8** | `float8_e4m3fn` | FP32 (`tensorwise` / `rowwise`) | 8.00–8.03 b | SM89 / SM90 / gfx942 | `torchao.float8` (removed from TorchTitan in `#4961`) |
| **MXFP8** | `float8_e4m3fn` | E8M0, $1 \times 32$ act / $32 \times 32$ weight | 8.25 b | SM100+ (B200/GB200/GB300) | `torchtitan.quantization.mxfp8` |
| **NVFP4** | `float4_e2m1fn_x2` | E4M3 $1 \times 16$ + FP32 global | 4.50 b | SM100+ (experimental) | `torchtitan.quantization.nvfp4` |

## Dense Linear Three-GEMM Mechanics and Scaling Axes

A bias-free linear layer executes three matrix multiplications across forward and backward passes. Let $X \in \mathbb{R}^{M \times K}$ denote flattened input activations ($M$ tokens), $W \in \mathbb{R}^{N \times K}$ the weight matrix, and $dY \in \mathbb{R}^{M \times N}$ the upstream output gradient:

$$
\text{FPROP: } Y = X W^\top \in \mathbb{R}^{M \times N}, \qquad
\text{DGRAD: } dX = dY \, W \in \mathbb{R}^{M \times K}, \qquad
\text{WGRAD: } dW = dY^\top X \in \mathbb{R}^{N \times K}
$$

To factor block scales outside low-precision dot products, **scaling groups must align along the GEMM contraction axis**:

- **FPROP** contracts along $K$: $X$ scales rowwise along $K$, and $W^\top$ scales colwise along $K$ (rows of $W$).
- **DGRAD** contracts along $N$: $dY$ scales rowwise along $N$, and $W$ scales colwise along $N$.
- **WGRAD** contracts along the token axis $M$: both $dY^\top$ and $X$ must scale colwise along $M$.

![Contraction-axis scaling, weight operand reuse, and saved-activation policies across FPROP, DGRAD, and WGRAD](./assets/lowprec-three-gemm-flow.svg)

The table below compares operand granularity and caching behavior across all four dense recipes:

| Operand / Property | Float8 (`rowwise`) | Float8 (`rowwise_with_gw_hp`) | MXFP8 (`MXFP8Linear`) | NVFP4 (`NVFP4Linear`) |
| :--- | :--- | :--- | :--- | :--- |
| **FPROP activation $X$** | Rowwise over $K$, `(M, 1)` | Rowwise over $K$, `(M, 1)` | $1 \times 32$ rowwise (`RCEIL`) | RHT + $1 \times 16$ + global FP32 |
| **FPROP weight $W^\top$** | Colwise over $K$, `(1, N)` | Colwise over $K$, `(1, N)` | **$32 \times 32$ square (shared qdata)** | $1 \times 16$ + global FP32 (copy 1) |
| **DGRAD gradient $dY$** | Rowwise over $N$, `(M, 1)` | Rowwise over $N$, `(M, 1)` | $1 \times 32$ rowwise (`RCEIL`) | RHT + $1 \times 16$ + global (SR) |
| **DGRAD weight $W$** | Colwise over $N$, `(1, K)` | **Tensorwise scalar** | **Same $32 \times 32$ qdata** | $1 \times 16$ + global FP32 (copy 2) |
| **WGRAD gradient $dY^\top$** | Colwise over $M$, `(N, 1)` | Unquantized (BF16 `torch.mm`) | $32 \times 1$ colwise (`RCEIL`) | RHT + $1 \times 16$ + global (SR) |
| **WGRAD activation $X$** | Colwise over $M$ in backward | Unquantized (BF16) | `bf16` in backward; `mxfp8` pre-cast in forward | Pre-cast and saved as FP4 colwise codes |
| **Cached weight qdata copies** | 2 independent copies | 2 independent copies | **1 shared copy** | 2 independent copies + `weight_amax` |
| **Saved activation for WGRAD** | Original BF16 (only option) | Original BF16 | `bf16` (default) or `mxfp8` (opt-in) | FP4 colwise codes + scales + amax |
| **`use_fast_accum`** | FPROP `True`; backward `False` | Same | Native hardware block-scaled kernel | Native hardware FP4 block-scaled kernel |

### Why Only MXFP8 Shares a Single Weight qdata via 32x32 Tiles

Weight $W$ participates in two transposed contractions: along $K$ in FPROP ($W^\top$) and along $N$ in DGRAD ($W$).

For directional scales—Float8 `rowwise` and NVFP4 $1 \times 16$ micro-blocks—a scale computed along $K$ is invalid along $N$. After FSDP unshards $W$, those formats must quantize and cache **two independent** `qdata` buffers (one for FPROP, one for DGRAD).

MXFP8 avoids storing two weight copies by quantizing dense weights in **$32 \times 32$ square tiles** (`triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale`). Because the tile side equals the 32-element OCP MX block size, every $32 \times 32$ tile is simultaneously a valid collection of $1 \times 32$ blocks along $K$ and along $N$. It is transpose-invariant: FPROP reads `weight_qdata_dgrad_NK.t()` directly without extra allocation, while only the two scale tensors differ in memory layout (pre-arranged into Blackwell `tcgen05` `SwizzleType.SWIZZLE_32_4_4` grids).

Two implementation details in `torchtitan/quantization/mxfp8/linear.py` protect numerical consistency:
1. The $32 \times 32$ weight quantizer hardcodes `RCEIL`, so TorchTitan explicitly pins `_MXFP8_SCALING_MODE = "rceil"` on activation and gradient casts rather than relying on TorchAO defaults, preventing silent scale-rounding drift between LHS and RHS.
2. Forward activations are quantized per token row (`1x32` within each row) with zero cross-token reduction, guaranteeing causal independence across sequence positions.

### Saved-Activation Policies for WGRAD and Activation Checkpointing Trade-offs

Computing $dW = dY^\top X$ requires retaining $X$ from forward to backward. MXFP8 makes the memory-compute trade-off explicit via `input_activation_format_for_backward`:

- **When to keep `bf16` (conservative default)**: If an upstream operator (such as FlashAttention) already saves its BF16 output for its own backward pass, that tensor is already live in memory. Pre-quantizing and saving an additional colwise MXFP8 copy would **increase peak activation memory** by holding both BF16 and MXFP8 copies. Retaining BF16 and quantizing colwise in backward avoids duplication.
- **When to opt into `mxfp8`**: When the linear layer is the sole consumer of its BF16 input, listing its FQN in `linears_saving_inputs_for_backward_in_mxfp8` lets forward emit both rowwise (FPROP) and colwise (WGRAD) MXFP8 operands in one pass, releasing the BF16 tensor and cutting activation storage nearly in half. Built-in TorchTitan policies select `attention.qkv_linear.wqkv` and `feed_forward.w2` on Llama 3, and `attention.wkv_b`, `feed_forward.w2`, and `shared_experts.w2` on DeepSeek-V3.
- **Interaction with full activation checkpointing (AC)**: Under full AC, tensors saved during the initial forward pass are discarded and recomputed during backward. TorchTitan intentionally applies the same save policy to both executions rather than introducing recomputation detection and a second autograd contract, meaning opted-in layers compute and discard colwise MXFP8 once during initial forward.
- **NVFP4 fixed policy**: `NVFP4Linear` calls `_rht_quantize_row_col` in forward and saves only the packed FP4 colwise codes, scales, and amax (skipping them when `needs_weight=False`, added in commit `668623c79d`). Its 16-element RHT sign vector `_HARDCODED_SIGN_VECTOR` is a compile-time constant so RowParallel TP ranks sharding the contraction dimension automatically use identical orthogonal rotations without cross-rank broadcasts.

The trimmed skeleton below shows the core forward control flow of `_MXFP8LinearFunction`:

```python title="torchtitan/quantization/mxfp8/linear.py (core flow)"
class _MXFP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, weight, w_qdata_fprop_KN, w_scale_fprop,
        w_qdata_dgrad_NK, w_scale_dgrad, bias_N, save_format,
    ):
        x_MK, num_rows = _pad_rows(x.reshape(-1, x.shape[-1]).contiguous())
        save_mxfp8 = ctx.needs_input_grad[1] and save_format == "mxfp8"
        x_row_q, x_col_q, x_row_s, x_col_s = mxfp8_quantize_cuda(
            x_MK, rowwise=True, colwise=save_mxfp8, scaling_mode="rceil",
        )
        x_row_s = triton_mx_block_rearrange(x_row_s)
        if save_mxfp8:
            x_col_s = triton_mx_block_rearrange(x_col_s)

        out_MN = F.scaled_mm(
            x_row_q, w_qdata_fprop_KN,
            scale_a=x_row_s, scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=w_scale_fprop, scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            bias=bias_N, output_dtype=torch.bfloat16,
        )
        # Under FSDP2, save the _UnshardedFSDPTensor wrapper rather than raw qdata
        saved_w = (weight,) if isinstance(weight, _UnshardedFSDPTensor) else (
            w_qdata_dgrad_NK, w_scale_dgrad,
        )
        if ctx.needs_input_grad[1] and save_format == "bf16":
            ctx.save_for_backward(x, *saved_w)
        else:
            ctx.save_for_backward(x_col_q, x_col_s, *saved_w)
        ctx.num_rows, ctx.input_shape, ctx.save_format = num_rows, x.shape, save_format
        return out_MN[:num_rows].reshape(*x.shape[:-1], -1)
```

## TorchTitan and TorchAO Integration: Config Transforms and FSDP2 Lifecycle

Mutating modules post-instantiation via `setattr` easily collides with tensor parallelism, FSDP2 wrapping, and LoRA hooks. TorchTitan moves quantization into **config-time model transforms** and delegates quantized weight storage lifecycles to FSDP2's native extension protocol. For deeper background on TorchTitan's FSDP2 sharding and compiler stack, see [FSDP2, DistMuon, and FlexShard in TorchTitan](/post/torchtitan-fsdp2-distmuon-flexshard) and [Graph Compilation in Distributed Training](/post/distributed-training-graph-compilation).

![Config-time QuantizationTransform boundary between TorchTitan and TorchAO alongside pre-all-gather and post-all-gather FSDP2 low-precision paths](./assets/torchtitan-torchao-fsdp2-pipeline.svg)

### Config-Time Transforms and Dynamic TP Subclass Synthesis

In `torchtitan/config/transform/quantization.py`, four `QuantizationTransform` classes rewrite the model config tree before module construction:

- `MXFP8LinearTransform`: Walks `Linear.Config` nodes matching `fqns` (empty selects all), verifies SM100 capability and fused QKV divisibility (`head_dim % 32 == 0`), swaps in `MXFP8Linear.Config`, and binds per-layer `input_activation_format_for_backward`.
- `MXFP8GroupedLinearTransform`: Converts `GroupedLinear.Config` inside `RoutedExperts.Config` to dynamic `mxfp8_rceil` grouped linears and invokes `swap_token_dispatcher` with `pad_multiple=32`.
- `NVFP4LinearTransform`: Swaps matching dense `Linear.Config` nodes to `NVFP4Linear.Config`, typically paired with `nvfp4_bf16_tail_fqns` to keep the final ~15% of decoder blocks and the LM head in BF16.
- `NVFP4GroupedLinearTransform`: Converts matching MoE `GroupedLinear.Config` nodes, checks `in_features % 128 == 0` and `out_features % 128 == 0`, and configures `pad_multiple` as a positive multiple of 128.

To compose cleanly with `ColumnParallelLinear` and `RowParallelLinear`, `get_quantized_linear(quantized_cls, parent_cls)` in `quantization/utils.py` caches dynamically generated subclasses (such as `MXFP8ColumnParallelLinear`). Those subclasses inherit stock BF16 TP collectives (all-gather and reduce-scatter) and override only the local GEMM. In addition, `_require_stock_config` enforces transform ordering so quantization runs before `LoRATransform`, preventing quantized config reconstruction from dropping LoRA freeze semantics.

```python title="recipe_quantization_example.py"
from torchtitan.config.transform import (
    MXFP8GroupedLinearTransform,
    MXFP8LinearTransform,
    NVFP4LinearTransform,
    apply_transforms,
)
from torchtitan.quantization.nvfp4.utils import nvfp4_bf16_tail_fqns

# Example 1: Production Blackwell MXFP8 (dense + MoE routed experts)
mxfp8_config = apply_transforms(
    base_config,
    [
        MXFP8LinearTransform(
            fqns=["attention.wq", "attention.wo", "feed_forward"],
            linears_saving_inputs_for_backward_in_mxfp8=["feed_forward.w2"],
        ),
        MXFP8GroupedLinearTransform(recipe_name="mxfp8_rceil", pad_multiple=32),
    ],
)

# Example 2: Experimental NVFP4 keeping final 15% decoder blocks & LM head in BF16
nvfp4_fqns = nvfp4_bf16_tail_fqns(num_layers=32, bf16_tail_fraction=0.15)
nvfp4_config = apply_transforms(base_config, [NVFP4LinearTransform(fqns=nvfp4_fqns)])
```

### Dual FSDP2 Integration: FP8 Pre-All-Gather vs. Generic Post-All-Gather Lifecycle

Under FSDP2, parameters remain sharded across DP ranks and are gathered before compute. Two distinct low-precision FSDP2 integration patterns exist depending on whether scaling couples across the sharded dimension:

1. **Path A: `torchao.float8` Pre-All-Gather FP8 Communication (`tensorwise` only)**
   - `torchao/float8/fsdp_utils.py` wraps each local shard in `WeightWithDynamicFloat8CastTensor`.
   - After `optimizer.step()`, `precompute_float8_dynamic_scale_for_fsdp(model)` runs a single fused `torch._foreach_norm(..., ord=inf)` and one cross-DP `all-reduce(max)` to obtain the global FP32 scale for every Float8 weight.
   - Inside `fsdp_pre_all_gather`, each rank casts its local shard to `float8_e4m3fn` **before** the collective, **cutting FSDP2 parameter all-gather volume in half** (1 B/param instead of 2 B/param).
   - This optimization relies on a single per-tensor scale. Once formats require directional rowwise scales, $32 \times 32$ square tiles, or two-level NVFP4 scales across transposed orientations, pre-all-gather casting breaks down across shard boundaries and hardware swizzle layouts.

2. **Path B: TorchTitan `_fsdp_tensor.py` Post-All-Gather Unified Lifecycle (MXFP8 / NVFP4)**
   - TorchTitan implements a format-agnostic dual-subclass lifecycle using FSDP2's built-in custom-parameter extension hooks (`fsdp_pre_all_gather`, `fsdp_post_all_gather`, and `fsdp_should_release_all_gather_outputs_after_post_all_gather`):
     - **`S` (`_ShardedFSDPTensor` subclass)**: The persistent `nn.Parameter` holding the high-precision shard (FP32 master weight by default). Optimizer steps, gradient reduce-scatter, and async DCP checkpointing (`__get_tensor_shard__`) operate directly on `S`. Each format implements only `_build_operands(logical_tensor, out=None)`.
     - **`C` (`_UnshardedFSDPTensor`, generic, never subclassed)**: A **storage-free** wrapper for one unshard lifetime that holds only the format's `operands` dataclass fields. `__tensor_flatten__` exposes those fields to FSDP2 as managed inner tensors. Derived views (such as MXFP8's `weight_qdata_fprop_KN` returning `.t()`) must live on `@property` so FSDP2 never double-frees aliased storage at reshard.
   - **Step-by-step unshard-to-reshard sequence**:
     1. **`fsdp_pre_all_gather`**: Casts `S._tensor` to BF16 (`mp_policy.param_dtype`). For unevenly sharded dimensions, pads the shard to $\lceil L_{\text{shard}} / W \rceil$ to match FSDP2's padded size and prevent short ranks from hanging in all-gather. When sharded along a non-zero axis (e.g., stacked `[N, F, D]` weights on `Shard(1)`, commit `55e1131af9`), encodes `shard_dim` inside `metadata`.
     2. **All-Gather**: Gathers the temporary replicated BF16 tensor across DP ranks.
     3. **`fsdp_post_all_gather`**: Restores layout and calls `narrow` to drop padding rows before quantization (padding rows must never enter the quantizer—they would occupy real scale tiles or appear as phantom experts). On the first unshard (`out is None`), calls `S._build_operands` to create `C`; on subsequent unshards (`out is C`), refills inner tensors in place under `torch.autograd._unsafe_preserve_version_counter` and enforces `_validate_refilled_tensor_identity`. FSDP2 then immediately frees the temporary BF16 all-gather buffer because `fsdp_should_release_all_gather_outputs_after_post_all_gather()` returns `True`.
     4. **Forward / Backward**: Autograd saves the wrapper `C` rather than raw `qdata` tensors so saved references survive reshard and refill.
     5. **Reshard**: FSDP2 frees the storage of `C`'s inner tensors while keeping `C` alive for autograd.

The `reshard_after_forward` (RAF) flag trades peak memory against weight-quantization frequency:

- **`RAF=False`**: `C` stays allocated from first unshard through final backward reshard—quantizing weights **1 time per step** and reusing operands across pipeline microbatches, while keeping operand buffers resident during forward.
- **`RAF=True`**: Frees operand storage after forward and refills in place before backward—quantizing weights **2 times per step** to lower forward peak memory.

Without FSDP (single GPU or pure TP), modules detect a non-`_UnshardedFSDPTensor` weight and quantize dynamically under `torch.no_grad()` on every forward call without cross-call caching. Under GraphTrainer's SimpleFSDP backend, SimpleFSDP reconstructs the full weight itself, constructs `C` inside its parametrization, and attaches the gradient edge directly.

| Format and Path | Operands Dataclass | FSDP2-Managed Inner Tensors | Weight Storage Property |
| :--- | :--- | :--- | :--- |
| **MXFP8 Dense** | `_MXFP8LinearOperands` | `weight_qdata_dgrad_NK`, `weight_scale_fprop_swizzled`, `weight_scale_dgrad_swizzled` | **3 tensors, 1 shared qdata**; FPROP uses `.t()` property |
| **NVFP4 Dense** | `_NVFP4LinearOperands` | FPROP `qdata`/`scale`, DGRAD `qdata`/`scale`, `weight_amax` | **5 tensors, 2 independent packed FP4 qdata** |
| **Float8 Dense (pre-`#4961`)** | `_Float8LinearOperands` | FPROP `qdata`/`scale`, DGRAD `qdata`/`scale` | 4 tensors, 2 independent E4M3 qdata |
| **Float8 Grouped (pre-`#4961`)** | `_Float8GroupedLinearOperands` | `[E, I, O]` / `[E, O, I]` qdata + 2 per-expert scales | 4 tensors, per-expert rowwise |
| **MXFP8 / NVFP4 Grouped** | No FSDP operand cache | — | Weights quantized dynamically inside TorchAO grouped kernels |

## Low-Precision Paths for MoE Grouped GEMM

In Mixture-of-Experts (MoE) models, most compute concentrates inside routed-expert `GroupedLinear` projections. Unlike dense layers, **each expert receives a dynamic, uneven token count**, and low-precision scaling must respect expert group boundaries across expert parallelism (EP). For FSDP2 + EP `DeviceMesh` topology and MoE stability background, see [FSDP2 and EP DeviceMesh Design in VeOmni](/post/veomni-fsdp2-ep-devicemesh-design) and [Latent MoE Architecture and Stability](/post/latent-moe-architecture-and-stability).

![MoE low-precision grouped GEMM pipeline showing high-precision router gate, padded token dispatch, alignment constraints, and per-format guardrails](./assets/moe-grouped-gemm-lowprec-flow.svg)

### Token Dispatch, Per-Expert Alignment Padding, and Per-Group Scaling

Low-precision MoE execution proceeds in four stages:

1. **High-precision router gate**: The gating linear layer has negligible FLOPs but controls discrete routing topology; it stays in BF16/FP32 and is never quantized.
2. **Automatic padded token dispatcher swap**: Applying `MXFP8GroupedLinearTransform` or `NVFP4GroupedLinearTransform` triggers `swap_token_dispatcher()` on `RoutedExperts.Config`, replacing `AllToAllTokenDispatcher` with `TorchAOTokenDispatcher` (or configuring `HybridEPTokenDispatcher`). Dispatchers without padding support raise a `ValueError`, so EP must be enabled.
3. **Per-expert alignment padding**: Hardware `torch._scaled_grouped_mm` and block-quantization kernels require every expert's token group length to be a multiple of `pad_multiple` (16 for Float8, 32 for MXFP8—or 128 with CuTeDSL—and 128 for NVFP4). The dispatcher zero-pads each expert's slice and passes cumulative `int32` group boundaries in `offsets_E`.
4. **Scaled grouped GEMM and unpad combine**: FPROP ($[R, I] \times [E, I, O]$), DGRAD ($[R, O] \times [E, O, I]$), and WGRAD run via `torch._scaled_grouped_mm`, emit BF16 outputs, strip padded rows, and run BF16 EP all-to-all combine back to token positions.

During backward WGRAD, MoE differs sharply from dense layers: a dense layer scales all $M$ tokens together along columns, whereas `[R, I]` concatenates $E$ distinct experts with very different activation distributions. **Colwise scales must be computed independently inside each expert's token slice** bounded by `offsets_E` (for example, `triton_fp8_per_group_colwise_scales_dual` in Float8 and `triton_mx_block_rearrange_2d_K_groups` in MXFP8).

### Format Differences Across Float8, MXFP8, and NVFP4 Grouped Paths

| Dimension | Float8 Grouped (`torchao.prototype.moe_training`) | MXFP8 Grouped (`MXFP8GroupedLinear`) | NVFP4 Grouped (`NVFP4GroupedLinear`) |
| :--- | :--- | :--- | :--- |
| **Autograd entry** | `fp8_grouped_mm` (per-expert rowwise) | TorchAO `_quantize_then_scaled_grouped_mm` | TorchAO `_to_nvfp4_rht_rs_then_scaled_grouped_mm` |
| **Weight scaling** | Per-expert rowwise FP32 scale | **$1 \times 32$ dynamic (E8M0, `mxfp8_rceil`)** | $1 \times 16$ E4M3 + FP32 + RHT + backward SR |
| **FSDP weight cache** | Dual cached qdata (legacy TorchTitan path) | None; quantized on the fly per grouped GEMM | None; quantized on the fly per grouped GEMM |
| **Token group `pad_multiple`** | 16 | 32 (128 for CuTeDSL) | 128 (plus `in_features`, `out_features % 128 == 0`) |
| **Hardware target** | SM89 / SM90+ | SM100+ (Blackwell) | SM100+ (Blackwell) |

Two source-level constraints in the MXFP8 grouped path deserve special attention:

1. **Why MXFP8 grouped weights fall back to $1 \times 32$ instead of $32 \times 32$**: Although $32 \times 32$ transpose invariance applies mathematically to 3D expert weights just as it does to dense weights, TorchTitan delegates MXFP8 grouped execution to `torchao.prototype.moe_training`, which does not yet implement $32 \times 32$ grouped weight scaling. Square grouped weight scales remain listed as future work in TorchTitan's documentation.
2. **Fused gate/up boundary alignment**: SwiGLU experts store fused gate and up projections as `[E, 2, F, D]` and flatten zero-copy to `[E, 2F, D]` before quantization. If the per-projection width $F$ is not divisible by 32, a backward colwise 32-element scale block **straddles the gate/up boundary**, mixing two unrelated projections under one E8M0 exponent and degrading accuracy. Model configs must therefore enforce $32 \mid F$.

## Practical Selection, Alignment Constraints, and Stability Debugging

Running low-precision training reliably at cluster scale depends on aligning three engineering axes together: **hardware generation**, **dimension divisibility**, and **sensitive-layer precision boundaries**.

![Hardware and recipe routing across Hopper and Blackwell alongside the Transformer sensitive-layer precision map](./assets/lowprec-hardware-selection-matrix.svg)

### Hardware Prerequisites, Shape Alignment, and Upstream Benchmark Reference

Every format enforces strict divisibility checks at config-transform time or forward entry:

| Format | Local Weight Dims (Post-TP) | Activation / Token Alignment | Structural Constraints |
| :--- | :--- | :--- | :--- |
| **Float8** | `in % 16 == 0`, `out % 16 == 0` | MoE `pad_multiple = 16` | Skip small $(K, N)$ layers where cast overhead outweighs GEMM gains |
| **MXFP8** | `in % 32 == 0`, `out % 32 == 0` | Dense auto-pads rows to 32; MoE `pad_multiple = 32` | Fused QKV requires `head_dim % 32 == 0`; fused gate/up requires `F % 32 == 0`; CuTeDSL fused kernels need 128 alignment and strict `nvidia-cutlass-dsl` pinning |
| **NVFP4** | `in % 128 == 0`, `out % 128 == 0` | Flattened token rows `% 128 == 0`; MoE `pad_multiple = 128` | Models with non-128-aligned dense FFN widths (e.g., DeepSeek-V3 16B `10944`) skip dense FFN via `nvfp4_ffn_submodules` and quantize only `shared_experts` |

> [!TIP] Why TorchTitan Defers CuTeDSL Fused MXFP8 Cast Kernels on Dense Linears
> Comments in `torchtitan/quantization/mxfp8/linear.py` document a concrete systems trade-off: TorchAO's `mxfp8_quantize_2d_{1x32,32x1}_cutedsl` fuses cast and scale swizzle into one kernel, measuring `2.4–3.2x` faster on GB200 with bitwise-identical output. Dense linears hold off switching by default for three reasons: (1) the fused kernel forces token counts to multiples of 128, enlarging small-microbatch GEMMs whereas the split path pads only the scale tensor to 128 rows; (2) it introduces hard dependencies on `nvidia-cutlass-dsl` and `apache-tvm-ffi`; and (3) version compatibility is narrow (`cutlass-dsl` 4.6.0 changed `nvvm.cvt_packfloat*` builders and broke TorchAO's kernels).

Published upstream TorchTitan and TorchAO Blackwell benchmarks (with `torch.compile` enabled) illustrate the practical payoff on large GEMM shapes:

- **Dense MXFP8**: On a single 8×B200 node (Llama 3 shapes, `seq_len=8192`, FSDP2), `mxfp8_cublas` reaches **+20.0%** median tokens/s over BF16 and `mxfp8_cublas_rceil` reaches **+16.1%** at nearly flat peak memory. Across a 2K+ B200 Crusoe cluster, end-to-end speedup reaches up to **1.28×** with 3,000-step C4 loss tracking BF16 closely.
- **MoE MXFP8**: On a 64-node, 512-GPU GB200 cluster training Llama 4 Scout (FSDP + EP=16, excluding `output`, `router.gate`, and small `wk`/`wv`), throughput rises from 6,169 to 7,401 tokens/s (**+20.3%**, with `1.4–1.8×` grouped-GEMM microbenchmark speedups) and matches BF16 convergence over 3,000 steps.
- **Mixed NVFP4 + MXFP8 (experimental)**: On 64×GB300 training DeepSeek-V3 671B (EP=32, MXFP8 on `wq`/`wo` attention projections, NVFP4 on FFN and all 61 routed expert layers), throughput reaches **1.33×** the BF16 control (2,935 vs. 2,198 tokens/s per GPU) while saving 7.24 GiB peak reserved memory. Reaching the 3.60 validation cross-entropy target takes 7.0% more steps (46 vs. 43), still cutting wall-clock time-to-target to roughly **0.75×** of BF16.

### Sensitive-Layer Precision Guardrails and Loss-Divergence Checklist

Across Hopper Float8 and Blackwell MXFP8/NVFP4, keep the following modules in BF16 or FP32:

1. **Embeddings and LM head**: Output logits feed directly into cross-entropy softmax, where quantization noise amplifies exponentially.
2. **RMSNorm, positional encodings, SDPA, and MoE router gates**: Low FLOP share but high sensitivity to distribution shifts and discrete routing decisions.
3. **Small linear projections**: Narrow GQA `attention.wk` / `attention.wv` or auxiliary projections where quantization and swizzle overhead exceeds GEMM savings.
4. **NVFP4 trailing decoder blocks and late BF16 switch**: Following NVIDIA's NVFP4 study (arXiv:2509.25149) and scaling ablations, keep roughly the **final 15%** of decoder blocks in BF16 via `nvfp4_bf16_tail_fqns` (e.g., layers 27–31 on a 32-layer model). If matching final BF16 loss tightly is required, resume from a checkpoint in BF16 shortly before learning-rate decay begins (Appendix D shows forward quantization drives most of the residual gap; because TorchTitan does not yet switch FPROP alone to BF16, a full-BF16 finish serves as the practical fallback).

When low-precision training exhibits loss spikes, persistent drift from a BF16 baseline, or NaNs, isolate the fault systematically (for broader precision isolation workflows, see [Precision Debugging Methodology for RL Training](/post/rl-training-precision-debugging-methodology)):

1. **Bisect recipes to separate FPROP from WGRAD**: Under Float8, switch to `rowwise_with_gw_hp` to test whether WGRAD quantization causes the drift. Under NVFP4, verify that the LM head and final ~15% blocks remain in BF16, and compare against MXFP8 to isolate 4-bit grid noise from distributed wrapper bugs.
2. **Audit alignment and fused-projection boundaries**: Verify `head_dim % 32 == 0` on fused QKV and $32 \mid F$ on fused SwiGLU gate/up expert weights, and confirm that FSDP `narrow` and token-dispatcher unpadding strip every padded row before quantization or loss computation.
3. **Check rounding and RNG invariants across ranks**: Confirm that MXFP8 pins `RCEIL` on weights, activations, and gradients alike; confirm that NVFP4 RowParallel TP ranks share the identical RHT sign vector and advance Philox `_sr_seed` properly during backward.
4. **Profile cast overhead and activation ownership**: With `torch.compile` active, inspect time spent in `mxfp8_quantize_cuda` and `triton_mx_block_rearrange`. If peak memory increases unexpectedly, verify that `linears_saving_inputs_for_backward_in_mxfp8` did not select a layer whose BF16 input is already retained by an upstream op.
5. **Track per-layer gradient norms and `amax` spikes**: Run a short deterministic comparison (fixed seed, identical data slice) logging per-layer outputs and `grad_norm`, paying close attention to early/late blocks and MoE capacity factors (an overly tight capacity factor can make low-precision routing drop more tokens than BF16, confounding numerical error with token drops).

## References

1. Paulius Micikevicius et al. **[FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)**. arXiv:2209.05433, 2022. — Defines the E4M3 and E5M2 8-bit floating-point interchange formats and scaling rules for deep learning training and inference.
2. Bita Darvish Rouhani et al. **[OCP Microscaling Formats (MX) Specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)**. Open Compute Project, 2023. — Specifies 32-element microscaling blocks and E8M0 shared exponents underlying MXFP8 and MXFP4.
3. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Demonstrates software block-wise FP8 training ($1 \times 128$ activations, $128 \times 128$ weights) on Hopper and documents DGRAD sensitivity.
4. TorchAO Team. **[TorchAO: PyTorch-Native Training-to-Serving Model Optimization](https://arxiv.org/abs/2507.16099)**. arXiv:2507.16099, 2025. — Presents TorchAO's tensor-subclass abstractions, FP8 training recipes, and unified training-to-serving workflows.
5. NVIDIA. **[Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)**. arXiv:2509.25149, 2025. — Introduces two-level scaling ($1 \times 16$ E4M3 + FP32), RHT, backward stochastic rounding, trailing BF16 layers, and late high-precision switching.
6. OpenReview Authors. **[What Matters for NVFP4 Training? A Scaling Study of Low-Precision Pre-Training Recipes](https://openreview.net/pdf?id=jlkIyaG32w)**. OpenReview, 2026. — Scaling study behind TorchTitan's ~15% trailing BF16 decoder-block policy for NVFP4 training.
7. PyTorch Team. **[TorchTitan Quantization Source (`pytorch/torchtitan`)](https://github.com/pytorch/torchtitan/tree/fc475e1f8713/torchtitan/quantization)**. Commit `fc475e1f8713`, 2026. — Verified source for `_fsdp_tensor.py`, `MXFP8Linear`, `NVFP4Linear`, `MXFP8GroupedLinear`, `NVFP4GroupedLinear`, and `QuantizationTransform`.
8. PyTorch Team. **[TorchAO Source (`pytorch/ao`)](https://github.com/pytorch/ao/tree/3e2683f61744/torchao)**. Commit `3e2683f61744`, 2026. — Verified source for `torchao.float8` (including `fsdp_utils.py`), `prototype.mx_formats`, and `prototype.moe_training` kernels and benchmarks.
9. PyTorch Blog. **[Accelerating 2K+ Scale Pre-training up to 1.28x with TorchAO MXFP8 and TorchTitan on Crusoe B200 Cluster](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/)**. PyTorch Blog, 2025. — Large-scale B200 dense pre-training throughput and convergence evaluation with MXFP8.
10. PyTorch Blog. **[MXFP8 Training for MoEs: 1.3x Training Speedup vs BF16 for Llama 4 Scout on GB200 Cluster Using TorchAO and TorchTitan](https://pytorch.org/blog/mxfp8-training-for-moes-1-3x-training-speedup-vs-bf16-for-llama4-scout-on-gb200-cluster-using-torchao-and-torchtitan/)**. PyTorch Blog, 2026. — Large-scale GB200 MoE grouped GEMM MXFP8 throughput and convergence results.
