---
title: "Low-Precision Training in TorchTitan and TorchAO: Float8, MXFP8, NVFP4, and MoE Grouped GEMM"
subtitle: "Numerical formats, scaling granularities, dense three-GEMM rules, FSDP2 parameter lifecycles, and MoE grouped GEMM"
keywords: ["FP8", "MXFP8", "NVFP4", "TorchTitan", "FSDP2"]
summary: "Low-precision training requires balancing scaling granularity, backward transpose consistency, FSDP2 parameter lifecycles, and MoE alignment rules. Based on upstream TorchTitan and TorchAO source code, this article describes Float8, MXFP8, and NVFP4 across dense linear and MoE grouped GEMM paths, with alignment checks and stability debugging steps."
sourceUpdated: "2026-12-29"
---

Large language model pre-training has long relied on BF16 mixed precision. However, GEMM compute throughput and off-chip memory bandwidth now constrain training scale. Moving linear and MoE expert projections to 8-bit and 4-bit floating-point formats increases throughput on Hopper and Blackwell clusters.

This article uses upstream `pytorch/torchtitan` (verified at commit `fc475e1f8713`, 2026-12-22, plus pre-removal Float8 commit `6bbfbdd5e8^`) and `pytorch/ao` (verified at commit `3e2683f61744`, 2026-12-14). It also references the OCP Microscaling (MX) v1.0 specification and NVIDIA's NVFP4 pre-training report. It covers numerical formats, three-GEMM scaling rules, FSDP2 parameter lifecycles, and MoE grouped execution.

## Why Training Moves Beyond BF16

Low-precision training increases throughput through higher Tensor Core math rates and lower memory traffic. Consider one weight matrix $W \in \mathbb{R}^{N \times K}$ with $K = 4096$ and $N = 8192$ ($33{,}554{,}432$ parameters). Its storage footprint scales linearly with element bitwidth:

| Storage Format | Bits per Parameter | Footprint for $4096 \times 8192$ Weight | Memory Traffic vs. BF16 |
| :--- | :---: | :---: | :---: |
| FP32 | 32 bit (4 B) | 128 MiB | $2.0\times$ |
| BF16 / FP16 | 16 bit (2 B) | 64 MiB | $1.0\times$ |
| FP8 (E4M3 / E5M2) | 8 bit (1 B) | 32 MiB | $0.5\times$ |
| FP4 (E2M1, two values packed per byte) | 4 bit (0.5 B) | 16 MiB | $0.25\times$ |

On the compute side, Hopper (SM90) Tensor Cores reach $2\times$ peak FP8 throughput over BF16. Blackwell (SM100) adds native microscaled MXFP8 instructions and doubles peak throughput again for FP4 ($4\times$ BF16).

Two numerical constraints prevent unscaled truncation from working during training.

First, narrow floating-point formats have limited dynamic range, while Transformer activations and gradients contain isolated outlier channels. A coarse scale stretches the range to fit outliers. Normal values then underflow to zero, which slows or diverges convergence.

Second, optimizer updates require high-precision master weights. Per-step updates are typically $10^{-3}$ to $10^{-5}$ smaller than weight magnitudes. Narrow mantissas cannot represent those increments, so direct low-precision accumulation stalls training.

To satisfy both constraints, TorchTitan and TorchAO follow two design rules.

First, persistent parameters always stay in high precision. The trainer stores weights in FP32 (or `precision.dtype`), and runs optimizer steps, gradient reductions, and checkpoints in high precision. Quantized operands exist only briefly around GEMM calls.

Second, the two libraries separate framework logic from kernel execution. TorchTitan handles config transforms, autograd integration, recipe selection, and distributed FSDP2, TP, and EP lifecycles. TorchAO provides quantization, scale swizzling, Random Hadamard Transform (RHT), and `F.scaled_mm` or `torch._scaled_grouped_mm` kernels.

> [!NOTE] Upstream TorchTitan Evolution
> In October 2026 (PR `#4961`, commit `6bbfbdd5e8`), `pytorch/torchtitan` removed its legacy `torchtitan/quantization/float8/` wrapper. Mainline `torchtitan/quantization/` now focuses on Blackwell (SM100+) native **MXFP8** and **NVFP4** across dense `Linear` and MoE `GroupedLinear` layers. PR `#6164` also refactored config hooks from `*Converter` to `QuantizationTransform`. On Hopper (SM90) and Ada (SM89) clusters, `torchao.float8` continues to maintain standard Float8 training with FSDP2 integration. Covering all three formats side by side clarifies the cross-generation trade-offs.

## Numerical Formats and Scaling Granularity: BF16, Float8, MXFP8, and NVFP4

When element bitwidth shrinks, matching BF16 convergence shifts the numerical budget toward **finer-grained shared scale factors** and **distribution shaping**. Moving from BF16 to Float8, MXFP8, and NVFP4 tightens scaling groups from a whole tensor to 32-element and 16-element micro-blocks.

![Bit layout, scaling granularity, dequantization formula, and effective bitwidth across BF16, Float8, MXFP8, and NVFP4](./assets/lowprec-format-scaling-ladder.svg)

### Float8: E4M3/E5M2 and Tensorwise vs. Rowwise Recipes

Micikevicius et al. defined two 8-bit floating-point interchange formats.

E4M3 (`torch.float8_e4m3fn`) uses 1 sign bit, 4 exponent bits, and 3 mantissa bits. It omits infinities to extend mantissa precision and finite range ($\pm 448$). Activations and weights commonly use E4M3.

E5M2 (`torch.float8_e5m2`) uses 1 sign bit, 5 exponent bits, and 2 mantissa bits. It matches FP16 exponent range and originally served gradients. With finer scaling, current recipes such as `torchao.float8` `rowwise` and DeepSeek-V3 use E4M3 in both forward and backward passes.

In `torchao.float8` (and pre-`#4961` TorchTitan `Float8Linear`), dynamic quantization maps tensor $X$ into E4M3 with an FP32 multiplier $s$:

$$
s = \frac{q_{\max}}{\max(\text{amax}(X), \epsilon)}, \qquad Q = \text{cast}_{\text{e4m3}}\!\left(\text{clip}(X \cdot s, -q_{\max}, q_{\max})\right)
$$

The GEMM kernel receives the reciprocal $s^{-1}$ to restore scale during accumulation. `torchao.float8` provides three standard recipes.

The `tensorwise` recipe assigns one FP32 scale per tensor. It incurs the lowest cast cost and is the only Float8 recipe supporting pre-all-gather FP8 weight communication in FSDP2. However, it remains highly sensitive to single outliers.

The `rowwise` recipe computes one FP32 scale per row of the left operand and per column of the right operand. It rounds scales down to powers of two (`round_scales_to_power_of_2=True`) to avoid mantissa rounding error. Outliers remain confined to one row or column.

The `rowwise_with_gw_hp` recipe keeps FPROP and DGRAD in FP8 while running the sensitive WGRAD GEMM in BF16 (`torch.mm`). It also relaxes the DGRAD weight scale to a `tensorwise` scalar to reduce transpose rescaling cost.

### MXFP8: OCP 1x32 Microscaling and E8M0 Shared Exponents

On Hopper, DeepSeek-V3 verified fine-grained block scaling in software using $1 \times 128$ activation tiles, $128 \times 128$ weight blocks, and periodic FP32 promotion. Blackwell (SM100) brings block scaling directly into Tensor Core instructions via the **OCP Microscaling Formats (MX) v1.0** standard.

MXFP8 splits tensors into contiguous micro-blocks of $k = 32$ elements, each sharing one **E8M0 (`torch.float8_e8m0fnu`)** scale factor:

- E8M0 has 8 exponent bits, 0 mantissa bits, and no sign bit, representing exact powers of two $2^{e_b - 127}$.
- Adding 8 bits per 32 elements yields an effective bitwidth of $8 + 8/32 = 8.25\text{ bits/element}$.
- Dequantization becomes a pure exponent shift inside the Tensor Core pipeline without FP32 mantissa rescaling:

$$
x_i \approx 2^{e_b - 127} \cdot q_{i,\text{e4m3}}, \qquad b = \lfloor i / 32 \rfloor
$$

In TorchTitan's `MXFP8Linear`, activations use $1 \times 32$ blocks while weights use $32 \times 32$ square tiles. Thirty-two contiguous $1 \times 32$ groups inside each weight tile share one E8M0 scale. Both paths pin E8M0 rounding to **`RCEIL`** (round-up ceiling) to prevent overflow clipping.

### NVFP4: Two-Level Scaling, RHT, and Stochastic Rounding

At 4-bit floating point (FP4 `E2M1`, packed two values per byte in `torch.float4_e2m1fn_x2`), each element has only 16 representable values (range $\pm 6.0$). Even with 16-element blocks, power-of-two E8M0 scales waste too much of that narrow range.

NVIDIA's *Pretraining Large Language Models with NVFP4* (arXiv:2509.25149) and Blackwell SM100 combine three mechanisms.

#### Two-Level Scaling

NVFP4 assigns one **E4M3** micro-block scale to every 16 elements. Its 3 mantissa bits track block maxima more closely than E8M0. A per-tensor **FP32 global scale** keeps E4M3 block scales within range. Effective storage is $4 + 8/16 = 4.50\text{ bits/element}$ plus one FP32 scalar per tensor:

$$
x_i \approx s_{\text{fp32}} \cdot s_{b,\text{e4m3}} \cdot q_{i,\text{e2m1}}, \qquad b = \lfloor i / 16 \rfloor
$$

#### Random Hadamard Transform (RHT)

Before quantization, the kernel multiplies 16-element vectors along the contraction axis by a signed orthogonal Hadamard matrix $H_D = \frac{1}{\sqrt{16}} H_{16} \operatorname{diag}(d)$ ($d \in \{-1, +1\}^{16}$). This rotation spreads outlier energy evenly across all 16 entries. Because $H_D^\top H_D = I$, applying the **same** sign vector $d$ to both operands cancels out inside the dot product:

$$
(X H_D)(W H_D)^\top = X H_D H_D^\top W^\top = X W^\top
$$

#### Stochastic Rounding (SR) in Backward

A 4-bit grid is coarse. Deterministic round-to-nearest zeroes small gradients systematically and biases updates. NVFP4 enables Philox-seeded stochastic rounding when quantizing backward output gradients $dY$, preserving unbiased expectations while keeping deterministic rounding in forward.

| Format | Element Dtype | Scale Dtype and Granularity | Effective Bits | Hardware Target | Primary Framework Path |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **BF16** | `bfloat16` | None | 16.00 b | SM80+ | Native PyTorch |
| **Float8** | `float8_e4m3fn` | FP32 (`tensorwise` / `rowwise`) | 8.00–8.03 b | SM89 / SM90 / gfx942 | `torchao.float8` (removed from TorchTitan in `#4961`) |
| **MXFP8** | `float8_e4m3fn` | E8M0, $1 \times 32$ act / $32 \times 32$ weight | 8.25 b | SM100+ (B200/GB200/GB300) | `torchtitan.quantization.mxfp8` |
| **NVFP4** | `float4_e2m1fn_x2` | E4M3 $1 \times 16$ + FP32 global | 4.50 b | SM100+ (experimental) | `torchtitan.quantization.nvfp4` |

## Dense Linear Three-GEMM Mechanics and Scaling Axes

A bias-free linear layer runs three matrix multiplications across forward and backward passes. Let $X \in \mathbb{R}^{M \times K}$ be flattened input activations ($M$ tokens), $W \in \mathbb{R}^{N \times K}$ be the weight matrix, and $dY \in \mathbb{R}^{M \times N}$ be the upstream output gradient:

$$
\text{FPROP: } Y = X W^\top \in \mathbb{R}^{M \times N}, \qquad
\text{DGRAD: } dX = dY \, W \in \mathbb{R}^{M \times K}, \qquad
\text{WGRAD: } dW = dY^\top X \in \mathbb{R}^{N \times K}
$$

To factor block scales outside low-precision dot products, **scaling groups must align along each GEMM contraction axis**:

- FPROP contracts along $K$: $X$ scales rowwise along $K$, and $W^\top$ scales colwise along $K$ (rows of $W$).
- DGRAD contracts along $N$: $dY$ scales rowwise along $N$, and $W$ scales colwise along $N$.
- WGRAD contracts along token axis $M$: both $dY^\top$ and $X$ must scale colwise along $M$.

![Contraction-axis scaling, weight operand reuse, and saved-activation policies across FPROP, DGRAD, and WGRAD](./assets/lowprec-three-gemm-flow.svg)

The table below compares operand granularity and caching behavior across all four dense recipes:

| Operand / Property | Float8 (`rowwise`) | Float8 (`rowwise_with_gw_hp`) | MXFP8 (`MXFP8Linear`) | NVFP4 (`NVFP4Linear`) |
| :--- | :--- | :--- | :--- | :--- |
| **FPROP activation $X$** | Rowwise over $K$, `(M, 1)` | Rowwise over $K$, `(M, 1)` | $1 \times 32$ rowwise (`RCEIL`) | RHT + $1 \times 16$ + global FP32 |
| **FPROP weight $W^\top$** | Colwise over $K$, `(1, N)` | Colwise over $K$, `(1, N)` | **$32 \times 32$ square (shared qdata)** | $1 \times 16$ + global FP32 (copy 1) |
| **DGRAD gradient $dY$** | Rowwise over $N$, `(M, 1)` | Rowwise over $N$, `(M, 1)` | $1 \times 32$ rowwise (`RCEIL`) | RHT + $1 \times 16$ + global (SR) |
| **DGRAD weight $W$** | Colwise over $N$, `(1, K)` | **Tensorwise scalar** | **Same $32 \times 32$ qdata** | $1 \times 16$ + global FP32 (copy 2) |
| **WGRAD gradient $dY^\top$** | Colwise over $M$, `(N, 1)` | Unquantized (BF16 `torch.mm`) | $32 \times 1$ colwise (`RCEIL`) | RHT + $1 \times 16$ + global (SR) |
| **WGRAD activation $X$** | Colwise over $M$ in backward | Unquantized (BF16) | `bf16` in backward / `mxfp8` pre-cast in forward | Pre-cast and saved as FP4 colwise codes |
| **Cached weight qdata copies** | 2 independent copies | 2 independent copies | **1 shared copy** | 2 independent copies + `weight_amax` |
| **Saved activation for WGRAD** | Original BF16 (only option) | Original BF16 | `bf16` (default) or `mxfp8` (opt-in) | FP4 colwise codes + scales + amax |
| **`use_fast_accum`** | FPROP `True` / backward `False` | Same | Native hardware block-scaled kernel | Native hardware FP4 block-scaled kernel |

### Why Only MXFP8 Shares One Weight qdata Buffer via 32x32 Tiles

Weight $W$ enters two orthogonal contractions. FPROP contracts $W^\top$ along $K$, and DGRAD contracts $W$ along $N$.

Float8 `rowwise` scales and NVFP4 $1 \times 16$ micro-blocks are directional. A scale computed along $K$ is invalid along $N$. After FSDP unshards $W$, those formats must quantize and store **two independent** `qdata` buffers (one for FPROP, one for DGRAD).

MXFP8 avoids storing two weight buffers by quantizing dense weights in **$32 \times 32$ square tiles** (`triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale`). Because the tile side matches the 32-element OCP MX block size, each tile forms 32 valid $1 \times 32$ blocks along $K$ and 32 valid $1 \times 32$ blocks along $N$. This tiling is transpose-invariant. FPROP reads `weight_qdata_dgrad_NK.t()` directly without extra memory, and only the two scale tensors differ in Blackwell `tcgen05` swizzle layout (`SwizzleType.SWIZZLE_32_4_4`).

Two implementation details in `torchtitan/quantization/mxfp8/linear.py` protect numerical consistency. First, the $32 \times 32$ weight kernel hardcodes `RCEIL`, so TorchTitan pins `_MXFP8_SCALING_MODE = "rceil"` on activations and gradients. This prevents scale-rounding mismatch if TorchAO defaults change. Second, forward activations quantize independently per token row (`1x32` inside each row) with no cross-token reduction, preserving causal independence across sequence positions.

### Saved-Activation Policies for WGRAD and Activation Checkpointing Trade-Offs

Computing $dW = dY^\top X$ requires saving $X$ from forward to backward. MXFP8 exposes this memory-compute trade-off explicitly through `input_activation_format_for_backward`.

#### Keeping `bf16` as the Conservative Default

An upstream operator such as FlashAttention may already retain its BF16 output for its own backward pass. In that case, the BF16 tensor is already live in memory. Pre-quantizing and saving an extra colwise MXFP8 copy would **increase peak activation memory** by storing both copies at once. Keeping `bf16` reuses the existing tensor and quantizes colwise during backward.

#### Opting Into `mxfp8` Pre-Quantization

When a linear layer is the sole consumer of its BF16 input, add its FQN to `linears_saving_inputs_for_backward_in_mxfp8`. The forward kernel then emits rowwise (FPROP) and colwise (WGRAD) MXFP8 operands in one pass and frees the BF16 input. Storing 8.25-bit colwise MXFP8 cuts activation storage nearly in half and removes the backward cast. Built-in TorchTitan policies select `attention.qkv_linear.wqkv` and `feed_forward.w2` on Llama 3, and `attention.wkv_b`, `feed_forward.w2`, and `shared_experts.w2` on DeepSeek-V3.

#### Interaction With Full Activation Checkpointing (AC)

Under full AC, tensors saved during initial forward are discarded and recomputed during backward. TorchTitan applies the same save policy to both passes instead of adding recomputation detection and a second autograd contract. Opted-in layers therefore compute and discard colwise MXFP8 once during initial forward.

#### Fixed Save Policy in NVFP4

In forward, `NVFP4Linear` calls `_rht_quantize_row_col` to emit rowwise and colwise codes in one pass. It saves only the colwise FP4 codes, scales, and amax for WGRAD, and skips them when `needs_weight=False` (commit `668623c79d`). Its 16-element RHT sign vector `_HARDCODED_SIGN_VECTOR` is a compile-time constant. When RowParallel TP shards the contraction dimension, every rank applies the same orthogonal rotation without cross-rank broadcasts.

The trimmed code below shows the forward control flow of `_MXFP8LinearFunction`:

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

Replacing modules after instantiation via `setattr` often collides with tensor parallelism, FSDP2 wrapping, and LoRA hooks. TorchTitan moves quantization into **config-time model transforms** and manages quantized weight storage through FSDP2's native extension protocol. For FSDP2 sharding and compiler background, see [FSDP2, DistMuon, and FlexShard in TorchTitan](/post/torchtitan-fsdp2-distmuon-flexshard) and [Graph Compilation in Distributed Training](/post/distributed-training-graph-compilation).

![Config-time QuantizationTransform boundary between TorchTitan and TorchAO alongside pre-all-gather and post-all-gather FSDP2 low-precision paths](./assets/torchtitan-torchao-fsdp2-pipeline.svg)

### Config-Time Transforms and Dynamic TP Subclass Synthesis

In `torchtitan/config/transform/quantization.py`, four `QuantizationTransform` classes rewrite the config tree before module construction:

- `MXFP8LinearTransform` selects matching `Linear.Config` nodes by `fqns` (empty selects all), checks SM100 and `head_dim % 32 == 0` on fused QKV, swaps in `MXFP8Linear.Config`, and sets `input_activation_format_for_backward`.
- `MXFP8GroupedLinearTransform` converts `GroupedLinear.Config` inside `RoutedExperts.Config` to dynamic `mxfp8_rceil` grouped linears and calls `swap_token_dispatcher` with `pad_multiple=32`.
- `NVFP4LinearTransform` swaps matching dense `Linear.Config` nodes to `NVFP4Linear.Config`. Recipes usually pair it with `nvfp4_bf16_tail_fqns` to keep the final ~15% of decoder blocks and the LM head in BF16.
- `NVFP4GroupedLinearTransform` converts matching MoE `GroupedLinear.Config` nodes, checks `in_features % 128 == 0` and `out_features % 128 == 0`, and sets `pad_multiple` to a positive multiple of 128.

To compose with `ColumnParallelLinear` and `RowParallelLinear`, `get_quantized_linear(quantized_cls, parent_cls)` in `quantization/utils.py` caches dynamically created subclasses (such as `MXFP8ColumnParallelLinear`). These subclasses reuse stock BF16 TP collectives (all-gather and reduce-scatter) and override only the local GEMM. In addition, `_require_stock_config` requires quantization transforms to run before `LoRATransform` so config reconstruction never drops LoRA freeze flags.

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

Under FSDP2, parameters stay sharded across DP ranks and gather before compute. Two integration paths exist depending on whether scaling couples across the sharded dimension.

#### Path A: Pre-All-Gather FP8 Communication in `torchao.float8` (`tensorwise` Only)

`torchao/float8/fsdp_utils.py` wraps each local shard in `WeightWithDynamicFloat8CastTensor`. After `optimizer.step()`, `precompute_float8_dynamic_scale_for_fsdp(model)` runs one fused `torch._foreach_norm(..., ord=inf)` and one cross-DP `all-reduce(max)` to compute the global FP32 scale for every Float8 weight.

Inside `fsdp_pre_all_gather`, each rank casts its local shard to `float8_e4m3fn` **before** the collective. This cuts FSDP2 parameter all-gather volume in half, from 2 B/param to 1 B/param.

This path requires a single per-tensor scalar scale. Directional `rowwise` scales, $32 \times 32$ square tiles, and two-level NVFP4 scales require transposed views and hardware swizzles. Pre-all-gather casting cannot align those blocks across shard boundaries without extra metadata sync.

#### Path B: Post-All-Gather Unified Lifecycle in TorchTitan `_fsdp_tensor.py`

For MXFP8 and NVFP4, TorchTitan implements a format-agnostic dual-subclass lifecycle on FSDP2's built-in extension hooks (`fsdp_pre_all_gather`, `fsdp_post_all_gather`, and `fsdp_should_release_all_gather_outputs_after_post_all_gather`). It needs no custom registration inside FSDP2.

The first class `S` subclasses `_ShardedFSDPTensor` and serves as the persistent `nn.Parameter` holding the high-precision shard (FP32 master weight by default). Optimizer steps, gradient reduce-scatter, and async DCP checkpoints (`__get_tensor_shard__`) operate directly on `S`. Each numerical format implements only `_build_operands(logical_tensor, out=None)`.

The second class `C` is the generic `_UnshardedFSDPTensor` (never subclassed). It acts as a **storage-free** container for one unshard lifetime, holding only the format's `operands` dataclass fields. `__tensor_flatten__` exposes those fields to FSDP2 as managed inner tensors. Derived views such as MXFP8's `weight_qdata_fprop_KN` (`.t()`) must use `@property` so FSDP2 never double-frees aliased storage during reshard.

One unshard-to-reshard cycle runs in five steps:

1. `fsdp_pre_all_gather` casts `S._tensor` to BF16 (`mp_policy.param_dtype`). For uneven shards, it pads to $\lceil L_{\text{shard}} / W \rceil$ so short ranks do not hang. For non-zero shard axes (e.g., `[N, F, D]` weights on `Shard(1)`, commit `55e1131af9`), it puts `shard_dim` in `metadata`.
2. FSDP2 runs BF16 all-gather across DP ranks to build a temporary replicated tensor.
3. `fsdp_post_all_gather` restores layout and calls `narrow` to drop padding rows before quantization. It builds `C` via `S._build_operands` on the first unshard, or refills `C`'s inner tensors in place on later unshards. FSDP2 then frees the BF16 buffer because `fsdp_should_release_all_gather_outputs_after_post_all_gather()` returns `True`.
4. Forward and backward autograd functions save wrapper `C` rather than raw `qdata` buffers, keeping saved references valid across reshard and refill.
5. At reshard, FSDP2 frees the storage of `C`'s inner tensors while keeping shell object `C` alive for autograd.

Step 3 enforces two safety invariants. First, padding rows must never enter the quantizer because they corrupt scale blocks or create phantom experts. Second, on subsequent unshards (`out is C`), in-place refill runs under `torch.autograd._unsafe_preserve_version_counter` and checks `_validate_refilled_tensor_identity` to ensure tensor object identity stays intact.

The `reshard_after_forward` (RAF) flag trades peak memory against weight-quantization frequency. With `RAF=False`, `C` stays allocated until backward reshard, quantizing weights **1 time per step** and reusing operands across pipeline microbatches at higher forward memory. With `RAF=True`, FSDP2 frees operand storage after forward and refills in place before backward, quantizing weights **2 times per step** to reduce peak memory.

Without FSDP (single GPU or pure TP), modules detect a non-`_UnshardedFSDPTensor` weight and quantize dynamically under `torch.no_grad()` on every forward call without caching. Under GraphTrainer's SimpleFSDP backend, SimpleFSDP reconstructs the full weight, builds `C` inside its parametrization, and attaches the gradient edge directly.

| Format and Path | Operands Dataclass | FSDP2-Managed Inner Tensors | Weight Storage Property |
| :--- | :--- | :--- | :--- |
| **MXFP8 Dense** | `_MXFP8LinearOperands` | `weight_qdata_dgrad_NK`, `weight_scale_fprop_swizzled`, `weight_scale_dgrad_swizzled` | **3 tensors, 1 shared qdata**, FPROP uses `.t()` property |
| **NVFP4 Dense** | `_NVFP4LinearOperands` | FPROP `qdata`/`scale`, DGRAD `qdata`/`scale`, `weight_amax` | **5 tensors, 2 independent packed FP4 qdata** |
| **Float8 Dense (pre-`#4961`)** | `_Float8LinearOperands` | FPROP `qdata`/`scale`, DGRAD `qdata`/`scale` | 4 tensors, 2 independent E4M3 qdata |
| **Float8 Grouped (pre-`#4961`)** | `_Float8GroupedLinearOperands` | `[E, I, O]` / `[E, O, I]` qdata + 2 per-expert scales | 4 tensors, per-expert rowwise |
| **MXFP8 / NVFP4 Grouped** | No FSDP operand cache | — | Weights quantized dynamically inside TorchAO grouped kernels |

## Low-Precision Paths for MoE Grouped GEMM

In Mixture-of-Experts (MoE) models, most compute sits inside routed-expert `GroupedLinear` projections. Unlike dense layers, **each expert receives a dynamic, uneven token count**. Low-precision scaling must keep expert boundaries intact across expert parallelism (EP). See [FSDP2 and EP DeviceMesh Design in VeOmni](/post/veomni-fsdp2-ep-devicemesh-design) and [Latent MoE Architecture and Stability](/post/latent-moe-architecture-and-stability) for `DeviceMesh` topology and routing stability details.

![MoE low-precision grouped GEMM pipeline showing the high-precision router gate, padded token dispatch, alignment rules, and per-format constraints](./assets/moe-grouped-gemm-lowprec-flow.svg)

### Token Dispatch, Per-Expert Alignment Padding, and Per-Group Scaling

Low-precision MoE execution runs in four stages:

1. Keep the router gate in BF16 or FP32 and never quantize it. The gating projection has negligible FLOPs but controls discrete token routing.
2. Swap in a padding-capable token dispatcher during config transform. `MXFP8GroupedLinearTransform` and `NVFP4GroupedLinearTransform` call `swap_token_dispatcher()` on `RoutedExperts.Config`, switching `AllToAllTokenDispatcher` to `TorchAOTokenDispatcher` or configuring `HybridEPTokenDispatcher`.
3. Zero-pad each expert's token slice to `pad_multiple` (16 for Float8, 32 for MXFP8 or 128 with CuTeDSL, and 128 for NVFP4). `torch._scaled_grouped_mm` and block-quantization kernels require this alignment, and the dispatcher outputs `int32` group boundaries in `offsets_E`.
4. Run FPROP ($[R, I] \times [E, I, O]$), DGRAD ($[R, O] \times [E, O, I]$), and WGRAD via `torch._scaled_grouped_mm`. Strip padded rows from BF16 outputs, then run BF16 EP all-to-all combine back to token positions.

Stage 2 requires a dispatcher that supports padding, so EP must be enabled. Dispatchers without padding support raise `ValueError` during config transform.

During backward WGRAD, MoE differs from dense layers. A dense layer scales all $M$ tokens together along columns. In contrast, `[R, I]` concatenates $E$ experts with distinct activation distributions. **Each expert must compute colwise scales independently within its own slice** bounded by `offsets_E` (using `triton_fp8_per_group_colwise_scales_dual` in Float8 or `triton_mx_block_rearrange_2d_K_groups` in MXFP8).

### Format Differences Across Float8, MXFP8, and NVFP4 Grouped Paths

| Dimension | Float8 Grouped (`torchao.prototype.moe_training`) | MXFP8 Grouped (`MXFP8GroupedLinear`) | NVFP4 Grouped (`NVFP4GroupedLinear`) |
| :--- | :--- | :--- | :--- |
| **Autograd entry** | `fp8_grouped_mm` (per-expert rowwise) | TorchAO `_quantize_then_scaled_grouped_mm` | TorchAO `_to_nvfp4_rht_rs_then_scaled_grouped_mm` |
| **Weight scaling** | Per-expert rowwise FP32 scale | **$1 \times 32$ dynamic (E8M0, `mxfp8_rceil`)** | $1 \times 16$ E4M3 + FP32 + RHT + backward SR |
| **FSDP weight cache** | Dual cached qdata (legacy TorchTitan path) | None, quantized on the fly per grouped GEMM | None, quantized on the fly per grouped GEMM |
| **Token group `pad_multiple`** | 16 | 32 (128 for CuTeDSL) | 128 (plus `in_features`, `out_features % 128 == 0`) |
| **Hardware target** | SM89 / SM90+ | SM100+ (Blackwell) | SM100+ (Blackwell) |

Two source-level constraints in the MXFP8 grouped path require care.

#### Why MXFP8 Grouped Weights Fall Back to $1 \times 32$ Scaling

Mathematically, $32 \times 32$ transpose invariance holds for 3D expert weights just as it does for dense weights. However, TorchTitan delegates MXFP8 grouped execution to `torchao.prototype.moe_training`, which does not yet implement $32 \times 32$ grouped weight scaling. The path therefore quantizes weights dynamically at $1 \times 32$ per call, while square grouped scales remain future work in TorchTitan's documentation.

#### Fused Gate/Up 32-Element Boundary Alignment

SwiGLU experts store fused gate and up projections as `[E, 2, F, D]` and flatten them zero-copy to `[E, 2F, D]` before quantization. If the single-projection width $F$ is not divisible by 32, a backward colwise 32-element scale block **straddles the gate/up boundary**. That mixes two unrelated projections under one E8M0 exponent and degrades accuracy. Model configs must therefore enforce $32 \mid F$.

## Practical Selection, Alignment Constraints, and Stability Debugging

Running low-precision training reliably at cluster scale requires aligning three engineering constraints: **hardware generation**, **dimension divisibility**, and **sensitive-layer precision boundaries**.

![Hardware and recipe selection across Hopper and Blackwell alongside the Transformer sensitive-layer precision map](./assets/lowprec-hardware-selection-matrix.svg)

### Hardware Prerequisites, Shape Alignment, and Upstream Benchmark Reference

Every format checks strict divisibility rules during config transform or forward entry:

| Format | Local Weight Dims (Post-TP) | Activation / Token Alignment | Structural Constraints |
| :--- | :--- | :--- | :--- |
| **Float8** | `in % 16 == 0`, `out % 16 == 0` | MoE `pad_multiple = 16` | Skip small $(K, N)$ layers where cast overhead outweighs GEMM gains |
| **MXFP8** | `in % 32 == 0`, `out % 32 == 0` | Dense auto-pads rows to 32, MoE `pad_multiple = 32` | Fused QKV needs `head_dim % 32 == 0`, fused gate/up needs `F % 32 == 0`, CuTeDSL needs 128 alignment and strict `nvidia-cutlass-dsl` pinning |
| **NVFP4** | `in % 128 == 0`, `out % 128 == 0` | Flattened token rows `% 128 == 0`, MoE `pad_multiple = 128` | Non-128-aligned dense FFN widths (e.g., DeepSeek-V3 16B `10944`) skip dense FFN via `nvfp4_ffn_submodules` and quantize only `shared_experts` |

> [!TIP] Why TorchTitan Defers CuTeDSL Fused MXFP8 Cast Kernels on Dense Linears
> Comments in `torchtitan/quantization/mxfp8/linear.py` document a concrete trade-off. TorchAO's `mxfp8_quantize_2d_{1x32,32x1}_cutedsl` fuses cast and scale swizzle into one kernel and runs `2.4–3.2x` faster on GB200 with bitwise-identical output. Dense linears defer switching by default for three reasons. First, the fused kernel requires token counts to be multiples of 128, enlarging small-microbatch GEMMs. The split path pads only the scale tensor to 128 rows. Second, it adds hard dependencies on `nvidia-cutlass-dsl` and `apache-tvm-ffi`. Third, version compatibility is narrow because `cutlass-dsl` 4.6.0 changed `nvvm.cvt_packfloat*` builders and broke TorchAO's kernels.

Published upstream TorchTitan and TorchAO Blackwell benchmarks (with `torch.compile` enabled) show consistent speedups on large GEMM shapes.

For dense MXFP8, on a single 8×B200 node (Llama 3 shapes, `seq_len=8192`, FSDP2), `mxfp8_cublas` reaches **+20.0%** median tokens/s over BF16. `mxfp8_cublas_rceil` reaches **+16.1%** at nearly flat peak memory. On a 2K+ B200 Crusoe cluster, end-to-end speedup reaches up to **1.28×** with 3,000-step C4 loss tracking BF16 closely.

For MoE MXFP8, a 64-node, 512-GPU GB200 cluster trains Llama 4 Scout with FSDP and EP=16, excluding `output`, `router.gate`, and small `wk`/`wv`. Throughput rises from 6,169 to 7,401 tokens/s (**+20.3%**). Grouped-GEMM microbenchmarks measure `1.4–1.8×` speedups, and 3,000-step convergence matches BF16.

For experimental mixed NVFP4 + MXFP8, 64×GB300 GPUs train DeepSeek-V3 671B at EP=32. Attention `wq`/`wo` layers use MXFP8, while FFN and all 61 routed expert layers use NVFP4. Throughput reaches **1.33×** BF16 (2,935 vs. 2,198 tokens/s per GPU), and peak reserved memory drops by 7.24 GiB. Reaching the 3.60 validation cross-entropy target takes 7.0% more steps (46 vs. 43), still cutting wall-clock time-to-target to about **0.75×** of BF16.

### Sensitive-Layer Precision Boundaries and Loss-Divergence Checklist

Across Hopper Float8 and Blackwell MXFP8/NVFP4, keep four classes of modules in BF16 or FP32:

1. Keep embeddings and the LM head in high precision. Output logits feed directly into cross-entropy softmax, where quantization noise amplifies exponentially.
2. Keep RMSNorm, positional encodings, SDPA, and MoE router gates in high precision. These layers take few FLOPs but strongly affect distributions and discrete routing.
3. Skip small linear projections such as GQA `attention.wk`, `attention.wv`, or narrow auxiliary layers. On small shapes, cast and swizzle overhead exceeds GEMM savings.
4. For dense NVFP4, keep roughly the **final 15%** of decoder blocks in BF16 via `nvfp4_bf16_tail_fqns`. Following NVIDIA's NVFP4 study (arXiv:2509.25149) and scaling ablations, a 32-layer model quantizes layers 0–26 and keeps layers 27–31.

In NVFP4 runs, if you need to match final BF16 loss tightly, resume from a checkpoint in BF16 before learning-rate decay begins. Appendix D shows forward quantization drives most of the residual gap. Because TorchTitan does not yet switch FPROP alone to BF16, a full-BF16 finish is the practical fallback.

When low-precision training shows loss spikes, persistent drift from BF16, or NaNs, isolate the fault in five steps. For broader precision workflows, see [Precision Debugging Methodology for RL Training](/post/rl-training-precision-debugging-methodology):

1. Bisect recipes to separate FPROP from WGRAD. Under Float8, switch to `rowwise_with_gw_hp` to test whether WGRAD quantization causes the drift. Under NVFP4, verify that the LM head and final ~15% blocks stay in BF16. Then compare against MXFP8 to separate 4-bit grid noise from distributed wrapper bugs.
2. Audit shape alignment and fused-projection boundaries. Verify `head_dim % 32 == 0` on fused QKV and $32 \mid F$ on fused SwiGLU gate/up weights. Confirm that FSDP `narrow` and token-dispatcher unpadding strip every padded row before quantization or loss computation.
3. Check rounding and RNG invariants across ranks. Verify that MXFP8 pins `RCEIL` on weights, activations, and gradients alike. Verify that NVFP4 RowParallel TP ranks share the same RHT sign vector and advance Philox `_sr_seed` each backward step.
4. Profile cast overhead and activation ownership. With `torch.compile` enabled, inspect time spent in `mxfp8_quantize_cuda` and `triton_mx_block_rearrange`. If peak memory rises, confirm that `linears_saving_inputs_for_backward_in_mxfp8` did not include a layer whose BF16 input is already retained upstream.
5. Track per-layer gradient norms and `amax` spikes. Run a short deterministic comparison (fixed seed, same data slice) logging per-layer outputs and `grad_norm`. Watch early and late blocks and MoE capacity factors, because tight capacity factors can cause low-precision routing to drop more tokens than BF16.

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
