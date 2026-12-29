---
title: "Pipeline Parallelism Load Balancing: NoopTransformerLayer and Asymmetric Stage Partitioning"
subtitle: "Quantifying head/tail stage imbalance in MoE pre-training, no-op layer placement, VPP chunk layouts, and upstream implementations in Megatron-LM, MindSpeed, and TorchTitan"
keywords: ["Pipeline Parallelism", "Megatron", "MoE", "MindSpeed", "TorchTitan"]
summary: "In sparse MoE pre-training with large vocabularies, the LM Head and loss on the final stage cost more equivalent layers than in dense models, stalling 1F1B schedules. Verified against Megatron-LM, MindSpeed, and TorchTitan main branches, this article quantifies head/tail imbalance, explains NoopTransformerLayer padding and VPP chunk placement, and compares four asymmetric partitioning schemes."
sourceUpdated: "2026-12-29"
---

In 3D-parallel pre-training of large Transformer models, standard pipeline parallelism (PP) splits $L$ Transformer layers evenly across $p$ pipeline stages. Even when $p$ divides $L$ evenly, execution times rarely match across stages. Stage 0 runs word embeddings and holds the highest peak in-flight activations. The final stage (Stage $p-1$) executes the Final Norm, the large-vocabulary output projection (LM Head), and cross-entropy loss.

Sparse Mixture-of-Experts (MoE) models amplify this skew. MoE shrinks the active compute of one Transformer layer to a fraction of a dense model with equal total parameters. A large-vocabulary LM Head (for example, $V = 128\text{K}\text{--}152\text{K}$) still runs a dense matrix multiplication over every token. Extra work on the final stage therefore equals far more Transformer layers, slowing every 1F1B or Interleaved 1F1B (VPP) step.

To bypass uniform divisibility constraints, teams often insert parameter-free identity layers (`NoopTransformerLayer`) into virtual layer slots. This adjusts real layer counts per stage without changing the model architecture. Newer open-source frameworks also offer native asymmetric partitioning and explicit layout APIs. All interfaces and implementation details below are verified against upstream main commits: `NVIDIA/Megatron-LM` (`fd8330e`, 2026-12-13), `Ascend/MindSpeed` (`40ad7a3`, 2026-12-09), `Ascend/MindSpeed-LLM` (`2934ad6`, 2026-12-11), and `pytorch/torchtitan` (`57b06f2`, 2026-12-12).

## 1. Root Causes of Head/Tail Pipeline Imbalance in MoE Models

### 1.1 Bottleneck Stage Constraints and Steady-State Bubble Floor

Under 1F1B and Interleaved 1F1B (VPP), every micro-batch passes sequentially through all $p$ pipeline stages. Adjacent stages enforce strict point-to-point (P2P) dependencies for activations and gradients. Let $T_s = T_s^{\text{fwd}} + T_s^{\text{bwd}}$ be the forward-plus-backward time of stage $s \in \{0, \dots, p-1\}$ for one micro-batch. Let $m$ be the micro-batch count per step and $v$ be the virtual pipeline degree.

When all stages match ($T_0 = \dots = T_{p-1} = \bar{T}$), Interleaved 1F1B achieves the ideal bubble ratio (Narayanan et al., arXiv:2104.04473):

$$
r_{\text{bubble}}^{\text{ideal}} = \frac{p - 1}{v \cdot m + p - 1} \approx \frac{p - 1}{v \cdot m}
$$

When one stage slows down ($T_{\max} = \max_s T_s > \bar{T}$), $T_{\max}$ sets the steady-state 1F1B cadence. After each micro-batch, faster stages stall until the slowest stage completes its P2P handshake. Total step time therefore satisfies:

$$
T_{\text{step}} \;\gtrsim\; m \cdot T_{\max} + T_{\text{warmup/cooldown}}
$$

Even when $m$ is large enough to amortize warmup and cooldown, stage imbalance leaves a steady-state bubble floor that extra micro-batches cannot remove:

$$
r_{\text{imbalance}} \;\approx\; 1 - \frac{\bar{T}}{T_{\max}}, \qquad \bar{T} = \frac{1}{p}\sum_{s=0}^{p-1} T_s
$$

Take $p = 6$ as an example. Suppose the first 5 stages take $8$ units each while the final stage takes $10$ units ($25\%$ longer). Imbalance alone causes $1 - \frac{50/6}{10} = 16.67\%$ persistent idle compute, exceeding the warmup savings from higher VPP.

### 1.2 Asymmetric Overhead on the First and Final Stages

Under uniform splitting of $L$ layers, middle stages (Stage $1 \dots p-2$) run only Transformer layers. The first and final stages absorb two different kinds of extra load.

#### First Stage (Stage 0): Peak Activation Memory and Light Compute Overhead

Word Embedding and positional encoding lookups cost far less forward compute than one Transformer layer. In backward, however, Stage 0 accumulates sparse gradients into the vocabulary table. If tied embeddings are active, Stage 0 and Stage $p-1$ also run a large-vocabulary `All-Reduce` at the end of backward.

Stage 0 also carries the highest in-flight activation peak in 1F1B. Under standard 1F1B ($v=1$), Stage 0 launches $p$ forward micro-batches before its first backward returns, holding $p\times$ as many in-flight activations as the final stage. Under Interleaved 1F1B ($v > 1$), Megatron-LM schedules this many warmup chunks on rank $r$:

$$
n_{\text{warmup}}(r) = \min\!\big(2(p - r - 1) + (v - 1) p,\; m \cdot v\big)
$$

Stage 0 always holds the most in-flight chunks across the pipeline (up to $n_{\text{warmup}}(0) + 1$ chunks), so it hits OOM first.

#### Final Stage (Stage $p-1$): High Compute and Transient Memory

Final Norm and the LM Head project every token hidden state $\mathbf{H} \in \mathbb{R}^{(B_{\text{micro}} \cdot S) \times h}$ into vocabulary logits $\mathbf{Z} \in \mathbb{R}^{(B_{\text{micro}} \cdot S) \times V}$. Even under vocab-parallel tensor parallelism, each TP rank runs a $(B_{\text{micro}} \cdot S) \times h \times (V / \text{TP})$ GEMM plus cross-TP reduction.

For numerical stability in softmax, cross-entropy usually casts logits to FP32 and runs `log_softmax` over the vocabulary axis. Chunked loss kernels avoid materializing full FP32 logits (see [RL ChunkLoss Design and Implementation](/post/rl-chunkloss-design)). For one micro-batch on one GPU, FP32 logits alone require:

$$
M_{\text{logits}} = \frac{B_{\text{micro}} \cdot S \cdot V \cdot 4\text{ bytes}}{\text{TP}}
$$

During backward, the stage also retains or recomputes probabilities to obtain $\nabla_{\mathbf{Z}}\mathcal{L}$ and $\nabla_{\mathbf{W}_{\text{head}}}\mathcal{L}$. This bandwidth-heavy work and the large GEMM extend the wall-clock time of the final stage.

### 1.3 Quantitative Comparison: Tail Equivalent Layers in 48-Layer MoE vs. 70B Dense

To quantify MoE tail sensitivity, we compare a 48-layer sparse MoE model against a 70B dense model at similar total scale. Both use sequence length $S = 4096$, vocabulary size $V = 152{,}064$ (typical of multilingual vocabularies), bias-free SwiGLU, and GQA attention. Forward FLOPs count $2 \times \text{MACs}$ for GEMMs and $2 S h$ for causal self-attention.

The 48-layer MoE reference has about 62.2B total parameters and 9.6B active parameters (with untied Embedding and LM Head). It sets $L = 48$, hidden size $h = 4096$, and attention heads $n_q = 32, n_{kv} = 8, d_{\text{head}} = 128$. Each layer holds $E = 64$ routed experts (Top-$K = 6$ active) plus $1$ shared expert, with per-expert intermediate size $d_{\text{ff}} = 1536$.

The 70B dense reference sets $h = 8192$, attention heads $n_q = 64, n_{kv} = 8, d_{\text{head}} = 128$, and SwiGLU intermediate size $d_{\text{ff}} = 28{,}672$.

| Compute Term (Forward FLOPs / Token, $S=4096, V=152{,}064$) | 48-Layer MoE ($h=4096$) | 70B Dense ($h=8192$) |
| :--- | :---: | :---: |
| Attention linear projections (Q/K/V/O, $5 h^2$ or $4.5 h^2$) | $83.89\text{M}$ | $301.99\text{M}$ |
| Causal self-attention core ($2 S h$) | $33.55\text{M}$ | $67.11\text{M}$ |
| Active FFN per layer (MoE: $6(K+1)h d_{\text{ff}}$, Dense: $6 h d_{\text{ff}}$) | $264.24\text{M}$ | $1{,}409.29\text{M}$ |
| **Total forward FLOPs per Transformer layer** | **$381.68\text{M}$** | **$1{,}778.38\text{M}$** |
| **LM Head projection forward ($2 h V$)** | **$1{,}245.71\text{M}$** | **$2{,}491.42\text{M}$** |
| **$\text{FLOPs}_{\text{LM Head}} / \text{FLOPs}_{\text{1 Layer}}$** | **$3.26\times$** | **$1.40\times$** |
| Per-micro-batch FP32 logits memory ($B_{\text{micro}}=1$, TP1 / TP8) | $2.32\text{ GiB}$ / $0.29\text{ GiB}$ | $2.32\text{ GiB}$ / $0.29\text{ GiB}$ |

At the same $152\text{K}$ vocabulary, the 70B dense LM Head costs $1.40\times$ one dense layer in forward FLOPs. In the 48-layer MoE model, the LM Head costs **$3.26\times$** one active MoE layer.

Distinguish raw FLOPs ratios from actual wall-clock equivalent layer cost $c_{\text{out}}$. On real clusters, an MoE layer pays for router scoring, token permutation, EP `All-to-All` communication, and lower-intensity Grouped GEMMs. Its wall-clock time therefore runs longer than raw FLOPs suggest. Meanwhile, the LM Head pairs a regular GEMM with memory-bound FP32 vocab-parallel cross-entropy, usually achieving higher hardware utilization than a sparse MoE layer. Combining both effects, the tail output-and-loss block in a large-vocabulary MoE model commonly lands at **$c_{\text{out}} \approx 1.5\text{--}2.5$ equivalent Transformer layers**. Exact values depend on $V$, $h$, sequence length, TP degree, and chunked loss, so always profile on the target cluster.

## 2. NoopTransformerLayer Mechanics and a 48-Layer Worked Example

### 2.1 Source-Level Mechanics of No-Op Layers (MindSpeed)

Upstream `NVIDIA/Megatron-LM` (`fd8330e`) does not ship a `NoopTransformerLayer` class. Instead, it solves imbalance with the native layout APIs compared in Section 4. Megatron-Core derivatives such as `Ascend/MindSpeed` (`40ad7a3`) inject no-op layers via `--noop-layers` and `NoopLayersFeature` (`mindspeed/features_manager/pipeline_parallel/noop_layers.py`), patching four places.

#### No-Op Layer Definition (`mindspeed/core/pipeline_parallel/noop_layers/adaptor.py`)

```python title="mindspeed_noop_layer.py"
class NoopTransformerLayer(MegatronModule):
    def __init__(self, layer_number: int):
        super().__init__(None)
        self.layer_number = layer_number

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor],
        context: Optional[Tensor] = None,
        *args,
        **kwargs,
    ):
        return hidden_states.clone(), context
```

`NoopTransformerLayer` holds no learnable parameters and skips attention and MLP compute. It records only its global `layer_number` and passes tensors through. `forward` returns `hidden_states.clone()` rather than the input reference. This prevents PyTorch Autograd version-counter conflicts (aliasing and in-place errors) under recomputation, buffer reuse, or downstream in-place ops. During backward, `clone()` returns gradients unchanged at negligible cost.

#### Global-Index Layer Replacement (`mindspeed/core/pipeline_parallel/noop_layers/transformer.py`)

`NoopLayersFeature.post_validate_args` parses comma-separated `--noop-layers` into a 0-based integer set and validates $0 \le i < \text{num\_layers}$. Next, `build_layers_impl` overrides `TransformerBlock._build_layers` and computes the 1-based `global_layer_number` from the `(pp_rank, vp_rank)` offset:

```python title="mindspeed_build_layers.py"
def build_layer(layer_spec, layer_number):
    global_layer_number = _get_layer_offset(transformer.config) + layer_number
    if (
        isinstance(transformer.config.noop_layers, set)
        and global_layer_number - 1 in transformer.config.noop_layers
    ):
        return noop_trasformer(global_layer_number)
    return build_module(
        layer_spec,
        config=transformer.config,
        layer_number=layer_number,
    )
```

Because `NoopTransformerLayer` occupies a slot in `TransformerBlock.layers`, Megatron's divisibility check `num_layers % (PP * VPP) == 0` and schedule loop stay unchanged.

#### FLOPs and MFU Accounting Fix (`calc_flop.py`)

With no-op layers active, `args.num_layers` grows from real layers $L$ to virtual slots $L + L_{\text{noop}}$. Without a fix, Megatron's `num_floating_point_operations` counts no-op slots as real compute and inflates logged TFLOPS and MFU. MindSpeed's `calc_flop` patch temporarily subtracts `len(args.noop_layers)` from `args.num_layers` before calling the estimator, then restores it afterward.

#### MoE Auxiliary Loss Logging Fix (`moe_metrics_tracker.py`)

Megatron's `moe_layer_wise_logging_tracker` allocates a tracking tensor of length `num_layers` and logs `loss_list.mean()`. No-op slots emit no routing stats and stay at $0$, which dilutes the raw mean. MindSpeed's `get_mean` replaces it with `values.sum() / (num_layers - len(noop_layers))` to exclude no-op slots.

### 2.2 From PP6/VPP4 to PP5/VPP5: How Two No-Op Layers Reshape Stage Balance

Return to the 48-layer MoE model. Under strict uniform partitioning, the positive divisors of 48 are $\{1, 2, 3, 4, 6, 8, 12, 16, 24, 48\}$.

The baseline uses `48` layers with `PP=6, VPP=4`. That gives $6 \times 4 = 24$ virtual chunks, $2$ real layers per chunk, and $8$ real layers per stage. At $c_{\text{out}} = 2.0$, Stage 5 reaches $8 + 2.0 = 10.0$, which is $25\%$ heavier than Stages 1–4 ($8.0$). The full pipeline then runs at Stage 5's speed.

The no-op layout uses `50` slots (`48` real + `2` no-op) with `PP=5, VPP=5`. Although 5 does not divide 48, setting `--num-layers 50` and `--noop-layers 48,49` yields $50 / (5 \times 5) = 2$ slots per chunk and $10$ slots per stage. Stages 0–3 each hold $10$ real layers across 5 VPP chunks of 2 real layers each. Stage 4 holds $8$ real layers, $2$ no-op layers, and Output/Loss. At $c_{\text{out}} \approx 2.0$, Stage 4 carries $8 + 0 + 2.0 = 10.0$ effective layers, matching Stages 0–3.

The diagram below compares real and no-op layer slots per `(PP rank, VPP chunk)` across both setups:

![Stage and VPP chunk load distribution for a 48-layer MoE model under uniform PP6/VPP4 versus PP5/VPP5 with two no-op layers](./assets/pp-noop-layer-distribution.svg)

Shrinking PP from 6 to 5 cuts the GPUs per pipeline replica by $1/6$. On a fixed cluster, compute freed from tail bubbles moves directly to data parallelism ($+20\%$ DP replicas) or other parallel axes. Meanwhile, real layer count, parameter count, and forward math stay identical.

### 2.3 VPP Chunk-Level Placement: Tail-Concentrated, Split Across Chunks, and Head-and-Tail

Placing 2 no-op layers on Stage 4 is not enough by itself. Under Interleaved 1F1B (`VPP=5`), the scheduler assigns the 50 slots round-robin across the 5 stages:

| VPP Round | Stage 0 | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `VPP 0` (layers 0–9) | `[0, 1]` + Emb | `[2, 3]` | `[4, 5]` | `[6, 7]` | `[8, 9]` |
| `VPP 1` (layers 10–19) | `[10, 11]` | `[12, 13]` | `[14, 15]` | `[16, 17]` | `[18, 19]` |
| `VPP 2` (layers 20–29) | `[20, 21]` | `[22, 23]` | `[24, 25]` | `[26, 27]` | `[28, 29]` |
| `VPP 3` (layers 30–39) | `[30, 31]` | `[32, 33]` | `[34, 35]` | `[36, 37]` | `[38, 39]` |
| `VPP 4` (layers 40–49) | `[40, 41]` | `[42, 43]` | `[44, 45]` | `[46, 47]` | `[48, 49]` + Output/Loss |

Inspecting Stage 4's five VPP chunks shows that **chunk assignment determines whether new inter-chunk bubbles appear**.

Tail-concentrated placement (`--noop-layers 48,49`) puts both no-op slots in `(Stage 4, VPP 4)`. Stage 4's five chunk costs become `[2.0, 2.0, 2.0, 2.0, 0 + c_out]`. At $c_{\text{out}} = 2.0$, every chunk equals `2.0`, matching Stages 1–3 and achieving chunk-level balance.

Split placement (for example, `--noop-layers 39,49`) puts one no-op in `VPP 3` and one in `VPP 4`. Stage 4's total load stays $8 + c_{\text{out}} = 10.0$, equal to tail-concentrated placement. However, its chunk costs change to `[2.0, 2.0, 2.0, 1.0, 1.0 + c_out]`. At $c_{\text{out}} = 2.0$, `VPP 3` drops to `1.0` while `VPP 4` rises to `3.0`. Interleaved 1F1B chains `VPP 4` forward directly into `VPP 4` backward before sending gradients to `Stage 3`. This `3.0` chunk therefore stalls neighboring ranks every cycle and injects **inter-chunk imbalance bubbles**.

Head-and-tail placement (`--noop-layers 0,49`) puts one no-op in `(Stage 0, VPP 0)` and one in `(Stage 4, VPP 4)`. When tail overhead is lighter ($c_{\text{out}} \approx 1.0$, such as smaller vocabularies, chunked loss, or dense models), `(Stage 4, VPP 4)` equals `1.0 + 1.0 = 2.0`, matching middle chunks. At the same time, `(Stage 0, VPP 0)` drops to `1.0 + c_emb` and cuts Stage 0 peak activation memory.

Using coordinates from the discrete-event simulator in Section 5, the figure below plots the steady-state Interleaved 1F1B timelines of these three layouts at $c_{\text{out}} = 2.0$:

![Steady-state Interleaved 1F1B timelines and bubble propagation for PP6/VPP4 baseline, PP5/VPP5 split no-op placement, and tail-concentrated no-op placement](./assets/pp-interleaved-1f1b-timeline.svg)

> [!IMPORTANT] Chunk-Level Balance Takes Priority Over Stage-Total Balance
> With VPP active ($v > 1$), the balancing unit is the execution time of each `(PP rank, VPP chunk)`, not the total layer count of a PP stage. Even with equal stage totals, an oversized final VPP chunk holding Output/Loss injects inter-chunk wait bubbles along the P2P dependency chain.

### 2.4 Analytical Metrics and Discrete-Event Simulation (PP6/VPP4 vs. PP5/VPP5)

To measure gains without heuristic guesses, we run the deterministic discrete-event simulator in Section 5 on Megatron-LM's Interleaved 1F1B schedule. The simulator enforces per-rank order, cross-rank P2P activation and gradient dependencies, and $T^{\text{bwd}} = 2 T^{\text{fwd}}$. We set $m = 60$ micro-batches (divisible by both $p=6$ and $p=5$, satisfying $m \bmod p = 0$) and $c_{\text{emb}} = 0.2$, then sweep $c_{\text{out}} \in \{1.0, 1.5, 2.0, 2.5\}$. Normalized GPU-time per micro-batch is $\frac{p \cdot T_{\text{step}}}{m}$ in units of one real layer's forward pass, where lower means higher throughput at equal GPU count.

| Tail Equivalent Layers $c_{\text{out}}$ | Partitioning Scheme | Total Step Time $T_{\text{step}}$ | Normalized GPU-Time $\frac{p \cdot T_{\text{step}}}{m}$ | Effective Bubble Ratio | Per-Stage Load (Fwd Equiv. Layers) | Stage 0 Peak In-Flight Real Layers |
| :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| **$1.0$** | `48L PP6/VPP4` (baseline) | $1653.6$ | $165.36$ | $10.74\%$ | `[8.2, 8, 8, 8, 8, 9.0]` | $58$ |
| $1.0$ | `50L PP5/VPP5` `noop={48,49}` | $1841.2$ | $153.43$ | $3.80\%$ | `[10.2, 10, 10, 10, 9.0]` | $58$ |
| $1.0$ | `50L PP5/VPP5` `noop={0,49}` (head+tail) | **$1821.6$** | **$151.80$** | **$2.77\%$** | `[9.2, 10, 10, 10, 10.0]` | **$49$** |
| **$1.5$** | `48L PP6/VPP4` (baseline) | $1743.6$ | $174.36$ | $14.49\%$ | `[8.2, 8, 8, 8, 8, 9.5]` | $58$ |
| $1.5$ | `50L PP5/VPP5` `noop={48,49}` (tail) | **$1841.7$** | **$153.48$** | **$2.85\%$** | `[10.2, 10, 10, 10, 9.5]` | $58$ |
| $1.5$ | `50L PP5/VPP5` `noop={39,49}` (split) | $1866.0$ | $155.50$ | $4.12\%$ | `[10.2, 10, 10, 10, 9.5]` | $58$ |
| $1.5$ | `50L PP5/VPP5` `noop={0,49}` (head+tail) | $1911.6$ | $159.30$ | $6.40\%$ | `[9.2, 10, 10, 10, 10.5]` | $49$ |
| **$2.0$** | `48L PP6/VPP4` (baseline) | $1833.6$ | $183.36$ | $17.87\%$ | `[8.2, 8, 8, 8, 8, 10.0]` | $58$ |
| $2.0$ | `50L PP5/VPP5` `noop={48,49}` (tail) | **$1851.0$** | **$154.25$** | **$2.37\%$** | `[10.2, 10, 10, 10, 10.0]` | $58$ |
| $2.0$ | `50L PP5/VPP5` `noop={39,49}` (split) | $1941.0$ | $161.75$ | $6.89\%$ | `[10.2, 10, 10, 10, 10.0]` | $58$ |
| $2.0$ | `50L PP5/VPP5` `noop={0,49}` (head+tail) | $2001.6$ | $166.80$ | $9.71\%$ | `[9.2, 10, 10, 10, 11.0]` | $49$ |
| **$2.5$** | `48L PP6/VPP4` (baseline) | $1923.6$ | $192.36$ | $20.93\%$ | `[8.2, 8, 8, 8, 8, 10.5]` | $58$ |
| $2.5$ | `50L PP5/VPP5` `noop={48,49}` (tail) | **$1917.0$** | **$159.75$** | **$4.79\%$** | `[10.2, 10, 10, 10, 10.5]` | $58$ |
| $2.5$ | `50L PP5/VPP5` `noop={39,49}` (split) | $2031.0$ | $169.25$ | $10.13\%$ | `[10.2, 10, 10, 10, 10.5]` | $58$ |

> [!NOTE] Simulation Scope and Static Memory Boundary
> These numbers come from a deterministic discrete-event model that omits P2P jitter, dynamic MoE routing skew, and kernel launch overhead. They isolate bubble differences from topology and no-op placement rather than measured cluster speedup. Cutting PP from 6 to 5 also raises per-GPU static parameters and optimizer states on Stages 0–3 from 8 to 10 real layers ($+25\%$). Deployments usually absorb this static memory growth with a distributed optimizer (ZeRO-1), wider DP/TP sharding, or FSDP.

Three concrete findings stand out from the table.

First, across the large-vocabulary MoE regime ($c_{\text{out}} \in [1.5, 2.5]$), `noop={48,49}` wins in every row. At $c_{\text{out}} = 2.0$, the effective bubble drops from $17.87\%$ to $2.37\%$, and normalized GPU-time drops from $183.36$ to $154.25$. Even against split placement `noop={39,49}` with identical stage totals, concentrating both no-ops at the tail cuts $4.52$ percentage points of inter-chunk bubble.

Second, when tail overhead is lighter ($c_{\text{out}} \approx 1.0$), `noop={0,49}` overtakes tail placement. Putting both no-ops at the tail leaves Stage 4 underloaded ($9.0 < 10.0$). Placing one no-op at each end lowers the bubble further to $2.77\%$ and cuts Stage 0's peak in-flight real layers from $58$ to $49$.

Third, Stage 0 peak activations match exactly between `PP6/VPP4` and `PP5/VPP5 (tail)`. Although `PP5/VPP5` places 2 extra real layers on each stage, both schedules produce the same warmup chunk count on Stage 0: $n_{\text{warmup}}(0) = 2(6-1) + 3 \times 6 = 28$ versus $2(5-1) + 4 \times 5 = 28$. Both therefore peak at $29$ chunks $\times 2$ real layers $= 58$ layer-micro-batch activation copies.

## 3. Engineering Boundaries and Four Common Issues

No-op layers are easy to patch in, but they inject virtual slots into the model configuration. Across long pre-training runs and transitions to SFT or inference export, verify four engineering boundaries.

### 3.1 Layer Index Offsets and Checkpoint Conversion Compatibility

Megatron-Core's `TransformerBlock.sharded_state_dict` (`megatron/core/transformer/transformer_block.py`) derives each layer's checkpoint offset from its 1-based `layer.layer_number`: `global_layer_offset = layer.layer_number - 1`. Adding `noop_layers` creates two distinct checkpoint effects.

With tail no-ops (such as `48,49`), real layers `0..47` keep `global_layer_offset` values `0..47`, matching the 48-layer model 1-to-1. However, checkpoint metadata stores `num_layers = 50`. Loading directly with `num_layers=48` or changing PP/VPP degrees still fails shape or layer-count checks.

With head or middle no-ops (such as `0,49`), real layer 0 receives `layer_number = 2` (global offset `1`), shifting every subsequent layer key by `+1`. Explicit index remapping is then mandatory.

`Ascend/MindSpeed-LLM` (`2934ad6`, `mindspeed_llm/tasks/checkpoint/convert_hf2mg.py`) shows the standard fix. The converter computes `num_real_layers = num_layers - len(noop_layers)` and queues real Hugging Face layer indices `0..num_real_layers-1`. As it walks each `(pp_rank, vp_rank)` slot, it skips any global index in `noop_layers` and pops the next real HF weight into each remaining slot. Before using custom converters or moving `--noop-layers` mid-run, add bidirectional HF ↔ Megatron conversion tests covering skipped indices.

### 3.2 Stage 0 Memory Skew and Head/Tail No-Op Trade-Offs

Many runs hit Stage 0 memory limits before tail compute limits, especially with long contexts, selective recomputation, or larger `micro_batch_size`. The peak activation counts in Section 2.4 expose a sharp multiplier effect.

Under `PP=5, VPP=5`, Stage 0's `VPP 0` chunk enters the pipeline first and receives its backward gradient last. During the 28-chunk warmup, `VPP 0` runs $5 + 4 = 9$ consecutive micro-batches before freeing its first activation. **Removing 1 real layer from `(Stage 0, VPP 0)` (setting layer `0` as no-op) therefore cuts Stage 0's peak in-flight activations by $9$ layer-micro-batches** (from $58$ to $49$, a $15.5\%$ drop). Removing 1 real layer from `(Stage 0, VPP 4)` saves only $1$ layer-micro-batch.

If profiling points to Stage 0 memory rather than tail compute, place a no-op at index `0` (`VPP 0`). That saves the most memory per shifted layer. With Megatron's native `PipelineParallelLayerLayout` below, apply Stage 0 reduction to `VPP 0` as well (such as `"Et|..."`).

### 3.3 MFU Accounting, MoE Aux Loss, and MTP Interactions

In sparse MoE and Multi-Token Prediction (MTP, as in DeepSeek-V3, arXiv:2412.19437) pre-training, no-op layers affect three metrics and modules.

First is FLOPs and MFU accounting. As shown in Section 2.1, an unpatched estimator counts 50 layers, inflating theoretical Transformer FLOPs by $50/48 \approx 1.042\times$ and distorting reported MFU. Compare throughput using real tokens/s or effective FLOPs after subtracting `len(noop_layers)`.

Second is MoE auxiliary loss under hybrid dense layers. MindSpeed's `moe_metrics_tracker.py` adjusts the denominator to `values.sum() / (num_moe_layers - len(noop_layers))`. Suppose the model sets `first_k_dense_replace` so the first $k$ layers are dense and the rest are MoE. Placing a no-op at a dense index (`noop_layers = {0}` with `first_k_dense_replace = 3`) removes zero MoE layers. Subtracting `len(noop_layers)` then overestimates MoE auxiliary loss. Keep no-op slots inside the MoE range, or count replaced MoE layers separately.

Third is MTP stacked onto the final stage. Enabling MTP (such as `mtp_num_layers = 1`) attaches MTP heads and an extra shared output projection to the last stage by default. Two no-op layers may no longer cover combined `LM Head + Loss + MTP` latency. Profile on the target cluster, then assign MTP its own block via `PipelineParallelLayerLayout` or increase tail layer reduction.

### 3.4 Dynamic Load Fluctuations and Activation Recomputation Boundaries

No-op layers are a static initialization-time change. They fix deterministic head/tail skew from Embedding, LM Head, Loss, and MTP, but leave two other issues unsolved.

Dynamic MoE routing skew shifts across steps and layers when hot experts overflow during routing collapse. Static no-op slots cannot counter moving hotspots. Use routing balance methods instead, such as auxiliary-loss-free dynamic bias or quantile balancing (see [Latent MoE Architecture Design and Training Stability](/post/latent-moe-architecture-and-stability)).

Local memory-versus-compute tuning can sometimes avoid changing PP degree or total layers. Tighter selective recomputation on Stage 0 caps memory. Conversely, disabling recomputation on the final chunk when tail memory allows (MindSpeed's `reduce_recompute_for_last_chunk`) trims slowest-stage latency. Once the tail stage is both compute-bound and memory-bound, recomputation cannot shorten it further, so asymmetric layer partitioning is required.

## 4. Comparing Four Asymmetric Pipeline Partitioning Schemes

Beyond no-op padding for uniform divisibility, newer open-source frameworks support native asymmetric partitioning. Verified against upstream `NVIDIA/Megatron-LM` (`fd8330e`), `Ascend/MindSpeed` (`40ad7a3`), and `pytorch/torchtitan` (`57b06f2`), available options fall into four groups:

| Comparison Axis | `NoopTransformerLayer` (`--noop-layers`) | Megatron Head/Tail Count & Accounting Flags | Megatron Custom Layout (`--pipeline-model-parallel-layout`) | TorchTitan Explicit Module & Weighted Split |
| :--- | :--- | :--- | :--- | :--- |
| **Framework & Source Anchors** | `Ascend/MindSpeed` (`noop_layers/adaptor.py`, `transformer.py`) | `NVIDIA/Megatron-LM` (`transformer_block.py:101-200`, `transformer_config.py:3989-4012`) | `NVIDIA/Megatron-LM` (`pipeline_parallel_layer_layout.py`, `PipelineParallelLayerLayout`) | `pytorch/torchtitan` (`pipeline_parallel.py:555-727`, `config/parallelism.py:68-95`) |
| **Core Mechanism** | Inflates `num_layers` to $L + L_{\text{noop}}$ and fills virtual slots with identity layers to satisfy uniform divisibility | (1) `--account-for-embedding/loss-in-pipeline-split` (counts head/tail as 1 virtual layer each), (2) `--decoder-first/last-pipeline-num-layers` (explicit head/tail layer totals) | String DSL declaring exact `E` / `t` / `m` / `L` modules per `(pp, vpp)` chunk (supports empty chunks and standalone MTP chunks) | (1) `pipeline_parallel_first/last_stage_less_layers` weighted auto-split, (2) `pipeline_parallel_module_fqns_per_model_part` explicit per-chunk FQNs |
| **Can express 48L `PP5/VPP5` with tail `-2` layers?** | Yes (`--num-layers 50 --noop-layers 48,49`) | **Neither can directly**: `account_for_loss` only deducts 1 layer, and `--decoder-last-pipeline-num-layers 8` fails validation because `8 % 5 != 0` | Yes (`"Ett\|(tt\|)*23,L"`, chunk-for-chunk equivalent to `noop={48,49}`) | Yes (`first_stage_less_layers=0, last_stage_less_layers=2` auto-derives 25 chunks, final chunk holds only `norm, lm_head`) |
| **Real Layer IDs & Checkpoint Cleanliness** | Alters `num_layers`, non-tail no-op layers shift global layer offsets and require skip-mapping during conversion | Preserves real `num_layers=48` and contiguous layer IDs with no conversion hacks | Preserves real `num_layers=48` and strictly contiguous layer IDs (`get_layer_offset` sums only `LayerType.decoder`) | Prunes unused layers from `nn.ModuleDict`, keeps global FQNs (`layers.0..47`) intact, natively compatible with PyTorch DCP |
| **Invasiveness on Peripheral Metrics** | Requires patches for FLOPs/MFU and MoE aux loss denominators | Native integration, no metric distortion | Native integration, no metric distortion (validation currently disallows mixing with `--hybrid-layer-pattern`) | Native integration, no virtual-layer artifacts |
| **Best-Fit Scenarios** | Older Megatron forks, MindSpeed stack, or internal training frameworks lacking custom layouts | Reducing head/tail by 1 layer each, or non-VPP / VPP-divisible tail layer counts | Recent Megatron-Core main with large-vocab MoE, MTP, and heterogeneous VPP tuning | Native PyTorch `torch.distributed.pipelining` + FSDP2 pre-training stacks |

The snippets below configure a 48-layer `PP5/VPP5` schedule across all three frameworks. In each setup, the final VPP chunk runs Output/Loss only (deducting 2 tail layers):

```bash title="compare_asymmetric_pp_configs.sh"
# 1. MindSpeed (--noop-layers: 50 virtual slots, layers 48 and 49 are no-op)
--num-layers 50 \
--pipeline-model-parallel-size 5 \
--num-layers-per-virtual-pipeline-stage 2 \
--noop-layers 48,49

# 2. Upstream Megatron-LM (--pipeline-model-parallel-layout: 48 real layers, zero no-op)
# 25 VPP chunks: chunk 0 has Ett, 23 middle chunks have tt, final chunk 24 has L only (Final Norm + LM Head + Loss)
--num-layers 48 \
--pipeline-model-parallel-size 5 \
--pipeline-model-parallel-layout "Ett|(tt|)*23,L"

# If tail load is lighter (c_out ≈ 1.0) or Stage 0 memory is tight, deduct 1 layer at each end:
# --pipeline-model-parallel-layout "Et|(tt|)*23,tL"
```

In TorchTitan (`57b06f2`), `ParallelismConfig` builds the same 25-chunk schedule without virtual no-op layers (see `_generate_llm_fqn_per_model_part` in `torchtitan/distributed/pipeline_parallel.py`):

```python title="torchtitan_asymmetric_pp.py"
# 3. TorchTitan weighted auto-split (num_effective_layers = 48 + 0 + 2 = 50 -> 25 chunks x 2 layers/chunk)
parallelism.pipeline_parallel_degree = 5
parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
parallelism.pipeline_parallel_layers_per_stage = 2
parallelism.pipeline_parallel_first_stage_less_layers = 0
parallelism.pipeline_parallel_last_stage_less_layers = 2
# Chunk 0 automatically receives ["tok_embeddings", "layers.0", "layers.1"];
# Chunk 24 automatically receives ["norm", "lm_head"] (0 decoder layers), while all layer FQNs stay layers.0..47.
```

Megatron-LM's `--decoder-first-pipeline-num-layers` and `--decoder-last-pipeline-num-layers` work directly without VPP (`VPP=1`). Once VPP is enabled, `TransformerConfig` (`transformer_config.py:4000-4012`) requires both counts to be divisible by `virtual_pipeline_model_parallel_size`. For 48-layer `PP5/VPP5`, assigning 8 layers to the final stage fails because `8 % 5 != 0`. Older Megatron forks therefore had to rely on `NoopTransformerLayer` until `PipelineParallelLayerLayout` landed.

Framework version sets the selection boundary. On recent Megatron-Core or TorchTitan, use native `--pipeline-model-parallel-layout` or `first/last_stage_less_layers` to keep layer metadata intact without side-effect patches. On MindSpeed or older Megatron forks lacking custom layouts, use `--noop-layers`. Concentrate slots in the tail chunk, or at both extremes if profiling shows Stage 0 memory pressure. Always wire up FLOPs, MoE metrics, and checkpoint conversion tests alongside it.

## 5. Minimal Verifiable Python Pipeline Simulator and Layout Checker

The standalone script below uses only the Python standard library and runs without a GPU cluster. It verifies all three quantitative results in this article:

1. Compute forward FLOPs ratios ($3.26\times$ vs. $1.40\times$) and FP32 logits memory for the 48-layer MoE and 70B dense models.
2. Run the Interleaved 1F1B discrete-event simulator with Megatron-LM ordering and cross-rank P2P dependencies. It reproduces Section 2.4 and asserts identical metrics for `noop={48,49}` and `"Ett|(tt|)*23,L"`.
3. Verify chunk placement and Stage 0 peak activations. Tail placement beats split placement at $c_{\text{out}} = 2.0$ ($2.37\%$ vs. $6.89\%$ bubble). Head-and-tail placement cuts bubble to $2.77\%$ and Stage 0 peak in-flight real layers from $58$ to $49$ at $c_{\text{out}} = 1.0$.

```python title="pp_noop_balance_sim.py"
"""Deterministic Interleaved 1F1B simulator and PP load-balance verifier."""

from __future__ import annotations

from dataclasses import dataclass
import re


def verify_moe_vs_dense_ratios() -> None:
    """Verify forward FLOPs ratios and FP32 logits memory for 48L MoE vs 70B Dense."""
    seq_len, vocab = 4096, 152_064

    # 48L MoE: h=4096, GQA 32/8 (d_head=128), E=64 routed (Top-6) + 1 shared, d_ff=1536
    h_m, d_ff_m, n_kv_m, d_head = 4096, 1536, 8, 128
    attn_proj_m = 2 * (h_m * h_m + 2 * h_m * (n_kv_m * d_head) + h_m * h_m)
    attn_core_m = 2 * seq_len * h_m
    ffn_m = 6 * (6 + 1) * h_m * d_ff_m
    layer_m = attn_proj_m + attn_core_m + ffn_m
    lm_head_m = 2 * h_m * vocab
    ratio_m = lm_head_m / layer_m

    # 70B Dense: h=8192, GQA 64/8 (d_head=128), d_ff=28672
    h_d, d_ff_d, n_kv_d = 8192, 28_672, 8
    attn_proj_d = 2 * (h_d * h_d + 2 * h_d * (n_kv_d * d_head) + h_d * h_d)
    attn_core_d = 2 * seq_len * h_d
    ffn_d = 6 * h_d * d_ff_d
    layer_d = attn_proj_d + attn_core_d + ffn_d
    lm_head_d = 2 * h_d * vocab
    ratio_d = lm_head_d / layer_d

    logits_gib_tp1 = (seq_len * vocab * 4) / (1024**3)
    assert abs(ratio_m - 3.26) < 0.01
    assert abs(ratio_d - 1.40) < 0.01
    assert abs(logits_gib_tp1 - 2.32) < 0.01
    print(
        f"[PASS] FLOPs ratio LM_Head/1_Layer: MoE={ratio_m:.2f}x, "
        f"Dense70B={ratio_d:.2f}x, FP32_Logits(TP1)={logits_gib_tp1:.2f} GiB"
    )


def parse_megatron_layout(layout_str: str, pp: int) -> list[list[list[str]]]:
    """Parse Megatron-LM PipelineParallelLayerLayout string into [pp_rank][vpp_rank]."""
    s = layout_str.replace(",", "")
    for pat in (r"\(([^)]+)\)\*(\d+)", r"(.)\*(\d+)"):
        s = re.sub(pat, lambda m: m.group(1) * int(m.group(2)), s)
    chunks = [list(stage) for stage in s.split("|")]
    if len(chunks) % pp != 0:
        raise ValueError(f"Total chunks {len(chunks)} not divisible by pp={pp}")
    vpp = len(chunks) // pp
    return [[chunks[v * pp + r] for v in range(vpp)] for r in range(pp)]


def layout_to_chunk_costs(
    layout_2d: list[list[list[str]]],
    c_emb: float,
    c_out: float,
) -> tuple[list[list[float]], list[list[int]]]:
    """Convert parsed Megatron layout into per-chunk forward costs and real layer counts."""
    pp, vpp = len(layout_2d), len(layout_2d[0])
    costs = [[0.0] * vpp for _ in range(pp)]
    real_layers = [[0] * vpp for _ in range(pp)]
    for r in range(pp):
        for v in range(vpp):
            items = layout_2d[r][v]
            dec = items.count("t")
            real_layers[r][v] = dec
            costs[r][v] = dec + (c_emb if "E" in items else 0.0) + (c_out if "L" in items else 0.0)
    return costs, real_layers


def noop_config_to_chunk_costs(
    pp: int,
    vpp: int,
    num_slots: int,
    noop_layers: set[int],
    c_emb: float,
    c_out: float,
) -> tuple[list[list[float]], list[list[int]]]:
    """Convert MindSpeed --noop-layers config into per-chunk forward costs and real layer counts."""
    if num_slots % (pp * vpp) != 0:
        raise ValueError(f"{num_slots} not divisible by pp*vpp={pp * vpp}")
    per_chunk = num_slots // (pp * vpp)
    costs = [[0.0] * vpp for _ in range(pp)]
    real_layers = [[0] * vpp for _ in range(pp)]
    for v in range(vpp):
        for r in range(pp):
            base = (v * pp + r) * per_chunk
            dec = sum(1 for idx in range(base, base + per_chunk) if idx not in noop_layers)
            real_layers[r][v] = dec
            cost = float(dec)
            if r == 0 and v == 0:
                cost += c_emb
            if r == pp - 1 and v == vpp - 1:
                cost += c_out
            costs[r][v] = cost
    return costs, real_layers


def build_interleaved_1f1b_schedule(
    pp: int, vpp: int, num_microbatches: int
) -> list[list[tuple[str, int, int]]]:
    """Generate per-rank (op_type, vpp_chunk, microbatch_id) order for Interleaved 1F1B."""
    if num_microbatches % pp != 0:
        raise ValueError("num_microbatches must be divisible by pp")
    total_chunks = num_microbatches * vpp

    def chunk_mb(step_idx: int) -> tuple[int, int]:
        group_size = pp * vpp
        grp, rem = divmod(step_idx, group_size)
        return rem // pp, grp * pp + (rem % pp)

    schedule: list[list[tuple[str, int, int]]] = []
    for r in range(pp):
        n_warmup = (
            min(pp - r - 1, total_chunks)
            if vpp == 1
            else min(2 * (pp - r - 1) + (vpp - 1) * pp, total_chunks)
        )
        n_steady = total_chunks - n_warmup
        seq: list[tuple[str, int, int]] = []
        f_idx, b_idx = 0, 0
        for _ in range(n_warmup):
            vc, mb = chunk_mb(f_idx)
            seq.append(("F", vc, mb))
            f_idx += 1
        for _ in range(n_steady):
            vc_f, mb_f = chunk_mb(f_idx)
            seq.append(("F", vc_f, mb_f))
            f_idx += 1
            vc_b, mb_b = chunk_mb(b_idx)
            seq.append(("B", vpp - 1 - vc_b, mb_b))
            b_idx += 1
        while b_idx < total_chunks:
            vc_b, mb_b = chunk_mb(b_idx)
            seq.append(("B", vpp - 1 - vc_b, mb_b))
            b_idx += 1
        schedule.append(seq)
    return schedule


@dataclass(frozen=True)
class SimResult:
    makespan: float
    gpu_time_per_mb: float
    bubble_ratio: float
    stage_loads: tuple[float, ...]
    peak_real_layer_acts: tuple[int, ...]


def simulate_interleaved_1f1b(
    chunk_costs: list[list[float]],
    real_layers: list[list[int]],
    num_microbatches: int,
    bwd_multiplier: float = 2.0,
) -> SimResult:
    """Discrete-event simulation enforcing per-rank order and cross-rank P2P dependencies."""
    pp, vpp = len(chunk_costs), len(chunk_costs[0])
    ops = build_interleaved_1f1b_schedule(pp, vpp, num_microbatches)
    done: dict[tuple[str, int, int, int], float] = {}
    rank_time = [0.0] * pp
    rank_busy = [0.0] * pp
    ptr = [0] * pp
    cur_acts = [0] * pp
    peak_acts = [0] * pp
    completed = 0
    total_ops = pp * len(ops[0])

    while completed < total_ops:
        ready_best: tuple[float, int, str, int, int] | None = None
        for r in range(pp):
            if ptr[r] >= len(ops[r]):
                continue
            kind, vc, mb = ops[r][ptr[r]]
            if kind == "F":
                if r == 0 and vc == 0:
                    dep_time = 0.0
                else:
                    prev_r = (r - 1) % pp
                    prev_vc = vc - 1 if r == 0 else vc
                    dep_key = ("F", prev_r, prev_vc, mb)
                    if dep_key not in done:
                        continue
                    dep_time = done[dep_key]
            else:
                if r == pp - 1 and vc == vpp - 1:
                    dep_key = ("F", r, vc, mb)
                else:
                    next_r = (r + 1) % pp
                    next_vc = vc + 1 if r == pp - 1 else vc
                    dep_key = ("B", next_r, next_vc, mb)
                if dep_key not in done:
                    continue
                dep_time = done[dep_key]
            start = max(rank_time[r], dep_time)
            if ready_best is None or start < ready_best[0]:
                ready_best = (start, r, kind, vc, mb)

        assert ready_best is not None, "Pipeline schedule deadlock detected"
        start, r, kind, vc, mb = ready_best
        dur = chunk_costs[r][vc] * (1.0 if kind == "F" else bwd_multiplier)
        end = start + dur
        rank_time[r] = end
        rank_busy[r] += dur
        done[(kind, r, vc, mb)] = end
        ptr[r] += 1
        completed += 1
        if kind == "F":
            cur_acts[r] += real_layers[r][vc]
            peak_acts[r] = max(peak_acts[r], cur_acts[r])
        else:
            cur_acts[r] -= real_layers[r][vc]

    makespan = max(rank_time)
    avg_busy = sum(rank_busy) / pp
    return SimResult(
        makespan=makespan,
        gpu_time_per_mb=makespan * pp / num_microbatches,
        bubble_ratio=1.0 - avg_busy / makespan,
        stage_loads=tuple(round(sum(row), 2) for row in chunk_costs),
        peak_real_layer_acts=tuple(peak_acts),
    )


def verify_pipeline_strategies() -> None:
    m, c_emb = 60, 0.2

    # Case 1: c_out = 2.0 (large-vocab MoE regime)
    base_c, base_l = noop_config_to_chunk_costs(6, 4, 48, set(), c_emb, 2.0)
    tail_c, tail_l = noop_config_to_chunk_costs(5, 5, 50, {48, 49}, c_emb, 2.0)
    split_c, split_l = noop_config_to_chunk_costs(5, 5, 50, {39, 49}, c_emb, 2.0)
    native_c, native_l = layout_to_chunk_costs(
        parse_megatron_layout("Ett|(tt|)*23,L", pp=5), c_emb, 2.0
    )

    r_base = simulate_interleaved_1f1b(base_c, base_l, m)
    r_tail = simulate_interleaved_1f1b(tail_c, tail_l, m)
    r_split = simulate_interleaved_1f1b(split_c, split_l, m)
    r_native = simulate_interleaved_1f1b(native_c, native_l, m)

    # Tail-concentrated noop and native Megatron layout are mathematically identical
    assert r_tail == r_native
    # Even with identical stage totals, chunk-balanced {48,49} beats split {39,49}
    assert r_tail.stage_loads == r_split.stage_loads
    assert r_tail.bubble_ratio < r_split.bubble_ratio < r_base.bubble_ratio
    assert r_tail.gpu_time_per_mb < r_split.gpu_time_per_mb < r_base.gpu_time_per_mb
    assert r_base.peak_real_layer_acts[0] == r_tail.peak_real_layer_acts[0] == 58

    print(
        f"[PASS] c_out=2.0 | base bubble={r_base.bubble_ratio:.2%}, "
        f"split={r_split.bubble_ratio:.2%}, tail/native={r_tail.bubble_ratio:.2%}"
    )

    # Case 2: c_out = 1.0 (lighter tail / memory-bound Stage 0 regime)
    tail1_c, tail1_l = noop_config_to_chunk_costs(5, 5, 50, {48, 49}, c_emb, 1.0)
    ht1_c, ht1_l = noop_config_to_chunk_costs(5, 5, 50, {0, 49}, c_emb, 1.0)
    r_tail1 = simulate_interleaved_1f1b(tail1_c, tail1_l, m)
    r_ht1 = simulate_interleaved_1f1b(ht1_c, ht1_l, m)

    assert r_ht1.bubble_ratio < r_tail1.bubble_ratio
    assert r_ht1.peak_real_layer_acts[0] == 49
    print(
        f"[PASS] c_out=1.0 | tail bubble={r_tail1.bubble_ratio:.2%}, "
        f"head+tail={r_ht1.bubble_ratio:.2%}, Stage0 peak acts: 58 -> {r_ht1.peak_real_layer_acts[0]}"
    )


if __name__ == "__main__":
    verify_moe_vs_dense_ratios()
    verify_pipeline_strategies()
```

## References

1. Deepak Narayanan, Mohammad Shoeybi, Jared Casper, et al. **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)**. SC '21 / arXiv:2104.04473, 2021. — Introduces Interleaved 1F1B (VPP) pipeline scheduling and derives theoretical bubble ratios and in-flight activation memory bounds.
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Discusses large-vocabulary outputs, MTP prediction heads, and pipeline load-balancing practices in large-scale sparse MoE pre-training.
3. NVIDIA Megatron-LM Team. **[Megatron-LM Pipeline Layout & TransformerBlock Source (`NVIDIA/Megatron-LM` @ `fd8330e`)](https://github.com/NVIDIA/Megatron-LM/blob/fd8330e0e8fc89c12a6796a83a496e8ab39bc615/megatron/core/transformer/pipeline_parallel_layer_layout.py)**. GitHub Repository, 2026. — Upstream source anchor verified for `PipelineParallelLayerLayout`, `get_num_layers_to_build`, `account_for_embedding/loss_in_pipeline_split`, and `sharded_state_dict`.
4. Ascend MindSpeed Team. **[MindSpeed Noop Layers Feature & Adaptor (`Ascend/MindSpeed` @ `40ad7a3`)](https://github.com/Ascend/MindSpeed/tree/40ad7a3ccabcb124a0d271979ac1d55abd00ab18/mindspeed/core/pipeline_parallel/noop_layers)**. GitHub Repository, 2026. — Public implementation verified for `NoopTransformerLayer`, `build_layers_impl`, `calc_flop`, and `moe_metrics_tracker`.
5. Ascend MindSpeed-LLM Team. **[MindSpeed-LLM HF-to-Megatron Checkpoint Conversion (`Ascend/MindSpeed-LLM` @ `2934ad6`)](https://github.com/Ascend/MindSpeed-LLM/blob/2934ad632f78d4f4fc1550b208be38efd9be8241/mindspeed_llm/tasks/checkpoint/convert_hf2mg.py)**. GitHub Repository, 2026. — Verified layer-skipping mapping for converting checkpoints with `noop_layers` between HF and Megatron formats.
6. PyTorch / TorchTitan Team. **[TorchTitan Pipeline Parallelism & Config Source (`pytorch/torchtitan` @ `57b06f2`)](https://github.com/pytorch/torchtitan/blob/57b06f2e2e7882978f5f979741e846e90c8697d5/torchtitan/distributed/pipeline_parallel.py)**. GitHub Repository, 2026. — Verified source for `pipeline_parallel_first/last_stage_less_layers`, `pipeline_parallel_module_fqns_per_model_part`, and `nn.ModuleDict` stage pruning.
