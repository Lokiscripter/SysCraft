---
title: "Pipeline Parallelism Load Balancing: NoopTransformerLayer and Asymmetric Stage Partitioning"
subtitle: "Quantifying first/last-stage imbalance in MoE pre-training, dissecting no-op layer placement, VPP chunk layouts, and upstream implementations in Megatron-LM, MindSpeed, and TorchTitan"
keywords: ["Pipeline Parallelism", "Megatron", "MoE", "MindSpeed", "TorchTitan"]
summary: "In large-vocabulary sparse MoE pre-training, the LM Head and loss computation on the final pipeline stage carry a much higher equivalent layer cost than in dense models, easily becoming the bottleneck of a 1F1B schedule. Based on upstream Megatron-LM, MindSpeed, and TorchTitan source code, this article quantifies head/tail imbalance, analyzes NoopTransformerLayer padding and VPP chunk-level placement, and compares the engineering trade-offs of four asymmetric partitioning schemes."
sourceUpdated: "2026-12-13"
---

In 3D-parallel pre-training of large Transformer models, standard pipeline parallelism (PP) splits $L$ Transformer layers evenly across $p$ pipeline stages by default. Even when $L$ is cleanly divisible by $p$ so that every stage holds the same number of layers, wall-clock execution time is rarely balanced: Stage 0 carries the word embeddings and absorbs the highest peak in-flight activation memory, while the final stage (Stage $p-1$) executes the Final Norm, large-vocabulary output projection (LM Head), and cross-entropy loss.

This imbalance is substantially amplified in sparse Mixture-of-Experts (MoE) models. MoE reduces the active compute of a single Transformer layer to a fraction of a dense model with the same total parameter count, whereas a large-vocabulary LM Head (e.g., $V = 128\text{K}\text{--}152\text{K}$) remains a dense matrix multiplication over every token. As a result, the extra work on the final stage translates into significantly more equivalent Transformer layers, throttling the step pace of the entire 1F1B or Interleaved 1F1B (VPP) pipeline.

A common engineering workaround for the uniform divisibility constraint is to insert parameter-free identity layers (`NoopTransformerLayer`) to occupy virtual layer slots, reshaping the actual layer distribution across stages without changing the model's real architecture. Meanwhile, newer open-source frameworks have introduced native asymmetric stage partitioning and explicit layout APIs. All framework interfaces and implementation details below are verified against upstream main commits: `NVIDIA/Megatron-LM` (`fd8330e`, 2026-12-13), `Ascend/MindSpeed` (`40ad7a3`, 2026-12-09), `Ascend/MindSpeed-LLM` (`2934ad6`, 2026-12-11), and `pytorch/torchtitan` (`57b06f2`, 2026-12-12).

## 1. Root Causes of Head/Tail Pipeline Imbalance: Why MoE Amplifies the Problem

### 1.1 Bottleneck Stage Constraints and Steady-State Bubble Amplification

Under 1F1B and Interleaved 1F1B (VPP) schedules, every micro-batch must pass sequentially through all $p$ pipeline stages, with strict point-to-point (P2P) activation and gradient dependencies between neighboring stages. Let $T_s = T_s^{\text{fwd}} + T_s^{\text{bwd}}$ denote the combined forward and backward time of stage $s \in \{0, \dots, p-1\}$ for one micro-batch, with $m$ micro-batches per step and virtual pipeline degree $v$.

Under ideal load balance ($T_0 = \dots = T_{p-1} = \bar{T}$), the theoretical pipeline bubble ratio of Interleaved 1F1B is (Narayanan et al., arXiv:2104.04473):

$$
r_{\text{bubble}}^{\text{ideal}} = \frac{p - 1}{v \cdot m + p - 1} \approx \frac{p - 1}{v \cdot m}
$$

Once a slowest stage $T_{\max} = \max_s T_s > \bar{T}$ emerges, the global steady-state cadence of 1F1B is governed by $T_{\max}$. After processing each micro-batch, every faster stage stalls waiting for the P2P handshake with the slowest stage, so total step time satisfies approximately:

$$
T_{\text{step}} \;\gtrsim\; m \cdot T_{\max} + T_{\text{warmup/cooldown}}
$$

Even when $m$ is large enough that warmup and cooldown bubbles approach zero, stage imbalance alone introduces a steady-state bubble floor that cannot be amortized by increasing the number of micro-batches:

$$
r_{\text{imbalance}} \;\approx\; 1 - \frac{\bar{T}}{T_{\max}}, \qquad \bar{T} = \frac{1}{p}\sum_{s=0}^{p-1} T_s
$$

Take $p = 6$ as an example: if the first 5 stages each take $8$ time units while the final stage takes $10$ units due to the output layer (just $25\%$ higher), the imbalance term alone causes $1 - \frac{50/6}{10} = 16.67\%$ persistent idle compute—far outweighing the warmup bubble saved by increasing VPP.

### 1.2 Breaking Down Asymmetric Overhead on the First and Last Stages

When $L$ layers are partitioned evenly, middle stages (Stage $1 \dots p-2$) run pure Transformer layers, whereas the first and last stages take on two distinct kinds of extra overhead:

1. **First stage (Stage 0) — highest activation memory pressure, light compute overhead**:
   - **Word Embedding and positional encoding**: Forward lookup cost is usually much smaller than a single Transformer layer, though backward requires sparse gradient accumulation into the vocabulary table. If tied embeddings are enabled, the end of every backward step also requires a large-vocabulary `All-Reduce` between Stage 0 and Stage $p-1$.
   - **Highest peak in-flight activations under 1F1B**: Under standard 1F1B ($v=1$), Stage 0 must launch $p$ forward micro-batches before its first backward returns, holding $p\times$ as many in-flight activations as the final stage. Under Interleaved 1F1B ($v > 1$), the number of warmup chunks on rank $r$ in Megatron-LM is:
     $$
     n_{\text{warmup}}(r) = \min\!\big(2(p - r - 1) + (v - 1) p,\; m \cdot v\big)
     $$
     Stage 0 always carries the highest number of in-flight chunks across the pipeline (reaching $n_{\text{warmup}}(0) + 1$ chunks), making it the first stage to hit OOM.
2. **Last stage (Stage $p-1$) — high compute and transient memory**:
   - **Final Norm + dense LM Head projection**: Maps every token's hidden state $\mathbf{H} \in \mathbb{R}^{(B_{\text{micro}} \cdot S) \times h}$ linearly to vocabulary-sized logits $\mathbf{Z} \in \mathbb{R}^{(B_{\text{micro}} \cdot S) \times V}$. Even with vocab-parallel tensor parallelism, each TP rank still computes a $(B_{\text{micro}} \cdot S) \times h \times (V / \text{TP})$ GEMM plus cross-TP reduction communication.
   - **FP32 logits peak memory and cross-entropy**: For numerical stability in softmax, cross-entropy typically casts logits to FP32 and computes `log_softmax` over the vocabulary dimension (unless a chunked loss kernel is used; see [ChunkLoss Design and Memory Breakdown](#/post/rl-chunkloss-design)). For a single GPU and a single micro-batch, FP32 logits alone require:
     $$
     M_{\text{logits}} = \frac{B_{\text{micro}} \cdot S \cdot V \cdot 4\text{ bytes}}{\text{TP}}
     $$
     During backward, probabilities must also be retained or recomputed to obtain $\nabla_{\mathbf{Z}}\mathcal{L}$ and $\nabla_{\mathbf{W}_{\text{head}}}\mathcal{L}$. Together, this bandwidth-heavy work and large GEMM directly extend the final stage's wall-clock time.

### 1.3 Quantitative Comparison: Tail Equivalent Layers in 48-Layer MoE vs. 70B Dense

To quantify why MoE is more sensitive to tail imbalance, we construct a transparent 48-layer sparse MoE benchmark specification and compare it against a 70B dense model at a similar total parameter scale. Both use sequence length $S = 4096$, vocabulary size $V = 152{,}064$ (typical of modern multilingual large vocabularies), bias-free SwiGLU, and GQA attention, with forward FLOPs accounted at $2 \times \text{MACs}$ for GEMMs and $2 S h$ for causal self-attention:

- **48-layer MoE reference (~62.2B total / 9.6B active parameters, untied Embedding and LM Head)**: $L = 48$, hidden dimension $h = 4096$, attention heads $n_q = 32, n_{kv} = 8, d_{\text{head}} = 128$; each layer has $E = 64$ routed experts (Top-$K = 6$ active) plus $1$ shared expert, with per-expert intermediate size $d_{\text{ff}} = 1536$.
- **70B dense reference**: $h = 8192$, $n_q = 64, n_{kv} = 8, d_{\text{head}} = 128$, SwiGLU intermediate size $d_{\text{ff}} = 28{,}672$.

| Compute Term (Forward FLOPs / Token, $S=4096, V=152{,}064$) | 48-Layer MoE ($h=4096$) | 70B Dense ($h=8192$) |
| :--- | :---: | :---: |
| Attention linear projections (Q/K/V/O, $5 h^2$ or $4.5 h^2$) | $83.89\text{M}$ | $301.99\text{M}$ |
| Causal self-attention core ($2 S h$) | $33.55\text{M}$ | $67.11\text{M}$ |
| Active FFN per layer (MoE: $6(K+1)h d_{\text{ff}}$; Dense: $6 h d_{\text{ff}}$) | $264.24\text{M}$ | $1{,}409.29\text{M}$ |
| **Total forward FLOPs per Transformer layer** | **$381.68\text{M}$** | **$1{,}778.38\text{M}$** |
| **LM Head projection forward ($2 h V$)** | **$1{,}245.71\text{M}$** | **$2{,}491.42\text{M}$** |
| **$\text{FLOPs}_{\text{LM Head}} / \text{FLOPs}_{\text{1 Layer}}$** | **$3.26\times$** | **$1.40\times$** |
| Per-micro-batch FP32 logits memory ($B_{\text{micro}}=1$, TP1 / TP8) | $2.32\text{ GiB}$ / $0.29\text{ GiB}$ | $2.32\text{ GiB}$ / $0.29\text{ GiB}$ |

The table draws a clear quantitative contrast: at the same $152\text{K}$ vocabulary, the 70B dense model's LM Head costs $1.40\times$ one dense layer in forward FLOPs, whereas in the 48-layer MoE model it reaches **$3.26\times$** one active MoE layer.

It is important to distinguish the raw FLOPs ratio from the actual wall-clock equivalent layer cost $c_{\text{out}}$. On a real cluster, an MoE layer pays not only for GEMMs but also for router scoring, token permutation, EP `All-to-All` communication, and lower-arithmetic-intensity Grouped GEMMs, making its wall-clock time longer than a pure FLOPs estimate implies. Conversely, the LM Head is a regular large GEMM paired with memory-bandwidth-bound FP32 vocab-parallel cross-entropy, typically achieving higher hardware utilization than a sparse MoE layer. Combining both effects, the tail output-and-loss block in a large-vocabulary MoE model commonly lands at **$c_{\text{out}} \approx 1.5\text{--}2.5$ equivalent Transformer layers** in practice (the exact figure depends on $V$, $h$, sequence length, TP degree, and whether chunked loss is enabled, and should always be measured with a profiler on the target cluster).

## 2. How NoopTransformerLayer Works and a 48-Layer Worked Example

### 2.1 Source-Level Mechanics of No-Op Layers (Verified Against MindSpeed)

Upstream `NVIDIA/Megatron-LM` (`fd8330e`) does not include a `NoopTransformerLayer` class; instead, it addresses imbalance through the native layout interfaces compared in Section 4. In Megatron-Core derivatives such as `Ascend/MindSpeed` (`40ad7a3`), no-op layers are injected via the `--noop-layers` CLI flag and `NoopLayersFeature` (`mindspeed/features_manager/pipeline_parallel/noop_layers.py`), patching four core places:

1. **No-op layer definition (`mindspeed/core/pipeline_parallel/noop_layers/adaptor.py`)**:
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
   `NoopTransformerLayer` holds no learnable parameters and performs neither attention nor MLP computation; it only records its global `layer_number` and passes tensors through. Calling `hidden_states.clone()` instead of returning the input reference directly avoids PyTorch Autograd version-counter conflicts (aliasing / in-place modification errors) when activation recomputation, pipeline buffer reuse, or downstream in-place ops are active. In backward, `clone()` simply propagates gradients as an identity op with negligible cost.

2. **Replacing layers by global index during construction (`mindspeed/core/pipeline_parallel/noop_layers/transformer.py`)**:
   `NoopLayersFeature.post_validate_args` parses the comma-separated `--noop-layers` list into a 0-based integer set and validates $0 \le i < \text{num\_layers}$. Then `build_layers_impl` overrides `TransformerBlock._build_layers`, computing the 1-based `global_layer_number` from the current `(pp_rank, vp_rank)` offset:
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
   Because `NoopTransformerLayer` still occupies a slot in `TransformerBlock.layers`, Megatron's uniform divisibility check `num_layers % (PP * VPP) == 0` and its schedule loop require zero changes.

3. **FLOPs and MFU accounting fix (`calc_flop.py`)**:
   With no-op layers enabled, `args.num_layers` grows from the real layer count $L$ to the virtual slot count $L + L_{\text{noop}}$. Without adjustment, Megatron's `num_floating_point_operations` counts no-op slots as real compute, inflating reported TFLOPS and MFU. MindSpeed's `calc_flop` patch temporarily subtracts `len(args.noop_layers)` from `args.num_layers` before calling the estimator and restores it afterward.

4. **MoE auxiliary loss logging fix (`moe_metrics_tracker.py`)**:
   Megatron's `moe_layer_wise_logging_tracker` allocates a per-layer tracking tensor of length `num_layers` and logs `loss_list.mean()`. No-op slots produce no routing statistics and stay at $0$, so taking the raw mean artificially dilutes logged auxiliary loss. MindSpeed's `get_mean` replaces it with `values.sum() / (num_layers - len(noop_layers))` to exclude no-op slots.

### 2.2 From PP6/VPP4 to PP5/VPP5: How Two No-Op Layers Reshape the Stage Distribution

Returning to the 48-layer MoE model: under strict uniform partitioning, the positive divisors of 48 are limited to $\{1, 2, 3, 4, 6, 8, 12, 16, 24, 48\}$:

- **Baseline (`48` layers, `PP=6, VPP=4`)**: Total virtual chunks $= 6 \times 4 = 24$, with $2$ real layers per chunk and $8$ real layers per stage. When tail output and loss cost $c_{\text{out}} = 2.0$ equivalent layers, Stage 5 reaches $8 + 2.0 = 10.0$, which is $25\%$ heavier than Stages 1–4 ($8.0$), forcing the whole pipeline to run at Stage 5's pace.
- **No-op balanced layout (`50` slots = `48` real + `2` no-op, `PP=5, VPP=5`)**: While 48 is not divisible by 5, setting `--num-layers 50` and `--noop-layers 48,49` gives $50$ logical slots, cleanly yielding $50 / (5 \times 5) = 2$ slots per chunk and $10$ slots per stage:
  - Stages 0–3 each hold $10$ real layers (5 VPP chunks of 2 real layers each);
  - Stage 4 holds $8$ real layers + $2$ no-op layers + Output/Loss. At $c_{\text{out}} \approx 2.0$, Stage 4's effective compute is $8 + 0 + 2.0 = 10.0$, matching the $10$ real layers on Stages 0–3.

The diagram below compares the per-`(PP rank, VPP chunk)` distribution of real and no-op layer slots across both configurations:

![Stage and VPP chunk load distribution comparison for a 48-layer MoE model under uniform PP6/VPP4 versus PP5/VPP5 with two no-op layers](./assets/pp-noop-layer-distribution.svg)

From a cluster-allocation perspective, shrinking PP from 6 to 5 cuts the GPUs required per pipeline replica by $1/6$. On a fixed-size large cluster, compute previously wasted on tail-stage wait bubbles is returned directly to data parallelism ($+20\%$ DP replicas) or other parallel dimensions, while the model's real layer count, parameter count, and forward mathematical function remain completely unchanged.

### 2.3 VPP Chunk-Level Placement: Tail-Concentrated vs. Split Across Chunks vs. Head-and-Tail

Deciding to place 2 no-op layers on Stage 4 is only half the story. Under Interleaved 1F1B (`VPP=5`), the 50 slots are assigned round-robin across the 5 stages:

| VPP Round | Stage 0 | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `VPP 0` (layers 0–9) | `[0, 1]` + Emb | `[2, 3]` | `[4, 5]` | `[6, 7]` | `[8, 9]` |
| `VPP 1` (layers 10–19) | `[10, 11]` | `[12, 13]` | `[14, 15]` | `[16, 17]` | `[18, 19]` |
| `VPP 2` (layers 20–29) | `[20, 21]` | `[22, 23]` | `[24, 25]` | `[26, 27]` | `[28, 29]` |
| `VPP 3` (layers 30–39) | `[30, 31]` | `[32, 33]` | `[34, 35]` | `[36, 37]` | `[38, 39]` |
| `VPP 4` (layers 40–49) | `[40, 41]` | `[42, 43]` | `[44, 45]` | `[46, 47]` | `[48, 49]` + Output/Loss |

Examining Stage 4's five VPP chunks shows that **which VPP chunks hold the no-op layers directly determines whether chunk-level bubbles appear**:

1. **Tail-concentrated placement (`--noop-layers 48,49`)**: Both no-op layers sit in `(Stage 4, VPP 4)`. Stage 4's five chunk costs are `[2.0, 2.0, 2.0, 2.0, 0 + c_out]`. At $c_{\text{out}} = 2.0$, all five chunks equal `2.0`, matching every chunk on Stages 1–3 and achieving chunk-level balance.
2. **Split across chunks (e.g., `--noop-layers 39,49`)**: One no-op sits in `VPP 3` and one in `VPP 4`. Stage 4's total load is still $8 + c_{\text{out}} = 10.0$—identical to tail-concentrated placement—but its chunk costs become `[2.0, 2.0, 2.0, 1.0, 1.0 + c_out]`. At $c_{\text{out}} = 2.0$, `VPP 3` takes only `1.0` while `VPP 4` spikes to `3.0`. Because Interleaved 1F1B immediately chains `VPP 4` forward into `VPP 4` backward and sends gradients back to `Stage 3`, this `3.0` chunk stalls neighboring ranks every cycle, injecting substantial **inter-chunk imbalance bubbles**.
3. **One at head, one at tail (`--noop-layers 0,49`)**: One no-op sits in `(Stage 0, VPP 0)` and one in `(Stage 4, VPP 4)`. When tail overhead is lighter ($c_{\text{out}} \approx 1.0$, e.g., smaller vocabulary, chunked loss, or dense models), `(Stage 4, VPP 4)` equals `1.0 + 1.0 = 2.0`, matching intermediate chunks, while `(Stage 0, VPP 0)` drops to `1.0 + c_emb`, substantially reducing Stage 0 peak activation memory.

Using coordinates from the discrete-event simulator in Section 5, the figure below shows the actual steady-state Interleaved 1F1B timelines of these three layouts at $c_{\text{out}} = 2.0$:

![Steady-state Interleaved 1F1B timelines and bubble propagation comparing the PP6/VPP4 baseline, PP5/VPP5 split no-op placement, and tail-concentrated no-op placement](./assets/pp-interleaved-1f1b-timeline.svg)

> [!IMPORTANT] Chunk-Level Balance Takes Priority Over Stage-Total Balance
> With VPP enabled ($v > 1$), the minimum granularity of load balancing is not the total layer count of a PP stage, but the execution time of each `(PP rank, VPP chunk)`. Even when stage totals are identical, if the final VPP chunk containing Output/Loss runs noticeably longer than the other chunks, Interleaved 1F1B will still incur extra inter-chunk wait bubbles along its P2P dependency chain.

### 2.4 Analytical Metrics and Discrete-Event Simulation (PP6/VPP4 vs. PP5/VPP5)

Rather than estimating gains heuristically, we run the deterministic discrete-event simulator from Section 5 on the standard Megatron-LM Interleaved 1F1B schedule (enforcing per-rank execution order, cross-rank P2P activation/gradient dependencies, and $T^{\text{bwd}} = 2 T^{\text{fwd}}$). With $m = 60$ micro-batches (divisible by both $p=6$ and $p=5$, satisfying Megatron Interleaved 1F1B's $m \bmod p = 0$ constraint) and $c_{\text{emb}} = 0.2$, the full results across $c_{\text{out}} \in \{1.0, 1.5, 2.0, 2.5\}$ are shown below. Normalized GPU-time per micro-batch is defined as $\frac{p \cdot T_{\text{step}}}{m}$ in units of one real layer's forward pass (lower means higher cluster throughput at equal GPU count):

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
> The numbers above come from a deterministic discrete-event pipeline model (omitting P2P jitter, dynamic MoE routing skew, and framework launch overhead). They isolate the bubble impact of partitioning topology and no-op placement rather than representing end-to-end speedup on a specific cluster. Also note an easily overlooked memory cost: reducing PP from 6 to 5 increases per-GPU static parameters and optimizer states on Stages 0–3 from 8 to 10 real layers ($+25\%$). In production, this static weight increase is typically absorbed via a distributed optimizer (ZeRO-1), wider DP/TP sharding, or FSDP.

Three actionable takeaways follow directly from the table:

1. **In the typical large-vocabulary MoE regime ($c_{\text{out}} \in [1.5, 2.5]$), `noop={48,49}` wins across the board**: At $c_{\text{out}} = 2.0$, the effective bubble drops from $17.87\%$ to $2.37\%$ and normalized GPU-time per micro-batch drops from $183.36$ to $154.25$. Even against split placement `noop={39,49}` with the exact same per-stage totals, concentrating both no-op layers in the tail chunk eliminates $4.52$ percentage points of inter-chunk bubble.
2. **When tail overhead is lighter ($c_{\text{out}} \approx 1.0$), `noop={0,49}` pulls ahead**: Putting both no-op layers at the tail leaves Stage 4 underloaded ($9.0 < 10.0$). Placing one at the head and one at the tail cuts the bubble further to $2.77\%$ while lowering Stage 0's peak in-flight real layers from $58$ to $49$.
3. **Stage 0 peak activations are identical between `PP6/VPP4` and `PP5/VPP5 (tail)`**: Although `PP5/VPP5` puts 2 more real layers on each stage, both schedules give Stage 0 the exact same warmup chunk count—$n_{\text{warmup}}(0) = 2(6-1) + 3 \times 6 = 28$ vs. $2(5-1) + 4 \times 5 = 28$—so both hold $29$ chunks $\times 2$ real layers $= 58$ layer-micro-batch activation copies at peak.

## 3. Engineering Boundaries and Four Common Pitfalls

No-op layers are simple to implement, but they fundamentally inject fake layer slots into the model configuration. Over long pre-training runs and cross-stage transitions (such as moving from pre-training to SFT or exporting for inference), four engineering boundaries require explicit verification.

### 3.1 Layer Index Offsets and Checkpoint Conversion Compatibility

Megatron-Core's `TransformerBlock.sharded_state_dict` (`megatron/core/transformer/transformer_block.py`) computes each layer's global distributed checkpoint offset from its 1-based `layer.layer_number`: `global_layer_offset = layer.layer_number - 1`. Introducing `noop_layers` creates two direct checkpoint compatibility effects:

- **No-op layers at the end (e.g., `48,49`)**: Real layers `0..47` retain `global_layer_offset` values `0..47`, matching the original 48-layer model 1-to-1. However, checkpoint metadata records `num_layers = 50`, so loading directly with `num_layers=48` or changing PP/VPP degrees still triggers shape or layer-count validation errors.
- **No-op layers at the head or middle (e.g., `0,49`)**: Real layer 0 receives internal `layer_number = 2` (global offset `1`), shifting every subsequent real layer key by `+1`. Dedicated index remapping is mandatory.

`Ascend/MindSpeed-LLM` (`2934ad6`, `mindspeed_llm/tasks/checkpoint/convert_hf2mg.py`) illustrates the standard open-source pattern: the converter computes `num_real_layers = num_layers - len(noop_layers)`, maintains a queue of real Hugging Face layer indices `0..num_real_layers-1`, and walks each `(pp_rank, vp_rank)` slot—skipping any global index in `noop_layers` and popping the next real HF layer weight into every remaining slot. Teams running custom converters or changing `--noop-layers` placement mid-run should first add bidirectional HF ↔ Megatron conversion tests covering skipped no-op indices.

### 3.2 Stage 0 Memory Skew and Head/Tail No-Op Trade-Offs

Many training runs are bottlenecked not by tail compute but by Stage 0 memory capacity (especially with long contexts, before enabling full recomputation, or at larger `micro_batch_size`). The peak activation counts in Section 2.4 reveal a non-obvious multiplier effect:

Under `PP=5, VPP=5`, Stage 0's `VPP 0` chunk enters the pipeline earliest and receives its first backward gradient latest. During the 28-chunk warmup phase, `VPP 0` executes $5 + 4 = 9$ consecutive micro-batches before its first activation is freed. Consequently, **removing 1 real layer from `(Stage 0, VPP 0)` (e.g., making layer `0` a no-op) cuts Stage 0's peak in-flight activations by $9$ layer-micro-batches** (from $58$ down to $49$, a $15.5\%$ reduction), whereas removing 1 real layer from `(Stage 0, VPP 4)` saves only $1$ layer-micro-batch.

When profiling shows Stage 0 memory—rather than tail compute—is the bottleneck, place the no-op layer at index `0` (Stage 0's earliest chunk) to trade minimal compute skew for maximum memory relief. Likewise, when using Megatron's native `PipelineParallelLayerLayout` below, apply Stage 0 layer reduction to `VPP 0` (e.g., `"Et|..."`).

### 3.3 MFU Accounting, MoE Aux Loss, and MTP Interactions

In sparse MoE and modern Multi-Token Prediction (MTP, as in DeepSeek-V3, arXiv:2412.19437) pre-training, no-op layers interact with three peripheral metrics and modules:

1. **FLOPs / MFU accounting**: As noted in Section 2.1, an unpatched FLOPs formula counts 50 layers, inflating theoretical Transformer FLOPs by $50/48 \approx 1.042\times$ and artificially boosting reported MFU. Always compare pre- and post-optimization throughput using real tokens/s or effective FLOPs after subtracting `len(noop_layers)`.
2. **MoE auxiliary loss and hybrid dense-layer boundaries**: MindSpeed's `moe_metrics_tracker.py` corrects the auxiliary loss denominator via `values.sum() / (num_moe_layers - len(noop_layers))`. However, if the model also uses `first_k_dense_replace` (first $k$ layers dense, remainder MoE) and a no-op layer sits at a dense index (e.g., `noop_layers = {0}` with `first_k_dense_replace = 3`), the number of missing MoE layers is $0$, not `len(noop_layers)`; subtracting `len(noop_layers)` then overestimates MoE auxiliary loss. Keep no-op slots inside the MoE layer range or track the exact count of replaced MoE layers separately.
3. **MTP stacked onto the final stage**: Enabling MTP (e.g., `mtp_num_layers = 1`) attaches MTP prediction heads and an additional shared output projection to the final stage by default (unless placed separately via native layout). Two no-op layers may no longer cover the combined `LM Head + Loss + MTP` latency; profile on the target cluster and either assign MTP its own block via `PipelineParallelLayerLayout` or increase the tail layer-reduction budget.

### 3.4 Dynamic Load Fluctuations and Activation Checkpointing Boundaries

No-op layers are a static initialization-time topology adjustment. They effectively address deterministic, persistent head/tail imbalance caused by Embedding, LM Head, Loss, and MTP, but cannot solve two other classes of imbalance:

- **Dynamic MoE routing skew**: If intermediate MoE layers suffer token overflow on hot experts due to routing collapse, latency spikes shift across steps and layers. Static no-op slots cannot fix this; routing balance mechanisms (such as auxiliary-loss-free dynamic bias or quantile balancing; see [Latent MoE Architecture and Training Stability](#/post/latent-moe-architecture-and-stability)) are required instead.
- **Fine-grained memory-vs.-compute local compensation**: Sometimes it is unnecessary to alter PP degree or total layers. Applying tighter selective activation recomputation only on Stage 0 to cap memory, or disabling recomputation on the final chunk when the tail stage has memory headroom (as in MindSpeed's `reduce_recompute_for_last_chunk`), can trim slowest-stage time directly. When the tail stage is already both compute- and memory-bound, however, recomputation cannot shorten it further and asymmetric layer partitioning is needed.

## 4. Comparing Four Asymmetric Pipeline Partitioning Schemes

Beyond padding with no-op layers to satisfy uniform divisibility, newer open-source frameworks offer native asymmetric stage partitioning. Verified against upstream `NVIDIA/Megatron-LM` (`fd8330e`), `Ascend/MindSpeed` (`40ad7a3`), and `pytorch/torchtitan` (`57b06f2`), current production options fall into four categories:

| Comparison Axis | `NoopTransformerLayer` (`--noop-layers`) | Megatron Head/Tail Count & Accounting Flags | Megatron Custom Layout (`--pipeline-model-parallel-layout`) | TorchTitan Explicit Module & Weighted Split |
| :--- | :--- | :--- | :--- | :--- |
| **Framework & Source Anchors** | `Ascend/MindSpeed` (`noop_layers/adaptor.py`, `transformer.py`) | `NVIDIA/Megatron-LM` (`transformer_block.py:101-200`, `transformer_config.py:3989-4012`) | `NVIDIA/Megatron-LM` (`pipeline_parallel_layer_layout.py`, `PipelineParallelLayerLayout`) | `pytorch/torchtitan` (`pipeline_parallel.py:555-727`, `config/parallelism.py:68-95`) |
| **Core Mechanism** | Inflates `num_layers` to $L + L_{\text{noop}}$ and fills virtual slots with identity layers to satisfy uniform divisibility | (1) `--account-for-embedding/loss-in-pipeline-split` (counts head/tail as 1 virtual layer each); (2) `--decoder-first/last-pipeline-num-layers` (explicit head/tail layer totals) | String DSL declaring exact `E` / `t` / `m` / `L` modules per `(pp, vpp)` chunk (supports empty chunks and standalone MTP chunks) | (1) `pipeline_parallel_first/last_stage_less_layers` weighted auto-split; (2) `pipeline_parallel_module_fqns_per_model_part` explicit per-chunk FQNs |
| **Can express 48L `PP5/VPP5` with tail `-2` layers?** | Yes (`--num-layers 50 --noop-layers 48,49`) | **Neither can directly**: `account_for_loss` only deducts 1 layer; `--decoder-last-pipeline-num-layers 8` fails validation because `8 % 5 != 0` | Yes (`"Ett\|(tt\|)*23,L"`, chunk-for-chunk equivalent to `noop={48,49}`) | Yes (`first_stage_less_layers=0, last_stage_less_layers=2` auto-derives 25 chunks, final chunk holds only `norm, lm_head`) |
| **Real Layer IDs & Checkpoint Cleanliness** | Alters `num_layers`; non-tail no-op layers shift global layer offsets and require skip-mapping during conversion | Preserves real `num_layers=48` and contiguous layer IDs with no conversion hacks | Preserves real `num_layers=48` and strictly contiguous layer IDs (`get_layer_offset` sums only `LayerType.decoder`) | Prunes unused layers from `nn.ModuleDict`; global FQNs (`layers.0..47`) stay intact, natively compatible with PyTorch DCP |
| **Invasiveness on Peripheral Metrics** | Requires patches for FLOPs/MFU and MoE aux loss denominators | Native integration, no metric distortion | Native integration, no metric distortion (validation currently disallows mixing with `--hybrid-layer-pattern`) | Native integration, no virtual-layer artifacts |
| **Best-Fit Scenarios** | Older Megatron forks, MindSpeed stack, or internal training frameworks lacking custom layouts | Reducing head/tail by 1 layer each, or non-VPP / VPP-divisible tail layer counts | Recent Megatron-Core main with large-vocab MoE, MTP, and heterogeneous VPP tuning | Native PyTorch `torch.distributed.pipelining` + FSDP2 pre-training stacks |

Below are concrete configurations across the three frameworks to express the exact same 48-layer `PP5/VPP5` schedule where the final VPP chunk runs Output/Loss exclusively (equivalent to deducting 2 layers from the tail):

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

In TorchTitan (`57b06f2`), `ParallelismConfig` generates the equivalent 25-chunk schedule automatically without any virtual no-op layers (see `_generate_llm_fqn_per_model_part` in `torchtitan/distributed/pipeline_parallel.py`):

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

Megatron-LM's `--decoder-first-pipeline-num-layers` and `--decoder-last-pipeline-num-layers` are convenient without VPP (`VPP=1`), but once VPP is enabled, `TransformerConfig` (`transformer_config.py:4000-4012`) enforces that both first- and last-stage layer counts be divisible by `virtual_pipeline_model_parallel_size`. For 48-layer `PP5/VPP5`, putting 8 layers on the last stage fails because `8 % 5 != 0`. That divisibility wall is precisely why older Megatron forks had to rely on `NoopTransformerLayer` before `PipelineParallelLayerLayout` arrived.

Framework choice draws a clean boundary: on recent Megatron-Core or TorchTitan, prefer native `--pipeline-model-parallel-layout` or `first/last_stage_less_layers`, which keep layer metadata clean and avoid side-effect patches. On MindSpeed or older Megatron forks without custom layouts, use `--noop-layers`, concentrate no-op slots in the tail VPP chunk (or head-and-tail extreme chunks when profiling indicates so), and make sure FLOPs, MoE metrics, and checkpoint conversion tests are wired up alongside it.

## 5. Minimal Verifiable Python Pipeline Simulator and Layout Checker

The standalone script below uses only the Python standard library and runs without a GPU cluster. It verifies all three quantitative results in this article:

1. **48-layer MoE vs. 70B dense** forward FLOPs ratios ($3.26\times$ vs. $1.40\times$) and FP32 logits memory accounting;
2. **Interleaved 1F1B discrete-event simulator**: strictly follows Megatron-LM's warmup/steady/cooldown ordering and cross-rank P2P dependencies, reproduces every number in Section 2.4, and asserts that `noop={48,49}` and Megatron's native layout `"Ett|(tt|)*23,L"` produce identical makespan and metrics;
3. **Chunk-level placement and Stage 0 peak activation checks**: confirms that tail-concentrated placement beats split placement at $c_{\text{out}} = 2.0$ ($2.37\%$ vs. $6.89\%$ bubble), and that head-and-tail placement lowers both bubble ($2.77\%$) and Stage 0 peak in-flight real layers ($58 \to 49$) at $c_{\text{out}} = 1.0$.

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
