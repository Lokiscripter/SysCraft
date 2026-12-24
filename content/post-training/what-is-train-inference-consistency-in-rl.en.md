---
title: "What Are We Talking About in RL Train-Inference Consistency: Operators, Sampling Space, and Async Staleness Budget"
subtitle: "Breaking down input tokenization, operator-level consistency, sampling-space alignment, and async policy staleness through the total log-ratio budget"
keywords: ["Train-Infer Consistency", "Batch Invariance", "Async RL", "Off-Policy", "MoE"]
summary: "In LLM reinforcement learning, train-inference consistency spans floating-point reductions and operator parity as well as token-ID fidelity, truncated sampling support, and async policy staleness. This article breaks down mismatch sources, trade-offs, and controls across five system layers from the total off-policy ratio budget, with production selection guidance."
sourceUpdated: "2026-12-24"
---

In LLM reinforcement learning (RL), engineers from different parts of the stack focus on different layers when discussing train-inference consistency:

- **Kernel & compute perspective**: IEEE-754 floating-point non-associativity, GEMM / Attention / RMSNorm tiling and reduction order, Batch Invariance, cross-device collective reduction trees, and numerical or mathematical equivalence between training and inference operators.
- **Inference & serving engine perspective**: High-throughput rollout optimizations—continuous batching, paged KV cache, prefix caching, low-bit quantized decoding, and weight-absorbed attention paths—and how to preserve serving throughput while bounding the numerical divergence they introduce relative to the training forward pass.
- **Algorithm & RL optimization perspective**: Off-policy distribution mismatch between the rollout behavior policy and the training policy, including discrete MoE routing flips, action-support mismatch between truncated sampling (`top-p` / `top-k`) and full-vocabulary policy evaluation, and importance-ratio variance and KL stability.
- **RL systems & framework perspective**: End-to-end token-ID fidelity (TITO), cross-engine weight synchronization, and trading tighter same-weight system alignment for wider async **Policy Staleness** headroom.

These concerns sit at different layers and do not substitute for one another. Eliminating dynamic-batching jitter inside a single inference engine does not bridge operator or sampling-truncation gaps between inference and training; achieving bitwise agreement at identical weights does not eliminate policy staleness introduced by async scheduling and multi-step reuse.

This article first decomposes the total log importance ratio into same-weight system mismatch and cross-step policy staleness to show how lowering same-weight drift expands the safe async window. It then covers mismatch sources and engineering boundaries across five layers—input tokenization, operator-level consistency, sampling space, off-policy algorithms, and async scheduling—drawing on production frameworks and papers to illustrate concrete trade-offs.

---

## 1. What Train-Inference Consistency Aims to Achieve: Reducing System Drift to Expand Policy Staleness Headroom

### 1.1 Separating Same-Weight System Alignment from Cross-Step Policy Staleness

Policy probability divergence during RL training comes from two distinct sources of error:

- **Same-weight system drift ($\Delta_{\mathrm{sys}}$)**: Inference and training load the exact same checkpoint $\theta_k$, yet compute different per-token `log_prob` values on the same trajectory. Sources include tokenization round-trip drift, kernel and collective reduction differences, MoE discrete routing flips, and `top-p` / `top-k` action-support truncation.
- **Cross-step policy staleness ($\Delta_{\mathrm{stale}}$)**: Training consumes samples across multiple mini-batch epochs or an async queue while weights advance to $\theta_{k+\tau}$ ($\tau > 0$). Even when both engines match bit-for-bit at identical weights, the updated policy still diverges from the behavior policy.

A common modeling error is treating **Batch Invariance** as its own standalone level of RL train-inference consistency. Single-run determinism (reproducibility under fixed inputs and shapes) and Batch Invariance (invariance under changing batch size, Chunked Prefill splits, and prefix-cache hits) are single-engine properties that stabilize inference outputs; they do not involve the training engine (see Section 1 of [Operator Determinism and Batch-Invariant Kernels](/post/operator-determinism-and-batch-invariance-kernels) for single-operator accuracy and the nine batch-invariance failure causes).

For RL train-inference alignment, a cleaner model groups Batch Invariance, train-inference bitwise operator alignment (MatMul, Attention, and collectives), and MoE routing replay under **Operator-Level Consistency**. Inference first becomes invariant to dynamic batching, and then matches the training engine on GEMM, attention, collective reduction trees, and numeric precision so that same-weight forward passes can agree bit-for-bit.

### 1.2 The Off-Policy Budget Equation: Same-Weight Drift Directly Shrinks the Safe Async Window

Suppose the inference engine samples action $a_t$ under checkpoint $\theta_k$, and the trainer computes policy gradients under $\theta_{k+\tau}$. Inserting the training engine's forward distribution $\pi_{\theta_k}^{\mathrm{train}}$ at the same checkpoint $\theta_k$ splits the total log importance ratio into two additive terms:

$$
\log \frac{\pi_{\theta_{k+\tau}}^{\mathrm{train}}(a_t \mid s_t)}{\pi_{\theta_k}^{\mathrm{infer}}(a_t \mid s_t)}
\;=\;
\underbrace{\log \frac{\pi_{\theta_k}^{\mathrm{train}}(a_t \mid s_t)}{\pi_{\theta_k}^{\mathrm{infer}}(a_t \mid s_t)}}_{\Delta_{\mathrm{sys}}:\;\text{input / operator / routing / sampling-space mismatch}}
\;+\;
\underbrace{\log \frac{\pi_{\theta_{k+\tau}}^{\mathrm{train}}(a_t \mid s_t)}{\pi_{\theta_k}^{\mathrm{train}}(a_t \mid s_t)}}_{\Delta_{\mathrm{stale}}(\tau):\;\text{async RL and multi-step policy staleness}}
$$

In ratio space, let $\rho_t^{\mathrm{sys}} = \exp(\Delta_{\mathrm{sys}})$ and $\rho_t^{\mathrm{stale}}(\tau) = \exp(\Delta_{\mathrm{stale}}(\tau))$, giving $\rho_t^{\mathrm{total}} = \rho_t^{\mathrm{sys}} \cdot \rho_t^{\mathrm{stale}}(\tau)$.

![Total log importance ratio decomposition and finite trust-region budget comparison: lowering same-weight system drift expands the safe async policy staleness window](./assets/rl-ti-consistency-budget-decomposition.svg)

These two terms play opposite roles in the throughput-stability trade-off (see the diagram in Section 1.2):

- **$\Delta_{\mathrm{sys}}$ adds variance without adding concurrency**. Aside from deliberate decode speedups such as low-precision quantization or MLA weight absorption, retokenization drift, reduction-order jitter, MoE boundary flips, and unmasked `top-p` consume trust-region budget without shortening long-tail rollout wait times.
- **$\Delta_{\mathrm{stale}}(\tau)$ trades bounded policy drift for cluster throughput**. Raising the staleness cap $\tau_{\max}$ from $0$ to $1\text{–}4$ steps, allowing long trajectories to span multiple checkpoints via Partial Rollout, or increasing mini-batch reuse directly cuts straggler GPU idle time.

Any RL trainer has a finite stability ceiling. Production runs typically track three online signals: token-level second moment $\chi^2_{\mathrm{tok}} = \mathbb{E}[(\rho_t^{\mathrm{total}})^2] - 1$ (usually kept below $1$), Schulman $k_3$ KL estimate $\widehat{D}_{\mathrm{KL}}^{(k_3)} = \mathbb{E}[\rho_t - \log \rho_t - 1]$, and effective token retention rate $\rho_{\mathrm{keep}}$ after masking or rejection (`arXiv:2605.12070` and `verl` typically target $\rho_{\mathrm{keep}} \ge 0.9$).

Because $\rho_t^{\mathrm{sys}}$ and $\rho_t^{\mathrm{stale}}(\tau)$ multiply, if $\Delta_{\mathrm{sys}}$ already pushes $\chi^2_{\mathrm{tok}}$ to $0.5\text{–}0.8$ at $\tau = 0$, enabling $\tau = 1$ async scheduling or multi-span Partial Rollout quickly triggers variance spikes, high token drop rates, and gradient explosions. Bringing $\Delta_{\mathrm{sys}}$ near zero frees the same stability ceiling for larger $\tau$ and deeper async pipelines. That is the practical engineering reason RL systems invest in train-inference consistency.

### 1.3 Five-Layer System Boundaries and Related Syscrafts Articles

Across prompt encoding, rollout generation, logprob transport, and policy updates, train-inference discrepancy enters at five layers. The diagram below maps the five layers, and the table links to the corresponding deep-dive articles on Syscrafts.

![Five-layer RL train-inference consistency stack: lower three layers reduce same-weight system drift at the source, while upper two layers manage policy staleness and residual error](./assets/rl-ti-consistency-five-layer-map.svg)

| System Layer | Discrepancy Sources | Primary Controls | Related Syscrafts Articles |
| :--- | :--- | :--- | :--- |
| **L1 · Input & Tokenization** | Detokenize-retokenize drift, chat-template mismatch, multi-turn tool-string mutation | Online TITO (Token-In-Token-Out) prefix forest, template unit tests | [Harbor and the Agentic RL Ecosystem](/post/harbor-agentic-rl-harness-ecosystem), [Agentic RL Trajectory Compaction and Branching](/post/agentic-rl-trajectory-compaction-branching) |
| **L2 · Operator-Level Consistency** | Dynamic-batching reduction drift, train-infer MatMul/Attention/collective & dtype gaps, discrete MoE routing flips | Batch Invariance, train-infer bitwise operator alignment (GEMM / attention path / collective reduction tree / FP32 `log_softmax`), MoE R2/R3 routing replay | [Operator Determinism and Batch-Invariant Kernels](/post/operator-determinism-and-batch-invariance-kernels), [MoE RL Routing Replay R2/R3](/post/moe-rl-routing-replay-r2-r3), [DeepSeek MLA Weight Absorption](/post/deepseek-mla-kv-compression-weight-absorption), [TorchTitan FP8/MXFP8/NVFP4 Low-Precision Training](/post/torchtitan-low-precision-fp8-mxfp8-nvfp4) |
| **L3 · Sampling Space** | `top-p` / `top-k` truncation causing action-support mismatch between rollout and trainer | Sampling mask replay (Keep Sampling Mask), bounded support replay | [Score Centering and Truncated Support Alignment](/post/score-centering-off-policy-rl-gradient) |
| **L4 · Off-Policy Algorithms** | Variance escalation, Mean-Score Drift, and optimizer amplification of residual drift and staleness | TIS/MIS/Geo-RS, IcePop/KPop, SIS, Score Centering, GSPO/CISPO/SAPO/DPPO, LR decay | [GRPO Algorithm Mechanics](/post/grpo-algorithm-mechanics), [Importance Ratio and GRPO Variants Consistency](/post/rl-importance-ratio-grpo-variants-consistency), [Selective Importance Sampling (SIS)](/post/selective-importance-sampling-off-policy-rl), [Score Centering](/post/score-centering-off-policy-rl-gradient) |
| **L5 · Async Scheduling & Debugging** | Multi-version Partial Rollout stale-anchor errors, high-staleness queues, and first-divergence localization | Watermark backpressure, Bypass Mode / Revised PPO-EWMA, rollout stubbing and operator bisection | [Async RL Architecture Evolution](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles), [MiniMax-M4 and Forge V2.0](/post/minimax-m4-rl-mopd-forge), [Large-Scale RL Precision Debugging Methodology](/post/rl-training-precision-debugging-methodology) |

---

## 2. Operator-Level Consistency: Batch Invariance, Train-Inference Bitwise Alignment, and Routing Replay

Compute-layer consistency has three parts: within-engine Batch Invariance on the inference side, train-inference bitwise alignment across MatMul, Attention, and collective communication kernels, and operator/routing replay for discrete branches (see the diagram in Section 2.2). Each part addresses a different error source.

### 2.1 Scope of Batch Invariance and Train-Inference Bitwise Operator Alignment

**Part 1 is Batch Invariance**. IEEE-754 floating-point addition is non-associative ($(a \oplus b) \oplus c \neq a \oplus (b \oplus c)$). High-throughput serving engines dynamically switch kernel tiling and reduction strategies as batch size $B$, Chunked Prefill splits, and prefix-cache (APC / RadixAttention) hit lengths vary. Identical token prefixes therefore accumulate under different parenthesizations, and half-precision ULP rounding differences across dozens of residual layers shift per-token `log_prob` values—and can even flip greedy `argmax` outputs (analyzed in detail by Thinking Machines Lab in September 2025).

Eliminating within-engine reduction jitter caused by dynamic shapes and memory layouts requires fixing reduction order across three core operator classes (implemented, for example, in vLLM `VLLM_BATCH_INVARIANT=1`, SGLang `--enable-deterministic-inference`, and DeepSeek-V4 `arXiv:2606.19348` §3.3; see Sections 2–4 of [Operator Determinism and Batch-Invariant Kernels](/post/operator-determinism-and-batch-invariance-kernels) for kernel details and all nine failure triggers):

- **RMSNorm**: Use data-parallel 1-CTA-per-row reduction and disable Split-Reduction at small batch sizes.
- **GEMM**: Move from disabling Split-K to fixed-segment reduction $S$ determined solely by static weight shapes $(N, K)$ (for example, vLLM PR `#75082` and SGLang Segmented MatMul), or use custom kernels that avoid dynamic Split-K on the main path (such as DeepGEMM).
- **Attention**: Replace batch-dependent Split-KV counts with Fixed Split-Size tiling; write new KV entries before tiling by absolute position under prefix caching; avoid Sliding-Window Attention (SWA) + APC block-union extra `-inf` scans, tail-tile template switches (such as `511` vs `512`), and reversed PagedAttention physical-page merges.

**Part 2 is train-inference bitwise operator alignment**. Batch Invariance stabilizes the inference engine under varying request loads, without touching the training engine. Matching training and inference bit-for-bit at identical weights requires aligning four operator and precision boundaries across both sides:

1. **MatMul / GEMM and low-precision formats**: Training typically runs cuBLAS BF16 GEMM, whereas inference often runs CUTLASS / DeepGEMM or FP8 / MXFP8 / NVFP4 quantized decode (see [TorchTitan and TorchAO Low-Precision Training](/post/torchtitan-low-precision-fp8-mxfp8-nvfp4) for scaling-block differences). Whenever tiling order, micro-scaling granularity ($1 \times 32$ E8M0 vs $1 \times 128$ FP32 scale), or rounding mode differs, Step-0 $\Delta_{\mathrm{sys}}$ is nonzero.
2. **Attention math formulation**: Training and inference frequently execute algebraically equivalent attention formulas through different fused kernels or execution paths (such as different tiling variants, or switching between absorbed and unabsorbed projections). DeepSeek MLA is a concrete example (see Section 3 of [DeepSeek MLA Inference Mechanics](/post/deepseek-mla-kv-compression-weight-absorption)). Training and cold prefill run unabsorbed multi-head MHA (per-head inner dimension $192$), while decode and cache-hit serving run weight-absorbed MQA (absorbing $\mathbf{W}_i^{UK}$ into queries and deferring $\mathbf{W}_i^{UV}$ to the output, inner dimension $576$). Both formulas are algebraically identical over real numbers, yet execute different multiplication and summation orders in BF16; inference-side Batch Invariance cannot eliminate this gap.
3. **Collective reduction trees (TP / EP / CP)**: Inference pools often run `TP = 4` or `TP = 8` for low latency, while training runs FSDP `TP = 1` or a different CP layout. Row-parallel linear layers follow different intra-GPU and cross-GPU All-Reduce trees at `TP = 1` vs `TP = 4`. Unless both sides unify reduction trees—such as **TBIK** (`arXiv:2511.17826`, ICML 2026, unifying intra- and cross-GPU sums into a fixed leaf-block balanced binary tree, measuring `0.000000%` probability divergence between `TP = 1` and `TP = 4`)—or use identical parallelism, cross-TP mismatch persists.
4. **`log_softmax` precision**: The inference sampler, prompt `logprobs`, and trainer output head must compute `log_softmax(logits.float())` over contiguous FP32 logits with identical temperature scaling, avoiding BF16 softmax accumulation on either side.

### 2.2 Operator and Routing Replay: Same-Weight Bitwise vs Multi-Step Async Boundaries

**Part 3 is Operator and Routing Replay**. Unlike smooth continuous kernels, MoE Top-$k$ routing is a piecewise-discontinuous branch: a small perturbation in gate logits crossing the threshold switches entire expert MLPs.

![Three parts of operator-level consistency and the boundary between same-weight bitwise alignment and MoE routing replay under fast or multi-step async RL](./assets/rl-operator-bi-vs-replay-boundary.svg)

Deciding when to enable MoE routing replay (`R2` / `R3` / DeepSeek `Keep Routing`) depends on two regimes (matching Section 5.1 of [Operator Determinism and Batch-Invariant Kernels](/post/operator-determinism-and-batch-invariance-kernels) and Section 2 of [MoE RL Routing Replay R2/R3](/post/moe-rl-routing-replay-r2-r3); see the lower half of the Section 2.2 diagram):

- **Regime A · End-to-end same-weight bitwise alignment**: When training and inference align GEMM, Attention, collective reduction trees, numeric formats, and MoE router/expert kernels bit-for-bit, every layer's pre-gate activations and router logits are identical at Step-0, so Top-$k$ expert selections do not flip. **Under this condition, R3 can be omitted at Step-0**, saving `[T-1, L, K]` routing metadata capture, transport, trainer hooks, and engine-specific prefix-cache or preemption constraints.
- **Regime B · Non-bitwise / quantized rollout, or multi-step / async staleness**: Production clusters often keep default fast inference kernels, enable FP8/FP4 decode, or run asymmetric TP/EP layouts; training also performs multi-mini-batch epochs or async updates ($\theta_{k+\tau} \neq \theta_k$). Under any of these conditions, router logits shift near the Top-$k$ boundary, and early-layer expert switches cascade through residual connections into IS ratio spikes. **R3 (Rollout Routing Replay / DeepSeek-V3.2 Keep Routing)** locks the active expert subspace without rewriting inference kernels, storing 48–64 layers of MoE expert IDs in `uint8` at roughly `0.4%` of KV cache volume. **R2 (Vanilla Routing Replay)** freezes trainer-side expert drift across multi-step updates.

Two implementation facts matter in practice (source-verified in Sections 2.2–2.3 of [MoE RL Routing Replay R2/R3](/post/moe-rl-routing-replay-r2-r3)):
1. **R2 / R3 does not freeze router gradients**: Megatron-LM `RouterReplay` replaces only `torch.topk` with replayed indices and still executes `probs = scores.gather(1, top_indices)`. Because `scores` remains in the autograd graph, gate weights $W_{\mathrm{gate}}$ still receive gradients; only the MLP weights of unselected experts that the new policy wanted to switch to are blocked.
2. **High staleness creates a bias ceiling for R3**: When policy staleness is large and the new policy intends to route many tokens to different experts, replaying stale expert indices biases the gradient direction. Shortening weight-sync intervals or pairing with routing-drift filtering (such as RDC) mitigates this ceiling.

Three additional L1–L2 replay controls prevent common deterministic leaks:
- **Tokenization replay (TITO)**: In multi-turn agentic RL, decoding rollout tokens to text, concatenating tool output in an external harness, and retokenizing on the trainer causes prefix token ID shifts from JSON key ordering, whitespace merges, or special-token boundaries. Gateways maintain an **online TITO (Token-In-Token-Out) append-only prefix forest** (see [Harbor and the Agentic RL Ecosystem](/post/harbor-agentic-rl-harness-ecosystem) and [Agentic RL Trajectory Compaction and Branching](/post/agentic-rl-trajectory-compaction-branching)) so the trainer consumes exact rollout `token_ids` and `rollout_logprobs`.
- **Disable forward dropout**: Both rollout and training disable dropout during RL so random masks never diverge at identical weights.
- **Per-request RNG seeds and sort semantics**: Pin request-level `sampling_seed` for non-greedy regression checks, and match `torch.topk(..., sorted=...)` column ordering in MoE combine paths (such as `slime` matching SGLang's `sorted=False`).

---

## 3. Sampling-Space Consistency: Support Mismatch Under Top-p and Top-k Truncation

Even with zero-bit error across L1 token IDs and L2 forward operators, enabling `top_p < 1.0` or finite `top_k` sampling still introduces systematic discrepancy between rollout and training. This layer of mismatch comes from truncation altering the action support.

### 3.1 Truncation-Boundary Flips and Action-Support Mismatch

When inference applies nucleus (`top-p`), `top-k`, or `min-p` truncation, two distinct errors appear:

1. **Truncation-boundary flips**: Computing `top-p` requires sorting vocabulary probabilities and taking a cumulative sum (cumsum). Near tied probabilities or right on the cutoff threshold $p$, tie-breaking rules or BF16/FP32 softmax differences flip boundary tokens in or out of the surviving set.
2. **Structural action-support mismatch**: This mismatch holds even under exact double-precision arithmetic. Rollout samples from a truncated renormalized distribution $\pi_{\mathrm{rollout}}^{\mathrm{trunc}}$ supported on $\mathcal{S}_t = \{v \in \mathcal{V} : M_t(v) = 1\}$, assigning zero probability to clipped tail tokens $\mathcal{V} \setminus \mathcal{S}_t$. Standard trainers compute unmasked full-vocabulary softmax over $\mathcal{V}$:

$$
\operatorname{supp}\big(\pi_{\mathrm{rollout}}^{\mathrm{trunc}}(\cdot \mid s_t)\big) = \mathcal{S}_t \;\subsetneq\; \mathcal{V} = \operatorname{supp}\big(\pi_\theta(\cdot \mid s_t)\big)
$$

Mismatched action support produces three concrete failures (see the upper half of the Section 3.2 diagram):

- **Biased IS ratios and KL estimates**: Rollout `processed_logprobs` normalizes by $\sum_{v \in \mathcal{S}_t} e^{z_v / T}$, whereas the trainer normalizes by $\sum_{v \in \mathcal{V}} e^{z_v / T}$. Because the truncated partition function is smaller, trainer $\log \pi_\theta(y_t)$ is systematically lower than rollout `processed_logprobs`, biasing $\rho_t = \pi_\theta / \pi_{\mathrm{rollout}} < 1$ even at 0-bit logit agreement. Reporting unmasked `raw_logprobs` instead violates importance sampling because the logged probability no longer matches the true sampling distribution.
- **Probability mass leaking to clipped tail tokens under negative updates**: The softmax log-probability gradient is $\nabla_{\mathbf{z}_t} \log \pi_\theta(y_t) = \mathbf{e}_{y_t} - \mathbf{p}_\theta$. When a trajectory has negative advantage ($\hat{A}_t < 0$), pushing down the sampled token $y_t$ distributes positive gradient across all remaining vocabulary entries—including tens of thousands of low-probability tail tokens masked out by `top-p` during rollout. Over hundreds of steps, these unsampled tail tokens (foreign-script characters or rare gibberish tokens) gain probability mass and degrade language consistency.
- **Invalidated preconditions for downstream corrections**: Both Section 2.4 of [Selective Importance Sampling](/post/selective-importance-sampling-off-policy-rl) and Section 3.2 of [Score Centering](/post/score-centering-off-policy-rl-gradient) assume shared support between sampler and learner. When rollout truncates and the trainer does not apply the mask, both SIS local envelopes $\widehat{M}_t$ and Score Centering tail-mass calibrations skew.

### 3.2 Sampling Mask Replay: Keep Sampling Mask

The direct way to align truncated action support is to record the surviving candidate set at each rollout decoding step and renormalize the training forward pass over that exact mask. The **DeepSeek-V3.2** technical report (`arXiv:2512.02556` §3.1 *Scaling GRPO*) calls this protocol **Keep Sampling Mask**: during `top-p` / `top-k` truncation, the inference engine records the surviving mask $M_t \in \{0, 1\}^{|\mathcal{V}|}$ (equivalently the surviving token ID set $\mathcal{S}_t$), and the trainer applies the same mask to renormalize $\pi_\theta'$:

$$
z'_{t,v} =
\begin{cases}
z_{t,v} / T, & M_t(v) = 1 \\
-\infty, & M_t(v) = 0
\end{cases}
\qquad\Longrightarrow\qquad
\log \pi'_\theta(y_t \mid s_t) = z'_{t, y_t} - \log \sum_{v \in \mathcal{S}_t} \exp(z'_{t, v})
$$

![Action-support mismatch and tail probability leakage in unmasked full-vocabulary training contrasted with DeepSeek-V3.2 Keep Sampling Mask and bounded support replay](./assets/rl-sampling-space-keep-mask-flow.svg)

For every clipped tail token $u \notin \mathcal{S}_t$, $\pi'_\theta(u \mid s_t) = 0$ and $\partial \log \pi'_\theta(y_t) / \partial z_{t,u} = 0$. Negative-advantage gradients redistribute strictly inside $\mathcal{S}_t$, restoring $\operatorname{supp}(\pi'_\theta) \equiv \operatorname{supp}(\pi_{\mathrm{rollout}}^{\mathrm{trunc}})$ and preventing tail gibberish drift.

This completes the three same-weight alignment controls (bottom strip of the Section 3.2 diagram): **TITO** aligns token IDs (L1), **Operator-Level Consistency** aligns forward logits and active MoE experts (L2), and **Keep Sampling Mask** aligns truncated action support (L3).

### 3.3 Bounded Support Replay in Open-Source Frameworks

Storing a dense boolean mask across a $152\text{K}$ vocabulary for every token is too expensive in memory and bandwidth, and unconstrained `top-p` can keep tens of thousands of candidates at high-entropy steps. Open-source engines in 2026 converge on **Bounded Sparse Support Replay**: pair `top-p` with an explicit `top_k` cap (typically `64`–`128`, upper-bounded around `512`) and transport only the compact surviving `token_ids` (plus optional compressed `logprobs`).

Verified against upstream main branches, current open-source support includes:

| Open-Source Project | Upstream Source / PR | Implementation and Bandwidth Controls |
| :--- | :--- | :--- |
| **`vllm-project/vllm`** | `docs/training/rollout_artifacts/sampling_mask.md`, `vllm/v1/worker/gpu/sample/output.py` | Enabled via `--return-sampling-mask --logprobs-mode processed_logprobs`; requires `temperature > 0` and **`top_k > 0`** (prevents vocab-wide masks from pure `top-p`), automatically disables FlashInfer sampler, supports speculative decoding |
| **`sgl-project/sglang`** | `python/sglang/srt/layers/sampler.py` (`_SamplingMaskCapture`, `SamplingMaskOutput`) | Enforces `sampling_mask_max_tokens` cap and supports `return_flat_raw_sampling_mask` flat binary output to avoid nested JSON list serialization overhead |
| **`radixark/miles`** | PR `#4815`, `miles/utils/sampling_mask.py`, `miles/backends/training_utils/data/sampling_mask.py` | Requests flat base64 arrays from SGLang and decodes into `RolloutSamplingMask` (`ids` + `offsets`), sharing the candidate support array with Score Centering (`rollout_topk_from_support`) |
| **`THUDM/slime`** | `docker/patch/latest/sglang-top_p.patch` | Propagates `output_top_p_token_ids`, `output_top_p_log_probs`, and `output_token_sampling_mask_idx` across PD-disaggregated queues from SGLang into Megatron |
| **`PrimeIntellect-ai/prime-rl`** | PR `#4176` (merged 2026-10-24) | Implements bounded sampling replay (`top_p` + default `top_k = 128`, max `512`), strips `-inf` padding slots on the inference side, and runs exact support-level Score Centering + IcePop on the trainer |
| **`verl-project/verl`** | `docs/algo/rollout_corr.md`, `verl/trainer/ppo/score_centering.py` | Switches to exact support renormalization in Score Centering when inference emits `rollout_support_complete = True`, falling back to full-vocab Top-$k$ + Tail approximation otherwise |

On the trainer side, computing masked renormalization does not require materializing a full `[N, V]` boolean mask (which easily causes OOM). Gathering only the bounded `support_ids` (`[N, K]`) per token slice suffices, requiring only an $O(N \cdot K)$ reduction under vocabulary-parallel TP:

```python title="keep_sampling_mask_logprob.py"
import torch


def masked_support_log_probs(
    logits: torch.Tensor,          # [N, V] token logits slice
    sampled_ids: torch.Tensor,     # [N] sampled action y_t
    support_ids: torch.Tensor,     # [N, K] bounded surviving token IDs from rollout
    support_valid: torch.Tensor,   # [N, K] bool mask for variable-length nucleus rows
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute exact log pi'_theta(y_t | s_t) normalized strictly over rollout support S_t."""
    if temperature <= 0.0:
        raise ValueError("Keep Sampling Mask requires temperature > 0.")
    scaled = logits.float() / temperature
    # Gather only bounded support logits instead of allocating a full [N, V] mask
    sup_logits = torch.gather(scaled, dim=-1, index=support_ids)
    sup_logits = sup_logits.masked_fill(~support_valid, float("-inf"))
    log_z_support = torch.logsumexp(sup_logits, dim=-1)
    sampled_logit = torch.gather(scaled, dim=-1, index=sampled_ids.unsqueeze(-1)).squeeze(-1)
    return sampled_logit - log_z_support
```

> [!TIP] When Keep Sampling Mask Is Unnecessary
> Under untruncated sampling (`top_p = 1.0, top_k = -1, min_p = 0.0`), the behavior policy already samples over the full vocabulary $\mathcal{V}$, so no support mismatch exists and no mask transport is needed. Once `top_p < 1.0` or `top_k > 0` is enabled, pair it with a bounded `top_k` cap and evaluate Keep Sampling Mask or `rollout_support_complete` alignment.

---

## 4. Async Policy Staleness and Off-Policy Algorithmic Compensation

Once L1–L3 compress same-weight system drift $\Delta_{\mathrm{sys}}$, cluster GPU utilization and long-horizon stability depend on how L5 (async scheduling and multi-version Partial Rollout) and L4 (off-policy corrections and step-size control) handle $\Delta_{\mathrm{stale}}(\tau)$ plus any residual mismatch.

### 4.1 Multi-Version Partial Rollout and Multiplicative Variance Escalation

Long-CoT reasoning and sandboxed multi-turn agent workloads exhibit heavy length skew: median trajectories sit around $2\text{K}\text{–}4\text{K}$ tokens while tail rollouts reach $32\text{K}$ tokens or multi-minute tool timeouts, leaving synchronous colocated setups idle over $80\%$ of the time waiting on stragglers. Production frameworks follow two async designs (see [Async RL Architecture Evolution](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles) for benchmarks and mechanics):

- **Colocated approximate Partial Rollout async (e.g., `verl` V1 `colocate_async`)**: Keeps a shared GPU pool, oversubscribes rollouts via watermarks (e.g., `watermark_batches = 2`), cuts off once a batch fills, and resumes unfinished prefixes across weight versions. On 4-node Qwen3.5-35B-A3B, this trims step latency by `35.4%`, approaching disaggregated async speed.
- **Disaggregated async + Partial Rollout (e.g., `verl` `separate_async`, `AReaL`, `ROLL Flash`, `NeMo-RL`, `Miles`)**: Scales inference and training pools independently with streaming overlap, caps staleness $\tau \le \tau_{\max}$ via watermark gates, and pushes weights in seconds via sparse delta or P2P RDMA.

In either design, Partial Rollout stitches a single long trajectory across multiple historical checkpoints (`trajectory_spans >= 2`), introducing two direct issues:

1. **Missing Old Logits semantic mismatch (`arXiv:2605.12070`)**: Because the trainer holds only its current checkpoint, a single trainer forward pass cannot reconstruct the historical $\pi_{\theta_k}^{\mathrm{train}}$ for every segment. Recomputing `old_log_prob` under $\pi_{\mathrm{async}}$ mixes version staleness into the system-mismatch ratio $r_d = \pi_{\mathrm{async}} / \mu_{\mathrm{old}}$ while underestimating real staleness in $r_s = \pi_\theta / \pi_{\mathrm{async}}$. Two practical fixes dominate:
   - **Bypass two-policy mode (`bypass_mode = True`)**: Set $\pi_{\mathrm{old}} \equiv \mu_{\mathrm{old}}$ directly using the inference engine's logged per-token `rollout_log_probs`, skipping recomputation and weight snapshots and passing $\rho_t^{\mathrm{total}} = \pi_\theta / \mu_{\mathrm{old}}$ straight into clipping and off-policy corrections.
   - **Low-overhead approximate decoupling (Revised PPO-EWMA)**: Maintain a staleness-adaptive EWMA anchor $\theta_{\mathrm{prox}}$ ($\beta_{\mathrm{prox}} \approx W_{\mathrm{stale}} / (W_{\mathrm{stale}} + 2)$) and reset $\theta_{\mathrm{prox}} \leftarrow \theta$ whenever token retention $\rho_t < 0.9$, restoring decoupled ratios at a fraction of checkpoint-snapshot memory.
2. **Multiplicative variance escalation compresses safe staleness**: Total ratio variance and out-of-bounds drop rates climb rapidly with $\tau$ under $\rho_t^{\mathrm{total}} = \rho_t^{\mathrm{sys}} \cdot \rho_t^{\mathrm{stale}}(\tau)$ (see the diagram in Section 4.1).

![Multiplicative drift escalation in async RL: an unaligned engine crosses chi2=1 and 10% drop rate at tau=1..2, whereas an aligned engine preserves 2..3 extra steps of safe staleness](./assets/rl-async-staleness-headroom-dynamics.svg)

Comparing the two curves in Section 4.1 shows the trade-off directly:
- **An unaligned engine** starts at $\tau = 0$ with elevated baseline $\chi^2_{\mathrm{tok}}$ and nearly `10%` mask rejection. Opening $\tau = 1\text{–}2$ or multi-span Partial Rollout pushes variance past the ceiling and drops long trajectories at high rates—wasting rollout compute and introducing **length bias** (shorter responses survive filtering far more often than long ones).
- **An aligned engine with low $\Delta_{\mathrm{sys}}$** keeps the $\tau = 0$ baseline near zero, supporting $\tau = 2\text{–}4$ async windows and multi-version continuation under the same stability thresholds while maintaining token retention above `90%`.

### 4.2 Off-Policy Correction Mechanisms and Applicability Boundaries

Five algorithm families manage $\tau > 0$ policy staleness and any residual $\Delta_{\mathrm{sys}}$ kept for throughput (derivations and source walkthroughs in [Importance Ratio and GRPO Variants Consistency](/post/rl-importance-ratio-grpo-variants-consistency), [SIS](/post/selective-importance-sampling-off-policy-rl), and [Score Centering](/post/score-centering-off-policy-rl-gradient)):

| Mechanism | Primary Reference | Failure Mode Addressed | Core Method | Boundaries & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| **TIS / MIS / Geo-RS / Token Veto** | Yao (2025), Liu & Li (*When Speed Kills Stability*, 2025), `arXiv:2512.23075` | Heavy-tailed IS variance ($\chi^2 \gg 1$) and outlier trajectories | Token-TIS caps weights at 100% sample retention; MIS / Geo-RS mask by token ratio or sequence geometric mean; Token Veto rejects an entire trajectory containing a catastrophic low-ratio token | Truncating or masking breaks the zero-mean baseline and introduces mean drift; overly loose cap $C$ fails to control variance |
| **IcePop & KPop** | Ring-1T (`arXiv:2510.18855`); Ant + NUS KPop (2026) | MoE long-CoT mismatch; tension between high-confidence drift and over-filtering low-prob exploration tokens | IcePop filters via fixed two-sided ratio bounds $[\alpha, \beta]$ (default `[0.5, 5.0]`); KPop uses symmetric binary Bernoulli KL $\max(D_{\mathrm{KL}}^B(p_{\mathrm{train}}\|p_{\mathrm{roll}}), D_{\mathrm{KL}}^B(p_{\mathrm{roll}}\|p_{\mathrm{train}})) \le \phi$, tightening high-confidence tokens via $\frac{p}{2(1-p)}$ | Reject non-finite KL tokens and monitor `bad_kl_ratio`; **do not stack KPop with DPPO/CPPO** (overwrites safe-direction exemptions and double-weights) |
| **Selective Importance Sampling (SIS)** | `arXiv:2607.04728` | Token-level surrogate error bound $e^D - 1$ growing exponentially with cumulative log-drift $D$ | Performs token-level rejection sampling inside a proposal Top-$K$ envelope, converting accepted tokens into unit-weight on-policy samples and forwarding rejected ones to clipping | Requires aligned action support (align masks first if `top-p`/`top-k` is active); mutually exclusive with `use_fused_kernels` |
| **Score Centering (SC / RSC / StableReinforce)** | `arXiv:2609.20807`, `arXiv:2611.21791`, Tinker | **Mean-Score Drift** under heavy quantization (FP4/INT4 KV) or truncated IS ($\bar{s}_q(h_t) \neq 0$ at intermediate prefixes $h_t$) | Additively subtracts sampler mean score $\mathbb{E}_q[w_v s_v]$ (Top-$k$ + Tail or MC-$M$), orthogonal to multiplicative IS; pairs with unweighted Sampler-Learner KL to restore logit self-saturation | Requires Bypass rollout probabilities and forbids local Top-$k$ renormalization; standalone SC does not fix covariance shift, so pair with TIS/MIS at high staleness |
| **Trust-Region Variants & Dynamic LR Decay** | GSPO (`2507.18071`), SAPO (`2511.20347`), CISPO (`2506.13585`), DPPO (`2602.04879`), *Beyond Precision* (`2602.01826`) | Granularity mismatch, hard-clipping gradient loss, and optimizer-amplified mismatch | GSPO smooths token jitter via sequence geometric means; SAPO applies asymmetric soft gates; CISPO caps weights without zeroing gradients; DeepSeek-V3.2 adds Unbiased KL and sequence masking; *Beyond Precision* decays LR on response-length spikes | CISPO relies on low mismatch; GSPO thresholds sit near $10^{-4}$; LR decay does not fix broken tokenization or config bugs |

Zhang, Yingru Li et al. add an optimization-dynamics perspective in ***Beyond Precision: Training-Inference Mismatch is an Optimization Problem and Simple LR Scheduling Fixes It*** (`arXiv:2602.01826`, 2026). On strictly on-policy `Qwen3-4B` (initial LR `1e-6`), constant learning rate drives gradient noise and train-inference mismatch upward together until collapse near 3k steps; decaying the learning rate on response-length spikes shrinks parameter step sizes and brings mismatch back down on the same hybrid engines. Train-inference mismatch scales dynamically along the optimization trajectory: large steps push weights into numerically and routing-sensitive regions, and smaller effective step sizes slow that feedback loop.

### 4.3 Cross-Framework Configuration Reference

The table below summarizes how six production RL frameworks configure L1–L5:

| Framework / System | L1 Input (TITO) | L2 Operator-Level Consistency (BI / Ops / R3) | L3 Sampling-Space Mask | L4 Off-Policy Algorithms | L5 Async & Staleness Control |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`verl` (V1 main)** | `AgentLoop` + Uni-Agent Gateway (planned core merge) | Native Megatron / VeOmni R2 & R3; integrates vLLM / SGLang BI | `rollout_support_complete` support alignment (SC path) | Rollout Correction (Token/Seq TIS, MIS, Geo-RS, IcePop, KPop), SIS, Score Centering, DAPO/GSPO/DPPO/CPPO | `colocate_async` + `separate_async` + `TransferQueue` + `Bypass` + `sharded_p2p` / `delta_sharded` |
| **`AReaL`** | Native token-sequence streaming and interruptible prefixes | Integrates deterministic SGLang / vLLM backends and MoE alignment | Truncation parameter alignment and extension hooks | Decoupled PPO (behavior/proximal split), TIS, KPop (Ring-2.6 integration) | `StalenessManager` capacity gate + Pause-Resume Partial Rollout + `awex` |
| **`ROLL` / `ROLL Flash`** | Environment-level trajectory management (`TrajEnvManager`) | Megatron MoE Router Replay support | Unified rollout/trainer sampling config | `pg_variant` switching across `tis` / `cispo` / `topr` / `kimi15` / `ppo` | Barrier-free sample/env concurrency + `async_generation_ratio` + transactional `ReplayBuffer` + `RemoteBatch` |
| **`NeMo-RL`** | Moving from Gym `/tokenize` to direct vLLM FP32 capture (PR `#4148`/`#4717`) | FSDP2 + Gym R3 (PR `#4170`); integrates vLLM BI | Tracks vLLM `--return-sampling-mask` | GRPO / MOPD + `top_logprobs` for Score Centering | `SingleControllerActor` + `TransferQueue` + 5 pluggable `PromptGroupSampler`s |
| **`Miles` (from `Slime`)** | Miles Session Server v1/v2 prefix-forest TITO + template checks | SGLang `--enable-return-routed-experts` + R3 + `sorted=False` order alignment | Native flat base64 sampling mask (PR `#4815`); Slime `sglang-top_p.patch` | TIS / IcePop / Score Centering (shared support array) + MXFP8/NVFP4 | Persistent `FullyAsyncRolloutFn` + two-stage `DefaultDataBuffer` filtering + trillion-param P2P RDMA |
| **`MiniMax Forge V2.0`** | Zero-intrusion AFlow gateway + Tree-MSA prefix tree | **Inference-first bitwise operator alignment** (`MegaMoE` training calls inference kernels, `split-k=1`, `4.36%` end-to-end tax) | Unified train-infer sampling support | CISPO (one-sided upper bound) + MOPD + optimizer numeric fixes (FP4 / AdamW $\varepsilon$ / Muon $\beta=0.80$) | Colocated EPD decoupling + predictive P/D switching + `Windowed-FIFO` + Fast MegaEngine semi-async |

---

## 5. 2025–2026 Industry Practice and Engineering Selection Guide

### 5.1 Two Main Industry Paths in 2025–2026

From late 2025 through 2026, frontier labs and open-source stacks converged around two main engineering paths across operator alignment rigor and async throughput (see the diagram in Section 5.1):

![2025 to 2026 industry positioning map across operator and subspace alignment rigor versus async rollout throughput and staleness tolerance](./assets/rl-ti-consistency-industry-landscape.svg)

1. **DeepSeek: From subspace and algorithmic protocols (V3.2) to deterministic kernel infrastructure (V4)**
   - **DeepSeek-V3.2** (`arXiv:2512.02556` §3.1, Dec 2025) scaled GRPO post-training using four mechanisms: **Unbiased KL Estimate**, **Off-Policy Sequence Masking**, **Keep Routing**, and **Keep Sampling Mask**. It allows underlying train and inference kernels to differ, eliminates discrete discontinuities via routing and sampling masks, and controls residual drift via sequence masking and unbiased KL.
   - **DeepSeek-V4** (`arXiv:2606.19348` §3.3, Apr 2026) pushed alignment down to the kernel stack: custom **DeepGEMM** replaces cuBLAS to avoid dynamic Split-K; single-SM and Hopper/Blackwell Thread Block Cluster DSMEM multi-SM dual kernels preserve identical accumulation order during wave-filling; per-SM buffers and cross-rank isolation remove backward `atomicAdd` races in sparse attention and MoE, bringing forward `train-infer KL` near zero.
2. **Thinking Machines Lab and open-source serving kernels (vLLM / SGLang / TBIK)**
   - Thinking Machines Lab's *Defeating Nondeterminism in LLM Inference* (Sep 2025) catalyzed batch-invariant serving kernels. Subsequent work in vLLM (`VLLM_BATCH_INVARIANT=1`, Breakable CUDA Graphs, PR `#75082` fixed-segment Split-K) and SGLang (`--enable-deterministic-inference`, `fa3`/`fa4`/`triton` deterministic Radix Cache, `--rl-on-policy-target`, SM100+ FlashInfer batch-invariant BF16/MXFP8/MoE) reduced end-to-end overhead from `61.5%` in early prototypes to `25%–45%` (mean `~34.35%`).
   - **TBIK** (`arXiv:2511.17826`, ICML 2026) resolved cross-TP reduction-tree mismatch (`0.000000%` divergence between `TP=1` and `TP=4`), with its Hopper `wgmma` backend running $1.65\times\text{–}2.11\times$ faster than the Triton baseline.
3. **Vertically integrated stacks alongside open-source async clusters**
   - **MiniMax-M4 / Forge V2.0** (`arXiv:2612.11484` §5.4) demonstrated inference-first bitwise operator alignment on a vertically integrated stack: `97.25%` inference efficiency, `87.50%` training efficiency, `4.36%` end-to-end tax, and `68%` lower P99 staleness via semi-async scheduling and Rollout-Driven EPLB (see [MiniMax-M4 Post-Training and RL Architecture](/post/minimax-m4-rl-mopd-forge)).
   - **InclusionAI (Ring-1T IcePop / KPop + AReaL), ByteDance (`verl`), RadixArk / Zhipu (`Miles` / `Slime`), NVIDIA (`NeMo-RL`), Alibaba (`ROLL`), and Prime Intellect (`prime-rl`)** established `TITO + R3 + bounded Keep Sampling Mask + Bypass / Revised PPO-EWMA + TIS/KPop/SC + async Partial Rollout` as the standard baseline for open-source multi-model clusters.

### 5.2 Cost Boundaries and Scenario Selection

Each path comes with explicit preconditions and trade-offs:

- **Path A · Strict Operator Bitwise Alignment (Strict Bitwise / Vertically Integrated Kernels)**
  - **Preconditions**: A team owns both model and serving/training kernels, or can accept the `25%–45%` inference throughput tax of batch-invariant serving (as measured in current vLLM/SGLang batch-invariant modes) plus cross-TP alignment constraints; both sides match numeric precision without asymmetric quantization.
  - **Benefits**: Same-weight $\Delta_{\mathrm{sys}} \equiv 0$; single-step synchronous runs skip `old_log_prob` recomputation and can omit Step-0 R3; precision debugging isolates algorithmic variables cleanly, and non-stopping objectives such as CISPO train stably.
  - **Costs & limits**: High cross-repo kernel maintenance on open multi-model platforms; **does not eliminate $\tau > 0$ async policy staleness, multi-mini-batch reuse, or unmasked `top-p`/`top-k` support mismatch**.
- **Path B · Fast Rollout + Replay & Masking + Off-Policy Algorithms + Async Windows**
  - **Preconditions**: Running heterogeneous open serving and training engines across diverse model architectures, sparse MoE, FP8/FP4 quantized rollout, or multi-turn agentic RL (for example, `vLLM`/`SGLang` paired with `verl`/`Miles`/`AReaL`/`ROLL`/`NeMo-RL`).
  - **Benefits**: Keeps full serving throughput optimizations (CUDA Graphs, absorbed attention, FP8/FP4 quantization, decoupled TP/EP); closes discrete gaps at low data-plane overhead (TITO + `~0.4%` KV-volume `uint8` R3 + bounded Keep Sampling Mask), leaving continuous residuals and $\tau = 1\text{–}4$ staleness to Bypass + TIS/KPop/SIS/Score Centering + LR decay.
  - **Costs & limits**: Requires maintaining cross-engine contracts for routing indices, sampling masks, and candidate logprobs alongside online monitoring ($\chi^2_{\mathrm{tok}}$, non-finite KL rate, out-of-bounds drop rate, sampler head mass), while guarding against R3 bias buildup at high staleness.

Use the matrix below to match configurations to workload constraints:

| Workload Scenario | Recommended Path | Baseline Configuration | Optional Additions & Debugging Entry |
| :--- | :--- | :--- | :--- |
| **Precision debugging, regression CI, algorithm ablations** | **Path A (Strict Bitwise)** | Enable batch-invariant deterministic serving (e.g., vLLM `VLLM_BATCH_INVARIANT=1` or SGLang `--enable-deterministic-inference`), fixed per-request `seed`, sync $\tau = 0$ | On first-step divergence, follow [Large-Scale RL Precision Debugging Methodology](/post/rl-training-precision-debugging-methodology) for four-layer baseline checks, rollout stubbing, and operator bisection |
| **Small-to-mid dense models ($\le 32\text{B}$, short/medium context)** | **Path A or light Path B** | Match temperature, FP32 `log_softmax`, and `top-p` support; benchmark colocated async + `Bypass` mode to trim tail latency | Enable batch-invariant kernels on matched TP for strict baselines; use Token-TIS + DAPO/DPPO when prioritizing throughput |
| **Open-stack 10B–1T MoE / quantized long-CoT RL** | **Path B (Replay + Algo)** | FP32 router gating + **R3 (`uint8`)** + **bounded Keep Sampling Mask** (if `top-p`/`top-k` active) + `Bypass` (or Revised PPO-EWMA) | Add **KPop / Geo-RS + Score Centering** (use SC+TIS under heavy quantization; never stack KPop with DPPO/CPPO); verify baseline `k3_kl` and $\chi^2_{\mathrm{tok}}$ at $\tau = 0$ before opening $\tau \in [1, 4]$ |
| **Long-horizon multi-turn agentic RL (sandboxes, tools, compaction)** | **Path B (TITO + Partial Rollout)** | **Online TITO prefix forest** (no retokenization) + `Bypass Mode` (avoids Missing Old Logits) + session-affinity routing + Partial Rollout | Pair with colocated or disaggregated async scheduling + length-spike LR decay; add R3 and sampling masks for MoE |
| **Full-stack proprietary model + kernel teams** | **Hybrid (Path A base + semi-async)** | Inference-first bitwise operator alignment (Forge V2.0 / DeepSeek-V4) + unified low-precision forward contract | Omit Step-0 R3 plumbing; combine with semi-async fast paths, Rollout-Driven EPLB, and CISPO/SAPO |

When building or debugging an RL stack, first tighten $\Delta_{\mathrm{sys}}$ at $\tau = 0$ across tokenization, operator-level consistency, and sampling space, then widen async staleness $\tau$ and Partial Rollout spans based on measured $\chi^2_{\mathrm{tok}}$ and token retention rates. That sequence gives a measurable balance between stability and cluster throughput.

---

## References

1. DeepSeek-AI. **[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)**. arXiv:2512.02556, 2025. — Section 3.1 (*Scaling GRPO*) introduces Keep Routing, Keep Sampling Mask, Unbiased KL Estimate, and Off-Policy Sequence Masking.
2. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — Section 3.3 describes DeepGEMM, single/multi-SM DSMEM dual-kernel wave-filling, and atomic-free deterministic backward kernels.
3. Horace He and Thinking Machines Lab. **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Thinking Machines Lab Blog, September 2025. — Identifies missing Batch Invariance as the root cause of `temperature=0` nondeterminism and specifies RMSNorm, GEMM, and fixed Split-Size Attention solutions.
4. Yaxiang Zhang, Yingru Li, Jiacai Liu, Jiawei Xu, Ziniu Li, Qian Liu, and Haoyuan Li. **[Beyond Precision: Training-Inference Mismatch is an Optimization Problem and Simple LR Scheduling Fixes It](https://arxiv.org/abs/2602.01826)**. arXiv:2602.01826, 2026. — Analyzes co-escalation of gradient noise and train-inference mismatch and shows how length-triggered LR decay suppresses mismatch.
5. Jiacai Liu, Yingru Li, Yuqian Fu, Jiawei Wang, Qian Liu, and Yu Shen. **[When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch](https://richardli.xyz/rl-collapse)**. Blog Series, September 2025; Yingru Li et al. **[Trust Region Masking for Long-Horizon LLM Reinforcement Learning](https://arxiv.org/abs/2512.23075)**. arXiv:2512.23075, 2025. — Characterizes mismatch collapse via TV distance and $\chi^2$ divergence, underpinning `verl` Rollout Correction (TIS/MIS/Geo-RS).
6. Feng Yao et al. **[Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl)**. Technical Blog, 2025. — Analyzes implicit off-policy mismatch in synchronous hybrid RL engines and evaluates Token-TIS.
7. InclusionAI / Ant Group. **[Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model](https://arxiv.org/abs/2510.18855)**. arXiv:2510.18855, 2025. — Introduces two-sided ratio masking (IcePop) for stabilizing long-CoT RL on the trillion-parameter MoE Ring-1T.
8. Wenhan Ma et al. **[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)**. arXiv:2510.11370, 2025; Chujie Zheng et al. **[Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374)**. arXiv:2512.01374, 2025. — Introduces Rollout Routing Replay (R3) and decomposes mismatch into train-inference gap and policy staleness.
9. Zhong Guan et al. **[Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction](https://arxiv.org/abs/2605.12070)**. arXiv:2605.12070, 2026. — Formalizes Missing Old Logits in multi-version Partial Rollout and compares Bypass Mode, exact replay, and Revised PPO-EWMA.
10. Jiacheng Zhang et al. **[Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch (TBIK)](https://arxiv.org/abs/2511.17826)**. ICML 2026 / arXiv:2511.17826, 2025. — Unifies intra- and cross-GPU reductions into a balanced binary tree, reaching `0.000000%` divergence between `TP=1` and `TP=4`.
11. Penghui Qi et al. **[Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/abs/2510.26788)**. arXiv:2510.26788, 2025. — Compares BF16 and FP16 mantissa precision effects on RL train-inference consistency.
12. Martin Marek et al. **[Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807)**. arXiv:2609.20807, 2026; **[Regularized Score Centering](https://arxiv.org/abs/2611.21791)**. arXiv:2611.21791, 2026. — Identifies the Mean-Score Drift feedback loop under mismatch and introduces additive score centering with unweighted Sampler-Learner KL.
13. vLLM, SGLang, verl, Miles, Slime & prime-rl Upstream Repositories. **[vLLM Sampling Mask Docs](https://github.com/vllm-project/vllm/blob/main/docs/training/rollout_artifacts/sampling_mask.md)**, `sgl-project/sglang` (`python/sglang/srt/layers/sampler.py`), **[verl Rollout Correction](https://github.com/verl-project/verl/blob/main/docs/algo/rollout_corr.md)**, **[Miles PR #4815](https://github.com/radixark/miles/pull/4815)**, **[Slime `sglang-top_p.patch`](https://github.com/THUDM/slime/blob/main/docker/patch/latest/sglang-top_p.patch)**, and **[prime-rl PR #4176](https://github.com/PrimeIntellect-ai/prime-rl/pull/4176)**, 2026. — Upstream implementations of Keep Sampling Mask, bounded support replay, and Rollout Correction verified in Sections 3–4.
