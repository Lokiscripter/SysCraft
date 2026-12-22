---
title: "Routing Replay (R2 / R3) in MoE Reinforcement Learning: Mathematical Root Causes, Bias Trade-Offs, and Train-Inference Engineering"
subtitle: "From first-order approximation breakdown and discrete Top-k routing flips to R2/R3 mechanics, gating gradient flow, and implementation across verl, Megatron, vLLM, SGLang, and slime"
keywords: ["Router Replay", "MoE", "Train-Infer Consistency", "verl", "Off-Policy"]
summary: "Mixture-of-Experts models are highly sensitive to train-inference numerical mismatch and policy staleness during RL post-training, where tiny gating perturbations trigger discrete Top-k expert switches and inflate importance-sampling variance. This article breaks down R2 and R3 mechanics, router gradient flow, and bias-variance trade-offs, followed by an end-to-end engineering analysis across Megatron-LM, verl, vLLM, SGLang, and slime."
sourceUpdated: "2026-12-16"
---

In reinforcement learning (RL) post-training for Mixture-of-Experts (MoE) LLMs, trajectory generation (rollout) is typically served by vLLM or SGLang while parameter updates run on Megatron-LM or FSDP/VeOmni. Even when both sides load the exact same weight checkpoint, tiny differences in low-precision formats (FP8/BF16), reduction ordering, and parallel sharding are amplified rapidly at the discrete Top-$k$ routing boundary of each router.

In a dense model, a single-layer numerical discrepancy on the order of $10^{-3}$ usually produces only a small continuous probability shift. In a deep MoE model, the same perturbation is enough to flip the active experts for a subset of tokens in the early layers. Compounded layer by layer through the residual stream, those switches cause training and inference log-probabilities to diverge sharply, produce heavy-tailed spikes in importance sampling (IS) ratios, and ultimately trigger entropy collapse or reward crashes.

To suppress the distribution mismatch introduced by sparse routing, the community has converged on two **Routing Replay** mechanisms: **Vanilla Routing Replay (R2)** records the old policy's routing inside the training engine and replays it across multi-step updates, targeting expert drift caused by policy staleness; **Rollout Routing Replay (R3)** goes further by capturing the actual activated expert IDs during inference-engine sampling and replaying them during training forward and activation-recomputation backward passes, directly closing discrete routing divergence between training and inference.

Within Syscrafts's post-training series, this article complements [GRPO Algorithm Mechanics](#/post/grpo-algorithm-mechanics), [Selective Importance Sampling (SIS)](#/post/selective-importance-sampling-off-policy-rl), [Score Centering](#/post/score-centering-off-policy-rl-gradient), and [Bitwise Train-Inference Alignment in MiniMax-M4 and Forge V2.0](#/post/minimax-m4-rl-mopd-forge): those pieces address loss clipping, rejection sampling, gradient centering, and deterministic low-level kernels, whereas this article focuses on alignment mechanisms, optimization bias, and distributed implementation at the **MoE sparse routing layer**.

## 1. Theoretical Root Cause: Why Token-Level Surrogates Break Down on MoE

### 1.1 First-Order Approximation of the Sequence Objective and Dual-Source Error Decomposition

Let $\theta$ denote model parameters, $\pi_\theta$ the policy distribution inside the training engine, and $\mu_{\theta_{\mathrm{old}}}$ the sampling policy executed by the inference engine using older weights $\theta_{\mathrm{old}}$. Given a prompt $x \sim \mathcal{D}$, a complete response $y = (y_1, \dots, y_{|y|})$, and a sequence-level scalar reward $R(x, y)$, the true RL objective maximizes expected sequence reward:

$$
\mathcal{J}^{\mathrm{seq}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big]
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)}\, R(x, y)
\right]
$$

Differentiating with respect to $\theta$ yields the exact sequence-level importance-sampled policy gradient:

$$
\nabla_\theta \mathcal{J}^{\mathrm{seq}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)}\, R(x, y)
\sum_{t=1}^{|y|} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

On long chain-of-thought rollouts, the sequence-level probability ratio $\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)} = \prod_{t=1}^{|y|} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}$ explodes or vanishes exponentially with sequence length, making direct optimization numerically unstable. Mainstream algorithms (REINFORCE, PPO, [GRPO](#/post/grpo-algorithm-mechanics)) therefore switch to a token-level surrogate objective:

$$
\mathcal{J}^{\mathrm{token}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\sum_{t=1}^{|y|}
\operatorname{sg}\!\left[
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
\right]
R(x, y)\, \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

where $\operatorname{sg}[\cdot]$ denotes stop-gradient. As noted in *Stabilizing Reinforcement Learning with LLMs: Formulation and Practices* (`arXiv:2512.01374`), **$\mathcal{J}^{\mathrm{token}}(\theta)$ is a first-order approximation to $\mathcal{J}^{\mathrm{seq}}(\theta)$ around $\pi_\theta \approx \mu_{\theta_{\mathrm{old}}}$**. Taking its gradient gives:

$$
\nabla_\theta \mathcal{J}^{\mathrm{token}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\sum_{t=1}^{|y|}
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}\,
R(x, y)\, \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

The identity $\nabla_\theta \mathcal{J}^{\mathrm{token}}(\theta) = \nabla_\theta \mathcal{J}^{\mathrm{seq}}(\theta)$ holds strictly if and only if $\pi_\theta = \mu_{\theta_{\mathrm{old}}}$, where both sequence-level and token-level ratios equal $1$. Once the two diverge, the first-order approximation error accumulates with sequence length. To isolate the sources of divergence, introduce $\pi_{\theta_{\mathrm{old}}}$—the policy recomputed by the training engine under the old weights $\theta_{\mathrm{old}}$—and factor each token-level IS ratio into two terms:

$$
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
= \underbrace{\frac{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}}_{\text{Training-Inference Discrepancy}}
\;\times\;
\underbrace{\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}}_{\text{Policy Staleness}}
$$

This factorization separates two independent error sources:

1. **Training-Inference Discrepancy ($\pi_{\theta_{\mathrm{old}}} / \mu_{\theta_{\mathrm{old}}}$)**: Both sides hold identical weights, but differences in floating-point formats (e.g., FP8 vs. BF16), GEMM tiling, FlashAttention variants, and parallel reduction order produce different logits on identical inputs. Even in strict single-step on-policy updates ($\theta = \theta_{\mathrm{old}}$), this ratio is still not $1$.
2. **Policy Staleness ($\pi_\theta / \pi_{\theta_{\mathrm{old}}}$)**: Splitting a rollout batch into multiple mini-batches for multi-step updates, or running an asynchronous pipeline that consumes trajectories generated from older weights, moves the current parameters $\theta$ away from $\theta_{\mathrm{old}}$.

### 1.2 Residual Cascading of Discrete Top-k Switches in MoE

Making sparse expert routing explicit inside the conditional probability exposes the non-smooth discontinuity unique to MoE. Denote the active expert index sets across all $L$ MoE layers at token position $t$ as $e^{\mu}_{\mathrm{old}, t}$ on the inference side, $e^{\pi}_{\mathrm{old}, t}$ for the old training policy, and $e^{\pi}_{t}$ for the current training policy:

$$
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
= \underbrace{
\frac{\pi_{\theta_{\mathrm{old}}}\!\left(y_t \mid x, y_{<t},\, e^{\pi}_{\mathrm{old}, t}\right)}
{\mu_{\theta_{\mathrm{old}}}\!\left(y_t \mid x, y_{<t},\, e^{\mu}_{\mathrm{old}, t}\right)}
}_{\text{train-infer numerical + routing discrepancy}}
\;\times\;
\underbrace{
\frac{\pi_\theta\!\left(y_t \mid x, y_{<t},\, e^{\pi}_{t}\right)}
{\pi_{\theta_{\mathrm{old}}}\!\left(y_t \mid x, y_{<t},\, e^{\pi}_{\mathrm{old}, t}\right)}
}_{\text{parameter staleness + expert drift}}
$$

At each MoE layer $\ell$, the router projects the normalized hidden state $h_t^{(\ell)}$ linearly into gating scores $g_t^{(\ell)} = W_{\mathrm{gate}}^{(\ell)} h_t^{(\ell)} \in \mathbb{R}^{E}$ and applies a discrete $\operatorname{TopK}(\cdot, k)$ operator to select $k$ experts. That operator is discontinuous wherever the $k$-th and $(k+1)$-th expert scores sit close together:

- **Initial trigger**: Suppose BF16 rounding or parallel reduction ordering causes a $10^{-3}$-scale gating logit perturbation between training and inference. Whenever the margin between the $k$-th and $(k+1)$-th expert scores is smaller than that perturbation, the token flips experts at layer $\ell$ ($e^{\pi, (\ell)}_{\mathrm{old}, t} \neq e^{\mu, (\ell)}_{\mathrm{old}, t}$).
- **Layer-by-layer residual cascade**: Once one expert swaps at layer $\ell$, the token's residual output $h_t^{(\ell+1)}$ jumps by a finite amount proportional to the difference between the two experts' outputs. That jump is typically an order of magnitude larger than the initial numerical noise, triggering further routing flips across layers $\ell+1, \dots, L$.
- **Compounded two-source breakdown**: Measurements in *Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers* (`arXiv:2510.11370`) confirm that even with identical inputs and weights, MoE routing diverges substantially between training and inference (and even across different batch partitionings). During multi-step off-policy updates, updates to $W_{\mathrm{gate}}$ add a second layer of flips ($e^{\pi}_{t} \neq e^{\pi}_{\mathrm{old}, t}$), changing the effective subnetwork on a large fraction of tokens and breaking the validity regime of the token-level first-order approximation.

## 2. Dissecting R2 and R3: Which Drift Each Eliminates and at What Cost

The core idea of Routing Replay is straightforward: **override the discrete expert indices selected by $\operatorname{TopK}$ during forward and backward passes, forcing the model to compute conditional probabilities along a fixed subnetwork path**. Depending on *whose* routing indices are recorded and *when* they are replayed, engineering practice divides into **R2** and **R3**.

![Scope and bias-variance trade-off comparison across dynamic routing, Vanilla Routing Replay (R2), and Rollout Routing Replay (R3)](./assets/moe-routing-mismatch-r2-r3-mechanism.svg)

### 2.1 Side-by-Side Comparison of the Three Routing Modes

| Dimension | No Replay (Dynamic Routing) | Vanilla Routing Replay (R2) | Rollout Routing Replay (R3) |
| :--- | :--- | :--- | :--- |
| **Origin / Systematization** | Standard PPO / GRPO | GSPO baseline (`arXiv:2507.18071`); systematic analysis in `arXiv:2512.01374` | `arXiv:2510.11370` (Ma et al.); systematic analysis in `arXiv:2512.01374` |
| **Rollout Routing** | Dynamic inference routing $e^{\mu}_{\mathrm{old}, t}$ | Dynamic inference routing $e^{\mu}_{\mathrm{old}, t}$ (not returned) | Dynamic inference routing $e^{\mu}_{\mathrm{old}, t}$, captured and returned as `[T-1, L, K]` |
| **Training `old_log_prob` Pass** | Dynamic training routing $e^{\pi}_{\mathrm{old}, t}$ | Dynamic training routing $e^{\pi}_{\mathrm{old}, t}$ with **`RECORD`** caching | Executes **`REPLAY_FORWARD`**, forcing inference routing $e^{\mu}_{\mathrm{old}, t}$ |
| **Actor Update Forward / Recompute Backward** | Dynamic training routing $e^{\pi}_{t}$ | Executes **`REPLAY_FORWARD` / `REPLAY_BACKWARD`**, replaying $e^{\pi}_{\mathrm{old}, t}$ | Executes **`REPLAY_FORWARD` / `REPLAY_BACKWARD`**, replaying $e^{\mu}_{\mathrm{old}, t}$ |
| **Eliminated Error Factor** | None | Eliminates routing flips from **policy staleness** ($e^{\pi}_{t} \equiv e^{\pi}_{\mathrm{old}, t}$) | Eliminates routing flips from both **train-infer mismatch** and **policy staleness** ($e^{\pi}_{\mathrm{old}, t} = e^{\pi}_{t} \equiv e^{\mu}_{\mathrm{old}, t}$) |
| **Residual Distribution Gap** | Train-infer numerical + train-infer routing + parameter staleness + routing staleness | Train-infer numerical + **train-infer routing** + continuous parameter staleness | Train-infer numerical (continuous ops only) + continuous parameter staleness |
| **Added System Complexity** | None | Training-engine changes only (no inference engine or trajectory transport changes) | Requires inference engine `routed_experts` return plus end-to-end Buffer/Packing/CP/SP/PP alignment |
| **Optimization Bias Introduced** | None (but very high variance) | Introduced only during multi-step off-policy updates ($\theta \neq \theta_{\mathrm{old}}$) | Locks inference experts from Step 0 (bias grows faster under severe train-infer shift or high staleness) |

The boundary between R2 and R3 follows directly from the factorization above:

- **R2 fixes multi-step staleness, not train-infer mismatch**: In strict single-step on-policy training (syncing weights after 1 mini-batch), there is no multi-step staleness ($\theta \neq \theta_{\mathrm{old}}$), so R2 has virtually no effect. Under multi-mini-batch or multi-epoch off-policy training, R2 locks the training engine's initial $e^{\pi}_{\mathrm{old}, t}$ to stop expert switching across subsequent steps, but cannot close the initial gap between inference routing $e^{\mu}_{\mathrm{old}, t}$ and training routing $e^{\pi}_{\mathrm{old}, t}$.
- **R3 tightens both train-infer routing and stale routing**: By carrying the exact expert path $e^{\mu}_{\mathrm{old}, t}$ executed during rollout back into training, R3 ensures the training engine activates the exact same experts even at Step 0, sharply reducing train-inference KL and tail IS spikes.

Large-scale experiments on a 30B MoE model (hundreds of thousands of GPU hours) in `arXiv:2512.01374` validate this boundary: under strict on-policy settings, basic policy gradients paired with IS correction and R3 already achieve high stability; once multi-step off-policy updates are introduced for throughput, combining ratio clipping with Routing Replay becomes essential to suppress staleness-driven instability.

### 2.2 Clarifying a Common Misconception: R2/R3 Do Not Freeze Router Gating Gradients

Engineering discussions often refer to Routing Replay loosely as "freezing the router," which is misleading: **R2 and R3 freeze only the discrete expert indices `top_indices`; they do not cut off backward gradients to the gating weights $W_{\mathrm{gate}}$**.

Inspecting `NVIDIA/Megatron-LM` main branch [`megatron/core/transformer/moe/router_replay.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/router_replay.py) and [`moe_utils.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/moe_utils.py), the core replay path is only two lines:

```python title="megatron/core/transformer/moe/router_replay.py (excerpt)"
elif self.router_replay_action == RouterReplayAction.REPLAY_FORWARD:
    top_indices = self.target_topk_idx.to(scores.device)
    # Skip torch.topk; gather probabilities directly from current differentiable scores using replayed indices
    probs = scores.gather(1, top_indices)
    return probs, top_indices
```

Because `scores` is still computed live from the current parameters $W_{\mathrm{gate}}$ inside the autograd graph, `scores.gather(1, top_indices)` merely replaces the index selection with an external constant. Exact gradient coverage over $W_{\mathrm{gate}}$ varies slightly across gating formulations:

| Gating Configuration (Megatron-LM `moe_utils.py`) | Replay Forward Path | Backward Gradient Coverage on $W_{\mathrm{gate}}$ |
| :--- | :--- | :--- |
| **`softmax` + `use_pre_softmax=True`** | Apply `softmax` over all expert logits to get `scores`, then `gather(scores, top_indices)` | **All $E$ expert columns receive gradients** (via the global softmax Jacobian pushing selected vs. unselected experts competitively) |
| **`softmax` + `use_pre_softmax=False`** (Post-Softmax) | First `gather(logits, top_indices)`, then apply `softmax` only across the $k$ selected experts | **Only the $k$ replayed expert columns receive gating gradients**; the remaining $E-k$ columns get `0` |
| **`sigmoid`** (e.g., DeepSeek-V3 style) | `scores = sigmoid(logits)`, bypass `scores + expert_bias` ranking, directly `gather(scores, top_indices)` and normalize | **Only the $k$ replayed expert columns receive gating gradients**; the remaining $E-k$ columns get `0` |

> [!IMPORTANT] Where Do the Blocked Gradients Actually Come From?
> Across all three configurations, $W_{\mathrm{gate}}$ continues receiving valid gradients and evolving, so routing selections still adapt in the next rollout round. What Routing Replay genuinely blocks is the **expert MLP weight gradient for experts that the current policy $\pi_\theta$ would newly select ($e \in e^{\pi}_t \setminus e^{\mathrm{replay}}_t$)**—along with gating gradients for those experts under post-softmax or sigmoid routing. That is the exact physical source of replay bias.

### 2.3 Bias-Variance Trade-Off, Failure Boundaries, and 2026 Directions

Locking discrete expert paths is a classic **bias-variance trade-off**:

1. **Low-staleness regime (Step 0 or a few mini-batches)**: True routing change rates are low (most flips stem from numerical jitter rather than genuine policy evolution). Here R3 eliminates severe variance from discrete jumps at negligible bias cost, yielding a strong net win.
2. **High-staleness or severe train-infer shift regime (large steps, multi-epoch, deeply asynchronous RL)**: As $\theta$ drifts further from $\theta_{\mathrm{old}}$, the current policy $\pi_\theta$ natively prefers switching to new experts at an increasing fraction of positions. Continuing to force stale $e^{\mu}_{\mathrm{old}, t}$ causes two failure modes:
   - **Gradient direction bias**: Newly preferred experts receive zero MLP weight updates, so cosine similarity between the replay gradient and the true $\nabla_\theta \log \pi_\theta$ decays monotonically with flip rate.
   - **Extreme weight-index mismatch**: On rare positions, the old inference expert's live gating probability in the current trainer may have dropped near zero. Gathering on that stale index distorts normalized combination weights and sends backward gradients into an expert branch the policy has nearly abandoned.

To push past this bias ceiling, 2026 research has moved along three directions:

- **Selective filtering instead of unconditional replay (RDC)**: *Router Drift Control* (`arXiv:2610.21682`) quantifies the gradient bias from dropping newly selected training experts under R3. Instead of unconditional replay, it uses routing divergence between rollout and training as an off-policy staleness signal, rejecting high-drift trajectories at the sequence level while preserving native routing and unbiased gradients on low-drift samples. In asynchronous RL, RDC + TIS outperforms R3 alone by 4.5 percentage points on AIME 2024/2025.
- **Predictive routing replay (PR2)**: *PR2: Predictive Routing Replay* (`arXiv:2606.00395`) attaches a lightweight evolution predictor to each router, selecting rollout routes according to predicted short-horizon router drift and replaying them in training so gradients flow ahead of time into newly emerging experts while keeping train-infer routing aligned.
- **Replay-trace-driven dynamic load balancing (ReLibra / RoutePack / Rollout-Driven EPLB)**: Once the system already captures full `[T, L, K]` routing traces for R3, the training engine knows the **exact** per-expert token load *before* a micro-batch launches, eliminating historical heuristics. *ReLibra* (`arXiv:2605.08639`), *RoutePack* (`arXiv:2608.12146`), and Rollout-Driven EPLB in [MiniMax Forge V2.0 §5.4](#/post/minimax-m4-rl-mopd-forge) use this prior for cross-node expert placement and intra-node hot-expert replication, delivering 15%–60% MoE training throughput gains as a byproduct.

## 3. End-to-End Engineering: From Rollout Capture to Distributed Replay in Megatron, verl, and slime

Bringing R3 to hundred- or thousand-GPU RL clusters is not hard because of the two lines of `scores.gather(1, top_indices)`. The real difficulty is **maintaining exact index-contract alignment across the inference engine, trajectory buffer, and 4D-parallel training engine**. Being off by a single token, miscounting one dense layer, or mismatching one Context Parallel partitioning step maps wrong expert indices onto the entire sequence—crashing training faster than running without R3.

![MoE R3 end-to-end dataflow: inference routed_experts capture, trajectory packing, and Megatron/verl distributed replay pipeline](./assets/moe-r3-rollout-trainer-pipeline.svg)

### 3.1 Inference-Side Capture: Tensor Layouts and Prefix Caching Constraints in vLLM and SGLang

Both **vLLM** and **SGLang** natively support expert routing capture on their main branches, with important details around interfaces and cache semantics:

1. **vLLM (`--enable-return-routed-experts` / `AuxOutputConfig`)**:
   - **Output contract**: Each completed request returns an array of shape **`(num_tokens - 1 - routed_experts_prompt_start, num_layer_visits, num_experts_per_tok)`** in `CompletionOutput.routed_experts` (offline) or base64-encoded `.npy` (HTTP `/v1/*completions`, `/inference/v1/generate`). Logical expert IDs use `uint8` when $E \le 256$ and `uint16` when $E > 256$.
   - **One fewer row for the final token (`len - 1`)**: The last sampled token is never fed back into another forward pass, so it naturally has no routing record. When assembling the full sequence on the training side, append a dummy padding row at the end (e.g., `verl`'s `router_replay_utils.py` automatically appends an all-zero row when `route_len == input_len - 1`, and that final position is masked out of `response_mask`).
   - **Prefix Caching is mandatory and coupled to row storage**: Earlier versions required disabling prefix caching; current vLLM main (`docs/training/rollout_artifacts/routed_experts.md`) **requires Prefix Caching to be enabled**, with `aux_output_connector` caching routing rows in TP Rank 0 host memory keyed by KV block hash. Multi-turn agent workloads use `routed_experts_prompt_start` to skip history prefixes already held by the client and benefit from consistent-hash session affinity to avoid full recomputation across replicas. Large asynchronous clusters can also write routing rows directly to shared object storage (such as Mooncake) via `object_key_prefix`, reusing prefix routes across GRPO groups or branched trajectories through `cache_salt` and `AuxSampleReleaser`.
   - **Hybrid attention and mixed dense/MoE boundaries**: Multi-KV-group hybrid models combining Gated Delta Net with full attention (such as Qwen3.5) require vLLM `>= 0.22.0` for correct capture buffer sizing (`verl` PR `#6922` enforces a startup version check). With `compact_layers: true`, dense layers occupy no rows; otherwise dense layers store `0` rows indexed by absolute `decoder_layer`.

2. **SGLang (`--enable-return-routed-experts` + per-request `return_routed_experts`)**:
   - **Shared-expert column trimming and DP/A2A reconstruction**: `RoutedExpertsCapturer` in `python/sglang/srt/state_capturer/routed_experts.py` allocates extra fused shared-expert columns in device buffers (`device_topk_size = topk_size + num_shared_columns`), slicing them down to `[:topk_size]` when transferring to host buffers and user outputs. Under DP-Attention or disaggregated All-to-All backends, it first gathers local DP-rank rows across the attention-TP group via `attn_tp_all_gather_into_tensor` before reading them out (PR `#48691`).
   - **Pipeline Parallel relay and re-prefill reuse**: When PP > 1, each stage relays its layer routing rows alongside activations via `PP_ROUTED_EXPERTS_KEY` to the next stage until the I/O rank assembles the full layer dimension. SGLang also supports reusing initially computed routing records when a session re-prefills (PR `#46209`), preserving route consistency across multi-turn trajectories.

### 3.2 Routing Metadata Overhead: Storage Format, Memory Ledger, and Share of KV Cache

Each sequence of length $T$ stores `[T - 1, L_moe, K]` logical expert IDs. Choosing compact unsigned integers (`uint8` at 1 byte for $E \le 256$, `uint16` at 2 bytes for $E > 256$) versus PyTorch's default `int64` index dtype (8 bytes) changes the footprint by **4–8x**:

| Model & Storage Format | Bytes per Token | Single 32K Sequence | Single 128K Sequence | Global 8M-Token RL Batch |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B** (48 layers, 128 experts, $K=8$, `uint8`) | `384 B/tok` | `12.00 MiB` | `48.00 MiB` | `3.00 GiB` |
| **DeepSeek-V3** (58 MoE layers, 256 experts, $K=8$, `uint8`) | `464 B/tok` | `14.50 MiB` | `58.00 MiB` | `3.62 GiB` |
| **64-layer 384-expert MoE** ($K=8$, `uint16`) | `1024 B/tok` | `32.00 MiB` | `128.00 MiB` | `8.00 GiB` |
| **64-layer MoE uncompressed `int64`** (PyTorch default index dtype) | `4096 B/tok` | `128.00 MiB` | `512.00 MiB` | **`32.00 GiB`** |

Comparing against KV cache puts the scale in perspective: for Qwen3-30B-A3B, BF16 KV cache takes roughly `96 KiB/tok`, whereas `uint8` routing indices take `384 B/tok`—**just `0.4%` of KV cache volume** (matching the vLLM documentation). As long as inference and transport keep indices in `uint8`/`uint16` and cast to `int64`/`int32` only on the fly inside each training layer before `gather`, routing metadata is not a host-memory bottleneck. The real pitfall is eagerly replicating full-batch, all-layer `int64` tensors onto every Pipeline Stage's HBM.

### 3.3 Training Kernel Hook: Megatron-LM's Native `RouterReplay` State Machine

Early `verl` versions monkey-patched `TopKRouter.routing` at runtime (`router_replay_patch.py`). Current `NVIDIA/Megatron-LM` main builds full native `RouterReplay` support into `megatron/core/transformer/moe/router_replay.py`, enabled via `TransformerConfig.moe_enable_routing_replay=True`:

- **Three-state machine (`RouterReplayAction`)**:
  - `RECORD`: Runs normal `default_compute_topk` and stores `top_indices` into `recorded_topk_idx` (used in R2's `old_log_prob` pass).
  - `REPLAY_FORWARD`: Reads `target_topk_idx` and executes `scores.gather(1, top_indices)` on differentiable `scores`; during `set_target_indices`, it also pushes that tensor onto the `replay_backward_list` queue.
  - `REPLAY_BACKWARD`: When activation recomputation is enabled (e.g., `recompute_granularity=full` or selective `moe` recompute), backward re-runs the MoE routing forward and pops the corresponding micro-batch target indices FIFO via `replay_backward_list.pop(0)`, keeping recomputed backward expert paths token-identical to forward.
- **CUDA Graph and async scheduling support (PR `#7310`)**: Binds contiguous static GPU buffers across all MoE layers (`set_global_static_buffers`) and uses double buffering `[2, max_tokens, num_layers, topk]` under asynchronous recording to prevent D2H copy races.
- **Sequence chunking and selective MoE recomputation (`ChunkedRouterReplay`, PR `#8463`)**: When ultra-long sequences invoke `MoELayer.forward` multiple times per layer across chunks, the single-invocation assumption fails with row-count mismatches. `ChunkedRouterReplay` binds each chunk's token slice explicitly to its individual `MoELayer.forward(replay_topk_idx=...)` call, preserving exact routing even if autograd recomputes checkpointed chunks out of order.

### 3.4 Distributed Alignment: Engineering Differences Between verl (Megatron / VeOmni) and slime

Feeding global `[T, L, K]` routing indices into a training cluster running Sequence Packing (THD), TP/SP, CP, EP, and PP/VPP requires one invariant across every framework: **packing, padding, quantization alignment, and sharding of the routing-index tensor must be strictly isomorphic to `input_ids`**.

1. **`verl` (verified against main commit `91b5caeb`, 2026-12-15)**:
   - **Unified config**: Configured via `RouterReplayConfig(mode="disabled" | "R2" | "R3")` on the training engine (`actor.megatron.router_replay.mode` or `actor.veomni.router_replay.mode`), paired with `rollout.enable_rollout_routing_replay=True` in R3 mode.
   - **THD packing, dual CP layouts, and SP sync**: In `verl/workers/engine/megatron/utils/router_replay_utils.py`, `set_router_replay_data` reuses the exact same `preprocess_thd_engine`, `quant_align_size`, and `_context_parallel_layout` as the model (keeping both `zigzag` and `contiguous` CP layouts strictly synchronized—see [LogP Memory Optimization Under CP and Sequence Packing](#/post/verl-cp-packing-logp-memory-opt) for layout alignment details), then scatters routing rows across SP ranks via `scatter_to_sequence_parallel_region`. R2 recording runs the inverse `gather_from_sequence_parallel_region` (`merge_router_topk_indices`) to reassemble the full sequence.
   - **VPP out-of-order reassembly and hybrid-layer / MTP isolation**: Under Interleaved 1F1B (VPP), one GPU alternates across non-contiguous virtual pipeline stages; `reorder_and_merge_vpp_layers` reconstructs the `(microbatch_id, model_chunk_id)` map from Megatron's `get_schedule_table` to reassemble recorded chunks in physical layer order. Meanwhile, `iter_model_routers` iterates only over `TopKRouter` instances under `decoder`, handling hybrid dense/MoE layers via `is_moe_layer` (VeOmni also added absolute `decoder_layer` indexing in PR `#9200`) while excluding MTP layers whose layer indices restart from 1.
   - **Partial-missing fallback (`replay_mask`)**: When multi-turn tool calls (PR `#8721`) or partial prefix hits leave some tokens without inference routing records, `verl`'s `get_replay_topk` applies a per-token `replay_mask`:
     ```python title="verl/workers/engine/megatron/patch/router_replay_patch.py (excerpt)"
     if replay_mask is not None:
         _, native_indices = default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
         indices = torch.where(replay_mask.to(scores.device).bool().unsqueeze(-1), indices, native_indices)
     return scores.gather(1, indices), indices
     ```
     On the VeOmni/FSDP engine (`verl/workers/engine/veomni/utils/router_replay.py`), unrecorded padding or tail rows arrive as all zeros, and the engine automatically falls back to native routing whenever a top-$k$ row contains duplicate expert IDs (explicitly rejecting `topk=1` for that reason).

2. **`THUDM/slime` (verified against main commit `8ec3d9ed`, 2026-12-04)**:
   - **Defensive validation**: `validate_routed_experts_tensor` in `slime/utils/routed_experts.py` performs three strict checks before training: verifying shape `(len(tokens) - 1, num_layers, topk)`, detecting all-zero layers from missed SGLang PP gathers or partial prefix-cache holes (allowing only tiny counts of all-layer missing rows), and checking after casting to `int64` that every expert ID falls strictly within `[0, num_experts - 1]` (avoiding `uint8` wraparound traps at 256 experts).
   - **Disk-backed lazy prefetching and single-layer pinned CPU compaction**: For ultra-long sequences and large batches, `slime` offloads `routed_experts` to disk via `TensorRef`, with `RoutedExpertsMicrobatchPrefetcher` reading only the rows owned by the local CP/TP rank across a background thread pool per micro-batch window. On the host side, non-contiguous layer views are compacted into contiguous pinned CPU memory so each PP stage never pins the full all-layer tensor via view references, and `RoutingReplay.assert_all_consumed()` verifies at the end of every step that forward and recomputed backward pop counts match exactly.
   - **Top-$k$ column-order alignment**: `slime/utils/routing_replay.py` also catches a subtle discrepancy: SGLang's deterministic biased Top-$k$ uses `torch.topk(..., sorted=False)` while Megatron defaults to `sorted=True`. Even for the identical set of experts, summing BF16 activations in different column orders during MoE combine introduces small rounding differences, so the bridge path explicitly aligns `sorted=False` semantics.

The table below summarizes R2/R3 interfaces and engineering capabilities across the five upstream projects:

| Open-Source Project (Verified Revision) | Role | Core Config / Interface | Key Engineering Features |
| :--- | :--- | :--- | :--- |
| **`vllm-project/vllm`** (`main`, PR `#28284` / `#33013` / `#71296`) | Rollout capture | `--enable-return-routed-experts`, `AuxOutputConfig`, `routed_experts_prompt_start` | Prefix-caching-bound host row store, `uint8`/`uint16`, Mooncake shared object store + `cache_salt` reuse |
| **`sgl-project/sglang`** (`main`, `bed301a5` / PR `#46209` / `#48691`) | Rollout capture | `--enable-return-routed-experts`, request field `return_routed_experts` | `RoutedExpertsCapturer`, shared-expert column trimming, DP-Attention/A2A restore, PP relay & re-prefill reuse |
| **`NVIDIA/Megatron-LM`** (`main`, PR `#7310` / `#8463`) | Training kernel | `TransformerConfig.moe_enable_routing_replay`, `RouterReplay`, `ChunkedRouterReplay` | 3-state machine (`RECORD` / `REPLAY_FORWARD` / `REPLAY_BACKWARD`), preserved gating gradients, double-buffered static GPU buffers & chunked recompute |
| **`verl-project/verl`** (`main` `91b5caeb`) | RL orchestration | `actor.<engine>.router_replay.mode` (`R2`/`R3`), `rollout.enable_rollout_routing_replay` | Megatron & VeOmni dual engines, THD + CP (`zigzag`/`contiguous`) + SP + VPP alignment, `replay_mask` partial fallback |
| **`THUDM/slime`** (`main` `8ec3d9ed`) | RL orchestration | `--use-rollout-routing-replay`, `RoutingReplay`, `validate_routed_experts_tensor` | Strict integrity validation, disk `TensorRef` async prefetching, PP layer view compaction, consumption-count assertions & `sorted=False` order alignment |

## 4. Synergy with Other Post-Training Stability Methods and Selection Boundaries

Train-inference mismatch and off-policy drift span the full RL stack, and different techniques act at distinct layers. Placing Routing Replay alongside the rest of Syscrafts's post-training series clarifies how they compose:

| Stabilization Approach | Operating Layer | Primary Error Source Addressed | Typical Cost / Side Effects | Composition with R2 / R3 |
| :--- | :--- | :--- | :--- | :--- |
| **Bitwise Train-Inference Alignment** (e.g., [Forge V2.0 §5.4](#/post/minimax-m4-rl-mopd-forge), Batch-Invariant Kernels, FP16 `arXiv:2510.26788`) | Low-level kernels & FP format | Eliminates Step-0 train-infer numerical diff (and Step-0 routing flips along with it) | High custom-kernel maintenance; ~4%–15% end-to-end throughput cost (FP16 requires overflow scaling care) | Full-stack bitwise alignment removes the need for Step-0 R3; multi-step off-policy may still evaluate R2 |
| **Routing Replay (R2 / R3)** | MoE routing layer | Eliminates non-smooth probability jumps from discrete Top-$k$ expert switches | Requires capturing/aligning `[T-1, L, K]` metadata; adds gradient bias under high staleness | **Structural alignment foundation for MoE RL**, composes orthogonally with all downstream loss/gradient methods |
| **Sequence-Level IS & Clipping** (GSPO, CISPO, TIS, MIS, IcePop) | Policy loss layer | Suppresses heavy-tailed IS ratios and exploding gradients on low-probability tokens | Truncation/masking breaks zero-mean condition or discards useful off-policy signal | `arXiv:2512.01374` shows **Clip + R2/R3** are complementary under multi-step off-policy; pair with RDC filtering at very high staleness |
| **Selective Importance Sampling ([SIS](#/post/selective-importance-sampling-off-policy-rl))** | Sample-weighting layer | Converts in-envelope off-policy tokens into exact on-policy samples via Top-$K$ rejection sampling | Requires caching/sending vocab Top-$K$ probabilities; relies on close proposal-target support | **Strong synergy**: R3 suppresses MoE routing-flip spikes first, directly raising SIS acceptance rates |
| **Score Centering ([SC](#/post/score-centering-off-policy-rl-gradient))** | Gradient debiasing layer | Additively removes mean score drift left by residual mismatch and clipping | Requires computing expected score under the sampling distribution (or Top-$K$ rescaled proxy) | **Orthogonal stacking**: R3 removes discrete routing spikes while SC removes continuous-op and staleness mean drift |

When deploying MoE RL on the open-source stack (`verl` / `slime` + `vLLM` / `SGLang` + `Megatron-LM`), follow this staged decision sequence:

1. **Establish observability and baseline router precision first**: Whether or not replay is enabled, continuously log train-infer `k3_KL` and `p99 |r - 1|`, and set `router_dtype=fp32` (`verl`'s official Qwen3-30B-A3B recipe enforces `moe_router_dtype=fp32` by default). Leaving gating in BF16 significantly amplifies single-layer routing rounding noise.
2. **Prefer R3 for standard synchronous or lightly off-policy MoE RL (1–4 mini-batches)**: Once inference (vLLM / SGLang) and trainer integration are in place, R3 suppresses both Step-0 train-infer routing divergence and intra-step expert drift for under 0.5% of KV-cache host memory—a far better cost-benefit ratio than rewriting a full suite of bitwise-aligned kernels.
3. **Use R2 + loss-side correction when you can only touch the trainer**: If an older inference server lacks `return_routed_experts` or cross-engine prefix transfer in disaggregated serving is prohibitive, enable trainer-only R2 to stabilize multi-step updates and pair it with TIS/MIS, SIS, or Score Centering to cover Step-0 train-infer mismatch.
4. **Avoid blindly locking R3 under deep asynchronous, high-staleness schedules**: Once off-policy staleness pushes native routing flip rates high, forcing stale experts accumulates substantial gradient bias. Tighten weight-sync intervals, combine with high-drift trajectory filtering (such as RDC) or relax replay, and let SIS and Score Centering handle residual off-policy drift at the loss and gradient layers.

## References

1. Wenhan Ma, Hailin Zhang, Liang Zhao, Yifan Song, Yudong Wang, Zhifang Sui, and Fuli Luo. **[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)**. arXiv:2510.11370, 2025. — Proposes Rollout Routing Replay (R3) and analyzes MoE train-inference routing divergence and alignment.
2. Chujie Zheng, Kai Dang, Bowen Yu, Mingze Li, Huiqiang Jiang, Junrong Lin, et al. **[Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374)**. arXiv:2512.01374, 2025. — Formulates token-level objectives as first-order approximations of sequence objectives, introduces the dual-source mismatch/staleness decomposition, and systematically compares R2 vs. R3 on a 30B MoE model.
3. Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, et al. **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — Introduces sequence-level importance ratios (GSPO) and first discusses Vanilla Routing Replay (R2) as a stabilization baseline for MoE GRPO.
4. Liangyao Jin, Zhixin Wang, Liming Liu, Mingjun Zhang, Zhengzhou Zhu, Fangcheng Fu, et al. **[Router Drift Control: Mitigating Off-Policy Degradation in Mixture-of-Experts Reinforcement Learning](https://arxiv.org/abs/2610.21682)**. arXiv:2610.21682, 2026. — Quantifies the gradient bias induced by R3 dropping newly selected training experts and proposes sequence-level routing drift filtering (RDC).
5. Daize Dong, Junlin Chen, Haolong Jia, Jiang Liu, Jiawei Wu, Huanwei Di, et al. **[PR2: Predictive Routing Replay for MoE-Based LLM Reinforcement Learning](https://arxiv.org/abs/2606.00395)**. arXiv:2606.00395, 2026. — Addresses router staleness in static replay via short-horizon predictive routing replay.
6. Chao Jin, Xinming Wei, Yinmin Zhong, Chengxu Yang, Bingyang Wu, Ruidong Zhu, et al. **[ReLibra: Routing-Replay-Guided Load Balancing for MoE Training in Reinforcement Learning](https://arxiv.org/abs/2605.08639)**. arXiv:2605.08639, 2026. — Leverages known R3 routing traces for micro-batch cross-node expert placement and intra-node hot-expert replication.
7. Penghui Qi, Zichen Liu, Xiangxin Zhou, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. **[Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/abs/2510.26788)**. arXiv:2510.26788, 2025. — Analyzes BF16 mantissa rounding as a driver of train-inference mismatch and evaluates FP16 alignment.
8. NVIDIA Megatron-LM Team. **[Megatron-LM `router_replay.py` & `moe_utils.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/router_replay.py)**. GitHub (verified against main including PR `#7310`, PR `#8463`), 2026. — Native `RouterReplay`, `ChunkedRouterReplay`, and differentiable gating replay via `scores.gather(1, top_indices)`.
9. verl Team. **[verl Router Replay Examples & Megatron/VeOmni Implementation](https://github.com/verl-project/verl/tree/main/examples/router_replay)**. GitHub (verified against main commit `91b5caeb`), 2026. — `RouterReplayConfig` (R2/R3), THD/CP/SP/VPP distributed alignment, and `replay_mask` partial fallback.
10. vLLM Team. **[Routed Experts Return (MoE Routing Replay / R3)](https://github.com/vllm-project/vllm/blob/main/docs/training/rollout_artifacts/routed_experts.md)**. GitHub (PR `#28284` / `#33013` / `#71296`), 2026. — Specification for `--enable-return-routed-experts`, Prefix Caching host row storage, and Mooncake shared object store reuse.
11. SGLang Team. **[SGLang `RoutedExpertsCapturer`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/state_capturer/routed_experts.py)**. GitHub (commit `bed301a5`, PR `#46209` / `#48691`), 2026. — Inference-side route capture, shared-expert column trimming, DP-Attention/A2A reconstruction, and PP relay.
12. THUDM slime Team. **[slime `routing_replay.py` & `routed_experts.py`](https://github.com/THUDM/slime/blob/main/slime/utils/routing_replay.py)**. GitHub (verified against main commit `8ec3d9ed`), 2026. — Integrity validation, disk `TensorRef` lazy prefetching, PP view compaction, and `sorted=False` column-order alignment.
